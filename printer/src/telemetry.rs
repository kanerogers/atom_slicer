use std::collections::VecDeque;
use std::sync::{Arc, RwLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{broadcast, oneshot};

use crate::camera::{CameraHub, now_unix_ms};
use crate::job_analyzer::JobAnalyzer;
use crate::lan::Printer;
use crate::mqtt::Client;

const MAX_HISTORY_POINTS: usize = 360; // 30 minutes at 5s cadence
const MAX_EVENT_LOG: usize = 80;
const PUSHALL_INTERVAL: Duration = Duration::from_secs(90);

#[derive(Clone, Debug, Default, Serialize)]
pub struct TrayInfo {
    pub id: String,
    pub material: String,
    pub color: String,
    pub remain: Option<i32>,
    pub active: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AmsUnit {
    pub id: String,
    pub humidity: Option<i32>,
    pub temp: Option<f32>,
    pub trays: Vec<TrayInfo>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HmsWarning {
    pub attr: u64,
    pub code: u64,
    pub label: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HistoryPoint {
    pub ts: u64,
    pub nozzle: f32,
    pub nozzle_target: f32,
    pub bed: f32,
    pub bed_target: f32,
    pub percent: Option<u64>,
    pub layer: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LogEntry {
    pub id: u64,
    pub ts: u64,
    pub level: &'static str,
    pub message: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TelemetrySnapshot {
    pub online: bool,
    pub state: String,
    pub job: String,
    pub gcode_file: String,
    pub percent: Option<u64>,
    pub layer: Option<u64>,
    pub layers: Option<u64>,
    pub remaining_min: Option<u64>,
    pub eta_unix_ms: Option<u64>,
    pub stage_code: Option<i64>,
    pub stage_name: String,
    pub print_error: Option<u64>,
    pub hms: Vec<HmsWarning>,

    pub nozzle_temp: Option<f32>,
    pub nozzle_target: Option<f32>,
    pub bed_temp: Option<f32>,
    pub bed_target: Option<f32>,
    pub chamber_temp: Option<f32>,

    pub nozzle_diameter: Option<String>,
    pub nozzle_type: Option<String>,
    pub k_factor: Option<String>,

    pub part_fan: Option<u8>,
    pub aux_fan: Option<u8>,
    pub chamber_fan: Option<u8>,
    pub heatbreak_fan: Option<u8>,

    pub speed_level: Option<u8>,
    pub speed_mag: Option<u64>,
    pub speed_name: String,

    pub chamber_light: Option<bool>,
    pub wifi_dbm: Option<i32>,
    pub sdcard: Option<bool>,
    pub print_type: String,

    pub active_tray: Option<String>,
    pub external_spool: Option<TrayInfo>,
    pub ams_units: Vec<AmsUnit>,

    pub last_layer_secs: Option<f32>,
    pub avg_layer_secs: Option<f32>,

    pub last_update_ms: Option<u64>,
    pub connected_since_ms: Option<u64>,
    pub reconnect_count: u64,
    pub connection_error: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ControlAction {
    Light {
        on: bool,
    },
    Speed {
        level: u8,
    },
    Pause,
    Resume,
    Stop,
    Refresh,
    SetNozzleTemp {
        temp: u16,
    },
    SetBedTemp {
        temp: u16,
    },
    SetFan {
        part: Option<u8>,
        aux: Option<u8>,
        chamber: Option<u8>,
    },
    Home,
    RawGcode {
        gcode: String,
    },
    LoadFilament {
        tray: u8,
    },
    UnloadFilament,
}

struct PendingCommand {
    action: ControlAction,
    reply: oneshot::Sender<Result<String>>,
}

struct InnerState {
    snapshot: TelemetrySnapshot,
    history: VecDeque<HistoryPoint>,
    events: VecDeque<LogEntry>,
    next_event_id: u64,
    last_history_at: Option<Instant>,
    last_layer_change_at: Option<Instant>,
    layer_durations: VecDeque<f32>,
}

impl Default for InnerState {
    fn default() -> Self {
        Self {
            snapshot: TelemetrySnapshot {
                state: "CONNECTING".into(),
                stage_name: "LINKING".into(),
                speed_name: "STANDARD".into(),
                ..Default::default()
            },
            history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
            events: VecDeque::with_capacity(MAX_EVENT_LOG),
            next_event_id: 1,
            last_history_at: None,
            last_layer_change_at: None,
            layer_durations: VecDeque::with_capacity(16),
        }
    }
}

pub struct TelemetryHub {
    inner: RwLock<InnerState>,
    updates_tx: broadcast::Sender<TelemetrySnapshot>,
    cmd_tx: mpsc::Sender<PendingCommand>,
}

impl TelemetryHub {
    pub fn spawn(printer: Printer, camera: Arc<CameraHub>, jobs: Arc<JobAnalyzer>) -> Arc<Self> {
        let (updates_tx, _) = broadcast::channel(64);
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let hub = Arc::new(Self {
            inner: RwLock::new(InnerState::default()),
            updates_tx,
            cmd_tx,
        });

        let worker = Arc::clone(&hub);
        thread::Builder::new()
            .name("p1s-mqtt".into())
            .spawn(move || worker.run_loop(printer, camera, jobs, cmd_rx))
            .expect("spawn telemetry worker");

        hub
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.inner
            .read()
            .map(|s| s.snapshot.clone())
            .unwrap_or_default()
    }

    pub fn history(&self) -> Vec<HistoryPoint> {
        self.inner
            .read()
            .map(|s| s.history.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn events(&self) -> Vec<LogEntry> {
        self.inner
            .read()
            .map(|s| s.events.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TelemetrySnapshot> {
        self.updates_tx.subscribe()
    }

    pub async fn dispatch(&self, action: ControlAction) -> Result<String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.cmd_tx
            .send(PendingCommand {
                action,
                reply: reply_tx,
            })
            .map_err(|_| anyhow::anyhow!("telemetry worker unavailable"))?;
        match tokio::time::timeout(Duration::from_secs(6), reply_rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => bail!("printer command channel closed"),
            Err(_) => bail!("timed out waiting for printer command dispatch"),
        }
    }

    fn push_log(&self, level: &'static str, message: impl Into<String>) {
        if let Ok(mut inner) = self.inner.write() {
            push_event_locked(&mut inner, level, message.into());
        }
    }

    fn run_loop(
        self: Arc<Self>,
        printer: Printer,
        camera: Arc<CameraHub>,
        jobs: Arc<JobAnalyzer>,
        cmd_rx: mpsc::Receiver<PendingCommand>,
    ) {
        let mut backoff = Duration::from_secs(1);
        let mut seq_counter: u64 = 100;

        loop {
            match self.mqtt_session(
                &printer,
                &camera,
                &jobs,
                &cmd_rx,
                &mut seq_counter,
                &mut backoff,
            ) {
                Ok(()) => {}
                Err(err) => {
                    let msg = format!("{err:#}");
                    if let Ok(mut inner) = self.inner.write() {
                        inner.snapshot.online = false;
                        inner.snapshot.connection_error = Some(msg.clone());
                        inner.snapshot.reconnect_count += 1;
                        push_event_locked(&mut inner, "warn", format!("MQTT link lost: {msg}"));
                        let _ = self.updates_tx.send(inner.snapshot.clone());
                    }
                    // Fail any queued commands while offline
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        let _ = cmd
                            .reply
                            .send(Err(anyhow::anyhow!("printer MQTT currently offline")));
                    }
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_secs(15));
                }
            }
        }
    }

    fn mqtt_session(
        &self,
        printer: &Printer,
        camera: &CameraHub,
        jobs: &JobAnalyzer,
        cmd_rx: &mpsc::Receiver<PendingCommand>,
        seq_counter: &mut u64,
        backoff: &mut Duration,
    ) -> Result<()> {
        let mut client = Client::connect(printer)?;
        client.publish(&json!({"pushing": {"command": "pushall", "sequence_id": "0"}}))?;

        let now_ms = now_unix_ms();
        if let Ok(mut inner) = self.inner.write() {
            inner.snapshot.online = true;
            inner.snapshot.connected_since_ms = Some(now_ms);
            inner.snapshot.connection_error = None;
            push_event_locked(
                &mut inner,
                "ok",
                "Connected to Bambu P1S MQTT broker".into(),
            );
            let _ = self.updates_tx.send(inner.snapshot.clone());
        }

        let mut last_pushall = Instant::now();
        *backoff = Duration::from_secs(1);

        loop {
            // Drain pending control commands before blocking on the next read
            while let Ok(pending) = cmd_rx.try_recv() {
                *seq_counter += 1;
                let seq = seq_counter.to_string();
                let res = self.execute_command(&mut client, pending.action, &seq);
                let _ = pending.reply.send(res);
            }

            if last_pushall.elapsed() >= PUSHALL_INTERVAL {
                *seq_counter += 1;
                client.publish(&json!({
                    "pushing": {"command": "pushall", "sequence_id": seq_counter.to_string()}
                }))?;
                last_pushall = Instant::now();
            }

            if let Some(report) = client.report()? {
                let print = &report["print"];
                if print["command"] == "push_status" {
                    let snapshot = self.apply_print_report(print);
                    camera.update_print_tag(snapshot.layer, snapshot.percent);
                    let remote = if !snapshot.gcode_file.is_empty() {
                        &snapshot.gcode_file
                    } else {
                        &snapshot.job
                    };
                    if !remote.is_empty() {
                        jobs.notify_file(remote);
                    }
                    let _ = self.updates_tx.send(snapshot);
                }
            }
        }
    }

    fn execute_command(
        &self,
        client: &mut Client,
        action: ControlAction,
        seq: &str,
    ) -> Result<String> {
        let (payload, label) = build_control_payload(&action, seq)?;
        client.publish(&payload)?;
        self.push_log("cmd", &label);
        Ok(label)
    }

    fn apply_print_report(&self, print: &Value) -> TelemetrySnapshot {
        let mut inner = self.inner.write().expect("telemetry write lock");
        apply_print_report_locked(&mut inner, print)
    }
}

/// Build the exact Bambu P1S LAN MQTT JSON payload for any control action.
pub fn build_control_payload(action: &ControlAction, seq: &str) -> Result<(Value, String)> {
    let pair = match action {
        ControlAction::Light { on } => (
            json!({
                "system": {
                    "sequence_id": seq,
                    "command": "ledctrl",
                    "led_node": "chamber_light",
                    "led_mode": if *on { "on" } else { "off" },
                    "led_on_time": 500,
                    "led_off_time": 500,
                    "loop_times": 0,
                    "interval_time": 0
                }
            }),
            format!("Chamber light -> {}", if *on { "ON" } else { "OFF" }),
        ),
        ControlAction::Speed { level } => {
            ensure!((1..=4).contains(level), "speed level must be 1..=4");
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "print_speed",
                        "param": level.to_string()
                    }
                }),
                format!("Speed profile -> {}", speed_label(*level)),
            )
        }
        ControlAction::Pause => (
            json!({
                "print": {
                    "sequence_id": seq,
                    "command": "pause",
                    "param": ""
                }
            }),
            "Print PAUSE requested".into(),
        ),
        ControlAction::Resume => (
            json!({
                "print": {
                    "sequence_id": seq,
                    "command": "resume",
                    "param": ""
                }
            }),
            "Print RESUME requested".into(),
        ),
        ControlAction::Stop => (
            json!({
                "print": {
                    "sequence_id": seq,
                    "command": "stop",
                    "param": ""
                }
            }),
            "Print ABORT requested".into(),
        ),
        ControlAction::Refresh => (
            json!({
                "pushing": {
                    "command": "pushall",
                    "sequence_id": seq
                }
            }),
            "Forced telemetry resync".into(),
        ),
        ControlAction::SetNozzleTemp { temp } => {
            ensure!(*temp <= 300, "P1S nozzle temperature must be <= 300°C");
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "gcode_line",
                        "param": format!("M104 S{temp}\n")
                    }
                }),
                format!("Nozzle target -> {temp}°C"),
            )
        }
        ControlAction::SetBedTemp { temp } => {
            ensure!(*temp <= 100, "P1S bed temperature must be <= 100°C");
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "gcode_line",
                        "param": format!("M140 S{temp}\n")
                    }
                }),
                format!("Bed target -> {temp}°C"),
            )
        }
        ControlAction::SetFan { part, aux, chamber } => {
            let mut lines = Vec::new();
            let mut parts = Vec::new();
            if let Some(p) = part {
                ensure!(*p <= 100, "part fan % must be 0..=100");
                let pwm = ((u16::from(*p) * 255) + 50) / 100;
                lines.push(format!("M106 P1 S{pwm}"));
                parts.push(format!("part={p}%"));
            }
            if let Some(p) = aux {
                ensure!(*p <= 100, "aux fan % must be 0..=100");
                let pwm = ((u16::from(*p) * 255) + 50) / 100;
                lines.push(format!("M106 P2 S{pwm}"));
                parts.push(format!("aux={p}%"));
            }
            if let Some(p) = chamber {
                ensure!(*p <= 100, "chamber fan % must be 0..=100");
                let pwm = ((u16::from(*p) * 255) + 50) / 100;
                lines.push(format!("M106 P3 S{pwm}"));
                parts.push(format!("chamber={p}%"));
            }
            ensure!(
                !lines.is_empty(),
                "specify at least one fan (--part, --aux, or --chamber)"
            );
            let mut param = lines.join("\n");
            param.push('\n');
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "gcode_line",
                        "param": param
                    }
                }),
                format!("Fans -> {}", parts.join(" ")),
            )
        }
        ControlAction::Home => (
            json!({
                "print": {
                    "sequence_id": seq,
                    "command": "gcode_line",
                    "param": "G28\n"
                }
            }),
            "Homing XYZ (G28)".into(),
        ),
        ControlAction::RawGcode { gcode } => {
            let trimmed = gcode.trim();
            ensure!(!trimmed.is_empty(), "G-code command cannot be empty");
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "gcode_line",
                        "param": format!("{trimmed}\n")
                    }
                }),
                format!("G-code sent: {trimmed}"),
            )
        }
        ControlAction::LoadFilament { tray } => {
            ensure!(
                *tray < 16 || *tray == 254,
                "tray index must be 0..=15 (AMS) or 254 (external spool)"
            );
            (
                json!({
                    "print": {
                        "sequence_id": seq,
                        "command": "ams_change_filament",
                        "target": tray,
                        "curr_temp": 220,
                        "tar_temp": 220
                    }
                }),
                if *tray == 254 {
                    "Loading external spool (tray 254)".into()
                } else {
                    format!("Loading AMS tray {tray}")
                },
            )
        }
        ControlAction::UnloadFilament => (
            json!({
                "print": {
                    "sequence_id": seq,
                    "command": "unload_filament",
                    "param": ""
                }
            }),
            "Unloading active filament".into(),
        ),
    };
    Ok(pair)
}

/// One-shot MQTT control command dispatch to the P1S.
pub fn send_control(printer: &Printer, action: ControlAction) -> Result<String> {
    let mut client = Client::connect(printer)?;
    let (payload, label) = build_control_payload(&action, "1")?;
    client.publish(&payload)?;
    Ok(label)
}

/// One-shot MQTT `pushall` fetch returning a full `TelemetrySnapshot`.
pub fn snapshot_full(printer: &Printer) -> Result<TelemetrySnapshot> {
    let mut client = Client::connect(printer)?;
    client.publish(&json!({"pushing": {"command": "pushall", "sequence_id": "1"}}))?;

    let mut inner = InnerState::default();
    inner.snapshot.online = true;
    inner.snapshot.connected_since_ms = Some(now_unix_ms());

    let deadline = Instant::now() + Duration::from_secs(12);
    let mut got_full = false;
    while Instant::now() < deadline {
        if let Some(report) = client.report()? {
            let print = &report["print"];
            if print["command"] == "push_status" {
                apply_print_report_locked(&mut inner, print);
                if inner.snapshot.nozzle_temp.is_some()
                    && inner.snapshot.bed_temp.is_some()
                    && !inner.snapshot.state.is_empty()
                    && inner.snapshot.state != "CONNECTING"
                {
                    got_full = true;
                    break;
                }
            }
        }
    }
    if !got_full && inner.snapshot.last_update_ms.is_none() {
        bail!("timed out waiting for P1S pushall telemetry report");
    }
    Ok(inner.snapshot)
}

fn apply_print_report_locked(inner: &mut InnerState, print: &Value) -> TelemetrySnapshot {
    let now_ms = now_unix_ms();
    let now = Instant::now();

    let prev_state = inner.snapshot.state.clone();
    let prev_layer = inner.snapshot.layer;
    let prev_light = inner.snapshot.chamber_light;
    let prev_speed = inner.snapshot.speed_level;

    if let Some(s) = print["subtask_name"].as_str()
        && !s.is_empty()
    {
        inner.snapshot.job = s.to_owned();
    }
    if let Some(s) = print["gcode_file"].as_str() {
        inner.snapshot.gcode_file = s.to_owned();
        if inner.snapshot.job.is_empty() && !s.is_empty() {
            inner.snapshot.job = s.rsplit('/').next().unwrap_or(s).to_owned();
        }
    }
    if let Some(state) = print["gcode_state"].as_str() {
        inner.snapshot.state = state.to_owned();
    }
    if let Some(v) = parse_u64(print.get("mc_percent")) {
        inner.snapshot.percent = Some(v);
    }
    if let Some(v) = parse_u64(print.get("layer_num")) {
        inner.snapshot.layer = Some(v);
    }
    if let Some(v) = parse_u64(print.get("total_layer_num")) {
        inner.snapshot.layers = Some(v);
    }
    if let Some(v) = parse_u64(print.get("mc_remaining_time")) {
        inner.snapshot.remaining_min = Some(v);
        inner.snapshot.eta_unix_ms = if v > 0 {
            Some(now_ms + v * 60_000)
        } else {
            None
        };
    }
    if let Some(v) = parse_u64(print.get("print_error")) {
        inner.snapshot.print_error = Some(v);
    }
    if let Some(code) = print.get("stg_cur").and_then(|v| v.as_i64()) {
        inner.snapshot.stage_code = Some(code);
        inner.snapshot.stage_name = stage_label(code).into();
    }

    if let Some(t) = parse_f32(print.get("nozzle_temper")) {
        inner.snapshot.nozzle_temp = Some(round1(t));
    }
    if let Some(t) = parse_f32(print.get("nozzle_target_temper")) {
        inner.snapshot.nozzle_target = Some(round1(t));
    }
    if let Some(t) = parse_f32(print.get("bed_temper")) {
        inner.snapshot.bed_temp = Some(round1(t));
    }
    if let Some(t) = parse_f32(print.get("bed_target_temper")) {
        inner.snapshot.bed_target = Some(round1(t));
    }
    if let Some(t) = parse_f32(print.get("chamber_temper")) {
        inner.snapshot.chamber_temp = Some(round1(t));
    }

    if let Some(s) = print["nozzle_diameter"].as_str() {
        inner.snapshot.nozzle_diameter = Some(s.to_owned());
    }
    if let Some(s) = print["nozzle_type"].as_str() {
        inner.snapshot.nozzle_type = Some(s.to_owned());
    }
    if let Some(s) = print["k"].as_str() {
        inner.snapshot.k_factor = Some(s.to_owned());
    }

    if let Some(v) = parse_fan_pct(print.get("cooling_fan_speed")) {
        inner.snapshot.part_fan = Some(v);
    }
    if let Some(v) = parse_fan_pct(print.get("big_fan1_speed")) {
        inner.snapshot.aux_fan = Some(v);
    }
    if let Some(v) = parse_fan_pct(print.get("big_fan2_speed")) {
        inner.snapshot.chamber_fan = Some(v);
    }
    if let Some(v) = parse_fan_pct(print.get("heatbreak_fan_speed")) {
        inner.snapshot.heatbreak_fan = Some(v);
    }

    if let Some(lvl) = parse_u64(print.get("spd_lvl")).and_then(|v| u8::try_from(v).ok()) {
        inner.snapshot.speed_level = Some(lvl);
        inner.snapshot.speed_name = speed_label(lvl).into();
    }
    if let Some(mag) = parse_u64(print.get("spd_mag")) {
        inner.snapshot.speed_mag = Some(mag);
    }

    if let Some(lights) = print.get("lights_report").and_then(|v| v.as_array()) {
        for entry in lights {
            if entry["node"].as_str() == Some("chamber_light")
                && let Some(mode) = entry["mode"].as_str()
            {
                inner.snapshot.chamber_light = Some(mode.eq_ignore_ascii_case("on"));
            }
        }
    }

    if let Some(sig) = print["wifi_signal"].as_str()
        && let Ok(dbm) = sig.trim().trim_end_matches("dBm").trim().parse::<i32>()
    {
        inner.snapshot.wifi_dbm = Some(dbm);
    }

    if let Some(sd) = print["sdcard"].as_bool() {
        inner.snapshot.sdcard = Some(sd);
    }
    if let Some(pt) = print["print_type"].as_str() {
        inner.snapshot.print_type = pt.to_owned();
    }

    if let Some(hms_arr) = print.get("hms").and_then(|v| v.as_array()) {
        inner.snapshot.hms = hms_arr
            .iter()
            .filter_map(|item| {
                let attr = item["attr"].as_u64()?;
                let code = item["code"].as_u64()?;
                Some(HmsWarning {
                    attr,
                    code,
                    label: format!("HMS_{:08X}_{:08X}", attr, code),
                })
            })
            .collect();
    }

    if let Some(ams) = print.get("ams").and_then(|v| v.as_object()) {
        if let Some(tray_now) = ams.get("tray_now").and_then(|v| v.as_str()) {
            inner.snapshot.active_tray = Some(tray_now.to_owned());
        }
        if let Some(units) = ams.get("ams").and_then(|v| v.as_array()) {
            let active_id = inner.snapshot.active_tray.clone().unwrap_or_default();
            let mut parsed_units = Vec::new();
            for unit in units {
                let unit_id = unit["id"].as_str().unwrap_or("0").to_owned();
                let unit_num = unit_id.parse::<u32>().unwrap_or(0);
                let humidity = unit.get("humidity").and_then(|v| {
                    v.as_str()
                        .and_then(|s| s.parse().ok())
                        .or_else(|| v.as_i64().map(|n| n as i32))
                });
                let temp = parse_f32(unit.get("temp"));
                let mut trays = Vec::new();
                if let Some(arr) = unit.get("tray").and_then(|v| v.as_array()) {
                    for t in arr {
                        let tid = t["id"].as_str().unwrap_or("0");
                        let global_id =
                            (unit_num * 4 + tid.parse::<u32>().unwrap_or(0)).to_string();
                        let material = t["tray_type"].as_str().unwrap_or("").to_owned();
                        let color = format_bambu_color(t["tray_color"].as_str().unwrap_or(""));
                        let remain = t.get("remain").and_then(|v| v.as_i64()).map(|n| n as i32);
                        trays.push(TrayInfo {
                            id: global_id.clone(),
                            material,
                            color,
                            remain,
                            active: active_id == global_id,
                        });
                    }
                }
                parsed_units.push(AmsUnit {
                    id: unit_id,
                    humidity,
                    temp,
                    trays,
                });
            }
            inner.snapshot.ams_units = parsed_units;
        }
    }

    if let Some(vt) = print.get("vt_tray").and_then(|v| v.as_object()) {
        let material = vt
            .get("tray_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let color = format_bambu_color(
            vt.get("tray_color")
                .and_then(|v| v.as_str())
                .unwrap_or("FFFFFFFF"),
        );
        let active = inner.snapshot.active_tray.as_deref() == Some("254");
        if !material.is_empty() {
            inner.snapshot.external_spool = Some(TrayInfo {
                id: "EXT".into(),
                material,
                color,
                remain: None,
                active,
            });
        }
    }

    // Layer pacing metrics
    if let (Some(prev), Some(curr)) = (prev_layer, inner.snapshot.layer) {
        if curr > prev && curr - prev <= 3 {
            if let Some(last_at) = inner.last_layer_change_at {
                let secs = now.duration_since(last_at).as_secs_f32() / (curr - prev) as f32;
                if secs > 0.5 && secs < 3600.0 {
                    inner.snapshot.last_layer_secs = Some(round1(secs));
                    if inner.layer_durations.len() >= 12 {
                        inner.layer_durations.pop_front();
                    }
                    inner.layer_durations.push_back(secs);
                    let avg = inner.layer_durations.iter().sum::<f32>()
                        / inner.layer_durations.len() as f32;
                    inner.snapshot.avg_layer_secs = Some(round1(avg));
                }
            }
            inner.last_layer_change_at = Some(now);
            let total_str = inner
                .snapshot
                .layers
                .map(|t| format!("/{t}"))
                .unwrap_or_default();
            let pct_str = inner
                .snapshot
                .percent
                .map(|p| format!(" ({p}%)"))
                .unwrap_or_default();
            push_event_locked(
                inner,
                "layer",
                format!("Layer {curr}{total_str} reached{pct_str}"),
            );
        } else if curr < prev {
            inner.last_layer_change_at = Some(now);
            inner.layer_durations.clear();
            inner.snapshot.last_layer_secs = None;
            inner.snapshot.avg_layer_secs = None;
        }
    } else if prev_layer.is_none() && inner.snapshot.layer.is_some() {
        inner.last_layer_change_at = Some(now);
    }

    // Log notable state transitions
    if !prev_state.is_empty()
        && prev_state != "CONNECTING"
        && !inner.snapshot.state.is_empty()
        && prev_state != inner.snapshot.state
    {
        let lvl = match inner.snapshot.state.as_str() {
            "FAILED" => "err",
            "FINISH" => "ok",
            "PAUSE" => "warn",
            _ => "info",
        };
        let msg = format!(
            "State transition: {} -> {}",
            prev_state, inner.snapshot.state
        );
        push_event_locked(inner, lvl, msg);
    }
    if prev_light.is_some()
        && prev_light != inner.snapshot.chamber_light
        && let Some(on) = inner.snapshot.chamber_light
    {
        push_event_locked(
            inner,
            "info",
            format!("Chamber light is now {}", if on { "ON" } else { "OFF" }),
        );
    }
    if prev_speed.is_some()
        && prev_speed != inner.snapshot.speed_level
        && let Some(lvl) = inner.snapshot.speed_level
    {
        push_event_locked(
            inner,
            "info",
            format!("Speed profile active: {}", speed_label(lvl)),
        );
    }

    // Record thermal history sample every 5 seconds
    let sample_due = inner
        .last_history_at
        .map(|t| now.duration_since(t) >= Duration::from_secs(5))
        .unwrap_or(true);
    if sample_due
        && let (Some(nozzle), Some(bed)) = (inner.snapshot.nozzle_temp, inner.snapshot.bed_temp)
    {
        let point = HistoryPoint {
            ts: now_ms,
            nozzle,
            nozzle_target: inner.snapshot.nozzle_target.unwrap_or(0.0),
            bed,
            bed_target: inner.snapshot.bed_target.unwrap_or(0.0),
            percent: inner.snapshot.percent,
            layer: inner.snapshot.layer,
        };
        if inner.history.len() >= MAX_HISTORY_POINTS {
            inner.history.pop_front();
        }
        inner.history.push_back(point);
        inner.last_history_at = Some(now);
    }

    inner.snapshot.last_update_ms = Some(now_ms);
    inner.snapshot.clone()
}

fn push_event_locked(inner: &mut InnerState, level: &'static str, message: String) {
    let id = inner.next_event_id;
    inner.next_event_id += 1;
    if inner.events.len() >= MAX_EVENT_LOG {
        inner.events.pop_front();
    }
    inner.events.push_back(LogEntry {
        id,
        ts: now_unix_ms(),
        level,
        message,
    });
}

fn parse_u64(value: Option<&Value>) -> Option<u64> {
    let v = value?;
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}

fn parse_f32(value: Option<&Value>) -> Option<f32> {
    let v = value?;
    let f = v.as_f64().or_else(|| v.as_str()?.parse::<f64>().ok())?;
    f.is_finite().then_some(f as f32)
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn parse_fan_pct(value: Option<&Value>) -> Option<u8> {
    let raw = parse_u64(value)?;
    // Bambu reports fan gear steps 0..=15 -> 0..=100%
    let pct = if raw <= 15 {
        ((raw as f32 / 15.0) * 100.0).round() as u8
    } else {
        raw.min(100) as u8
    };
    Some(pct)
}

fn format_bambu_color(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('#');
    if trimmed.len() >= 6 && trimmed[..6].bytes().all(|b| b.is_ascii_hexdigit()) {
        format!("#{}", &trimmed[..6])
    } else {
        "#8ECAE6".into()
    }
}

pub fn speed_label(level: u8) -> &'static str {
    match level {
        1 => "SILENT",
        2 => "STANDARD",
        3 => "SPORT",
        4 => "LUDICROUS",
        _ => "CUSTOM",
    }
}

pub fn stage_label(code: i64) -> &'static str {
    match code {
        -1 | 255 => "IDLE",
        0 => "PRINTING",
        1 => "AUTO BED LEVELING",
        2 => "HEATBED PREHEATING",
        3 => "SWEEPING XY MECH",
        4 => "CHANGING FILAMENT",
        5 => "M400 PAUSE",
        6 => "FILAMENT RUNOUT",
        7 => "HEATING HOTEND",
        8 => "CALIBRATING EXTRUSION",
        9 => "SCANNING BED SURFACE",
        10 => "INSPECTING 1ST LAYER",
        11 => "IDENTIFYING PLATE",
        12 => "CALIBRATING LIDAR",
        13 => "HOMING TOOLHEAD",
        14 => "CLEANING NOZZLE TIP",
        15 => "CHECKING EXTRUDER",
        16 => "PAUSED BY USER",
        17 => "FRONT COVER FALLING",
        18 => "CALIBRATING LIDAR",
        19 => "CALIBRATING FLOW",
        20 => "NOZZLE TEMP MALFUNC",
        21 => "BED TEMP MALFUNC",
        22 => "FILAMENT UNLOADING",
        23 => "PAUSED SKIPPED STEP",
        24 => "FILAMENT LOADING",
        25 => "MOTOR NOISE CALI",
        26 => "PAUSED AMS LOST",
        27 => "PAUSED LOW FAN RPM",
        28 => "PAUSED CHAMBER CTRL",
        29 => "COOLING CHAMBER",
        30 => "PAUSED GCODE",
        35 => "PAUSED NOZZLE CLOG",
        _ => "ACTIVE STAGE",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_bambu_fan_steps_to_percent() {
        assert_eq!(parse_fan_pct(Some(&json!("0"))), Some(0));
        assert_eq!(parse_fan_pct(Some(&json!("8"))), Some(53));
        assert_eq!(parse_fan_pct(Some(&json!("15"))), Some(100));
        assert_eq!(parse_fan_pct(Some(&json!(11))), Some(73));
    }

    #[test]
    fn formats_bambu_rgba_color_to_hex() {
        assert_eq!(format_bambu_color("FF5500FF"), "#FF5500");
        assert_eq!(format_bambu_color("invalid"), "#8ECAE6");
    }

    #[test]
    fn builds_p1s_control_payloads() {
        let (p, _) =
            build_control_payload(&ControlAction::SetNozzleTemp { temp: 220 }, "7").unwrap();
        assert_eq!(p["print"]["command"], "gcode_line");
        assert_eq!(p["print"]["param"], "M104 S220\n");

        let (p, _) = build_control_payload(
            &ControlAction::SetFan {
                part: Some(100),
                aux: Some(0),
                chamber: Some(50),
            },
            "8",
        )
        .unwrap();
        assert_eq!(
            p["print"]["param"],
            "M106 P1 S255\nM106 P2 S0\nM106 P3 S128\n"
        );

        let (p, _) = build_control_payload(&ControlAction::LoadFilament { tray: 2 }, "9").unwrap();
        assert_eq!(p["print"]["command"], "ams_change_filament");
        assert_eq!(p["print"]["target"], 2);

        assert!(build_control_payload(&ControlAction::SetNozzleTemp { temp: 350 }, "1").is_err());
        assert!(build_control_payload(&ControlAction::SetBedTemp { temp: 120 }, "1").is_err());
    }
}
