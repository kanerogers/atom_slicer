use std::env;
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use format::{PLATE, Project, ThreeMfContent, inspect_3mf};
use printer::{MqttClient, Printer, Status, ftps};
use serde_json::{Value, json};

use crate::cmd::slice::{SliceOptions, slice_to_project};
use crate::tui;

#[derive(Args, Clone, Debug)]
pub struct PrintCommandArgs {
    /// Files to print (.gcode, sliced .3mf, or unsliced .stl / .3mf to auto-slice)
    #[arg(required = true, value_name = "FILE")]
    pub files: Vec<PathBuf>,
    /// Skip automatic bed leveling before printing
    #[arg(long)]
    pub no_bed_leveling: bool,
    /// Enable Bambu P1S camera timelapse recording
    #[arg(long)]
    pub timelapse: bool,
    /// Print using AMS instead of the external spool
    #[arg(long)]
    pub ams: bool,
    /// Select AMS tray index (0..=15); implies --ams
    #[arg(long, value_name = "TRAY")]
    pub ams_tray: Option<u8>,
    /// Return immediately after the printer confirms the job started
    #[arg(long)]
    pub detach: bool,

    #[command(flatten)]
    pub slice: SliceOptions,
}

#[derive(Clone, Debug)]
pub struct PrintRequest {
    pub label: String,
    pub files: Vec<PathBuf>,
    pub slice: SliceOptions,
    pub bed_leveling: bool,
    pub timelapse: bool,
    pub use_ams: bool,
    pub ams_tray: Option<u8>,
    pub detach: bool,
    pub remote_only: Option<String>,
}

impl PrintRequest {
    pub fn from_args(args: PrintCommandArgs) -> Result<Self> {
        if let Some(tray) = args.ams_tray {
            ensure!(tray < 16, "AMS tray must be 0..=15");
        }
        let label = args.files[0]
            .file_name()
            .unwrap_or(args.files[0].as_os_str())
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            label,
            files: args.files,
            slice: args.slice,
            bed_leveling: !args.no_bed_leveling,
            timelapse: args.timelapse,
            use_ams: args.ams || args.ams_tray.is_some(),
            ams_tray: args.ams_tray,
            detach: args.detach,
            remote_only: None,
        })
    }

    pub fn from_remote(
        remote_name: String,
        bed_leveling: bool,
        timelapse: bool,
        use_ams: bool,
        ams_tray: Option<u8>,
        detach: bool,
    ) -> Result<Self> {
        if let Some(tray) = ams_tray {
            ensure!(tray < 16, "AMS tray must be 0..=15");
        }
        Ok(Self {
            label: remote_name.clone(),
            files: Vec::new(),
            slice: SliceOptions::default(),
            bed_leveling,
            timelapse,
            use_ams: use_ams || ams_tray.is_some(),
            ams_tray,
            detach,
            remote_only: Some(remote_name),
        })
    }
}

pub enum Update {
    Slicing(String),
    Packaging,
    Connecting,
    Uploading(String),
    Transfer { sent: u64, total: u64 },
    Starting(String),
    Reconnecting(String),
    Reconnected,
    Status(Status),
}

pub type Report<'a> = dyn FnMut(Update) -> Result<()> + 'a;

pub fn run_interactive_or_text(request: Option<PrintRequest>) -> Result<ExitCode> {
    let detach = request.as_ref().is_some_and(|r| r.detach);
    if !detach
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && io::stderr().is_terminal()
        && env::var_os("TERM").is_none_or(|term| term != "dumb")
    {
        return tui::run(request);
    }

    let is_watch = request.is_none();
    let mut last_line = String::new();
    run_job(request.as_ref(), &mut |update| {
        match update {
            Update::Slicing(msg) => eprintln!("Slicing {msg}"),
            Update::Uploading(name) => eprintln!("Uploading {name}"),
            Update::Starting(name) => eprintln!("Starting {name}"),
            Update::Reconnecting(message) => eprintln!("{message}"),
            Update::Status(status) => {
                let line = if status.state == "IDLE" && is_watch && last_line.is_empty() {
                    "IDLE".to_owned()
                } else {
                    status.to_string()
                };
                if line != last_line {
                    println!("{line}");
                    last_line = line;
                }
            }
            Update::Packaging
            | Update::Connecting
            | Update::Transfer { .. }
            | Update::Reconnected => (),
        }
        Ok(())
    })?;
    Ok(ExitCode::SUCCESS)
}

pub fn run_job(request: Option<&PrintRequest>, report: &mut Report<'_>) -> Result<()> {
    if let Some(req) = request {
        return execute_print(req, report);
    }
    report(Update::Connecting)?;
    let printer = Printer::configured()?;
    let (client, status) = snapshot(&printer)?;
    if status.state == "IDLE" {
        return report(Update::Status(status));
    }
    follow(&printer, client, status, None, false, report)
}

fn execute_print(req: &PrintRequest, report: &mut Report<'_>) -> Result<()> {
    let remote_name = if let Some(ref remote) = req.remote_only {
        report(Update::Connecting)?;
        remote.clone()
    } else {
        let mut project = prepare_project(req, report)?;
        report(Update::Connecting)?;
        let printer = Printer::configured()?;
        let (_, before) = snapshot(&printer)?;
        ensure!(before.available(), "printer busy: {before}");
        report(Update::Uploading(project.name.clone()))?;
        ftps::upload(&printer, &mut project, |sent, total| {
            report(Update::Transfer { sent, total })
        })
        .context("upload failed before print start")?;
        let name = project.name.clone();
        drop(project.file);
        name
    };

    let printer = Printer::configured()?;
    // Re-subscribe after a potentially long upload and verify availability right before start.
    let (mut client, current) = snapshot(&printer)?;
    ensure!(
        current.available(),
        "file ready on printer, but printer is now busy: {current}"
    );

    let sequence = (1 + getrandom::u32()? % 2_000_000_000).to_string();
    let url = if remote_name.starts_with("ftp://") || remote_name.starts_with("file://") {
        remote_name.clone()
    } else {
        format!("ftp://{}", remote_name.trim_start_matches('/'))
    };
    let mut print_obj = json!({
        "command": "project_file",
        "sequence_id": sequence,
        "param": PLATE,
        "url": url,
        "subtask_name": remote_name,
        "project_id": "0",
        "profile_id": "0",
        "task_id": "0",
        "subtask_id": "0",
        "use_ams": req.use_ams,
        "timelapse": req.timelapse,
        "bed_leveling": req.bed_leveling,
        "flow_cali": false,
        "vibration_cali": false,
        "layer_inspect": false,
    });
    if req.use_ams {
        let tray = req.ams_tray.unwrap_or(0);
        print_obj["ams_mapping"] = json!([tray]);
    }
    let command = json!({ "print": print_obj });

    report(Update::Starting(remote_name.clone()))?;
    let start = Start {
        name: remote_name,
        sequence,
        deadline: Instant::now() + Duration::from_secs(60),
    };
    let status = match client.publish(&command) {
        Ok(()) => Status::default(),
        Err(e) => {
            report(Update::Reconnecting(format!(
                "Start delivery uncertain ({e:#}). Checking the printer..."
            )))?;
            let connection = reconnect(&printer, report)?;
            client = connection.0;
            connection.1
        }
    };
    follow(&printer, client, status, Some(start), req.detach, report)
}

fn prepare_project(req: &PrintRequest, report: &mut Report<'_>) -> Result<Project> {
    if req.files.len() == 1 {
        let path = &req.files[0];
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("gcode" | "gco" | "g") => {
                report(Update::Packaging)?;
                return Project::wrap(path);
            }
            Some("3mf") => {
                if matches!(inspect_3mf(path)?, ThreeMfContent::Toolpath(_)) {
                    report(Update::Packaging)?;
                    return Project::wrap(path);
                }
            }
            _ => {}
        }
    }

    report(Update::Slicing(req.label.clone()))?;
    let (project, exec) = slice_to_project(&req.files, &req.slice)?;
    let s = &exec.output.summary;
    eprintln!(
        "Sliced {} -> {} layers, {:.1} g {}, est. {}",
        s.object_names.join(", "),
        s.layer_count,
        s.filament_g,
        s.filament_type,
        s.estimated_time
    );
    Ok(project)
}

fn snapshot(printer: &Printer) -> Result<(MqttClient, Status)> {
    let mut client = MqttClient::connect(printer)?;
    client.publish(&json!({"pushing": {"command": "pushall", "sequence_id": "0"}}))?;
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut status = Status::default();
    while Instant::now() < deadline {
        if let Some(report) = client.report()? {
            let print = &report["print"];
            if print["command"] == "push_status" {
                status.update(print);
                if !status.state.is_empty()
                    && (status.state == "IDLE"
                        || !status.job().is_empty()
                        || print.get("subtask_name").is_some()
                        || print.get("gcode_file").is_some()
                        || print["msg"] == 0)
                {
                    return Ok((client, status));
                }
            }
        }
    }
    bail!(
        "printer sent no current state; check the serial in {} and the printer's LAN settings",
        printer.settings_path.display()
    )
}

fn reconnect(printer: &Printer, report: &mut Report<'_>) -> Result<(MqttClient, Status)> {
    for attempt in 1..=3 {
        std::thread::sleep(Duration::from_secs(attempt));
        match snapshot(printer) {
            Ok(connection) => {
                report(Update::Reconnected)?;
                return Ok(connection);
            }
            Err(e) if attempt < 3 => {
                report(Update::Reconnecting(format!("Could not reattach: {e:#}")))?;
            }
            Err(e) => return Err(e.context("lost contact; print outcome unknown")),
        }
    }
    unreachable!()
}

struct Start {
    name: String,
    sequence: String,
    deadline: Instant,
}

impl Start {
    fn check_reply(&self, print: &Value) -> Result<()> {
        let sequence = &print["sequence_id"];
        let ours = sequence == &self.sequence
            || sequence
                .as_u64()
                .is_some_and(|id| id.to_string() == self.sequence);
        if ours
            && print["command"] == "project_file"
            && let Some(result) = print["result"].as_str()
        {
            ensure!(
                result.eq_ignore_ascii_case("success"),
                "printer rejected {}: {result} ({})",
                self.name,
                print["reason"]
            );
        }
        Ok(())
    }
}

fn follow(
    printer: &Printer,
    mut client: MqttClient,
    mut status: Status,
    start: Option<Start>,
    detach_on_start: bool,
    report: &mut Report<'_>,
) -> Result<()> {
    let mut expected = start
        .as_ref()
        .map(|s| s.name.clone())
        .unwrap_or_else(|| status.job().to_owned());
    let mut attached = start.is_none();
    let mut last_status = None;
    loop {
        if !attached && status.matches(&expected) && (status.active() || status.terminal()) {
            attached = true;
        }
        if attached && !status.state.is_empty() {
            if expected.is_empty() {
                expected = status.job().to_owned();
            }
            if !expected.is_empty() && !status.job().is_empty() && !status.matches(&expected) {
                bail!(
                    "printer switched to {}; outcome of {expected} unknown",
                    status.job()
                );
            }
            if last_status.as_ref() != Some(&status) {
                report(Update::Status(status.clone()))?;
                last_status = Some(status.clone());
            }
            if detach_on_start {
                return Ok(());
            }
            match status.state.as_str() {
                "FINISH" => return Ok(()),
                "FAILED" => bail!("printer reported a failed job"),
                "IDLE" => bail!("printer became idle without reporting a terminal job state"),
                _ => (),
            }
        }
        if let Some(s) = &start {
            ensure!(
                attached || Instant::now() < s.deadline,
                "printer did not confirm {} started; outcome unknown. Check the printer or run atom_slicer watch",
                s.name
            );
        }
        match client.report() {
            Ok(Some(report)) => {
                let print = &report["print"];
                if print["command"] == "push_status" {
                    status.update(print);
                } else if let Some(s) = &start {
                    s.check_reply(print)?;
                }
            }
            Ok(None) => (),
            Err(e) => {
                report(Update::Reconnecting(format!(
                    "Lost the report connection ({e:#}). Reattaching..."
                )))?;
                (client, status) = reconnect(printer, report)?;
                if attached {
                    ensure!(
                        status.matches(&expected),
                        "could not identify {expected} after reconnect; printer reports {status}; outcome unknown"
                    );
                }
            }
        }
    }
}
