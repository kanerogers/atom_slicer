use std::fs;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, Result, bail, ensure};
use clap::{Subcommand, ValueEnum};
use printer::{
    ControlAction, Printer, TelemetrySnapshot, capture_frame, send_control, snapshot_full,
};

use crate::theme::{ATOM_GLYPH, format_bytes};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ToggleArg {
    On,
    Off,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum SpeedArg {
    Silent,
    Standard,
    Sport,
    Ludicrous,
}

impl SpeedArg {
    pub fn level(self) -> u8 {
        match self {
            Self::Silent => 1,
            Self::Standard => 2,
            Self::Sport => 3,
            Self::Ludicrous => 4,
        }
    }
}

#[derive(Subcommand, Debug)]
pub enum AmsCommand {
    /// Show loaded AMS trays and external spool status
    Status {
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Load filament from an AMS tray (0..=15) or external spool (254)
    Load {
        #[arg(value_name = "TRAY")]
        tray: u8,
    },
    /// Unload the currently active filament
    Unload,
}

pub fn run_status(as_json: bool) -> Result<ExitCode> {
    let printer = Printer::configured()?;
    let snap = snapshot_full(&printer)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&snap)?);
    } else {
        print_status(&snap);
    }
    Ok(ExitCode::SUCCESS)
}

pub fn run_camera(out_path: &Path) -> Result<ExitCode> {
    let printer = Printer::configured()?;
    let jpeg = capture_frame(&printer)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, &jpeg).with_context(|| format!("write {}", out_path.display()))?;
    println!(
        "{ATOM_GLYPH} Saved P1S camera frame -> {} ({})",
        out_path.display(),
        format_bytes(jpeg.len() as u64)
    );
    Ok(ExitCode::SUCCESS)
}

pub fn run_control(action: ControlAction) -> Result<ExitCode> {
    let printer = Printer::configured()?;
    let label = send_control(&printer, action)?;
    println!("{ATOM_GLYPH} {label}");
    Ok(ExitCode::SUCCESS)
}

pub fn run_temp(nozzle: Option<u16>, bed: Option<u16>) -> Result<ExitCode> {
    ensure!(
        nozzle.is_some() || bed.is_some(),
        "specify --nozzle <C> and/or --bed <C>"
    );
    let printer = Printer::configured()?;
    if let Some(t) = nozzle {
        let label = send_control(&printer, ControlAction::SetNozzleTemp { temp: t })?;
        println!("{ATOM_GLYPH} {label}");
    }
    if let Some(t) = bed {
        let label = send_control(&printer, ControlAction::SetBedTemp { temp: t })?;
        println!("{ATOM_GLYPH} {label}");
    }
    Ok(ExitCode::SUCCESS)
}

pub fn run_ams(cmd: Option<AmsCommand>) -> Result<ExitCode> {
    match cmd.unwrap_or(AmsCommand::Status { json: false }) {
        AmsCommand::Status { json } => {
            let printer = Printer::configured()?;
            let snap = snapshot_full(&printer)?;
            if json {
                let payload = serde_json::json!({
                    "active_tray": snap.active_tray,
                    "ams_units": snap.ams_units,
                    "external_spool": snap.external_spool,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                print_ams(&snap);
            }
            Ok(ExitCode::SUCCESS)
        }
        AmsCommand::Load { tray } => run_control(ControlAction::LoadFilament { tray }),
        AmsCommand::Unload => run_control(ControlAction::UnloadFilament),
    }
}

pub fn run_raw_gcode(parts: Vec<String>) -> Result<ExitCode> {
    let gcode = parts.join(" ");
    if gcode.trim().is_empty() {
        bail!("provide a G-code line to send (e.g. `atom_slicer gcode \"G28\"`)");
    }
    run_control(ControlAction::RawGcode { gcode })
}

fn print_status(s: &TelemetrySnapshot) {
    println!(
        "{ATOM_GLYPH} Bambu Lab P1S  ·  {} ({})",
        s.state, s.stage_name
    );
    if !s.job.is_empty() {
        let pct = s.percent.map(|p| format!("{p}%")).unwrap_or_default();
        let layer = match (s.layer, s.layers) {
            (Some(l), Some(t)) => format!("layer {l}/{t}"),
            (Some(l), None) => format!("layer {l}"),
            _ => String::new(),
        };
        let rem = s
            .remaining_min
            .filter(|&m| m > 0)
            .map(|m| format!("{m} min left"))
            .unwrap_or_default();
        let details: Vec<&str> = [pct.as_str(), layer.as_str(), rem.as_str()]
            .into_iter()
            .filter(|v| !v.is_empty())
            .collect();
        if details.is_empty() {
            println!("  Job:         {}", s.job);
        } else {
            println!("  Job:         {}  ·  {}", s.job, details.join("  ·  "));
        }
    }
    println!(
        "  Temps:       Nozzle {} / {}  ·  Bed {} / {}{}",
        fmt_temp(s.nozzle_temp),
        fmt_temp(s.nozzle_target),
        fmt_temp(s.bed_temp),
        fmt_temp(s.bed_target),
        s.chamber_temp
            .map(|c| format!("  ·  Chamber {c:.1}°C"))
            .unwrap_or_default()
    );
    println!(
        "  Fans:        Part {}  ·  Aux {}  ·  Chamber {}",
        fmt_pct(s.part_fan),
        fmt_pct(s.aux_fan),
        fmt_pct(s.chamber_fan)
    );
    let light = match s.chamber_light {
        Some(true) => "ON",
        Some(false) => "OFF",
        None => "—",
    };
    let speed = match (s.speed_mag, s.speed_name.as_str()) {
        (Some(mag), name) => format!("{name} ({mag}%)"),
        (None, name) => name.to_owned(),
    };
    let nozzle = match (&s.nozzle_diameter, &s.nozzle_type) {
        (Some(d), Some(t)) => format!("{d} mm {t}"),
        (Some(d), None) => format!("{d} mm"),
        _ => "—".into(),
    };
    println!("  Hardware:    Nozzle {nozzle}  ·  Speed {speed}  ·  Light {light}");
    let wifi = s
        .wifi_dbm
        .map(|d| format!("{d} dBm"))
        .unwrap_or_else(|| "—".into());
    let sd = match s.sdcard {
        Some(true) => "mounted",
        Some(false) => "missing",
        None => "—",
    };
    println!("  System:      Wi-Fi {wifi}  ·  SD card {sd}");

    if !s.ams_units.is_empty() || s.external_spool.is_some() {
        print_ams_compact(s);
    }
    if !s.hms.is_empty() {
        let codes: Vec<&str> = s.hms.iter().map(|h| h.label.as_str()).collect();
        println!("  HMS alerts:  {}", codes.join(", "));
    }
    if let Some(err) = s.print_error.filter(|&e| e != 0) {
        println!("  Print error: {err:#010x}");
    }
}

fn print_ams(s: &TelemetrySnapshot) {
    println!("{ATOM_GLYPH} Bambu Lab P1S / AMS");
    if s.ams_units.is_empty() && s.external_spool.is_none() {
        println!("  No AMS units or external spool metadata reported.");
        return;
    }
    print_ams_compact(s);
}

fn print_ams_compact(s: &TelemetrySnapshot) {
    for unit in &s.ams_units {
        let env = match (unit.humidity, unit.temp) {
            (Some(h), Some(t)) => format!(" (humidity {h}/5, {t:.1}°C)"),
            (Some(h), None) => format!(" (humidity {h}/5)"),
            _ => String::new(),
        };
        println!("  AMS #{}{env}:", unit.id);
        for t in &unit.trays {
            let marker = if t.active { "*" } else { " " };
            let mat = if t.material.is_empty() {
                "empty"
            } else {
                &t.material
            };
            let rem = t
                .remain
                .filter(|&r| r >= 0)
                .map(|r| format!(" ({r}%)"))
                .unwrap_or_default();
            println!("   {marker} Tray {:>2}: {:<10} {}{rem}", t.id, mat, t.color);
        }
    }
    if let Some(ext) = &s.external_spool {
        let marker = if ext.active { "*" } else { " " };
        println!("  {marker} External:  {:<10} {}", ext.material, ext.color);
    }
}

fn fmt_temp(v: Option<f32>) -> String {
    v.map(|t| format!("{t:.1}°C")).unwrap_or_else(|| "—".into())
}

fn fmt_pct(v: Option<u8>) -> String {
    v.map(|p| format!("{p}%")).unwrap_or_else(|| "—".into())
}
