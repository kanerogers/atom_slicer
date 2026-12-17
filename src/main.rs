mod camera;
mod ftps;
mod gcode;
mod geom;
mod job_analyzer;
mod lan;
mod mqtt;
mod preview;
mod project;
mod status;
mod stl;
mod telemetry;
mod theme;
mod tui;
mod viewer;
mod web;

use std::env;
use std::io::{self, IsTerminal};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use lan::Printer;
use mqtt::Client;
use project::Project;
use status::Status;
use viewer::ViewPreset;

#[derive(Parser)]
#[command(
    version,
    about = "Conjure atoms from bytes — preview models, send G-code to your Bambu Lab P1S, and follow jobs"
)]
#[command(
    after_help = "Set ip, serial, and access_code in ~/.config/atom_slicer/settings.yml (or $XDG_CONFIG_HOME/atom_slicer/settings.yml). Ctrl-C detaches from the printer."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Open a 3D GPU preview window for an STL mesh, G-code toolpath, or sliced 3MF
    Preview {
        /// STL mesh (.stl), G-code (.gcode), or sliced .3mf
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Initial camera angle
        #[arg(long, value_enum, default_value_t = ViewPreset::Iso)]
        view: ViewPreset,
        /// Print file metrics without opening the 3D window
        #[arg(long)]
        summary: bool,
    },
    /// Upload, start, and follow a P1S job
    Print {
        /// G-code already sliced for the P1S
        #[arg(value_name = "file.gcode")]
        file: PathBuf,
    },
    /// Follow the current job
    Watch,
    /// Run the persistent mobile HUD web daemon (live video + telemetry)
    #[command(alias = "daemon")]
    Serve {
        /// Address and port to bind the LAN HTTP server to
        #[arg(long, default_value = "0.0.0.0:7842")]
        bind: SocketAddr,
        /// Address and port to bind the LAN HTTPS (WebGPU secure context) server to
        #[arg(long, default_value = "0.0.0.0:7443")]
        tls_bind: Option<SocketAddr>,
        /// Address and port to bind the strict read-only public tunnel upstream to
        #[arg(long, default_value = "127.0.0.1:7843")]
        public_bind: Option<SocketAddr>,
    },
}

enum Update {
    Packaging,
    Connecting,
    Uploading(String),
    Transfer { sent: u64, total: u64 },
    Starting(String),
    Reconnecting(String),
    Reconnected,
    Status(Status),
}

type Report<'a> = dyn FnMut(Update) -> Result<()> + 'a;

fn snapshot(printer: &Printer) -> Result<(Client, Status)> {
    let mut client = Client::connect(printer)?;
    client.publish(&json!({"pushing": {"command": "pushall", "sequence_id": "0"}}))?;
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut status = Status::default();
    while Instant::now() < deadline {
        if let Some(report) = client.report()? {
            let print = &report["print"];
            if print["command"] == "push_status" {
                status.update(print);
                // A delta can arrive ahead of the requested snapshot. For
                // a job, collect its identity before returning the session.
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

fn reconnect(printer: &Printer, report: &mut Report<'_>) -> Result<(Client, Status)> {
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
    mut client: Client,
    mut status: Status,
    start: Option<Start>,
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
                // Only the new snapshot can identify what ran while we were
                // disconnected. A terminal state alone could be another job.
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

fn print_job(path: &Path, report: &mut Report<'_>) -> Result<()> {
    report(Update::Packaging)?;
    let mut project = Project::wrap(path)?;
    report(Update::Connecting)?;
    let printer = Printer::configured()?;
    let (_, before) = snapshot(&printer)?;
    ensure!(before.available(), "printer busy: {before}");
    report(Update::Uploading(project.name.clone()))?;
    ftps::upload(&printer, &mut project, |sent, total| {
        report(Update::Transfer { sent, total })
    })
    .context("upload failed before print start")?;
    drop(project.file);

    // A long transfer can outlive both our first snapshot and an MQTT
    // keepalive. Subscribe again and check availability just before starting.
    let (mut client, current) = snapshot(&printer)?;
    ensure!(
        current.available(),
        "file uploaded, but printer is now busy: {current}"
    );
    let sequence = (1 + getrandom::u32()? % 2_000_000_000).to_string();
    let command = json!({"print": {
        "command": "project_file", "sequence_id": sequence, "param": project::PLATE,
        "url": format!("ftp://{}", project.name), "subtask_name": project.name,
        "project_id": "0", "profile_id": "0", "task_id": "0", "subtask_id": "0",
        "use_ams": false, "timelapse": false, "bed_leveling": true,
        "flow_cali": false, "vibration_cali": false, "layer_inspect": false,
    }});
    report(Update::Starting(project.name.clone()))?;
    let start = Start {
        name: project.name,
        sequence,
        deadline: Instant::now() + Duration::from_secs(60),
    };
    // A failed write may already have reached the broker. From this point
    // onward our only recovery operation is to read the printer's state.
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
    follow(&printer, client, status, Some(start), report)
}

fn run_job(file: Option<&Path>, report: &mut Report<'_>) -> Result<()> {
    if let Some(path) = file {
        return print_job(path, report);
    }
    report(Update::Connecting)?;
    let printer = Printer::configured()?;
    let (client, status) = snapshot(&printer)?;
    if status.state == "IDLE" {
        return report(Update::Status(status));
    }
    follow(&printer, client, status, None, report)
}

fn run() -> Result<ExitCode> {
    let file = match Cli::parse().command {
        Command::Preview {
            file,
            view,
            summary,
        } => return preview::run(&file, view, summary),
        Command::Print { file } => Some(file),
        Command::Watch => None,
        Command::Serve {
            bind,
            tls_bind,
            public_bind,
        } => {
            web::run(bind, tls_bind, public_bind)?;
            return Ok(ExitCode::SUCCESS);
        }
    };
    if io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && io::stderr().is_terminal()
        && env::var_os("TERM").is_none_or(|term| term != "dumb")
    {
        return tui::run(file);
    }

    let mut last_line = String::new();
    run_job(file.as_deref(), &mut |update| {
        match update {
            Update::Uploading(name) => eprintln!("Uploading {name}"),
            Update::Starting(name) => eprintln!("Starting {name}"),
            Update::Reconnecting(message) => eprintln!("{message}"),
            Update::Status(status) => {
                let line = if status.state == "IDLE" && file.is_none() && last_line.is_empty() {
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

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{e:#}");
            ExitCode::FAILURE
        }
    }
}
