mod ftps;
mod lan;
mod mqtt;
mod project;
mod status;
mod studio;

use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use lan::Printer;
use mqtt::Client;
use project::Project;
use status::Status;

const USAGE: &str = "hackerprinter print <file.gcode>    Upload, start and follow a P1S job
hackerprinter watch                 Follow the current job

Uses the P1S selected in Bambu Studio. Ctrl-C detaches from the printer.";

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
    bail!("printer sent no current state; check the serial number and LAN settings")
}

fn reconnect(printer: &Printer) -> Result<(Client, Status)> {
    for attempt in 1..=3 {
        std::thread::sleep(Duration::from_secs(attempt));
        match snapshot(printer) {
            Ok(connection) => return Ok(connection),
            Err(e) if attempt < 3 => eprintln!("Could not reattach: {e:#}"),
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
) -> Result<()> {
    let mut expected = start
        .as_ref()
        .map(|s| s.name.clone())
        .unwrap_or_else(|| status.job().to_owned());
    let mut attached = start.is_none();
    let mut last_line = String::new();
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
            let line = status.to_string();
            if line != last_line {
                println!("{line}");
                last_line = line;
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
                "printer did not confirm {} started; outcome unknown. Check the printer or run hackerprinter watch",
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
                eprintln!("Lost the report connection ({e:#}). Reattaching...");
                (client, status) = reconnect(printer)?;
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

fn print_job(path: &Path) -> Result<()> {
    let mut project = Project::wrap(path)?;
    let printer = Printer::configured()?;
    let (_, before) = snapshot(&printer)?;
    ensure!(before.available(), "printer busy: {before}");
    eprintln!("Uploading {}", project.name);
    ftps::upload(&printer, &mut project).context("upload failed before print start")?;
    drop(project.file);

    // A long transfer can outlive both our first snapshot and an MQTT
    // keepalive. Subscribe again and check availability just before starting.
    let (mut client, current) = snapshot(&printer)?;
    ensure!(
        current.available(),
        "file uploaded, but printer is now busy: {current}"
    );
    let mut random = [0; 4];
    openssl::rand::rand_bytes(&mut random)?;
    let sequence = (1 + u32::from_be_bytes(random) % 2_000_000_000).to_string();
    let command = json!({"print": {
        "command": "project_file", "sequence_id": sequence, "param": project::PLATE,
        "url": format!("ftp://{}", project.name), "subtask_name": project.name,
        "project_id": "0", "profile_id": "0", "task_id": "0", "subtask_id": "0",
        "use_ams": false, "timelapse": false, "bed_leveling": true,
        "flow_cali": false, "vibration_cali": false, "layer_inspect": false,
    }});
    eprintln!("Starting {}", project.name);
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
            eprintln!("Start delivery uncertain ({e:#}). Checking the printer...");
            let connection = reconnect(&printer)?;
            client = connection.0;
            connection.1
        }
    };
    follow(&printer, client, status, Some(start))
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        [cmd, file] if cmd == "print" => print_job(Path::new(file)),
        [cmd] if cmd == "watch" => {
            let printer = Printer::configured()?;
            let (client, status) = snapshot(&printer)?;
            if status.state == "IDLE" {
                println!("IDLE");
                return Ok(());
            }
            follow(&printer, client, status, None)
        }
        _ => bail!("{USAGE}"),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e:#}");
            ExitCode::FAILURE
        }
    }
}
