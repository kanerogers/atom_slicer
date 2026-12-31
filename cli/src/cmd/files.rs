use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::Subcommand;
use printer::{Printer, ftps};

use crate::cmd::print::{PrintRequest, run_interactive_or_text};
use crate::theme::{ATOM_GLYPH, format_bytes};

#[derive(Subcommand, Debug)]
pub enum FilesCommand {
    /// List files on the P1S microSD card
    Ls {
        /// Remote directory (default: root)
        dir: Option<String>,
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Upload a local file to the P1S microSD card via FTPS
    Upload {
        /// Local file path
        local: PathBuf,
        /// Remote filename on the SD card (defaults to local filename)
        remote: Option<String>,
    },
    /// Download a file from the P1S microSD card via FTPS
    Download {
        /// Remote filename or path on the SD card
        remote: String,
        /// Local destination path
        local: PathBuf,
    },
    /// Delete a file on the P1S microSD card
    Rm {
        /// Remote filename or path to delete
        remote: String,
    },
    /// Start printing a .gcode.3mf file already stored on the P1S microSD card
    Print {
        /// Remote filename on the SD card
        remote: String,
        /// Skip automatic bed leveling before printing
        #[arg(long)]
        no_bed_leveling: bool,
        /// Enable camera timelapse recording
        #[arg(long)]
        timelapse: bool,
        /// Print using AMS instead of the external spool
        #[arg(long)]
        ams: bool,
        /// Select AMS tray index (0..=15); implies --ams
        #[arg(long, value_name = "TRAY")]
        ams_tray: Option<u8>,
        /// Return immediately after the printer confirms the job started
        #[arg(long)]
        detach: bool,
    },
}

pub fn run(cmd: FilesCommand) -> Result<ExitCode> {
    match cmd {
        FilesCommand::Ls { dir, json } => {
            let printer = Printer::configured()?;
            let entries = ftps::list_dir(&printer, dir.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else {
                let target = dir.as_deref().unwrap_or("/");
                println!(
                    "{ATOM_GLYPH} P1S SD Card ({target}) — {} entries",
                    entries.len()
                );
                for e in &entries {
                    if e.is_dir {
                        println!("  [dir]      {}/", e.name);
                    } else {
                        let sz = e.size.map(format_bytes).unwrap_or_else(|| "—".into());
                        println!("  {:>10}  {}", sz, e.name);
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        FilesCommand::Upload { local, remote } => {
            let printer = Printer::configured()?;
            let remote_name = remote.unwrap_or_else(|| {
                local
                    .file_name()
                    .unwrap_or(local.as_os_str())
                    .to_string_lossy()
                    .into_owned()
            });
            eprintln!("Uploading {} -> {}...", local.display(), remote_name);
            ftps::upload_path(&printer, &local, &remote_name, |_, _| Ok(()))?;
            let size = fs::metadata(&local).map(|m| m.len()).unwrap_or(0);
            println!(
                "{ATOM_GLYPH} Uploaded {} ({})",
                remote_name,
                format_bytes(size)
            );
            Ok(ExitCode::SUCCESS)
        }
        FilesCommand::Download { remote, local } => {
            let printer = Printer::configured()?;
            eprintln!("Downloading {remote}...");
            let tmp = ftps::download(&printer, &remote, 256 * 1024 * 1024, |_, _| {})?;
            if let Some(parent) = local.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::copy(tmp.path(), &local)
                .with_context(|| format!("write downloaded file to {}", local.display()))?;
            let size = fs::metadata(&local).map(|m| m.len()).unwrap_or(0);
            println!(
                "{ATOM_GLYPH} Downloaded {} -> {} ({})",
                remote,
                local.display(),
                format_bytes(size)
            );
            Ok(ExitCode::SUCCESS)
        }
        FilesCommand::Rm { remote } => {
            let printer = Printer::configured()?;
            ftps::delete(&printer, &remote)?;
            println!("{ATOM_GLYPH} Deleted {remote}");
            Ok(ExitCode::SUCCESS)
        }
        FilesCommand::Print {
            remote,
            no_bed_leveling,
            timelapse,
            ams,
            ams_tray,
            detach,
        } => {
            let req = PrintRequest::from_remote(
                remote,
                !no_bed_leveling,
                timelapse,
                ams,
                ams_tray,
                detach,
            )?;
            run_interactive_or_text(Some(req))
        }
    }
}
