mod cmd;
mod preview;
mod theme;
mod tui;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::{Parser, Subcommand};
use printer::ControlAction;
use render::ViewPreset;

use cmd::device::{AmsCommand, SpeedArg, ToggleArg};
use cmd::files::FilesCommand;
use cmd::print::{PrintCommandArgs, PrintRequest};
use cmd::profiles::ProfilesCommand;
use cmd::slice::SliceCommandArgs;

#[derive(Parser)]
#[command(
    version,
    about = "All-in-one Rust + Vulkan slicer, 3D viewer, and LAN controller for the Bambu Lab P1S"
)]
#[command(
    after_help = "Set ip, serial, and access_code in ~/.config/atom_slicer/settings.yml (or $XDG_CONFIG_HOME/atom_slicer/settings.yml). Ctrl-C detaches from a followed print."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Slice .stl or .3mf models into Bambu Lab P1S G-code / .gcode.3mf (Vulkan compute accelerated)
    Slice(Box<SliceCommandArgs>),
    /// Open a 3D Vulkan preview window (or render --png) for .stl, .gcode, or sliced/unsliced .3mf
    Preview {
        /// STL mesh (.stl), G-code (.gcode), or sliced/unsliced .3mf
        #[arg(value_name = "FILE")]
        file: PathBuf,
        /// Initial camera angle
        #[arg(long, value_enum, default_value_t = ViewPreset::Iso)]
        view: ViewPreset,
        /// Print file metrics without opening the 3D window
        #[arg(long)]
        summary: bool,
        /// Render an offscreen Vulkan PNG instead of opening a window
        #[arg(long, value_name = "OUT.png")]
        png: Option<PathBuf>,
        /// Image width for --png output
        #[arg(long, default_value_t = 1280)]
        width: u32,
        /// Image height for --png output
        #[arg(long, default_value_t = 960)]
        height: u32,
    },
    /// Slice (if needed), upload via FTPS, start, and follow a P1S print job
    Print(Box<PrintCommandArgs>),
    /// Follow the currently active P1S print job
    Watch,
    /// Query live P1S status (temps, progress, layer, fans, AMS, HMS, Wi-Fi, SD)
    Status {
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Capture a live JPEG snapshot from the P1S chamber camera
    Camera {
        /// Output JPEG path
        #[arg(value_name = "OUT.jpg")]
        out: PathBuf,
    },
    /// Pause the active print job
    Pause,
    /// Resume a paused print job
    Resume,
    /// Abort/stop the active print job
    Stop,
    /// Toggle the P1S chamber LED light
    Light {
        #[arg(value_enum)]
        state: ToggleArg,
    },
    /// Set the P1S print speed profile
    Speed {
        #[arg(value_enum)]
        profile: SpeedArg,
    },
    /// Set nozzle and/or bed target temperatures (°C)
    Temp {
        /// Nozzle target temperature in °C (0..=300)
        #[arg(long)]
        nozzle: Option<u16>,
        /// Bed target temperature in °C (0..=100)
        #[arg(long)]
        bed: Option<u16>,
    },
    /// Set part, auxiliary, and/or chamber fan speeds (0..100%)
    Fan {
        /// Part cooling fan percentage (0..100)
        #[arg(long)]
        part: Option<u8>,
        /// Auxiliary part-cooling fan percentage (0..100)
        #[arg(long)]
        aux: Option<u8>,
        /// Chamber exhaust fan percentage (0..100)
        #[arg(long)]
        chamber: Option<u8>,
    },
    /// Home XYZ axes (G28)
    Home,
    /// Send a raw G-code line to the P1S over LAN MQTT
    Gcode {
        /// G-code line tokens
        #[arg(required = true, trailing_var_arg = true)]
        command: Vec<String>,
    },
    /// Inspect AMS trays or load/unload filament
    Ams {
        #[command(subcommand)]
        command: Option<AmsCommand>,
    },
    /// Manage and start files on the P1S microSD card over FTPS
    Files {
        #[command(subcommand)]
        command: FilesCommand,
    },
    /// Inspect built-in Bambu Lab P1S machine, process, and filament presets
    Profiles {
        #[command(subcommand)]
        command: Option<ProfilesCommand>,
    },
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

fn run() -> Result<ExitCode> {
    match Cli::parse().command {
        Command::Slice(args) => cmd::slice::run(*args),
        Command::Preview {
            file,
            view,
            summary,
            png,
            width,
            height,
        } => preview::run(&file, view, summary, png.as_deref(), width, height),
        Command::Print(args) => {
            let req = PrintRequest::from_args(*args)?;
            cmd::print::run_interactive_or_text(Some(req))
        }
        Command::Watch => cmd::print::run_interactive_or_text(None),
        Command::Status { json } => cmd::device::run_status(json),
        Command::Camera { out } => cmd::device::run_camera(&out),
        Command::Pause => cmd::device::run_control(ControlAction::Pause),
        Command::Resume => cmd::device::run_control(ControlAction::Resume),
        Command::Stop => cmd::device::run_control(ControlAction::Stop),
        Command::Light { state } => cmd::device::run_control(ControlAction::Light {
            on: matches!(state, ToggleArg::On),
        }),
        Command::Speed { profile } => cmd::device::run_control(ControlAction::Speed {
            level: profile.level(),
        }),
        Command::Temp { nozzle, bed } => cmd::device::run_temp(nozzle, bed),
        Command::Fan { part, aux, chamber } => {
            cmd::device::run_control(ControlAction::SetFan { part, aux, chamber })
        }
        Command::Home => cmd::device::run_control(ControlAction::Home),
        Command::Gcode { command } => cmd::device::run_raw_gcode(command),
        Command::Ams { command } => cmd::device::run_ams(command),
        Command::Files { command } => cmd::files::run(command),
        Command::Profiles { command } => cmd::profiles::run(command),
        Command::Serve {
            bind,
            tls_bind,
            public_bind,
        } => {
            web::run(bind, tls_bind, public_bind)?;
            Ok(ExitCode::SUCCESS)
        }
    }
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
