use std::process::ExitCode;

use anyhow::{Result, bail};
use clap::Subcommand;
use profile::{BedPlate, FilamentProfile, MachineProfile, ProcessProfile};
use serde_json::json;

use crate::theme::ATOM_GLYPH;

#[derive(Subcommand, Debug)]
pub enum ProfilesCommand {
    /// List all built-in P1S nozzle, process, filament, and bed plate presets
    List {
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Show detailed parameters for a named process or filament preset
    Show {
        /// Preset name (e.g. pla, petg-hf, 0.20mm-standard, 0.16mm-hq, 0.4)
        name: String,
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
}

pub fn run(cmd: Option<ProfilesCommand>) -> Result<ExitCode> {
    match cmd.unwrap_or(ProfilesCommand::List { json: false }) {
        ProfilesCommand::List { json: as_json } => {
            let nozzles = [0.2f32, 0.4, 0.6, 0.8];
            let plates = ["textured-pei", "smooth-pei", "cool", "engineering"];
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "machine": "Bambu Lab P1S",
                        "nozzles_mm": nozzles,
                        "plates": plates,
                        "processes": ProcessProfile::list_names(),
                        "filaments": FilamentProfile::list_names(),
                    }))?
                );
            } else {
                println!("{ATOM_GLYPH} Built-in Bambu Lab P1S Profiles");
                println!("  Nozzles:    0.2, 0.4 (default), 0.6, 0.8 mm");
                println!("  Plates:     {}", plates.join(", "));
                println!("  Processes:");
                for id in ProcessProfile::list_names() {
                    let p = ProcessProfile::by_name(id)?;
                    println!(
                        "    {:<20} {:.2} mm  ·  {} walls  ·  {:.0}% {:?}  ·  outer {:.0} mm/s",
                        id,
                        p.layer_height_mm,
                        p.wall_loops,
                        p.sparse_infill_density * 100.0,
                        p.sparse_infill_pattern,
                        p.outer_wall_speed
                    );
                }
                println!("  Filaments:");
                for id in FilamentProfile::list_names() {
                    let f = FilamentProfile::by_name(id)?;
                    println!(
                        "    {:<14} {:<6} nozzle {}°C (1st {}°C)  ·  PEI {}°C  ·  aux {}%  ·  MVS {:.0} mm³/s",
                        id,
                        f.material,
                        f.nozzle_temp,
                        f.nozzle_temp_initial,
                        f.plate_temp(BedPlate::TexturedPei),
                        f.aux_fan_speed,
                        f.max_volumetric_speed
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        ProfilesCommand::Show {
            name,
            json: as_json,
        } => {
            if let Ok(f) = FilamentProfile::by_name(&name) {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&f)?);
                } else {
                    println!("{ATOM_GLYPH} Filament: {} ({})", f.name, f.material);
                    println!(
                        "  Nozzle:      {}°C (first layer {}°C)",
                        f.nozzle_temp, f.nozzle_temp_initial
                    );
                    println!(
                        "  Plates:      Textured PEI {}°C · Smooth {}°C · Cool {}°C · Eng {}°C",
                        f.textured_plate_temp,
                        f.hot_plate_temp,
                        f.cool_plate_temp,
                        f.eng_plate_temp
                    );
                    println!(
                        "  Cooling:     Part {}–{}% (off first {} layers) · Aux {}% · Chamber {}%",
                        f.fan_min_speed,
                        f.fan_max_speed,
                        f.close_fan_first_layers,
                        f.aux_fan_speed,
                        f.chamber_fan_speed
                    );
                    println!(
                        "  Flow:        ratio {:.2} · MVS {:.1} mm³/s · density {:.2} g/cm³ · PA k={:.3}",
                        f.flow_ratio, f.max_volumetric_speed, f.density_g_cm3, f.pressure_advance_k
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            if let Ok(p) = ProcessProfile::by_name(&name) {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&p)?);
                } else {
                    println!("{ATOM_GLYPH} Process: {}", p.name);
                    println!(
                        "  Layers:      {:.2} mm (initial {:.2} mm)",
                        p.layer_height_mm, p.initial_layer_height_mm
                    );
                    println!(
                        "  Widths:      outer {:.2} · inner {:.2} · infill {:.2} · top {:.2} · 1st {:.2} mm",
                        p.outer_wall_width_mm,
                        p.inner_wall_width_mm,
                        p.sparse_infill_width_mm,
                        p.top_surface_width_mm,
                        p.initial_layer_width_mm
                    );
                    println!(
                        "  Shells:      {} walls · {} top · {} bottom · {:.0}% {:?}",
                        p.wall_loops,
                        p.top_shell_layers,
                        p.bottom_shell_layers,
                        p.sparse_infill_density * 100.0,
                        p.sparse_infill_pattern
                    );
                    println!(
                        "  Speeds:      outer {:.0} · inner {:.0} · infill {:.0} · top {:.0} · 1st {:.0} · travel {:.0} mm/s",
                        p.outer_wall_speed,
                        p.inner_wall_speed,
                        p.sparse_infill_speed,
                        p.top_surface_speed,
                        p.initial_layer_speed,
                        p.travel_speed
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            if let Ok(d) = name.trim_end_matches("mm").parse::<f32>()
                && let Ok(m) = MachineProfile::p1s(d)
            {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&m)?);
                } else {
                    println!("{ATOM_GLYPH} Machine: {}", m.name);
                    println!(
                        "  Volume:      {:.0} × {:.0} × {:.0} mm  (nozzle {:.1} mm)",
                        m.bed_size_x, m.bed_size_y, m.bed_size_z, m.nozzle_diameter_mm
                    );
                    println!(
                        "  Retraction:  {:.1} mm @ {:.0} mm/s · Z-hop {:.2} mm · wipe {:.1} mm",
                        m.retraction_length_mm,
                        m.retraction_speed_mms,
                        m.z_hop_mm,
                        m.wipe_distance_mm
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            bail!(
                "unknown preset `{name}` — run `atom_slicer profiles list` to view available presets"
            )
        }
    }
}
