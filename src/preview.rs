use std::path::Path;
use std::process::ExitCode;

use anyhow::{Result, bail};

use crate::gcode::{FeatureKind, Toolpath};
use crate::stl::Mesh;
use crate::theme::{ATOM_GLYPH, format_bytes, format_count};
use crate::viewer::{self, ViewPreset};

pub enum PreviewContent {
    Mesh(Mesh),
    Toolpath(Toolpath),
}

pub struct PreviewFile {
    pub name: String,
    pub content: PreviewContent,
}

impl PreviewFile {
    pub fn load(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());

        let content = match ext.as_deref() {
            Some("stl") => PreviewContent::Mesh(Mesh::load(path)?),
            Some("gcode" | "gco" | "g") => PreviewContent::Toolpath(Toolpath::load_gcode(path)?),
            Some("3mf") => PreviewContent::Toolpath(Toolpath::load_3mf(path)?),
            Some(other) => bail!(
                "unsupported file type `.{other}` for preview (supported: .stl, .gcode, .3mf)"
            ),
            None => bail!("missing file extension (supported: .stl, .gcode, .3mf)"),
        };

        Ok(Self { name, content })
    }
}

pub fn run(path: &Path, view: ViewPreset, summary_only: bool) -> Result<ExitCode> {
    let file = PreviewFile::load(path)?;
    print_summary(&file, !summary_only);
    if !summary_only {
        viewer::run_window(file, view)?;
    }
    Ok(ExitCode::SUCCESS)
}

pub fn print_summary(file: &PreviewFile, show_controls: bool) {
    println!("{ATOM_GLYPH} atom_slicer / preview  ·  {}", file.name);
    match &file.content {
        PreviewContent::Mesh(mesh) => {
            let s = &mesh.stats;
            let dim = s.bounds.size();
            println!(
                "  Format:      {} ({})",
                s.format.label(),
                format_bytes(s.file_bytes)
            );
            if let Some(hdr) = &s.header {
                println!("  Header:      {hdr}");
            }
            println!(
                "  Geometry:    {} triangles  ·  {} vertices  ·  {} {}{}",
                format_count(s.triangle_count),
                format_count(s.unique_vertex_count),
                s.shells,
                if s.shells == 1 { "shell" } else { "shells" },
                if s.degenerate_count > 0 {
                    format!(" ({} degenerate skipped)", format_count(s.degenerate_count))
                } else {
                    String::new()
                }
            );
            println!(
                "  Dimensions:  {:.2} × {:.2} × {:.2} mm",
                dim.x, dim.y, dim.z
            );
            println!(
                "  Volume:      {:.2} cm³  (solid PLA ≈ {:.1} g)",
                s.volume_mm3 / 1000.0,
                s.solid_pla_grams()
            );
            println!("  Area:        {:.2} cm²", s.surface_area_mm2 / 100.0);
            let health = if s.is_watertight() {
                "watertight".to_owned()
            } else {
                format!(
                    "{} open edges, {} non-manifold edges",
                    s.boundary_edges, s.non_manifold_edges
                )
            };
            println!("  Mesh health: {health}");
            println!(
                "  Overhangs:   {:.1}% of surface > 45°",
                s.overhang_ratio * 100.0
            );
            println!(
                "  P1S 256³:    {}",
                if s.fits_p1s_raw {
                    "fits build volume as positioned"
                } else if s.fits_p1s_centered {
                    "fits build volume when centered on plate"
                } else {
                    "exceeds 256 × 256 × 256 mm build volume"
                }
            );
            if show_controls {
                println!(
                    "  Controls:    L-drag orbit · R/M-drag pan · scroll zoom · 1-4 views · m shade · s/[ ] cut · a play · space spin · p center · g plate · r reset · q quit"
                );
            }
        }
        PreviewContent::Toolpath(tp) => {
            let s = &tp.stats;
            let dim = s.bounds.size();
            let fmt = if let Some(entry) = &s.source_entry {
                format!("Sliced 3MF ({entry})")
            } else {
                "G-code".to_owned()
            };
            println!("  Format:      {fmt} ({})", format_bytes(s.file_bytes));
            if let Some(model) = &s.printer_model {
                println!("  Target:      {model}");
            }
            println!(
                "  Layers:      {}{}",
                format_count(s.layer_count),
                s.layer_height_mm
                    .map(|h| format!(" ({h:.2} mm layer height)"))
                    .unwrap_or_default()
            );
            println!(
                "  Dimensions:  {:.2} × {:.2} × {:.2} mm",
                dim.x, dim.y, dim.z
            );
            let (grams, exact) = s.display_filament_grams();
            println!(
                "  Filament:    {:.2} m  ({}{:.1} g)",
                s.filament_mm / 1000.0,
                if exact { "" } else { "≈" },
                grams
            );
            if let Some(time) = &s.estimated_time {
                println!("  Est. time:   {time}");
            }
            if s.nozzle_temp.is_some() || s.bed_temp.is_some() {
                println!(
                    "  Temps:       Nozzle {}  ·  Bed {}",
                    s.nozzle_temp
                        .map(|t| format!("{t}°C"))
                        .unwrap_or_else(|| "—".into()),
                    s.bed_temp
                        .map(|t| format!("{t}°C"))
                        .unwrap_or_else(|| "—".into()),
                );
            }
            println!(
                "  Moves:       {} extrusion  ·  {} travel  ·  {} retractions ({} lines)",
                format_count(s.extrusion_segments),
                format_count(s.travel_segments),
                format_count(s.retractions),
                format_count(s.line_count)
            );
            if s.has_feature_tags {
                let parts: Vec<String> = [
                    FeatureKind::OuterWall,
                    FeatureKind::InnerWall,
                    FeatureKind::Infill,
                    FeatureKind::TopBottom,
                    FeatureKind::Bridge,
                    FeatureKind::Support,
                    FeatureKind::SkirtBrim,
                ]
                .into_iter()
                .filter_map(|kind| {
                    let count = s.feature_counts[kind as usize];
                    (count > 0).then(|| format!("{} {}", kind.label(), format_count(count)))
                })
                .collect();
                if !parts.is_empty() {
                    println!("  Features:    {}", parts.join("  ·  "));
                }
            }
            println!(
                "  P1S 256³:    {}",
                if s.fits_p1s {
                    "inside 256 × 256 × 256 mm build volume"
                } else {
                    "exceeds 256 × 256 × 256 mm build volume"
                }
            );
            if show_controls {
                println!(
                    "  Controls:    L-drag orbit · R/M-drag pan · scroll zoom · 1-4 views · m color · [ ] layer · s solo · t travels · a play · space spin · g plate · r reset · q quit"
                );
            }
        }
    }
}
