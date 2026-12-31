use std::f32::consts::TAU;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use zip::ZipArchive;

use geom::{Bounds, P1S_BUILD_VOLUME, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FeatureKind {
    OuterWall = 0,
    InnerWall = 1,
    Infill = 2,
    TopBottom = 3,
    Support = 4,
    SkirtBrim = 5,
    Bridge = 6,
    Other = 7,
    Travel = 8,
}

impl FeatureKind {
    pub const COUNT: usize = 9;

    pub fn label(self) -> &'static str {
        match self {
            Self::OuterWall => "Outer wall",
            Self::InnerWall => "Inner wall",
            Self::Infill => "Infill",
            Self::TopBottom => "Top / bottom",
            Self::Support => "Support",
            Self::SkirtBrim => "Skirt / brim",
            Self::Bridge => "Bridge",
            Self::Other => "Extrusion",
            Self::Travel => "Travel",
        }
    }

    pub fn from_comment(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.contains("outer") || lower.contains("external") || lower == "wall-outer" {
            Self::OuterWall
        } else if lower.contains("inner") || lower.contains("perimeter") || lower == "wall-inner" {
            Self::InnerWall
        } else if lower.contains("bridge") || lower.contains("overhang") {
            Self::Bridge
        } else if lower.contains("top")
            || lower.contains("bottom")
            || lower.contains("solid")
            || lower.contains("ironing")
            || lower.contains("skin")
        {
            Self::TopBottom
        } else if lower.contains("infill") || lower.contains("fill") || lower.contains("gap") {
            Self::Infill
        } else if lower.contains("support") {
            Self::Support
        } else if lower.contains("skirt")
            || lower.contains("brim")
            || lower.contains("prime")
            || lower.contains("wipe")
        {
            Self::SkirtBrim
        } else {
            Self::Other
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub a: Vec3,
    pub b: Vec3,
    pub layer: u32,
    pub feature: FeatureKind,
    pub feedrate: f32,
    pub width_mm: f32,
}

#[derive(Clone, Debug)]
pub struct GcodeStats {
    pub file_bytes: u64,
    pub line_count: usize,
    pub layer_count: usize,
    pub extrusion_segments: usize,
    pub travel_segments: usize,
    pub retractions: usize,
    pub bounds: Bounds,
    pub filament_mm: f64,
    pub filament_g: Option<f64>,
    pub estimated_time: Option<String>,
    pub layer_height_mm: Option<f32>,
    pub nozzle_temp: Option<u32>,
    pub bed_temp: Option<u32>,
    pub min_feedrate: f32,
    pub max_feedrate: f32,
    pub has_feature_tags: bool,
    pub feature_counts: [usize; FeatureKind::COUNT],
    pub fits_p1s: bool,
    pub source_entry: Option<String>,
    pub printer_model: Option<String>,
}

impl GcodeStats {
    /// Filament grams from slicer header, or estimated from 1.75 mm PLA (1.24 g/cm³).
    pub fn display_filament_grams(&self) -> (f64, bool) {
        if let Some(g) = self.filament_g {
            (g, true)
        } else {
            let area_mm2 = std::f64::consts::PI * 0.875 * 0.875;
            let volume_cm3 = (self.filament_mm * area_mm2) / 1000.0;
            (volume_cm3 * 1.24, false)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Toolpath {
    pub segments: Vec<Segment>,
    pub layer_z: Vec<f32>,
    pub stats: GcodeStats,
}

impl Toolpath {
    pub fn load_gcode(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_bytes = file.metadata()?.len();
        ensure!(file_bytes > 0, "G-code file is empty");
        Self::parse_reader(BufReader::new(file), file_bytes, None)
            .with_context(|| format!("parse G-code {}", path.display()))
    }

    pub fn load_3mf(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_bytes = file.metadata()?.len();
        let mut archive =
            ZipArchive::new(file).with_context(|| format!("open 3MF {}", path.display()))?;
        let entry_name = find_gcode_entry(&mut archive).with_context(|| {
            format!(
                "{} does not contain sliced G-code (expected Metadata/plate_1.gcode)",
                path.display()
            )
        })?;
        let entry = archive.by_name(&entry_name)?;
        Self::parse_reader(BufReader::new(entry), file_bytes, Some(entry_name))
            .with_context(|| format!("parse sliced G-code in {}", path.display()))
    }

    pub fn parse_reader<R: Read>(
        mut reader: BufReader<R>,
        file_bytes: u64,
        source_entry: Option<String>,
    ) -> Result<Self> {
        let mut pos = Vec3::ZERO;
        let mut e_pos = 0.0f64;
        let mut feedrate = 1800.0f32; // 30 mm/s default if unspecified
        let mut xyz_relative = false;
        let mut e_relative = false;
        let mut unit_scale = 1.0f32;
        let mut feature = FeatureKind::Other;
        let mut has_feature_tags = false;

        let mut segments = Vec::new();
        let mut layer_z: Vec<f32> = Vec::new();
        let mut current_layer: Option<u32> = None;
        let mut pending_layer_break = false;

        let mut bounds = Bounds::empty();
        let mut travel_bounds = Bounds::empty();
        let mut line_count = 0usize;
        let mut extrusion_segments = 0usize;
        let mut travel_segments = 0usize;
        let mut retractions = 0usize;
        let mut extruded_e_mm = 0.0f64;
        let mut motion_seconds = 0.0f64;
        let mut feature_counts = [0usize; FeatureKind::COUNT];
        let mut min_feedrate = f32::INFINITY;
        let mut max_feedrate = 0.0f32;

        let mut header_filament_mm: Option<f64> = None;
        let mut header_filament_g: Option<f64> = None;
        let mut header_time: Option<String> = None;
        let mut header_layer_height: Option<f32> = None;
        let mut printer_model: Option<String> = None;
        let mut header_nozzle_temp: Option<u32> = None;
        let mut nozzle_temp: Option<u32> = None;
        let mut bed_temp: Option<u32> = None;

        let mut raw_line = String::new();
        loop {
            raw_line.clear();
            let n = reader.read_line(&mut raw_line)?;
            if n == 0 {
                break;
            }
            line_count += 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let (code_part, comment_part) = match trimmed.split_once(';') {
                Some((code, comment)) => (code.trim(), Some(comment.trim())),
                None => (trimmed, None),
            };

            if let Some(comment) = comment_part {
                parse_comment(
                    comment,
                    &mut feature,
                    &mut has_feature_tags,
                    &mut pending_layer_break,
                    &mut header_filament_mm,
                    &mut header_filament_g,
                    &mut header_time,
                    &mut header_layer_height,
                    &mut printer_model,
                    &mut header_nozzle_temp,
                );
            }

            if code_part.is_empty() {
                continue;
            }

            let Some(cmd) = parse_command(code_part) else {
                continue;
            };

            match (cmd.letter, cmd.code) {
                ('G', 90) => xyz_relative = false,
                ('G', 91) => xyz_relative = true,
                ('M', 82) => e_relative = false,
                ('M', 83) => e_relative = true,
                ('G', 20) => unit_scale = 25.4,
                ('G', 21) => unit_scale = 1.0,
                ('G', 92) => {
                    if let Some(x) = cmd.x {
                        pos.x = x * unit_scale;
                    }
                    if let Some(y) = cmd.y {
                        pos.y = y * unit_scale;
                    }
                    if let Some(z) = cmd.z {
                        pos.z = z * unit_scale;
                    }
                    if let Some(e) = cmd.e {
                        e_pos = f64::from(e * unit_scale);
                    }
                }
                ('M', 104 | 109) => {
                    if let Some(s) = cmd.s.filter(|&v| v >= 1.0) {
                        let temp = s.round() as u32;
                        nozzle_temp = Some(nozzle_temp.map_or(temp, |cur| cur.max(temp)));
                    }
                }
                ('M', 140 | 190) => {
                    if let Some(s) = cmd.s.filter(|&v| v >= 1.0) {
                        let temp = s.round() as u32;
                        bed_temp = Some(bed_temp.map_or(temp, |cur| cur.max(temp)));
                    }
                }
                ('G', 0..=3) => {
                    if let Some(f) = cmd.f.filter(|&v| v > 0.0) {
                        feedrate = f * unit_scale;
                    }
                    let next = Vec3::new(
                        match cmd.x {
                            Some(x) if xyz_relative => pos.x + x * unit_scale,
                            Some(x) => x * unit_scale,
                            None => pos.x,
                        },
                        match cmd.y {
                            Some(y) if xyz_relative => pos.y + y * unit_scale,
                            Some(y) => y * unit_scale,
                            None => pos.y,
                        },
                        match cmd.z {
                            Some(z) if xyz_relative => pos.z + z * unit_scale,
                            Some(z) => z * unit_scale,
                            None => pos.z,
                        },
                    );
                    let delta_e = match cmd.e {
                        Some(e) if e_relative => f64::from(e * unit_scale),
                        Some(e) => {
                            let target = f64::from(e * unit_scale);
                            let delta = target - e_pos;
                            e_pos = target;
                            delta
                        }
                        None => 0.0,
                    };
                    if e_relative && delta_e != 0.0 {
                        e_pos += delta_e;
                    }
                    if delta_e < -1e-4 {
                        retractions += 1;
                    }
                    if delta_e > 1e-6 {
                        extruded_e_mm += delta_e;
                    }

                    let is_extrude = cmd.code != 0 && delta_e > 1e-6;
                    let chords = if matches!(cmd.code, 2 | 3)
                        && (cmd.i.is_some() || cmd.j.is_some() || cmd.r.is_some())
                    {
                        subdivide_arc(
                            pos,
                            next,
                            cmd.i.unwrap_or(0.0) * unit_scale,
                            cmd.j.unwrap_or(0.0) * unit_scale,
                            cmd.r.map(|r| r * unit_scale),
                            cmd.code == 2,
                        )
                    } else {
                        vec![(pos, next)]
                    };

                    let total_dist: f32 = chords.iter().map(|(a, b)| (*b - *a).len()).sum();
                    let est_h = header_layer_height.unwrap_or(0.2).clamp(0.08, 0.45);
                    let width_mm = if is_extrude && total_dist > 1e-4 {
                        // 1.75 mm filament cross-section area ≈ 2.4053 mm².
                        let vol = delta_e * (std::f64::consts::PI * 0.875 * 0.875);
                        let raw_w = (vol / (f64::from(total_dist) * f64::from(est_h))) as f32;
                        if raw_w.is_finite() && raw_w > 0.12 {
                            raw_w.clamp(0.28, 0.90)
                        } else {
                            0.44
                        }
                    } else {
                        0.44
                    };

                    for (a, b) in chords {
                        let dist = (b - a).len();
                        if dist <= 1e-5 {
                            continue;
                        }
                        if feedrate > 0.0 {
                            motion_seconds += f64::from(dist) / (f64::from(feedrate) / 60.0);
                        }
                        if is_extrude {
                            let z_mid = 0.5 * (a.z + b.z);
                            let layer_idx = assign_layer(
                                &mut layer_z,
                                &mut current_layer,
                                &mut pending_layer_break,
                                z_mid,
                            );
                            bounds.expand(a);
                            bounds.expand(b);
                            min_feedrate = min_feedrate.min(feedrate);
                            max_feedrate = max_feedrate.max(feedrate);
                            extrusion_segments += 1;
                            feature_counts[feature as usize] += 1;
                            segments.push(Segment {
                                a,
                                b,
                                layer: layer_idx,
                                feature,
                                feedrate,
                                width_mm,
                            });
                        } else {
                            let layer_idx = current_layer.unwrap_or(0);
                            travel_bounds.expand(a);
                            travel_bounds.expand(b);
                            travel_segments += 1;
                            feature_counts[FeatureKind::Travel as usize] += 1;
                            segments.push(Segment {
                                a,
                                b,
                                layer: layer_idx,
                                feature: FeatureKind::Travel,
                                feedrate,
                                width_mm: 0.0,
                            });
                        }
                    }

                    pos = next;
                }
                _ => (),
            }
        }

        ensure!(
            extrusion_segments > 0 || travel_segments > 0,
            "G-code contains no motion commands"
        );

        let effective_bounds = if bounds.is_empty() {
            travel_bounds
        } else {
            bounds
        };

        let layer_height_mm = header_layer_height.or_else(|| estimate_layer_height(&layer_z));
        let estimated_time = header_time.or_else(|| {
            (motion_seconds > 1.0).then(|| format_duration(motion_seconds.round() as u64))
        });

        let stats = GcodeStats {
            file_bytes,
            line_count,
            layer_count: layer_z.len().max(usize::from(travel_segments > 0)),
            extrusion_segments,
            travel_segments,
            retractions,
            bounds: effective_bounds,
            filament_mm: header_filament_mm.unwrap_or(extruded_e_mm),
            filament_g: header_filament_g,
            estimated_time,
            layer_height_mm,
            nozzle_temp: header_nozzle_temp.or(nozzle_temp),
            bed_temp,
            min_feedrate: if min_feedrate.is_finite() {
                min_feedrate
            } else {
                0.0
            },
            max_feedrate,
            has_feature_tags,
            feature_counts,
            fits_p1s: effective_bounds.fits_within(P1S_BUILD_VOLUME),
            source_entry,
            printer_model,
        };

        Ok(Self {
            segments,
            layer_z,
            stats,
        })
    }
}

fn find_gcode_entry(archive: &mut ZipArchive<File>) -> Option<String> {
    let mut fallback = None;
    for i in 0..archive.len() {
        let Ok(file) = archive.by_index(i) else {
            continue;
        };
        let name = file.name().to_owned();
        if name.eq_ignore_ascii_case("Metadata/plate_1.gcode") {
            return Some(name);
        }
        if fallback.is_none() && name.to_ascii_lowercase().ends_with(".gcode") {
            fallback = Some(name);
        }
    }
    fallback
}

fn assign_layer(
    layer_z: &mut Vec<f32>,
    current_layer: &mut Option<u32>,
    pending_layer_break: &mut bool,
    z: f32,
) -> u32 {
    match *current_layer {
        None => {
            layer_z.push(z);
            *current_layer = Some(0);
            *pending_layer_break = false;
            0
        }
        Some(idx) => {
            let cur_z = layer_z[idx as usize];
            if *pending_layer_break || (z - cur_z).abs() > 0.025 {
                let next = layer_z.len() as u32;
                layer_z.push(z);
                *current_layer = Some(next);
                *pending_layer_break = false;
                next
            } else {
                idx
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_comment(
    comment: &str,
    feature: &mut FeatureKind,
    has_feature_tags: &mut bool,
    pending_layer_break: &mut bool,
    filament_mm: &mut Option<f64>,
    filament_g: &mut Option<f64>,
    estimated_time: &mut Option<String>,
    layer_height: &mut Option<f32>,
    printer_model: &mut Option<String>,
    nozzle_temp: &mut Option<u32>,
) {
    let trimmed = comment.trim();
    if let Some(tag) =
        strip_prefix_ci(trimmed, "TYPE:").or_else(|| strip_prefix_ci(trimmed, "FEATURE:"))
    {
        *feature = FeatureKind::from_comment(tag);
        *has_feature_tags = true;
        return;
    }
    if trimmed.eq_ignore_ascii_case("CHANGE_LAYER")
        || trimmed.eq_ignore_ascii_case("LAYER_CHANGE")
        || strip_prefix_ci(trimmed, "LAYER:").is_some()
    {
        *pending_layer_break = true;
        return;
    }

    let lower = trimmed.to_ascii_lowercase();
    if estimated_time.is_none()
        && (lower.starts_with("estimated printing time")
            || lower.starts_with("model printing time")
            || lower.starts_with("total estimated time"))
        && let Some(val) = split_kv(trimmed)
    {
        let clean = val.trim();
        if !clean.is_empty() {
            *estimated_time = Some(clean.to_owned());
        }
    } else if filament_mm.is_none()
        && (lower.starts_with("filament used [mm]")
            || lower.starts_with("total filament length [mm]"))
        && let Some(val) = split_kv(trimmed)
        && let Some(num) = parse_first_f64(val)
    {
        *filament_mm = Some(num);
    } else if filament_g.is_none()
        && (lower.starts_with("filament used [g]")
            || lower.starts_with("total filament weight [g]"))
        && let Some(val) = split_kv(trimmed)
        && let Some(num) = parse_first_f64(val)
    {
        *filament_g = Some(num);
    } else if layer_height.is_none()
        && lower.starts_with("layer_height")
        && let Some(val) = split_kv(trimmed)
        && let Some(num) = parse_first_f64(val)
        && num > 0.0
    {
        *layer_height = Some(num as f32);
    } else if printer_model.is_none()
        && lower.starts_with("printer_model")
        && let Some(val) = split_kv(trimmed)
    {
        let clean = val.trim().trim_matches('"');
        if !clean.is_empty() {
            *printer_model = Some(clean.to_owned());
        }
    } else if nozzle_temp.is_none()
        && lower.starts_with("nozzle_temperature =")
        && let Some(val) = split_kv(trimmed)
        && let Some(num) = parse_first_f64(val)
        && num >= 100.0
    {
        *nozzle_temp = Some(num.round() as u32);
    }
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn split_kv(s: &str) -> Option<&str> {
    s.split_once('=')
        .or_else(|| s.split_once(':'))
        .map(|(_, rhs)| rhs)
}

fn parse_first_f64(s: &str) -> Option<f64> {
    let token = s.split([',', ';', ' ']).find(|part| !part.is_empty())?;
    token.parse::<f64>().ok().filter(|v| v.is_finite())
}

struct ParsedCommand {
    letter: char,
    code: u32,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    e: Option<f32>,
    f: Option<f32>,
    i: Option<f32>,
    j: Option<f32>,
    r: Option<f32>,
    s: Option<f32>,
}

fn parse_command(line: &str) -> Option<ParsedCommand> {
    let bytes = line.as_bytes();
    let mut idx = 0usize;
    let mut cmd_letter = None;
    let mut cmd_code = None;
    let mut x = None;
    let mut y = None;
    let mut z = None;
    let mut e = None;
    let mut f = None;
    let mut i_val = None;
    let mut j_val = None;
    let mut r_val = None;
    let mut s_val = None;

    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }
        let ch = (bytes[idx] as char).to_ascii_uppercase();
        if !ch.is_ascii_alphabetic() {
            break;
        }
        idx += 1;
        let start = idx;
        while idx < bytes.len() {
            let b = bytes[idx];
            if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.') {
                idx += 1;
            } else {
                break;
            }
        }
        let num_str = &line[start..idx];
        if num_str.is_empty() {
            continue;
        }
        if cmd_letter.is_none() && matches!(ch, 'G' | 'M') {
            if let Ok(code) = num_str.parse::<u32>() {
                cmd_letter = Some(ch);
                cmd_code = Some(code);
            }
            continue;
        }
        let Ok(val) = num_str.parse::<f32>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        match ch {
            'X' => x = Some(val),
            'Y' => y = Some(val),
            'Z' => z = Some(val),
            'E' => e = Some(val),
            'F' => f = Some(val),
            'I' => i_val = Some(val),
            'J' => j_val = Some(val),
            'R' => r_val = Some(val),
            'S' => s_val = Some(val),
            _ => (),
        }
    }

    Some(ParsedCommand {
        letter: cmd_letter?,
        code: cmd_code?,
        x,
        y,
        z,
        e,
        f,
        i: i_val,
        j: j_val,
        r: r_val,
        s: s_val,
    })
}

fn subdivide_arc(
    start: Vec3,
    end: Vec3,
    i_off: f32,
    j_off: f32,
    radius_param: Option<f32>,
    clockwise: bool,
) -> Vec<(Vec3, Vec3)> {
    let (cx, cy) = if i_off.abs() > 1e-6 || j_off.abs() > 1e-6 {
        (start.x + i_off, start.y + j_off)
    } else if let Some(r_raw) = radius_param {
        let dx = end.x - start.x;
        let dy = end.y - start.y;
        let chord = dx.hypot(dy);
        if chord <= 1e-5 {
            return vec![(start, end)];
        }
        let r = r_raw.abs().max(chord * 0.5);
        let h = (r * r - (chord * 0.5).powi(2)).max(0.0).sqrt();
        let sign = if (clockwise && r_raw > 0.0) || (!clockwise && r_raw < 0.0) {
            -1.0
        } else {
            1.0
        };
        let mx = 0.5 * (start.x + end.x);
        let my = 0.5 * (start.y + end.y);
        (mx - sign * dy * h / chord, my + sign * dx * h / chord)
    } else {
        return vec![(start, end)];
    };

    let radius = (start.x - cx).hypot(start.y - cy);
    if radius <= 1e-5 || !radius.is_finite() {
        return vec![(start, end)];
    }

    let start_angle = (start.y - cy).atan2(start.x - cx);
    let end_angle = (end.y - cy).atan2(end.x - cx);
    let mut sweep = end_angle - start_angle;
    if clockwise {
        while sweep >= 0.0 {
            sweep -= TAU;
        }
        if (start.x - end.x).hypot(start.y - end.y) < 1e-4 {
            sweep = -TAU;
        }
    } else {
        while sweep <= 0.0 {
            sweep += TAU;
        }
        if (start.x - end.x).hypot(start.y - end.y) < 1e-4 {
            sweep = TAU;
        }
    }

    let arc_len = sweep.abs() * radius;
    let steps = (arc_len / 0.6).ceil().clamp(2.0, 48.0) as usize;
    let mut out = Vec::with_capacity(steps);
    let mut prev = start;
    for step in 1..=steps {
        let t = step as f32 / steps as f32;
        let next = if step == steps {
            end
        } else {
            let angle = start_angle + sweep * t;
            Vec3::new(
                cx + radius * angle.cos(),
                cy + radius * angle.sin(),
                start.z + (end.z - start.z) * t,
            )
        };
        out.push((prev, next));
        prev = next;
    }
    out
}

fn estimate_layer_height(layer_z: &[f32]) -> Option<f32> {
    if layer_z.len() < 2 {
        return layer_z.first().copied().filter(|&z| z > 0.0);
    }
    let mut deltas: Vec<f32> = layer_z
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0.01 && d < 2.0)
        .collect();
    if deltas.is_empty() {
        return None;
    }
    deltas.sort_by(|a, b| a.total_cmp(b));
    Some(deltas[deltas.len() / 2])
}

fn format_duration(total_secs: u64) -> String {
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours}h {mins:02}m")
    } else if mins > 0 {
        format!("{mins}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn parses_linear_extrusion_arcs_features_and_metadata() {
        let sample = "\
; printer_model = Bambu Lab P1S
; layer_height = 0.2
; estimated printing time (normal mode) = 14m 22s
; filament used [mm] = 1234.5
; filament used [g] = 3.71
M140 S55
M104 S220
G90
M83
; CHANGE_LAYER
G0 X100 Y100 Z0.2 F9000
; TYPE:Outer wall
G1 X120 Y100 E1.0 F3000
G3 X120 Y120 I0 J10 E1.5 F2400
G1 E-0.8 F1800
; CHANGE_LAYER
G0 X100 Y100 Z0.4 F9000
; TYPE:Sparse infill
G1 X120 Y120 E1.2 F6000
";
        let toolpath = Toolpath::parse_reader(
            BufReader::new(Cursor::new(sample)),
            sample.len() as u64,
            None,
        )
        .unwrap();

        assert_eq!(toolpath.stats.layer_count, 2);
        assert_eq!(toolpath.stats.nozzle_temp, Some(220));
        assert_eq!(toolpath.stats.bed_temp, Some(55));
        assert_eq!(toolpath.stats.retractions, 1);
        assert_eq!(toolpath.stats.estimated_time.as_deref(), Some("14m 22s"));
        assert!((toolpath.stats.filament_mm - 1234.5).abs() < 1e-3);
        assert_eq!(toolpath.stats.filament_g, Some(3.71));
        assert_eq!(toolpath.stats.layer_height_mm, Some(0.2));
        assert_eq!(
            toolpath.stats.printer_model.as_deref(),
            Some("Bambu Lab P1S")
        );
        assert!(toolpath.stats.has_feature_tags);
        assert!(toolpath.stats.fits_p1s);
        // G3 half-circle arc should be subdivided into multiple extrusion segments.
        assert!(toolpath.stats.feature_counts[FeatureKind::OuterWall as usize] > 4);
        assert_eq!(
            toolpath.stats.feature_counts[FeatureKind::Infill as usize],
            1
        );
    }

    #[test]
    fn groups_layers_even_without_slicer_comments() {
        let sample = "\
G90
M82
G92 E0
G0 X10 Y10 Z0.2
G1 X30 Y10 E1.0 F1800
G0 X10 Y10 Z0.4
G1 X30 Y10 E2.0 F1800
G0 X10 Y10 Z0.6
G1 X30 Y10 E3.0 F1800
";
        let toolpath = Toolpath::parse_reader(
            BufReader::new(Cursor::new(sample)),
            sample.len() as u64,
            None,
        )
        .unwrap();
        assert_eq!(toolpath.stats.layer_count, 3);
        assert!((toolpath.stats.layer_height_mm.unwrap() - 0.2).abs() < 0.01);
        assert!((toolpath.stats.filament_mm - 3.0).abs() < 1e-3);
    }
}
