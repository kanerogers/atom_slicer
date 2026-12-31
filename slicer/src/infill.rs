use std::f32::consts::{FRAC_PI_4, PI};

use geom::{PolySet, SCALE, Vec2, clip_polyline, clip_segment, offset_polyset, polyset_bbox};
use profile::InfillPattern;

/// Generate monotonic solid fill lines (top surface, bottom surface, internal solid infill).
/// Lines are strictly ordered along the sweep axis so adjacent beads weld uniformly.
pub fn generate_monotonic_fill(
    region: &PolySet,
    line_width_mm: f32,
    layer_idx: usize,
    angle_offset_deg: f32,
) -> Vec<Vec<Vec2>> {
    if region.is_empty() {
        return Vec::new();
    }
    let angle_deg = if layer_idx.is_multiple_of(2) {
        45.0 + angle_offset_deg
    } else {
        135.0 + angle_offset_deg
    };
    generate_parallel_lines(region, line_width_mm.max(0.15), angle_deg, true, 0.0)
}

/// Generate bridge lines aligned along the shortest spanning direction of the bridge region.
pub fn generate_bridge_fill(region: &PolySet, line_width_mm: f32) -> Vec<Vec<Vec2>> {
    if region.is_empty() {
        return Vec::new();
    }
    let Some((bmin, bmax)) = polyset_bbox(region) else {
        return Vec::new();
    };
    let dx = (bmax.x - bmin.x) as f64;
    let dy = (bmax.y - bmin.y) as f64;
    // Span across the shorter axis for minimum unsupported bridge distance
    let angle_deg = if dx <= dy { 0.0 } else { 90.0 };
    generate_parallel_lines(region, line_width_mm.max(0.15), angle_deg, false, 0.0)
}

/// Generate sparse infill toolpaths according to `pattern` and `density` (`0.0..=1.0`).
pub fn generate_sparse_infill(
    region: &PolySet,
    pattern: InfillPattern,
    density: f32,
    line_width_mm: f32,
    layer_idx: usize,
    z_mm: f32,
) -> Vec<Vec<Vec2>> {
    if region.is_empty() || density <= 0.001 {
        return Vec::new();
    }
    if density >= 0.995 {
        return generate_monotonic_fill(region, line_width_mm, layer_idx, 0.0);
    }
    let w = line_width_mm.max(0.15);
    match pattern {
        InfillPattern::Rectilinear => {
            let spacing = (w / density).max(w);
            let angle = if layer_idx.is_multiple_of(2) {
                45.0
            } else {
                135.0
            };
            generate_parallel_lines(region, spacing, angle, false, 0.0)
        }
        InfillPattern::AlignedRectilinear => {
            let spacing = (w / density).max(w);
            generate_parallel_lines(region, spacing, 45.0, false, 0.0)
        }
        InfillPattern::Grid => {
            let spacing = (2.0 * w / density).max(w * 1.2);
            let mut out = generate_parallel_lines(region, spacing, 45.0, false, 0.0);
            out.extend(generate_parallel_lines(region, spacing, 135.0, false, 0.0));
            out
        }
        InfillPattern::Triangles => {
            let spacing = (3.0 * w / density).max(w * 1.5);
            let mut out = generate_parallel_lines(region, spacing, 0.0, false, 0.0);
            out.extend(generate_parallel_lines(region, spacing, 60.0, false, 0.0));
            out.extend(generate_parallel_lines(region, spacing, 120.0, false, 0.0));
            out
        }
        InfillPattern::Cubic => {
            // 3D tilted planes shifted by Z along each of the 3 120-deg directions
            let spacing = (3.0 * w / density).max(w * 1.5);
            let shift = (z_mm * std::f32::consts::FRAC_1_SQRT_2).rem_euclid(spacing);
            let mut out = generate_parallel_lines(region, spacing, 0.0, false, shift);
            out.extend(generate_parallel_lines(region, spacing, 60.0, false, shift));
            out.extend(generate_parallel_lines(
                region, spacing, 120.0, false, shift,
            ));
            out
        }
        InfillPattern::Gyroid => generate_gyroid(region, w, density, layer_idx, z_mm),
        InfillPattern::Honeycomb => generate_honeycomb(region, w, density, layer_idx),
        InfillPattern::Concentric => generate_concentric(region, (w / density).max(w)),
    }
}

/// Generate ultra-fine top-surface ironing passes (`0.10 mm` spacing, perpendicular to top skin).
pub fn generate_ironing(region: &PolySet, layer_idx: usize) -> Vec<Vec<Vec2>> {
    if region.is_empty() {
        return Vec::new();
    }
    let angle = if layer_idx.is_multiple_of(2) {
        135.0
    } else {
        45.0
    };
    generate_parallel_lines(region, 0.12, angle, true, 0.0)
}

fn generate_parallel_lines(
    region: &PolySet,
    spacing_mm: f32,
    angle_deg: f32,
    monotonic: bool,
    phase_mm: f32,
) -> Vec<Vec<Vec2>> {
    let Some((bmin, bmax)) = polyset_bbox(region) else {
        return Vec::new();
    };
    let min_x = (bmin.x as f64 / SCALE) as f32;
    let min_y = (bmin.y as f64 / SCALE) as f32;
    let max_x = (bmax.x as f64 / SCALE) as f32;
    let max_y = (bmax.y as f64 / SCALE) as f32;

    let rad = angle_deg.to_radians();
    let dir = Vec2::new(rad.cos(), rad.sin());
    let perp = Vec2::new(-dir.y, dir.x);

    let corners = [
        Vec2::new(min_x, min_y),
        Vec2::new(max_x, min_y),
        Vec2::new(max_x, max_y),
        Vec2::new(min_x, max_y),
    ];

    let mut u_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    for c in corners {
        let u = c.dot(dir);
        let v = c.dot(perp);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    let u0 = u_min - 1.0;
    let u1 = u_max + 1.0;
    let step = spacing_mm.max(0.10);
    // Align lines to global plate grid so layers overlap cleanly
    let first_k = ((v_min - phase_mm) / step).floor() as i64;
    let last_k = ((v_max - phase_mm) / step).ceil() as i64;

    let mut lines: Vec<Vec<Vec2>> = Vec::new();
    let mut flip = false;

    for k in first_k..=last_k {
        let v = (k as f32) * step + phase_mm;
        let a = dir * u0 + perp * v;
        let b = dir * u1 + perp * v;
        let mut clipped = clip_segment(a, b, region);
        if clipped.is_empty() {
            continue;
        }
        if flip && !monotonic {
            clipped.reverse();
        }
        for seg in clipped {
            let (p0, p1) = if flip { (seg.b, seg.a) } else { (seg.a, seg.b) };
            // Chain adjacent zig-zag ends if close (< 2.5 * spacing) to eliminate retractions
            if let Some(prev_line) = lines.last_mut()
                && let Some(&prev_end) = prev_line.last()
                && (p0 - prev_end).len() <= step * 2.2
            {
                let link_ok = !clip_segment(prev_end, p0, region).is_empty();
                if link_ok {
                    prev_line.push(p0);
                    prev_line.push(p1);
                    continue;
                }
            }
            lines.push(vec![p0, p1]);
        }
        flip = !flip;
    }

    lines
}

/// True 3D Gyroid infill: sinusoidal phase-shifted waves alternating X/Y orientation per layer.
fn generate_gyroid(
    region: &PolySet,
    line_width: f32,
    density: f32,
    layer_idx: usize,
    z_mm: f32,
) -> Vec<Vec<Vec2>> {
    let Some((bmin, bmax)) = polyset_bbox(region) else {
        return Vec::new();
    };
    let min_x = (bmin.x as f64 / SCALE) as f32 - 1.0;
    let min_y = (bmin.y as f64 / SCALE) as f32 - 1.0;
    let max_x = (bmax.x as f64 / SCALE) as f32 + 1.0;
    let max_y = (bmax.y as f64 / SCALE) as f32 + 1.0;

    // Gyroid wavelength scaled to achieve exact requested fill density
    let spacing = (line_width / density).max(line_width * 1.5);
    let period = spacing * 2.0;
    let freq = 2.0 * PI / period;
    let z_phase = (z_mm * freq).rem_euclid(2.0 * PI);
    // Amplitude varies smoothly with cos(z) / sin(z) so the 3D surface winds continuously in Z
    let amp = spacing * 0.44 * (0.55 + 0.45 * z_phase.cos().abs());
    let sample_step = (period / 16.0).clamp(0.35, 1.5);

    let horizontal = layer_idx.is_multiple_of(2);
    let mut out = Vec::new();

    if horizontal {
        let first_k = (min_y / spacing).floor() as i64 - 1;
        let last_k = (max_y / spacing).ceil() as i64 + 1;
        let steps = ((max_x - min_x) / sample_step).ceil().max(2.0) as usize;
        for k in first_k..=last_k {
            let y_base = k as f32 * spacing;
            let sign = if k.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let mut wave = Vec::with_capacity(steps + 1);
            for s in 0..=steps {
                let x = min_x + (s as f32) * sample_step;
                let y = y_base + sign * amp * (x * freq + z_phase).sin();
                wave.push(Vec2::new(x, y));
            }
            if k.rem_euclid(2) != 0 {
                wave.reverse();
            }
            out.extend(clip_polyline(&wave, region));
        }
    } else {
        let first_k = (min_x / spacing).floor() as i64 - 1;
        let last_k = (max_x / spacing).ceil() as i64 + 1;
        let steps = ((max_y - min_y) / sample_step).ceil().max(2.0) as usize;
        for k in first_k..=last_k {
            let x_base = k as f32 * spacing;
            let sign = if k.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let mut wave = Vec::with_capacity(steps + 1);
            for s in 0..=steps {
                let y = min_y + (s as f32) * sample_step;
                let x = x_base + sign * amp * (y * freq + z_phase + FRAC_PI_4 * 2.0).sin();
                wave.push(Vec2::new(x, y));
            }
            if k.rem_euclid(2) != 0 {
                wave.reverse();
            }
            out.extend(clip_polyline(&wave, region));
        }
    }

    out
}

/// True hexagonal Honeycomb infill.
fn generate_honeycomb(
    region: &PolySet,
    line_width: f32,
    density: f32,
    layer_idx: usize,
) -> Vec<Vec<Vec2>> {
    let Some((bmin, bmax)) = polyset_bbox(region) else {
        return Vec::new();
    };
    let min_x = (bmin.x as f64 / SCALE) as f32 - 2.0;
    let min_y = (bmin.y as f64 / SCALE) as f32 - 2.0;
    let max_x = (bmax.x as f64 / SCALE) as f32 + 2.0;
    let max_y = (bmax.y as f64 / SCALE) as f32 + 2.0;

    let cell_r = (line_width * 1.15 / density).max(line_width * 1.5);
    let hex_h = cell_r * 3.0_f32.sqrt();
    let step_x = cell_r * 1.5;
    let y_shift = if layer_idx.is_multiple_of(2) {
        0.0
    } else {
        hex_h * 0.5
    };

    let row_start = ((min_y - y_shift) / hex_h).floor() as i64 - 1;
    let row_end = ((max_y - y_shift) / hex_h).ceil() as i64 + 1;
    let col_start = (min_x / step_x).floor() as i64 - 1;
    let col_end = (max_x / step_x).ceil() as i64 + 1;

    let mut out = Vec::new();
    for row in row_start..=row_end {
        let mut wave = Vec::new();
        let y_mid = row as f32 * hex_h + y_shift;
        let y_off = hex_h * 0.25;
        for col in col_start..=col_end {
            let x0 = col as f32 * step_x;
            let x1 = x0 + cell_r;
            let dy = if (row + col).rem_euclid(2) == 0 {
                -y_off
            } else {
                y_off
            };
            wave.push(Vec2::new(x0, y_mid + dy));
            wave.push(Vec2::new(x1, y_mid + dy));
        }
        if row.rem_euclid(2) != 0 {
            wave.reverse();
        }
        out.extend(clip_polyline(&wave, region));
    }
    out
}

fn generate_concentric(region: &PolySet, step_mm: f32) -> Vec<Vec<Vec2>> {
    let mut out = Vec::new();
    let mut current = region.clone();
    for _ in 0..256 {
        current = offset_polyset(&current, -f64::from(step_mm));
        if current.is_empty() {
            break;
        }
        for poly in &current {
            if poly.outer.len() >= 3 {
                let mut pts: Vec<Vec2> = poly.outer.iter().map(|p| p.to_vec2()).collect();
                pts.push(pts[0]);
                out.push(pts);
            }
            for h in &poly.holes {
                if h.len() >= 3 {
                    let mut pts: Vec<Vec2> = h.iter().map(|p| p.to_vec2()).collect();
                    pts.push(pts[0]);
                    out.push(pts);
                }
            }
        }
    }
    out
}
