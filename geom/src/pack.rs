use crate::mesh::Mesh;
use crate::vec::{Bounds, P1S_BUILD_VOLUME, P1S_EXCLUDE_MAX, P1S_EXCLUDE_MIN, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct PackOptions {
    pub bed_size_x: f32,
    pub bed_size_y: f32,
    pub margin_mm: f32,
    pub spacing_mm: f32,
    pub allow_rotations: bool,
    pub avoid_p1s_exclusion: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            bed_size_x: P1S_BUILD_VOLUME.x,
            bed_size_y: P1S_BUILD_VOLUME.y,
            margin_mm: 8.0,
            spacing_mm: 6.0,
            allow_rotations: false,
            avoid_p1s_exclusion: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PackPlacement {
    pub index: usize,
    pub rotation_z_deg: f64,
    pub offset: Vec3,
    pub bounds: Bounds,
}

/// Returns true if a 2D XY bounding box overlaps the P1S front-left cutter exclusion zone
/// (`X in [0, 18], Y in [0, 28]`).
pub fn overlaps_p1s_exclusion_zone(bounds: Bounds, pad_mm: f32) -> bool {
    if bounds.is_empty() {
        return false;
    }
    bounds.min.x < P1S_EXCLUDE_MAX.x + pad_mm
        && bounds.max.x > P1S_EXCLUDE_MIN.x - pad_mm
        && bounds.min.y < P1S_EXCLUDE_MAX.y + pad_mm
        && bounds.max.y > P1S_EXCLUDE_MIN.y - pad_mm
}

/// Arrange one or more meshes onto the build plate using skyline/shelf 2D bin packing,
/// centering the packed group on the bed while strictly avoiding the P1S exclusion zone.
pub fn arrange_on_plate(meshes: &[Mesh], opts: PackOptions) -> Result<Vec<PackPlacement>, String> {
    if meshes.is_empty() {
        return Ok(Vec::new());
    }

    // Single mesh fast path: center cleanly on plate and drop to Z=0.
    if meshes.len() == 1 {
        let m = &meshes[0];
        let angles: &[f64] = if opts.allow_rotations {
            &[0.0, 90.0, 45.0, -45.0]
        } else {
            &[0.0]
        };
        for &ang in angles {
            let rotated = if ang.abs() > 1e-3 {
                m.rotated_deg(0.0, 0.0, ang)
            } else {
                m.clone()
            };
            let s = rotated.stats.bounds.size();
            let avail_x = opts.bed_size_x - 2.0 * opts.margin_mm;
            let avail_y = opts.bed_size_y - 2.0 * opts.margin_mm;
            if s.x <= avail_x + 0.05 && s.y <= avail_y + 0.05 {
                let mut off = rotated.centered_offset(Vec3::new(
                    opts.bed_size_x,
                    opts.bed_size_y,
                    P1S_BUILD_VOLUME.z,
                ));
                let mut b = rotated.stats.bounds.translate(off);
                // Nudge out of P1S front-left exclusion zone if very large part clips it
                if opts.avoid_p1s_exclusion && overlaps_p1s_exclusion_zone(b, 1.0) {
                    let shift_x = (P1S_EXCLUDE_MAX.x + 2.0 - b.min.x).max(0.0);
                    let shift_y = (P1S_EXCLUDE_MAX.y + 2.0 - b.min.y).max(0.0);
                    if b.max.y + shift_y <= opts.bed_size_y - opts.margin_mm {
                        off.y += shift_y;
                        b = rotated.stats.bounds.translate(off);
                    } else if b.max.x + shift_x <= opts.bed_size_x - opts.margin_mm {
                        off.x += shift_x;
                        b = rotated.stats.bounds.translate(off);
                    }
                }
                return Ok(vec![PackPlacement {
                    index: 0,
                    rotation_z_deg: ang,
                    offset: off,
                    bounds: b,
                }]);
            }
        }
        return Err(format!(
            "part ({:.1} x {:.1} mm) does not fit on {:.0} x {:.0} mm build plate",
            m.stats.bounds.size().x,
            m.stats.bounds.size().y,
            opts.bed_size_x,
            opts.bed_size_y
        ));
    }

    // Multi-part skyline/shelf packing sorted by descending footprint height
    let mut order: Vec<usize> = (0..meshes.len()).collect();
    order.sort_by(|&a, &b| {
        let sa = meshes[a].stats.bounds.size();
        let sb = meshes[b].stats.bounds.size();
        sb.y.max(sb.x)
            .total_cmp(&sa.y.max(sa.x))
            .then_with(|| (sb.x * sb.y).total_cmp(&(sa.x * sa.y)))
    });

    let x_min = opts.margin_mm;
    let x_max = opts.bed_size_x - opts.margin_mm;
    let y_min = opts.margin_mm;
    let y_max = opts.bed_size_y - opts.margin_mm;

    let mut placements: Vec<PackPlacement> = Vec::with_capacity(meshes.len());
    let mut placed_rects: Vec<(f32, f32, f32, f32)> = Vec::new();
    // Reserve the front-left P1S cutter exclusion zone as an occupied obstacle
    if opts.avoid_p1s_exclusion {
        placed_rects.push((
            P1S_EXCLUDE_MIN.x,
            P1S_EXCLUDE_MIN.y,
            P1S_EXCLUDE_MAX.x + 2.0,
            P1S_EXCLUDE_MAX.y + 2.0,
        ));
    }

    let angles: &[f64] = if opts.allow_rotations {
        &[0.0, 90.0]
    } else {
        &[0.0]
    };

    for idx in order {
        let mesh = &meshes[idx];
        let mut best: Option<(f32, PackPlacement)> = None;

        // Candidate (x, y) anchor points from bottom-left + edges of already placed rects
        let mut cand_xs = vec![x_min];
        let mut cand_ys = vec![y_min];
        for &(_, _, rx1, ry1) in &placed_rects {
            cand_xs.push(rx1 + opts.spacing_mm);
            cand_ys.push(ry1 + opts.spacing_mm);
        }
        cand_xs.sort_by(|a, b| a.total_cmp(b));
        cand_ys.sort_by(|a, b| a.total_cmp(b));

        for &ang in angles {
            let rotated = if ang.abs() > 1e-3 {
                mesh.rotated_deg(0.0, 0.0, ang)
            } else {
                mesh.clone()
            };
            let rb = rotated.stats.bounds;
            let sz = rb.size();

            for &cy in &cand_ys {
                if cy + sz.y > y_max + 0.05 {
                    continue;
                }
                for &cx in &cand_xs {
                    if cx + sz.x > x_max + 0.05 {
                        continue;
                    }
                    let rx0 = cx;
                    let ry0 = cy;
                    let rx1 = cx + sz.x;
                    let ry1 = cy + sz.y;
                    let collides = placed_rects.iter().any(|&(ox0, oy0, ox1, oy1)| {
                        rx0 < ox1 + opts.spacing_mm - 0.01
                            && rx1 + opts.spacing_mm - 0.01 > ox0
                            && ry0 < oy1 + opts.spacing_mm - 0.01
                            && ry1 + opts.spacing_mm - 0.01 > oy0
                    });
                    if collides {
                        continue;
                    }
                    let score = ry1 * 1000.0 + rx1;
                    if best.as_ref().is_none_or(|(s, _)| score < *s) {
                        let off = Vec3::new(cx - rb.min.x, cy - rb.min.y, -rb.min.z);
                        let bounds = rb.translate(off);
                        best = Some((
                            score,
                            PackPlacement {
                                index: idx,
                                rotation_z_deg: ang,
                                offset: off,
                                bounds,
                            },
                        ));
                    }
                }
            }
        }

        let Some((_, placement)) = best else {
            return Err(format!(
                "could not pack all {} parts onto {:.0} x {:.0} mm plate with {:.1} mm spacing",
                meshes.len(),
                opts.bed_size_x,
                opts.bed_size_y,
                opts.spacing_mm
            ));
        };
        placed_rects.push((
            placement.bounds.min.x,
            placement.bounds.min.y,
            placement.bounds.max.x,
            placement.bounds.max.y,
        ));
        placements.push(placement);
    }

    // Center the whole packed cluster on the build plate if doing so stays outside exclusion zone
    let mut group = Bounds::empty();
    for p in &placements {
        group.merge(p.bounds);
    }
    let dx = opts.bed_size_x * 0.5 - group.center().x;
    let dy = opts.bed_size_y * 0.5 - group.center().y;
    let shifted_ok = placements.iter().all(|p| {
        let nb = p.bounds.translate(Vec3::new(dx, dy, 0.0));
        nb.min.x >= opts.margin_mm - 0.05
            && nb.min.y >= opts.margin_mm - 0.05
            && nb.max.x <= opts.bed_size_x - opts.margin_mm + 0.05
            && nb.max.y <= opts.bed_size_y - opts.margin_mm + 0.05
            && (!opts.avoid_p1s_exclusion || !overlaps_p1s_exclusion_zone(nb, 1.0))
    });
    if shifted_ok {
        for p in &mut placements {
            p.offset.x += dx;
            p.offset.y += dy;
            p.bounds = p.bounds.translate(Vec3::new(dx, dy, 0.0));
        }
    }

    placements.sort_by_key(|p| p.index);
    Ok(placements)
}
