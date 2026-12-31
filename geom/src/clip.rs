use crate::boolean::{BoolOp, boolean};
use crate::offset::offset_polyset;
use crate::poly::{
    PolySet, Pt, SCALE, dist_sq_point_segment_f64, point_f64_in_polyset, polyset_bbox,
};
use crate::vec::Vec2;

/// A clipped 2D line segment strictly inside a `PolySet`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClippedLine {
    pub a: Vec2,
    pub b: Vec2,
}

/// Variable-width thin-wall centerline segment (Arachne / gap fill).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinSegment {
    pub a: Vec2,
    pub b: Vec2,
    pub width_mm: f32,
}

/// Clip a single 2D segment `(a, b)` (in mm) to the interior of `set`.
pub fn clip_segment(a: Vec2, b: Vec2, set: &PolySet) -> Vec<ClippedLine> {
    if set.is_empty() {
        return Vec::new();
    }
    let ax = f64::from(a.x) * SCALE;
    let ay = f64::from(a.y) * SCALE;
    let bx = f64::from(b.x) * SCALE;
    let by = f64::from(b.y) * SCALE;
    let dx = bx - ax;
    let dy = by - ay;
    if dx * dx + dy * dy < 1e-4 {
        return Vec::new();
    }

    let min_x = ax.min(bx);
    let max_x = ax.max(bx);
    let min_y = ay.min(by);
    let max_y = ay.max(by);

    let mut ts = Vec::with_capacity(16);
    ts.push(0.0f64);
    ts.push(1.0f64);

    for poly in set {
        collect_ring_crossings(
            ax,
            ay,
            dx,
            dy,
            min_x,
            max_x,
            min_y,
            max_y,
            &poly.outer,
            &mut ts,
        );
        for hole in &poly.holes {
            collect_ring_crossings(ax, ay, dx, dy, min_x, max_x, min_y, max_y, hole, &mut ts);
        }
    }

    ts.sort_by(|u, v| u.total_cmp(v));
    let mut out = Vec::new();
    for pair in ts.windows(2) {
        let t0 = pair[0];
        let t1 = pair[1];
        if t1 - t0 < 1e-6 {
            continue;
        }
        let tm = 0.5 * (t0 + t1);
        let mx = ax + tm * dx;
        let my = ay + tm * dy;
        if point_f64_in_polyset(mx, my, set) {
            let pa = Vec2::new(
                ((ax + t0 * dx) / SCALE) as f32,
                ((ay + t0 * dy) / SCALE) as f32,
            );
            let pb = Vec2::new(
                ((ax + t1 * dx) / SCALE) as f32,
                ((ay + t1 * dy) / SCALE) as f32,
            );
            if (pb - pa).len_sq() > 1e-6 {
                out.push(ClippedLine { a: pa, b: pb });
            }
        }
    }
    out
}

/// Clip a multi-point polyline (e.g., gyroid wave) to the interior of `set`, returning connected runs.
pub fn clip_polyline(pts: &[Vec2], set: &PolySet) -> Vec<Vec<Vec2>> {
    if pts.len() < 2 || set.is_empty() {
        return Vec::new();
    }
    let mut runs: Vec<Vec<Vec2>> = Vec::new();
    let mut current: Vec<Vec2> = Vec::new();

    for seg in pts.windows(2) {
        let pieces = clip_segment(seg[0], seg[1], set);
        if pieces.is_empty() {
            if current.len() >= 2 {
                runs.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            continue;
        }
        for piece in pieces {
            if let Some(&last) = current.last()
                && (piece.a - last).len_sq() < 1e-4
            {
                current.push(piece.b);
            } else {
                if current.len() >= 2 {
                    runs.push(std::mem::take(&mut current));
                }
                current = vec![piece.a, piece.b];
            }
        }
    }
    if current.len() >= 2 {
        runs.push(current);
    }
    runs
}

#[allow(clippy::too_many_arguments)]
fn collect_ring_crossings(
    ax: f64,
    ay: f64,
    dx: f64,
    dy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    ring: &[Pt],
    ts: &mut Vec<f64>,
) {
    let n = ring.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        let p = ring[i];
        let q = ring[(i + 1) % n];
        let px = p.x as f64;
        let py = p.y as f64;
        let qx = q.x as f64;
        let qy = q.y as f64;
        if px.max(qx) < min_x || px.min(qx) > max_x || py.max(qy) < min_y || py.min(qy) > max_y {
            continue;
        }
        let ex = qx - px;
        let ey = qy - py;
        let denom = dx * ey - dy * ex;
        if denom.abs() < 1e-9 {
            continue;
        }
        let t = ((px - ax) * ey - (py - ay) * ex) / denom;
        let u = ((px - ax) * dy - (py - ay) * dx) / denom;
        if t > 0.0 && t < 1.0 && (-1e-9..=1.0 + 1e-9).contains(&u) {
            ts.push(t);
        }
    }
}

/// Extract variable-width medial centerlines for thin walls / narrow gaps that vanish under normal
/// dual-perimeter offsetting (Arachne-style single-bead thin-wall / gap-fill pass).
pub fn extract_thin_walls(
    region: &PolySet,
    covered_by_walls: &PolySet,
    min_width_mm: f32,
    max_width_mm: f32,
) -> Vec<ThinSegment> {
    if region.is_empty() {
        return Vec::new();
    }
    // Uncovered thin gap = region \ covered_by_walls
    let residual = if covered_by_walls.is_empty() {
        region.clone()
    } else {
        boolean(region, covered_by_walls, BoolOp::Difference)
    };
    if residual.is_empty() {
        return Vec::new();
    }
    let Some((bmin, bmax)) = polyset_bbox(&residual) else {
        return Vec::new();
    };
    let width_mm = (bmax.x - bmin.x) as f64 / SCALE;
    let height_mm = (bmax.y - bmin.y) as f64 / SCALE;
    if width_mm < f64::from(min_width_mm) * 0.5 && height_mm < f64::from(min_width_mm) * 0.5 {
        return Vec::new();
    }

    // Erode residual slightly by half min_width so we only fill genuinely printable thin ribs
    let eroded = offset_polyset(&residual, -f64::from(min_width_mm) * 0.35);
    let mut out = Vec::new();
    for poly in &eroded {
        // Compute local thickness along the collapsed contour perimeter; emit a single medial path
        // by pairing opposite vertices or emitting half the thin ribbon loop when collapsed.
        let ring = &poly.outer;
        let n = ring.len();
        if n < 3 {
            continue;
        }
        // Sample the skeleton by keeping the longer side of very skinny ribbons, or full loop if ring-like.
        let area = crate::poly::ring_area_mm2(ring).abs();
        let perim = crate::poly::ring_perimeter_mm(ring);
        let avg_thickness = if perim > 1e-4 {
            2.0 * area / perim
        } else {
            0.0
        };
        if avg_thickness > f64::from(max_width_mm) {
            continue;
        }
        let step_count = if avg_thickness < f64::from(min_width_mm) * 0.45 && n >= 4 {
            // Very thin ribbon: trace only half the perimeter to avoid double-extruding on top of itself
            n / 2
        } else {
            n
        };
        for i in 0..step_count {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            let mx = 0.5 * (a.x as f64 + b.x as f64);
            let my = 0.5 * (a.y as f64 + b.y as f64);
            // Measure distance to original region boundary -> bead width = 2 * dist
            let d_mm = min_dist_to_polyset_mm(mx, my, region);
            let w = (2.0 * d_mm as f32).clamp(min_width_mm, max_width_mm);
            let pa = a.to_vec2();
            let pb = b.to_vec2();
            if (pb - pa).len() >= 0.15 {
                out.push(ThinSegment {
                    a: pa,
                    b: pb,
                    width_mm: w,
                });
            }
        }
    }
    out
}

fn min_dist_to_polyset_mm(px: f64, py: f64, set: &PolySet) -> f64 {
    let mut best = f64::INFINITY;
    for poly in set {
        for i in 0..poly.outer.len() {
            let a = poly.outer[i];
            let b = poly.outer[(i + 1) % poly.outer.len()];
            best = best.min(dist_sq_point_segment_f64(px, py, a, b));
        }
        for h in &poly.holes {
            for i in 0..h.len() {
                let a = h[i];
                let b = h[(i + 1) % h.len()];
                best = best.min(dist_sq_point_segment_f64(px, py, a, b));
            }
        }
    }
    best.sqrt() / SCALE
}
