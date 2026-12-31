use std::collections::{HashMap, HashSet};

use crate::boolean::{TaggedSeg, clean, extract_cycles, split_segments, visit_segment_cells};
use crate::poly::{
    PolySet, Pt, SCALE, assemble_polyset, dist_sq_point_segment_f64, point_f64_in_polyset,
};

/// Exact 2D morphological offset of a `PolySet` by `delta_mm`.
/// - `delta_mm < 0.0`: inward erosion (walls, infill core, elephant foot compensation)
/// - `delta_mm > 0.0`: outward dilation (brim, support XY expansion, skirt)
///
/// Uses miter-trimmed shifted edges at contracting corners (with iterative collapse of
/// swallowed sliver edges) and circumscribed tangent circular arcs at expanding corners,
/// followed by planar arrangement splitting and spatial-grid distance filtering so output
/// is self-intersection-free, bowtie-free, hole-safe, and gap-free even on dense curves.
pub fn offset_polyset(set: &PolySet, delta_mm: f64) -> PolySet {
    if set.is_empty() {
        return Vec::new();
    }
    if delta_mm.abs() < 1e-5 {
        return clean(set);
    }

    let delta_um = delta_mm * SCALE;
    let d = delta_um.abs();
    let erode = delta_mm < 0.0;

    // Step 1: Collect candidate offset boundary segments.
    let mut candidates: Vec<TaggedSeg> = Vec::new();
    for poly in set {
        emit_ring_offset_candidates(&poly.outer, delta_um, &mut candidates);
        for hole in &poly.holes {
            emit_ring_offset_candidates(hole, delta_um, &mut candidates);
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    // Step 2: Split all candidate segments at every pairwise intersection.
    let split = split_segments(candidates);

    // Step 3: Build spatial index over original edges for fast midpoint distance queries.
    let orig_index = EdgeDistanceIndex::new(set, d);

    // Step 4: Keep only directed sub-segments lying on the true morphological boundary.
    // Tolerance covers 1 um integer rounding on endpoints/midpoints.
    let tol = 4.5f64;
    let min_d_sq = (d - tol).max(0.0).powi(2);

    let mut seen: HashSet<(Pt, Pt)> = HashSet::with_capacity(split.len());
    let mut surviving: Vec<(Pt, Pt)> = Vec::with_capacity(split.len());

    for seg in split {
        if seg.a == seg.b {
            continue;
        }
        let mx = 0.5 * (seg.a.x as f64 + seg.b.x as f64);
        let my = 0.5 * (seg.a.y as f64 + seg.b.y as f64);

        let inside = point_f64_in_polyset(mx, my, set);
        if erode != inside {
            continue;
        }
        if !orig_index.all_edges_at_least(mx, my, min_d_sq) {
            continue;
        }
        if seen.insert((seg.a, seg.b)) {
            surviving.push((seg.a, seg.b));
        }
    }

    if surviving.is_empty() {
        return Vec::new();
    }

    // Remove exact opposite overlapping pairs if any
    let edge_set: HashSet<(Pt, Pt)> = surviving.iter().copied().collect();
    let filtered: Vec<(Pt, Pt)> = surviving
        .into_iter()
        .filter(|&(a, b)| !edge_set.contains(&(b, a)))
        .collect();

    let rings = extract_cycles(&filtered);
    assemble_polyset(rings)
}

#[derive(Clone, Copy)]
struct OffsetEdge {
    a: Pt,
    b: Pt,
    // Unit tangent along a -> b
    tx: f64,
    ty: f64,
    // Unit right (outward) normal
    nx: f64,
    ny: f64,
    // Un-trimmed shifted endpoints in continuous um
    sa: (f64, f64),
    sb: (f64, f64),
}

impl OffsetEdge {
    fn from_pts(a: Pt, b: Pt, delta_um: f64) -> Option<Self> {
        let dx = (b.x - a.x) as f64;
        let dy = (b.y - a.y) as f64;
        let len = dx.hypot(dy);
        if len < 1e-6 {
            return None;
        }
        let tx = dx / len;
        let ty = dy / len;
        let nx = ty;
        let ny = -tx;
        let ox = delta_um * nx;
        let oy = delta_um * ny;
        Some(Self {
            a,
            b,
            tx,
            ty,
            nx,
            ny,
            sa: (a.x as f64 + ox, a.y as f64 + oy),
            sb: (b.x as f64 + ox, b.y as f64 + oy),
        })
    }
}

/// Exact intersection of two shifted lines `e0` and `e1` (returns None if nearly parallel).
fn line_intersection(e0: &OffsetEdge, e1: &OffsetEdge) -> Option<(f64, f64)> {
    let denom = e0.tx * e1.ty - e0.ty * e1.tx;
    if denom.abs() < 1e-9 {
        return None;
    }
    let rx = e1.sa.0 - e0.sa.0;
    let ry = e1.sa.1 - e0.sa.1;
    let t = (rx * e1.ty - ry * e1.tx) / denom;
    Some((e0.sa.0 + t * e0.tx, e0.sa.1 + t * e0.ty))
}

fn emit_ring_offset_candidates(ring: &[Pt], delta_um: f64, out: &mut Vec<TaggedSeg>) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    let d = delta_um.abs();
    let sgn = if delta_um >= 0.0 { 1.0 } else { -1.0 };

    let mut edges: Vec<OffsetEdge> = Vec::with_capacity(n);
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if let Some(e) = OffsetEdge::from_pts(a, b, delta_um) {
            edges.push(e);
        }
    }
    if edges.len() < 3 {
        return;
    }

    // Iteratively compute contracting-corner miter intersections and drop any short edge
    // completely swallowed (inverted) by adjacent contracting miters (common on dense CAD meshes).
    let miter_limit_sq = (d * 2.5).powi(2);
    let mut trimmed: Vec<((f64, f64), (f64, f64))>;
    let mut corner_is_miter: Vec<bool>;

    loop {
        let m = edges.len();
        if m < 3 {
            return;
        }
        corner_is_miter = vec![false; m];
        let mut corner_pt = vec![(0.0f64, 0.0f64); m];

        for i in 0..m {
            let prev = (i + m - 1) % m;
            let e_prev = &edges[prev];
            let e_cur = &edges[i];
            let cross = e_prev.nx * e_cur.ny - e_prev.ny * e_cur.nx;
            let dot = e_prev.nx * e_cur.nx + e_prev.ny * e_cur.ny;

            // Contracting corner (or nearly collinear joint): join shifted lines at exact intersection
            if cross * sgn <= 1e-6 && dot > -0.92 {
                if let Some(p) = line_intersection(e_prev, e_cur) {
                    // Check distance from the corner's anchor (midpoint of e_prev.sb and e_cur.sa)
                    let ax = 0.5 * (e_prev.sb.0 + e_cur.sa.0);
                    let ay = 0.5 * (e_prev.sb.1 + e_cur.sa.1);
                    let dx = p.0 - ax;
                    let dy = p.1 - ay;
                    if dx * dx + dy * dy <= miter_limit_sq {
                        corner_is_miter[i] = true;
                        corner_pt[i] = p;
                    }
                } else if dot > 0.999 {
                    // Virtually parallel collinear continuation: meet at midpoint
                    corner_is_miter[i] = true;
                    corner_pt[i] = (
                        0.5 * (e_prev.sb.0 + e_cur.sa.0),
                        0.5 * (e_prev.sb.1 + e_cur.sa.1),
                    );
                }
            }
        }

        trimmed = Vec::with_capacity(m);
        let mut drop_mask = vec![false; m];
        let mut any_dropped = false;

        for i in 0..m {
            let next = (i + 1) % m;
            let start = if corner_is_miter[i] {
                corner_pt[i]
            } else {
                edges[i].sa
            };
            let end = if corner_is_miter[next] {
                corner_pt[next]
            } else {
                edges[i].sb
            };
            let proj = (end.0 - start.0) * edges[i].tx + (end.1 - start.1) * edges[i].ty;
            if proj <= 0.5 {
                // Edge was swallowed by contracting corners; drop it so neighbors miter directly.
                drop_mask[i] = true;
                any_dropped = true;
            }
            trimmed.push((start, end));
        }

        if !any_dropped {
            break;
        }
        let next_edges: Vec<OffsetEdge> = edges
            .into_iter()
            .zip(drop_mask)
            .filter_map(|(e, drop)| (!drop).then_some(e))
            .collect();
        edges = next_edges;
    }

    let m = edges.len();
    let mut rounded: Vec<(Pt, Pt)> = Vec::with_capacity(m);
    for &(s, e) in &trimmed {
        let sa = Pt::new(s.0.round() as i64, s.1.round() as i64);
        let sb = Pt::new(e.0.round() as i64, e.1.round() as i64);
        rounded.push((sa, sb));
        if sa != sb {
            out.push(TaggedSeg {
                a: sa,
                b: sb,
                tag: 0,
            });
        }
    }

    // Emit circumscribed tangent arcs at expanding corners so every point on the arc has dist >= d.
    // Target <= 6 um radial overshoot on circumscribed chords: d*(1/cos(half) - 1) <= 6 um
    let max_step_rad = if d > 20.0 {
        let cos_h = (d / (d + 6.0)).clamp(0.5, 0.9999);
        (2.0 * cos_h.acos()).clamp(0.18, 0.55)
    } else {
        0.55
    };

    for i in 0..m {
        if corner_is_miter[i] {
            continue;
        }
        let prev = (i + m - 1) % m;
        let e_prev = &edges[prev];
        let e_cur = &edges[i];
        let cross = e_prev.nx * e_cur.ny - e_prev.ny * e_cur.nx;

        let start_pt = rounded[prev].1;
        let end_pt = rounded[i].0;
        if start_pt == end_pt {
            continue;
        }

        // Only emit circular arc on genuine expanding corners sharing original vertex
        if cross * sgn <= 1e-6 || e_prev.b != e_cur.a {
            continue;
        }

        let v = e_cur.a;
        let (ux0, uy0) = (e_prev.nx * sgn, e_prev.ny * sgn);
        let (ux1, uy1) = (e_cur.nx * sgn, e_cur.ny * sgn);
        let ang0 = uy0.atan2(ux0);
        let mut sweep = (ux0 * uy1 - uy0 * ux1).atan2(ux0 * ux1 + uy0 * uy1);
        if sgn > 0.0 && sweep < 0.0 {
            sweep += std::f64::consts::TAU;
        } else if sgn < 0.0 && sweep > 0.0 {
            sweep -= std::f64::consts::TAU;
        }
        if sweep.abs() < 1e-4 {
            continue;
        }

        let steps = (sweep.abs() / max_step_rad).ceil().clamp(1.0, 24.0) as usize;
        let step_ang = sweep / (steps as f64);
        let r_corner = d / (step_ang * 0.5).cos();

        let mut prev_pt = start_pt;
        for k in 0..steps {
            let ang = ang0 + (k as f64 + 0.5) * step_ang;
            let corner = Pt::new(
                (v.x as f64 + r_corner * ang.cos()).round() as i64,
                (v.y as f64 + r_corner * ang.sin()).round() as i64,
            );
            if corner != prev_pt {
                out.push(TaggedSeg {
                    a: prev_pt,
                    b: corner,
                    tag: 0,
                });
                prev_pt = corner;
            }
        }
        if prev_pt != end_pt {
            out.push(TaggedSeg {
                a: prev_pt,
                b: end_pt,
                tag: 0,
            });
        }
    }
}

struct EdgeDistanceIndex {
    edges: Vec<(Pt, Pt)>,
    cell_size: i64,
    grid: HashMap<(i64, i64), Vec<usize>>,
    search_radius_cells: i64,
}

impl EdgeDistanceIndex {
    fn new(set: &PolySet, offset_um: f64) -> Self {
        let mut edges = Vec::new();
        for poly in set {
            collect_ring_edges(&poly.outer, &mut edges);
            for h in &poly.holes {
                collect_ring_edges(h, &mut edges);
            }
        }
        let cell_size = (offset_um.ceil() as i64).clamp(500, 8000);
        let search_radius_cells = ((offset_um / cell_size as f64).ceil() as i64).max(1);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(edges.len() * 2);

        for (idx, &(a, b)) in edges.iter().enumerate() {
            visit_segment_cells(a, b, cell_size, |cx, cy| {
                grid.entry((cx, cy)).or_default().push(idx);
            });
        }

        Self {
            edges,
            cell_size,
            grid,
            search_radius_cells,
        }
    }

    fn all_edges_at_least(&self, px: f64, py: f64, min_d_sq: f64) -> bool {
        let cx = (px.floor() as i64).div_euclid(self.cell_size);
        let cy = (py.floor() as i64).div_euclid(self.cell_size);
        let r = self.search_radius_cells;
        for gx in (cx - r)..=(cx + r) {
            for gy in (cy - r)..=(cy + r) {
                if let Some(bucket) = self.grid.get(&(gx, gy)) {
                    for &ei in bucket {
                        let (a, b) = self.edges[ei];
                        if dist_sq_point_segment_f64(px, py, a, b) < min_d_sq {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

fn collect_ring_edges(ring: &[Pt], out: &mut Vec<(Pt, Pt)>) {
    let n = ring.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a != b {
            out.push((a, b));
        }
    }
}
