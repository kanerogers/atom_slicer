use std::collections::HashMap;

use crate::vec::Vec2;

/// 1 micrometer integer coordinate resolution (`1000 units = 1 mm`).
pub const SCALE: f64 = 1000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pt {
    pub x: i64,
    pub y: i64,
}

impl Pt {
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }

    pub fn from_mm(x: f64, y: f64) -> Self {
        Self {
            x: (x * SCALE).round() as i64,
            y: (y * SCALE).round() as i64,
        }
    }

    pub fn from_vec2(v: Vec2) -> Self {
        Self::from_mm(f64::from(v.x), f64::from(v.y))
    }

    pub fn to_mm(self) -> (f64, f64) {
        (self.x as f64 / SCALE, self.y as f64 / SCALE)
    }

    pub fn to_vec2(self) -> Vec2 {
        Vec2::new(
            (self.x as f64 / SCALE) as f32,
            (self.y as f64 / SCALE) as f32,
        )
    }

    pub fn dist_sq(self, other: Self) -> i128 {
        let dx = i128::from(other.x - self.x);
        let dy = i128::from(other.y - self.y);
        dx * dx + dy * dy
    }

    pub fn dist_mm(self, other: Self) -> f64 {
        (self.dist_sq(other) as f64).sqrt() / SCALE
    }
}

/// Closed 2D polygon ring (last vertex implicitly connects to first).
/// Convention: CCW (`signed_area > 0`) = outer boundary, CW (`signed_area < 0`) = hole.
pub type Ring = Vec<Pt>;

/// Simple polygon with one CCW outer contour and zero or more CW holes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Poly {
    pub outer: Ring,
    pub holes: Vec<Ring>,
}

/// Collection of disjoint polygons (outer + holes, supporting islands inside holes).
pub type PolySet = Vec<Poly>;

#[inline]
pub fn cross2(o: Pt, a: Pt, b: Pt) -> i128 {
    i128::from(a.x - o.x) * i128::from(b.y - o.y) - i128::from(a.y - o.y) * i128::from(b.x - o.x)
}

/// Twice the signed area in squared integer units (`> 0` for CCW, `< 0` for CW).
pub fn ring_signed_area_2x(ring: &[Pt]) -> i128 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut acc = 0i128;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        acc += i128::from(a.x) * i128::from(b.y) - i128::from(b.x) * i128::from(a.y);
    }
    acc
}

pub fn ring_area_mm2(ring: &[Pt]) -> f64 {
    ring_signed_area_2x(ring) as f64 / (2.0 * SCALE * SCALE)
}

pub fn poly_area_mm2(poly: &Poly) -> f64 {
    let mut area = ring_area_mm2(&poly.outer);
    for h in &poly.holes {
        area += ring_area_mm2(h); // holes have negative area
    }
    area
}

pub fn polyset_area_mm2(set: &PolySet) -> f64 {
    set.iter().map(poly_area_mm2).sum()
}

pub fn ring_bbox(ring: &[Pt]) -> (Pt, Pt) {
    let mut min = Pt::new(i64::MAX, i64::MAX);
    let mut max = Pt::new(i64::MIN, i64::MIN);
    for &p in ring {
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
    }
    (min, max)
}

pub fn polyset_bbox(set: &PolySet) -> Option<(Pt, Pt)> {
    let mut min = Pt::new(i64::MAX, i64::MAX);
    let mut max = Pt::new(i64::MIN, i64::MIN);
    let mut any = false;
    for poly in set {
        for &p in &poly.outer {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            any = true;
        }
    }
    any.then_some((min, max))
}

pub fn ring_perimeter_mm(ring: &[Pt]) -> f64 {
    let n = ring.len();
    if n < 2 {
        return 0.0;
    }
    let mut len = 0.0;
    for i in 0..n {
        len += ring[i].dist_mm(ring[(i + 1) % n]);
    }
    len
}

/// Exact integer winding number of `p` with respect to `ring` (`!= 0` => inside).
pub fn point_in_ring(p: Pt, ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut winding = 0i32;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a.y <= p.y {
            if b.y > p.y && cross2(a, b, p) > 0 {
                winding += 1;
            }
        } else if b.y <= p.y && cross2(a, b, p) < 0 {
            winding -= 1;
        }
    }
    winding != 0
}

/// Exact winding test for a floating-point query point (in integer units!).
pub fn point_f64_in_ring(px: f64, py: f64, ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let ax = ring[i].x as f64;
        let ay = ring[i].y as f64;
        let bx = ring[j].x as f64;
        let by = ring[j].y as f64;
        if (ay > py) != (by > py) {
            let x_cross = ax + (py - ay) * (bx - ax) / (by - ay);
            if px < x_cross {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

pub fn point_in_poly(p: Pt, poly: &Poly) -> bool {
    point_in_ring(p, &poly.outer) && !poly.holes.iter().any(|h| point_in_ring(p, h))
}

pub fn point_in_polyset(p: Pt, set: &PolySet) -> bool {
    set.iter().any(|poly| point_in_poly(p, poly))
}

pub fn point_f64_in_polyset(px: f64, py: f64, set: &PolySet) -> bool {
    set.iter().any(|poly| {
        point_f64_in_ring(px, py, &poly.outer)
            && !poly.holes.iter().any(|h| point_f64_in_ring(px, py, h))
    })
}

/// Squared distance in squared integer units from floating-point `(px, py)` to segment `(a, b)`.
#[inline]
pub fn dist_sq_point_segment_f64(px: f64, py: f64, a: Pt, b: Pt) -> f64 {
    let ax = a.x as f64;
    let ay = a.y as f64;
    let dx = b.x as f64 - ax;
    let dy = b.y as f64 - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-12 {
        let ex = px - ax;
        let ey = py - ay;
        return ex * ex + ey * ey;
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let cx = ax + t * dx - px;
    let cy = ay + t * dy - py;
    cx * cx + cy * cy
}

/// Remove consecutive duplicate vertices, 180° zero-area spikes, and collinear intermediate vertices.
/// Anchors every collinearity test to the last *kept* vertex so smooth curved arcs can never
/// cascade-collapse.
pub fn cleanup_ring(ring: &mut Ring, collinear_tol_um: i64) {
    if ring.len() < 3 {
        ring.clear();
        return;
    }
    ring.dedup();
    while ring.len() >= 2 && ring.first() == ring.last() {
        ring.pop();
    }
    if ring.len() < 3 {
        ring.clear();
        return;
    }

    let tol_sq = if collinear_tol_um > 0 {
        f64::from(collinear_tol_um as i32).powi(2)
    } else {
        0.0
    };

    // Single anchored pass per iteration: never compare against an already-dropped vertex.
    let mut changed = true;
    let mut iters = 0;
    while changed && ring.len() >= 3 && iters < 8 {
        changed = false;
        iters += 1;
        let n = ring.len();
        let mut next = Vec::with_capacity(n);
        next.push(ring[0]);

        for i in 1..n {
            let prev = *next.last().unwrap();
            let cur = ring[i];
            let nxt = if i + 1 < n { ring[i + 1] } else { next[0] };
            if cur == prev || cur == nxt {
                changed = true;
                continue;
            }
            if prev == nxt {
                changed = true;
                continue;
            }
            // Only drop if cur lies strictly on/near segment prev->nxt (not an arbitrary reflex fold)
            let dx = (nxt.x - prev.x) as f64;
            let dy = (nxt.y - prev.y) as f64;
            let l2 = dx * dx + dy * dy;
            if l2 > 1e-12 {
                let t = ((cur.x - prev.x) as f64 * dx + (cur.y - prev.y) as f64 * dy) / l2;
                if (0.0..=1.0).contains(&t) {
                    let px = prev.x as f64 + t * dx - cur.x as f64;
                    let py = prev.y as f64 + t * dy - cur.y as f64;
                    if px * px + py * py <= tol_sq {
                        changed = true;
                        continue;
                    }
                }
            }
            next.push(cur);
        }

        // Clean seam vertex next[0] against (last_kept, next[1]) once
        while next.len() >= 3 {
            let m = next.len();
            let prev = next[m - 1];
            let cur = next[0];
            let nxt = next[1];
            if cur == prev || cur == nxt || prev == nxt {
                next.remove(0);
                changed = true;
                continue;
            }
            let dx = (nxt.x - prev.x) as f64;
            let dy = (nxt.y - prev.y) as f64;
            let l2 = dx * dx + dy * dy;
            if l2 > 1e-12 {
                let t = ((cur.x - prev.x) as f64 * dx + (cur.y - prev.y) as f64 * dy) / l2;
                if (0.0..=1.0).contains(&t) {
                    let px = prev.x as f64 + t * dx - cur.x as f64;
                    let py = prev.y as f64 + t * dy - cur.y as f64;
                    if px * px + py * py <= tol_sq {
                        next.remove(0);
                        changed = true;
                        continue;
                    }
                }
            }
            break;
        }

        *ring = next;
    }

    if ring.len() < 3 || ring_signed_area_2x(ring).abs() < 4 {
        ring.clear();
    }
}

/// Simplify a closed ring with Douglas-Peucker while preserving sharp corners.
pub fn simplify_ring(ring: &[Pt], tol_um: f64) -> Ring {
    if ring.len() <= 4 || tol_um <= 0.0 {
        let mut out = ring.to_vec();
        cleanup_ring(&mut out, 1);
        return out;
    }
    // Find two farthest vertices to anchor closed DP cleanly.
    let mut anchor_a = 0usize;
    let mut best_d = -1i128;
    for (i, &p) in ring.iter().enumerate() {
        let d = ring[0].dist_sq(p);
        if d > best_d {
            best_d = d;
            anchor_a = i;
        }
    }
    let mut anchor_b = 0usize;
    best_d = -1;
    for (i, &p) in ring.iter().enumerate() {
        let d = ring[anchor_a].dist_sq(p);
        if d > best_d {
            best_d = d;
            anchor_b = i;
        }
    }
    if anchor_a == anchor_b {
        return Vec::new();
    }
    let tol_sq = tol_um * tol_um;
    let chain1 = extract_arc(ring, anchor_a, anchor_b);
    let chain2 = extract_arc(ring, anchor_b, anchor_a);
    let s1 = dp_open(&chain1, tol_sq);
    let s2 = dp_open(&chain2, tol_sq);
    let mut out = Vec::with_capacity(s1.len() + s2.len());
    out.extend_from_slice(&s1[..s1.len().saturating_sub(1)]);
    out.extend_from_slice(&s2[..s2.len().saturating_sub(1)]);
    cleanup_ring(&mut out, 1);
    out
}

fn extract_arc(ring: &[Pt], start: usize, end: usize) -> Vec<Pt> {
    let n = ring.len();
    let mut out = Vec::new();
    let mut idx = start;
    loop {
        out.push(ring[idx]);
        if idx == end {
            break;
        }
        idx = (idx + 1) % n;
    }
    out
}

fn dp_open(pts: &[Pt], tol_sq: f64) -> Vec<Pt> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let mut max_d2 = -1.0f64;
    let mut max_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d2 = dist_sq_point_segment_f64(p.x as f64, p.y as f64, a, b);
        if d2 > max_d2 {
            max_d2 = d2;
            max_idx = i;
        }
    }
    if max_d2 > tol_sq {
        let mut left = dp_open(&pts[..=max_idx], tol_sq);
        let right = dp_open(&pts[max_idx..], tol_sq);
        left.pop();
        left.extend_from_slice(&right);
        left
    } else {
        vec![a, b]
    }
}

/// Assemble arbitrary CCW outer rings and CW hole rings into a clean `PolySet` hierarchy.
/// Uses point-in-polygon nesting depth so islands inside holes become top-level `Poly` entries.
pub fn assemble_polyset(raw_rings: Vec<Ring>) -> PolySet {
    struct RingEntry {
        ring: Ring,
        area2: i128,
        bbox: (Pt, Pt),
    }

    let mut entries: Vec<RingEntry> = raw_rings
        .into_iter()
        .filter_map(|mut r| {
            cleanup_ring(&mut r, 1);
            let a = ring_signed_area_2x(&r);
            if r.len() >= 3 && a.abs() >= 100 {
                let bbox = ring_bbox(&r);
                Some(RingEntry {
                    ring: r,
                    area2: a,
                    bbox,
                })
            } else {
                None
            }
        })
        .collect();

    // Sort by descending absolute area so parents always precede children.
    entries.sort_by_key(|a| std::cmp::Reverse(a.area2.abs()));

    let n = entries.len();
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut depth: Vec<usize> = vec![0; n];

    for i in 0..n {
        let sample = entries[i].ring[0];
        let mut best_parent = None;
        for j in (0..i).rev() {
            let (bmin, bmax) = entries[j].bbox;
            if sample.x < bmin.x || sample.x > bmax.x || sample.y < bmin.y || sample.y > bmax.y {
                continue;
            }
            if point_in_ring(sample, &entries[j].ring) {
                best_parent = Some(j);
                break;
            }
        }
        if let Some(p) = best_parent {
            parent[i] = Some(p);
            depth[i] = depth[p] + 1;
        }
    }

    // Even depth -> outer contour (CCW); odd depth -> hole of its immediate parent (CW).
    let mut poly_index: Vec<Option<usize>> = vec![None; n];
    let mut result = PolySet::new();

    for i in 0..n {
        if depth[i].is_multiple_of(2) {
            let mut outer = std::mem::take(&mut entries[i].ring);
            if entries[i].area2 < 0 {
                outer.reverse();
            }
            poly_index[i] = Some(result.len());
            result.push(Poly {
                outer,
                holes: Vec::new(),
            });
        } else if let Some(p) = parent[i]
            && let Some(pi) = poly_index[p]
        {
            let mut hole = std::mem::take(&mut entries[i].ring);
            if entries[i].area2 > 0 {
                hole.reverse();
            }
            result[pi].holes.push(hole);
        }
    }

    result
}

/// Chain unordered directed 2D slice segments into closed polygon contours (`PolySet`).
pub fn chain_segments(segments: &[(Vec2, Vec2)], simplify_tol_mm: f64) -> PolySet {
    if segments.is_empty() {
        return Vec::new();
    }

    let mut edges: Vec<(Pt, Pt)> = Vec::with_capacity(segments.len());
    for &(a, b) in segments {
        let pa = Pt::from_vec2(a);
        let pb = Pt::from_vec2(b);
        if pa != pb {
            edges.push((pa, pb));
        }
    }
    if edges.is_empty() {
        return Vec::new();
    }

    // Build outgoing adjacency map: start_pt -> list of edge indices
    let mut adj: HashMap<Pt, Vec<usize>> = HashMap::with_capacity(edges.len());
    for (idx, &(a, _)) in edges.iter().enumerate() {
        adj.entry(a).or_default().push(idx);
    }

    let mut used = vec![false; edges.len()];
    let mut closed_rings: Vec<Ring> = Vec::new();
    let mut open_chains: Vec<Vec<Pt>> = Vec::new();

    // First pass: trace exact chains
    for start_idx in 0..edges.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (s, mut cur) = edges[start_idx];
        let mut chain = vec![s, cur];
        let mut closed = false;

        while let Some(candidates) = adj.get(&cur) {
            let prev = chain[chain.len() - 2];
            let next_edge = pick_next_edge(&edges, candidates, &used, prev, cur);
            let Some(ei) = next_edge else {
                break;
            };
            used[ei] = true;
            cur = edges[ei].1;
            if cur == s {
                closed = true;
                break;
            }
            chain.push(cur);
        }

        if closed && chain.len() >= 3 {
            closed_rings.push(chain);
        } else {
            open_chains.push(chain);
        }
    }

    // Second pass: stitch open chains progressively (handles tiny floating-point seams in non-watertight STLs)
    if !open_chains.is_empty() {
        for &tol_um in &[10i64, 50, 250, 1000] {
            let tol_sq = i128::from(tol_um) * i128::from(tol_um);
            let mut merged = true;
            while merged {
                merged = false;
                let mut i = 0;
                while i < open_chains.len() {
                    if open_chains[i].len() >= 3
                        && open_chains[i]
                            .first()
                            .unwrap()
                            .dist_sq(*open_chains[i].last().unwrap())
                            <= tol_sq
                    {
                        let mut c = open_chains.swap_remove(i);
                        c.pop();
                        closed_rings.push(c);
                        merged = true;
                        continue;
                    }
                    let tail = *open_chains[i].last().unwrap();
                    let mut best_j = None;
                    let mut best_d = tol_sq + 1;
                    for (j, other) in open_chains.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        let d = tail.dist_sq(other[0]);
                        if d < best_d {
                            best_d = d;
                            best_j = Some(j);
                        }
                    }
                    if let Some(j) = best_j {
                        let other = if j > i {
                            open_chains.remove(j)
                        } else {
                            let o = open_chains.remove(j);
                            i -= 1;
                            o
                        };
                        open_chains[i].extend_from_slice(&other[1..]);
                        merged = true;
                    } else {
                        i += 1;
                    }
                }
            }
        }
        // Close any remaining large open loop if it has reasonable span
        for mut chain in open_chains {
            if chain.len() >= 3 {
                closed_rings.push(chain);
            } else {
                chain.clear();
            }
        }
    }

    let tol_um = simplify_tol_mm * SCALE;
    let simplified: Vec<Ring> = closed_rings
        .into_iter()
        .map(|r| simplify_ring(&r, tol_um))
        .filter(|r| r.len() >= 3)
        .collect();

    assemble_polyset(simplified)
}

fn pick_next_edge(
    edges: &[(Pt, Pt)],
    candidates: &[usize],
    used: &[bool],
    prev: Pt,
    cur: Pt,
) -> Option<usize> {
    let mut best = None;
    let mut best_angle = f64::INFINITY;
    let in_dx = (cur.x - prev.x) as f64;
    let in_dy = (cur.y - prev.y) as f64;
    let in_ang = (-in_dy).atan2(-in_dx); // reverse incoming direction

    for &ei in candidates {
        if used[ei] {
            continue;
        }
        let nxt = edges[ei].1;
        if nxt == cur {
            continue;
        }
        let out_ang = ((nxt.y - cur.y) as f64).atan2((nxt.x - cur.x) as f64);
        // Turn angle clockwise from reverse incoming -> smallest positive picks sharpest right turn
        let mut diff = in_ang - out_ang;
        if diff <= 0.0 {
            diff += std::f64::consts::TAU;
        }
        if diff < best_angle {
            best_angle = diff;
            best = Some(ei);
        }
    }
    best
}
