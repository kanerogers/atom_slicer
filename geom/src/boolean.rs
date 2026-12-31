use std::collections::{HashMap, HashSet};

use crate::poly::{PolySet, Pt, Ring, assemble_polyset, cleanup_ring};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Intersection,
    Difference,
    Xor,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TaggedSeg {
    pub a: Pt,
    pub b: Pt,
    pub tag: u8, // 0 = subject, 1 = clip
}

/// Perform an exact integer-coordinate 2D boolean operation on two `PolySet`s.
pub fn boolean(subject: &PolySet, clip: &PolySet, op: BoolOp) -> PolySet {
    if subject.is_empty() {
        return match op {
            BoolOp::Union | BoolOp::Xor => clean(clip),
            BoolOp::Intersection | BoolOp::Difference => Vec::new(),
        };
    }
    if clip.is_empty() {
        return match op {
            BoolOp::Union | BoolOp::Difference | BoolOp::Xor => clean(subject),
            BoolOp::Intersection => Vec::new(),
        };
    }

    // Fast AABB disjoint check
    if let (Some((smin, smax)), Some((cmin, cmax))) = (
        crate::poly::polyset_bbox(subject),
        crate::poly::polyset_bbox(clip),
    ) && (smax.x < cmin.x || cmax.x < smin.x || smax.y < cmin.y || cmax.y < smin.y)
    {
        return match op {
            BoolOp::Intersection => Vec::new(),
            BoolOp::Difference => subject.clone(),
            BoolOp::Union | BoolOp::Xor => {
                let mut out = subject.clone();
                out.extend(clip.iter().cloned());
                out
            }
        };
    }

    let mut segs = Vec::new();
    push_polyset_segs(subject, 0, &mut segs);
    push_polyset_segs(clip, 1, &mut segs);
    arrange_and_extract(segs, op)
}

/// Self-union / clean a `PolySet` so all contours are simple, non-overlapping, and properly nested.
pub fn clean(set: &PolySet) -> PolySet {
    if set.is_empty() {
        return Vec::new();
    }
    let mut segs = Vec::new();
    push_polyset_segs(set, 0, &mut segs);
    arrange_and_extract(segs, BoolOp::Union)
}

/// Union a slice of `PolySet`s efficiently in a single planar arrangement.
pub fn union_all(sets: &[PolySet]) -> PolySet {
    let mut segs = Vec::new();
    for set in sets {
        push_polyset_segs(set, 0, &mut segs);
    }
    if segs.is_empty() {
        return Vec::new();
    }
    arrange_and_extract(segs, BoolOp::Union)
}

fn push_polyset_segs(set: &PolySet, tag: u8, out: &mut Vec<TaggedSeg>) {
    for poly in set {
        push_ring_segs(&poly.outer, tag, out);
        for hole in &poly.holes {
            push_ring_segs(hole, tag, out);
        }
    }
}

fn push_ring_segs(ring: &[Pt], tag: u8, out: &mut Vec<TaggedSeg>) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a != b {
            out.push(TaggedSeg { a, b, tag });
        }
    }
}

/// Canonical order for undirected edge keys: `lo.y < hi.y`, or `lo.y == hi.y && lo.x < hi.x`.
#[inline]
fn canon_edge(a: Pt, b: Pt) -> (Pt, Pt, i32) {
    if a.y < b.y || (a.y == b.y && a.x < b.x) {
        (a, b, 1)
    } else {
        (b, a, -1)
    }
}

/// Split a set of segments at all pairwise intersections (including T-junctions & collinear overlaps)
/// using a uniform spatial grid for O(N + K) performance.
pub(crate) fn split_segments(mut segs: Vec<TaggedSeg>) -> Vec<TaggedSeg> {
    if segs.len() <= 1 {
        return segs;
    }

    // Up to 3 snap-rounding passes ensure integer-rounded intersections introduce zero new crossings.
    for _pass in 0..3 {
        let n = segs.len();
        let cell_size = choose_cell_size(&segs);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(n * 2);

        let mut bboxes = Vec::with_capacity(n);
        for (i, s) in segs.iter().enumerate() {
            let min_x = s.a.x.min(s.b.x);
            let max_x = s.a.x.max(s.b.x);
            let min_y = s.a.y.min(s.b.y);
            let max_y = s.a.y.max(s.b.y);
            bboxes.push((min_x, max_x, min_y, max_y));

            let cx0 = min_x.div_euclid(cell_size);
            let cx1 = max_x.div_euclid(cell_size);
            let cy0 = min_y.div_euclid(cell_size);
            let cy1 = max_y.div_euclid(cell_size);
            // Cap super-long segments from exploding cell counts by stepping gracefully
            if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) <= 256 {
                for cx in cx0..=cx1 {
                    for cy in cy0..=cy1 {
                        grid.entry((cx, cy)).or_default().push(i);
                    }
                }
            } else {
                // Walk cells along the segment using DDA
                visit_segment_cells(s.a, s.b, cell_size, |cx, cy| {
                    grid.entry((cx, cy)).or_default().push(i);
                });
            }
        }

        let mut splits: Vec<Vec<Pt>> = vec![Vec::new(); n];
        let mut tested: HashSet<(usize, usize)> = HashSet::with_capacity(n * 4);
        let mut any_split = false;

        for bucket in grid.values() {
            let m = bucket.len();
            if m < 2 {
                continue;
            }
            for bi in 0..m {
                let i = bucket[bi];
                let (ax0, ax1, ay0, ay1) = bboxes[i];
                for &j in &bucket[(bi + 1)..m] {
                    let pair = if i < j { (i, j) } else { (j, i) };
                    if !tested.insert(pair) {
                        continue;
                    }
                    let (bx0, bx1, by0, by1) = bboxes[j];
                    if ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0 {
                        continue;
                    }
                    let si = segs[i];
                    let sj = segs[j];
                    let (lo_idx, hi_idx) = if i < j { (i, j) } else { (j, i) };
                    let (left, right) = splits.split_at_mut(hi_idx);
                    let (sa, sb) = if i < j {
                        (&mut left[lo_idx], &mut right[0])
                    } else {
                        (&mut right[0], &mut left[lo_idx])
                    };
                    if collect_segment_splits(si.a, si.b, sj.a, sj.b, sa, sb) {
                        any_split = true;
                    }
                }
            }
        }

        if !any_split {
            break;
        }

        let mut next_segs = Vec::with_capacity(n + n / 4);
        for (i, s) in segs.into_iter().enumerate() {
            let pts = &mut splits[i];
            if pts.is_empty() {
                next_segs.push(s);
                continue;
            }
            // Sort split points strictly along segment s.a -> s.b
            pts.sort_by_key(|&p| s.a.dist_sq(p));
            pts.dedup();
            let mut prev = s.a;
            for &p in pts.iter() {
                if p != prev && p != s.b {
                    next_segs.push(TaggedSeg {
                        a: prev,
                        b: p,
                        tag: s.tag,
                    });
                    prev = p;
                }
            }
            if prev != s.b {
                next_segs.push(TaggedSeg {
                    a: prev,
                    b: s.b,
                    tag: s.tag,
                });
            }
        }
        segs = next_segs;
    }

    segs
}

fn choose_cell_size(segs: &[TaggedSeg]) -> i64 {
    let mut sum = 0i128;
    for s in segs {
        sum += i128::from((s.b.x - s.a.x).abs() + (s.b.y - s.a.y).abs());
    }
    let avg = (sum / (segs.len().max(1) as i128)) as i64;
    (avg * 2).clamp(1000, 10_000)
}

pub(crate) fn visit_segment_cells(a: Pt, b: Pt, cell_size: i64, mut f: impl FnMut(i64, i64)) {
    let mut cx = a.x.div_euclid(cell_size);
    let mut cy = a.y.div_euclid(cell_size);
    let end_cx = b.x.div_euclid(cell_size);
    let end_cy = b.y.div_euclid(cell_size);
    f(cx, cy);
    if cx == end_cx && cy == end_cy {
        return;
    }
    let dx = (b.x - a.x) as f64;
    let dy = (b.y - a.y) as f64;
    let step_x = if end_cx > cx {
        1
    } else if end_cx < cx {
        -1
    } else {
        0
    };
    let step_y = if end_cy > cy {
        1
    } else if end_cy < cy {
        -1
    } else {
        0
    };

    let next_bound = |c: i64, step: i64| -> f64 {
        if step > 0 {
            ((c + 1) * cell_size) as f64
        } else {
            (c * cell_size) as f64
        }
    };

    let mut t_max_x = if step_x != 0 {
        (next_bound(cx, step_x) - a.x as f64) / dx
    } else {
        f64::INFINITY
    };
    let mut t_max_y = if step_y != 0 {
        (next_bound(cy, step_y) - a.y as f64) / dy
    } else {
        f64::INFINITY
    };
    let t_delta_x = if step_x != 0 {
        (cell_size as f64 / dx).abs()
    } else {
        f64::INFINITY
    };
    let t_delta_y = if step_y != 0 {
        (cell_size as f64 / dy).abs()
    } else {
        f64::INFINITY
    };

    let max_steps = ((end_cx - cx).abs() + (end_cy - cy).abs() + 2) as usize;
    for _ in 0..max_steps {
        if cx == end_cx && cy == end_cy {
            break;
        }
        if t_max_x < t_max_y {
            cx += step_x;
            t_max_x += t_delta_x;
        } else {
            cy += step_y;
            t_max_y += t_delta_y;
        }
        f(cx, cy);
    }
}

#[inline]
fn orient(a: Pt, b: Pt, c: Pt) -> i128 {
    i128::from(b.x - a.x) * i128::from(c.y - a.y) - i128::from(b.y - a.y) * i128::from(c.x - a.x)
}

#[inline]
fn on_segment_interior(a: Pt, b: Pt, p: Pt) -> bool {
    p != a
        && p != b
        && p.x >= a.x.min(b.x)
        && p.x <= a.x.max(b.x)
        && p.y >= a.y.min(b.y)
        && p.y <= a.y.max(b.y)
        && orient(a, b, p) == 0
}

fn collect_segment_splits(
    a: Pt,
    b: Pt,
    c: Pt,
    d: Pt,
    splits_ab: &mut Vec<Pt>,
    splits_cd: &mut Vec<Pt>,
) -> bool {
    // Share exact endpoint with non-collinear lines -> no split needed
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);

    // Proper crossing
    if ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)) {
        let abx = i128::from(b.x - a.x);
        let aby = i128::from(b.y - a.y);
        let cdx = i128::from(d.x - c.x);
        let cdy = i128::from(d.y - c.y);
        let denom = abx * cdy - aby * cdx;
        if denom != 0 {
            let num = i128::from(c.x - a.x) * cdy - i128::from(c.y - a.y) * cdx;
            let t = num as f64 / denom as f64;
            let ix = a.x + ((abx as f64) * t).round() as i64;
            let iy = a.y + ((aby as f64) * t).round() as i64;
            let p = Pt::new(ix, iy);
            let mut added = false;
            if p != a && p != b {
                splits_ab.push(p);
                added = true;
            }
            if p != c && p != d {
                splits_cd.push(p);
                added = true;
            }
            return added;
        }
    }

    // Collinear or endpoint touching interior
    let mut added = false;
    if o1 == 0 && on_segment_interior(a, b, c) {
        splits_ab.push(c);
        added = true;
    }
    if o2 == 0 && on_segment_interior(a, b, d) {
        splits_ab.push(d);
        added = true;
    }
    if o3 == 0 && on_segment_interior(c, d, a) {
        splits_cd.push(a);
        added = true;
    }
    if o4 == 0 && on_segment_interior(c, d, b) {
        splits_cd.push(b);
        added = true;
    }
    added
}

struct CanonEdge {
    lo: Pt,
    hi: Pt,
    ds: i32,
    dc: i32,
}

fn arrange_and_extract(segs: Vec<TaggedSeg>, op: BoolOp) -> PolySet {
    let split = split_segments(segs);
    let mut edge_map: HashMap<(Pt, Pt), (i32, i32)> = HashMap::with_capacity(split.len());
    for s in split {
        if s.a == s.b {
            continue;
        }
        let (lo, hi, dir) = canon_edge(s.a, s.b);
        let entry = edge_map.entry((lo, hi)).or_insert((0, 0));
        if s.tag == 0 {
            entry.0 += dir;
        } else {
            entry.1 += dir;
        }
    }

    let edges: Vec<CanonEdge> = edge_map
        .into_iter()
        .filter(|&(_, (ds, dc))| ds != 0 || dc != 0)
        .map(|((lo, hi), (ds, dc))| CanonEdge { lo, hi, ds, dc })
        .collect();

    if edges.is_empty() {
        return Vec::new();
    }

    // Build Y-row buckets for fast +X horizontal ray winding, and X-col buckets for horizontal edges.
    let bucket_span = 2000i64; // 2 mm bands
    let mut y_buckets: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut x_buckets: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, e) in edges.iter().enumerate() {
        if e.lo.y < e.hi.y {
            let b0 = (2 * e.lo.y).div_euclid(bucket_span);
            let b1 = (2 * e.hi.y).div_euclid(bucket_span);
            for b in b0..=b1 {
                y_buckets.entry(b).or_default().push(idx);
            }
        }
        if e.lo.x != e.hi.x {
            let min_x = e.lo.x.min(e.hi.x);
            let max_x = e.lo.x.max(e.hi.x);
            let b0 = (2 * min_x).div_euclid(bucket_span);
            let b1 = (2 * max_x).div_euclid(bucket_span);
            for b in b0..=b1 {
                x_buckets.entry(b).or_default().push(idx);
            }
        }
    }

    let mut boundary: Vec<(Pt, Pt)> = Vec::new();
    for (idx, e) in edges.iter().enumerate() {
        let mx2 = i128::from(e.lo.x) + i128::from(e.hi.x);
        let my2 = i128::from(e.lo.y) + i128::from(e.hi.y);

        let (ws_left, wc_left, ws_right, wc_right) = if e.lo.y < e.hi.y {
            // Cast +X ray from midpoint to find winding on RIGHT (+X) side of upward edge lo->hi.
            let mut ws_r = 0i32;
            let mut wc_r = 0i32;
            let bucket_id = (my2 as i64).div_euclid(bucket_span);
            if let Some(cands) = y_buckets.get(&bucket_id) {
                for &j in cands {
                    if j == idx {
                        continue;
                    }
                    let o = &edges[j];
                    let ay2 = i128::from(o.lo.y) * 2;
                    let by2 = i128::from(o.hi.y) * 2;
                    if ay2 <= my2 && my2 < by2 {
                        let ax2 = i128::from(o.lo.x) * 2;
                        let bx2 = i128::from(o.hi.x) * 2;
                        // o is strictly to the +X side of m iff (o.hi - o.lo) x (m - o.lo) > 0
                        let cross = (bx2 - ax2) * (my2 - ay2) - (by2 - ay2) * (mx2 - ax2);
                        if cross > 0 {
                            ws_r += o.ds;
                            wc_r += o.dc;
                        }
                    }
                }
            }
            (ws_r + e.ds, wc_r + e.dc, ws_r, wc_r)
        } else {
            // Horizontal edge: lo.x < hi.x, LEFT is +Y, RIGHT is -Y.
            // Cast +Y ray from midpoint to find winding on LEFT (+Y) side.
            let mut ws_l = 0i32;
            let mut wc_l = 0i32;
            let bucket_id = (mx2 as i64).div_euclid(bucket_span);
            if let Some(cands) = x_buckets.get(&bucket_id) {
                for &j in cands {
                    if j == idx {
                        continue;
                    }
                    let o = &edges[j];
                    let (a, b, sgn) = if o.lo.x < o.hi.x {
                        (o.lo, o.hi, 1)
                    } else {
                        (o.hi, o.lo, -1)
                    };
                    let ax2 = i128::from(a.x) * 2;
                    let bx2 = i128::from(b.x) * 2;
                    if ax2 <= mx2 && mx2 < bx2 {
                        let ay2 = i128::from(a.y) * 2;
                        let by2 = i128::from(b.y) * 2;
                        // o is strictly above (+Y) of m iff (b - a) x (m - a) < 0
                        let cross = (bx2 - ax2) * (my2 - ay2) - (by2 - ay2) * (mx2 - ax2);
                        if cross < 0 {
                            ws_l -= o.ds * sgn;
                            wc_l -= o.dc * sgn;
                        }
                    }
                }
            }
            (ws_l, wc_l, ws_l - e.ds, wc_l - e.dc)
        };

        let in_left = eval_op(op, ws_left > 0, wc_left > 0);
        let in_right = eval_op(op, ws_right > 0, wc_right > 0);

        if in_left && !in_right {
            boundary.push((e.lo, e.hi));
        } else if !in_left && in_right {
            boundary.push((e.hi, e.lo));
        }
    }

    let rings = extract_cycles(&boundary);
    assemble_polyset(rings)
}

#[inline]
fn eval_op(op: BoolOp, in_sub: bool, in_clip: bool) -> bool {
    match op {
        BoolOp::Union => in_sub || in_clip,
        BoolOp::Intersection => in_sub && in_clip,
        BoolOp::Difference => in_sub && !in_clip,
        BoolOp::Xor => in_sub != in_clip,
    }
}

/// Extract simple non-crossing closed cycles from directed boundary edges (solid on left).
pub(crate) fn extract_cycles(edges: &[(Pt, Pt)]) -> Vec<Ring> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut adj: HashMap<Pt, Vec<usize>> = HashMap::with_capacity(edges.len());
    for (idx, &(a, _)) in edges.iter().enumerate() {
        adj.entry(a).or_default().push(idx);
    }

    let mut used = vec![false; edges.len()];
    let mut rings = Vec::new();
    let mut open_chains: Vec<Vec<Pt>> = Vec::new();

    for start_idx in 0..edges.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (start, mut cur) = edges[start_idx];
        let mut chain = vec![start, cur];
        let mut closed = false;

        while let Some(cands) = adj.get(&cur) {
            let prev = chain[chain.len() - 2];
            let Some(next_idx) = pick_rightmost_unused(edges, cands, &used, prev, cur) else {
                break;
            };
            used[next_idx] = true;
            cur = edges[next_idx].1;
            if cur == start {
                closed = true;
                break;
            }
            // Guard against sub-loop revisit at pinch vertices
            if let Some(pos) = chain.iter().position(|&p| p == cur) {
                let mut sub = chain.split_off(pos);
                cleanup_ring(&mut sub, 1);
                if sub.len() >= 3 {
                    rings.push(sub);
                }
                if cur == start {
                    closed = true;
                    break;
                }
                chain.push(cur);
                continue;
            }
            chain.push(cur);
        }

        if closed {
            cleanup_ring(&mut chain, 1);
            if chain.len() >= 3 {
                rings.push(chain);
            }
        } else if chain.len() >= 2 {
            open_chains.push(chain);
        }
    }

    // Stitch any rare 1-5 um snapped open ends from triple intersections
    if !open_chains.is_empty() {
        for &tol_um in &[5i64, 25, 100] {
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
                        cleanup_ring(&mut c, 1);
                        if c.len() >= 3 {
                            rings.push(c);
                        }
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
    }

    rings
}

fn pick_rightmost_unused(
    edges: &[(Pt, Pt)],
    cands: &[usize],
    used: &[bool],
    prev: Pt,
    cur: Pt,
) -> Option<usize> {
    let mut best = None;
    let mut best_angle = f64::INFINITY;
    let rev_in = ((prev.y - cur.y) as f64).atan2((prev.x - cur.x) as f64);

    for &ei in cands {
        if used[ei] {
            continue;
        }
        let nxt = edges[ei].1;
        if nxt == cur {
            continue;
        }
        let out_ang = ((nxt.y - cur.y) as f64).atan2((nxt.x - cur.x) as f64);
        let mut diff = rev_in - out_ang;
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
