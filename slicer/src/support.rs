use std::f64::consts::TAU;

use geom::{
    BoolOp, Poly, PolySet, Pt, SCALE, boolean, offset_polyset, polyset_area_mm2, polyset_bbox,
    union_all,
};
use profile::{SliceConfig, SupportType};

#[derive(Clone, Debug, Default)]
pub struct LayerSupport {
    pub body: PolySet,
    pub interface: PolySet,
}

/// Generate per-layer support body & dense interface regions for either `Normal` or `Tree` supports.
pub fn generate_supports(
    model_layers: &[PolySet],
    layer_heights: &[f32],
    cfg: &SliceConfig,
) -> Vec<LayerSupport> {
    let n = model_layers.len();
    let mut out = vec![LayerSupport::default(); n];
    if cfg.support == SupportType::None || n < 2 {
        return out;
    }

    let threshold_rad = f64::from(cfg.support_threshold_deg.clamp(5.0, 80.0)).to_radians();
    let z_gap_layers = (cfg.support_top_z_distance_mm / cfg.process.layer_height_mm.max(0.05))
        .round()
        .max(1.0) as usize;
    let interface_layers = usize::from(cfg.support_interface_layers).max(1);
    let xy_gap = f64::from(cfg.support_xy_distance_mm.max(0.2));

    // Step 1: Detect overhanging regions on each layer i >= 1.
    let mut overhangs: Vec<PolySet> = vec![Vec::new(); n];
    for i in 1..n {
        if model_layers[i].is_empty() {
            continue;
        }
        let step_dist = f64::from(layer_heights[i]) / threshold_rad.tan();
        let supported_envelope = offset_polyset(&model_layers[i - 1], step_dist);
        let raw_overhang = boolean(&model_layers[i], &supported_envelope, BoolOp::Difference);
        // Filter out tiny micro-slivers (< 0.4 mm^2)
        let significant: PolySet = raw_overhang
            .into_iter()
            .filter(|p| geom::poly::poly_area_mm2(p) > 0.4)
            .collect();
        overhangs[i] = significant;
    }

    let any_overhang = overhangs.iter().any(|o| !o.is_empty());
    if !any_overhang {
        return out;
    }

    match cfg.support {
        SupportType::None => out,
        SupportType::Normal => {
            // Project overhangs top-down with Z-gap clearance and XY clearance from model walls
            let mut active_proj: PolySet = Vec::new();
            let mut roof_countdown: Vec<PolySet> = vec![Vec::new(); n];

            for i in (0..n).rev() {
                // Any overhang at layer `i + z_gap_layers` starts needing support at layer `i`
                let src_idx = i + z_gap_layers;
                if src_idx < n && !overhangs[src_idx].is_empty() {
                    let expanded = offset_polyset(&overhangs[src_idx], 0.3);
                    active_proj = boolean(&active_proj, &expanded, BoolOp::Union);
                    for k in 0..interface_layers {
                        if let Some(target) = i.checked_sub(k) {
                            roof_countdown[target] =
                                boolean(&roof_countdown[target], &expanded, BoolOp::Union);
                        }
                    }
                }
                if active_proj.is_empty() {
                    continue;
                }
                // Keep XY clearance from model on this layer
                let model_keepout = if model_layers[i].is_empty() {
                    Vec::new()
                } else {
                    offset_polyset(&model_layers[i], xy_gap)
                };
                let avail = boolean(&active_proj, &model_keepout, BoolOp::Difference);
                let iface = boolean(&roof_countdown[i], &model_keepout, BoolOp::Difference);
                let body = boolean(&avail, &iface, BoolOp::Difference);

                out[i] = LayerSupport {
                    body,
                    interface: iface,
                };
                // Propagate remaining support column downward (allowing support-on-buildplate & model)
                active_proj = avail;
            }
            out
        }
        SupportType::Tree => generate_tree_supports(
            model_layers,
            &overhangs,
            z_gap_layers,
            interface_layers,
            xy_gap,
        ),
    }
}

#[derive(Clone, Debug)]
struct TreeBranch {
    x: f64,
    y: f64,
    radius_mm: f64,
}

fn generate_tree_supports(
    model_layers: &[PolySet],
    overhangs: &[PolySet],
    z_gap_layers: usize,
    interface_layers: usize,
    xy_gap: f64,
) -> Vec<LayerSupport> {
    let n = model_layers.len();
    let mut out = vec![LayerSupport::default(); n];
    let mut branches: Vec<TreeBranch> = Vec::new();
    let mut roofs: Vec<PolySet> = vec![Vec::new(); n];

    for i in (0..n).rev() {
        let src_idx = i + z_gap_layers;
        if src_idx < n {
            for poly in &overhangs[src_idx] {
                let area = geom::poly::poly_area_mm2(poly);
                if area < 0.4 {
                    continue;
                }
                let (bmin, bmax) = geom::poly::ring_bbox(&poly.outer);
                let cx = 0.5 * (bmin.x + bmax.x) as f64 / SCALE;
                let cy = 0.5 * (bmin.y + bmax.y) as f64 / SCALE;
                let r = (area / std::f64::consts::PI).sqrt().clamp(1.2, 4.5);
                branches.push(TreeBranch {
                    x: cx,
                    y: cy,
                    radius_mm: r,
                });
                let poly_set = vec![poly.clone()];
                for k in 0..interface_layers {
                    if let Some(target) = i.checked_sub(k) {
                        roofs[target] = boolean(&roofs[target], &poly_set, BoolOp::Union);
                    }
                }
            }
        }

        if branches.is_empty() && roofs[i].is_empty() {
            continue;
        }

        // Grow branches smoothly downward, nudging away from model keepout and merging close trunks
        let model_keepout = if model_layers[i].is_empty() {
            Vec::new()
        } else {
            offset_polyset(&model_layers[i], xy_gap + 0.4)
        };

        for b in &mut branches {
            // Flare gently toward build plate for stiffness (max ~8 mm trunk radius)
            b.radius_mm = (b.radius_mm + 0.035).min(8.0);
            if i == 0 {
                // Wide brim foot on layer 0
                b.radius_mm = (b.radius_mm + 2.5).min(12.0);
            }
            // If branch center falls inside model keepout, nudge outward toward nearest clear side
            if geom::poly::point_in_polyset(Pt::from_mm(b.x, b.y), &model_keepout)
                && let Some((mmin, mmax)) = polyset_bbox(&model_keepout)
            {
                let mcx = 0.5 * (mmin.x + mmax.x) as f64 / SCALE;
                let mcy = 0.5 * (mmin.y + mmax.y) as f64 / SCALE;
                let dx = b.x - mcx;
                let dy = b.y - mcy;
                let len = dx.hypot(dy).max(1e-3);
                b.x += (dx / len) * 0.25;
                b.y += (dy / len) * 0.25;
            }
        }

        // Merge nearby branches whose circles overlap significantly
        let mut merged: Vec<TreeBranch> = Vec::with_capacity(branches.len());
        for b in branches.drain(..) {
            if let Some(existing) = merged
                .iter_mut()
                .find(|m| (m.x - b.x).hypot(m.y - b.y) < (m.radius_mm + b.radius_mm) * 0.65)
            {
                let wa = existing.radius_mm * existing.radius_mm;
                let wb = b.radius_mm * b.radius_mm;
                existing.x = (existing.x * wa + b.x * wb) / (wa + wb);
                existing.y = (existing.y * wa + b.y * wb) / (wa + wb);
                existing.radius_mm = (wa + wb).sqrt().min(8.5);
            } else {
                merged.push(b);
            }
        }
        branches = merged;

        // Rasterize branches into circular polygons and union them minus model keepout
        let branch_polys: Vec<PolySet> = branches
            .iter()
            .map(|b| vec![circle_poly(b.x, b.y, b.radius_mm, 14)])
            .collect();
        let trunk_union = union_all(&branch_polys);
        let iface = boolean(&roofs[i], &model_keepout, BoolOp::Difference);
        let body = boolean(&trunk_union, &model_keepout, BoolOp::Difference);
        let body = boolean(&body, &iface, BoolOp::Difference);
        if polyset_area_mm2(&body) > 0.1 || polyset_area_mm2(&iface) > 0.1 {
            out[i] = LayerSupport {
                body,
                interface: iface,
            };
        }
    }

    out
}

fn circle_poly(cx: f64, cy: f64, r: f64, segs: usize) -> Poly {
    let mut outer = Vec::with_capacity(segs);
    for i in 0..segs {
        let ang = (i as f64) * TAU / (segs as f64);
        outer.push(Pt::from_mm(cx + r * ang.cos(), cy + r * ang.sin()));
    }
    Poly {
        outer,
        holes: Vec::new(),
    }
}
