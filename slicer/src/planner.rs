use std::f32::consts::PI;

use format::FeatureKind;
use geom::poly::{dist_sq_point_segment_f64, point_f64_in_polyset, polyset_area_mm2};
use geom::{
    BoolOp, PolySet, Pt, Ring, SCALE, Vec2, boolean, clip_segment, extract_thin_walls,
    offset_polyset, union_all,
};
use profile::{BrimType, ScarfSeam, SeamPosition, SliceConfig, WallOrder};

use crate::infill::{
    generate_bridge_fill, generate_ironing, generate_monotonic_fill, generate_sparse_infill,
};
use crate::support::LayerSupport;

#[derive(Clone, Debug)]
pub struct ToolMove {
    pub feature: FeatureKind,
    pub bambu_tag: &'static str,
    pub points: Vec<Vec2>,
    pub is_closed: bool,
    pub line_width_mm: f32,
    pub speed_mms: f32,
    pub accel_mms2: f32,
    pub flow_mult: f32,
    pub overhang_fan: bool,
    pub apply_scarf: bool,
    pub object_idx: usize,
}

#[derive(Clone, Debug)]
pub struct PlannedLayer {
    pub layer_idx: usize,
    pub z_mm: f32,
    pub layer_height_mm: f32,
    pub moves: Vec<ToolMove>,
    pub contours: PolySet,
}

/// Plan toolpaths for all layers of a single object (or merged plate) in parallel across CPU cores.
#[allow(clippy::too_many_arguments)]
pub fn plan_layers(
    object_idx: usize,
    contours_by_layer: &[PolySet],
    supports: &[LayerSupport],
    layer_z: &[f32],
    layer_heights: &[f32],
    elephant_foot_mm: f32,
    cfg: &SliceConfig,
) -> Vec<PlannedLayer> {
    let n = contours_by_layer.len();
    if n == 0 {
        return Vec::new();
    }

    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n)
        .max(1);

    let chunk_size = n.div_ceil(threads);
    let mut results: Vec<Option<PlannedLayer>> = vec![None; n];

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (chunk_idx, out_chunk) in results.chunks_mut(chunk_size).enumerate() {
            let start = chunk_idx * chunk_size;
            handles.push(s.spawn(move || {
                for (local, slot) in out_chunk.iter_mut().enumerate() {
                    let i = start + local;
                    *slot = Some(plan_single_layer(
                        object_idx,
                        i,
                        contours_by_layer,
                        &supports[i],
                        layer_z[i],
                        layer_heights[i],
                        elephant_foot_mm,
                        cfg,
                    ));
                }
            }));
        }
        for h in handles {
            h.join().expect("layer planner thread panicked");
        }
    });

    results.into_iter().map(Option::unwrap).collect()
}

#[allow(clippy::too_many_arguments)]
fn plan_single_layer(
    object_idx: usize,
    i: usize,
    all_layers: &[PolySet],
    support: &LayerSupport,
    z_mm: f32,
    lh: f32,
    elephant_foot_mm: f32,
    cfg: &SliceConfig,
) -> PlannedLayer {
    let is_first = i == 0;
    let p = &cfg.process;

    let mut raw = all_layers[i].clone();

    // Apply XY contour compensation (global) and layer-0 elephant-foot compensation
    let contour_delta = f64::from(cfg.xy_contour_comp_mm)
        - if is_first {
            f64::from(elephant_foot_mm.max(0.0))
        } else {
            0.0
        };
    if contour_delta.abs() > 1e-4 && !raw.is_empty() {
        let adjusted = offset_polyset(&raw, contour_delta);
        if !adjusted.is_empty() {
            raw = adjusted;
        }
    }

    let w_outer = if is_first {
        p.initial_layer_width_mm
    } else {
        p.outer_wall_width_mm
    };
    let w_inner = if is_first {
        p.initial_layer_width_mm
    } else {
        p.inner_wall_width_mm
    };
    let w_infill = if is_first {
        p.initial_layer_width_mm
    } else {
        p.sparse_infill_width_mm
    };
    let w_solid = if is_first {
        p.initial_layer_width_mm
    } else {
        p.solid_infill_width_mm
    };
    let w_top = p.top_surface_width_mm;

    let spd_outer = if is_first {
        p.initial_layer_speed
    } else {
        p.outer_wall_speed
    };
    let spd_inner = if is_first {
        p.initial_layer_speed
    } else {
        p.inner_wall_speed
    };
    let spd_infill = if is_first {
        p.initial_layer_infill_speed
    } else {
        p.sparse_infill_speed
    };
    let spd_solid = if is_first {
        p.initial_layer_infill_speed
    } else {
        p.solid_infill_speed
    };
    let spd_top = if is_first {
        p.initial_layer_infill_speed
    } else {
        p.top_surface_speed
    };

    let acc_default = if is_first {
        p.initial_layer_accel
    } else {
        p.default_accel
    };
    let acc_outer = if is_first {
        p.initial_layer_accel
    } else {
        p.outer_wall_accel
    };
    let acc_inner = if is_first {
        p.initial_layer_accel
    } else if p.inner_wall_accel > 0.0 {
        p.inner_wall_accel
    } else {
        p.default_accel
    };
    let acc_top = if is_first {
        p.initial_layer_accel
    } else {
        p.top_surface_accel
    };

    let mut moves = Vec::new();

    // 1. Layer-0 adhesion: Skirt & Brim
    if is_first && !raw.is_empty() {
        emit_adhesion(
            object_idx,
            &raw,
            w_outer,
            p.initial_layer_speed,
            p.initial_layer_accel,
            cfg,
            &mut moves,
        );
    }

    // 2. Supports (body + dense support interface)
    if !support.body.is_empty() {
        let sup_w = p.support_width_mm;
        let sup_spd = if is_first {
            p.initial_layer_speed
        } else {
            150.0
        };
        for poly in &support.body {
            push_ring_move(
                &poly.outer,
                FeatureKind::Support,
                "Support",
                sup_w,
                sup_spd,
                acc_default,
                1.0,
                false,
                false,
                object_idx,
                cfg.seam,
                i,
                &mut moves,
            );
        }
        for run in generate_sparse_infill(
            &support.body,
            profile::InfillPattern::Rectilinear,
            0.18,
            sup_w,
            i,
            z_mm,
        ) {
            moves.push(ToolMove {
                feature: FeatureKind::Support,
                bambu_tag: "Support",
                points: run,
                is_closed: false,
                line_width_mm: sup_w,
                speed_mms: sup_spd,
                accel_mms2: acc_default,
                flow_mult: 1.0,
                overhang_fan: false,
                apply_scarf: false,
                object_idx,
            });
        }
    }
    if !support.interface.is_empty() {
        let sup_w = p.support_width_mm;
        let iface_spd = if is_first {
            p.initial_layer_speed
        } else {
            80.0
        };
        for run in generate_sparse_infill(
            &support.interface,
            profile::InfillPattern::Rectilinear,
            0.80,
            sup_w,
            i,
            z_mm,
        ) {
            moves.push(ToolMove {
                feature: FeatureKind::Support,
                bambu_tag: "Support interface",
                points: run,
                is_closed: false,
                line_width_mm: sup_w,
                speed_mms: iface_spd,
                accel_mms2: acc_default,
                flow_mult: 1.0,
                overhang_fan: false,
                apply_scarf: false,
                object_idx,
            });
        }
    }

    if raw.is_empty() {
        return PlannedLayer {
            layer_idx: i,
            z_mm,
            layer_height_mm: lh,
            moves,
            contours: raw,
        };
    }

    // 3. Concentric Walls (Outer + Inner loops)
    let wall_loops = p.wall_loops.max(1) as usize;
    let mut wall_shells: Vec<PolySet> = Vec::with_capacity(wall_loops);
    let outer_shell = offset_polyset(&raw, -f64::from(w_outer) * 0.5);
    wall_shells.push(outer_shell);

    for k in 1..wall_loops {
        let inset = f64::from(w_outer) + (k as f64 - 0.5) * f64::from(w_inner);
        let shell = offset_polyset(&raw, -inset);
        if shell.is_empty() {
            break;
        }
        wall_shells.push(shell);
    }

    // Build wall emission order according to WallOrder
    let shell_order: Vec<usize> = match cfg.wall_order {
        WallOrder::OuterInner => (0..wall_shells.len()).collect(),
        WallOrder::InnerOuter => (0..wall_shells.len()).rev().collect(),
        WallOrder::InnerOuterInner => {
            if wall_shells.len() >= 3 {
                let mut o = vec![1, 0];
                o.extend(2..wall_shells.len());
                o
            } else {
                (0..wall_shells.len()).rev().collect()
            }
        }
    };

    let prev_layer = if i > 0 {
        Some(&all_layers[i - 1])
    } else {
        None
    };

    for &shell_idx in &shell_order {
        let is_outer = shell_idx == 0;
        let shell = &wall_shells[shell_idx];
        let w = if is_outer { w_outer } else { w_inner };
        let spd = if is_outer { spd_outer } else { spd_inner };
        let acc = if is_outer { acc_outer } else { acc_inner };
        let feat = if is_outer {
            FeatureKind::OuterWall
        } else {
            FeatureKind::InnerWall
        };
        let tag = if is_outer { "Outer wall" } else { "Inner wall" };

        for poly in shell {
            // Holes first (internal walls/holes before exterior perimeter for cleaner finish)
            for hole in &poly.holes {
                let scarf = is_outer && cfg.scarf_seam == ScarfSeam::All;
                emit_wall_ring(
                    hole, feat, tag, w, spd, acc, is_outer, scarf, prev_layer, object_idx, cfg, i,
                    &mut moves,
                );
            }
            let scarf = is_outer && cfg.scarf_seam != ScarfSeam::None;
            emit_wall_ring(
                &poly.outer,
                feat,
                tag,
                w,
                spd,
                acc,
                is_outer,
                scarf,
                prev_layer,
                object_idx,
                cfg,
                i,
                &mut moves,
            );
        }
    }

    // 4. Thin-wall / Arachne gap-fill pass for narrow walls that vanished under wall offsetting
    if cfg.arachne_thin_walls {
        let covered = if !wall_shells[0].is_empty() {
            offset_polyset(&wall_shells[0], f64::from(w_outer) * 0.55)
        } else {
            Vec::new()
        };
        let min_w = (cfg.machine.nozzle_diameter_mm * 0.55).max(0.18);
        let max_w = cfg.machine.nozzle_diameter_mm * 1.65;
        let thin_segs = extract_thin_walls(&raw, &covered, min_w, max_w);
        for ts in thin_segs {
            moves.push(ToolMove {
                feature: FeatureKind::InnerWall,
                bambu_tag: "Gap infill",
                points: vec![ts.a, ts.b],
                is_closed: false,
                line_width_mm: ts.width_mm,
                speed_mms: spd_inner.min(120.0),
                accel_mms2: acc_inner,
                flow_mult: 1.0,
                overhang_fan: false,
                apply_scarf: false,
                object_idx,
            });
        }
    }

    // 5. Interior Infill Core: inset past all walls + slight overlap for strong wall bonding
    let total_wall_thickness =
        f64::from(w_outer) + (wall_loops.saturating_sub(1) as f64) * f64::from(w_inner);
    let overlap = f64::from(cfg.infill_wall_overlap.clamp(0.0, 0.45) * w_infill);
    let core_inset = (total_wall_thickness - overlap).max(f64::from(w_outer) * 0.5);
    let infill_core = offset_polyset(&raw, -core_inset);

    if !infill_core.is_empty() {
        let n = all_layers.len();
        let top_layers = usize::from(p.top_shell_layers);
        let bot_layers = usize::from(p.bottom_shell_layers);

        // Top surface (exposed directly to air on layer i+1)
        let top_surface = if top_layers == 0 {
            Vec::new()
        } else if i + 1 >= n || all_layers[i + 1].is_empty() {
            infill_core.clone()
        } else {
            boolean(&infill_core, &all_layers[i + 1], BoolOp::Difference)
        };

        // Multi-layer top solid shell
        let top_solid = if top_layers == 0 {
            Vec::new()
        } else if i + top_layers >= n {
            infill_core.clone()
        } else {
            let mut covered_above = all_layers[i + 1].clone();
            for k in 2..=top_layers {
                if covered_above.is_empty() {
                    break;
                }
                covered_above = boolean(&covered_above, &all_layers[i + k], BoolOp::Intersection);
            }
            boolean(&infill_core, &covered_above, BoolOp::Difference)
        };

        // Bridges (unsupported underside on i >= 1) and bottom solid shell
        let (bottom_surface, bridge_region, bottom_solid) = if bot_layers == 0 {
            (Vec::new(), Vec::new(), Vec::new())
        } else if is_first {
            (infill_core.clone(), Vec::new(), infill_core.clone())
        } else {
            let bridge = if all_layers[i - 1].is_empty() {
                infill_core.clone()
            } else {
                boolean(&infill_core, &all_layers[i - 1], BoolOp::Difference)
            };
            let bot_all = if i < bot_layers {
                infill_core.clone()
            } else {
                let mut sup_below = all_layers[i - 1].clone();
                for k in 2..=bot_layers {
                    if sup_below.is_empty() {
                        break;
                    }
                    sup_below = boolean(&sup_below, &all_layers[i - k], BoolOp::Intersection);
                }
                boolean(&infill_core, &sup_below, BoolOp::Difference)
            };
            let bot_solid = boolean(&bot_all, &bridge, BoolOp::Difference);
            (Vec::new(), bridge, bot_solid)
        };

        // Partition infill_core cleanly into disjoint zones:
        //   1) Bridge
        //   2) Bottom surface (layer 0)
        //   3) Top surface
        //   4) Internal solid infill = (top_solid U bottom_solid) \ (top_surface U bottom_surface U bridge)
        //   5) Sparse infill = infill_core \ all_solid
        let mut occupied = Vec::new();

        if !bridge_region.is_empty() && polyset_area_mm2(&bridge_region) > 0.05 {
            occupied = boolean(&occupied, &bridge_region, BoolOp::Union);
            for run in generate_bridge_fill(&bridge_region, w_solid) {
                moves.push(ToolMove {
                    feature: FeatureKind::Bridge,
                    bambu_tag: "Bridge",
                    points: run,
                    is_closed: false,
                    line_width_mm: w_solid,
                    speed_mms: p.bridge_speed,
                    accel_mms2: acc_top,
                    flow_mult: 0.95,
                    overhang_fan: true,
                    apply_scarf: false,
                    object_idx,
                });
            }
        }

        if !bottom_surface.is_empty() && polyset_area_mm2(&bottom_surface) > 0.05 {
            let bot_clean = boolean(&bottom_surface, &occupied, BoolOp::Difference);
            occupied = boolean(&occupied, &bot_clean, BoolOp::Union);
            for run in generate_monotonic_fill(&bot_clean, w_solid, i, 0.0) {
                moves.push(ToolMove {
                    feature: FeatureKind::TopBottom,
                    bambu_tag: "Bottom surface",
                    points: run,
                    is_closed: false,
                    line_width_mm: w_solid,
                    speed_mms: spd_solid,
                    accel_mms2: acc_default,
                    flow_mult: 1.0,
                    overhang_fan: false,
                    apply_scarf: false,
                    object_idx,
                });
            }
        }

        let top_clean = if !top_surface.is_empty() && polyset_area_mm2(&top_surface) > 0.05 {
            let tc = boolean(&top_surface, &occupied, BoolOp::Difference);
            occupied = boolean(&occupied, &tc, BoolOp::Union);
            for run in generate_monotonic_fill(&tc, w_top, i, 0.0) {
                moves.push(ToolMove {
                    feature: FeatureKind::TopBottom,
                    bambu_tag: "Top surface",
                    points: run,
                    is_closed: false,
                    line_width_mm: w_top,
                    speed_mms: spd_top,
                    accel_mms2: acc_top,
                    flow_mult: 1.0,
                    overhang_fan: false,
                    apply_scarf: false,
                    object_idx,
                });
            }
            tc
        } else {
            Vec::new()
        };

        let internal_union = union_all(&[top_solid, bottom_solid]);
        let internal_clean = boolean(&internal_union, &occupied, BoolOp::Difference);
        if !internal_clean.is_empty() && polyset_area_mm2(&internal_clean) > 0.05 {
            occupied = boolean(&occupied, &internal_clean, BoolOp::Union);
            for run in generate_monotonic_fill(&internal_clean, w_solid, i, 0.0) {
                moves.push(ToolMove {
                    feature: FeatureKind::TopBottom,
                    bambu_tag: "Internal solid infill",
                    points: run,
                    is_closed: false,
                    line_width_mm: w_solid,
                    speed_mms: spd_solid,
                    accel_mms2: acc_default,
                    flow_mult: 1.0,
                    overhang_fan: false,
                    apply_scarf: false,
                    object_idx,
                });
            }
        }

        let sparse_region = boolean(&infill_core, &occupied, BoolOp::Difference);
        if !sparse_region.is_empty() && polyset_area_mm2(&sparse_region) > 0.05 {
            for run in generate_sparse_infill(
                &sparse_region,
                p.sparse_infill_pattern,
                p.sparse_infill_density,
                w_infill,
                i,
                z_mm,
            ) {
                moves.push(ToolMove {
                    feature: FeatureKind::Infill,
                    bambu_tag: "Sparse infill",
                    points: run,
                    is_closed: false,
                    line_width_mm: w_infill,
                    speed_mms: spd_infill,
                    accel_mms2: acc_default,
                    flow_mult: 1.0,
                    overhang_fan: false,
                    apply_scarf: false,
                    object_idx,
                });
            }
        }

        // Optional top-surface ironing pass
        if cfg.ironing && !is_first && !top_clean.is_empty() {
            for run in generate_ironing(&top_clean, i) {
                moves.push(ToolMove {
                    feature: FeatureKind::TopBottom,
                    bambu_tag: "Ironing",
                    points: run,
                    is_closed: false,
                    line_width_mm: 0.12,
                    speed_mms: 30.0,
                    accel_mms2: acc_top,
                    flow_mult: 0.12,
                    overhang_fan: false,
                    apply_scarf: false,
                    object_idx,
                });
            }
        }
    }

    // 6. Optimize open infill run order (nearest-neighbor within contiguous same-feature blocks)
    optimize_move_order(&mut moves);

    PlannedLayer {
        layer_idx: i,
        z_mm,
        layer_height_mm: lh,
        moves,
        contours: raw,
    }
}

fn emit_adhesion(
    object_idx: usize,
    layer0: &PolySet,
    w: f32,
    speed: f32,
    accel: f32,
    cfg: &SliceConfig,
    moves: &mut Vec<ToolMove>,
) {
    // Skirt loops
    if cfg.skirt_loops > 0 {
        let base_dist = f64::from(cfg.skirt_distance_mm.max(1.0));
        for loop_idx in 0..cfg.skirt_loops {
            let d = base_dist + (f64::from(loop_idx) + 0.5) * f64::from(w);
            let skirt = offset_polyset(layer0, d);
            for poly in &skirt {
                push_ring_move(
                    &poly.outer,
                    FeatureKind::SkirtBrim,
                    "Skirt",
                    w,
                    speed,
                    accel,
                    1.0,
                    false,
                    false,
                    object_idx,
                    SeamPosition::Back,
                    0,
                    moves,
                );
            }
        }
    }

    // Brim loops
    let brim_mode = match cfg.brim {
        BrimType::Auto => {
            // Auto-brim when total bed contact area < 250 mm^2 (small tall parts)
            if polyset_area_mm2(layer0) < 250.0 {
                BrimType::OuterOnly
            } else {
                BrimType::None
            }
        }
        other => other,
    };
    if brim_mode == BrimType::None || cfg.process.brim_width_mm <= 0.1 {
        return;
    }

    let lines = (cfg.process.brim_width_mm / w.max(0.2))
        .ceil()
        .clamp(1.0, 40.0) as usize;
    let gap = f64::from(cfg.process.brim_gap_mm.max(0.0));

    if matches!(brim_mode, BrimType::OuterOnly | BrimType::OuterAndInner) {
        // Build outer-only silhouette for outer brim
        let outers_only: PolySet = layer0
            .iter()
            .map(|p| geom::Poly {
                outer: p.outer.clone(),
                holes: Vec::new(),
            })
            .collect();
        for k in (0..lines).rev() {
            let d = gap + (k as f64 + 0.5) * f64::from(w);
            let expanded = offset_polyset(&outers_only, d);
            for poly in &expanded {
                push_ring_move(
                    &poly.outer,
                    FeatureKind::SkirtBrim,
                    "Brim",
                    w,
                    speed,
                    accel,
                    1.0,
                    false,
                    false,
                    object_idx,
                    SeamPosition::Back,
                    0,
                    moves,
                );
            }
        }
    }

    if matches!(brim_mode, BrimType::InnerOnly | BrimType::OuterAndInner) {
        for poly in layer0 {
            for hole in &poly.holes {
                // Convert CW hole to CCW positive poly and erode inward for inner brim
                let mut rev = hole.clone();
                rev.reverse();
                let hole_set: PolySet = vec![geom::Poly {
                    outer: rev,
                    holes: Vec::new(),
                }];
                for k in 0..lines {
                    let d = gap + (k as f64 + 0.5) * f64::from(w);
                    let inset = offset_polyset(&hole_set, -d);
                    for hp in &inset {
                        push_ring_move(
                            &hp.outer,
                            FeatureKind::SkirtBrim,
                            "Brim",
                            w,
                            speed,
                            accel,
                            1.0,
                            false,
                            false,
                            object_idx,
                            SeamPosition::Back,
                            0,
                            moves,
                        );
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_wall_ring(
    ring: &Ring,
    feat: FeatureKind,
    tag: &'static str,
    width_mm: f32,
    base_speed: f32,
    accel: f32,
    check_overhang: bool,
    apply_scarf: bool,
    prev_layer: Option<&PolySet>,
    object_idx: usize,
    cfg: &SliceConfig,
    layer_idx: usize,
    moves: &mut Vec<ToolMove>,
) {
    if ring.len() < 3 {
        return;
    }

    // Check if outer wall has significant overhang segments relative to previous layer
    if check_overhang
        && let Some(prev) = prev_layer
        && !prev.is_empty()
    {
        let mut overhang_speed = base_speed;
        let mut overhang_segs = 0usize;
        for idx in 0..ring.len() {
            let a = ring[idx];
            let b = ring[(idx + 1) % ring.len()];
            let mx = 0.5 * (a.x as f64 + b.x as f64);
            let my = 0.5 * (a.y as f64 + b.y as f64);
            if !point_f64_in_polyset(mx, my, prev) {
                let d_mm = min_dist_to_polyset_mm(mx, my, prev);
                let ratio = (d_mm as f32) / width_mm.max(0.2);
                let bucket = if ratio > 0.75 {
                    3
                } else if ratio > 0.50 {
                    2
                } else if ratio > 0.25 {
                    1
                } else if ratio > 0.10 {
                    0
                } else {
                    continue;
                };
                overhang_segs += 1;
                let s = cfg.process.overhang_speeds[bucket];
                if s > 1.0 {
                    overhang_speed = overhang_speed.min(s);
                }
            }
        }
        if overhang_segs * 3 >= ring.len() && overhang_speed < base_speed {
            push_ring_move(
                ring,
                FeatureKind::Bridge,
                "Overhang wall",
                width_mm,
                overhang_speed,
                accel,
                1.0,
                true,
                apply_scarf,
                object_idx,
                cfg.seam,
                layer_idx,
                moves,
            );
            return;
        }
    }

    push_ring_move(
        ring,
        feat,
        tag,
        width_mm,
        base_speed,
        accel,
        1.0,
        false,
        apply_scarf,
        object_idx,
        cfg.seam,
        layer_idx,
        moves,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_ring_move(
    ring: &Ring,
    feature: FeatureKind,
    bambu_tag: &'static str,
    line_width_mm: f32,
    speed_mms: f32,
    accel_mms2: f32,
    flow_mult: f32,
    overhang_fan: bool,
    apply_scarf: bool,
    object_idx: usize,
    seam: SeamPosition,
    layer_idx: usize,
    moves: &mut Vec<ToolMove>,
) {
    if ring.len() < 3 {
        return;
    }
    let start_idx = pick_seam_vertex(ring, seam, layer_idx);
    let n = ring.len();
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..n {
        pts.push(ring[(start_idx + k) % n].to_vec2());
    }
    pts.push(pts[0]);

    moves.push(ToolMove {
        feature,
        bambu_tag,
        points: pts,
        is_closed: true,
        line_width_mm,
        speed_mms,
        accel_mms2,
        flow_mult,
        overhang_fan,
        apply_scarf,
        object_idx,
    });
}

fn pick_seam_vertex(ring: &Ring, seam: SeamPosition, layer_idx: usize) -> usize {
    let n = ring.len();
    match seam {
        SeamPosition::Back => ring
            .iter()
            .enumerate()
            .max_by_key(|&(_, p)| (p.y, -p.x))
            .map(|(i, _)| i)
            .unwrap_or(0),
        SeamPosition::Aligned | SeamPosition::Nearest => {
            // Prefer sharpest reflex/convex corner near the rear-center of the ring so the seam
            // tucks invisibly into a corner and stays vertically aligned across layers.
            let (bmin, bmax) = geom::poly::ring_bbox(ring);
            let cx = (bmin.x + bmax.x) / 2;
            let ry = bmax.y;
            let mut best_idx = 0;
            let mut best_score = f64::INFINITY;
            for i in 0..n {
                let prev = ring[(i + n - 1) % n];
                let cur = ring[i];
                let nxt = ring[(i + 1) % n];
                let v1x = (cur.x - prev.x) as f64;
                let v1y = (cur.y - prev.y) as f64;
                let v2x = (nxt.x - cur.x) as f64;
                let v2y = (nxt.y - cur.y) as f64;
                let l1 = v1x.hypot(v1y).max(1.0);
                let l2 = v2x.hypot(v2y).max(1.0);
                let cos_turn = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                // Smaller cos_turn = sharper corner (better seam hiding); bonus for rear anchor
                let dist_mm = ((cur.x - cx) as f64).hypot((cur.y - ry) as f64) / SCALE;
                let score = dist_mm + cos_turn * 18.0;
                if score < best_score {
                    best_score = score;
                    best_idx = i;
                }
            }
            best_idx
        }
        SeamPosition::Random => {
            // Deterministic LCG hash per layer
            let h = (layer_idx as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((h >> 16) as usize) % n
        }
    }
}

fn optimize_move_order(moves: &mut [ToolMove]) {
    // Reorder contiguous open-path blocks of the same bambu_tag via greedy nearest neighbor
    let mut i = 0;
    let mut cur_pos = Vec2::new(128.0, 128.0);
    while i < moves.len() {
        if moves[i].is_closed {
            if let Some(&end) = moves[i].points.last() {
                cur_pos = end;
            }
            i += 1;
            continue;
        }
        let tag = moves[i].bambu_tag;
        let start = i;
        while i < moves.len() && !moves[i].is_closed && moves[i].bambu_tag == tag {
            i += 1;
        }
        let block = &mut moves[start..i];
        for idx in 0..block.len() {
            let mut best_j = idx;
            let mut best_rev = false;
            let mut best_d2 = f32::INFINITY;
            for (j, mv) in block.iter().enumerate().skip(idx) {
                let d_start = (mv.points[0] - cur_pos).len_sq();
                if d_start < best_d2 {
                    best_d2 = d_start;
                    best_j = j;
                    best_rev = false;
                }
                if let Some(&end) = mv.points.last() {
                    let d_end = (end - cur_pos).len_sq();
                    if d_end < best_d2 {
                        best_d2 = d_end;
                        best_j = j;
                        best_rev = true;
                    }
                }
            }
            block.swap(idx, best_j);
            if best_rev {
                block[idx].points.reverse();
            }
            if let Some(&end) = block[idx].points.last() {
                cur_pos = end;
            }
        }
    }
}

/// Route an interior travel move inside `contours` if straight travel crosses a wall (`reduce_crossing_wall`).
/// Returns intermediate waypoints (excluding `from`, including `to`) and whether the travel stayed
/// completely inside the part (so retraction can be skipped!).
pub fn route_travel(
    from: Vec2,
    to: Vec2,
    contours: &PolySet,
    avoid_walls: bool,
) -> (Vec<Vec2>, bool) {
    let direct_len = (to - from).len();
    if direct_len < 0.8 || contours.is_empty() {
        return (vec![to], direct_len < 1.5);
    }

    // Check if the straight segment lies completely inside contours
    let clipped = clip_segment(from, to, contours);
    let inside_len: f32 = clipped.iter().map(|s| (s.b - s.a).len()).sum();
    if (inside_len - direct_len).abs() < 0.25 {
        return (vec![to], true);
    }
    if !avoid_walls {
        return (vec![to], false);
    }

    // Try detouring along the contour polygon that contains both endpoints
    let p_from = Pt::from_vec2(from);
    let p_to = Pt::from_vec2(to);
    for poly in contours {
        if geom::poly::point_in_poly(p_from, poly) && geom::poly::point_in_poly(p_to, poly) {
            let inset = offset_polyset(&vec![poly.clone()], -0.6);
            if let Some(in_poly) = inset.first()
                && in_poly.outer.len() >= 3
            {
                let ring = &in_poly.outer;
                let i_a = nearest_ring_vertex(ring, from);
                let i_b = nearest_ring_vertex(ring, to);
                if i_a != i_b {
                    let fwd = walk_ring(ring, i_a, i_b, true);
                    let bwd = walk_ring(ring, i_a, i_b, false);
                    let fwd_len = polyline_len(from, &fwd, to);
                    let bwd_len = polyline_len(from, &bwd, to);
                    let (best, best_len) = if fwd_len <= bwd_len {
                        (fwd, fwd_len)
                    } else {
                        (bwd, bwd_len)
                    };
                    if best_len <= direct_len * 2.5 && best_len <= 120.0 {
                        let mut path = best;
                        path.push(to);
                        return (path, true);
                    }
                }
            }
        }
    }

    (vec![to], false)
}

fn nearest_ring_vertex(ring: &[Pt], target: Vec2) -> usize {
    ring.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.to_vec2() - target)
                .len_sq()
                .total_cmp(&(b.to_vec2() - target).len_sq())
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn walk_ring(ring: &[Pt], start: usize, end: usize, forward: bool) -> Vec<Vec2> {
    let n = ring.len();
    let mut out = Vec::new();
    let mut idx = start;
    loop {
        out.push(ring[idx].to_vec2());
        if idx == end || out.len() > n {
            break;
        }
        idx = if forward {
            (idx + 1) % n
        } else {
            (idx + n - 1) % n
        };
    }
    out
}

fn polyline_len(start: Vec2, mids: &[Vec2], end: Vec2) -> f32 {
    let mut total = 0.0f32;
    let mut prev = start;
    for &p in mids {
        total += (p - prev).len();
        prev = p;
    }
    total + (end - prev).len()
}

/// Fitted arc or linear segment produced by G2/G3 arc fitting.
#[derive(Clone, Copy, Debug)]
pub enum FittedOp {
    Line(Vec2),
    Arc {
        end: Vec2,
        center: Vec2,
        clockwise: bool,
        arc_len: f32,
    },
}

/// Fit G2/G3 circular arcs to runs of >= 4 co-circular XY points within `tol_mm` radial error.
pub fn fit_arcs(pts: &[Vec2], tol_mm: f32) -> Vec<FittedOp> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pts.len());
    let mut i = 0usize;
    let n = pts.len();

    while i + 1 < n {
        // Attempt arc fit starting at i spanning at least 4 points (3 segments)
        if i + 4 < n
            && let Some((end_idx, center, clockwise, arc_len)) = try_fit_arc(pts, i, tol_mm)
        {
            out.push(FittedOp::Arc {
                end: pts[end_idx],
                center,
                clockwise,
                arc_len,
            });
            i = end_idx;
            continue;
        }
        out.push(FittedOp::Line(pts[i + 1]));
        i += 1;
    }
    out
}

fn try_fit_arc(pts: &[Vec2], start: usize, tol_mm: f32) -> Option<(usize, Vec2, bool, f32)> {
    let p0 = pts[start];
    let p1 = pts[start + 1];
    let p2 = pts[start + 2];
    let seg0 = (p1 - p0).len();
    let seg1 = (p2 - p1).len();
    // Skip long straight segments or ultra-tiny segments
    if seg0 > 2.5 || seg1 > 2.5 || seg0 < 0.04 || seg1 < 0.04 {
        return None;
    }
    let (center, radius) = circumcircle(p0, p1, p2)?;
    if !(0.6..=200.0).contains(&radius) {
        return None;
    }
    let turn = (p1 - p0).cross(p2 - p1);
    if turn.abs() < 1e-4 {
        return None;
    }
    let clockwise = turn < 0.0;

    let mut end = start + 2;
    let mut total_sweep = 0.0f32;
    let mut prev_ang = (p0.y - center.y).atan2(p0.x - center.x);
    for k in (start + 1)..pts.len() {
        let pk = pts[k];
        let prev = pts[k - 1];
        if (pk - prev).len() > 2.5 {
            break;
        }
        let r_err = ((pk - center).len() - radius).abs();
        if r_err > tol_mm {
            break;
        }
        // Check midpoint sagitta too so long chords don't masquerade as arcs
        let mid = (prev + pk) * 0.5;
        let chord = (pk - prev).len();
        let expected_mid_r = (radius * radius - 0.25 * chord * chord).max(0.0).sqrt();
        if ((mid - center).len() - expected_mid_r).abs() > tol_mm * 1.5 {
            break;
        }
        let ang = (pk.y - center.y).atan2(pk.x - center.x);
        let mut da = ang - prev_ang;
        if clockwise {
            while da > 0.0 {
                da -= 2.0 * PI;
            }
        } else {
            while da < 0.0 {
                da += 2.0 * PI;
            }
        }
        if da.abs() > PI * 0.5 {
            break;
        }
        if total_sweep + da.abs() > PI * 1.45 {
            break;
        }
        total_sweep += da.abs();
        prev_ang = ang;
        end = k;
    }

    if end >= start + 4 && total_sweep > 0.15 {
        Some((end, center, clockwise, total_sweep * radius))
    } else {
        None
    }
}

fn circumcircle(a: Vec2, b: Vec2, c: Vec2) -> Option<(Vec2, f32)> {
    let ax = f64::from(a.x);
    let ay = f64::from(a.y);
    let bx = f64::from(b.x);
    let by = f64::from(b.y);
    let cx = f64::from(c.x);
    let cy = f64::from(c.y);
    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1e-6 {
        return None;
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    let r = (ux - ax).hypot(uy - ay);
    if !r.is_finite() {
        return None;
    }
    Some((Vec2::new(ux as f32, uy as f32), r as f32))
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
