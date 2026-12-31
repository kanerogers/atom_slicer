use std::f64::consts::PI;
use std::fmt::Write as _;

use geom::{Bounds, Vec2};
use profile::SliceConfig;
use serde::Serialize;

use crate::planner::{FittedOp, PlannedLayer, ToolMove, fit_arcs, route_travel};

/// Summary metrics + Bambu-compatible `result.json` payload returned by the slicer.
#[derive(Clone, Debug, Serialize)]
pub struct SliceSummary {
    pub printer_model: String,
    pub nozzle_diameter_mm: f32,
    pub filament_name: String,
    pub filament_type: String,
    pub process_name: String,
    pub bed_plate: String,
    pub layer_count: usize,
    pub layer_height_mm: f32,
    pub max_z_mm: f32,
    pub filament_mm: f64,
    pub filament_cm3: f64,
    pub filament_g: f64,
    pub model_time_secs: u64,
    pub total_time_secs: u64,
    pub estimated_time: String,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub support_used: bool,
    pub gpu_accelerated: bool,
    pub gpu_device: Option<String>,
    pub warnings: Vec<String>,
    pub object_names: Vec<String>,
}

/// Complete output from slicing a plate.
pub struct SliceOutput {
    pub gcode: String,
    pub summary: SliceSummary,
    pub bounds: Bounds,
}

/// Emit complete Bambu Lab P1S G-code from planned layers.
#[allow(clippy::too_many_arguments)]
pub fn emit_gcode(
    layers: &[PlannedLayer],
    object_names: &[String],
    plate_bounds: Bounds,
    cfg: &SliceConfig,
    gpu_device: Option<String>,
    warnings: Vec<String>,
) -> SliceOutput {
    let fil_radius = f64::from(cfg.filament.diameter_mm) * 0.5;
    let fil_area_mm2 = PI * fil_radius * fil_radius;
    let flow_ratio = f64::from(cfg.filament.flow_ratio);
    let max_mvs = f64::from(cfg.filament.max_volumetric_speed.max(1.0));
    let retract_len = cfg.retraction_length();
    let retract_feed = (cfg.retraction_speed() * 60.0).round();
    let deretract_feed = (cfg.machine.deretraction_speed_mms * 60.0).round();
    let z_hop = cfg.z_hop();
    let wipe_dist = cfg.machine.wipe_distance_mm;

    let mut body = String::with_capacity(layers.len().saturating_mul(4096).max(65_536));
    let mut cur_xy = Vec2::new(18.0, 1.5); // End of P1S nozzle load line
    let mut cur_z = 0.2f32;
    let mut cur_feed = 0.0f32;
    let mut cur_accel = 0.0f32;
    let mut cur_part_fan: Option<u8> = None;
    let mut retracted = false;

    let mut total_e_mm = 0.0f64;
    let mut total_motion_secs = 0.0f64;
    let mut first_layer_secs = 0.0f64;
    let mut support_used = false;
    let mut aux_fan_enabled = false;
    let mut temp_switched_after_first = false;

    let total_layers = layers.len();
    let max_z = layers.last().map(|l| l.z_mm).unwrap_or(0.2);

    // Pressure advance (Bambu P1S K-factor)
    if cfg.filament.pressure_advance_k > 0.0 {
        let _ = writeln!(
            body,
            "M900 K{:.4} L1000 M10 ; pressure advance",
            cfg.filament.pressure_advance_k
        );
    }

    for layer in layers {
        let li = layer.layer_idx;
        let is_first = li == 0;

        // Estimate unscaled layer duration for minimum layer time slowdown & cooling fan ramp
        let raw_layer_secs = estimate_layer_duration(layer, cfg);
        let min_layer_t = f64::from(cfg.filament.slow_down_layer_time.max(0.0));
        let speed_scale = if !is_first
            && min_layer_t > 0.1
            && raw_layer_secs > 0.05
            && raw_layer_secs < min_layer_t
        {
            (raw_layer_secs / min_layer_t).clamp(0.15, 1.0) as f32
        } else {
            1.0
        };

        // Compute target part-cooling fan percentage for this layer
        let close_n = usize::from(cfg.filament.close_fan_first_layers);
        let base_fan_pct: u8 = if li < close_n {
            0
        } else if cfg.filament.fan_max_speed <= cfg.filament.fan_min_speed || min_layer_t <= 0.1 {
            cfg.filament.fan_max_speed
        } else {
            let t = (1.0 - (raw_layer_secs / (min_layer_t * 2.5)).clamp(0.0, 1.0)) as f32;
            let lo = f32::from(cfg.filament.fan_min_speed);
            let hi = f32::from(cfg.filament.fan_max_speed);
            (lo + t * (hi - lo)).round().clamp(0.0, 100.0) as u8
        };

        // Layer change header & Bambu firmware progress notification
        body.push_str("; CHANGE_LAYER\n");
        let _ = writeln!(body, "; Z_HEIGHT: {:.3}", layer.z_mm);
        let _ = writeln!(body, "; LAYER_HEIGHT: {:.3}", layer.layer_height_mm);

        // Retract before layer change if not already retracted
        if !retracted && retract_len > 0.01 && li > 0 {
            let _ = writeln!(body, "G1 E-{retract_len:.4} F{retract_feed:.0}");
            retracted = true;
        }

        body.push_str(&profile::MachineProfile::render_layer_change_gcode(
            li,
            total_layers,
            cfg.timelapse && li > 0,
        ));

        // After first layer, switch to printing temps & aux/chamber fans
        if li == 1 && !temp_switched_after_first {
            temp_switched_after_first = true;
            if cfg.filament.nozzle_temp != cfg.filament.nozzle_temp_initial {
                let _ = writeln!(body, "M104 S{}", cfg.filament.nozzle_temp);
            }
            let bed_main = cfg.filament.plate_temp(cfg.plate);
            if bed_main != cfg.filament.plate_temp_initial(cfg.plate) {
                let _ = writeln!(body, "M140 S{bed_main}");
            }
        }
        if li >= close_n && !aux_fan_enabled {
            aux_fan_enabled = true;
            let aux_pwm = pct_to_pwm(cfg.filament.aux_fan_speed);
            let _ = writeln!(body, "M106 P2 S{aux_pwm} ; aux cooling fan");
            if cfg.filament.chamber_fan_speed > 0 {
                let ch_pwm = pct_to_pwm(cfg.filament.chamber_fan_speed);
                let _ = writeln!(body, "M106 P3 S{ch_pwm} ; chamber fan");
            }
        }

        set_fan(&mut body, &mut cur_part_fan, base_fan_pct);

        // Move to layer Z
        if (layer.z_mm - cur_z).abs() > 1e-4 {
            let _ = writeln!(
                body,
                "G1 Z{:.3} F{:.0}",
                layer.z_mm,
                cfg.machine.max_speed_z * 60.0
            );
            cur_z = layer.z_mm;
        }

        let mut last_tag = "";
        let mut last_width = -1.0f32;
        let mut layer_elapsed = 0.0f64;

        for mv in &layer.moves {
            if mv.points.len() < 2 {
                continue;
            }
            if mv.feature == format::FeatureKind::Support {
                support_used = true;
            }

            let start_pt = mv.points[0];
            let (travel_pts, stays_inside) =
                route_travel(cur_xy, start_pt, &layer.contours, cfg.reduce_crossing_wall);
            let travel_dist = path_len(cur_xy, &travel_pts);

            // Retract + optional wipe + Z-hop on long or wall-crossing travels
            let need_retract = !stays_inside && travel_dist > 1.2 && retract_len > 0.01;
            if need_retract && !retracted {
                if wipe_dist > 0.1 && mv.points.len() >= 2 {
                    // Wipe slightly back along current position (no-op if no prior contour)
                    let _ = writeln!(body, "G1 E-{retract_len:.4} F{retract_feed:.0}");
                } else {
                    let _ = writeln!(body, "G1 E-{retract_len:.4} F{retract_feed:.0}");
                }
                retracted = true;
            }

            if travel_dist > 0.02 {
                let travel_acc = cfg.process.travel_accel.min(cfg.machine.max_accel_travel);
                set_accel(&mut body, &mut cur_accel, travel_acc);
                let hop = retracted && z_hop > 0.01 && travel_dist > 2.0;
                if hop {
                    let _ = writeln!(
                        body,
                        "G1 Z{:.3} F{:.0}",
                        cur_z + z_hop,
                        cfg.machine.max_speed_z * 60.0
                    );
                }
                let travel_f =
                    (cfg.process.travel_speed.min(cfg.machine.max_speed_xy) * 60.0).round();
                for &wp in &travel_pts {
                    let d = (wp - cur_xy).len();
                    if d > 0.005 {
                        if (travel_f - cur_feed).abs() > 1.0 {
                            let _ = writeln!(body, "G0 X{:.3} Y{:.3} F{travel_f:.0}", wp.x, wp.y);
                            cur_feed = travel_f;
                        } else {
                            let _ = writeln!(body, "G0 X{:.3} Y{:.3}", wp.x, wp.y);
                        }
                        layer_elapsed += move_time_secs(
                            f64::from(d),
                            f64::from(cfg.process.travel_speed),
                            f64::from(travel_acc),
                        );
                        cur_xy = wp;
                    }
                }
                if hop {
                    let _ = writeln!(
                        body,
                        "G1 Z{:.3} F{:.0}",
                        cur_z,
                        cfg.machine.max_speed_z * 60.0
                    );
                }
            }

            if retracted {
                let _ = writeln!(body, "G1 E{retract_len:.4} F{deretract_feed:.0}");
                retracted = false;
            }

            // Feature tag & line width comments (matched by atom_slicer preview & Bambu firmware)
            if mv.bambu_tag != last_tag {
                let _ = writeln!(body, "; FEATURE: {}", mv.bambu_tag);
                last_tag = mv.bambu_tag;
            }
            if (mv.line_width_mm - last_width).abs() > 0.005 {
                let _ = writeln!(body, "; LINE_WIDTH: {:.3}", mv.line_width_mm);
                last_width = mv.line_width_mm;
            }

            // Cooling fan override for bridges / steep overhangs
            let target_fan = if mv.overhang_fan && li >= close_n {
                cfg.filament.overhang_fan_speed.max(base_fan_pct)
            } else {
                base_fan_pct
            };
            set_fan(&mut body, &mut cur_part_fan, target_fan);

            // Compute exact rounded-rectangle cross-section area & volumetric flow-clamped feedrate
            let h = f64::from(layer.layer_height_mm);
            let w = f64::from(mv.line_width_mm).max(h * 1.05);
            let bead_area = (w - h) * h + PI * (h * 0.5) * (h * 0.5);
            let e_per_mm = (bead_area * flow_ratio * f64::from(mv.flow_mult)) / fil_area_mm2;

            let mvs_speed_cap = (max_mvs / (bead_area * flow_ratio).max(1e-5)) as f32;
            let scaled_speed = (mv.speed_mms * speed_scale)
                .max(if is_first {
                    15.0
                } else {
                    cfg.filament.slow_down_min_speed
                })
                .min(mv.speed_mms)
                .min(mvs_speed_cap)
                .min(cfg.machine.max_speed_xy);
            let feed = (scaled_speed * 60.0).round();

            set_accel(
                &mut body,
                &mut cur_accel,
                mv.accel_mms2.min(cfg.machine.max_accel_xy),
            );
            if (feed - cur_feed).abs() > 1.0 {
                let _ = writeln!(body, "G1 F{feed:.0}");
                cur_feed = feed;
            }

            // Scarf joint seam ramp (smooth Z + E lead-in along first `scarf_length_mm`)
            if mv.apply_scarf && mv.is_closed && !is_first && cfg.scarf_length_mm > 1.0 {
                emit_scarf_loop(
                    &mut body,
                    mv,
                    cur_z,
                    layer.layer_height_mm,
                    cfg.scarf_length_mm,
                    e_per_mm,
                    scaled_speed,
                    mv.accel_mms2,
                    &mut cur_xy,
                    &mut total_e_mm,
                    &mut layer_elapsed,
                );
            } else if cfg.arc_fitting && mv.points.len() >= 5 {
                let ops = fit_arcs(&mv.points, 0.015);
                for op in ops {
                    match op {
                        FittedOp::Line(dst) => {
                            let d = f64::from((dst - cur_xy).len());
                            if d > 1e-4 {
                                let de = d * e_per_mm;
                                let _ = writeln!(body, "G1 X{:.3} Y{:.3} E{de:.5}", dst.x, dst.y);
                                total_e_mm += de;
                                layer_elapsed += move_time_secs(
                                    d,
                                    f64::from(scaled_speed),
                                    f64::from(mv.accel_mms2),
                                );
                                cur_xy = dst;
                            }
                        }
                        FittedOp::Arc {
                            end,
                            center,
                            clockwise,
                            arc_len,
                        } => {
                            let de = f64::from(arc_len) * e_per_mm;
                            let cmd = if clockwise { "G2" } else { "G3" };
                            let i_off = center.x - cur_xy.x;
                            let j_off = center.y - cur_xy.y;
                            let _ = writeln!(
                                body,
                                "{cmd} X{:.3} Y{:.3} I{i_off:.3} J{j_off:.3} E{de:.5}",
                                end.x, end.y
                            );
                            total_e_mm += de;
                            layer_elapsed += move_time_secs(
                                f64::from(arc_len),
                                f64::from(scaled_speed),
                                f64::from(mv.accel_mms2),
                            );
                            cur_xy = end;
                        }
                    }
                }
            } else {
                for &dst in &mv.points[1..] {
                    let d = f64::from((dst - cur_xy).len());
                    if d > 1e-4 {
                        let de = d * e_per_mm;
                        let _ = writeln!(body, "G1 X{:.3} Y{:.3} E{de:.5}", dst.x, dst.y);
                        total_e_mm += de;
                        layer_elapsed +=
                            move_time_secs(d, f64::from(scaled_speed), f64::from(mv.accel_mms2));
                        cur_xy = dst;
                    }
                }
            }
        }

        if is_first {
            first_layer_secs = layer_elapsed;
        }
        total_motion_secs += layer_elapsed;

        // Emit periodic M73 percent progress
        let pct = (((li + 1) * 100) / total_layers.max(1)).min(99);
        let _ = writeln!(body, "M73 P{pct}");
    }

    // Add purge/load line filament (~32 mm) and P1S preheat/wipe/ABL overhead (~360 s)
    let filament_mm = total_e_mm + 32.0;
    let filament_cm3 = (filament_mm * fil_area_mm2) / 1000.0;
    let filament_g = filament_cm3 * f64::from(cfg.filament.density_g_cm3);

    let model_secs = total_motion_secs.round().max(1.0) as u64;
    let total_secs = model_secs + 360;
    let est_time_str = format_duration(total_secs);
    let model_time_str = format_duration(model_secs);
    let first_time_str = format_duration(first_layer_secs.round() as u64);

    // Compute first-layer XY bounds for adaptive G29 bed leveling
    let (fl_min, fl_size) = layers
        .first()
        .and_then(|l| geom::poly::polyset_bbox(&l.contours))
        .map(|(mn, mx)| {
            let x0 = (mn.x as f64 / geom::SCALE) as f32;
            let y0 = (mn.y as f64 / geom::SCALE) as f32;
            let sx = ((mx.x - mn.x) as f64 / geom::SCALE) as f32;
            let sy = ((mx.y - mn.y) as f64 / geom::SCALE) as f32;
            ([x0, y0], [sx, sy])
        })
        .unwrap_or_else(|| {
            let b = plate_bounds;
            ([b.min.x, b.min.y], [b.size().x, b.size().y])
        });

    let outer_vol_speed = cfg.process.outer_wall_speed
        * cfg.process.outer_wall_width_mm
        * cfg.process.layer_height_mm;
    let start_gcode = cfg.machine.render_start_gcode(
        &cfg.filament,
        cfg.plate,
        fl_min,
        fl_size,
        cfg.extruder_idx,
        outer_vol_speed.min(cfg.filament.max_volumetric_speed),
    );
    let end_gcode = cfg.machine.render_end_gcode(max_z);

    let mut full = String::with_capacity(body.len() + 12_288);
    let _ = writeln!(full, "; HEADER_BLOCK_START");
    let _ = writeln!(
        full,
        "; generated by atom_slicer {}",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        full,
        "; model printing time: {model_time_str}; total estimated time: {est_time_str}"
    );
    let _ = writeln!(
        full,
        "; estimated first layer printing time (normal mode) = {first_time_str}"
    );
    let _ = writeln!(full, "; total layer number: {total_layers}");
    let _ = writeln!(
        full,
        "; filament_density: {:.2}",
        cfg.filament.density_g_cm3
    );
    let _ = writeln!(full, "; filament_diameter: {:.2}", cfg.filament.diameter_mm);
    let _ = writeln!(full, "; max_z_height: {max_z:.2}");
    let _ = writeln!(full, "; filament: 1");
    let _ = writeln!(full, "; HEADER_BLOCK_END\n");

    let _ = writeln!(full, "; CONFIG_BLOCK_START");
    let _ = writeln!(full, "; printer_model = {}", cfg.machine.model);
    let _ = writeln!(full, "; printer_settings_id = {}", cfg.machine.name);
    let _ = writeln!(full, "; print_settings_id = {}", cfg.process.name);
    let _ = writeln!(full, "; filament_settings_id = \"{}\"", cfg.filament.name);
    let _ = writeln!(full, "; filament_type = {}", cfg.filament.material);
    let _ = writeln!(
        full,
        "; nozzle_diameter = {:.2}",
        cfg.machine.nozzle_diameter_mm
    );
    let _ = writeln!(full, "; curr_bed_type = {}", cfg.plate.bambu_name());
    let _ = writeln!(full, "; layer_height = {:.3}", cfg.process.layer_height_mm);
    let _ = writeln!(
        full,
        "; initial_layer_print_height = {:.3}",
        cfg.process.initial_layer_height_mm
    );
    let _ = writeln!(full, "; wall_loops = {}", cfg.process.wall_loops);
    let _ = writeln!(
        full,
        "; sparse_infill_density = {:.0}%",
        cfg.process.sparse_infill_density * 100.0
    );
    let _ = writeln!(
        full,
        "; sparse_infill_pattern = {}",
        cfg.process.sparse_infill_pattern.bambu_name()
    );
    let _ = writeln!(full, "; nozzle_temperature = {}", cfg.filament.nozzle_temp);
    let _ = writeln!(
        full,
        "; textured_plate_temp = {}",
        cfg.filament.textured_plate_temp
    );
    let _ = writeln!(
        full,
        "; reduce_crossing_wall = {}",
        u8::from(cfg.reduce_crossing_wall)
    );
    let _ = writeln!(full, "; enable_support = {}", u8::from(support_used));
    let _ = writeln!(full, "; CONFIG_BLOCK_END\n");

    let _ = writeln!(full, "; EXECUTABLE_BLOCK_START");
    full.push_str(&start_gcode);
    full.push('\n');
    full.push_str(&body);
    full.push('\n');
    full.push_str(&end_gcode);
    let _ = writeln!(full, "M73 P100 R0");
    let _ = writeln!(full, "; EXECUTABLE_BLOCK_END\n");

    let _ = writeln!(full, "; filament used [mm] = {filament_mm:.2}");
    let _ = writeln!(full, "; filament used [cm3] = {filament_cm3:.2}");
    let _ = writeln!(full, "; filament used [g] = {filament_g:.2}");
    let _ = writeln!(
        full,
        "; estimated printing time (normal mode) = {est_time_str}"
    );

    let summary = SliceSummary {
        printer_model: cfg.machine.model.clone(),
        nozzle_diameter_mm: cfg.machine.nozzle_diameter_mm,
        filament_name: cfg.filament.name.clone(),
        filament_type: cfg.filament.material.clone(),
        process_name: cfg.process.name.clone(),
        bed_plate: cfg.plate.bambu_name().into(),
        layer_count: total_layers,
        layer_height_mm: cfg.process.layer_height_mm,
        max_z_mm: max_z,
        filament_mm: (filament_mm * 100.0).round() / 100.0,
        filament_cm3: (filament_cm3 * 100.0).round() / 100.0,
        filament_g: (filament_g * 100.0).round() / 100.0,
        model_time_secs: model_secs,
        total_time_secs: total_secs,
        estimated_time: est_time_str,
        bounds_min: [plate_bounds.min.x, plate_bounds.min.y, plate_bounds.min.z],
        bounds_max: [plate_bounds.max.x, plate_bounds.max.y, plate_bounds.max.z],
        support_used,
        gpu_accelerated: gpu_device.is_some(),
        gpu_device,
        warnings,
        object_names: object_names.to_vec(),
    };

    SliceOutput {
        gcode: full,
        summary,
        bounds: plate_bounds,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_scarf_loop(
    body: &mut String,
    mv: &ToolMove,
    layer_z: f32,
    lh: f32,
    scarf_len_mm: f32,
    e_per_mm: f64,
    speed_mms: f32,
    accel: f32,
    cur_xy: &mut Vec2,
    total_e_mm: &mut f64,
    layer_elapsed: &mut f64,
) {
    // Emit loop with scarf Z/E ramp over the opening `scarf_len_mm`
    let mut dist_so_far = 0.0f32;
    let mut z_set_low = false;
    let start_z = (layer_z - lh * 0.85).max(0.05);

    for &dst in &mv.points[1..] {
        let seg_len = (dst - *cur_xy).len();
        if seg_len < 1e-4 {
            continue;
        }
        if dist_so_far < scarf_len_mm {
            if !z_set_low {
                let _ = writeln!(body, "G1 Z{start_z:.3}");
                z_set_low = true;
            }
            // Subdivide segment across the scarf ramp into smooth ~2 mm steps
            let remain_scarf = (scarf_len_mm - dist_so_far).min(seg_len);
            let steps = (remain_scarf / 2.0).ceil().max(1.0) as usize;
            let orig = *cur_xy;
            let dir = (dst - orig) * (1.0 / seg_len);
            for s in 1..=steps {
                let sub_d = remain_scarf * (s as f32 / steps as f32);
                let p = orig + dir * sub_d;
                let step_len = (p - *cur_xy).len();
                let frac = ((dist_so_far + sub_d) / scarf_len_mm).clamp(0.0, 1.0);
                let z_now = start_z + (layer_z - start_z) * frac;
                let flow_ramp = 0.15 + 0.85 * f64::from(frac);
                let de = f64::from(step_len) * e_per_mm * flow_ramp;
                let _ = writeln!(body, "G1 X{:.3} Y{:.3} Z{z_now:.3} E{de:.5}", p.x, p.y);
                *total_e_mm += de;
                *layer_elapsed +=
                    move_time_secs(f64::from(step_len), f64::from(speed_mms), f64::from(accel));
                *cur_xy = p;
            }
            if remain_scarf < seg_len - 1e-4 {
                let rem = (dst - *cur_xy).len();
                let de = f64::from(rem) * e_per_mm;
                let _ = writeln!(
                    body,
                    "G1 X{:.3} Y{:.3} Z{layer_z:.3} E{de:.5}",
                    dst.x, dst.y
                );
                *total_e_mm += de;
                *layer_elapsed +=
                    move_time_secs(f64::from(rem), f64::from(speed_mms), f64::from(accel));
                *cur_xy = dst;
            }
        } else {
            let de = f64::from(seg_len) * e_per_mm;
            let _ = writeln!(body, "G1 X{:.3} Y{:.3} E{de:.5}", dst.x, dst.y);
            *total_e_mm += de;
            *layer_elapsed +=
                move_time_secs(f64::from(seg_len), f64::from(speed_mms), f64::from(accel));
            *cur_xy = dst;
        }
        dist_so_far += seg_len;
    }
    if z_set_low {
        let _ = writeln!(body, "G1 Z{layer_z:.3}");
    }
}

fn estimate_layer_duration(layer: &PlannedLayer, cfg: &SliceConfig) -> f64 {
    let mut secs = 0.0;
    let mut cur = Vec2::new(128.0, 128.0);
    for mv in &layer.moves {
        if mv.points.len() < 2 {
            continue;
        }
        let travel = (mv.points[0] - cur).len();
        secs += move_time_secs(
            f64::from(travel),
            f64::from(cfg.process.travel_speed),
            f64::from(cfg.process.travel_accel),
        );
        for seg in mv.points.windows(2) {
            let d = (seg[1] - seg[0]).len();
            secs += move_time_secs(
                f64::from(d),
                f64::from(mv.speed_mms),
                f64::from(mv.accel_mms2),
            );
        }
        cur = *mv.points.last().unwrap();
    }
    secs
}

/// Trapezoidal velocity profile move time in seconds.
#[inline]
fn move_time_secs(dist_mm: f64, speed_mms: f64, accel_mms2: f64) -> f64 {
    if dist_mm <= 1e-6 || speed_mms <= 1e-3 {
        return 0.0;
    }
    let a = accel_mms2.max(100.0);
    let d_accel = (speed_mms * speed_mms) / a;
    if dist_mm >= d_accel {
        dist_mm / speed_mms + speed_mms / a
    } else {
        2.0 * (dist_mm / a).sqrt()
    }
}

fn path_len(start: Vec2, pts: &[Vec2]) -> f32 {
    let mut total = 0.0;
    let mut prev = start;
    for &p in pts {
        total += (p - prev).len();
        prev = p;
    }
    total
}

fn set_accel(body: &mut String, cur: &mut f32, target: f32) {
    let t = target.round();
    if (t - *cur).abs() > 10.0 {
        let _ = writeln!(body, "M204 S{t:.0}");
        *cur = t;
    }
}

fn set_fan(body: &mut String, cur: &mut Option<u8>, pct: u8) {
    if *cur != Some(pct) {
        let _ = writeln!(body, "M106 P1 S{}", pct_to_pwm(pct));
        *cur = Some(pct);
    }
}

#[inline]
fn pct_to_pwm(pct: u8) -> u8 {
    ((u16::from(pct.min(100)) * 255 + 50) / 100) as u8
}

fn format_duration(total_secs: u64) -> String {
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours}h {mins:02}m {secs:02}s")
    } else if mins > 0 {
        format!("{mins}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}
