pub mod emit;
pub mod gpu;
pub mod infill;
pub mod planner;
pub mod plate;
pub mod support;

use std::path::Path;

use anyhow::{Result, ensure};
use geom::{Bounds, Mesh, PolySet, chain_segments};
use profile::{PrintSequence, SliceConfig};

pub use emit::{SliceOutput, SliceSummary};
pub use gpu::GpuSlicer;
pub use plate::{
    PlateObject, PlatePrepOptions, PreparedPlate, RawPlateInputs, load_and_prepare_plate,
    load_plate_inputs, prepare_plate,
};

/// Slice one or more `.stl` / `.3mf` files directly to P1S G-code + summary metrics.
pub fn slice_files(
    paths: &[&Path],
    prep: &PlatePrepOptions,
    cfg: &SliceConfig,
    apply_embedded_3mf_settings: bool,
) -> Result<(SliceOutput, PreparedPlate)> {
    let raw = load_plate_inputs(paths)?;
    let mut effective_cfg = cfg.clone();
    if apply_embedded_3mf_settings && let Some(ref json) = raw.embedded_settings {
        effective_cfg.apply_bambu_json(json);
    }
    let plate = prepare_plate(raw, prep, &effective_cfg)?;
    let output = slice_prepared_plate(&plate, &effective_cfg)?;
    Ok((output, plate))
}

/// Slice an already-prepared plate into complete Bambu Lab P1S G-code.
pub fn slice_prepared_plate(plate: &PreparedPlate, cfg: &SliceConfig) -> Result<SliceOutput> {
    ensure!(
        !plate.objects.is_empty(),
        "plate contains no objects to slice"
    );

    // Initialize headless Vulkan compute accelerator when enabled & available
    let mut gpu = if cfg.use_gpu {
        GpuSlicer::new().ok()
    } else {
        None
    };
    let gpu_device = gpu.as_ref().map(|g| g.device_name().to_owned());

    let object_names: Vec<String> = plate.objects.iter().map(|o| o.name.clone()).collect();

    if cfg.sequence == PrintSequence::ByObject && plate.objects.len() > 1 {
        // Sequential by-object: slice & plan each object from Z=0 to its top in turn
        let mut all_layers = Vec::new();
        for (obj_idx, obj) in plate.objects.iter().enumerate() {
            let (z_top, z_slice, heights) = build_layer_schedule(obj.mesh.stats.bounds, cfg);
            if z_top.is_empty() {
                continue;
            }
            let contours =
                slice_mesh_contours(&obj.mesh, &z_slice, cfg.process.resolution_mm, &mut gpu);
            let supports = support::generate_supports(&contours, &heights, cfg);
            let ef = obj
                .elephant_foot_override
                .unwrap_or(cfg.process.elephant_foot_comp_mm);
            let mut planned =
                planner::plan_layers(obj_idx, &contours, &supports, &z_top, &heights, ef, cfg);
            all_layers.append(&mut planned);
        }
        // Re-index sequential layer numbers monotonically for M73 progress
        for (idx, l) in all_layers.iter_mut().enumerate() {
            l.layer_idx = idx;
        }
        Ok(emit::emit_gcode(
            &all_layers,
            &object_names,
            plate.bounds,
            cfg,
            gpu_device,
            plate.warnings.clone(),
        ))
    } else {
        // Standard ByLayer: slice all objects across shared global Z schedule
        let (z_top, z_slice, heights) = build_layer_schedule(plate.bounds, cfg);
        ensure!(
            !z_top.is_empty(),
            "model height is too thin to produce any layer"
        );

        let mut merged_contours: Vec<PolySet> = vec![Vec::new(); z_top.len()];
        let mut per_obj_layers = Vec::with_capacity(plate.objects.len());

        for (obj_idx, obj) in plate.objects.iter().enumerate() {
            let contours =
                slice_mesh_contours(&obj.mesh, &z_slice, cfg.process.resolution_mm, &mut gpu);
            for (li, polys) in contours.iter().enumerate() {
                merged_contours[li].extend(polys.iter().cloned());
            }
            per_obj_layers.push((obj_idx, obj, contours));
        }

        // Generate shared support structures across the whole plate
        let supports = support::generate_supports(&merged_contours, &heights, cfg);

        let planned = if per_obj_layers.len() == 1 {
            let (obj_idx, obj, contours) = &per_obj_layers[0];
            let ef = obj
                .elephant_foot_override
                .unwrap_or(cfg.process.elephant_foot_comp_mm);
            planner::plan_layers(*obj_idx, contours, &supports, &z_top, &heights, ef, cfg)
        } else {
            // Plan each object independently (honoring per-object elephant foot overrides) and combine per layer
            let mut combined: Vec<planner::PlannedLayer> = (0..z_top.len())
                .map(|li| planner::PlannedLayer {
                    layer_idx: li,
                    z_mm: z_top[li],
                    layer_height_mm: heights[li],
                    moves: Vec::new(),
                    contours: merged_contours[li].clone(),
                })
                .collect();

            let empty_supports = vec![support::LayerSupport::default(); z_top.len()];
            for (i, (obj_idx, obj, contours)) in per_obj_layers.iter().enumerate() {
                let sup_slice = if i == 0 { &supports } else { &empty_supports };
                let ef = obj
                    .elephant_foot_override
                    .unwrap_or(cfg.process.elephant_foot_comp_mm);
                let obj_planned =
                    planner::plan_layers(*obj_idx, contours, sup_slice, &z_top, &heights, ef, cfg);
                for (li, mut pl) in obj_planned.into_iter().enumerate() {
                    combined[li].moves.append(&mut pl.moves);
                }
            }
            combined
        };

        Ok(emit::emit_gcode(
            &planned,
            &object_names,
            plate.bounds,
            cfg,
            gpu_device,
            plate.warnings.clone(),
        ))
    }
}

fn build_layer_schedule(bounds: Bounds, cfg: &SliceConfig) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let max_z = bounds.max.z;
    if max_z <= 0.02 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let h0 = cfg.process.initial_layer_height_mm.max(0.05);
    let h = cfg.process.layer_height_mm.max(0.04);

    let mut z_top = Vec::new();
    let mut z_slice = Vec::new();
    let mut heights = Vec::new();

    // Layer 0
    z_top.push(h0);
    z_slice.push((h0 * 0.5).min(max_z * 0.5));
    heights.push(h0);

    let mut cur = h0;
    while cur + h * 0.25 < max_z {
        let next = cur + h;
        let mid = cur + h * 0.5;
        if mid < max_z {
            z_top.push(next);
            z_slice.push(mid);
            heights.push(h);
        }
        cur = next;
    }

    (z_top, z_slice, heights)
}

fn slice_mesh_contours(
    mesh: &Mesh,
    z_slice: &[f32],
    resolution_mm: f32,
    gpu: &mut Option<GpuSlicer>,
) -> Vec<PolySet> {
    let raw_segs = if let Some(g) = gpu.as_mut() {
        g.slice_mesh(mesh, z_slice)
            .unwrap_or_else(|_| mesh.slice_z_cpu(z_slice))
    } else {
        mesh.slice_z_cpu(z_slice)
    };

    let n = raw_segs.len();
    let tol = f64::from(resolution_mm.max(0.005));
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(n)
        .max(1);
    let chunk = n.div_ceil(threads);
    let mut out: Vec<PolySet> = vec![Vec::new(); n];

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (ci, out_slice) in out.chunks_mut(chunk).enumerate() {
            let start = ci * chunk;
            let seg_slice = &raw_segs[start..start + out_slice.len()];
            handles.push(s.spawn(move || {
                for (dst, segs) in out_slice.iter_mut().zip(seg_slice.iter()) {
                    *dst = chain_segments(segs, tol);
                }
            }));
        }
        for h in handles {
            h.join().expect("contour chaining thread panicked");
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use format::Toolpath;
    use geom::{MeshFormat, Vec3};
    use profile::{BrimType, InfillPattern, ScarfSeam, SupportType};
    use std::io::BufReader;

    fn make_box(x0: f32, y0: f32, z0: f32, sx: f32, sy: f32, sz: f32) -> Mesh {
        let p = |x: f32, y: f32, z: f32| Vec3::new(x0 + x * sx, y0 + y * sy, z0 + z * sz);
        let v = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(1.0, 0.0, 1.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 1.0),
        ];
        let tris = vec![
            [v[0], v[2], v[1]],
            [v[0], v[3], v[2]],
            [v[4], v[5], v[6]],
            [v[4], v[6], v[7]],
            [v[0], v[1], v[5]],
            [v[0], v[5], v[4]],
            [v[2], v[3], v[7]],
            [v[2], v[7], v[6]],
            [v[0], v[4], v[7]],
            [v[0], v[7], v[3]],
            [v[1], v[2], v[6]],
            [v[1], v[6], v[5]],
        ];
        Mesh::from_triangles(&tris, MeshFormat::BinaryStl, Some("box".into()), 0).unwrap()
    }

    #[test]
    fn slices_calibration_cube_with_vulkan_and_roundtrips_through_gcode_parser() {
        let cube = make_box(118.0, 118.0, 0.0, 20.0, 20.0, 10.0);
        let plate = PreparedPlate {
            bounds: cube.stats.bounds,
            objects: vec![PlateObject {
                name: "cal_cube".into(),
                mesh: cube,
                elephant_foot_override: None,
            }],
            warnings: Vec::new(),
            embedded_settings: None,
        };

        let mut cfg = SliceConfig::default();
        cfg.process.sparse_infill_pattern = InfillPattern::Gyroid;
        cfg.brim = BrimType::OuterOnly;
        cfg.scarf_seam = ScarfSeam::Contour;

        let out = slice_prepared_plate(&plate, &cfg).unwrap();
        assert!(
            out.summary.gpu_accelerated,
            "expected Vulkan compute slicing"
        );
        assert_eq!(out.summary.layer_count, 50);
        assert!(out.summary.filament_g > 1.0 && out.summary.filament_g < 12.0);
        assert!(out.gcode.contains("G29.1 Z-0.04"));
        assert!(out.gcode.contains("; FEATURE: Outer wall"));
        assert!(out.gcode.contains("; FEATURE: Inner wall"));
        assert!(out.gcode.contains("; FEATURE: Sparse infill"));
        assert!(out.gcode.contains("; FEATURE: Top surface"));
        assert!(out.gcode.contains("; FEATURE: Brim"));

        let tp = Toolpath::parse_reader(
            BufReader::new(out.gcode.as_bytes()),
            out.gcode.len() as u64,
            None,
        )
        .unwrap();
        assert!(tp.stats.fits_p1s);
        assert!(tp.stats.extrusion_segments > 300);
        assert_eq!(tp.stats.nozzle_temp, Some(220));
        assert_eq!(tp.stats.bed_temp, Some(55));
    }

    #[test]
    fn slices_t_overhang_with_normal_and_tree_supports() {
        // Build an inverted L / T overhang: pillar [118..126]x[118..126]x[0..6] + shelf [118..140]x[118..126]x[6..8]
        let pillar = make_box(118.0, 118.0, 0.0, 8.0, 8.0, 6.0);
        let shelf = make_box(118.0, 118.0, 6.0, 22.0, 8.0, 2.0);
        let combined = Mesh::merge_all(&[pillar, shelf]).unwrap();
        let plate = PreparedPlate {
            bounds: combined.stats.bounds,
            objects: vec![PlateObject {
                name: "overhang_t".into(),
                mesh: combined,
                elephant_foot_override: None,
            }],
            warnings: Vec::new(),
            embedded_settings: None,
        };

        for sup in [SupportType::Normal, SupportType::Tree] {
            let cfg = SliceConfig {
                support: sup,
                ..Default::default()
            };
            let out = slice_prepared_plate(&plate, &cfg).unwrap();
            assert!(out.summary.support_used, "expected support for {sup:?}");
            assert!(out.gcode.contains("; FEATURE: Support"));
        }
    }
}
