use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use format::{load_3mf_scene, load_stl};
use geom::{
    Bounds, Mesh, P1S_BUILD_VOLUME, PackOptions, Vec3, arrange_on_plate,
    overlaps_p1s_exclusion_zone,
};
use profile::{PrintSequence, SliceConfig};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct PlateObject {
    pub name: String,
    pub mesh: Mesh,
    pub elephant_foot_override: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct PlatePrepOptions {
    pub arrange: bool,
    pub allow_rotations: bool,
    pub center: bool,
    pub ensure_on_bed: bool,
    pub lay_flat: bool,
    pub split_shells: bool,
    pub scale: Option<Vec3>,
    pub rotate_deg: Option<[f64; 3]>,
    pub part_spacing_mm: f32,
}

#[derive(Clone, Debug)]
pub struct PreparedPlate {
    pub objects: Vec<PlateObject>,
    pub bounds: Bounds,
    pub warnings: Vec<String>,
    pub embedded_settings: Option<Value>,
}

/// Raw inputs loaded from `.stl` / `.3mf` files before plate arrangement and orientation.
#[derive(Clone, Debug)]
pub struct RawPlateInputs {
    pub objects: Vec<PlateObject>,
    pub embedded_settings: Option<Value>,
}

/// Load one or more `.stl` or `.3mf` files without modifying placement yet.
pub fn load_plate_inputs(paths: &[&Path]) -> Result<RawPlateInputs> {
    ensure!(
        !paths.is_empty(),
        "expected at least one .stl or .3mf input"
    );

    let mut objects = Vec::new();
    let mut embedded_settings: Option<Value> = None;

    for &path in paths {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        match ext.as_deref() {
            Some("stl") => {
                let name = path
                    .file_stem()
                    .unwrap_or(path.as_os_str())
                    .to_string_lossy()
                    .into_owned();
                let mesh = load_stl(path)?;
                objects.push(PlateObject {
                    name,
                    mesh,
                    elephant_foot_override: None,
                });
            }
            Some("3mf") => {
                let scene = load_3mf_scene(path)
                    .with_context(|| format!("load mesh objects from {}", path.display()))?;
                if embedded_settings.is_none() {
                    embedded_settings = scene.project_settings;
                }
                for obj in scene.objects {
                    objects.push(PlateObject {
                        name: obj.name,
                        mesh: obj.mesh,
                        elephant_foot_override: obj.elephant_foot_override,
                    });
                }
            }
            Some(other) => bail!("cannot slice `.{other}` (supported inputs: .stl, .3mf)"),
            None => bail!("input {} has no file extension", path.display()),
        }
    }

    Ok(RawPlateInputs {
        objects,
        embedded_settings,
    })
}

/// Prepare already-loaded plate inputs (split, transform, lay-flat, arrange, clearance checks).
pub fn prepare_plate(
    raw: RawPlateInputs,
    prep: &PlatePrepOptions,
    cfg: &SliceConfig,
) -> Result<PreparedPlate> {
    let mut objects = raw.objects;
    let embedded_settings = raw.embedded_settings;

    // Optional split multi-shell STL into individual parts
    if prep.split_shells {
        let mut expanded = Vec::new();
        for obj in objects {
            let shells = obj.mesh.split_shells();
            if shells.len() <= 1 {
                expanded.push(obj);
            } else {
                for (i, m) in shells.into_iter().enumerate() {
                    expanded.push(PlateObject {
                        name: format!("{}_{}", obj.name, i + 1),
                        mesh: m,
                        elephant_foot_override: obj.elephant_foot_override,
                    });
                }
            }
        }
        objects = expanded;
    }

    // Fix winding, apply scale / rotate / lay-flat
    for obj in &mut objects {
        let mut m = obj.mesh.clone().with_fixed_winding();
        if let Some(s) = prep.scale {
            m = m.scaled(s);
        }
        if let Some([rx, ry, rz]) = prep.rotate_deg
            && (rx.abs() > 1e-4 || ry.abs() > 1e-4 || rz.abs() > 1e-4)
        {
            m = m.rotated_deg(rx, ry, rz);
        }
        if prep.lay_flat {
            m = m.lay_flat();
        }
        obj.mesh = m;
    }

    let spacing = if prep.part_spacing_mm > 0.0 {
        prep.part_spacing_mm
    } else if cfg.sequence == PrintSequence::ByObject {
        // P1S toolhead gantry clearance for sequential by-object printing
        44.0
    } else {
        let brim_pad = if matches!(
            cfg.brim,
            profile::BrimType::OuterOnly
                | profile::BrimType::OuterAndInner
                | profile::BrimType::Auto
        ) {
            cfg.process.brim_width_mm * 2.0 + 2.0
        } else {
            0.0
        };
        6.0_f32.max(brim_pad)
    };

    let auto_arrange = prep.arrange
        || (objects.len() > 1 && objects.iter().any(|o| !o.mesh.stats.fits_p1s_raw))
        || (objects.len() == 1 && (prep.center || !objects[0].mesh.stats.fits_p1s_raw));

    if auto_arrange {
        let meshes: Vec<Mesh> = objects.iter().map(|o| o.mesh.clone()).collect();
        let placements = arrange_on_plate(
            &meshes,
            PackOptions {
                bed_size_x: cfg.machine.bed_size_x,
                bed_size_y: cfg.machine.bed_size_y,
                margin_mm: 8.0,
                spacing_mm: spacing,
                allow_rotations: prep.allow_rotations,
                avoid_p1s_exclusion: true,
            },
        )
        .map_err(|e| anyhow!("{e}"))?;
        for placement in placements {
            let obj = &mut objects[placement.index];
            let rotated = if placement.rotation_z_deg.abs() > 1e-3 {
                obj.mesh.rotated_deg(0.0, 0.0, placement.rotation_z_deg)
            } else {
                obj.mesh.clone()
            };
            obj.mesh = rotated.translated(placement.offset);
        }
    } else if prep.ensure_on_bed {
        for obj in &mut objects {
            let dz = -obj.mesh.stats.bounds.min.z;
            if dz.abs() > 1e-4 {
                obj.mesh = obj.mesh.translated(Vec3::new(0.0, 0.0, dz));
            }
        }
    }

    // For sequential `by-object` printing, sort shortest first and back-to-front so the gantry clears finished parts
    if cfg.sequence == PrintSequence::ByObject && objects.len() > 1 {
        objects.sort_by(|a, b| {
            a.mesh
                .stats
                .bounds
                .max
                .z
                .total_cmp(&b.mesh.stats.bounds.max.z)
                .then_with(|| {
                    a.mesh
                        .stats
                        .bounds
                        .min
                        .y
                        .total_cmp(&b.mesh.stats.bounds.min.y)
                })
        });
    }

    let mut bounds = Bounds::empty();
    let mut warnings = Vec::new();

    for obj in &objects {
        let b = obj.mesh.stats.bounds;
        bounds.merge(b);
        if !b.fits_within(P1S_BUILD_VOLUME) {
            warnings.push(format!(
                "object `{}` ({:.1}..{:.1}, {:.1}..{:.1}, {:.1}..{:.1}) exceeds P1S 256x256x256 build volume",
                obj.name, b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z
            ));
        }
        if overlaps_p1s_exclusion_zone(b, 0.0) {
            warnings.push(format!(
                "object `{}` overlaps P1S front-left cutter exclusion zone (0..18 x 0..28 mm)",
                obj.name
            ));
        }
        if !obj.mesh.stats.is_watertight() {
            warnings.push(format!(
                "object `{}` is non-manifold ({} open, {} non-manifold edges) — stitching contours",
                obj.name, obj.mesh.stats.boundary_edges, obj.mesh.stats.non_manifold_edges
            ));
        }
    }

    // Verify sequential by-object clearance if requested
    if cfg.sequence == PrintSequence::ByObject && objects.len() > 1 {
        for i in 0..objects.len() {
            for j in (i + 1)..objects.len() {
                let a = objects[i].mesh.stats.bounds;
                let b = objects[j].mesh.stats.bounds;
                let gap_x = (b.min.x - a.max.x).max(a.min.x - b.max.x);
                let gap_y = (b.min.y - a.max.y).max(a.min.y - b.max.y);
                let sep = gap_x.max(gap_y);
                if sep < 36.0 && a.max.z > 25.0 {
                    warnings.push(format!(
                        "by-object clearance between `{}` and `{}` is only {sep:.1} mm (recommend >= 40 mm)",
                        objects[i].name, objects[j].name
                    ));
                }
            }
        }
    }

    Ok(PreparedPlate {
        objects,
        bounds,
        warnings,
        embedded_settings,
    })
}

/// Convenience helper: load `.stl` / `.3mf` inputs and prepare them in one call.
pub fn load_and_prepare_plate(
    paths: &[&Path],
    prep: &PlatePrepOptions,
    cfg: &SliceConfig,
) -> Result<PreparedPlate> {
    let raw = load_plate_inputs(paths)?;
    prepare_plate(raw, prep, cfg)
}
