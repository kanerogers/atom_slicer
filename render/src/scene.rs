use anyhow::Result;
use ash::vk;
use format::{FeatureKind, Toolpath};
use geom::{Bounds, Mesh, P1S_BUILD_VOLUME, Vec3};
use gpu_allocator::vulkan::Allocator;
use meshopt::VertexDataAdapter;

use crate::PreviewContent;
use crate::camera::{MeshShade, OrbitCamera, ToolpathColor, extract_frustum_planes};
use crate::gpu::{
    GpuBuffer, GpuMeshlet, GpuSceneUniform, GpuSegCluster, GpuSegment, GpuVertex, LineVertex,
    upload_device_buffer,
};

const MESHLET_MAX_VERTS: usize = 64;
const MESHLET_MAX_TRIS: usize = 124;
const CAPSULE_CLUSTER_SIZE: usize = 8;

pub(crate) enum GpuScene {
    Mesh {
        meshlets: GpuBuffer,
        vertices: GpuBuffer,
        meshlet_verts: GpuBuffer,
        meshlet_tris: GpuBuffer,
        meshlet_count: u32,
        wireframe: Option<(GpuBuffer, u32)>,
        bounds: Bounds,
        centered_offset: Vec3,
        watertight: bool,
        inverted_winding: bool,
        fits_centered: bool,
        fits_raw: bool,
    },
    Toolpath {
        clusters: Option<GpuBuffer>,
        segments: Option<GpuBuffer>,
        cluster_count: u32,
        travels: Option<GpuBuffer>,
        travel_layers: Vec<(u32, u32)>,
        bounds: Bounds,
        total_layers: u32,
        min_feedrate: f32,
        max_feedrate: f32,
        fits_plate: bool,
    },
}

impl GpuScene {
    pub(crate) fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        match self {
            GpuScene::Mesh {
                meshlets,
                vertices,
                meshlet_verts,
                meshlet_tris,
                wireframe,
                ..
            } => {
                meshlets.destroy(device, allocator);
                vertices.destroy(device, allocator);
                meshlet_verts.destroy(device, allocator);
                meshlet_tris.destroy(device, allocator);
                if let Some((buf, _)) = wireframe {
                    buf.destroy(device, allocator);
                }
            }
            GpuScene::Toolpath {
                clusters,
                segments,
                travels,
                ..
            } => {
                if let Some(buf) = clusters {
                    buf.destroy(device, allocator);
                }
                if let Some(buf) = segments {
                    buf.destroy(device, allocator);
                }
                if let Some(buf) = travels {
                    buf.destroy(device, allocator);
                }
            }
        }
    }
}

pub(crate) struct SceneState {
    pub(crate) center_on_plate: bool,
    pub(crate) show_plate: bool,
    pub(crate) mesh_shade: MeshShade,
    pub(crate) cut_fraction: Option<f32>,
    pub(crate) toolpath_color: ToolpathColor,
    pub(crate) show_travels: bool,
    pub(crate) active_layer: u32,
    pub(crate) solo_layer: bool,
    pub(crate) auto_spin: bool,
    pub(crate) animating: bool,
}

pub(crate) fn build_scene_uniform(
    scene: Option<&GpuScene>,
    camera: &OrbitCamera,
    state: &SceneState,
    extent: vk::Extent2D,
) -> GpuSceneUniform {
    let aspect = extent.width as f32 / extent.height.max(1) as f32;
    let vp = camera.view_proj(aspect);
    let eye = camera.eye();
    let frustum = extract_frustum_planes(vp);
    let world_px_per_dist = (2.0 * (19.0_f32.to_radians()).tan()) / (extent.height.max(1) as f32);

    match scene {
        Some(GpuScene::Mesh {
            bounds,
            centered_offset,
            watertight,
            inverted_winding,
            fits_centered,
            fits_raw,
            ..
        }) => {
            let offset = if state.center_on_plate {
                *centered_offset
            } else {
                Vec3::ZERO
            };
            let shifted = bounds.translate(offset);
            let cut_z = state
                .cut_fraction
                .map(|f| shifted.min.z + (shifted.max.z - shifted.min.z) * f.clamp(0.01, 1.0))
                .unwrap_or(1e9);
            let fp_center = shifted.center();
            let fp_half = shifted.size().scale(0.5);
            let fits = if state.center_on_plate {
                *fits_centered
            } else {
                *fits_raw
            };
            // Backface normal-cone culling is exact on closed shells when cutaway is off.
            let cone_cull = u32::from(*watertight && state.cut_fraction.is_none());
            GpuSceneUniform {
                view_proj: vp.to_cols_array(),
                frustum,
                eye: [eye.x, eye.y, eye.z, world_px_per_dist],
                offset_cut: [offset.x, offset.y, offset.z, cut_z],
                bounds_z: [
                    shifted.min.z,
                    shifted.max.z,
                    shifted.min.z + 0.18,
                    if *inverted_winding { -1.0 } else { 1.0 },
                ],
                footprint_xy: [fp_center.x, fp_center.y, fp_half.x, fp_half.y],
                mode_flags: [state.mesh_shade.shader_id(), cone_cull, 0, 0],
                toolpath_params: [1.0, 0.0, 1.0, if fits { 1.0 } else { 0.0 }],
            }
        }
        Some(GpuScene::Toolpath {
            bounds,
            total_layers,
            min_feedrate,
            max_feedrate,
            fits_plate,
            ..
        }) => {
            let fp_center = bounds.center();
            let fp_half = bounds.size().scale(0.5);
            let max_layer = state.active_layer.min(total_layers.saturating_sub(1));
            GpuSceneUniform {
                view_proj: vp.to_cols_array(),
                frustum,
                eye: [eye.x, eye.y, eye.z, world_px_per_dist],
                offset_cut: [0.0, 0.0, 0.0, 1e9],
                bounds_z: [bounds.min.z, bounds.max.z, bounds.min.z + 0.18, 1.0],
                footprint_xy: [fp_center.x, fp_center.y, fp_half.x, fp_half.y],
                mode_flags: [
                    state.toolpath_color.shader_id(),
                    0,
                    u32::from(state.solo_layer),
                    max_layer,
                ],
                toolpath_params: [
                    (*total_layers).max(1) as f32,
                    *min_feedrate,
                    *max_feedrate,
                    if *fits_plate { 1.0 } else { 0.0 },
                ],
            }
        }
        None => GpuSceneUniform {
            view_proj: vp.to_cols_array(),
            frustum,
            eye: [eye.x, eye.y, eye.z, world_px_per_dist],
            offset_cut: [0.0, 0.0, 0.0, 1e9],
            bounds_z: [0.0, 1.0, 0.18, 1.0],
            footprint_xy: [128.0, 128.0, 1.0, 1.0],
            mode_flags: [0, 0, 0, 0],
            toolpath_params: [1.0, 0.0, 1.0, 1.0],
        },
    }
}

pub(crate) fn layer_draw_range(
    layers: &[(u32, u32)],
    max_layer: usize,
    solo: bool,
) -> Option<(u32, u32)> {
    if layers.is_empty() {
        return None;
    }
    let idx = max_layer.min(layers.len() - 1);
    if solo {
        Some(layers[idx])
    } else {
        let (last_first, last_count) = layers[idx];
        Some((0, last_first + last_count))
    }
}

pub(crate) fn upload_scene(
    device: &ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    allocator: &mut Allocator,
    content: &PreviewContent,
) -> Result<GpuScene> {
    match content {
        PreviewContent::Mesh(mesh) => {
            let built = build_meshlet_data(mesh);
            let meshlet_count = built.meshlets.len() as u32;
            let storage = vk::BufferUsageFlags::STORAGE_BUFFER;

            let meshlets = upload_device_buffer(
                device,
                queue,
                cmd_pool,
                allocator,
                bytemuck::cast_slice(&built.meshlets),
                storage,
                "stl-meshlets",
            )?;
            let vertices = upload_device_buffer(
                device,
                queue,
                cmd_pool,
                allocator,
                bytemuck::cast_slice(&built.vertices),
                storage,
                "stl-vertices",
            )?;
            let meshlet_verts = upload_device_buffer(
                device,
                queue,
                cmd_pool,
                allocator,
                bytemuck::cast_slice(&built.meshlet_verts),
                storage,
                "stl-meshlet-verts",
            )?;
            let meshlet_tris = upload_device_buffer(
                device,
                queue,
                cmd_pool,
                allocator,
                &built.meshlet_tris,
                storage,
                "stl-meshlet-tris",
            )?;

            let wire_verts = build_wireframe_vertices(mesh);
            let wireframe = if !wire_verts.is_empty() {
                let count = wire_verts.len() as u32;
                let buf = upload_device_buffer(
                    device,
                    queue,
                    cmd_pool,
                    allocator,
                    bytemuck::cast_slice(&wire_verts),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    "stl-wireframe",
                )?;
                Some((buf, count))
            } else {
                None
            };
            Ok(GpuScene::Mesh {
                meshlets,
                vertices,
                meshlet_verts,
                meshlet_tris,
                meshlet_count,
                wireframe,
                bounds: mesh.stats.bounds,
                centered_offset: mesh.centered_offset(P1S_BUILD_VOLUME),
                watertight: mesh.stats.is_watertight(),
                inverted_winding: mesh.stats.inverted_winding,
                fits_centered: mesh.stats.fits_p1s_centered,
                fits_raw: mesh.stats.fits_p1s_raw,
            })
        }
        PreviewContent::Toolpath(tp) => {
            let built = build_capsule_clusters(tp);
            let cluster_count = built.clusters.len() as u32;
            let storage = vk::BufferUsageFlags::STORAGE_BUFFER;

            let clusters = if !built.clusters.is_empty() {
                Some(upload_device_buffer(
                    device,
                    queue,
                    cmd_pool,
                    allocator,
                    bytemuck::cast_slice(&built.clusters),
                    storage,
                    "gcode-clusters",
                )?)
            } else {
                None
            };
            let segments = if !built.segments.is_empty() {
                Some(upload_device_buffer(
                    device,
                    queue,
                    cmd_pool,
                    allocator,
                    bytemuck::cast_slice(&built.segments),
                    storage,
                    "gcode-segments",
                )?)
            } else {
                None
            };
            let travels = if !built.travels.is_empty() {
                Some(upload_device_buffer(
                    device,
                    queue,
                    cmd_pool,
                    allocator,
                    bytemuck::cast_slice(&built.travels),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    "gcode-travels",
                )?)
            } else {
                None
            };
            Ok(GpuScene::Toolpath {
                clusters,
                segments,
                cluster_count,
                travels,
                travel_layers: built.travel_layers,
                bounds: tp.stats.bounds,
                total_layers: tp.stats.layer_count.max(1) as u32,
                min_feedrate: tp.stats.min_feedrate,
                max_feedrate: tp.stats.max_feedrate,
                fits_plate: tp.stats.fits_p1s,
            })
        }
    }
}

struct BuiltMeshlets {
    vertices: Vec<GpuVertex>,
    meshlets: Vec<GpuMeshlet>,
    meshlet_verts: Vec<u32>,
    meshlet_tris: Vec<u8>,
}

/// Generates crease-split indexed vertices, optimizes cache/overdraw, and builds hardware meshlets
/// with tight bounding spheres and backface normal cones via `meshoptimizer`.
fn build_meshlet_data(mesh: &Mesh) -> BuiltMeshlets {
    let mut smooth = vec![Vec3::ZERO; mesh.vertices.len()];
    for &[i0, i1, i2] in &mesh.faces {
        let a = mesh.vertices[i0 as usize];
        let b = mesh.vertices[i1 as usize];
        let c = mesh.vertices[i2 as usize];
        let area_n = (b - a).cross(c - a);
        for &i in &[i0, i1, i2] {
            smooth[i as usize] = smooth[i as usize] + area_n;
        }
    }
    let smooth: Vec<Vec3> = smooth
        .into_iter()
        .map(|n| n.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0)))
        .collect();

    const CREASE_COS: f32 = 0.819; // ~35 deg
    let mut raw_verts = Vec::with_capacity(mesh.faces.len() * 3);
    for (face_idx, &[i0, i1, i2]) in mesh.faces.iter().enumerate() {
        let face_n = mesh.normals[face_idx];
        for &i in &[i0, i1, i2] {
            let p = mesh.vertices[i as usize];
            let avg_n = smooth[i as usize];
            let n = if face_n.dot(avg_n) >= CREASE_COS {
                avg_n
            } else {
                face_n
            };
            raw_verts.push(GpuVertex {
                pos: [p.x, p.y, p.z],
                normal: [n.x, n.y, n.z],
            });
        }
    }

    // Deduplicate identical (position, normal) corners into a compact indexed mesh.
    let (unique_count, remap) = meshopt::generate_vertex_remap(&raw_verts, None);
    let mut indices = meshopt::remap_index_buffer(None, raw_verts.len(), &remap);
    let vertices = meshopt::remap_vertex_buffer(&raw_verts, unique_count, &remap);

    meshopt::optimize_vertex_cache_in_place(&mut indices, vertices.len());
    let adapter =
        VertexDataAdapter::new(bytemuck::cast_slice(&vertices), size_of::<GpuVertex>(), 0)
            .expect("valid GpuVertex position adapter");
    meshopt::optimize_overdraw_in_place(&mut indices, &adapter, 1.05);
    let vertices = meshopt::optimize_vertex_fetch(&mut indices, &vertices);

    let adapter =
        VertexDataAdapter::new(bytemuck::cast_slice(&vertices), size_of::<GpuVertex>(), 0)
            .expect("valid GpuVertex position adapter");

    let built = meshopt::build_meshlets(
        &indices,
        &adapter,
        MESHLET_MAX_VERTS,
        MESHLET_MAX_TRIS,
        0.25,
    );

    let mut meshlets = Vec::with_capacity(built.len());
    for (idx, m) in built.meshlets.iter().enumerate() {
        let bounds = meshopt::compute_meshlet_bounds(built.get(idx), &adapter);
        meshlets.push(GpuMeshlet {
            vertex_offset: m.vertex_offset,
            triangle_offset: m.triangle_offset,
            vertex_count: m.vertex_count,
            triangle_count: m.triangle_count,
            center: bounds.center,
            radius: bounds.radius,
            cone_axis: bounds.cone_axis,
            cone_cutoff: bounds.cone_cutoff,
        });
    }

    BuiltMeshlets {
        vertices,
        meshlets,
        meshlet_verts: built.vertices,
        meshlet_tris: built.triangles,
    }
}

fn build_wireframe_vertices(mesh: &Mesh) -> Vec<LineVertex> {
    let mut out = Vec::with_capacity(mesh.wireframe_edges.len() * 2);
    let col = [0.20, 0.86, 1.0, 0.92];
    for &[i0, i1] in &mesh.wireframe_edges {
        let a = mesh.vertices[i0 as usize];
        let b = mesh.vertices[i1 as usize];
        out.push(LineVertex {
            pos: [a.x, a.y, a.z],
            color: col,
        });
        out.push(LineVertex {
            pos: [b.x, b.y, b.z],
            color: col,
        });
    }
    out
}

struct BuiltCapsuleScene {
    segments: Vec<GpuSegment>,
    clusters: Vec<GpuSegCluster>,
    travels: Vec<LineVertex>,
    travel_layers: Vec<(u32, u32)>,
}

/// Packs G-code extrusion segments into 8-segment spatial clusters with tight bounding spheres
/// for GPU Task+Mesh shader culling and analytical flattened-capsule ray intersection.
fn build_capsule_clusters(tp: &Toolpath) -> BuiltCapsuleScene {
    let num_layers = tp.stats.layer_count.max(1);
    let default_h = tp.stats.layer_height_mm.unwrap_or(0.2);

    let mut segs_by_layer: Vec<Vec<GpuSegment>> = vec![Vec::new(); num_layers];
    let mut travels_by_layer: Vec<Vec<LineVertex>> = vec![Vec::new(); num_layers];
    let travel_col = [0.26, 0.40, 0.56, 0.40];

    for seg in &tp.segments {
        let li = (seg.layer as usize).min(num_layers - 1);
        if seg.feature == FeatureKind::Travel {
            travels_by_layer[li].push(LineVertex {
                pos: [seg.a.x, seg.a.y, seg.a.z],
                color: travel_col,
            });
            travels_by_layer[li].push(LineVertex {
                pos: [seg.b.x, seg.b.y, seg.b.z],
                color: travel_col,
            });
        } else {
            let h = if li > 0 && li < tp.layer_z.len() {
                (tp.layer_z[li] - tp.layer_z[li - 1]).clamp(0.08, 0.45)
            } else {
                default_h
            };
            let width_um = (seg.width_mm.clamp(0.28, 0.90) * 1000.0).round() as u32;
            let packed_feat_width = (seg.feature as u32 & 0xFF) | ((width_um & 0xFFFF) << 8);
            segs_by_layer[li].push(GpuSegment {
                a: [seg.a.x, seg.a.y, seg.a.z],
                b: [seg.b.x, seg.b.y, seg.b.z],
                layer: li as u32,
                packed_feat_width,
                feedrate: seg.feedrate,
                height: h,
            });
        }
    }

    let mut segments = Vec::with_capacity(tp.stats.extrusion_segments);
    let mut clusters =
        Vec::with_capacity(tp.stats.extrusion_segments.div_ceil(CAPSULE_CLUSTER_SIZE));
    for (li, layer_segs) in segs_by_layer.into_iter().enumerate() {
        for chunk in layer_segs.chunks(CAPSULE_CLUSTER_SIZE) {
            let seg_offset = segments.len() as u32;
            let seg_count = chunk.len() as u32;
            let mut b = Bounds::empty();
            let mut max_pad = 0.0f32;
            for s in chunk {
                b.expand(Vec3::new(s.a[0], s.a[1], s.a[2]));
                b.expand(Vec3::new(s.b[0], s.b[1], s.b[2]));
                let width_mm = (((s.packed_feat_width >> 8) & 0xFFFF) as f32) * 0.001;
                max_pad = max_pad.max(width_mm * 0.6).max(s.height);
            }
            let center = b.center();
            let radius = b.radius() + max_pad;
            clusters.push(GpuSegCluster {
                seg_offset,
                seg_count,
                min_layer: li as u32,
                max_layer: li as u32,
                center: [center.x, center.y, center.z],
                radius,
            });
            segments.extend_from_slice(chunk);
        }
    }

    let mut travels = Vec::with_capacity(tp.stats.travel_segments * 2);
    let mut travel_layers = Vec::with_capacity(num_layers);
    for mut layer in travels_by_layer {
        let first = travels.len() as u32;
        let count = layer.len() as u32;
        travels.append(&mut layer);
        travel_layers.push((first, count));
    }

    BuiltCapsuleScene {
        segments,
        clusters,
        travels,
        travel_layers,
    }
}

pub(crate) fn build_p1s_cage_vertices() -> Vec<LineVertex> {
    let s = P1S_BUILD_VOLUME.x;
    let h = P1S_BUILD_VOLUME.z;
    let col = [0.16, 0.25, 0.36, 0.30];
    let mut v = Vec::with_capacity(16);
    let mut seg = |a: [f32; 3], b: [f32; 3]| {
        v.push(LineVertex { pos: a, color: col });
        v.push(LineVertex { pos: b, color: col });
    };
    seg([0.0, 0.0, 0.0], [0.0, 0.0, h]);
    seg([s, 0.0, 0.0], [s, 0.0, h]);
    seg([s, s, 0.0], [s, s, h]);
    seg([0.0, s, 0.0], [0.0, s, h]);
    seg([0.0, 0.0, h], [s, 0.0, h]);
    seg([s, 0.0, h], [s, s, h]);
    seg([s, s, h], [0.0, s, h]);
    seg([0.0, s, h], [0.0, 0.0, h]);
    v
}

pub(crate) fn build_axis_gizmo_vertices() -> Vec<LineVertex> {
    let mut v = Vec::with_capacity(6);
    let mut axis = |end: [f32; 3], color: [f32; 4]| {
        v.push(LineVertex {
            pos: [0.0, 0.0, 0.0],
            color,
        });
        v.push(LineVertex { pos: end, color });
    };
    axis([0.85, 0.0, 0.0], [0.95, 0.25, 0.28, 1.0]); // X (RED)
    axis([0.0, 0.85, 0.0], [0.22, 0.86, 0.52, 1.0]); // Y (MINT)
    axis([0.0, 0.0, 0.85], [0.18, 0.80, 0.96, 1.0]); // Z (CYAN)
    v
}
