use std::mem::ManuallyDrop;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use geom::{Mesh, PolySet, Vec2};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};

mod compute_shaders {
    include!(concat!(env!("OUT_DIR"), "/compute_shaders.rs"));
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTri {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSeg {
    layer_idx: u32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SlicePush {
    tris_bda: u64,
    z_bda: u64,
    segs_bda: u64,
    counter_bda: u64,
    tri_count: u32,
    layer_count: u32,
    max_segs: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuEdge {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SdfPush {
    queries_bda: u64,
    edges_bda: u64,
    out_bda: u64,
    query_count: u32,
    edge_count: u32,
}

struct GpuBuf {
    raw: vk::Buffer,
    bda: u64,
    alloc: Option<Allocation>,
}

impl GpuBuf {
    fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe { device.destroy_buffer(self.raw, None) };
        if let Some(a) = self.alloc.take() {
            let _ = allocator.free(a);
        }
    }
}

/// Headless Vulkan 1.3 compute accelerator for triangle-plane slicing and 2D SDF overhang/support queries.
pub struct GpuSlicer {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    allocator: ManuallyDrop<Allocator>,
    slice_layout: vk::PipelineLayout,
    slice_pipeline: vk::Pipeline,
    sdf_layout: vk::PipelineLayout,
    sdf_pipeline: vk::Pipeline,
    device_name: String,
}

impl GpuSlicer {
    /// Initialize a headless Vulkan 1.3 compute device (returns `Err` if no Vulkan compute GPU is available).
    pub fn new() -> Result<Self> {
        let entry = ash::Entry::linked();
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"atom_slicer_compute")
            .engine_name(c"atom_slicer")
            .api_version(vk::API_VERSION_1_3);
        let avail_inst_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_portability_enum = avail_inst_exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_enumeration::NAME));
        let mut inst_exts = Vec::new();
        let mut inst_flags = vk::InstanceCreateFlags::empty();
        if has_portability_enum {
            inst_exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
            inst_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_exts)
            .flags(inst_flags);
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .context("create headless Vulkan 1.3 instance")?;

        let physicals = unsafe { instance.enumerate_physical_devices() }
            .context("enumerate Vulkan physical devices")?;

        let mut picked = None;
        for p in physicals {
            let props = unsafe { instance.get_physical_device_properties(p) };
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let mut bda = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut bda);
            unsafe { instance.get_physical_device_features2(p, &mut feats) };
            if bda.buffer_device_address == 0 || bda.scalar_block_layout == 0 {
                continue;
            }
            let qprops = unsafe { instance.get_physical_device_queue_family_properties(p) };
            let Some(qf) = qprops
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                _ => 1,
            };
            let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if picked.as_ref().is_none_or(|(s, _, _, _)| score > *s) {
                picked = Some((score, p, qf as u32, name));
            }
        }

        let (_, physical, queue_family, device_name) =
            picked.ok_or_else(|| anyhow!("no Vulkan 1.3 compute GPU with BDA available"))?;

        let dev_ext_props =
            unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let mut dev_exts = Vec::new();
        if dev_ext_props
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_subset::NAME))
        {
            dev_exts.push(ash::khr::portability_subset::NAME.as_ptr());
        }

        let prios = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prios)];
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let device = unsafe { instance.create_device(physical, &dinfo, None) }
            .context("create Vulkan compute logical device")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None)? };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: physical,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .context("create Vulkan compute allocator")?;

        let (slice_layout, slice_pipeline) = create_compute_pipeline(
            &device,
            compute_shaders::SLICE_TRIS_COMP,
            size_of::<SlicePush>() as u32,
        )?;
        let (sdf_layout, sdf_pipeline) = create_compute_pipeline(
            &device,
            compute_shaders::LAYER_SDF_COMP,
            size_of::<SdfPush>() as u32,
        )?;

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            allocator: ManuallyDrop::new(allocator),
            slice_layout,
            slice_pipeline,
            sdf_layout,
            sdf_pipeline,
            device_name,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Slice a triangle mesh across all `z_planes` in parallel on the GPU.
    pub fn slice_mesh(&mut self, mesh: &Mesh, z_planes: &[f32]) -> Result<Vec<Vec<(Vec2, Vec2)>>> {
        let mut layers = vec![Vec::new(); z_planes.len()];
        if mesh.faces.is_empty() || z_planes.is_empty() {
            return Ok(layers);
        }

        let tris: Vec<GpuTri> = mesh
            .faces
            .iter()
            .map(|&[i0, i1, i2]| {
                let a = mesh.vertices[i0 as usize];
                let b = mesh.vertices[i1 as usize];
                let c = mesh.vertices[i2 as usize];
                GpuTri {
                    a: [a.x, a.y, a.z, 0.0],
                    b: [b.x, b.y, b.z, 0.0],
                    c: [c.x, c.y, c.z, 0.0],
                }
            })
            .collect();

        let tri_buf = self.create_host_buf(
            bytemuck::cast_slice(&tris),
            MemoryLocation::CpuToGpu,
            "slice-tris",
        )?;
        let z_buf = self.create_host_buf(
            bytemuck::cast_slice(z_planes),
            MemoryLocation::CpuToGpu,
            "slice-z",
        )?;

        // Initial segment budget estimate; automatically re-dispatches with exact count if exceeded.
        let mut cap = (mesh.faces.len().saturating_mul(6)).clamp(16_384, 8_000_000) as u32;
        let out_segs: Vec<GpuSeg> = loop {
            let counter_buf = self.create_host_buf(
                bytemuck::bytes_of(&0u32),
                MemoryLocation::GpuToCpu,
                "slice-counter",
            )?;
            let seg_bytes = (cap as usize) * size_of::<GpuSeg>();
            let seg_buf = self.create_empty_host_buf(
                seg_bytes as vk::DeviceSize,
                MemoryLocation::GpuToCpu,
                "slice-segs",
            )?;

            let push = SlicePush {
                tris_bda: tri_buf.bda,
                z_bda: z_buf.bda,
                segs_bda: seg_buf.bda,
                counter_bda: counter_buf.bda,
                tri_count: tris.len() as u32,
                layer_count: z_planes.len() as u32,
                max_segs: cap,
                _pad: 0,
            };

            self.dispatch_compute(
                self.slice_layout,
                self.slice_pipeline,
                bytemuck::bytes_of(&push),
                (tris.len() as u32).div_ceil(64),
            )?;

            let count_bytes = counter_buf
                .alloc
                .as_ref()
                .and_then(|a| a.mapped_slice())
                .context("map counter buffer")?;
            let actual = u32::from_le_bytes([
                count_bytes[0],
                count_bytes[1],
                count_bytes[2],
                count_bytes[3],
            ]);

            if actual <= cap {
                let raw = seg_buf
                    .alloc
                    .as_ref()
                    .and_then(|a| a.mapped_slice())
                    .context("map segs buffer")?;
                let byte_len = (actual as usize) * size_of::<GpuSeg>();
                let segs: Vec<GpuSeg> = bytemuck::cast_slice(&raw[..byte_len]).to_vec();
                counter_buf.destroy(&self.device, &mut self.allocator);
                seg_buf.destroy(&self.device, &mut self.allocator);
                break segs;
            }

            counter_buf.destroy(&self.device, &mut self.allocator);
            seg_buf.destroy(&self.device, &mut self.allocator);
            cap = actual.saturating_add(1024);
        };

        tri_buf.destroy(&self.device, &mut self.allocator);
        z_buf.destroy(&self.device, &mut self.allocator);

        for s in out_segs {
            if let Some(slot) = layers.get_mut(s.layer_idx as usize) {
                slot.push((Vec2::new(s.ax, s.ay), Vec2::new(s.bx, s.by)));
            }
        }
        Ok(layers)
    }

    /// Evaluate exact 2D signed distance (negative = inside, positive = outside) for a batch of
    /// 2D query points against a `PolySet` on the GPU.
    pub fn eval_sdf(&mut self, queries: &[Vec2], polys: &PolySet) -> Result<Vec<f32>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let mut edges = Vec::new();
        for poly in polys {
            push_ring_edges(&poly.outer, &mut edges);
            for h in &poly.holes {
                push_ring_edges(h, &mut edges);
            }
        }
        if edges.is_empty() {
            return Ok(vec![1e6; queries.len()]);
        }

        let q_raw: Vec<[f32; 2]> = queries.iter().map(|p| [p.x, p.y]).collect();
        let q_buf = self.create_host_buf(
            bytemuck::cast_slice(&q_raw),
            MemoryLocation::CpuToGpu,
            "sdf-queries",
        )?;
        let e_buf = self.create_host_buf(
            bytemuck::cast_slice(&edges),
            MemoryLocation::CpuToGpu,
            "sdf-edges",
        )?;
        let out_buf = self.create_empty_host_buf(
            (queries.len() * size_of::<f32>()) as vk::DeviceSize,
            MemoryLocation::GpuToCpu,
            "sdf-out",
        )?;

        let push = SdfPush {
            queries_bda: q_buf.bda,
            edges_bda: e_buf.bda,
            out_bda: out_buf.bda,
            query_count: queries.len() as u32,
            edge_count: edges.len() as u32,
        };
        self.dispatch_compute(
            self.sdf_layout,
            self.sdf_pipeline,
            bytemuck::bytes_of(&push),
            (queries.len() as u32).div_ceil(64),
        )?;

        let raw = out_buf
            .alloc
            .as_ref()
            .and_then(|a| a.mapped_slice())
            .context("map sdf output")?;
        let out: Vec<f32> = bytemuck::cast_slice(&raw[..queries.len() * 4]).to_vec();

        q_buf.destroy(&self.device, &mut self.allocator);
        e_buf.destroy(&self.device, &mut self.allocator);
        out_buf.destroy(&self.device, &mut self.allocator);
        Ok(out)
    }

    fn dispatch_compute(
        &self,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        push_bytes: &[u8],
        groups_x: u32,
    ) -> Result<()> {
        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            self.device.cmd_dispatch(cmd, groups_x.max(1), 1, 1);

            let mem_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&mem_barrier),
            );
            self.device.end_command_buffer(cmd)?;

            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&ci)];
            self.device
                .queue_submit2(self.queue, &submit, vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
        }
        Ok(())
    }

    fn create_host_buf(
        &mut self,
        data: &[u8],
        location: MemoryLocation,
        name: &str,
    ) -> Result<GpuBuf> {
        let mut buf =
            self.create_empty_host_buf(data.len().max(16) as vk::DeviceSize, location, name)?;
        if let Some(alloc) = buf.alloc.as_mut()
            && let Some(slice) = alloc.mapped_slice_mut()
        {
            slice[..data.len()].copy_from_slice(data);
        }
        Ok(buf)
    }

    fn create_empty_host_buf(
        &mut self,
        size: vk::DeviceSize,
        location: MemoryLocation,
        name: &str,
    ) -> Result<GpuBuf> {
        let raw = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size.max(16)).usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ),
                None,
            )?
        };
        let reqs = unsafe { self.device.get_buffer_memory_requirements(raw) };
        let alloc = self.allocator.allocate(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        unsafe {
            self.device
                .bind_buffer_memory(raw, alloc.memory(), alloc.offset())?;
        }
        let bda = unsafe {
            self.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw))
        };
        Ok(GpuBuf {
            raw,
            bda,
            alloc: Some(alloc),
        })
    }
}

impl Drop for GpuSlicer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.slice_pipeline, None);
            self.device.destroy_pipeline_layout(self.slice_layout, None);
            self.device.destroy_pipeline(self.sdf_pipeline, None);
            self.device.destroy_pipeline_layout(self.sdf_layout, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    spv_bytes: &[u8],
    push_size: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    assert!(spv_bytes.len().is_multiple_of(4));
    let words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
    };
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size)];
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges),
            None,
        )?
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    let pipeline =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| e)?[0];
    unsafe { device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}

fn push_ring_edges(ring: &[geom::Pt], out: &mut Vec<GpuEdge>) {
    let n = ring.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        let a = ring[i].to_vec2();
        let b = ring[(i + 1) % n].to_vec2();
        out.push(GpuEdge {
            ax: a.x,
            ay: a.y,
            bx: b.x,
            by: b.y,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use geom::{MeshFormat, Poly, Pt, Vec3, chain_segments, polyset_area_mm2};

    fn cube(scale: f32) -> Mesh {
        let p = |x: f32, y: f32, z: f32| Vec3::new(x * scale, y * scale, z * scale);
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
        Mesh::from_triangles(&tris, MeshFormat::BinaryStl, None, 0).unwrap()
    }

    #[test]
    fn vulkan_compute_slices_mesh_and_evaluates_sdf_matching_cpu() {
        let mut gpu = GpuSlicer::new().expect("headless Vulkan compute GPU");
        let mesh = cube(20.0);
        let zs: Vec<f32> = (0..100).map(|i| 0.1 + i as f32 * 0.2).collect();

        let gpu_segs = gpu.slice_mesh(&mesh, &zs).unwrap();
        let cpu_segs = mesh.slice_z_cpu(&zs);
        assert_eq!(gpu_segs.len(), cpu_segs.len());
        for (li, (gs, cs)) in gpu_segs.iter().zip(cpu_segs.iter()).enumerate() {
            let gp = chain_segments(gs, 0.01);
            let cp = chain_segments(cs, 0.01);
            assert!(
                (polyset_area_mm2(&gp) - polyset_area_mm2(&cp)).abs() < 0.1,
                "layer {li} gpu vs cpu mismatch"
            );
            assert!((polyset_area_mm2(&gp) - 400.0).abs() < 0.5);
        }

        let sq: PolySet = vec![Poly {
            outer: vec![
                Pt::from_mm(0.0, 0.0),
                Pt::from_mm(10.0, 0.0),
                Pt::from_mm(10.0, 10.0),
                Pt::from_mm(0.0, 10.0),
            ],
            holes: Vec::new(),
        }];
        let sdf = gpu
            .eval_sdf(&[Vec2::new(5.0, 5.0), Vec2::new(12.0, 5.0)], &sq)
            .unwrap();
        assert!((sdf[0] - (-5.0)).abs() < 0.05, "inside sdf={}", sdf[0]);
        assert!((sdf[1] - 2.0).abs() < 0.05, "outside sdf={}", sdf[1]);
    }
}
