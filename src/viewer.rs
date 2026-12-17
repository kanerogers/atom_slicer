use std::f32::consts::{FRAC_PI_2, PI};
use std::ffi::CString;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use glam::{Mat4, Vec3 as GVec3, Vec4};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use meshopt::VertexDataAdapter;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use winit::window::{Window, WindowId};

use crate::gcode::{FeatureKind, Toolpath};
use crate::geom::{Bounds, P1S_BUILD_VOLUME, Vec3};
use crate::preview::{PreviewContent, PreviewFile};
use crate::stl::Mesh;
use crate::theme::{ATOM_GLYPH, format_count};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

const FRAMES_IN_FLIGHT: usize = 2;
const MESHLET_MAX_VERTS: usize = 64;
const MESHLET_MAX_TRIS: usize = 124;
const CAPSULE_CLUSTER_SIZE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ViewPreset {
    Iso,
    Top,
    Front,
    Right,
}

impl ViewPreset {
    pub fn angles(self) -> (f32, f32) {
        match self {
            Self::Iso => (0.62, 0.46),
            Self::Top => (0.0, FRAC_PI_2 - 0.002),
            Self::Front => (0.0, 0.0),
            Self::Right => (FRAC_PI_2, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MeshShade {
    Studio,
    Overhang,
    Elevation,
    Meshlets,
    Wireframe,
}

impl MeshShade {
    fn next(self) -> Self {
        match self {
            Self::Studio => Self::Overhang,
            Self::Overhang => Self::Elevation,
            Self::Elevation => Self::Meshlets,
            Self::Meshlets => Self::Wireframe,
            Self::Wireframe => Self::Studio,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Studio => "Studio PBR",
            Self::Overhang => "Overhang",
            Self::Elevation => "Elevation",
            Self::Meshlets => "Meshlets",
            Self::Wireframe => "Wireframe",
        }
    }

    fn shader_id(self) -> u32 {
        match self {
            Self::Studio => 0,
            Self::Overhang => 1,
            Self::Elevation => 2,
            Self::Meshlets => 3,
            Self::Wireframe => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolpathColor {
    Feature,
    Height,
    Speed,
}

impl ToolpathColor {
    fn next(self) -> Self {
        match self {
            Self::Feature => Self::Height,
            Self::Height => Self::Speed,
            Self::Speed => Self::Feature,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Feature => "Feature",
            Self::Height => "Height",
            Self::Speed => "Speed",
        }
    }

    fn shader_id(self) -> u32 {
        match self {
            Self::Feature => 0,
            Self::Height => 1,
            Self::Speed => 2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    target: GVec3,
    distance: f32,
    goal_yaw: f32,
    goal_pitch: f32,
    goal_target: GVec3,
    goal_distance: f32,
}

impl OrbitCamera {
    fn frame_bounds(bounds: Bounds, preset: ViewPreset) -> Self {
        let (yaw, pitch) = preset.angles();
        let c = bounds.center();
        let target = GVec3::new(c.x, c.y, c.z);
        let radius = bounds.radius().max(12.0);
        let fov = 38.0_f32.to_radians();
        let distance = (radius / (fov * 0.5).sin()) * 1.18;
        Self {
            yaw,
            pitch,
            target,
            distance: distance.max(18.0),
            goal_yaw: yaw,
            goal_pitch: pitch,
            goal_target: target,
            goal_distance: distance.max(18.0),
        }
    }

    fn set_preset(&mut self, preset: ViewPreset) {
        let (yaw, pitch) = preset.angles();
        let delta = (yaw - self.yaw + PI).rem_euclid(2.0 * PI) - PI;
        self.goal_yaw = self.yaw + delta;
        self.goal_pitch = pitch;
    }

    fn orbit_immediate(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-FRAC_PI_2 + 0.002, FRAC_PI_2 - 0.002);
        self.goal_yaw = self.yaw;
        self.goal_pitch = self.pitch;
    }

    fn pan_immediate(&mut self, dx_pixels: f32, dy_pixels: f32, viewport_h: f32) {
        let (_, right, up) = self.basis();
        let world_per_px =
            (2.0 * self.distance * (19.0_f32.to_radians()).tan()) / viewport_h.max(1.0);
        let shift = right * (-dx_pixels * world_per_px) + up * (dy_pixels * world_per_px);
        self.target += shift;
        self.goal_target = self.target;
    }

    fn zoom_immediate(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(3.0, 5000.0);
        self.goal_distance = self.distance;
    }

    fn step(&mut self, dt: f32) -> bool {
        let alpha = 1.0 - (-dt * 14.0).exp();
        let mut moving = false;
        if (self.goal_yaw - self.yaw).abs() > 1e-4 {
            self.yaw += (self.goal_yaw - self.yaw) * alpha;
            moving = true;
        } else {
            self.yaw = self.goal_yaw;
        }
        if (self.goal_pitch - self.pitch).abs() > 1e-4 {
            self.pitch += (self.goal_pitch - self.pitch) * alpha;
            moving = true;
        } else {
            self.pitch = self.goal_pitch;
        }
        if (self.goal_target - self.target).length_squared() > 1e-4 {
            self.target = self.target.lerp(self.goal_target, alpha);
            moving = true;
        } else {
            self.target = self.goal_target;
        }
        if (self.goal_distance - self.distance).abs() > 1e-2 {
            self.distance += (self.goal_distance - self.distance) * alpha;
            moving = true;
        } else {
            self.distance = self.goal_distance;
        }
        moving
    }

    fn basis(&self) -> (GVec3, GVec3, GVec3) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let eye_dir = GVec3::new(cp * sy, -cp * cy, sp);
        let forward = -eye_dir;
        let right = GVec3::new(cy, sy, 0.0);
        let up = right.cross(forward);
        (eye_dir, right, up)
    }

    fn eye(&self) -> GVec3 {
        let (eye_dir, _, _) = self.basis();
        self.target + eye_dir * self.distance
    }

    fn view_proj(&self, aspect: f32) -> Mat4 {
        let (eye_dir, _, up) = self.basis();
        let eye = self.target + eye_dir * self.distance;
        let view = Mat4::look_at_rh(eye, self.target, up);
        let near = (self.distance * 0.003).clamp(0.05, 20.0);
        let far = (self.distance * 25.0).max(2500.0);
        let mut proj = Mat4::perspective_rh(38.0_f32.to_radians(), aspect.max(0.01), near, far);
        proj.y_axis.y *= -1.0;
        proj * view
    }

    fn gizmo_view_proj(&self) -> Mat4 {
        let (eye_dir, _, up) = self.basis();
        let view = Mat4::look_at_rh(eye_dir * 3.2, GVec3::ZERO, up);
        let mut proj = Mat4::perspective_rh(36.0_f32.to_radians(), 1.0, 0.1, 20.0);
        proj.y_axis.y *= -1.0;
        proj * view
    }
}

/// Extracts normalized Gribb-Hartmann frustum planes for Vulkan `[0, 1]` clip depth.
fn extract_frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let raw = [
        r3 + r0, // Left:   x + w >= 0
        r3 - r0, // Right:  w - x >= 0
        r3 + r1, // Bottom: y + w >= 0
        r3 - r1, // Top:    w - y >= 0
        r2,      // Near:   z >= 0 (Vulkan [0, 1] depth)
        r3 - r2, // Far:    w - z >= 0
    ];
    raw.map(|p: Vec4| {
        let n = GVec3::new(p.x, p.y, p.z).length().max(1e-6);
        [p.x / n, p.y / n, p.z / n, p.w / n]
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSceneUniform {
    view_proj: [f32; 16],
    frustum: [[f32; 4]; 6],
    eye: [f32; 4],
    offset_cut: [f32; 4],
    bounds_z: [f32; 4],
    footprint_xy: [f32; 4],
    mode_flags: [u32; 4],
    toolpath_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMeshlet {
    vertex_offset: u32,
    triangle_offset: u32,
    vertex_count: u32,
    triangle_count: u32,
    center: [f32; 3],
    radius: f32,
    cone_axis: [f32; 3],
    cone_cutoff: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSegment {
    a: [f32; 3],
    b: [f32; 3],
    layer: u32,
    packed_feat_width: u32,
    feedrate: f32,
    height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSegCluster {
    seg_offset: u32,
    seg_count: u32,
    min_layer: u32,
    max_layer: u32,
    center: [f32; 3],
    radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlatePush {
    scene_bda: u64,
    plate_size: f32,
    z_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshletPush {
    scene_bda: u64,
    meshlets_bda: u64,
    vertices_bda: u64,
    meshlet_verts_bda: u64,
    meshlet_tris_bda: u64,
    meshlet_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CapsulePush {
    scene_bda: u64,
    clusters_bda: u64,
    segments_bda: u64,
    cluster_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinePush {
    view_proj: [f32; 16],
    offset_cut: [f32; 4],
}

const _: () = {
    assert!(size_of::<GpuSceneUniform>() == 256);
    assert!(size_of::<GpuVertex>() == 24);
    assert!(size_of::<GpuMeshlet>() == 48);
    assert!(size_of::<GpuSegment>() == 40);
    assert!(size_of::<GpuSegCluster>() == 32);
    assert!(size_of::<PlatePush>() == 16);
    assert!(size_of::<MeshletPush>() == 48);
    assert!(size_of::<CapsulePush>() == 32);
    assert!(size_of::<LinePush>() == 80);
};

struct GpuBuffer {
    raw: vk::Buffer,
    bda: u64,
    allocation: Option<Allocation>,
}

impl GpuBuffer {
    fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe { device.destroy_buffer(self.raw, None) };
        if let Some(alloc) = self.allocation.take() {
            let _ = allocator.free(alloc);
        }
    }
}

struct GpuImage {
    raw: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
}

impl GpuImage {
    fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.raw, None);
        }
        if let Some(alloc) = self.allocation.take() {
            let _ = allocator.free(alloc);
        }
    }
}

struct FrameSync {
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    image_available: vk::Semaphore,
    scene_ubo: GpuBuffer,
}

enum GpuScene {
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

struct SceneState {
    center_on_plate: bool,
    show_plate: bool,
    mesh_shade: MeshShade,
    cut_fraction: Option<f32>,
    toolpath_color: ToolpathColor,
    show_travels: bool,
    active_layer: u32,
    solo_layer: bool,
    auto_spin: bool,
    animating: bool,
}

struct SwapchainResources {
    raw: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    render_finished: Vec<vk::Semaphore>,
    msaa_color: Option<GpuImage>,
    depth: GpuImage,
}

struct VulkanRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    mesh_shader: ash::ext::mesh_shader::Device,
    msaa_samples: vk::SampleCountFlags,

    allocator: ManuallyDrop<Allocator>,
    swapchain: Option<SwapchainResources>,
    frames: Vec<FrameSync>,
    frame_index: usize,

    backdrop_layout: vk::PipelineLayout,
    backdrop_pipeline: vk::Pipeline,
    plate_layout: vk::PipelineLayout,
    plate_pipeline: vk::Pipeline,
    meshlet_layout: vk::PipelineLayout,
    meshlet_pipeline: vk::Pipeline,
    capsule_layout: vk::PipelineLayout,
    capsule_pipeline: vk::Pipeline,
    line_layout: vk::PipelineLayout,
    line_pipeline: vk::Pipeline,
    gizmo_pipeline: vk::Pipeline,

    cage_buf: GpuBuffer,
    cage_count: u32,
    gizmo_buf: GpuBuffer,
    gizmo_count: u32,
    scene: Option<GpuScene>,
    stale: bool,
}

impl VulkanRenderer {
    fn new(window: &Window, file: &PreviewFile) -> Result<Self> {
        let entry = ash::Entry::linked();
        let instance_exts = required_instance_extensions(window)?;
        let ext_ptrs: Vec<_> = instance_exts.iter().map(|s| s.as_ptr()).collect();

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"atom_slicer")
            .engine_name(c"atom_slicer")
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .context("create Vulkan 1.3 instance")?;

        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = create_surface(&entry, &instance, window)?;

        let (physical, queue_family, msaa_samples) =
            pick_physical_device(&instance, &surface_loader, surface)?;

        let device = create_logical_device(&instance, physical, queue_family, true)?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let mesh_shader = ash::ext::mesh_shader::Device::new(&instance, &device);

        let mut allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: physical,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .context("initialize Vulkan GPU allocator")?;

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for i in 0..FRAMES_IN_FLIGHT {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = unsafe { device.create_command_pool(&pool_info, None)? };
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { device.allocate_command_buffers(&alloc_info)? }[0];
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let fence = unsafe { device.create_fence(&fence_info, None)? };
            let image_available =
                unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };
            let scene_ubo = create_host_bda_buffer(
                &device,
                &mut allocator,
                size_of::<GpuSceneUniform>() as vk::DeviceSize,
                &format!("scene-ubo-{i}"),
            )?;
            frames.push(FrameSync {
                cmd_pool,
                cmd,
                fence,
                image_available,
                scene_ubo,
            });
        }

        let swapchain = build_swapchain(
            &surface_loader,
            &swapchain_loader,
            &device,
            physical,
            surface,
            &mut allocator,
            window.inner_size(),
            msaa_samples,
            vk::SwapchainKHR::null(),
        )?;

        let color_format = swapchain.format;
        let depth_format = vk::Format::D32_SFLOAT;

        let (backdrop_layout, backdrop_pipeline) =
            create_backdrop_pipeline(&device, color_format, depth_format, msaa_samples)?;
        let (plate_layout, plate_pipeline) =
            create_plate_pipeline(&device, color_format, depth_format, msaa_samples)?;
        let (meshlet_layout, meshlet_pipeline) =
            create_meshlet_pipeline(&device, color_format, depth_format, msaa_samples)?;
        let (capsule_layout, capsule_pipeline) =
            create_capsule_pipeline(&device, color_format, depth_format, msaa_samples)?;
        let (line_layout, line_pipeline, gizmo_pipeline) =
            create_line_pipelines(&device, color_format, depth_format, msaa_samples)?;

        let upload_pool = frames[0].cmd_pool;
        let cage_verts = build_p1s_cage_vertices();
        let cage_count = cage_verts.len() as u32;
        let cage_buf = upload_device_buffer(
            &device,
            queue,
            upload_pool,
            &mut allocator,
            bytemuck::cast_slice(&cage_verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "p1s-cage",
        )?;

        let gizmo_verts = build_axis_gizmo_vertices();
        let gizmo_count = gizmo_verts.len() as u32;
        let gizmo_buf = upload_device_buffer(
            &device,
            queue,
            upload_pool,
            &mut allocator,
            bytemuck::cast_slice(&gizmo_verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "axis-gizmo",
        )?;

        let scene = upload_scene(&device, queue, upload_pool, &mut allocator, &file.content)?;

        Ok(Self {
            _entry: entry,
            instance,
            surface_loader,
            surface,
            physical,
            device,
            queue,
            swapchain_loader,
            mesh_shader,
            msaa_samples,
            allocator: ManuallyDrop::new(allocator),
            swapchain: Some(swapchain),
            frames,
            frame_index: 0,
            backdrop_layout,
            backdrop_pipeline,
            plate_layout,
            plate_pipeline,
            meshlet_layout,
            meshlet_pipeline,
            capsule_layout,
            capsule_pipeline,
            line_layout,
            line_pipeline,
            gizmo_pipeline,
            cage_buf,
            cage_count,
            gizmo_buf,
            gizmo_count,
            scene: Some(scene),
            stale: false,
        })
    }

    fn meshlet_count(&self) -> Option<u32> {
        match self.scene.as_ref()? {
            GpuScene::Mesh { meshlet_count, .. } => Some(*meshlet_count),
            GpuScene::Toolpath { cluster_count, .. } => Some(*cluster_count),
        }
    }

    fn mark_resized(&mut self) {
        self.stale = true;
    }

    fn rebuild_swapchain(&mut self, size: PhysicalSize<u32>) -> Result<bool> {
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        unsafe { self.device.device_wait_idle()? };
        let old_raw = if let Some(old) = self.swapchain.take() {
            let raw = old.raw;
            destroy_swapchain_attachments(&self.device, &mut self.allocator, old);
            raw
        } else {
            vk::SwapchainKHR::null()
        };
        let fresh = build_swapchain(
            &self.surface_loader,
            &self.swapchain_loader,
            &self.device,
            self.physical,
            self.surface,
            &mut self.allocator,
            size,
            self.msaa_samples,
            old_raw,
        )?;
        if old_raw != vk::SwapchainKHR::null() {
            unsafe { self.swapchain_loader.destroy_swapchain(old_raw, None) };
        }
        self.swapchain = Some(fresh);
        self.stale = false;
        Ok(true)
    }

    fn draw(&mut self, window: &Window, camera: &OrbitCamera, state: &SceneState) -> Result<()> {
        if self.stale && !self.rebuild_swapchain(window.inner_size())? {
            return Ok(());
        }
        let Some(sc) = self.swapchain.as_ref() else {
            return Ok(());
        };
        if sc.extent.width == 0 || sc.extent.height == 0 {
            return Ok(());
        }

        let frame_idx = self.frame_index;
        let fence = self.frames[frame_idx].fence;
        let image_available = self.frames[frame_idx].image_available;
        let cmd = self.frames[frame_idx].cmd;

        unsafe {
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                sc.raw,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let (image_index, suboptimal) = match acquire {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                return Ok(());
            }
            Err(err) => return Err(err).context("acquire swapchain image"),
        };
        if suboptimal {
            self.stale = true;
        }

        let extent = sc.extent;
        let uniform = build_scene_uniform(self.scene.as_ref(), camera, state, extent);
        if let Some(alloc) = self.frames[frame_idx].scene_ubo.allocation.as_mut()
            && let Some(slice) = alloc.mapped_slice_mut()
        {
            slice[..size_of::<GpuSceneUniform>()].copy_from_slice(bytemuck::bytes_of(&uniform));
        }
        let scene_bda = self.frames[frame_idx].scene_ubo.bda;

        unsafe {
            self.device.reset_fences(&[fence])?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        }

        self.record_frame(
            cmd,
            image_index as usize,
            scene_bda,
            &uniform,
            camera,
            state,
        )?;

        let sc = self.swapchain.as_ref().expect("swapchain");
        let wait_sem = [vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_sem = [vk::SemaphoreSubmitInfo::default()
            .semaphore(sc.render_finished[image_index as usize])
            .stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)];
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_sem)
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&signal_sem)];
        unsafe {
            self.device.queue_submit2(self.queue, &submit, fence)?;
        }

        let wait_present = [sc.render_finished[image_index as usize]];
        let swapchains = [sc.raw];
        let indices = [image_index];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_present)
            .swapchains(&swapchains)
            .image_indices(&indices);
        match unsafe { self.swapchain_loader.queue_present(self.queue, &present) } {
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
            Ok(false) => (),
            Err(err) => return Err(err).context("present swapchain image"),
        }

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        Ok(())
    }

    fn record_frame(
        &self,
        cmd: vk::CommandBuffer,
        image_index: usize,
        scene_bda: u64,
        uniform: &GpuSceneUniform,
        camera: &OrbitCamera,
        state: &SceneState,
    ) -> Result<()> {
        let sc = self.swapchain.as_ref().expect("swapchain");
        let extent = sc.extent;
        let dev = &self.device;

        unsafe {
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            let mut barriers = Vec::with_capacity(3);
            barriers.push(image_barrier(
                sc.images[image_index],
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ));
            if let Some(msaa) = &sc.msaa_color {
                barriers.push(image_barrier(
                    msaa.raw,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ));
            }
            barriers.push(image_barrier(
                sc.depth.raw,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ));
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );

            let color_attachment = if let Some(msaa) = &sc.msaa_color {
                vk::RenderingAttachmentInfo::default()
                    .image_view(msaa.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(sc.views[image_index])
                    .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.010, 0.015, 0.023, 1.0],
                        },
                    })
            } else {
                vk::RenderingAttachmentInfo::default()
                    .image_view(sc.views[image_index])
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.010, 0.015, 0.023, 1.0],
                        },
                    })
            };
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(sc.depth.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let color_attachments = [color_attachment];
            let render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                })
                .layer_count(1)
                .color_attachments(&color_attachments)
                .depth_attachment(&depth_attachment);

            dev.cmd_begin_rendering(cmd, &render_info);

            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent,
            };
            dev.cmd_set_viewport(cmd, 0, &[viewport]);
            dev.cmd_set_scissor(cmd, 0, &[scissor]);

            // 1. Studio backdrop gradient.
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.backdrop_pipeline);
            dev.cmd_draw(cmd, 3, 1, 0, 0);

            // 2. Bambu Lab P1S 256×256 PEI build plate + subtle 256³ build-volume cage.
            if state.show_plate {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.plate_pipeline);
                let push = PlatePush {
                    scene_bda,
                    plate_size: P1S_BUILD_VOLUME.x,
                    z_offset: -0.06,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.plate_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                dev.cmd_draw(cmd, 6, 1, 0, 0);

                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.line_pipeline);
                let line_push = LinePush {
                    view_proj: uniform.view_proj,
                    offset_cut: [0.0, 0.0, 0.0, 1e9],
                };
                dev.cmd_push_constants(
                    cmd,
                    self.line_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&line_push),
                );
                dev.cmd_bind_vertex_buffers(cmd, 0, &[self.cage_buf.raw], &[0]);
                dev.cmd_draw(cmd, self.cage_count, 1, 0, 0);
            }

            // 3. GPU-driven meshlet STL OR GPU-driven ray-casted flattened capsule G-code.
            match self.scene.as_ref() {
                Some(GpuScene::Mesh {
                    meshlets,
                    vertices,
                    meshlet_verts,
                    meshlet_tris,
                    meshlet_count,
                    wireframe,
                    ..
                }) => {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.meshlet_pipeline,
                    );
                    let push = MeshletPush {
                        scene_bda,
                        meshlets_bda: meshlets.bda,
                        vertices_bda: vertices.bda,
                        meshlet_verts_bda: meshlet_verts.bda,
                        meshlet_tris_bda: meshlet_tris.bda,
                        meshlet_count: *meshlet_count,
                        _pad: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.meshlet_layout,
                        vk::ShaderStageFlags::TASK_EXT
                            | vk::ShaderStageFlags::MESH_EXT
                            | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    self.mesh_shader
                        .cmd_draw_mesh_tasks(cmd, meshlet_count.div_ceil(32), 1, 1);

                    // In Wireframe mode, overlay crisp crease/feature edges over the occluded shell.
                    if state.mesh_shade == MeshShade::Wireframe
                        && let Some((wire_buf, wire_count)) = wireframe
                    {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.line_pipeline,
                        );
                        let line_push = LinePush {
                            view_proj: uniform.view_proj,
                            offset_cut: uniform.offset_cut,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.line_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&line_push),
                        );
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[wire_buf.raw], &[0]);
                        dev.cmd_draw(cmd, *wire_count, 1, 0, 0);
                    }
                }
                Some(GpuScene::Toolpath {
                    clusters,
                    segments,
                    cluster_count,
                    travels,
                    travel_layers,
                    total_layers,
                    ..
                }) => {
                    if let (Some(c_buf), Some(s_buf)) = (clusters, segments)
                        && *cluster_count > 0
                    {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.capsule_pipeline,
                        );
                        let push = CapsulePush {
                            scene_bda,
                            clusters_bda: c_buf.bda,
                            segments_bda: s_buf.bda,
                            cluster_count: *cluster_count,
                            _pad: 0,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.capsule_layout,
                            vk::ShaderStageFlags::TASK_EXT
                                | vk::ShaderStageFlags::MESH_EXT
                                | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        self.mesh_shader
                            .cmd_draw_mesh_tasks(cmd, cluster_count.div_ceil(32), 1, 1);
                    }

                    let max_layer = (state.active_layer as usize)
                        .min((*total_layers as usize).saturating_sub(1));
                    if state.show_travels
                        && let Some(travel_buf) = travels
                        && let Some((first, count)) =
                            layer_draw_range(travel_layers, max_layer, state.solo_layer)
                        && count > 0
                    {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.line_pipeline,
                        );
                        let push = LinePush {
                            view_proj: uniform.view_proj,
                            offset_cut: [0.0, 0.0, 0.0, 1e9],
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.line_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[travel_buf.raw], &[0]);
                        dev.cmd_draw(cmd, count, 1, first, 0);
                    }
                }
                None => (),
            }

            // 4. Corner XYZ orientation gizmo (bottom-left inset).
            let gizmo_px = (extent.width.min(extent.height) as f32 * 0.13).clamp(56.0, 110.0);
            if extent.width as f32 > gizmo_px * 2.0 && extent.height as f32 > gizmo_px * 2.0 {
                let gizmo_vp = vk::Viewport {
                    x: 16.0,
                    y: extent.height as f32 - gizmo_px - 16.0,
                    width: gizmo_px,
                    height: gizmo_px,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                dev.cmd_set_viewport(cmd, 0, &[gizmo_vp]);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.gizmo_pipeline);
                let push = LinePush {
                    view_proj: camera.gizmo_view_proj().to_cols_array(),
                    offset_cut: [0.0, 0.0, 0.0, 1e9],
                };
                dev.cmd_push_constants(
                    cmd,
                    self.line_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                dev.cmd_bind_vertex_buffers(cmd, 0, &[self.gizmo_buf.raw], &[0]);
                dev.cmd_draw(cmd, self.gizmo_count, 1, 0, 0);
            }

            dev.cmd_end_rendering(cmd);

            let to_present = [image_barrier(
                sc.images[image_index],
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            )];
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );

            dev.end_command_buffer(cmd)?;
        }
        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();

            if let Some(scene) = self.scene.take() {
                match scene {
                    GpuScene::Mesh {
                        meshlets,
                        vertices,
                        meshlet_verts,
                        meshlet_tris,
                        wireframe,
                        ..
                    } => {
                        meshlets.destroy(&self.device, &mut self.allocator);
                        vertices.destroy(&self.device, &mut self.allocator);
                        meshlet_verts.destroy(&self.device, &mut self.allocator);
                        meshlet_tris.destroy(&self.device, &mut self.allocator);
                        if let Some((buf, _)) = wireframe {
                            buf.destroy(&self.device, &mut self.allocator);
                        }
                    }
                    GpuScene::Toolpath {
                        clusters,
                        segments,
                        travels,
                        ..
                    } => {
                        if let Some(buf) = clusters {
                            buf.destroy(&self.device, &mut self.allocator);
                        }
                        if let Some(buf) = segments {
                            buf.destroy(&self.device, &mut self.allocator);
                        }
                        if let Some(buf) = travels {
                            buf.destroy(&self.device, &mut self.allocator);
                        }
                    }
                }
            }

            let cage = std::mem::replace(
                &mut self.cage_buf,
                GpuBuffer {
                    raw: vk::Buffer::null(),
                    bda: 0,
                    allocation: None,
                },
            );
            cage.destroy(&self.device, &mut self.allocator);

            let gizmo = std::mem::replace(
                &mut self.gizmo_buf,
                GpuBuffer {
                    raw: vk::Buffer::null(),
                    bda: 0,
                    allocation: None,
                },
            );
            gizmo.destroy(&self.device, &mut self.allocator);

            for pipe in [
                self.backdrop_pipeline,
                self.plate_pipeline,
                self.meshlet_pipeline,
                self.capsule_pipeline,
                self.line_pipeline,
                self.gizmo_pipeline,
            ] {
                self.device.destroy_pipeline(pipe, None);
            }
            for layout in [
                self.backdrop_layout,
                self.plate_layout,
                self.meshlet_layout,
                self.capsule_layout,
                self.line_layout,
            ] {
                self.device.destroy_pipeline_layout(layout, None);
            }

            if let Some(sc) = self.swapchain.take() {
                let raw = sc.raw;
                destroy_swapchain_attachments(&self.device, &mut self.allocator, sc);
                self.swapchain_loader.destroy_swapchain(raw, None);
            }

            for frame in self.frames.drain(..) {
                frame.scene_ubo.destroy(&self.device, &mut self.allocator);
                self.device.destroy_semaphore(frame.image_available, None);
                self.device.destroy_fence(frame.fence, None);
                self.device.destroy_command_pool(frame.cmd_pool, None);
            }

            ManuallyDrop::drop(&mut self.allocator);
            self.surface_loader.destroy_surface(self.surface, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn build_scene_uniform(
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

fn layer_draw_range(layers: &[(u32, u32)], max_layer: usize, solo: bool) -> Option<(u32, u32)> {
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

fn destroy_swapchain_attachments(
    device: &ash::Device,
    allocator: &mut Allocator,
    sc: SwapchainResources,
) {
    if let Some(msaa) = sc.msaa_color {
        msaa.destroy(device, allocator);
    }
    sc.depth.destroy(device, allocator);
    unsafe {
        for view in sc.views {
            device.destroy_image_view(view, None);
        }
        for sem in sc.render_finished {
            device.destroy_semaphore(sem, None);
        }
    }
}

fn required_instance_extensions(window: &Window) -> Result<Vec<CString>> {
    let mut exts = vec![ash::khr::surface::NAME.to_owned()];
    match window.display_handle()?.as_raw() {
        RawDisplayHandle::Wayland(_) => exts.push(ash::khr::wayland_surface::NAME.to_owned()),
        RawDisplayHandle::Xlib(_) => exts.push(ash::khr::xlib_surface::NAME.to_owned()),
        RawDisplayHandle::Xcb(_) => exts.push(ash::khr::xcb_surface::NAME.to_owned()),
        other => bail!("unsupported windowing display handle: {other:?}"),
    }
    Ok(exts)
}

fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    window: &Window,
) -> Result<vk::SurfaceKHR> {
    let display = window.display_handle()?.as_raw();
    let handle = window.window_handle()?.as_raw();
    match (display, handle) {
        (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) => {
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(d.display.as_ptr())
                .surface(w.surface.as_ptr());
            let loader = ash::khr::wayland_surface::Instance::new(entry, instance);
            Ok(unsafe { loader.create_wayland_surface(&info, None)? })
        }
        (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) => {
            let dpy = d
                .display
                .ok_or_else(|| anyhow!("missing Xlib display pointer"))?;
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(dpy.as_ptr())
                .window(w.window);
            let loader = ash::khr::xlib_surface::Instance::new(entry, instance);
            Ok(unsafe { loader.create_xlib_surface(&info, None)? })
        }
        (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) => {
            let conn = d
                .connection
                .ok_or_else(|| anyhow!("missing XCB connection pointer"))?;
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(conn.as_ptr())
                .window(w.window.get());
            let loader = ash::khr::xcb_surface::Instance::new(entry, instance);
            Ok(unsafe { loader.create_xcb_surface(&info, None)? })
        }
        (d, w) => bail!("unsupported surface handle pair: {d:?} / {w:?}"),
    }
}

fn create_logical_device(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    queue_family: u32,
    with_swapchain: bool,
) -> Result<ash::Device> {
    let queue_priorities = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&queue_priorities)];

    let mut device_exts = vec![ash::ext::mesh_shader::NAME.as_ptr()];
    if with_swapchain {
        device_exts.push(ash::khr::swapchain::NAME.as_ptr());
    }

    let core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(true)
        .scalar_block_layout(true)
        .storage_buffer8_bit_access(true)
        .shader_int8(true);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true);
    let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(true)
        .mesh_shader(true);

    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_features(&core)
        .enabled_extension_names(&device_exts)
        .push_next(&mut f12)
        .push_next(&mut f13)
        .push_next(&mut mesh_feat);

    unsafe { instance.create_device(physical, &info, None) }
        .context("create Vulkan 1.3 mesh-shader logical device")
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32, vk::SampleCountFlags)> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    let mut best: Option<(u32, vk::PhysicalDevice, u32, vk::SampleCountFlags)> = None;

    for physical in devices {
        let props = unsafe { instance.get_physical_device_properties(physical) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let exts = unsafe { instance.enumerate_device_extension_properties(physical)? };
        let has_ext = |name| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
        if !has_ext(ash::khr::swapchain::NAME) || !has_ext(ash::ext::mesh_shader::NAME) {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let mut chosen_family = None;
        for (i, fam) in families.iter().enumerate() {
            if !fam.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                continue;
            }
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(physical, i as u32, surface)
                    .unwrap_or(false)
            };
            if present {
                chosen_family = Some(i as u32);
                break;
            }
        }
        let Some(family) = chosen_family else {
            continue;
        };

        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
            _ => 100,
        };
        let counts = props.limits.framebuffer_color_sample_counts
            & props.limits.framebuffer_depth_sample_counts;
        let msaa = if counts.contains(vk::SampleCountFlags::TYPE_4) {
            vk::SampleCountFlags::TYPE_4
        } else if counts.contains(vk::SampleCountFlags::TYPE_2) {
            vk::SampleCountFlags::TYPE_2
        } else {
            vk::SampleCountFlags::TYPE_1
        };

        if best.is_none_or(|(best_score, _, _, _)| score > best_score) {
            best = Some((score, physical, family, msaa));
        }
    }

    best.map(|(_, p, f, m)| (p, f, m))
        .context("no Vulkan 1.3 device with VK_EXT_mesh_shader and swapchain support found")
}

#[allow(clippy::too_many_arguments)]
fn build_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    device: &ash::Device,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    allocator: &mut Allocator,
    window_size: PhysicalSize<u32>,
    msaa_samples: vk::SampleCountFlags,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainResources> {
    let caps =
        unsafe { surface_loader.get_physical_device_surface_capabilities(physical, surface)? };
    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: window_size
                .width
                .max(1)
                .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: window_size
                .height
                .max(1)
                .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let formats = unsafe { surface_loader.get_physical_device_surface_formats(physical, surface)? };
    let surface_format = formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
            ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats.iter().copied().find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                )
            })
        })
        .or_else(|| formats.first().copied())
        .context("surface reported no supported image formats")?;

    let modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(physical, surface)? };
    let present_mode = if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    };

    let max_images = if caps.max_image_count == 0 {
        u32::MAX
    } else {
        caps.max_image_count
    };
    let image_count = (caps.min_image_count + 1).min(max_images);

    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);
    let raw = unsafe { swapchain_loader.create_swapchain(&info, None)? };
    let images = unsafe { swapchain_loader.get_swapchain_images(raw)? };

    let mut views = Vec::with_capacity(images.len());
    let mut render_finished = Vec::with_capacity(images.len());
    for &img in &images {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(surface_format.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        views.push(unsafe { device.create_image_view(&view_info, None)? });
        render_finished
            .push(unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? });
    }

    let msaa_color = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
        Some(create_gpu_image(
            device,
            allocator,
            extent,
            surface_format.format,
            msaa_samples,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
            "msaa-color",
        )?)
    } else {
        None
    };

    let depth = create_gpu_image(
        device,
        allocator,
        extent,
        vk::Format::D32_SFLOAT,
        msaa_samples,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageAspectFlags::DEPTH,
        "depth-buffer",
    )?;

    Ok(SwapchainResources {
        raw,
        format: surface_format.format,
        extent,
        images,
        views,
        render_finished,
        msaa_color,
        depth,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_gpu_image(
    device: &ash::Device,
    allocator: &mut Allocator,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    name: &str,
) -> Result<GpuImage> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let raw = unsafe { device.create_image(&info, None)? };
    let reqs = unsafe { device.get_image_memory_requirements(raw) };
    let allocation = allocator.allocate(&AllocationCreateDesc {
        name,
        requirements: reqs,
        location: MemoryLocation::GpuOnly,
        linear: false,
        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
    })?;
    unsafe { device.bind_image_memory(raw, allocation.memory(), allocation.offset())? };

    let view_info = vk::ImageViewCreateInfo::default()
        .image(raw)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok(GpuImage {
        raw,
        view,
        allocation: Some(allocation),
    })
}

fn create_host_bda_buffer(
    device: &ash::Device,
    allocator: &mut Allocator,
    size: vk::DeviceSize,
    name: &str,
) -> Result<GpuBuffer> {
    let info = vk::BufferCreateInfo::default()
        .size(size.max(16))
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let raw = unsafe { device.create_buffer(&info, None)? };
    let reqs = unsafe { device.get_buffer_memory_requirements(raw) };
    let allocation = allocator.allocate(&AllocationCreateDesc {
        name,
        requirements: reqs,
        location: MemoryLocation::CpuToGpu,
        linear: true,
        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
    })?;
    unsafe { device.bind_buffer_memory(raw, allocation.memory(), allocation.offset())? };
    let bda = unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw))
    };
    Ok(GpuBuffer {
        raw,
        bda,
        allocation: Some(allocation),
    })
}

fn upload_device_buffer(
    device: &ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    allocator: &mut Allocator,
    data: &[u8],
    usage: vk::BufferUsageFlags,
    name: &str,
) -> Result<GpuBuffer> {
    let size = (data.len().max(16)) as vk::DeviceSize;

    let staging_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let staging_buf = unsafe { device.create_buffer(&staging_info, None)? };
    let staging_reqs = unsafe { device.get_buffer_memory_requirements(staging_buf) };
    let mut staging_alloc = allocator.allocate(&AllocationCreateDesc {
        name: "staging",
        requirements: staging_reqs,
        location: MemoryLocation::CpuToGpu,
        linear: true,
        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
    })?;
    unsafe {
        device.bind_buffer_memory(staging_buf, staging_alloc.memory(), staging_alloc.offset())?;
    }
    if let Some(slice) = staging_alloc.mapped_slice_mut() {
        slice[..data.len()].copy_from_slice(data);
    } else {
        bail!("failed to map Vulkan staging buffer");
    }

    let dst_usage =
        usage | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let dst_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(dst_usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let dst_buf = unsafe { device.create_buffer(&dst_info, None)? };
    let dst_reqs = unsafe { device.get_buffer_memory_requirements(dst_buf) };
    let dst_alloc = allocator.allocate(&AllocationCreateDesc {
        name,
        requirements: dst_reqs,
        location: MemoryLocation::GpuOnly,
        linear: true,
        allocation_scheme: AllocationScheme::GpuAllocatorManaged,
    })?;
    unsafe {
        device.bind_buffer_memory(dst_buf, dst_alloc.memory(), dst_alloc.offset())?;
    }
    let bda = unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(dst_buf))
    };

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info)? }[0];
    unsafe {
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device.cmd_copy_buffer(
            cmd,
            staging_buf,
            dst_buf,
            &[vk::BufferCopy::default().size(size)],
        );
        device.end_command_buffer(cmd)?;
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        device.queue_submit2(queue, &submits, vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(cmd_pool, &[cmd]);
        device.destroy_buffer(staging_buf, None);
    }
    allocator.free(staging_alloc)?;

    Ok(GpuBuffer {
        raw: dst_buf,
        bda,
        allocation: Some(dst_alloc),
    })
}

fn create_shader_module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule> {
    let mut cursor = std::io::Cursor::new(bytes);
    let words = ash::util::read_spv(&mut cursor)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    Ok(unsafe { device.create_shader_module(&info, None)? })
}

#[allow(clippy::too_many_arguments)]
fn build_vertex_pipeline(
    device: &ash::Device,
    vert_spv: &[u8],
    frag_spv: &[u8],
    push_size: u32,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    topology: vk::PrimitiveTopology,
    depth_test: bool,
    depth_write: bool,
    alpha_blend: bool,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let vert = create_shader_module(device, vert_spv)?;
    let frag = create_shader_module(device, frag_spv)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(push_size)];
    let layout_info = if push_size > 0 {
        vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges)
    } else {
        vk::PipelineLayoutCreateInfo::default()
    };
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(bindings)
        .vertex_attribute_descriptions(attrs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_test)
        .depth_write_enable(depth_write)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let blend_attachment = blend_state(alpha_blend);
    let blend_attachments = [blend_attachment];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_info =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);

    let pipe_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_info)
        .layout(layout)
        .push_next(&mut rendering)];

    let result =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &pipe_info, None) };
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    let pipeline = result.map_err(|(_, e)| e)?[0];
    Ok((layout, pipeline))
}

#[allow(clippy::too_many_arguments)]
fn build_mesh_shader_pipeline(
    device: &ash::Device,
    task_spv: &[u8],
    mesh_spv: &[u8],
    frag_spv: &[u8],
    push_size: u32,
    cull_mode: vk::CullModeFlags,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let task = create_shader_module(device, task_spv)?;
    let mesh = create_shader_module(device, mesh_spv)?;
    let frag = create_shader_module(device, frag_spv)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::TASK_EXT)
            .module(task)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(mesh)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(
            vk::ShaderStageFlags::TASK_EXT
                | vk::ShaderStageFlags::MESH_EXT
                | vk::ShaderStageFlags::FRAGMENT,
        )
        .offset(0)
        .size(push_size)];
    let layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges),
            None,
        )?
    };

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cull_mode)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let blend_attachments = [blend_state(false)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_info =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);

    let pipe_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_info)
        .layout(layout)
        .push_next(&mut rendering)];

    let result =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &pipe_info, None) };
    unsafe {
        device.destroy_shader_module(task, None);
        device.destroy_shader_module(mesh, None);
        device.destroy_shader_module(frag, None);
    }
    let pipeline = result.map_err(|(_, e)| e)?[0];
    Ok((layout, pipeline))
}

fn blend_state(alpha_blend: bool) -> vk::PipelineColorBlendAttachmentState {
    if alpha_blend {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    } else {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    }
}

fn create_backdrop_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    build_vertex_pipeline(
        device,
        shaders::BACKDROP_VERT,
        shaders::BACKDROP_FRAG,
        0,
        &[],
        &[],
        vk::PrimitiveTopology::TRIANGLE_LIST,
        false,
        false,
        false,
        color_format,
        depth_format,
        msaa,
    )
}

fn create_plate_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    build_vertex_pipeline(
        device,
        shaders::PLATE_VERT,
        shaders::PLATE_FRAG,
        size_of::<PlatePush>() as u32,
        &[],
        &[],
        vk::PrimitiveTopology::TRIANGLE_LIST,
        true,
        true,
        true,
        color_format,
        depth_format,
        msaa,
    )
}

fn create_meshlet_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    build_mesh_shader_pipeline(
        device,
        shaders::MESHLET_TASK,
        shaders::MESHLET_MESH,
        shaders::MESHLET_FRAG,
        size_of::<MeshletPush>() as u32,
        vk::CullModeFlags::NONE, // Backface culling runs per-meshlet via normal cones in Task shader
        color_format,
        depth_format,
        msaa,
    )
}

fn create_capsule_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    // Rasterize OBB back-faces (CULL_MODE_FRONT) so every pixel hits the analytical ray-capsule
    // fragment shader once, even when zooming directly inside a filament bead.
    build_mesh_shader_pipeline(
        device,
        shaders::CAPSULE_TASK,
        shaders::CAPSULE_MESH,
        shaders::CAPSULE_FRAG,
        size_of::<CapsulePush>() as u32,
        vk::CullModeFlags::FRONT,
        color_format,
        depth_format,
        msaa,
    )
}

fn create_line_pipelines(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline)> {
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<LineVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(12),
    ];
    let (layout, line_pipe) = build_vertex_pipeline(
        device,
        shaders::LINE_VERT,
        shaders::LINE_FRAG,
        size_of::<LinePush>() as u32,
        &bindings,
        &attrs,
        vk::PrimitiveTopology::LINE_LIST,
        true,
        false,
        true,
        color_format,
        depth_format,
        msaa,
    )?;
    let (gizmo_layout, gizmo_pipe) = build_vertex_pipeline(
        device,
        shaders::LINE_VERT,
        shaders::LINE_FRAG,
        size_of::<LinePush>() as u32,
        &bindings,
        &attrs,
        vk::PrimitiveTopology::LINE_LIST,
        false,
        false,
        true,
        color_format,
        depth_format,
        msaa,
    )?;
    unsafe { device.destroy_pipeline_layout(gizmo_layout, None) };
    Ok((layout, line_pipe, gizmo_pipe))
}

#[allow(clippy::too_many_arguments)]
fn image_barrier(
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(image)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

fn upload_scene(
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

fn build_p1s_cage_vertices() -> Vec<LineVertex> {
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

fn build_axis_gizmo_vertices() -> Vec<LineVertex> {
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

struct ViewerApp {
    file: PreviewFile,
    initial_preset: ViewPreset,
    camera: OrbitCamera,
    state: SceneState,
    window: Option<Arc<Window>>,
    renderer: Option<VulkanRenderer>,
    init_error: Option<anyhow::Error>,
    modifiers: ModifiersState,
    drag_button: Option<MouseButton>,
    last_cursor: Option<PhysicalPosition<f64>>,
    last_tick: Instant,
    anim_accum: f32,
}

impl ViewerApp {
    fn new(file: PreviewFile, preset: ViewPreset) -> Self {
        let (bounds, toolpath_color, active_layer) = match &file.content {
            PreviewContent::Mesh(mesh) => {
                let offset = mesh.centered_offset(P1S_BUILD_VOLUME);
                (
                    mesh.stats.bounds.translate(offset),
                    ToolpathColor::Feature,
                    0,
                )
            }
            PreviewContent::Toolpath(tp) => {
                let color = if tp.stats.has_feature_tags {
                    ToolpathColor::Feature
                } else {
                    ToolpathColor::Height
                };
                (
                    tp.stats.bounds,
                    color,
                    tp.stats.layer_count.saturating_sub(1) as u32,
                )
            }
        };

        Self {
            file,
            initial_preset: preset,
            camera: OrbitCamera::frame_bounds(bounds, preset),
            state: SceneState {
                center_on_plate: true,
                show_plate: true,
                mesh_shade: MeshShade::Studio,
                cut_fraction: None,
                toolpath_color,
                show_travels: false,
                active_layer,
                solo_layer: false,
                auto_spin: false,
                animating: false,
            },
            window: None,
            renderer: None,
            init_error: None,
            modifiers: ModifiersState::empty(),
            drag_button: None,
            last_cursor: None,
            last_tick: Instant::now(),
            anim_accum: 0.0,
        }
    }

    fn effective_bounds(&self) -> Bounds {
        match &self.file.content {
            PreviewContent::Mesh(mesh) => {
                if self.state.center_on_plate {
                    mesh.stats
                        .bounds
                        .translate(mesh.centered_offset(P1S_BUILD_VOLUME))
                } else {
                    mesh.stats.bounds
                }
            }
            PreviewContent::Toolpath(tp) => tp.stats.bounds,
        }
    }

    fn update_title(&self) {
        let Some(window) = &self.window else {
            return;
        };
        let clusters = self
            .renderer
            .as_ref()
            .and_then(VulkanRenderer::meshlet_count);
        let detail = match &self.file.content {
            PreviewContent::Mesh(mesh) => {
                let dim = mesh.stats.bounds.size();
                let cut = self.state.cut_fraction.map(|f| {
                    let shifted = self.effective_bounds();
                    let z = shifted.min.z + (shifted.max.z - shifted.min.z) * f;
                    format!(" · Cut Z={z:.1} mm")
                });
                let fits = if self.state.center_on_plate {
                    mesh.stats.fits_p1s_centered
                } else {
                    mesh.stats.fits_p1s_raw
                };
                let cluster_tag = clusters
                    .map(|n| format!(" ({} meshlets)", format_count(n as usize)))
                    .unwrap_or_default();
                format!(
                    "{} · {:.1}×{:.1}×{:.1} mm · {} tris{}{}{} · {}",
                    self.state.mesh_shade.label(),
                    dim.x,
                    dim.y,
                    dim.z,
                    format_count(mesh.stats.triangle_count),
                    cluster_tag,
                    cut.unwrap_or_default(),
                    if self.state.auto_spin { " · Spin" } else { "" },
                    if fits { "FITS P1S" } else { "EXCEEDS P1S" },
                )
            }
            PreviewContent::Toolpath(tp) => {
                let total = tp.stats.layer_count.max(1);
                let cur = (self.state.active_layer as usize + 1).min(total);
                let z = tp
                    .layer_z
                    .get(self.state.active_layer as usize)
                    .copied()
                    .unwrap_or(0.0);
                let layer_tag = if self.state.solo_layer {
                    format!("Solo L{cur}/{total} ({z:.1} mm)")
                } else {
                    format!("Layer {cur}/{total} ({z:.1} mm)")
                };
                format!(
                    "{} · {}{}{}",
                    self.state.toolpath_color.label(),
                    layer_tag,
                    tp.stats
                        .estimated_time
                        .as_ref()
                        .map(|t| format!(" · {t}"))
                        .unwrap_or_default(),
                    if self.state.auto_spin { " · Spin" } else { "" },
                )
            }
        };
        window.set_title(&format!(
            "{ATOM_GLYPH} atom_slicer · {} — {detail}",
            self.file.name
        ));
    }

    fn scrub(&mut self, delta: i32) {
        match &self.file.content {
            PreviewContent::Mesh(_) => {
                let base = self.state.cut_fraction.unwrap_or(1.0);
                let next = (base + delta as f32 * 0.02).clamp(0.02, 1.0);
                self.state.cut_fraction = if next >= 0.995 && delta > 0 {
                    None
                } else {
                    Some(next)
                };
            }
            PreviewContent::Toolpath(tp) => {
                let max_idx = tp.stats.layer_count.saturating_sub(1) as i32;
                self.state.active_layer =
                    (self.state.active_layer as i32 + delta).clamp(0, max_idx) as u32;
            }
        }
        self.update_title();
    }

    fn handle_key(&mut self, key: KeyEvent, event_loop: &ActiveEventLoop) {
        if key.state != ElementState::Pressed {
            return;
        }
        let PhysicalKey::Code(code) = key.physical_key else {
            return;
        };
        let shift = self.modifiers.shift_key();
        match code {
            KeyCode::Escape | KeyCode::KeyQ => {
                event_loop.exit();
                return;
            }
            KeyCode::Digit1 => self.camera.set_preset(ViewPreset::Iso),
            KeyCode::Digit2 => self.camera.set_preset(ViewPreset::Top),
            KeyCode::Digit3 => self.camera.set_preset(ViewPreset::Front),
            KeyCode::Digit4 => self.camera.set_preset(ViewPreset::Right),
            KeyCode::Space => {
                self.state.auto_spin = !self.state.auto_spin;
                self.update_title();
            }
            KeyCode::KeyA => {
                self.state.animating = !self.state.animating;
                if self.state.animating
                    && matches!(self.file.content, PreviewContent::Mesh(_))
                    && self.state.cut_fraction.is_none()
                {
                    self.state.cut_fraction = Some(0.05);
                }
                self.update_title();
            }
            KeyCode::KeyM => {
                match self.file.content {
                    PreviewContent::Mesh(_) => self.state.mesh_shade = self.state.mesh_shade.next(),
                    PreviewContent::Toolpath(_) => {
                        self.state.toolpath_color = self.state.toolpath_color.next()
                    }
                }
                self.update_title();
            }
            KeyCode::KeyG => self.state.show_plate = !self.state.show_plate,
            KeyCode::KeyP if matches!(self.file.content, PreviewContent::Mesh(_)) => {
                self.state.center_on_plate = !self.state.center_on_plate;
                self.camera =
                    OrbitCamera::frame_bounds(self.effective_bounds(), self.initial_preset);
                self.update_title();
            }
            KeyCode::KeyT if matches!(self.file.content, PreviewContent::Toolpath(_)) => {
                self.state.show_travels = !self.state.show_travels;
            }
            KeyCode::KeyS => {
                match self.file.content {
                    PreviewContent::Mesh(_) => {
                        self.state.cut_fraction = if self.state.cut_fraction.is_some() {
                            None
                        } else {
                            Some(0.5)
                        };
                    }
                    PreviewContent::Toolpath(_) => {
                        self.state.solo_layer = !self.state.solo_layer;
                    }
                }
                self.update_title();
            }
            KeyCode::BracketLeft => {
                self.state.animating = false;
                self.scrub(if shift { -10 } else { -1 });
            }
            KeyCode::BracketRight => {
                self.state.animating = false;
                self.scrub(if shift { 10 } else { 1 });
            }
            KeyCode::PageDown => {
                self.state.animating = false;
                self.scrub(-10);
            }
            KeyCode::PageUp => {
                self.state.animating = false;
                self.scrub(10);
            }
            KeyCode::Home => {
                self.state.animating = false;
                match self.file.content {
                    PreviewContent::Mesh(_) => self.state.cut_fraction = Some(0.05),
                    PreviewContent::Toolpath(_) => self.state.active_layer = 0,
                }
                self.update_title();
            }
            KeyCode::End | KeyCode::KeyX => {
                self.state.animating = false;
                match &self.file.content {
                    PreviewContent::Mesh(_) => self.state.cut_fraction = None,
                    PreviewContent::Toolpath(tp) => {
                        self.state.active_layer = tp.stats.layer_count.saturating_sub(1) as u32;
                        self.state.solo_layer = false;
                    }
                }
                self.update_title();
            }
            KeyCode::ArrowLeft | KeyCode::KeyH => self.camera.orbit_immediate(-0.14, 0.0),
            KeyCode::ArrowRight | KeyCode::KeyL => self.camera.orbit_immediate(0.14, 0.0),
            KeyCode::ArrowUp | KeyCode::KeyK => self.camera.orbit_immediate(0.0, 0.12),
            KeyCode::ArrowDown | KeyCode::KeyJ => self.camera.orbit_immediate(0.0, -0.12),
            KeyCode::Equal | KeyCode::NumpadAdd => self.camera.zoom_immediate(0.86),
            KeyCode::Minus | KeyCode::NumpadSubtract => self.camera.zoom_immediate(1.16),
            KeyCode::KeyR => {
                self.camera =
                    OrbitCamera::frame_bounds(self.effective_bounds(), self.initial_preset);
                self.state.auto_spin = false;
                self.state.animating = false;
                self.state.cut_fraction = None;
                self.state.solo_layer = false;
                if let PreviewContent::Toolpath(tp) = &self.file.content {
                    self.state.active_layer = tp.stats.layer_count.saturating_sub(1) as u32;
                }
                self.update_title();
            }
            _ => return,
        }
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

impl ApplicationHandler for ViewerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(format!("{ATOM_GLYPH} atom_slicer · {}", self.file.name))
            .with_inner_size(LogicalSize::new(1280.0, 820.0));
        match event_loop.create_window(attrs) {
            Ok(window) => {
                let window = Arc::new(window);
                match VulkanRenderer::new(&window, &self.file) {
                    Ok(renderer) => {
                        self.window = Some(window);
                        self.renderer = Some(renderer);
                        self.update_title();
                        if let Some(w) = &self.window {
                            w.request_redraw();
                        }
                    }
                    Err(err) => {
                        self.init_error = Some(err);
                        event_loop.exit();
                    }
                }
            }
            Err(err) => {
                self.init_error = Some(err.into());
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(r) = &mut self.renderer {
                    r.mark_resized();
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::KeyboardInput { event, .. } => self.handle_key(event, event_loop),
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed {
                    self.drag_button = Some(button);
                } else if self.drag_button == Some(button) {
                    self.drag_button = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (Some(btn), Some(prev)) = (self.drag_button, self.last_cursor) {
                    let dx = (position.x - prev.x) as f32;
                    let dy = (position.y - prev.y) as f32;
                    let h = self
                        .window
                        .as_ref()
                        .map(|w| w.inner_size().height as f32)
                        .unwrap_or(800.0);
                    let pan = btn == MouseButton::Right
                        || btn == MouseButton::Middle
                        || (btn == MouseButton::Left && self.modifiers.shift_key());
                    if pan {
                        self.camera.pan_immediate(dx, dy, h);
                    } else if btn == MouseButton::Left {
                        self.camera.orbit_immediate(dx * 0.0065, dy * 0.0065);
                    }
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
                self.last_cursor = Some(position);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 36.0,
                };
                if lines.abs() > 1e-4 {
                    self.camera.zoom_immediate(0.88_f32.powf(lines));
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_tick).as_secs_f32().clamp(0.001, 0.05);
                self.last_tick = now;

                let mut keep_animating = self.camera.step(dt);
                if self.state.auto_spin {
                    self.camera.orbit_immediate(dt * 0.65, 0.0);
                    keep_animating = true;
                }
                if self.state.animating {
                    keep_animating = true;
                    match &self.file.content {
                        PreviewContent::Mesh(_) => {
                            let cur = self.state.cut_fraction.unwrap_or(0.05);
                            let next = cur + dt * 0.25;
                            self.state.cut_fraction = Some(if next >= 1.0 { 0.04 } else { next });
                            self.update_title();
                        }
                        PreviewContent::Toolpath(tp) => {
                            self.anim_accum += dt;
                            let step_interval = 1.0 / 28.0;
                            if self.anim_accum >= step_interval {
                                self.anim_accum = 0.0;
                                let total = tp.stats.layer_count.max(1) as u32;
                                let step = (total / 120).max(1);
                                self.state.active_layer = if self.state.active_layer + 1 >= total {
                                    0
                                } else {
                                    (self.state.active_layer + step).min(total - 1)
                                };
                                self.update_title();
                            }
                        }
                    }
                }

                if let (Some(window), Some(renderer)) = (&self.window, &mut self.renderer)
                    && let Err(err) = renderer.draw(window, &self.camera, &self.state)
                {
                    self.init_error = Some(err);
                    event_loop.exit();
                    return;
                }

                if keep_animating {
                    event_loop.set_control_flow(ControlFlow::Poll);
                    if let Some(w) = &self.window {
                        w.request_redraw();
                    }
                } else {
                    event_loop.set_control_flow(ControlFlow::Wait);
                }
            }
            _ => (),
        }
    }
}

pub fn run_window(file: PreviewFile, preset: ViewPreset) -> Result<()> {
    let event_loop = EventLoop::new().context("create native window event loop")?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = ViewerApp::new(file, preset);
    event_loop.run_app(&mut app)?;
    if let Some(err) = app.init_error.take() {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;

    use super::*;

    #[test]
    fn orbit_camera_basis_and_frustum_planes_are_valid() {
        let bounds = Bounds {
            min: Vec3::new(100.0, 100.0, 0.0),
            max: Vec3::new(156.0, 156.0, 50.0),
        };
        let center = GVec3::new(128.0, 128.0, 25.0);
        for preset in [
            ViewPreset::Iso,
            ViewPreset::Top,
            ViewPreset::Front,
            ViewPreset::Right,
        ] {
            let cam = OrbitCamera::frame_bounds(bounds, preset);
            let (eye_dir, right, up) = cam.basis();
            assert!((eye_dir.length() - 1.0).abs() < 1e-4);
            assert!((right.length() - 1.0).abs() < 1e-4);
            assert!((up.length() - 1.0).abs() < 1e-4);
            let vp = cam.view_proj(16.0 / 9.0);
            let planes = extract_frustum_planes(vp);
            for pl in planes {
                let d = pl[0] * center.x + pl[1] * center.y + pl[2] * center.z + pl[3];
                assert!(d > 0.0, "model center must lie inside all 6 frustum planes");
            }
        }
    }

    #[test]
    fn shader_spirv_binaries_have_valid_magic_number() {
        for bytes in [
            shaders::BACKDROP_VERT,
            shaders::BACKDROP_FRAG,
            shaders::PLATE_VERT,
            shaders::PLATE_FRAG,
            shaders::MESHLET_TASK,
            shaders::MESHLET_MESH,
            shaders::MESHLET_FRAG,
            shaders::CAPSULE_TASK,
            shaders::CAPSULE_MESH,
            shaders::CAPSULE_FRAG,
            shaders::LINE_VERT,
            shaders::LINE_FRAG,
        ] {
            assert!(bytes.len() >= 20 && bytes.len().is_multiple_of(4));
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "invalid SPIR-V magic");
        }
    }

    #[test]
    fn vulkan_mesh_shader_pipelines_render_meshlets_and_capsules_offscreen() {
        let entry = ash::Entry::linked();
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"atom_slicer_meshlet_test")
            .api_version(vk::API_VERSION_1_3);
        let Ok(instance) = (unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_info),
                None,
            )
        }) else {
            return;
        };
        let Ok(devices) = (unsafe { instance.enumerate_physical_devices() }) else {
            unsafe { instance.destroy_instance(None) };
            return;
        };
        let Some((physical, queue_family)) = devices.into_iter().find_map(|p| {
            let props = unsafe { instance.get_physical_device_properties(p) };
            if props.api_version < vk::API_VERSION_1_3 {
                return None;
            }
            let exts = unsafe { instance.enumerate_device_extension_properties(p).ok()? };
            if !exts
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::mesh_shader::NAME))
            {
                return None;
            }
            let fams = unsafe { instance.get_physical_device_queue_family_properties(p) };
            let fam = fams
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
            Some((p, fam as u32))
        }) else {
            unsafe { instance.destroy_instance(None) };
            return;
        };

        let device = create_logical_device(&instance, physical, queue_family, false).unwrap();
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mesh_shader = ash::ext::mesh_shader::Device::new(&instance, &device);
        let mut allocator = ManuallyDrop::new(
            Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: physical,
                debug_settings: Default::default(),
                buffer_device_address: true,
                allocation_sizes: Default::default(),
            })
            .unwrap(),
        );

        let extent = vk::Extent2D {
            width: 192,
            height: 144,
        };
        let format = vk::Format::R8G8B8A8_SRGB;
        let depth_fmt = vk::Format::D32_SFLOAT;
        let msaa = vk::SampleCountFlags::TYPE_1;

        let (bl, bp) = create_backdrop_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (pl, pp) = create_plate_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (ml, mp) = create_meshlet_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (cl, cp) = create_capsule_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (ll, lp, gp) = create_line_pipelines(&device, format, depth_fmt, msaa).unwrap();

        let color_img = create_gpu_image(
            &device,
            &mut allocator,
            extent,
            format,
            msaa,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
            "test-color",
        )
        .unwrap();
        let depth_img = create_gpu_image(
            &device,
            &mut allocator,
            extent,
            depth_fmt,
            msaa,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            "test-depth",
        )
        .unwrap();
        let pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };

        // Build torus meshlets via meshopt.
        let mut stl_bytes = vec![0u8; 80];
        let (nu, nv) = (28usize, 16usize);
        let (rmaj, rmin) = (40.0f32, 14.0f32);
        let mut tris = Vec::new();
        let pt = |iu: usize, iv: usize| -> Vec3 {
            let u = 2.0 * PI * (iu % nu) as f32 / nu as f32;
            let v = 2.0 * PI * (iv % nv) as f32 / nv as f32;
            Vec3::new(
                (rmaj + rmin * v.cos()) * u.cos(),
                (rmaj + rmin * v.cos()) * u.sin(),
                rmin * v.sin() + rmin,
            )
        };
        for iu in 0..nu {
            for iv in 0..nv {
                let (p00, p10, p11, p01) = (
                    pt(iu, iv),
                    pt(iu + 1, iv),
                    pt(iu + 1, iv + 1),
                    pt(iu, iv + 1),
                );
                tris.push([p00, p10, p11]);
                tris.push([p00, p11, p01]);
            }
        }
        stl_bytes.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for [a, b, c] in tris {
            let n = (b - a).cross(c - a).normalize().unwrap_or(Vec3::ZERO);
            for v in [n, a, b, c] {
                stl_bytes.extend_from_slice(&v.x.to_le_bytes());
                stl_bytes.extend_from_slice(&v.y.to_le_bytes());
                stl_bytes.extend_from_slice(&v.z.to_le_bytes());
            }
            stl_bytes.extend_from_slice(&0u16.to_le_bytes());
        }
        let mesh = Mesh::parse(&stl_bytes).unwrap();
        let m_data = build_meshlet_data(&mesh);
        assert!(m_data.meshlets.len() >= 4, "expected multiple meshlets");
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let meshlets_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&m_data.meshlets),
            storage,
            "t-meshlets",
        )
        .unwrap();
        let verts_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&m_data.vertices),
            storage,
            "t-verts",
        )
        .unwrap();
        let mverts_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&m_data.meshlet_verts),
            storage,
            "t-mverts",
        )
        .unwrap();
        let mtris_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            &m_data.meshlet_tris,
            storage,
            "t-mtris",
        )
        .unwrap();

        // Build G-code capsule clusters.
        let gc = "\
; layer_height = 0.2
G90
M83
; CHANGE_LAYER
G0 X108 Y108 Z0.2 F9000
; TYPE:Outer wall
G1 X148 Y108 E2.0 F3600
G1 X148 Y148 E2.0 F3600
G1 X108 Y148 E2.0 F3600
G1 X108 Y108 E2.0 F3600
";
        let tp = Toolpath::parse_reader(
            BufReader::new(std::io::Cursor::new(gc.as_bytes())),
            gc.len() as u64,
            None,
        )
        .unwrap();
        let c_data = build_capsule_clusters(&tp);
        let clusters_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&c_data.clusters),
            storage,
            "t-clusters",
        )
        .unwrap();
        let segs_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&c_data.segments),
            storage,
            "t-segs",
        )
        .unwrap();

        let mut scene_ubo = create_host_bda_buffer(
            &device,
            &mut allocator,
            size_of::<GpuSceneUniform>() as vk::DeviceSize,
            "t-ubo",
        )
        .unwrap();
        let offset = mesh.centered_offset(P1S_BUILD_VOLUME);
        let shifted = mesh.stats.bounds.translate(offset);
        let cam = OrbitCamera::frame_bounds(shifted, ViewPreset::Iso);
        let vp = cam.view_proj(extent.width as f32 / extent.height as f32);
        let eye = cam.eye();
        let ubo = GpuSceneUniform {
            view_proj: vp.to_cols_array(),
            frustum: extract_frustum_planes(vp),
            eye: [
                eye.x,
                eye.y,
                eye.z,
                (2.0 * (19.0_f32.to_radians()).tan()) / (extent.height as f32),
            ],
            offset_cut: [offset.x, offset.y, offset.z, 1e9],
            bounds_z: [shifted.min.z, shifted.max.z, shifted.min.z + 0.18, 1.0],
            footprint_xy: [
                shifted.center().x,
                shifted.center().y,
                shifted.size().x * 0.5,
                shifted.size().y * 0.5,
            ],
            mode_flags: [0, 1, 0, 0],
            toolpath_params: [1.0, 1800.0, 3600.0, 1.0],
        };
        scene_ubo
            .allocation
            .as_mut()
            .unwrap()
            .mapped_slice_mut()
            .unwrap()[..size_of::<GpuSceneUniform>()]
            .copy_from_slice(bytemuck::bytes_of(&ubo));

        let readback_size = (extent.width * extent.height * 4) as vk::DeviceSize;
        let readback_buf = unsafe {
            device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(readback_size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .unwrap()
        };
        let reqs = unsafe { device.get_buffer_memory_requirements(readback_buf) };
        let readback_alloc = allocator
            .allocate(&AllocationCreateDesc {
                name: "t-readback",
                requirements: reqs,
                location: MemoryLocation::GpuToCpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .unwrap();
        unsafe {
            device
                .bind_buffer_memory(
                    readback_buf,
                    readback_alloc.memory(),
                    readback_alloc.offset(),
                )
                .unwrap();
        }
        let cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0]
        };

        unsafe {
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let barriers = [
                image_barrier(
                    color_img.raw,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ),
                image_barrier(
                    depth_img.raw,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            ];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            let ca = [vk::RenderingAttachmentInfo::default()
                .image_view(color_img.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let da = vk::RenderingAttachmentInfo::default()
                .image_view(depth_img.view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            device.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&ca)
                    .depth_attachment(&da),
            );
            device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                }],
            );

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bp);
            device.cmd_draw(cmd, 3, 1, 0, 0);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pp);
            let p_push = PlatePush {
                scene_bda: scene_ubo.bda,
                plate_size: 256.0,
                z_offset: -0.06,
            };
            device.cmd_push_constants(
                cmd,
                pl,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&p_push),
            );
            device.cmd_draw(cmd, 6, 1, 0, 0);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, mp);
            let m_push = MeshletPush {
                scene_bda: scene_ubo.bda,
                meshlets_bda: meshlets_buf.bda,
                vertices_bda: verts_buf.bda,
                meshlet_verts_bda: mverts_buf.bda,
                meshlet_tris_bda: mtris_buf.bda,
                meshlet_count: m_data.meshlets.len() as u32,
                _pad: 0,
            };
            device.cmd_push_constants(
                cmd,
                ml,
                vk::ShaderStageFlags::TASK_EXT
                    | vk::ShaderStageFlags::MESH_EXT
                    | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&m_push),
            );
            mesh_shader.cmd_draw_mesh_tasks(cmd, (m_data.meshlets.len() as u32).div_ceil(32), 1, 1);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, cp);
            let c_push = CapsulePush {
                scene_bda: scene_ubo.bda,
                clusters_bda: clusters_buf.bda,
                segments_bda: segs_buf.bda,
                cluster_count: c_data.clusters.len() as u32,
                _pad: 0,
            };
            device.cmd_push_constants(
                cmd,
                cl,
                vk::ShaderStageFlags::TASK_EXT
                    | vk::ShaderStageFlags::MESH_EXT
                    | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&c_push),
            );
            mesh_shader.cmd_draw_mesh_tasks(cmd, (c_data.clusters.len() as u32).div_ceil(32), 1, 1);

            device.cmd_end_rendering(cmd);

            let to_src = [image_barrier(
                color_img.raw,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_src),
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                color_img.raw,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback_buf,
                &[vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })],
            );
            device.end_command_buffer(cmd).unwrap();
            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            device
                .queue_submit2(
                    queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&ci)],
                    vk::Fence::null(),
                )
                .unwrap();
            device.queue_wait_idle(queue).unwrap();
        }

        let pixels = readback_alloc.mapped_slice().unwrap();
        let lit = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 40 || px[1] > 70 || px[2] > 90)
            .count();
        assert!(
            lit > 1500,
            "expected lit meshlet + capsule pixels in offscreen Vulkan mesh-shader render, got {lit}"
        );

        unsafe { device.destroy_buffer(readback_buf, None) };
        allocator.free(readback_alloc).unwrap();
        scene_ubo.destroy(&device, &mut allocator);
        meshlets_buf.destroy(&device, &mut allocator);
        verts_buf.destroy(&device, &mut allocator);
        mverts_buf.destroy(&device, &mut allocator);
        mtris_buf.destroy(&device, &mut allocator);
        clusters_buf.destroy(&device, &mut allocator);
        segs_buf.destroy(&device, &mut allocator);
        color_img.destroy(&device, &mut allocator);
        depth_img.destroy(&device, &mut allocator);
        unsafe {
            for p in [bp, pp, mp, cp, lp, gp] {
                device.destroy_pipeline(p, None);
            }
            for l in [bl, pl, ml, cl, ll] {
                device.destroy_pipeline_layout(l, None);
            }
            device.destroy_command_pool(pool, None);
            ManuallyDrop::drop(&mut allocator);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}
