use std::f32::consts::{FRAC_PI_2, PI};
use std::ffi::CString;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use glam::{Mat4, Vec3 as GVec3};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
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
    Solid,
    Overhang,
    Elevation,
    Wireframe,
}

impl MeshShade {
    fn next(self) -> Self {
        match self {
            Self::Solid => Self::Overhang,
            Self::Overhang => Self::Elevation,
            Self::Elevation => Self::Wireframe,
            Self::Wireframe => Self::Solid,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Solid => "Solid",
            Self::Overhang => "Overhang",
            Self::Elevation => "Elevation",
            Self::Wireframe => "Wireframe",
        }
    }

    fn shader_id(self) -> f32 {
        match self {
            Self::Solid | Self::Wireframe => 0.0,
            Self::Overhang => 1.0,
            Self::Elevation => 2.0,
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

    fn shader_id(self) -> f32 {
        match self {
            Self::Feature => 0.0,
            Self::Height => 1.0,
            Self::Speed => 2.0,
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
        self.distance = (self.distance * factor).clamp(4.0, 5000.0);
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
        let near = (self.distance * 0.004).clamp(0.1, 20.0);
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBead {
    a: [f32; 3],
    b: [f32; 3],
    layer: u32,
    feature: u32,
    feedrate: f32,
    height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PlatePush {
    view_proj: [f32; 16],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshPush {
    view_proj: [f32; 16],
    offset_cut: [f32; 4],
    eye_mode: [f32; 4],
    bounds_z: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BeadPush {
    view_proj: [f32; 16],
    eye_mode: [f32; 4],
    layer_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinePush {
    view_proj: [f32; 16],
    offset_cut: [f32; 4],
}

struct GpuBuffer {
    raw: vk::Buffer,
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
}

enum GpuScene {
    Mesh {
        triangles: GpuBuffer,
        vertex_count: u32,
        wireframe: Option<(GpuBuffer, u32)>,
        bounds: Bounds,
        centered_offset: Vec3,
        inverted_winding: bool,
        fits_centered: bool,
        fits_raw: bool,
    },
    Toolpath {
        beads: Option<GpuBuffer>,
        bead_layers: Vec<(u32, u32)>,
        travels: Option<GpuBuffer>,
        travel_layers: Vec<(u32, u32)>,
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
    msaa_samples: vk::SampleCountFlags,

    allocator: ManuallyDrop<Allocator>,
    swapchain: Option<SwapchainResources>,
    frames: Vec<FrameSync>,
    frame_index: usize,

    backdrop_layout: vk::PipelineLayout,
    backdrop_pipeline: vk::Pipeline,
    plate_layout: vk::PipelineLayout,
    plate_pipeline: vk::Pipeline,
    mesh_layout: vk::PipelineLayout,
    mesh_pipeline: vk::Pipeline,
    bead_layout: vk::PipelineLayout,
    bead_pipeline: vk::Pipeline,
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

        let queue_priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities)];
        let device_exts = [ash::khr::swapchain::NAME.as_ptr()];
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_exts)
            .push_next(&mut features13);
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .context("create Vulkan logical device")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

        let mut allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: physical,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .context("initialize Vulkan GPU allocator")?;

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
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
            frames.push(FrameSync {
                cmd_pool,
                cmd,
                fence,
                image_available,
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
        let (mesh_layout, mesh_pipeline) =
            create_mesh_pipeline(&device, color_format, depth_format, msaa_samples)?;
        let (bead_layout, bead_pipeline) =
            create_bead_pipeline(&device, color_format, depth_format, msaa_samples)?;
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
            msaa_samples,
            allocator: ManuallyDrop::new(allocator),
            swapchain: Some(swapchain),
            frames,
            frame_index: 0,
            backdrop_layout,
            backdrop_pipeline,
            plate_layout,
            plate_pipeline,
            mesh_layout,
            mesh_pipeline,
            bead_layout,
            bead_pipeline,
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

        let frame = &self.frames[self.frame_index];
        unsafe {
            self.device
                .wait_for_fences(&[frame.fence], true, u64::MAX)?;
        }

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                sc.raw,
                u64::MAX,
                frame.image_available,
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

        unsafe {
            self.device.reset_fences(&[frame.fence])?;
            self.device
                .reset_command_buffer(frame.cmd, vk::CommandBufferResetFlags::empty())?;
        }

        self.record_frame(frame.cmd, image_index as usize, camera, state)?;

        let sc = self.swapchain.as_ref().expect("swapchain");
        let wait_sem = [vk::SemaphoreSubmitInfo::default()
            .semaphore(frame.image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_sem = [vk::SemaphoreSubmitInfo::default()
            .semaphore(sc.render_finished[image_index as usize])
            .stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)];
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(frame.cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_sem)
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&signal_sem)];
        unsafe {
            self.device
                .queue_submit2(self.queue, &submit, frame.fence)?;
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
        camera: &OrbitCamera,
        state: &SceneState,
    ) -> Result<()> {
        let sc = self.swapchain.as_ref().expect("swapchain");
        let extent = sc.extent;
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let eye = camera.eye();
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
                            float32: [0.012, 0.018, 0.026, 1.0],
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
                            float32: [0.012, 0.018, 0.026, 1.0],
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

            // 2. Bambu Lab P1S 256×256 build plate + subtle 256³ build-volume cage.
            let fits_plate = match self.scene.as_ref() {
                Some(GpuScene::Mesh {
                    fits_centered,
                    fits_raw,
                    ..
                }) => {
                    if state.center_on_plate {
                        *fits_centered
                    } else {
                        *fits_raw
                    }
                }
                Some(GpuScene::Toolpath { fits_plate, .. }) => *fits_plate,
                None => true,
            };
            if state.show_plate {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.plate_pipeline);
                let push = PlatePush {
                    view_proj: view_proj.to_cols_array(),
                    params: [
                        if fits_plate { 1.0 } else { 0.0 },
                        P1S_BUILD_VOLUME.x,
                        -0.06,
                        0.0,
                    ],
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
                    view_proj: view_proj.to_cols_array(),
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

            // 3. Model or G-code toolpath.
            match self.scene.as_ref() {
                Some(GpuScene::Mesh {
                    triangles,
                    vertex_count,
                    wireframe,
                    bounds,
                    centered_offset,
                    inverted_winding,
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
                        .map(|f| {
                            shifted.min.z + (shifted.max.z - shifted.min.z) * f.clamp(0.01, 1.0)
                        })
                        .unwrap_or(1e9);

                    if state.mesh_shade != MeshShade::Wireframe {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.mesh_pipeline,
                        );
                        let push = MeshPush {
                            view_proj: view_proj.to_cols_array(),
                            offset_cut: [offset.x, offset.y, offset.z, cut_z],
                            eye_mode: [eye.x, eye.y, eye.z, state.mesh_shade.shader_id()],
                            bounds_z: [
                                shifted.min.z,
                                shifted.max.z,
                                shifted.min.z + 0.18,
                                if *inverted_winding { -1.0 } else { 1.0 },
                            ],
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.mesh_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[triangles.raw], &[0]);
                        dev.cmd_draw(cmd, *vertex_count, 1, 0, 0);
                    } else if let Some((wire_buf, wire_count)) = wireframe {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.line_pipeline,
                        );
                        let push = LinePush {
                            view_proj: view_proj.to_cols_array(),
                            offset_cut: [offset.x, offset.y, offset.z, cut_z],
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.line_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[wire_buf.raw], &[0]);
                        dev.cmd_draw(cmd, *wire_count, 1, 0, 0);
                    }
                }
                Some(GpuScene::Toolpath {
                    beads,
                    bead_layers,
                    travels,
                    travel_layers,
                    min_feedrate,
                    max_feedrate,
                    ..
                }) => {
                    let total_layers = bead_layers.len().max(1);
                    let max_layer = (state.active_layer as usize).min(total_layers - 1);

                    if let Some(bead_buf) = beads
                        && let Some((first, count)) =
                            layer_draw_range(bead_layers, max_layer, state.solo_layer)
                        && count > 0
                    {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.bead_pipeline,
                        );
                        let push = BeadPush {
                            view_proj: view_proj.to_cols_array(),
                            eye_mode: [eye.x, eye.y, eye.z, state.toolpath_color.shader_id()],
                            layer_params: [
                                max_layer as f32,
                                total_layers as f32,
                                *min_feedrate,
                                *max_feedrate,
                            ],
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.bead_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        dev.cmd_bind_vertex_buffers(cmd, 0, &[bead_buf.raw], &[0]);
                        dev.cmd_draw(cmd, 36, count, 0, first);
                    }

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
                            view_proj: view_proj.to_cols_array(),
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
                        triangles,
                        wireframe,
                        ..
                    } => {
                        triangles.destroy(&self.device, &mut self.allocator);
                        if let Some((buf, _)) = wireframe {
                            buf.destroy(&self.device, &mut self.allocator);
                        }
                    }
                    GpuScene::Toolpath { beads, travels, .. } => {
                        if let Some(buf) = beads {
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
                    allocation: None,
                },
            );
            cage.destroy(&self.device, &mut self.allocator);

            let gizmo = std::mem::replace(
                &mut self.gizmo_buf,
                GpuBuffer {
                    raw: vk::Buffer::null(),
                    allocation: None,
                },
            );
            gizmo.destroy(&self.device, &mut self.allocator);

            for pipe in [
                self.backdrop_pipeline,
                self.plate_pipeline,
                self.mesh_pipeline,
                self.bead_pipeline,
                self.line_pipeline,
                self.gizmo_pipeline,
            ] {
                self.device.destroy_pipeline(pipe, None);
            }
            for layout in [
                self.backdrop_layout,
                self.plate_layout,
                self.mesh_layout,
                self.bead_layout,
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
        let has_swapchain = exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
        if !has_swapchain {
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
        .context("no Vulkan 1.3 graphics device with swapchain support found")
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

    let dst_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage | vk::BufferUsageFlags::TRANSFER_DST)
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
fn build_graphics_pipeline(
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

    let blend_attachment = if alpha_blend {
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
    };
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

fn create_backdrop_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    build_graphics_pipeline(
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
    build_graphics_pipeline(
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

fn create_mesh_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<MeshVertex>() as u32)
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
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
    ];
    build_graphics_pipeline(
        device,
        shaders::MESH_VERT,
        shaders::MESH_FRAG,
        size_of::<MeshPush>() as u32,
        &bindings,
        &attrs,
        vk::PrimitiveTopology::TRIANGLE_LIST,
        true,
        true,
        false,
        color_format,
        depth_format,
        msaa,
    )
}

fn create_bead_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<GpuBead>() as u32)
        .input_rate(vk::VertexInputRate::INSTANCE)];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32_UINT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32_UINT)
            .offset(28),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(4)
            .format(vk::Format::R32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(5)
            .format(vk::Format::R32_SFLOAT)
            .offset(36),
    ];
    build_graphics_pipeline(
        device,
        shaders::BEAD_VERT,
        shaders::BEAD_FRAG,
        size_of::<BeadPush>() as u32,
        &bindings,
        &attrs,
        vk::PrimitiveTopology::TRIANGLE_LIST,
        true,
        true,
        false,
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
    let (layout, line_pipe) = build_graphics_pipeline(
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
    let (gizmo_layout, gizmo_pipe) = build_graphics_pipeline(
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
            let verts = build_mesh_vertices(mesh);
            let vertex_count = verts.len() as u32;
            let triangles = upload_device_buffer(
                device,
                queue,
                cmd_pool,
                allocator,
                bytemuck::cast_slice(&verts),
                vk::BufferUsageFlags::VERTEX_BUFFER,
                "stl-mesh",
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
                triangles,
                vertex_count,
                wireframe,
                bounds: mesh.stats.bounds,
                centered_offset: mesh.centered_offset(P1S_BUILD_VOLUME),
                inverted_winding: mesh.stats.inverted_winding,
                fits_centered: mesh.stats.fits_p1s_centered,
                fits_raw: mesh.stats.fits_p1s_raw,
            })
        }
        PreviewContent::Toolpath(tp) => {
            let built = build_toolpath_buffers(tp);
            let beads = if !built.beads.is_empty() {
                Some(upload_device_buffer(
                    device,
                    queue,
                    cmd_pool,
                    allocator,
                    bytemuck::cast_slice(&built.beads),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    "gcode-beads",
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
                beads,
                bead_layers: built.bead_layers,
                travels,
                travel_layers: built.travel_layers,
                min_feedrate: tp.stats.min_feedrate,
                max_feedrate: tp.stats.max_feedrate,
                fits_plate: tp.stats.fits_p1s,
            })
        }
    }
}

/// Builds crease-split normals so fillets/curves shade smoothly while mechanical edges stay sharp.
fn build_mesh_vertices(mesh: &Mesh) -> Vec<MeshVertex> {
    let mut smooth = vec![Vec3::ZERO; mesh.vertices.len()];
    for (face_idx, &[i0, i1, i2]) in mesh.faces.iter().enumerate() {
        let a = mesh.vertices[i0 as usize];
        let b = mesh.vertices[i1 as usize];
        let c = mesh.vertices[i2 as usize];
        let area_n = (b - a).cross(c - a);
        for &i in &[i0, i1, i2] {
            smooth[i as usize] = smooth[i as usize] + area_n;
        }
        let _ = face_idx;
    }
    let smooth: Vec<Vec3> = smooth
        .into_iter()
        .map(|n| n.normalize().unwrap_or(Vec3::new(0.0, 0.0, 1.0)))
        .collect();

    const CREASE_COS: f32 = 0.819; // ~35 deg
    let mut verts = Vec::with_capacity(mesh.faces.len() * 3);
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
            verts.push(MeshVertex {
                pos: [p.x, p.y, p.z],
                normal: [n.x, n.y, n.z],
            });
        }
    }
    verts
}

fn build_wireframe_vertices(mesh: &Mesh) -> Vec<LineVertex> {
    let mut out = Vec::with_capacity(mesh.wireframe_edges.len() * 2);
    let col = [0.16, 0.78, 0.94, 0.90];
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

struct ToolpathBuffers {
    beads: Vec<GpuBead>,
    bead_layers: Vec<(u32, u32)>,
    travels: Vec<LineVertex>,
    travel_layers: Vec<(u32, u32)>,
}

fn build_toolpath_buffers(tp: &Toolpath) -> ToolpathBuffers {
    let num_layers = tp.stats.layer_count.max(1);
    let default_h = tp.stats.layer_height_mm.unwrap_or(0.2);

    let mut beads_by_layer: Vec<Vec<GpuBead>> = vec![Vec::new(); num_layers];
    let mut travels_by_layer: Vec<Vec<LineVertex>> = vec![Vec::new(); num_layers];
    let travel_col = [0.24, 0.36, 0.50, 0.38];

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
            beads_by_layer[li].push(GpuBead {
                a: [seg.a.x, seg.a.y, seg.a.z],
                b: [seg.b.x, seg.b.y, seg.b.z],
                layer: li as u32,
                feature: seg.feature as u32,
                feedrate: seg.feedrate,
                height: h,
            });
        }
    }

    let mut beads = Vec::with_capacity(tp.stats.extrusion_segments);
    let mut bead_layers = Vec::with_capacity(num_layers);
    for mut layer in beads_by_layer {
        let first = beads.len() as u32;
        let count = layer.len() as u32;
        beads.append(&mut layer);
        bead_layers.push((first, count));
    }

    let mut travels = Vec::with_capacity(tp.stats.travel_segments * 2);
    let mut travel_layers = Vec::with_capacity(num_layers);
    for mut layer in travels_by_layer {
        let first = travels.len() as u32;
        let count = layer.len() as u32;
        travels.append(&mut layer);
        travel_layers.push((first, count));
    }

    ToolpathBuffers {
        beads,
        bead_layers,
        travels,
        travel_layers,
    }
}

fn build_p1s_cage_vertices() -> Vec<LineVertex> {
    let s = P1S_BUILD_VOLUME.x;
    let h = P1S_BUILD_VOLUME.z;
    let col = [0.16, 0.24, 0.34, 0.32];
    let mut v = Vec::with_capacity(16);
    let mut seg = |a: [f32; 3], b: [f32; 3]| {
        v.push(LineVertex { pos: a, color: col });
        v.push(LineVertex { pos: b, color: col });
    };
    // 4 vertical corner posts + top perimeter showing 256³ mm build volume envelope.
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
    let mut v = Vec::with_capacity(12);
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
                mesh_shade: MeshShade::Solid,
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
                format!(
                    "{} · {:.1}×{:.1}×{:.1} mm · {} tris{}{} · {}",
                    self.state.mesh_shade.label(),
                    dim.x,
                    dim.y,
                    dim.z,
                    format_count(mesh.stats.triangle_count),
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
    use super::*;

    #[test]
    fn orbit_camera_basis_is_orthonormal_for_all_presets() {
        let bounds = Bounds {
            min: Vec3::new(100.0, 100.0, 0.0),
            max: Vec3::new(156.0, 156.0, 50.0),
        };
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
            assert!(eye_dir.dot(right).abs() < 1e-4);
            assert!(eye_dir.dot(up).abs() < 1e-4);
            assert!(right.dot(up).abs() < 1e-4);
            let vp = cam.view_proj(16.0 / 9.0);
            assert!(vp.to_cols_array().iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn push_constant_sizes_stay_within_vulkan_guaranteed_limit() {
        assert!(size_of::<PlatePush>() <= 128);
        assert!(size_of::<MeshPush>() <= 128);
        assert!(size_of::<BeadPush>() <= 128);
        assert!(size_of::<LinePush>() <= 128);
        assert_eq!(size_of::<GpuBead>(), 40);
    }

    #[test]
    fn shader_spirv_binaries_have_valid_magic_number() {
        for bytes in [
            shaders::BACKDROP_VERT,
            shaders::BACKDROP_FRAG,
            shaders::PLATE_VERT,
            shaders::PLATE_FRAG,
            shaders::MESH_VERT,
            shaders::MESH_FRAG,
            shaders::BEAD_VERT,
            shaders::BEAD_FRAG,
            shaders::LINE_VERT,
            shaders::LINE_FRAG,
        ] {
            assert!(bytes.len() >= 20 && bytes.len().is_multiple_of(4));
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "invalid SPIR-V magic");
        }
    }

    #[test]
    fn vulkan_pipelines_compile_and_render_mesh_and_beads_offscreen() {
        let entry = ash::Entry::linked();
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"atom_slicer_test")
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
            let fams = unsafe { instance.get_physical_device_queue_family_properties(p) };
            let fam = fams
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
            Some((p, fam as u32))
        }) else {
            unsafe { instance.destroy_instance(None) };
            return;
        };

        let priorities = [1.0f32];
        let q_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let device = unsafe {
            instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&q_infos)
                        .push_next(&mut f13),
                    None,
                )
                .unwrap()
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mut allocator = ManuallyDrop::new(
            Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: physical,
                debug_settings: Default::default(),
                buffer_device_address: false,
                allocation_sizes: Default::default(),
            })
            .unwrap(),
        );

        let format = vk::Format::R8G8B8A8_SRGB;
        let depth_fmt = vk::Format::D32_SFLOAT;
        let msaa = vk::SampleCountFlags::TYPE_1;
        let extent = vk::Extent2D {
            width: 128,
            height: 128,
        };

        let (bl, bp) = create_backdrop_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (pl, pp) = create_plate_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (ml, mp) = create_mesh_pipeline(&device, format, depth_fmt, msaa).unwrap();
        let (bdl, bdp) = create_bead_pipeline(&device, format, depth_fmt, msaa).unwrap();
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
                    &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                    None,
                )
                .unwrap()
        };

        // Sample STL cube & G-code segment buffers.
        let stl_ascii = "\
solid c
facet normal 0 0 1
  outer loop
    vertex 0 0 20
    vertex 20 0 20
    vertex 20 20 20
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex 0 0 20
    vertex 20 20 20
    vertex 0 20 20
  endloop
endfacet
endsolid c";
        let mesh = Mesh::parse(stl_ascii.as_bytes()).unwrap();
        let mesh_verts = build_mesh_vertices(&mesh);
        let mesh_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&mesh_verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "test-mesh",
        )
        .unwrap();
        let bead = [GpuBead {
            a: [110.0, 128.0, 0.2],
            b: [146.0, 128.0, 0.2],
            layer: 0,
            feature: 0,
            feedrate: 3000.0,
            height: 0.2,
        }];
        let bead_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&bead),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "test-bead",
        )
        .unwrap();
        let gizmo_verts = build_axis_gizmo_vertices();
        let gizmo_buf = upload_device_buffer(
            &device,
            queue,
            pool,
            &mut allocator,
            bytemuck::cast_slice(&gizmo_verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "test-gizmo",
        )
        .unwrap();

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
                name: "test-readback",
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

        let cam = OrbitCamera::frame_bounds(
            Bounds {
                min: Vec3::new(100.0, 100.0, 0.0),
                max: Vec3::new(156.0, 156.0, 30.0),
            },
            ViewPreset::Iso,
        );
        let vp = cam.view_proj(1.0);
        let eye = cam.eye();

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

            // Exercise all 5 pipelines in one frame.
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bp);
            device.cmd_draw(cmd, 3, 1, 0, 0);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pp);
            let p_push = PlatePush {
                view_proj: vp.to_cols_array(),
                params: [1.0, 256.0, -0.06, 0.0],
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
            let m_push = MeshPush {
                view_proj: vp.to_cols_array(),
                offset_cut: [118.0, 118.0, 0.0, 1e9],
                eye_mode: [eye.x, eye.y, eye.z, 0.0],
                bounds_z: [0.0, 20.0, 0.18, 1.0],
            };
            device.cmd_push_constants(
                cmd,
                ml,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&m_push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[mesh_buf.raw], &[0]);
            device.cmd_draw(cmd, mesh_verts.len() as u32, 1, 0, 0);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, bdp);
            let b_push = BeadPush {
                view_proj: vp.to_cols_array(),
                eye_mode: [eye.x, eye.y, eye.z, 0.0],
                layer_params: [0.0, 1.0, 1800.0, 3600.0],
            };
            device.cmd_push_constants(
                cmd,
                bdl,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&b_push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[bead_buf.raw], &[0]);
            device.cmd_draw(cmd, 36, 1, 0, 0);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gp);
            let g_push = LinePush {
                view_proj: cam.gizmo_view_proj().to_cols_array(),
                offset_cut: [0.0, 0.0, 0.0, 1e9],
            };
            device.cmd_push_constants(
                cmd,
                ll,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&g_push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[gizmo_buf.raw], &[0]);
            device.cmd_draw(cmd, gizmo_verts.len() as u32, 1, 0, 0);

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
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            device
                .queue_submit2(
                    queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)],
                    vk::Fence::null(),
                )
                .unwrap();
            device.queue_wait_idle(queue).unwrap();
        }

        let pixels = readback_alloc.mapped_slice().unwrap();
        let non_black = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 40 || px[1] > 60 || px[2] > 80)
            .count();
        assert!(
            non_black > 500,
            "expected lit mesh/plate pixels in offscreen Vulkan render, got {non_black}"
        );

        unsafe {
            device.destroy_buffer(readback_buf, None);
        }
        allocator.free(readback_alloc).unwrap();
        mesh_buf.destroy(&device, &mut allocator);
        bead_buf.destroy(&device, &mut allocator);
        gizmo_buf.destroy(&device, &mut allocator);
        color_img.destroy(&device, &mut allocator);
        depth_img.destroy(&device, &mut allocator);
        unsafe {
            for p in [bp, pp, mp, bdp, lp, gp] {
                device.destroy_pipeline(p, None);
            }
            for l in [bl, pl, ml, bdl, ll] {
                device.destroy_pipeline_layout(l, None);
            }
            device.destroy_command_pool(pool, None);
            ManuallyDrop::drop(&mut allocator);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}
