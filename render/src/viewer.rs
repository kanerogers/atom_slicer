use std::ffi::CString;
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::raw_window_handle::{
    HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use winit::window::{Window, WindowId};

use geom::{Bounds, MeshFormat, P1S_BUILD_VOLUME};

use crate::camera::{MeshShade, OrbitCamera, ToolpathColor, ViewPreset};
use crate::gpu::{
    CapsulePush, GpuBuffer, GpuImage, GpuSceneUniform, LinePush, MeshletPush, PlatePush,
    create_backdrop_pipeline, create_capsule_pipeline, create_gpu_image, create_host_bda_buffer,
    create_line_pipelines, create_logical_device, create_meshlet_pipeline, create_plate_pipeline,
    image_barrier, upload_device_buffer,
};
use crate::scene::{
    GpuScene, SceneState, build_axis_gizmo_vertices, build_p1s_cage_vertices, build_scene_uniform,
    layer_draw_range, upload_scene,
};
use crate::{PreviewContent, PreviewFile};

const ATOM_GLYPH: &str = "⚛";

fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

const FRAMES_IN_FLIGHT: usize = 2;

struct FrameSync {
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    image_available: vk::Semaphore,
    scene_ubo: GpuBuffer,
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
                scene.destroy(&self.device, &mut self.allocator);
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
        let (bounds, center_on_plate, toolpath_color, active_layer) = match &file.content {
            PreviewContent::Mesh(mesh) => {
                let center = !(mesh.stats.format == MeshFormat::ThreeMf && mesh.stats.fits_p1s_raw);
                let bounds = if center {
                    mesh.stats
                        .bounds
                        .translate(mesh.centered_offset(P1S_BUILD_VOLUME))
                } else {
                    mesh.stats.bounds
                };
                (bounds, center, ToolpathColor::Feature, 0)
            }
            PreviewContent::Toolpath(tp) => {
                let color = if tp.stats.has_feature_tags {
                    ToolpathColor::Feature
                } else {
                    ToolpathColor::Height
                };
                (
                    tp.stats.bounds,
                    true,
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
                center_on_plate,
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
