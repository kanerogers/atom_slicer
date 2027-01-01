use std::mem::ManuallyDrop;

use anyhow::{Context, Result, ensure};
use ash::vk;
use format::png::{encode_rgba_png, resize_rgba_box};
use geom::{Bounds, MeshFormat, P1S_BUILD_VOLUME};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};

use crate::PreviewContent;
use crate::camera::{MeshShade, OrbitCamera, ToolpathColor, ViewPreset};
use crate::gpu::{
    CapsulePush, GpuBuffer, GpuSceneUniform, LinePush, MeshletPush, PlatePush,
    create_backdrop_pipeline, create_capsule_pipeline, create_gpu_image, create_host_bda_buffer,
    create_line_pipelines, create_logical_device, create_meshlet_pipeline, create_plate_pipeline,
    image_barrier, upload_device_buffer,
};
use crate::scene::{
    GpuScene, SceneState, build_p1s_cage_vertices, build_scene_uniform, upload_scene,
};

/// Standard Bambu P1S 3MF thumbnail set rendered via Vulkan 1.3 mesh shaders.
pub struct PlateThumbnails {
    pub iso_rgba_512: Vec<u8>,
    pub top_rgba_512: Vec<u8>,
    pub plate_512: Vec<u8>,
    pub plate_128: Vec<u8>,
    pub top_512: Vec<u8>,
}

/// Render a mesh or toolpath offscreen on Vulkan 1.3 (with MSAA when supported) and return tightly-packed RGBA8 bytes.
pub fn render_offscreen_rgba(
    content: &PreviewContent,
    preset: ViewPreset,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    ensure!(width > 0 && height > 0, "render dimensions must be > 0");
    let mut ctx = HeadlessContext::new(content)?;
    ctx.render_rgba(preset, width, height)
}

/// Render a mesh or toolpath offscreen on Vulkan 1.3 and return PNG-encoded bytes.
pub fn render_offscreen_png(
    content: &PreviewContent,
    preset: ViewPreset,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let rgba = render_offscreen_rgba(content, preset, width, height)?;
    encode_rgba_png(width, height, &rgba)
}

/// Render the full Bambu 3MF thumbnail set (`plate_1.png`, `plate_1_small.png`, `top_1.png`)
/// sharing a single headless Vulkan context and uploaded scene.
pub fn render_plate_thumbnails(content: &PreviewContent) -> Result<PlateThumbnails> {
    let mut ctx = HeadlessContext::new(content)?;
    let iso_rgba = ctx.render_rgba(ViewPreset::Iso, 512, 512)?;
    let small_rgba = resize_rgba_box(&iso_rgba, 512, 512, 128, 128);
    let top_rgba = ctx.render_rgba(ViewPreset::Top, 512, 512)?;
    Ok(PlateThumbnails {
        plate_512: encode_rgba_png(512, 512, &iso_rgba)?,
        plate_128: encode_rgba_png(128, 128, &small_rgba)?,
        top_512: encode_rgba_png(512, 512, &top_rgba)?,
        iso_rgba_512: iso_rgba,
        top_rgba_512: top_rgba,
    })
}

struct HeadlessContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    mesh_shader: ash::ext::mesh_shader::Device,
    msaa: vk::SampleCountFlags,
    allocator: ManuallyDrop<Allocator>,
    cmd_pool: vk::CommandPool,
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
    scene: Option<GpuScene>,
    cage_buf: Option<GpuBuffer>,
    cage_verts: u32,
    scene_ubo: Option<GpuBuffer>,
    bounds: Bounds,
    state: SceneState,
}

impl HeadlessContext {
    fn new(content: &PreviewContent) -> Result<Self> {
        let entry = ash::Entry::linked();
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"atom_slicer_headless")
            .api_version(vk::API_VERSION_1_3);
        let avail_inst_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let mut inst_exts = Vec::new();
        let mut inst_flags = vk::InstanceCreateFlags::empty();
        if avail_inst_exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_enumeration::NAME))
        {
            inst_exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
            inst_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(&inst_exts)
                    .flags(inst_flags),
                None,
            )
        }
        .context("create headless Vulkan 1.3 instance")?;

        let (physical, queue_family, msaa) = pick_headless_device(&instance)?;
        let device = create_logical_device(&instance, physical, queue_family, false)?;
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
            .context("create headless Vulkan allocator")?,
        );

        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .context("create headless command pool")?;

        let color_fmt = vk::Format::R8G8B8A8_SRGB;
        let depth_fmt = vk::Format::D32_SFLOAT;
        let (backdrop_layout, backdrop_pipeline) =
            create_backdrop_pipeline(&device, color_fmt, depth_fmt, msaa)?;
        let (plate_layout, plate_pipeline) =
            create_plate_pipeline(&device, color_fmt, depth_fmt, msaa)?;
        let (meshlet_layout, meshlet_pipeline) =
            create_meshlet_pipeline(&device, color_fmt, depth_fmt, msaa)?;
        let (capsule_layout, capsule_pipeline) =
            create_capsule_pipeline(&device, color_fmt, depth_fmt, msaa)?;
        let (line_layout, line_pipeline, gizmo_pipeline) =
            create_line_pipelines(&device, color_fmt, depth_fmt, msaa)?;

        let scene = upload_scene(&device, queue, cmd_pool, &mut allocator, content)?;
        let cage_data = build_p1s_cage_vertices();
        let cage_verts = cage_data.len() as u32;
        let cage_buf = upload_device_buffer(
            &device,
            queue,
            cmd_pool,
            &mut allocator,
            bytemuck::cast_slice(&cage_data),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            "headless-cage",
        )?;
        let scene_ubo = create_host_bda_buffer(
            &device,
            &mut allocator,
            size_of::<GpuSceneUniform>() as vk::DeviceSize,
            "headless-ubo",
        )?;

        let (bounds, center_on_plate, toolpath_color, active_layer) = match content {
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

        let state = SceneState {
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
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            mesh_shader,
            msaa,
            allocator,
            cmd_pool,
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
            scene: Some(scene),
            cage_buf: Some(cage_buf),
            cage_verts,
            scene_ubo: Some(scene_ubo),
            bounds,
            state,
        })
    }

    fn render_rgba(&mut self, preset: ViewPreset, width: u32, height: u32) -> Result<Vec<u8>> {
        let extent = vk::Extent2D { width, height };
        let color_fmt = vk::Format::R8G8B8A8_SRGB;
        let depth_fmt = vk::Format::D32_SFLOAT;

        let resolve_img = create_gpu_image(
            &self.device,
            &mut self.allocator,
            extent,
            color_fmt,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
            "headless-resolve",
        )?;
        let msaa_img = if self.msaa != vk::SampleCountFlags::TYPE_1 {
            Some(create_gpu_image(
                &self.device,
                &mut self.allocator,
                extent,
                color_fmt,
                self.msaa,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
                "headless-msaa",
            )?)
        } else {
            None
        };
        let depth_img = create_gpu_image(
            &self.device,
            &mut self.allocator,
            extent,
            depth_fmt,
            self.msaa,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            "headless-depth",
        )?;

        let readback_size = (u64::from(width) * u64::from(height) * 4) as vk::DeviceSize;
        let readback_buf = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(readback_size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
        }?;
        let reqs = unsafe { self.device.get_buffer_memory_requirements(readback_buf) };
        let readback_alloc = self.allocator.allocate(&AllocationCreateDesc {
            name: "headless-readback",
            requirements: reqs,
            location: MemoryLocation::GpuToCpu,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        unsafe {
            self.device.bind_buffer_memory(
                readback_buf,
                readback_alloc.memory(),
                readback_alloc.offset(),
            )?;
        }

        let camera = OrbitCamera::frame_bounds(self.bounds, preset);
        let ubo = build_scene_uniform(self.scene.as_ref(), &camera, &self.state, extent);
        let ubo_buf = self.scene_ubo.as_mut().expect("scene ubo");
        let ubo_bda = ubo_buf.bda;
        ubo_buf
            .allocation
            .as_mut()
            .expect("ubo alloc")
            .mapped_slice_mut()
            .expect("mapped ubo")[..size_of::<GpuSceneUniform>()]
            .copy_from_slice(bytemuck::bytes_of(&ubo));

        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };

        let result = (|| -> Result<Vec<u8>> {
            unsafe {
                self.device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;

                let mut pre = vec![
                    image_barrier(
                        resolve_img.raw,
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
                if let Some(msaa) = &msaa_img {
                    pre.push(image_barrier(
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
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre),
                );

                let color_attachment = if let Some(msaa) = &msaa_img {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(msaa.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(resolve_img.view)
                        .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::DONT_CARE)
                } else {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(resolve_img.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                };
                let color_attachments = [color_attachment];
                let depth_attachment = vk::RenderingAttachmentInfo::default()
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

                self.device.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent,
                        })
                        .layer_count(1)
                        .color_attachments(&color_attachments)
                        .depth_attachment(&depth_attachment),
                );

                self.device.cmd_set_viewport(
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
                self.device.cmd_set_scissor(
                    cmd,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent,
                    }],
                );

                // 1. Studio backdrop
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.backdrop_pipeline,
                );
                self.device.cmd_draw(cmd, 3, 1, 0, 0);

                // 2. P1S build plate
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.plate_pipeline,
                );
                let plate_push = PlatePush {
                    scene_bda: ubo_bda,
                    plate_size: P1S_BUILD_VOLUME.x,
                    z_offset: -0.06,
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.plate_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&plate_push),
                );
                self.device.cmd_draw(cmd, 6, 1, 0, 0);

                // 3. P1S build cage wireframe
                if let Some(cage) = &self.cage_buf {
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.line_pipeline,
                    );
                    let lp = LinePush {
                        view_proj: ubo.view_proj,
                        offset_cut: [0.0, 0.0, 0.0, 1e9],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.line_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&lp),
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[cage.raw], &[0]);
                    self.device.cmd_draw(cmd, self.cage_verts, 1, 0, 0);
                }

                // 4. Primary scene (meshlets or toolpath capsules)
                match self.scene.as_ref() {
                    Some(GpuScene::Mesh {
                        meshlets,
                        vertices,
                        meshlet_verts,
                        meshlet_tris,
                        meshlet_count,
                        ..
                    }) if *meshlet_count > 0 => {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.meshlet_pipeline,
                        );
                        let push = MeshletPush {
                            scene_bda: ubo_bda,
                            meshlets_bda: meshlets.bda,
                            vertices_bda: vertices.bda,
                            meshlet_verts_bda: meshlet_verts.bda,
                            meshlet_tris_bda: meshlet_tris.bda,
                            meshlet_count: *meshlet_count,
                            _pad: 0,
                        };
                        self.device.cmd_push_constants(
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
                    }
                    Some(GpuScene::Toolpath {
                        clusters: Some(clusters),
                        segments: Some(segments),
                        cluster_count,
                        ..
                    }) if *cluster_count > 0 => {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.capsule_pipeline,
                        );
                        let push = CapsulePush {
                            scene_bda: ubo_bda,
                            clusters_bda: clusters.bda,
                            segments_bda: segments.bda,
                            cluster_count: *cluster_count,
                            _pad: 0,
                        };
                        self.device.cmd_push_constants(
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
                    _ => {}
                }

                self.device.cmd_end_rendering(cmd);

                let to_src = [image_barrier(
                    resolve_img.raw,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_src),
                );
                self.device.cmd_copy_image_to_buffer(
                    cmd,
                    resolve_img.raw,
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
                            width,
                            height,
                            depth: 1,
                        })],
                );
                self.device.end_command_buffer(cmd)?;

                let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                self.device.queue_submit2(
                    self.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cmd_info)],
                    vk::Fence::null(),
                )?;
                self.device.queue_wait_idle(self.queue)?;
            }

            let slice = readback_alloc
                .mapped_slice()
                .context("headless readback buffer not host-mapped")?;
            Ok(slice[..readback_size as usize].to_vec())
        })();

        unsafe {
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
            self.device.destroy_buffer(readback_buf, None);
        }
        let _ = self.allocator.free(readback_alloc);
        if let Some(img) = msaa_img {
            img.destroy(&self.device, &mut self.allocator);
        }
        resolve_img.destroy(&self.device, &mut self.allocator);
        depth_img.destroy(&self.device, &mut self.allocator);

        result
    }
}

impl Drop for HeadlessContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(scene) = self.scene.take() {
                scene.destroy(&self.device, &mut self.allocator);
            }
            if let Some(cage) = self.cage_buf.take() {
                cage.destroy(&self.device, &mut self.allocator);
            }
            if let Some(ubo) = self.scene_ubo.take() {
                ubo.destroy(&self.device, &mut self.allocator);
            }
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
            self.device.destroy_command_pool(self.cmd_pool, None);
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pick_headless_device(
    instance: &ash::Instance,
) -> Result<(vk::PhysicalDevice, u32, vk::SampleCountFlags)> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    let mut best: Option<(u32, vk::PhysicalDevice, u32, vk::SampleCountFlags)> = None;

    for physical in devices {
        let props = unsafe { instance.get_physical_device_properties(physical) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let exts = unsafe { instance.enumerate_device_extension_properties(physical)? };
        if !exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::mesh_shader::NAME))
        {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let Some(family) = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32)
        else {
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
        .context("no Vulkan 1.3 device with VK_EXT_mesh_shader found for headless rendering")
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;

    use format::Toolpath;
    use geom::{Mesh, MeshFormat, Vec3};

    use super::*;

    fn unit_cube_mesh() -> Mesh {
        let p = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(30.0, 0.0, 0.0),
            Vec3::new(30.0, 30.0, 0.0),
            Vec3::new(0.0, 30.0, 0.0),
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(30.0, 0.0, 30.0),
            Vec3::new(30.0, 30.0, 30.0),
            Vec3::new(0.0, 30.0, 30.0),
        ];
        let tris = [
            [p[0], p[2], p[1]],
            [p[0], p[3], p[2]],
            [p[4], p[5], p[6]],
            [p[4], p[6], p[7]],
            [p[0], p[1], p[5]],
            [p[0], p[5], p[4]],
            [p[2], p[3], p[7]],
            [p[2], p[7], p[6]],
            [p[1], p[2], p[6]],
            [p[1], p[6], p[5]],
            [p[3], p[0], p[4]],
            [p[3], p[4], p[7]],
        ];
        Mesh::from_triangles(&tris, MeshFormat::BinaryStl, None, 0).unwrap()
    }

    #[test]
    fn renders_mesh_and_toolpath_thumbnails_offscreen_to_png() {
        let mesh_content = PreviewContent::Mesh(Box::new(unit_cube_mesh()));
        let png = match render_offscreen_png(&mesh_content, ViewPreset::Iso, 256, 256) {
            Ok(bytes) => bytes,
            Err(err) if format!("{err:#}").contains("VK_EXT_mesh_shader") => return,
            Err(err) => panic!("unexpected headless render failure: {err:#}"),
        };
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(
            png.len() > 2_000,
            "mesh PNG unexpectedly small: {}",
            png.len()
        );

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
        let thumbs = render_plate_thumbnails(&PreviewContent::Toolpath(Box::new(tp))).unwrap();
        assert!(thumbs.plate_512.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(thumbs.plate_128.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(thumbs.top_512.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(thumbs.plate_512.len() > thumbs.plate_128.len());
    }
}
