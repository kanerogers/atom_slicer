use anyhow::{Context, Result, bail};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuSceneUniform {
    pub(crate) view_proj: [f32; 16],
    pub(crate) frustum: [[f32; 4]; 6],
    pub(crate) eye: [f32; 4],
    pub(crate) offset_cut: [f32; 4],
    pub(crate) bounds_z: [f32; 4],
    pub(crate) footprint_xy: [f32; 4],
    pub(crate) mode_flags: [u32; 4],
    pub(crate) toolpath_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct GpuVertex {
    pub(crate) pos: [f32; 3],
    pub(crate) normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuMeshlet {
    pub(crate) vertex_offset: u32,
    pub(crate) triangle_offset: u32,
    pub(crate) vertex_count: u32,
    pub(crate) triangle_count: u32,
    pub(crate) center: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) cone_axis: [f32; 3],
    pub(crate) cone_cutoff: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuSegment {
    pub(crate) a: [f32; 3],
    pub(crate) b: [f32; 3],
    pub(crate) layer: u32,
    pub(crate) packed_feat_width: u32,
    pub(crate) feedrate: f32,
    pub(crate) height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuSegCluster {
    pub(crate) seg_offset: u32,
    pub(crate) seg_count: u32,
    pub(crate) min_layer: u32,
    pub(crate) max_layer: u32,
    pub(crate) center: [f32; 3],
    pub(crate) radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LineVertex {
    pub(crate) pos: [f32; 3],
    pub(crate) color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PlatePush {
    pub(crate) scene_bda: u64,
    pub(crate) plate_size: f32,
    pub(crate) z_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MeshletPush {
    pub(crate) scene_bda: u64,
    pub(crate) meshlets_bda: u64,
    pub(crate) vertices_bda: u64,
    pub(crate) meshlet_verts_bda: u64,
    pub(crate) meshlet_tris_bda: u64,
    pub(crate) meshlet_count: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CapsulePush {
    pub(crate) scene_bda: u64,
    pub(crate) clusters_bda: u64,
    pub(crate) segments_bda: u64,
    pub(crate) cluster_count: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct LinePush {
    pub(crate) view_proj: [f32; 16],
    pub(crate) offset_cut: [f32; 4],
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

pub(crate) struct GpuBuffer {
    pub(crate) raw: vk::Buffer,
    pub(crate) bda: u64,
    pub(crate) allocation: Option<Allocation>,
}

impl GpuBuffer {
    pub(crate) fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe { device.destroy_buffer(self.raw, None) };
        if let Some(alloc) = self.allocation.take() {
            let _ = allocator.free(alloc);
        }
    }
}

pub(crate) struct GpuImage {
    pub(crate) raw: vk::Image,
    pub(crate) view: vk::ImageView,
    pub(crate) allocation: Option<Allocation>,
}

impl GpuImage {
    pub(crate) fn destroy(mut self, device: &ash::Device, allocator: &mut Allocator) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.raw, None);
        }
        if let Some(alloc) = self.allocation.take() {
            let _ = allocator.free(alloc);
        }
    }
}

pub(crate) fn create_logical_device(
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
    let avail_exts =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    if avail_exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::portability_subset::NAME))
    {
        device_exts.push(ash::khr::portability_subset::NAME.as_ptr());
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_gpu_image(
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

pub(crate) fn create_host_bda_buffer(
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

pub(crate) fn upload_device_buffer(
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

pub(crate) fn create_backdrop_pipeline(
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

pub(crate) fn create_plate_pipeline(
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

pub(crate) fn create_meshlet_pipeline(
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

pub(crate) fn create_capsule_pipeline(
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

pub(crate) fn create_line_pipelines(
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
pub(crate) fn image_barrier(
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

#[cfg(test)]
mod tests {
    use super::shaders;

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
}
