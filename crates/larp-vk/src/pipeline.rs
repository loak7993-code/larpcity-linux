//! Shader modules, pipeline layouts and pipelines.
//!
//! The D3D12 host compiles DXIL through `CreateGraphicsPipelineState` and
//! `CreateComputePipelineState`. Here the shaders are SPIR-V and the
//! pipelines are `VkGraphicsPipeline`/`VkComputePipeline` with dynamic
//! rendering (no `VkRenderPass`) and dynamic viewport/scissor, sharing one
//! `VkPipelineCache` on the device.

use std::ffi::CString;

use ash::vk;

use crate::device::Device;
use crate::Result;

/// A compiled shader.
pub struct ShaderModule {
    device: Device,
    module: vk::ShaderModule,
}

impl ShaderModule {
    /// Makes a module from SPIR-V words.
    pub fn from_words(device: &Device, words: &[u32]) -> Result<Self> {
        anyhow::ensure!(!words.is_empty(), "empty SPIR-V");
        anyhow::ensure!(
            words[0] == 0x0723_0203,
            "not SPIR-V: first word {:#x}",
            words[0]
        );
        let create_info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: the device is alive and the code outlives the call.
        let module = unsafe { device.raw().create_shader_module(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating a shader module: {error}"))?;
        Ok(Self {
            device: device.clone(),
            module,
        })
    }

    /// Makes a module from SPIR-V bytes (little-endian words).
    pub fn from_bytes(device: &Device, bytes: &[u8]) -> Result<Self> {
        anyhow::ensure!(bytes.len() % 4 == 0, "SPIR-V length is not a multiple of 4");
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Self::from_words(device, &words)
    }

    pub fn handle(&self) -> vk::ShaderModule {
        self.module
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; nothing is using the module:
        // pipelines copy it at creation.
        unsafe { self.device.raw().destroy_shader_module(self.module, None) };
    }
}

/// A shader stage: a module and its entry point.
pub struct Stage {
    pub module: ShaderModule,
    pub entry: CString,
}

impl Stage {
    pub fn new(module: ShaderModule, entry: &str) -> Self {
        Self {
            module,
            entry: CString::new(entry).unwrap_or_default(),
        }
    }

    pub fn from_words(device: &Device, words: &[u32], entry: &str) -> Result<Self> {
        Ok(Self::new(ShaderModule::from_words(device, words)?, entry))
    }

    pub fn from_bytes(device: &Device, bytes: &[u8], entry: &str) -> Result<Self> {
        Ok(Self::new(ShaderModule::from_bytes(device, bytes)?, entry))
    }
}

struct PipelineLayoutInner {
    device: Device,
    layout: vk::PipelineLayout,
}

/// A pipeline layout: descriptor sets and push constants, shared by
/// reference count so a pipeline can outlive the builder's copy.
#[derive(Clone)]
pub struct PipelineLayout {
    inner: std::sync::Arc<PipelineLayoutInner>,
}

impl PipelineLayout {
    pub fn handle(&self) -> vk::PipelineLayout {
        self.inner.layout
    }
}

impl Drop for PipelineLayoutInner {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; every pipeline made with this
        // layout holds a clone, so none is alive here.
        unsafe { self.device.raw().destroy_pipeline_layout(self.layout, None) };
    }
}

/// Builds a [`PipelineLayout`].
#[derive(Default)]
pub struct PipelineLayoutBuilder {
    sets: Vec<vk::DescriptorSetLayout>,
    push: Vec<vk::PushConstantRange>,
}

impl PipelineLayoutBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_layout(mut self, layout: vk::DescriptorSetLayout) -> Self {
        self.sets.push(layout);
        self
    }

    pub fn push_constants(mut self, stages: vk::ShaderStageFlags, offset: u32, size: u32) -> Self {
        self.push.push(
            vk::PushConstantRange::default()
                .stage_flags(stages)
                .offset(offset)
                .size(size),
        );
        self
    }

    pub fn build(self, device: &Device) -> Result<PipelineLayout> {
        // A layout that push descriptors are written through must say so:
        // VK_PIPELINE_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR (0x1), which
        // ash 0.38 does not name.
        let flags = if device.features().push_descriptor {
            vk::PipelineLayoutCreateFlags::from_raw(0x1)
        } else {
            vk::PipelineLayoutCreateFlags::empty()
        };
        let info = vk::PipelineLayoutCreateInfo::default()
            .flags(flags)
            .set_layouts(&self.sets)
            .push_constant_ranges(&self.push);
        // SAFETY: the device is alive and the info borrows locals.
        let layout = unsafe { device.raw().create_pipeline_layout(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a pipeline layout: {error}"))?;
        Ok(PipelineLayout {
            inner: std::sync::Arc::new(PipelineLayoutInner {
                device: device.clone(),
                layout,
            }),
        })
    }
}

/// A graphics pipeline.
pub struct GraphicsPipeline {
    device: Device,
    #[allow(dead_code)]
    layout: PipelineLayout,
    pipeline: vk::Pipeline,
}

impl GraphicsPipeline {
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }
}

impl Drop for GraphicsPipeline {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive and the pipeline is not in
        // flight: command lists hold a device clone and the caller only
        // drops the pipeline after its submissions complete.
        unsafe { self.device.raw().destroy_pipeline(self.pipeline, None) };
    }
}

/// A compute pipeline.
pub struct ComputePipeline {
    device: Device,
    #[allow(dead_code)]
    layout: PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ComputePipeline {
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        // SAFETY: as for graphics pipelines.
        unsafe { self.device.raw().destroy_pipeline(self.pipeline, None) };
    }
}

/// One color blend attachment.
#[derive(Clone, Copy, Debug)]
pub struct BlendTarget {
    pub format: vk::Format,
    pub blend: vk::PipelineColorBlendAttachmentState,
}

impl BlendTarget {
    /// Opaque, with the console's usual write mask.
    pub fn opaque(format: vk::Format) -> Self {
        Self {
            format,
            blend: vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        }
    }

    /// The D3D12 blend description as one Vulkan attachment.
    pub fn with_blend(format: vk::Format, blend: vk::PipelineColorBlendAttachmentState) -> Self {
        Self { format, blend }
    }
}

/// Builds a graphics pipeline with dynamic rendering and dynamic
/// viewport/scissor.
pub struct GraphicsPipelineBuilder {
    vertex: Option<Stage>,
    fragment: Option<Stage>,
    geometry: Option<Stage>,
    vertex_bindings: Vec<vk::VertexInputBindingDescription>,
    vertex_attributes: Vec<vk::VertexInputAttributeDescription>,
    topology: vk::PrimitiveTopology,
    primitive_restart: bool,
    cull: vk::CullModeFlags,
    front_face: vk::FrontFace,
    polygon_mode: vk::PolygonMode,
    line_width: f32,
    depth_test: bool,
    depth_write: bool,
    depth_compare: vk::CompareOp,
    depth_clamp: bool,
    depth_bounds: bool,
    samples: vk::SampleCountFlags,
    targets: Vec<BlendTarget>,
    depth_format: vk::Format,
    layout: Option<PipelineLayout>,
    patch_control_points: u32,
}

impl Default for GraphicsPipelineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphicsPipelineBuilder {
    pub fn new() -> Self {
        Self {
            vertex: None,
            fragment: None,
            geometry: None,
            vertex_bindings: Vec::new(),
            vertex_attributes: Vec::new(),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            primitive_restart: false,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            polygon_mode: vk::PolygonMode::FILL,
            line_width: 1.0,
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::ALWAYS,
            depth_clamp: false,
            depth_bounds: false,
            samples: vk::SampleCountFlags::TYPE_1,
            targets: Vec::new(),
            depth_format: vk::Format::UNDEFINED,
            layout: None,
            patch_control_points: 0,
        }
    }

    pub fn vertex(mut self, stage: Stage) -> Self {
        self.vertex = Some(stage);
        self
    }

    pub fn fragment(mut self, stage: Stage) -> Self {
        self.fragment = Some(stage);
        self
    }

    pub fn geometry(mut self, stage: Stage) -> Self {
        self.geometry = Some(stage);
        self
    }

    pub fn vertex_binding(mut self, binding: vk::VertexInputBindingDescription) -> Self {
        self.vertex_bindings.push(binding);
        self
    }

    pub fn vertex_attribute(mut self, attribute: vk::VertexInputAttributeDescription) -> Self {
        self.vertex_attributes.push(attribute);
        self
    }

    pub fn topology(mut self, topology: vk::PrimitiveTopology) -> Self {
        self.topology = topology;
        self
    }

    pub fn primitive_restart(mut self, enable: bool) -> Self {
        self.primitive_restart = enable;
        self
    }

    pub fn cull(mut self, cull: vk::CullModeFlags) -> Self {
        self.cull = cull;
        self
    }

    pub fn front_face(mut self, front_face: vk::FrontFace) -> Self {
        self.front_face = front_face;
        self
    }

    pub fn polygon_mode(mut self, mode: vk::PolygonMode) -> Self {
        self.polygon_mode = mode;
        self
    }

    pub fn depth(mut self, test: bool, write: bool, compare: vk::CompareOp) -> Self {
        self.depth_test = test;
        self.depth_write = write;
        self.depth_compare = compare;
        self
    }

    pub fn depth_clamp(mut self, enable: bool) -> Self {
        self.depth_clamp = enable;
        self
    }

    pub fn depth_bounds(mut self, enable: bool) -> Self {
        self.depth_bounds = enable;
        self
    }

    pub fn samples(mut self, samples: vk::SampleCountFlags) -> Self {
        self.samples = samples;
        self
    }

    pub fn color_target(mut self, target: BlendTarget) -> Self {
        self.targets.push(target);
        self
    }

    pub fn depth_format(mut self, format: vk::Format) -> Self {
        self.depth_format = format;
        self
    }

    pub fn layout(mut self, layout: PipelineLayout) -> Self {
        self.layout = Some(layout);
        self
    }

    pub fn patch_control_points(mut self, points: u32) -> Self {
        self.patch_control_points = points;
        self
    }

    /// Compiles the pipeline, using the device's shared cache.
    pub fn build(self, device: &Device) -> Result<GraphicsPipeline> {
        let vertex = self
            .vertex
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a graphics pipeline needs a vertex stage"))?;
        let layout = self
            .layout
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a graphics pipeline needs a layout"))?;

        let mut stages = vec![
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vertex.module.handle())
                .name(&vertex.entry),
        ];
        if let Some(fragment) = &self.fragment {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment.module.handle())
                    .name(&fragment.entry),
            );
        }
        if let Some(geometry) = &self.geometry {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(geometry.module.handle())
                    .name(&geometry.entry),
            );
        }

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&self.vertex_bindings)
            .vertex_attribute_descriptions(&self.vertex_attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(self.topology)
            .primitive_restart_enable(self.primitive_restart);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(self.cull)
            .front_face(self.front_face)
            .polygon_mode(self.polygon_mode)
            .line_width(self.line_width)
            .depth_clamp_enable(self.depth_clamp)
            .depth_bias_enable(false);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(self.samples);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(self.depth_test)
            .depth_write_enable(self.depth_write)
            .depth_compare_op(self.depth_compare)
            .depth_bounds_test_enable(self.depth_bounds);
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> =
            self.targets.iter().map(|target| target.blend).collect();
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&blend_attachments);
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BOUNDS,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&dynamic_states);
        let tessellation = (self.patch_control_points > 0).then(|| {
            vk::PipelineTessellationStateCreateInfo::default()
                .patch_control_points(self.patch_control_points)
        });

        let color_formats: Vec<vk::Format> =
            self.targets.iter().map(|target| target.format).collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(self.depth_format);

        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout.handle())
            .push_next(&mut rendering);
        if let Some(tessellation) = &tessellation {
            info = info.tessellation_state(tessellation);
        }
        // SAFETY: the create info borrows locals that outlive the call; the
        // cache belongs to this device.
        let pipeline = unsafe {
            device.raw().create_graphics_pipelines(
                device.pipeline_cache(),
                std::slice::from_ref(&info),
                None,
            )
        }
        .map_err(|(_, error)| anyhow::anyhow!("creating a graphics pipeline: {error}"))?;
        Ok(GraphicsPipeline {
            device: device.clone(),
            layout: self.layout.expect("checked above"),
            pipeline: pipeline[0],
        })
    }
}

/// Builds a compute pipeline.
pub struct ComputePipelineBuilder {
    stage: Option<Stage>,
    layout: Option<PipelineLayout>,
}

impl Default for ComputePipelineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputePipelineBuilder {
    pub fn new() -> Self {
        Self {
            stage: None,
            layout: None,
        }
    }

    pub fn stage(mut self, stage: Stage) -> Self {
        self.stage = Some(stage);
        self
    }

    pub fn layout(mut self, layout: PipelineLayout) -> Self {
        self.layout = Some(layout);
        self
    }

    pub fn build(self, device: &Device) -> Result<ComputePipeline> {
        let stage = self
            .stage
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a compute pipeline needs a stage"))?;
        let layout = self
            .layout
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a compute pipeline needs a layout"))?;
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(stage.module.handle())
            .name(&stage.entry);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout.handle());
        // SAFETY: the create info borrows locals; the cache is this
        // device's.
        let pipeline = unsafe {
            device
                .raw()
                .create_compute_pipelines(device.pipeline_cache(), &[info], None)
        }
        .map_err(|(_, error)| anyhow::anyhow!("creating a compute pipeline: {error}"))?;
        Ok(ComputePipeline {
            device: device.clone(),
            layout: self.layout.expect("checked above"),
            pipeline: pipeline[0],
        })
    }
}

/// Reads pipeline cache data saved by [`save_pipeline_cache`].
///
/// A missing file is `None`, the first run's state; any other error is
/// returned.
pub fn load_pipeline_cache(path: impl AsRef<std::path::Path>) -> Result<Option<Vec<u8>>> {
    let path = path.as_ref();
    match std::fs::read(path) {
        Ok(data) => Ok(Some(data)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(anyhow::anyhow!(
            "reading the pipeline cache {}: {error}",
            path.display()
        )),
    }
}

/// Saves the device's pipeline cache to `path`, for the next run's
/// [`crate::device::DeviceOptions::pipeline_cache`].
///
/// The file is written beside the target and renamed into place, so a crash
/// never leaves a torn cache behind; the directory must exist.
pub fn save_pipeline_cache(device: &Device, path: impl AsRef<std::path::Path>) -> Result<()> {
    let path = path.as_ref();
    let data = device.pipeline_cache_data()?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&temporary, &data).map_err(|error| {
        anyhow::anyhow!(
            "writing the pipeline cache {}: {error}",
            temporary.display()
        )
    })?;
    std::fs::rename(&temporary, path).map_err(|error| {
        anyhow::anyhow!("moving the pipeline cache to {}: {error}", path.display())
    })
}
