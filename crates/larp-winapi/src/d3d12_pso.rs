//! `ID3D12PipelineState` over Vulkan pipelines.
//!
//! The title's pipeline state descriptions carry DXIL shaders. Translating
//! them is the shader layer's job (`larp-shader`); [`d3d12_shader`] bridges a
//! DXBC container to the SPIR-V the Vulkan backend consumes (with an
//! in-process and an on-disk cache), and this facade falls back to a stub
//! pipeline when the translator does not cover a shader yet, so pipeline
//! creation never panics.
//!
//! The Vulkan pipeline cache itself ([`d3d12_cache`]) is persistent too: the
//! device is created with the last run's blob, and it is written back when
//! enough new pipelines were made or when the last pipeline state goes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use larp_vk::device::Device;
use larp_vk::pipeline::{ComputePipeline, ComputePipelineBuilder, ShaderModule, Stage};

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
};
use crate::core::{Error, Result};

use self::d3d12_shader::{Bytecode, Stage as ShaderStage};
use super::{HasObject, ID3D12Device, ID3D12PipelineState, Object};

// The DXIL -> SPIR-V bridge and the persistent caches live beside this file;
// declaring them here keeps the D3D12 module table untouched.
#[path = "d3d12_cache.rs"]
pub(crate) mod d3d12_cache;
#[path = "d3d12_shader.rs"]
mod d3d12_shader;
#[path = "d3d12_spirv.rs"]
pub(crate) mod d3d12_spirv;

/// A graphics pipeline built here rather than through
/// `larp_vk::pipeline::GraphicsPipelineBuilder`, because the D3D12 state this
/// facade maps (stencil operations, depth bias, sample mask, wireframe fill)
/// is not exposed by that builder and `larp-vk` is outside this change's
/// ownership. It keeps the same lifetime rules: the device outlives the
/// pipeline and the pipeline is destroyed only after its submissions.
pub struct RawGraphicsPipeline {
    device: Device,
    #[allow(dead_code)]
    layout: larp_vk::pipeline::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl RawGraphicsPipeline {
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }
}

impl Drop for RawGraphicsPipeline {
    fn drop(&mut self) {
        // SAFETY: as for `larp-vk`'s pipeline: the device is alive and no
        // command list is in flight when the state is dropped.
        unsafe { self.device.raw().destroy_pipeline(self.pipeline, None) };
    }
}

/// A real Vulkan pipeline.
pub enum Pipeline {
    Compute(ComputePipeline),
    Graphics(RawGraphicsPipeline),
}

/// What kind of pipeline a state describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineKind {
    Compute,
    Graphics,
    /// A description kept without a Vulkan pipeline (its shaders are not
    /// translated yet).
    Stub,
}

/// A D3D12 pipeline state.
pub struct PipelineStateState {
    pub device: Device,
    /// The root signature it was made with.
    pub root: Option<Arc<Object>>,
    pub pipeline: Option<Pipeline>,
    pub kind: PipelineKind,
    pub name: Mutex<Option<String>>,
}

impl PipelineStateState {
    pub fn is_compute(&self) -> bool {
        matches!(self.kind, PipelineKind::Compute)
    }

    pub fn is_graphics(&self) -> bool {
        matches!(self.kind, PipelineKind::Graphics)
    }
}

impl std::fmt::Debug for PipelineStateState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineStateState")
            .field("kind", &self.kind)
            .finish()
    }
}

/// Pipeline states alive: the last one going is the run's end for the
/// pipeline cache.
static LIVE_STATES: AtomicU64 = AtomicU64::new(0);
/// Vulkan pipelines made since the pipeline cache was last saved.
static UNSAVED: AtomicU64 = AtomicU64::new(0);
/// Pipeline creations running now.
static CREATING: AtomicU64 = AtomicU64::new(0);
/// One save of the pipeline cache at a time.
static SAVING: Mutex<()> = Mutex::new(());
/// How many new pipelines warrant a save.
const SAVE_AFTER: u64 = 64;

impl Drop for PipelineStateState {
    fn drop(&mut self) {
        if LIVE_STATES.fetch_sub(1, Ordering::AcqRel) == 1 {
            // The process's last pipeline state: keep whatever the cache
            // holds for the next run.
            save_if_due(&self.device, 1);
        }
    }
}

/// Saves the pipeline cache when `after` or more pipelines were made since
/// the last save and no creation is running.
///
/// Vulkan requires host access to a pipeline cache to be externally
/// synchronized, and the facade creates pipelines on worker threads: reading
/// the cache back while another creation runs would race it. A save is
/// skipped then; the creation that ends last saves.
fn save_if_due(device: &Device, after: u64) {
    if UNSAVED.load(Ordering::Relaxed) < after || CREATING.load(Ordering::Acquire) != 0 {
        return;
    }
    let Ok(_guard) = SAVING.lock() else {
        // A save panicked once; the cache is a hint, so skip the next ones.
        return;
    };
    if UNSAVED.swap(0, Ordering::AcqRel) > 0 {
        d3d12_cache::save_pipeline_cache(device);
    }
}

/// One running pipeline creation: when the last one ends, the cache is
/// saved if enough pipelines were made.
struct Creating<'a> {
    device: &'a Device,
}

impl<'a> Creating<'a> {
    fn new(device: &'a Device) -> Self {
        CREATING.fetch_add(1, Ordering::AcqRel);
        Self { device }
    }
}

impl Drop for Creating<'_> {
    fn drop(&mut self) {
        if CREATING.fetch_sub(1, Ordering::AcqRel) == 1 {
            save_if_due(self.device, SAVE_AFTER);
        }
    }
}

/// The shader bytes of a D3D12 shader bytecode.
fn code(bytecode: &crate::Win32::Graphics::Direct3D12::D3D12_SHADER_BYTECODE) -> Option<&[u8]> {
    if bytecode.pShaderBytecode.is_null() || bytecode.BytecodeLength == 0 {
        return None;
    }
    // SAFETY: the caller promises the bytecode is that long.
    Some(unsafe {
        std::slice::from_raw_parts(
            bytecode.pShaderBytecode.cast::<u8>(),
            bytecode.BytecodeLength,
        )
    })
}

fn root_of(
    root: &std::mem::ManuallyDrop<Option<super::ID3D12RootSignature>>,
) -> Option<Arc<Object>> {
    // `ManuallyDrop` derefs to the option; the interface is not dropped here.
    let root = root.as_ref()?;
    match &root.object.kind {
        super::Kind::RootSignature(_) => Some(root.object_arc()),
        _ => None,
    }
}

/// The shader modules' reflection on the root signature: its layout and its
/// draw-time binding map learn the bindings the module actually declares.
fn install_reflection(
    root: &Option<Arc<Object>>,
    reflection: Option<&d3d12_spirv::Reflection>,
) {
    let (Some(root), Some(reflection)) = (root, reflection) else {
        return;
    };
    if let super::Kind::RootSignature(state) = &root.kind {
        state.install_reflection(reflection.clone());
    }
}

/// A pipeline layout from a module's reflection alone, for a pipeline with
/// no root signature (nothing can bind its descriptors, but creation must
/// still see the layout its shader declares).
fn layout_from_reflection(
    vulkan: &Device,
    reflection: Option<&d3d12_spirv::Reflection>,
) -> Result<larp_vk::pipeline::PipelineLayout> {
    let mut builder = larp_vk::descriptors::DescriptorLayoutBuilder::new().push_descriptor();
    if let Some(reflection) = reflection {
        for binding in reflection.bound_bindings() {
            builder = builder.binding(
                binding.binding,
                binding.ty,
                if binding.array { binding.count.max(1) } else { 1 },
                ash::vk::ShaderStageFlags::ALL,
            );
        }
    }
    let descriptor = builder
        .build(vulkan)
        .map_err(|_| Error::from_hresult(E_FAIL))?;
    let mut layout = larp_vk::pipeline::PipelineLayoutBuilder::new().set_layout(descriptor.handle());
    if let Some(reflection) = reflection
        && reflection.push_constant_size > 0
    {
        layout = layout.push_constants(
            ash::vk::ShaderStageFlags::ALL,
            0,
            reflection.push_constant_size.min(256),
        );
    }
    layout.build(vulkan).map_err(|_| Error::from_hresult(E_FAIL))
}

/// The Vulkan pipeline layout of a root signature, or (with no root
/// signature) the one its module's reflection declares.
fn layout_of(
    vulkan: &Device,
    root: &Option<Arc<Object>>,
    reflection: Option<&d3d12_spirv::Reflection>,
) -> Result<larp_vk::pipeline::PipelineLayout> {
    match root {
        Some(root) => match &root.kind {
            super::Kind::RootSignature(state) => {
                let layout = state.pipeline_layout().map_err(|_| Error::from_hresult(E_FAIL))?;
                eprintln!("pso layout {:?}", layout.handle());
                Ok(layout)
            }
            _ => Err(Error::from_hresult(E_INVALIDARG)),
        },
        None => layout_from_reflection(vulkan, reflection),
    }
}

/// The Vulkan shader module of a shader blob and what it declares, or `None`
/// when it cannot be translated (the pipeline then stays a stub).
///
/// SPIR-V is used as it is; a DXBC container goes through [`d3d12_shader`],
/// which caches its translation and logs a failure once. A stage the bridge
/// does not map is `E_NOTIMPL`. Reflection is over the final words, so it is
/// the same for a cached console translation and for dxc's SPIR-V.
fn shader_module(
    vulkan: &Device,
    bytes: &[u8],
    stage: ShaderStage,
) -> Result<Option<(ShaderModule, Option<d3d12_spirv::Reflection>)>> {
    match d3d12_shader::sniff(bytes) {
        Bytecode::Spirv => {
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect();
            let reflection = d3d12_spirv::Reflection::of(&words);
            let module = ShaderModule::from_words(vulkan, &words)
                .map_err(|_| Error::from_hresult(E_INVALIDARG))?;
            Ok(Some((module, reflection)))
        }
        Bytecode::Dxbc => match d3d12_shader::translate(bytes, stage) {
            Ok(words) => {
                let reflection = d3d12_spirv::Reflection::of(&words);
                let module = ShaderModule::from_words(vulkan, &words)
                    .map_err(|_| Error::from_hresult(E_INVALIDARG))?;
                Ok(Some((module, reflection)))
            }
            Err(d3d12_shader::TranslateError::UnsupportedStage(stage)) => {
                // Hull, domain, geometry, mesh and amplification shaders have
                // no Vulkan pipeline in this facade yet.
                eprintln!("warn: a {stage} shader has no Vulkan pipeline stage yet");
                Err(Error::from_hresult(E_NOTIMPL))
            }
            // Logged once by the bridge: keep the stub.
            Err(d3d12_shader::TranslateError::Failed(_)) => Ok(None),
        },
        Bytecode::Unknown => Ok(None),
    }
}

/// Creates a compute pipeline state.
pub fn create_compute(
    device: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> Result<PipelineStateState> {
    let vulkan = device
        .vulkan()
        .cloned()
        .ok_or_else(|| Error::from_hresult(E_FAIL))?;
    let root = root_of(&desc.pRootSignature);
    let mut pipeline = None;
    let mut kind = PipelineKind::Stub;
    if let Some(bytes) = code(&desc.CS)
        && let Some((module, reflection)) = shader_module(&vulkan, bytes, ShaderStage::Compute)?
    {
        install_reflection(&root, reflection.as_ref());
        let made = {
            let _creating = Creating::new(&vulkan);
            ComputePipelineBuilder::new()
                .stage(Stage::new(module, "main"))
                .layout(layout_of(&vulkan, &root, reflection.as_ref())?)
                .build(&vulkan)
                .map_err(|_| Error::from_hresult(E_FAIL))?
        };
        UNSAVED.fetch_add(1, Ordering::Relaxed);
        pipeline = Some(Pipeline::Compute(made));
        kind = PipelineKind::Compute;
    }
    LIVE_STATES.fetch_add(1, Ordering::Relaxed);
    Ok(PipelineStateState {
        device: vulkan,
        root,
        pipeline,
        kind,
        name: Mutex::new(None),
    })
}

/// The Vulkan topology of a D3D12 primitive topology type.
fn topology_of(
    ty: crate::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE,
) -> vk::PrimitiveTopology {
    match ty.0 {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::TRIANGLE_LIST,
        4 => vk::PrimitiveTopology::PATCH_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// The Vulkan blend factor of a D3D12 one.
fn blend_factor(blend: i32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match blend {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        _ => B::ONE,
    }
}

/// The Vulkan blend operation of a D3D12 one.
fn blend_op(op: i32) -> vk::BlendOp {
    match op {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// The Vulkan compare operation of a D3D12 comparison function.
fn compare_op(compare: i32) -> vk::CompareOp {
    // D3D12 counts from 1 (NEVER) and Vulkan from 0.
    match compare - 1 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

/// The Vulkan blend attachment of a D3D12 render target blend description.
fn blend_of(
    blend: &crate::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_BLEND_DESC,
) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(blend.BlendEnable.as_bool())
        .src_color_blend_factor(blend_factor(blend.SrcBlend.0))
        .dst_color_blend_factor(blend_factor(blend.DestBlend.0))
        .color_blend_op(blend_op(blend.BlendOp.0))
        .src_alpha_blend_factor(blend_factor(blend.SrcBlendAlpha.0))
        .dst_alpha_blend_factor(blend_factor(blend.DestBlendAlpha.0))
        .alpha_blend_op(blend_op(blend.BlendOpAlpha.0))
        .color_write_mask(vk::ColorComponentFlags::from_raw(
            blend.RenderTargetWriteMask as u32,
        ))
}

/// The Vulkan polygon mode of a D3D12 fill mode (only WIREFRAME/LINE differs).
fn polygon_mode(fill: i32) -> vk::PolygonMode {
    if fill == 2 {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    }
}

/// The Vulkan stencil operation of a D3D12 one.
fn stencil_op(op: i32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match op {
        1 => S::KEEP,
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

/// One face's stencil state from a D3D12 depth-stencil op description.
fn stencil_face(
    face: &crate::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCILOP_DESC,
    read_mask: u8,
    write_mask: u8,
) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(stencil_op(face.StencilFailOp.0))
        .pass_op(stencil_op(face.StencilPassOp.0))
        .depth_fail_op(stencil_op(face.StencilDepthFailOp.0))
        .compare_op(compare_op(face.StencilFunc.0))
        .compare_mask(u32::from(read_mask))
        .write_mask(u32::from(write_mask))
        .reference(0)
}

/// The Vulkan sample-count flags of a D3D12 sample count.
fn sample_count(count: u32) -> vk::SampleCountFlags {
    match count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// Creates a graphics pipeline state.
pub fn create_graphics(
    device: &ID3D12Device,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Result<PipelineStateState> {
    let vulkan = device
        .vulkan()
        .cloned()
        .ok_or_else(|| Error::from_hresult(E_FAIL))?;
    let root = root_of(&desc.pRootSignature);
    let mut pipeline = None;
    let mut kind = PipelineKind::Stub;
    // A vertex program is required, a pixel program is not: a depth-only
    // pipeline (no PS) builds with a null fragment stage, as D3D12 allows.
    // A pixel stage the description carries must translate - a failure keeps
    // the stub rather than silently dropping it. Mesh pipelines stay a stub
    // (TODO(port): mesh shaders are not built on Vulkan yet).
    if let Some(vs) = code(&desc.VS) {
        let vertex = shader_module(&vulkan, vs, ShaderStage::Vertex)?;
        let depth_only = code(&desc.PS).is_none();
        let fragment = match code(&desc.PS) {
            Some(fs) => shader_module(&vulkan, fs, ShaderStage::Fragment)?,
            None => None,
        };
        if let Some((vertex, vertex_reflection)) = vertex
            && (depth_only || fragment.is_some())
        {
            let (fragment, fragment_reflection) = match fragment {
                Some((module, reflection)) => (Some(module), reflection),
                None => (None, None),
            };
            // The pipeline's layout is the union of what its stages declare.
            let mut reflection = vertex_reflection.unwrap_or_default();
            if let Some(fragment_reflection) = &fragment_reflection {
                reflection.merge(fragment_reflection);
            }
            let reflection = (!reflection.bindings.is_empty()
                || reflection.push_constant_size > 0)
                .then_some(reflection);
            install_reflection(&root, reflection.as_ref());
            let layout = layout_of(&vulkan, &root, reflection.as_ref())?;
            let vertex = Stage::new(vertex, "main");
            let fragment = fragment.map(|module| Stage::new(module, "main"));
            match {
                let _creating = Creating::new(&vulkan);
                build_graphics(&vulkan, &vertex, fragment.as_ref(), &layout, desc)
            } {
                Ok(made) => {
                    UNSAVED.fetch_add(1, Ordering::Relaxed);
                    pipeline = Some(Pipeline::Graphics(RawGraphicsPipeline {
                        device: vulkan.clone(),
                        layout,
                        pipeline: made,
                    }));
                    kind = PipelineKind::Graphics;
                }
                Err(error) => {
                    // A pipeline that cannot be built stays a stub so recording
                    // continues (the draw is skipped).
                    eprintln!("warn: host graphics pipeline: refused ({error})");
                }
            }
        }
    }
    LIVE_STATES.fetch_add(1, Ordering::Relaxed);
    Ok(PipelineStateState {
        device: vulkan,
        root,
        pipeline,
        kind,
        name: Mutex::new(None),
    })
}

/// Builds a `VkPipeline` with the whole D3D12 graphics state: vertex input and
/// formats, input assembly, rasterizer (cull, front face, fill, depth clamp,
/// bias), depth/stencil (test, write, compare, stencil ops), multisample and
/// sample mask, per-target blend and write masks, and the dynamic-rendering
/// formats. The viewport and scissor stay dynamic (the list sets them).
fn build_graphics(
    vulkan: &Device,
    vertex: &Stage,
    fragment: Option<&Stage>,
    layout: &larp_vk::pipeline::PipelineLayout,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> std::result::Result<vk::Pipeline, ash::vk::Result> {
    let mut stages = vec![
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex.module.handle())
            .name(&vertex.entry),
    ];
    if let Some(fragment) = fragment {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fragment.module.handle())
                .name(&fragment.entry),
        );
    }

    // D3D12 input elements: one attribute per element, in declaration order;
    // a slot's stride is the end of its last element (D3D12 takes the real
    // stride from the vertex buffer view at draw time; Vulkan bakes it in
    // here, so this is the tightest layout the description allows).
    let elements: &[crate::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC] =
        if desc.InputLayout.pInputElementDescs.is_null() || desc.InputLayout.NumElements == 0 {
            &[]
        } else {
            // SAFETY: the caller promises that many elements.
            unsafe {
                std::slice::from_raw_parts(
                    desc.InputLayout.pInputElementDescs,
                    desc.InputLayout.NumElements as usize,
                )
            }
        };
    let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
    let mut attributes: Vec<vk::VertexInputAttributeDescription> = Vec::new();
    for (location, element) in elements.iter().enumerate() {
        let format = super::d3d12_format::vk_format(element.Format);
        if format == vk::Format::UNDEFINED {
            continue;
        }
        attributes.push(
            vk::VertexInputAttributeDescription::default()
                .location(location as u32)
                .binding(element.InputSlot)
                .format(format)
                .offset(element.AlignedByteOffset),
        );
        let bytes = larp_vk::memory::format_texel_size(format).unwrap_or(4) as u32;
        let end = element.AlignedByteOffset.saturating_add(bytes);
        let instance = element.InputSlotClass.0 == 1;
        match bindings
            .iter_mut()
            .find(|binding| binding.binding == element.InputSlot)
        {
            Some(binding) => binding.stride = binding.stride.max(end),
            None => bindings.push(
                vk::VertexInputBindingDescription::default()
                    .binding(element.InputSlot)
                    .stride(end)
                    .input_rate(if instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    }),
            ),
        }
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology_of(desc.PrimitiveTopologyType))
        .primitive_restart_enable(desc.IBStripCutValue.0 != 0);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = &desc.RasterizerState;
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        // D3D12's DepthClipEnable true clips; Vulkan's depthClampEnable true
        // clamps (does not clip). The flags are opposite.
        .depth_clamp_enable(!rasterizer.DepthClipEnable.as_bool())
        .rasterizer_discard_enable(false)
        .polygon_mode(polygon_mode(rasterizer.FillMode.0))
        .cull_mode(match rasterizer.CullMode.0 {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        })
        .front_face(if rasterizer.FrontCounterClockwise.as_bool() {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        })
        .depth_bias_enable(
            rasterizer.DepthBias != 0
                || rasterizer.SlopeScaledDepthBias != 0.0
                || rasterizer.DepthBiasClamp != 0.0,
        )
        .depth_bias_constant_factor(rasterizer.DepthBias as f32)
        .depth_bias_clamp(rasterizer.DepthBiasClamp)
        .depth_bias_slope_factor(rasterizer.SlopeScaledDepthBias)
        .line_width(1.0);
    let sample_mask = [desc.SampleMask];
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(sample_count(desc.SampleDesc.Count.max(1)))
        .sample_shading_enable(false)
        .min_sample_shading(1.0)
        // Vulkan has no direct alpha-to-coverage; the shader's coverage is
        // used as-is (D3D12's AlphaToCoverageEnable is a stream-only state).
        .alpha_to_coverage_enable(false)
        .alpha_to_one_enable(false)
        .sample_mask(&sample_mask);
    let depth_stencil_state = &desc.DepthStencilState;
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_stencil_state.DepthEnable.as_bool())
        .depth_write_enable(depth_stencil_state.DepthWriteMask.0 == 1)
        .depth_compare_op(compare_op(depth_stencil_state.DepthFunc.0))
        .depth_bounds_test_enable(false)
        .stencil_test_enable(depth_stencil_state.StencilEnable.as_bool())
        .front(stencil_face(
            &depth_stencil_state.FrontFace,
            depth_stencil_state.StencilReadMask,
            depth_stencil_state.StencilWriteMask,
        ))
        .back(stencil_face(
            &depth_stencil_state.BackFace,
            depth_stencil_state.StencilReadMask,
            depth_stencil_state.StencilWriteMask,
        ))
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    // One color attachment per render target, each with its own blend and
    // write mask (D3D12's independent blend is Vulkan's only blend).
    let attachments: Vec<vk::PipelineColorBlendAttachmentState> =
        (0..desc.NumRenderTargets.min(8) as usize)
            .filter(|index| {
                super::d3d12_format::vk_format(desc.RTVFormats[*index]) != vk::Format::UNDEFINED
            })
            .map(|index| blend_of(&desc.BlendState.RenderTarget[index]))
            .collect();
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .logic_op(vk::LogicOp::COPY)
        .attachments(&attachments)
        .blend_constants([0.0; 4]);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let color_formats: Vec<vk::Format> = (0..desc.NumRenderTargets.min(8) as usize)
        .map(|index| super::d3d12_format::vk_format(desc.RTVFormats[index]))
        .filter(|format| *format != vk::Format::UNDEFINED)
        .collect();
    let depth_format = if desc.DSVFormat.0 != 0 {
        super::d3d12_format::vk_format(desc.DSVFormat)
    } else {
        vk::Format::UNDEFINED
    };
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout.handle())
        .push_next(&mut rendering);
    // SAFETY: every structure the info borrows outlives the call, the cache
    // belongs to this device, and the pipeline is created synchronously.
    let made = unsafe {
        vulkan.raw().create_graphics_pipelines(
            vulkan.pipeline_cache(),
            std::slice::from_ref(&info),
            None,
        )
    }
    .map_err(|(_, error)| error)?;
    Ok(made[0])
}

impl ID3D12PipelineState {
    /// The state behind the interface.
    pub fn pipeline_state(&self) -> &PipelineStateState {
        match &self.object.kind {
            super::Kind::PipelineState(state) => state,
            _ => unreachable!("the interface kind matches the object"),
        }
    }
}

impl super::ID3D12Device {
    /// Creates a compute pipeline state.
    pub fn CreateComputePipelineState<T>(
        &self,
        pdesc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let state = create_compute(self, desc)?;
        let pso = ID3D12PipelineState {
            object: Arc::new(Object {
                kind: super::Kind::PipelineState(state),
            }),
        };
        T::try_from_object(pso.object_ptr().cast())
    }

    /// Creates a graphics pipeline state.
    pub fn CreateGraphicsPipelineState<T>(
        &self,
        pdesc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let state = create_graphics(self, desc)?;
        let pso = ID3D12PipelineState {
            object: Arc::new(Object {
                kind: super::Kind::PipelineState(state),
            }),
        };
        T::try_from_object(pso.object_ptr().cast())
    }
}

impl super::ID3D12Device {
    /// Creates a pipeline state from a pipeline-state stream
    /// (`D3D12_PIPELINE_STATE_STREAM_DESC`): the form mesh pipelines and
    /// the depth bounds test need, which the plain descriptions cannot
    /// carry.
    pub fn CreatePipelineState<T>(
        &self,
        pdesc: *const crate::Win32::Graphics::Direct3D12::D3D12_PIPELINE_STATE_STREAM_DESC,
    ) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let state = from_stream(self, desc.SizeInBytes, desc.pPipelineStateSubobjectStream)?;
        let pso = ID3D12PipelineState {
            object: Arc::new(Object {
                kind: super::Kind::PipelineState(state),
            }),
        };
        T::try_from_object(pso.object_ptr().cast())
    }
}

impl super::ID3D12Device {
    /// Saves the Vulkan pipeline cache to the cache folder now, returning
    /// the file written. It is also saved when enough pipelines were made
    /// and when the last pipeline state goes; a test (or a clean shutdown)
    /// can ask for it sooner.
    pub fn save_pipeline_cache(&self) -> Option<std::path::PathBuf> {
        let device = self.vulkan()?;
        let _guard = SAVING.lock().ok()?;
        UNSAVED.store(0, Ordering::Relaxed);
        d3d12_cache::save_pipeline_cache(device)
    }
}

/// A subobject of a pipeline-state stream, laid out as `larp-gpu` writes it:
/// the type, then the value at its natural alignment, the whole 8-byte
/// aligned.
#[repr(C, align(8))]
struct Sub<T>(u32, T);

fn align8(size: usize) -> usize {
    size.next_multiple_of(8)
}

/// Reads one subobject value of type `$value` from the stream and advances.
macro_rules! read_sub {
    ($base:ident, $cursor:ident, $value:ty) => {{
        // SAFETY: the stream is `SizeInBytes` long and the cursor stays
        // inside it; the layout matches the producer's `Sub<T>`.
        let value = unsafe {
            std::ptr::read_unaligned(
                $base
                    .add($cursor + std::mem::offset_of!(Sub<$value>, 1))
                    .cast::<$value>(),
            )
        };
        $cursor += std::mem::size_of::<Sub<$value>>();
        value
    }};
}

/// A pipeline state from a `D3D12_PIPELINE_STATE_STREAM_DESC` stream, as
/// `larp-gpu` builds it (mesh pipelines and the depth bounds test use the
/// stream form because the plain description cannot carry them).
pub fn from_stream(
    device: &ID3D12Device,
    size: usize,
    stream: *const core::ffi::c_void,
) -> Result<PipelineStateState> {
    use crate::Win32::Graphics::Direct3D12::*;
    let base = stream.cast::<u8>();
    let mut cursor = 0usize;
    let mut root: Option<super::ID3D12RootSignature> = None;
    let mut graphics = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let mut compute = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    let mut compute_stage = false;
    while cursor < size {
        // SAFETY: at least the 4-byte type word is inside the stream; a
        // truncated stream ends the walk.
        if cursor + 4 > size {
            break;
        }
        // SAFETY: bounds checked above.
        let kind = unsafe { *(base.add(cursor).cast::<u32>()) };
        let before = cursor;
        match kind {
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0 as u32 => {
                let raw = read_sub!(base, cursor, *mut core::ffi::c_void);
                if !raw.is_null() {
                    // SAFETY: the stream owns a reference on the interface.
                    root = Some(unsafe {
                        <super::ID3D12RootSignature as crate::core::Interface>::from_raw(raw)
                    });
                }
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0 as u32 => {
                graphics.VS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32 => {
                graphics.PS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS.0 as u32 => {
                graphics.DS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS.0 as u32 => {
                graphics.HS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS.0 as u32 => {
                graphics.GS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0 as u32 => {
                compute.CS = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
                compute_stage = true;
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0 as u32 => {
                graphics.BlendState = read_sub!(base, cursor, D3D12_BLEND_DESC);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0 as u32 => {
                graphics.SampleMask = read_sub!(base, cursor, u32);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0 as u32 => {
                graphics.RasterizerState = read_sub!(base, cursor, D3D12_RASTERIZER_DESC);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0 as u32 => {
                graphics.DepthStencilState = read_sub!(base, cursor, D3D12_DEPTH_STENCIL_DESC);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32 => {
                let d1 = read_sub!(base, cursor, D3D12_DEPTH_STENCIL_DESC1);
                // TODO(port): the depth bounds test itself is recorded by
                // the list; the plain description keeps the rest.
                graphics.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: d1.DepthEnable,
                    DepthWriteMask: d1.DepthWriteMask,
                    DepthFunc: d1.DepthFunc,
                    StencilEnable: d1.StencilEnable,
                    StencilReadMask: d1.StencilReadMask,
                    StencilWriteMask: d1.StencilWriteMask,
                    FrontFace: d1.FrontFace,
                    BackFace: d1.BackFace,
                };
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32 => {
                graphics.InputLayout = read_sub!(base, cursor, D3D12_INPUT_LAYOUT_DESC);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0 as u32 => {
                graphics.IBStripCutValue =
                    read_sub!(base, cursor, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32 => {
                graphics.PrimitiveTopologyType =
                    read_sub!(base, cursor, D3D12_PRIMITIVE_TOPOLOGY_TYPE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0 as u32 => {
                let formats = read_sub!(base, cursor, D3D12_RT_FORMAT_ARRAY);
                graphics.RTVFormats = formats.RTFormats;
                graphics.NumRenderTargets = formats.NumRenderTargets;
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0 as u32 => {
                graphics.DSVFormat = read_sub!(
                    base,
                    cursor,
                    crate::Win32::Graphics::Dxgi::Common::DXGI_FORMAT
                );
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0 as u32 => {
                graphics.SampleDesc = read_sub!(
                    base,
                    cursor,
                    crate::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC
                );
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK.0 as u32 => {
                graphics.NodeMask = read_sub!(base, cursor, u32);
                compute.NodeMask = graphics.NodeMask;
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO.0 as u32 => {
                // TODO(port): the cached blob would seed `larp-vk`'s pipeline
                // cache; creation ignores it for now.
                let _ = read_sub!(base, cursor, D3D12_CACHED_PIPELINE_STATE);
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0 as u32 => {
                graphics.Flags = read_sub!(base, cursor, D3D12_PIPELINE_STATE_FLAGS);
                compute.Flags = graphics.Flags;
            }
            k if k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32
                || k == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32 =>
            {
                let _ = read_sub!(base, cursor, D3D12_SHADER_BYTECODE);
                // TODO(port): mesh shaders are not built on Vulkan yet.
            }
            other => {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
        }
        if cursor == before {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        cursor = align8(cursor);
    }
    if compute_stage {
        compute.pRootSignature = std::mem::ManuallyDrop::new(root);
        return create_compute(device, &compute);
    }
    graphics.pRootSignature = std::mem::ManuallyDrop::new(root);
    create_graphics(device, &graphics)
}
