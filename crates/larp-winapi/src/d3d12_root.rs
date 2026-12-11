//! `ID3D12RootSignature`: the parameter layout behind descriptor binds and
//! push constants.
//!
//! A root signature is a small description of where shader resources sit:
//! descriptor tables (ranges into descriptor heaps), root descriptors
//! (buffer addresses inline in the command stream), root constants (pushed
//! directly) and static samplers. `D3D12SerializeRootSignature` turns the
//! description into a blob and `CreateRootSignature` turns the blob back into
//! the object.
//!
//! The blob here is our own (`LRS1`), since both ends are in this crate; a
//! real Windows root signature blob is kept but not decoded
//! (`TODO(port): the DXBC RTS0 format`). From the description this module
//! derives the Vulkan descriptor set layout and pipeline layout the command
//! list binds against: table ranges become bindings, root descriptors become
//! buffer bindings, root constants become push constants.


use std::sync::Mutex;

use ash::vk;

use larp_vk::descriptors::{DescriptorLayout, DescriptorLayoutBuilder};
use larp_vk::device::Device;
use larp_vk::pipeline::{PipelineLayout, PipelineLayoutBuilder};

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE1, D3D12_ROOT_PARAMETER,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_CBV,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER1, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAGS, D3D12_STATIC_SAMPLER_DESC,
};
use crate::core::{Error, Result};

use super::{HasObject, ID3D12RootSignature, ObjectInterface};

/// The magic of the facade's serialized root signatures.
pub const MAGIC: &[u8; 8] = b"LRS1\0\0\0\0";

/// One descriptor range of a table.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub range_type: i32,
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
    pub offset: u32,
}

/// One root parameter.
#[derive(Clone, Debug)]
pub enum RootParam {
    Table(Vec<Range>),
    Constants { count: u32 },
    Cbv,
    Srv,
    Uav,
}

#[derive(Debug, Clone)]
pub struct Parameter {
    pub kind: RootParam,
    pub visibility: i32,
    pub register: u32,
    pub space: u32,
}

/// A D3D12 root signature.
pub struct RootSignatureState {
    pub device: Device,
    pub blob: Vec<u8>,
    pub params: Vec<Parameter>,
    pub static_samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
    /// Per parameter: the Vulkan binding of each range (tables) or of the
    /// root descriptor. Empty for constants.
    pub bindings: Vec<Vec<u32>>,
    /// Per parameter: the push-constant offset and size of constants.
    pub push_constants: Vec<Option<(u32, u32)>>,
    /// The total push-constant size.
    pub push_size: u32,
    /// What the shaders of pipelines made with this signature declared
    /// ([`super::d3d12_pso::d3d12_spirv::Reflection`]): their set-0 binding
    /// types and push-constant block. Pipeline creation installs each module
    /// it translates; the layout merges them over the root-derived one.
    reflections: Mutex<Vec<super::d3d12_pso::d3d12_spirv::Reflection>>,
    /// The root parameter -> set-0 binding map the installed reflections
    /// imply: root parameters in D3D12 order take the module's set-0
    /// bindings in their (creation) order. `None` until a reflection is
    /// installed, when the sequential assignment in `bindings` is used.
    mapping: Mutex<Option<Vec<Vec<u32>>>>,
    layout: Mutex<Option<DescriptorLayout>>,
    pipeline_layout: Mutex<Option<PipelineLayout>>,
    /// Immutable samplers made from the static samplers, by binding. They
    /// are kept for the process: a layout may be rebuilt when a new
    /// reflection arrives, and a sampler handle must outlive every layout
    /// that names it.
    immutable: Mutex<Vec<(u32, ash::vk::Sampler)>>,
}

impl std::fmt::Debug for RootSignatureState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RootSignatureState")
            .field("params", &self.params)
            .field("push_size", &self.push_size)
            .finish()
    }
}

/// Builds a root signature from its decoded parts.
fn from_parts(
    device: &Device,
    blob: Vec<u8>,
    params: Vec<Parameter>,
    static_samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> RootSignatureState {
    let mut bindings = Vec::new();
    let mut push_constants = Vec::new();
    let mut next_binding = 0u32;
    let mut push_offset = 0u32;
    for param in &params {
        match &param.kind {
            RootParam::Table(ranges) => {
                let mut at = Vec::new();
                for _ in ranges {
                    at.push(next_binding);
                    next_binding += 1;
                }
                bindings.push(at);
                push_constants.push(None);
            }
            RootParam::Constants { count } => {
                bindings.push(Vec::new());
                push_constants.push(Some((push_offset, count * 4)));
                push_offset += count * 4;
            }
            RootParam::Cbv | RootParam::Srv | RootParam::Uav => {
                bindings.push(vec![next_binding]);
                next_binding += 1;
                push_constants.push(None);
            }
        }
    }
    RootSignatureState {
        device: device.clone(),
        blob,
        params,
        static_samplers,
        flags,
        bindings,
        push_constants,
        push_size: push_offset,
        reflections: Mutex::new(Vec::new()),
        mapping: Mutex::new(None),
        layout: Mutex::new(None),
        pipeline_layout: Mutex::new(None),
        immutable: Mutex::new(Vec::new()),
    }
}

impl RootSignatureState {
    /// Installs what a pipeline's shader modules declared
    /// ([`super::d3d12_pso::d3d12_spirv::Reflection`]).
    ///
    /// The layout and the draw-time binding map are derived from the root
    /// signature *and* these reflections: a binding the module declares takes
    /// the module's type (a table range's SRV may be a raw storage buffer, not
    /// a sampled image), and the root parameters in D3D12 order take the
    /// module's set-0 bindings in their creation order. The command list
    /// pushes descriptors through this signature's layout
    /// (`d3d12_list::flush_roots`), so both ends must agree on one object;
    /// that is why the reflection is installed here rather than kept per
    /// pipeline.
    ///
    /// A signature shared by pipelines whose modules declare different
    /// bindings keeps the union: extra bindings are harmless to a module that
    /// does not use them, and the order map is the same for modules that
    /// follow the one convention (translator and dxc both number set 0 from
    /// zero). A module with a different order is a known limitation: the
    /// command list would need to select the pipeline's own layout (outside
    /// this file's ownership).
    pub fn install_reflection(
        &self,
        reflection: super::d3d12_pso::d3d12_spirv::Reflection,
    ) {
        if reflection.bindings.is_empty() && reflection.push_constant_size == 0 {
            return;
        }
        let mut reflections = self
            .reflections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if reflections.contains(&reflection) {
            return;
        }
        reflections.push(reflection);
        // Release the reflection lock before taking the map and layout ones:
        // `descriptor_layout` takes them in the opposite order and must not
        // be able to cycle with this install.
        let snapshot = reflections.clone();
        drop(reflections);
        self.remap(&snapshot);
        *self
            .layout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        *self
            .pipeline_layout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }

    /// Recomputes the root parameter -> set-0 binding map from the installed
    /// reflections: parameters in D3D12 order take the reflected bindings in
    /// ascending (creation) order; a parameter with no reflected binding left
    /// keeps the sequential assignment.
    fn remap(&self, reflections: &[super::d3d12_pso::d3d12_spirv::Reflection]) {
        let mut reflected: Vec<u32> = reflections
            .iter()
            .flat_map(|r| r.bound_bindings().map(|b| b.binding))
            .collect();
        reflected.sort_unstable();
        reflected.dedup();
        if reflected.is_empty() {
            *self
                .mapping
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            return;
        }
        let mut next = 0usize;
        let mut mapping = Vec::with_capacity(self.params.len());
        for (param_index, param) in self.params.iter().enumerate() {
            match &param.kind {
                RootParam::Constants { .. } => mapping.push(Vec::new()),
                RootParam::Table(ranges) => {
                    let mut at = Vec::with_capacity(ranges.len());
                    for range_index in 0..ranges.len() {
                        let base = self.bindings[param_index][range_index];
                        at.push(reflected.get(next).copied().unwrap_or(base));
                        next += 1;
                    }
                    mapping.push(at);
                }
                RootParam::Cbv | RootParam::Srv | RootParam::Uav => {
                    let base = self.bindings[param_index][0];
                    mapping.push(vec![reflected.get(next).copied().unwrap_or(base)]);
                    next += 1;
                }
            }
        }
        *self
            .mapping
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(mapping);
    }

    /// The immutable sampler for reflected binding `binding`, made once
    /// from the root signature's static `descriptor`. The handle is kept
    /// for the process (the wrapper is forgotten, so the device keeps it
    /// alive); a rebuilt layout reuses it.
    fn immutable_sampler(
        &self,
        binding: u32,
        descriptor: &D3D12_STATIC_SAMPLER_DESC,
    ) -> Option<ash::vk::Sampler> {
        let mut kept = self
            .immutable
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, sampler)) = kept.iter().find(|(at, _)| *at == binding) {
            return Some(*sampler);
        }
        let info = super::d3d12_desc::sampler_info_static(descriptor);
        let sampler = larp_vk::sampler::Sampler::new(&self.device, &info).ok()?;
        let handle = sampler.handle();
        // A static sampler belongs to the device's lifetime; the raw handle
        // must not be destroyed when the wrapper goes.
        std::mem::forget(sampler);
        kept.push((binding, handle));
        Some(handle)
    }

    /// The installed reflections' set-0 bindings, one per binding number
    /// (the first module's type wins), ascending.
    fn reflected_bindings(&self) -> Vec<super::d3d12_pso::d3d12_spirv::Binding> {
        let reflections = self
            .reflections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut out: Vec<super::d3d12_pso::d3d12_spirv::Binding> = Vec::new();
        for reflection in reflections.iter() {
            for binding in reflection.bound_bindings() {
                if !out.iter().any(|b| b.binding == binding.binding) {
                    out.push(*binding);
                }
            }
        }
        out.sort_by_key(|b| b.binding);
        out
    }

    /// The push-constant size the layout must cover: the root signature's
    /// constants or the shaders' push block, whichever is larger.
    fn push_constant_size(&self) -> u32 {
        let reflected = self
            .reflections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|r| r.push_constant_size)
            .max()
            .unwrap_or(0);
        self.push_size.max(reflected).min(256)
    }

    /// The Vulkan descriptor set layout, made on first use.
    pub fn descriptor_layout(&self) -> Result<DescriptorLayout> {
        let mut slot = self.layout.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(layout) = slot.as_ref() {
            return Ok(layout.clone());
        }
        // The binds go through push descriptors, so the layout must be made
        // for them (a descriptor-buffer layout cannot be pushed through).
        let mut builder = DescriptorLayoutBuilder::new()
            .push_descriptor();
        // The root signature's parameters at the mapped binding numbers.
        let mut counts = std::collections::HashMap::new();
        for (param_index, param) in self.params.iter().enumerate() {
            match &param.kind {
                RootParam::Table(ranges) => {
                    for (range_index, range) in ranges.iter().enumerate() {
                        let binding = self.mapped_binding(param_index, range_index);
                        let ty = match range.range_type {
                            0 => vk::DescriptorType::SAMPLED_IMAGE, // SRV
                            1 => vk::DescriptorType::STORAGE_IMAGE, // UAV
                            2 => vk::DescriptorType::UNIFORM_BUFFER, // CBV
                            _ => vk::DescriptorType::SAMPLER,
                        };
                        let count = range.count.max(1);
                        counts.insert(binding, count);
                        builder = builder.binding(
                            binding,
                            ty,
                            count,
                            vk::ShaderStageFlags::ALL,
                        );
                    }
                }
                RootParam::Cbv => {
                    let binding = self.mapped_binding(param_index, 0);
                    counts.insert(binding, 1);
                    builder = builder.binding(
                        binding,
                        vk::DescriptorType::UNIFORM_BUFFER,
                        1,
                        vk::ShaderStageFlags::ALL,
                    );
                }
                RootParam::Srv | RootParam::Uav => {
                    let binding = self.mapped_binding(param_index, 0);
                    counts.insert(binding, 1);
                    builder = builder.binding(
                        binding,
                        vk::DescriptorType::STORAGE_BUFFER,
                        1,
                        vk::ShaderStageFlags::ALL,
                    );
                }
                RootParam::Constants { .. } => {}
            }
        }
        // The shader's own types win: a raw buffer a table range holds is a
        // storage buffer in the module even though D3D12 calls the range an
        // SRV. Keep the root's element count where it has one (the table's
        // size), so an array binding still fits every entry the list pushes.
        for binding in self.reflected_bindings() {
            let count = counts
                .get(&binding.binding)
                .copied()
                .unwrap_or_else(|| if binding.array { binding.count.max(1) } else { 1 });
            builder = builder.binding(
                binding.binding,
                binding.ty,
                count,
                vk::ShaderStageFlags::ALL,
            );
        }
        // D3D12 static samplers are immutable samplers on the module's
        // combined image sampler bindings: the native HLSL path declares a
        // texture and its sampler as one binding
        // (`[[vk::combinedImageSampler]]`), which is what a D3D12 static
        // sampler pairs with. Pair them in register order with those
        // bindings in binding order; an array binding keeps its allocated
        // samplers.
        let combined: Vec<(u32, bool)> = self
            .reflected_bindings()
            .iter()
            .filter(|binding| binding.ty == ash::vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .map(|binding| (binding.binding, binding.array))
            .collect();
        let mut statics = self.static_samplers.clone();
        statics.sort_by_key(|sampler| (sampler.RegisterSpace, sampler.ShaderRegister));
        for ((binding, array), descriptor) in combined.into_iter().zip(statics.iter()) {
            if array {
                continue;
            }
            let Some(sampler) = self.immutable_sampler(binding, descriptor) else {
                continue;
            };
            builder = builder.immutable_sampler(
                binding,
                ash::vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                ash::vk::ShaderStageFlags::ALL,
                &[sampler],
            );
        }
        let layout = builder
            .build(&self.device)
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        *slot = Some(layout.clone());
        Ok(layout)
    }

    /// The Vulkan pipeline layout, made on first use.
    pub fn pipeline_layout(&self) -> Result<PipelineLayout> {
        let mut slot = self
            .pipeline_layout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(layout) = slot.as_ref() {
            return Ok(layout.clone());
        }
        let descriptor = self.descriptor_layout()?;
        let mut builder = PipelineLayoutBuilder::new()
            .set_layout(descriptor.handle());
        let push_size = self.push_constant_size();
        if push_size > 0 {
            builder = builder.push_constants(
                vk::ShaderStageFlags::ALL,
                0,
                push_size,
            );
        }
        let layout = builder.build(&self.device).map_err(|_| Error::from_hresult(E_FAIL))?;
        *slot = Some(layout.clone());
        Ok(layout)
    }

    /// The binding of range `range` of parameter `param`.
    pub fn binding(&self, param: u32, range: u32) -> Option<u32> {
        if let Some(mapping) = self
            .mapping
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            && let Some(binding) = mapping
                .get(param as usize)
                .and_then(|ranges| ranges.get(range as usize))
                .copied()
        {
            return Some(binding);
        }
        self.bindings
            .get(param as usize)?
            .get(range as usize)
            .copied()
    }

    /// The mapped binding of a parameter's range (the installed reflection's
    /// when there is one, else the sequential assignment).
    fn mapped_binding(&self, param: usize, range: usize) -> u32 {
        self.binding(param as u32, range as u32)
            .unwrap_or_else(|| self.bindings[param][range])
    }

    /// The push-constant range of a constants parameter.
    pub fn constants_range(&self, param: u32) -> Option<(u32, u32)> {
        self.push_constants.get(param as usize).copied().flatten()
    }

    /// The descriptor type a table range becomes.
    pub fn range_type(&self, param: u32, range: u32) -> Option<Range> {
        match &self.params.get(param as usize)?.kind {
            RootParam::Table(ranges) => ranges.get(range as usize).copied(),
            _ => None,
        }
    }
}

impl ID3D12RootSignature {
    /// The state behind the interface.
    pub fn root_state(&self) -> &RootSignatureState {
        match &self.object.kind {
            super::Kind::RootSignature(state) => state,
            _ => unreachable!("the interface kind matches the object"),
        }
    }
}

impl super::ID3D12Device {
    /// Creates a root signature from a serialized blob.
    pub fn CreateRootSignature<T>(&self, nodemask: u32, pblobwithrootsignature: &[u8]) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let _ = nodemask;
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        if pblobwithrootsignature.is_empty() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let state = create(&device, pblobwithrootsignature);
        let root = ID3D12RootSignature {
            object: std::sync::Arc::new(super::Object {
                kind: super::Kind::RootSignature(state),
            }),
        };
        T::try_from_object(root.object_ptr().cast())
    }
}

impl crate::Win32::Graphics::Direct3D12::ID3DBlob {
    /// The bytes' pointer.
    pub fn GetBufferPointer(&self) -> *mut core::ffi::c_void {
        blob_state(self)
            .map(BlobState::pointer)
            .unwrap_or(std::ptr::null_mut())
    }

    /// The bytes' length.
    pub fn GetBufferSize(&self) -> usize {
        blob_state(self).map(BlobState::size).unwrap_or(0)
    }
}

/// Writes the description of a root signature in the facade's blob format.
pub fn serialize(desc: &D3D12_ROOT_SIGNATURE_DESC, version: i32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    let mut put = |value: u32| out.extend_from_slice(&value.to_le_bytes());
    put(version as u32);
    put(desc.Flags.0 as u32);
    put(desc.NumParameters);
    put(desc.NumStaticSamplers);
    // SAFETY: the caller promises the arrays are as long as their counts.
    let params: &[D3D12_ROOT_PARAMETER] = if desc.pParameters.is_null() || desc.NumParameters == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(desc.pParameters, desc.NumParameters as usize) }
    };
    for param in params {
        put(param.ParameterType.0 as u32);
        put(param.ShaderVisibility.0 as u32);
        // SAFETY: the union's active member is chosen by the type.
        unsafe {
            match param.ParameterType.0 {
                0 => {
                    let table = param.Anonymous.DescriptorTable;
                    put(table.NumDescriptorRanges);
                    let ranges: &[D3D12_DESCRIPTOR_RANGE] =
                        if table.pDescriptorRanges.is_null() || table.NumDescriptorRanges == 0 {
                            &[]
                        } else {
                            std::slice::from_raw_parts(
                                table.pDescriptorRanges,
                                table.NumDescriptorRanges as usize,
                            )
                        };
                    for range in ranges {
                        put(range.RangeType.0 as u32);
                        put(range.NumDescriptors);
                        put(range.BaseShaderRegister);
                        put(range.RegisterSpace);
                        put(range.OffsetInDescriptorsFromTableStart);
                    }
                }
                1 => {
                    let constants = param.Anonymous.Constants;
                    put(constants.ShaderRegister);
                    put(constants.RegisterSpace);
                    put(constants.Num32BitValues);
                }
                _ => {
                    let descriptor = param.Anonymous.Descriptor;
                    put(descriptor.ShaderRegister);
                    put(descriptor.RegisterSpace);
                }
            }
        }
    }
    let samplers: &[D3D12_STATIC_SAMPLER_DESC] = if desc.pStaticSamplers.is_null()
        || desc.NumStaticSamplers == 0
    {
        &[]
    } else {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(desc.pStaticSamplers, desc.NumStaticSamplers as usize) }
    };
    for sampler in samplers {
        put(sampler.Filter.0 as u32);
        put(sampler.AddressU.0 as u32);
        put(sampler.AddressV.0 as u32);
        put(sampler.AddressW.0 as u32);
        put(sampler.MipLODBias.to_bits());
        put(sampler.MaxAnisotropy);
        put(sampler.ComparisonFunc.0 as u32);
        put(sampler.BorderColor.0 as u32);
        put(sampler.MinLOD.to_bits());
        put(sampler.MaxLOD.to_bits());
        put(sampler.ShaderRegister);
        put(sampler.RegisterSpace);
        put(sampler.ShaderVisibility.0 as u32);
    }
    out
}

/// Writes the description of a versioned root signature in the facade's
/// blob format.
pub fn serialize_versioned(
    desc: &crate::Win32::Graphics::Direct3D12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> Vec<u8> {
    // SAFETY: the union's active member is chosen by the version.
    unsafe {
        match desc.Version.0 {
            1 => serialize(&desc.Anonymous.Desc_1_0, 1),
            2 => serialize1(&desc.Anonymous.Desc_1_1),
            _ => {
                let desc2 = &desc.Anonymous.Desc_1_2;
                let as1 = D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: desc2.NumParameters,
                    pParameters: desc2.pParameters,
                    NumStaticSamplers: desc2.NumStaticSamplers,
                    pStaticSamplers: desc2.pStaticSamplers.cast(),
                    Flags: desc2.Flags,
                };
                serialize1(&as1)
            }
        }
    }
}

fn serialize1(desc: &D3D12_ROOT_SIGNATURE_DESC1) -> Vec<u8> {
    let base = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: desc.NumParameters,
        pParameters: desc.pParameters.cast(),
        NumStaticSamplers: desc.NumStaticSamplers,
        pStaticSamplers: desc.pStaticSamplers,
        Flags: desc.Flags,
    };
    // The parameters of a 1.1 description have a flags field the 1.0 writer
    // does not know; encode them as 1.0 parameters (the flags are hints).
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    let mut put = |value: u32| out.extend_from_slice(&value.to_le_bytes());
    put(2);
    put(desc.Flags.0 as u32);
    put(desc.NumParameters);
    put(desc.NumStaticSamplers);
    let params: &[D3D12_ROOT_PARAMETER1] = if desc.pParameters.is_null() || desc.NumParameters == 0
    {
        &[]
    } else {
        // SAFETY: the caller promises the array is as long as its count.
        unsafe { std::slice::from_raw_parts(desc.pParameters, desc.NumParameters as usize) }
    };
    for param in params {
        put(param.ParameterType.0 as u32);
        put(param.ShaderVisibility.0 as u32);
        // SAFETY: the union's active member is chosen by the type.
        unsafe {
            match param.ParameterType.0 {
                0 => {
                    let table = param.Anonymous.DescriptorTable;
                    put(table.NumDescriptorRanges);
                    let ranges: &[D3D12_DESCRIPTOR_RANGE1] =
                        if table.pDescriptorRanges.is_null() || table.NumDescriptorRanges == 0 {
                            &[]
                        } else {
                            std::slice::from_raw_parts(
                                table.pDescriptorRanges,
                                table.NumDescriptorRanges as usize,
                            )
                        };
                    for range in ranges {
                        put(range.RangeType.0 as u32);
                        put(range.NumDescriptors);
                        put(range.BaseShaderRegister);
                        put(range.RegisterSpace);
                        put(range.OffsetInDescriptorsFromTableStart);
                    }
                }
                1 => {
                    let constants = param.Anonymous.Constants;
                    put(constants.ShaderRegister);
                    put(constants.RegisterSpace);
                    put(constants.Num32BitValues);
                }
                _ => {
                    let descriptor = param.Anonymous.Descriptor;
                    put(descriptor.ShaderRegister);
                    put(descriptor.RegisterSpace);
                }
            }
        }
    }
    let samplers: &[D3D12_STATIC_SAMPLER_DESC] = if desc.pStaticSamplers.is_null()
        || desc.NumStaticSamplers == 0
    {
        &[]
    } else {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(desc.pStaticSamplers, desc.NumStaticSamplers as usize) }
    };
    for sampler in samplers {
        put(sampler.Filter.0 as u32);
        put(sampler.AddressU.0 as u32);
        put(sampler.AddressV.0 as u32);
        put(sampler.AddressW.0 as u32);
        put(sampler.MipLODBias.to_bits());
        put(sampler.MaxAnisotropy);
        put(sampler.ComparisonFunc.0 as u32);
        put(sampler.BorderColor.0 as u32);
        put(sampler.MinLOD.to_bits());
        put(sampler.MaxLOD.to_bits());
        put(sampler.ShaderRegister);
        put(sampler.RegisterSpace);
        put(sampler.ShaderVisibility.0 as u32);
    }
    out
}

/// A cursor over the facade's blob format.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn u32(&mut self) -> Option<u32> {
        let slice = self.bytes.get(self.at..self.at + 4)?;
        self.at += 4;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }
}

/// Decodes the facade's blob format: the parameters, static samplers and
/// flags.
pub fn parse(
    blob: &[u8],
) -> Option<(
    Vec<Parameter>,
    Vec<D3D12_STATIC_SAMPLER_DESC>,
    D3D12_ROOT_SIGNATURE_FLAGS,
    u32,
)> {
    if blob.get(..8)? != MAGIC {
        return None;
    }
    let mut reader = Reader { bytes: blob, at: 8 };
    let version = reader.u32()?;
    let flags = D3D12_ROOT_SIGNATURE_FLAGS(reader.u32()? as i32);
    let param_count = reader.u32()?;
    let sampler_count = reader.u32()?;
    let mut params = Vec::new();
    for _ in 0..param_count {
        let ty = reader.u32()? as i32;
        let visibility = reader.u32()? as i32;
        let (mut register, mut space) = (0, 0);
        let param = match ty {
            0 => {
                let range_count = reader.u32()?;
                let mut ranges = Vec::new();
                for _ in 0..range_count {
                    ranges.push(Range {
                        range_type: reader.u32()? as i32,
                        count: reader.u32()?,
                        base_register: reader.u32()?,
                        space: reader.u32()?,
                        offset: reader.u32()?,
                    });
                }
                RootParam::Table(ranges)
            }
            1 => {
                register = reader.u32()?;
                space = reader.u32()?;
                let count = reader.u32()?;
                RootParam::Constants { count }
            }
            2 => {
                register = reader.u32()?;
                space = reader.u32()?;
                RootParam::Cbv
            }
            3 => {
                register = reader.u32()?;
                space = reader.u32()?;
                RootParam::Srv
            }
            _ => {
                register = reader.u32()?;
                space = reader.u32()?;
                RootParam::Uav
            }
        };
        params.push(Parameter { kind: param, visibility, register, space });
    }
    let mut samplers = Vec::new();
    for _ in 0..sampler_count {
        let mut sampler = D3D12_STATIC_SAMPLER_DESC::default();
        sampler.Filter.0 = reader.u32()? as i32;
        sampler.AddressU.0 = reader.u32()? as i32;
        sampler.AddressV.0 = reader.u32()? as i32;
        sampler.AddressW.0 = reader.u32()? as i32;
        sampler.MipLODBias = reader.f32()?;
        sampler.MaxAnisotropy = reader.u32()?;
        sampler.ComparisonFunc.0 = reader.u32()? as i32;
        sampler.BorderColor.0 = reader.u32()? as i32;
        sampler.MinLOD = reader.f32()?;
        sampler.MaxLOD = reader.f32()?;
        sampler.ShaderRegister = reader.u32()?;
        sampler.RegisterSpace = reader.u32()?;
        sampler.ShaderVisibility.0 = reader.u32()? as i32;
        samplers.push(sampler);
    }
    Some((params, samplers, flags, version))
}

/// Creates a root signature from a serialized blob.
pub fn create(device: &Device, blob: &[u8]) -> RootSignatureState {
    match parse(blob) {
        Some((params, samplers, flags, _version)) => {
            from_parts(device, blob.to_vec(), params, samplers, flags)
        }
        None => {
            // TODO(port): decode the DXBC RTS0 container of a real Windows
            // root signature blob.
            // A foreign blob format: parameters are not decoded.
            from_parts(
                device,
                blob.to_vec(),
                Vec::new(),
                Vec::new(),
                D3D12_ROOT_SIGNATURE_FLAGS::default(),
            )
        }
    }
}

/// The root parameter type constants the module matches on.
pub const PARAM_TABLE: i32 = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE.0;
pub const PARAM_CONSTANTS: i32 = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS.0;
pub const PARAM_CBV: i32 = D3D12_ROOT_PARAMETER_TYPE_CBV.0;
pub const PARAM_SRV: i32 = D3D12_ROOT_PARAMETER_TYPE_SRV.0;
pub const PARAM_UAV: i32 = D3D12_ROOT_PARAMETER_TYPE_UAV.0;

/// A blob holding serialized bytes (`ID3DBlob`).
pub struct BlobState {
    pub bytes: Vec<u8>,
}

impl BlobState {
    pub fn pointer(&self) -> *mut core::ffi::c_void {
        self.bytes.as_ptr() as *mut core::ffi::c_void
    }

    pub fn size(&self) -> usize {
        self.bytes.len()
    }
}

/// Makes an `ID3DBlob` interface out of bytes.
pub fn make_blob(bytes: Vec<u8>) -> Result<crate::Win32::Graphics::Direct3D12::ID3DBlob> {
    use crate::Win32::Graphics::Direct3D12::ID3DBlob;
    let object = super::Object {
        kind: super::Kind::Blob(BlobState { bytes }),
    };
    ID3DBlob::from_object(std::sync::Arc::new(object))
        .map_err(|_| Error::from_hresult(E_OUTOFMEMORY))
}

/// The blob behind an interface.
pub fn blob_state(blob: &crate::Win32::Graphics::Direct3D12::ID3DBlob) -> Option<&BlobState> {
    match &blob.object.kind {
        super::Kind::Blob(state) => Some(state),
        _ => None,
    }
}
