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
    D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC,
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

/// A D3D12 root signature.
pub struct RootSignatureState {
    pub device: Device,
    pub blob: Vec<u8>,
    pub params: Vec<RootParam>,
    pub static_samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
    /// Per parameter: the Vulkan binding of each range (tables) or of the
    /// root descriptor. Empty for constants.
    pub bindings: Vec<Vec<u32>>,
    /// Per parameter: the push-constant offset and size of constants.
    pub push_constants: Vec<Option<(u32, u32)>>,
    /// The total push-constant size.
    pub push_size: u32,
    layout: Mutex<Option<DescriptorLayout>>,
    pipeline_layout: Mutex<Option<PipelineLayout>>,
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
    params: Vec<RootParam>,
    static_samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> RootSignatureState {
    let mut bindings = Vec::new();
    let mut push_constants = Vec::new();
    let mut next_binding = 0u32;
    let mut push_offset = 0u32;
    for param in &params {
        match param {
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
        layout: Mutex::new(None),
        pipeline_layout: Mutex::new(None),
    }
}

impl RootSignatureState {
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
        for (param_index, param) in self.params.iter().enumerate() {
            match param {
                RootParam::Table(ranges) => {
                    for (range_index, range) in ranges.iter().enumerate() {
                        let binding = self.bindings[param_index][range_index];
                        let ty = match range.range_type {
                            0 => vk::DescriptorType::SAMPLED_IMAGE, // SRV
                            1 => vk::DescriptorType::STORAGE_IMAGE, // UAV
                            2 => vk::DescriptorType::UNIFORM_BUFFER, // CBV
                            _ => vk::DescriptorType::SAMPLER,
                        };
                        builder = builder.binding(
                            binding,
                            ty,
                            range.count.max(1),
                            vk::ShaderStageFlags::ALL,
                        );
                    }
                }
                RootParam::Cbv => {
                    builder = builder.binding(
                        self.bindings[param_index][0],
                        vk::DescriptorType::UNIFORM_BUFFER,
                        1,
                        vk::ShaderStageFlags::ALL,
                    );
                }
                RootParam::Srv | RootParam::Uav => {
                    builder = builder.binding(
                        self.bindings[param_index][0],
                        vk::DescriptorType::STORAGE_BUFFER,
                        1,
                        vk::ShaderStageFlags::ALL,
                    );
                }
                RootParam::Constants { .. } => {}
            }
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
        if self.push_size > 0 {
            builder = builder.push_constants(
                vk::ShaderStageFlags::ALL,
                0,
                self.push_size.min(256),
            );
        }
        let layout = builder.build(&self.device).map_err(|_| Error::from_hresult(E_FAIL))?;
        *slot = Some(layout.clone());
        Ok(layout)
    }

    /// The binding of range `range` of parameter `param`.
    pub fn binding(&self, param: u32, range: u32) -> Option<u32> {
        self.bindings.get(param as usize)?.get(range as usize).copied()
    }

    /// The push-constant range of a constants parameter.
    pub fn constants_range(&self, param: u32) -> Option<(u32, u32)> {
        self.push_constants.get(param as usize).copied().flatten()
    }

    /// The descriptor type a table range becomes.
    pub fn range_type(&self, param: u32, range: u32) -> Option<Range> {
        match self.params.get(param as usize)? {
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
    let samplers: &[D3D12_STATIC_SAMPLER_DESC] =
        if desc.pStaticSamplers.is_null() || desc.NumStaticSamplers == 0 {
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
pub fn serialize_versioned(desc: &crate::Win32::Graphics::Direct3D12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC) -> Vec<u8> {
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
    let params: &[D3D12_ROOT_PARAMETER1] = if desc.pParameters.is_null() || desc.NumParameters == 0 {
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
    let samplers: &[D3D12_STATIC_SAMPLER_DESC] =
        if desc.pStaticSamplers.is_null() || desc.NumStaticSamplers == 0 {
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
    Vec<RootParam>,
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
        let _visibility = reader.u32()?;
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
                let _register = reader.u32()?;
                let _space = reader.u32()?;
                let count = reader.u32()?;
                RootParam::Constants { count }
            }
            2 => {
                let _register = reader.u32()?;
                let _space = reader.u32()?;
                RootParam::Cbv
            }
            3 => {
                let _register = reader.u32()?;
                let _space = reader.u32()?;
                RootParam::Srv
            }
            _ => {
                let _register = reader.u32()?;
                let _space = reader.u32()?;
                RootParam::Uav
            }
        };
        params.push(param);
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
