//! Samplers.
//!
//! The title's sampler words are decoded in larp-shader; this is the Vulkan
//! object they become. Immutable samplers in a descriptor layout (D3D12
//! static samplers) use the same [`SamplerInfo`].

use ash::vk;

use crate::device::Device;
use crate::Result;

/// A sampler description, defaulting to the usual trilinear clamp.
#[derive(Clone, Copy, Debug)]
pub struct SamplerInfo {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address_u: vk::SamplerAddressMode,
    pub address_v: vk::SamplerAddressMode,
    pub address_w: vk::SamplerAddressMode,
    pub mip_lod_bias: f32,
    pub anisotropy: f32,
    pub compare: Option<vk::CompareOp>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border: vk::BorderColor,
    pub unnormalized: bool,
}

impl Default for SamplerInfo {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy: 1.0,
            compare: None,
            min_lod: 0.0,
            max_lod: 1000.0,
            border: vk::BorderColor::FLOAT_OPAQUE_BLACK,
            unnormalized: false,
        }
    }
}

impl SamplerInfo {
    /// Point sampling, for the title's nearest cases.
    pub fn nearest() -> Self {
        Self {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            ..Self::default()
        }
    }

    /// Sets the address modes for all axes.
    pub fn address(mut self, mode: vk::SamplerAddressMode) -> Self {
        self.address_u = mode;
        self.address_v = mode;
        self.address_w = mode;
        self
    }

    /// Sets the anisotropy.
    pub fn anisotropy(mut self, max: f32) -> Self {
        self.anisotropy = max.max(1.0);
        self
    }

    /// Makes it a comparison sampler (for shadow maps).
    pub fn compare(mut self, op: vk::CompareOp) -> Self {
        self.compare = Some(op);
        self
    }

    /// Builds the Vulkan create info.
    pub fn create_info(&self) -> vk::SamplerCreateInfo<'_> {
        vk::SamplerCreateInfo::default()
            .mag_filter(self.mag_filter)
            .min_filter(self.min_filter)
            .mipmap_mode(self.mipmap_mode)
            .address_mode_u(self.address_u)
            .address_mode_v(self.address_v)
            .address_mode_w(self.address_w)
            .mip_lod_bias(self.mip_lod_bias)
            .anisotropy_enable(self.anisotropy > 1.0)
            .max_anisotropy(self.anisotropy)
            .compare_enable(self.compare.is_some())
            .compare_op(self.compare.unwrap_or(vk::CompareOp::NEVER))
            .min_lod(self.min_lod)
            .max_lod(self.max_lod)
            .border_color(self.border)
            .unnormalized_coordinates(self.unnormalized)
    }
}

/// A sampler.
pub struct Sampler {
    device: Device,
    sampler: vk::Sampler,
}

impl Sampler {
    pub fn new(device: &Device, info: &SamplerInfo) -> Result<Self> {
        let create_info = info.create_info();
        // SAFETY: the device is alive and the info borrows locals.
        let sampler = unsafe { device.raw().create_sampler(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating a sampler: {error}"))?;
        Ok(Self {
            device: device.clone(),
            sampler,
        })
    }

    pub fn handle(&self) -> vk::Sampler {
        self.sampler
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; no descriptor using the sampler
        // is alive (heaps hold a device clone and descriptors are plain
        // values).
        unsafe { self.device.raw().destroy_sampler(self.sampler, None) };
    }
}
