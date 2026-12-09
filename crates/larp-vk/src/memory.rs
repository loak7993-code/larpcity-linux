//! Buffers and images on top of `gpu-allocator`.
//!
//! The D3D12 host allocates heaps and places resources in them. Vulkan
//! splits that into `VkDeviceMemory` (the allocator's job) and
//! `VkBuffer`/`VkImage` (this module). Every resource holds a [`Device`]
//! clone, so it frees itself in the right order even when the last handle is
//! dropped on another thread.

use std::ptr::NonNull;
use std::sync::MutexGuard;

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpu_allocator::MemoryLocation;

use crate::commands::{immediate, layout_use};
use crate::device::{Device, Queue};
use crate::Result;

pub use gpu_allocator::MemoryLocation as Location;

/// Locks the device allocator, making it on first use.
fn allocator(device: &Device) -> MutexGuard<'_, Option<Allocator>> {
    let mut slot = device
        .allocator()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if slot.is_none() {
        let mut debug_settings = gpu_allocator::AllocatorDebugSettings::default();
        debug_settings.log_leaks_on_shutdown = true;
        let desc = gpu_allocator::vulkan::AllocatorCreateDesc {
            instance: device.instance().raw().clone(),
            device: device.raw().clone(),
            physical_device: device.physical(),
            debug_settings,
            buffer_device_address: device.features().buffer_device_address,
            allocation_sizes: gpu_allocator::AllocationSizes::default(),
        };
        match Allocator::new(&desc) {
            Ok(allocator) => *slot = Some(allocator),
            Err(error) => panic!("making the Vulkan memory allocator: {error}"),
        }
    }
    slot
}

fn allocate(
    device: &Device,
    name: &str,
    requirements: vk::MemoryRequirements,
    location: MemoryLocation,
    linear: bool,
    scheme: AllocationScheme,
) -> Result<Allocation> {
    let mut slot = allocator(device);
    let allocator = slot.as_mut().expect("made above");
    allocator
        .allocate(&AllocationCreateDesc {
            name,
            requirements,
            location,
            linear,
            allocation_scheme: scheme,
        })
        .map_err(|error| anyhow::anyhow!("allocating {name}: {error}"))
}

fn free(device: &Device, allocation: Allocation) {
    let mut slot = allocator(device);
    if let Some(allocator) = slot.as_mut()
        && let Err(error) = allocator.free(allocation)
    {
        tracing::warn!("freeing GPU memory: {error}");
    }
}

/// A Vulkan buffer with its memory.
pub struct Buffer {
    device: Device,
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
    size: u64,
    usage: vk::BufferUsageFlags,
    location: MemoryLocation,
}

impl Buffer {
    /// Makes a buffer of `size` bytes.
    pub fn new(
        device: &Device,
        name: &str,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<Self> {
        anyhow::ensure!(size > 0, "a zero-byte buffer");
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is alive and the create info is valid.
        let buffer = unsafe { device.raw().create_buffer(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating buffer {name}: {error}"))?;
        // SAFETY: the buffer was just made.
        let requirements = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        let allocation = match allocate(
            device,
            name,
            requirements,
            location,
            true,
            AllocationScheme::GpuAllocatorManaged,
        ) {
            Ok(allocation) => allocation,
            Err(error) => {
                // SAFETY: the buffer was made and has no memory yet.
                unsafe { device.raw().destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        // SAFETY: the allocation covers the requirements and the buffer is
        // not bound yet.
        if let Err(error) = unsafe {
            device.raw().bind_buffer_memory(
                buffer,
                allocation.memory(),
                allocation.offset(),
            )
        } {
            free(device, allocation);
            // SAFETY: as above.
            unsafe { device.raw().destroy_buffer(buffer, None) };
            return Err(anyhow::anyhow!("binding buffer {name}: {error}"));
        }
        device.name(buffer, || format!("buffer: {name}"));
        Ok(Self {
            device: device.clone(),
            buffer,
            allocation: Some(allocation),
            size,
            usage,
            location,
        })
    }

    /// The raw buffer.
    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// Its size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// What it may be used for.
    pub fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    /// Where its memory lives.
    pub fn location(&self) -> MemoryLocation {
        self.location
    }

    /// The GPU address, when buffer device address is on.
    pub fn device_address(&self) -> Option<vk::DeviceAddress> {
        if !self.device.features().buffer_device_address {
            return None;
        }
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        // SAFETY: the buffer is alive.
        let address = unsafe { self.device.raw().get_buffer_device_address(&info) };
        (address != 0).then_some(address)
    }

    /// Writes `data` at `offset` into host-visible memory.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let allocation = self
            .allocation
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("buffer is gone"))?;
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| anyhow::anyhow!("write past the end of the buffer"))?;
        anyhow::ensure!(
            end <= allocation.size(),
            "write of {end} bytes past the {}-byte buffer",
            allocation.size()
        );
        let pointer = allocation.mapped_ptr().ok_or_else(|| {
            anyhow::anyhow!("buffer memory is not host visible (location {:?})", self.location)
        })?;
        // SAFETY: the allocation is mapped and the range was checked to be
        // inside it; host-visible memory is written by the CPU only.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                pointer.cast::<u8>().as_ptr().add(offset as usize),
                data.len(),
            );
        }
        Ok(())
    }

    /// Copies `len` bytes at `offset` out of host-visible memory.
    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let allocation = self
            .allocation
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("buffer is gone"))?;
        anyhow::ensure!(
            offset + len as u64 <= allocation.size(),
            "read past the end of the buffer"
        );
        let pointer = allocation.mapped_ptr().ok_or_else(|| {
            anyhow::anyhow!("buffer memory is not host visible (location {:?})", self.location)
        })?;
        let mut out = vec![0u8; len];
        // SAFETY: as in `write`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pointer.cast::<u8>().as_ptr().add(offset as usize),
                out.as_mut_ptr(),
                len,
            );
        }
        Ok(out)
    }

    /// A mutable view of the whole mapped range, for host writes.
    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation.as_mut()?.mapped_slice_mut()
    }

    /// The host mapping, when the memory is host visible (a D3D12 `Map`
    /// hands this to the caller).
    pub fn mapped_ptr(&self) -> Option<NonNull<u8>> {
        self.allocation.as_ref()?.mapped_ptr().map(|pointer| pointer.cast::<u8>())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by `self.device`; nothing uses the
        // buffer any more because this is the last handle.
        unsafe { self.device.raw().destroy_buffer(self.buffer, None) };
        if let Some(allocation) = self.allocation.take() {
            free(&self.device, allocation);
        }
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("size", &self.size)
            .field("usage", &self.usage)
            .finish()
    }
}

/// A Vulkan image with its memory and a default view.
pub struct Image {
    device: Device,
    image: vk::Image,
    view: vk::ImageView,
    allocation: Option<Allocation>,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    layout: std::sync::atomic::AtomicI32,
}

/// What describes a 2D image.
#[derive(Clone, Debug)]
pub struct ImageInfo {
    pub name: String,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub tiling: vk::ImageTiling,
    pub location: MemoryLocation,
    pub view_type: vk::ImageViewType,
}

impl ImageInfo {
    /// A 2D texture.
    pub fn texture(name: &str, format: vk::Format, width: u32, height: u32) -> Self {
        Self {
            name: name.to_string(),
            format,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            tiling: vk::ImageTiling::OPTIMAL,
            location: MemoryLocation::GpuOnly,
            view_type: vk::ImageViewType::TYPE_2D,
        }
    }

    /// A color render target, also usable as a sampled image.
    pub fn color_target(name: &str, format: vk::Format, width: u32, height: u32) -> Self {
        Self {
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            ..Self::texture(name, format, width, height)
        }
    }

    pub fn mips(mut self, levels: u32) -> Self {
        self.mip_levels = levels.max(1);
        self
    }

    pub fn layers(mut self, layers: u32) -> Self {
        self.array_layers = layers.max(1);
        self
    }

    pub fn view_type(mut self, ty: vk::ImageViewType) -> Self {
        self.view_type = ty;
        self
    }
}

impl Image {
    /// Makes an image from `info`.
    pub fn new(device: &Device, info: &ImageInfo) -> Result<Self> {
        anyhow::ensure!(
            info.width > 0 && info.height > 0 && info.depth > 0,
            "an empty image"
        );
        let create_info = vk::ImageCreateInfo::default()
            .image_type(match info.view_type {
                vk::ImageViewType::TYPE_1D => vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_3D => vk::ImageType::TYPE_3D,
                _ => vk::ImageType::TYPE_2D,
            })
            .format(info.format)
            .extent(vk::Extent3D {
                width: info.width,
                height: info.height,
                depth: info.depth,
            })
            .mip_levels(info.mip_levels)
            .array_layers(info.array_layers)
            .samples(info.samples)
            .tiling(info.tiling)
            .usage(info.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the device is alive and the create info is valid.
        let image = unsafe { device.raw().create_image(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating image {}: {error}", info.name))?;
        // SAFETY: the image was just made.
        let requirements = unsafe { device.raw().get_image_memory_requirements(image) };
        let allocation = match allocate(
            device,
            &info.name,
            requirements,
            info.location,
            false,
            AllocationScheme::GpuAllocatorManaged,
        ) {
            Ok(allocation) => allocation,
            Err(error) => {
                // SAFETY: the image was made and has no memory yet.
                unsafe { device.raw().destroy_image(image, None) };
                return Err(error);
            }
        };
        // SAFETY: the allocation covers the requirements and the image is
        // not bound yet.
        if let Err(error) = unsafe {
            device
                .raw()
                .bind_image_memory(image, allocation.memory(), allocation.offset())
        } {
            free(device, allocation);
            // SAFETY: as above.
            unsafe { device.raw().destroy_image(image, None) };
            return Err(anyhow::anyhow!("binding image {}: {error}", info.name));
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(info.view_type)
            .format(info.format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect(info.format))
                    .base_mip_level(0)
                    .level_count(info.mip_levels)
                    .base_array_layer(0)
                    .layer_count(info.array_layers),
            );
        // SAFETY: the image is alive and bound.
        let view = match unsafe { device.raw().create_image_view(&view_info, None) } {
            Ok(view) => view,
            Err(error) => {
                // SAFETY: nothing else uses the image.
                unsafe { device.raw().destroy_image(image, None) };
                return Err(anyhow::anyhow!("creating a view for {}: {error}", info.name));
            }
        };
        device.name(image, || format!("image: {}", info.name));
        Ok(Self {
            device: device.clone(),
            image,
            view,
            allocation: Some(allocation),
            format: info.format,
            extent: vk::Extent3D {
                width: info.width,
                height: info.height,
                depth: info.depth,
            },
            mip_levels: info.mip_levels,
            array_layers: info.array_layers,
            samples: info.samples,
            usage: info.usage,
            layout: std::sync::atomic::AtomicI32::new(vk::ImageLayout::UNDEFINED.as_raw()),
        })
    }

    pub fn handle(&self) -> vk::Image {
        self.image
    }

    pub fn view(&self) -> vk::ImageView {
        self.view
    }

    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    pub fn array_layers(&self) -> u32 {
        self.array_layers
    }

    pub fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    pub fn usage(&self) -> vk::ImageUsageFlags {
        self.usage
    }

    /// The last layout recorded, for tracking.
    pub fn layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::from_raw(self.layout.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Records `layout` as current.
    pub fn set_layout(&self, layout: vk::ImageLayout) {
        self.layout
            .store(layout.as_raw(), std::sync::atomic::Ordering::Release);
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; this is the last handle.
        unsafe {
            self.device.raw().destroy_image_view(self.view, None);
            self.device.raw().destroy_image(self.image, None);
        }
        if let Some(allocation) = self.allocation.take() {
            free(&self.device, allocation);
        }
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("format", &self.format)
            .field("extent", &self.extent)
            .finish()
    }
}

/// The aspect of a format, for views and barriers.
pub fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM
        | vk::Format::D32_SFLOAT
        | vk::Format::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Whether a format has a depth aspect.
pub fn is_depth(format: vk::Format) -> bool {
    aspect(format).contains(vk::ImageAspectFlags::DEPTH)
}

/// A pointer to host-mapped memory, kept to hand to shaders.
pub type MappedPointer = Option<NonNull<u8>>;

/// The extent of `mip` in an image whose base extent is `extent`.
fn mip_extent(extent: vk::Extent3D, mip: u32) -> vk::Extent3D {
    vk::Extent3D {
        width: (extent.width >> mip).max(1),
        height: (extent.height >> mip).max(1),
        depth: (extent.depth >> mip).max(1),
    }
}

/// The subresource range of one mip level of one array layer.
fn subresource_range(format: vk::Format, mip: u32, layer: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect(format))
        .base_mip_level(mip)
        .level_count(1)
        .base_array_layer(layer)
        .layer_count(1)
}

/// Bytes one texel of `format` takes, for the uncompressed formats the
/// backend copies.
///
/// `None` for block-compressed and multi-aspect (depth-stencil) formats,
/// whose copy layout is not a plain texel count: callers size their own data
/// there.
pub fn format_texel_size(format: vk::Format) -> Option<u64> {
    use vk::Format as F;
    Some(match format {
        F::R4G4_UNORM_PACK8
        | F::R8_UNORM
        | F::R8_SNORM
        | F::R8_USCALED
        | F::R8_SSCALED
        | F::R8_UINT
        | F::R8_SINT
        | F::R8_SRGB
        | F::S8_UINT => 1,
        F::R4G4B4A4_UNORM_PACK16
        | F::B4G4R4A4_UNORM_PACK16
        | F::R5G6B5_UNORM_PACK16
        | F::B5G6R5_UNORM_PACK16
        | F::R5G5B5A1_UNORM_PACK16
        | F::B5G5R5A1_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R8G8_SRGB
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_USCALED
        | F::R16_SSCALED
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::D16_UNORM => 2,
        F::R8G8B8_UNORM
        | F::R8G8B8_SNORM
        | F::R8G8B8_USCALED
        | F::R8G8B8_SSCALED
        | F::R8G8B8_UINT
        | F::R8G8B8_SINT
        | F::R8G8B8_SRGB
        | F::B8G8R8_UNORM
        | F::B8G8R8_SNORM
        | F::B8G8R8_USCALED
        | F::B8G8R8_SSCALED
        | F::B8G8R8_UINT
        | F::B8G8R8_SINT
        | F::B8G8R8_SRGB => 3,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_USCALED
        | F::R8G8B8A8_SSCALED
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SNORM
        | F::B8G8R8A8_USCALED
        | F::B8G8R8A8_SSCALED
        | F::B8G8R8A8_UINT
        | F::B8G8R8A8_SINT
        | F::B8G8R8A8_SRGB
        | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SNORM_PACK32
        | F::A8B8G8R8_USCALED_PACK32
        | F::A8B8G8R8_SSCALED_PACK32
        | F::A8B8G8R8_UINT_PACK32
        | F::A8B8G8R8_SINT_PACK32
        | F::A8B8G8R8_SRGB_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::A2R10G10B10_SNORM_PACK32
        | F::A2R10G10B10_USCALED_PACK32
        | F::A2R10G10B10_SSCALED_PACK32
        | F::A2R10G10B10_UINT_PACK32
        | F::A2R10G10B10_SINT_PACK32
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_USCALED_PACK32
        | F::A2B10G10R10_SSCALED_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_USCALED
        | F::R16G16_SSCALED
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::X8_D24_UNORM_PACK32
        | F::D32_SFLOAT => 4,
        F::R16G16B16_UNORM
        | F::R16G16B16_SNORM
        | F::R16G16B16_USCALED
        | F::R16G16B16_SSCALED
        | F::R16G16B16_UINT
        | F::R16G16B16_SINT
        | F::R16G16B16_SFLOAT => 6,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_USCALED
        | F::R16G16B16A16_SSCALED
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT
        | F::R64_UINT
        | F::R64_SINT
        | F::R64_SFLOAT => 8,
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => 12,
        F::R32G32B32A32_UINT
        | F::R32G32B32A32_SINT
        | F::R32G32B32A32_SFLOAT
        | F::R64G64_UINT
        | F::R64G64_SINT
        | F::R64G64_SFLOAT => 16,
        F::R64G64B64_UINT | F::R64G64B64_SINT | F::R64G64B64_SFLOAT => 24,
        F::R64G64B64A64_UINT | F::R64G64B64A64_SINT | F::R64G64B64A64_SFLOAT => 32,
        _ => return None,
    })
}

/// Uploads `data` into `buffer` at `offset` through a staging buffer and an
/// immediate submit.
///
/// The buffer needs `TRANSFER_DST` usage. A barrier before the copy makes
/// earlier GPU writes to the buffer visible.
pub fn upload_buffer(
    device: &Device,
    queue: &Queue,
    buffer: &Buffer,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let end = offset
        .checked_add(data.len() as u64)
        .ok_or_else(|| anyhow::anyhow!("upload past the end of the buffer"))?;
    anyhow::ensure!(end <= buffer.size(), "upload of {end} bytes past the {}-byte buffer", buffer.size());
    let staging = Buffer::new(
        device,
        "buffer upload staging",
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::CpuToGpu,
    )?;
    staging.write(0, data)?;
    let region = vk::BufferCopy::default()
        .src_offset(0)
        .dst_offset(offset)
        .size(data.len() as u64);
    immediate(device, queue, |list| {
        list.full_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        list.copy_buffer(staging.handle(), buffer.handle(), &[region]);
        Ok(())
    })
}

/// Reads `len` bytes from `buffer` at `offset` into host memory through a
/// readback buffer and an immediate submit.
///
/// The buffer needs `TRANSFER_SRC` usage. The barrier before the copy makes
/// earlier GPU writes to the buffer visible.
pub fn read_buffer(
    device: &Device,
    queue: &Queue,
    buffer: &Buffer,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let end = offset
        .checked_add(len as u64)
        .ok_or_else(|| anyhow::anyhow!("read past the end of the buffer"))?;
    anyhow::ensure!(end <= buffer.size(), "read of {end} bytes past the {}-byte buffer", buffer.size());
    let staging = Buffer::new(
        device,
        "buffer readback",
        len as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;
    let region = vk::BufferCopy::default()
        .src_offset(offset)
        .dst_offset(0)
        .size(len as u64);
    immediate(device, queue, |list| {
        list.full_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        list.copy_buffer(buffer.handle(), staging.handle(), &[region]);
        Ok(())
    })?;
    staging.read(0, len)
}

/// Uploads tightly packed `data` into mip `mip` of array layer `layer` of
/// `image`, through a staging buffer and an immediate submit.
///
/// The image needs `TRANSFER_DST` usage. It ends up in
/// `SHADER_READ_ONLY_OPTIMAL`, ready to sample; the subresource's previous
/// contents are discarded. When [`format_texel_size`] knows the format,
/// `data` must cover the mip's extent.
pub fn upload_image(
    device: &Device,
    queue: &Queue,
    image: &Image,
    mip: u32,
    layer: u32,
    data: &[u8],
) -> Result<()> {
    anyhow::ensure!(
        mip < image.mip_levels(),
        "mip {mip} of an image with {} levels",
        image.mip_levels()
    );
    anyhow::ensure!(
        layer < image.array_layers(),
        "layer {layer} of an image with {} layers",
        image.array_layers()
    );
    anyhow::ensure!(!data.is_empty(), "no data to upload");
    let extent = mip_extent(image.extent(), mip);
    if let Some(texel) = format_texel_size(image.format()) {
        let needed = extent.width as u64 * extent.height as u64 * extent.depth as u64 * texel;
        anyhow::ensure!(
            data.len() as u64 >= needed,
            "{} bytes for {extent:?} at {texel} bytes per texel",
            data.len()
        );
    }
    let staging = Buffer::new(
        device,
        "image upload staging",
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::CpuToGpu,
    )?;
    staging.write(0, data)?;
    let range = subresource_range(image.format(), mip, layer);
    let region = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect(image.format()))
                .mip_level(mip)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_extent(extent);
    immediate(device, queue, |list| {
        list.image_barrier_raw(
            image.handle(),
            range,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        image.set_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        list.copy_buffer_to_image(staging.handle(), image, &[region]);
        list.image_barrier_raw(
            image.handle(),
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        image.set_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        Ok(())
    })
}

/// Reads mip `mip` of array layer `layer` of `image` back into host memory
/// through a readback buffer and an immediate submit.
///
/// The image needs `TRANSFER_SRC` usage. Its tracked layout is restored
/// afterwards, or left as `TRANSFER_SRC_OPTIMAL` when it was never recorded.
pub fn read_image(
    device: &Device,
    queue: &Queue,
    image: &Image,
    mip: u32,
    layer: u32,
) -> Result<Vec<u8>> {
    anyhow::ensure!(
        mip < image.mip_levels(),
        "mip {mip} of an image with {} levels",
        image.mip_levels()
    );
    anyhow::ensure!(
        layer < image.array_layers(),
        "layer {layer} of an image with {} layers",
        image.array_layers()
    );
    let texel = format_texel_size(image.format()).ok_or_else(|| {
        anyhow::anyhow!("reading {:?}: the texel size is not known", image.format())
    })?;
    let extent = mip_extent(image.extent(), mip);
    let size = extent.width as u64 * extent.height as u64 * extent.depth as u64 * texel;
    let readback = Buffer::new(
        device,
        "image readback",
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;
    let range = subresource_range(image.format(), mip, layer);
    let region = vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect(image.format()))
                .mip_level(mip)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_extent(extent);
    let previous = image.layout();
    immediate(device, queue, |list| {
        // Conservative source: the subresource may have been read or written
        // by any stage since the last recorded use.
        list.image_barrier_raw(
            image.handle(),
            range,
            previous,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        image.set_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        list.copy_image_to_buffer(image, readback.handle(), &[region]);
        // Give the image back in the layout the rest of the frame expects.
        if previous != vk::ImageLayout::UNDEFINED {
            let (dst_stage, dst_access) = layout_use(previous);
            list.image_barrier_raw(
                image.handle(),
                range,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                previous,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
                dst_stage,
                dst_access,
            );
            image.set_layout(previous);
        }
        Ok(())
    })?;
    readback.read(0, size as usize)
}
