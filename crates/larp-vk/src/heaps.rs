//! Heaps and placed resources: `VkDeviceMemory` allocated once, with
//! buffers and images bound at explicit offsets.
//!
//! This is the Vulkan shape of the title's D3D12 heaps. The title places
//! resources in one big heap and hands out GPU addresses; a [`MemoryBlock`]
//! here is that heap, and [`PlacedBuffer`]/[`PlacedImage`] are resources
//! placed in it. The block is shared by reference count, so a placed
//! resource never outlives its memory.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::memory::{ImageInfo, aspect};
use crate::Result;

struct MemoryBlockInner {
    device: Device,
    memory: vk::DeviceMemory,
    size: u64,
    type_index: u32,
    /// The host mapping, when the memory is host visible (an address, so the
    /// block stays `Send + Sync`).
    mapped: Option<usize>,
}

impl Drop for MemoryBlockInner {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive and every placed resource holds a
        // clone of this block, so none is alive here.
        unsafe {
            if self.mapped.is_some() {
                self.device.raw().unmap_memory(self.memory);
            }
            self.device.raw().free_memory(self.memory, None);
        }
    }
}

/// A Vulkan memory allocation that resources are placed in.
#[derive(Clone)]
pub struct MemoryBlock {
    inner: Arc<MemoryBlockInner>,
}

impl MemoryBlock {
    /// Allocates `size` bytes of the first memory type in `type_bits` that
    /// has `wanted` properties.
    pub fn new(
        device: &Device,
        size: u64,
        type_bits: u32,
        wanted: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        Self::with_device_address(device, size, type_bits, wanted, false)
    }

    /// As [`new`](Self::new), with the memory allocated for buffer device
    /// addresses when `device_address` (needed by placed buffers that hand
    /// out a GPU virtual address).
    pub fn with_device_address(
        device: &Device,
        size: u64,
        type_bits: u32,
        wanted: vk::MemoryPropertyFlags,
        device_address: bool,
    ) -> Result<Self> {
        anyhow::ensure!(size > 0, "an empty memory block");
        let properties = device.memory_properties();
        let types = properties.memory_types_as_slice();
        let type_index = (0..types.len() as u32)
            .find(|index| {
                type_bits & (1 << index) != 0
                    && types[*index as usize].property_flags.contains(wanted)
            })
            .or_else(|| (0..types.len() as u32).find(|index| type_bits & (1 << index) != 0))
            .ok_or_else(|| anyhow::anyhow!("no memory type for bits {type_bits:#x}"))?;
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(type_index);
        if device_address {
            allocate = allocate.push_next(&mut flags_info);
        }
        // SAFETY: the device is alive and the allocate info borrows locals
        // that outlive the call.
        let memory = unsafe { device.raw().allocate_memory(&allocate, None) }
            .map_err(|error| anyhow::anyhow!("allocating {size} bytes of memory: {error}"))?;
        let host_visible = types[type_index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let mapped = if host_visible {
            // SAFETY: the memory is host visible and mapped for its whole
            // life.
            unsafe { device.raw().map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
                .map_err(|error| anyhow::anyhow!("mapping memory: {error}"))?
                as usize
        } else {
            0
        };
        let mapped = (mapped != 0).then_some(mapped);
        Ok(Self {
            inner: Arc::new(MemoryBlockInner {
                device: device.clone(),
                memory,
                size,
                type_index,
                mapped,
            }),
        })
    }

    /// A block big enough for `requirements`, of the memory types it allows.
    pub fn for_requirements(
        device: &Device,
        requirements: vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        Self::new(device, requirements.size, requirements.memory_type_bits, wanted)
    }

    pub fn handle(&self) -> vk::DeviceMemory {
        self.inner.memory
    }

    pub fn size(&self) -> u64 {
        self.inner.size
    }

    pub fn memory_type_index(&self) -> u32 {
        self.inner.type_index
    }

    /// Writes `data` at `offset` when the memory is host visible.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let mapped = self
            .inner
            .mapped
            .ok_or_else(|| anyhow::anyhow!("memory is not host visible"))?;
        anyhow::ensure!(
            offset + data.len() as u64 <= self.inner.size,
            "write past the end of memory"
        );
        // SAFETY: the range was checked and the mapping covers the block.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (mapped as *mut u8).add(offset as usize),
                data.len(),
            );
        }
        Ok(())
    }

    /// The host mapping, when the memory is host visible (a D3D12 `Map`
    /// hands this to the caller).
    pub fn mapped_ptr(&self) -> Option<std::ptr::NonNull<u8>> {
        self.inner.mapped.map(|address| {
            // SAFETY: the mapping is non-null while the block lives.
            unsafe { std::ptr::NonNull::new_unchecked(address as *mut u8) }
        })
    }

    /// Reads `len` bytes at `offset` when the memory is host visible.
    pub fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mapped = self
            .inner
            .mapped
            .ok_or_else(|| anyhow::anyhow!("memory is not host visible"))?;
        anyhow::ensure!(
            offset + len as u64 <= self.inner.size,
            "read past the end of memory"
        );
        let mut out = vec![0u8; len];
        // SAFETY: as in `write`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (mapped as *const u8).add(offset as usize),
                out.as_mut_ptr(),
                len,
            );
        }
        Ok(out)
    }
}

impl std::fmt::Debug for MemoryBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryBlock")
            .field("size", &self.inner.size)
            .field("type", &self.inner.type_index)
            .finish()
    }
}

/// A buffer placed in a [`MemoryBlock`].
pub struct PlacedBuffer {
    block: MemoryBlock,
    buffer: vk::Buffer,
    size: u64,
    offset: u64,
}

impl PlacedBuffer {
    /// Creates a buffer and binds it at `offset` in `block`.
    pub fn new(
        block: &MemoryBlock,
        name: &str,
        size: u64,
        usage: vk::BufferUsageFlags,
        offset: u64,
    ) -> Result<Self> {
        anyhow::ensure!(size > 0, "an empty buffer");
        let device = &block.inner.device;
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is alive.
        let buffer = unsafe { device.raw().create_buffer(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating placed buffer {name}: {error}"))?;
        // SAFETY: the buffer was just made.
        let requirements = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        if offset % requirements.alignment != 0
            || offset + requirements.size > block.size()
        {
            // SAFETY: the buffer has no memory bound.
            unsafe { device.raw().destroy_buffer(buffer, None) };
            anyhow::bail!(
                "buffer {name} does not fit at {offset} (size {}, alignment {})",
                requirements.size,
                requirements.alignment
            );
        }
        // SAFETY: the offset and size were checked against the block, which
        // outlives the buffer through the clone below.
        if let Err(error) =
            unsafe { device.raw().bind_buffer_memory(buffer, block.handle(), offset) }
        {
            // SAFETY: as above.
            unsafe { device.raw().destroy_buffer(buffer, None) };
            return Err(anyhow::anyhow!("binding placed buffer {name}: {error}"));
        }
        Ok(Self {
            block: block.clone(),
            buffer,
            size,
            offset,
        })
    }

    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn block(&self) -> &MemoryBlock {
        &self.block
    }

    /// The GPU address, with buffer device address enabled.
    pub fn device_address(&self) -> Option<vk::DeviceAddress> {
        if !self.block.inner.device.features().buffer_device_address {
            return None;
        }
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        // SAFETY: the buffer is alive.
        let address = unsafe { self.block.inner.device.raw().get_buffer_device_address(&info) };
        (address != 0).then_some(address)
    }
}

impl Drop for PlacedBuffer {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by the block; this is the last
        // handle to the buffer.
        unsafe { self.block.inner.device.raw().destroy_buffer(self.buffer, None) };
    }
}

impl std::fmt::Debug for PlacedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlacedBuffer")
            .field("size", &self.size)
            .field("offset", &self.offset)
            .finish()
    }
}

/// An image placed in a [`MemoryBlock`], with a view.
pub struct PlacedImage {
    block: MemoryBlock,
    image: vk::Image,
    view: vk::ImageView,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    offset: u64,
}

impl PlacedImage {
    /// Creates a 2D image and binds it at `offset` in `block`.
    pub fn new(block: &MemoryBlock, info: &ImageInfo, offset: u64) -> Result<Self> {
        let device = &block.inner.device;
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
                depth: info.depth.max(1),
            })
            .mip_levels(info.mip_levels.max(1))
            .array_layers(info.array_layers.max(1))
            .samples(info.samples)
            .tiling(info.tiling)
            .usage(info.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the device is alive and the info is valid.
        let image = unsafe { device.raw().create_image(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating placed image {}: {error}", info.name))?;
        // SAFETY: the image was just made.
        let requirements = unsafe { device.raw().get_image_memory_requirements(image) };
        if offset % requirements.alignment != 0 || offset + requirements.size > block.size() {
            // SAFETY: the image has no memory bound.
            unsafe { device.raw().destroy_image(image, None) };
            anyhow::bail!(
                "image {} does not fit at {offset} (size {}, alignment {})",
                info.name,
                requirements.size,
                requirements.alignment
            );
        }
        // SAFETY: the offset and size were checked against the block.
        if let Err(error) =
            unsafe { device.raw().bind_image_memory(image, block.handle(), offset) }
        {
            // SAFETY: as above.
            unsafe { device.raw().destroy_image(image, None) };
            return Err(anyhow::anyhow!("binding placed image {}: {error}", info.name));
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(info.view_type)
            .format(info.format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect(info.format))
                    .base_mip_level(0)
                    .level_count(info.mip_levels.max(1))
                    .base_array_layer(0)
                    .layer_count(info.array_layers.max(1)),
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
        Ok(Self {
            block: block.clone(),
            image,
            view,
            format: info.format,
            extent: vk::Extent3D {
                width: info.width,
                height: info.height,
                depth: info.depth.max(1),
            },
            mip_levels: info.mip_levels.max(1),
            array_layers: info.array_layers.max(1),
            offset,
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

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn block(&self) -> &MemoryBlock {
        &self.block
    }
}

impl Drop for PlacedImage {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by the block; this is the last
        // handle to the image and its view.
        unsafe {
            self.block.inner.device.raw().destroy_image_view(self.view, None);
            self.block.inner.device.raw().destroy_image(self.image, None);
        }
    }
}

impl std::fmt::Debug for PlacedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlacedImage")
            .field("format", &self.format)
            .field("extent", &self.extent)
            .field("offset", &self.offset)
            .finish()
    }
}
