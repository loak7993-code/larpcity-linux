//! `ID3D12Resource` over `VkBuffer`/`VkImage`.
//!
//! A D3D12 resource is either committed (it owns its memory) or placed (it
//! lies in an [`ID3D12Heap`](super::ID3D12Heap)'s memory). Here the committed
//! case uses [`larp_vk::memory::Buffer`]/[`Image`](larp_vk::memory::Image),
//! whose `gpu-allocator` allocation owns the memory, and the placed case
//! uses [`larp_vk::heaps::PlacedBuffer`]/[`PlacedImage`](larp_vk::heaps::PlacedImage)
//! in a [`MemoryBlock`] the heap owns. Either way the resource keeps its
//! memory alive by reference count.
//!
//! Every resource also carries the D3D12 state the host layer tracks: the
//! current `D3D12_RESOURCE_STATES` (for barriers) and, for textures, the
//! tracked `VkImageLayout`.

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use larp_vk::device::Device;
use larp_vk::heaps::{MemoryBlock, PlacedBuffer, PlacedImage};
use larp_vk::memory::{Buffer, Image, ImageInfo, Location};

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use crate::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use crate::core::{Error, Result};

use super::d3d12_format::{aspect, is_depth, is_typeless, vk_format};
use super::{HasObject, ID3D12Device, ID3D12Resource, Object};

/// The Vulkan buffer behind a resource.
pub enum BufferBacking {
    /// A buffer with its own allocation.
    Committed(Buffer),
    /// A buffer placed in a heap.
    Placed(PlacedBuffer),
}

/// The Vulkan image behind a resource.
pub enum ImageBacking {
    /// An image with its own allocation.
    Committed(Image),
    /// An image placed in a heap.
    Placed(PlacedImage),
    /// One image of a swapchain. The swapchain owns the image and the view
    /// (it frees them when it is recreated or dropped), so this backing
    /// never destroys them; it only names them for the D3D12 interface.
    #[allow(dead_code)]
    Swapchain {
        image: vk::Image,
        view: vk::ImageView,
        format: DXGI_FORMAT,
        extent: vk::Extent2D,
    },
}

/// What a resource is on the Vulkan side.
pub enum Backing {
    Buffer(BufferBacking),
    Image(ImageBacking),
}

impl Backing {
    fn buffer_handle(&self) -> Option<vk::Buffer> {
        match self {
            Backing::Buffer(BufferBacking::Committed(buffer)) => Some(buffer.handle()),
            Backing::Buffer(BufferBacking::Placed(buffer)) => Some(buffer.handle()),
            Backing::Image(_) => None,
        }
    }

    fn image_handle(&self) -> Option<vk::Image> {
        match self {
            Backing::Image(ImageBacking::Committed(image)) => Some(image.handle()),
            Backing::Image(ImageBacking::Placed(image)) => Some(image.handle()),
            Backing::Image(ImageBacking::Swapchain { image, .. }) => Some(*image),
            Backing::Buffer(_) => None,
        }
    }

    fn default_view(&self) -> Option<vk::ImageView> {
        match self {
            Backing::Image(ImageBacking::Committed(image)) => Some(image.view()),
            Backing::Image(ImageBacking::Placed(image)) => Some(image.view()),
            Backing::Image(ImageBacking::Swapchain { view, .. }) => Some(*view),
            Backing::Buffer(_) => None,
        }
    }

    fn committed_buffer(&self) -> Option<&Buffer> {
        match self {
            Backing::Buffer(BufferBacking::Committed(buffer)) => Some(buffer),
            _ => None,
        }
    }

    fn placed_buffer(&self) -> Option<&PlacedBuffer> {
        match self {
            Backing::Buffer(BufferBacking::Placed(buffer)) => Some(buffer),
            _ => None,
        }
    }
}

/// One `Map`, until its `Unmap`.
struct Mapping {
    /// Where the caller reads and writes.
    pointer: usize,
    /// The first byte the pointer covers.
    begin: u64,
    /// How many bytes it covers.
    len: u64,
    /// A host-visible copy for GPU-only memory, uploaded on `Unmap`.
    staging: Option<Buffer>,
}

/// A D3D12 resource.
pub struct ResourceState {
    pub device: Device,
    pub desc: D3D12_RESOURCE_DESC,
    pub heap_properties: D3D12_HEAP_PROPERTIES,
    pub heap_flags: D3D12_HEAP_FLAGS,
    pub backing: Backing,
    /// The D3D12 state, for barrier tracking.
    state: AtomicI32,
    /// The tracked `VkImageLayout` of textures.
    layout: AtomicI32,
    /// The GPU virtual address of buffers (0 for textures).
    address: AtomicU64,
    mapped: Mutex<Option<Mapping>>,
    /// Image views made for descriptors, destroyed with the resource.
    views: Mutex<Vec<vk::ImageView>>,
}

impl ResourceState {
    pub fn desc(&self) -> D3D12_RESOURCE_DESC {
        self.desc
    }

    pub fn heap_properties(&self) -> D3D12_HEAP_PROPERTIES {
        self.heap_properties
    }

    pub fn heap_flags(&self) -> D3D12_HEAP_FLAGS {
        self.heap_flags
    }

    pub fn is_buffer(&self) -> bool {
        matches!(self.backing, Backing::Buffer(_))
    }

    pub fn buffer(&self) -> Option<vk::Buffer> {
        self.backing.buffer_handle()
    }

    pub fn image(&self) -> Option<vk::Image> {
        self.backing.image_handle()
    }

    pub fn default_view(&self) -> Option<vk::ImageView> {
        self.backing.default_view()
    }

    /// The GPU virtual address (buffers only).
    pub fn gpu_address(&self) -> u64 {
        self.address.load(Ordering::Acquire)
    }

    /// The size in bytes of a buffer, or the texel extent of an image.
    pub fn size(&self) -> u64 {
        match &self.backing {
            Backing::Buffer(BufferBacking::Committed(buffer)) => buffer.size(),
            Backing::Buffer(BufferBacking::Placed(buffer)) => buffer.size(),
            Backing::Image(_) => self.desc.Width,
        }
    }

    pub fn state(&self) -> D3D12_RESOURCE_STATES {
        D3D12_RESOURCE_STATES(self.state.load(Ordering::Acquire))
    }

    pub fn set_state(&self, state: D3D12_RESOURCE_STATES) {
        self.state.store(state.0, Ordering::Release);
        if let Backing::Image(ImageBacking::Committed(image)) = &self.backing {
            // Keep larp-vk's own tracking in step for its copy helpers.
            image.set_layout(self.layout());
        }
    }

    pub fn layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::from_raw(self.layout.load(Ordering::Acquire))
    }

    pub fn set_layout(&self, layout: vk::ImageLayout) {
        self.layout.store(layout.as_raw(), Ordering::Release);
        if let Backing::Image(ImageBacking::Committed(image)) = &self.backing {
            image.set_layout(layout);
        }
    }

    /// The host mapping of the resource's memory, when it has one.
    pub fn host_ptr(&self) -> Option<std::ptr::NonNull<u8>> {
        match &self.backing {
            Backing::Buffer(BufferBacking::Committed(buffer)) => buffer.mapped_ptr(),
            Backing::Buffer(BufferBacking::Placed(buffer)) => {
                let pointer = buffer.block().mapped_ptr()?;
                // The buffer starts at its offset in the heap.
                // SAFETY: the block mapping covers the whole heap.
                Some(unsafe {
                    std::ptr::NonNull::new_unchecked(pointer.as_ptr().add(buffer.offset() as usize))
                })
            }
            Backing::Image(_) => None,
        }
    }

    /// Makes (and keeps) an image view of `format` over `range`.
    pub fn make_view(
        &self,
        format: DXGI_FORMAT,
        view_type: vk::ImageViewType,
        range: vk::ImageSubresourceRange,
    ) -> Result<vk::ImageView> {
        let image = self
            .image()
            .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(vk_format(format))
            .subresource_range(range);
        // SAFETY: the image is alive.
        let view = unsafe { self.device.raw().create_image_view(&info, None) }
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        self.views
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(view);
        Ok(view)
    }
}

impl Drop for ResourceState {
    fn drop(&mut self) {
        let views = std::mem::take(
            &mut *self
                .views
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        // SAFETY: the device is kept alive and the views were made on it;
        // nothing uses the resource any more.
        unsafe {
            for view in views {
                self.device.raw().destroy_image_view(view, None);
            }
        }
    }
}

impl std::fmt::Debug for ResourceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceState")
            .field("desc", &self.desc)
            .field("state", &self.state())
            .field("address", &self.gpu_address())
            .finish()
    }
}

/// The memory location a heap type asks for.
pub fn location(properties: D3D12_HEAP_PROPERTIES) -> Location {
    if properties.Type == D3D12_HEAP_TYPE_UPLOAD {
        Location::CpuToGpu
    } else if properties.Type == D3D12_HEAP_TYPE_READBACK {
        Location::GpuToCpu
    } else if properties.Type == D3D12_HEAP_TYPE_DEFAULT {
        Location::GpuOnly
    } else {
        // A custom heap: host visible when it says its pages are CPU-writable.
        if properties.CPUPageProperty.0 != 0 {
            Location::CpuToGpu
        } else {
            Location::GpuOnly
        }
    }
}

/// Whether the heap is host visible (D3D12 `UPLOAD`/`READBACK` heaps are).
pub fn is_host_visible(properties: D3D12_HEAP_PROPERTIES) -> bool {
    location(properties) != Location::GpuOnly
}

fn buffer_usage(
    _heap: D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    bda: bool,
) -> vk::BufferUsageFlags {
    // D3D12 heaps do not restrict what a buffer is bound as (an upload-heap
    // buffer is a constant buffer as often as a readback one is a copy
    // target), so the buffer gets every usage the device may need.
    let mut usage = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let _ = desc;
    if !bda {
        usage &= !vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    usage
}

fn image_usage(desc: &D3D12_RESOURCE_DESC) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if desc
        .Flags
        .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    // TODO(port): typeless resources are viewed as other formats, which
    // needs `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`; without it only views of
    // the creation format are valid.
    let _ = is_typeless(desc.Format);
    usage
}

fn sample_count(desc: &D3D12_RESOURCE_DESC) -> vk::SampleCountFlags {
    match desc.SampleDesc.Count.max(1) {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// The image description of a 1D/2D/3D texture resource.
pub fn image_info(name: &str, desc: &D3D12_RESOURCE_DESC, location: Location) -> ImageInfo {
    let view_type = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        vk::ImageViewType::TYPE_1D
    } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        vk::ImageViewType::TYPE_3D
    } else {
        vk::ImageViewType::TYPE_2D
    };
    let (depth, layers) = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (desc.DepthOrArraySize.max(1) as u32, 1)
    } else {
        (1, desc.DepthOrArraySize.max(1) as u32)
    };
    let mips = desc.MipLevels.max(1) as u32;
    let mut info = ImageInfo {
        name: name.to_string(),
        format: vk_format(desc.Format),
        width: (desc.Width.max(1)).min(u32::MAX as u64) as u32,
        height: desc.Height.max(1),
        depth,
        mip_levels: mips,
        array_layers: layers,
        samples: sample_count(desc),
        usage: image_usage(desc),
        // TODO(port): `D3D12_TEXTURE_LAYOUT_ROW_MAJOR` asks for linear tiling;
        // copies already go through placed footprints, so optimal tiling is
        // used for every texture.
        tiling: vk::ImageTiling::OPTIMAL,
        location,
        view_type,
    };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D && desc.DepthOrArraySize > 1 {
        // A 2D array views as one 2D image per layer by default.
        info.view_type = vk::ImageViewType::TYPE_2D;
    }
    info
}

fn make_state(
    device: &Device,
    desc: D3D12_RESOURCE_DESC,
    heap_properties: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    backing: Backing,
    initial: D3D12_RESOURCE_STATES,
) -> ResourceState {
    let address = match &backing {
        Backing::Buffer(BufferBacking::Committed(buffer)) => buffer.device_address().unwrap_or(0),
        Backing::Buffer(BufferBacking::Placed(buffer)) => buffer.device_address().unwrap_or(0),
        Backing::Image(_) => 0,
    };
    // The first barrier from an initial state is a transition from the
    // initial layout; D3D12's initial state is what the resource is in.
    let layout = if matches!(backing, Backing::Image(_)) {
        vk::ImageLayout::UNDEFINED
    } else {
        vk::ImageLayout::UNDEFINED
    };
    ResourceState {
        device: device.clone(),
        desc,
        heap_properties,
        heap_flags,
        backing,
        state: AtomicI32::new(initial.0),
        layout: AtomicI32::new(layout.as_raw()),
        address: AtomicU64::new(address),
        mapped: Mutex::new(None),
        views: Mutex::new(Vec::new()),
    }
}

/// Makes a committed resource: memory of the heap type, with the buffer or
/// image the description asks for.
pub fn committed(
    device: &Device,
    heap_properties: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    name: &str,
) -> Result<ResourceState> {
    let where_ = location(heap_properties);
    let backing = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let usage = buffer_usage(
            heap_properties,
            &desc,
            device.features().buffer_device_address,
        );
        let buffer = Buffer::new(device, name, desc.Width.max(1), usage, where_)
            .map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
        Backing::Buffer(BufferBacking::Committed(buffer))
    } else {
        let info = image_info(name, &desc, where_);
        let image = Image::new(device, &info).map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
        Backing::Image(ImageBacking::Committed(image))
    };
    Ok(make_state(
        device,
        desc,
        heap_properties,
        heap_flags,
        backing,
        initial,
    ))
}

/// Makes a placed resource: a buffer or image bound at `offset` in `block`.
pub fn placed(
    device: &Device,
    block: &MemoryBlock,
    offset: u64,
    heap_properties: D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: D3D12_RESOURCE_DESC,
    initial: D3D12_RESOURCE_STATES,
    name: &str,
) -> Result<ResourceState> {
    let backing = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let usage = buffer_usage(
            heap_properties,
            &desc,
            device.features().buffer_device_address,
        );
        let buffer = PlacedBuffer::new(block, name, desc.Width.max(1), usage, offset)
            .map_err(|_| Error::from_hresult(E_INVALIDARG))?;
        Backing::Buffer(BufferBacking::Placed(buffer))
    } else {
        let info = image_info(name, &desc, location(heap_properties));
        let image = PlacedImage::new(block, &info, offset)
            .map_err(|_| Error::from_hresult(E_INVALIDARG))?;
        Backing::Image(ImageBacking::Placed(image))
    };
    Ok(make_state(
        device,
        desc,
        heap_properties,
        heap_flags,
        backing,
        initial,
    ))
}

/// Makes a resource for one image of a swapchain.
///
/// The image and its view belong to the swapchain: this resource tracks the
/// image's D3D12 state and Vulkan layout for the barriers of the command
/// lists that draw into it, but never frees it (the swapchain does, after
/// the resource is released).
pub fn swapchain_image(
    device: &Device,
    image: vk::Image,
    view: vk::ImageView,
    format: DXGI_FORMAT,
    extent: vk::Extent2D,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: extent.width.max(1) as u64,
        Height: extent.height.max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let heap_properties = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let backing = Backing::Image(ImageBacking::Swapchain {
        image,
        view,
        format,
        extent,
    });
    let state = make_state(
        device,
        desc,
        heap_properties,
        D3D12_HEAP_FLAGS::default(),
        backing,
        D3D12_RESOURCE_STATE_COMMON,
    );
    ID3D12Resource {
        object: Arc::new(Object {
            kind: super::Kind::Resource(state),
        }),
    }
}

/// Converts a `D3D12_RESOURCE_DESC1` to the base description.
pub fn desc_of_desc1(desc: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
    }
}

/// Whether a description is the buffer shape.
pub fn is_buffer_desc(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
}

/// The range a `Map`/`Unmap` covers: `[begin, end)` clamped to `size`, with a
/// null range meaning everything and an end of 0 meaning everything after
/// `begin` (D3D12's convention).
pub fn range_bounds(range: Option<&D3D12_RANGE>, size: u64) -> (u64, u64) {
    match range {
        None => (0, size),
        Some(range) => {
            let begin = (range.Begin as u64).min(size);
            let end = if range.End == 0 {
                size
            } else {
                (range.End as u64).min(size)
            };
            (begin, end.max(begin))
        }
    }
}

impl ID3D12Resource {
    /// The Vulkan buffer behind the resource, if it is one.
    pub fn buffer(&self) -> Option<vk::Buffer> {
        self.resource_state().buffer()
    }

    /// The Vulkan image behind the resource, if it is one.
    pub fn image(&self) -> Option<vk::Image> {
        self.resource_state().image()
    }

    /// The GPU virtual address (buffers only, 0 for textures).
    pub fn address(&self) -> u64 {
        self.resource_state().gpu_address()
    }

    /// The D3D12 state tracked for barriers.
    pub fn state(&self) -> D3D12_RESOURCE_STATES {
        self.resource_state().state()
    }

    /// The tracked image layout (textures).
    pub fn layout(&self) -> vk::ImageLayout {
        self.resource_state().layout()
    }

    /// Records the state and layout after a barrier.
    pub fn set_tracked(&self, state: D3D12_RESOURCE_STATES, layout: vk::ImageLayout) {
        let resource = self.resource_state();
        resource.set_state(state);
        resource.set_layout(layout);
    }

    /// The resource description.
    pub fn GetDesc(&self) -> D3D12_RESOURCE_DESC {
        self.resource_state().desc()
    }

    /// The heap properties it was made with.
    pub fn GetHeapProperties(
        &self,
        heap_properties: Option<*mut D3D12_HEAP_PROPERTIES>,
        heap_flags: Option<*mut D3D12_HEAP_FLAGS>,
    ) -> Result<()> {
        let state = self.resource_state();
        if let Some(out) = heap_properties
            && !out.is_null()
        {
            // SAFETY: the caller's out pointer.
            unsafe { *out = state.heap_properties() };
        }
        if let Some(out) = heap_flags
            && !out.is_null()
        {
            // SAFETY: the caller's out pointer.
            unsafe { *out = state.heap_flags() };
        }
        Ok(())
    }

    /// The device that made it.
    pub fn GetDevice<T>(&self, result__: *mut Option<T>) -> Result<()>
    where
        T: crate::core::FromObject,
    {
        let device = ID3D12Device::from_vulkan(self.resource_state().device.clone());
        let made = T::try_from_object(device.object_ptr().cast())?;
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        // SAFETY: the caller's out pointer.
        unsafe { *result__ = Some(made) };
        Ok(())
    }

    /// The GPU virtual address (0 for textures, as D3D12).
    pub fn GetGPUVirtualAddress(&self) -> u64 {
        self.resource_state().gpu_address()
    }

    /// Maps the resource for CPU access.
    ///
    /// Host-visible memory (upload and readback heaps) is mapped directly.
    /// GPU-only buffers are mapped through a host-visible staging copy that
    /// `Unmap` uploads, so write-then-unmap works as on D3D12.
    pub fn Map(
        &self,
        subresource: u32,
        preadrange: Option<*const D3D12_RANGE>,
        ppdata: Option<*mut *mut core::ffi::c_void>,
    ) -> Result<()> {
        let state = self.resource_state();
        if !state.is_buffer() || subresource != 0 {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let size = state.size();
        // SAFETY: the caller passes a range, when it passes one.
        let range = preadrange.and_then(|range| unsafe { range.as_ref() }.copied());
        let (begin, end) = range_bounds(range.as_ref(), size);
        let len = (end - begin).max(1);
        let mut mapped = state
            .mapped
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if mapped.is_some() {
            return Err(Error::from_hresult(E_FAIL));
        }
        let (pointer, staging) = match state.host_ptr() {
            Some(pointer) => {
                // SAFETY: the mapping covers the resource.
                (
                    unsafe { pointer.as_ptr().add(begin as usize) } as usize,
                    None,
                )
            }
            None => {
                let staging = Buffer::new(
                    &state.device,
                    "map staging",
                    len,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    Location::CpuToGpu,
                )
                .map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
                let pointer = staging
                    .mapped_ptr()
                    .map(|pointer| pointer.as_ptr() as usize)
                    .ok_or_else(|| Error::from_hresult(E_FAIL))?;
                (pointer, Some(staging))
            }
        };
        *mapped = Some(Mapping {
            pointer,
            begin,
            len,
            staging,
        });
        if let Some(out) = ppdata
            && !out.is_null()
        {
            // SAFETY: the caller's out pointer.
            unsafe { *out = pointer as *mut core::ffi::c_void };
        }
        Ok(())
    }

    /// Ends a mapping, uploading a staging copy for GPU-only memory.
    pub fn Unmap(&self, subresource: u32, pwrittenrange: Option<*const D3D12_RANGE>) {
        let state = self.resource_state();
        if subresource != 0 {
            return;
        }
        let mapping = state
            .mapped
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some(mapping) = mapping else { return };
        let Some(staging) = mapping.staging else {
            return;
        };
        // SAFETY: the caller passes a range, when it passes one.
        let range = pwrittenrange.and_then(|range| unsafe { range.as_ref() }.copied());
        let (begin, end) = match range.as_ref() {
            None => (mapping.begin, mapping.begin + mapping.len),
            Some(range) => {
                let begin = (range.Begin as u64).clamp(mapping.begin, mapping.begin + mapping.len);
                let end = if range.End == 0 {
                    begin
                } else {
                    (range.End as u64).clamp(begin, mapping.begin + mapping.len)
                };
                (begin, end)
            }
        };
        if end <= begin {
            return;
        }
        // TODO(port): the upload's barrier is generic; a Map/Unmap does not
        // change the D3D12 tracked state.
        let region = vk::BufferCopy::default()
            .src_offset(begin - mapping.begin)
            .dst_offset(begin)
            .size(end - begin);
        let _ = upload_into(state, &staging, region);
    }
}

fn upload_into(state: &ResourceState, staging: &Buffer, region: vk::BufferCopy) -> Result<()> {
    let buffer = state.buffer().ok_or_else(|| Error::from_hresult(E_FAIL))?;
    larp_vk::commands::immediate(&state.device, state.device.graphics_queue(), |list| {
        list.full_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        list.copy_buffer(staging.handle(), buffer, &[region]);
        Ok(())
    })
    .map_err(|_| Error::from_hresult(E_FAIL))
}

impl ID3D12Resource {
    /// The resource behind the interface.
    pub fn resource_state(&self) -> &ResourceState {
        match &self.object().kind {
            super::Kind::Resource(state) => state,
            _ => unreachable!("the interface kind matches the object"),
        }
    }

    /// The Arc of the object, for internal use.
    fn object(&self) -> &Arc<Object> {
        // The field is private to the parent module, which this one is
        // a child of.
        &self.object
    }
}

impl super::ID3D12Device {
    /// Creates a resource with its own memory.
    pub fn CreateCommittedResource<T>(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialresourcestate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: Option<*const crate::Win32::Graphics::Direct3D12::D3D12_CLEAR_VALUE>,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        T: crate::core::FromObject,
    {
        let _ = poptimizedclearvalue;
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        // SAFETY: the caller passes valid descriptions.
        let (Some(heap), Some(desc)) = (unsafe { pheapproperties.as_ref() }, unsafe {
            pdesc.as_ref()
        }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let state = committed(
            &device,
            *heap,
            heapflags,
            *desc,
            initialresourcestate,
            "committed resource",
        )?;
        let resource = ID3D12Resource {
            object: std::sync::Arc::new(Object {
                kind: super::Kind::Resource(state),
            }),
        };
        super::d3d12_desc::register_resource(&self.object_arc(), &resource.object_arc());
        let made = T::try_from_object(resource.object_ptr().cast())?;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = Some(made) };
        Ok(())
    }

    /// Creates a resource with its own memory, with the extended description.
    #[allow(clippy::too_many_arguments)]
    pub fn CreateCommittedResource3<P5, T>(
        &self,
        pheapproperties: *const D3D12_HEAP_PROPERTIES,
        heapflags: D3D12_HEAP_FLAGS,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initiallayout: crate::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT,
        poptimizedclearvalue: Option<*const crate::Win32::Graphics::Direct3D12::D3D12_CLEAR_VALUE>,
        pprotectedsession: P5,
        pcastableformats: Option<&[DXGI_FORMAT]>,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        P5: crate::core::Param<crate::Win32::Graphics::Direct3D12::ID3D12ProtectedResourceSession>,
        T: crate::core::FromObject,
    {
        let _ = (initiallayout, pprotectedsession, pcastableformats);
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let base = desc_of_desc1(desc);
        // The layout is the initial state's layout; the state itself is the
        // legacy one derived from it.
        let initial = D3D12_RESOURCE_STATES(0);
        self.CreateCommittedResource(
            pheapproperties,
            heapflags,
            &base,
            initial,
            poptimizedclearvalue,
            result__,
        )
    }
}

impl super::ID3D12Device {
    /// Creates a resource placed in a heap at `heapoffset`.
    pub fn CreatePlacedResource<P0, T>(
        &self,
        pheap: P0,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC,
        initialstate: D3D12_RESOURCE_STATES,
        poptimizedclearvalue: Option<*const crate::Win32::Graphics::Direct3D12::D3D12_CLEAR_VALUE>,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        P0: crate::core::Param<super::ID3D12Heap>,
        T: crate::core::FromObject,
    {
        let _ = poptimizedclearvalue;
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let Some(heap) = pheap.param() else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let heap_state = heap.heap_state();
        let state = placed(
            &device,
            &heap_state.block,
            heapoffset,
            heap_state.properties(),
            heap_state.flags(),
            *desc,
            initialstate,
            "placed resource",
        )?;
        let resource = ID3D12Resource {
            object: std::sync::Arc::new(Object {
                kind: super::Kind::Resource(state),
            }),
        };
        super::d3d12_desc::register_resource(&self.object_arc(), &resource.object_arc());
        let made = T::try_from_object(resource.object_ptr().cast())?;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = Some(made) };
        Ok(())
    }

    /// Creates a resource placed in a heap, with the extended description.
    #[allow(clippy::too_many_arguments)]
    pub fn CreatePlacedResource2<P0, T>(
        &self,
        pheap: P0,
        heapoffset: u64,
        pdesc: *const D3D12_RESOURCE_DESC1,
        initiallayout: crate::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT,
        poptimizedclearvalue: Option<*const crate::Win32::Graphics::Direct3D12::D3D12_CLEAR_VALUE>,
        pcastableformats: Option<&[DXGI_FORMAT]>,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        P0: crate::core::Param<super::ID3D12Heap>,
        T: crate::core::FromObject,
    {
        let _ = (initiallayout, pcastableformats);
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let base = desc_of_desc1(desc);
        self.CreatePlacedResource(
            pheap,
            heapoffset,
            &base,
            D3D12_RESOURCE_STATES(0),
            poptimizedclearvalue,
            result__,
        )
    }
}

/// Reads the resource behind an optional interface.
pub fn of(resource: &Option<ID3D12Resource>) -> Option<&ResourceState> {
    resource.as_ref().map(|resource| resource.resource_state())
}

/// Whether a `DXGI_FORMAT` is a depth format, for view creation.
pub fn depth_format(format: DXGI_FORMAT) -> bool {
    is_depth(format)
}

/// The aspect mask of a format, for view creation.
pub fn format_aspect(format: DXGI_FORMAT) -> vk::ImageAspectFlags {
    aspect(format)
}

/// The alignment D3D12 requires of a copyable row pitch.
pub const COPYABLE_ROW_ALIGNMENT: u64 = 256;
/// The alignment D3D12 requires of each subresource's placement in a buffer.
pub const COPYABLE_PLACEMENT_ALIGNMENT: u64 = 512;

/// Rounds `value` up to `alignment` (a power of two).
pub fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// The mip level and array layer a D3D12 subresource index names.
///
/// A 2D/1D texture's subresources are ordered mip-major within each array
/// slice (`mip + layer * MipLevels`); a 3D texture has one subresource per
/// mip level and no layers.
pub fn subresource_levels(desc: &D3D12_RESOURCE_DESC, subresource: u32) -> (u32, u32) {
    let mips = u32::from(desc.MipLevels.max(1));
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (subresource.min(mips.saturating_sub(1)), 0)
    } else {
        (subresource % mips, subresource / mips)
    }
}

/// The extent of `mip` of a texture: width, height and depth (1 for arrays).
pub fn subresource_extent(desc: &D3D12_RESOURCE_DESC, mip: u32) -> (u32, u32, u32) {
    let width = ((desc.Width.max(1) >> mip).max(1)).min(u32::MAX as u64) as u32;
    let height = (desc.Height.max(1) >> mip).max(1);
    let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (desc.DepthOrArraySize.max(1) >> mip).max(1) as u32
    } else {
        1
    };
    (width, height, depth)
}

/// The bytes of one row of an uncompressed format, or of one block row of a
/// block-compressed one, before the 256-byte pitch alignment.
fn row_bytes(format: DXGI_FORMAT, width: u32) -> (u64, u32) {
    // Block-compressed formats copy whole 4x4 blocks per row; everything
    // else is one texel per column.
    let block = |bytes: u64| (width.div_ceil(4) as u64 * bytes, width.div_ceil(4));
    match vk_format(format) {
        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC1_RGB_UNORM_BLOCK
        | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => block(8),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => block(16),
        _ => {
            let texel = crate::d3d12::d3d12_format::texel_size(format).unwrap_or(4);
            (width as u64 * texel, width)
        }
    }
}

/// The copyable footprint of a subresource: the row pitch, the number of
/// rows, and the bytes it occupies.
///
/// The row pitch is aligned to D3D12's 256 bytes and the rows are the
/// subresource's height (the block rows for a compressed format), so a
/// buffer made with [`copyable_footprint`] can be copied with
/// `CopyTextureRegion`.
pub fn copyable_footprint(
    desc: &D3D12_RESOURCE_DESC,
    subresource: u32,
) -> (crate::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, u32, u64) {
    let (mip, _) = subresource_levels(desc, subresource);
    let (width, height, depth) = subresource_extent(desc, mip);
    let (row, rows_per_slice) = row_bytes(desc.Format, width);
    let row_pitch = align_up(row, COPYABLE_ROW_ALIGNMENT).max(COPYABLE_ROW_ALIGNMENT);
    let footprint = crate::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT {
        Format: desc.Format,
        Width: width,
        Height: height,
        Depth: depth.max(1),
        RowPitch: row_pitch.min(u32::MAX as u64) as u32,
    };
    let rows = rows_per_slice.saturating_mul(depth.max(1));
    (footprint, rows.max(1), row_pitch * u64::from(rows.max(1)))
}

/// The full subresource range of a resource.
pub fn full_range(state: &ResourceState) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(format_aspect(state.desc.Format))
        .base_mip_level(0)
        .level_count(state.desc.MipLevels.max(1) as u32)
        .base_array_layer(0)
        .layer_count(
            if state.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                state.desc.DepthOrArraySize.max(1) as u32
            },
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    fn desc() -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 32,
            Height: 32,
            DepthOrArraySize: 2,
            MipLevels: 2,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        }
    }

    /// A copyable row pitch is the texel row rounded up to 256 bytes, and the
    /// mip's extent shrinks with its level.
    #[test]
    fn copyable_footprints_shrink_with_the_mip_and_align_rows() {
        let desc = desc();
        let (base, rows, bytes) = copyable_footprint(&desc, 0);
        assert_eq!((base.Width, base.Height, base.Depth), (32, 32, 1));
        assert_eq!(base.RowPitch, 256, "32 RGBA texels round up to 256");
        assert_eq!(rows, 32);
        assert_eq!(bytes, 256 * 32);
        // Subresource 1 is mip 1 of layer 0: 16x16, still a 256-byte pitch.
        let (mip, rows, bytes) = copyable_footprint(&desc, 1);
        assert_eq!((mip.Width, mip.Height, mip.Depth), (16, 16, 1));
        assert_eq!(mip.RowPitch, 256);
        assert_eq!(rows, 16);
        assert_eq!(bytes, 256 * 16);
        // Subresource 2 is layer 1's mip 0, the same shape as subresource 0.
        let (layer, _, _) = copyable_footprint(&desc, 2);
        assert_eq!((layer.Width, layer.Height), (32, 32));
        assert_eq!(subresource_levels(&desc, 2), (0, 1));
    }

    /// The placement alignment D3D12 requires is 512 bytes.
    #[test]
    fn placements_round_up_to_512() {
        assert_eq!(align_up(0, COPYABLE_PLACEMENT_ALIGNMENT), 0);
        assert_eq!(align_up(1, COPYABLE_PLACEMENT_ALIGNMENT), 512);
        assert_eq!(align_up(8192, COPYABLE_PLACEMENT_ALIGNMENT), 8192);
        assert_eq!(align_up(8193, COPYABLE_PLACEMENT_ALIGNMENT), 8704);
        assert_eq!(align_up(129, COPYABLE_ROW_ALIGNMENT), 256);
    }
}
