//! `DXGI` values used as data, and the factory, adapter and swap chain.
//!
//! The console's format numbers are not DXGI's; larp-gpu maps them itself
//! (`resource::pc_format`), so [`crate::dxgi_types`] only carries the PC
//! values it compares against.
//!
//! The objects are real on the Vulkan host: a factory enumerates the
//! physical devices as adapters, and a swap chain made for an `HWND` is a
//! `VK_KHR_swapchain` on the surface of that window (the X11 window the
//! window table opened for the handle). The back buffers are D3D12
//! resources over the swap chain images, and `Present` transitions the
//! acquired image to `PRESENT_SRC` and hands it to the presentation engine
//! with the swap chain's acquire/present semaphores.
//!
//! As with the D3D12 interfaces, the DXGI objects are reference-counted
//! values behind interface pointers; their state lives in side tables keyed
//! by the object's address, so every interface version of one object (the
//! `IDXGIFactory2` and the `IDXGIFactory6` cast from it) sees the same
//! state.

pub use crate::dxgi_types::*;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use ash::vk;

use larp_vk::commands::{CommandList, CommandPool};
use larp_vk::device::Device;
use larp_vk::instance::{Instance, InstanceOptions};
use larp_vk::swapchain::{Swapchain, SwapchainOptions};

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_RESOURCE_STATE_PRESENT,
    HasObject, ID3D12CommandQueue, ID3D12Device, ID3D12Resource, Object, ObjectInterface,
};
use crate::core::{Error, FromObject, Interface, Result};
use crate::d3d12::d3d12_format::vk_format;

/// The requested adapter or output does not exist (`DXGI_ERROR_NOT_FOUND`).
pub const DXGI_ERROR_NOT_FOUND: HRESULT = HRESULT(0x887A_0002u32 as i32);
/// The device was removed (`DXGI_ERROR_DEVICE_REMOVED`).
pub const DXGI_ERROR_DEVICE_REMOVED: HRESULT = HRESULT(0x887A_0005u32 as i32);

/// The key of an interface's object in a side table: the address of the
/// reference-counted object, shared by every interface version of it.
fn key(object: &impl HasObject) -> usize {
    Arc::as_ptr(&object.object_arc()) as usize
}

/// One enumerated adapter, as the physical device describes it.
#[derive(Clone)]
struct AdapterState {
    name: String,
    vendor_id: u32,
    device_id: u32,
    device_type: vk::PhysicalDeviceType,
    device_local_bytes: usize,
    luid: LUID,
}

/// What a factory holds: the instance adapters are enumerated from (made on
/// first use) and the adapters themselves.
#[derive(Default)]
struct FactoryState {
    instance: Option<Instance>,
    adapters: Vec<AdapterState>,
}

/// The presentation state of a swap chain.
///
/// The field order is the destruction order: the back buffer resources name
/// images of `swapchain`, and `window` owns the display connection the
/// surface was made on, so both must outlive the buffers.
struct SwapchainState {
    /// One resource per image, made on first `GetBuffer`.
    buffers: Vec<Option<ID3D12Resource>>,
    /// The barrier list Present records into, and the pool it came from.
    list: CommandList,
    /// Each image's Vulkan layout, tracked across acquires and presents.
    layouts: Vec<vk::ImageLayout>,
    /// The Vulkan swap chain: images, views and the acquire/present
    /// semaphores.
    swapchain: Swapchain,
    /// The queue Present submits through.
    queue: ID3D12CommandQueue,
    /// The Vulkan device the swap chain presents on.
    device: Device,
    /// The X11 window behind the `HWND` (the surface's display connection).
    window: Arc<crate::Win32::ui::NativeWindow>,
    /// The format `GetBuffer` hands out (the surface's, as DXGI).
    format: DXGI_FORMAT,
    /// The Vulkan format the swap chain was made with.
    vk_format: vk::Format,
    /// The image extent.
    extent: vk::Extent2D,
    /// The acquired image.
    current: u32,
    /// The queue timeline value of the last present submission: the list is
    /// only reused after it completes.
    submitted: Option<u64>,
}

/// The process's factories, by object address.
fn factories() -> &'static Mutex<HashMap<usize, (Weak<Object>, FactoryState)>> {
    static FACTORIES: OnceLock<Mutex<HashMap<usize, (Weak<Object>, FactoryState)>>> =
        OnceLock::new();
    FACTORIES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The process's adapters, by object address.
fn adapters() -> &'static Mutex<HashMap<usize, (Weak<Object>, AdapterState)>> {
    static ADAPTERS: OnceLock<Mutex<HashMap<usize, (Weak<Object>, AdapterState)>>> = OnceLock::new();
    ADAPTERS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The process's swap chains, by object address.
fn swapchains() -> &'static Mutex<HashMap<usize, (Weak<Object>, SwapchainState)>> {
    static SWAPCHAINS: OnceLock<Mutex<HashMap<usize, (Weak<Object>, SwapchainState)>>> =
        OnceLock::new();
    SWAPCHAINS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Drops the state of objects nothing references any more (a swap chain's
/// Vulkan objects are freed here, mutex-serialized like every Xlib use).
fn reap_dead() {
    factories()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, (object, _)| object.strong_count() > 0);
    adapters()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, (object, _)| object.strong_count() > 0);
    swapchains()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|_, (object, _)| object.strong_count() > 0);
}

/// Runs `f` on a swap chain's state, if the object is one.
fn with_swapchain<R>(
    swapchain: &impl HasObject,
    f: impl FnOnce(&mut SwapchainState) -> R,
) -> Option<R> {
    reap_dead();
    let key = key(swapchain);
    swapchains()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&key)
        .map(|(_, state)| f(state))
}

/// Makes a factory object (and its side-table state).
fn make_factory<T: ObjectInterface>() -> Result<T> {
    reap_dead();
    let factory: IDXGIFactory2 = crate::Win32::Graphics::Direct3D12::make_marker()?;
    let object = factory.object_arc();
    factories()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            Arc::as_ptr(&object) as usize,
            (Arc::downgrade(&object), FactoryState::default()),
        );
    T::from_object(object)
}

/// Fills a factory's adapter list from the Vulkan instance, once.
fn ensure_adapters(state: &mut FactoryState) {
    if !state.adapters.is_empty() {
        return;
    }
    if state.instance.is_none() {
        state.instance = Instance::new(&InstanceOptions::from_env()).ok();
    }
    let Some(instance) = &state.instance else {
        return;
    };
    let Ok(physical_devices) = instance.physical_devices() else {
        return;
    };
    for (index, physical) in physical_devices.into_iter().enumerate() {
        // SAFETY: the instance and the physical device are alive.
        let properties = unsafe { instance.raw().get_physical_device_properties(physical) };
        // SAFETY: as above.
        let memory = unsafe { instance.raw().get_physical_device_memory_properties(physical) };
        let device_local = memory
            .memory_heaps_as_slice()
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .sum::<u64>();
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("Vulkan device {index}"));
        state.adapters.push(AdapterState {
            name,
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            device_type: properties.device_type,
            device_local_bytes: device_local.min(usize::MAX as u64) as usize,
            // The same derivation as `ID3D12Device::GetAdapterLuid`, so a
            // factory's adapter matches the device made on it.
            luid: LUID::new(
                properties.device_id ^ (properties.vendor_id << 16),
                properties.vendor_id as i32,
            ),
        });
    }
}

/// The adapter at `index` of a factory, as an `IDXGIAdapter1` object.
fn adapter_at(factory: &impl HasObject, index: u32) -> Result<IDXGIAdapter1> {
    reap_dead();
    let found = {
        let mut table = factories().lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, state)) = table.get_mut(&key(factory)) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        ensure_adapters(state);
        state.adapters.get(index as usize).cloned()
    };
    let Some(adapter) = found else {
        return Err(Error::from_hresult(DXGI_ERROR_NOT_FOUND));
    };
    let interface: IDXGIAdapter1 = crate::Win32::Graphics::Direct3D12::make_marker()?;
    let object = interface.object_arc();
    adapters()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            Arc::as_ptr(&object) as usize,
            (Arc::downgrade(&object), adapter),
        );
    Ok(interface)
}

/// The adapter state behind an adapter interface.
fn adapter_state(adapter: &impl HasObject) -> Option<AdapterState> {
    reap_dead();
    let key = key(adapter);
    adapters()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .map(|(_, state)| state.clone())
}

/// `IDXGIFactory1::EnumAdapters1`.
pub fn factory_adapter(factory: &IDXGIFactory1, index: u32) -> Result<IDXGIAdapter1> {
    adapter_at(factory, index)
}

/// `IDXGIFactory4::EnumAdapterByLuid`.
pub fn factory_adapter_by_luid<T: FromObject>(factory: &IDXGIFactory4, luid: LUID) -> Result<T> {
    reap_dead();
    let index = {
        let mut table = factories().lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, state)) = table.get_mut(&key(factory)) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        ensure_adapters(state);
        state.adapters.iter().position(|adapter| adapter.luid == luid)
    };
    let Some(index) = index else {
        return Err(Error::from_hresult(DXGI_ERROR_NOT_FOUND));
    };
    let adapter = adapter_at(factory, index as u32)?;
    T::try_from_object(adapter.object_ptr().cast())
}

/// `IDXGIFactory6::EnumAdapterByGpuPreference` (the preference only orders
/// the list; Vulkan already puts the best device first).
pub fn factory_adapter_by_preference<T: FromObject>(
    factory: &IDXGIFactory6,
    index: u32,
    _preference: DXGI_GPU_PREFERENCE,
) -> Result<T> {
    let adapter = adapter_at(factory, index)?;
    T::try_from_object(adapter.object_ptr().cast())
}

/// `IDXGIAdapter(1|3)::GetDesc1`.
pub fn adapter_desc1(adapter: &impl HasObject) -> Result<DXGI_ADAPTER_DESC1> {
    let Some(state) = adapter_state(adapter) else {
        return Err(Error::from_hresult(E_INVALIDARG));
    };
    let mut desc = DXGI_ADAPTER_DESC1 {
        VendorId: state.vendor_id,
        DeviceId: state.device_id,
        DedicatedVideoMemory: state.device_local_bytes,
        SharedSystemMemory: state.device_local_bytes / 2,
        AdapterLuid: state.luid,
        Flags: if state.device_type == vk::PhysicalDeviceType::CPU {
            DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32
        } else {
            0
        },
        ..Default::default()
    };
    for (slot, unit) in desc
        .Description
        .iter_mut()
        .take(127)
        .zip(state.name.encode_utf16())
    {
        *slot = unit;
    }
    Ok(desc)
}

/// `IDXGIAdapter(1|3)::QueryVideoMemoryInfo` (the whole device-local budget;
/// Vulkan does not report per-process usage here).
pub fn adapter_memory_info(
    adapter: &impl HasObject,
    _node: u32,
    group: DXGI_MEMORY_SEGMENT_GROUP,
    info: *mut DXGI_QUERY_VIDEO_MEMORY_INFO,
) -> Result<()> {
    let Some(state) = adapter_state(adapter) else {
        return Err(Error::from_hresult(E_INVALIDARG));
    };
    if info.is_null() {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    let budget = if group == DXGI_MEMORY_SEGMENT_GROUP_LOCAL {
        state.device_local_bytes as u64
    } else {
        // Non-local is the host's memory; report what the device shares.
        (state.device_local_bytes / 2) as u64
    };
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        *info = DXGI_QUERY_VIDEO_MEMORY_INFO {
            Budget: budget,
            CurrentUsage: 0,
            AvailableForReservation: budget / 2,
            CurrentReservation: 0,
        }
    };
    Ok(())
}

/// The Vulkan device and command queue behind `pdevice`: a queue is what
/// D3D12 takes; a device stands in for its direct queue.
fn device_and_queue(pdevice: &Option<crate::core::IUnknown>) -> Result<(Device, ID3D12CommandQueue)> {
    let unknown = pdevice
        .as_ref()
        .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    if let Ok(queue) = unknown.cast::<ID3D12CommandQueue>() {
        let device = queue.vulkan_device();
        return Ok((device, queue));
    }
    let device = unknown.cast::<ID3D12Device>()?;
    let vulkan = device.vulkan().cloned().ok_or_else(|| Error::from_hresult(E_FAIL))?;
    let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    })?;
    Ok((vulkan, queue))
}

/// `IDXGIFactory2::CreateSwapChainForHwnd`.
///
/// The `HWND` must name a window with an X11 connection (see
/// [`crate::Win32::ui::CreateWindowExW`]), the device's instance must have
/// the window system's surface extension, and the queue must be able to
/// present to the surface.
///
/// # Safety
/// `pdesc`, when not null, must point to a live description.
pub unsafe fn create_swap_chain_for_hwnd(
    _factory: &IDXGIFactory2,
    pdevice: Option<crate::core::IUnknown>,
    hwnd: HWND,
    pdesc: *const DXGI_SWAP_CHAIN_DESC1,
    _pfullscreendesc: Option<*const DXGI_SWAP_CHAIN_FULLSCREEN_DESC>,
    _prestricttooutput: Option<IDXGIOutput>,
) -> Result<IDXGISwapChain1> {
    reap_dead();
    // SAFETY: the caller passes a live description (or null).
    let Some(desc) = (unsafe { pdesc.as_ref() }).copied() else {
        return Err(Error::from_hresult(E_INVALIDARG));
    };
    let (device, queue) = device_and_queue(&pdevice)?;
    let window = crate::Win32::ui::native_window(hwnd)
        .ok_or_else(|| Error::from_hresult(DXGI_ERROR_INVALID_CALL))?;
    // The instance must have enabled the surface extension of the window.
    let missing = crate::Win32::ui::instance_extensions(hwnd)
        .into_iter()
        .any(|extension| !device.instance().has_extension(&extension.to_string_lossy()));
    if missing {
        return Err(Error::from_hresult(DXGI_ERROR_UNSUPPORTED));
    }
    let surface = crate::Win32::ui::create_surface(hwnd, device.instance())
        .ok_or_else(|| Error::from_hresult(DXGI_ERROR_UNSUPPORTED))?;
    if !surface.supports(device.physical(), queue.vulkan_queue().family()) {
        return Err(Error::from_hresult(DXGI_ERROR_UNSUPPORTED));
    }
    let (window_width, window_height) = window.size();
    let width = if desc.Width == 0 { window_width } else { desc.Width };
    let height = if desc.Height == 0 { window_height } else { desc.Height };
    let mut swapchain = Swapchain::new(
        &device,
        surface,
        SwapchainOptions::new(width.max(1), height.max(1)).format(vk_format(desc.Format)),
    )
    .map_err(|_| Error::from_hresult(E_FAIL))?;
    let Some(current) = swapchain.acquire().map_err(|_| Error::from_hresult(E_FAIL))? else {
        return Err(Error::from_hresult(DXGI_ERROR_INVALID_CALL));
    };
    let vk_format = swapchain.format().format;
    let extent = swapchain.extent();
    let pool = CommandPool::new(&device, queue.vulkan_queue())
        .map_err(|_| Error::from_hresult(E_FAIL))?;
    let list = pool.one().map_err(|_| Error::from_hresult(E_FAIL))?;
    let images = swapchain.images().len();
    let state = SwapchainState {
        buffers: vec![None; images],
        list,
        layouts: vec![vk::ImageLayout::UNDEFINED; images],
        swapchain,
        queue,
        device,
        window,
        format: dxgi_format(vk_format),
        vk_format,
        extent,
        current,
        submitted: None,
    };
    let interface: IDXGISwapChain1 = crate::Win32::Graphics::Direct3D12::make_marker()?;
    let object = interface.object_arc();
    swapchains()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            Arc::as_ptr(&object) as usize,
            (Arc::downgrade(&object), state),
        );
    Ok(interface)
}

impl SwapchainState {
    /// The resource over image `index`, made on first use.
    fn buffer(&mut self, index: u32) -> Result<ID3D12Resource> {
        let images = self.swapchain.images();
        if index as usize >= images.len() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let slot = &mut self.buffers[index as usize];
        if let Some(resource) = slot {
            return Ok(resource.clone());
        }
        let resource = crate::d3d12::d3d12_resource::swapchain_image(
            &self.device,
            images[index as usize],
            self.swapchain.views()[index as usize],
            self.format,
            self.extent,
        );
        *slot = Some(resource.clone());
        Ok(resource)
    }

    /// Acquires the next image; `false` when the swap chain is out of date.
    fn acquire(&mut self) -> Result<bool> {
        match self.swapchain.acquire().map_err(|_| Error::from_hresult(E_FAIL))? {
            Some(index) => {
                self.current = index;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Recreates the swap chain (after a resize or an out of date present).
    ///
    /// As on Windows, the app must have released every back buffer it got
    /// from `GetBuffer` before this: the old resources are invalidated.
    fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        self.buffers.iter_mut().for_each(|buffer| *buffer = None);
        let options = SwapchainOptions::new(width.max(1), height.max(1)).format(self.vk_format);
        self.swapchain
            .recreate(options)
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        self.submitted = None;
        let images = self.swapchain.images().len();
        self.layouts = vec![vk::ImageLayout::UNDEFINED; images];
        self.extent = self.swapchain.extent();
        self.vk_format = self.swapchain.format().format;
        self.format = dxgi_format(self.vk_format);
        if !self.acquire()? {
            return Err(Error::from_hresult(E_FAIL));
        }
        Ok(())
    }

    /// Presents the acquired image: transitions it to `PRESENT_SRC`, submits
    /// the barrier with the acquire/present semaphores, presents, and
    /// acquires the next image.
    fn present(&mut self, _sync_interval: u32, _flags: DXGI_PRESENT) -> Result<()> {
        // The barrier list is only reused after its submission finished.
        // The previous present is normally long done by the time the next
        // frame is recorded (the swap chain's acquire paces us), so this is
        // a cheap check, not a wait, in the steady state.
        if let Some(value) = self.submitted
            && !self.queue.submission_complete(value)
            && !self.queue.wait_submission(value)
        {
            return Err(Error::from_hresult(E_FAIL));
        }
        self.submitted = None;
        let index = self.current as usize;
        let image = self.swapchain.images()[index];
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1);
        self.list.reset().map_err(|_| Error::from_hresult(E_FAIL))?;
        self.list.begin(true).map_err(|_| Error::from_hresult(E_FAIL))?;
        self.list.image_barrier_raw(
            image,
            range,
            self.layouts[index],
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::empty(),
        );
        self.list.end().map_err(|_| Error::from_hresult(E_FAIL))?;
        let value = self.queue.submit_binary(
            &[self.swapchain.acquire_semaphore()],
            &[self.swapchain.present_semaphore()],
            &[self.list.handle()],
        )?;
        self.layouts[index] = vk::ImageLayout::PRESENT_SRC_KHR;
        // Keep the back buffer resource's own tracking in step: its image is
        // in PRESENT_SRC now, whatever the command lists left it in.
        if let Some(resource) = &self.buffers[index] {
            resource.set_tracked(
                D3D12_RESOURCE_STATE_PRESENT,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
        }
        self.submitted = Some(value);
        let recreate = self
            .swapchain
            .present()
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        if recreate || !self.acquire()? {
            self.recreate(self.extent.width, self.extent.height)?;
        }
        Ok(())
    }
}

/// `IDXGISwapChain3::Present`.
pub fn swapchain_present(
    swapchain: &IDXGISwapChain3,
    sync_interval: u32,
    flags: DXGI_PRESENT,
) -> HRESULT {
    match with_swapchain(swapchain, |state| state.present(sync_interval, flags)) {
        Some(Ok(())) => S_OK,
        Some(Err(error)) => error.code(),
        None => DXGI_ERROR_INVALID_CALL,
    }
}

/// `IDXGISwapChain3::GetBuffer`.
pub fn swapchain_buffer<T: FromObject>(swapchain: &IDXGISwapChain3, index: u32) -> Result<T> {
    let resource = match with_swapchain(swapchain, |state| state.buffer(index)) {
        Some(result) => result?,
        None => return Err(Error::from_hresult(E_INVALIDARG)),
    };
    T::try_from_object(resource.object_ptr().cast())
}

/// `IDXGISwapChain3::GetCurrentBackBufferIndex`.
pub fn swapchain_current_index(swapchain: &IDXGISwapChain3) -> u32 {
    with_swapchain(swapchain, |state| state.current).unwrap_or(0)
}

/// `IDXGISwapChain3::ResizeBuffers`.
pub fn swapchain_resize(
    swapchain: &IDXGISwapChain3,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: DXGI_FORMAT,
    flags: DXGI_SWAP_CHAIN_FLAG,
) -> Result<()> {
    let _ = (buffer_count, flags);
    let result = with_swapchain(swapchain, |state| {
        let (width, height) = if width == 0 || height == 0 {
            state.window.size()
        } else {
            (width, height)
        };
        if new_format.0 != 0 {
            state.vk_format = vk_format(new_format);
        }
        state.recreate(width, height)
    });
    result.unwrap_or_else(|| Err(Error::from_hresult(E_INVALIDARG)))
}

/// `IDXGISwapChain3::SetColorSpace1` (the surface keeps its colour space;
/// HDR presentation is not wired yet).
pub fn swapchain_color_space(
    swapchain: &IDXGISwapChain3,
    color_space: DXGI_COLOR_SPACE_TYPE,
) -> Result<()> {
    let _ = color_space;
    with_swapchain(swapchain, |_| ()).ok_or_else(|| Error::from_hresult(E_INVALIDARG))
}

/// The DXGI format of a Vulkan format (the swap chain's, for the back
/// buffer resources).
fn dxgi_format(format: vk::Format) -> DXGI_FORMAT {
    match format {
        vk::Format::B8G8R8A8_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        vk::Format::B8G8R8A8_UNORM => DXGI_FORMAT_B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        vk::Format::R8G8B8A8_UNORM => DXGI_FORMAT_R8G8B8A8_UNORM,
        vk::Format::A2B10G10R10_UNORM_PACK32 => DXGI_FORMAT_R10G10B10A2_UNORM,
        vk::Format::R16G16B16A16_SFLOAT => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => DXGI_FORMAT_UNKNOWN,
    }
}

/// Makes a DXGI factory.
///
/// # Safety
/// As on Windows; nothing is dereferenced here.
pub unsafe fn CreateDXGIFactory1<T: ObjectInterface>() -> Result<T> {
    make_factory()
}

/// As [`CreateDXGIFactory1`]; `flags` only matter to DXGI's debug layer.
///
/// # Safety
/// As on Windows; nothing is dereferenced here.
pub unsafe fn CreateDXGIFactory2<T: ObjectInterface>(flags: DXGI_CREATE_FACTORY_FLAGS) -> Result<T> {
    let _ = flags;
    make_factory()
}

// DXGI interfaces (the marker implementations live beside the D3D12 ones).
pub use crate::Win32::Graphics::Direct3D12::{
    IDXGIAdapter, IDXGIAdapter1, IDXGIAdapter3, IDXGIDevice, IDXGIFactory1, IDXGIFactory2,
    IDXGIFactory4, IDXGIFactory5, IDXGIFactory6, IDXGIOutput, IDXGIOutput6, IDXGISwapChain1,
    IDXGISwapChain3,
};
