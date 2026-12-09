//! Surfaces, swapchains and presentation.
//!
//! The D3D12 host uses a DXGI swapchain on an `HWND`. On Linux the window
//! comes from the app layer and the surface from the window system
//! (Xlib/Xcb or Wayland here; Win32 is kept for cross-builds). The
//! swapchain itself is `VK_KHR_swapchain`, with FIFO by default (vsync) and
//! mailbox/imediate when asked.

use std::ffi::CStr;

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::device::Device;
use crate::instance::Instance;
use crate::sync::BinarySemaphore;
use crate::Result;

/// The instance extensions a window handle needs.
pub fn required_instance_extensions(
    window: &RawWindowHandle,
    display: &RawDisplayHandle,
) -> Vec<&'static CStr> {
    let mut extensions: Vec<&'static CStr> = Vec::new();
    match window {
        RawWindowHandle::Xlib(_) => extensions.push(vk::KHR_XLIB_SURFACE_NAME),
        RawWindowHandle::Xcb(_) => extensions.push(vk::KHR_XCB_SURFACE_NAME),
        RawWindowHandle::Wayland(_) => extensions.push(vk::KHR_WAYLAND_SURFACE_NAME),
        RawWindowHandle::Win32(_) => extensions.push(vk::KHR_WIN32_SURFACE_NAME),
        _ => {}
    }
    // Xlib and Xcb both live on the same display connection.
    match display {
        RawDisplayHandle::Xlib(_) | RawDisplayHandle::Xcb(_) => {
            if !extensions.contains(&vk::KHR_XLIB_SURFACE_NAME)
                && !extensions.contains(&vk::KHR_XCB_SURFACE_NAME)
            {
                extensions.push(vk::KHR_XLIB_SURFACE_NAME);
            }
        }
        RawDisplayHandle::Wayland(_) => {
            if !extensions.contains(&vk::KHR_WAYLAND_SURFACE_NAME) {
                extensions.push(vk::KHR_WAYLAND_SURFACE_NAME);
            }
        }
        _ => {}
    }
    extensions.push(vk::KHR_SURFACE_NAME);
    let mut unique: Vec<&'static CStr> = Vec::new();
    for extension in extensions {
        if !unique.contains(&extension) {
            unique.push(extension);
        }
    }
    unique
}

struct SurfaceInner {
    instance: Instance,
    surface: vk::SurfaceKHR,
    loader: ash::khr::surface::Instance,
}

impl Drop for SurfaceInner {
    fn drop(&mut self) {
        // SAFETY: the instance is kept alive and no swapchain on this
        // surface is alive (swapchains hold a clone).
        unsafe { self.loader.destroy_surface(self.surface, None) };
    }
}

/// A window-system surface, shared by reference count.
#[derive(Clone)]
pub struct Surface {
    inner: std::sync::Arc<SurfaceInner>,
}

impl Surface {
    /// The raw surface.
    pub fn handle(&self) -> vk::SurfaceKHR {
        self.inner.surface
    }

    /// The instance it belongs to.
    pub fn instance(&self) -> &Instance {
        &self.inner.instance
    }

    /// Creates the surface for a window and its display connection.
    ///
    /// The instance must have been made with
    /// [`required_instance_extensions`].
    pub fn new(
        instance: &Instance,
        window: &RawWindowHandle,
        display: &RawDisplayHandle,
    ) -> Result<Self> {
        let loader = ash::khr::surface::Instance::new(instance.entry(), instance.raw());
        let surface = unsafe {
            // SAFETY: the handles come from the live window system, and the
            // instance has the matching surface extension (the caller's
            // duty, documented).
            match (window, display) {
                (RawWindowHandle::Xlib(w), RawDisplayHandle::Xlib(d)) => {
                    let info = vk::XlibSurfaceCreateInfoKHR::default()
                        .dpy(d.display.map(|p| p.as_ptr().cast()).unwrap_or(std::ptr::null_mut()))
                        .window(w.window as _);
                    let xlib = ash::khr::xlib_surface::Instance::new(instance.entry(), instance.raw());
                    xlib.create_xlib_surface(&info, None)
                }
                (RawWindowHandle::Xcb(w), RawDisplayHandle::Xcb(d)) => {
                    let info = vk::XcbSurfaceCreateInfoKHR::default()
                        .connection(d.connection.map(|p| p.as_ptr().cast()).unwrap_or(std::ptr::null_mut()))
                        .window(w.window.get() as _);
                    let xcb = ash::khr::xcb_surface::Instance::new(instance.entry(), instance.raw());
                    xcb.create_xcb_surface(&info, None)
                }
                (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => {
                    let info = vk::WaylandSurfaceCreateInfoKHR::default()
                        .display(d.display.as_ptr().cast())
                        .surface(w.surface.as_ptr().cast());
                    let wayland =
                        ash::khr::wayland_surface::Instance::new(instance.entry(), instance.raw());
                    wayland.create_wayland_surface(&info, None)
                }
                (RawWindowHandle::Win32(w), _) => {
                    let info = vk::Win32SurfaceCreateInfoKHR::default()
                        .hinstance(w.hinstance.map(|v| v.get() as _).unwrap_or_default())
                        .hwnd(w.hwnd.get() as _);
                    let win32 = ash::khr::win32_surface::Instance::new(instance.entry(), instance.raw());
                    win32.create_win32_surface(&info, None)
                }
                _ => return Err(anyhow::anyhow!("unsupported window handle")),
            }
        }
        .map_err(|error| anyhow::anyhow!("creating a Vulkan surface: {error}"))?;
        Ok(Self {
            inner: std::sync::Arc::new(SurfaceInner {
                instance: instance.clone(),
                surface,
                loader,
            }),
        })
    }

    /// Whether the device can present to this surface on `family`.
    pub fn supports(&self, physical: vk::PhysicalDevice, family: u32) -> bool {
        // SAFETY: the surface and physical device are alive.
        unsafe {
            self.inner
                .loader
                .get_physical_device_surface_support(physical, family, self.inner.surface)
        }
        .unwrap_or(false)
    }

    /// The formats the surface offers.
    pub fn formats(&self, physical: vk::PhysicalDevice) -> Result<Vec<vk::SurfaceFormatKHR>> {
        // SAFETY: as above.
        unsafe { self.inner.loader.get_physical_device_surface_formats(physical, self.inner.surface) }
            .map_err(|error| anyhow::anyhow!("listing surface formats: {error}"))
    }

    /// The presentation modes the surface offers.
    pub fn present_modes(&self, physical: vk::PhysicalDevice) -> Result<Vec<vk::PresentModeKHR>> {
        // SAFETY: as above.
        unsafe {
            self.inner
                .loader
                .get_physical_device_surface_present_modes(physical, self.inner.surface)
        }
        .map_err(|error| anyhow::anyhow!("listing present modes: {error}"))
    }

    /// The surface's capabilities.
    pub fn capabilities(&self, physical: vk::PhysicalDevice) -> Result<vk::SurfaceCapabilitiesKHR> {
        // SAFETY: as above.
        unsafe { self.inner.loader.get_physical_device_surface_capabilities(physical, self.inner.surface) }
            .map_err(|error| anyhow::anyhow!("reading surface capabilities: {error}"))
    }
}

/// A swapchain and its images.
pub struct Swapchain {
    device: Device,
    surface: Surface,
    loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    /// Signalled when an acquired image is ready to draw into.
    acquire: BinarySemaphore,
    /// Signalled when drawing into an image is done, waited by present.
    present: Vec<BinarySemaphore>,
    /// The image index the last acquire returned.
    acquired: Option<u32>,
}

/// How a swapchain should be made.
#[derive(Clone, Copy, Debug)]
pub struct SwapchainOptions {
    pub width: u32,
    pub height: u32,
    /// Prefer this present mode when the surface has it.
    pub present_mode: vk::PresentModeKHR,
    /// Prefer this format when the surface has it.
    pub format: Option<vk::Format>,
    pub color_space: Option<vk::ColorSpaceKHR>,
    pub image_count: Option<u32>,
    /// Allow transparent presentation.
    pub composite_alpha: vk::CompositeAlphaFlagsKHR,
}

impl SwapchainOptions {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            present_mode: vk::PresentModeKHR::FIFO,
            format: None,
            color_space: None,
            image_count: None,
            composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        }
    }

    pub fn present_mode(mut self, mode: vk::PresentModeKHR) -> Self {
        self.present_mode = mode;
        self
    }

    pub fn format(mut self, format: vk::Format) -> Self {
        self.format = Some(format);
        self
    }

    pub fn composite_alpha(mut self, alpha: vk::CompositeAlphaFlagsKHR) -> Self {
        self.composite_alpha = alpha;
        self
    }
}

impl Swapchain {
    /// Makes a swapchain on `surface`.
    pub fn new(device: &Device, surface: Surface, options: SwapchainOptions) -> Result<Self> {
        Self::create(device, surface, options, vk::SwapchainKHR::null())
    }

    /// Makes a swapchain, retiring `old` in the same call (as Vulkan
    /// requires when a surface already has one).
    fn create(
        device: &Device,
        surface: Surface,
        options: SwapchainOptions,
        old: vk::SwapchainKHR,
    ) -> Result<Self> {
        anyhow::ensure!(
            device.has_extension("VK_KHR_swapchain"),
            "the device was made without VK_KHR_swapchain"
        );
        let physical = device.physical();
        let capabilities = surface.capabilities(physical)?;
        let mut formats = surface.formats(physical)?;
        if let Some(space) = options.color_space {
            formats.retain(|candidate| candidate.color_space == space && options.format.is_none_or(|format| candidate.format == format));
        }
        let format = options
            .format
            .and_then(|wanted| formats.iter().copied().find(|f| f.format == wanted))
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| {
                        f.format == vk::Format::B8G8R8A8_SRGB
                            && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                    })
            })
            .or_else(|| formats.first().copied())
            .ok_or_else(|| anyhow::anyhow!("the surface has no formats"))?;
        let present_modes = surface.present_modes(physical)?;
        let present_mode = if present_modes.contains(&options.present_mode) {
            options.present_mode
        } else {
            vk::PresentModeKHR::FIFO
        };
        let extent = if capabilities.current_extent.width != u32::MAX {
            capabilities.current_extent
        } else {
            vk::Extent2D {
                width: options
                    .width
                    .clamp(capabilities.min_image_extent.width, capabilities.max_image_extent.width),
                height: options
                    .height
                    .clamp(capabilities.min_image_extent.height, capabilities.max_image_extent.height),
            }
        };
        let wanted = options.image_count.unwrap_or(capabilities.min_image_count + 1).max(capabilities.min_image_count);
        let image_count = if capabilities.max_image_count > 0 {
            wanted.min(capabilities.max_image_count)
        } else {
            wanted
        };
        let composite_alpha = if capabilities.supported_composite_alpha.contains(options.composite_alpha) {
            options.composite_alpha
        } else {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        };
        let loader = ash::khr::swapchain::Device::new(surface.instance().raw(), device.raw());
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface.handle())
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(capabilities.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);
        // SAFETY: the surface and device are alive and the create info is
        // valid.
        let acquire = BinarySemaphore::new(device)?;
        let swapchain = unsafe { loader.create_swapchain(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating a swapchain: {error}"))?;
        // From this point the owner cleans up partially constructed views and semaphores.
        let mut result = Self {
            device: device.clone(), surface, loader, swapchain,
            images: Vec::new(), views: Vec::new(), format, extent, present_mode,
            acquire, present: Vec::new(), acquired: None,
        };
        result.images = unsafe { result.loader.get_swapchain_images(swapchain) }?;
        for &image in &result.images {
            let info = vk::ImageViewCreateInfo::default().image(image)
                .view_type(vk::ImageViewType::TYPE_2D).format(format.format)
                .subresource_range(vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
            result.views.push(unsafe { device.raw().create_image_view(&info, None) }?);
            result.present.push(BinarySemaphore::new(device)?);
        }
        Ok(result)
    }

    pub fn supports_format(&self, format: vk::Format, space: vk::ColorSpaceKHR) -> bool {
        self.surface.formats(self.device.physical()).is_ok_and(|formats|
            formats.iter().any(|candidate| candidate.format == format && candidate.color_space == space))
    }

    pub fn supports_present_mode(&self, mode: vk::PresentModeKHR) -> bool {
        self.surface.present_modes(self.device.physical()).is_ok_and(|modes| modes.contains(&mode))
    }

    pub fn handle(&self) -> vk::SwapchainKHR {
        self.swapchain
    }

    pub fn format(&self) -> vk::SurfaceFormatKHR {
        self.format
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    pub fn present_mode(&self) -> vk::PresentModeKHR {
        self.present_mode
    }

    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }

    pub fn views(&self) -> &[vk::ImageView] {
        &self.views
    }

    /// The semaphore to wait on for the acquired image, and to pass to
    /// [`present`](Self::present).
    pub fn acquire_semaphore(&self) -> vk::Semaphore {
        self.acquire.handle()
    }

    /// The semaphore the draw into the acquired image must signal.
    pub fn present_semaphore(&self) -> vk::Semaphore {
        self.present[self.acquired.expect("present semaphore requires an acquired image") as usize].handle()
    }

    /// Acquires the next image. Returns `None` when the swapchain is out of
    /// date and must be recreated.
    pub fn acquire(&mut self) -> Result<Option<u32>> {
        // SAFETY: the swapchain is alive; the timeout is one second so a
        // stuck present never hangs the process forever.
        let result = unsafe {
            self.loader.acquire_next_image(
                self.swapchain,
                1_000_000_000,
                self.acquire.handle(),
                vk::Fence::null(),
            )
        };
        match result {
            Ok((index, _suboptimal)) => {
                self.acquired = Some(index);
                Ok(Some(index))
            }
            Err(vk::Result::TIMEOUT) => Err(anyhow::anyhow!("swapchain acquire timed out")),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => Ok(None),
            Err(error) => Err(anyhow::anyhow!("acquiring a swapchain image: {error:?}")),
        }
    }

    /// Presents the acquired image. Returns `true` when the swapchain must
    /// be recreated.
    pub fn present(&mut self) -> Result<bool> {
        let index = self
            .acquired
            .take()
            .ok_or_else(|| anyhow::anyhow!("present without an acquired image"))?;
        let swapchains = [self.swapchain];
        let indices = [index];
        let wait = [self.present[index as usize].handle()];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // SAFETY: everything named is alive; the queue lock is held by the
        // device submit path around present below.
        let queue = self.device.graphics_queue();
        let _guard = queue.lock();
        match unsafe { self.loader.queue_present(queue.handle(), &present) } {
            Ok(false) => Ok(false),
            Ok(true) => Ok(true),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(error) => Err(anyhow::anyhow!("presenting: {error:?}")),
        }
    }

    /// Remakes the swapchain (after a resize or out-of-date present).
    pub fn recreate(&mut self, options: SwapchainOptions) -> Result<()> {
        self.device.wait_idle()?;
        // Retire the old swapchain in the same call: a surface cannot have
        // two live swapchains.
        let new = Self::create(&self.device, self.surface.clone(), options, self.swapchain)?;
        *self = new;
        Ok(())
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; the views belong to the
        // swapchain images.
        unsafe {
            for view in self.views.drain(..) {
                self.device.raw().destroy_image_view(view, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.loader.destroy_swapchain(self.swapchain, None);
            }
        }
    }
}
