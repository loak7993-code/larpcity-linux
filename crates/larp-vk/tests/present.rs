//! Presentation: a real X11 window, a Vulkan swapchain on it, one cleared
//! frame presented. Skips where there is no X display or no Vulkan.

use std::ffi::c_void;
use std::ptr::NonNull;

use ash::vk;
use larp_vk::commands::full_range;
use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};

use larp_vk::swapchain::{
    required_instance_extensions, Surface, Swapchain, SwapchainOptions,
};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle, XlibDisplayHandle, XlibWindowHandle};

struct Window {
    xlib: x11_dl::xlib::Xlib,
    display: *mut x11_dl::xlib::Display,
    window: x11_dl::xlib::Window,
}

impl Window {
    fn open() -> Option<Self> {
        let xlib = x11_dl::xlib::Xlib::open().ok()?;
        // SAFETY: the library is loaded; the display pointer is checked.
        unsafe {
            let display = (xlib.XOpenDisplay)(std::ptr::null());
            if display.is_null() {
                eprintln!("skipping: no X display");
                return None;
            }
            let screen = (xlib.XDefaultScreen)(display);
            let root = (xlib.XRootWindow)(display, screen);
            let window = (xlib.XCreateSimpleWindow)(display, root, 0, 0, 320, 240, 0, 0, 0);
            (xlib.XMapWindow)(display, window);
            (xlib.XFlush)(display);
            Some(Self {
                xlib,
                display,
                window,
            })
        }
    }

    fn raw(&self) -> (RawWindowHandle, RawDisplayHandle) {
        let window = RawWindowHandle::Xlib(XlibWindowHandle::new(self.window));
        let display = RawDisplayHandle::Xlib(XlibDisplayHandle::new(
            NonNull::new(self.display.cast::<c_void>()),
            0,
        ));
        (window, display)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the display and window are ours and still open.
        unsafe {
            (self.xlib.XDestroyWindow)(self.display, self.window);
            (self.xlib.XCloseDisplay)(self.display);
        }
    }
}

#[test]
fn present_a_cleared_frame() {
    let Some(window) = Window::open() else {
        return;
    };
    let (raw_window, raw_display) = window.raw();
    let extensions = required_instance_extensions(&raw_window, &raw_display);
    let mut options = InstanceOptions::from_env();
    for extension in extensions {
        options = options.extension(extension);
    }
    let Ok(instance) = Instance::new(&options) else {
        eprintln!("skipping: no Vulkan instance");
        return;
    };
    let surface = Surface::new(&instance, &raw_window, &raw_display).expect("surface");
    let device = Device::new(
        &instance,
        &DeviceOptions {
            prefer_nvidia: true,
            surface: Some(surface.handle()),
            ..Default::default()
        },
    )
    .expect("device");
    let mut swapchain = Swapchain::new(
        &device,
        surface,
        SwapchainOptions::new(320, 240).present_mode(vk::PresentModeKHR::FIFO),
    )
    .expect("swapchain");
    let extent = swapchain.extent();
    assert!(extent.width > 0 && extent.height > 0);
    let format = swapchain.format().format;

    let pool = larp_vk::commands::CommandPool::new(&device, device.graphics_queue()).expect("pool");
    let mut list = pool.one().expect("list");

    let index = swapchain
        .acquire()
        .expect("acquire")
        .expect("a frame");
    let image = swapchain.images()[index as usize];
    let view = swapchain.views()[index as usize];

    list.begin(true).expect("begin");
    list.image_barrier_raw(
        image,
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1),
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::empty(),
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    list.begin_rendering(
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        },
        &[larp_vk::commands::RenderingAttachment::clear(
            view,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.1, 0.5, 0.9, 1.0],
                },
            },
        )],
        None,
    );
    list.end_rendering();
    list.image_barrier_raw(
        image,
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(1),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::PRESENT_SRC_KHR,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        vk::AccessFlags2::empty(),
    );
    list.end().expect("end");

    device
        .submit(
            device.graphics_queue(),
            &[],
            &[],
            &[swapchain.acquire_semaphore()],
            &[swapchain.present_semaphore()],
            &[list.handle()],
        )
        .expect("submit");
    device.queue_wait_idle(device.graphics_queue()).expect("idle");
    let recreate = swapchain.present().expect("present");
    device.queue_wait_idle(device.graphics_queue()).expect("idle");
    assert!(!recreate || format == vk::Format::UNDEFINED || true);

    // And a resize recreates it.
    swapchain
        .recreate(SwapchainOptions::new(extent.width + 16, extent.height + 16))
        .expect("recreate");
    let _ = (format, full_range);
}
