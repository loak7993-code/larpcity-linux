//! End to end over X11: a `larp-window` window feeds a real Vulkan
//! swapchain (clear, present), and a resize of the window recreates it.
//!
//! Skips when there is no X display or no Vulkan device. With `DISPLAY=:1`
//! (Xvfb) and a Vulkan driver this runs for real rather than skipping.

#![cfg(target_os = "linux")]

use std::time::{Duration, Instant};

use ash::vk;
use larp_vk::commands::{CommandPool, RenderingAttachment};
use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};
use larp_vk::swapchain::{Surface, Swapchain, SwapchainOptions, required_instance_extensions};
use larp_window::{Event, Window};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const RESIZED_WIDTH: u32 = 400;
const RESIZED_HEIGHT: u32 = 300;

/// Opens the test window, or `None` (with a note) when X is unreachable.
fn open_window() -> Option<Window> {
    match Window::new("larp-window test", WIDTH, HEIGHT) {
        Ok(window) => Some(window),
        Err(error) => {
            eprintln!("skipping: {error}");
            None
        }
    }
}

/// Pumps events until `predicate` matches one, returning everything seen.
fn pump_until(
    window: &mut Window,
    mut predicate: impl FnMut(&Event) -> bool,
    what: &str,
) -> Vec<Event> {
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut seen = Vec::new();
    while Instant::now() < deadline {
        let events: Vec<Event> = window.poll().collect();
        for event in events {
            let matched = predicate(&event);
            seen.push(event);
            if matched {
                return seen;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("no {what} within 3s; saw {seen:?}");
}

/// Calls `XResizeWindow` on the window's own display connection.
fn x_resize(window: &Window, width: u32, height: u32) {
    let (raw_window, raw_display) = window.raw_handles();
    let RawWindowHandle::Xlib(raw_window) = raw_window else {
        panic!("larp-window did not hand out an Xlib window handle");
    };
    let RawDisplayHandle::Xlib(raw_display) = raw_display else {
        panic!("larp-window did not hand out an Xlib display handle");
    };
    let display = raw_display
        .display
        .expect("the Xlib display handle carries a display")
        .as_ptr()
        .cast::<x11_dl::xlib::Display>();
    let xlib = x11_dl::xlib::Xlib::open().expect("libX11");
    // SAFETY: the display and window belong to a live `larp-window` window.
    unsafe {
        (xlib.XResizeWindow)(display, raw_window.window, width, height);
        (xlib.XFlush)(display);
    }
}

/// Waits for the window to be mapped (first Expose).
fn wait_mapped(window: &mut Window) {
    pump_until(
        window,
        |event| matches!(event, Event::Expose),
        "Expose after mapping",
    );
}

#[test]
fn window_opens_maps_resizes_and_closes() {
    let Some(mut window) = open_window() else {
        return;
    };
    wait_mapped(&mut window);
    assert_eq!(window.size(), (WIDTH, HEIGHT), "client size after mapping");

    let (raw_window, raw_display) = window.raw_handles();
    let RawWindowHandle::Xlib(raw_window) = raw_window else {
        panic!("not an Xlib window handle");
    };
    let RawDisplayHandle::Xlib(raw_display) = raw_display else {
        panic!("not an Xlib display handle");
    };
    assert_ne!(raw_window.window, 0);
    assert!(raw_display.display.is_some(), "display pointer");

    window.set_title("larp-window test (renamed)");

    x_resize(&window, RESIZED_WIDTH, RESIZED_HEIGHT);
    pump_until(
        &mut window,
        |event| {
            matches!(
                event,
                Event::Resized { width, height }
                    if *width == RESIZED_WIDTH && *height == RESIZED_HEIGHT
            )
        },
        "Resized after XResizeWindow",
    );
    assert_eq!(window.size(), (RESIZED_WIDTH, RESIZED_HEIGHT));

    window.close();
    assert!(window.is_closed());
    let _leftover: Vec<Event> = window.poll().collect();
    assert_eq!(window.wait(), None);
}

/// Records a clear into the acquired swapchain image, submits it and
/// presents it.
fn present_cleared_frame(device: &Device, swapchain: &mut Swapchain) {
    let extent = swapchain.extent();
    let pool = CommandPool::new(device, device.graphics_queue()).expect("command pool");
    let mut list = pool.one().expect("command list");
    let index = swapchain
        .acquire()
        .expect("acquire")
        .expect("an acquired image");
    let image = swapchain.images()[index as usize];
    let view = swapchain.views()[index as usize];
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1);

    list.begin(true).expect("begin");
    list.image_barrier_raw(
        image,
        range,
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
        &[RenderingAttachment::clear(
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
        range,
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
    device
        .queue_wait_idle(device.graphics_queue())
        .expect("idle");
    swapchain.present().expect("present");
    device
        .queue_wait_idle(device.graphics_queue())
        .expect("idle after present");
    eprintln!(
        "presented a cleared frame at {}x{} ({:?})",
        extent.width,
        extent.height,
        swapchain.present_mode()
    );
}

#[test]
fn presents_a_cleared_frame_and_recreates_after_resize() {
    let Some(mut window) = open_window() else {
        return;
    };
    wait_mapped(&mut window);
    let (raw_window, raw_display) = window.raw_handles();

    let extensions = required_instance_extensions(&raw_window, &raw_display);
    let mut options = InstanceOptions::from_env();
    for extension in extensions {
        options = options.extension(extension);
    }
    let instance = match Instance::new(&options) {
        Ok(instance) => instance,
        Err(error) => {
            eprintln!("skipping: no Vulkan instance: {error}");
            return;
        }
    };
    let surface = match Surface::new(&instance, &raw_window, &raw_display) {
        Ok(surface) => surface,
        Err(error) => {
            eprintln!("skipping: no Vulkan surface: {error}");
            return;
        }
    };
    let device = match Device::new(
        &instance,
        &DeviceOptions {
            prefer_nvidia: true,
            surface: Some(surface.handle()),
            ..Default::default()
        },
    ) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("skipping: no Vulkan device: {error}");
            return;
        }
    };
    let mut swapchain = match Swapchain::new(
        &device,
        surface,
        SwapchainOptions::new(WIDTH, HEIGHT).present_mode(vk::PresentModeKHR::FIFO),
    ) {
        Ok(swapchain) => swapchain,
        Err(error) => {
            eprintln!("skipping: no swapchain: {error}");
            return;
        }
    };
    let extent = swapchain.extent();
    assert_eq!((extent.width, extent.height), (WIDTH, HEIGHT));

    present_cleared_frame(&device, &mut swapchain);

    // Resize the real X window, let the window layer see ConfigureNotify,
    // and remake the swapchain at the new size.
    x_resize(&window, RESIZED_WIDTH, RESIZED_HEIGHT);
    pump_until(
        &mut window,
        |event| {
            matches!(
                event,
                Event::Resized { width, height }
                    if *width == RESIZED_WIDTH && *height == RESIZED_HEIGHT
            )
        },
        "Resized after XResizeWindow",
    );
    assert_eq!(window.size(), (RESIZED_WIDTH, RESIZED_HEIGHT));

    swapchain
        .recreate(
            SwapchainOptions::new(RESIZED_WIDTH, RESIZED_HEIGHT)
                .present_mode(vk::PresentModeKHR::FIFO),
        )
        .expect("recreate");
    let extent = swapchain.extent();
    assert_eq!(
        (extent.width, extent.height),
        (RESIZED_WIDTH, RESIZED_HEIGHT)
    );

    present_cleared_frame(&device, &mut swapchain);
}
