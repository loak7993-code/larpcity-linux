//! CPU-overhead benchmark for the Vulkan host layer.
//!
//! ```sh
//! cargo run -p larp-vk --release --example bench_cpu
//! ```
//!
//! Environment:
//! - `LARP_VK_BENCH_FILTER=barrier` runs only lines whose name contains it.
//! - `LARP_VK_BENCH_FRAMES=300` sets the presented frame count.
//!
//! The present benchmark needs an X display (like `tests/present.rs`), e.g.
//! `DISPLAY=:1 XAUTHORITY=/run/user/1000/xauth_...`.

use std::ffi::c_void;
use std::hint::black_box;
use std::ptr::NonNull;
use std::time::Instant;

use ash::vk;

use larp_vk::commands::{CommandList, CommandPool, RenderingAttachment, full_range};
use larp_vk::descriptors::{DescriptorLayoutBuilder, DescriptorPool, PushWrites};
use larp_vk::device::{Device, DeviceOptions, SemaphoreSignal};
use larp_vk::instance::{Instance, InstanceOptions};
use larp_vk::memory::{Buffer, Image, ImageInfo, Location};
use larp_vk::pipeline::{
    BlendTarget, ComputePipelineBuilder, GraphicsPipelineBuilder, PipelineLayoutBuilder, Stage,
};
use larp_vk::swapchain::{Surface, Swapchain, SwapchainOptions, required_instance_extensions};
use larp_vk::sync::TimelineSemaphore;

use raw_window_handle::{RawDisplayHandle, RawWindowHandle, XlibDisplayHandle, XlibWindowHandle};

#[path = "../tests/common/shaders.rs"]
#[allow(dead_code)]
mod shaders;

/// A set of ns/op numbers, printed as each one is measured.
struct Bench {
    filter: Option<String>,
    results: Vec<(String, f64)>,
}

impl Bench {
    fn new() -> Self {
        Self {
            filter: std::env::var("LARP_VK_BENCH_FILTER")
                .ok()
                .filter(|filter| !filter.is_empty()),
            results: Vec::new(),
        }
    }

    fn wants(&self, name: &str) -> bool {
        self.filter
            .as_ref()
            .is_none_or(|filter| name.contains(filter.as_str()))
    }

    fn section(&mut self, title: &str) {
        if self.filter.is_none() {
            println!("\n== {title} ==");
        }
    }

    /// Times `iters` calls of `f`, after a warmup, and returns ns per call.
    fn ns(&mut self, name: &str, iters: u64, mut f: impl FnMut()) -> Option<f64> {
        if !self.wants(name) {
            return None;
        }
        let warmup = (iters / 10).max(1);
        for _ in 0..warmup {
            f();
        }
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        let ns = start.elapsed().as_nanos() as f64 / iters as f64;
        self.record(name, ns);
        Some(ns)
    }

    fn record(&mut self, name: &str, ns: f64) {
        if !self.wants(name) {
            return;
        }
        println!("{name:<48} {ns:>10.2} ns/op");
        self.results.push((name.to_string(), ns));
    }
}

struct Context {
    device: Device,
    pool: CommandPool,
}

fn context() -> Option<Context> {
    let instance = match Instance::new(&InstanceOptions::from_env()) {
        Ok(instance) => instance,
        Err(error) => {
            println!("skipping: {error}");
            return None;
        }
    };
    let device = match Device::new(
        &instance,
        &DeviceOptions {
            prefer_nvidia: true,
            ..Default::default()
        },
    ) {
        Ok(device) => device,
        Err(error) => {
            println!("skipping: {error}");
            return None;
        }
    };
    let pool = CommandPool::new(&device, device.graphics_queue()).expect("command pool");
    // The device holds the instance alive from here on.
    drop(instance);
    Some(Context { device, pool })
}

/// Records into a fresh command list (never submitted: this measures CPU
/// recording cost only).
fn record(ctx: &Context, mut f: impl FnMut(&mut CommandList)) {
    let mut list = ctx.pool.one().expect("command list");
    list.begin(false).expect("begin");
    f(&mut list);
    list.end().expect("end");
}

fn pool_benchmarks(bench: &mut Bench, ctx: &Context) {
    bench.section("command pool");
    // The lists are not freed until the pool is, so keep the count sane.
    bench.ns("pool: one()", 10_000, || {
        black_box(ctx.pool.one().expect("one"));
    });
    bench.ns("pool: allocate(16)", 1_000, || {
        black_box(ctx.pool.allocate(16).expect("allocate"));
    });
}

fn recording_benchmarks(bench: &mut Bench, ctx: &Context, buffer: &Buffer, image: &Image) {
    bench.section("command recording");
    let range = full_range(image);
    let region = vk::BufferCopy::default().size(256);

    record(ctx, |list| {
        // Real pipelines so the driver does its normal recording work.
        let layout = PipelineLayoutBuilder::new()
            .build(&ctx.device)
            .expect("layout");
        let vertex =
            Stage::from_words(&ctx.device, shaders::TRIANGLE_VERTEX, "main").expect("vertex");
        let fragment =
            Stage::from_words(&ctx.device, shaders::TRIANGLE_FRAGMENT, "main").expect("fragment");
        let pipeline = GraphicsPipelineBuilder::new()
            .vertex(vertex)
            .fragment(fragment)
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
            .color_target(BlendTarget::opaque(vk::Format::R8G8B8A8_UNORM))
            .layout(layout)
            .build(&ctx.device)
            .expect("graphics pipeline");
        list.bind_graphics_pipeline(pipeline.handle());
        bench.ns("record: cmd_draw", 10_000, || list.draw(3, 1, 0, 0));

        let compute_layout = PipelineLayoutBuilder::new()
            .set_layout(
                DescriptorLayoutBuilder::new()
                    .binding(
                        0,
                        vk::DescriptorType::STORAGE_BUFFER,
                        1,
                        vk::ShaderStageFlags::COMPUTE,
                    )
                    .build(&ctx.device)
                    .expect("compute set layout")
                    .handle(),
            )
            .build(&ctx.device)
            .expect("compute layout");
        let stage = Stage::from_words(&ctx.device, shaders::FILL_COMPUTE, "main").expect("stage");
        let compute = ComputePipelineBuilder::new()
            .stage(stage)
            .layout(compute_layout)
            .build(&ctx.device)
            .expect("compute pipeline");
        list.bind_compute_pipeline(compute.handle());
        bench.ns("record: cmd_dispatch", 10_000, || list.dispatch(1, 1, 1));
        bench.ns("record: cmd_copy_buffer", 100_000, || {
            list.copy_buffer(
                buffer.handle(),
                buffer.handle(),
                std::slice::from_ref(&region),
            )
        });
    });

    record(ctx, |list| {
        bench.ns("record: image barrier (1/call)", 10_000, || {
            list.image_barrier_raw(
                image.handle(),
                range,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
            )
        });
    });

    // Batches of 64 barriers in one `vkCmdPipelineBarrier2`.
    let images: [vk::ImageMemoryBarrier2<'_>; 64] = std::array::from_fn(|_| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image.handle())
            .subresource_range(range)
    });
    let buffers: [vk::BufferMemoryBarrier2<'_>; 64] = std::array::from_fn(|index| {
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)
            .buffer(buffer.handle())
            .offset(index as u64)
            .size(256)
    });
    record(ctx, |list| {
        let batches = 10_000 / 64;
        if let Some(ns) = bench.ns("record: barrier batch, 64 images (batch)", batches, || {
            list.barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
                &[],
                &images,
            )
        }) {
            bench.record("record: barrier batch, 64 images (barrier)", ns / 64.0);
        }
        if let Some(ns) = bench.ns("record: barrier batch, 64 buffers (batch)", batches, || {
            list.barrier(
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
                &buffers,
                &[],
            )
        }) {
            bench.record("record: barrier batch, 64 buffers (barrier)", ns / 64.0);
        }
        bench.ns("record: barriers batch, 64 images (batch)", batches, || {
            list.barriers(&[], &images)
        });
        bench.ns(
            "record: barriers batch, 64 buffers (batch)",
            batches,
            || list.barriers(&buffers, &[]),
        );
        bench.ns(
            "record: image barrier via barriers (1/call)",
            10_000,
            || list.barriers(&[], std::slice::from_ref(&images[0])),
        );
    });

    // Dynamic rendering: the attachment list is rebuilt per call.
    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    record(ctx, |list| {
        let attachment = RenderingAttachment::clear(
            image.view(),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            clear,
        );
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
        };
        bench.ns("record: begin_rendering(1 attachment)", 10_000, || {
            list.begin_rendering(area, std::slice::from_ref(&attachment), None)
        });
    });
}

fn descriptor_benchmarks(bench: &mut Bench, ctx: &Context, buffer: &Buffer, image: &Image) {
    bench.section("descriptor writes");
    let layout = DescriptorLayoutBuilder::new()
        .binding(
            0,
            vk::DescriptorType::STORAGE_BUFFER,
            64,
            vk::ShaderStageFlags::ALL,
        )
        .binding(
            1,
            vk::DescriptorType::SAMPLED_IMAGE,
            64,
            vk::ShaderStageFlags::ALL,
        )
        .build(&ctx.device)
        .expect("descriptor layout");
    let pool = DescriptorPool::for_layouts(&ctx.device, 1, &[&layout]).expect("descriptor pool");
    let set = pool
        .allocate(&[&layout])
        .expect("descriptor set")
        .pop()
        .expect("one set");

    let mut element = 0u32;
    bench.ns("descriptor: set_buffer on 64-elem set", 100_000, || {
        set.set_buffer(0, element & 63, buffer.handle(), 0, 256);
        element = element.wrapping_add(1);
    });
    let mut element = 0u32;
    bench.ns("descriptor: set_image on 64-elem set", 100_000, || {
        set.set_image(
            1,
            element & 63,
            image.view(),
            vk::Sampler::null(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        element = element.wrapping_add(1);
    });

    // The per-draw root path: 16 bindings, half buffers and half images.
    bench.ns("push: PushWrites build (16 bindings)", 100_000, || {
        let mut writes = PushWrites::new();
        for binding in 0..16u32 {
            if binding % 2 == 0 {
                writes.buffer(
                    binding,
                    vk::DescriptorType::STORAGE_BUFFER,
                    buffer.handle(),
                    0,
                    256,
                );
            } else {
                writes.image(
                    binding,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    image.view(),
                    vk::Sampler::null(),
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        black_box(&writes);
    });

    // A PushWrites and a writes Vec kept across draws: no allocation at all.
    let mut reused = PushWrites::with_capacity(16);
    for binding in 0..16u32 {
        reused.buffer(
            binding,
            vk::DescriptorType::STORAGE_BUFFER,
            buffer.handle(),
            0,
            256,
        );
    }
    bench.ns("push: rebuild reused PushWrites (16)", 100_000, || {
        reused.clear();
        for binding in 0..16u32 {
            reused.buffer(
                binding,
                vk::DescriptorType::STORAGE_BUFFER,
                buffer.handle(),
                0,
                256,
            );
        }
    });
    let mut writes_scratch: Vec<vk::WriteDescriptorSet<'_>> = Vec::new();
    bench.ns("push: build_into reused Vec (16)", 100_000, || {
        reused.build_into(vk::DescriptorSet::null(), &mut writes_scratch);
    });

    if ctx.device.features().push_descriptor {
        let mut push_layout_builder = DescriptorLayoutBuilder::new();
        for binding in 0..16u32 {
            push_layout_builder = push_layout_builder.binding(
                binding,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::ALL,
            );
        }
        let push_layout = push_layout_builder
            .push_descriptor()
            .build(&ctx.device)
            .expect("push layout");
        let pipeline_layout = PipelineLayoutBuilder::new()
            .set_layout(push_layout.handle())
            .build(&ctx.device)
            .expect("pipeline layout");
        let mut writes = PushWrites::new();
        for binding in 0..16u32 {
            writes.buffer(
                binding,
                vk::DescriptorType::STORAGE_BUFFER,
                buffer.handle(),
                0,
                256,
            );
        }
        record(ctx, |list| {
            bench.ns("push: push_descriptors (16 bindings)", 100_000, || {
                list.push_descriptors(
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline_layout.handle(),
                    &writes,
                )
            });
        });
    } else {
        println!("push descriptors: not supported on this device, skipped");
    }
}

fn submission_benchmarks(bench: &mut Bench, ctx: &Context) {
    bench.section("submission");
    let queue = ctx.device.graphics_queue();
    let timeline = TimelineSemaphore::new(&ctx.device, 0).expect("timeline semaphore");
    bench.ns("timeline: completed()", 100_000, || {
        black_box(timeline.completed().expect("completed"));
    });

    // Signal/wait round trip on the CPU.
    let iters = 10_000u64;
    let mut value = timeline.value();
    let mut signal_ns = 0u128;
    let mut wait_ns = 0u128;
    for _ in 0..iters {
        value += 1;
        let start = Instant::now();
        timeline.signal(value).expect("signal");
        signal_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        timeline.wait_for(value, u64::MAX).expect("wait");
        wait_ns += start.elapsed().as_nanos();
    }
    bench.record("timeline: signal()", signal_ns as f64 / iters as f64);
    bench.record(
        "timeline: wait() on reached value",
        wait_ns as f64 / iters as f64,
    );

    for count in [1u32, 8, 64] {
        let mut lists = ctx.pool.allocate(count).expect("lists");
        for list in &mut lists {
            list.begin(false).expect("begin");
            list.end().expect("end");
        }
        let handles: Vec<vk::CommandBuffer> = lists.iter().map(CommandList::handle).collect();
        let iters: u64 = if count <= 8 { 2_000 } else { 500 };

        // Signal a timeline value and wait for it: a full round trip.
        let mut value = timeline.value();
        let mut submit_ns = 0u128;
        let mut wait_ns = 0u128;
        for _ in 0..iters {
            value += 1;
            let signal = [SemaphoreSignal {
                semaphore: timeline.handle(),
                value,
            }];
            let start = Instant::now();
            ctx.device
                .submit(queue, &[], &signal, &[], &[], &handles)
                .expect("submit");
            submit_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            timeline.wait_for(value, u64::MAX).expect("wait");
            wait_ns += start.elapsed().as_nanos();
        }
        bench.record(
            &format!("submit: {count} cmd buffers (submit call)"),
            submit_ns as f64 / iters as f64,
        );
        bench.record(
            &format!("submit: {count} cmd buffers (round trip)"),
            (submit_ns + wait_ns) as f64 / iters as f64,
        );

        // No semaphores at all: the path uploads and empty submits take.
        let start = Instant::now();
        for _ in 0..iters {
            ctx.device
                .submit(queue, &[], &[], &[], &[], &handles)
                .expect("submit");
        }
        let plain = start.elapsed().as_nanos() as f64 / iters as f64;
        ctx.device.queue_wait_idle(queue).expect("idle");
        bench.record(
            &format!("submit: {count} cmd buffers (no semaphores)"),
            plain,
        );
    }
}

fn virtual_call_benchmarks(bench: &mut Bench, ctx: &Context, buffer: &Buffer, image: &Image) {
    bench.section("virtual calls");
    bench.ns("virtual: Buffer::handle", 10_000_000, || {
        black_box(buffer.handle());
    });
    bench.ns("virtual: Image::view", 10_000_000, || {
        black_box(image.view());
    });
    bench.ns("virtual: Device::raw", 10_000_000, || {
        black_box(ctx.device.raw());
    });
}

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
                println!("present: skipped, no X display");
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

/// Acquire, clear and present frames on a real X11 window, timing each phase.
fn present_benchmark(bench: &mut Bench) {
    bench.section("present (X11)");
    if !bench.wants("present:") {
        return;
    }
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
        println!("present: skipped, no Vulkan instance");
        return;
    };
    let surface = match Surface::new(&instance, &raw_window, &raw_display) {
        Ok(surface) => surface,
        Err(error) => {
            println!("present: skipped, {error}");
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
            println!("present: skipped, {error}");
            return;
        }
    };
    let mut swapchain = match Swapchain::new(
        &device,
        surface,
        SwapchainOptions::new(320, 240).present_mode(vk::PresentModeKHR::FIFO),
    ) {
        Ok(swapchain) => swapchain,
        Err(error) => {
            println!("present: skipped, {error}");
            return;
        }
    };
    let extent = swapchain.extent();
    let pool = CommandPool::new(&device, device.graphics_queue()).expect("pool");
    let mut list = pool.one().expect("list");
    let queue = device.graphics_queue();

    let frames: u32 = std::env::var("LARP_VK_BENCH_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(300);
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1);
    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.1, 0.5, 0.9, 1.0],
        },
    };

    // The layout each swapchain image is in: PRESENT_SRC after its first
    // present, UNDEFINED before.
    let mut layouts = vec![vk::ImageLayout::UNDEFINED; swapchain.images().len()];
    let mut acquire_ns = 0u128;
    let mut reset_ns = 0u128;
    let mut begin_ns = 0u128;
    let mut barrier_ns = 0u128;
    let mut render_ns = 0u128;
    let mut end_ns = 0u128;
    let mut submit_ns = 0u128;
    let mut idle_ns = 0u128;
    let mut present_ns = 0u128;
    let mut presented = 0u32;
    let mut stalls = 0u32;
    while presented < frames {
        let start = Instant::now();
        let index = match swapchain.acquire() {
            Ok(Some(index)) => index,
            Ok(None) => {
                swapchain
                    .recreate(SwapchainOptions::new(extent.width, extent.height))
                    .expect("recreate");
                layouts = vec![vk::ImageLayout::UNDEFINED; swapchain.images().len()];
                continue;
            }
            Err(error) => panic!("acquire: {error}"),
        };
        let acquire_time = start.elapsed().as_nanos();
        acquire_ns += acquire_time;
        if acquire_time > 2_000_000 {
            stalls += 1;
        }

        let image = swapchain.images()[index as usize];
        let view = swapchain.views()[index as usize];
        let start = Instant::now();
        list.reset().expect("reset");
        reset_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        list.begin(false).expect("begin");
        begin_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        list.image_barrier_raw(
            image,
            range,
            layouts[index as usize],
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        layouts[index as usize] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        barrier_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        list.begin_rendering(
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            },
            &[RenderingAttachment::clear(
                view,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                clear,
            )],
            None,
        );
        list.end_rendering();
        render_ns += start.elapsed().as_nanos();
        let start = Instant::now();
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
        layouts[index as usize] = vk::ImageLayout::PRESENT_SRC_KHR;
        barrier_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        list.end().expect("end");
        end_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        device
            .submit(
                queue,
                &[],
                &[],
                &[swapchain.acquire_semaphore()],
                &[swapchain.present_semaphore()],
                &[list.handle()],
            )
            .expect("submit");
        submit_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        device.queue_wait_idle(queue).expect("idle");
        idle_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        let recreate = swapchain.present().expect("present");
        let present = start.elapsed().as_nanos();
        present_ns += present;
        if present > 2_000_000 {
            stalls += 1;
        }
        if recreate {
            swapchain
                .recreate(SwapchainOptions::new(extent.width, extent.height))
                .expect("recreate");
            layouts = vec![vk::ImageLayout::UNDEFINED; swapchain.images().len()];
        }
        // Let the presentation finish before the semaphores are reused.
        let start = Instant::now();
        device.queue_wait_idle(queue).expect("idle");
        idle_ns += start.elapsed().as_nanos();

        presented += 1;
    }
    let frames = presented as f64;
    let mean = |ns: u128| ns as f64 / frames / 1000.0;
    let record_ns = reset_ns + begin_ns + barrier_ns + render_ns + end_ns;
    println!(
        "{:<48} {:>10.1} us/frame",
        "present: phases (mean)",
        mean(acquire_ns + record_ns + submit_ns + idle_ns + present_ns)
    );
    for (name, ns) in [
        ("present: acquire", acquire_ns),
        ("present: record clear", record_ns),
        ("present:   reset", reset_ns),
        ("present:   begin", begin_ns),
        ("present:   barriers", barrier_ns),
        ("present:   rendering", render_ns),
        ("present:   end", end_ns),
        ("present: submit", submit_ns),
        ("present: wait idle", idle_ns),
        ("present: present", present_ns),
    ] {
        if bench.wants(name) {
            println!("{name:<48} {:>10.1} us/frame", mean(ns));
            bench.results.push((name.to_string(), mean(ns)));
        }
    }
    println!(
        "{:<48} {:>10} frames",
        "present: long frame phases (>2 ms)", stalls
    );
}

fn main() {
    let mut bench = Bench::new();
    let Some(ctx) = context() else {
        println!("no Vulkan device: nothing to benchmark");
        return;
    };
    println!(
        "adapter: {} ({})",
        ctx.device.adapter().name,
        ctx.device.adapter().driver_name
    );
    println!("driver: {}", ctx.device.adapter().driver_info);

    let buffer = Buffer::new(
        &ctx.device,
        "bench buffer",
        4096,
        vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER,
        Location::CpuToGpu,
    )
    .expect("buffer");
    let image = Image::new(
        &ctx.device,
        &ImageInfo::texture("bench image", vk::Format::R8G8B8A8_UNORM, 64, 64),
    )
    .expect("image");

    pool_benchmarks(&mut bench, &ctx);
    recording_benchmarks(&mut bench, &ctx, &buffer, &image);
    descriptor_benchmarks(&mut bench, &ctx, &buffer, &image);
    submission_benchmarks(&mut bench, &ctx);
    virtual_call_benchmarks(&mut bench, &ctx, &buffer, &image);
    present_benchmark(&mut bench);

    println!("\n{} measurements", bench.results.len());
}
