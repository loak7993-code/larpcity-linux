//! Frame timing: two GPU timestamps bracketing real work.

use ash::vk;
use larp_vk::commands::immediate;
use larp_vk::memory::{Buffer, Location};
use larp_vk::query::FrameStats;

mod common;

use common::Context;

#[test]
fn frame_stats_time_a_frame() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    if device.graphics_queue().timestamp_valid_bits() == 0 {
        eprintln!("skipping: the queue has no timestamps");
        return;
    }
    let stats = FrameStats::new(device).expect("frame stats");
    stats.reset().expect("reset");
    let scratch = Buffer::new(
        device,
        "frame scratch",
        1 << 20,
        vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuOnly,
    )
    .expect("scratch");
    immediate(device, device.graphics_queue(), |list| {
        stats.begin(list);
        for _ in 0..16 {
            list.fill_buffer(scratch.handle(), 0, scratch.size(), 0x12345678);
        }
        stats.end(list);
        Ok(())
    })
    .expect("timed frame");

    let nanos = stats.frame_nanos().expect("frame time");
    assert!(nanos < 60 * 1_000_000_000, "a frame took {nanos} ns");
    assert!(nanos > 0, "the frame took no time at all");
}
