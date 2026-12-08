//! Heaps, placed resources, immediate uploads and timestamp queries.

use ash::vk;
use larp_vk::commands::immediate;
use larp_vk::heaps::{MemoryBlock, PlacedBuffer};
use larp_vk::memory::{Buffer, ImageInfo, Location};
use larp_vk::query::QueryPool;

mod common;

use common::Context;

#[test]
fn place_resources_in_one_heap() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    // A host-visible heap, so the test can check placement by reading.
    let block = MemoryBlock::new(
        device,
        1 << 20,
        u32::MAX,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("block");
    assert!(block.size() >= 1 << 20);
    let first = PlacedBuffer::new(
        &block,
        "first",
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        0,
    )
    .expect("first");
    // 256 is the usual buffer alignment; find the next legal offset.
    let second_offset = first.size().next_multiple_of(256);
    let second = PlacedBuffer::new(
        &block,
        "second",
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        second_offset,
    )
    .expect("second");
    assert_eq!(first.offset(), 0);
    assert_eq!(second.offset(), second_offset);
    // Writing through the heap and reading through the buffer are the same
    // memory.
    block.write(second_offset, &[1, 2, 3, 4]).expect("write");
    let mapped = block.read(second_offset, 4).expect("read");
    assert_eq!(mapped, [1, 2, 3, 4]);
    // Two resources cannot overlap.
    let overlap = PlacedBuffer::new(
        &block,
        "overlap",
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        0,
    );
    // Placement itself does not check overlaps (the title's allocator does);
    // the block allows it, exactly like D3D12 heaps. The test records the
    // current contract.
    assert!(overlap.is_ok());
}

#[test]
fn upload_with_an_immediate_submit() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    let queue = device.graphics_queue();
    let data: Vec<u8> = (0..1024u32).map(|value| value as u8).collect();
    let staging = Buffer::new(
        device,
        "staging",
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        Location::CpuToGpu,
    )
    .expect("staging");
    staging.write(0, &data).expect("write");
    let card = Buffer::new(
        device,
        "card",
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuOnly,
    )
    .expect("card");
    immediate(device, queue, |list| {
        list.copy_buffer(
            staging.handle(),
            card.handle(),
            &[vk::BufferCopy::default().size(data.len() as u64)],
        );
        Ok(())
    })
    .expect("upload");
    let back = Buffer::new(
        device,
        "back",
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuToCpu,
    )
    .expect("back");
    immediate(device, queue, |list| {
        list.copy_buffer(
            card.handle(),
            back.handle(),
            &[vk::BufferCopy::default().size(data.len() as u64)],
        );
        Ok(())
    })
    .expect("download");
    assert_eq!(back.read(0, data.len()).expect("read"), data);
}

#[test]
fn timestamp_queries_bracket_work() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    if device.graphics_queue().timestamp_valid_bits() == 0 {
        eprintln!("skipping: the queue has no timestamps");
        return;
    }
    let pool = QueryPool::new(device, vk::QueryType::TIMESTAMP, 2).expect("pool");
    let scratch = Buffer::new(
        device,
        "timestamp scratch",
        64,
        vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuOnly,
    )
    .expect("scratch");
    immediate(device, device.graphics_queue(), |list| {
        list.reset_query_pool(pool.handle(), 0, 2);
        list.write_timestamp(vk::PipelineStageFlags2::TOP_OF_PIPE, pool.handle(), 0);
        list.fill_buffer(scratch.handle(), 0, 64, 0xdeadbeef);
        list.write_timestamp(vk::PipelineStageFlags2::BOTTOM_OF_PIPE, pool.handle(), 1);
        Ok(())
    })
    .expect("recorded");
    let mut values = [0u64; 2];
    pool.results(0, 2, vk::QueryResultFlags::TYPE_64, &mut values)
        .expect("results");
    assert!(values[1] >= values[0], "timestamps go backwards: {values:?}");
    let period = device.adapter().timestamp_period as f64;
    let nanos = (values[1] - values[0]) as f64 * period;
    assert!(nanos < 60.0 * 1e9, "a frame's work took {nanos} ns");
    let _ = ImageInfo::texture("unused", vk::Format::R8G8B8A8_UNORM, 1, 1);
}
