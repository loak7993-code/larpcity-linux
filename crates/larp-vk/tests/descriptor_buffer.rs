//! Descriptor-buffer heaps and compute pipelines: a storage buffer written
//! by a compute shader through a descriptor heap, then read back.

use ash::vk;
use larp_vk::descriptors::{DescriptorHeap, DescriptorLayoutBuilder};
use larp_vk::memory::{Buffer, Location};
use larp_vk::pipeline::{ComputePipelineBuilder, PipelineLayoutBuilder, Stage};

mod common;

use common::Context;
use common::shaders;

#[test]
fn compute_through_a_descriptor_heap() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    if !device.features().descriptor_buffer {
        eprintln!("skipping: no VK_EXT_descriptor_buffer");
        return;
    }
    let count = 64u32;
    let bytes = (count * 4) as u64;
    let buffer = Buffer::new(
        device,
        "compute output",
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        Location::GpuToCpu,
    )
    .expect("buffer");
    // The shader writes garbage over it; a known pattern first proves the
    // dispatch actually ran.
    let mut buffer = buffer;
    {
        let mapped = buffer.mapped_mut().expect("host visible");
        mapped.fill(0xff);
    }
    let address = buffer.device_address().expect("device address");

    let layout = DescriptorLayoutBuilder::new()
        .descriptor_buffer()
        .binding(
            0,
            vk::DescriptorType::STORAGE_BUFFER,
            1,
            vk::ShaderStageFlags::COMPUTE,
        )
        .build(device)
        .expect("layout");
    let heap = DescriptorHeap::new(device, layout.clone(), 4).expect("heap");
    heap.write_buffer(0, 0, address, bytes, vk::Format::UNDEFINED)
        .expect("write descriptor");

    let pipeline_layout = PipelineLayoutBuilder::new()
        .set_layout(layout.handle())
        .build(device)
        .expect("pipeline layout");
    let stage = Stage::from_words(device, shaders::FILL_COMPUTE, "main").expect("stage");
    let pipeline = ComputePipelineBuilder::new()
        .stage(stage)
        .layout(pipeline_layout.clone())
        .build(device)
        .expect("compute pipeline");

    let pool = larp_vk::commands::CommandPool::new(device, device.compute_queue()).expect("pool");
    let mut list = pool.one().expect("list");
    list.begin(true).expect("begin");
    list.bind_compute_pipeline(pipeline.handle());
    heap.bind(
        &mut list,
        vk::PipelineBindPoint::COMPUTE,
        pipeline_layout.handle(),
        0,
        0,
    );
    list.dispatch(1, 1, 1);
    list.end().expect("end");
    device
        .submit(device.compute_queue(), &[], &[], &[], &[], &[list.handle()])
        .expect("submit");
    device
        .queue_wait_idle(device.compute_queue())
        .expect("idle");

    let data = buffer.read(0, bytes as usize).expect("read");
    for (index, chunk) in data.chunks_exact(4).enumerate() {
        let value = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert_eq!(value, index as u32 * 2 + 1, "value at {index}");
    }
}
