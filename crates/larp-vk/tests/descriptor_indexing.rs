//! Descriptor indexing: an array binding that is only partially written and
//! updated after being bound, plus a variable-count binding.

use ash::vk;
use larp_vk::commands::CommandPool;
use larp_vk::descriptors::{DescriptorLayoutBuilder, DescriptorPool};
use larp_vk::memory::{Buffer, Location};
use larp_vk::pipeline::{ComputePipelineBuilder, PipelineLayoutBuilder, Stage};

mod common;

use common::Context;
use common::shaders;

#[test]
fn index_a_partially_bound_descriptor_array() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    if !device.features().descriptor_indexing {
        eprintln!("skipping: no descriptor indexing");
        return;
    }
    let count = 8u32;
    let bytes = (count * 4) as u64;

    // inputs[0] and inputs[2] are separate buffers: no offset alignment to
    // worry about.
    let first: Vec<u32> = (0..count).map(|index| 100 + index).collect();
    let second: Vec<u32> = (0..count).map(|index| 200 + index).collect();
    let make_input = |name: &str, values: &[u32]| {
        let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        let buffer = Buffer::new(
            device,
            name,
            bytes.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Location::CpuToGpu,
        )
        .expect("input");
        buffer.write(0, &bytes).expect("write input");
        buffer
    };
    let input0 = make_input("indexing input 0", &first);
    let input2 = make_input("indexing input 2", &second);
    let output = Buffer::new(
        device,
        "indexing output",
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        Location::GpuToCpu,
    )
    .expect("output");

    let layout = DescriptorLayoutBuilder::new()
        .binding_with_flags(
            0,
            vk::DescriptorType::STORAGE_BUFFER,
            4,
            vk::ShaderStageFlags::COMPUTE,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
        )
        .binding_with_flags(
            1,
            vk::DescriptorType::STORAGE_BUFFER,
            8,
            vk::ShaderStageFlags::COMPUTE,
            vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT,
        )
        .build(device)
        .expect("layout");
    assert!(layout.update_after_bind());

    // One set whose variable binding gets a single descriptor although the
    // layout declares eight.
    let pool = DescriptorPool::for_layouts(device, 1, &[&layout]).expect("pool");
    let set = pool
        .allocate_variable(&[&layout], &[1])
        .expect("set")
        .pop()
        .expect("one set");

    // Elements 1 and 3 are never written: partially bound.
    set.set_buffer(0, 0, input0.handle(), 0, bytes);
    set.set_buffer(0, 2, input2.handle(), 0, bytes);
    set.set_buffer(1, 0, output.handle(), 0, bytes);

    let pipeline_layout = PipelineLayoutBuilder::new()
        .set_layout(layout.handle())
        .build(device)
        .expect("pipeline layout");
    let stage = Stage::from_words(device, shaders::INDEXING_COMPUTE, "main").expect("stage");
    let pipeline = ComputePipelineBuilder::new()
        .stage(stage)
        .layout(pipeline_layout.clone())
        .build(device)
        .expect("compute pipeline");

    let pool = CommandPool::new(device, device.compute_queue()).expect("command pool");
    let mut list = pool.one().expect("list");
    list.begin(true).expect("begin");
    list.bind_compute_pipeline(pipeline.handle());
    list.bind_descriptor_sets(
        vk::PipelineBindPoint::COMPUTE,
        pipeline_layout.handle(),
        &[set.handle()],
        &[],
    );
    // Update the first element while the set is bound: only legal because the
    // binding was made UPDATE_AFTER_BIND.
    set.set_buffer(0, 0, input0.handle(), 0, bytes);
    list.dispatch(1, 1, 1);
    list.end().expect("end");
    device
        .submit(device.compute_queue(), &[], &[], &[], &[], &[list.handle()])
        .expect("submit");
    device
        .queue_wait_idle(device.compute_queue())
        .expect("idle");

    let data = output.read(0, bytes as usize).expect("read");
    for (index, chunk) in data.chunks_exact(4).enumerate() {
        let value = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert_eq!(value, 300 + 2 * index as u32, "value at {index}");
    }
}
