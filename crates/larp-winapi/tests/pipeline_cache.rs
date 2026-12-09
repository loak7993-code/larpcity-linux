//! The facade's persistent Vulkan pipeline cache: a device made with an
//! earlier run's blob builds the same pipelines, and its driver cache
//! survives a device restart. The timing test prints cold and warm numbers.
//!
//! Every test skips cleanly when there is no Vulkan device.

use std::time::{Duration, Instant};

use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};

use larp_winapi::Win32::Graphics::Direct3D12::*;

/// The compute shader that doubles and adds one, as `tests/d3d12_vulkan.rs`
/// embeds it (SPIR-V: the bridge passes it through).
const DOUBLE_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000001f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00060010,
    0x00000004, 0x00000011, 0x00000004, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b,
    0x0000001c, 0x00040047, 0x00000010, 0x00000006, 0x00000004, 0x00030047, 0x00000011, 0x00000002,
    0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000013, 0x00000021,
    0x00000000, 0x00040047, 0x00000013, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009,
    0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
    0x00000001, 0x00000006, 0x0003001d, 0x00000010, 0x00000006, 0x0003001e, 0x00000011, 0x00000010,
    0x00040020, 0x00000012, 0x0000000c, 0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x0000000c,
    0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x0004002b, 0x00000014, 0x00000015, 0x00000000,
    0x00040020, 0x00000018, 0x0000000c, 0x00000006, 0x0004002b, 0x00000006, 0x0000001b, 0x00000002,
    0x0004002b, 0x00000006, 0x0000001d, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c,
    0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00060041, 0x00000018, 0x00000019, 0x00000013,
    0x00000015, 0x0000000f, 0x0004003d, 0x00000006, 0x0000001a, 0x00000019, 0x00050084, 0x00000006,
    0x0000001c, 0x0000001a, 0x0000001b, 0x00050080, 0x00000006, 0x0000001e, 0x0000001c, 0x0000001d,
    0x0003003e, 0x00000019, 0x0000001e, 0x000100fd, 0x00010038,
];

fn instance() -> Option<Instance> {
    match Instance::new(&InstanceOptions::from_env()) {
        Ok(instance) => Some(instance),
        Err(_) => {
            eprintln!("skipping: no Vulkan instance");
            None
        }
    }
}

fn device(instance: &Instance, pipeline_cache: Option<Vec<u8>>) -> Option<Device> {
    match Device::new(
        instance,
        &DeviceOptions {
            prefer_nvidia: true,
            pipeline_cache,
            ..Default::default()
        },
    ) {
        Ok(device) => Some(device),
        Err(_) => {
            eprintln!("skipping: no Vulkan device");
            None
        }
    }
}

/// Makes the doubling compute pipeline through the facade, timing it.
fn compute_pipeline(device: &ID3D12Device) -> (ID3D12PipelineState, Duration) {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: DOUBLE_SPIRV.as_ptr().cast(),
            BytecodeLength: DOUBLE_SPIRV.len() * 4,
        },
        ..Default::default()
    };
    let started = Instant::now();
    // SAFETY: the description borrows the embedded shader for the call.
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("a compute pipeline");
    (pipeline, started.elapsed())
}

/// A device made with an earlier run's pipeline cache builds the same
/// pipeline, and the cache data survives the restart.
#[test]
fn a_pipeline_cache_survives_a_device_restart() {
    let Some(instance) = instance() else {
        return;
    };
    let Some(first) = device(&instance, None) else {
        return;
    };
    let facade = ID3D12Device::from_vulkan(first.clone());
    let (pipeline, _) = compute_pipeline(&facade);
    assert!(
        pipeline.pipeline_state().pipeline.is_some(),
        "the embedded SPIR-V makes a real pipeline"
    );
    let saved = first.pipeline_cache_data().expect("cache data");
    assert!(!saved.is_empty(), "a compiled pipeline is in the cache");
    drop(pipeline);

    // A second device made with the first one's blob, as a next run would.
    let Some(second) = device(&instance, Some(saved)) else {
        panic!("a pipeline cache the driver cannot use must not cost the device");
    };
    let facade = ID3D12Device::from_vulkan(second.clone());
    let (again, _) = compute_pipeline(&facade);
    assert!(
        again.pipeline_state().pipeline.is_some(),
        "the same pipeline compiles from the loaded cache"
    );
    let reloaded = second.pipeline_cache_data().expect("cache data");
    assert!(!reloaded.is_empty(), "the driver cache is still readable");
}

/// Prints the creation time of the same pipeline on a device with no cache
/// and on one seeded with it, a few rounds: the first is the cold driver's,
/// later ones may find the driver's own cache warm. Not asserted: timings
/// are noisy, the numbers are the point.
#[test]
fn a_warm_pipeline_cache_times_the_same_pipeline() {
    let Some(instance) = instance() else {
        return;
    };
    for round in 0..3 {
        let Some(cold) = device(&instance, None) else {
            return;
        };
        let facade = ID3D12Device::from_vulkan(cold.clone());
        let (pipeline, cold_time) = compute_pipeline(&facade);
        let blob = cold.pipeline_cache_data().expect("cache data");
        drop(pipeline);

        let Some(warm) = device(&instance, Some(blob)) else {
            return;
        };
        let facade = ID3D12Device::from_vulkan(warm.clone());
        let (pipeline, warm_time) = compute_pipeline(&facade);
        // A second creation on the warm device: the driver's in-memory cache.
        let (_, again_time) = compute_pipeline(&facade);
        eprintln!(
            "round {round}: cold {cold_time:?}, warm from disk {warm_time:?}, again {again_time:?}"
        );
        drop(pipeline);
    }
}
