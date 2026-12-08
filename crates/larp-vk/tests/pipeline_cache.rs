//! Pipeline cache persistence: a compiled pipeline's cache data is saved to
//! a file, loaded into a fresh device, and the same pipeline compiles from
//! it.

use larp_vk::device::{Device, DeviceOptions};
use larp_vk::pipeline::{
    ComputePipelineBuilder, PipelineLayoutBuilder, Stage, load_pipeline_cache,
    save_pipeline_cache,
};

mod common;

use common::Context;
use common::shaders;

#[test]
fn pipeline_cache_survives_a_device_restart() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;

    let layout = PipelineLayoutBuilder::new().build(device).expect("layout");
    let stage = Stage::from_words(device, shaders::FILL_COMPUTE, "main").expect("stage");
    let pipeline = ComputePipelineBuilder::new()
        .stage(stage)
        .layout(layout)
        .build(device)
        .expect("first pipeline");
    drop(pipeline);

    let data = device.pipeline_cache_data().expect("cache data");
    assert!(
        !data.is_empty(),
        "the cache is empty after compiling a pipeline"
    );

    let path = std::env::temp_dir().join(format!(
        "larp-vk-pipeline-cache-{}.bin",
        std::process::id()
    ));
    save_pipeline_cache(device, &path).expect("save");
    let loaded = load_pipeline_cache(&path)
        .expect("load")
        .expect("a cache file");
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded, data, "the file holds the cache data");

    // A missing file is the first run, not an error.
    assert!(
        load_pipeline_cache(&path)
            .expect("missing is fine")
            .is_none()
    );

    // A second device made with the first one's cache.
    let second = Device::new(
        &context.instance,
        &DeviceOptions {
            prefer_nvidia: true,
            pipeline_cache: Some(loaded),
            ..Default::default()
        },
    )
    .expect("second device");
    assert_eq!(second.adapter().device_id, device.adapter().device_id);

    let layout = PipelineLayoutBuilder::new()
        .build(&second)
        .expect("second layout");
    let stage = Stage::from_words(&second, shaders::FILL_COMPUTE, "main").expect("second stage");
    ComputePipelineBuilder::new()
        .stage(stage)
        .layout(layout)
        .build(&second)
        .expect("the same pipeline compiles from the cache");
}

