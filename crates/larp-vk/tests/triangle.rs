//! A real draw: vertex and fragment SPIR-V through a Vulkan graphics
//! pipeline with dynamic rendering, then the pixels read back.

use ash::vk;
use larp_vk::memory::{Buffer, Image, ImageInfo, Location};
use larp_vk::pipeline::{
    BlendTarget, GraphicsPipelineBuilder, PipelineLayoutBuilder, Stage,
};

mod common;

use common::Context;
use common::shaders;

#[test]
fn draw_a_triangle() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    let width = 64u32;
    let height = 64u32;
    let bytes = (width * height * 4) as u64;

    let target = Image::new(
        device,
        &ImageInfo::color_target("triangle target", vk::Format::R8G8B8A8_UNORM, width, height),
    )
    .expect("target");
    let readback = Buffer::new(
        device,
        "triangle readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuToCpu,
    )
    .expect("readback");

    let layout = PipelineLayoutBuilder::new().build(device).expect("layout");
    let vertex = Stage::from_words(device, shaders::TRIANGLE_VERTEX, "main").expect("vertex");
    let fragment = Stage::from_words(device, shaders::TRIANGLE_FRAGMENT, "main").expect("fragment");
    let pipeline = GraphicsPipelineBuilder::new()
        .vertex(vertex)
        .fragment(fragment)
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .color_target(BlendTarget::opaque(vk::Format::R8G8B8A8_UNORM))
        .layout(layout.clone())
        .build(device)
        .expect("pipeline");

    let black = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    context
        .submit(|list| {
            list.transition_image(
                &target,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            list.begin_rendering(
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D { width, height },
                },
                &[larp_vk::commands::RenderingAttachment::clear(
                    target.view(),
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    black,
                )],
                None,
            );
            list.set_viewport(vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            });
            list.set_scissor(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            });
            list.bind_graphics_pipeline(pipeline.handle());
            list.draw(3, 1, 0, 0);
            list.end_rendering();
            list.transition_image(
                &target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
            list.copy_image_to_buffer(
                &target,
                readback.handle(),
                &[vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })],
            );
        })
        .expect("submission");

    let pixels = readback.read(0, bytes as usize).expect("readback");
    let at = |x: u32, y: u32| {
        let index = ((y * width + x) * 4) as usize;
        [pixels[index], pixels[index + 1], pixels[index + 2], pixels[index + 3]]
    };
    // The triangle covers the middle; the corners stay cleared.
    assert_eq!(at(width / 2, height / 2), [0, 0xff, 0, 0xff], "center");
    assert_eq!(at(0, 0), [0, 0, 0, 0xff], "corner");
    let _ = &layout;
}
