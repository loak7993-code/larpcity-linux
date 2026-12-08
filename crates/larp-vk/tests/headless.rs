//! The core round trip: clear an image on the GPU, copy it back and read
//! the pixels on the CPU.

use ash::vk;
use larp_vk::memory::Location;
use larp_vk::commands::{RenderingAttachment, full_range};
use larp_vk::memory::{Buffer, Image, ImageInfo};

mod common;

use common::Context;

#[test]
fn clear_an_image_and_read_it_back() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    let width = 64u32;
    let height = 32u32;
    let bytes = (width * height * 4) as u64;

    let image = Image::new(
        device,
        &ImageInfo::color_target("clear target", vk::Format::R8G8B8A8_UNORM, width, height),
    )
    .expect("image");
    let readback = Buffer::new(
        device,
        "readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuToCpu,
    )
    .expect("buffer");

    let red = vk::ClearColorValue {
        float32: [1.0, 0.0, 0.0, 1.0],
    };
    context
        .submit(|list| {
            list.transition_image(
                &image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            list.clear_color_image(&image, red);
            list.transition_image(
                &image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
            list.copy_image_to_buffer(
                &image,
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
    // BGRA order on most NVIDIA drivers for R8G8B8A8? No: the copy is in the
    // image's component order, so a red UNORM pixel is [0xff, 0, 0, 0xff].
    for (index, pixel) in pixels.chunks_exact(4).enumerate() {
        assert_eq!(
            pixel,
            [0xff, 0, 0, 0xff],
            "pixel {} is not the clear color",
            index
        );
    }

    // And the same target through dynamic rendering, proving attachments.
    let target = Image::new(
        device,
        &ImageInfo::color_target("render target", vk::Format::R8G8B8A8_UNORM, width, height),
    )
    .expect("target");
    let blue = vk::ClearColorValue {
        float32: [0.0, 0.0, 1.0, 1.0],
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
                &[RenderingAttachment::clear(
                    target.view(),
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ClearValue { color: blue },
                )],
                None,
            );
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
    assert_eq!(&pixels[0..4], &[0, 0, 0xff, 0xff], "rendering clear color");
    let _ = full_range(&image);
}
