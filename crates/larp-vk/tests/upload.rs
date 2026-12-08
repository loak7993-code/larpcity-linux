//! Upload and readback helpers: a 32x32 RGBA image across mips and layers,
//! and a buffer, round-tripped through staging memory.

use ash::vk;
use larp_vk::memory::{
    Buffer, Image, ImageInfo, Location, read_buffer, read_image, upload_buffer, upload_image,
};

mod common;

use common::Context;

#[test]
fn upload_and_read_back_an_image() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    let queue = device.graphics_queue();
    let width = 32u32;
    let height = 32u32;
    let image = Image::new(
        device,
        &ImageInfo::texture("round trip", vk::Format::R8G8B8A8_UNORM, width, height)
            .mips(2)
            .layers(2),
    )
    .expect("image");

    // Every mip and layer gets a distinct pattern, so a wrong extent or
    // subresource shows up as a mismatch.
    for mip in 0..2u32 {
        for layer in 0..2u32 {
            let mip_width = (width >> mip).max(1);
            let mip_height = (height >> mip).max(1);
            let data: Vec<u8> = (0..mip_width * mip_height * 4)
                .map(|index| ((index * 7 + mip * 31 + layer * 101) & 0xff) as u8)
                .collect();
            upload_image(device, queue, &image, mip, layer, &data).expect("upload");
            let back = read_image(device, queue, &image, mip, layer).expect("read");
            assert_eq!(back, data, "mip {mip} layer {layer}");
        }
    }

    // Subresources outside the image are errors, not silent copies.
    assert!(upload_image(device, queue, &image, 2, 0, &[0; 4]).is_err());
    assert!(read_image(device, queue, &image, 0, 2).is_err());
}

#[test]
fn upload_and_read_back_a_buffer() {
    let Some(context) = Context::new() else {
        return;
    };
    let device = &context.device;
    let queue = device.graphics_queue();
    let data: Vec<u8> = (0..1024u32).map(|index| (index * 13) as u8).collect();
    let buffer = Buffer::new(
        device,
        "round trip",
        4096,
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        Location::GpuOnly,
    )
    .expect("buffer");

    // A prefix at an offset: the staging copy must respect both.
    upload_buffer(device, queue, &buffer, 128, &data).expect("upload");
    let back = read_buffer(device, queue, &buffer, 128, data.len()).expect("read");
    assert_eq!(back, data);

    // Out-of-range requests are errors, not memory corruption.
    assert!(upload_buffer(device, queue, &buffer, 4000, &data).is_err());
    assert!(read_buffer(device, queue, &buffer, 4000, data.len()).is_err());
}
