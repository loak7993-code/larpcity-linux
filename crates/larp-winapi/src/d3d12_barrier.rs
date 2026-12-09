//! D3D12 enhanced barriers (`ID3D12GraphicsCommandList7::Barrier`) on
//! Vulkan.
//!
//! A `D3D12_BARRIER_GROUP` names sync, access and (for textures) layouts
//! before and after an operation; Vulkan needs the same in pipeline stage,
//! access and image layout masks. This module maps
//! `D3D12_BARRIER_SYNC_*` to `VkPipelineStageFlags2`,
//! `D3D12_BARRIER_ACCESS_*` to `VkAccessFlags2` and `D3D12_BARRIER_LAYOUT`
//! to `VkImageLayout`, records the barriers as one `vkCmdPipelineBarrier2`,
//! and updates the same per-resource tracking `ResourceBarrier` keeps
//! (`super::d3d12_resource::ResourceState`) so a later legacy barrier starts
//! from the layout and state the enhanced barrier left.
//!
//! A global group becomes a memory barrier; a buffer group a
//! `VkBufferMemoryBarrier2` per entry; a texture group a
//! `VkImageMemoryBarrier2` per entry, with the texture's tracked layout as
//! the old layout (the title's `LayoutBefore` may be `COMMON`, a promotion
//! hint) unless the entry discards the contents (`D3D12_BARRIER_LAYOUT_UNDEFINED`),
//! which Vulkan spells `VK_IMAGE_LAYOUT_UNDEFINED`.

use ash::vk;

use crate::Win32::Graphics::Direct3D12::*;

use super::d3d12_format;
use super::d3d12_resource::{self, ResourceState};
use super::{ID3D12GraphicsCommandList, ID3D12Resource, Kind};

/// Records the `D3D12_BARRIER_GROUP`s of one `Barrier` call on `list`.
pub(crate) fn barrier(list: &ID3D12GraphicsCommandList, groups: &[D3D12_BARRIER_GROUP]) {
    let state = list.list_state();
    let mut inner = state.inner();
    // A barrier may not be recorded inside a Vulkan render pass.
    if inner.rendering {
        inner.vk.end_rendering();
        inner.rendering = false;
    }

    let mut buffers: Vec<vk::BufferMemoryBarrier2<'_>> = Vec::new();
    let mut images: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();

    for group in groups {
        let count = group.NumBarriers as usize;
        if count == 0 {
            continue;
        }
        // SAFETY: `NumBarriers` entries of the named union member were
        // passed by the caller (D3D12's contract).
        unsafe {
            match group.Type {
                D3D12_BARRIER_TYPE_GLOBAL => {
                    let entries =
                        std::slice::from_raw_parts(group.Anonymous.pGlobalBarriers, count);
                    for entry in entries {
                        let src_stage = sync_stages(entry.SyncBefore.0);
                        let dst_stage = sync_stages(entry.SyncAfter.0);
                        let src_access = sync_access(entry.AccessBefore.0);
                        let dst_access = sync_access(entry.AccessAfter.0);
                        inner
                            .vk
                            .full_barrier(src_stage, src_access, dst_stage, dst_access);
                    }
                }
                D3D12_BARRIER_TYPE_BUFFER => {
                    let entries =
                        std::slice::from_raw_parts(group.Anonymous.pBufferBarriers, count);
                    for entry in entries {
                        let Some(resource) = entry.pResource.as_ref() else {
                            continue;
                        };
                        let Some(state) = resource_state(resource) else {
                            continue;
                        };
                        let Some(buffer) = state.buffer() else {
                            continue;
                        };
                        let mut barrier = vk::BufferMemoryBarrier2::default()
                            .src_stage_mask(sync_stages(entry.SyncBefore.0))
                            .src_access_mask(sync_access(entry.AccessBefore.0))
                            .dst_stage_mask(sync_stages(entry.SyncAfter.0))
                            .dst_access_mask(sync_access(entry.AccessAfter.0))
                            .buffer(buffer)
                            .offset(entry.Offset)
                            .size(if entry.Size == u64::MAX {
                                vk::WHOLE_SIZE
                            } else {
                                entry.Size
                            });
                        // D3D12 forbids a zero-sized range; a zero that
                        // reaches here is taken as the whole buffer, which
                        // orders more than asked and never less.
                        if barrier.size == 0 {
                            barrier = barrier.size(vk::WHOLE_SIZE);
                        }
                        buffers.push(barrier);
                        state.set_state(tracked_state(0, entry.AccessAfter.0));
                    }
                }
                D3D12_BARRIER_TYPE_TEXTURE => {
                    let entries =
                        std::slice::from_raw_parts(group.Anonymous.pTextureBarriers, count);
                    for entry in entries {
                        let Some(resource) = entry.pResource.as_ref() else {
                            continue;
                        };
                        let Some(state) = resource_state(resource) else {
                            continue;
                        };
                        let Some(image) = state.image() else {
                            continue;
                        };
                        let discard = entry.LayoutBefore.0 == D3D12_BARRIER_LAYOUT_UNDEFINED.0;
                        let old_layout = if discard {
                            vk::ImageLayout::UNDEFINED
                        } else {
                            state.layout()
                        };
                        let new_layout = image_layout(entry.LayoutAfter.0);
                        let range = subresource_range(state, &entry.Subresources);
                        images.push(
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(sync_stages(entry.SyncBefore.0))
                                .src_access_mask(sync_access(entry.AccessBefore.0))
                                .dst_stage_mask(sync_stages(entry.SyncAfter.0))
                                .dst_access_mask(sync_access(entry.AccessAfter.0))
                                .old_layout(old_layout)
                                .new_layout(new_layout)
                                .image(image)
                                .subresource_range(range),
                        );
                        state.set_layout(new_layout);
                        state.set_state(tracked_state(entry.LayoutAfter.0, entry.AccessAfter.0));
                    }
                }
                _ => {}
            }
        }
    }

    if !buffers.is_empty() || !images.is_empty() {
        inner.vk.barriers(&buffers, &images);
    }
}

/// The `ResourceState` behind an interface, if it is one.
fn resource_state(resource: &ID3D12Resource) -> Option<&ResourceState> {
    match &resource.object.kind {
        Kind::Resource(state) => Some(state),
        _ => None,
    }
}

/// The `vk::ImageSubresourceRange` a barrier entry names: every subresource
/// when the entry's first mip is `u32::MAX`, else the mip, layer and plane
/// range with `u32::MAX` meaning "to the end".
fn subresource_range(
    state: &ResourceState,
    sub: &D3D12_BARRIER_SUBRESOURCE_RANGE,
) -> vk::ImageSubresourceRange {
    if sub.IndexOrFirstMipLevel == u32::MAX {
        return d3d12_resource::full_range(state);
    }
    let desc = state.desc();
    let mips = u32::from(desc.MipLevels).max(1);
    let layers = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize).max(1)
    };
    let base_mip = sub.IndexOrFirstMipLevel;
    let level_count = count_or_rest(sub.NumMipLevels, base_mip, mips);
    let base_layer = sub.FirstArraySlice;
    let layer_count = count_or_rest(sub.NumArraySlices, base_layer, layers);
    let format_has_stencil =
        d3d12_format::is_depth(desc.Format) && d3d12_format::has_stencil(desc.Format);
    let aspect = match (sub.NumPlanes, sub.FirstPlane) {
        (1, 1) if format_has_stencil => vk::ImageAspectFlags::STENCIL,
        (1, _) if format_has_stencil => vk::ImageAspectFlags::DEPTH,
        _ => d3d12_format::aspect(desc.Format),
    };
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(base_mip)
        .level_count(level_count)
        .base_array_layer(base_layer)
        .layer_count(layer_count)
}

/// `count` from `base` up to `total`, with `u32::MAX` (and 0, which D3D12
/// forbids) meaning "the rest".
fn count_or_rest(count: u32, base: u32, total: u32) -> u32 {
    if count == 0 || count == u32::MAX {
        total.saturating_sub(base)
    } else {
        count
    }
}

/// Maps a `D3D12_BARRIER_SYNC` mask to Vulkan pipeline stages.
fn sync_stages(sync: i32) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if sync == 0 {
        return S::NONE;
    }
    if sync & (SYNC_ALL | SYNC_SPLIT) != 0 {
        return S::ALL_COMMANDS;
    }
    let mut stages = S::NONE;
    if sync & SYNC_DRAW != 0 {
        stages |= S::ALL_GRAPHICS;
    }
    if sync & SYNC_INDEX_INPUT != 0 {
        stages |= S::INDEX_INPUT;
    }
    if sync & SYNC_VERTEX_SHADING != 0 {
        stages |= S::VERTEX_SHADER;
    }
    if sync & SYNC_PIXEL_SHADING != 0 {
        stages |= S::FRAGMENT_SHADER;
    }
    if sync & SYNC_DEPTH_STENCIL != 0 {
        stages |= S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    }
    if sync & SYNC_RENDER_TARGET != 0 {
        stages |= S::COLOR_ATTACHMENT_OUTPUT;
    }
    if sync & SYNC_COMPUTE_SHADING != 0 {
        stages |= S::COMPUTE_SHADER;
    }
    if sync & SYNC_RAYTRACING != 0 {
        stages |= S::RAY_TRACING_SHADER_KHR;
    }
    if sync & SYNC_COPY != 0 {
        stages |= S::COPY;
    }
    if sync & SYNC_RESOLVE != 0 {
        stages |= S::RESOLVE;
    }
    if sync & SYNC_EXECUTE_INDIRECT != 0 {
        stages |= S::DRAW_INDIRECT;
    }
    if sync & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING) != 0 {
        stages |= S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER;
    }
    if sync & SYNC_ALL_SHADING != 0 {
        stages |= S::FRAGMENT_SHADER;
    }
    if sync & (SYNC_BUILD_AS | SYNC_COPY_AS | SYNC_EMIT_POSTBUILD) != 0 {
        stages |= S::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    if sync & SYNC_CLEAR_UAV != 0 {
        stages |= S::CLEAR;
    }
    if stages == S::NONE {
        // A bit with no Vulkan stage (the video stages): the whole pipeline
        // orders it, which is always valid.
        S::ALL_COMMANDS
    } else {
        stages
    }
}

/// Maps a `D3D12_BARRIER_ACCESS` mask to Vulkan accesses.
fn sync_access(access: i32) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    if access == 0 || access & ACCESS_NO_ACCESS != 0 {
        return A::NONE;
    }
    let mut accesses = A::NONE;
    if access & ACCESS_VERTEX_BUFFER != 0 {
        accesses |= A::VERTEX_ATTRIBUTE_READ;
    }
    if access & ACCESS_INDEX_BUFFER != 0 {
        accesses |= A::INDEX_READ;
    }
    if access & ACCESS_CONSTANT_BUFFER != 0 {
        accesses |= A::UNIFORM_READ;
    }
    if access & ACCESS_RENDER_TARGET != 0 {
        accesses |= A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0 {
        accesses |= A::SHADER_READ | A::SHADER_WRITE;
    }
    if access & ACCESS_DEPTH_STENCIL_WRITE != 0 {
        accesses |= A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if access & ACCESS_DEPTH_STENCIL_READ != 0 {
        accesses |= A::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if access & ACCESS_SHADER_RESOURCE != 0 {
        accesses |= A::SHADER_READ;
    }
    if access & ACCESS_STREAM_OUTPUT != 0 {
        accesses |= A::TRANSFORM_FEEDBACK_WRITE_EXT;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        accesses |= A::INDIRECT_COMMAND_READ;
    }
    if access & ACCESS_COPY_DEST != 0 {
        accesses |= A::TRANSFER_WRITE;
    }
    if access & ACCESS_COPY_SOURCE != 0 {
        accesses |= A::TRANSFER_READ;
    }
    if access & ACCESS_RESOLVE_DEST != 0 {
        accesses |= A::TRANSFER_WRITE;
    }
    if access & ACCESS_RESOLVE_SOURCE != 0 {
        accesses |= A::TRANSFER_READ;
    }
    if access & ACCESS_AS_READ != 0 {
        accesses |= A::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if access & ACCESS_AS_WRITE != 0 {
        accesses |= A::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    if access & ACCESS_SHADING_RATE_SOURCE != 0 {
        accesses |= A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR;
    }
    if accesses == A::NONE {
        // Only bits with no Vulkan access (the video accesses): order every
        // memory access, which is always valid.
        A::MEMORY_READ | A::MEMORY_WRITE
    } else {
        accesses
    }
}

/// Maps a `D3D12_BARRIER_LAYOUT` to a Vulkan image layout. The queue-class
/// layouts name the same memory layouts as the common ones; `UNDEFINED`
/// (discard) is `VK_IMAGE_LAYOUT_UNDEFINED`.
pub(crate) fn image_layout(layout: i32) -> vk::ImageLayout {
    use vk::ImageLayout as L;
    match layout {
        -1 => L::UNDEFINED,                                    // UNDEFINED
        0 | 18 | 24 | 30 => L::GENERAL, // COMMON, DIRECT/COMPUTE/VIDEO COMMON
        1 | 19 | 25 => L::GENERAL,      // GENERIC_READ (and the queue forms)
        2 => L::COLOR_ATTACHMENT_OPTIMAL, // RENDER_TARGET
        3 | 20 | 26 => L::GENERAL,      // UNORDERED_ACCESS
        4 => L::DEPTH_ATTACHMENT_OPTIMAL, // DEPTH_STENCIL_WRITE
        5 => L::DEPTH_READ_ONLY_OPTIMAL, // DEPTH_STENCIL_READ
        6 | 21 | 27 => L::SHADER_READ_ONLY_OPTIMAL, // SHADER_RESOURCE
        7 | 22 | 28 => L::TRANSFER_SRC_OPTIMAL, // COPY_SOURCE
        8 | 23 | 29 => L::TRANSFER_DST_OPTIMAL, // COPY_DEST
        9 => L::TRANSFER_SRC_OPTIMAL,   // RESOLVE_SOURCE
        10 => L::TRANSFER_DST_OPTIMAL,  // RESOLVE_DEST
        11 => L::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, // SHADING_RATE_SOURCE
        _ => L::GENERAL,                // video and unknown: general
    }
}

/// The legacy `D3D12_RESOURCE_STATES` an enhanced barrier leaves behind, so
/// a later `ResourceBarrier` (whose `StateBefore` may be `COMMON`) starts
/// from the right place. The access names the use; the layout is the
/// fallback.
fn tracked_state(layout: i32, access: i32) -> D3D12_RESOURCE_STATES {
    use D3D12_RESOURCE_STATES as S;
    if access != 0 && access & ACCESS_NO_ACCESS == 0 {
        if access & ACCESS_RENDER_TARGET != 0 {
            return S(D3D12_RESOURCE_STATE_RENDER_TARGET.0);
        }
        if access & ACCESS_DEPTH_STENCIL_WRITE != 0 {
            return S(D3D12_RESOURCE_STATE_DEPTH_WRITE.0);
        }
        if access & ACCESS_DEPTH_STENCIL_READ != 0 {
            return S(D3D12_RESOURCE_STATE_DEPTH_READ.0);
        }
        if access & ACCESS_UNORDERED_ACCESS != 0 {
            return S(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0);
        }
        if access & ACCESS_COPY_DEST != 0 {
            return S(D3D12_RESOURCE_STATE_COPY_DEST.0);
        }
        if access & ACCESS_COPY_SOURCE != 0 {
            return S(D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        }
        if access & ACCESS_RESOLVE_DEST != 0 {
            return S(D3D12_RESOURCE_STATE_RESOLVE_DEST.0);
        }
        if access & ACCESS_RESOLVE_SOURCE != 0 {
            return S(D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0);
        }
        if access & ACCESS_INDEX_BUFFER != 0 {
            return S(D3D12_RESOURCE_STATE_INDEX_BUFFER.0);
        }
        if access & (ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER) != 0 {
            return S(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0);
        }
        if access & ACCESS_INDIRECT_ARGUMENT != 0 {
            return S(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0);
        }
        if access & ACCESS_SHADER_RESOURCE != 0 {
            return S(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
        }
    }
    match layout {
        2 => S(D3D12_RESOURCE_STATE_RENDER_TARGET.0),
        4 => S(D3D12_RESOURCE_STATE_DEPTH_WRITE.0),
        5 => S(D3D12_RESOURCE_STATE_DEPTH_READ.0),
        3 | 20 | 26 => S(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0),
        7 | 9 | 22 | 28 => S(D3D12_RESOURCE_STATE_COPY_SOURCE.0),
        8 | 10 | 23 | 29 => S(D3D12_RESOURCE_STATE_COPY_DEST.0),
        6 | 21 | 27 => S(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0),
        1 | 19 | 25 => S(D3D12_RESOURCE_STATE_GENERIC_READ.0),
        _ => S(D3D12_RESOURCE_STATE_COMMON.0),
    }
}

// `D3D12_BARRIER_SYNC` bits.
const SYNC_ALL: i32 = 0x1;
const SYNC_DRAW: i32 = 0x2;
const SYNC_INDEX_INPUT: i32 = 0x4;
const SYNC_VERTEX_SHADING: i32 = 0x8;
const SYNC_PIXEL_SHADING: i32 = 0x10;
const SYNC_DEPTH_STENCIL: i32 = 0x20;
const SYNC_RENDER_TARGET: i32 = 0x40;
const SYNC_COMPUTE_SHADING: i32 = 0x80;
const SYNC_RAYTRACING: i32 = 0x100;
const SYNC_COPY: i32 = 0x200;
const SYNC_RESOLVE: i32 = 0x400;
const SYNC_EXECUTE_INDIRECT: i32 = 0x800;
const SYNC_ALL_SHADING: i32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: i32 = 0x2000;
const SYNC_EMIT_POSTBUILD: i32 = 0x4000;
const SYNC_CLEAR_UAV: i32 = 0x8000;
const SYNC_BUILD_AS: i32 = 0x800000;
const SYNC_COPY_AS: i32 = 0x1000000;
const SYNC_SPLIT: i32 = -2147483648;

// `D3D12_BARRIER_ACCESS` bits.
const ACCESS_VERTEX_BUFFER: i32 = 0x1;
const ACCESS_CONSTANT_BUFFER: i32 = 0x2;
const ACCESS_INDEX_BUFFER: i32 = 0x4;
const ACCESS_RENDER_TARGET: i32 = 0x8;
const ACCESS_UNORDERED_ACCESS: i32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: i32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: i32 = 0x40;
const ACCESS_SHADER_RESOURCE: i32 = 0x80;
const ACCESS_STREAM_OUTPUT: i32 = 0x100;
const ACCESS_INDIRECT_ARGUMENT: i32 = 0x200;
const ACCESS_COPY_DEST: i32 = 0x400;
const ACCESS_COPY_SOURCE: i32 = 0x800;
const ACCESS_RESOLVE_DEST: i32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: i32 = 0x2000;
const ACCESS_AS_READ: i32 = 0x4000;
const ACCESS_AS_WRITE: i32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: i32 = 0x10000;
const ACCESS_NO_ACCESS: i32 = -2147483648;
