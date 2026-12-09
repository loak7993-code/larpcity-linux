//! Command pools and command lists.
//!
//! The D3D12 host records into `ID3D12GraphicsCommandList`; this is the same
//! idea on `VkCommandBuffer`, with dynamic rendering standing in for render
//! passes and synchronization2 barriers for D3D12 resource barriers.
//!
//! A [`CommandList`] keeps its [`CommandPool`] alive, so buffers are never
//! freed under a recording thread.

use std::sync::Arc;

use ash::vk;

use crate::device::{Device, Queue};
use crate::memory::{Image, aspect, is_depth};
use crate::Result;

struct CommandPoolInner {
    device: Device,
    pool: vk::CommandPool,
    family: u32,
}

impl Drop for CommandPoolInner {
    fn drop(&mut self) {
        // SAFETY: every command buffer allocated from the pool holds a
        // clone of this pool, so none is left; the device is alive.
        unsafe {
            self.device
                .raw()
                .destroy_command_pool(self.pool, None)
        };
    }
}

/// A command pool for one queue family.
#[derive(Clone)]
pub struct CommandPool {
    inner: Arc<CommandPoolInner>,
}

impl CommandPool {
    /// Makes a pool for `queue`'s family. Buffers may be reset
    /// individually.
    pub fn new(device: &Device, queue: &Queue) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue.family())
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        // SAFETY: the device is alive.
        let pool = unsafe { device.raw().create_command_pool(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a command pool: {error}"))?;
        Ok(Self {
            inner: Arc::new(CommandPoolInner {
                device: device.clone(),
                pool,
                family: queue.family(),
            }),
        })
    }

    /// The raw pool.
    pub fn handle(&self) -> vk::CommandPool {
        self.inner.pool
    }

    /// The queue family it serves.
    pub fn family(&self) -> u32 {
        self.inner.family
    }

    /// Allocates `count` primary command lists.
    pub fn allocate(&self, count: u32) -> Result<Vec<CommandList>> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.inner.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool is alive.
        let buffers = unsafe {
            self.inner
                .device
                .raw()
                .allocate_command_buffers(&info)
        }
        .map_err(|error| anyhow::anyhow!("allocating command buffers: {error}"))?;
        Ok(buffers
            .into_iter()
            .map(|buffer| CommandList {
                device: self.inner.device.clone(),
                pool: self.clone(),
                buffer,
                recording: false,
            })
            .collect())
    }

    /// Allocates one primary command list.
    pub fn one(&self) -> Result<CommandList> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.inner.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let device = self.inner.device.raw();
        let mut buffer = vk::CommandBuffer::null();
        // SAFETY: the pool is alive and `buffer` is room for exactly the
        // one buffer the info asks for. Going through the entry point
        // directly keeps the single-buffer path free of ash's result Vec.
        let result = unsafe {
            (device.fp_v1_0().allocate_command_buffers)(device.handle(), &info, &mut buffer)
        };
        if result != vk::Result::SUCCESS {
            return Err(anyhow::anyhow!("allocating a command buffer: {result:?}"));
        }
        Ok(CommandList {
            device: self.inner.device.clone(),
            pool: self.clone(),
            buffer,
            recording: false,
        })
    }

    /// Frees a command list early (its Drop does the same).
    pub fn free(&self, list: CommandList) {
        drop(list);
    }
}

/// A recorded (or recording) Vulkan command list.
pub struct CommandList {
    device: Device,
    pool: CommandPool,
    buffer: vk::CommandBuffer,
    recording: bool,
}

impl CommandList {
    /// The raw command buffer.
    pub fn handle(&self) -> vk::CommandBuffer {
        self.buffer
    }

    /// The device it belongs to.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Starts recording. `one_time` says the list will be submitted once
    /// and never reset.
    pub fn begin(&mut self, one_time: bool) -> Result<()> {
        anyhow::ensure!(!self.recording, "command list is already recording");
        let info = vk::CommandBufferBeginInfo::default().flags(if one_time {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        } else {
            vk::CommandBufferUsageFlags::empty()
        });
        // SAFETY: the buffer is allocated and not recording.
        unsafe { self.device.raw().begin_command_buffer(self.buffer, &info) }
            .map_err(|error| anyhow::anyhow!("beginning a command list: {error}"))?;
        self.recording = true;
        Ok(())
    }

    /// Finishes recording.
    pub fn end(&mut self) -> Result<()> {
        anyhow::ensure!(self.recording, "command list is not recording");
        // SAFETY: the buffer is recording.
        unsafe { self.device.raw().end_command_buffer(self.buffer) }
            .map_err(|error| anyhow::anyhow!("ending a command list: {error}"))?;
        self.recording = false;
        Ok(())
    }

    /// Puts the list back to the initial state so it can be recorded again.
    pub fn reset(&mut self) -> Result<()> {
        anyhow::ensure!(!self.recording, "cannot reset a recording list");
        // SAFETY: the buffer is not pending: the caller resets only after the
        // submission that used it completed.
        unsafe {
            self.device
                .raw()
                .reset_command_buffer(self.buffer, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|error| anyhow::anyhow!("resetting a command list: {error}"))
    }

    /// A barrier over memory, buffers and images.
    pub fn barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
        buffers: &[vk::BufferMemoryBarrier2<'_>],
        images: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        let dependency = vk::DependencyInfo::default()
            .buffer_memory_barriers(buffers)
            .image_memory_barriers(images);
        let memory = vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access);
        let dependency = dependency.memory_barriers(std::slice::from_ref(&memory));
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_pipeline_barrier2(self.buffer, &dependency)
        };
    }

    /// A barrier batch: one `vkCmdPipelineBarrier2` carrying every buffer and
    /// image barrier in the slices.
    ///
    /// Each barrier's own stage and access masks scope it, so a batch needs no
    /// extra memory barrier, and this allocates nothing: the dependency
    /// borrows the caller's slices.
    pub fn barriers(
        &mut self,
        buffers: &[vk::BufferMemoryBarrier2<'_>],
        images: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        if buffers.is_empty() && images.is_empty() {
            return;
        }
        let dependency = vk::DependencyInfo::default()
            .buffer_memory_barriers(buffers)
            .image_memory_barriers(images);
        // SAFETY: the buffer is recording and the barriers are the caller's.
        unsafe {
            self.device
                .raw()
                .cmd_pipeline_barrier2(self.buffer, &dependency)
        };
    }

    /// A full barrier between two uses of everything.
    pub fn full_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        self.barrier(src_stage, src_access, dst_stage, dst_access, &[], &[]);
    }

    /// A barrier on a raw image (a swapchain image, say), not tracked.
    pub fn image_barrier_raw(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(range);
        self.barrier(src_stage, src_access, dst_stage, dst_access, &[], &[barrier]);
    }

    /// Transitions `image` from its tracked layout to `new_layout`.
    pub fn transition_image(
        &mut self,
        image: &Image,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(image.layout())
            .new_layout(new_layout)
            .image(image.handle())
            .subresource_range(full_range(image));
        // One batched call, no memory barrier: the image barrier's own masks
        // order every access to this image.
        self.barriers(&[], std::slice::from_ref(&barrier));
        image.set_layout(new_layout);
    }

    /// Copies a whole buffer into another.
    pub fn copy_buffer(&mut self, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
        // SAFETY: the buffer is recording and the handles are the caller's.
        unsafe {
            self.device
                .raw()
                .cmd_copy_buffer(self.buffer, src, dst, regions)
        };
    }

    /// Copies a buffer into an image.
    pub fn copy_buffer_to_image(
        &mut self,
        src: vk::Buffer,
        dst: &Image,
        regions: &[vk::BufferImageCopy],
    ) {
        // SAFETY: the buffer is recording; the image is in TRANSFER_DST.
        unsafe {
            self.device.raw().cmd_copy_buffer_to_image(
                self.buffer,
                src,
                dst.handle(),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            )
        };
    }

    /// Copies an image into a buffer.
    pub fn copy_image_to_buffer(
        &mut self,
        src: &Image,
        dst: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        // SAFETY: the buffer is recording; the image is in TRANSFER_SRC.
        unsafe {
            self.device.raw().cmd_copy_image_to_buffer(
                self.buffer,
                src.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                regions,
            )
        };
    }

    /// Fills a buffer with `value`.
    pub fn fill_buffer(&mut self, dst: vk::Buffer, offset: u64, size: u64, value: u32) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_fill_buffer(self.buffer, dst, offset, size, value)
        };
    }

    /// Clears an image's first mip and layer to `color`.
    pub fn clear_color_image(&mut self, image: &Image, color: vk::ClearColorValue) {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect(image.format()))
            .base_mip_level(0)
            .level_count(image.mip_levels())
            .base_array_layer(0)
            .layer_count(image.array_layers());
        // SAFETY: the buffer is recording; the image is in TRANSFER_DST.
        unsafe {
            self.device.raw().cmd_clear_color_image(
                self.buffer,
                image.handle(),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &color,
                &[range],
            )
        };
    }

    /// Begins dynamic rendering into `colors` and optionally `depth`.
    pub fn begin_rendering(
        &mut self,
        area: vk::Rect2D,
        colors: &[RenderingAttachment],
        depth: Option<RenderingAttachment>,
    ) {
        let color_attachments: Vec<vk::RenderingAttachmentInfo<'_>> =
            colors.iter().map(RenderingAttachment::info).collect();
        let depth_attachment = depth.as_ref().map(RenderingAttachment::info);
        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&color_attachments);
        if let Some(depth) = &depth_attachment {
            info = info.depth_attachment(depth);
        }
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_begin_rendering(self.buffer, &info)
        };
    }

    /// Ends dynamic rendering.
    pub fn end_rendering(&mut self) {
        // SAFETY: the buffer is recording inside a rendering instance.
        unsafe { self.device.raw().cmd_end_rendering(self.buffer) };
    }

    /// Sets the viewport.
    pub fn set_viewport(&mut self, viewport: vk::Viewport) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_set_viewport(self.buffer, 0, &[viewport])
        };
    }

    /// Sets the scissor rectangle.
    pub fn set_scissor(&mut self, scissor: vk::Rect2D) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_set_scissor(self.buffer, 0, &[scissor])
        };
    }

    /// Binds a graphics pipeline.
    pub fn bind_graphics_pipeline(&mut self, pipeline: vk::Pipeline) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_bind_pipeline(self.buffer, vk::PipelineBindPoint::GRAPHICS, pipeline)
        };
    }

    /// Binds a compute pipeline.
    pub fn bind_compute_pipeline(&mut self, pipeline: vk::Pipeline) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_bind_pipeline(self.buffer, vk::PipelineBindPoint::COMPUTE, pipeline)
        };
    }

    /// Binds descriptor sets.
    pub fn bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device.raw().cmd_bind_descriptor_sets(
                self.buffer,
                bind_point,
                layout,
                0,
                sets,
                dynamic_offsets,
            )
        };
    }

    /// Pushes constants to every stage.
    pub fn push_constants(&mut self, layout: vk::PipelineLayout, offset: u32, data: &[u8]) {
        // SAFETY: the buffer is recording; `data` is copied by the driver.
        unsafe {
            self.device.raw().cmd_push_constants(
                self.buffer,
                layout,
                vk::ShaderStageFlags::ALL,
                offset,
                data,
            )
        };
    }

    /// Draws `vertices` vertices starting at `first`.
    pub fn draw(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        // SAFETY: the buffer is recording with a graphics pipeline bound.
        unsafe {
            self.device.raw().cmd_draw(
                self.buffer,
                vertices,
                instances,
                first,
                first_instance,
            )
        };
    }

    /// Draws indexed geometry.
    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        // SAFETY: the buffer is recording with a graphics pipeline bound.
        unsafe {
            self.device.raw().cmd_draw_indexed(
                self.buffer,
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            )
        };
    }

    /// Draws from an indirect buffer.
    pub fn draw_indirect(&mut self, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        // SAFETY: the buffer is recording with a graphics pipeline bound.
        unsafe {
            self.device
                .raw()
                .cmd_draw_indirect(self.buffer, buffer, offset, count, stride)
        };
    }

    /// Dispatches a compute grid.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        // SAFETY: the buffer is recording with a compute pipeline bound.
        unsafe { self.device.raw().cmd_dispatch(self.buffer, x, y, z) };
    }

    /// Dispatches from an indirect buffer.
    pub fn dispatch_indirect(&mut self, buffer: vk::Buffer, offset: u64) {
        // SAFETY: the buffer is recording with a compute pipeline bound.
        unsafe {
            self.device
                .raw()
                .cmd_dispatch_indirect(self.buffer, buffer, offset)
        };
    }

    /// Draws indexed geometry from an indirect buffer.
    pub fn draw_indexed_indirect(&mut self, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        // SAFETY: the buffer is recording with a graphics pipeline bound.
        unsafe {
            self.device
                .raw()
                .cmd_draw_indexed_indirect(self.buffer, buffer, offset, count, stride)
        };
    }

    /// Binds vertex buffers.
    pub fn bind_vertex_buffers(&mut self, first: u32, buffers: &[vk::Buffer], offsets: &[u64]) {
        // SAFETY: the buffer is recording and the handles are the caller's.
        unsafe {
            self.device
                .raw()
                .cmd_bind_vertex_buffers(self.buffer, first, buffers, offsets)
        };
    }

    /// Binds an index buffer.
    pub fn bind_index_buffer(&mut self, buffer: vk::Buffer, offset: u64, ty: vk::IndexType) {
        // SAFETY: as above.
        unsafe {
            self.device
                .raw()
                .cmd_bind_index_buffer(self.buffer, buffer, offset, ty)
        };
    }

    /// Sets the blend constants.
    pub fn set_blend_constants(&mut self, constants: [f32; 4]) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_set_blend_constants(self.buffer, &constants)
        };
    }

    /// Sets the stencil reference.
    pub fn set_stencil_reference(&mut self, reference: u32) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_set_stencil_reference(self.buffer, vk::StencilFaceFlags::empty(), reference)
        };
    }

    /// Copies between two raw images (no layout tracking: the caller owns the
    /// layouts).
    pub fn copy_image_raw(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) {
        // SAFETY: the buffer is recording and the images are in the layouts.
        unsafe {
            self.device.raw().cmd_copy_image(
                self.buffer,
                src,
                src_layout,
                dst,
                dst_layout,
                regions,
            )
        };
    }

    /// Copies a raw buffer into a raw image.
    pub fn copy_buffer_to_image_raw(
        &mut self,
        src: vk::Buffer,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) {
        // SAFETY: the buffer is recording and the image is in the layout.
        unsafe {
            self.device.raw().cmd_copy_buffer_to_image(
                self.buffer,
                src,
                dst,
                dst_layout,
                regions,
            )
        };
    }

    /// Copies a raw image into a raw buffer.
    pub fn copy_image_to_buffer_raw(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        // SAFETY: the buffer is recording and the image is in the layout.
        unsafe {
            self.device.raw().cmd_copy_image_to_buffer(
                self.buffer,
                src,
                src_layout,
                dst,
                regions,
            )
        };
    }

    /// Clears a depth-stencil image.
    pub fn clear_depth_stencil_image(
        &mut self,
        image: vk::Image,
        layout: vk::ImageLayout,
        depth: f32,
        stencil: u32,
        range: vk::ImageSubresourceRange,
    ) {
        let value = vk::ClearDepthStencilValue { depth, stencil };
        // SAFETY: the buffer is recording and the image is in the layout.
        unsafe {
            self.device.raw().cmd_clear_depth_stencil_image(
                self.buffer,
                image,
                layout,
                &value,
                &[range],
            )
        };
    }

    /// Resolves a multisampled image into a single-sampled one.
    pub fn resolve_image_raw(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageResolve],
    ) {
        // SAFETY: the buffer is recording and the images are in the layouts.
        unsafe {
            self.device.raw().cmd_resolve_image(
                self.buffer,
                src,
                src_layout,
                dst,
                dst_layout,
                regions,
            )
        };
    }
}

impl Drop for CommandList {
    fn drop(&mut self) {
        // The pool frees the buffer with it. Keep the field alive to the end
        // so the pool outlives the buffer.
        let _ = &self.pool;
        let _ = self.device;
    }
}

impl std::fmt::Debug for CommandList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandList")
            .field("buffer", &self.buffer)
            .field("recording", &self.recording)
            .finish()
    }
}

/// One color or depth attachment of a dynamic rendering instance.
#[derive(Clone, Copy)]
pub struct RenderingAttachment {
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
    pub clear: vk::ClearValue,
}

impl std::fmt::Debug for RenderingAttachment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderingAttachment")
            .field("view", &self.view)
            .field("layout", &self.layout)
            .field("load", &self.load)
            .field("store", &self.store)
            .finish()
    }
}

impl RenderingAttachment {
    /// An attachment cleared to `clear`.
    pub fn clear(view: vk::ImageView, layout: vk::ImageLayout, clear: vk::ClearValue) -> Self {
        Self {
            view,
            layout,
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
            clear,
        }
    }

    /// An attachment loaded with what was there.
    pub fn load(view: vk::ImageView, layout: vk::ImageLayout) -> Self {
        Self {
            view,
            layout,
            load: vk::AttachmentLoadOp::LOAD,
            store: vk::AttachmentStoreOp::STORE,
            clear: vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0; 4],
                },
            },
        }
    }

    fn info(&self) -> vk::RenderingAttachmentInfo<'_> {
        vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(self.layout)
            .load_op(self.load)
            .store_op(self.store)
            .clear_value(self.clear)
    }
}

/// The subresource range of an image's first aspect, all levels.
pub fn full_range(image: &Image) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect(image.format()))
        .base_mip_level(0)
        .level_count(image.mip_levels())
        .base_array_layer(0)
        .layer_count(image.array_layers())
}

/// The stage and access a layout is used at, for transitions.
pub fn layout_use(
    layout: vk::ImageLayout,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

/// Whether a layout is a depth attachment.
pub fn is_depth_layout(layout: vk::ImageLayout) -> bool {
    matches!(
        layout,
        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
            | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            | vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
            | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    )
}

/// The depth aspect of a format, for attachment ranges.
pub fn depth_aspect(format: vk::Format) -> bool {
    is_depth(format)
}

impl CommandList {
    /// Resets queries on the GPU timeline.
    pub fn reset_query_pool(&mut self, pool: vk::QueryPool, first: u32, count: u32) {
        // SAFETY: the buffer is recording and the pool is the caller's.
        unsafe {
            self.device
                .raw()
                .cmd_reset_query_pool(self.buffer, pool, first, count)
        };
    }

    /// Starts a query.
    pub fn begin_query(&mut self, pool: vk::QueryPool, index: u32, flags: vk::QueryControlFlags) {
        // SAFETY: the buffer is recording.
        unsafe {
            self.device
                .raw()
                .cmd_begin_query(self.buffer, pool, index, flags)
        };
    }

    /// Ends a query.
    pub fn end_query(&mut self, pool: vk::QueryPool, index: u32) {
        // SAFETY: the buffer is recording.
        unsafe { self.device.raw().cmd_end_query(self.buffer, pool, index) };
    }

    /// Writes a timestamp.
    pub fn write_timestamp(
        &mut self,
        stage: vk::PipelineStageFlags2,
        pool: vk::QueryPool,
        index: u32,
    ) {
        // SAFETY: the buffer is recording and the pool is the caller's.
        unsafe {
            self.device
                .raw()
                .cmd_write_timestamp2(self.buffer, stage, pool, index)
        };
    }

    /// Copies query results into a buffer.
    pub fn copy_query_results(
        &mut self,
        pool: vk::QueryPool,
        first: u32,
        count: u32,
        dst: vk::Buffer,
        offset: u64,
        stride: u64,
        flags: vk::QueryResultFlags,
    ) {
        // SAFETY: the buffer is recording, and the destination buffer was
        // made for query copies.
        unsafe {
            self.device.raw().cmd_copy_query_pool_results(
                self.buffer, pool, first, count, dst, offset, stride, flags,
            )
        };
    }
}

/// Records `record` into a one-time command list, submits it to `queue` and
/// waits for it: the immediate-submit pattern uploads use.
pub fn immediate(
    device: &Device,
    queue: &Queue,
    record: impl FnOnce(&mut CommandList) -> Result<()>,
) -> Result<()> {
    let pool = CommandPool::new(device, queue)?;
    let mut list = pool.one()?;
    list.begin(true)?;
    record(&mut list)?;
    list.end()?;
    let fence = crate::sync::Fence::new(device, false)?;
    device.submit_commands(queue, &[list.handle()], fence.handle())?;
    // The pool and the caller's staging memory can be released after this submission completes.
    match fence.wait(u64::MAX) {
        Ok(true) => Ok(()),
        _ => device.queue_wait_idle(queue),
    }
}
