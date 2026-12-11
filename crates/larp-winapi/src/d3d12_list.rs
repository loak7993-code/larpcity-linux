//! `ID3D12CommandAllocator`, `ID3D12GraphicsCommandList` and query heaps.
//!
//! A D3D12 command list is a recording of GPU commands, reset against an
//! allocator and closed before submission. Here it owns a
//! [`larp_vk::commands::CommandList`] and mirrors the observable D3D12
//! lifecycle: `Reset` puts it back in the recording state, `Close` ends
//! recording, and `ExecuteCommandLists` on a queue runs the result.
//!
//! Resource barriers become `vkCmdPipelineBarrier2` dependencies with the
//! D3D12 state tracked per resource; copies, clears, draws and dispatches
//! are the matching Vulkan commands. Root parameter binds are recorded and
//! flushed at draw/dispatch as push descriptors and push constants.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use larp_vk::commands::{CommandList, CommandPool, RenderingAttachment};
use larp_vk::descriptors::PushWrites;
use larp_vk::device::Device;
use larp_vk::query::QueryPool;

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_BOX, D3D12_CLEAR_FLAGS, D3D12_COMMAND_LIST_FLAGS, D3D12_COMMAND_LIST_TYPE,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_SIGNATURE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_VIRTUAL_ADDRESS,
    D3D12_INDEX_BUFFER_VIEW, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE,
    D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RANGE, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_READ,
    D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
    D3D12_RESOURCE_STATES, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandSignature, ID3D12GraphicsCommandList,
    ID3D12Heap, ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource, ID3D12RootSignature,
};
use crate::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use crate::core::{Error, Param, Result};

use super::d3d12_format::{aspect, is_depth, vk_format};
use super::d3d12_resource::{self as resource, BufferBacking, ImageBacking, ResourceState};
use super::{HasObject, ID3D12Device, Kind, Object};

/// The allocator behind a command list: D3D12's memory for recorded
/// commands.
pub struct AllocatorState {
    pub device: Device,
    pub kind: D3D12_COMMAND_LIST_TYPE,
}

impl std::fmt::Debug for AllocatorState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllocatorState")
            .field("kind", &self.kind)
            .finish()
    }
}

/// A query heap: a Vulkan query pool.
pub struct QueryHeapState {
    pub device: Device,
    pub kind: D3D12_QUERY_HEAP_TYPE,
    pub pool: QueryPool,
}

impl std::fmt::Debug for QueryHeapState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryHeapState")
            .field("kind", &self.kind)
            .finish()
    }
}

/// A command signature: the argument layout of an indirect command.
pub struct CommandSignatureState {
    pub device: Device,
    pub byte_stride: u32,
    pub arguments: Vec<i32>,
}

impl std::fmt::Debug for CommandSignatureState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandSignatureState")
            .field("byte_stride", &self.byte_stride)
            .field("arguments", &self.arguments)
            .finish()
    }
}

/// A value bound to one root parameter.
#[derive(Clone)]
pub enum Bound {
    /// Root constants, as 32-bit words.
    Constants(Vec<u32>),
    /// A root CBV/SRV/UAV: a GPU address resolved at flush.
    Address { address: u64, kind: RootKind },
    /// A descriptor table: a GPU handle into a bound heap.
    Table { gpu: D3D12_GPU_DESCRIPTOR_HANDLE },
}

/// Which kind of root descriptor an address is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootKind {
    Cbv,
    Srv,
    Uav,
}

/// What a bind point last pushed to the command buffer, so a draw that
/// changes nothing pushes nothing.
#[derive(Default)]
pub struct FlushedRoot {
    /// The root signature object the entries were pushed under.
    root: Option<usize>,
    /// Per root parameter, what the shader last got.
    params: Vec<Option<FlushedParam>>,
}

/// One root parameter's last pushed value.
enum FlushedParam {
    /// Root constants: the words the shader has.
    Constants(Vec<u32>),
    /// A root buffer descriptor.
    Address { address: u64, kind: RootKind },
    /// The table and heap revision last pushed at this parameter.
    Table { gpu: u64, heap_base: u64, generation: u64 },
}

impl FlushedRoot {
    /// Forgets everything: the next flush pushes all of it again.
    pub fn invalidate(&mut self) {
        self.root = None;
        self.params.clear();
    }
}

/// The recorded state of one command list.
pub struct ListInner {
    pub vk: CommandList,
    recording_pool: Arc<CommandPool>,
    pub allocator: Option<Arc<Object>>,
    pub pso: Option<Arc<Object>>,
    pub graphics_root: Option<Arc<Object>>,
    pub compute_root: Option<Arc<Object>>,
    pub graphics_params: Vec<Option<Bound>>,
    pub compute_params: Vec<Option<Bound>>,
    /// The descriptor heaps bound with `SetDescriptorHeaps`, in D3D12 order.
    pub heaps: Vec<Arc<Object>>,
    pub rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub viewport: Option<vk::Viewport>,
    pub scissor: Option<vk::Rect2D>,
    pub topology: vk::PrimitiveTopology,
    pub vertex_buffers: Vec<(u32, D3D12_VERTEX_BUFFER_VIEW)>,
    pub index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub blend_factor: [f32; 4],
    pub stencil_ref: u32,
    pipeline_dirty: bool,
    dynamic_state_dirty: bool,
    vertex_input_dirty: bool,
    /// Whether a dynamic rendering instance is open.
    pub rendering: bool,
    /// The root values last pushed, per bind point (graphics, compute).
    pub flushed: [FlushedRoot; 2],
    /// Scratch for vertex-buffer binds, reused by every draw.
    pub vb_buffers: Vec<vk::Buffer>,
    pub vb_offsets: Vec<u64>,
}

/// A D3D12 graphics command list.
pub struct ListState {
    pub device: Device,
    /// The device interface that made it, for resolving descriptor handles
    /// and GPU addresses.
    pub device_object: Arc<Object>,
    pub kind: D3D12_COMMAND_LIST_TYPE,
    pub open: AtomicBool,
    pub inner: Mutex<ListInner>,
}

impl std::fmt::Debug for ListState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListState")
            .field("kind", &self.kind)
            .field("open", &self.open.load(Ordering::Acquire))
            .finish()
    }
}

/// Pins the recorded buffer and its pool while the queue uses the handle.
pub fn command_buffer_of(object: &Object) -> Option<(vk::CommandBuffer, Arc<CommandPool>)> {
    let Kind::GraphicsCommandList(state) = &object.kind else { return None };
    let inner = state.inner();
    (!state.is_open()).then(|| (inner.vk.handle(), Arc::clone(&inner.recording_pool)))
}

/// The Vulkan layout and synchronization of a D3D12 resource state.
pub fn state_use(
    state: D3D12_RESOURCE_STATES,
) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let value = state.0;
    let contains = |flag: D3D12_RESOURCE_STATES| value & flag.0 != 0;
    if contains(D3D12_RESOURCE_STATE_RENDER_TARGET) {
        (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        )
    } else if contains(D3D12_RESOURCE_STATE_DEPTH_WRITE) {
        (
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
    } else if contains(D3D12_RESOURCE_STATE_DEPTH_READ) {
        (
            vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        (
            vk::ImageLayout::GENERAL,
            S::ALL_COMMANDS,
            A::SHADER_READ | A::SHADER_WRITE,
        )
    } else if contains(D3D12_RESOURCE_STATE_COPY_DEST) {
        (
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            S::COPY,
            A::TRANSFER_WRITE,
        )
    } else if contains(D3D12_RESOURCE_STATE_COPY_SOURCE) {
        (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            S::COPY,
            A::TRANSFER_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_RESOLVE_DEST) {
        (
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            S::RESOLVE,
            A::TRANSFER_WRITE,
        )
    } else if contains(D3D12_RESOURCE_STATE_RESOLVE_SOURCE) {
        (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            S::RESOLVE,
            A::TRANSFER_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            S::FRAGMENT_SHADER,
            A::SHADER_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            S::VERTEX_SHADER
                | S::COMPUTE_SHADER
                | S::GEOMETRY_SHADER
                | S::TESSELLATION_CONTROL_SHADER
                | S::TESSELLATION_EVALUATION_SHADER,
            A::SHADER_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_INDEX_BUFFER) {
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            S::INDEX_INPUT,
            A::INDEX_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER) {
        (
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            S::VERTEX_INPUT | S::VERTEX_SHADER,
            A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT) {
        (
            vk::ImageLayout::GENERAL,
            S::DRAW_INDIRECT,
            A::INDIRECT_COMMAND_READ,
        )
    } else if contains(D3D12_RESOURCE_STATE_PREDICATION) {
        (
            vk::ImageLayout::GENERAL,
            S::ALL_COMMANDS,
            A::INDIRECT_COMMAND_READ,
        )
    } else {
        // COMMON/PRESENT and GENERIC_READ combinations: a general layout
        // covers everything.
        let (stage, access) = if contains(D3D12_RESOURCE_STATE_GENERIC_READ) {
            (
                S::ALL_GRAPHICS | S::COMPUTE_SHADER,
                A::SHADER_READ | A::MEMORY_READ,
            )
        } else {
            (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE)
        };
        (vk::ImageLayout::GENERAL, stage, access)
    }
}

fn buffer_barrier(
    list: &mut CommandList,
    buffer: vk::Buffer,
    src: D3D12_RESOURCE_STATES,
    dst: D3D12_RESOURCE_STATES,
) {
    let (_, src_stage, src_access) = state_use(src);
    let (_, dst_stage, dst_access) = state_use(dst);
    let barrier = vk::BufferMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE);
    list.barrier(
        src_stage,
        src_access,
        dst_stage,
        dst_access,
        &[barrier],
        &[],
    );
}

/// Transitions `resource` from its tracked state to `to`, recording the
/// Vulkan barrier and updating the tracked state.
pub fn transition(resource: &ResourceState, list: &mut CommandList, to: D3D12_RESOURCE_STATES) {
    let from = resource.state();
    if from.0 == to.0 {
        return;
    }
    let (_, src_stage, src_access) = state_use(from);
    let (dst_layout, dst_stage, dst_access) = state_use(to);
    if let Some(buffer) = resource.buffer() {
        buffer_barrier(list, buffer, from, to);
    } else if let Some(image) = resource.image() {
        let range = resource::full_range(resource);
        list.image_barrier_raw(
            image,
            range,
            resource.layout(),
            dst_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        );
        resource.set_layout(dst_layout);
    }
    resource.set_state(to);
}

/// Transitions a texture to a layout without changing its D3D12 state (for
/// clears and copies that must leave the state as they found it).
fn transition_layout(
    resource: &ResourceState,
    list: &mut CommandList,
    layout: vk::ImageLayout,
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
) {
    let Some(image) = resource.image() else {
        return;
    };
    let range = resource::full_range(resource);
    let (_, src_stage, src_access) = state_use(resource.state());
    list.image_barrier_raw(
        image,
        range,
        resource.layout(),
        layout,
        src_stage,
        src_access,
        stage,
        access,
    );
    resource.set_layout(layout);
}

impl ListState {
    /// The state of the list behind an object.
    pub fn inner(&self) -> std::sync::MutexGuard<'_, ListInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether the list is recording.
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }
}

fn list_state(list: &ID3D12GraphicsCommandList) -> &ListState {
    match &list.object.kind {
        Kind::GraphicsCommandList(state) => state,
        _ => unreachable!("the interface kind matches the object"),
    }
}

fn resource_state(resource: &ID3D12Resource) -> &ResourceState {
    match &resource.object.kind {
        Kind::Resource(state) => state,
        _ => unreachable!("the interface kind matches the object"),
    }
}

/// Ends an open dynamic rendering instance.
fn end_rendering(inner: &mut ListInner) {
    if inner.rendering {
        inner.vk.end_rendering();
        inner.rendering = false;
    }
}

impl ID3D12GraphicsCommandList {
    /// The list state behind the interface.
    pub fn list_state(&self) -> &ListState {
        list_state(self)
    }

    /// Returns the list to the recording state on `pallocator`.
    pub fn Reset<P0, P1>(&self, pallocator: P0, pinitialstate: P1) -> Result<()>
    where
        P0: Param<ID3D12CommandAllocator>,
        P1: Param<ID3D12PipelineState>,
    {
        let state = list_state(self);
        if state.is_open() {
            return Err(Error::from_hresult(E_FAIL));
        }
        let allocator = pallocator.param();
        let pso = pinitialstate.param();
        let allocator_object = allocator
            .as_ref()
            .map(|allocator| match &allocator.object.kind {
                Kind::CommandAllocator(_) => allocator.object_arc(),
                _ => unreachable!("the interface kind matches the object"),
            });
        let pso_object = pso.as_ref().map(|pso| match &pso.object.kind {
            Kind::PipelineState(_) => pso.object_arc(),
            _ => unreachable!("the interface kind matches the object"),
        });
        let mut inner = state.inner();
        if state.is_open() || allocator_object.as_ref().is_none_or(|a| {
            !matches!(&a.kind, Kind::CommandAllocator(alloc) if alloc.kind == state.kind && alloc.device.raw().handle() == state.device.raw().handle())
        }) {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        if Arc::strong_count(&inner.recording_pool) > 1 {
            // The queue owns the old recording until its timeline completes.
            let queue = if state.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                state.device.compute_queue()
            } else if state.kind == D3D12_COMMAND_LIST_TYPE_COPY {
                state.device.transfer_queue()
            } else {
                state.device.graphics_queue()
            };
            let pool = CommandPool::new(&state.device, queue).map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
            inner.vk = pool.one().map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
            inner.recording_pool = Arc::new(pool);
        } else {
            inner.vk.reset().map_err(|_| Error::from_hresult(E_FAIL))?;
        }
        inner
            .vk
            .begin(false)
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        inner.allocator = allocator_object;
        inner.pso = pso_object;
        inner.graphics_root = None;
        inner.compute_root = None;
        inner.graphics_params.clear();
        inner.compute_params.clear();
        inner.heaps.clear();
        inner.rtvs.clear();
        inner.dsv = None;
        inner.viewport = None;
        inner.scissor = None;
        inner.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        inner.vertex_buffers.clear();
        inner.index_buffer = None;
        inner.blend_factor = [0.0; 4];
        inner.stencil_ref = 0;
        inner.pipeline_dirty = true;
        inner.dynamic_state_dirty = true;
        inner.vertex_input_dirty = true;
        inner.rendering = false;
        inner.flushed[0].invalidate();
        inner.flushed[1].invalidate();
        inner.vb_buffers.clear();
        inner.vb_offsets.clear();
        state.open.store(true, Ordering::Release);
        Ok(())
    }

    /// Ends recording.
    pub fn Close(&self) -> Result<()> {
        let state = list_state(self);
        if !state.is_open() {
            return Err(Error::from_hresult(E_FAIL));
        }
        let mut inner = state.inner();
        end_rendering(&mut inner);
        inner.vk.end().map_err(|_| Error::from_hresult(E_FAIL))?;
        state.open.store(false, Ordering::Release);
        Ok(())
    }

    /// Sets the pipeline state.
    pub fn SetPipelineState<P0>(&self, ppipelinestate: P0)
    where
        P0: Param<ID3D12PipelineState>,
    {
        let Some(pso) = ppipelinestate.param() else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        let pso = pso.object_arc();
        if inner.pso.as_ref().is_some_and(|bound| Arc::ptr_eq(bound, &pso)) {
            return;
        }
        inner.pso = Some(pso);
        inner.pipeline_dirty = true;
        inner.dynamic_state_dirty = true;
        // Another pipeline may have been made with another layout: what was
        // pushed for the old one is pushed again on the next draw.
        inner.flushed[0].invalidate();
        inner.flushed[1].invalidate();
    }

    /// Sets the graphics root signature.
    pub fn SetGraphicsRootSignature<P0>(&self, prootsignature: P0)
    where
        P0: Param<ID3D12RootSignature>,
    {
        let Some(root) = prootsignature.param() else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        inner.graphics_root = Some(root.object_arc());
        inner.graphics_params.clear();
    }

    /// Sets the compute root signature.
    pub fn SetComputeRootSignature<P0>(&self, prootsignature: P0)
    where
        P0: Param<ID3D12RootSignature>,
    {
        let Some(root) = prootsignature.param() else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        inner.compute_root = Some(root.object_arc());
        inner.compute_params.clear();
    }

    /// Binds descriptor heaps.
    pub fn SetDescriptorHeaps(&self, ppdescriptorheaps: &[Option<super::ID3D12DescriptorHeap>]) {
        let state = list_state(self);
        let mut inner = state.inner();
        inner.heaps = ppdescriptorheaps
            .iter()
            .flatten()
            .map(|heap| heap.object_arc())
            .collect();
    }

    /// Records resource barriers.
    pub fn ResourceBarrier(&self, pbarriers: &[D3D12_RESOURCE_BARRIER]) {
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        for barrier in pbarriers {
            if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                // SAFETY: the union's active member is the transition.
                let transition = unsafe { &barrier.Anonymous.Transition };
                let Some(resource) = transition.pResource.as_ref() else {
                    continue;
                };
                let resource = resource_state(resource);
                let before = transition.StateBefore;
                let after = transition.StateAfter;
                // A `StateBefore` of COMMON is a promotion hint: the tracked
                // state is what the resource was last in.
                let from = if before.0 == 0 && resource.state().0 != 0 {
                    resource.state()
                } else {
                    before
                };
                let (_, src_stage, src_access) = state_use(from);
                let (dst_layout, dst_stage, dst_access) = state_use(after);
                if let Some(buffer) = resource.buffer() {
                    buffer_barrier(&mut inner.vk, buffer, from, after);
                } else if let Some(image) = resource.image() {
                    inner.vk.image_barrier_raw(
                        image,
                        resource::full_range(resource),
                        resource.layout(),
                        dst_layout,
                        src_stage,
                        src_access,
                        dst_stage,
                        dst_access,
                    );
                    resource.set_layout(dst_layout);
                }
                resource.set_state(after);
            } else if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                inner.vk.full_barrier(
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                );
            } else {
                // TODO(port): an aliasing barrier becomes a full barrier; the
                // aliased range itself is not tracked.
                inner.vk.full_barrier(
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                );
            }
        }
    }

    /// Copies bytes between buffers.
    pub fn CopyBufferRegion<P0, P2>(
        &self,
        pdstbuffer: P0,
        dstoffset: u64,
        psrcbuffer: P2,
        srcoffset: u64,
        numbytes: u64,
    ) where
        P0: Param<ID3D12Resource>,
        P2: Param<ID3D12Resource>,
    {
        let (Some(dst), Some(src)) = (pdstbuffer.param(), psrcbuffer.param()) else {
            return;
        };
        let dst = resource_state(&dst);
        let src = resource_state(&src);
        let (Some(dst_buffer), Some(src_buffer)) = (dst.buffer(), src.buffer()) else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        transition(src, &mut inner.vk, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(dst, &mut inner.vk, D3D12_RESOURCE_STATE_COPY_DEST);
        let region = vk::BufferCopy::default()
            .src_offset(srcoffset)
            .dst_offset(dstoffset)
            .size(numbytes);
        inner.vk.copy_buffer(src_buffer, dst_buffer, &[region]);
    }

    /// Copies a whole resource.
    pub fn CopyResource<P0, P1>(&self, pdstresource: P0, psrcresource: P1)
    where
        P0: Param<ID3D12Resource>,
        P1: Param<ID3D12Resource>,
    {
        let (Some(dst), Some(src)) = (pdstresource.param(), psrcresource.param()) else {
            return;
        };
        let dst = resource_state(&dst);
        let src = resource_state(&src);
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        transition(src, &mut inner.vk, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(dst, &mut inner.vk, D3D12_RESOURCE_STATE_COPY_DEST);
        match (&src.backing, &dst.backing) {
            (
                resource::Backing::Buffer(BufferBacking::Committed(source)),
                resource::Backing::Buffer(BufferBacking::Committed(dest)),
            ) => {
                let size = source.size().min(dest.size());
                let region = vk::BufferCopy::default().size(size);
                inner
                    .vk
                    .copy_buffer(source.handle(), dest.handle(), &[region]);
            }
            (
                resource::Backing::Image(ImageBacking::Committed(source)),
                resource::Backing::Image(ImageBacking::Committed(dest)),
            ) => {
                let extent = source.extent();
                let region = vk::ImageCopy::default()
                    .src_subresource(aspect_layers(source.format()))
                    .dst_subresource(aspect_layers(dest.format()))
                    .extent(extent);
                inner.vk.copy_image_raw(
                    source.handle(),
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dest.handle(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            _ => {
                // TODO(port): mixed buffer/image `CopyResource` needs a
                // footprint; use CopyTextureRegion.
                // TODO(port): mixed buffer/image `CopyResource`.
            }
        }
    }

    /// Copies a region of a texture or buffer into another.
    pub fn CopyTextureRegion(
        &self,
        pdst: *const D3D12_TEXTURE_COPY_LOCATION,
        dstx: u32,
        dsty: u32,
        dstz: u32,
        psrc: *const D3D12_TEXTURE_COPY_LOCATION,
        psrcbox: Option<*const D3D12_BOX>,
    ) {
        // SAFETY: the caller passes valid locations.
        let (Some(dst), Some(src)) = (unsafe { pdst.as_ref() }, unsafe { psrc.as_ref() }) else {
            return;
        };
        // SAFETY: a box, when given, is a plain struct.
        let source_box = unsafe { psrcbox.and_then(|b| b.as_ref().copied()) };
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        copy_texture_region(&mut inner.vk, dst, src, source_box, [dstx, dsty, dstz]);
    }

    /// Copies a subresource, resolving multisampling.
    pub fn ResolveSubresource<P0, P2>(
        &self,
        pdstresource: P0,
        dstsubresource: u32,
        psrcresource: P2,
        srcsubresource: u32,
        format: DXGI_FORMAT,
    ) where
        P0: Param<ID3D12Resource>,
        P2: Param<ID3D12Resource>,
    {
        let (Some(dst), Some(src)) = (pdstresource.param(), psrcresource.param()) else {
            return;
        };
        let dst = resource_state(&dst);
        let src = resource_state(&src);
        let (Some(dst_image), Some(src_image)) = (dst.image(), src.image()) else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        transition(src, &mut inner.vk, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        transition(dst, &mut inner.vk, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        let (src_mip, src_layer) = resource::subresource_levels(&src.desc, srcsubresource);
        let (dst_mip, dst_layer) = resource::subresource_levels(&dst.desc, dstsubresource);
        let (width, height, depth) = resource::subresource_extent(&dst.desc, dst_mip);
        let extent = vk::Extent3D { width, height, depth };
        let region = vk::ImageResolve::default()
            .src_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect(format))
                    .mip_level(src_mip)
                    .base_array_layer(src_layer)
                    .layer_count(1),
            )
            .dst_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect(format))
                    .mip_level(dst_mip)
                    .base_array_layer(dst_layer)
                    .layer_count(1),
            )
            .extent(extent);
        inner.vk.resolve_image_raw(
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    /// Clears a render target.
    pub fn ClearRenderTargetView(
        &self,
        rendertargetview: D3D12_CPU_DESCRIPTOR_HANDLE,
        colorrgba: &[f32; 4],
        prects: Option<&[RECT]>,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        let Some(resource) = resource_of_cpu_handle(&state.device_object, rendertargetview) else {
            return;
        };
        let Kind::Resource(resource) = &resource.kind else {
            return;
        };
        let Some(image) = resource.image() else {
            // TODO(port): buffer render targets.
            return;
        };
        let _ = prects;
        transition_layout(
            &resource,
            &mut inner.vk,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let clear = vk::ClearColorValue {
            float32: *colorrgba,
        };
        let range = resource::full_range(&resource);
        // SAFETY: the command buffer is recording and the image is in
        // TRANSFER_DST.
        unsafe {
            state.device.raw().cmd_clear_color_image(
                inner.vk.handle(),
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &[range],
            )
        };
        let layout = state_use(resource.state()).0;
        transition_layout(
            &resource,
            &mut inner.vk,
            layout,
            state_use(resource.state()).1,
            state_use(resource.state()).2,
        );
    }

    /// Clears a depth stencil target.
    pub fn ClearDepthStencilView(
        &self,
        depthstencilview: D3D12_CPU_DESCRIPTOR_HANDLE,
        clearflags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        prects: Option<&[RECT]>,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        let Some(resource) = resource_of_cpu_handle(&state.device_object, depthstencilview) else {
            return;
        };
        let Kind::Resource(resource) = &resource.kind else {
            return;
        };
        let Some(image) = resource.image() else {
            return;
        };
        let _ = (clearflags, prects);
        transition_layout(
            &resource,
            &mut inner.vk,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        inner.vk.clear_depth_stencil_image(
            image,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            depth,
            stencil as u32,
            resource::full_range(&resource),
        );
        let (layout, stage, access) = state_use(resource.state());
        transition_layout(&resource, &mut inner.vk, layout, stage, access);
    }

    /// Sets render targets.
    pub fn OMSetRenderTargets(
        &self,
        numrendertargetdescriptors: u32,
        prendertargetdescriptors: Option<*const D3D12_CPU_DESCRIPTOR_HANDLE>,
        rtssinglehandletodescriptorrange: bool,
        pdepthstencildescriptor: Option<*const D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        inner.rtvs.clear();
        if let Some(descriptors) = prendertargetdescriptors {
            for i in 0..numrendertargetdescriptors as usize {
                // SAFETY: the caller passes that many descriptors.
                let handle = unsafe {
                    if rtssinglehandletodescriptorrange {
                        let base = *descriptors;
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: base.ptr + i * super::d3d12_desc::increment_size(
                                crate::Win32::Graphics::Direct3D12::D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                            ) as usize,
                        }
                    } else {
                        *descriptors.add(i)
                    }
                };
                inner.rtvs.push(handle);
            }
        }
        inner.dsv = if let Some(depth) = pdepthstencildescriptor {
            // SAFETY: the caller passes one descriptor.
            Some(unsafe { *depth })
        } else {
            None
        };
    }

    /// Sets the viewports.
    pub fn RSSetViewports(&self, pviewports: &[D3D12_VIEWPORT]) {
        let state = list_state(self);
        let mut inner = state.inner();
        if let Some(viewport) = pviewports.first() {
            inner.dynamic_state_dirty = true;
            inner.viewport = Some(
                vk::Viewport::default()
                    .x(viewport.TopLeftX)
                    .y(viewport.TopLeftY)
                    .width(viewport.Width)
                    .height(viewport.Height)
                    .min_depth(viewport.MinDepth)
                    .max_depth(viewport.MaxDepth),
            );
        }
    }

    /// Sets the scissor rectangles.
    pub fn RSSetScissorRects(&self, prects: &[RECT]) {
        let state = list_state(self);
        let mut inner = state.inner();
        if let Some(rect) = prects.first() {
            inner.dynamic_state_dirty = true;
            inner.scissor = Some(vk::Rect2D {
                offset: vk::Offset2D {
                    x: rect.left,
                    y: rect.top,
                },
                extent: vk::Extent2D {
                    width: (rect.right - rect.left).max(0) as u32,
                    height: (rect.bottom - rect.top).max(0) as u32,
                },
            });
        }
    }

    /// Sets the primitive topology.
    pub fn IASetPrimitiveTopology(&self, primitivetopology: D3D_PRIMITIVE_TOPOLOGY) {
        let state = list_state(self);
        let mut inner = state.inner();
        inner.topology = topology(primitivetopology.0);
    }

    /// Sets vertex buffers.
    pub fn IASetVertexBuffers(&self, startslot: u32, pviews: Option<&[D3D12_VERTEX_BUFFER_VIEW]>) {
        let state = list_state(self);
        let mut inner = state.inner();
        let Some(views) = pviews else { return };
        for (i, view) in views.iter().enumerate() {
            let slot = startslot + i as u32;
            let at = inner
                .vertex_buffers
                .partition_point(|(existing, _)| *existing < slot);
            if inner
                .vertex_buffers
                .get(at)
                .is_some_and(|(existing, _)| *existing == slot)
            {
                if inner.vertex_buffers[at].1 != *view {
                    inner.vertex_buffers[at].1 = *view;
                    inner.vertex_input_dirty = true;
                }
            } else {
                inner.vertex_buffers.insert(at, (slot, *view));
                inner.vertex_input_dirty = true;
            }
        }
    }

    /// Sets the index buffer.
    pub fn IASetIndexBuffer(&self, pview: Option<*const D3D12_INDEX_BUFFER_VIEW>) {
        let state = list_state(self);
        let mut inner = state.inner();
        // SAFETY: the caller passes a valid view.
        let view = unsafe { pview.and_then(|view| view.as_ref().copied()) };
        if inner.index_buffer != view {
            inner.index_buffer = view;
            inner.vertex_input_dirty = true;
        }
    }

    /// Sets the blend factor.
    pub fn OMSetBlendFactor(&self, blendfactor: Option<&[f32; 4]>) {
        let state = list_state(self);
        let mut inner = state.inner();
        if let Some(factor) = blendfactor {
            inner.blend_factor = *factor;
            inner.dynamic_state_dirty = true;
        }
    }

    /// Sets the stencil reference.
    pub fn OMSetStencilRef(&self, stencilref: u32) {
        let state = list_state(self);
        let mut inner = state.inner();
        inner.stencil_ref = stencilref;
        inner.dynamic_state_dirty = true;
    }

    /// Records a draw.
    pub fn DrawInstanced(
        &self,
        vertexcountperinstance: u32,
        instancecount: u32,
        startvertexlocation: u32,
        startinstancelocation: u32,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        if !prepare_draw(&state.device_object, &mut inner) {
            return;
        }
        inner.vk.draw(
            vertexcountperinstance,
            instancecount,
            startvertexlocation,
            startinstancelocation,
        );
    }

    /// Records an indexed draw.
    pub fn DrawIndexedInstanced(
        &self,
        indexcountperinstance: u32,
        instancecount: u32,
        startindexlocation: u32,
        basevertexlocation: i32,
        startinstancelocation: u32,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        if !prepare_draw(&state.device_object, &mut inner) {
            return;
        }
        inner.vk.draw_indexed(
            indexcountperinstance,
            instancecount,
            startindexlocation,
            basevertexlocation,
            startinstancelocation,
        );
    }

    /// Records a compute dispatch.
    pub fn Dispatch(&self, threadgroupcountx: u32, threadgroupcounty: u32, threadgroupcountz: u32) {
        let state = list_state(self);
        let mut inner = state.inner();
        let pipeline = match inner.pso.as_ref().map(|pso| &pso.kind) {
            Some(Kind::PipelineState(pso)) if pso.is_compute() => pipeline_of(pso),
            _ => return,
        };
        if inner.pipeline_dirty && let Some(pipeline) = pipeline {
            inner.vk.bind_compute_pipeline(pipeline);
            inner.pipeline_dirty = false;
        }
        flush_roots(
            &mut inner,
            vk::PipelineBindPoint::COMPUTE,
            &state.device_object,
        );
        inner
            .vk
            .dispatch(threadgroupcountx, threadgroupcounty, threadgroupcountz);
    }

    /// Begins a query.
    pub fn BeginQuery<P0>(&self, pqueryheap: P0, r#type: D3D12_QUERY_TYPE, index: u32)
    where
        P0: Param<ID3D12QueryHeap>,
    {
        let Some(heap) = pqueryheap.param() else {
            return;
        };
        let Kind::QueryHeap(heap) = &heap.object.kind else {
            return;
        };
        if r#type != D3D12_QUERY_TYPE_TIMESTAMP && r#type != D3D12_QUERY_TYPE_OCCLUSION {
            return;
        }
        let state = list_state(self);
        let mut inner = state.inner();
        if r#type == D3D12_QUERY_TYPE_TIMESTAMP {
            inner.vk.write_timestamp(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                heap.pool.handle(),
                index,
            );
        } else {
            inner
                .vk
                .begin_query(heap.pool.handle(), index, vk::QueryControlFlags::empty());
        }
    }

    /// Ends a query.
    pub fn EndQuery<P0>(&self, pqueryheap: P0, r#type: D3D12_QUERY_TYPE, index: u32)
    where
        P0: Param<ID3D12QueryHeap>,
    {
        let Some(heap) = pqueryheap.param() else {
            return;
        };
        let Kind::QueryHeap(heap) = &heap.object.kind else {
            return;
        };
        if r#type != D3D12_QUERY_TYPE_TIMESTAMP && r#type != D3D12_QUERY_TYPE_OCCLUSION {
            return;
        }
        let state = list_state(self);
        let mut inner = state.inner();
        if r#type == D3D12_QUERY_TYPE_TIMESTAMP {
            inner.vk.write_timestamp(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                heap.pool.handle(),
                index,
            );
        } else {
            inner.vk.end_query(heap.pool.handle(), index);
        }
    }

    /// Reads query results into a buffer.
    pub fn ResolveQueryData<P0, P4>(
        &self,
        pqueryheap: P0,
        r#type: D3D12_QUERY_TYPE,
        startindex: u32,
        numqueries: u32,
        pdestinationbuffer: P4,
        aligneddestinationbufferoffset: u64,
    ) where
        P0: Param<ID3D12QueryHeap>,
        P4: Param<ID3D12Resource>,
    {
        let (Some(heap), Some(destination)) = (pqueryheap.param(), pdestinationbuffer.param())
        else {
            return;
        };
        let Kind::QueryHeap(heap) = &heap.object.kind else {
            return;
        };
        let destination = resource_state(&destination);
        let Some(buffer) = destination.buffer() else {
            return;
        };
        if r#type != D3D12_QUERY_TYPE_TIMESTAMP && r#type != D3D12_QUERY_TYPE_OCCLUSION {
            return;
        }
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
        transition(destination, &mut inner.vk, D3D12_RESOURCE_STATE_COPY_DEST);
        inner.vk.copy_query_results(
            heap.pool.handle(),
            startindex,
            numqueries,
            buffer,
            aligneddestinationbufferoffset,
            8,
            vk::QueryResultFlags::TYPE_64,
        );
    }

    /// Runs an indirect command.
    pub fn ExecuteIndirect<P0, P2, P4>(
        &self,
        pcommandsignature: P0,
        maxcommandcount: u32,
        pargumentbuffer: P2,
        argumentbufferoffset: u64,
        pcountbuffer: P4,
        countbufferoffset: u64,
    ) where
        P0: Param<ID3D12CommandSignature>,
        P2: Param<ID3D12Resource>,
        P4: Param<ID3D12Resource>,
    {
        let (Some(signature), Some(arguments)) =
            (pcommandsignature.param(), pargumentbuffer.param())
        else {
            return;
        };
        let Kind::CommandSignature(signature) = &signature.object.kind else {
            return;
        };
        // A signature with several arguments would need each one recorded in
        // turn; only the single-command signatures are translated.
        let argument = match signature.arguments.as_slice() {
            [argument] => *argument,
            arguments => {
                eprintln!(
                    "ExecuteIndirect: a {}-argument command signature is not supported; \
                     the call is ignored",
                    arguments.len()
                );
                return;
            }
        };
        let arguments = resource_state(&arguments);
        let Some(buffer) = arguments.buffer() else {
            return;
        };
        let state = list_state(self);
        let mut inner = state.inner();
        // An indirect draw is a draw: the render targets, pipeline, vertex
        // input and root parameters must be in place before it is recorded.
        // An indirect dispatch instead ends any open rendering.
        if matches!(argument, 0 | 1) {
            if !prepare_draw(&state.device_object, &mut inner) {
                return;
            }
        } else {
            end_rendering(&mut inner);
        }
        transition(
            arguments,
            &mut inner.vk,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );
        // The count buffer limits how many commands run; without one,
        // `maxcommandcount` commands are the limit.
        let count_resource = pcountbuffer.param();
        let count = count_resource
            .as_ref()
            .map(resource_state)
            .map(|state| (state, state.buffer()))
            .and_then(|(state, buffer)| buffer.map(|buffer| (state, buffer)));
        if let Some((count_state, count_buffer)) = count {
            transition(
                count_state,
                &mut inner.vk,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            );
            match argument {
                0 => {
                    // SAFETY: the count buffer and arguments are in the
                    // indirect-argument state, and the list is recording.
                    unsafe {
                        inner.vk.device().raw().cmd_draw_indirect_count(
                            inner.vk.handle(),
                            buffer,
                            argumentbufferoffset,
                            count_buffer,
                            countbufferoffset,
                            maxcommandcount,
                            signature.byte_stride,
                        )
                    };
                }
                1 => {
                    // SAFETY: as above.
                    unsafe {
                        inner
                            .vk
                            .device()
                            .raw()
                            .cmd_draw_indexed_indirect_count(
                                inner.vk.handle(),
                                buffer,
                                argumentbufferoffset,
                                count_buffer,
                                countbufferoffset,
                                maxcommandcount,
                                signature.byte_stride,
                            )
                    };
                }
                _ => {
                    // Vulkan's vkCmdDispatchIndirect has no count variant.
                    // Read the count on the CPU when the buffer is
                    // host-visible and issue that many dispatches; otherwise
                    // the maximum is used.
                    let limit = dispatch_count(count_state, countbufferoffset)
                        .unwrap_or(maxcommandcount)
                        .min(maxcommandcount);
                    for _ in 0..limit {
                        inner.vk.dispatch_indirect(buffer, argumentbufferoffset);
                    }
                }
            }
        } else {
            match argument {
                0 => inner.vk.draw_indirect(
                    buffer,
                    argumentbufferoffset,
                    maxcommandcount,
                    signature.byte_stride,
                ),
                1 => inner.vk.draw_indexed_indirect(
                    buffer,
                    argumentbufferoffset,
                    maxcommandcount,
                    signature.byte_stride,
                ),
                _ => inner.vk.dispatch_indirect(buffer, argumentbufferoffset),
            }
        }
    }

    /// Binds a vertex buffer directly (D3D12 has no such call; this is the
    /// Vulkan work behind `IASetVertexBuffers` + a draw, exposed for tests).
    pub fn bind_vertex_buffers_now(&self) {
        let state = list_state(self);
        let mut inner = state.inner();
        bind_vertex_input(&state.device_object, &mut inner);
    }

    /// Ends any open rendering and closes the list's Vulkan recording (the
    /// test helper behind `Close`).
    pub fn finish_rendering(&self) {
        let state = list_state(self);
        let mut inner = state.inner();
        end_rendering(&mut inner);
    }
}

/// The aspect and layer count of an image copy.
fn aspect_layers(format: vk::Format) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(larp_vk::memory::aspect(format))
        .layer_count(1)
}

/// Maps a D3D primitive topology to Vulkan's.
pub fn topology(topology: i32) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as T;
    match topology {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 => T::TRIANGLE_FAN,
        7 => T::LINE_LIST_WITH_ADJACENCY,
        8 => T::LINE_STRIP_WITH_ADJACENCY,
        9 => T::TRIANGLE_LIST_WITH_ADJACENCY,
        10 => T::TRIANGLE_STRIP_WITH_ADJACENCY,
        11 => T::PATCH_LIST,
        _ => T::TRIANGLE_LIST,
    }
}

/// The resource a CPU descriptor handle names.
fn resource_of_cpu_handle(
    device_object: &Arc<Object>,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Arc<Object>> {
    let (heap, index) = super::d3d12_desc::heap_of_cpu_object(device_object, handle).ok()?;
    let Kind::DescriptorHeap(state) = &heap.kind else {
        return None;
    };
    let view = state.view(index)?;
    view.resource().cloned()
}

/// The resource state behind an object.
fn as_resource(object: &Arc<Object>) -> Option<&ResourceState> {
    match &object.kind {
        Kind::Resource(state) => Some(state),
        _ => None,
    }
}

/// Copies a texture region between the two locations.
fn copy_texture_region(
    list: &mut CommandList,
    dst: &D3D12_TEXTURE_COPY_LOCATION,
    src: &D3D12_TEXTURE_COPY_LOCATION,
    source_box: Option<D3D12_BOX>,
    dst_at: [u32; 3],
) {
    // SAFETY: the union's active member is chosen by each location's type.
    let dst_resource = unsafe { dst.pResource.as_ref() };
    let src_resource = unsafe { src.pResource.as_ref() };
    let (Some(dst_resource), Some(src_resource)) = (dst_resource, src_resource) else {
        return;
    };
    let dst_state = resource_state(dst_resource);
    let src_state = resource_state(src_resource);
    let src_image = src.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    let dst_image = dst.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    match (src_image, dst_image) {
        (true, true) => {
            // SAFETY: subresource indices for these types.
            let (src_index, dst_index) = unsafe {
                (
                    src.Anonymous.SubresourceIndex,
                    dst.Anonymous.SubresourceIndex,
                )
            };
            let (Some(src_image), Some(dst_image)) = (src_state.image(), dst_state.image()) else {
                return;
            };
            // A subresource index names a mip and an array layer; the box
            // is in that subresource's texel coordinates.
            let (src_mip, src_layer) = resource::subresource_levels(&src_state.desc, src_index);
            let (dst_mip, dst_layer) = resource::subresource_levels(&dst_state.desc, dst_index);
            let (src_width, src_height, src_depth) =
                resource::subresource_extent(&src_state.desc, src_mip);
            let (dst_width, dst_height, dst_depth) =
                resource::subresource_extent(&dst_state.desc, dst_mip);
            let (src_offset, wanted) = match source_box {
                Some(region) => (
                    [region.left, region.top, region.front],
                    [
                        region.right.saturating_sub(region.left).max(1),
                        region.bottom.saturating_sub(region.top).max(1),
                        region.back.saturating_sub(region.front).max(1),
                    ],
                ),
                None => ([0, 0, 0], [src_width, src_height, src_depth]),
            };
            let extent = vk::Extent3D {
                width: wanted[0]
                    .min(src_width.saturating_sub(src_offset[0]).max(1))
                    .min(dst_width.saturating_sub(dst_at[0]).max(1)),
                height: wanted[1]
                    .min(src_height.saturating_sub(src_offset[1]).max(1))
                    .min(dst_height.saturating_sub(dst_at[1]).max(1)),
                depth: wanted[2]
                    .min(src_depth.saturating_sub(src_offset[2]).max(1))
                    .min(dst_depth.saturating_sub(dst_at[2]).max(1)),
            };
            let region = vk::ImageCopy::default()
                .src_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect(src_state.desc.Format))
                        .mip_level(src_mip)
                        .base_array_layer(src_layer)
                        .layer_count(1),
                )
                .dst_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect(dst_state.desc.Format))
                        .mip_level(dst_mip)
                        .base_array_layer(dst_layer)
                        .layer_count(1),
                )
                .src_offset(vk::Offset3D {
                    x: src_offset[0] as i32,
                    y: src_offset[1] as i32,
                    z: src_offset[2] as i32,
                })
                .dst_offset(vk::Offset3D {
                    x: dst_at[0] as i32,
                    y: dst_at[1] as i32,
                    z: dst_at[2] as i32,
                })
                .extent(extent);
            list.copy_image_raw(
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        (false, true) => {
            // SAFETY: a placed footprint for the source.
            let footprint = unsafe { src.Anonymous.PlacedFootprint };
            let Some(src_buffer) = src_state.buffer() else {
                return;
            };
            let Some(dst_image) = dst_state.image() else {
                return;
            };
            let region = footprint_region(
                footprint.Footprint,
                footprint.Offset,
                // SAFETY: a subresource index for the destination.
                unsafe { dst.Anonymous.SubresourceIndex },
                &dst_state.desc,
                dst_at,
                None,
            );
            list.copy_buffer_to_image_raw(
                src_buffer,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        (true, false) => {
            // SAFETY: a placed footprint for the destination.
            let footprint = unsafe { dst.Anonymous.PlacedFootprint };
            let Some(dst_buffer) = dst_state.buffer() else {
                return;
            };
            let Some(src_image) = src_state.image() else {
                return;
            };
            let region = footprint_region(
                footprint.Footprint,
                footprint.Offset,
                // SAFETY: a subresource index for the source.
                unsafe { src.Anonymous.SubresourceIndex },
                &src_state.desc,
                [0, 0, 0],
                source_box,
            );
            list.copy_image_to_buffer_raw(
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_buffer,
                &[region],
            );
        }
        (false, false) => {
            let (Some(src_buffer), Some(dst_buffer)) = (src_state.buffer(), dst_state.buffer())
            else {
                return;
            };
            // SAFETY: placed footprints for both.
            let (src_footprint, dst_footprint) =
                unsafe { (src.Anonymous.PlacedFootprint, dst.Anonymous.PlacedFootprint) };
            let size = src_footprint
                .Footprint
                .RowPitch
                .min(dst_footprint.Footprint.RowPitch) as u64
                * src_footprint
                    .Footprint
                    .Height
                    .min(dst_footprint.Footprint.Height) as u64;
            let region = vk::BufferCopy::default()
                .src_offset(src_footprint.Offset)
                .dst_offset(dst_footprint.Offset)
                .size(size);
            list.copy_buffer(src_buffer, dst_buffer, &[region]);
        }
    }
}

/// One buffer-to-image copy region from a D3D12 footprint.
///
/// `subresource` names the texture side; `box_` is the source box of an
/// image-to-buffer copy (the buffer side starts at the footprint).
fn footprint_region(
    footprint: crate::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT,
    offset: u64,
    subresource: u32,
    desc: &crate::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    at: [u32; 3],
    box_: Option<D3D12_BOX>,
) -> vk::BufferImageCopy {
    let (mip, layer) = resource::subresource_levels(desc, subresource);
    let (mip_width, mip_height, mip_depth) = resource::subresource_extent(desc, mip);
    let (start, extent) = match box_ {
        Some(region) => (
            [region.left, region.top, region.front],
            vk::Extent3D {
                width: region
                    .right
                    .saturating_sub(region.left)
                    .max(1)
                    .min(mip_width.saturating_sub(region.left).max(1)),
                height: region
                    .bottom
                    .saturating_sub(region.top)
                    .max(1)
                    .min(mip_height.saturating_sub(region.top).max(1)),
                depth: region
                    .back
                    .saturating_sub(region.front)
                    .max(1)
                    .min(mip_depth.saturating_sub(region.front).max(1)),
            },
        ),
        None => (
            at,
            vk::Extent3D {
                width: footprint.Width,
                height: footprint.Height,
                depth: footprint.Depth.max(1),
            },
        ),
    };
    let texel = footprint_texel(footprint.Format).max(1);
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length((footprint.RowPitch / texel).max(extent.width))
        .buffer_image_height(extent.height)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect(footprint.Format))
                .mip_level(mip)
                .base_array_layer(layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D {
            x: start[0] as i32,
            y: start[1] as i32,
            z: start[2] as i32,
        })
        .image_extent(extent)
}

fn footprint_texel(format: DXGI_FORMAT) -> u32 {
    super::d3d12_format::texel_size(format).unwrap_or(4) as u32
}

/// Begins dynamic rendering for the bound render targets.
///
/// Each attachment is transitioned to the layout dynamic rendering expects
/// and the rendering instance's area comes from the scissor (or viewport).
fn ensure_rendering(device_object: &Arc<Object>, inner: &mut ListInner) -> bool {
    if inner.rendering {
        return true;
    }
    if inner.rtvs.is_empty() && inner.dsv.is_none() {
        return false;
    }
    let area = inner
        .scissor
        .or_else(|| {
            inner.viewport.map(|viewport| vk::Rect2D {
                offset: vk::Offset2D {
                    x: viewport.x.max(0.0) as i32,
                    y: viewport.y.max(0.0) as i32,
                },
                extent: vk::Extent2D {
                    width: viewport.width.max(1.0) as u32,
                    height: viewport.height.max(1.0) as u32,
                },
            })
        })
        .unwrap_or(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
        });
    let mut colors = Vec::new();
    for handle in inner.rtvs.clone() {
        let Some(resource) = resource_of_cpu_handle(device_object, handle) else {
            continue;
        };
        let state = as_resource(&resource).expect("descriptor views name resources");
        transition(state, &mut inner.vk, D3D12_RESOURCE_STATE_RENDER_TARGET);
        let Some(view) = view_of_cpu_handle(device_object, handle) else {
            continue;
        };
        colors.push(RenderingAttachment::load(
            view,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        ));
    }
    let mut depth = None;
    if let Some(handle) = inner.dsv {
        if let Some(resource) = resource_of_cpu_handle(device_object, handle) {
            let state = as_resource(&resource).expect("descriptor views name resources");
            transition(state, &mut inner.vk, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            if let Some(view) = view_of_cpu_handle(device_object, handle) {
                depth = Some(RenderingAttachment::load(
                    view,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                ));
            }
        }
    }
    if colors.is_empty() && depth.is_none() {
        return false;
    }
    inner.vk.begin_rendering(area, &colors, depth);
    inner.rendering = true;
    true
}

/// The image view at a CPU descriptor handle.
fn view_of_cpu_handle(
    device_object: &Arc<Object>,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<vk::ImageView> {
    let (heap, index) = super::d3d12_desc::heap_of_cpu_object(device_object, handle).ok()?;
    let Kind::DescriptorHeap(state) = &heap.kind else {
        return None;
    };
    state.image_view(index)
}

fn prepare_draw(device_object: &Arc<Object>, inner: &mut ListInner) -> bool {
    let pipeline = match inner.pso.as_ref().map(|pso| &pso.kind) {
        Some(Kind::PipelineState(pso)) if pso.is_graphics() => pipeline_of(pso),
        _ => return false,
    };
    if !ensure_rendering(device_object, inner) {
        return false;
    }
    if inner.pipeline_dirty && let Some(pipeline) = pipeline {
        inner.vk.bind_graphics_pipeline(pipeline);
        inner.pipeline_dirty = false;
    }
    flush_roots(inner, vk::PipelineBindPoint::GRAPHICS, device_object);
    if inner.vertex_input_dirty {
        bind_vertex_input(device_object, inner);
    }
    if inner.dynamic_state_dirty {
        set_dynamic_state(inner);
        inner.dynamic_state_dirty = false;
    }
    true
}

/// Records the viewport and scissor the pipeline expects to be dynamic.
fn set_dynamic_state(inner: &mut ListInner) {
    if let Some(viewport) = inner.viewport {
        inner.vk.set_viewport(viewport);
    }
    if let Some(scissor) = inner.scissor {
        inner.vk.set_scissor(scissor);
    }
    inner.vk.set_blend_constants(inner.blend_factor);
    inner.vk.set_stencil_reference(inner.stencil_ref);
}

/// The Vulkan pipeline of a pipeline state, if it has one.
fn pipeline_of(pso: &super::d3d12_pso::PipelineStateState) -> Option<vk::Pipeline> {
    match &pso.pipeline {
        Some(super::d3d12_pso::Pipeline::Compute(pipeline)) => Some(pipeline.handle()),
        Some(super::d3d12_pso::Pipeline::Graphics(pipeline)) => Some(pipeline.handle()),
        None => None,
    }
}

/// Binds the recorded vertex and index buffers.
fn bind_vertex_input(device_object: &Arc<Object>, inner: &mut ListInner) {
    let ListInner {
        vk,
        vertex_buffers,
        index_buffer,
        vb_buffers,
        vb_offsets,
        ..
    } = inner;
    vb_buffers.clear();
    vb_offsets.clear();
    for (_, view) in vertex_buffers.iter() {
        match address_buffer(device_object, view.BufferLocation) {
            Some((buffer, offset)) => {
                vb_buffers.push(buffer);
                vb_offsets.push(offset);
            }
            None => return,
        }
    }
    let mut start = 0;
    for run in vertex_buffers.chunk_by(|a, b| a.0.checked_add(1) == Some(b.0)) {
        let end = start + run.len();
        vk.bind_vertex_buffers(run[0].0, &vb_buffers[start..end], &vb_offsets[start..end]);
        start = end;
    }
    if let Some(index) = *index_buffer {
        let ty = if index.Format == crate::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT {
            vk::IndexType::UINT32
        } else {
            vk::IndexType::UINT16
        };
        let Some((buffer, offset)) = address_buffer(device_object, index.BufferLocation) else {
            return;
        };
        vk.bind_index_buffer(buffer, offset, ty);
    }
    inner.vertex_input_dirty = false;
}

/// The buffer and offset of a GPU address.
fn address_buffer(device_object: &Arc<Object>, address: u64) -> Option<(vk::Buffer, u64)> {
    buffer_at(device_object, address).map(|(buffer, offset, _)| (buffer, offset))
}

/// The Vulkan descriptor type a table entry becomes.
///
/// The root range's type decides the class (SRV, UAV, CBV, sampler) and the
/// view decides whether it is a buffer or an image, which Vulkan spells as
/// different descriptor types: a buffer SRV/UAV is a storage buffer (the
/// shader reads it as a `readonly`/`writeable` block), a texture SRV is a
/// sampled image, a texture UAV a storage image.
fn table_descriptor_type(
    range_type: i32,
    view: &super::d3d12_desc::View,
) -> Option<vk::DescriptorType> {
    descriptor_type_for_class(range_type, view.kind(), view.buffer_range().is_some())
}

/// [`table_descriptor_type`] on the view's class alone (so it is testable
/// without live resources).
fn descriptor_type_for_class(
    range_type: i32,
    kind: super::d3d12_desc::ViewKind,
    is_buffer: bool,
) -> Option<vk::DescriptorType> {
    use super::d3d12_desc::ViewKind;
    use vk::DescriptorType as T;
    match (range_type, kind) {
        (2, ViewKind::Cbv) => Some(T::UNIFORM_BUFFER),
        (3, ViewKind::Sampler) => Some(T::SAMPLER),
        // 0 is SRV, 1 is UAV: both spell a buffer as a storage buffer.
        (0 | 1, ViewKind::Srv | ViewKind::Uav) if is_buffer => Some(T::STORAGE_BUFFER),
        (0, ViewKind::Srv) => Some(T::SAMPLED_IMAGE),
        (1, ViewKind::Uav) => Some(T::STORAGE_IMAGE),
        _ => None,
    }
}

/// Pushes the bound root parameters into the list, only what changed since
/// the last flush at this bind point.
fn flush_roots(
    inner: &mut ListInner,
    bind_point: vk::PipelineBindPoint,
    device_object: &Arc<Object>,
) {
    let compute = bind_point == vk::PipelineBindPoint::COMPUTE;
    let slot = usize::from(compute);
    let root_object = if compute {
        inner.compute_root.clone()
    } else {
        inner.graphics_root.clone()
    };
    let Some(root_object) = root_object else {
        return;
    };
    let Kind::RootSignature(root) = &root_object.kind else {
        return;
    };
    let Ok(layout) = root.pipeline_layout() else {
        return;
    };
    // The parameters leave the list while the flush runs: pushing through the
    // list's Vulkan handle needs it mutably, and the parameters would
    // otherwise be borrowed from it.
    let params = if compute {
        std::mem::take(&mut inner.compute_params)
    } else {
        std::mem::take(&mut inner.graphics_params)
    };
    let vk = &mut inner.vk;
    let heaps = &inner.heaps;
    let flushed = &mut inner.flushed[slot];
    let root_key = Arc::as_ptr(&root_object) as usize;
    if flushed.root != Some(root_key) {
        flushed.root = Some(root_key);
        flushed.params.clear();
    }
    if flushed.params.len() < root.params.len() {
        flushed.params.resize_with(root.params.len(), || None);
    }

    let mut writes = PushWrites::new();
    for (param_index, param) in root.params.iter().enumerate() {
        match &param.kind {
            super::d3d12_root::RootParam::Constants { .. } => {
                let Some(Bound::Constants(words)) =
                    params.get(param_index).and_then(|bound| bound.as_ref())
                else {
                    continue;
                };
                let Some((offset, size)) = root.constants_range(param_index as u32) else {
                    continue;
                };
                let len = (size as usize / 4).min(words.len());
                if len == 0 {
                    continue;
                }
                let cache = &mut flushed.params[param_index];
                let previous = match cache {
                    Some(FlushedParam::Constants(previous)) => Some(previous.as_slice()),
                    _ => None,
                };
                // Push only the words that differ from what the shader has.
                let (from, to) = match previous {
                    Some(previous) if previous.len() == len => {
                        let from = previous
                            .iter()
                            .zip(&words[..len])
                            .position(|(pushed, now)| pushed != now)
                            .unwrap_or(len);
                        let to = previous
                            .iter()
                            .zip(&words[..len])
                            .rposition(|(pushed, now)| pushed != now)
                            .map_or(from, |at| at + 1);
                        (from, to)
                    }
                    _ => (0, len),
                };
                if from < to {
                    let bytes: Vec<u8> = words[from..to]
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    vk.push_constants(layout.handle(), offset + from as u32 * 4, &bytes);
                }
                match cache {
                    Some(FlushedParam::Constants(previous)) => {
                        previous.clear();
                        previous.extend_from_slice(&words[..len]);
                    }
                    _ => *cache = Some(FlushedParam::Constants(words[..len].to_vec())),
                }
            }
            super::d3d12_root::RootParam::Cbv
            | super::d3d12_root::RootParam::Srv
            | super::d3d12_root::RootParam::Uav => {
                let Some(Some(Bound::Address { address, kind })) = params.get(param_index) else {
                    continue;
                };
                let Some(binding) = root.binding(param_index as u32, 0) else {
                    continue;
                };
                let cache = &mut flushed.params[param_index];
                if let Some(FlushedParam::Address {
                    address: pushed,
                    kind: pushed_kind,
                }) = cache
                    && pushed == address
                    && pushed_kind == kind
                {
                    continue;
                }
                let Some((buffer, offset, range)) = buffer_at(device_object, *address) else {
                    continue;
                };
                let ty = match kind {
                    RootKind::Cbv => vk::DescriptorType::UNIFORM_BUFFER,
                    RootKind::Srv | RootKind::Uav => vk::DescriptorType::STORAGE_BUFFER,
                };
                writes.buffer(binding, ty, buffer, offset, range);
                *cache = Some(FlushedParam::Address {
                    address: *address,
                    kind: *kind,
                });
            }
            super::d3d12_root::RootParam::Table(ranges) => {
                let Some(Some(Bound::Table { gpu })) = params.get(param_index) else {
                    continue;
                };
                let cache = &mut flushed.params[param_index];
                let Some((heap, base)) = super::d3d12_desc::heap_of_gpu(heaps, *gpu) else {
                    continue;
                };
                let since = match cache {
                    Some(FlushedParam::Table { gpu: pushed, heap_base, generation })
                        if *pushed == gpu.ptr && *heap_base == heap.gpu_base => Some(*generation),
                    _ => None,
                };
                if since == Some(heap.generation()) {
                    continue;
                }
                let mut slots = heap.lock_slots();
                let generation = heap.generation();
                let mut next_offset = 0u32;
                for (range_index, range) in ranges.iter().enumerate() {
                    let offset = if range.offset == u32::MAX { next_offset } else { range.offset };
                    next_offset = offset.saturating_add(range.count);
                    let base = base.saturating_add(offset);
                    let Some(binding) = root.binding(param_index as u32, range_index as u32) else {
                        continue;
                    };
                    // The module may declare the range's image and its
                    // sampler as one combined binding (the native HLSL
                    // path's `[[vk::combinedImageSampler]]`); the layout
                    // then names the sampler, and the write is combined.
                    let combined_image = root
                        .descriptor_layout()
                        .ok()
                        .and_then(|layout| layout.binding(binding).map(|spec| spec.ty))
                        == Some(vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
                    slots.visit_table_range(base, range.count, since, generation, |i, view| {
                        let ty = if combined_image && view.image_view().is_some() {
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        } else {
                            let Some(ty) = table_descriptor_type(range.range_type, view) else {
                                return;
                            };
                            ty
                        };
                        match view {
                            super::d3d12_desc::View::Cbv { location, size } => {
                                if let Some((buffer, offset, _)) =
                                    buffer_at(device_object, *location)
                                {
                                    writes.buffer(
                                        binding,
                                        vk::DescriptorType::UNIFORM_BUFFER,
                                        buffer,
                                        offset,
                                        *size as u64,
                                    ).element(i);
                                }
                            }
                            super::d3d12_desc::View::Sampler { sampler } => {
                                writes.image(
                                    binding,
                                    vk::DescriptorType::SAMPLER,
                                    vk::ImageView::null(),
                                    *sampler,
                                    vk::ImageLayout::UNDEFINED,
                                ).element(i);
                            }
                            _ => {
                                if let Some((buffer, offset, range)) = view.buffer_range() {
                                    writes.buffer(binding, ty, buffer, offset, range)
                                        .element(i);
                                } else if let Some(image) = view.image_view() {
                                    let image_layout =
                                        if ty == vk::DescriptorType::STORAGE_IMAGE {
                                            vk::ImageLayout::GENERAL
                                        } else {
                                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                        };
                                    writes.image(
                                        binding,
                                        ty,
                                        image,
                                        vk::Sampler::null(),
                                        image_layout,
                                    ).element(i);
                                }
                            }
                        }
                    });
                }
                *cache = Some(FlushedParam::Table {
                    gpu: gpu.ptr,
                    heap_base: heap.gpu_base,
                    generation,
                });
            }
        }
    }
    if writes.has_writes() {
        vk.push_descriptors(bind_point, layout.handle(), &writes);
    }
    if compute {
        inner.compute_params = params;
    } else {
        inner.graphics_params = params;
    }
}

/// The count an indirect-call buffer holds, when its memory is host-visible.
///
/// `vkCmdDispatchIndirect` has no counted variant, so a compute signature
/// with a count buffer is dispatched by reading the count on the CPU (the
/// buffer is normally in an upload heap for that).
fn dispatch_count(state: &ResourceState, offset: u64) -> Option<u32> {
    let pointer = state.host_ptr()?;
    if offset.checked_add(4)? > state.size() {
        return None;
    }
    // SAFETY: the host mapping covers the whole resource, and the read is
    // unaligned because `offset` is the caller's.
    Some(unsafe {
        std::ptr::read_unaligned(pointer.as_ptr().add(offset as usize).cast::<u32>())
    })
}

/// The buffer, offset and remaining range of a GPU address, found through
/// the device's resource registry.
fn buffer_at(device_object: &Arc<Object>, address: u64) -> Option<(vk::Buffer, u64, u64)> {
    if address == 0 {
        return None;
    }
    let resource = super::d3d12_desc::resource_at(device_object, address)?;
    let state = as_resource(&resource)?;
    let buffer = state.buffer()?;
    let offset = address.saturating_sub(state.gpu_address());
    let range = state.size().saturating_sub(offset);
    Some((buffer, offset, range))
}

impl super::ID3D12Device {
    /// Creates a command allocator.
    pub fn CreateCommandAllocator<T>(&self, r#type: D3D12_COMMAND_LIST_TYPE) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let allocator = ID3D12CommandAllocator {
            object: Arc::new(Object {
                kind: Kind::CommandAllocator(AllocatorState {
                    device,
                    kind: r#type,
                }),
            }),
        };
        T::try_from_object(allocator.object_ptr().cast())
    }

    /// Creates a command list, open for recording, on `pcommandallocator`.
    pub fn CreateCommandList<P2, P3, T>(
        &self,
        nodemask: u32,
        r#type: D3D12_COMMAND_LIST_TYPE,
        pcommandallocator: P2,
        pinitialstate: P3,
    ) -> Result<T>
    where
        P2: Param<ID3D12CommandAllocator>,
        P3: Param<ID3D12PipelineState>,
        T: crate::core::FromObject,
    {
        let _ = nodemask;
        let allocator = pcommandallocator.param();
        let pso = pinitialstate.param();
        let list = self.make_list(r#type, allocator.as_ref(), pso.as_ref(), true)?;
        T::try_from_object(list.object_ptr().cast())
    }

    /// Creates a command list, closed until `Reset`.
    pub fn CreateCommandList1<T>(
        &self,
        nodemask: u32,
        r#type: D3D12_COMMAND_LIST_TYPE,
        flags: D3D12_COMMAND_LIST_FLAGS,
    ) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let _ = (nodemask, flags);
        let list = self.make_list(r#type, None, None, false)?;
        T::try_from_object(list.object_ptr().cast())
    }

    /// Creates a query heap.
    pub fn CreateQueryHeap<T>(
        &self,
        pdesc: *const D3D12_QUERY_HEAP_DESC,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let query_type = if desc.Type == D3D12_QUERY_HEAP_TYPE_OCCLUSION {
            vk::QueryType::OCCLUSION
        } else {
            vk::QueryType::TIMESTAMP
        };
        let pool = QueryPool::new(&device, query_type, desc.Count.max(1))
            .map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
        let heap = ID3D12QueryHeap {
            object: Arc::new(Object {
                kind: Kind::QueryHeap(QueryHeapState {
                    device,
                    kind: desc.Type,
                    pool,
                }),
            }),
        };
        let made = T::try_from_object(heap.object_ptr().cast())?;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = Some(made) };
        Ok(())
    }

    /// Creates a command signature for indirect commands.
    pub fn CreateCommandSignature<P1, T>(
        &self,
        pdesc: *const D3D12_COMMAND_SIGNATURE_DESC,
        prootsignature: P1,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        P1: Param<ID3D12RootSignature>,
        T: crate::core::FromObject,
    {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let _root = prootsignature.param();
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let arguments: Vec<i32> = if desc.pArgumentDescs.is_null() || desc.NumArgumentDescs == 0 {
            Vec::new()
        } else {
            // SAFETY: the caller passes that many argument descriptions.
            unsafe {
                std::slice::from_raw_parts(desc.pArgumentDescs, desc.NumArgumentDescs as usize)
                    .iter()
                    .map(|argument| argument.Type.0)
                    .collect()
            }
        };
        let signature = ID3D12CommandSignature {
            object: Arc::new(Object {
                kind: Kind::CommandSignature(CommandSignatureState {
                    device,
                    byte_stride: desc.ByteStride,
                    arguments,
                }),
            }),
        };
        let made = T::try_from_object(signature.object_ptr().cast())?;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = Some(made) };
        Ok(())
    }

    fn make_list(
        &self,
        r#type: D3D12_COMMAND_LIST_TYPE,
        allocator: Option<&ID3D12CommandAllocator>,
        pso: Option<&ID3D12PipelineState>,
        open: bool,
    ) -> Result<ID3D12GraphicsCommandList> {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let queue = if r#type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
            device.compute_queue()
        } else if r#type == D3D12_COMMAND_LIST_TYPE_COPY {
            device.transfer_queue()
        } else {
            device.graphics_queue()
        };
        let pool =
            CommandPool::new(&device, queue).map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
        let mut vk = pool.one().map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
        if open {
            vk.begin(false).map_err(|_| Error::from_hresult(E_FAIL))?;
        }
        let inner = ListInner {
            recording_pool: Arc::new(pool),
            vk,
            allocator: allocator.map(|allocator| allocator.object_arc()),
            pso: pso.map(|pso| pso.object_arc()),
            graphics_root: None,
            compute_root: None,
            graphics_params: Vec::new(),
            compute_params: Vec::new(),
            heaps: Vec::new(),
            rtvs: Vec::new(),
            dsv: None,
            viewport: None,
            scissor: None,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            vertex_buffers: Vec::new(),
            index_buffer: None,
            blend_factor: [0.0; 4],
            stencil_ref: 0,
            pipeline_dirty: true,
            dynamic_state_dirty: true,
            vertex_input_dirty: true,
            rendering: false,
            flushed: [FlushedRoot::default(), FlushedRoot::default()],
            vb_buffers: Vec::new(),
            vb_offsets: Vec::new(),
        };
        Ok(ID3D12GraphicsCommandList {
            object: Arc::new(Object {
                kind: Kind::GraphicsCommandList(ListState {
                    device,
                    device_object: self.object_arc(),
                    kind: r#type,
                    open: AtomicBool::new(open),
                    inner: Mutex::new(inner),
                }),
            }),
        })
    }
}

impl ID3D12CommandAllocator {
    /// Returns the allocator's memory for reuse.
    ///
    /// Each facade command list owns its Vulkan command pool and resets its
    /// own buffer, so the allocator is a D3D12 token: `TODO(port):
    /// allocator-owned command memory`.
    pub fn Reset(&self) -> Result<()> {
        Ok(())
    }
}

/// Sets a root constant range on a list.
fn set_constants(
    list: &ID3D12GraphicsCommandList,
    compute: bool,
    index: u32,
    count: u32,
    data: *const core::ffi::c_void,
    offset: u32,
) {
    if data.is_null() || count == 0 {
        return;
    }
    let state = list_state(list);
    let mut inner = state.inner();
    let params = if compute {
        &mut inner.compute_params
    } else {
        &mut inner.graphics_params
    };
    if params.len() <= index as usize {
        params.resize(index as usize + 1, None);
    }
    // SAFETY: the caller passes `count` 32-bit values.
    let words = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), count as usize) };
    let end = offset as usize + words.len();
    let slot = &mut params[index as usize];
    match slot {
        Some(Bound::Constants(existing)) => {
            if existing.len() < end {
                existing.resize(end, 0);
            }
            existing[offset as usize..end].copy_from_slice(words);
        }
        _ => {
            let mut values = vec![0u32; end];
            values[offset as usize..end].copy_from_slice(words);
            *slot = Some(Bound::Constants(values));
        }
    }
}

/// Sets a root descriptor address on a list.
fn set_address(
    list: &ID3D12GraphicsCommandList,
    compute: bool,
    index: u32,
    address: u64,
    kind: RootKind,
) {
    let state = list_state(list);
    let mut inner = state.inner();
    let params = if compute {
        &mut inner.compute_params
    } else {
        &mut inner.graphics_params
    };
    if params.len() <= index as usize {
        params.resize(index as usize + 1, None);
    }
    params[index as usize] = Some(Bound::Address { address, kind });
}

impl ID3D12GraphicsCommandList {
    pub fn SetGraphicsRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        set_constants(
            self,
            false,
            rootparameterindex,
            1,
            &srcdata as *const u32 as *const core::ffi::c_void,
            destoffsetin32bitvalues,
        );
    }

    pub fn SetComputeRoot32BitConstant(
        &self,
        rootparameterindex: u32,
        srcdata: u32,
        destoffsetin32bitvalues: u32,
    ) {
        set_constants(
            self,
            true,
            rootparameterindex,
            1,
            &srcdata as *const u32 as *const core::ffi::c_void,
            destoffsetin32bitvalues,
        );
    }

    pub fn SetGraphicsRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        set_constants(
            self,
            false,
            rootparameterindex,
            num32bitvaluestoset,
            psrcdata,
            destoffsetin32bitvalues,
        );
    }

    pub fn SetComputeRoot32BitConstants(
        &self,
        rootparameterindex: u32,
        num32bitvaluestoset: u32,
        psrcdata: *const core::ffi::c_void,
        destoffsetin32bitvalues: u32,
    ) {
        set_constants(
            self,
            true,
            rootparameterindex,
            num32bitvaluestoset,
            psrcdata,
            destoffsetin32bitvalues,
        );
    }

    pub fn SetGraphicsRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            false,
            rootparameterindex,
            bufferlocation,
            RootKind::Cbv,
        );
    }

    pub fn SetComputeRootConstantBufferView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            true,
            rootparameterindex,
            bufferlocation,
            RootKind::Cbv,
        );
    }

    pub fn SetGraphicsRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            false,
            rootparameterindex,
            bufferlocation,
            RootKind::Srv,
        );
    }

    pub fn SetComputeRootShaderResourceView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            true,
            rootparameterindex,
            bufferlocation,
            RootKind::Srv,
        );
    }

    pub fn SetGraphicsRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            false,
            rootparameterindex,
            bufferlocation,
            RootKind::Uav,
        );
    }

    pub fn SetComputeRootUnorderedAccessView(&self, rootparameterindex: u32, bufferlocation: u64) {
        set_address(
            self,
            true,
            rootparameterindex,
            bufferlocation,
            RootKind::Uav,
        );
    }

    pub fn SetGraphicsRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        if inner.graphics_params.len() <= rootparameterindex as usize {
            inner
                .graphics_params
                .resize(rootparameterindex as usize + 1, None);
        }
        inner.graphics_params[rootparameterindex as usize] = Some(Bound::Table {
            gpu: basedescriptor,
        });
    }

    pub fn SetComputeRootDescriptorTable(
        &self,
        rootparameterindex: u32,
        basedescriptor: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        let state = list_state(self);
        let mut inner = state.inner();
        if inner.compute_params.len() <= rootparameterindex as usize {
            inner
                .compute_params
                .resize(rootparameterindex as usize + 1, None);
        }
        inner.compute_params[rootparameterindex as usize] = Some(Bound::Table {
            gpu: basedescriptor,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::d3d12_desc::ViewKind;
    use super::*;

    /// The range's type picks the descriptor class and the view picks the
    /// buffer/image spelling: a buffer SRV must not be written into a
    /// sampled-image binding (the old flush wrote every buffer as a storage
    /// buffer, whatever the range said).
    #[test]
    fn a_table_range_picks_the_descriptor_type_from_its_range_and_view() {
        use vk::DescriptorType as T;
        // SRV (0): a texture is sampled, a buffer is a storage buffer.
        assert_eq!(
            descriptor_type_for_class(0, ViewKind::Srv, false),
            Some(T::SAMPLED_IMAGE)
        );
        assert_eq!(
            descriptor_type_for_class(0, ViewKind::Srv, true),
            Some(T::STORAGE_BUFFER)
        );
        // UAV (1): a texture is a storage image, a buffer a storage buffer.
        assert_eq!(
            descriptor_type_for_class(1, ViewKind::Uav, false),
            Some(T::STORAGE_IMAGE)
        );
        assert_eq!(
            descriptor_type_for_class(1, ViewKind::Uav, true),
            Some(T::STORAGE_BUFFER)
        );
        // CBV (2) and sampler (3).
        assert_eq!(
            descriptor_type_for_class(2, ViewKind::Cbv, true),
            Some(T::UNIFORM_BUFFER)
        );
        assert_eq!(
            descriptor_type_for_class(3, ViewKind::Sampler, false),
            Some(T::SAMPLER)
        );
        // A view whose class the range does not describe is not written.
        assert_eq!(descriptor_type_for_class(3, ViewKind::Srv, false), None);
        assert_eq!(descriptor_type_for_class(0, ViewKind::Sampler, false), None);
    }

    /// The subresource index of a 2-mip, 2-layer texture names mip-major
    /// layers: 0/1 are layer 0's mips, 2/3 are layer 1's.
    #[test]
    fn a_subresource_names_a_mip_and_a_layer() {
        let desc = crate::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
            Dimension: crate::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 32,
            DepthOrArraySize: 2,
            MipLevels: 2,
            ..Default::default()
        };
        assert_eq!(resource::subresource_levels(&desc, 0), (0, 0));
        assert_eq!(resource::subresource_levels(&desc, 1), (1, 0));
        assert_eq!(resource::subresource_levels(&desc, 2), (0, 1));
        assert_eq!(resource::subresource_levels(&desc, 3), (1, 1));
        assert_eq!(resource::subresource_extent(&desc, 0), (64, 32, 1));
        assert_eq!(resource::subresource_extent(&desc, 1), (32, 16, 1));
    }
}
