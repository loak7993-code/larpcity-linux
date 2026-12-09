//! `ID3D12CommandQueue` over a Vulkan queue and timeline semaphores.
//!
//! D3D12 queues are ordered: lists run in submission order, and `Signal` /
//! `Wait` are ordered against them through fences. Here each queue keeps a
//! timeline semaphore of its own; every submission signals it, so the
//! command buffers of a submission stay alive until the GPU is done with
//! them. `Signal` submits an empty batch that signals the fence's timeline;
//! `Wait` records a wait that the next submission carries (D3D12 waits are
//! GPU-side, so the CPU is never blocked).

use std::sync::{Arc, Mutex};

use ash::vk;

use larp_vk::device::Device;
use larp_vk::sync::TimelineSemaphore;

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandList, ID3D12Fence,
};
use crate::core::{Error, Result};

use super::{HasObject, ID3D12CommandQueue, Kind, Object};

/// A wait for a fence value, kept while the fence lives.
pub struct PendingWait {
    pub fence: Arc<Object>,
    pub value: u64,
}

/// What is waiting to ride the next submission.
#[derive(Default)]
pub struct Pending {
    pub waits: Vec<PendingWait>,
}

/// A D3D12 command queue.
pub struct QueueState {
    pub device: Device,
    pub kind: D3D12_COMMAND_LIST_TYPE,
    /// The queue's own timeline, signalled by every submission: a value means
    /// everything submitted before it completed.
    timeline: TimelineSemaphore,
    /// The value of the last submission.
    submitted: Mutex<u64>,
    pending: Mutex<Pending>,
    /// Command list objects whose GPU work may still be running, with the
    /// timeline value that ends them.
    inflight: Mutex<Vec<(u64, Vec<Arc<Object>>)>>,
}

impl QueueState {
    pub fn new(device: Device, kind: D3D12_COMMAND_LIST_TYPE) -> Result<Self> {
        let timeline = TimelineSemaphore::new(&device, 0)
            .map_err(|_| Error::from_hresult(HRESULT(ERROR_NOT_ENOUGH_MEMORY as i32)))?;
        Ok(Self {
            device,
            kind,
            timeline,
            submitted: Mutex::new(0),
            pending: Mutex::new(Pending::default()),
            inflight: Mutex::new(Vec::new()),
        })
    }

    pub fn kind(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.kind
    }

    /// The Vulkan queue this D3D12 queue maps to.
    pub fn queue(&self) -> &larp_vk::device::Queue {
        if self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
            self.device.compute_queue()
        } else if self.kind == D3D12_COMMAND_LIST_TYPE_COPY {
            self.device.transfer_queue()
        } else {
            self.device.graphics_queue()
        }
    }

    /// Drops the kept command lists whose submission completed.
    fn reap(&self) {
        let Ok(completed) = self.timeline.completed() else { return };
        let mut inflight = self.inflight.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        inflight.retain(|(value, _)| *value > completed);
    }

    /// Whether nothing is queued or running on the queue.
    pub fn is_idle(&self) -> bool {
        self.reap();
        if !self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
        {
            return false;
        }
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .waits
            .is_empty()
    }

    /// Submits the given command buffers, carrying pending waits and
    /// signalling `signals` after them.
    fn submit(
        &self,
        commands: &[vk::CommandBuffer],
        signals: &[(vk::Semaphore, u64)],
        keep: Vec<Arc<Object>>,
    ) -> Result<()> {
        self.submit_with(commands, &[], signals, &[], &[], keep)
            .map(|_| ())
    }

    /// Submits `commands` with timeline waits/signals and binary semaphores
    /// (the swapchain's acquire and present), returning the queue timeline
    /// value that ends the submission.
    #[allow(clippy::too_many_arguments)]
    fn submit_with(
        &self,
        commands: &[vk::CommandBuffer],
        waits: &[larp_vk::device::SemaphoreWait],
        signals: &[(vk::Semaphore, u64)],
        binary_waits: &[vk::Semaphore],
        binary_signals: &[vk::Semaphore],
        keep: Vec<Arc<Object>>,
    ) -> Result<u64> {
        self.reap();
        let pending_waits: Vec<PendingWait> = {
            let mut pending = self.pending.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut pending.waits)
        };
        let mut timeline_waits: Vec<larp_vk::device::SemaphoreWait> = waits.to_vec();
        for wait in &pending_waits {
            if let Kind::Fence(state) = &wait.fence.kind {
                timeline_waits.push(larp_vk::device::SemaphoreWait {
                    semaphore: state.timeline.handle(),
                    value: wait.value,
                    stage: vk::PipelineStageFlags::ALL_COMMANDS,
                });
            }
        }
        let value = {
            let mut submitted = self.submitted.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *submitted += 1;
            *submitted
        };
        let mut timeline_signals = vec![larp_vk::device::SemaphoreSignal {
            semaphore: self.timeline.handle(),
            value,
        }];
        for (semaphore, signal) in signals {
            timeline_signals.push(larp_vk::device::SemaphoreSignal {
                semaphore: *semaphore,
                value: *signal,
            });
        }
        self.device
            .submit(
                self.queue(),
                &timeline_waits,
                &timeline_signals,
                binary_waits,
                binary_signals,
                commands,
            )
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        // Every submission is kept until its timeline value completes: that
        // is what "in flight" means for the idle test.
        self.inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((value, keep));
        Ok(value)
    }
}

impl Drop for QueueState {
    fn drop(&mut self) {
        // The command buffers kept in flight are freed with their pools:
        // wait for the GPU first.
        let _ = self.device.queue_wait_idle(self.queue());
        self.inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

impl std::fmt::Debug for QueueState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueueState").field("kind", &self.kind).finish()
    }
}

fn queue_state(queue: &ID3D12CommandQueue) -> &QueueState {
    match &queue.object.kind {
        Kind::Queue(state) => state,
        _ => unreachable!("the interface kind matches the object"),
    }
}

impl ID3D12CommandQueue {
    /// The queue type.
    pub fn kind(&self) -> D3D12_COMMAND_LIST_TYPE {
        queue_state(self).kind()
    }

    /// The Vulkan device this queue runs on.
    pub fn vulkan_device(&self) -> Device {
        queue_state(self).device.clone()
    }

    /// The Vulkan queue this D3D12 queue maps to.
    pub fn vulkan_queue(&self) -> &larp_vk::device::Queue {
        queue_state(self).queue()
    }

    /// Submits `commands` waiting on and signalling binary semaphores (a
    /// swapchain's acquire and present), returning the queue timeline value
    /// that ends the submission; [`Self::wait_submission`] waits for it
    /// before the command buffers are reused.
    pub fn submit_binary(
        &self,
        waits: &[vk::Semaphore],
        signals: &[vk::Semaphore],
        commands: &[vk::CommandBuffer],
    ) -> Result<u64> {
        queue_state(self).submit_with(commands, &[], &[], waits, signals, Vec::new())
    }

    /// Waits on the CPU until a submission of this queue completes (ten
    /// seconds, so a stuck GPU fails the call instead of hanging forever).
    pub fn wait_submission(&self, value: u64) -> bool {
        queue_state(self)
            .timeline
            .wait(value, 10_000_000_000)
            .unwrap_or(false)
    }

    /// Signals `fence` to `value` after everything submitted so far.
    ///
    /// On an idle queue (nothing running, nothing waiting) the signal is
    /// immediate, as the fence's value is observable at once; with work
    /// outstanding it is a GPU signal queued behind it.
    pub fn Signal(&self, fence: &ID3D12Fence, value: u64) -> Result<()> {
        let state = queue_state(self);
        let fence_object = fence.object_arc();
        let Kind::Fence(fence_state) = &fence_object.kind else {
            return Err(Error::from_hresult(E_FAIL));
        };
        if state.is_idle() {
            return fence_state
                .timeline
                .signal(value)
                .map_err(|_| Error::from_hresult(E_FAIL));
        }
        state
            .submit(&[], &[(fence_state.timeline.handle(), value)], Vec::new())
            .map_err(|_| Error::from_hresult(E_FAIL))
    }

    /// Makes everything submitted after this wait for `fence` to reach
    /// `value` (a GPU-side wait, as on D3D12).
    pub fn Wait(&self, fence: &ID3D12Fence, value: u64) -> Result<()> {
        let state = queue_state(self);
        let fence_object = fence.object_arc();
        let Kind::Fence(fence_state) = &fence_object.kind else {
            return Err(Error::from_hresult(E_FAIL));
        };
        if fence_state.timeline.completed().unwrap_or(0) >= value {
            return Ok(());
        }
        state
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .waits
            .push(PendingWait {
                fence: fence_object,
                value,
            });
        Ok(())
    }

    /// Runs the recorded lists in order on the matching Vulkan queue.
    pub fn ExecuteCommandLists(&self, lists: &[Option<ID3D12CommandList>]) {
        let state = queue_state(self);
        let mut commands = Vec::new();
        let mut keep = Vec::new();
        for list in lists.iter().flatten() {
            let object = list.object_arc();
            if let Some(buffer) = super::d3d12_list::command_buffer_of(&object) {
                commands.push(buffer);
                keep.push(object);
            }
        }
        if commands.is_empty() {
            return;
        }
        if let Err(error) = state.submit(&commands, &[], keep) {
            let _ = error;
        }
    }
}
