//! `ID3D12CommandQueue` over a Vulkan queue and timeline semaphores.
//!
//! D3D12 queues are ordered: lists run in submission order, and `Signal` /
//! `Wait` are ordered against them through fences. Here each queue keeps a
//! timeline semaphore of its own; every submission signals it, so the
//! command buffers of a submission stay alive until the GPU is done with
//! them. `Signal` submits an empty batch that signals the fence's timeline;
//! `Wait` records a wait that the next submission carries (D3D12 waits are
//! GPU-side, so the CPU is never blocked).

use std::sync::atomic::{AtomicU64, Ordering};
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

/// Submissions between two reaps of the in-flight table: reaping costs a
/// Vulkan counter read and a walk of the table, which no submission needs to
/// pay.
const REAP_EVERY: u64 = 32;

/// Vectors a submission fills and gives back, so steady-state submits do
/// not allocate them again.
#[derive(Default)]
struct SubmitScratch {
    waits: Vec<larp_vk::device::SemaphoreWait>,
    signals: Vec<larp_vk::device::SemaphoreSignal>,
    commands: Vec<vk::CommandBuffer>,
}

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

#[derive(Default)]
struct SubmissionRefs {
    objects: Vec<Arc<Object>>,
    recordings: Vec<Arc<larp_vk::commands::CommandPool>>,
}

/// A D3D12 command queue.
pub struct QueueState {
    pub device: Device,
    /// The device interface the queue was made on, so a failed submission is
    /// recorded where `GetDeviceRemovedReason` reports it.
    device_object: Arc<Object>,
    pub kind: D3D12_COMMAND_LIST_TYPE,
    /// The queue's own timeline, signalled by every submission: a value means
    /// everything submitted before it completed.
    timeline: TimelineSemaphore,
    /// The value of the last submission.
    submitted: Mutex<u64>,
    pending: Mutex<Pending>,
    /// Command list objects whose GPU work may still be running, with the
    /// timeline value that ends them.
    inflight: Mutex<Vec<(u64, SubmissionRefs)>>,
    /// Submissions since the in-flight table was last reaped.
    since_reap: AtomicU64,
    /// Vectors reused by submissions.
    scratch: Mutex<SubmitScratch>,
}

impl QueueState {
    pub fn new(
        device: Device,
        kind: D3D12_COMMAND_LIST_TYPE,
        device_object: Arc<Object>,
    ) -> Result<Self> {
        let timeline = TimelineSemaphore::new(&device, 0)
            .map_err(|_| Error::from_hresult(HRESULT(ERROR_NOT_ENOUGH_MEMORY as i32)))?;
        Ok(Self {
            device,
            device_object,
            kind,
            timeline,
            submitted: Mutex::new(0),
            pending: Mutex::new(Pending::default()),
            inflight: Mutex::new(Vec::new()),
            since_reap: AtomicU64::new(0),
            scratch: Mutex::new(SubmitScratch::default()),
        })
    }

    pub fn kind(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.kind
    }

    /// Records a submission failure on the device the queue was made on.
    fn note_submit_failure(&self, code: HRESULT) {
        if let Kind::Device(state) = &self.device_object.kind {
            state.note_submit_failure(code);
        }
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
        let Ok(completed) = self.timeline.completed() else {
            return;
        };
        let mut inflight = self
            .inflight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inflight.retain(|(value, _)| *value > completed);
    }

    /// Reaps once every [`REAP_EVERY`] submissions: completed lists stay
    /// alive a little longer, which nothing observes.
    fn reap_maybe(&self) {
        let count = self.since_reap.fetch_add(1, Ordering::Relaxed) + 1;
        if count % REAP_EVERY == 0 {
            self.reap();
        }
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
        keep: SubmissionRefs,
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
        keep: SubmissionRefs,
    ) -> Result<u64> {
        let mut keep = keep;
        self.reap_maybe();
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let SubmitScratch {
            waits: wait_scratch,
            signals: signal_scratch,
            ..
        } = &mut *scratch;
        let mut timeline_waits = std::mem::take(wait_scratch);
        timeline_waits.clear();
        timeline_waits.extend_from_slice(waits);
        let mut pending = self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        for wait in &pending.waits {
                if let Kind::Fence(state) = &wait.fence.kind {
                    timeline_waits.push(larp_vk::device::SemaphoreWait {
                        semaphore: state.timeline.handle(),
                        value: wait.value,
                        stage: vk::PipelineStageFlags::ALL_COMMANDS,
                    });
                }
            }
        let value = {
            let submitted = self
                .submitted
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *submitted + 1
        };
        let mut timeline_signals = std::mem::take(signal_scratch);
        timeline_signals.clear();
        timeline_signals.push(larp_vk::device::SemaphoreSignal {
            semaphore: self.timeline.handle(),
            value,
        });
        for (semaphore, signal) in signals {
            timeline_signals.push(larp_vk::device::SemaphoreSignal {
                semaphore: *semaphore,
                value: *signal,
            });
        }
        let result = self.device.submit(
            self.queue(),
            &timeline_waits,
            &timeline_signals,
            binary_waits,
            binary_signals,
            commands,
        );
        // Give the vectors back whatever the submission's outcome.
        *wait_scratch = std::mem::take(&mut timeline_waits);
        *signal_scratch = std::mem::take(&mut timeline_signals);
        result.map_err(|_| Error::from_hresult(E_FAIL))?;
        *self.submitted.lock().unwrap_or_else(|e| e.into_inner()) = value;
        keep.objects.extend(pending.waits.drain(..).map(|wait| wait.fence));
        drop(pending);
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
        f.debug_struct("QueueState")
            .field("kind", &self.kind)
            .finish()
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
        queue_state(self).submit_with(commands, &[], &[], waits, signals, SubmissionRefs::default())
    }

    /// Records `code` as this queue's device's first submission failure.
    ///
    /// This is the path `ExecuteCommandLists` takes when a submit fails; it
    /// is public so tests can drive the error path without a driver that
    /// fails on demand.
    #[doc(hidden)]
    pub fn test_record_submit_failure(&self, code: HRESULT) {
        queue_state(self).note_submit_failure(code);
    }

    /// Whether a submission of this queue has completed, without waiting.
    pub fn submission_complete(&self, value: u64) -> bool {
        queue_state(self)
            .timeline
            .completed()
            .is_ok_and(|done| done >= value)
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
            .submit(&[], &[(fence_state.timeline.handle(), value)], SubmissionRefs { objects: vec![fence_object], recordings: Vec::new() })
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
        let mut commands = {
            let mut scratch = state
                .scratch
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut scratch.commands)
        };
        commands.clear();
        let mut keep = SubmissionRefs::default();
        for list in lists.iter().flatten() {
            let object = list.object_arc();
            if let Some((buffer, pool)) = super::d3d12_list::command_buffer_of(&object) {
                commands.push(buffer);
                keep.recordings.push(pool);
                keep.objects.push(object);
            }
        }
        if commands.is_empty() {
            return;
        }
        if let Err(error) = state.submit(&commands, &[], keep) {
            // The D3D12 call returns nothing, so the failure is recorded for
            // `GetDeviceRemovedReason`; the first one is logged once.
            let code = state
                .device
                .submit_failure()
                .map(super::submit_error_hresult)
                .unwrap_or(Error::from_hresult(E_FAIL).code());
            state.note_submit_failure(code);
            let _ = error;
        }
        // Give the vector back for the next submission (the queue is free:
        // the submit above returned).
        let mut scratch = state
            .scratch
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if scratch.commands.is_empty() {
            scratch.commands = commands;
        }
    }
}
