//! Synchronization: timeline semaphores, binary semaphores and fences.
//!
//! The D3D12 host layer waits on fences from the CPU and from the GPU. Here
//! a timeline semaphore is both: submissions signal a value, other
//! submissions wait for one, and the CPU waits with [`TimelineSemaphore::wait`].
//! Binary semaphores are only for the swapchain, whose acquire and present
//! are binary by definition.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::Device;
use crate::Result;

/// A timeline semaphore: a 64-bit value the CPU or a submission raises.
pub struct TimelineSemaphore {
    device: Device,
    semaphore: vk::Semaphore,
    /// The next value [`bump`](Self::bump) hands out, and what the CPU side
    /// believes is signalled. The GPU's own value may lag while work is in
    /// flight.
    value: AtomicU64,
}

impl TimelineSemaphore {
    /// Makes a timeline semaphore at `initial`.
    pub fn new(device: &Device, initial: u64) -> Result<Self> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: the create info borrows locals that outlive the call.
        let semaphore = unsafe { device.raw().create_semaphore(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a timeline semaphore: {error}"))?;
        Ok(Self {
            device: device.clone(),
            semaphore,
            value: AtomicU64::new(initial),
        })
    }

    /// The raw semaphore.
    pub fn handle(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// The value the CPU side has handed out.
    pub fn value(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }

    /// The value the GPU has actually reached.
    pub fn completed(&self) -> Result<u64> {
        // The core Vulkan 1.2 entry point, not the KHR one: the extension is
        // promoted and drivers need not expose the old name.
        // SAFETY: the semaphore is alive.
        unsafe { self.device.raw().get_semaphore_counter_value(self.semaphore) }
            .map_err(|error| anyhow::anyhow!("reading a timeline semaphore: {error:?}"))
    }

    /// Reserves the next value, to be signalled by a submission.
    pub fn bump(&self) -> u64 {
        self.value.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Waits until the semaphore reaches `value`.
    ///
    /// Returns `false` on timeout (`u64::MAX` waits forever).
    pub fn wait(&self, value: u64, timeout_ns: u64) -> Result<bool> {
        let semaphores = [self.semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the semaphore is alive and the info borrows locals.
        let result = unsafe { self.device.raw().wait_semaphores(&info, timeout_ns) };
        match result {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(anyhow::anyhow!(
                "waiting on a timeline semaphore: {error:?}"
            )),
        }
    }

    /// Waits until the semaphore reaches `value`, failing on timeout.
    pub fn wait_for(&self, value: u64, timeout_ns: u64) -> Result<()> {
        anyhow::ensure!(
            self.wait(value, timeout_ns)?,
            "timed out waiting for timeline value {value}"
        );
        Ok(())
    }

    /// Raises the value from the CPU.
    pub fn signal(&self, value: u64) -> Result<()> {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        // SAFETY: the semaphore is alive.
        unsafe { self.device.raw().signal_semaphore(&info) }
            .map_err(|error| anyhow::anyhow!("signalling a timeline semaphore: {error}"))?;
        self.value.fetch_max(value, Ordering::AcqRel);
        Ok(())
    }
}

impl Drop for TimelineSemaphore {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by `self.device`, and nothing is
        // using the semaphore any more.
        unsafe { self.device.raw().destroy_semaphore(self.semaphore, None) };
    }
}

impl std::fmt::Debug for TimelineSemaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimelineSemaphore")
            .field("value", &self.value())
            .finish()
    }
}

/// A binary semaphore, for swapchain acquire and present.
pub struct BinarySemaphore {
    device: Device,
    semaphore: vk::Semaphore,
}

impl BinarySemaphore {
    pub fn new(device: &Device) -> Result<Self> {
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: the device is alive.
        let semaphore = unsafe { device.raw().create_semaphore(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a binary semaphore: {error}"))?;
        Ok(Self {
            device: device.clone(),
            semaphore,
        })
    }

    pub fn handle(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Drop for BinarySemaphore {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by `self.device`.
        unsafe { self.device.raw().destroy_semaphore(self.semaphore, None) };
    }
}

/// A Vulkan fence: a GPU signal the CPU can wait on and reset.
pub struct Fence {
    device: Device,
    fence: vk::Fence,
}

impl Fence {
    /// Makes a fence, signalled or not.
    pub fn new(device: &Device, signaled: bool) -> Result<Self> {
        let info = vk::FenceCreateInfo::default().flags(if signaled {
            vk::FenceCreateFlags::SIGNALED
        } else {
            vk::FenceCreateFlags::empty()
        });
        // SAFETY: the device is alive.
        let fence = unsafe { device.raw().create_fence(&info, None) }
            .map_err(|error| anyhow::anyhow!("creating a fence: {error}"))?;
        Ok(Self {
            device: device.clone(),
            fence,
        })
    }

    pub fn handle(&self) -> vk::Fence {
        self.fence
    }

    /// Waits for the fence. Returns `false` on timeout (`u64::MAX` waits
    /// forever).
    pub fn wait(&self, timeout_ns: u64) -> Result<bool> {
        // SAFETY: the fence is alive.
        match unsafe { self.device.raw().wait_for_fences(&[self.fence], true, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(anyhow::anyhow!("waiting for a fence: {error:?}")),
        }
    }

    /// Puts the fence back to unsignalled.
    pub fn reset(&self) -> Result<()> {
        // SAFETY: the fence is alive and not in flight.
        unsafe { self.device.raw().reset_fences(&[self.fence]) }
            .map_err(|error| anyhow::anyhow!("resetting a fence: {error}"))
    }

    /// Whether the fence is signalled.
    pub fn is_signaled(&self) -> Result<bool> {
        // SAFETY: the fence is alive.
        unsafe { self.device.raw().get_fence_status(self.fence) }
            .map_err(|error| anyhow::anyhow!("reading a fence: {error}"))
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive by `self.device`.
        unsafe { self.device.raw().destroy_fence(self.fence, None) };
    }
}
