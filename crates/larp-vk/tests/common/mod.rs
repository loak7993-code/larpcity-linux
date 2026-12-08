//! Helpers shared by the integration tests: a device on this machine, and
//! synchronous command recording.
//!
//! The tests skip when there is no Vulkan device, so the crate still tests
//! on machines without a GPU.

use larp_vk::commands::{CommandList, CommandPool};
use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};
use larp_vk::Result;

pub mod shaders;

/// A device and a command pool for tests.
pub struct Context {
    pub instance: Instance,
    pub device: Device,
    pub pool: CommandPool,
}

impl Context {
    /// A context on the best device, or `None` when Vulkan is missing.
    pub fn new() -> Option<Self> {
        let options = InstanceOptions::from_env();
        let instance = match Instance::new(&options) {
            Ok(instance) => instance,
            Err(error) => {
                eprintln!("skipping: {error}");
                return None;
            }
        };
        let device = match Device::new(
            &instance,
            &DeviceOptions {
                prefer_nvidia: true,
                ..Default::default()
            },
        ) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipping: {error}");
                return None;
            }
        };
        let pool = CommandPool::new(&device, device.graphics_queue()).expect("command pool");
        Some(Self {
            instance,
            device,
            pool,
        })
    }

    /// Records `record` into a one-time list, submits it and waits for it.
    pub fn submit(&self, record: impl FnOnce(&mut CommandList)) -> Result<()> {
        let mut list = self.pool.one()?;
        list.begin(true)?;
        record(&mut list);
        list.end()?;
        self.device.submit(
            self.device.graphics_queue(),
            &[],
            &[],
            &[],
            &[],
            &[list.handle()],
        )?;
        self.device.queue_wait_idle(self.device.graphics_queue())
    }
}
