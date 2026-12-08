//! The native Vulkan host backend for larp on Linux.
//!
//! larp-gpu turns the title's D3D12.X command streams into host GPU work. On
//! Windows the host is Direct3D 12 (`crate::host` in larp-gpu). This crate is
//! the other host: Vulkan 1.3, with dynamic rendering instead of render
//! passes, synchronization2 barriers instead of D3D12 resource barriers,
//! timeline semaphores instead of D3D12 fences, and descriptor buffers (or
//! push descriptors) instead of descriptor heaps.
//!
//! The crate is deliberately independent of the Windows bindings so it
//! builds and runs natively on Linux:
//!
//! - [`instance`]: the Vulkan instance, validation, debug output.
//! - [`device`]: physical device choice, queues, features, extensions.
//! - [`memory`]: buffers and images on `gpu-allocator`.
//! - [`commands`]: command pools and recorded command lists.
//! - [`sync`]: timeline semaphores and fences.
//! - [`descriptors`]: set layouts, pools and push descriptors.
//! - [`pipeline`]: SPIR-V modules, graphics and compute pipelines, cache.
//! - [`swapchain`]: surfaces, swapchains and presentation.
//!
//! Everything is `Arc`-backed: resources keep their device alive, and the
//! device keeps the instance alive, so drop order is never the caller's
//! problem.

pub mod commands;
pub mod descriptors;
pub mod device;
pub mod heaps;
pub mod instance;
pub mod memory;
pub mod pipeline;
pub mod query;
pub mod sampler;
pub mod swapchain;
pub mod sync;


/// The Vulkan API version this backend requires: 1.3 core gives dynamic
/// rendering, synchronization2, timeline semaphores and maintenance4.
pub const REQUIRED_API: u32 = ash::vk::API_VERSION_1_3;

/// The result type used across the crate.
pub type Result<T> = anyhow::Result<T>;
