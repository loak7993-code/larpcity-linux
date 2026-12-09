//! Choosing a Vulkan device and making a logical device.
//!
//! The title's GPU work runs on a Vulkan 1.3 device with dynamic rendering,
//! synchronization2, timeline semaphores and descriptor indexing. Optional
//! extensions are enabled when the driver has them, and recorded in
//! [`Features`] so the layers above only use what is really there.
//!
//! NVIDIA is preferred (the port's first target), then any discrete card,
//! then whatever is left.

use std::collections::HashSet;
use std::ffi::{CStr, c_char};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use gpu_allocator::vulkan::Allocator;

use crate::instance::Instance;
use crate::{REQUIRED_API, Result};

/// The NVIDIA vendor id.
pub const VENDOR_NVIDIA: u32 = 0x10de;
/// The AMD vendor id.
pub const VENDOR_AMD: u32 = 0x1002;
/// Intel.
pub const VENDOR_INTEL: u32 = 0x8086;

/// What the device was asked for.
#[derive(Clone, Debug, Default)]
pub struct DeviceOptions {
    /// Put NVIDIA cards first even when another card looks bigger.
    pub prefer_nvidia: bool,
    /// A surface the device should be able to present to. The instance must
    /// have been created with `VK_KHR_surface` and the platform extension.
    pub surface: Option<vk::SurfaceKHR>,
    /// Extra device extensions to enable when available.
    pub extensions: Vec<&'static CStr>,
    /// Pipeline cache data saved from an earlier run (see
    /// [`Device::pipeline_cache_data`]), so unchanged pipelines skip
    /// recompilation. `None` starts with an empty cache; the data must be a
    /// multiple of 4 bytes, as Vulkan returns it.
    pub pipeline_cache: Option<Vec<u8>>,
    /// The physical device to use, by its index in `vkEnumeratePhysicalDevices`.
    /// `None` scores the devices instead (see [`prefer_nvidia`]). A caller
    /// that picked a DXGI adapter uses this to get the same device.
    ///
    /// [`prefer_nvidia`]: Self::prefer_nvidia
    pub adapter_index: Option<u32>,
}

/// The optional device features and extensions this run actually has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub timeline_semaphore: bool,
    pub descriptor_indexing: bool,
    pub buffer_device_address: bool,
    pub descriptor_buffer: bool,
    pub push_descriptor: bool,
    pub mutable_descriptor_type: bool,
    pub memory_budget: bool,
    pub robustness2: bool,
    pub host_image_copy: bool,
    pub maintenance5: bool,
    pub maintenance6: bool,
    pub pipeline_creation_cache_control: bool,
    pub pipeline_binary: bool,
    pub graphics_pipeline_library: bool,
    pub shader_object: bool,
    pub mesh_shader: bool,
    pub ray_tracing: bool,
    pub device_fault: bool,
    pub diagnostic_checkpoints: bool,
    pub sampler_filter_minmax: bool,
}

impl Features {
    /// The essentials without which the backend cannot work.
    fn require(&self) -> Result<()> {
        anyhow::ensure!(self.dynamic_rendering, "VK_KHR_dynamic_rendering is required");
        anyhow::ensure!(self.synchronization2, "VK_KHR_synchronization2 is required");
        anyhow::ensure!(self.timeline_semaphore, "timeline semaphores are required");
        Ok(())
    }
}

/// A queue family the device will use.
#[derive(Clone, Copy, Debug)]
pub struct QueueFamilyInfo {
    pub index: u32,
    pub queue_count: u32,
    pub flags: vk::QueueFlags,
    pub timestamp_valid_bits: u32,
    pub present: bool,
}

impl QueueFamilyInfo {
    pub fn graphics(&self) -> bool {
        self.flags.contains(vk::QueueFlags::GRAPHICS)
    }
    pub fn compute(&self) -> bool {
        self.flags.contains(vk::QueueFlags::COMPUTE)
    }
    pub fn transfer(&self) -> bool {
        self.flags.contains(vk::QueueFlags::TRANSFER)
    }
}

/// What the chosen adapter is.
#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub driver_version: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub device_local_bytes: u64,
    pub timestamp_period: f32,
    pub max_memory_allocation_size: u64,
    pub max_push_descriptors: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
}

/// The vectors one submission fills, kept in the queue so the next one
/// reuses their allocations.
#[derive(Default)]
pub(crate) struct SubmitScratch {
    wait_semaphores: Vec<vk::Semaphore>,
    wait_values: Vec<u64>,
    wait_stages: Vec<vk::PipelineStageFlags>,
    signal_semaphores: Vec<vk::Semaphore>,
    signal_values: Vec<u64>,
}

/// A queue, with the lock Vulkan requires around its external
/// synchronization.
pub struct Queue {
    handle: vk::Queue,
    family: u32,
    index: u32,
    timestamp_valid_bits: u32,
    /// Serializes submissions and presents (Vulkan requires the host to
    /// synchronize access to a queue), and holds the scratch vectors a
    /// submission reuses.
    lock: Arc<Mutex<SubmitScratch>>,
}

impl Queue {
    pub fn handle(&self) -> vk::Queue {
        self.handle
    }
    pub fn family(&self) -> u32 {
        self.family
    }
    pub fn index(&self) -> u32 {
        self.index
    }
    /// How many bits of a timestamp are meaningful (0: none).
    pub fn timestamp_valid_bits(&self) -> u32 {
        self.timestamp_valid_bits
    }
    /// Locks the queue for a submission or present.
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, SubmitScratch> {
        self.lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

struct DeviceInner {
    submit_failure: OnceLock<vk::Result>,
    instance: Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    adapter: AdapterInfo,
    features: Features,
    extensions: HashSet<&'static str>,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    graphics: Queue,
    compute: Queue,
    transfer: Queue,
    /// Created lazily by [`Device::allocator`]; dropped before the device.
    allocator: Mutex<Option<Allocator>>,
    pipeline_cache: vk::PipelineCache,
    /// The push-descriptor entry points, loaded once on first use (making
    /// the ash loader calls `vkGetDeviceProcAddr`).
    push_descriptor: OnceLock<ash::khr::push_descriptor::DeviceFn>,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        // SAFETY: nothing is in flight by the time the last `Device` clone
        // goes: every command list, semaphore and resource holds a clone.
        unsafe {
            let _ = self.device.device_wait_idle();
            // The allocator owns VkDeviceMemory: it must go before the device.
            drop(
                self.allocator
                    .get_mut()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take(),
            );
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_device(None);
        }
    }
}

/// A logical Vulkan device, shared by reference count.
#[derive(Clone)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

impl Device {
    /// Picks a physical device and makes the logical device.
    pub fn new(instance: &Instance, options: &DeviceOptions) -> Result<Self> {
        let physical_devices = instance.physical_devices()?;
        anyhow::ensure!(
            !physical_devices.is_empty(),
            "no Vulkan physical device found"
        );

        let surface = options.surface.map(|surface| {
            (
                surface,
                ash::khr::surface::Instance::new(instance.entry(), instance.raw()),
            )
        });

        let mut best: Option<(u64, vk::PhysicalDevice, Vec<QueueFamilyInfo>, vk::PhysicalDeviceProperties)> = None;
        for (index, physical) in physical_devices.into_iter().enumerate() {
            // A caller that chose an adapter keeps that device, whether or
            // not another one scores better.
            if options
                .adapter_index
                .is_some_and(|chosen| chosen != index as u32)
            {
                continue;
            }
            // SAFETY: the instance and physical device are alive.
            let properties = unsafe {
                let mut properties = vk::PhysicalDeviceProperties2::default();
                instance
                    .raw()
                    .get_physical_device_properties2(physical, &mut properties);
                properties.properties
            };
            if properties.api_version < REQUIRED_API {
                tracing::debug!(
                    device = %device_name(&properties),
                    api = ?properties.api_version,
                    "skipping: Vulkan 1.3 is required"
                );
                continue;
            }
            // SAFETY: as above.
            let families = unsafe {
                instance
                    .raw()
                    .get_physical_device_queue_family_properties(physical)
            };
            let mut infos: Vec<QueueFamilyInfo> = families
                .iter()
                .enumerate()
                .map(|(index, family)| {
                    let present = surface.as_ref().is_some_and(|(surface, loader)| {
                        // SAFETY: the surface was made on this instance.
                        unsafe {
                            loader.get_physical_device_surface_support(
                                physical,
                                index as u32,
                                *surface,
                            )
                        }
                        .unwrap_or(false)
                    });
                    QueueFamilyInfo {
                        index: index as u32,
                        queue_count: family.queue_count,
                        flags: family.queue_flags,
                        timestamp_valid_bits: family.timestamp_valid_bits,
                        present,
                    }
                })
                .collect();
            infos.shrink_to_fit();
            let has_graphics = infos.iter().any(|family| family.graphics());
            if !has_graphics || (options.surface.is_some() && !infos.iter().any(|f| f.present)) {
                continue;
            }
            let score = score_device(&properties, options.prefer_nvidia);
            match &best {
                Some((best_score, _, _, _)) if *best_score >= score => {}
                _ => best = Some((score, physical, infos, properties)),
            }
        }

        let (_, physical, families, properties) =
            best.ok_or_else(|| anyhow::anyhow!("no Vulkan device can do graphics"))?;

        // The queue families: graphics (and present when there is a
        // surface), compute, transfer. One family may serve several roles.
        let graphics = families
            .iter()
            .find(|family| family.graphics() && (options.surface.is_none() || family.present))
            .or_else(|| families.iter().find(|family| family.graphics()))
            .copied()
            .expect("checked above");
        let compute = families
            .iter()
            .find(|family| family.compute())
            .copied()
            .unwrap_or(graphics);
        let transfer = families
            .iter()
            .find(|family| family.transfer() && !family.graphics() && !family.compute())
            .or_else(|| families.iter().find(|family| family.transfer()))
            .copied()
            .unwrap_or(graphics);

        // Extensions.
        // SAFETY: instance and physical device are alive.
        let available_extensions = unsafe {
            instance
                .raw()
                .enumerate_device_extension_properties(physical)
        }
        .map_err(|error| anyhow::anyhow!("listing device extensions: {error}"))?;
        let available: HashSet<String> = available_extensions
            .iter()
            .filter_map(|extension| {
                extension
                    .extension_name_as_c_str()
                    .ok()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .collect();
        let has = |name: &str| available.contains(name);

        let mut extensions: Vec<&'static CStr> = Vec::new();
        let mut enable = |name: &'static CStr, wanted: bool| {
            if wanted && has(&name.to_string_lossy()) {
                extensions.push(name);
                true
            } else {
                false
            }
        };

        let mut features = Features::default();
        features.descriptor_buffer = enable(vk::EXT_DESCRIPTOR_BUFFER_NAME, true);
        features.push_descriptor = enable(vk::KHR_PUSH_DESCRIPTOR_NAME, true);
        features.mutable_descriptor_type = enable(vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME, true);
        features.memory_budget = enable(vk::EXT_MEMORY_BUDGET_NAME, true);
        features.robustness2 = enable(vk::EXT_ROBUSTNESS2_NAME, true);
        features.host_image_copy = enable(vk::EXT_HOST_IMAGE_COPY_NAME, true);
        features.maintenance5 = enable(vk::KHR_MAINTENANCE5_NAME, true);
        features.maintenance6 = enable(vk::KHR_MAINTENANCE6_NAME, true);
        features.pipeline_creation_cache_control =
            enable(vk::EXT_PIPELINE_CREATION_CACHE_CONTROL_NAME, true);
        features.pipeline_binary = false;
        features.graphics_pipeline_library =
            enable(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME, true);
        features.shader_object = enable(vk::EXT_SHADER_OBJECT_NAME, true);
        features.mesh_shader = enable(vk::EXT_MESH_SHADER_NAME, true);
        features.device_fault = enable(vk::EXT_DEVICE_FAULT_NAME, true);
        features.diagnostic_checkpoints = enable(vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME, true);
        features.sampler_filter_minmax = enable(vk::EXT_SAMPLER_FILTER_MINMAX_NAME, true);
        // Swapchain comes from the surface side: enabled when the instance
        // can make surfaces at all, so a window can be presented to even
        // when the device was made before its surface existed.
        if options.surface.is_some() || instance.has_extension("VK_KHR_surface") {
            anyhow::ensure!(
                options.surface.is_none() || has("VK_KHR_swapchain"),
                "a surface needs VK_KHR_swapchain"
            );
            if has("VK_KHR_swapchain") {
                extensions.push(c"VK_KHR_swapchain");
            }
        }
        for extra in &options.extensions {
            if !extensions.contains(extra) && has(&extra.to_string_lossy()) {
                extensions.push(extra);
            }
        }
        let extension_names: Vec<&'static str> = extensions
            .iter()
            .map(|extension| extension.to_str().unwrap_or(""))
            .collect();
        let extension_pointers: Vec<*const c_char> =
            extensions.iter().map(|extension| extension.as_ptr()).collect();

        // Features: ask for everything, enable what the card has.
        //
        // ash's typed builders chain only one struct onto a head, so the
        // feature structs are linked by hand through `p_next`, exactly as
        // the C API does. Every struct below outlives the calls that read
        // them.
        let mut supported13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported11 = vk::PhysicalDeviceVulkan11Features::default();
        supported12.p_next = std::ptr::addr_of_mut!(supported13).cast();
        supported11.p_next = std::ptr::addr_of_mut!(supported12).cast();
        // SAFETY: the instance and physical device are alive, and the
        // chain points at locals that live to the end of the query.
        let core = unsafe {
            let mut features2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut supported11);
            instance
                .raw()
                .get_physical_device_features2(physical, &mut features2);
            features2.features
        };
        features.dynamic_rendering = supported13.dynamic_rendering == vk::TRUE;
        features.synchronization2 = supported13.synchronization2 == vk::TRUE;
        features.timeline_semaphore = supported12.timeline_semaphore == vk::TRUE;
        features.descriptor_indexing = supported12.descriptor_indexing == vk::TRUE;
        features.buffer_device_address = supported12.buffer_device_address == vk::TRUE;
        features.require()?;

        let mut enabled11 = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(supported11.shader_draw_parameters == vk::TRUE);
        let mut enabled12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .buffer_device_address(features.buffer_device_address)
            .descriptor_indexing(features.descriptor_indexing)
            .draw_indirect_count(supported12.draw_indirect_count == vk::TRUE)
            .sampler_filter_minmax(
                features.sampler_filter_minmax && supported12.sampler_filter_minmax == vk::TRUE,
            )
            .shader_subgroup_extended_types(supported12.shader_subgroup_extended_types == vk::TRUE)
            .uniform_buffer_standard_layout(supported12.uniform_buffer_standard_layout == vk::TRUE)
            .scalar_block_layout(supported12.scalar_block_layout == vk::TRUE)
            .vulkan_memory_model(supported12.vulkan_memory_model == vk::TRUE);
        let mut enabled13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(true)
            .compute_full_subgroups(supported13.compute_full_subgroups == vk::TRUE)
            .shader_demote_to_helper_invocation(
                supported13.shader_demote_to_helper_invocation == vk::TRUE,
            )
            .shader_terminate_invocation(supported13.shader_terminate_invocation == vk::TRUE)
            .subgroup_size_control(supported13.subgroup_size_control == vk::TRUE);
        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(features.robustness2)
            .robust_image_access2(features.robustness2)
            .null_descriptor(features.robustness2);
        let mut description_indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .runtime_descriptor_array(supported12.descriptor_indexing == vk::TRUE)
            .shader_sampled_image_array_non_uniform_indexing(
                supported12.descriptor_indexing == vk::TRUE,
            )
            .shader_storage_buffer_array_non_uniform_indexing(
                supported12.descriptor_indexing == vk::TRUE,
            )
            .shader_uniform_buffer_array_non_uniform_indexing(
                supported12.descriptor_indexing == vk::TRUE,
            )
            .descriptor_binding_sampled_image_update_after_bind(
                supported12.descriptor_indexing == vk::TRUE,
            )
            .descriptor_binding_storage_buffer_update_after_bind(
                supported12.descriptor_indexing == vk::TRUE,
            )
            .descriptor_binding_partially_bound(supported12.descriptor_indexing == vk::TRUE)
            .descriptor_binding_variable_descriptor_count(
                supported12.descriptor_indexing == vk::TRUE,
            );
        // enabled12 -> [descriptor indexing] -> enabled13 -> [robustness2]
        // -> enabled11.
        enabled13.p_next = std::ptr::addr_of_mut!(enabled11).cast();
        if features.robustness2 {
            robustness2.p_next = std::ptr::addr_of_mut!(enabled11).cast();
            enabled13.p_next = std::ptr::addr_of_mut!(robustness2).cast();
        }
        if features.descriptor_indexing {
            description_indexing.p_next = std::ptr::addr_of_mut!(enabled13).cast();
            enabled12.p_next = std::ptr::addr_of_mut!(description_indexing).cast();
        } else {
            enabled12.p_next = std::ptr::addr_of_mut!(enabled13).cast();
        }
        let enabled_core = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(core.sampler_anisotropy == vk::TRUE)
            .depth_clamp(core.depth_clamp == vk::TRUE)
            .fill_mode_non_solid(core.fill_mode_non_solid == vk::TRUE)
            .fragment_stores_and_atomics(core.fragment_stores_and_atomics == vk::TRUE)
            .vertex_pipeline_stores_and_atomics(core.vertex_pipeline_stores_and_atomics == vk::TRUE)
            .shader_int64(core.shader_int64 == vk::TRUE)
            .shader_int16(core.shader_int16 == vk::TRUE)
            .shader_float64(core.shader_float64 == vk::TRUE)
            .multi_draw_indirect(core.multi_draw_indirect == vk::TRUE)
            .draw_indirect_first_instance(core.draw_indirect_first_instance == vk::TRUE)
            .independent_blend(core.independent_blend == vk::TRUE)
            .dual_src_blend(core.dual_src_blend == vk::TRUE)
            .image_cube_array(core.image_cube_array == vk::TRUE)
            .logic_op(core.logic_op == vk::TRUE)
            .shader_storage_image_write_without_format(
                core.shader_storage_image_write_without_format == vk::TRUE,
            );
        // Extension features ride at the end of the chain.
        let mut descriptor_buffer_features = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default()
            .descriptor_buffer(features.descriptor_buffer)
            .descriptor_buffer_push_descriptors(
                features.descriptor_buffer && features.push_descriptor,
            );
        enabled11.p_next = std::ptr::addr_of_mut!(descriptor_buffer_features).cast();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .features(enabled_core)
            .push_next(&mut enabled12);

        let priorities = [1.0f32];
        let mut family_roles: Vec<(u32, u32)> = vec![
            (graphics.family_index(), graphics.queue_count.min(1)),
            (compute.family_index(), compute.queue_count.min(1)),
            (transfer.family_index(), transfer.queue_count.min(1)),
        ];
        // Merge roles that share a family: Vulkan makes one queue per
        // family entry, and the same family listed twice would create two
        // queues where one suffices.
        family_roles.sort_unstable();
        family_roles.dedup_by_key(|(family, _)| *family);
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo> = family_roles
            .iter()
            .map(|(family, _)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(*family)
                    .queue_priorities(&priorities)
            })
            .collect();
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&extension_pointers)
            .push_next(&mut features2);

        // SAFETY: the create info borrows locals that outlive the call.
        let device = unsafe { instance.raw().create_device(physical, &create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating the Vulkan device: {error}"))?;
        // SAFETY: the instance is alive and the device was just made from it.
        let device = unsafe { ash::Device::load(instance.raw().fp_v1_0(), device.handle()) };

        let make_queue = |family: QueueFamilyInfo| Queue {
            // SAFETY: the family was requested above with at least one queue.
            handle: unsafe { device.get_device_queue(family.index, 0) },
            family: family.index,
            index: 0,
            timestamp_valid_bits: family.timestamp_valid_bits,
            lock: Arc::new(Mutex::new(SubmitScratch::default())),
        };
        let graphics = make_queue(graphics);
        let compute = make_queue(compute);
        let transfer = make_queue(transfer);

        // Memory.
        // SAFETY: physical device is alive.
        let memory_properties = unsafe {
            instance
                .raw()
                .get_physical_device_memory_properties(physical)
        };
        let device_local_bytes = memory_properties
            .memory_heaps_as_slice()
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .sum();

        let mut driver_properties = vk::PhysicalDeviceDriverProperties::default();
        // SAFETY: as above.
        unsafe {
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut driver_properties);
            instance
                .raw()
                .get_physical_device_properties2(physical, &mut properties2);
        }
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        // SAFETY: as above.
        unsafe {
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut maintenance3);
            instance
                .raw()
                .get_physical_device_properties2(physical, &mut properties2);
        }
        let mut push_descriptors = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        // SAFETY: as above.
        unsafe {
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut push_descriptors);
            instance
                .raw()
                .get_physical_device_properties2(physical, &mut properties2);
        }
        let max_memory_allocation_size = maintenance3.max_memory_allocation_size;
        let max_push_descriptors = push_descriptors.max_push_descriptors;
        let adapter = AdapterInfo {
            name: device_name(&properties),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            device_type: properties.device_type,
            api_version: properties.api_version,
            driver_version: properties.driver_version,
            driver_name: driver_properties
                .driver_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            driver_info: driver_properties
                .driver_info_as_c_str()
                .map(|info| info.to_string_lossy().into_owned())
                .unwrap_or_default(),
            device_local_bytes,
            timestamp_period: properties.limits.timestamp_period,
            max_memory_allocation_size,
            max_push_descriptors,
            max_descriptor_set_storage_buffers_dynamic: properties
                .limits
                .max_descriptor_set_storage_buffers_dynamic,
        };

        // The pipeline cache: seeded with an earlier run's data when the
        // caller has it, so unchanged pipelines skip recompilation. The
        // data is opaque bytes, exactly as `pipeline_cache_data` returned
        // them (the driver decides whether it can use them).
        let cache_data = options.pipeline_cache.as_deref().unwrap_or(&[]);
        let cache_info = if cache_data.is_empty() {
            vk::PipelineCacheCreateInfo::default()
        } else {
            vk::PipelineCacheCreateInfo::default().initial_data(cache_data)
        };
        // SAFETY: the device was just made, and the initial data outlives
        // the call.
        let pipeline_cache = match unsafe { device.create_pipeline_cache(&cache_info, None) } {
            Ok(pipeline_cache) => pipeline_cache,
            Err(error) => {
                // SAFETY: nothing was submitted to the device yet.
                unsafe { device.destroy_device(None) };
                return Err(anyhow::anyhow!("creating the pipeline cache: {error}"));
            }
        };

        Ok(Self {
            inner: Arc::new(DeviceInner {
                submit_failure: OnceLock::new(),
                instance: instance.clone(),
                physical,
                device,
                adapter,
                features,
                extensions: extension_names.into_iter().collect(),
                memory_properties,
                graphics,
                compute,
                transfer,
                allocator: Mutex::new(None),
                pipeline_cache,
                push_descriptor: OnceLock::new(),
            }),
        })
    }

    /// The raw Vulkan device.
    pub fn raw(&self) -> &ash::Device {
        &self.inner.device
    }

    /// The physical device.
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.inner.physical
    }

    /// The instance.
    pub fn instance(&self) -> &Instance {
        &self.inner.instance
    }

    /// What the adapter is.
    pub fn adapter(&self) -> &AdapterInfo {
        &self.inner.adapter
    }

    /// Which optional features are on.
    pub fn features(&self) -> Features {
        self.inner.features
    }

    /// Whether a device extension is enabled.
    pub fn has_extension(&self, name: &str) -> bool {
        self.inner.extensions.contains(name)
    }

    /// The memory properties of the physical device.
    pub fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        self.inner.memory_properties
    }

    /// The title's graphics queue.
    pub fn graphics_queue(&self) -> &Queue {
        &self.inner.graphics
    }

    /// The title's compute queue.
    pub fn compute_queue(&self) -> &Queue {
        &self.inner.compute
    }

    /// The copy/transfer queue.
    pub fn transfer_queue(&self) -> &Queue {
        &self.inner.transfer
    }

    /// The pipeline cache, shared by all pipeline creation.
    pub fn pipeline_cache(&self) -> vk::PipelineCache {
        self.inner.pipeline_cache
    }

    /// Reads the pipeline cache back out, to persist it.
    pub fn pipeline_cache_data(&self) -> Result<Vec<u8>> {
        // SAFETY: the cache is alive and owned by the device.
        let data = unsafe {
            self.inner
                .device
                .get_pipeline_cache_data(self.inner.pipeline_cache)
        }
        .map_err(|error| anyhow::anyhow!("reading the pipeline cache: {error}"))?;
        Ok(data)
    }

    /// The memory allocator, made on first use.
    pub fn allocator(&self) -> &Mutex<Option<Allocator>> {
        &self.inner.allocator
    }

    /// Waits for all GPU work to finish.
    pub fn wait_idle(&self) -> Result<()> {
        // SAFETY: the device is alive.
        unsafe { self.inner.device.device_wait_idle() }
            .map_err(|error| anyhow::anyhow!("waiting for the device: {error}"))?;
        Ok(())
    }

    /// The push-descriptor entry points, loaded once per device.
    ///
    /// `None` when the device was made without `VK_KHR_push_descriptor`.
    /// Making the ash loader resolves its functions through
    /// `vkGetDeviceProcAddr`, so callers on a hot path must not make one per
    /// call.
    pub fn push_descriptor_fn(&self) -> Option<&ash::khr::push_descriptor::DeviceFn> {
        if !self.inner.features.push_descriptor {
            return None;
        }
        Some(self.inner.push_descriptor.get_or_init(|| {
            let loader = ash::khr::push_descriptor::Device::new(
                self.inner.instance.raw(),
                &self.inner.device,
            );
            loader.fp().clone()
        }))
    }

    pub fn submit_failure(&self) -> Option<vk::Result> {
        self.inner.submit_failure.get().copied()
    }

    fn submit_error(&self, error: vk::Result) -> anyhow::Error {
        let _ = self.inner.submit_failure.set(error);
        tracing::error!(?error, "Vulkan queue submission failed");
        anyhow::anyhow!("submitting to the queue: {error}")
    }

    /// Submits command buffers to a queue.
    ///
    /// Timelines wait and signal as described; binary semaphores are for
    /// the swapchain's acquire and present.
    pub fn submit(
        &self,
        queue: &Queue,
        waits: &[SemaphoreWait],
        signals: &[SemaphoreSignal],
        binary_waits: &[vk::Semaphore],
        binary_signals: &[vk::Semaphore],
        commands: &[vk::CommandBuffer],
    ) -> Result<()> {
        // The common case: no semaphores at all. The submit info borrows the
        // caller's slices, so nothing is copied.
        if waits.is_empty()
            && signals.is_empty()
            && binary_waits.is_empty()
            && binary_signals.is_empty()
        {
            return self.submit_commands(queue, commands, vk::Fence::null());
        }

        // Otherwise fill the queue's scratch vectors, reusing their
        // allocations from the last submit.
        let mut guard = queue.lock();
        let scratch = &mut *guard;
        scratch.wait_semaphores.clear();
        scratch.wait_semaphores.reserve(waits.len() + binary_waits.len());
        scratch
            .wait_semaphores
            .extend(waits.iter().map(|wait| wait.semaphore));
        scratch
            .wait_semaphores
            .extend(binary_waits.iter().copied());
        scratch.wait_values.clear();
        scratch.wait_values.extend(waits.iter().map(|wait| wait.value));
        scratch
            .wait_values
            .extend(std::iter::repeat_n(0, binary_waits.len()));
        scratch.wait_stages.clear();
        scratch.wait_stages.extend(waits.iter().map(|wait| wait.stage));
        scratch.wait_stages.extend(std::iter::repeat_n(
            vk::PipelineStageFlags::ALL_COMMANDS,
            binary_waits.len(),
        ));
        scratch.signal_semaphores.clear();
        scratch
            .signal_semaphores
            .reserve(signals.len() + binary_signals.len());
        scratch
            .signal_semaphores
            .extend(signals.iter().map(|signal| signal.semaphore));
        scratch
            .signal_semaphores
            .extend(binary_signals.iter().copied());
        scratch.signal_values.clear();
        scratch
            .signal_values
            .extend(signals.iter().map(|signal| signal.value));
        scratch
            .signal_values
            .extend(std::iter::repeat_n(0, binary_signals.len()));
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&scratch.wait_values)
            .signal_semaphore_values(&scratch.signal_values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&scratch.wait_semaphores)
            .wait_dst_stage_mask(&scratch.wait_stages)
            .command_buffers(commands)
            .signal_semaphores(&scratch.signal_semaphores);
        // The timeline values are only meaningful when a timeline
        // semaphore takes part; with binary semaphores alone the values
        // slice would be empty anyway, so chain it only when needed.
        let result = if waits.is_empty() && signals.is_empty() {
            // SAFETY: the submit info borrows the scratch vectors, which
            // outlive the call, and the queue is locked.
            unsafe {
                self.inner
                    .device
                    .queue_submit(queue.handle, &[submit], vk::Fence::null())
            }
        } else {
            let submit = submit.push_next(&mut timeline_info);
            // SAFETY: as above.
            unsafe {
                self.inner
                    .device
                    .queue_submit(queue.handle, &[submit], vk::Fence::null())
            }
        };
        result.map_err(|error| self.submit_error(error))
    }

    pub(crate) fn submit_commands(
        &self,
        queue: &Queue,
        commands: &[vk::CommandBuffer],
        fence: vk::Fence,
    ) -> Result<()> {
        let submit = vk::SubmitInfo::default().command_buffers(commands);
        let _guard = queue.lock();
        // SAFETY: the command buffers and optional fence belong to this device, and the queue is locked.
        unsafe { self.inner.device.queue_submit(queue.handle, &[submit], fence) }
            .map_err(|error| self.submit_error(error))
    }

    /// Waits until the queue has no work.
    pub fn queue_wait_idle(&self, queue: &Queue) -> Result<()> {
        let _guard = queue.lock();
        // SAFETY: the queue belongs to this device.
        unsafe { self.inner.device.queue_wait_idle(queue.handle) }
            .map_err(|error| anyhow::anyhow!("waiting for the queue: {error}"))
    }

    /// Gives the device debug name `object`, when validation can show it.
    pub fn name(&self, object: impl vk::Handle, text: impl FnOnce() -> String) {
        if !self.inner.instance.validation() {
            return;
        }
        let text = text();
        let text = std::ffi::CString::new(text).unwrap_or_default();
        let name = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(object)
            .object_name(text.as_c_str());
        // SAFETY: the device is alive, and with validation on the instance
        // enabled VK_EXT_debug_utils. The name string lives until the call
        // returns.
        unsafe {
            let loader =
                ash::ext::debug_utils::Device::new(self.inner.instance.raw(), &self.inner.device);
            let _ = loader.set_debug_utils_object_name(&name);
        }
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("adapter", &self.inner.adapter.name)
            .field("features", &self.inner.features)
            .finish()
    }
}

/// A timeline semaphore wait for a submission.
#[derive(Clone, Copy, Debug)]
pub struct SemaphoreWait {
    pub semaphore: vk::Semaphore,
    pub value: u64,
    pub stage: vk::PipelineStageFlags,
}

/// A timeline semaphore signal for a submission.
#[derive(Clone, Copy, Debug)]
pub struct SemaphoreSignal {
    pub semaphore: vk::Semaphore,
    pub value: u64,
}

impl QueueFamilyInfo {
    fn family_index(&self) -> u32 {
        self.index
    }
}

fn device_name(properties: &vk::PhysicalDeviceProperties) -> String {
    properties
        .device_name_as_c_str()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|_| format!("device {:04x}", properties.device_id))
}

/// Higher is better.
fn score_device(properties: &vk::PhysicalDeviceProperties, prefer_nvidia: bool) -> u64 {
    let mut score = 0u64;
    if prefer_nvidia && properties.vendor_id == VENDOR_NVIDIA {
        score += 10_000;
    }
    score += match properties.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 1_000,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 100,
        _ => 0,
    };
    // More memory is better; 1 point per 64 MiB.
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_comes_first_when_preferred() {
        let mut properties = vk::PhysicalDeviceProperties::default();
        properties.vendor_id = VENDOR_AMD;
        properties.device_type = vk::PhysicalDeviceType::DISCRETE_GPU;
        let amd = score_device(&properties, true);
        properties.vendor_id = VENDOR_NVIDIA;
        let nvidia = score_device(&properties, true);
        assert!(nvidia > amd);
        // Without the preference a discrete AMD is as good as NVIDIA.
        assert_eq!(score_device(&properties, false), amd);
    }

    #[test]
    fn extension_names_survive_a_round_trip() {
        let name: &'static CStr = vk::EXT_DESCRIPTOR_BUFFER_NAME;
        assert_eq!(name.to_string_lossy(), "VK_EXT_descriptor_buffer");
        let _: *const c_char = name.as_ptr();
    }
}
