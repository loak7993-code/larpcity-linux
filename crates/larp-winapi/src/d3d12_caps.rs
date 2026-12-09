//! `ID3D12Device::CheckFeatureSupport` over the host Vulkan device.
//!
//! D3D12 code asks the device what it can do; larp-gpu asks before it will
//! make a host device at all (`D3D12_OPTIONS12.EnhancedBarriersSupported`,
//! `D3D12_OPTIONS3.BarycentricsSupported`, mesh shaders at shader model
//! 6.6). The answers here are the Vulkan device's: what the driver reports
//! (`VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR.fragmentShaderBarycentric`,
//! `VkPhysicalDeviceMeshShaderFeaturesEXT.meshShader`, the subgroup
//! properties) and what this facade itself implements, with everything it
//! does not implement reported as unsupported rather than invented.
//!
//! Each answer is written into the caller's struct after zeroing the
//! caller's buffer, and only when the buffer is at least the struct's size:
//! D3D12 returns `E_INVALIDARG` for a feature it does not know or a buffer
//! too small for its struct, and so does this.
//!
//! The D3D12 structs of the features larp-gpu asks that the vendored type
//! file does not carry (architecture, feature levels, root signature,
//! queue priority, GPU virtual addresses) are defined here.

#![allow(non_snake_case, non_upper_case_globals)]

use std::ffi::c_void;

use ash::vk;
use larp_vk::device::Device;

use crate::Win32::Foundation::{BOOL, E_INVALIDARG};
use crate::Win32::Graphics::Direct3D::*;
use crate::Win32::Graphics::Direct3D12::*;
use crate::Win32::Graphics::Dxgi::Common::*;
use crate::core::{Error, Result};

use super::d3d12_format;

/// `D3D12_FEATURE_ARCHITECTURE`: the device's node, tile-based rendering
/// and unified memory.
pub const D3D12_FEATURE_ARCHITECTURE: D3D12_FEATURE = D3D12_FEATURE(1i32);
/// `D3D12_FEATURE_FEATURE_LEVELS`: which of the levels asked for the device
/// supports.
pub const D3D12_FEATURE_FEATURE_LEVELS: D3D12_FEATURE = D3D12_FEATURE(2i32);
/// `D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT`: how many GPU virtual
/// address bits a resource and a process have.
pub const D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: D3D12_FEATURE = D3D12_FEATURE(6i32);
/// `D3D12_FEATURE_ROOT_SIGNATURE`: the highest root signature version.
pub const D3D12_FEATURE_ROOT_SIGNATURE: D3D12_FEATURE = D3D12_FEATURE(12i32);
/// `D3D12_FEATURE_ARCHITECTURE1`: as [`D3D12_FEATURE_ARCHITECTURE`], with
/// the isolated MMU.
pub const D3D12_FEATURE_ARCHITECTURE1: D3D12_FEATURE = D3D12_FEATURE(16i32);
/// `D3D12_FEATURE_COMMAND_QUEUE_PRIORITY`: whether a queue type takes a
/// priority.
pub const D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: D3D12_FEATURE = D3D12_FEATURE(20i32);

/// `D3D12_FEATURE_DATA_ARCHITECTURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE {
    pub NodeIndex: u32,
    pub TileBasedRenderer: BOOL,
    pub UMA: BOOL,
    pub CacheCoherentUMA: BOOL,
}

/// `D3D12_FEATURE_DATA_ARCHITECTURE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE1 {
    pub NodeIndex: u32,
    pub TileBasedRenderer: BOOL,
    pub UMA: BOOL,
    pub CacheCoherentUMA: BOOL,
    pub IsolatedMMU: BOOL,
}

/// `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3D12_FEATURE_DATA_FEATURE_LEVELS {
    pub NumFeatureLevels: u32,
    pub pFeatureLevelsRequested: *const D3D_FEATURE_LEVEL,
    pub MaxSupportedFeatureLevel: D3D_FEATURE_LEVEL,
}

impl Default for D3D12_FEATURE_DATA_FEATURE_LEVELS {
    fn default() -> Self {
        // SAFETY: every field is a plain value or a null pointer.
        unsafe { core::mem::zeroed() }
    }
}

/// `D3D12_FEATURE_DATA_ROOT_SIGNATURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_FEATURE_DATA_ROOT_SIGNATURE {
    pub HighestVersion: D3D_ROOT_SIGNATURE_VERSION,
}

/// `D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY {
    pub CommandListType: D3D12_COMMAND_LIST_TYPE,
    pub Priority: u32,
    pub PriorityForTypeIsSupported: BOOL,
}

/// `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT {
    pub MaxGPUVirtualAddressBitsPerResource: u32,
    pub MaxGPUVirtualAddressBitsPerProcess: u32,
}

/// The GPU virtual address bits a resource and a process get: D3D12's
/// minimum for a 12.x device, which every Vulkan allocation here fits in.
const GPU_VA_BITS_PER_RESOURCE: u32 = 40;
const GPU_VA_BITS_PER_PROCESS: u32 = 47;

/// What the host Vulkan device supports, as D3D12 names it.
///
/// [`Caps::of`] queries the driver once; [`check`] formats the same values
/// into the D3D12 structs. The facade's own gaps (no rasterizer ordered
/// views, no sampler feedback, no sparse binding, no relaxed format
/// casting) are reported unsupported.
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    /// `D3D12_OPTIONS12.EnhancedBarriersSupported`: this facade implements
    /// the enhanced barrier groups (`super::d3d12_barrier`).
    pub enhanced_barriers: bool,
    /// `D3D12_OPTIONS12.RelaxedFormatCastingSupported`: views outside a
    /// format's family are not made.
    pub relaxed_format_casting: bool,
    /// `D3D12_OPTIONS3.BarycentricsSupported`: the driver reports
    /// `fragmentShaderBarycentric`.
    pub barycentrics: bool,
    /// `D3D12_OPTIONS7.MeshShaderTier == TIER_1`: the driver reports
    /// `VK_EXT_mesh_shader`'s `meshShader`.
    pub mesh_shaders: bool,
    /// `D3D12_OPTIONS5.RaytracingTier`: 1.1 when the host ray-tracing layer
    /// is up (it is not yet, so 1.0 today).
    pub ray_tracing: i32,
    pub subgroup_size: u32,
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub max_compute_workgroup_entries: u32,
    pub shader_float64: bool,
    pub shader_int64: bool,
    pub logic_op: bool,
    pub depth_bounds: bool,
    pub view_instancing: bool,
    /// The device type is integrated (one memory the CPU and GPU share).
    pub uma: bool,
}

impl Caps {
    /// Reads the device's features once.
    pub fn of(device: &Device) -> Caps {
        let physical = device.physical();
        let instance = device.instance().raw();

        // SAFETY: the instance and physical device are alive; each query
        // writes a struct of its own size.
        let core = unsafe {
            let mut features = vk::PhysicalDeviceFeatures2::default();
            instance.get_physical_device_features2(physical, &mut features);
            features.features
        };

        // SAFETY: as above. Each extension struct is legal to query whether
        // or not the extension is enabled on the device.
        let barycentrics = unsafe {
            let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut bary);
            instance.get_physical_device_features2(physical, &mut features);
            bary.fragment_shader_barycentric == vk::TRUE
        };
        // SAFETY: as above.
        let mesh_shaders = unsafe {
            let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh);
            instance.get_physical_device_features2(physical, &mut features);
            mesh.mesh_shader == vk::TRUE
        };

        // SAFETY: as above.
        let (subgroup_size, workgroup_entries) = {
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            // SAFETY: the instance and physical device are alive; the chain
            // points at `subgroup`, which outlives the call.
            let limits = unsafe {
                let mut properties =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
                instance.get_physical_device_properties2(physical, &mut properties);
                properties.properties.limits
            };
            (
                if subgroup.subgroup_size > 0 {
                    subgroup.subgroup_size
                } else {
                    1
                },
                limits.max_compute_work_group_invocations,
            )
        };
        // The size range, when the driver controls the subgroup size at all;
        // otherwise the one size it reports.
        // SAFETY: as above.
        let (subgroup_min, subgroup_max) = unsafe {
            let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut control);
            instance.get_physical_device_properties2(physical, &mut properties);
            let (min, max) = (control.min_subgroup_size, control.max_subgroup_size);
            if min != 0 && max >= min {
                (min, max)
            } else {
                (subgroup_size, subgroup_size)
            }
        };

        Caps {
            enhanced_barriers: true,
            relaxed_format_casting: false,
            barycentrics,
            mesh_shaders,
            // Host ray tracing is not implemented in `larp-vk` yet
            // (`Features::ray_tracing` is never set), so the tier is 1.0:
            // larp-gpu warns that host ray tracing stays off and runs on.
            ray_tracing: if device.features().ray_tracing {
                D3D12_RAYTRACING_TIER_1_1.0
            } else {
                D3D12_RAYTRACING_TIER_1_0.0
            },
            subgroup_size,
            subgroup_min,
            subgroup_max,
            max_compute_workgroup_entries: workgroup_entries,
            shader_float64: core.shader_float64 == vk::TRUE,
            shader_int64: core.shader_int64 == vk::TRUE,
            logic_op: core.logic_op == vk::TRUE,
            depth_bounds: core.depth_bounds == vk::TRUE,
            view_instancing: true,
            uma: device.adapter().device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        }
    }
}

/// Answers one `CheckFeatureSupport` call from the host device.
///
/// # Safety
/// `pfeaturesupportdata`, when not null, must point to `featuresupportdatasize`
/// writable bytes.
pub unsafe fn check(
    device: &Device,
    feature: D3D12_FEATURE,
    pfeaturesupportdata: *mut c_void,
    featuresupportdatasize: u32,
) -> Result<()> {
    if pfeaturesupportdata.is_null() {
        return Err(Error::from_hresult(E_INVALIDARG));
    }

    // Every known feature's struct, so the size is checked the way D3D12
    // checks it: a buffer shorter than the struct it names is E_INVALIDARG.
    let needed = match feature {
        D3D12_FEATURE_D3D12_OPTIONS => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>(),
        D3D12_FEATURE_D3D12_OPTIONS1 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>(),
        D3D12_FEATURE_D3D12_OPTIONS2 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>(),
        D3D12_FEATURE_D3D12_OPTIONS3 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>(),
        D3D12_FEATURE_D3D12_OPTIONS5 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>(),
        D3D12_FEATURE_D3D12_OPTIONS7 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>(),
        D3D12_FEATURE_D3D12_OPTIONS8 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>(),
        D3D12_FEATURE_D3D12_OPTIONS12 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>(),
        D3D12_FEATURE_D3D12_OPTIONS16 => size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>(),
        D3D12_FEATURE_SHADER_MODEL => size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>(),
        D3D12_FEATURE_FORMAT_SUPPORT => size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>(),
        D3D12_FEATURE_FORMAT_INFO => size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>(),
        D3D12_FEATURE_ARCHITECTURE => size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>(),
        D3D12_FEATURE_ARCHITECTURE1 => size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>(),
        D3D12_FEATURE_FEATURE_LEVELS => size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>(),
        D3D12_FEATURE_ROOT_SIGNATURE => size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>(),
        D3D12_FEATURE_COMMAND_QUEUE_PRIORITY => {
            size_of::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>()
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => {
            size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>()
        }
        _ => return Err(Error::from_hresult(E_INVALIDARG)),
    };
    if (featuresupportdatasize as usize) < needed {
        return Err(Error::from_hresult(E_INVALIDARG));
    }

    let caps = Caps::of(device);

    /// Zeroes the caller's buffer and writes `$value` into it as `$ty`.
    macro_rules! store {
        ($ty:ty, $value:expr) => {{
            // SAFETY: the size was checked above and the caller's buffer is
            // writable for that many bytes.
            unsafe {
                std::ptr::write_bytes(
                    pfeaturesupportdata.cast::<u8>(),
                    0,
                    featuresupportdatasize as usize,
                );
                pfeaturesupportdata.cast::<$ty>().write($value);
            }
        }};
    }

    /// As `store!`, then succeeds.
    macro_rules! answer {
        ($ty:ty, $value:expr) => {{
            store!($ty, $value);
            return Ok(());
        }};
    }

    match feature {
        D3D12_FEATURE_D3D12_OPTIONS => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS,
            D3D12_FEATURE_DATA_D3D12_OPTIONS {
                DoublePrecisionFloatShaderOps: BOOL::from(caps.shader_float64),
                OutputMergerLogicOp: BOOL::from(caps.logic_op),
                MinPrecisionSupport: D3D12_SHADER_MIN_PRECISION_SUPPORT(0),
                // Placed resources and aliasing barriers exist; tiles are not
                // bound (CreateReservedResource is E_NOTIMPL, which callers
                // fall back from by making the buffer whole).
                TiledResourcesTier: D3D12_TILED_RESOURCES_TIER(3),
                ResourceBindingTier: D3D12_RESOURCE_BINDING_TIER(3),
                PSSpecifiedStencilRefSupported: BOOL::from(false),
                // Vulkan storage images cover the R32 formats the shaders
                // load and store in.
                TypedUAVLoadAdditionalFormats: BOOL::from(true),
                ROVsSupported: BOOL::from(false),
                ConservativeRasterizationTier: D3D12_CONSERVATIVE_RASTERIZATION_TIER(0),
                MaxGPUVirtualAddressBitsPerResource: GPU_VA_BITS_PER_RESOURCE,
                StandardSwizzle64KBSupported: BOOL::from(false),
                CrossNodeSharingTier: D3D12_CROSS_NODE_SHARING_TIER(0),
                CrossAdapterRowMajorTextureSupported: BOOL::from(false),
                // Vulkan reads a view's array index in any stage that can
                // see it: no geometry-shader emulation.
                VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation:
                    BOOL::from(true),
                ResourceHeapTier: D3D12_RESOURCE_HEAP_TIER_2,
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS1 => {
            let min = caps.subgroup_min.max(1);
            let max = caps.subgroup_max.max(min);
            answer!(
                D3D12_FEATURE_DATA_D3D12_OPTIONS1,
                D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                    WaveOps: BOOL::from(true),
                    WaveLaneCountMin: min,
                    WaveLaneCountMax: max,
                    TotalLaneCount: max.saturating_mul(caps.max_compute_workgroup_entries),
                    ExpandedComputeResourceStates: BOOL::from(true),
                    Int64ShaderOps: BOOL::from(caps.shader_int64),
                }
            )
        }
        D3D12_FEATURE_D3D12_OPTIONS2 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS2,
            D3D12_FEATURE_DATA_D3D12_OPTIONS2 {
                DepthBoundsTestSupported: BOOL::from(caps.depth_bounds),
                ProgrammableSamplePositionsTier: D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER(0),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS3 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS3,
            D3D12_FEATURE_DATA_D3D12_OPTIONS3 {
                // The transfer queue's timestamps are the Vulkan transfer
                // queue's; nothing here guarantees valid bits.
                CopyQueueTimestampQueriesSupported: BOOL::from(false),
                CastingFullyTypedFormatSupported: BOOL::from(true),
                // `WriteBufferImmediate` is not implemented by the facade.
                WriteBufferImmediateSupportFlags: D3D12_COMMAND_LIST_SUPPORT_FLAGS(0),
                ViewInstancingTier: if caps.view_instancing {
                    D3D12_VIEW_INSTANCING_TIER(1)
                } else {
                    D3D12_VIEW_INSTANCING_TIER(0)
                },
                BarycentricsSupported: BOOL::from(caps.barycentrics),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS5 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS5,
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
                SRVOnlyTiledResourceTier3: BOOL::from(false),
                RenderPassesTier: D3D12_RENDER_PASS_TIER(0),
                RaytracingTier: D3D12_RAYTRACING_TIER(caps.ray_tracing),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS7 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
                MeshShaderTier: if caps.mesh_shaders {
                    D3D12_MESH_SHADER_TIER(10)
                } else {
                    D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                },
                SamplerFeedbackTier: D3D12_SAMPLER_FEEDBACK_TIER(0),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS8 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS8,
            D3D12_FEATURE_DATA_D3D12_OPTIONS8 {
                // Vulkan block-compressed images must start at a whole block.
                UnalignedBlockTexturesSupported: BOOL::from(false),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS12 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS12,
            D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
                MSPrimitivesPipelineStatisticIncludesCulledPrimitives: D3D12_TRI_STATE(1),
                EnhancedBarriersSupported: BOOL::from(caps.enhanced_barriers),
                RelaxedFormatCastingSupported: BOOL::from(caps.relaxed_format_casting),
            }
        ),
        D3D12_FEATURE_D3D12_OPTIONS16 => answer!(
            D3D12_FEATURE_DATA_D3D12_OPTIONS16,
            D3D12_FEATURE_DATA_D3D12_OPTIONS16 {
                DynamicDepthBiasSupported: BOOL::from(false),
                GPUUploadHeapSupported: BOOL::from(false),
            }
        ),
        D3D12_FEATURE_SHADER_MODEL => {
            // The requested model is the answer when this device supports
            // it; a model newer than the newest known is E_INVALIDARG.
            // SAFETY: the buffer is at least this struct (checked above).
            let requested = unsafe {
                (*pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_SHADER_MODEL>()).HighestShaderModel
            };
            let newest = D3D_SHADER_MODEL_6_6;
            let highest = if requested.0 <= newest.0 {
                requested
            } else {
                newest
            };
            store!(
                D3D12_FEATURE_DATA_SHADER_MODEL,
                D3D12_FEATURE_DATA_SHADER_MODEL {
                    HighestShaderModel: highest
                }
            );
            if requested.0 > newest.0 {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            Ok(())
        }
        D3D12_FEATURE_FORMAT_SUPPORT => {
            // SAFETY: the buffer is at least this struct (checked above).
            let format = unsafe {
                (*pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>()).Format
            };
            answer!(
                D3D12_FEATURE_DATA_FORMAT_SUPPORT,
                format_support(device, format)
            )
        }
        D3D12_FEATURE_FORMAT_INFO => {
            // SAFETY: the buffer is at least this struct (checked above).
            let format =
                unsafe { (*pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_FORMAT_INFO>()).Format };
            let planes = if d3d12_format::is_depth(format) && d3d12_format::has_stencil(format) {
                2
            } else {
                1
            };
            answer!(
                D3D12_FEATURE_DATA_FORMAT_INFO,
                D3D12_FEATURE_DATA_FORMAT_INFO {
                    Format: format,
                    PlaneCount: planes,
                }
            )
        }
        D3D12_FEATURE_ARCHITECTURE => answer!(
            D3D12_FEATURE_DATA_ARCHITECTURE,
            D3D12_FEATURE_DATA_ARCHITECTURE {
                NodeIndex: 0,
                TileBasedRenderer: BOOL::from(false),
                UMA: BOOL::from(caps.uma),
                CacheCoherentUMA: BOOL::from(caps.uma),
            }
        ),
        D3D12_FEATURE_ARCHITECTURE1 => answer!(
            D3D12_FEATURE_DATA_ARCHITECTURE1,
            D3D12_FEATURE_DATA_ARCHITECTURE1 {
                NodeIndex: 0,
                TileBasedRenderer: BOOL::from(false),
                UMA: BOOL::from(caps.uma),
                CacheCoherentUMA: BOOL::from(caps.uma),
                IsolatedMMU: BOOL::from(!caps.uma),
            }
        ),
        D3D12_FEATURE_FEATURE_LEVELS => {
            // SAFETY: the buffer is at least this struct (checked above).
            let asked = unsafe { *pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() };
            let Some(highest) = highest_feature_level(asked) else {
                return Err(Error::from_hresult(E_INVALIDARG));
            };
            answer!(
                D3D12_FEATURE_DATA_FEATURE_LEVELS,
                D3D12_FEATURE_DATA_FEATURE_LEVELS {
                    NumFeatureLevels: asked.NumFeatureLevels,
                    pFeatureLevelsRequested: asked.pFeatureLevelsRequested,
                    MaxSupportedFeatureLevel: highest,
                }
            )
        }
        D3D12_FEATURE_ROOT_SIGNATURE => {
            // SAFETY: the buffer is at least this struct (checked above).
            let requested = unsafe {
                (*pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>()).HighestVersion
            };
            let highest = if requested.0 <= D3D_ROOT_SIGNATURE_VERSION_1.0 {
                D3D_ROOT_SIGNATURE_VERSION_1
            } else {
                D3D_ROOT_SIGNATURE_VERSION_1_1
            };
            store!(
                D3D12_FEATURE_DATA_ROOT_SIGNATURE,
                D3D12_FEATURE_DATA_ROOT_SIGNATURE {
                    HighestVersion: highest
                }
            );
            if requested.0 > D3D_ROOT_SIGNATURE_VERSION_1_1.0 {
                // The answer is the newest known, but the request is an
                // error, as D3D12's is.
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            Ok(())
        }
        D3D12_FEATURE_COMMAND_QUEUE_PRIORITY => {
            // SAFETY: the buffer is at least this struct (checked above).
            let asked = unsafe {
                (*pfeaturesupportdata.cast::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>())
                    .CommandListType
            };
            // One queue per family, at the family's own priority: no
            // priority levels are handed out.
            answer!(
                D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY,
                D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY {
                    CommandListType: asked,
                    Priority: 0,
                    PriorityForTypeIsSupported: BOOL::from(false),
                }
            )
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => answer!(
            D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT,
            D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT {
                MaxGPUVirtualAddressBitsPerResource: GPU_VA_BITS_PER_RESOURCE,
                MaxGPUVirtualAddressBitsPerProcess: GPU_VA_BITS_PER_PROCESS,
            }
        ),
        _ => Err(Error::from_hresult(E_INVALIDARG)),
    }
}

/// The highest of the levels asked for that this device supports (12.0 and
/// below), or `None` when none of them is.
fn highest_feature_level(levels: D3D12_FEATURE_DATA_FEATURE_LEVELS) -> Option<D3D_FEATURE_LEVEL> {
    if levels.pFeatureLevelsRequested.is_null() || levels.NumFeatureLevels == 0 {
        return None;
    }
    // SAFETY: the caller passes that many levels and owns them.
    let asked = unsafe {
        std::slice::from_raw_parts(
            levels.pFeatureLevelsRequested,
            levels.NumFeatureLevels as usize,
        )
    };
    asked
        .iter()
        .copied()
        .filter(|level| level.0 <= D3D_FEATURE_LEVEL_12_0.0)
        .max_by_key(|level| level.0)
}

// `D3D12_FORMAT_SUPPORT1` bits the vendored type file does not carry.
const S1_BUFFER: i32 = 0x1;
const S1_IA_VERTEX_BUFFER: i32 = 0x2;
const S1_IA_INDEX_BUFFER: i32 = 0x4;
const S1_TEXTURE2D: i32 = 0x20;
const S1_TEXTURECUBE: i32 = 0x80;
const S1_SHADER_LOAD: i32 = 0x100;
const S1_SHADER_SAMPLE: i32 = 0x200;
const S1_SHADER_SAMPLE_COMPARISON: i32 = 0x400;
const S1_MIP: i32 = 0x1000;
const S1_RENDER_TARGET: i32 = 0x4000;
const S1_BLENDABLE: i32 = 0x8000;
const S1_DEPTH_STENCIL: i32 = 0x1_0000;
const S1_MULTISAMPLE_RESOLVE: i32 = 0x4_0000;
const S1_CAST_WITHIN_BIT_LAYOUT: i32 = 0x10_0000;
const S1_MULTISAMPLE_RENDERTARGET: i32 = 0x20_0000;
const S1_MULTISAMPLE_LOAD: i32 = 0x40_0000;
const S1_SHADER_GATHER: i32 = 0x80_0000;
const S1_TYPED_UNORDERED_ACCESS_VIEW: i32 = 0x200_0000;
const S1_SHADER_GATHER_COMPARISON: i32 = 0x400_0000;

// `D3D12_FORMAT_SUPPORT2` bits.
const S2_UAV_ATOMIC_ADD: i32 = 0x1;
const S2_UAV_ATOMIC_BITWISE_OPS: i32 = 0x2;
const S2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE: i32 = 0x4;
const S2_UAV_ATOMIC_EXCHANGE: i32 = 0x8;
const S2_UAV_ATOMIC_SIGNED_MIN_OR_MAX: i32 = 0x10;
const S2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX: i32 = 0x20;
const S2_UAV_TYPED_LOAD: i32 = 0x40;
const S2_UAV_TYPED_STORE: i32 = 0x80;

/// A format's D3D12 support bits, from the Vulkan format properties.
fn format_support(device: &Device, format: DXGI_FORMAT) -> D3D12_FEATURE_DATA_FORMAT_SUPPORT {
    let vk_format = d3d12_format::vk_format(format);
    // SAFETY: the instance and physical device are alive.
    let properties = unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_format_properties(device.physical(), vk_format)
    };
    let optimal = properties.optimal_tiling_features;
    let linear = properties.linear_tiling_features;
    let buffer_features = properties.buffer_features;
    let sampled = optimal.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        || linear.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE);
    let storage = optimal.contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
    let color = optimal.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let depth_stencil = optimal.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        || d3d12_format::is_depth(format);
    // A typed UAV needs either a storage image (textures) or a storage
    // texel buffer (buffers): Vulkan reports them separately.
    let typed_uav =
        storage || buffer_features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER);
    let atoms = optimal.contains(vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC);

    let mut support1 = 0;
    if buffer_features.intersects(
        vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER | vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
    ) {
        support1 |= S1_BUFFER;
    }
    if buffer_features.contains(vk::FormatFeatureFlags::VERTEX_BUFFER) {
        support1 |= S1_IA_VERTEX_BUFFER;
    }
    if matches!(format.0, 57 | 42) {
        // R16_UINT and R32_UINT: the index formats.
        support1 |= S1_IA_INDEX_BUFFER;
    }
    if sampled {
        support1 |= S1_TEXTURE2D
            | S1_TEXTURECUBE
            | S1_SHADER_LOAD
            | S1_SHADER_SAMPLE
            | S1_MIP
            | S1_SHADER_GATHER;
        if d3d12_format::is_depth(format) {
            support1 |= S1_SHADER_SAMPLE_COMPARISON | S1_SHADER_GATHER_COMPARISON;
        }
    }
    if color {
        support1 |= S1_RENDER_TARGET
            | S1_MULTISAMPLE_RESOLVE
            | S1_MULTISAMPLE_RENDERTARGET
            | S1_MULTISAMPLE_LOAD;
        if !is_integer(format) {
            support1 |= S1_BLENDABLE;
        }
    }
    if depth_stencil {
        support1 |= S1_DEPTH_STENCIL | S1_MULTISAMPLE_LOAD;
    }
    support1 |= S1_CAST_WITHIN_BIT_LAYOUT;
    if typed_uav {
        support1 |= S1_TYPED_UNORDERED_ACCESS_VIEW;
    }

    let mut support2 = 0;
    if typed_uav {
        support2 |= S2_UAV_TYPED_LOAD | S2_UAV_TYPED_STORE;
        if atoms {
            support2 |= S2_UAV_ATOMIC_ADD
                | S2_UAV_ATOMIC_BITWISE_OPS
                | S2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE
                | S2_UAV_ATOMIC_EXCHANGE
                | S2_UAV_ATOMIC_SIGNED_MIN_OR_MAX
                | S2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
        }
    }

    D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        Support1: D3D12_FORMAT_SUPPORT1(support1),
        Support2: D3D12_FORMAT_SUPPORT2(support2),
    }
}

/// Whether the DXGI format's components are integers (no blending, no
/// filtering): its `_UINT` and `_SINT` forms.
fn is_integer(format: DXGI_FORMAT) -> bool {
    // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2, R8G8B8A8,
    // R16G16, R32, R8G8, R16 and R8 in their UINT/SINT forms.
    matches!(
        format.0,
        3 | 4
            | 7
            | 8
            | 12
            | 14
            | 17
            | 18
            | 25
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
    )
}
