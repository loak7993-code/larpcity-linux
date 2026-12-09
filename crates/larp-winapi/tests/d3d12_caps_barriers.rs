//! The host device's D3D12 feature answers and its enhanced barriers,
//! exercised on the real Vulkan GPU.
//!
//! `CheckFeatureSupport` must say what larp-gpu needs to make a host device
//! (`D3D12_OPTIONS12.EnhancedBarriersSupported`, `D3D12_OPTIONS3.BarycentricsSupported`,
//! mesh shaders at shader model 6.6), and `ID3D12GraphicsCommandList7::Barrier`
//! must record real barriers: a clear between two texture barriers reads
//! back, and the legacy `ResourceBarrier` after them starts from the layout
//! the enhanced barrier left. The tests skip when there is no Vulkan device.

// D3D12's methods are `unsafe fn` in the `windows` crate; this facade's are
// safe Rust, so the same calls need no `unsafe` here.
#![allow(unused_unsafe)]

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::null_mut;

use ash::vk;
use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

/// `D3D12_BARRIER_SYNC_RENDER_TARGET`.
const SYNC_RENDER_TARGET: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(0x40);
/// `D3D12_BARRIER_ACCESS_RENDER_TARGET`.
const ACCESS_RENDER_TARGET: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(0x8);
/// `D3D12_BARRIER_ACCESS_NO_ACCESS`.
const ACCESS_NO_ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(-2147483648);
/// `D3D12_BARRIER_LAYOUT_RENDER_TARGET`.
const LAYOUT_RENDER_TARGET: D3D12_BARRIER_LAYOUT = D3D12_BARRIER_LAYOUT(2);

/// A device on the GPU that answers, or `None` to skip the test.
fn test_device() -> Option<ID3D12Device> {
    match ID3D12Device::new() {
        Ok(device) => Some(device),
        Err(_) => {
            eprintln!("skipping: no Vulkan device");
            None
        }
    }
}

/// The driver's `fragmentShaderBarycentric` and `meshShader` features, the
/// same queries `CheckFeatureSupport` answers from.
fn driver_features(device: &ID3D12Device) -> (bool, bool) {
    let vulkan = device.vulkan().expect("a Vulkan device");
    let physical = vulkan.physical();
    let instance = vulkan.instance().raw();
    // SAFETY: the instance and physical device are alive.
    unsafe {
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut bary);
        instance.get_physical_device_features2(physical, &mut features);

        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh);
        instance.get_physical_device_features2(physical, &mut features);

        (
            bary.fragment_shader_barycentric == vk::TRUE,
            mesh.mesh_shader == vk::TRUE,
        )
    }
}

fn check<T: Copy>(device: &ID3D12Device, feature: D3D12_FEATURE, value: &mut T) -> Result<(), ()> {
    // SAFETY: `value` is a D3D12 feature struct of its own size.
    unsafe {
        device
            .CheckFeatureSupport(feature, (value as *mut T).cast(), size_of::<T>() as u32)
            .map_err(|_| ())
    }
}

#[test]
fn the_device_reports_the_features_the_host_needs() {
    let Some(device) = test_device() else { return };

    // Enhanced barriers: the host list's `Barrier` records them.
    let mut options12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS12, &mut options12).expect("OPTIONS12");
    assert!(
        options12.EnhancedBarriersSupported.as_bool(),
        "the facade implements enhanced barriers"
    );
    assert!(
        !options12.RelaxedFormatCastingSupported.as_bool(),
        "views outside a format's family are not made, and are reported so"
    );

    // Shader model 6.6: what the title's mesh shaders are translated at.
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    check(&device, D3D12_FEATURE_SHADER_MODEL, &mut model).expect("SHADER_MODEL");
    assert_eq!(model.HighestShaderModel.0, D3D_SHADER_MODEL_6_6.0);
    // A model newer than the newest known is E_INVALIDARG, as D3D12's is.
    let mut newer = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL(0x67),
    };
    assert!(check(&device, D3D12_FEATURE_SHADER_MODEL, &mut newer).is_err());
    // The answer is still the newest known.
    assert_eq!(newer.HighestShaderModel.0, D3D_SHADER_MODEL_6_6.0);

    // Barycentrics and mesh shaders are the driver's answers.
    let (barycentrics, mesh) = driver_features(&device);
    let mut options3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS3, &mut options3).expect("OPTIONS3");
    assert_eq!(
        options3.BarycentricsSupported.as_bool(),
        barycentrics,
        "OPTIONS3.BarycentricsSupported is the driver's fragmentShaderBarycentric ({barycentrics})"
    );
    let mut options7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS7, &mut options7).expect("OPTIONS7");
    let expected = if mesh {
        D3D12_MESH_SHADER_TIER(10)
    } else {
        D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
    };
    assert_eq!(
        options7.MeshShaderTier.0, expected.0,
        "OPTIONS7.MeshShaderTier is the driver's meshShader ({mesh})"
    );

    // The rest of the answers larp-gpu reads.
    let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS1, &mut o1).expect("OPTIONS1");
    assert!(o1.WaveOps.as_bool());
    assert!(o1.WaveLaneCountMin >= 1 && o1.WaveLaneCountMax >= o1.WaveLaneCountMin);
    assert!(o1.TotalLaneCount >= o1.WaveLaneCountMax);

    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS5, &mut o5).expect("OPTIONS5");
    assert!(matches!(
        o5.RaytracingTier.0,
        t if t == D3D12_RAYTRACING_TIER_NOT_SUPPORTED.0
            || t == D3D12_RAYTRACING_TIER_1_0.0
            || t == D3D12_RAYTRACING_TIER_1_1.0
    ));

    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    check(&device, D3D12_FEATURE_D3D12_OPTIONS, &mut o).expect("D3D12_OPTIONS");
    assert_eq!(o.ResourceBindingTier.0, D3D12_RESOURCE_BINDING_TIER(3).0);
    assert_eq!(o.ResourceHeapTier.0, D3D12_RESOURCE_HEAP_TIER_2.0);
    assert_eq!(o.MaxGPUVirtualAddressBitsPerResource, 40);

    // A format's bits come from the Vulkan format properties: an RGBA8
    // target is a render target and a typed UAV; an unknown format is
    // E_INVALIDARG like an unknown feature.
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ..Default::default()
    };
    check(&device, D3D12_FEATURE_FORMAT_SUPPORT, &mut support).expect("FORMAT_SUPPORT");
    assert_eq!(
        support.Format, DXGI_FORMAT_R8G8B8A8_UNORM,
        "the format asked for is kept"
    );
    assert_ne!(
        support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0,
        0,
        "RGBA8 is a render target"
    );
    assert_ne!(
        support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0,
        0,
        "RGBA8 is a typed UAV"
    );
    assert_ne!(
        support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0,
        0,
        "RGBA8 stores through a typed UAV"
    );
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        PlaneCount: 0,
    };
    check(&device, D3D12_FEATURE_FORMAT_INFO, &mut info).expect("FORMAT_INFO");
    assert_eq!(info.PlaneCount, 1);

    // An unknown feature is E_INVALIDARG, not a success that leaves the
    // caller's struct untouched.
    let mut bogus = [0u32; 4];
    assert!(
        check(&device, D3D12_FEATURE(1000), &mut bogus).is_err(),
        "an unknown D3D12_FEATURE is E_INVALIDARG"
    );

    // D3D12CreateDevice's answer: the casts the host makes (a list 7) and
    // the allocator all succeed against the same object.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .expect("a command allocator");
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &allocator,
            None::<&ID3D12PipelineState>,
        )
    }
    .expect("a command list");
    let _list7: ID3D12GraphicsCommandList7 = list.cast().expect("a list 7");
}

fn committed(
    device: &ID3D12Device,
    type_: D3D12_HEAP_TYPE,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a plain resource creation with a valid description.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: type_,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
            .expect("CreateCommittedResource")
    };
    made.expect("a committed resource")
}

fn texture_barrier(
    texture: &ID3D12Resource,
    before: D3D12_BARRIER_LAYOUT,
    after: D3D12_BARRIER_LAYOUT,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> (D3D12_BARRIER_GROUP, D3D12_TEXTURE_BARRIER) {
    let entry = D3D12_TEXTURE_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        LayoutBefore: before,
        LayoutAfter: after,
        pResource: ManuallyDrop::new(Some(texture.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        // The pointer is filled in once the entry is at its final address.
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: std::ptr::null(),
        },
    };
    (group, entry)
}

#[test]
fn an_enhanced_barrier_around_a_clear_reads_the_clear_back() {
    let Some(device) = test_device() else { return };
    let queue: ID3D12CommandQueue = device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue");
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

    let width = 64u32;
    let row_pitch = 256u32;
    let texture = committed(
        &device,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width as u64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (row_pitch * 64) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    let rtv_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            ..Default::default()
        })
    }
    .expect("rtv heap");
    let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
    // SAFETY: a live device and a null description (the resource's format).
    unsafe { device.CreateRenderTargetView(&texture, None, rtv) };

    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .expect("allocator");
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &allocator,
            None::<&ID3D12PipelineState>,
        )
    }
    .expect("list");
    let list7: ID3D12GraphicsCommandList7 = list.cast().expect("list 7");

    let color = [1.0f32, 0.5, 0.25, 1.0];

    // COMMON -> RENDER_TARGET, the clear, RENDER_TARGET -> COMMON: the two
    // enhanced barriers the title records around a pass.
    let (mut group, entry) = texture_barrier(
        &texture,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_SYNC_NONE,
        SYNC_RENDER_TARGET,
        ACCESS_NO_ACCESS,
        ACCESS_RENDER_TARGET,
    );
    group.Anonymous = D3D12_BARRIER_GROUP_0 {
        pTextureBarriers: &entry,
    };
    // SAFETY: an open list and one texture barrier entry that outlives it.
    unsafe { list7.Barrier(std::slice::from_ref(&group)) };

    // SAFETY: a recorded clear on the open list.
    unsafe { list.ClearRenderTargetView(rtv, &color, None) };

    let (mut group, entry) = texture_barrier(
        &texture,
        LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT(0),
        SYNC_RENDER_TARGET,
        D3D12_BARRIER_SYNC(0x1),
        ACCESS_RENDER_TARGET,
        D3D12_BARRIER_ACCESS(0),
    );
    group.Anonymous = D3D12_BARRIER_GROUP_0 {
        pTextureBarriers: &entry,
    };
    // SAFETY: as above.
    unsafe { list7.Barrier(std::slice::from_ref(&group)) };

    // The legacy barrier after the enhanced one: its StateBefore is COMMON,
    // a promotion hint, and it must start from the layout the enhanced
    // barrier left (COMMON -> GENERAL, then on to a copy source).
    let legacy = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(texture.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COMMON,
                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
            }),
        },
    };
    // SAFETY: a live list and a transition barrier naming a live resource.
    unsafe { list.ResourceBarrier(std::slice::from_ref(&legacy)) };

    let destination = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(readback.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: width,
                    Height: 64,
                    Depth: 1,
                    RowPitch: row_pitch,
                },
            },
        },
    };
    let source = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(texture.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    // SAFETY: both locations name live resources; the list is open.
    unsafe { list.CopyTextureRegion(&destination, 0, 0, 0, &source, None) };
    list.Close().expect("Close");

    let command_list: ID3D12CommandList = list.cast().expect("command list");
    // SAFETY: a live queue and one closed list.
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    // SAFETY: signal the fence and wait for the GPU on a fresh event.
    unsafe { queue.Signal(&fence, 1) }.expect("Signal");
    let event = CreateEventW(None, false, false, None).expect("event");
    fence
        .SetEventOnCompletion(1, event)
        .expect("SetEventOnCompletion");
    let result = WaitForSingleObject(event, 30_000);
    CloseHandle(event);
    assert_eq!(result, WAIT_OBJECT_0, "the GPU did not finish the copy");

    let mut pixels = [0u8; 4];
    let mut pointer: *mut c_void = null_mut();
    let mut range = D3D12_RANGE { Begin: 0, End: 4 };
    // SAFETY: the readback buffer is 16 KiB and the range is inside it.
    unsafe {
        readback
            .Map(0, Some(&range as *const D3D12_RANGE), Some(&mut pointer))
            .expect("Map");
        std::ptr::copy_nonoverlapping(pointer.cast::<u8>(), pixels.as_mut_ptr(), 4);
        range.Begin = 0;
        range.End = 0;
        readback.Unmap(0, Some(&range as *const D3D12_RANGE));
    }
    let expected = [255u8, 128, 64, 255];
    for (got, want) in pixels.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "cleared pixel {pixels:?}, wanted about {expected:?}"
        );
    }
}
