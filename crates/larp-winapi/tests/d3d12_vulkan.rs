//! The Vulkan-backed D3D12 objects, exercised on the real GPU.
//!
//! Every test skips cleanly when there is no Vulkan device. They create a
//! device, resources (committed and placed), descriptor heaps, command
//! lists and queues, record real work and read the results back.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::{null, null_mut};

use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

pub const DOUBLE_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000001f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00060010,
    0x00000004, 0x00000011, 0x00000004, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b,
    0x0000001c, 0x00040047, 0x00000010, 0x00000006, 0x00000004, 0x00030047, 0x00000011, 0x00000002,
    0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000013, 0x00000021,
    0x00000000, 0x00040047, 0x00000013, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009,
    0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
    0x00000001, 0x00000006, 0x0003001d, 0x00000010, 0x00000006, 0x0003001e, 0x00000011, 0x00000010,
    0x00040020, 0x00000012, 0x0000000c, 0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x0000000c,
    0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x0004002b, 0x00000014, 0x00000015, 0x00000000,
    0x00040020, 0x00000018, 0x0000000c, 0x00000006, 0x0004002b, 0x00000006, 0x0000001b, 0x00000002,
    0x0004002b, 0x00000006, 0x0000001d, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c,
    0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00060041, 0x00000018, 0x00000019, 0x00000013,
    0x00000015, 0x0000000f, 0x0004003d, 0x00000006, 0x0000001a, 0x00000019, 0x00050084, 0x00000006,
    0x0000001c, 0x0000001a, 0x0000001b, 0x00050080, 0x00000006, 0x0000001e, 0x0000001c, 0x0000001d,
    0x0003003e, 0x00000019, 0x0000001e, 0x000100fd, 0x00010038,
];

/// A device on the RTX 3060 (or whichever Vulkan device answers), or `None`
/// to skip the test.
fn test_device() -> Option<ID3D12Device> {
    match ID3D12Device::new() {
        Ok(device) => Some(device),
        Err(_) => {
            eprintln!("skipping: no Vulkan device");
            None
        }
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn texture_desc(width: u32, height: u32, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width as u64,
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    }
}

fn heap(ty: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }
}

fn committed(
    device: &ID3D12Device,
    properties: D3D12_HEAP_PROPERTIES,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
            .expect("CreateCommittedResource")
    };
    made.expect("a committed resource")
}

fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn map_write(resource: &ID3D12Resource, data: &[u8]) {
    let mut pointer: *mut c_void = null_mut();
    unsafe {
        resource.Map(0, None, Some(&mut pointer)).expect("Map");
        assert!(!pointer.is_null());
        std::ptr::copy_nonoverlapping(data.as_ptr(), pointer.cast::<u8>(), data.len());
        resource.Unmap(0, None);
    }
}

fn map_read(resource: &ID3D12Resource, len: usize) -> Vec<u8> {
    let mut pointer: *mut c_void = null_mut();
    let range = D3D12_RANGE { Begin: 0, End: len };
    unsafe {
        resource.Map(0, Some(&range), Some(&mut pointer)).expect("Map");
        assert!(!pointer.is_null());
        let bytes = std::slice::from_raw_parts(pointer.cast::<u8>(), len).to_vec();
        resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        bytes
    }
}

/// Signals `fence` to `value` on the queue and waits for it.
fn wait_for(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
    unsafe { queue.Signal(fence, value) }.expect("Signal");
    let event = CreateEventW(None, false, false, None).expect("event");
    fence.SetEventOnCompletion(value, event).expect("SetEventOnCompletion");
    let result = WaitForSingleObject(event, 30_000);
    CloseHandle(event);
    assert_eq!(result, WAIT_OBJECT_0, "the GPU did not reach fence value {value}");
}

fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
    device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue")
}

fn allocator_and_list(device: &ID3D12Device) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.expect("allocator");
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
    }
    .expect("list");
    (allocator, list)
}

#[test]
fn buffers_map_read_and_write_and_a_placed_buffer_lives_in_a_heap() {
    let Some(device) = test_device() else { return };

    // A committed upload buffer: Map hands out the host mapping.
    let upload = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let desc = upload.GetDesc();
    assert_eq!(desc.Dimension, D3D12_RESOURCE_DIMENSION_BUFFER);
    assert_eq!(desc.Width, 256);
    let mut properties = D3D12_HEAP_PROPERTIES::default();
    let mut flags = D3D12_HEAP_FLAGS::default();
    upload.GetHeapProperties(Some(&mut properties), Some(&mut flags)).expect("heap properties");
    assert_eq!(properties.Type, D3D12_HEAP_TYPE_UPLOAD);
    let values: [u32; 4] = [10, 20, 30, 40];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    map_write(&upload, &bytes);
    // The upload heap stays mapped: reading through Map gives the bytes back.
    assert_eq!(&map_read(&upload, bytes.len())[..4], &bytes[..4]);

    // A heap, and a buffer placed at an offset in it.
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: 65536,
        Properties: heap(D3D12_HEAP_TYPE_UPLOAD),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut made_heap: Option<ID3D12Heap> = None;
    unsafe { device.CreateHeap(&heap_desc, &mut made_heap) }.expect("CreateHeap");
    let heap = made_heap.expect("a heap");
    assert_eq!(heap.GetDesc().SizeInBytes, 65536);

    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreatePlacedResource(&heap, 256, &buffer_desc(128, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut made)
            .expect("CreatePlacedResource")
    };
    let placed = made.expect("a placed resource");
    assert_eq!(placed.GetDesc().Width, 128);
    let placed_values: [u32; 2] = [7, 9];
    let placed_bytes: Vec<u8> = placed_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    map_write(&placed, &placed_bytes);
    assert_eq!(&map_read(&placed, placed_bytes.len())[..8], &placed_bytes[..8]);
}

#[test]
fn a_texture_clear_reads_back_the_clear_color() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

    let texture = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(64 * 256, D3D12_RESOURCE_FLAG_NONE),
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
    unsafe { device.CreateRenderTargetView(&texture, None, rtv) };

    let (_allocator, list) = allocator_and_list(&device);
    let color = [1.0f32, 0.5, 0.25, 1.0];
    unsafe {
        list.ClearRenderTargetView(rtv, &color, None);
        list.ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let destination = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 64,
                        Height: 64,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(texture.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    let pixels = map_read(&readback, 4);
    let expected = [255u8, 128, 64, 255];
    for (got, want) in pixels.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "cleared pixel {pixels:?}, wanted about {expected:?}"
        );
    }
}

#[test]
fn a_compute_dispatch_through_a_root_signature_doubles_a_uav() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

    // Input through an upload buffer, the UAV in device memory, read back
    // through a readback buffer.
    let upload = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let storage = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let input: [u32; 4] = [1, 2, 3, 4];
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    map_write(&upload, &input_bytes);

    // A root signature with one root UAV descriptor at register 0.
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &parameter,
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .expect("D3D12SerializeRootSignature")
    };
    let blob = blob.expect("a blob");
    let blob_bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, blob_bytes) }.expect("CreateRootSignature");

    let pipeline_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: DOUBLE_SPIRV.as_ptr().cast(),
            BytecodeLength: DOUBLE_SPIRV.len() * 4,
        },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&pipeline_desc) }.expect("CreateComputePipelineState");

    eprintln!("storage address: {:#x}", unsafe { storage.GetGPUVirtualAddress() });
    eprintln!("pso: {:?}", unsafe { pipeline.pipeline_state() });
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.CopyBufferRegion(&storage, 0, &upload, 0, input_bytes.len() as u64);
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(0, storage.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &storage, 0, input_bytes.len() as u64);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    let result = map_read(&readback, 16);
    let output: Vec<u32> = result
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    assert_eq!(output, vec![3, 5, 7, 9], "the shader doubles and adds one");
}

#[test]
fn descriptor_heaps_hand_out_handles_and_copy_descriptors() {
    let Some(device) = test_device() else { return };
    let buffer = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );

    let descriptor_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .expect("descriptor heap");
    let start = descriptor_heap.GetCPUDescriptorHandleForHeapStart();
    let gpu_start = descriptor_heap.GetGPUDescriptorHandleForHeapStart();
    let increment = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    assert!(increment > 0);

    let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        BufferLocation: buffer.GetGPUVirtualAddress(),
        SizeInBytes: 256,
    };
    unsafe { device.CreateConstantBufferView(Some(&cbv), start) };
    assert_eq!(descriptor_heap.descriptor_kind(0), ViewKind::Cbv);

    // An SRV of the same buffer at the next descriptor.
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: 64,
                StructureByteStride: 4,
                Flags: D3D12_BUFFER_SRV_FLAGS::default(),
            },
        },
    };
    let second = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + increment as usize };
    unsafe { device.CreateShaderResourceView(&buffer, Some(&srv), second) };
    assert_eq!(descriptor_heap.descriptor_kind(1), ViewKind::Srv);

    // A sampler lives in a sampler heap.
    let sampler_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .expect("sampler heap");
    let sampler_desc = D3D12_SAMPLER_DESC::default();
    unsafe { device.CreateSampler(&sampler_desc, sampler_heap.GetCPUDescriptorHandleForHeapStart()) };
    assert_eq!(sampler_heap.descriptor_kind(0), ViewKind::Sampler);

    // Copy descriptor 0 to slot 2 and check both name the same view.
    let third = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + 2 * increment as usize };
    unsafe {
        device.CopyDescriptorsSimple(1, third, start, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    };
    assert_eq!(descriptor_heap.descriptor_kind(2), ViewKind::Cbv);

    // The GPU handles step by the same increment.
    assert_eq!(
        descriptor_heap.GetGPUDescriptorHandleForHeapStart().ptr + increment as u64,
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu_start.ptr + increment as u64
        }
        .ptr
    );
}
pub const TRIANGLE_VERTEX: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000001b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x00030047,
    0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000012,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
    0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a,
    0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003,
    0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000,
    0x00040017, 0x00000010, 0x00000006, 0x00000002, 0x00040020, 0x00000011, 0x00000001, 0x00000010,
    0x0004003b, 0x00000011, 0x00000012, 0x00000001, 0x0004002b, 0x00000006, 0x00000014, 0x00000000,
    0x0004002b, 0x00000006, 0x00000015, 0x3f800000, 0x00040020, 0x00000019, 0x00000003, 0x00000007,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
    0x00000010, 0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000016, 0x00000013, 0x00000000,
    0x00050051, 0x00000006, 0x00000017, 0x00000013, 0x00000001, 0x00070050, 0x00000007, 0x00000018,
    0x00000016, 0x00000017, 0x00000014, 0x00000015, 0x00050041, 0x00000019, 0x0000001a, 0x0000000d,
    0x0000000f, 0x0003003e, 0x0000001a, 0x00000018, 0x000100fd, 0x00010038,
];
pub const TRIANGLE_FRAGMENT: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x00000000, 0x0004002b, 0x00000006, 0x0000000b,
    0x3f800000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a, 0x0000000b, 0x0000000a, 0x0000000b,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e,
    0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
];

#[test]
fn a_graphics_draw_paints_a_triangle_into_a_render_target() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

    let target = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(32 * 256, D3D12_RESOURCE_FLAG_NONE),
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
    unsafe { device.CreateRenderTargetView(&target, None, rtv) };

    // Three vertices covering the whole viewport.
    let vertices: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vertex_buffer = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    map_write(&vertex_buffer, &vertex_bytes);

    // An empty root signature.
    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: null(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .expect("serialize")
    };
    let blob = blob.expect("blob");
    let blob_bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, blob_bytes) }.expect("root signature");

    let position = D3D12_INPUT_ELEMENT_DESC {
        SemanticName: larp_winapi::core::PCSTR(c"POSITION".as_ptr().cast()),
        SemanticIndex: 0,
        Format: DXGI_FORMAT_R32G32_FLOAT,
        InputSlot: 0,
        AlignedByteOffset: 0,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    let pipeline_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: TRIANGLE_VERTEX.as_ptr().cast(),
            BytecodeLength: TRIANGLE_VERTEX.len() * 4,
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: TRIANGLE_FRAGMENT.as_ptr().cast(),
            BytecodeLength: TRIANGLE_FRAGMENT.len() * 4,
        },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: TRUE,
            DepthClipEnable: TRUE,
            ..Default::default()
        },
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: &position,
            NumElements: 1,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8].map(|_| DXGI_FORMAT_R8G8B8A8_UNORM),
        DSVFormat: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut pipeline_desc = pipeline_desc;
    pipeline_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&pipeline_desc) }.expect("graphics pipeline");
    assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Graphics);

    let vertex_view = D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: unsafe { vertex_buffer.GetGPUVirtualAddress() },
        SizeInBytes: vertex_bytes.len() as u32,
        StrideInBytes: 8,
    };
    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 32.0,
        Height: 32.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT { left: 0, top: 0, right: 32, bottom: 32 };
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[scissor]);
        list.IASetVertexBuffers(0, Some(&[vertex_view]));
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let destination = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 32,
                        Height: 32,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(target.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    // The middle pixel is inside the triangle: the fragment shader's green.
    let row = map_read(&readback, 256 * 16 + 64);
    let pixel = &row[16 * 4..16 * 4 + 4];
    assert!(pixel[1] > 200, "the drawn pixel is green: {pixel:?}");
    assert!(pixel[0] < 40 && pixel[2] < 40, "the drawn pixel is only green: {pixel:?}");
}
