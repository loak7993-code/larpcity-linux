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
fn unmap_uploads_the_written_subrange_at_its_resource_offset() {
    let Some(device) = test_device() else { return };
    let source = committed(&device, heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON);
    let readback = committed(&device, heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    map_write(&source, &[9; 64]);
    let mapped = D3D12_RANGE { Begin: 16, End: 48 };
    let written = D3D12_RANGE { Begin: 24, End: 32 };
    let mut ptr = null_mut();
    source.Map(0, Some(&mapped), Some(&mut ptr)).expect("map subrange");
    // SAFETY: the facade's mapped pointer begins at byte 16 and the write lies inside the mapping.
    unsafe { ptr.cast::<u8>().add(8).write_bytes(31, 8) };
    source.Unmap(0, Some(&written));

    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);
    list.CopyBufferRegion(&readback, 0, &source, 0, 64);
    list.Close().expect("close list");
    queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
    wait_for(&queue, &fence, 1);
    let mut expected = [9; 64];
    expected[24..32].fill(31);
    assert_eq!(map_read(&readback, 64), expected);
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
    let mut vertex_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
    vertex_bytes.resize(48, 0);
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
        InputSlot: 3,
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
        SizeInBytes: 24,
        StrideInBytes: 8,
    };
    let degenerate = D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: vertex_view.BufferLocation + 24,
        ..vertex_view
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
        list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { Width: 16.0, ..viewport }]);
        list.RSSetScissorRects(&[scissor]);
        list.IASetVertexBuffers(0, Some(&[degenerate]));
        list.IASetVertexBuffers(3, Some(&[vertex_view]));
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.DrawInstanced(3, 1, 0, 0);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[RECT { left: 16, ..scissor }]);
        list.IASetVertexBuffers(3, Some(&[degenerate]));
        list.DrawInstanced(3, 1, 0, 0);
        list.RSSetScissorRects(&[RECT { left: 24, ..scissor }]);
        list.IASetVertexBuffers(3, Some(&[vertex_view]));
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

    let pixels = map_read(&readback, 256 * 17);
    let row = &pixels[256 * 16..];
    assert_eq!(&row[4 * 4..5 * 4], &[0, 255, 0, 255]);
    assert_eq!(&row[20 * 4..21 * 4], &[255, 0, 0, 255]);
    assert_eq!(&row[28 * 4..29 * 4], &[0, 255, 0, 255]);
}

/// A `D3D12_TEXTURE_COPY_LOCATION` that names `subresource` of a texture.
fn texture_location(resource: &ID3D12Resource, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(resource.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    }
}

/// A `D3D12_TEXTURE_COPY_LOCATION` that names a placed footprint in a buffer.
fn footprint_location(
    resource: &ID3D12Resource,
    placement: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(resource.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: placement,
        },
    }
}

/// Writes `pattern` into every texel of the placed subresource in `bytes`.
fn fill_subresource(
    bytes: &mut [u8],
    placement: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pattern: [u8; 4],
) {
    let footprint = placement.Footprint;
    for y in 0..footprint.Height {
        for x in 0..footprint.Width {
            let at = placement.Offset as usize + y as usize * footprint.RowPitch as usize + x as usize * 4;
            bytes[at..at + 4].copy_from_slice(&pattern);
        }
    }
}

/// The pattern at `(x, y)` of the placed subresource in `bytes`.
fn read_subresource(
    bytes: &[u8],
    placement: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    x: u32,
    y: u32,
) -> [u8; 4] {
    let footprint = placement.Footprint;
    let at = placement.Offset as usize + y as usize * footprint.RowPitch as usize + x as usize * 4;
    bytes[at..at + 4].try_into().expect("four bytes")
}

fn two_mip_two_layer_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 32,
        Height: 32,
        DepthOrArraySize: 2,
        MipLevels: 2,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    }
}

#[test]
fn a_mipped_array_texture_uploads_and_reads_back_by_subresource() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let desc = two_mip_two_layer_desc();
    let texture = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        desc,
        D3D12_RESOURCE_STATE_COMMON,
    );

    // The copyable footprints: mip 1 is half the size, and the second layer
    // repeats the mip shapes.
    let mut placements = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 4];
    let mut rows = [0u32; 4];
    let mut row_sizes = [0u64; 4];
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            4,
            0,
            Some(placements.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(row_sizes.as_mut_ptr()),
            Some(&mut total),
        )
    };
    assert_eq!(rows, [32, 16, 32, 16], "each subresource's row count");
    assert_eq!(row_sizes, [256, 256, 256, 256], "rows align to 256 bytes");
    assert_eq!(placements[0].Footprint.Width, 32);
    assert_eq!(placements[1].Footprint.Width, 16);
    assert_eq!(placements[2].Footprint.Width, 32);
    assert_eq!(placements[0].Offset % 512, 0, "placements align to 512");
    assert_eq!(placements[1].Offset % 512, 0);
    assert!(total >= 2 * (256 * 32) + 2 * (256 * 16), "mips and layers add up");

    // One upload buffer holds every subresource at its footprint offset,
    // each with its own pattern.
    let patterns: [[u8; 4]; 4] = [
        [0x11, 0x11, 0x11, 0x11],
        [0x22, 0x22, 0x22, 0x22],
        [0x33, 0x33, 0x33, 0x33],
        [0x44, 0x44, 0x44, 0x44],
    ];
    let upload = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut bytes = vec![0u8; total as usize];
    for (index, placement) in placements.iter().enumerate() {
        fill_subresource(&mut bytes, *placement, patterns[index]);
    }
    map_write(&upload, &bytes);
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.ResourceBarrier(&[transition(
            &texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        for (index, placement) in placements.iter().enumerate() {
            let mut destination = texture_location(&texture, index as u32);
            let mut source = footprint_location(&upload, *placement);
            list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
            ManuallyDrop::drop(&mut destination.pResource);
            ManuallyDrop::drop(&mut source.pResource);
        }
        list.ResourceBarrier(&[transition(
            &texture,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for (index, placement) in placements.iter().enumerate() {
            let mut destination = footprint_location(&readback, *placement);
            let mut source = texture_location(&texture, index as u32);
            list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
            ManuallyDrop::drop(&mut destination.pResource);
            ManuallyDrop::drop(&mut source.pResource);
        }
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    // Each subresource read back its own pattern, including the last row of
    // mip 1 of the second layer.
    let read = map_read(&readback, total as usize);
    for (index, placement) in placements.iter().enumerate() {
        assert_eq!(
            read_subresource(&read, *placement, 0, 0),
            patterns[index],
            "subresource {index} first texel"
        );
        assert_eq!(
            read_subresource(
                &read,
                *placement,
                placement.Footprint.Width - 1,
                placement.Footprint.Height - 1
            ),
            patterns[index],
            "subresource {index} last texel"
        );
    }
}

#[test]
fn a_boxed_copy_moves_only_the_requested_region_between_layers() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let desc = two_mip_two_layer_desc();
    let source = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        desc,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let destination = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        desc,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let mut placements = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 4];
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            4,
            0,
            Some(placements.as_mut_ptr()),
            None,
            None,
            Some(&mut total),
        )
    };

    // The source layer 0 is 0x11, the destination layer 1 is 0x77.
    let source_pattern = [0x11u8, 0x11, 0x11, 0x11];
    let destination_pattern = [0x77u8, 0x77, 0x77, 0x77];
    let upload = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut bytes = vec![0u8; total as usize];
    fill_subresource(&mut bytes, placements[0], source_pattern);
    fill_subresource(&mut bytes, placements[2], destination_pattern);
    map_write(&upload, &bytes);
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        // Upload the two subresources.
        list.ResourceBarrier(&[transition(
            &source,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.ResourceBarrier(&[transition(
            &destination,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        for (resource, placement, subresource) in [
            (&source, placements[0], 0u32),
            (&destination, placements[2], 2u32),
        ] {
            let mut dst = texture_location(resource, subresource);
            let mut src = footprint_location(&upload, placement);
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            ManuallyDrop::drop(&mut dst.pResource);
            ManuallyDrop::drop(&mut src.pResource);
        }
        // Copy the box (4,4)-(20,20) of the source's layer 0 to (0,0) of the
        // destination's layer 1.
        list.ResourceBarrier(&[transition(
            &source,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let mut dst = texture_location(&destination, 2);
        let mut src = texture_location(&source, 0);
        let region = D3D12_BOX {
            left: 4,
            top: 4,
            front: 0,
            right: 20,
            bottom: 20,
            back: 1,
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&region));
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
        // Read the destination layer 1 back.
        list.ResourceBarrier(&[transition(
            &destination,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let mut dst = footprint_location(&readback, placements[2]);
        let mut src = texture_location(&destination, 2);
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
        // And the source's layer 0, to prove the copy did not touch it.
        let mut dst = footprint_location(&readback, placements[0]);
        let mut src = texture_location(&source, 0);
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    let read = map_read(&readback, total as usize);
    // Inside the box: the source's pattern; outside: the destination's own.
    assert_eq!(
        read_subresource(&read, placements[2], 0, 0),
        source_pattern,
        "the box's first texel"
    );
    assert_eq!(
        read_subresource(&read, placements[2], 15, 15),
        source_pattern,
        "the box's last texel"
    );
    assert_eq!(
        read_subresource(&read, placements[2], 16, 16),
        destination_pattern,
        "a texel outside the box is untouched"
    );
    assert_eq!(
        read_subresource(&read, placements[0], 4, 4),
        source_pattern,
        "the source is unchanged"
    );
}

/// Reads two textures through one descriptor range with a base offset: the
/// shader's binding 0 is an array of two sampled images, and the entries are
/// heap descriptors 1 and 2 (the range starts at 1).
pub const TWO_BIND_COMPUTE: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000a, 0x00000012, 0x00060010,
    0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2,
    0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61, 0x656c7265, 0x745f7373, 0x75747865, 0x665f6572,
    0x74636e75, 0x736e6f69, 0x00000000, 0x000a0004, 0x475f4c47, 0x4c474f4f, 0x70635f45, 0x74735f70,
    0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365, 0x00006576, 0x00080004, 0x475f4c47, 0x4c474f4f,
    0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572, 0x00657669, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000008, 0x0074754f, 0x00050006, 0x00000008, 0x00000000, 0x756c6176,
    0x00007365, 0x00050005, 0x0000000a, 0x5f74756f, 0x66667562, 0x00007265, 0x00050005, 0x00000012,
    0x74786574, 0x73657275, 0x00000000, 0x00040047, 0x00000007, 0x00000006, 0x00000004, 0x00030047,
    0x00000008, 0x00000002, 0x00040048, 0x00000008, 0x00000000, 0x00000019, 0x00050048, 0x00000008,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000a, 0x00000019, 0x00040047, 0x0000000a,
    0x00000021, 0x00000001, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047, 0x00000012,
    0x00000021, 0x00000000, 0x00040047, 0x00000012, 0x00000022, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x0003001d,
    0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007, 0x00040020, 0x00000009, 0x0000000c,
    0x00000008, 0x0004003b, 0x00000009, 0x0000000a, 0x0000000c, 0x00040015, 0x0000000b, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x00030016, 0x0000000d, 0x00000020,
    0x00090019, 0x0000000e, 0x0000000d, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001,
    0x00000000, 0x0004002b, 0x00000006, 0x0000000f, 0x00000002, 0x0004001c, 0x00000010, 0x0000000e,
    0x0000000f, 0x00040020, 0x00000011, 0x00000000, 0x00000010, 0x0004003b, 0x00000011, 0x00000012,
    0x00000000, 0x00040020, 0x00000013, 0x00000000, 0x0000000e, 0x00040017, 0x00000016, 0x0000000b,
    0x00000002, 0x0005002c, 0x00000016, 0x00000017, 0x0000000c, 0x0000000c, 0x00040017, 0x00000018,
    0x0000000d, 0x00000004, 0x0004002b, 0x00000006, 0x0000001a, 0x00000000, 0x0004002b, 0x0000000d,
    0x0000001c, 0x437f0000, 0x0004002b, 0x0000000d, 0x0000001e, 0x3f000000, 0x00040020, 0x00000021,
    0x0000000c, 0x00000006, 0x0004002b, 0x0000000b, 0x00000023, 0x00000001, 0x00040017, 0x0000002c,
    0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x0000002d, 0x00000001, 0x0006002c, 0x0000002c,
    0x0000002e, 0x0000002d, 0x0000002d, 0x0000002d, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x00000013, 0x00000014, 0x00000012, 0x0000000c,
    0x0004003d, 0x0000000e, 0x00000015, 0x00000014, 0x0007005f, 0x00000018, 0x00000019, 0x00000015,
    0x00000017, 0x00000002, 0x0000000c, 0x00050051, 0x0000000d, 0x0000001b, 0x00000019, 0x00000000,
    0x00050085, 0x0000000d, 0x0000001d, 0x0000001b, 0x0000001c, 0x00050081, 0x0000000d, 0x0000001f,
    0x0000001d, 0x0000001e, 0x0004006d, 0x00000006, 0x00000020, 0x0000001f, 0x00060041, 0x00000021,
    0x00000022, 0x0000000a, 0x0000000c, 0x0000000c, 0x0003003e, 0x00000022, 0x00000020, 0x00050041,
    0x00000013, 0x00000024, 0x00000012, 0x00000023, 0x0004003d, 0x0000000e, 0x00000025, 0x00000024,
    0x0007005f, 0x00000018, 0x00000026, 0x00000025, 0x00000017, 0x00000002, 0x0000000c, 0x00050051,
    0x0000000d, 0x00000027, 0x00000026, 0x00000000, 0x00050085, 0x0000000d, 0x00000028, 0x00000027,
    0x0000001c, 0x00050081, 0x0000000d, 0x00000029, 0x00000028, 0x0000001e, 0x0004006d, 0x00000006,
    0x0000002a, 0x00000029, 0x00060041, 0x00000021, 0x0000002b, 0x0000000a, 0x0000000c, 0x00000023,
    0x0003003e, 0x0000002b, 0x0000002a, 0x000100fd, 0x00010038,
];

/// Uploads a 1x1 RGBA texture with `pattern` and leaves it in
/// `NON_PIXEL_SHADER_RESOURCE` (the compute read state).
fn upload_pixel_texture(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    pattern: [u8; 4],
) -> (ID3D12Resource, ID3D12Resource) {
    let texture = committed(
        device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let upload = committed(
        device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let mut bytes = [0u8; 256];
    bytes[..4].copy_from_slice(&pattern);
    map_write(&upload, &bytes);
    let placement = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };
    unsafe {
        list.ResourceBarrier(&[transition(
            &texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        let mut dst = texture_location(&texture, 0);
        let mut src = footprint_location(&upload, placement);
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
        list.ResourceBarrier(&[transition(
            &texture,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
    }
    // The recorded copy names the upload buffer, so the caller keeps it
    // alive until the submission completes (as D3D12 requires of an app).
    (texture, upload)
}

#[test]
fn a_descriptor_table_binds_each_entry_to_its_own_element() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);

    // Entry 0 is a dummy; entries 1 and 2 hold the two textures the range
    // names (the range's base offset is 1).
    let (dummy, _dummy_upload) = upload_pixel_texture(&device, &list, [1, 1, 1, 255]);
    let (first, _first_upload) = upload_pixel_texture(&device, &list, [64, 64, 64, 255]);
    let (second, _second_upload) = upload_pixel_texture(&device, &list, [144, 144, 144, 255]);

    let descriptor_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .expect("descriptor heap");
    let cpu = descriptor_heap.GetCPUDescriptorHandleForHeapStart();
    let increment = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    for (index, resource) in [&dummy, &first, &second].into_iter().enumerate() {
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + index * increment as usize,
        };
        unsafe { device.CreateShaderResourceView(resource, Some(&view), handle) };
    }

    // A range of two SRVs that starts at heap index 1.
    // One SRV range of two descriptors, starting at heap entry 1: the
    // entries become array elements 0 and 1 of the range's binding.
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 1,
    };
    let parameters = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 2,
        pParameters: parameters.as_ptr(),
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
            pShaderBytecode: TWO_BIND_COMPUTE.as_ptr().cast(),
            BytecodeLength: TWO_BIND_COMPUTE.len() * 4,
        },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&pipeline_desc) }.expect("pipeline");

    let output = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_COMMON,
    );
    // Zero the output through an upload copy, so a dispatch that does not
    // run reads as zeros rather than allocation garbage.
    let zero = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    map_write(&zero, &vec![0u8; 256]);
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.CopyBufferRegion(&output, 0, &zero, 0, 8);
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetDescriptorHeaps(&[Some(descriptor_heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootDescriptorTable(0, descriptor_heap.GetGPUDescriptorHandleForHeapStart());
        list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &output, 0, 8);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    let values = map_read(&readback, 8);
    let first_value = u32::from_le_bytes(values[0..4].try_into().expect("u32"));
    let second_value = u32::from_le_bytes(values[4..8].try_into().expect("u32"));
    assert_eq!(
        first_value, 64,
        "array element 0 reads heap entry 1 (the range's base offset)"
    );
    assert_eq!(second_value, 144, "array element 1 reads heap entry 2");
}

/// Runs one additive triangle draw through `ExecuteIndirect` with `count`
/// in the count buffer and returns the middle pixel of the target.
fn indirect_triangle_pixel(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    fence_value: u64,
    count: u32,
) -> [u8; 4] {
    let target = committed(
        device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        device,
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

    let vertices: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vertex_buffer = committed(
        device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    map_write(&vertex_buffer, &vertex_bytes);

    // Two draw commands in the argument buffer: the count buffer decides
    // how many of them run (D3D12 reads `maxcommandcount` records).
    let arguments: [u32; 8] = [3, 1, 0, 0, 3, 1, 0, 0];
    let argument_bytes: Vec<u8> = arguments.iter().flat_map(|v| v.to_le_bytes()).collect();
    let argument_buffer = committed(
        device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    map_write(&argument_buffer, &argument_bytes);
    let count_buffer = committed(
        device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    map_write(&count_buffer, &count.to_le_bytes());

    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(0), // DRAW
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
    };
    let signature_desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: 16,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    unsafe {
        device
            .CreateCommandSignature(&signature_desc, None::<&ID3D12RootSignature>, &mut made)
            .expect("CreateCommandSignature")
    };
    let signature = made.expect("a command signature");

    let signature_root = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: null(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&signature_root, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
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
    // Additive blending scaled by the blend factor: each draw adds 0.25 to
    // the target, so the count is visible in the pixel.
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].BlendEnable = TRUE;
    blend.RenderTarget[0].SrcBlend = D3D12_BLEND(14); // BLEND_FACTOR
    blend.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
    blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    blend.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
    blend.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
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
        RTVFormats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        DSVFormat: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&pipeline_desc) }.expect("graphics pipeline");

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
    let (_allocator, list) = allocator_and_list(device);
    unsafe {
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[scissor]);
        list.IASetVertexBuffers(0, Some(&[vertex_view]));
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.OMSetBlendFactor(Some(&[0.0, 0.25, 0.0, 0.25]));
        list.ExecuteIndirect(&signature, 2, &argument_buffer, 0, &count_buffer, 0);
        list.ResourceBarrier(&[transition(
            &target,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let mut dst = footprint_location(
            &readback,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: 32,
                    Height: 32,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        );
        let mut src = texture_location(&target, 0);
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut src.pResource);
        ManuallyDrop::drop(&mut dst.pResource);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(queue, fence, fence_value);
    let row = map_read(&readback, 256 * 16 + 64);
    row[16 * 4..16 * 4 + 4].try_into().expect("four bytes")
}

#[test]
fn execute_indirect_draws_the_count_from_the_count_buffer() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

    // Count 0: the count buffer says no draws, so the target stays black.
    let none = indirect_triangle_pixel(&device, &queue, &fence, 1, 0);
    assert_eq!(none[1], 0, "a zero count draws nothing: {none:?}");

    // Count 2: each draw adds 0.25 green, so the pixel is about half.
    let two = indirect_triangle_pixel(&device, &queue, &fence, 2, 2);
    assert!(
        two[1].abs_diff(128) <= 2,
        "two draws add two quarters of green: {two:?}"
    );
}

#[test]
fn resetting_a_list_while_its_submission_runs_keeps_both_outputs() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let source = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let values: [u32; 4] = [7, 11, 13, 17];
    map_write(&source, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let first = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let second = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    let (allocator, list) = allocator_and_list(&device);
    unsafe {
        list.CopyBufferRegion(&first, 0, &source, 0, 16);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    // Reset immediately: the first submission may still be running, so the
    // list must get a fresh Vulkan command buffer rather than reset one the
    // GPU is reading.
    list.Reset(&allocator, None::<&ID3D12PipelineState>)
        .expect("Reset while the last submission runs");
    unsafe {
        list.CopyBufferRegion(&second, 0, &source, 0, 16);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(&queue, &fence, 1);

    let expected: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(map_read(&first, 16), expected, "the first copy landed");
    assert_eq!(map_read(&second, 16), expected, "the second copy landed");
}

#[test]
fn a_submission_failure_is_the_device_removed_reason() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    assert!(
        device.GetDeviceRemovedReason().is_ok(),
        "a fresh device has no failure"
    );
    let device_removed = HRESULT(0x887A_0005u32 as i32);
    queue.test_record_submit_failure(device_removed);
    let error = device
        .GetDeviceRemovedReason()
        .expect_err("the recorded failure is reported");
    assert_eq!(error.code(), device_removed);
}

#[test]
fn d3d12_create_device_honours_the_chosen_adapter() {
    let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .expect("factory");
    let factory1: IDXGIFactory1 = factory.cast().expect("factory1");
    let mut luids = Vec::new();
    let mut index = 0u32;
    while let Ok(adapter) = unsafe { factory1.EnumAdapters1(index) } {
        let desc = unsafe { adapter.GetDesc1() }.expect("adapter description");
        luids.push(desc.AdapterLuid);
        index += 1;
    }
    let Some(adapter) = (unsafe { factory1.EnumAdapters1(0) }).ok() else {
        eprintln!("skipping: no Vulkan adapter");
        return;
    };
    let chosen = unsafe { adapter.GetDesc1() }.expect("adapter description").AdapterLuid;

    // With the adapter: the device runs on that adapter's physical device.
    let mut made: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut made) }
        .expect("D3D12CreateDevice(adapter)");
    let with = made.expect("a device");
    assert_eq!(
        with.GetAdapterLuid(),
        chosen,
        "the device made for the adapter reports its LUID"
    );

    // Without one: the default device is on one of the enumerated adapters
    // (on a one-GPU machine, the same one).
    let mut made: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut made) }
        .expect("D3D12CreateDevice(None)");
    let without = made.expect("a device");
    assert!(
        luids.contains(&without.GetAdapterLuid()),
        "the default device is an enumerated adapter"
    );
    if luids.len() == 1 {
        assert_eq!(without.GetAdapterLuid(), chosen);
    }
}

#[test]
fn resource_allocation_info_counts_mips_layers_and_samples() {
    let Some(device) = test_device() else { return };
    let mut desc = texture_desc(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
    desc.MipLevels = 4;
    desc.DepthOrArraySize = 2;
    // Four mips (16 KiB + 8 KiB + 4 KiB + 2 KiB per layer, rounded to
    // placements) of two layers, aligned to 64 KiB.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    assert_eq!(info.Alignment, 64 * 1024, "a texture aligns to 64 KiB");
    assert_eq!(
        info.SizeInBytes,
        64 * 1024,
        "two layers of four mips fit one 64 KiB alignment unit"
    );
    // Four layers need twice that.
    desc.DepthOrArraySize = 4;
    let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    assert_eq!(info.SizeInBytes, 128 * 1024, "four layers are two units");
    // A small buffer keeps D3D12's 4-byte alignment.
    let buffer = buffer_desc(1024, D3D12_RESOURCE_FLAG_NONE);
    let info = unsafe { device.GetResourceAllocationInfo(0, &[buffer]) };
    assert_eq!(info.Alignment, 4);
    assert_eq!(info.SizeInBytes, 1024);
}
