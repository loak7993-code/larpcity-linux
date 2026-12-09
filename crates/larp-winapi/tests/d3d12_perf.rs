//! The CPU cost of the D3D12 facade's per-draw and per-frame paths.
//!
//! These record real Vulkan commands on a real device (they skip without
//! one) but never time GPU execution: what is measured is the CPU time of
//! the facade calls, in release mode. Run them with:
//!
//! ```text
//! cargo test -p larp-winapi --release --test d3d12_perf -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Each benchmark prints one `BENCH` line with ns per operation.

use std::mem::ManuallyDrop;
use std::ptr::null;
use std::time::Instant;

use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

/// A compute shader doubling a storage buffer (`value = value * 2 + 1`).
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

/// A vertex shader passing a full-screen triangle through.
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

/// A fragment shader writing green.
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
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn texture_desc(
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width as u64,
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    }
}

fn heap(ty: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: ty,
        ..Default::default()
    }
}

fn committed(
    device: &ID3D12Device,
    properties: D3D12_HEAP_PROPERTIES,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    device
        .CreateCommittedResource(
            &properties,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
        .expect("CreateCommittedResource");
    made.expect("a committed resource")
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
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

fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
    device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue")
}

fn allocator_and_list(
    device: &ID3D12Device,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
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
    (allocator, list)
}

fn root_signature(
    device: &ID3D12Device,
    parameters: &[D3D12_ROOT_PARAMETER],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> ID3D12RootSignature {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: flags,
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .expect("D3D12SerializeRootSignature")
    };
    let blob = blob.expect("a blob");
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature")
}

fn compute_pso(device: &ID3D12Device, root: &ID3D12RootSignature) -> ID3D12PipelineState {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: DOUBLE_SPIRV.as_ptr().cast(),
            BytecodeLength: DOUBLE_SPIRV.len() * 4,
        },
        ..Default::default()
    };
    unsafe { device.CreateComputePipelineState(&desc) }.expect("CreateComputePipelineState")
}

fn ns_per_op(elapsed: std::time::Duration, ops: u32) -> f64 {
    elapsed.as_nanos() as f64 / ops as f64
}

/// Runs `f` `runs` times and returns the lowest ns/op: the least perturbed
/// run, which is the most stable estimator on a shared machine.
fn best_ns(runs: u32, ops: u32, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..runs {
        let start = Instant::now();
        f();
        best = best.min(ns_per_op(start.elapsed(), ops));
    }
    best
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_1_per_draw_uav_dispatch_barrier() {
    let Some(device) = test_device() else { return };
    let uav = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let address = unsafe { uav.GetGPUVirtualAddress() };
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = root_signature(&device, &[parameter], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let pso = compute_pso(&device, &root);
    let (_allocator, list) = allocator_and_list(&device);
    list.SetComputeRootSignature(&root);
    list.SetPipelineState(&pso);

    let mut record = |count: u32| {
        let mut before = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let mut after = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        for _ in 0..count {
            list.SetComputeRootUnorderedAccessView(0, address);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&uav, before, after)]);
            std::mem::swap(&mut before, &mut after);
        }
    };
    record(1000);
    let ops = 10_000;
    let ns = best_ns(5, ops, || record(ops));
    println!("BENCH 1 per-draw (SetComputeRootUAV + Dispatch + ResourceBarrier): {ns:.1} ns/draw");
    list.Close().expect("Close");
}

fn srv_of_buffer(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    first: u64,
    count: u32,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 4,
                Flags: D3D12_BUFFER_SRV_FLAGS::default(),
            },
        },
    };
    unsafe { device.CreateShaderResourceView(buffer, Some(&desc), at) };
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_2_descriptor_table_bind_64() {
    let Some(device) = test_device() else { return };
    // A render target so a draw can begin rendering.
    let target = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(
            32,
            32,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_RESOURCE_STATE_COMMON,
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

    // The vertex buffer of the draw.
    let vertices: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vertex_buffer = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    {
        let mut pointer: *mut core::ffi::c_void = std::ptr::null_mut();
        unsafe {
            vertex_buffer.Map(0, None, Some(&mut pointer)).expect("Map");
            std::ptr::copy_nonoverlapping(
                vertex_bytes.as_ptr(),
                pointer.cast::<u8>(),
                vertex_bytes.len(),
            );
            vertex_buffer.Unmap(0, None);
        }
    }

    // A 64-entry shader-visible table over one buffer.
    let table_buffer = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(4096, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let descriptors = 64u32;
    let table_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: descriptors,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .expect("table heap");
    let increment = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    let cpu = table_heap.GetCPUDescriptorHandleForHeapStart();
    for i in 0..descriptors {
        srv_of_buffer(
            &device,
            &table_buffer,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + i as usize * increment as usize,
            },
            i as u64 * 4,
            16,
        );
    }
    let gpu = table_heap.GetGPUDescriptorHandleForHeapStart();

    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: descriptors,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = root_signature(
        &device,
        &[parameter],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    );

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
        RTVFormats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        DSVFormat: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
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
    let scissor = RECT {
        left: 0,
        top: 0,
        right: 32,
        bottom: 32,
    };
    let (_allocator, list) = allocator_and_list(&device);
    list.OMSetRenderTargets(1, Some(&rtv), false, None);
    list.RSSetViewports(&[viewport]);
    list.RSSetScissorRects(&[scissor]);
    list.IASetVertexBuffers(0, Some(&[vertex_view]));
    list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list.SetDescriptorHeaps(&[Some(table_heap.clone())]);
    list.SetGraphicsRootSignature(&root);
    list.SetPipelineState(&pipeline);

    let mut record = |count: u32| {
        for _ in 0..count {
            list.SetGraphicsRootDescriptorTable(0, gpu);
            list.DrawInstanced(3, 1, 0, 0);
        }
    };
    record(200);
    let ops = 5_000;
    let ns = best_ns(5, ops, || record(ops));
    println!("BENCH 2 descriptor table (64 entries) + draw: {ns:.1} ns/call");
    list.Close().expect("Close");
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_3_copy_and_barrier() {
    let Some(device) = test_device() else { return };
    let src = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(1 << 20, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(1 << 20, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let barrier_resource = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let (_allocator, list) = allocator_and_list(&device);

    let mut copy = |count: u32, list: &ID3D12GraphicsCommandList| {
        for i in 0..count {
            list.CopyBufferRegion(&dst, (i as u64 % 64) * 16, &src, (i as u64 % 64) * 16, 16);
        }
    };
    copy(1000, &list);
    let ops = 100_000;
    let ns = best_ns(3, ops, || copy(ops, &list));
    println!("BENCH 3a CopyBufferRegion: {ns:.1} ns/call");

    let mut barrier = |count: u32| {
        let mut before = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let mut after = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        for _ in 0..count {
            list.ResourceBarrier(&[transition(&barrier_resource, before, after)]);
            std::mem::swap(&mut before, &mut after);
        }
    };
    barrier(1000);
    let ns = best_ns(3, ops, || barrier(ops));
    println!("BENCH 3b ResourceBarrier (transition): {ns:.1} ns/call");
    list.Close().expect("Close");
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_4_execute_command_lists() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let event = CreateEventW(None, false, false, None).expect("event");

    let make_closed = || {
        let (allocator, list) = allocator_and_list(&device);
        list.Close().expect("Close");
        let command_list: ID3D12CommandList = list.cast().expect("command list");
        (allocator, command_list)
    };
    let (_a1, one) = make_closed();
    let many: Vec<(ID3D12CommandAllocator, ID3D12CommandList)> =
        (0..32).map(|_| make_closed()).collect();
    let many_lists: Vec<Option<ID3D12CommandList>> =
        many.iter().map(|(_, list)| Some(list.clone())).collect();

    // Waits until everything submitted so far ran, outside the timed region:
    // each sample times one submission from an idle queue, so driver queue
    // backpressure never leaks into the number.
    let mut signal = 0u64;
    let mut drain = |queue: &ID3D12CommandQueue| {
        signal += 1;
        queue.Signal(&fence, signal).expect("Signal");
        fence
            .SetEventOnCompletion(signal, event)
            .expect("SetEventOnCompletion");
        assert_eq!(WaitForSingleObject(event, 30_000), WAIT_OBJECT_0, "drain");
    };
    let mut measure = |lists: &[Option<ID3D12CommandList>], samples: u32| {
        let mut best = f64::MAX;
        for _ in 0..samples {
            drain(&queue);
            let start = Instant::now();
            queue.ExecuteCommandLists(lists);
            best = best.min(start.elapsed().as_nanos() as f64);
        }
        best
    };
    let ns_one = measure(&[Some(one.clone())], 100);
    println!("BENCH 4a ExecuteCommandLists (1 empty list): {ns_one:.1} ns/submit");
    let ns_many = measure(&many_lists, 100);
    println!("BENCH 4b ExecuteCommandLists (32 empty lists): {ns_many:.1} ns/submit");

    // No wait on the submit path: queue a long-running submission, then time
    // empty submissions behind it. A wait-for-idle would make the first ones
    // take the whole GPU time of the heavy work.
    let (_allocator, heavy) = allocator_and_list(&device);
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = root_signature(&device, &[parameter], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let pso = compute_pso(&device, &root);
    let uav = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    heavy.SetComputeRootSignature(&root);
    heavy.SetPipelineState(&pso);
    heavy.SetComputeRootUnorderedAccessView(0, unsafe { uav.GetGPUVirtualAddress() });
    let heavy_start = Instant::now();
    for _ in 0..50_000 {
        heavy.Dispatch(1, 1, 1);
    }
    let record_heavy = heavy_start.elapsed();
    heavy.Close().expect("Close");
    let heavy_list: ID3D12CommandList = heavy.cast().expect("command list");
    queue.ExecuteCommandLists(&[Some(heavy_list)]);
    let mut worst = std::time::Duration::ZERO;
    let start = Instant::now();
    for _ in 0..100 {
        let at = Instant::now();
        queue.ExecuteCommandLists(&[Some(one.clone())]);
        worst = worst.max(at.elapsed());
    }
    let behind = start.elapsed();
    println!(
        "BENCH 4c 100 submits queued behind heavy work (recorded in {record_heavy:?}): total {behind:?}, worst {worst:?} (a wait would be GPU-bound)"
    );
    // The queue's teardown waits for the heavy work (never the submit path).
    drop(queue);
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_6_address_resolution_many_resources() {
    let Some(device) = test_device() else { return };
    // A frame's worth of live buffers: resolving a GPU address must not walk
    // them all.
    const RESOURCES: usize = 2048;
    let buffers: Vec<ID3D12Resource> = (0..RESOURCES)
        .map(|_| {
            committed(
                &device,
                heap(D3D12_HEAP_TYPE_UPLOAD),
                buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
        })
        .collect();
    let addresses: Vec<u64> = buffers
        .iter()
        .map(|buffer| buffer.GetGPUVirtualAddress())
        .collect();
    if addresses.iter().any(|address| *address == 0) {
        eprintln!("skipping: buffers have no GPU virtual address");
        return;
    }
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = root_signature(&device, &[parameter], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let pso = compute_pso(&device, &root);
    let (_allocator, list) = allocator_and_list(&device);
    list.SetComputeRootSignature(&root);
    list.SetPipelineState(&pso);
    let mut next = 0usize;
    let mut record = |count: u32| {
        for _ in 0..count {
            // A different address every time: the bind cannot be cached.
            list.SetComputeRootUnorderedAccessView(0, addresses[next % RESOURCES]);
            next += 1;
            list.Dispatch(1, 1, 1);
        }
    };
    record(2000);
    let ops = 20_000;
    let ns = best_ns(3, ops, || record(ops));
    println!(
        "BENCH 6 address resolution among {RESOURCES} live buffers (bind + dispatch): {ns:.1} ns/draw"
    );
    list.Close().expect("Close");
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_5_frame_loop() {
    let Some(device) = test_device() else { return };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let event = CreateEventW(None, false, false, None).expect("event");

    let uav = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        buffer_desc(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let address = unsafe { uav.GetGPUVirtualAddress() };
    let parameter = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root = root_signature(&device, &[parameter], D3D12_ROOT_SIGNATURE_FLAG_NONE);
    let pso = compute_pso(&device, &root);

    let run = |depth: u64, frames: u64| {
        let lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> =
            (0..depth).map(|_| allocator_and_list(&device)).collect();
        // The lists are made open; Reset wants them closed.
        for (_, list) in &lists {
            list.Close().expect("Close");
        }
        let mut record = std::time::Duration::ZERO;
        let mut submit = std::time::Duration::ZERO;
        let mut wait = std::time::Duration::ZERO;
        for frame in 0..frames {
            let slot = (frame % depth) as usize;
            let (allocator, list) = &lists[slot];
            if frame >= depth {
                let at = Instant::now();
                fence
                    .SetEventOnCompletion(frame - depth + 1, event)
                    .expect("SetEventOnCompletion");
                let result = WaitForSingleObject(event, 30_000);
                assert_eq!(
                    result, WAIT_OBJECT_0,
                    "the GPU did not reach the frame's fence"
                );
                wait += at.elapsed();
            }
            let at = Instant::now();
            list.Reset(allocator, None::<&ID3D12PipelineState>)
                .expect("Reset");
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            for _ in 0..100 {
                list.SetComputeRootUnorderedAccessView(0, address);
                list.Dispatch(1, 1, 1);
            }
            list.Close().expect("Close");
            record += at.elapsed();
            let at = Instant::now();
            let command_list: ID3D12CommandList = list.cast().expect("command list");
            queue.ExecuteCommandLists(&[Some(command_list)]);
            queue.Signal(&fence, frame + 1).expect("Signal");
            submit += at.elapsed();
        }
        // Drain.
        fence
            .SetEventOnCompletion(frames, event)
            .expect("SetEventOnCompletion");
        WaitForSingleObject(event, 30_000);
        let frames = frames as f64;
        println!(
            "BENCH 5 depth {depth}: mean CPU frame {:.1} us (record {:.1} us, submit {:.1} us), mean wait {:.1} us",
            (record + submit).as_secs_f64() * 1e6 / frames,
            record.as_secs_f64() * 1e6 / frames,
            submit.as_secs_f64() * 1e6 / frames,
            wait.as_secs_f64() * 1e6 / frames,
        );
    };
    // Twice per depth: the better run is the less perturbed one.
    run(1, 300);
    run(3, 300);
    run(1, 300);
    run(3, 300);
    CloseHandle(event);
}
