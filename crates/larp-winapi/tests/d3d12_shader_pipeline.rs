#![cfg(not(windows))]

//! Shaders through the production renderer: the two container kinds
//! pipeline creation receives, and a real Vulkan draw/dispatch read back.
//!
//! The renderer hands `d3d12_pso` one of two DXBC containers (see
//! `d3d12_shader::Program`):
//!
//! * a **console container**, whose `DXIL` part carries the console's native
//!   GFX10 programs - `larp-shader` lowers those to SPIR-V;
//! * a **host DXIL container**, what `larp-shader::emit` writes for the host
//!   D3D12 path - a PC DXIL program around LLVM bitcode with no console
//!   program. Nothing on this machine turns DXIL into SPIR-V (`dxc` compiles
//!   HLSL only), so pipeline creation diagnoses it once and leaves a stub.
//!
//! These tests compile the same HLSL twice with the native `dxc`:
//!
//! * to a **DXIL container**, to prove the honest host-DXIL outcome: a stub
//!   pipeline, never a panic;
//! * to **SPIR-V**, to prove the rest of the production path is real - a
//!   `VkPipeline` from `CreateGraphicsPipelineState`/`CreateComputePipelineState`,
//!   a command list, and a readback of the pixels and buffer it wrote.
//!
//! The renderer's own console container needs game data to make, so the
//! console-to-SPIR-V lowering is covered where it lives (`larp-shader`'s
//! tests); what is proven here is the facade around it. A test skips cleanly
//! when there is no Vulkan device or no native `dxc` (named in the output).

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::ptr::{null, null_mut};

use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

const CS: &str = r#"
RWStructuredBuffer<uint> Out;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x * 2u + 1u; }
"#;

// A full-screen triangle from SV_VertexID (no vertex buffer, no input layout):
// the centre pixel is covered for every wind.
const VS: &str = r#"
struct VSOut { float4 pos : SV_Position; };
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    o.pos = float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0);
    return o;
}
"#;

const PS: &str = r#"
float4 main() : SV_Target { return float4(0.0, 1.0, 0.0, 1.0); }
"#;

fn test_device() -> Option<ID3D12Device> {
    match ID3D12Device::new() {
        Ok(device) => Some(device),
        Err(_) => {
            eprintln!("skipping: no Vulkan device");
            None
        }
    }
}

/// The native `dxc` (the Linux SPIR-V compiler this port uses for replacement
/// shaders): `$DXC`, then the tree's tool, then `PATH`.
fn dxc() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("DXC") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let known = PathBuf::from("/home/joey/gta6/larp-tools/bin/dxc");
    if known.is_file() {
        return Some(known);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join("dxc"))
        .find(|candidate| candidate.is_file())
}

/// A scratch folder under the test target (never the system temporary
/// folder).
fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/tmp"));
    let dir = base.join(format!(
        "larp-shader-pipeline-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch folder");
    dir
}

/// Compiles `hlsl` with `dxc`, returning the output bytes. `spirv` selects
/// `-spirv`; otherwise a DXIL container.
fn compile(dxc: &PathBuf, name: &str, profile: &str, hlsl: &str, spirv: bool) -> Vec<u8> {
    let dir = scratch(name);
    let source = dir.join(format!("{name}.hlsl"));
    let output = dir.join(if spirv { format!("{name}.spv") } else { format!("{name}.dxil") });
    std::fs::write(&source, hlsl).expect("write HLSL");
    let mut command = std::process::Command::new(dxc);
    command.args(["-T", profile, "-E", "main"]);
    if spirv {
        command.args(["-spirv", "-fspv-target-env=vulkan1.3"]);
    }
    command.arg("-Fo").arg(&output).arg(&source);
    let result = command.output().expect("run dxc");
    assert!(
        result.status.success(),
        "dxc failed for {name} ({profile}):\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = std::fs::read(&output).expect("the shader dxc wrote");
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

fn heap(ty: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }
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

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

/// The COM cast of a command list into the array `ExecuteCommandLists` takes.
fn execute(queue: &ID3D12CommandQueue, list: ID3D12GraphicsCommandList) {
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
}

/// A root signature with one root UAV descriptor at register 0, the binding
/// a structured buffer at `u0` uses.
fn root_uav(device: &ID3D12Device) -> ID3D12RootSignature {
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
    serialize_root(device, &signature)
}

fn serialize_root(device: &ID3D12Device, signature: &D3D12_ROOT_SIGNATURE_DESC) -> ID3D12RootSignature {
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(signature, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .expect("D3D12SerializeRootSignature")
    };
    let blob = blob.expect("a blob");
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature")
}

/// Host DXIL from `dxc` is not SPIR-V and nothing here translates it: the
/// compute pipeline is a stub, with the warning logged once, and creation
/// does not panic.
#[test]
fn host_dxil_compute_is_diagnosed_as_a_stub() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let container = compile(&dxc, "host_cs", "cs_6_6", CS, false);
    assert_eq!(&container[..4], b"DXBC", "dxc writes a DXBC container");
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        CS: bytecode(&container),
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("a stub is still a pipeline");
    assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Stub);
    assert!(pipeline.pipeline_state().pipeline.is_none());
    // The same container again: the cached diagnosis is reused, still a stub.
    let again: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("still a pipeline");
    assert_eq!(again.pipeline_state().kind, PipelineKind::Stub);
}

/// Host DXIL for VS + PS is likewise diagnosed: a stub, never a panic.
#[test]
fn host_dxil_graphics_is_diagnosed_as_a_stub() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let vs = compile(&dxc, "host_vs", "vs_6_6", VS, false);
    let ps = compile(&dxc, "host_ps", "ps_6_6", PS, false);
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        VS: bytecode(&vs),
        PS: bytecode(&ps),
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&desc) }.expect("a stub is still a pipeline");
    assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Stub);
}

/// A compute shader compiled by `dxc` to SPIR-V runs through the production
/// renderer: a real `VkPipeline`, a dispatch, and `i * 2 + 1` read back.
#[test]
fn dxc_spirv_compute_dispatch_writes_i_times_2_plus_1() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let spirv = compile(&dxc, "cs_spirv", "cs_6_6", CS, true);
    let root = root_uav(&device);
    let pipeline_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: bytecode(&spirv),
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&pipeline_desc) }.expect("CreateComputePipelineState");
    assert_eq!(
        pipeline.pipeline_state().kind,
        PipelineKind::Compute,
        "dxc's SPIR-V makes a real compute pipeline"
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
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(0, storage.GetGPUVirtualAddress());
        list.Dispatch(4, 1, 1);
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &storage, 0, 16);
        list.Close().expect("Close");
    }
    execute(&queue, list);
    wait_for(&queue, &fence, 1);

    let result = map_read(&readback, 16);
    let values: Vec<u32> = result
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    assert_eq!(values, vec![1, 3, 5, 7], "the shader writes i * 2 + 1");
}

/// A vertex + pixel shader pair compiled by `dxc` to SPIR-V paints a known
/// pixel through a real graphics pipeline and a command list.
#[test]
fn dxc_spirv_graphics_draw_paints_a_known_pixel() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let vs = compile(&dxc, "vs_spirv", "vs_6_6", VS, true);
    let ps = compile(&dxc, "ps_spirv", "ps_6_6", PS, true);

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

    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: null(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let root = serialize_root(&device, &signature);

    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    let pipeline_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: bytecode(&vs),
        PS: bytecode(&ps),
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: TRUE,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
        DSVFormat: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&pipeline_desc) }.expect("CreateGraphicsPipelineState");
    assert_eq!(
        pipeline.pipeline_state().kind,
        PipelineKind::Graphics,
        "dxc's SPIR-V makes a real graphics pipeline"
    );

    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 32.0,
        Height: 32.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT { left: 0, top: 0, right: 32, bottom: 32 };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[scissor]);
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
    execute(&queue, list);
    wait_for(&queue, &fence, 1);

    let pixels = map_read(&readback, 256 * 17);
    let row = &pixels[256 * 16..];
    // The full-screen triangle paints the centre green over the red clear.
    assert_eq!(&row[4 * 16..4 * 17], &[0, 255, 0, 255], "the pixel shader's colour");
}

/// Prints the measured costs behind the two paths (run with `--nocapture`):
/// what a host-DXIL diagnosis costs cold and from the in-process cache, and
/// what a real `VkPipeline` from dxc's SPIR-V costs. There is no DXIL
/// translation to time - that is the point of the diagnosis - so the cold
/// figure is the classification plus the one warning, and the warm figure is
/// the same container served from the cache.
#[test]
fn cost_report() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    use std::time::Instant;

    // Host DXIL: cold diagnosis, then the cached answer.
    let dxil = compile(&dxc, "cost_cs_dxil", "cs_6_6", CS, false);
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        CS: bytecode(&dxil),
        ..Default::default()
    };
    let cold = Instant::now();
    let _: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("stub");
    let cold = cold.elapsed();

    let rounds = 2_000u32;
    let started = Instant::now();
    for _ in 0..rounds {
        let _: ID3D12PipelineState =
            unsafe { device.CreateComputePipelineState(&desc) }.expect("stub");
    }
    let warm = started.elapsed() / rounds;

    // The real path: a VkPipeline from dxc's SPIR-V, through the facade.
    let spirv = compile(&dxc, "cost_cs_spirv", "cs_6_6", CS, true);
    let root = root_uav(&device);
    let real_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: bytecode(&spirv),
        ..Default::default()
    };
    let rounds = 50u32;
    let started = Instant::now();
    for _ in 0..rounds {
        let pipeline: ID3D12PipelineState =
            unsafe { device.CreateComputePipelineState(&real_desc) }.expect("real");
        assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Compute);
    }
    let pipeline_cost = started.elapsed() / rounds;

    eprintln!(
        "costs: host-DXIL diagnosis cold {cold:?}, warm {warm:?}; \
         dxc SPIR-V compute pipeline {pipeline_cost:?} (mean of {rounds})"
    );
}

/// A depth-only pipeline (a vertex stage and no pixel stage) builds with a
/// null fragment stage instead of a stub.
#[test]
fn a_depth_only_graphics_pipeline_builds_with_a_null_fragment_stage() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let vs = compile(&dxc, "depth_vs", "vs_6_6", VS, true);
    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: null(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let root = serialize_root(&device, &signature);
    let pipeline_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        VS: bytecode(&vs),
        // No PS: a depth-only pass.
        PS: D3D12_SHADER_BYTECODE::default(),
        RasterizerState: D3D12_RASTERIZER_DESC {
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: TRUE,
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: TRUE,
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 0,
        DSVFormat: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&pipeline_desc) }.expect("CreateGraphicsPipelineState");
    assert_eq!(
        pipeline.pipeline_state().kind,
        PipelineKind::Graphics,
        "a vertex stage and no pixel stage builds a depth-only pipeline"
    );
}

// A vertex shader that reads a vertex buffer (position + colour) instead of
// synthesising the position from `SV_VertexID`: the input layout, the DXGI
// formats and the offsets are what the facade's vertex-input state must map
// for the readback to be right.
const VB_VS: &str = r#"
struct VSIn { float3 pos : POSITION; float4 col : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR; };
VSOut main(VSIn input) {
    VSOut output;
    output.pos = float4(input.pos, 1.0);
    output.col = input.col;
    return output;
}
"#;

const VB_PS: &str = r#"
float4 main(float4 col : COLOR) : SV_Target { return col; }
"#;

/// Two triangles covering the target, red at x = -1 and green at x = +1, so
/// the readback proves the position and colour attributes arrived in the
/// right slots (a swapped or mis-strided layout reads the wrong colours) and
/// that the interpolator ran (the middle is a blend, not either end).
#[test]
fn a_vertex_buffer_of_position_and_colour_draws_interpolated_pixels() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    let vs = compile(&dxc, "vb_vs", "vs_6_6", VB_VS, true);
    let ps = compile(&dxc, "vb_ps", "ps_6_6", VB_PS, true);

    let target = committed(
        &device,
        heap(D3D12_HEAP_TYPE_DEFAULT),
        texture_desc(8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        D3D12_RESOURCE_STATE_COMMON,
    );
    let readback = committed(
        &device,
        heap(D3D12_HEAP_TYPE_READBACK),
        buffer_desc(8 * 256, D3D12_RESOURCE_FLAG_NONE),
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

    // POSITION (R32G32B32) at offset 0, COLOR (R32G32B32A32) at offset 12:
    // a 28-byte vertex.
    let position = std::ffi::CString::new("POSITION").unwrap();
    let colour = std::ffi::CString::new("COLOR").unwrap();
    let elements = [
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: larp_winapi::core::PCSTR(position.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: larp_winapi::core::PCSTR(colour.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 12,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
    ];
    let layout = D3D12_INPUT_LAYOUT_DESC {
        pInputElementDescs: elements.as_ptr(),
        NumElements: elements.len() as u32,
    };

    let signature = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 0,
        pParameters: null(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let root = serialize_root(&device, &signature);
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    let pipeline_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: bytecode(&vs),
        PS: bytecode(&ps),
        InputLayout: layout,
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: TRUE,
            ..Default::default()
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
    assert_eq!(
        pipeline.pipeline_state().kind,
        PipelineKind::Graphics,
        "the vertex-input pipeline must build"
    );

    // Six vertices: two triangles, red on the left edge and green on the
    // right edge.
    let red = [1.0f32, 0.0, 0.0, 1.0];
    let green = [0.0f32, 1.0, 0.0, 1.0];
    let corners: [(f32, f32, [f32; 4]); 6] = [
        (-1.0, -1.0, red),
        (1.0, -1.0, green),
        (-1.0, 1.0, red),
        (-1.0, 1.0, red),
        (1.0, -1.0, green),
        (1.0, 1.0, green),
    ];
    let mut vertices = Vec::with_capacity(6 * 28);
    for (x, y, colour) in corners {
        for value in [x, y, 0.0] {
            vertices.extend_from_slice(&value.to_le_bytes());
        }
        for value in colour {
            vertices.extend_from_slice(&value.to_le_bytes());
        }
    }
    let vertex_buffer = committed(
        &device,
        heap(D3D12_HEAP_TYPE_UPLOAD),
        buffer_desc(vertices.len() as u64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    {
        let mut pointer: *mut c_void = null_mut();
        unsafe {
            vertex_buffer
                .Map(0, None, Some(&mut pointer))
                .expect("map the vertex buffer");
            std::ptr::copy_nonoverlapping(
                vertices.as_ptr(),
                pointer.cast::<u8>(),
                vertices.len(),
            );
            vertex_buffer.Unmap(0, None);
        }
    }
    let view = D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: vertex_buffer.GetGPUVirtualAddress(),
        SizeInBytes: vertices.len() as u32,
        StrideInBytes: 28,
    };

    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 8.0,
        Height: 8.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT { left: 0, top: 0, right: 8, bottom: 8 };
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[viewport]);
        list.RSSetScissorRects(&[scissor]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.IASetVertexBuffers(0, Some(&[view]));
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.DrawInstanced(6, 1, 0, 0);
        list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let destination = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 8,
                        Height: 8,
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
    execute(&queue, list);
    wait_for(&queue, &fence, 1);

    let pixels = map_read(&readback, 256 * 5);
    let row = &pixels[256 * 4..];
    let pixel = |x: usize| {
        let at = 4 * x;
        [row[at], row[at + 1], row[at + 2], row[at + 3]]
    };
    // The edge pixels are the vertex colours; the middle is their blend, so
    // the colour attribute and the interpolator both ran.
    let left = pixel(0);
    let right = pixel(7);
    let middle = pixel(4);
    assert!(left[0] > 200 && left[1] < 60, "left is red, got {left:?}");
    assert!(right[1] > 200 && right[0] < 60, "right is green, got {right:?}");
    assert!(
        middle[0] > 60 && middle[0] < 200 && middle[1] > 60 && middle[1] < 200,
        "the middle is an interpolation of red and green, got {middle:?}"
    );
    assert_eq!(left[3], 255, "alpha passes through");
}

/// The SPIR-V path's pipeline-creation costs (run with `--nocapture`): the
/// first pipeline a process makes (cold: reflection plus the driver's compile
/// into the shared `VkPipelineCache`) and repeats of the same description
/// (warm: module creation, reflection and a cache hit). Translation itself is
/// behind the shader cache and is a cache hit after the first call, so the
/// difference is the driver's compile.
#[test]
fn spirv_pipeline_creation_costs() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    use std::time::Instant;

    let spirv = compile(&dxc, "cost_spirv", "cs_6_6", CS, true);
    let root = root_uav(&device);
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: bytecode(&spirv),
        ..Default::default()
    };
    let cold = Instant::now();
    let first: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("cold pipeline");
    let cold = cold.elapsed();
    assert_eq!(first.pipeline_state().kind, PipelineKind::Compute);

    let rounds = 200u32;
    let started = Instant::now();
    for _ in 0..rounds {
        let pipeline: ID3D12PipelineState =
            unsafe { device.CreateComputePipelineState(&desc) }.expect("warm pipeline");
        assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Compute);
    }
    let warm = started.elapsed() / rounds;
    eprintln!(
        "SPIR-V compute pipeline: cold {cold:?}, warm {warm:?} \
         (mean of {rounds}; reflection runs on every creation, the driver compile is cached)"
    );
}

/// A shader whose buffer sits at its own set-0 binding (dxc puts `register(u3)`
/// at binding 3): the facade reflects that binding, maps its one root
/// parameter onto it, and the dispatch writes through the buffer the root bind
/// named. This is the interface-alignment proof: binding 3, not the root
/// parameter's ordinal 0, is where the descriptor must land.
#[test]
fn a_shader_reads_the_binding_its_own_reflection_declares() {
    let Some(device) = test_device() else { return };
    let Some(dxc) = dxc() else {
        eprintln!("skipping: no native dxc");
        return;
    };
    const BOUND_CS: &str = r#"
RWStructuredBuffer<uint> Out : register(u3);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { Out[id.x] = id.x + 40u; }
"#;
    let spirv = compile(&dxc, "bound_cs", "cs_6_6", BOUND_CS, true);
    // The root signature's parameter 0 is the buffer; its D3D12 register is
    // irrelevant to the facade's mapping (the shader's reflection decides the
    // Vulkan binding).
    let root = root_uav(&device);
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: bytecode(&spirv),
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("pipeline");
    assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Compute);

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
    let queue = queue(&device);
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let (_allocator, list) = allocator_and_list(&device);
    unsafe {
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(0, storage.GetGPUVirtualAddress());
        list.Dispatch(2, 1, 1);
        list.ResourceBarrier(&[transition(&storage, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &storage, 0, 8);
        list.Close().expect("Close");
    }
    execute(&queue, list);
    wait_for(&queue, &fence, 1);
    let result = map_read(&readback, 8);
    let values: Vec<u32> = result
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    assert_eq!(values, vec![40, 41], "the root bind reached binding 3");
}
