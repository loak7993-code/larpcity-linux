//! DXIL shaders in pipeline creation: the bridge either translates a DXBC
//! container or leaves an honest stub; it never panics.
//!
//! Every test skips cleanly when there is no Vulkan device. A console
//! container the translator handles needs game data to make, so the tests
//! here cover the failure path (garbage DXIL), the cache (the same container
//! twice) and blobs the bridge does not know; the byte sniffing and stage
//! mapping are unit tests beside the bridge.

use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;

fn test_device() -> Option<ID3D12Device> {
    match ID3D12Device::new() {
        Ok(device) => Some(device),
        Err(_) => {
            eprintln!("skipping: no Vulkan device");
            None
        }
    }
}

/// A DXBC container holding one DXIL part of `dxil`, laid out as
/// `larp-shader`'s `dxbc` module parses it: the header, the table of part
/// offsets, then the part (`DXIL`, size, data).
fn dxbc_container(dxil: &[u8]) -> Vec<u8> {
    const HEADER: usize = 0x20;
    let part = HEADER + 4; // one 4-byte offset after the header
    let total = part + 8 + dxil.len();
    let mut bytes = vec![0u8; total];
    bytes[0..4].copy_from_slice(b"DXBC");
    bytes[0x14..0x16].copy_from_slice(&1u16.to_le_bytes());
    bytes[0x16..0x18].copy_from_slice(&5u16.to_le_bytes());
    bytes[0x18..0x1c].copy_from_slice(&(total as u32).to_le_bytes());
    bytes[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
    bytes[0x20..0x24].copy_from_slice(&(part as u32).to_le_bytes());
    bytes[part..part + 4].copy_from_slice(b"DXIL");
    bytes[part + 4..part + 8].copy_from_slice(&(dxil.len() as u32).to_le_bytes());
    bytes[part + 8..].copy_from_slice(dxil);
    bytes
}

fn compute_desc(shader: &[u8]) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: shader.as_ptr().cast(),
            BytecodeLength: shader.len(),
        },
        ..Default::default()
    }
}

#[test]
fn a_garbage_dxbc_compute_shader_leaves_a_stub_pipeline() {
    let Some(device) = test_device() else { return };
    let shader = dxbc_container(b"this is not LLVM bitcode");
    let desc = compute_desc(&shader);
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateComputePipelineState(&desc) }.expect("a stub is still a pipeline");
    let state = pipeline.pipeline_state();
    assert_eq!(state.kind, PipelineKind::Stub);
    assert!(state.pipeline.is_none());

    // The same container again: the cached failure is reused, still a stub.
    let again: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }
        .expect("the cached failure is still a pipeline");
    assert_eq!(again.pipeline_state().kind, PipelineKind::Stub);
}

#[test]
fn a_garbage_dxbc_graphics_shader_leaves_a_stub_pipeline() {
    let Some(device) = test_device() else { return };
    let vs = dxbc_container(b"not vertex dxil");
    let ps = dxbc_container(b"not pixel dxil");
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState =
        unsafe { device.CreateGraphicsPipelineState(&desc) }.expect("a stub is still a pipeline");
    assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Stub);
}

#[test]
fn an_unknown_shader_blob_leaves_a_stub_pipeline_without_translating() {
    let Some(device) = test_device() else { return };
    for shader in [&b""[..], &b"not a shader"[..]] {
        let desc = compute_desc(shader);
        let pipeline: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }
            .expect("a stub is still a pipeline");
        assert_eq!(pipeline.pipeline_state().kind, PipelineKind::Stub);
    }
}
