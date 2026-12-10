//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `larp-gpu`.

use std::ffi::c_void;

use larp_gpu::device::{self, configure_virtual_memory};
use larp_gpu::object::{HRESULT, Iid, Object};
use larp_gpu::root::{create_deserializer, serialize, serialize_versioned};

use crate::{HleExport, HleModule, hle_export_win64_as};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "win64" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    larp_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
    larp_gpu::on_failure(host_gpu_failed);
    device::create(adapter, parameters, iid, out)
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    super::gameinput::shutdown();
    larp_loader::log_crash(&format!("larp: host GPU failure: {what}"));
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines in
/// `pipelines` (beside it, `<cache>/pipelines`, unless the user names
/// another folder: `LARP_PIPELINE_CACHE_DIR`).
pub fn use_shader_cache(dir: std::path::PathBuf, pipelines: std::path::PathBuf) {
    larp_gpu::pipeline::use_pipeline_cache(pipelines);
    larp_gpu::shader_cache::use_shader_cache(dir);
}

pub use larp_gpu::pipeline::{
    configure_graphics_pipeline_residency, render_phases_hooked, save_pipeline_cache, stacks_at_stall,
    wait_until_all_made,
};
/// Our own compiled shaders in place of translations, for the run's start and the offline
/// translator.
pub use larp_gpu::shader_replace;

/// Caps implicit swapchain sizing (used when no explicit resolution was requested)
/// so a high-res UI overlay plane does not inflate a default Series S swapchain to 4K.
pub fn set_default_present_cap(width: u32, height: u32) {
    larp_gpu::set_default_present_cap(width, height);
}

/// The title's watchdog heartbeat is at `at`: it is fed while the title's
/// threads wait for pipelines.
pub fn feed_watchdog_at(at: usize) {
    larp_gpu::pipeline::feed_watchdog_at(at);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            hle_export_win64_as!("D3D12ConfigureVirtualMemoryX", configure_virtual_memory),
            hle_export_win64_as!("D3D12XboxCreateDevice", create_device),
            hle_export_win64_as!("D3D12SerializeRootSignature", serialize),
            hle_export_win64_as!("D3D12SerializeVersionedRootSignature", serialize_versioned),
            // The AMD upscaler's (Series S).
            hle_export_win64_as!("D3D12CreateRootSignatureDeserializer", create_deserializer),
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

/// Win64 entry points of the exports above: each repeats its export's exact
/// prototype and forwards to the implementation (`larp-gpu`'s for the
/// serializers and virtual memory), so the title's arguments are placed by
/// the Win64 rules no matter how the implementation is declared.
#[cfg(all(not(windows), target_arch = "x86_64"))]
mod win64 {
    use super::*;

    crate::hle_win64! {
        fn configure_virtual_memory(config: *mut larp_gpu::device::VirtualMemory) -> HRESULT;
        fn create_device(adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const Object) -> HRESULT;
        fn serialize(desc: *const larp_gpu::root::Desc, version: u32, blob: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT;
        fn serialize_versioned(desc: *const larp_gpu::root::VersionedDesc, blob: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT;
        fn create_deserializer(blob: *const u8, size: usize, iid: *const Iid, out: *mut *mut c_void) -> HRESULT;
    }
}

/// Computes the experimental title-side HUD dimensions selected in settings.
pub use larp_gpu::hud_layout::{
    enable_live, selected_edges, selected_virtual_size, set_active_virtual_size, virtual_hud,
};

/// The round trip the upscaler needs: a root signature the title
/// serialized comes back through `D3D12CreateRootSignatureDeserializer`
/// with its parameters and samplers intact.
#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;
    use larp_winapi::Win32::Graphics::Direct3D12 as d3d12;

    /// `IID_ID3D12RootSignatureDeserializer` in memory order.
    const DESERIALIZER_IID: Iid = [
        0x7b, 0x64, 0xab, 0x34, 0xc8, 0x3c, 0xac, 0x46, 0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45,
        0xc0, 0x46,
    ];

    #[test]
    fn a_serialized_root_signature_round_trips_through_the_deserializer() {
        let constants = d3d12::D3D12_ROOT_PARAMETER {
            ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                Constants: d3d12::D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 2,
                    RegisterSpace: 1,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
        };
        let mut sampler = d3d12::D3D12_STATIC_SAMPLER_DESC::default();
        sampler.ShaderRegister = 5;
        sampler.RegisterSpace = 2;
        sampler.ShaderVisibility = d3d12::D3D12_SHADER_VISIBILITY_ALL;
        let desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &constants,
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let versioned = d3d12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
            Anonymous: d3d12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_0: desc },
        };
        let mut blob: Option<d3d12::ID3DBlob> = None;
        let mut error: Option<d3d12::ID3DBlob> = None;
        // SAFETY: a live description and out parameters.
        unsafe {
            d3d12::D3D12SerializeVersionedRootSignature(&versioned, &mut blob, Some(&mut error))
        }
        .expect("serialized");
        let blob = blob.expect("a blob");
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        }
        .to_vec();

        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: the blob bytes and an out pointer.
        let hr = unsafe {
            create_deserializer(
                bytes.as_ptr(),
                bytes.len(),
                &DESERIALIZER_IID as *const Iid,
                &mut out,
            )
        };
        assert_eq!(hr, 0, "S_OK");
        assert!(!out.is_null());

        // The vtable's `GetRootSignatureDesc` (slot 3) and `Release` (slot 2).
        // SAFETY: our deserializer object and its static table.
        let table = unsafe { *(out.cast::<*const *const ()>()) };
        let get: extern "win64" fn(*const Object) -> *const d3d12::D3D12_ROOT_SIGNATURE_DESC =
            unsafe { std::mem::transmute(*table.add(3)) };
        // SAFETY: a live deserializer and description.
        let got = unsafe { &*get(out.cast::<Object>()) };
        assert_eq!(got.NumParameters, 1);
        assert_eq!(got.NumStaticSamplers, 1);
        // SAFETY: the arrays are as long as the counts.
        unsafe {
            let param = &*got.pParameters;
            assert_eq!(
                param.ParameterType,
                d3d12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
            );
            assert_eq!(param.Anonymous.Constants.ShaderRegister, 2);
            assert_eq!(param.Anonymous.Constants.RegisterSpace, 1);
            assert_eq!(param.Anonymous.Constants.Num32BitValues, 4);
            let sampler = &*got.pStaticSamplers;
            assert_eq!(sampler.ShaderRegister, 5);
            assert_eq!(sampler.RegisterSpace, 2);
        }
        let release: extern "win64" fn(*const Object) -> u32 =
            unsafe { std::mem::transmute(*table.add(2)) };
        // SAFETY: the last reference.
        assert_eq!(unsafe { release(out.cast::<Object>()) }, 0);
    }

    #[test]
    fn a_blob_that_is_not_lrs1_is_refused() {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: a readable short buffer and an out pointer.
        let hr = unsafe {
            create_deserializer(
                b"not a root signature".as_ptr(),
                19,
                &DESERIALIZER_IID as *const Iid,
                &mut out,
            )
        };
        assert_eq!(hr, 0x8007_0057_u32 as i32, "E_INVALIDARG");
        assert!(out.is_null());
    }
}
