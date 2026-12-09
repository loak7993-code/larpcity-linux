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
