//! The Win64 ABI of the function pointers a title actually calls.
//!
//! Beyond the flat exports (see `win64_exports.rs`), a title reaches HLE code
//! through function addresses written into its import table by the registry
//! and through COM-style method tables whose first word points at an array of
//! function pointers. Every one of those is x86-64 Windows code calling with
//! the Win64 convention (`this` in RCX, then RDX/R8/R9, the rest on the
//! stack), while our implementations are Rust functions with their own ABI.
//! These tests call through the published addresses and tables with
//! `extern "win64"` prototypes, exactly as the title does, and check both the
//! imported function and a method on the object it returns.
//!
//! On Windows `extern "system"` is the Win64 convention, so there is nothing
//! to test there; on a non-x86-64 host the Win64 ABI cannot be named.
#![cfg(all(not(windows), target_arch = "x86_64"))]

use std::ffi::c_void;
use std::mem::transmute;

use larp_gpu::object::Iid;

/// An export as the title would reach it: looked up in the registry.
fn export(dll: &str, name: &str) -> Option<usize> {
    larp_hle::registry()
        .iter()
        .filter(|module| module.serves(dll))
        .flat_map(|module| module.exports.iter())
        .find(|export| export.name == name)
        .map(|export| export.address)
}

/// `D3D12XboxCreateDevice` through its registry address, then the returned
/// device's `QueryInterface` through its method table: an imported function
/// plus a method on the object it returns.
#[test]
fn d3d12x_create_device_and_its_query_interface_speak_win64() {
    let address = export("d3d12_xs.dll", "D3D12XboxCreateDevice")
        .expect("D3D12XboxCreateDevice is registered");
    // SAFETY: the registry holds the Win64 entry point with this prototype
    // (adapter, parameters, iid, out) -> HRESULT.
    let create: unsafe extern "win64" fn(
        *const c_void,
        *const u32,
        *const Iid,
        *mut *const c_void,
    ) -> i32 = unsafe { transmute(address) };

    let parameters = [larp_gpu::device::CHECKED_VERSION];
    let iid = &raw const larp_gpu::device::IID;
    let mut device: *const c_void = std::ptr::null();
    // SAFETY: a real parameters block and iid; room for the object pointer.
    let hr = unsafe { create(std::ptr::null(), parameters.as_ptr(), iid, &mut device) };
    assert_eq!(hr, 0, "device creation failed");
    assert!(!device.is_null(), "no device object was handed out");

    // The object's first word is its method table; slot 0 is QueryInterface,
    // called with `this` in RCX as Win64 requires.
    // SAFETY: a device object from `device::create`, alive for the process.
    let vtable = unsafe { *(device as *const *const usize) };
    let query_interface: unsafe extern "win64" fn(
        *const c_void,
        *const Iid,
        *mut *const c_void,
    ) -> i32 = unsafe { transmute(*vtable) };
    let mut again: *const c_void = std::ptr::null();
    // SAFETY: the device's own interface id.
    let hr = unsafe { query_interface(device, iid, &mut again) };
    assert_eq!(hr, 0, "QueryInterface failed through the Win64 table");
    assert_eq!(
        again, device,
        "QueryInterface handed out a different object"
    );

    // AddRef (slot 0x08) also reads `this`: a SysV table would misplace it.
    let add_ref: unsafe extern "win64" fn(*const c_void) -> u32 =
        unsafe { transmute(*vtable.add(1)) };
    // SAFETY: the device object.
    assert!(unsafe { add_ref(device) } >= 2, "AddRef did not count");
}

/// `GameInputCreate` through its registry address, then a method that reads
/// `this` on the returned object through its Win64 method table.
#[test]
fn gameinput_create_and_its_object_methods_speak_win64() {
    let address = export("gameinput.dll", "#1").expect("GameInputCreate is registered");
    // SAFETY: the registry holds the Win64 entry point with this prototype
    // (out) -> HRESULT.
    let create: unsafe extern "win64" fn(*mut *const c_void) -> i32 = unsafe { transmute(address) };

    let mut input: *const c_void = std::ptr::null();
    // SAFETY: room for the object pointer.
    assert_eq!(unsafe { create(&mut input) }, 0, "GameInputCreate failed");
    assert!(!input.is_null(), "no input object was handed out");

    // SAFETY: the input object's first word is its method table, alive for
    // the process.
    let vtable = unsafe { *(input as *const *const usize) };

    // Timestamp (0x18): `this` in RCX, returning the reading clock.
    let timestamp: unsafe extern "win64" fn(*const c_void) -> u64 =
        unsafe { transmute(*vtable.add(0x18 / 8)) };
    // SAFETY: the input object.
    let _ = unsafe { timestamp(input) };

    // FindById (0x80) dereferences `this` to walk the hub's devices. An
    // all-zero id names no device: the documented DEVICE_NOT_FOUND, which
    // proves `this` arrived in RCX and not in an argument register.
    let find_by_id: unsafe extern "win64" fn(
        *const c_void,
        *const [u8; 32],
        *mut *const c_void,
    ) -> i32 = unsafe { transmute(*vtable.add(0x80 / 8)) };
    let mut found: *const c_void = std::ptr::null();
    let id = [0u8; 32];
    // SAFETY: the id and out pointer are valid for the call.
    assert_eq!(
        unsafe { find_by_id(input, &id, &mut found) },
        0x838A_0002_u32 as i32,
        "FindById did not report DEVICE_NOT_FOUND"
    );
    assert!(found.is_null());
}

/// The console audio coprocessor: `AcpHalCreate` through the registry, then
/// its own method table (`connect`, `message_count`, `release`) through
/// Win64-typed pointers.
#[test]
fn audio_coprocessor_method_table_speaks_win64() {
    let address = export("acphal.dll", "AcpHalCreate").expect("AcpHalCreate is registered");
    // SAFETY: the registry holds the Win64 entry point with this prototype
    // (out) -> HRESULT.
    let create: unsafe extern "win64" fn(*mut *mut c_void) -> i32 = unsafe { transmute(address) };

    let mut acp: *mut c_void = std::ptr::null_mut();
    // SAFETY: room for the object pointer.
    assert_eq!(unsafe { create(&mut acp) }, 0, "AcpHalCreate failed");
    assert!(!acp.is_null(), "no audio coprocessor was handed out");

    // SAFETY: the coprocessor's first word is its method table.
    let vtable = unsafe { *(acp as *const *const usize) };

    // connect (0x00): `this` in RCX, then two counts.
    let connect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
        unsafe { transmute(*vtable) };
    // SAFETY: the coprocessor object.
    assert_eq!(unsafe { connect(acp, 2, 4) }, 0, "connect failed");

    // message_count (0x20): no messages are queued.
    let message_count: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { transmute(*vtable.add(0x20 / 8)) };
    // SAFETY: the connected coprocessor.
    assert_eq!(unsafe { message_count(acp) }, 0);

    // release (0x28): the coprocessor is boxed by `AcpHalCreate`.
    let release: unsafe extern "win64" fn(*mut c_void) =
        unsafe { transmute(*vtable.add(0x28 / 8)) };
    // SAFETY: the last reference; nothing uses the object afterwards.
    unsafe { release(acp) };
}
