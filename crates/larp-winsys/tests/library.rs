//! The host-DLL path larp-hle uses: a Windows DLL name resolved to the
//! facade's native export table, with function addresses the caller can
//! transmute and call.

use larp_winsys::Win32::System::LibraryLoader::{FreeLibrary, GetProcAddress, LoadLibraryExA};

#[test]
fn the_windows_file_dlls_resolve_to_native_exports() {
    let name = b"kernel32.dll\0";
    let module = unsafe { LoadLibraryExA(name.as_ptr(), core::ptr::null_mut(), 0) };
    assert!(!module.is_null(), "kernel32.dll resolves");
    for symbol in [&b"CreateFileW\0"[..], b"ReadFile\0", b"FindFirstFileW\0", b"CloseHandle\0"] {
        let proc = unsafe { GetProcAddress(module, symbol.as_ptr()) };
        assert!(proc.is_some(), "{} resolves", String::from_utf8_lossy(symbol));
    }
    // An ordinal lookup passes MAKEINTRESOURCE, not a string: no crash.
    let ordinal = unsafe { GetProcAddress(module, 7usize as *const u8) };
    assert!(ordinal.is_none());
    assert_eq!(unsafe { FreeLibrary(module) }, 1);
}

#[test]
fn an_unknown_symbol_is_null_and_a_real_library_still_loads() {
    let name = b"kernel32.dll\0";
    let module = unsafe { LoadLibraryExA(name.as_ptr(), core::ptr::null_mut(), 0) };
    let missing = unsafe { GetProcAddress(module, b"NoSuchFunction\0".as_ptr()) };
    assert!(missing.is_none());
    let _ = unsafe { FreeLibrary(module) };

    // Outside the built-in set the facade still uses `dlopen`: libm is there.
    let libm = unsafe { LoadLibraryExA(b"libm.so.6\0".as_ptr(), core::ptr::null_mut(), 0) };
    assert!(!libm.is_null(), "libm loads through dlopen");
    let cos = unsafe { GetProcAddress(libm, b"cos\0".as_ptr()) };
    assert!(cos.is_some(), "cos resolves");
    let _ = unsafe { FreeLibrary(libm) };
}
