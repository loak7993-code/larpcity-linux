//! `Win32::System::LibraryLoader`: DLL loading over
//! `dlopen`/`dlsym`/`dlclose`.
//!
//! A UTF-16 name is mapped to UTF-8 and tried as given, then with a `lib`
//! prefix and `.so` suffix (see `candidates`). Module handles are real
//! `dlopen` handles; `GetModuleHandleW` looks an already-loaded object up
//! with `RTLD_NOLOAD` so it takes no reference, as on Windows.

use core::ffi::c_void;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Mutex, OnceLock};

use crate::Win32::Foundation::{
    BOOL, ERROR_INSUFFICIENT_BUFFER, ERROR_MODULE_NOT_FOUND, FALSE, FARPROC, HANDLE, HMODULE,
    PCSTR, PCWSTR, PWSTR, TRUE, set_last_error,
};

pub type LOAD_LIBRARY_FLAGS = u32;

pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: LOAD_LIBRARY_FLAGS = 0x100;
pub const LOAD_LIBRARY_SEARCH_SYSTEM32: LOAD_LIBRARY_FLAGS = 0x800;
pub const LOAD_WITH_ALTERED_SEARCH_PATH: LOAD_LIBRARY_FLAGS = 0x8;

pub const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;
pub const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;
pub const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x1;

/// The paths of the modules loaded through this crate, for
/// `GetModuleFileNameW`.
fn modules() -> &'static Mutex<HashMap<usize, String>> {
    static MODULES: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    MODULES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn record_module(module: HMODULE, path: &str) {
    modules()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(module as usize, path.to_owned());
}

fn module_path(module: HMODULE) -> Option<String> {
    if module.is_null() || std::ptr::eq(module, main_module()) {
        return main_path();
    }
    modules()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(module as usize))
        .cloned()
}

fn main_path() -> Option<String> {
    std::env::current_exe()
        .ok()
        .map(|path| path.to_string_lossy().into_owned())
}

/// The handle `GetModuleHandleW(null)` gives: the main program.
fn main_module() -> HMODULE {
    static MAIN: OnceLock<usize> = OnceLock::new();
    *MAIN.get_or_init(|| unsafe { libc::dlopen(core::ptr::null(), libc::RTLD_NOW) } as usize)
        as HMODULE
}

fn wide_to_string(name: PCWSTR) -> Option<String> {
    if name.is_null() {
        return None;
    }
    let mut len = 0usize;
    while unsafe { *name.add(len) } != 0 {
        len += 1;
        if len > 32_768 {
            break;
        }
    }
    let units = unsafe { core::slice::from_raw_parts(name, len) };
    Some(String::from_utf16_lossy(units))
}

fn ansi_to_string(name: PCSTR) -> Option<String> {
    if name.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(name.cast()) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// The names to try for `name`: as given, then, for a bare file name, with
/// a `lib` prefix and `.so` suffix (the usual Unix spellings).
fn candidates(name: &str) -> Vec<String> {
    let mut out = vec![name.to_owned()];
    if !name.contains('/') && !name.contains('\\') {
        if !name.contains('.') {
            out.push(format!("{name}.so"));
            if !name.starts_with("lib") {
                out.push(format!("lib{name}.so"));
            }
        }
        if !name.starts_with("lib") {
            out.push(format!("lib{name}"));
        }
    }
    out
}

fn open_library(name: &str) -> Option<HMODULE> {
    for candidate in candidates(name) {
        let Ok(candidate) = CString::new(candidate) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(candidate.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            record_module(handle, &candidate.to_string_lossy());
            return Some(handle);
        }
    }
    None
}

fn existing_library(name: &str) -> HMODULE {
    for candidate in candidates(name) {
        let Ok(candidate) = CString::new(candidate) else {
            continue;
        };
        // RTLD_NOLOAD: only if it is loaded, and without a new reference.
        let handle =
            unsafe { libc::dlopen(candidate.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if !handle.is_null() {
            record_module(handle, &candidate.to_string_lossy());
            return handle;
        }
    }
    set_last_error(ERROR_MODULE_NOT_FOUND);
    core::ptr::null_mut()
}

/// Loads a library by wide name.
///
/// # Safety
/// As Win32: `lplibfilename` must be a NUL-terminated wide string.
pub unsafe fn LoadLibraryW(lplibfilename: PCWSTR) -> HMODULE {
    let Some(name) = wide_to_string(lplibfilename) else {
        set_last_error(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    match open_library(&name) {
        Some(module) => module,
        None => {
            set_last_error(ERROR_MODULE_NOT_FOUND);
            core::ptr::null_mut()
        }
    }
}

/// Loads a library by narrow name.
///
/// # Safety
/// As Win32: `lplibfilename` must be a NUL-terminated string.
pub unsafe fn LoadLibraryA(lplibfilename: PCSTR) -> HMODULE {
    // The facade answers the Windows DLLs larp-hle forwards to the host
    // (`kernel32.dll`, `ucrtbase.dll`, the api-set names) from its native
    // export tables, so a title's file/CRT calls land there instead of on a
    // `dlopen` that cannot find them. Every other name is loaded by the
    // facade through `dlopen` just as before.
    // SAFETY: the caller passed a NUL-terminated narrow string.
    let module = unsafe {
        larp_winapi::Win32::library::sys::LoadLibraryExA(lplibfilename, None, 0)
    };
    if !module.is_null() {
        return module;
    }
    let Some(name) = ansi_to_string(lplibfilename) else {
        set_last_error(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    match open_library(&name) {
        Some(module) => module,
        None => {
            set_last_error(ERROR_MODULE_NOT_FOUND);
            core::ptr::null_mut()
        }
    }
}

/// Loads a library with flags. The flags (search-path modifiers) and the
/// file handle are ignored on Linux: `dlopen` searches the ELF paths.
///
/// # Safety
/// As Win32: `lplibfilename` must be a NUL-terminated wide string.
pub unsafe fn LoadLibraryExW(
    lplibfilename: PCWSTR,
    hfile: HANDLE,
    dwflags: LOAD_LIBRARY_FLAGS,
) -> HMODULE {
    let _ = (hfile, dwflags);
    unsafe { LoadLibraryW(lplibfilename) }
}

/// [`LoadLibraryExW`] with a narrow name.
///
/// # Safety
/// As Win32: `lplibfilename` must be a NUL-terminated string.
pub unsafe fn LoadLibraryExA(
    lplibfilename: PCSTR,
    hfile: HANDLE,
    dwflags: LOAD_LIBRARY_FLAGS,
) -> HMODULE {
    let _ = (hfile, dwflags);
    unsafe { LoadLibraryA(lplibfilename) }
}

/// A module's file name, as narrow text (UTF-8 on Linux).
///
/// # Safety
/// As Win32: `lpfilename` must be writable for `nsize` bytes.
pub unsafe fn GetModuleFileNameA(hmodule: HMODULE, lpfilename: *mut u8, nsize: u32) -> u32 {
    if lpfilename.is_null() || nsize == 0 {
        set_last_error(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path(hmodule) else {
        set_last_error(ERROR_MODULE_NOT_FOUND);
        return 0;
    };
    let bytes = path.as_bytes();
    let room = nsize as usize;
    let len = bytes.len().min(room - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), lpfilename, len);
        lpfilename.add(len).write(0);
    }
    len as u32
}

/// Thread attach/detach notices for DLLs are a Windows loader feature;
/// there is nothing to disable here, so this succeeds.
///
/// # Safety
/// As Win32: `hmod` is ignored.
pub unsafe fn DisableThreadLibraryCalls(_hmod: HMODULE) -> BOOL {
    TRUE
}

/// Finds an exported symbol.
///
/// # Safety
/// As Win32: `hmodule` must be a loaded module and `lpprocname` a
/// NUL-terminated string.
pub unsafe fn GetProcAddress(hmodule: HMODULE, lpprocname: PCSTR) -> FARPROC {
    if hmodule.is_null() || lpprocname.is_null() {
        return None;
    }
    // `MAKEINTRESOURCE(n)`: an ordinal, not a string pointer. The facade
    // keeps a per-DLL ordinal table for the built-in Windows DLLs
    // (`ws2_32.dll!#115` is `WSAStartup`); anything else has no ordinals
    // in our tables.
    if (lpprocname as usize) < 0x10000 {
        // SAFETY: the caller passed a module handle and an ordinal.
        let exported = unsafe {
            larp_winapi::Win32::library::sys::GetProcAddress(hmodule, lpprocname)
        };
        if exported.is_some() {
            return exported;
        }
        return None;
    }
    // The facade resolves the native export tables (and `dlsym`s the rest).
    // SAFETY: the caller passed a NUL-terminated symbol name.
    let exported = unsafe {
        larp_winapi::Win32::library::sys::GetProcAddress(hmodule, lpprocname)
    };
    if exported.is_some() {
        return exported;
    }
    // A built-in module is not a `dlopen` handle; the facade answered the
    // lookup (a miss is a miss).
    if larp_winapi::Win32::library::is_builtin_module(hmodule) {
        return None;
    }
    let symbol = unsafe { libc::dlsym(hmodule, lpprocname.cast()) };
    if symbol.is_null() {
        None
    } else {
        // SAFETY: a function pointer is a pointer; the caller interprets it
        // as the export's real signature, as with Win32's FARPROC.
        Some(unsafe {
            core::mem::transmute::<*mut c_void, unsafe extern "system" fn() -> isize>(symbol)
        })
    }
}

/// Unloads a module.
///
/// # Safety
/// As Win32: `hlibmodule` must be a handle from `LoadLibrary`.
pub unsafe fn FreeLibrary(hlibmodule: HMODULE) -> BOOL {
    if hlibmodule.is_null() {
        return FALSE;
    }
    modules()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(hlibmodule as usize));
    // The facade knows the built-in tables (pseudo handles that must not
    // reach `dlclose`); everything else is a real loader handle.
    // SAFETY: the caller passed a handle from `LoadLibrary`.
    let facade = unsafe { larp_winapi::Win32::library::sys::FreeLibrary(hlibmodule) };
    if facade != 0 {
        return facade.0;
    }
    if unsafe { libc::dlclose(hlibmodule) } == 0 {
        TRUE
    } else {
        FALSE
    }
}

/// The handle of a loaded module, by name; null for the main program.
///
/// # Safety
/// As Win32: `lpmodulename`, if non-null, must be a NUL-terminated wide
/// string.
pub unsafe fn GetModuleHandleW(lpmodulename: PCWSTR) -> HMODULE {
    if !lpmodulename.is_null() {
        // The built-in Windows DLLs are answered natively: hand back the
        // facade's pseudo module so `GetProcAddress` finds the tables. A
        // title that resolves an API set through GetModuleHandleW (the
        // common lazy-load pattern) must find it.
        // SAFETY: the caller passed a NUL-terminated name.
        let builtin = unsafe {
            larp_winapi::Win32::library::sys::GetModuleHandleW(lpmodulename)
        };
        if !builtin.is_null() {
            return builtin;
        }
    }
    if lpmodulename.is_null() {
        return main_module();
    }
    match wide_to_string(lpmodulename) {
        Some(name) => existing_library(&name),
        None => core::ptr::null_mut(),
    }
}

/// [`GetModuleHandleW`] with a narrow name.
///
/// # Safety
/// As Win32: `lpmodulename`, if non-null, must be a NUL-terminated string.
pub unsafe fn GetModuleHandleA(lpmodulename: PCSTR) -> HMODULE {
    if !lpmodulename.is_null() {
        // The built-in Windows DLLs are answered natively: hand back the
        // facade's pseudo module so `GetProcAddress` finds the tables.
        // SAFETY: the caller passed a NUL-terminated name.
        let builtin = unsafe {
            larp_winapi::Win32::library::sys::GetModuleHandleA(lpmodulename)
        };
        if !builtin.is_null() {
            return builtin;
        }
    }
    if lpmodulename.is_null() {
        return main_module();
    }
    match ansi_to_string(lpmodulename) {
        Some(name) => existing_library(&name),
        None => core::ptr::null_mut(),
    }
}

/// Finds a module by name or by an address inside it.
///
/// `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS` uses `dladdr`; without
/// `GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT` one `dlopen` reference
/// is taken, released by `FreeLibrary`.
///
/// # Safety
/// As Win32: `phmodule` must be writable; `lpmodulename` follows the flag.
pub unsafe fn GetModuleHandleExW(
    dwflags: u32,
    lpmodulename: PCWSTR,
    phmodule: *mut HMODULE,
) -> BOOL {
    if phmodule.is_null() {
        return FALSE;
    }
    let handle = if dwflags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
        module_from_address(lpmodulename as usize, dwflags)
    } else {
        unsafe { GetModuleHandleW(lpmodulename) }
    };
    if handle.is_null() {
        FALSE
    } else {
        unsafe { phmodule.write(handle) };
        TRUE
    }
}

fn module_from_address(address: usize, dwflags: u32) -> HMODULE {
    let mut info: libc::Dl_info = unsafe { core::mem::zeroed() };
    if unsafe { libc::dladdr(address as *const c_void, &mut info) } == 0 || info.dli_fname.is_null()
    {
        set_last_error(ERROR_MODULE_NOT_FOUND);
        return core::ptr::null_mut();
    }
    let path = unsafe { CStr::from_ptr(info.dli_fname) }
        .to_string_lossy()
        .into_owned();
    let Ok(cpath) = CString::new(path.clone()) else {
        return core::ptr::null_mut();
    };
    let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    if handle.is_null() {
        set_last_error(ERROR_MODULE_NOT_FOUND);
        return core::ptr::null_mut();
    }
    if dwflags & GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT == 0 {
        // Take the reference Windows would take; the same object comes back.
        unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW) };
    }
    record_module(handle, &path);
    handle
}

/// A module's file name, as wide text.
///
/// Returns the number of units written without the terminator; when the
/// buffer is too small, writes `nsize` units, terminates, sets
/// `ERROR_INSUFFICIENT_BUFFER` and returns `nsize`, as Win32 does.
///
/// # Safety
/// As Win32: `lpfilename` must be writable for `nsize` units.
pub unsafe fn GetModuleFileNameW(hmodule: HMODULE, lpfilename: PWSTR, nsize: u32) -> u32 {
    if lpfilename.is_null() || nsize == 0 {
        set_last_error(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path(hmodule) else {
        set_last_error(ERROR_MODULE_NOT_FOUND);
        return 0;
    };
    let wide: Vec<u16> = path.encode_utf16().collect();
    let room = nsize as usize;
    if wide.len() >= room {
        unsafe {
            core::ptr::copy_nonoverlapping(wide.as_ptr(), lpfilename, room - 1);
            lpfilename.add(room - 1).write(0);
        }
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return nsize;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(wide.as_ptr(), lpfilename, wide.len());
        lpfilename.add(wide.len()).write(0);
    }
    wide.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(name: &str) -> Vec<u16> {
        name.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn loads_a_library_and_finds_a_symbol() {
        let name = wide("libm.so.6");
        // SAFETY: a NUL-terminated name.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        assert!(
            !module.is_null(),
            "libm.so.6 should load: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: a loaded module and a NUL-terminated symbol name.
        let cos = unsafe { GetProcAddress(module, c"cos".as_ptr().cast()) };
        assert!(cos.is_some(), "libm should export cos");
        // SAFETY: the module handle was returned by LoadLibraryW.
        assert_eq!(unsafe { FreeLibrary(module) }, TRUE);
    }

    #[test]
    fn a_missing_library_is_null() {
        let name = wide("larp-there-is-no-such-library-12345");
        // SAFETY: a NUL-terminated name.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        assert!(module.is_null());
    }

    #[test]
    fn bare_names_try_the_unix_spellings() {
        assert_eq!(candidates("foo"), ["foo", "foo.so", "libfoo.so", "libfoo"]);
        // A name with a suffix is tried as given only.
        assert_eq!(candidates("libc.so.6"), ["libc.so.6"]);
    }

    #[test]
    fn the_main_module_has_a_file_name() {
        // SAFETY: a null name asks for the main program.
        let module = unsafe { GetModuleHandleW(core::ptr::null()) };
        assert!(!module.is_null());
        let mut buffer = [0u16; 4096];
        // SAFETY: a buffer of the length given.
        let length = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), buffer.len() as u32) }
            as usize;
        assert!(length > 0);
        let path = String::from_utf16_lossy(&buffer[..length]);
        assert!(path.contains('/'), "{path} should be an absolute path");
    }
}
