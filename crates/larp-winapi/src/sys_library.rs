//! `Win32::System::LibraryLoader`: modules over Linux's `dlopen`/`dlsym`.
//!
//! A Windows module name ("nvapi64.dll") is tried as given and as the
//! Linux spellings of the same library ("libnvapi64.so", "nvapi64.so"):
//! when a real ELF library answers, its handle is the module; when none
//! does, the call returns null (a stub for the Windows-only module).
//!
//! Both faces live here because they disagree in shape: the `windows` crate
//! returns `Result`s and takes `Option`s (`win`), `windows-sys` returns raw
//! handles (`sys`).
//!
//! A fixed set of Windows DLL names has no ELF counterpart but is answered
//! natively: `kernel32.dll`, `kernelbase.dll`, `ucrtbase.dll`, `msvcp140.dll`,
//! `xaudio2_9.dll`, the networking, crypto, media and window API sets, and
//! the API-set names larp-hle forwards to the host. Each one resolves to its
//! own pseudo module handle (a small non-null value, never a `dlopen` handle,
//! which is a mapped address): `GetProcAddress` maps the handle back to the
//! DLL name, so a per-DLL name table and a per-DLL ordinal table can be
//! consulted, and ordinals (`MAKEINTRESOURCE(n)`) work. Everything else
//! stays on `dlopen`.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::Win32::Foundation::{
    BOOL, FALSE, FARPROC, HANDLE, HMODULE, PCSTR, PCWSTR, SetLastError, TRUE,
};

const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;

/// Pseudo module handles live in `[BUILTIN_BASE, BUILTIN_LIMIT)`: small and
/// non-null, so they can never collide with a `dlopen` handle (a mapped
/// address).
const BUILTIN_BASE: usize = 0x1000;
const BUILTIN_LIMIT: usize = 0x10000;

/// The lower-case base name of a Windows DLL path (`C:\Windows\System32\
/// Kernel32.dll` becomes `kernel32.dll`): the identity a pseudo handle keeps.
fn base_name(name: &str) -> String {
    name.rsplit(['\\', '/'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase()
}

/// The registered built-in DLL names: a stable index per name, so a pseudo
/// handle survives repeated loads of the same DLL.
fn registry() -> &'static Mutex<Vec<String>> {
    static REGISTRY: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

fn registry_locked() -> MutexGuard<'static, Vec<String>> {
    registry().lock().unwrap_or_else(|error| error.into_inner())
}

/// The pseudo module handle for a built-in DLL name: `0x1000 + index`, with
/// the index stable for the lifetime of the process.
fn handle_for(name: &str) -> HMODULE {
    let base = base_name(name);
    let mut names = registry_locked();
    let index = match names.iter().position(|known| *known == base) {
        Some(index) => index,
        None => {
            names.push(base);
            names.len() - 1
        }
    };
    (BUILTIN_BASE + index) as HMODULE
}

/// The DLL name a pseudo module handle names, if it is one of ours.
fn name_for(module: HMODULE) -> Option<String> {
    let value = module as usize;
    if !(BUILTIN_BASE..BUILTIN_LIMIT).contains(&value) {
        return None;
    }
    let index = value - BUILTIN_BASE;
    registry_locked().get(index).cloned()
}

/// Whether `name` is answered by the native export table instead of
/// `dlopen`: the Windows DLLs larp-hle forwards to the host, whose functions
/// [`crate::sys_kernel32`] implements on Linux.
///
/// Path components are ignored (`C:\Windows\System32\kernel32.dll`), and the
/// API-set names match by family prefix: on Windows they are forwarders to
/// the same kernel32/ucrtbase functions.
fn builtin(name: &str) -> bool {
    let base = base_name(name);
    matches!(
        base.as_str(),
        "kernel32.dll"
            | "kernelbase.dll"
            | "ucrtbase.dll"
            | "msvcp140.dll"
            | "msvcp140_1.dll"
            | "xaudio2_9.dll"
    ) || [
        // The core API sets forward to kernel32/kernelbase on Windows; the
        // native export table answers them here (sync, process, memory,
        // COM, localization, RTL, system information).
        "api-ms-win-core-",
        "api-ms-win-security-",
        "api-ms-win-eventing-",
        "api-ms-win-core-file-",
        "api-ms-win-core-processenvironment-",
        "api-ms-win-core-xaudio2-",
        "api-ms-win-xaudio2-",
        // Every CRT API set forwards to ucrtbase on Windows, and every one
        // of them is answered by the native CRT table.
        "api-ms-win-crt-",
        // The C++ runtime and STL DLLs: their exports are the native
        // vcruntime/msvcp tables (or named traps where not modelled).
        "vcruntime140",
        "msvcp140",
        "msvcp_win",
        // System DLLs whose functions the native tables answer.
        "bcrypt",
        "bcryptprimitives",
        "crypt32",
        "ncrypt",
        "ole32",
        "oleaut32",
        "advapi32",
        "user32",
        "combase",
        "ntdll",
        "dbghelp",
        "winhttp",
        "iphlpapi",
        "cabinet",
        "avrt",
        "mfplat",
        "mfreadwrite",
        "ws2_32",
        // The window, message and input API sets the host stands in for.
        "ext-ms-win-rtcore-",
    ]
    .iter()
    .any(|prefix| base.starts_with(prefix))
}

/// Whether `module` is one of the pseudo handles naming the native export
/// tables (not a `dlopen` handle: it must never reach `dlsym`/`dlclose`).
pub fn is_builtin_module(module: HMODULE) -> bool {
    name_for(module).is_some()
}

/// Loads by Windows name: the built-in table first, then `dlopen`.
fn load(name: &str) -> HMODULE {
    if builtin(name) {
        return handle_for(name);
    }
    let module = open(name, c::RTLD_NOW);
    if module.is_null() {
        SetLastError(ERROR_MOD_NOT_FOUND);
    }
    module
}

/// The C library's dynamic loader.
mod c {
    use core::ffi::{c_char, c_int, c_void};

    pub const RTLD_LAZY: c_int = 1;
    pub const RTLD_NOW: c_int = 2;
    pub const RTLD_NOLOAD: c_int = 4;

    #[repr(C)]
    pub struct DlInfo {
        pub dli_fname: *const c_char,
        pub dli_fbase: *mut c_void,
        pub dli_sname: *const c_char,
        pub dli_saddr: *mut c_void,
    }

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }
}

/// The wide string at `text`, up to its NUL.
fn wide_to_string(text: PCWSTR) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above and stop at the NUL.
    let units = unsafe { core::slice::from_raw_parts(text, len) };
    Some(String::from_utf16_lossy(units))
}

/// The narrow string at `text`, up to its NUL.
fn narrow_to_string(text: PCSTR) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: a C string, as the caller promised.
    let c = unsafe { std::ffi::CStr::from_ptr(text.cast()) };
    Some(c.to_string_lossy().into_owned())
}

/// The names a Windows library name may have on Linux.
fn candidates(name: &str) -> Vec<String> {
    let mut out = vec![name.to_owned()];
    let stem = name
        .strip_suffix(".dll")
        .or_else(|| name.strip_suffix(".DLL"))
        .unwrap_or(name);
    if stem != name {
        out.push(format!("{stem}.so"));
        out.push(format!("lib{stem}.so"));
        out.push(format!("{stem}.so.0"));
    } else {
        out.push(format!("{stem}.so"));
        out.push(format!("lib{stem}.so"));
    }
    out
}

/// `dlopen` by a Windows-style name, at most `flags`.
fn open(name: &str, flags: i32) -> HMODULE {
    for candidate in candidates(name) {
        let Ok(c) = std::ffi::CString::new(candidate) else {
            continue;
        };
        // SAFETY: a NUL-terminated name and a plain flag word.
        let handle = unsafe { c::dlopen(c.as_ptr(), flags) };
        if !handle.is_null() {
            return handle;
        }
    }
    core::ptr::null_mut()
}

/// The base address of the running program, as the loader sees it.
fn main_module() -> HMODULE {
    let mut info = c::DlInfo {
        dli_fname: core::ptr::null(),
        dli_fbase: core::ptr::null_mut(),
        dli_sname: core::ptr::null(),
        dli_saddr: core::ptr::null_mut(),
    };
    let here = main_module as *const () as *const core::ffi::c_void;
    // SAFETY: an address in this program and a stack DlInfo.
    if unsafe { c::dladdr(here, &mut info) } == 0 {
        return core::ptr::null_mut();
    }
    info.dli_fbase as HMODULE
}

/// The `windows-sys` shaped face: raw handles, as the real crate has them.
pub mod sys {
    use super::*;

    /// A load-library flag word.
    pub type LOAD_LIBRARY_FLAGS = u32;

    pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: LOAD_LIBRARY_FLAGS = 0x100;
    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: LOAD_LIBRARY_FLAGS = 0x800;
    pub const LOAD_WITH_ALTERED_SEARCH_PATH: LOAD_LIBRARY_FLAGS = 0x8;

    pub const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 4;
    pub const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 2;

    /// Loads a library by name.
    ///
    /// # Safety
    /// `lplibfilename` must be a NUL-terminated wide string.
    pub unsafe fn LoadLibraryW(lplibfilename: PCWSTR) -> HMODULE {
        // SAFETY: the caller passed a wide string.
        unsafe { LoadLibraryExW(lplibfilename, core::ptr::null_mut(), 0) }
    }

    /// Loads a library by narrow name.
    ///
    /// # Safety
    /// `lplibfilename` must be a NUL-terminated string.
    pub unsafe fn LoadLibraryA(lplibfilename: PCSTR) -> HMODULE {
        // SAFETY: the caller passed a string.
        unsafe { LoadLibraryExA(lplibfilename, core::ptr::null_mut(), 0) }
    }

    /// Loads a library by name, with flags (the search flags have no Linux
    /// meaning and are ignored).
    ///
    /// # Safety
    /// `lplibfilename` must be a NUL-terminated wide string.
    pub unsafe fn LoadLibraryExW(
        lplibfilename: PCWSTR,
        hfile: impl Into<Option<HANDLE>>,
        _dwflags: LOAD_LIBRARY_FLAGS,
    ) -> HMODULE {
        let _ = hfile.into();
        let Some(name) = wide_to_string(lplibfilename) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return core::ptr::null_mut();
        };
        load(&name)
    }

    /// [`LoadLibraryExW`] with a narrow name.
    ///
    /// # Safety
    /// `lplibfilename` must be a NUL-terminated string.
    pub unsafe fn LoadLibraryExA(
        lplibfilename: PCSTR,
        hfile: impl Into<Option<HANDLE>>,
        _dwflags: LOAD_LIBRARY_FLAGS,
    ) -> HMODULE {
        let _ = hfile.into();
        let Some(name) = narrow_to_string(lplibfilename) else {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return core::ptr::null_mut();
        };
        load(&name)
    }

    /// Looks an export up in a loaded module.
    ///
    /// # Safety
    /// `lpprocname` must be a NUL-terminated narrow string.
    pub unsafe fn GetProcAddress(hmodule: HMODULE, lpprocname: PCSTR) -> FARPROC {
        if hmodule.is_null() || lpprocname.is_null() {
            return None;
        }
        // `MAKEINTRESOURCE(n)` passes the ordinal as the pointer: there is no
        // string to read. Each built-in DLL has its own ordinal table
        // (`ws2_32.dll!#115` is `WSASend`); XAudio2's ordinal 1 is
        // `XAudio2Create`, as xaudio2_9.dll exports it.
        if (lpprocname as usize) < 0x10000 {
            let address = name_for(hmodule).and_then(|dll| {
                let base = base_name(&dll);
                if base.starts_with("xaudio2") {
                    crate::sys_xaudio2::export_ordinal(lpprocname as usize)
                } else {
                    crate::sys_kernel32::export_ordinal(&base, lpprocname as u32)
                }
            });
            if address.is_none() {
                SetLastError(ERROR_PROC_NOT_FOUND);
            }
            return address.map(|address| {
                // SAFETY: a function address from the export table.
                unsafe {
                    core::mem::transmute::<usize, unsafe extern "system" fn() -> isize>(address)
                }
            });
        }
        let name = narrow_to_string(lpprocname)?;
        if let Some(dll) = name_for(hmodule) {
            let address = crate::sys_kernel32::export_for(&dll, &name);
            if address.is_none() {
                SetLastError(ERROR_PROC_NOT_FOUND);
            }
            return address.map(|address| {
                // SAFETY: a function address from the export table.
                unsafe {
                    core::mem::transmute::<usize, unsafe extern "system" fn() -> isize>(address)
                }
            });
        }
        let Ok(c) = std::ffi::CString::new(name) else {
            return None;
        };
        // SAFETY: a loader handle and a NUL-terminated symbol name.
        let address = unsafe { c::dlsym(hmodule, c.as_ptr()) };
        if address.is_null() {
            None
        } else {
            // SAFETY: a function address is pointer-sized.
            Some(unsafe {
                core::mem::transmute::<*mut core::ffi::c_void, unsafe extern "system" fn() -> isize>(
                    address,
                )
            })
        }
    }

    /// The handle of a loaded module by name, or of the program itself for
    /// a null name.
    ///
    /// # Safety
    /// `lpmodulename`, when not null, must be a NUL-terminated wide string.
    pub unsafe fn GetModuleHandleW(lpmodulename: PCWSTR) -> HMODULE {
        if lpmodulename.is_null() {
            return main_module();
        }
        let Some(name) = wide_to_string(lpmodulename) else {
            return core::ptr::null_mut();
        };
        if builtin(&name) {
            return handle_for(&name);
        }
        open(&name, c::RTLD_NOW | c::RTLD_NOLOAD)
    }

    /// As [`GetModuleHandleW`], for a narrow name.
    ///
    /// # Safety
    /// `lpmodulename`, when not null, must be a NUL-terminated narrow string.
    pub unsafe fn GetModuleHandleA(lpmodulename: PCSTR) -> HMODULE {
        match narrow_to_string(lpmodulename) {
            None => main_module(),
            Some(name) => {
                if builtin(&name) {
                    return handle_for(&name);
                }
                open(&name, c::RTLD_NOW | c::RTLD_NOLOAD)
            }
        }
    }

    /// The handle of a loaded module, by name or by an address inside it.
    ///
    /// # Safety
    /// `phmodule` must be a writable out pointer and `lpmodulename` a wide
    /// string (or null).
    pub unsafe fn GetModuleHandleExW(
        dwflags: u32,
        lpmodulename: PCWSTR,
        phmodule: *mut HMODULE,
    ) -> BOOL {
        if phmodule.is_null() {
            SetLastError(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
            return FALSE;
        }
        let module = if dwflags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
            // The name argument is an address in the module.
            let mut info = c::DlInfo {
                dli_fname: core::ptr::null(),
                dli_fbase: core::ptr::null_mut(),
                dli_sname: core::ptr::null(),
                dli_saddr: core::ptr::null_mut(),
            };
            // SAFETY: an address and a stack DlInfo.
            if unsafe { c::dladdr(lpmodulename as *const core::ffi::c_void, &mut info) } == 0 {
                core::ptr::null_mut()
            } else {
                info.dli_fbase as HMODULE
            }
        } else {
            // SAFETY: the caller passed a wide string (or null).
            unsafe { GetModuleHandleW(lpmodulename) }
        };
        if module.is_null() {
            SetLastError(ERROR_MOD_NOT_FOUND);
            return FALSE;
        }
        // SAFETY: the caller passed a writable out pointer (checked above).
        unsafe { *phmodule = module };
        TRUE
    }

    /// The file a module was loaded from.
    ///
    /// The running program's is `/proc/self/exe`; other modules have no
    /// path kept here yet, and report 0.
    ///
    /// # Safety
    /// `lpfilename` must be writable for `nsize` wide units.
    pub unsafe fn GetModuleFileNameW(hmodule: HMODULE, lpfilename: *mut u16, nsize: u32) -> u32 {
        if hmodule.is_null() || hmodule != main_module() || lpfilename.is_null() || nsize == 0 {
            return 0;
        }
        let Ok(exe) = std::fs::read_link("/proc/self/exe") else {
            return 0;
        };
        let wide: Vec<u16> = exe.to_string_lossy().encode_utf16().collect();
        let len = wide.len().min(nsize as usize);
        // SAFETY: the caller's buffer of `nsize` units; `len` is at most that.
        unsafe { core::ptr::copy_nonoverlapping(wide.as_ptr(), lpfilename, len) };
        len as u32
    }

    /// Gives a loaded library back.
    // The handle is an opaque loader value, not memory this dereferences; the
    // signature is `windows-sys`' (a safe function taking a handle).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn FreeLibrary(hlibmodule: HMODULE) -> BOOL {
        if hlibmodule.is_null() {
            return FALSE;
        }
        // The built-in pseudo handles are not dlopen handles: nothing to
        // release (a repeat load of the same DLL keeps its index).
        if is_builtin_module(hlibmodule) {
            return TRUE;
        }
        // SAFETY: a handle from LoadLibrary.
        if unsafe { c::dlclose(hlibmodule) } == 0 {
            TRUE
        } else {
            FALSE
        }
    }
}

/// The `windows` crate shaped face: `Result`s and `Option`s.
///
/// It sits beside [`sys`] instead of replacing it because larp uses both
/// faces, and on Linux they are one crate (on Windows they are two).
pub mod win {
    use super::*;
    use crate::core::{Error, Param, Result};
    use crate::core::{PCSTR as CorePCSTR, PCWSTR as CorePCWSTR};

    /// A load-library flag word.
    pub type LOAD_LIBRARY_FLAGS = u32;

    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: LOAD_LIBRARY_FLAGS = 0x800;

    /// The handle of a loaded module, or of the program itself for a null
    /// name.
    ///
    /// # Safety
    /// `lpmodulename`, when not null, must be a NUL-terminated wide string.
    pub unsafe fn GetModuleHandleW<P0>(lpmodulename: P0) -> Result<HMODULE>
    where
        P0: Param<CorePCWSTR>,
    {
        let name = lpmodulename.param().unwrap_or(CorePCWSTR::null());
        // SAFETY: the caller passed a wide string (or none).
        let module = unsafe { sys::GetModuleHandleW(name.0) };
        if module.is_null() {
            Err(Error::from_thread())
        } else {
            Ok(module)
        }
    }

    /// Loads a library by name.
    ///
    /// # Safety
    /// `lplibfilename` must be a NUL-terminated wide string.
    pub unsafe fn LoadLibraryExW<P0>(
        lplibfilename: P0,
        hfile: Option<HANDLE>,
        dwflags: LOAD_LIBRARY_FLAGS,
    ) -> Result<HMODULE>
    where
        P0: Param<CorePCWSTR>,
    {
        let name = lplibfilename.param().unwrap_or(CorePCWSTR::null());
        // SAFETY: as above; a null file handle is what callers pass.
        let module = unsafe {
            sys::LoadLibraryExW(name.0, hfile.unwrap_or(core::ptr::null_mut()), dwflags)
        };
        if module.is_null() {
            Err(Error::from_thread())
        } else {
            Ok(module)
        }
    }

    /// Looks an export up in a loaded module.
    ///
    /// # Safety
    /// `lpprocname` must be a NUL-terminated narrow string.
    pub unsafe fn GetProcAddress<P1>(hmodule: HMODULE, lpprocname: P1) -> FARPROC
    where
        P1: Param<CorePCSTR>,
    {
        let name = lpprocname.param().unwrap_or(CorePCSTR::null());
        // SAFETY: the caller passed a symbol name.
        unsafe { sys::GetProcAddress(hmodule, name.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every DLL family the loader hands to the native tables: a name in
    /// one of these must never reach `dlopen`.
    #[test]
    fn the_native_dll_families_are_built_in() {
        for name in [
            "kernel32.dll",
            "kernelbase.dll",
            "ucrtbase.dll",
            "api-ms-win-crt-string-l1-1-0.dll",
            "api-ms-win-crt-math-l1-1-0.dll",
            "api-ms-win-crt-heap-l1-1-0.dll",
            "api-ms-win-crt-convert-l1-1-0.dll",
            "api-ms-win-crt-runtime-l1-1-0.dll",
            "api-ms-win-crt-utility-l1-1-0.dll",
            "api-ms-win-crt-locale-l1-1-0.dll",
            "api-ms-win-core-synch-l1-1-0.dll",
            "api-ms-win-core-processthreads-l1-1-0.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
            "msvcp140.dll",
            "msvcp140_1.dll",
            // The networking, crypto, media and window tables.
            "ws2_32.dll",
            "winhttp.dll",
            "bcrypt.dll",
            "mfplat.dll",
            "mfreadwrite.dll",
            "ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0.dll",
            "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll",
        ] {
            assert!(builtin(name), "{name} must be answered natively");
        }
        assert!(!builtin("libm.so.6"), "real libraries still go to dlopen");
    }

    /// Each built-in DLL keeps its own handle, so an ordinal lookup can name
    /// the DLL whose ordinal table to consult.
    #[test]
    fn each_builtin_dll_has_its_own_handle() {
        let kernel = handle_for("kernel32.dll");
        let ws2 = handle_for("ws2_32.dll");
        let winhttp = handle_for("WinHttp.dll");
        assert_ne!(kernel, ws2);
        assert_ne!(ws2, winhttp);
        assert_eq!(ws2, handle_for("ws2_32.dll"));
        assert_eq!(winhttp, handle_for("WINHTTP.DLL"));
        assert!(is_builtin_module(kernel));
        assert!(is_builtin_module(ws2));
        assert!(!is_builtin_module(core::ptr::null_mut()));
    }
}
