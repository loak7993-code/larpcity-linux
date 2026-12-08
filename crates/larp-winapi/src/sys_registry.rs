//! `Win32::System::Registry`: the registry as `windows-sys` spells it.
//!
//! There is no Windows registry on Linux. `RegGetValueW` is a stub that
//! reports `ERROR_FILE_NOT_FOUND`, which is what a missing value returns on
//! Windows, so callers fall back to their defaults.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{PCWSTR, WIN32_ERROR};

/// A registry key handle.
pub type HKEY = *mut core::ffi::c_void;
/// Flags choosing what `RegGetValueW` reads.
pub type REG_ROUTINE_FLAGS = u32;
/// The type of a registry value.
pub type REG_VALUE_TYPE = u32;

/// The local machine's root key.
pub const HKEY_LOCAL_MACHINE: HKEY = -2147483646i32 as isize as HKEY;
/// Accept only `REG_SZ`-shaped values.
pub const RRF_RT_REG_SZ: REG_ROUTINE_FLAGS = 2;
/// Accept only `REG_DWORD`-shaped values.
pub const RRF_RT_REG_DWORD: REG_ROUTINE_FLAGS = 16;

/// No such key or value.
pub const ERROR_FILE_NOT_FOUND: WIN32_ERROR = 2;

/// Reads a value from the registry.
///
/// Stub: no registry exists here, so it reports
/// [`ERROR_FILE_NOT_FOUND`] and leaves the buffers untouched.
///
/// # Safety
/// The pointers must be valid for the sizes the caller passes, as on
/// Windows.
pub unsafe fn RegGetValueW(
    _hkey: HKEY,
    _lpsubkey: PCWSTR,
    _lpvalue: PCWSTR,
    _dwflags: REG_ROUTINE_FLAGS,
    _pdwtype: *mut REG_VALUE_TYPE,
    _pvdata: *mut core::ffi::c_void,
    _pcbdata: *mut u32,
) -> WIN32_ERROR {
    ERROR_FILE_NOT_FOUND
}
