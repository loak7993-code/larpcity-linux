//! `Win32::System::Registry`: registry reads.
//!
//! Stubbed: Linux has no Windows registry. `RegGetValueW` returns
//! `ERROR_FILE_NOT_FOUND`, which callers already handle as "the value is
//! not set" (the answer Windows gives for a missing key too).

use core::ffi::c_void;

use crate::Win32::Foundation::{ERROR_FILE_NOT_FOUND, PCWSTR, WIN32_ERROR, set_last_error};

/// A registry key handle.
pub type HKEY = *mut c_void;
/// Flags for `RegGetValueW`.
pub type REG_ROUTINE_FLAGS = u32;
/// A registry value type (`REG_SZ`, `REG_DWORD`, ...).
pub type REG_VALUE_TYPE = u32;
/// Access rights for `RegOpenKeyExW`.
pub type REG_SAM_FLAGS = u32;

pub const HKEY_CURRENT_USER: HKEY = 0x8000_0001usize as HKEY;
pub const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002usize as HKEY;

pub const RRF_RT_REG_SZ: REG_ROUTINE_FLAGS = 0x2;
pub const RRF_RT_REG_DWORD: REG_ROUTINE_FLAGS = 0x10;
pub const RRF_RT_ANY: REG_ROUTINE_FLAGS = 0xFFFF;

pub const REG_SZ: REG_VALUE_TYPE = 1;
pub const REG_DWORD: REG_VALUE_TYPE = 4;

/// Reads a registry value.
///
/// Stubbed: always returns [`ERROR_FILE_NOT_FOUND`] (and sets the last
/// error); writes nothing. Documented TODO: read Wine's registry or an
/// environment-variable mapping if a caller ever needs a value.
///
/// # Safety
/// As Win32: the string pointers must be NUL-terminated wide strings and
/// the out pointers writable for the sizes given.
pub unsafe fn RegGetValueW(
    hkey: HKEY,
    lpsubkey: PCWSTR,
    lpvalue: PCWSTR,
    dwflags: REG_ROUTINE_FLAGS,
    pdwtype: *mut REG_VALUE_TYPE,
    pvdata: *mut c_void,
    pcbdata: *mut u32,
) -> WIN32_ERROR {
    let _ = (hkey, lpsubkey, lpvalue, dwflags, pdwtype, pvdata, pcbdata);
    set_last_error(ERROR_FILE_NOT_FOUND);
    ERROR_FILE_NOT_FOUND
}
