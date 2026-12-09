//! `Win32::Storage::FileSystem`: drive enumeration.

#![allow(non_snake_case)]

use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_PARAMETER, FALSE, PCWSTR, TRUE, set_last_error,
};

fn wide_to_string(name: PCWSTR) -> Option<String> {
    if name.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: by the Win32 contract, a NUL-terminated string.
    while unsafe { *name.add(len) } != 0 {
        len += 1;
        if len > 32_768 {
            break;
        }
    }
    // SAFETY: the units read above are in the string.
    let units = unsafe { core::slice::from_raw_parts(name, len) };
    Some(String::from_utf16_lossy(units))
}

/// The drives present, as a bit per letter (`A` is bit 0).
///
/// Stubbed on Linux: there are no drive letters, so none is reported and a
/// caller's virtual drive never hides a host one. Documented TODO: map
/// `/proc/mounts`' mount points onto letters if a caller needs it.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn GetLogicalDrives() -> u32 {
    0
}

/// Free and total space of the volume holding `lpdirectoryname`.
///
/// Real on Linux through `statvfs`: bytes are blocks times the fragment
/// size. A missing directory fails with the OS error.
///
/// # Safety
/// As Win32: the out pointers, when non-null, must be writable.
pub unsafe fn GetDiskFreeSpaceExW(
    lpdirectoryname: PCWSTR,
    lpfreebytesavailabletocaller: *mut u64,
    lptotalnumberofbytes: *mut u64,
    lptotalnumberoffreebytes: *mut u64,
) -> BOOL {
    let Some(path) = wide_to_string(lpdirectoryname) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    };
    let Some(path) = std::ffi::CString::new(path).ok() else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    };
    // SAFETY: a NUL-terminated path and a local statvfs.
    let mut stat = unsafe { core::mem::zeroed::<libc::statvfs>() };
    // SAFETY: the pointer is valid for the call.
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        set_last_error(std::io::Error::last_os_error().raw_os_error().unwrap_or(0) as u32);
        return FALSE;
    }
    let block = stat.f_frsize as u64;
    let total = stat.f_blocks as u64 * block;
    let free = stat.f_bfree as u64 * block;
    let available = stat.f_bavail as u64 * block;
    // SAFETY: the caller's out pointers, checked one by one.
    unsafe {
        if !lpfreebytesavailabletocaller.is_null() {
            lpfreebytesavailabletocaller.write(available);
        }
        if !lptotalnumberofbytes.is_null() {
            lptotalnumberofbytes.write(total);
        }
        if !lptotalnumberoffreebytes.is_null() {
            lptotalnumberoffreebytes.write(free);
        }
    }
    TRUE
}
