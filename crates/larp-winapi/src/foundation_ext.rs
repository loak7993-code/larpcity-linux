//! Additions to `Win32::Foundation` the non-GPU surface needs: status
//! codes, plain-data structures, and the one handle call that is not in
//! `foundation.rs`.
//!
//! `foundation.rs` owns the handle table and the core spellings (handles,
//! `BOOL`, `HRESULT`, the message words). This file only adds names on top,
//! and is re-exported next to it in [`crate::Win32::Foundation`].

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_PARAMETER, FALSE, HANDLE, HRESULT, NTSTATUS, SetLastError, TRUE,
};

/// A 2D size in pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SIZE {
    pub cx: i32,
    pub cy: i32,
}

/// A time in 100 ns units since 1601-01-01 (Windows' epoch).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FILETIME {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

impl FILETIME {
    /// From a duration in nanoseconds, as `clock_gettime` reports it.
    pub fn from_nanos(nanos: u128) -> Self {
        let ticks = (nanos / 100) as u64;
        Self {
            dwLowDateTime: ticks as u32,
            dwHighDateTime: (ticks >> 32) as u32,
        }
    }

    /// The time in 100 ns ticks.
    pub fn ticks(&self) -> u64 {
        (u64::from(self.dwHighDateTime) << 32) | u64::from(self.dwLowDateTime)
    }
}

/// A color, `0x00BBGGRR`.
pub type COLORREF = u32;

/// A Win32 error code, as `GetLastError` returns it.
pub type WIN32_ERROR = u32;

/// A procedure a module exports, as `GetProcAddress` returns it.
pub type FARPROC = Option<unsafe extern "system" fn() -> isize>;

/// `E_POINTER`: a null pointer argument.
pub const E_POINTER: HRESULT = HRESULT(0x8000_4003_u32 as i32);
/// `E_ABORT`: the operation was aborted.
pub const E_ABORT: HRESULT = HRESULT(0x8000_4004_u32 as i32);

/// The first-chance code of an access violation.
pub const EXCEPTION_ACCESS_VIOLATION: NTSTATUS = 0xC000_0005_u32 as i32;
/// The first-chance code of a page fault the kernel could not resolve.
pub const EXCEPTION_IN_PAGE_ERROR: NTSTATUS = 0xC000_0006_u32 as i32;

/// Duplicates a handle of this process's handle table.
///
/// Linux handles here are plain values (see [`crate::foundation`]): there is
/// no kernel object to duplicate, so the same handle is handed back. Threads
/// are the case larp uses it for, and a thread's handle is its pseudo-handle.
///
/// # Safety
/// `target` must be a writable out pointer.
pub unsafe fn DuplicateHandle(
    _source_process: HANDLE,
    source: HANDLE,
    _target_process: HANDLE,
    target: *mut HANDLE,
    _desired_access: u32,
    _inherit: i32,
    _options: u32,
) -> BOOL {
    if target.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller passed a writable out pointer (checked above).
    unsafe { *target = source };
    TRUE
}
