//! `Win32::Foundation`: raw handle aliases, result codes, and the
//! process-wide kernel-object helpers.
//!
//! Handles here are the plain pointer aliases `windows-sys` uses, not the
//! newtypes the `windows` crate has. On Linux they point into
//! [`larp_winapi`]'s handle table, so a handle made through one face works
//! through the other.

pub use crate::core::{BOOL, HRESULT, PCSTR, PCWSTR, PWSTR};

use core::ffi::c_void;

/// A kernel object handle.
pub type HANDLE = *mut c_void;
/// A window handle.
pub type HWND = *mut c_void;
/// A menu handle.
pub type HMENU = HANDLE;
/// A loaded module handle.
pub type HMODULE = *mut c_void;
/// A module instance handle.
pub type HINSTANCE = *mut c_void;
/// A local-memory handle.
pub type HLOCAL = *mut c_void;
/// A global-memory handle.
pub type HGLOBAL = *mut c_void;
/// A function pointer returned by `GetProcAddress`.
pub type FARPROC = Option<unsafe extern "system" fn() -> isize>;
/// An NT status code.
pub type NTSTATUS = i32;
/// A 32-bit color (`0x00BBGGRR`).
pub type COLORREF = u32;
/// A wait result (`WAIT_OBJECT_0`, `WAIT_TIMEOUT`, ...).
pub type WAIT_EVENT = u32;
/// A Win32 error code.
pub type WIN32_ERROR = u32;
/// A message parameter.
pub type WPARAM = usize;
/// A message parameter.
pub type LPARAM = isize;
/// A message result.
pub type LRESULT = isize;
/// Options for `DuplicateHandle`.
pub type DUPLICATE_HANDLE_OPTIONS = u32;

pub const TRUE: BOOL = 1;
pub const FALSE: BOOL = 0;

pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;

pub const ERROR_SUCCESS: WIN32_ERROR = 0;
pub const ERROR_FILE_NOT_FOUND: WIN32_ERROR = 2;
pub const ERROR_INVALID_HANDLE: WIN32_ERROR = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: WIN32_ERROR = 8;
pub const ERROR_INVALID_PARAMETER: WIN32_ERROR = 87;
pub const ERROR_INSUFFICIENT_BUFFER: WIN32_ERROR = 122;
pub const ERROR_MODULE_NOT_FOUND: WIN32_ERROR = 126;
pub const ERROR_CALL_NOT_IMPLEMENTED: WIN32_ERROR = 120;
pub const ERROR_INVALID_ADDRESS: WIN32_ERROR = 487;
pub const ERROR_TIMEOUT: WIN32_ERROR = 1460;

/// The value a failed file or mapping call returns.
pub const INVALID_HANDLE_VALUE: HANDLE = -1isize as HANDLE;

/// A file operation is under way and completes later (overlapped I/O).
pub const ERROR_IO_PENDING: WIN32_ERROR = 997;
/// `DuplicateHandle` with the same access as the source.
pub const DUPLICATE_SAME_ACCESS: DUPLICATE_HANDLE_OPTIONS = 0x2;
/// A process hit its commit limit.
pub const ERROR_COMMITMENT_LIMIT: WIN32_ERROR = 1455;

pub const WAIT_OBJECT_0: WAIT_EVENT = 0;
pub const WAIT_TIMEOUT: WAIT_EVENT = 258;
pub const WAIT_FAILED: WAIT_EVENT = 0xFFFF_FFFF;

/// The largest wait time: wait forever. (`windows-sys` has it in
/// `System::Threading`; it is here too because waits are what use it.)
pub const INFINITE: u32 = 0xFFFF_FFFF;

pub const EXCEPTION_ACCESS_VIOLATION: NTSTATUS = 0xC000_0005_u32 as i32;
pub const EXCEPTION_IN_PAGE_ERROR: NTSTATUS = 0xC000_0006_u32 as i32;

/// A locally unique identifier.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LUID {
    pub LowPart: u32,
    pub HighPart: i32,
}

/// A point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct POINT {
    pub x: i32,
    pub y: i32,
}

/// A rectangle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RECT {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// A width and height.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SIZE {
    pub cx: i32,
    pub cy: i32,
}

/// A 100-nanosecond time, in two halves.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FILETIME {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

/// A calendar date and time.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SYSTEMTIME {
    pub wYear: u16,
    pub wMonth: u16,
    pub wDayOfWeek: u16,
    pub wDay: u16,
    pub wHour: u16,
    pub wMinute: u16,
    pub wSecond: u16,
    pub wMilliseconds: u16,
}

/// Closes a handle. On Linux this removes it from [`larp_winapi`]'s table.
///
/// # Safety
/// As Win32: `hobject` must be a live handle, closed once.
pub unsafe fn CloseHandle(hobject: HANDLE) -> BOOL {
    larp_winapi::Win32::Foundation::CloseHandle(hobject).0
}

/// Frees a local allocation. On Linux, [`larp_winapi`]'s allocations are
/// not tracked here, so this is a no-op returning null, as its is.
///
/// # Safety
/// As Win32: `hmem` is a pointer from `LocalAlloc`, or null.
pub unsafe fn LocalFree(hmem: HLOCAL) -> HLOCAL {
    larp_winapi::Win32::Foundation::LocalFree(hmem)
}

/// This thread's last Win32 error.
///
/// # Safety
/// As Win32: reads thread-local state; always callable.
pub unsafe fn GetLastError() -> WIN32_ERROR {
    larp_winapi::Win32::Foundation::GetLastError()
}

/// Sets this thread's last Win32 error.
///
/// # Safety
/// As Win32: writes thread-local state; always callable.
pub unsafe fn SetLastError(dwerrcode: WIN32_ERROR) {
    larp_winapi::Win32::Foundation::SetLastError(dwerrcode)
}

/// [`SetLastError`] without the `unsafe`: it only touches this thread's
/// error slot. Crate-internal convenience for the modules here.
pub(crate) fn set_last_error(code: WIN32_ERROR) {
    unsafe { SetLastError(code) }
}

/// Frees a loaded module; see
/// [`System::LibraryLoader::FreeLibrary`](crate::Win32::System::LibraryLoader::FreeLibrary).
///
/// # Safety
/// As Win32: `hlibmodule` must be a module handle from `LoadLibrary`.
pub unsafe fn FreeLibrary(hlibmodule: HMODULE) -> BOOL {
    unsafe { crate::Win32::System::LibraryLoader::FreeLibrary(hlibmodule) }
}

/// Duplicates a handle into the same process.
///
/// On Linux only the process and thread pseudo handles can be duplicated
/// (they duplicate as themselves); kernel objects in [`larp_winapi`]'s
/// table cannot be copied out of it. Documented TODO: a public
/// duplicate-by-handle entry point in `larp-winapi`.
///
/// # Safety
/// As Win32: both process handles must be valid and `lptargethandle` must
/// be writable.
pub unsafe fn DuplicateHandle(
    hsourceprocesshandle: HANDLE,
    hsourcehandle: HANDLE,
    htargetprocesshandle: HANDLE,
    lptargethandle: *mut HANDLE,
    dwdesiredaccess: u32,
    binherithandle: BOOL,
    dwoptions: DUPLICATE_HANDLE_OPTIONS,
) -> BOOL {
    let _ = (
        hsourceprocesshandle,
        htargetprocesshandle,
        dwdesiredaccess,
        binherithandle,
        dwoptions,
    );
    if lptargethandle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let thread = unsafe { crate::Win32::System::Threading::GetCurrentThread() };
    let process = unsafe { crate::Win32::System::Threading::GetCurrentProcess() };
    if hsourcehandle == thread || hsourcehandle == process {
        // Pseudo handles need no duplication: they are valid in every
        // thread of the process.
        unsafe { lptargethandle.write(hsourcehandle) };
        return TRUE;
    }
    set_last_error(ERROR_INVALID_HANDLE);
    FALSE
}
