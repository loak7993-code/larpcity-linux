//! `Win32::System::Threading`: events, waits, sleeps, and thread identity.
//!
//! Event handles are shared with [`larp_winapi`]: `CreateEventW` here makes
//! the same table entry the `windows`-shaped face makes, and `SetEvent`
//! below literally calls [`larp_winapi::Win32::System::Threading::SetEvent`]
//! after casting the raw handle. A handle created through either face is
//! the same object in both.

use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_PARAMETER, FALSE, FILETIME, HANDLE, HRESULT, PCWSTR, PWSTR, WAIT_EVENT,
    set_last_error,
};
use crate::Win32::Security::SECURITY_ATTRIBUTES;

pub use crate::Win32::Foundation::INFINITE;

/// Thread access rights.
pub type THREAD_ACCESS_RIGHTS = u32;
/// A thread priority class.
pub type THREAD_PRIORITY = i32;

pub const THREAD_QUERY_LIMITED_INFORMATION: THREAD_ACCESS_RIGHTS = 0x0800;
pub const THREAD_SET_LIMITED_INFORMATION: THREAD_ACCESS_RIGHTS = 0x0400;
pub const THREAD_QUERY_INFORMATION: THREAD_ACCESS_RIGHTS = 0x0040;
pub const THREAD_SET_INFORMATION: THREAD_ACCESS_RIGHTS = 0x0020;
pub const THREAD_ALL_ACCESS: THREAD_ACCESS_RIGHTS = 0x1F_FFFF;

pub const THREAD_PRIORITY_IDLE: THREAD_PRIORITY = -15;
pub const THREAD_PRIORITY_LOWEST: THREAD_PRIORITY = -2;
pub const THREAD_PRIORITY_BELOW_NORMAL: THREAD_PRIORITY = -1;
pub const THREAD_PRIORITY_NORMAL: THREAD_PRIORITY = 0;
pub const THREAD_PRIORITY_ABOVE_NORMAL: THREAD_PRIORITY = 1;
pub const THREAD_PRIORITY_HIGHEST: THREAD_PRIORITY = 2;
pub const THREAD_PRIORITY_TIME_CRITICAL: THREAD_PRIORITY = 15;

/// Creates an event.
///
/// The security attributes are ignored on Linux (no ACLs); the name is
/// accepted and ignored too (events are unnamed handles here). The handle
/// comes from [`larp_winapi`]'s table, so it is valid in both Win32 faces.
///
/// # Safety
/// As Win32: `lpname`, if non-null, must be a NUL-terminated wide string.
pub unsafe fn CreateEventW(
    lpeventattributes: *const SECURITY_ATTRIBUTES,
    bmanualreset: BOOL,
    binitialstate: BOOL,
    lpname: PCWSTR,
) -> HANDLE {
    let _ = lpeventattributes;
    match larp_winapi::Win32::System::Threading::CreateEventW(
        None,
        bmanualreset != 0,
        binitialstate != 0,
        lpname,
    ) {
        Ok(handle) => handle,
        Err(error) => {
            set_last_error(error.code().0 as u32);
            core::ptr::null_mut()
        }
    }
}

/// Raises an event.
///
/// This is [`larp_winapi::Win32::System::Threading::SetEvent`] with the raw
/// handle: [`HANDLE`] and the facade's handle are both `*mut c_void`, so
/// no conversion is needed and the object is the same.
///
/// # Safety
/// As Win32: `hevent` must be an event handle.
pub unsafe fn SetEvent(hevent: HANDLE) -> BOOL {
    larp_winapi::Win32::System::Threading::SetEvent(hevent).0
}

/// Lowers an event.
///
/// # Safety
/// As Win32: `hevent` must be an event handle.
pub unsafe fn ResetEvent(hevent: HANDLE) -> BOOL {
    larp_winapi::Win32::System::Threading::ResetEvent(hevent).0
}

/// Waits for one object, up to `dwmilliseconds` ([`INFINITE`] forever).
///
/// # Safety
/// As Win32: `hhandle` must be a waitable handle.
pub unsafe fn WaitForSingleObject(hhandle: HANDLE, dwmilliseconds: u32) -> WAIT_EVENT {
    larp_winapi::Win32::System::Threading::WaitForSingleObject(hhandle, dwmilliseconds)
}

/// Waits for any (or all) of `lphandles`.
///
/// # Safety
/// As Win32: `lphandles` must point at `ncount` valid handles.
pub unsafe fn WaitForMultipleObjects(
    ncount: u32,
    lphandles: *const HANDLE,
    bwaitall: BOOL,
    dwmilliseconds: u32,
) -> WAIT_EVENT {
    if ncount == 0 {
        // Windows refuses a wait on no objects.
        set_last_error(ERROR_INVALID_PARAMETER);
        return crate::Win32::Foundation::WAIT_FAILED;
    }
    if lphandles.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return crate::Win32::Foundation::WAIT_FAILED;
    }
    let handles: &[HANDLE] = if ncount == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(lphandles, ncount as usize) }
    };
    larp_winapi::Win32::System::Threading::WaitForMultipleObjects(
        handles,
        bwaitall != 0,
        dwmilliseconds,
    )
}

/// Ends a process, as Win32. On Linux only the calling process can be
/// ended: its handle (the pseudo handle or a handle equal to the process
/// id) exits immediately with `uexitcode` through `_exit`, which runs no
/// exit handlers, as `TerminateProcess` runs none. Any other handle fails
/// with [`ERROR_INVALID_HANDLE`](crate::Win32::Foundation::ERROR_INVALID_HANDLE).
///
/// # Safety
/// As Win32: ends a process; the caller must mean it.
pub unsafe fn TerminateProcess(hprocess: HANDLE, uexitcode: u32) -> BOOL {
    let current = unsafe { GetCurrentProcess() };
    if hprocess == current || hprocess as usize == std::process::id() as usize {
        // SAFETY: ends this process; no Rust destructors run, as Win32
        // promises none either.
        unsafe { libc::_exit(uexitcode as i32) };
    }
    set_last_error(crate::Win32::Foundation::ERROR_INVALID_HANDLE);
    FALSE
}

/// Waits for one object as [`WaitForSingleObject`]. No user-mode APCs are
/// queued on Linux, so `balertable` changes nothing.
///
/// # Safety
/// As Win32: `hhandle` must be a waitable handle.
pub unsafe fn WaitForSingleObjectEx(
    hhandle: HANDLE,
    dwmilliseconds: u32,
    _balertable: BOOL,
) -> WAIT_EVENT {
    unsafe { WaitForSingleObject(hhandle, dwmilliseconds) }
}

/// Why a power request was made.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct REASON_CONTEXT {
    pub Version: u32,
    pub Flags: POWER_REQUEST_CONTEXT_FLAGS,
    pub Reason: REASON_CONTEXT_0,
}

impl Default for REASON_CONTEXT {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union REASON_CONTEXT_0 {
    pub Detailed: REASON_CONTEXT_0_0,
    pub SimpleReasonString: PWSTR,
}

impl Default for REASON_CONTEXT_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct REASON_CONTEXT_0_0 {
    pub LocalizedReasonModule: crate::Win32::Foundation::HMODULE,
    pub LocalizedReasonId: u32,
    pub ReasonStringCount: u32,
    pub ReasonStrings: *mut PWSTR,
}

impl Default for REASON_CONTEXT_0_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// `REASON_CONTEXT::Flags` type.
pub type POWER_REQUEST_CONTEXT_FLAGS = u32;
/// The reason is [`REASON_CONTEXT_0::SimpleReasonString`].
pub const POWER_REQUEST_CONTEXT_SIMPLE_STRING: POWER_REQUEST_CONTEXT_FLAGS = 0x1;
/// The reason is [`REASON_CONTEXT_0::Detailed`].
pub const POWER_REQUEST_CONTEXT_DETAILED_STRING: POWER_REQUEST_CONTEXT_FLAGS = 0x2;

/// A process information class for [`SetProcessInformation`].
pub type PROCESS_INFORMATION_CLASS = i32;
/// Power throttling settings ([`PROCESS_POWER_THROTTLING_STATE`]).
pub const ProcessPowerThrottling: PROCESS_INFORMATION_CLASS = 4;
pub const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
pub const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
pub const PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION: u32 = 0x4;

/// The process's power-throttling state.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PROCESS_POWER_THROTTLING_STATE {
    pub Version: u32,
    pub ControlMask: u32,
    pub StateMask: u32,
}

/// Sets process-wide information.
///
/// Stubbed on Linux: power throttling is a Windows scheduler policy; it
/// reports failure with `ERROR_CALL_NOT_IMPLEMENTED` and changes nothing.
///
/// # Safety
/// As Win32: `processinformation` must point at `processinformationsize`
/// readable bytes.
pub unsafe fn SetProcessInformation(
    _hprocess: HANDLE,
    _processinformationclass: PROCESS_INFORMATION_CLASS,
    _processinformation: *const core::ffi::c_void,
    _processinformationsize: u32,
) -> BOOL {
    set_last_error(crate::Win32::Foundation::ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// The calling process's pseudo handle, `(HANDLE)-1` as on Windows.
///
/// # Safety
/// As Win32: always callable; the handle must not be closed.
pub unsafe fn GetCurrentProcess() -> HANDLE {
    usize::MAX as HANDLE
}

/// The calling thread's pseudo handle, `(HANDLE)-2` as on Windows.
///
/// # Safety
/// As Win32: always callable; the handle must not be closed.
pub unsafe fn GetCurrentThread() -> HANDLE {
    (usize::MAX - 1) as HANDLE
}

/// The calling process's id.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn GetCurrentProcessId() -> u32 {
    std::process::id()
}

/// The calling thread's id (a stable per-thread number on Linux).
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn GetCurrentThreadId() -> u32 {
    larp_winapi::Win32::System::Threading::GetCurrentThreadId()
}

/// Sleeps for `dwmilliseconds`.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn Sleep(dwmilliseconds: u32) {
    larp_winapi::Win32::System::Threading::Sleep(dwmilliseconds)
}

/// Sets a thread's priority. On Linux, [`larp_winapi`] accepts and ignores
/// the priority (a thread's nice value is not changed), returning success.
///
/// # Safety
/// As Win32: `hthread` must be a thread handle with the right access.
pub unsafe fn SetThreadPriority(hthread: HANDLE, npriority: THREAD_PRIORITY) -> BOOL {
    larp_winapi::Win32::System::Threading::SetThreadPriority(hthread, npriority).0
}

/// Opens a thread by id.
///
/// Only the calling thread can be opened on Linux (it has no global
/// thread table); any other id fails. Documented TODO: a thread id to
/// handle map shared with the facade.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn OpenThread(
    dwdesiredaccess: THREAD_ACCESS_RIGHTS,
    binherithandle: BOOL,
    dwthreadid: u32,
) -> HANDLE {
    let _ = (dwdesiredaccess, binherithandle);
    if dwthreadid == unsafe { GetCurrentThreadId() } {
        unsafe { GetCurrentThread() }
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        core::ptr::null_mut()
    }
}

/// Reads a thread's description.
///
/// Stubbed: thread names are not stored on Linux. Writes null and returns
/// [`E_FAIL`](crate::Win32::Foundation::E_FAIL). Documented TODO: a thread
/// id to name map, filled by `SetThreadDescription`.
///
/// # Safety
/// As Win32: `ppszthreaddescription` must be writable.
pub unsafe fn GetThreadDescription(hthread: HANDLE, ppszthreaddescription: *mut PWSTR) -> HRESULT {
    let _ = hthread;
    if !ppszthreaddescription.is_null() {
        unsafe { ppszthreaddescription.write(core::ptr::null_mut()) };
    }
    crate::Win32::Foundation::E_FAIL
}

/// A thread's CPU times.
///
/// Stubbed: returns [`FALSE`] with
/// [`ERROR_CALL_NOT_IMPLEMENTED`](crate::Win32::Foundation::ERROR_CALL_NOT_IMPLEMENTED)
/// and zeroed times. Documented TODO: read `/proc/self/task/<tid>/stat`.
///
/// # Safety
/// As Win32: the four out pointers must be writable.
pub unsafe fn GetThreadTimes(
    hthread: HANDLE,
    lpcreationtime: *mut FILETIME,
    lpexittime: *mut FILETIME,
    lpkerneltime: *mut FILETIME,
    lpusertime: *mut FILETIME,
) -> BOOL {
    let _ = hthread;
    for out in [lpcreationtime, lpexittime, lpkerneltime, lpusertime] {
        if !out.is_null() {
            unsafe { out.write(FILETIME::default()) };
        }
    }
    set_last_error(crate::Win32::Foundation::ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// A process's CPU times.
///
/// Stubbed like [`GetThreadTimes`]. Documented TODO: read
/// `/proc/self/stat`.
///
/// # Safety
/// As Win32: the four out pointers must be writable.
pub unsafe fn GetProcessTimes(
    hprocess: HANDLE,
    lpcreationtime: *mut FILETIME,
    lpexittime: *mut FILETIME,
    lpkerneltime: *mut FILETIME,
    lpusertime: *mut FILETIME,
) -> BOOL {
    let _ = hprocess;
    for out in [lpcreationtime, lpexittime, lpkerneltime, lpusertime] {
        if !out.is_null() {
            unsafe { out.write(FILETIME::default()) };
        }
    }
    set_last_error(crate::Win32::Foundation::ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};

    #[test]
    fn an_event_made_through_the_windows_face_is_set_here() {
        // Made through the `windows`-shaped facade...
        let event = larp_winapi::Win32::System::Threading::CreateEventW(
            None,
            false,
            false,
            core::ptr::null(),
        )
        .expect("an event");
        // ...set through the raw face...
        // SAFETY: a live event handle.
        assert_eq!(unsafe { SetEvent(event) }, 1);
        // ...and waited on through the facade: the same object.
        assert_eq!(
            larp_winapi::Win32::System::Threading::WaitForSingleObject(event, 0),
            WAIT_OBJECT_0
        );
        // An auto-reset event is lowered by the wait.
        assert_eq!(
            larp_winapi::Win32::System::Threading::WaitForSingleObject(event, 0),
            WAIT_TIMEOUT
        );
        // SAFETY: closed once.
        assert_eq!(unsafe { CloseHandle(event) }, 1);
    }

    #[test]
    fn an_event_made_here_waits_through_the_facade() {
        // SAFETY: an unnamed event.
        let event = unsafe { CreateEventW(core::ptr::null(), 1, 0, core::ptr::null()) };
        assert!(!event.is_null());
        assert_eq!(
            larp_winapi::Win32::System::Threading::WaitForSingleObject(event, 0),
            WAIT_TIMEOUT
        );
        // SAFETY: a live event handle.
        assert_eq!(unsafe { SetEvent(event) }, 1);
        // A manual-reset event stays raised after the wait.
        assert_eq!(
            larp_winapi::Win32::System::Threading::WaitForSingleObject(event, 0),
            WAIT_OBJECT_0
        );
        // SAFETY: closed once.
        unsafe { CloseHandle(event) };
    }
}
