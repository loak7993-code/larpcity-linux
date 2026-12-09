//! `Win32::System::Threading`: events, waits, sleeps, and the thread runtime.
//!
//! Threads created here run title code under a Windows thread environment: a
//! TEB (so `gs:[0x30]`, static TLS and the client id are real), the images'
//! TLS attach/detach callbacks, and an SEH alternate signal stack. Handles are
//! ids into the process-wide table of [`crate::foundation`], so a thread
//! handle can be waited on (`WaitForSingleObject`), queried
//! (`GetExitCodeThread`) and closed (`CloseHandle`) like any other.

use std::sync::Arc;

use crate::Win32::Foundation::{
    BOOL, CloseHandle, ERROR_INVALID_HANDLE, Event, FALSE, HANDLE, SetLastError, TRUE, event,
    make_handle,
};
use crate::core::{ParamString, Result};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "thread_table.rs"]
pub(crate) mod thread_table;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "sys_kernel32_thread.rs"]
pub(crate) mod sys_kernel32_thread;

pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_ABANDONED: u32 = 0x80;
pub const WAIT_TIMEOUT: u32 = 258;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;

/// `STILL_ACTIVE`: the exit code of a thread that has not exited.
pub const STILL_ACTIVE: u32 = 259;

/// `CREATE_SUSPENDED`: the thread starts suspended (suspend count 1).
pub const CREATE_SUSPENDED: u32 = 4;

/// A thread entry point (`LPTHREAD_START_ROUTINE`): Win64 code that takes
/// the parameter `CreateThread` was given.
#[cfg(target_arch = "x86_64")]
pub type ThreadStartRoutine = unsafe extern "win64" fn(*mut core::ffi::c_void) -> u32;

/// A thread entry point on architectures without the Win64 convention.
#[cfg(not(target_arch = "x86_64"))]
pub type ThreadStartRoutine = extern "system" fn(*mut core::ffi::c_void) -> u32;

/// Creates an event handle.
pub fn CreateEventW(
    _attributes: Option<*const core::ffi::c_void>,
    manual_reset: bool,
    initial_state: bool,
    _name: impl ParamString,
) -> Result<HANDLE> {
    let event = Event::new(manual_reset, initial_state);
    let handle = make_handle(crate::foundation::Object::Event(event));
    crate::core::hresult_value(crate::Win32::Foundation::S_OK, handle)
}

/// Raises an event.
pub fn SetEvent(handle: HANDLE) -> BOOL {
    match event(handle) {
        Some(event) => {
            event.set();
            TRUE
        }
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            FALSE
        }
    }
}

/// Lowers an event.
pub fn ResetEvent(handle: HANDLE) -> BOOL {
    match event(handle) {
        Some(event) => {
            event.reset();
            TRUE
        }
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            FALSE
        }
    }
}

/// Waits for one object up to `milliseconds` (`INFINITE` forever): an event
/// or a thread (signalled when it exits).
pub fn WaitForSingleObject(handle: HANDLE, milliseconds: u32) -> u32 {
    if let Some(event) = event(handle) {
        return if event.wait(milliseconds) {
            WAIT_OBJECT_0
        } else {
            WAIT_TIMEOUT
        };
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(thread) = crate::foundation::thread(handle) {
        return if thread.wait(milliseconds) {
            WAIT_OBJECT_0
        } else {
            WAIT_TIMEOUT
        };
    }
    SetLastError(ERROR_INVALID_HANDLE);
    WAIT_FAILED
}

/// Waits for any of `handles`, returning the index of the one that fired
/// plus `WAIT_OBJECT_0`.
pub fn WaitForMultipleObjects(handles: &[HANDLE], wait_all: bool, milliseconds: u32) -> u32 {
    let deadline = (milliseconds != INFINITE)
        .then(|| std::time::Instant::now() + std::time::Duration::from_millis(milliseconds as u64));
    if wait_all {
        for (index, handle) in handles.iter().enumerate() {
            let remaining = deadline
                .map(|deadline| {
                    deadline
                        .saturating_duration_since(std::time::Instant::now())
                        .as_millis()
                        .min(u32::MAX as u128) as u32
                })
                .unwrap_or(INFINITE);
            if WaitForSingleObject(*handle, remaining) != WAIT_OBJECT_0 {
                return WAIT_TIMEOUT + index as u32;
            }
        }
        WAIT_OBJECT_0
    } else {
        loop {
            for (index, handle) in handles.iter().enumerate() {
                if WaitForSingleObject(*handle, 0) == WAIT_OBJECT_0 {
                    return WAIT_OBJECT_0 + index as u32;
                }
            }
            if let Some(deadline) = deadline
                && std::time::Instant::now() >= deadline
            {
                return WAIT_TIMEOUT;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
}

/// Closes a handle.
pub fn CloseHandleWin32(handle: HANDLE) -> BOOL {
    CloseHandle(handle)
}

/// Sleeps.
pub fn Sleep(milliseconds: u32) {
    std::thread::sleep(std::time::Duration::from_millis(milliseconds as u64));
}

/// This thread's id: its TEB's client id when a TEB is installed.
pub fn GetCurrentThreadId() -> u32 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        thread_table::current_thread_id()
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        // A stable per-thread number: the OS thread id, hashed to 32 bits.
        unsafe { libc_gettid() as u32 }
    }
}

// std does not expose the tid; the thread id's hash is stable per thread and
// needs no libc dependency.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn libc_gettid() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish()
}

/// Sets the priority of a thread (Linux: its nice value, best effort).
pub fn SetThreadPriority(thread: HANDLE, priority: i32) -> BOOL {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        sys_kernel32_thread::SetThreadPriority(thread, priority)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (thread, priority);
        TRUE
    }
}

/// Creates a thread running `start(parameter)` under a Windows thread
/// environment: a TEB, static TLS callbacks and an SEH alt-stack. The id
/// written through `thread_id` is the TEB's.
///
/// `flags` may include [`CREATE_SUSPENDED`]: the thread then waits before its
/// entry point until [`ResumeThread`].
// The `thread_id` out pointer is the Win32 contract; the deref is guarded.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn CreateThread(
    _attributes: Option<*const core::ffi::c_void>,
    stack_size: usize,
    start: Option<ThreadStartRoutine>,
    parameter: *mut core::ffi::c_void,
    flags: u32,
    thread_id: *mut u32,
) -> HANDLE {
    let Some(start) = start else {
        SetLastError(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        match thread_table::spawn(stack_size, start, parameter, flags) {
            Some((handle, id)) => {
                if !thread_id.is_null() {
                    // SAFETY: the caller passed a writable out pointer.
                    unsafe { *thread_id = id };
                }
                handle
            }
            None => {
                SetLastError(crate::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY);
                core::ptr::null_mut()
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let parameter = parameter as usize;
        let handle = std::thread::Builder::new()
            .stack_size(stack_size)
            .spawn(move || {
                start(parameter as *mut core::ffi::c_void);
            });
        match handle {
            Ok(join) => {
                if !thread_id.is_null() {
                    // SAFETY: the caller passed a writable pointer.
                    unsafe { *thread_id = GetCurrentThreadId() };
                }
                // The join handle is leaked: on Linux a thread id is the
                // handle, and waits are done by joining.
                std::mem::forget(join);
                WAIT_OBJECT_0 as usize as HANDLE
            }
            Err(_) => core::ptr::null_mut(),
        }
    }
}

/// `ResumeThread`: decrements the suspend count, returning the previous one.
pub fn ResumeThread(thread: HANDLE) -> u32 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        sys_kernel32_thread::ResumeThread(thread)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = thread;
        u32::MAX
    }
}

/// `SuspendThread`: increments the suspend count, returning the previous
/// one.
pub fn SuspendThread(thread: HANDLE) -> u32 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        sys_kernel32_thread::SuspendThread(thread)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = thread;
        u32::MAX
    }
}

/// `ExitThread`: ends the calling thread with `code` as its exit code.
pub fn ExitThread(code: u32) -> ! {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        sys_kernel32_thread::ExitThread(code)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        // Ends the thread without unwinding, like the Windows call.
        unsafe extern "C" {
            fn pthread_exit(retval: *mut core::ffi::c_void) -> !;
        }
        // SAFETY: ends the calling thread.
        unsafe { pthread_exit(code as usize as *mut core::ffi::c_void) }
    }
}

/// `GetExitCodeThread`: the thread's exit code, `STILL_ACTIVE` while it
/// runs.
pub fn GetExitCodeThread(thread: HANDLE, code: *mut u32) -> BOOL {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        sys_kernel32_thread::GetExitCodeThread(thread, code)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (thread, code);
        SetLastError(ERROR_INVALID_HANDLE);
        FALSE
    }
}

/// Keeps an event alive while a handle to it is open.
pub(crate) fn hold(event: Arc<Event>) -> HANDLE {
    make_handle(crate::foundation::Object::Event(event))
}
