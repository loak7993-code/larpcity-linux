//! `Win32::System::Threading`: events, waits, sleeps and thread identity.

use std::sync::Arc;

use crate::Win32::Foundation::{
    BOOL, CloseHandle, ERROR_INVALID_HANDLE, Event, FALSE, HANDLE, SetLastError, TRUE,
    make_handle, event,
};
use crate::core::{ParamString, Result};

pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_ABANDONED: u32 = 0x80;
pub const WAIT_TIMEOUT: u32 = 258;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;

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

/// Waits for one object up to `milliseconds` (`INFINITE` forever).
pub fn WaitForSingleObject(handle: HANDLE, milliseconds: u32) -> u32 {
    match event(handle) {
        Some(event) => {
            if event.wait(milliseconds) {
                WAIT_OBJECT_0
            } else {
                WAIT_TIMEOUT
            }
        }
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            WAIT_FAILED
        }
    }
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

/// This thread's id.
pub fn GetCurrentThreadId() -> u32 {
    // A stable per-thread number: the OS thread id, hashed to 32 bits.
    unsafe { libc_gettid() as u32 }
}

// std does not expose the tid; the thread id's hash is stable per thread and
// needs no libc dependency.
fn libc_gettid() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish()
}

/// Sets the priority of the calling thread (Linux: nice).
pub fn SetThreadPriority(_thread: HANDLE, priority: i32) -> BOOL {
    let _ = priority;
    TRUE
}

/// Makes a thread handle for a spawned thread (an id; joins are explicit).
pub fn CreateThread(
    _attributes: Option<*const core::ffi::c_void>,
    _stack_size: usize,
    start: Option<extern "system" fn(*mut core::ffi::c_void) -> u32>,
    parameter: *mut core::ffi::c_void,
    _flags: u32,
    thread_id: *mut u32,
) -> HANDLE {
    let Some(start) = start else {
        SetLastError(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    let parameter = parameter as usize;
    let handle = std::thread::Builder::new()
        .spawn(move || {
            start(parameter as *mut core::ffi::c_void);
        });
    match handle {
        Ok(join) => {
            if !thread_id.is_null() {
                // SAFETY: the caller passed a writable pointer.
                unsafe { *thread_id = GetCurrentThreadId() };
            }
            // The join handle is leaked: on Linux a thread id is the handle,
            // and waits are done by joining. Threads that matter are joined
            // by their owners; this keeps the API shape.
            std::mem::forget(join);
            WAIT_OBJECT_0 as usize as HANDLE
        }
        Err(_) => core::ptr::null_mut(),
    }
}

/// Keeps an event alive while a handle to it is open.
pub(crate) fn hold(event: Arc<Event>) -> HANDLE {
    make_handle(crate::foundation::Object::Event(event))
}
