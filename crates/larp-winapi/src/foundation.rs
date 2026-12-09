//! `Win32::Foundation`: handles, results, and the handle table.
//!
//! Handles on Linux are ids into a process-wide table of Rust objects, the
//! same way Windows handles are indexes into a kernel object table. The
//! first object kind is the event; files, threads and processes follow.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub use crate::core::{BOOL, HRESULT};

/// A Win32 handle: an opaque pointer-sized value.
pub type HANDLE = *mut core::ffi::c_void;
/// A generic kernel handle (as `windows-sys` spells it).
pub type HANDLE_RAW = isize;
/// A module instance handle.
pub type HINSTANCE = *mut core::ffi::c_void;
/// A module handle.
pub type HMODULE = *mut core::ffi::c_void;
/// A device context handle.
pub type HDC = *mut core::ffi::c_void;

macro_rules! handle_newtype {
    ($name:ident) => {
        /// A Win32 handle newtype, as `windows` spells it (the raw handle is `.0`).
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $name(pub *mut core::ffi::c_void);

        impl $name {
            /// The raw pointer.
            pub fn as_raw(self) -> *mut core::ffi::c_void {
                self.0
            }

            /// Whether it names no object, as `windows` spells it.
            pub fn is_invalid(&self) -> bool {
                self.0.is_null()
            }
        }

        impl From<*mut core::ffi::c_void> for $name {
            fn from(value: *mut core::ffi::c_void) -> Self {
                Self(value)
            }
        }

        impl From<$name> for *mut core::ffi::c_void {
            fn from(value: $name) -> Self {
                value.0
            }
        }
    };
}

handle_newtype!(HWND);

/// A message parameter.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WPARAM(pub usize);
/// A message parameter.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LPARAM(pub isize);
/// A message result.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LRESULT(pub isize);
/// A window message.
pub type NTSTATUS = i32;
/// A wide string pointer.
pub type PCWSTR = *const u16;
/// A narrow string pointer.
pub type PCSTR = *const u8;

pub const TRUE: BOOL = BOOL(1);
pub const FALSE: BOOL = BOOL(0);
pub const S_OK: HRESULT = HRESULT(0);
pub const S_FALSE: HRESULT = HRESULT(1);
pub const E_FAIL: HRESULT = HRESULT(0x8000_4005_u32 as i32);
pub const E_INVALIDARG: HRESULT = HRESULT(0x8007_0057_u32 as i32);
pub const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
pub const E_NOTIMPL: HRESULT = HRESULT(0x8000_4001_u32 as i32);
pub const E_OUTOFMEMORY: HRESULT = HRESULT(0x8007_000E_u32 as i32);
pub const E_UNEXPECTED: HRESULT = HRESULT(0x8000_FFFF_u32 as i32);
pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_TIMEOUT: u32 = 1460;
pub const ERROR_CANCELLED: u32 = 1223;

/// The `windows` crate's `BOOL` conversions.
pub trait BoolExt {
    fn as_bool(self) -> bool;
    fn from_bool(value: bool) -> Self;
}

impl BoolExt for BOOL {
    fn as_bool(self) -> bool {
        self.0 != 0
    }
    fn from_bool(value: bool) -> Self {
        BOOL::from(value)
    }
}

/// A locally unique identifier, as the adapter reports it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LUID {
    pub LowPart: u32,
    pub HighPart: i32,
}

impl LUID {
    pub fn new(low: u32, high: i32) -> Self {
        Self {
            LowPart: low,
            HighPart: high,
        }
    }
    /// The value as one integer, for keys.
    pub fn value(&self) -> u64 {
        ((self.HighPart as u32 as u64) << 32) | self.LowPart as u64
    }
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

impl RECT {
    pub fn width(&self) -> i32 {
        self.right - self.left
    }
    pub fn height(&self) -> i32 {
        self.bottom - self.top
    }
}

/// A point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct POINT {
    pub x: i32,
    pub y: i32,
}

/// An error code stored per thread, like `GetLastError`.
std::thread_local! {
    static LAST_ERROR: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Reads this thread's last error.
pub fn GetLastError() -> u32 {
    LAST_ERROR.with(|error| error.get())
}

/// Sets this thread's last error.
pub fn SetLastError(code: u32) {
    LAST_ERROR.with(|error| error.set(code));
}

/// A manual or automatic reset event.
#[derive(Debug)]
pub struct Event {
    signaled: Mutex<bool>,
    changed: Condvar,
    manual_reset: bool,
}

impl Event {
    pub fn new(manual_reset: bool, initial: bool) -> Arc<Self> {
        Arc::new(Self {
            signaled: Mutex::new(initial),
            changed: Condvar::new(),
            manual_reset,
        })
    }

    /// Raises the event, waking every waiter.
    pub fn set(&self) {
        let mut signaled = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        *signaled = true;
        self.changed.notify_all();
    }

    /// Lowers the event.
    pub fn reset(&self) {
        let mut signaled = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        *signaled = false;
    }

    /// Whether it is raised now.
    pub fn is_set(&self) -> bool {
        *self.signaled.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits up to `timeout_ms` (`u32::MAX` forever). Returns whether the
    /// event was signalled; an automatic-reset event is lowered by the wait.
    pub fn wait(&self, timeout_ms: u32) -> bool {
        let deadline = (timeout_ms != u32::MAX).then(|| {
            std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms as u64)
        });
        let mut signaled = self.signaled.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *signaled {
                if !self.manual_reset {
                    *signaled = false;
                }
                return true;
            }
            match deadline {
                None => {
                    signaled = self
                        .changed
                        .wait(signaled)
                        .unwrap_or_else(|e| e.into_inner());
                }
                Some(deadline) => {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        return false;
                    }
                    let (guard, timeout) = self
                        .changed
                        .wait_timeout(signaled, deadline - now)
                        .unwrap_or_else(|e| e.into_inner());
                    signaled = guard;
                    if timeout.timed_out() && !*signaled {
                        return false;
                    }
                }
            }
        }
    }
}

/// What a handle points at.
pub(crate) enum Object {
    Event(Arc<Event>),
    /// A thread (`kernel32!CreateThread`): waiting on it waits for its exit.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Thread(Arc<crate::threading::thread_table::ThreadObject>),
}

/// The process handle table.
fn objects() -> &'static Mutex<HashMap<usize, Object>> {
    static OBJECTS: OnceLock<Mutex<HashMap<usize, Object>>> = OnceLock::new();
    OBJECTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_handle() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x100);
    NEXT.fetch_add(4, Ordering::Relaxed)
}

/// Registers an object and returns its handle.
pub(crate) fn make_handle(object: Object) -> HANDLE {
    let id = next_handle();
    objects()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, object);
    id as HANDLE
}

/// Looks an event up by handle.
pub(crate) fn event(handle: HANDLE) -> Option<Arc<Event>> {
    let objects = objects().lock().unwrap_or_else(|e| e.into_inner());
    match objects.get(&(handle as usize)) {
        Some(Object::Event(event)) => Some(event.clone()),
        _ => None,
    }
}

/// Looks a thread up by handle.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn thread(handle: HANDLE) -> Option<Arc<crate::threading::thread_table::ThreadObject>> {
    let objects = objects().lock().unwrap_or_else(|e| e.into_inner());
    match objects.get(&(handle as usize)) {
        Some(Object::Thread(thread)) => Some(thread.clone()),
        _ => None,
    }
}

/// How many handles are open (tests use it to see leaks).
pub fn handle_table_len() -> usize {
    objects().lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Closes a handle.
pub fn CloseHandle(handle: HANDLE) -> BOOL {
    if handle.is_null() {
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    }
    let removed = objects()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(handle as usize));
    if removed.is_some() {
        TRUE
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        FALSE
    }
}

/// Frees a local allocation (a no-op for our handles).
pub fn LocalFree(_memory: *mut core::ffi::c_void) -> *mut core::ffi::c_void {
    core::ptr::null_mut()
}

/// The `windows-sys` raw-handle spelling of [`CloseHandle`].
pub fn CloseHandleRaw(handle: HANDLE_RAW) -> BOOL {
    CloseHandle(handle as HANDLE)
}
