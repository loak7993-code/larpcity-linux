//! `kernel32` synchronization, natively on Linux: events, mutexes,
//! semaphores, waitable timers, SRW locks, condition variables and critical
//! sections, exported through [`crate::sys_kernel32_extra::export`].
//!
//! The title's synchronization objects are pointer-sized (SRW locks and
//! condition variables) or 40 bytes (critical sections) and live in its own
//! memory. The first pointer-sized word holds a boxed Rust object, allocated
//! on first use; the rest of a critical section stays as the title left it.
//! A zero word means "not initialized", which is what the title's zeroed
//! statics and its `Initialize*` calls leave.
//!
//! Kernel handles (events, mutexes, semaphores, timers) are ids in this
//! module's table in the same numbering space as [`crate::foundation`]'s
//! (the range `0x6000_0000..`), and [`CloseHandle`] closes either kind.

#![allow(non_camel_case_types, non_upper_case_globals)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use super::sys_extra_common::{
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_OWNER, ERROR_TIMEOUT,
    ERROR_TOO_MANY_POSTS, FALSE, Liveness, TRUE, alive, current_thread_id, fail, liveness,
    narrow_string, wide_string,
};
use crate::Win32::Foundation::{Event, SetLastError};

type Handle = *mut c_void;

/// `WAIT_OBJECT_0`.
pub const WAIT_OBJECT_0: u32 = 0;
/// `WAIT_ABANDONED_0`: the first abandoned mutex (add the index).
pub const WAIT_ABANDONED: u32 = 0x80;
/// `WAIT_TIMEOUT`.
pub const WAIT_TIMEOUT: u32 = 258;
/// `WAIT_FAILED`.
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
/// `INFINITE`.
pub const INFINITE: u32 = 0xFFFF_FFFF;
/// `MAXIMUM_WAIT_OBJECTS`.
const MAXIMUM_WAIT_OBJECTS: u32 = 64;
/// `CONDITION_VARIABLE_LOCKMODE_SHARED`.
const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 1;
/// `CREATE_EVENT_MANUAL_RESET`.
const CREATE_EVENT_MANUAL_RESET: u32 = 1;
/// `CREATE_EVENT_INITIAL_SET`.
const CREATE_EVENT_INITIAL_SET: u32 = 2;
/// `CREATE_WAITABLE_TIMER_MANUAL_RESET`.
const CREATE_WAITABLE_TIMER_MANUAL_RESET: u32 = 1;
/// The id range this table hands out (above files and finds, below none).
const FIRST_HANDLE: usize = 0x6000_0000;

// =====================================================================
// Kernel objects
// =====================================================================

struct MutexOwner {
    live: Weak<Liveness>,
    recursion: u32,
}

#[derive(Default)]
struct MutexState {
    owner: Option<MutexOwner>,
}

struct MutexObject {
    state: Mutex<MutexState>,
    changed: Condvar,
}

impl MutexObject {
    fn new(initial_owner: bool) -> Arc<Self> {
        let object = Arc::new(Self {
            state: Mutex::new(MutexState::default()),
            changed: Condvar::new(),
        });
        if initial_owner {
            let me = liveness();
            object
                .state
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .owner = Some(MutexOwner {
                    live: Arc::downgrade(&me),
                    recursion: 1,
                });
        }
        object
    }

    fn lock(&self, timeout_ms: u32) -> u32 {
        let deadline = deadline(timeout_ms);
        let me = liveness();
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            match &state.owner {
                Some(owner) if Weak::ptr_eq(&owner.live, &Arc::downgrade(&me)) => {
                    state.owner.as_mut().expect("owner checked above").recursion += 1;
                    return WAIT_OBJECT_0;
                }
                Some(owner) if !alive(&owner.live) => {
                    // The owner exited without releasing it: Windows hands the
                    // mutex over as abandoned, with ownership granted.
                    state.owner = Some(MutexOwner {
                        live: Arc::downgrade(&me),
                        recursion: 1,
                    });
                    return WAIT_ABANDONED;
                }
                Some(_) => {}
                None => {
                    state.owner = Some(MutexOwner {
                        live: Arc::downgrade(&me),
                        recursion: 1,
                    });
                    return WAIT_OBJECT_0;
                }
            }
            state = match deadline {
                None => self
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner()),
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return WAIT_TIMEOUT;
                    }
                    let (guard, timed) = self
                        .changed
                        .wait_timeout(state, deadline - now)
                        .unwrap_or_else(|error| error.into_inner());
                    if timed.timed_out() && guard.owner.is_some() {
                        return WAIT_TIMEOUT;
                    }
                    guard
                }
            };
        }
    }

    fn release(&self) -> bool {
        let me = liveness();
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let Some(owner) = state.owner.as_mut() else {
            SetLastError(ERROR_NOT_OWNER);
            return false;
        };
        if !Weak::ptr_eq(&owner.live, &Arc::downgrade(&me)) {
            SetLastError(ERROR_NOT_OWNER);
            return false;
        }
        owner.recursion -= 1;
        if owner.recursion == 0 {
            state.owner = None;
            self.changed.notify_one();
        }
        true
    }
}

struct SemaphoreObject {
    count: Mutex<i32>,
    changed: Condvar,
    maximum: i32,
}

impl SemaphoreObject {
    fn new(initial: i32, maximum: i32) -> Arc<Self> {
        Arc::new(Self {
            count: Mutex::new(initial.max(0).min(maximum.max(0))),
            changed: Condvar::new(),
            maximum,
        })
    }

    fn wait(&self, timeout_ms: u32) -> u32 {
        let deadline = deadline(timeout_ms);
        let mut count = self.count.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            if *count > 0 {
                *count -= 1;
                return WAIT_OBJECT_0;
            }
            count = match deadline {
                None => self
                    .changed
                    .wait(count)
                    .unwrap_or_else(|error| error.into_inner()),
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return WAIT_TIMEOUT;
                    }
                    let (guard, timed) = self
                        .changed
                        .wait_timeout(count, deadline - now)
                        .unwrap_or_else(|error| error.into_inner());
                    if timed.timed_out() && *guard == 0 {
                        return WAIT_TIMEOUT;
                    }
                    guard
                }
            };
        }
    }

    fn release(&self, count: i32) -> Option<i32> {
        if count <= 0 {
            SetLastError(ERROR_INVALID_PARAMETER);
            return None;
        }
        let mut current = self.count.lock().unwrap_or_else(|error| error.into_inner());
        let previous = *current;
        if previous.saturating_add(count) > self.maximum {
            SetLastError(ERROR_TOO_MANY_POSTS);
            return None;
        }
        *current = previous + count;
        self.changed.notify_all();
        Some(previous)
    }
}

struct TimerState {
    due: Option<Instant>,
    period: Duration,
    signaled: bool,
    manual: bool,
}

struct TimerObject {
    state: Mutex<TimerState>,
    changed: Condvar,
}

impl TimerObject {
    fn new(manual: bool, initial: bool) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(TimerState {
                due: None,
                period: Duration::ZERO,
                signaled: initial,
                manual,
            }),
            changed: Condvar::new(),
        })
    }

    fn set(&self, due: Option<Instant>, period_ms: u32) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.due = due;
        state.period = Duration::from_millis(period_ms as u64);
        state.signaled = false;
        self.changed.notify_all();
    }

    fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.due = None;
        state.signaled = false;
    }

    fn wait(&self, timeout_ms: u32) -> u32 {
        let deadline = deadline(timeout_ms);
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        loop {
            if state.signaled {
                if !state.manual {
                    state.signaled = false;
                }
                return WAIT_OBJECT_0;
            }
            let now = Instant::now();
            if let Some(due) = state.due
                && now >= due
            {
                if state.period.is_zero() {
                    state.due = None;
                } else {
                    state.due = Some(due + state.period);
                }
                state.signaled = state.manual;
                return WAIT_OBJECT_0;
            }
            let until = match (state.due, deadline) {
                (Some(due), Some(deadline)) => Some(due.min(deadline)),
                (Some(due), None) => Some(due),
                (None, Some(deadline)) => Some(deadline),
                (None, None) => None,
            };
            state = match until {
                None => self
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner()),
                Some(until) => {
                    let now = Instant::now();
                    if now >= until {
                        if deadline.is_some_and(|deadline| now >= deadline) {
                            return WAIT_TIMEOUT;
                        }
                        // The due time arrived; loop to signal it.
                        state
                    } else {
                        let (guard, _) = self
                            .changed
                            .wait_timeout(state, until - now)
                            .unwrap_or_else(|error| error.into_inner());
                        guard
                    }
                }
            };
        }
    }
}

enum Kind {
    Mutex(Arc<MutexObject>),
    Semaphore(Arc<SemaphoreObject>),
    Timer(Arc<TimerObject>),
}

fn objects() -> &'static Mutex<HashMap<usize, Kind>> {
    static OBJECTS: OnceLock<Mutex<HashMap<usize, Kind>>> = OnceLock::new();
    OBJECTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn objects_locked() -> MutexGuard<'static, HashMap<usize, Kind>> {
    objects().lock().unwrap_or_else(|error| error.into_inner())
}

fn named() -> &'static Mutex<HashMap<String, usize>> {
    static NAMED: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
    NAMED.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_handle() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(FIRST_HANDLE);
    NEXT.fetch_add(8, Ordering::Relaxed)
}

fn add_named(kind: Kind, name: Option<String>) -> Handle {
    let id = next_handle();
    if let Some(name) = name {
        named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(name, id);
    }
    objects_locked().insert(id, kind);
    id as Handle
}

/// Removes one of this module's handles, reporting whether it was ours.
pub fn close(handle: Handle) -> bool {
    if handle.is_null() {
        return false;
    }
    let removed = objects_locked().remove(&(handle as usize));
    if removed.is_some() {
        let mut names = named().lock().unwrap_or_else(|error| error.into_inner());
        names.retain(|_, id| *id != handle as usize);
        true
    } else {
        false
    }
}

/// Whether `handle` is one of this module's kernel objects.
pub fn lookup_is_ours(handle: Handle) -> bool {
    objects_locked().contains_key(&(handle as usize))
}

fn lookup(handle: Handle) -> Option<Kind> {
    let objects = objects_locked();
    objects.get(&(handle as usize)).map(|kind| match kind {
        Kind::Mutex(object) => Kind::Mutex(Arc::clone(object)),
        Kind::Semaphore(object) => Kind::Semaphore(Arc::clone(object)),
        Kind::Timer(object) => Kind::Timer(Arc::clone(object)),
    })
}

fn deadline(timeout_ms: u32) -> Option<Instant> {
    (timeout_ms != INFINITE).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64))
}

/// Waits on one handle: a kernel object of ours, an event, or a thread.
pub fn wait_one(handle: Handle, timeout_ms: u32) -> u32 {
    if let Some(kind) = lookup(handle) {
        return match kind {
            Kind::Mutex(object) => object.lock(timeout_ms),
            Kind::Semaphore(object) => object.wait(timeout_ms),
            Kind::Timer(object) => object.wait(timeout_ms),
        };
    }
    if let Some(event) = crate::foundation::event(handle) {
        return if event.wait(timeout_ms) {
            WAIT_OBJECT_0
        } else {
            WAIT_TIMEOUT
        };
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(thread) = crate::foundation::thread(handle) {
        return if thread.wait(timeout_ms) {
            WAIT_OBJECT_0
        } else {
            WAIT_TIMEOUT
        };
    }
    SetLastError(ERROR_INVALID_HANDLE);
    WAIT_FAILED
}

// =====================================================================
// Exports: events
// =====================================================================

pub unsafe extern "win64" fn CreateEventW(
    _attributes: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const u16,
) -> Handle {
    let name = unsafe { wide_string(name) };
    let event = Event::new(manual_reset != 0, initial_state != 0);
    if let Some(ref name) = name
        && let Some(handle) = named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(name)
            .copied()
    {
        return handle as Handle;
    }
    let handle = crate::foundation::make_handle(crate::foundation::Object::Event(event)) as usize;
    if let Some(name) = name {
        named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(name, handle);
    }
    handle as Handle
}

pub unsafe extern "win64" fn CreateEventA(
    _attributes: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const u8,
) -> Handle {
    let name = unsafe { narrow_string(name) };
    unsafe { CreateEventNamed(name, manual_reset != 0, initial_state != 0) }
}

unsafe fn CreateEventNamed(name: Option<String>, manual: bool, initial: bool) -> Handle {
    let event = Event::new(manual, initial);
    let handle = crate::foundation::make_handle(crate::foundation::Object::Event(event)) as usize;
    if let Some(name) = name {
        named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(name, handle);
    }
    handle as Handle
}

pub unsafe extern "win64" fn CreateEventExW(
    _attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> Handle {
    let name = unsafe { wide_string(name) };
    if let Some(name) = &name
        && let Some(handle) = named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(name)
            .copied()
    {
        return handle as Handle;
    }
    unsafe {
        CreateEventNamed(
            name,
            flags & CREATE_EVENT_MANUAL_RESET != 0,
            flags & CREATE_EVENT_INITIAL_SET != 0,
        )
    }
}

pub unsafe extern "win64" fn OpenEventW(_access: u32, _inherit: i32, name: *const u16) -> Handle {
    let Some(name) = (unsafe { wide_string(name) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    let found = named()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(&name)
        .copied();
    match found {
        Some(handle) => handle as Handle,
        None => {
            SetLastError(2);
            core::ptr::null_mut()
        }
    }
}

pub extern "win64" fn SetEvent(handle: Handle) -> i32 {
    match crate::foundation::event(handle) {
        Some(event) => {
            event.set();
            TRUE
        }
        None => fail(ERROR_INVALID_HANDLE),
    }
}

pub extern "win64" fn ResetEvent(handle: Handle) -> i32 {
    match crate::foundation::event(handle) {
        Some(event) => {
            event.reset();
            TRUE
        }
        None => fail(ERROR_INVALID_HANDLE),
    }
}

pub extern "win64" fn PulseEvent(handle: Handle) -> i32 {
    match crate::foundation::event(handle) {
        Some(event) => {
            event.set();
            event.reset();
            TRUE
        }
        None => fail(ERROR_INVALID_HANDLE),
    }
}

// =====================================================================
// Exports: mutexes and semaphores
// =====================================================================

pub unsafe extern "win64" fn CreateMutexW(
    _attributes: *const c_void,
    initial_owner: i32,
    name: *const u16,
) -> Handle {
    let name = unsafe { wide_string(name) };
    if let Some(name) = &name
        && let Some(handle) = named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(name)
            .copied()
    {
        return handle as Handle;
    }
    let object = MutexObject::new(initial_owner != 0);
    add_named(Kind::Mutex(object), name)
}

pub unsafe extern "win64" fn CreateMutexA(
    _attributes: *const c_void,
    initial_owner: i32,
    name: *const u8,
) -> Handle {
    let name = unsafe { narrow_string(name) };
    let object = MutexObject::new(initial_owner != 0);
    add_named(Kind::Mutex(object), name)
}

pub unsafe extern "win64" fn OpenMutexW(_access: u32, _inherit: i32, name: *const u16) -> Handle {
    let Some(name) = (unsafe { wide_string(name) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    let found = named()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(&name)
        .copied();
    match found {
        Some(handle) => handle as Handle,
        None => {
            SetLastError(2);
            core::ptr::null_mut()
        }
    }
}

pub extern "win64" fn ReleaseMutex(handle: Handle) -> i32 {
    match lookup(handle) {
        Some(Kind::Mutex(object)) => {
            if object.release() {
                TRUE
            } else {
                FALSE
            }
        }
        Some(_) | None => fail(ERROR_INVALID_HANDLE),
    }
}

pub unsafe extern "win64" fn CreateSemaphoreW(
    _attributes: *const c_void,
    initial: i32,
    maximum: i32,
    name: *const u16,
) -> Handle {
    let name = unsafe { wide_string(name) };
    if initial < 0 || maximum <= 0 || initial > maximum {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    if let Some(name) = &name
        && let Some(handle) = named()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(name)
            .copied()
    {
        return handle as Handle;
    }
    add_named(
        Kind::Semaphore(SemaphoreObject::new(initial, maximum)),
        name,
    )
}

pub unsafe extern "win64" fn CreateSemaphoreExW(
    _attributes: *const c_void,
    initial: i32,
    maximum: i32,
    name: *const u16,
    _flags: u32,
    _access: u32,
) -> Handle {
    unsafe { CreateSemaphoreW(core::ptr::null(), initial, maximum, name) }
}

pub unsafe extern "win64" fn OpenSemaphoreW(
    _access: u32,
    _inherit: i32,
    name: *const u16,
) -> Handle {
    let Some(name) = (unsafe { wide_string(name) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    let found = named()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(&name)
        .copied();
    match found {
        Some(handle) => handle as Handle,
        None => {
            SetLastError(2);
            core::ptr::null_mut()
        }
    }
}

pub unsafe extern "win64" fn ReleaseSemaphore(
    handle: Handle,
    release_count: i32,
    previous: *mut i32,
) -> i32 {
    match lookup(handle) {
        Some(Kind::Semaphore(object)) => match object.release(release_count) {
            Some(previous_count) => {
                if !previous.is_null() {
                    // SAFETY: the caller's out pointer.
                    unsafe { *previous = previous_count };
                }
                TRUE
            }
            None => FALSE,
        },
        Some(_) | None => fail(ERROR_INVALID_HANDLE),
    }
}

// =====================================================================
// Exports: waitable timers
// =====================================================================

pub unsafe extern "win64" fn CreateWaitableTimerW(
    _attributes: *const c_void,
    manual_reset: i32,
    name: *const u16,
) -> Handle {
    let name = unsafe { wide_string(name) };
    add_named(
        Kind::Timer(TimerObject::new(manual_reset != 0, false)),
        name,
    )
}

pub unsafe extern "win64" fn CreateWaitableTimerExW(
    _attributes: *const c_void,
    name: *const u16,
    flags: u32,
    _access: u32,
) -> Handle {
    let name = unsafe { wide_string(name) };
    add_named(
        Kind::Timer(TimerObject::new(
            flags & CREATE_WAITABLE_TIMER_MANUAL_RESET != 0,
            false,
        )),
        name,
    )
}

pub unsafe extern "win64" fn SetWaitableTimer(
    handle: Handle,
    due_time: *const i64,
    period_ms: i32,
    _completion: *const c_void,
    _argument: *const c_void,
    _resume: i32,
) -> i32 {
    let Some(Kind::Timer(object)) = lookup(handle) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    if due_time.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's due-time value.
    let due = unsafe { *due_time };
    let instant = if due < 0 {
        // Relative: 100 ns units.
        Instant::now() + Duration::from_nanos(due.unsigned_abs().saturating_mul(100))
    } else {
        // Absolute: FILETIME (100 ns since 1601).
        let unix_100ns = (due as u64).saturating_sub(116_444_736_000_000_000);
        let absolute = std::time::UNIX_EPOCH
            .checked_add(Duration::from_nanos(unix_100ns.saturating_mul(100)))
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        let now = std::time::SystemTime::now();
        match absolute.duration_since(now) {
            Ok(remaining) => Instant::now() + remaining,
            Err(_) => Instant::now(),
        }
    };
    object.set(Some(instant), period_ms.max(0) as u32);
    TRUE
}

pub extern "win64" fn CancelWaitableTimer(handle: Handle) -> i32 {
    match lookup(handle) {
        Some(Kind::Timer(object)) => {
            object.cancel();
            TRUE
        }
        Some(_) | None => fail(ERROR_INVALID_HANDLE),
    }
}

// =====================================================================
// Exports: waits and CloseHandle
// =====================================================================

pub extern "win64" fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32 {
    wait_one(handle, milliseconds)
}

pub extern "win64" fn WaitForSingleObjectEx(
    handle: Handle,
    milliseconds: u32,
    _alertable: i32,
) -> u32 {
    // There is no APC queue here: an alertable wait is an ordinary wait.
    wait_one(handle, milliseconds)
}

pub unsafe extern "win64" fn WaitForMultipleObjects(
    count: u32,
    handles: *const Handle,
    wait_all: i32,
    milliseconds: u32,
) -> u32 {
    if handles.is_null() || count == 0 || count > MAXIMUM_WAIT_OBJECTS {
        return fail(ERROR_INVALID_PARAMETER) as u32;
    }
    // SAFETY: the caller passes `count` handles.
    let handles = unsafe { std::slice::from_raw_parts(handles, count as usize) };
    let deadline = deadline(milliseconds);
    if wait_all != 0 {
        for (index, handle) in handles.iter().enumerate() {
            let remaining = deadline.map_or(INFINITE, |deadline| {
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .min(u32::MAX as u128) as u32
            });
            let code = wait_one(*handle, remaining);
            match code {
                WAIT_OBJECT_0 => {}
                WAIT_ABANDONED => return WAIT_ABANDONED + index as u32,
                WAIT_TIMEOUT => return WAIT_TIMEOUT,
                _ => return code,
            }
        }
        return WAIT_OBJECT_0;
    }
    loop {
        for (index, handle) in handles.iter().enumerate() {
            match wait_one(*handle, 0) {
                WAIT_OBJECT_0 => return WAIT_OBJECT_0 + index as u32,
                WAIT_ABANDONED => return WAIT_ABANDONED + index as u32,
                WAIT_TIMEOUT => {}
                other => return other,
            }
        }
        if let Some(deadline) = deadline
            && Instant::now() >= deadline
        {
            return WAIT_TIMEOUT;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

pub unsafe extern "win64" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const Handle,
    wait_all: i32,
    milliseconds: u32,
    _alertable: i32,
) -> u32 {
    unsafe { WaitForMultipleObjects(count, handles, wait_all, milliseconds) }
}

pub extern "win64" fn CloseHandle(handle: Handle) -> i32 {
    if close(handle) {
        return TRUE;
    }
    // SAFETY: the file, find and foundation tables keep the rest.
    unsafe { crate::sys_kernel32::CloseHandle(handle) }
}

// =====================================================================
// SRW locks
// =====================================================================

struct SrwState {
    readers: u32,
    writer: bool,
    waiting_writers: u32,
}

struct Srw {
    state: Mutex<SrwState>,
    changed: Condvar,
}

impl Srw {
    fn new() -> Self {
        Self {
            state: Mutex::new(SrwState {
                readers: 0,
                writer: false,
                waiting_writers: 0,
            }),
            changed: Condvar::new(),
        }
    }
}

/// Returns the boxed `T` stored in the first pointer-sized word of `slot`,
/// allocating it the first time. A zero word means "not initialized".
///
/// # Safety
/// `slot` must be an aligned, writable pointer-sized word.
pub(crate) unsafe fn get_or_init<T>(slot: *mut c_void, make: impl FnOnce() -> T) -> *mut T {
    let cell = slot as *mut AtomicPtr<T>;
    // SAFETY: the caller promised an aligned pointer-sized word.
    let mut current = unsafe { (*cell).load(Ordering::Acquire) };
    if current.is_null() {
        let fresh = Box::into_raw(Box::new(make()));
        // SAFETY: as above.
        match unsafe {
            (*cell).compare_exchange(
                core::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
        } {
            Ok(_) => current = fresh,
            Err(existing) => {
                // SAFETY: `fresh` came from `Box::into_raw` above.
                unsafe { drop(Box::from_raw(fresh)) };
                current = existing;
            }
        }
    }
    current
}

/// Resets `slot` to zero and drops the boxed object, if any.
///
/// # Safety
/// `slot` must be an aligned, writable pointer-sized word.
pub(crate) unsafe fn take<T>(slot: *mut c_void) {
    let cell = slot as *mut AtomicPtr<T>;
    // SAFETY: the caller promised an aligned pointer-sized word.
    let pointer = unsafe { (*cell).swap(core::ptr::null_mut(), Ordering::AcqRel) };
    if !pointer.is_null() {
        // SAFETY: `pointer` came from `get_or_init`'s `Box::into_raw`.
        unsafe { drop(Box::from_raw(pointer)) };
    }
}

fn srw_acquire(lock: *mut c_void, exclusive: bool, timeout: Option<Duration>) -> bool {
    if lock.is_null() {
        return false;
    }
    // SAFETY: the caller's SRWLOCK storage.
    let srw = unsafe { get_or_init(lock, Srw::new) };
    // SAFETY: `srw` is the boxed object `get_or_init` returns.
    let srw = unsafe { &*srw };
    let deadline = timeout.map(|timeout| Instant::now() + timeout);
    let mut state = srw.state.lock().unwrap_or_else(|error| error.into_inner());
    if exclusive {
        loop {
            if !state.writer && state.readers == 0 {
                state.writer = true;
                return true;
            }
            state.waiting_writers += 1;
            let waited = wait_until(&srw.changed, state, deadline);
            state = match waited {
                Some(state) => state,
                None => {
                    state = srw.state.lock().unwrap_or_else(|error| error.into_inner());
                    state.waiting_writers -= 1;
                    return false;
                }
            };
            state.waiting_writers -= 1;
        }
    } else {
        loop {
            if !state.writer && state.waiting_writers == 0 {
                state.readers += 1;
                return true;
            }
            match wait_until(&srw.changed, state, deadline) {
                Some(next) => state = next,
                None => return false,
            }
        }
    }
}

fn wait_until<'a>(
    changed: &Condvar,
    state: MutexGuard<'a, SrwState>,
    deadline: Option<Instant>,
) -> Option<MutexGuard<'a, SrwState>> {
    match deadline {
        None => Some(
            changed
                .wait(state)
                .unwrap_or_else(|error| error.into_inner()),
        ),
        Some(deadline) => {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, _) = changed
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|error| error.into_inner());
            Some(guard)
        }
    }
}

fn srw_try(lock: *mut c_void, exclusive: bool) -> bool {
    if lock.is_null() {
        return false;
    }
    // SAFETY: the caller's SRWLOCK storage.
    let srw = unsafe { get_or_init(lock, Srw::new) };
    // SAFETY: `srw` is the boxed object `get_or_init` returns.
    let srw = unsafe { &*srw };
    let mut state = srw.state.lock().unwrap_or_else(|error| error.into_inner());
    if exclusive && !state.writer && state.readers == 0 {
        state.writer = true;
        true
    } else if !exclusive && !state.writer && state.waiting_writers == 0 {
        state.readers += 1;
        true
    } else {
        false
    }
}

fn srw_release(lock: *mut c_void, exclusive: bool) {
    if lock.is_null() {
        return;
    }
    // SAFETY: the caller's SRWLOCK storage.
    let cell = lock as *const AtomicPtr<Srw>;
    let pointer = unsafe { (*cell).load(Ordering::Acquire) };
    if pointer.is_null() {
        return;
    }
    // SAFETY: `pointer` is the boxed object `get_or_init` returns.
    let srw = unsafe { &*pointer };
    let mut state = srw.state.lock().unwrap_or_else(|error| error.into_inner());
    if exclusive {
        state.writer = false;
    } else {
        state.readers = state.readers.saturating_sub(1);
    }
    srw.changed.notify_all();
}

pub unsafe extern "win64" fn InitializeSRWLock(lock: *mut c_void) {
    if !lock.is_null() {
        // SAFETY: the caller's pointer-sized lock word.
        unsafe { (lock as *mut usize).write(0) };
    }
}

pub unsafe extern "win64" fn AcquireSRWLockExclusive(lock: *mut c_void) {
    srw_acquire(lock, true, None);
}

pub unsafe extern "win64" fn ReleaseSRWLockExclusive(lock: *mut c_void) {
    srw_release(lock, true);
}

pub unsafe extern "win64" fn AcquireSRWLockShared(lock: *mut c_void) {
    srw_acquire(lock, false, None);
}

pub unsafe extern "win64" fn ReleaseSRWLockShared(lock: *mut c_void) {
    srw_release(lock, false);
}

pub unsafe extern "win64" fn TryAcquireSRWLockExclusive(lock: *mut c_void) -> i32 {
    i32::from(srw_try(lock, true))
}

pub unsafe extern "win64" fn TryAcquireSRWLockShared(lock: *mut c_void) -> i32 {
    i32::from(srw_try(lock, false))
}

// =====================================================================
// Condition variables
// =====================================================================

struct CondVarState {
    lock: Mutex<()>,
    changed: Condvar,
}

fn condvar(pointer: *mut c_void) -> *mut CondVarState {
    // SAFETY: the caller's CONDITION_VARIABLE storage.
    unsafe {
        get_or_init(pointer, || CondVarState {
            lock: Mutex::new(()),
            changed: Condvar::new(),
        })
    }
}

pub unsafe extern "win64" fn InitializeConditionVariable(condition: *mut c_void) {
    if !condition.is_null() {
        // SAFETY: the caller's pointer-sized condition-variable word.
        unsafe { (condition as *mut usize).write(0) };
    }
}

pub extern "win64" fn WakeConditionVariable(condition: *mut c_void) {
    if condition.is_null() {
        return;
    }
    let state = condvar(condition);
    // SAFETY: `state` is the boxed object `condvar` returns.
    let state = unsafe { &*state };
    let _guard = state.lock.lock().unwrap_or_else(|error| error.into_inner());
    state.changed.notify_one();
}

pub extern "win64" fn WakeAllConditionVariable(condition: *mut c_void) {
    if condition.is_null() {
        return;
    }
    let state = condvar(condition);
    // SAFETY: `state` is the boxed object `condvar` returns.
    let state = unsafe { &*state };
    let _guard = state.lock.lock().unwrap_or_else(|error| error.into_inner());
    state.changed.notify_all();
}

pub unsafe extern "win64" fn SleepConditionVariableSRW(
    condition: *mut c_void,
    lock: *mut c_void,
    milliseconds: u32,
    flags: u32,
) -> i32 {
    if condition.is_null() || lock.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let shared = flags & CONDITION_VARIABLE_LOCKMODE_SHARED != 0;
    let state = condvar(condition);
    // SAFETY: `state` is the boxed object `condvar` returns.
    let state = unsafe { &*state };
    // Holding the condition variable's own lock across release→wait makes a
    // wake that races the release impossible to lose.
    let guard = state.lock.lock().unwrap_or_else(|error| error.into_inner());
    srw_release(lock, !shared);
    let timed_out = match deadline(milliseconds) {
        None => {
            drop(
                state
                    .changed
                    .wait(guard)
                    .unwrap_or_else(|error| error.into_inner()),
            );
            false
        }
        Some(deadline) => {
            let now = Instant::now();
            if now >= deadline {
                drop(guard);
                true
            } else {
                let outcome = state
                    .changed
                    .wait_timeout(guard, deadline - now)
                    .unwrap_or_else(|error| error.into_inner());
                outcome.1.timed_out()
            }
        }
    };
    srw_acquire(lock, !shared, None);
    if timed_out {
        SetLastError(ERROR_TIMEOUT);
        FALSE
    } else {
        TRUE
    }
}

pub unsafe extern "win64" fn SleepConditionVariableCS(
    condition: *mut c_void,
    critical_section: *mut c_void,
    milliseconds: u32,
) -> i32 {
    if condition.is_null() || critical_section.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let state = condvar(condition);
    // SAFETY: `state` is the boxed object `condvar` returns.
    let state = unsafe { &*state };
    let guard = state.lock.lock().unwrap_or_else(|error| error.into_inner());
    leave_critical_section(critical_section);
    let timed_out = match deadline(milliseconds) {
        None => {
            drop(
                state
                    .changed
                    .wait(guard)
                    .unwrap_or_else(|error| error.into_inner()),
            );
            false
        }
        Some(deadline) => {
            let now = Instant::now();
            if now >= deadline {
                drop(guard);
                true
            } else {
                let outcome = state
                    .changed
                    .wait_timeout(guard, deadline - now)
                    .unwrap_or_else(|error| error.into_inner());
                outcome.1.timed_out()
            }
        }
    };
    enter_critical_section(critical_section);
    if timed_out {
        SetLastError(ERROR_TIMEOUT);
        FALSE
    } else {
        TRUE
    }
}

// =====================================================================
// Critical sections
// =====================================================================

/// The part of `CRITICAL_SECTION` this implementation keeps: an owner and
/// its recursion count (the title's other 32 bytes are left alone).
struct CsState {
    owner: Option<(u32, Weak<Liveness>, u32)>,
    spin: u32,
}

struct CriticalSection {
    state: Mutex<CsState>,
    changed: Condvar,
}

impl CriticalSection {
    fn new() -> Self {
        Self {
            state: Mutex::new(CsState {
                owner: None,
                spin: 0,
            }),
            changed: Condvar::new(),
        }
    }
}

fn cs_object(pointer: *mut c_void) -> *mut CriticalSection {
    // SAFETY: the caller's 40-byte CRITICAL_SECTION.
    unsafe { get_or_init(pointer, CriticalSection::new) }
}

fn enter_critical_section(critical_section: *mut c_void) {
    if critical_section.is_null() {
        return;
    }
    let object = cs_object(critical_section);
    // SAFETY: `object` is the boxed object `critical_section` returns.
    let object = unsafe { &*object };
    let me = liveness();
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    // A short spin on the uncontended path, as the title's spin count asks.
    let spins = state.spin.min(4000);
    for _ in 0..spins {
        if state.owner.is_none()
            || state
                .owner
                .as_ref()
                .is_some_and(|(_, live, _)| !alive(live))
        {
            break;
        }
        drop(state);
        std::hint::spin_loop();
        state = object
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
    }
    loop {
        match state.owner.as_mut() {
            Some((_, live, recursion)) if Weak::ptr_eq(live, &Arc::downgrade(&me)) => {
                *recursion += 1;
                return;
            }
            Some((_, live, _)) if !alive(live) => {
                state.owner = Some((current_thread_id(), Arc::downgrade(&me), 1));
                return;
            }
            Some(_) => {}
            None => {
                state.owner = Some((current_thread_id(), Arc::downgrade(&me), 1));
                return;
            }
        }
        state = object
            .changed
            .wait(state)
            .unwrap_or_else(|error| error.into_inner());
    }
}

fn leave_critical_section(critical_section: *mut c_void) {
    if critical_section.is_null() {
        return;
    }
    // SAFETY: the caller's CRITICAL_SECTION, possibly not yet initialized.
    let cell = critical_section as *const AtomicPtr<CriticalSection>;
    let pointer = unsafe { (*cell).load(Ordering::Acquire) };
    if pointer.is_null() {
        return;
    }
    // SAFETY: `pointer` is the boxed object `critical_section` returns.
    let object = unsafe { &*pointer };
    let me = liveness();
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some((_, live, recursion)) = state.owner.as_mut()
        && Weak::ptr_eq(live, &Arc::downgrade(&me))
    {
        *recursion -= 1;
        if *recursion == 0 {
            state.owner = None;
            object.changed.notify_one();
        }
    }
}

pub unsafe extern "win64" fn InitializeCriticalSection(critical_section: *mut c_void) {
    if critical_section.is_null() {
        return;
    }
    // SAFETY: the caller's 40-byte CRITICAL_SECTION.
    unsafe { std::ptr::write_bytes(critical_section, 0, 40) };
    let _ = cs_object(critical_section);
}

pub unsafe extern "win64" fn InitializeCriticalSectionAndSpinCount(
    critical_section: *mut c_void,
    spin_count: u32,
) -> i32 {
    if critical_section.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: as `InitializeCriticalSection`.
    unsafe { InitializeCriticalSection(critical_section) };
    let object = cs_object(critical_section);
    // SAFETY: `object` is the boxed object `critical_section` returns.
    unsafe {
        (*object)
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .spin = spin_count
    };
    TRUE
}

pub unsafe extern "win64" fn EnterCriticalSection(critical_section: *mut c_void) {
    enter_critical_section(critical_section);
}

pub unsafe extern "win64" fn LeaveCriticalSection(critical_section: *mut c_void) {
    leave_critical_section(critical_section);
}

pub unsafe extern "win64" fn TryEnterCriticalSection(critical_section: *mut c_void) -> i32 {
    if critical_section.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let object = cs_object(critical_section);
    // SAFETY: `object` is the boxed object `critical_section` returns.
    let object = unsafe { &*object };
    let me = liveness();
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    match state.owner.as_mut() {
        Some((_, live, recursion)) if Weak::ptr_eq(live, &Arc::downgrade(&me)) => {
            *recursion += 1;
            TRUE
        }
        Some((_, live, _)) if !alive(live) => {
            state.owner = Some((current_thread_id(), Arc::downgrade(&me), 1));
            TRUE
        }
        Some(_) => FALSE,
        None => {
            state.owner = Some((current_thread_id(), Arc::downgrade(&me), 1));
            TRUE
        }
    }
}

pub unsafe extern "win64" fn DeleteCriticalSection(critical_section: *mut c_void) {
    if critical_section.is_null() {
        return;
    }
    // SAFETY: the caller's 40-byte CRITICAL_SECTION.
    unsafe { take::<CriticalSection>(critical_section) };
}

pub unsafe extern "win64" fn SetCriticalSectionSpinCount(
    critical_section: *mut c_void,
    spin_count: u32,
) -> u32 {
    if critical_section.is_null() {
        return 0;
    }
    let object = cs_object(critical_section);
    // SAFETY: `object` is the boxed object `critical_section` returns.
    let mut state = unsafe {
        (*object)
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    };
    std::mem::replace(&mut state.spin, spin_count)
}

// =====================================================================
// Interlocked singly linked list heads
// =====================================================================

/// A zeroed `SLIST_HEADER` (16 bytes) is an empty list on x64.
pub unsafe extern "win64" fn InitializeSListHead(head: *mut c_void) {
    if !head.is_null() {
        // SAFETY: the caller's 16-byte SLIST_HEADER.
        unsafe { std::ptr::write_bytes(head, 0, 16) };
    }
}

// =====================================================================
// Export table
// =====================================================================

/// The address of the export `name`, if this module implements it.
pub fn export(name: &str) -> Option<usize> {
    macro_rules! exports {
        ($($export:literal => $function:path),* $(,)?) => {
            match name {
                $($export => Some($function as *const () as usize),)*
                _ => None,
            }
        };
    }
    exports!(
        "CreateEventW" => CreateEventW,
        "CreateEventA" => CreateEventA,
        "CreateEventExW" => CreateEventExW,
        "OpenEventW" => OpenEventW,
        "SetEvent" => SetEvent,
        "ResetEvent" => ResetEvent,
        "PulseEvent" => PulseEvent,
        "CreateMutexW" => CreateMutexW,
        "CreateMutexA" => CreateMutexA,
        "OpenMutexW" => OpenMutexW,
        "ReleaseMutex" => ReleaseMutex,
        "CreateSemaphoreW" => CreateSemaphoreW,
        "CreateSemaphoreExW" => CreateSemaphoreExW,
        "OpenSemaphoreW" => OpenSemaphoreW,
        "ReleaseSemaphore" => ReleaseSemaphore,
        "CreateWaitableTimerW" => CreateWaitableTimerW,
        "CreateWaitableTimerExW" => CreateWaitableTimerExW,
        "SetWaitableTimer" => SetWaitableTimer,
        "CancelWaitableTimer" => CancelWaitableTimer,
        "WaitForSingleObject" => WaitForSingleObject,
        "WaitForSingleObjectEx" => WaitForSingleObjectEx,
        "WaitForMultipleObjects" => WaitForMultipleObjects,
        "WaitForMultipleObjectsEx" => WaitForMultipleObjectsEx,
        "CloseHandle" => CloseHandle,
        "InitializeSRWLock" => InitializeSRWLock,
        "AcquireSRWLockExclusive" => AcquireSRWLockExclusive,
        "ReleaseSRWLockExclusive" => ReleaseSRWLockExclusive,
        "AcquireSRWLockShared" => AcquireSRWLockShared,
        "ReleaseSRWLockShared" => ReleaseSRWLockShared,
        "TryAcquireSRWLockExclusive" => TryAcquireSRWLockExclusive,
        "TryAcquireSRWLockShared" => TryAcquireSRWLockShared,
        "InitializeConditionVariable" => InitializeConditionVariable,
        "SleepConditionVariableSRW" => SleepConditionVariableSRW,
        "SleepConditionVariableCS" => SleepConditionVariableCS,
        "WakeConditionVariable" => WakeConditionVariable,
        "WakeAllConditionVariable" => WakeAllConditionVariable,
        "InitializeCriticalSection" => InitializeCriticalSection,
        "InitializeCriticalSectionAndSpinCount" => InitializeCriticalSectionAndSpinCount,
        "EnterCriticalSection" => EnterCriticalSection,
        "LeaveCriticalSection" => LeaveCriticalSection,
        "TryEnterCriticalSection" => TryEnterCriticalSection,
        "DeleteCriticalSection" => DeleteCriticalSection,
        "SetCriticalSectionSpinCount" => SetCriticalSectionSpinCount,
        "InitializeSListHead" => InitializeSListHead,
    )
}
