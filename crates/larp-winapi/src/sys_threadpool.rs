//! `kernel32`'s threadpool work and timer objects, natively on Linux.
//!
//! A work object runs one callback per `SubmitThreadpoolWork` on a host
//! thread; a timer object fires its callback after a due time and then on
//! every period, as `SetThreadpoolTimer` describes. `WaitFor…Callbacks`
//! waits for the callbacks that are out, and with `cancel` also stops the
//! ones that have not started. `Close…` waits, then releases the object.
//!
//! The callback instance handed to the title is the job or timer object
//! itself (a live pointer for the duration of the call), enough for
//! `CallbackMayRunLong`/`DisassociateCurrentThreadFromCallback`, which
//! track the callback on this thread.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::c_void;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::Win32::Foundation::SetLastError;

const TRUE: i32 = 1;
const FALSE: i32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;

/// `FILETIME` as the timer reads it: 100-ns ticks since 1601, signed.
/// A negative value is a relative time from now, as `SetThreadpoolTimer`
/// documents.
const FILETIME_EPOCH_DIFF: u64 = 116_444_736_000_000_000;

type WorkCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TimerCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);

thread_local! {
    /// Whether this host thread is inside one of our callbacks.
    static IN_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

// =====================================================================
// Work objects
// =====================================================================

struct Job {
    started: AtomicBool,
    cancelled: AtomicBool,
}

impl Job {
    fn new() -> Self {
        Job {
            started: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
        }
    }
}

struct WorkState {
    jobs: Vec<Arc<Job>>,
}

struct WorkShared {
    callback: usize,
    context: usize,
    handle: AtomicUsize,
    state: Mutex<WorkState>,
    changed: Condvar,
}

impl WorkShared {
    fn lock(&self) -> MutexGuard<'_, WorkState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Waits until every submitted callback has finished; with `cancel`,
    /// also marks the ones that have not started so they are skipped.
    fn wait(&self, cancel: bool) {
        let mut state = self.lock();
        if cancel {
            for job in &state.jobs {
                job.cancelled.store(true, Ordering::Release);
            }
        }
        while !state.jobs.is_empty() {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|error| error.into_inner());
        }
    }
}

struct WorkObject {
    shared: Arc<WorkShared>,
}

fn works() -> &'static Mutex<HashMap<usize, Box<WorkObject>>> {
    static WORKS: OnceLock<Mutex<HashMap<usize, Box<WorkObject>>>> = OnceLock::new();
    WORKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn works_locked() -> MutexGuard<'static, HashMap<usize, Box<WorkObject>>> {
    works().lock().unwrap_or_else(|error| error.into_inner())
}

fn work_shared(handle: *mut c_void) -> Option<Arc<WorkShared>> {
    works_locked()
        .get(&(handle as usize))
        .map(|work| work.shared.clone())
}

/// `PTP_WORK CreateThreadpoolWork(PTP_WORK_CALLBACK pfnwk, PVOID pv,
/// PTP_CALLBACK_ENVIRON pcbe)`.
///
/// # Safety
/// `callback` must be a Win64 function of the work-callback shape.
pub unsafe extern "win64" fn CreateThreadpoolWork(
    callback: *mut c_void,
    context: *mut c_void,
    _environment: *mut c_void,
) -> *mut c_void {
    if callback.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let shared = Arc::new(WorkShared {
        callback: callback as usize,
        context: context as usize,
        handle: AtomicUsize::new(0),
        state: Mutex::new(WorkState { jobs: Vec::new() }),
        changed: Condvar::new(),
    });
    let object = Box::new(WorkObject {
        shared: shared.clone(),
    });
    let handle = (&*object as *const WorkObject as *mut c_void) as usize;
    // The callback receives this same pointer as its work object.
    shared.handle.store(handle, Ordering::Relaxed);
    works_locked().insert(handle, object);
    handle as *mut c_void
}

/// `void SubmitThreadpoolWork(PTP_WORK pwk)`.
///
/// # Safety
/// `work` must be a work object from [`CreateThreadpoolWork`].
pub unsafe extern "win64" fn SubmitThreadpoolWork(work: *mut c_void) {
    let Some(shared) = work_shared(work) else {
        return;
    };
    let job = Arc::new(Job::new());
    shared.lock().jobs.push(job.clone());
    let thread_shared = shared.clone();
    let thread_job = job.clone();
    let spawned = std::thread::Builder::new()
        .name("larp-tp-work".to_owned())
        .spawn(move || {
            if !thread_job.cancelled.load(Ordering::Acquire) {
                thread_job.started.store(true, Ordering::Release);
                // SAFETY: the callback is the title's Win64 function; the
                // object stays alive until Close, which waits for this.
                let callback: WorkCallback = unsafe { core::mem::transmute(thread_shared.callback) };
                IN_CALLBACK.with(|inside| inside.set(true));
                // SAFETY: by the contract of `CreateThreadpoolWork`.
                unsafe {
                    callback(
                        thread_job.as_ref() as *const Job as *mut c_void,
                        thread_shared.context as *mut c_void,
                        thread_shared.handle.load(Ordering::Relaxed) as *mut c_void,
                    )
                };
                IN_CALLBACK.with(|inside| inside.set(false));
            }
            let mut state = thread_shared.lock();
            state.jobs.retain(|queued| !Arc::ptr_eq(queued, &thread_job));
            drop(state);
            thread_shared.changed.notify_all();
        });
    if let Err(error) = spawned {
        eprintln!("threadpool work: no thread, the callback is not run: {error}");
        let mut state = shared.lock();
        state.jobs.retain(|queued| !Arc::ptr_eq(queued, &job));
        drop(state);
        shared.changed.notify_all();
    }
}

/// `void WaitForThreadpoolWorkCallbacks(PTP_WORK pwk, BOOL fCancelPending)`.
pub extern "win64" fn WaitForThreadpoolWorkCallbacks(work: *mut c_void, cancel: i32) {
    if let Some(shared) = work_shared(work) {
        shared.wait(cancel != FALSE);
    }
}

/// `void CloseThreadpoolWork(PTP_WORK pwk)`.
pub extern "win64" fn CloseThreadpoolWork(work: *mut c_void) {
    if work.is_null() {
        return;
    }
    if let Some(shared) = work_shared(work) {
        shared.wait(false);
    }
    works_locked().remove(&(work as usize));
}

// =====================================================================
// Timer objects
// =====================================================================

struct TimerState {
    /// Bumped by every `SetThreadpoolTimer`/close, so a waiting timer
    /// thread knows its schedule is stale.
    generation: u64,
    due: Option<Instant>,
    period_ms: u32,
    callbacks: usize,
    closed: bool,
}

struct TimerShared {
    callback: usize,
    context: usize,
    handle: AtomicUsize,
    state: Mutex<TimerState>,
    changed: Condvar,
}

impl TimerShared {
    fn lock(&self) -> MutexGuard<'_, TimerState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }
}

struct TimerObject {
    shared: Arc<TimerShared>,
}

fn timers() -> &'static Mutex<HashMap<usize, Box<TimerObject>>> {
    static TIMERS: OnceLock<Mutex<HashMap<usize, Box<TimerObject>>>> = OnceLock::new();
    TIMERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn timers_locked() -> MutexGuard<'static, HashMap<usize, Box<TimerObject>>> {
    timers().lock().unwrap_or_else(|error| error.into_inner())
}

fn timer_shared(handle: *mut c_void) -> Option<Arc<TimerShared>> {
    timers_locked()
        .get(&(handle as usize))
        .map(|timer| timer.shared.clone())
}

fn timer_loop(shared: Arc<TimerShared>) {
    loop {
        let (generation, due, period_ms) = {
            let mut state = shared.lock();
            while state.due.is_none() && !state.closed {
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
            }
            if state.closed {
                return;
            }
            (
                state.generation,
                state.due.expect("checked above"),
                state.period_ms,
            )
        };
        // Wait for the due time, waking early when the schedule changes.
        loop {
            let now = Instant::now();
            if now >= due {
                break;
            }
            let mut state = shared.lock();
            if state.closed || state.generation != generation {
                break;
            }
            let (next, _) = shared
                .changed
                .wait_timeout(state, due - now)
                .unwrap_or_else(|error| error.into_inner());
            state = next;
            if state.closed || state.generation != generation {
                break;
            }
        }
        {
            let mut state = shared.lock();
            if state.closed || state.generation != generation {
                continue;
            }
            let Some(scheduled) = state.due else {
                continue;
            };
            if Instant::now() < scheduled {
                continue;
            }
            state.callbacks += 1;
        }
        // SAFETY: the callback is the title's Win64 function; the object
        // stays alive until Close, which waits for this.
        let callback: TimerCallback = unsafe { core::mem::transmute(shared.callback) };
        IN_CALLBACK.with(|inside| inside.set(true));
        // SAFETY: by the contract of `CreateThreadpoolTimer`.
        unsafe {
            callback(
                shared.as_ref() as *const TimerShared as *mut c_void,
                shared.context as *mut c_void,
                shared.handle.load(Ordering::Relaxed) as *mut c_void,
            )
        };
        IN_CALLBACK.with(|inside| inside.set(false));
        let mut state = shared.lock();
        state.callbacks -= 1;
        if state.generation == generation {
            if period_ms == 0 {
                state.due = None;
            } else {
                state.due = Some(Instant::now() + Duration::from_millis(u64::from(period_ms)));
            }
        }
        drop(state);
        shared.changed.notify_all();
    }
}

/// `PTP_TIMER CreateThreadpoolTimer(PTP_TIMER_CALLBACK pfnti, PVOID pv,
/// PTP_CALLBACK_ENVIRON pcbe)`.
///
/// # Safety
/// `callback` must be a Win64 function of the timer-callback shape.
pub unsafe extern "win64" fn CreateThreadpoolTimer(
    callback: *mut c_void,
    context: *mut c_void,
    _environment: *mut c_void,
) -> *mut c_void {
    if callback.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let shared = Arc::new(TimerShared {
        callback: callback as usize,
        context: context as usize,
        handle: AtomicUsize::new(0),
        state: Mutex::new(TimerState {
            generation: 0,
            due: None,
            period_ms: 0,
            callbacks: 0,
            closed: false,
        }),
        changed: Condvar::new(),
    });
    let object = Box::new(TimerObject {
        shared: shared.clone(),
    });
    let handle = (&*object as *const TimerObject as *mut c_void) as usize;
    shared.handle.store(handle, Ordering::Relaxed);
    timers_locked().insert(handle, object);
    let thread_shared = shared;
    if let Err(error) = std::thread::Builder::new()
        .name("larp-tp-timer".to_owned())
        .spawn(move || timer_loop(thread_shared))
    {
        eprintln!("threadpool timer: no thread, the timer never fires: {error}");
        timers_locked().remove(&handle);
    }
    handle as *mut c_void
}

/// The instant a `FILETIME` names (negative: relative to now).
unsafe fn due_instant(due: *const u8) -> Instant {
    // SAFETY: the caller passes a readable FILETIME.
    let ticks = unsafe { core::ptr::read_unaligned(due.cast::<i64>()) };
    if ticks < 0 {
        let nanos = ticks.unsigned_abs().saturating_mul(100);
        return Instant::now() + Duration::from_nanos(nanos);
    }
    let unix_100ns = (ticks as u64).saturating_sub(FILETIME_EPOCH_DIFF);
    let since_epoch = Duration::from_nanos(unix_100ns.saturating_mul(100));
    match SystemTime::now().duration_since(UNIX_EPOCH + since_epoch) {
        Ok(left) => Instant::now() + left,
        Err(_) => Instant::now(),
    }
}

/// `void SetThreadpoolTimer(PTP_TIMER pti, PFILETIME pftDueTime, DWORD
/// msPeriod, DWORD msWindowLength)`.
///
/// A null `pftDueTime` cancels the timer.
///
/// # Safety
/// `due` must be a readable FILETIME (or null).
pub unsafe extern "win64" fn SetThreadpoolTimer(
    timer: *mut c_void,
    due: *const u8,
    period_ms: u32,
    _window_length: u32,
) {
    let Some(shared) = timer_shared(timer) else {
        return;
    };
    let mut state = shared.lock();
    state.generation = state.generation.wrapping_add(1);
    if due.is_null() {
        state.due = None;
    } else {
        // SAFETY: the caller's FILETIME.
        state.due = Some(unsafe { due_instant(due) });
        state.period_ms = period_ms;
    }
    drop(state);
    shared.changed.notify_all();
}

/// `void WaitForThreadpoolTimerCallbacks(PTP_TIMER pti, BOOL fCancelPending)`.
pub extern "win64" fn WaitForThreadpoolTimerCallbacks(timer: *mut c_void, cancel: i32) {
    let Some(shared) = timer_shared(timer) else {
        return;
    };
    let mut state = shared.lock();
    if cancel != FALSE {
        state.generation = state.generation.wrapping_add(1);
        state.due = None;
        shared.changed.notify_all();
    }
    while state.callbacks > 0 {
        state = shared
            .changed
            .wait(state)
            .unwrap_or_else(|error| error.into_inner());
    }
}

/// `void CloseThreadpoolTimer(PTP_TIMER pti)`.
pub extern "win64" fn CloseThreadpoolTimer(timer: *mut c_void) {
    if timer.is_null() {
        return;
    }
    if let Some(shared) = timer_shared(timer) {
        let mut state = shared.lock();
        state.generation = state.generation.wrapping_add(1);
        state.due = None;
        state.closed = true;
        shared.changed.notify_all();
        while state.callbacks > 0 {
            state = shared
                .changed
                .wait(state)
                .unwrap_or_else(|error| error.into_inner());
        }
        drop(state);
    }
    timers_locked().remove(&(timer as usize));
}

// =====================================================================
// Callback instance
// =====================================================================

/// `BOOL CallbackMayRunLong(PTP_CALLBACK_INSTANCE pci)`: true on a worker
/// inside a callback (which may then outlive one scheduling quantum).
pub extern "win64" fn CallbackMayRunLong(_instance: *mut c_void) -> i32 {
    if IN_CALLBACK.with(Cell::get) { TRUE } else { FALSE }
}

/// `void DisassociateCurrentThreadFromCallback(PTP_CALLBACK_INSTANCE pci)`.
pub extern "win64" fn DisassociateCurrentThreadFromCallback(_instance: *mut c_void) {
    IN_CALLBACK.with(|inside| inside.set(false));
}

// =====================================================================
// GlobalFree
// =====================================================================

/// `HGLOBAL GlobalFree(HGLOBAL hMem)`: NULL on success, the handle on a
/// failure. Global and local blocks share one heap on Windows; ours come
/// from [`crate::sys_rtl::LocalAlloc`], so this is `LocalFree`.
///
/// # Safety
/// `block` must be a block from our allocator (or null).
pub unsafe extern "win64" fn GlobalFree(block: *mut c_void) -> *mut c_void {
    // SAFETY: forwarded; `LocalFree` only frees what its table knows.
    unsafe { crate::sys_kernel32_extra::sys_rtl::LocalFree(block) }
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "CreateThreadpoolWork" => Some(CreateThreadpoolWork as *const () as usize),
        "SubmitThreadpoolWork" => Some(SubmitThreadpoolWork as *const () as usize),
        "WaitForThreadpoolWorkCallbacks" => Some(WaitForThreadpoolWorkCallbacks as *const () as usize),
        "CloseThreadpoolWork" => Some(CloseThreadpoolWork as *const () as usize),
        "CreateThreadpoolTimer" => Some(CreateThreadpoolTimer as *const () as usize),
        "SetThreadpoolTimer" => Some(SetThreadpoolTimer as *const () as usize),
        "WaitForThreadpoolTimerCallbacks" => Some(WaitForThreadpoolTimerCallbacks as *const () as usize),
        "CloseThreadpoolTimer" => Some(CloseThreadpoolTimer as *const () as usize),
        "CallbackMayRunLong" => Some(CallbackMayRunLong as *const () as usize),
        "DisassociateCurrentThreadFromCallback" => {
            Some(DisassociateCurrentThreadFromCallback as *const () as usize)
        }
        "GlobalFree" => Some(GlobalFree as *const () as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A work callback that counts its runs.
    unsafe extern "win64" fn counted(_instance: *mut c_void, context: *mut c_void, _work: *mut c_void) {
        // SAFETY: the test passes an AtomicUsize as the context.
        unsafe { (&*context.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst) };
    }

    #[test]
    fn submitted_work_runs_once_per_submit_and_close_waits() {
        let runs = AtomicUsize::new(0);
        // SAFETY: the callback and a context that outlives the object.
        let work = unsafe {
            CreateThreadpoolWork(
                counted as *const () as *mut c_void,
                (&raw const runs).cast_mut().cast(),
                core::ptr::null_mut(),
            )
        };
        assert!(!work.is_null());
        // SAFETY: a live work object.
        unsafe {
            SubmitThreadpoolWork(work);
            SubmitThreadpoolWork(work);
        }
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        CloseThreadpoolWork(work);
    }

    /// A timer callback that counts its runs.
    unsafe extern "win64" fn ticking(_instance: *mut c_void, context: *mut c_void, _timer: *mut c_void) {
        // SAFETY: the test passes an AtomicUsize as the context.
        unsafe { (&*context.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst) };
    }

    #[test]
    fn a_timer_fires_after_its_due_time_and_repeats_until_cancelled() {
        let runs = AtomicUsize::new(0);
        // SAFETY: the callback and a context that outlives the object.
        let timer = unsafe {
            CreateThreadpoolTimer(
                ticking as *const () as *mut c_void,
                (&raw const runs).cast_mut().cast(),
                core::ptr::null_mut(),
            )
        };
        assert!(!timer.is_null());
        // Ten milliseconds from now (100-ns units, negative = relative),
        // every five milliseconds.
        let due: i64 = -100_000;
        // SAFETY: a live timer and a local FILETIME.
        unsafe { SetThreadpoolTimer(timer, (&raw const due).cast(), 5, 0) };
        for _ in 0..200 {
            if runs.load(Ordering::SeqCst) >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(runs.load(Ordering::SeqCst) >= 1, "the timer fired");
        WaitForThreadpoolTimerCallbacks(timer, TRUE);
        let after = runs.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(runs.load(Ordering::SeqCst), after, "cancelled timers stop");
        CloseThreadpoolTimer(timer);
    }

    #[test]
    fn a_callback_may_run_long_only_inside_one() {
        assert_eq!(CallbackMayRunLong(core::ptr::null_mut()), FALSE);
        IN_CALLBACK.with(|inside| inside.set(true));
        assert_eq!(CallbackMayRunLong(core::ptr::null_mut()), TRUE);
        DisassociateCurrentThreadFromCallback(core::ptr::null_mut());
        assert_eq!(CallbackMayRunLong(core::ptr::null_mut()), FALSE);
    }

    #[test]
    fn a_global_block_from_the_local_heap_is_freed() {
        // SAFETY: a local allocation and its free.
        let block = unsafe { crate::sys_kernel32_extra::sys_rtl::LocalAlloc(0, 32) };
        assert!(!block.is_null());
        // SAFETY: the block above, freed once.
        assert!(unsafe { GlobalFree(block) }.is_null());
    }
}
