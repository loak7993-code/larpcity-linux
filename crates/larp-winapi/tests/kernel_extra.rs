//! The native `kernel32` extras, called the way the title calls them:
//! through `LoadLibraryA` + `GetProcAddress` and a Win64 function pointer.
//!
//! The names asserted here are the 80 imports the title's API-set DLLs were
//! missing (`census --missing`), plus the extra entry points this surface
//! implements for them.

#![cfg(all(not(windows), target_os = "linux", target_arch = "x86_64"))]
#![allow(non_snake_case)]

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use larp_winapi::Win32::Foundation::GetLastError;
use larp_winapi::Win32::library::sys::{GetProcAddress, LoadLibraryA};

/// `WAIT_OBJECT_0`.
const WAIT_OBJECT_0: u32 = 0;
/// `WAIT_ABANDONED_0`.
const WAIT_ABANDONED: u32 = 0x80;
/// `WAIT_TIMEOUT`.
const WAIT_TIMEOUT: u32 = 258;

/// The 80 names `census --missing` reported for the title.
const MISSING: &[&str] = &[
    "CoCreateGuid",
    "CoCreateInstance",
    "CoInitializeEx",
    "CoTaskMemFree",
    "CoUninitialize",
    "PropVariantClear",
    "StringFromGUID2",
    "GetDateFormatEx",
    "GetTimeFormatEx",
    "IsDebuggerPresent",
    "GetLastError",
    "UnhandledExceptionFilter",
    "FileTimeToLocalFileTime",
    "GetFileTime",
    "LocalFileTimeToFileTime",
    "SetFileTime",
    "CloseHandle",
    "LocalFree",
    "InitializeSListHead",
    "FormatMessageA",
    "GetUserDefaultLocaleName",
    "LocaleNameToLCID",
    "GetUserDefaultGeoName",
    "VirtualAlloc",
    "VirtualFree",
    "VirtualQueryEx",
    "SetNamedPipeHandleState",
    "WaitNamedPipeW",
    "GetCommandLineA",
    "GetCurrentProcess",
    "GetCurrentProcessId",
    "GetCurrentThreadId",
    "GetProcessId",
    "GetStartupInfoW",
    "GetThreadPriority",
    "OpenThread",
    "ResumeThread",
    "SetThreadPriority",
    "SuspendThread",
    "GetCurrentThreadStackLimits",
    "IsProcessorFeaturePresent",
    "SetProcessPriorityBoost",
    "GetThreadGroupAffinity",
    "QueryPerformanceCounter",
    "QueryPerformanceFrequency",
    "RtlCaptureContext",
    "RtlLookupFunctionEntry",
    "RtlVirtualUnwind",
    "MultiByteToWideChar",
    "WideCharToMultiByte",
    "lstrcmpW",
    "AcquireSRWLockExclusive",
    "CreateEventA",
    "CreateEventW",
    "CreateMutexA",
    "CreateSemaphoreExW",
    "DeleteCriticalSection",
    "EnterCriticalSection",
    "InitializeCriticalSection",
    "InitializeCriticalSectionAndSpinCount",
    "LeaveCriticalSection",
    "ReleaseMutex",
    "ReleaseSemaphore",
    "ReleaseSRWLockExclusive",
    "ResetEvent",
    "SetEvent",
    "WaitForSingleObject",
    "WaitForSingleObjectEx",
    "CreateSemaphoreW",
    "WaitForMultipleObjects",
    "GetLocalTime",
    "GetLogicalProcessorInformation",
    "GetSystemTime",
    "GetSystemTimeAsFileTime",
    "GetTickCount64",
    "GlobalMemoryStatusEx",
    "GetSystemTimePreciseAsFileTime",
    "FileTimeToSystemTime",
    "SystemTimeToFileTime",
    "WerRegisterFile",
];

/// The extra entry points implemented beside the missing ones.
const EXTRA: &[&str] = &[
    "AddVectoredExceptionHandler",
    "RemoveVectoredExceptionHandler",
    "AcquireSRWLockShared",
    "ReleaseSRWLockShared",
    "TryAcquireSRWLockExclusive",
    "TryAcquireSRWLockShared",
    "InitializeSRWLock",
    "InitializeConditionVariable",
    "SleepConditionVariableSRW",
    "SleepConditionVariableCS",
    "WakeConditionVariable",
    "WakeAllConditionVariable",
    "TryEnterCriticalSection",
    "SetCriticalSectionSpinCount",
    "PulseEvent",
    "CreateEventExW",
    "OpenEventW",
    "CreateMutexW",
    "OpenMutexW",
    "OpenSemaphoreW",
    "CreateWaitableTimerW",
    "CreateWaitableTimerExW",
    "SetWaitableTimer",
    "CancelWaitableTimer",
    "WaitForMultipleObjectsEx",
    "GetCurrentThread",
    "GetThreadId",
    "GetCommandLineW",
    "GetStartupInfoA",
    "GetTickCount",
    "GetSystemInfo",
    "GetNativeSystemInfo",
    "GetCurrentProcessorNumber",
    "SetThreadStackGuarantee",
    "TlsAlloc",
    "TlsFree",
    "TlsGetValue",
    "TlsSetValue",
    "FlsAlloc",
    "FlsFree",
    "FlsGetValue",
    "FlsSetValue",
    "InitOnceExecuteOnce",
    "InitOnceBeginInitialize",
    "InitOnceComplete",
    "SetLastError",
    "SetUnhandledExceptionFilter",
    "LocalAlloc",
    "LocalReAlloc",
    "WerUnregisterFile",
    "CoTaskMemAlloc",
    "CoTaskMemRealloc",
    "FormatMessageW",
    "lstrcmpiW",
    "CompareFileTime",
    // The threadpool and global-heap batch.
    "CreateThreadpoolWork",
    "SubmitThreadpoolWork",
    "WaitForThreadpoolWorkCallbacks",
    "CloseThreadpoolWork",
    "CreateThreadpoolTimer",
    "SetThreadpoolTimer",
    "WaitForThreadpoolTimerCallbacks",
    "CloseThreadpoolTimer",
    "CallbackMayRunLong",
    "DisassociateCurrentThreadFromCallback",
    "GlobalFree",
];

/// The built-in `kernel32.dll` module handle.
fn module() -> usize {
    static MODULE: OnceLock<usize> = OnceLock::new();
    *MODULE.get_or_init(|| unsafe { LoadLibraryA(c"kernel32.dll".as_ptr().cast()) as usize })
}

/// Looks `name` up through the export table the title reaches.
fn address(name: &str) -> Option<usize> {
    let name = std::ffi::CString::new(name).expect("no NUL in an export name");
    let found = unsafe { GetProcAddress(module() as *mut c_void, name.as_ptr().cast()) };
    found.map(|pointer| pointer as *const () as usize)
}

/// A Win64 function pointer for `name`.
fn load<T: Copy>(name: &str) -> T {
    let address = address(name).unwrap_or_else(|| panic!("{name} is not exported"));
    assert_eq!(
        size_of::<T>(),
        size_of::<usize>(),
        "{name}: function pointer size"
    );
    unsafe { std::mem::transmute_copy(&address) }
}

#[test]
fn every_missing_and_extra_name_is_exported() {
    let mut absent = Vec::new();
    for name in MISSING.iter().chain(EXTRA) {
        if address(name).is_none() {
            absent.push(*name);
        }
    }
    assert!(absent.is_empty(), "not exported: {absent:?}");
}

// =====================================================================
// SRW locks
// =====================================================================

type InitializeSRWLock = unsafe extern "win64" fn(*mut c_void);
type AcquireSRWLockExclusive = unsafe extern "win64" fn(*mut c_void);
type ReleaseSRWLockExclusive = unsafe extern "win64" fn(*mut c_void);
type AcquireSRWLockShared = unsafe extern "win64" fn(*mut c_void);
type ReleaseSRWLockShared = unsafe extern "win64" fn(*mut c_void);
type TryAcquireSRWLockExclusive = unsafe extern "win64" fn(*mut c_void) -> i32;

#[test]
fn an_srw_lock_keeps_two_threads_mutually_exclusive() {
    let initialize: InitializeSRWLock = load("InitializeSRWLock");
    let acquire: AcquireSRWLockExclusive = load("AcquireSRWLockExclusive");
    let release: ReleaseSRWLockExclusive = load("ReleaseSRWLockExclusive");
    let mut lock = [0usize; 1];
    unsafe { initialize(lock.as_mut_ptr().cast()) };
    let counter = Arc::new(AtomicUsize::new(0));
    let inside = Arc::new(AtomicI32::new(0));
    let overlaps = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(5));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let lock = lock.as_ptr() as usize;
        let counter = Arc::clone(&counter);
        let inside = Arc::clone(&inside);
        let overlaps = Arc::clone(&overlaps);
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            let lock = lock as *mut c_void;
            barrier.wait();
            for _ in 0..2_000 {
                unsafe {
                    acquire(lock);
                    if inside.fetch_add(1, Ordering::SeqCst) != 0 {
                        overlaps.fetch_add(1, Ordering::SeqCst);
                    }
                    counter.fetch_add(1, Ordering::SeqCst);
                    inside.fetch_sub(1, Ordering::SeqCst);
                    release(lock);
                }
            }
        }));
    }
    barrier.wait();
    for thread in threads {
        thread.join().expect("worker");
    }
    assert_eq!(counter.load(Ordering::SeqCst), 8_000);
    assert_eq!(overlaps.load(Ordering::SeqCst), 0);
}

#[test]
fn shared_srw_locks_admit_readers_and_exclude_a_writer() {
    let initialize: InitializeSRWLock = load("InitializeSRWLock");
    let acquire_shared: AcquireSRWLockShared = load("AcquireSRWLockShared");
    let release_shared: ReleaseSRWLockShared = load("ReleaseSRWLockShared");
    let try_exclusive: TryAcquireSRWLockExclusive = load("TryAcquireSRWLockExclusive");
    let mut lock = [0usize; 1];
    let pointer = lock.as_mut_ptr().cast::<c_void>();
    unsafe {
        initialize(pointer);
        acquire_shared(pointer);
        acquire_shared(pointer);
    }
    // Two shared holders coexist; a writer cannot join them.
    assert_eq!(unsafe { try_exclusive(pointer) }, 0);
    unsafe {
        release_shared(pointer);
        release_shared(pointer);
    }
    assert_eq!(unsafe { try_exclusive(pointer) }, 1);
}

// =====================================================================
// Condition variables
// =====================================================================

type InitializeConditionVariable = unsafe extern "win64" fn(*mut c_void);
type SleepConditionVariableSRW =
    unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32) -> i32;
type WakeConditionVariable = unsafe extern "win64" fn(*mut c_void);

#[test]
fn a_condition_variable_slept_on_is_woken_by_another_thread() {
    let initialize_srw: InitializeSRWLock = load("InitializeSRWLock");
    let acquire: AcquireSRWLockExclusive = load("AcquireSRWLockExclusive");
    let release: ReleaseSRWLockExclusive = load("ReleaseSRWLockExclusive");
    let initialize_cv: InitializeConditionVariable = load("InitializeConditionVariable");
    let sleep: SleepConditionVariableSRW = load("SleepConditionVariableSRW");
    let wake: WakeConditionVariable = load("WakeConditionVariable");

    let mut lock = [0usize; 1];
    let mut condition = [0usize; 1];
    let lock_pointer = lock.as_mut_ptr().cast::<c_void>();
    let cv_pointer = condition.as_mut_ptr().cast::<c_void>();
    unsafe {
        initialize_srw(lock_pointer);
        initialize_cv(cv_pointer);
    }
    let ready = Arc::new(AtomicI32::new(0));
    let slept = Arc::new(AtomicI32::new(0));
    let waker = {
        let slept = Arc::clone(&slept);
        let lock_address = lock_pointer as usize;
        let cv_address = cv_pointer as usize;
        std::thread::spawn(move || {
            let lock_pointer = lock_address as *mut c_void;
            let cv_pointer = cv_address as *mut c_void;
            // Take the lock the sleeper released, wake it, and let go.
            unsafe {
                acquire(lock_pointer);
                slept.store(1, Ordering::SeqCst);
                wake(cv_pointer);
                release(lock_pointer);
            }
        })
    };
    unsafe {
        acquire(lock_pointer);
        ready.store(1, Ordering::SeqCst);
        assert_eq!(sleep(cv_pointer, lock_pointer, 5_000, 0), 1);
        // The sleeper holds the lock again on return.
        assert_eq!(slept.load(Ordering::SeqCst), 1);
        release(lock_pointer);
    }
    waker.join().expect("waker");
    assert_eq!(ready.load(Ordering::SeqCst), 1);
}

// =====================================================================
// Critical sections
// =====================================================================

type InitializeCriticalSection = unsafe extern "win64" fn(*mut c_void);
type EnterCriticalSection = unsafe extern "win64" fn(*mut c_void);
type LeaveCriticalSection = unsafe extern "win64" fn(*mut c_void);
type DeleteCriticalSection = unsafe extern "win64" fn(*mut c_void);

#[test]
fn a_critical_section_serializes_two_threads() {
    let initialize: InitializeCriticalSection = load("InitializeCriticalSection");
    let enter: EnterCriticalSection = load("EnterCriticalSection");
    let leave: LeaveCriticalSection = load("LeaveCriticalSection");
    let delete: DeleteCriticalSection = load("DeleteCriticalSection");
    // The title's CRITICAL_SECTION is 40 bytes and need not be initialized.
    let mut section = [0u64; 5];
    let pointer = section.as_mut_ptr().cast::<c_void>();
    unsafe { initialize(pointer) };
    let counter = Arc::new(AtomicUsize::new(0));
    let inside = Arc::new(AtomicI32::new(0));
    let overlaps = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for _ in 0..2 {
        let pointer = pointer as usize;
        let counter = Arc::clone(&counter);
        let inside = Arc::clone(&inside);
        let overlaps = Arc::clone(&overlaps);
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            let pointer = pointer as *mut c_void;
            barrier.wait();
            for _ in 0..2_000 {
                unsafe {
                    enter(pointer);
                    if inside.fetch_add(1, Ordering::SeqCst) != 0 {
                        overlaps.fetch_add(1, Ordering::SeqCst);
                    }
                    counter.fetch_add(1, Ordering::SeqCst);
                    inside.fetch_sub(1, Ordering::SeqCst);
                    leave(pointer);
                }
            }
        }));
    }
    barrier.wait();
    for thread in threads {
        thread.join().expect("worker");
    }
    assert_eq!(counter.load(Ordering::SeqCst), 4_000);
    assert_eq!(overlaps.load(Ordering::SeqCst), 0);
    unsafe { delete(pointer) };
}

#[test]
fn a_critical_section_initialized_lazily_is_recursive_per_thread() {
    type TryEnter = unsafe extern "win64" fn(*mut c_void) -> i32;
    let enter: EnterCriticalSection = load("EnterCriticalSection");
    let leave: LeaveCriticalSection = load("LeaveCriticalSection");
    let try_enter: TryEnter = load("TryEnterCriticalSection");
    let mut section = [0u64; 5];
    let pointer = section.as_mut_ptr().cast::<c_void>();
    // No Initialize* call: the first Enter initializes the zeroed struct.
    unsafe {
        enter(pointer);
        enter(pointer);
        assert_eq!(try_enter(pointer), 1);
        leave(pointer);
        leave(pointer);
        leave(pointer);
    }
}

// =====================================================================
// Semaphores, mutexes and events
// =====================================================================

type CreateSemaphoreW =
    unsafe extern "win64" fn(*const c_void, i32, i32, *const u16) -> *mut c_void;
type ReleaseSemaphore = unsafe extern "win64" fn(*mut c_void, i32, *mut i32) -> i32;
type WaitForSingleObject = extern "win64" fn(*mut c_void, u32) -> u32;
type CloseHandle = extern "win64" fn(*mut c_void) -> i32;
type CreateMutexW = unsafe extern "win64" fn(*const c_void, i32, *const u16) -> *mut c_void;
type ReleaseMutex = extern "win64" fn(*mut c_void) -> i32;
type CreateEventW = unsafe extern "win64" fn(*const c_void, i32, i32, *const u16) -> *mut c_void;
type SetEvent = extern "win64" fn(*mut c_void) -> i32;
type ResetEvent = extern "win64" fn(*mut c_void) -> i32;

#[test]
fn a_semaphore_counts_two_posts() {
    let create: CreateSemaphoreW = load("CreateSemaphoreW");
    let release: ReleaseSemaphore = load("ReleaseSemaphore");
    let wait: WaitForSingleObject = load("WaitForSingleObject");
    let close: CloseHandle = load("CloseHandle");
    let semaphore = unsafe { create(core::ptr::null(), 2, 2, core::ptr::null()) };
    assert!(!semaphore.is_null());
    assert_eq!(wait(semaphore, 0), WAIT_OBJECT_0);
    assert_eq!(wait(semaphore, 0), WAIT_OBJECT_0);
    assert_eq!(wait(semaphore, 50), WAIT_TIMEOUT);
    let mut previous = -1;
    assert_eq!(unsafe { release(semaphore, 1, &mut previous) }, 1);
    assert_eq!(previous, 0, "the previous count is reported");
    assert_eq!(wait(semaphore, 0), WAIT_OBJECT_0);
    assert_eq!(close(semaphore), 1);
}

#[test]
fn a_mutex_is_acquired_released_and_abandoned() {
    let create: CreateMutexW = load("CreateMutexW");
    let release: ReleaseMutex = load("ReleaseMutex");
    let wait: WaitForSingleObject = load("WaitForSingleObject");
    let close: CloseHandle = load("CloseHandle");
    let mutex = unsafe { create(core::ptr::null(), 0, core::ptr::null()) };
    assert!(!mutex.is_null());
    assert_eq!(wait(mutex, 100), WAIT_OBJECT_0);
    assert_eq!(wait(mutex, 0), WAIT_OBJECT_0, "a mutex is recursive");
    assert_eq!(release(mutex), 1);
    assert_eq!(release(mutex), 1);
    assert_eq!(release(mutex), 0, "not owned after the last release");
    assert_eq!(close(mutex), 1);

    // A thread that exits owning a mutex leaves it abandoned.
    let (sender, receiver) = std::sync::mpsc::channel::<usize>();
    std::thread::spawn(move || {
        let abandoned = unsafe { create(core::ptr::null(), 1, core::ptr::null()) };
        assert!(!abandoned.is_null());
        sender.send(abandoned as usize).expect("send the handle");
        // The creating thread owns it and exits without releasing.
    })
    .join()
    .expect("owner thread");
    let abandoned = receiver.recv().expect("a handle") as *mut c_void;
    assert_eq!(wait(abandoned, 100), WAIT_ABANDONED, "abandoned mutex");
    assert_eq!(release(abandoned), 1, "the waiter now owns it");
    assert_eq!(close(abandoned), 1);
}

#[test]
fn an_event_is_set_and_reset() {
    let create: CreateEventW = load("CreateEventW");
    let set: SetEvent = load("SetEvent");
    let reset: ResetEvent = load("ResetEvent");
    let wait: WaitForSingleObject = load("WaitForSingleObject");
    let close: CloseHandle = load("CloseHandle");
    let event = unsafe { create(core::ptr::null(), 0, 0, core::ptr::null()) };
    assert!(!event.is_null());
    assert_eq!(wait(event, 10), WAIT_TIMEOUT);
    assert_eq!(set(event), 1);
    assert_eq!(wait(event, 0), WAIT_OBJECT_0);
    assert_eq!(wait(event, 0), WAIT_TIMEOUT, "auto-reset event");
    assert_eq!(set(event), 1);
    assert_eq!(reset(event), 1);
    assert_eq!(wait(event, 10), WAIT_TIMEOUT);
    assert_eq!(close(event), 1);
}

#[test]
fn wait_for_multiple_objects_reports_the_ready_index() {
    type CreateEventA = unsafe extern "win64" fn(*const c_void, i32, i32, *const u8) -> *mut c_void;
    type WaitForMultipleObjects =
        unsafe extern "win64" fn(u32, *const *mut c_void, i32, u32) -> u32;
    let create: CreateEventA = load("CreateEventA");
    let set: SetEvent = load("SetEvent");
    let wait: WaitForMultipleObjects = load("WaitForMultipleObjects");
    let close: CloseHandle = load("CloseHandle");
    let first = unsafe { create(core::ptr::null(), 0, 0, core::ptr::null()) };
    let second = unsafe { create(core::ptr::null(), 0, 0, core::ptr::null()) };
    assert!(!first.is_null() && !second.is_null());
    assert_eq!(set(second), 1);
    let handles = [first, second];
    assert_eq!(
        unsafe { wait(2, handles.as_ptr(), 0, 100) },
        WAIT_OBJECT_0 + 1
    );
    assert_eq!(close(first), 1);
    assert_eq!(close(second), 1);
}

// =====================================================================
// TLS and InitOnce
// =====================================================================

type TlsAlloc = extern "win64" fn() -> u32;
type TlsFree = extern "win64" fn(u32) -> i32;
type TlsGetValue = extern "win64" fn(u32) -> *mut c_void;
type TlsSetValue = extern "win64" fn(u32, *mut c_void) -> i32;

#[test]
fn tls_values_are_per_thread() {
    let alloc: TlsAlloc = load("TlsAlloc");
    let free: TlsFree = load("TlsFree");
    let get: TlsGetValue = load("TlsGetValue");
    let set: TlsSetValue = load("TlsSetValue");
    let index = alloc();
    assert_ne!(index, u32::MAX);
    let mut seen = [0usize; 2];
    let mut threads = Vec::new();
    for slot in 0..2 {
        let slot_index = index;
        threads.push(std::thread::spawn(move || {
            let value = (slot + 1) * 0x1234;
            assert_eq!(set(slot_index, value as *mut c_void), 1);
            assert_eq!(get(slot_index) as usize, value);
            value
        }));
    }
    for (slot, thread) in threads.into_iter().enumerate() {
        seen[slot] = thread.join().expect("thread");
    }
    assert_ne!(seen[0], seen[1]);
    assert!(get(index).is_null(), "the main thread's slot is empty");
    assert_eq!(free(index), 1);
    assert_eq!(free(index), 0, "a freed slot is invalid");
}

type InitOnceExecuteOnce =
    unsafe extern "win64" fn(*mut c_void, Option<InitOnceFn>, *mut c_void, *mut *mut c_void) -> i32;
type InitOnceFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;

static INIT_RUNS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn count_initialization(
    _once: *mut c_void,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    INIT_RUNS.fetch_add(1, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(10));
    if !context.is_null() {
        unsafe { *context = parameter };
    }
    1
}

#[test]
fn init_once_runs_once_under_contention() {
    let execute: InitOnceExecuteOnce = load("InitOnceExecuteOnce");
    INIT_RUNS.store(0, Ordering::SeqCst);
    let mut once = [0usize; 1];
    let pointer = once.as_mut_ptr().cast::<c_void>();
    let barrier = Arc::new(Barrier::new(9));
    let mut threads = Vec::new();
    for _ in 0..8 {
        let pointer = pointer as usize;
        let barrier = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            let pointer = pointer as *mut c_void;
            barrier.wait();
            let mut context = core::ptr::null_mut();
            let result = unsafe {
                execute(
                    pointer,
                    Some(count_initialization),
                    0x1234 as *mut c_void,
                    &mut context,
                )
            };
            assert_eq!(result, 1);
            assert_eq!(context as usize, 0x1234);
        }));
    }
    barrier.wait();
    for thread in threads {
        thread.join().expect("thread");
    }
    assert_eq!(INIT_RUNS.load(Ordering::SeqCst), 1);
}

// =====================================================================
// Clocks and GUIDs
// =====================================================================

type QueryPerformanceCounter = unsafe extern "win64" fn(*mut i64) -> i32;
type QueryPerformanceFrequency = unsafe extern "win64" fn(*mut i64) -> i32;
type GetSystemTimeAsFileTime = unsafe extern "win64" fn(*mut FileTime);
type GetSystemTime = unsafe extern "win64" fn(*mut SystemTimeValue);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FileTime {
    low: u32,
    high: u32,
}

impl FileTime {
    fn ticks(&self) -> u64 {
        (u64::from(self.high) << 32) | u64::from(self.low)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SystemTimeValue {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[test]
fn the_performance_counter_increases_and_has_a_frequency() {
    let counter: QueryPerformanceCounter = load("QueryPerformanceCounter");
    let frequency: QueryPerformanceFrequency = load("QueryPerformanceFrequency");
    let mut ticks = 0i64;
    let mut hertz = 0i64;
    assert_eq!(unsafe { frequency(&mut hertz) }, 1);
    assert_eq!(unsafe { counter(&mut ticks) }, 1);
    let start = ticks;
    let until = std::time::Instant::now() + Duration::from_millis(200);
    while ticks == start && std::time::Instant::now() < until {
        assert_eq!(unsafe { counter(&mut ticks) }, 1);
    }
    assert!(hertz > 0);
    assert!(ticks > start, "the counter moves");
}

#[test]
fn the_system_time_is_plausible() {
    let filetime: GetSystemTimeAsFileTime = load("GetSystemTimeAsFileTime");
    let system_time: GetSystemTime = load("GetSystemTime");
    let mut time = FileTime::default();
    unsafe { filetime(&mut time) };
    let seconds = (time.ticks() / 10_000_000) as i64 - 11_644_473_600;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("after 1970")
        .as_secs() as i64;
    assert!((now - seconds).abs() < 5, "filetime is the current time");
    let mut broken = SystemTimeValue::default();
    unsafe { system_time(&mut broken) };
    assert!((2020..=2100).contains(&broken.year));
    assert!((1..=12).contains(&broken.month));
}

type CoCreateGuid = unsafe extern "win64" fn(*mut Guid) -> i32;
type StringFromGUID2 = unsafe extern "win64" fn(*const Guid, *mut u16, i32) -> i32;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[test]
fn guids_are_created_unique_and_format_braced() {
    let create: CoCreateGuid = load("CoCreateGuid");
    let format: StringFromGUID2 = load("StringFromGUID2");
    let mut unique = HashSet::new();
    let mut guid = Guid::default();
    for _ in 0..64 {
        assert_eq!(unsafe { create(&mut guid) }, 0);
        assert!(unique.insert(guid), "a duplicate GUID");
        // Version 4, variant 1.
        assert_eq!(guid.data3 >> 12, 4);
        assert_eq!(guid.data4[0] >> 6, 2);
    }
    let mut text = [0u16; 39];
    let written = unsafe { format(&guid, text.as_mut_ptr(), 39) };
    assert_eq!(written, 39);
    let text = String::from_utf16(&text[..38]).expect("ASCII");
    assert!(text.starts_with('{') && text.ends_with('}'));
    assert_eq!(text.len(), 38);
    assert_eq!(text.chars().filter(|ch| *ch == '-').count(), 4);
}

// =====================================================================
// Virtual memory, files, locale
// =====================================================================

type VirtualAlloc = unsafe extern "win64" fn(*const c_void, usize, u32, u32) -> *mut c_void;
type VirtualFree = unsafe extern "win64" fn(*mut c_void, usize, u32) -> i32;
type VirtualQueryEx =
    unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void, usize) -> usize;

#[repr(C)]
#[derive(Default)]
struct MemoryBasicInformation {
    base: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[test]
fn virtual_memory_is_reserved_committed_queried_and_released() {
    let alloc: VirtualAlloc = load("VirtualAlloc");
    let free: VirtualFree = load("VirtualFree");
    let query: VirtualQueryEx = load("VirtualQueryEx");
    let memory = unsafe {
        alloc(
            core::ptr::null(),
            64 * 1024,
            0x3000, // MEM_COMMIT | MEM_RESERVE
            0x04,   // PAGE_READWRITE
        )
    };
    assert!(!memory.is_null());
    unsafe {
        (memory as *mut u8).write(0x5a);
        assert_eq!((memory as *const u8).read(), 0x5a);
    }
    let mut info = MemoryBasicInformation::default();
    let written = unsafe {
        query(
            core::ptr::null_mut(),
            memory,
            (&mut info as *mut MemoryBasicInformation).cast(),
            size_of::<MemoryBasicInformation>(),
        )
    };
    assert_eq!(written, size_of::<MemoryBasicInformation>());
    assert_eq!(info.base, memory);
    assert!(info.region_size >= 64 * 1024);
    assert_eq!(info.protect & 0xff, 0x04);
    assert_eq!(unsafe { free(memory, 0, 0x8000) }, 1);
}

#[test]
fn file_times_read_and_write_through_a_handle() {
    type CreateFileW = unsafe extern "win64" fn(
        *const u16,
        u32,
        u32,
        *const c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type GetFileTime =
        unsafe extern "win64" fn(*mut c_void, *mut FileTime, *mut FileTime, *mut FileTime) -> i32;
    type SetFileTime = unsafe extern "win64" fn(
        *mut c_void,
        *const FileTime,
        *const FileTime,
        *const FileTime,
    ) -> i32;
    let create: CreateFileW = load("CreateFileW");
    let get: GetFileTime = load("GetFileTime");
    let set: SetFileTime = load("SetFileTime");
    let close: CloseHandle = load("CloseHandle");

    let path = std::env::temp_dir().join(format!(
        "larp-kernel-extra-{}-{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, b"times").expect("temporary file");
    let wide: Vec<u16> = path
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let handle = unsafe {
        create(
            wide.as_ptr(),
            0x8000_0000, // GENERIC_READ
            0,
            core::ptr::null(),
            3, // OPEN_EXISTING
            0x80,
            core::ptr::null_mut(),
        )
    };
    assert_ne!(handle as isize, -1, "the temp file opened: {handle:?}");
    let mut created = FileTime::default();
    let mut accessed = FileTime::default();
    let mut written = FileTime::default();
    assert_eq!(
        unsafe { get(handle, &mut created, &mut accessed, &mut written) },
        1
    );
    assert!(written.ticks() > 0);
    let stamp = FileTime {
        low: written.low,
        high: written.high,
    };
    assert_eq!(
        unsafe { set(handle, core::ptr::null(), core::ptr::null(), &stamp) },
        1
    );
    let mut after = FileTime::default();
    assert_eq!(
        unsafe {
            get(
                handle,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &mut after,
            )
        },
        1
    );
    assert_eq!(after.ticks(), stamp.ticks());
    assert_eq!(close(handle), 1);
    let _ = std::fs::remove_file(&path);
}

type GetUserDefaultLocaleName = unsafe extern "win64" fn(*mut u16, i32) -> i32;
type LocaleNameToLCID = unsafe extern "win64" fn(*const u16, u32) -> u32;
type GetDateFormatEx = unsafe extern "win64" fn(
    *const u16,
    u32,
    *const SystemTimeValue,
    *const u16,
    *mut u16,
    i32,
    *const u16,
) -> i32;
type FormatMessageA =
    unsafe extern "win64" fn(u32, *const c_void, u32, u32, *mut u8, u32, *const usize) -> u32;

#[test]
fn the_locale_is_en_us_and_dates_format() {
    let locale: GetUserDefaultLocaleName = load("GetUserDefaultLocaleName");
    let lcid: LocaleNameToLCID = load("LocaleNameToLCID");
    let format: GetDateFormatEx = load("GetDateFormatEx");
    let mut name = [0u16; 16];
    assert_eq!(unsafe { locale(name.as_mut_ptr(), 16) }, 6);
    assert_eq!(String::from_utf16(&name[..5]).expect("ASCII"), "en-US");
    let en_us: Vec<u16> = "en-US".encode_utf16().chain(std::iter::once(0)).collect();
    assert_eq!(unsafe { lcid(en_us.as_ptr(), 0) }, 0x0409);
    let picture: Vec<u16> = "yyyy-MM-dd"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let date = SystemTimeValue {
        year: 2026,
        month: 12,
        day: 9,
        ..Default::default()
    };
    let mut text = [0u16; 32];
    let written = unsafe {
        format(
            core::ptr::null(),
            0,
            &date,
            picture.as_ptr(),
            text.as_mut_ptr(),
            32,
            core::ptr::null(),
        )
    };
    assert_eq!(written, 11);
    assert_eq!(
        String::from_utf16(&text[..10]).expect("ASCII"),
        "2026-12-09"
    );
}

#[test]
fn format_message_reads_the_system_table() {
    let format: FormatMessageA = load("FormatMessageA");
    let mut text = [0u8; 256];
    let written = unsafe {
        format(
            0x1000, // FORMAT_MESSAGE_FROM_SYSTEM
            core::ptr::null(),
            2, // ERROR_FILE_NOT_FOUND
            0,
            text.as_mut_ptr(),
            text.len() as u32,
            core::ptr::null(),
        )
    };
    assert!(written > 0);
    let text = std::str::from_utf8(&text[..written as usize]).expect("UTF-8");
    assert!(text.contains("file"), "{text}");

    // The allocate-buffer form hands back memory that `LocalFree` frees.
    type LocalFree = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
    let local_free: LocalFree = load("LocalFree");
    let mut allocated: *mut u8 = core::ptr::null_mut();
    let written = unsafe {
        format(
            0x1000 | 0x100, // FROM_SYSTEM | ALLOCATE_BUFFER
            core::ptr::null(),
            2,
            0,
            (&mut allocated as *mut *mut u8).cast(),
            0,
            core::ptr::null(),
        )
    };
    assert!(written > 0);
    assert!(!allocated.is_null());
    assert!(unsafe { local_free(allocated.cast()) }.is_null());
}

#[test]
fn the_command_line_is_built() {
    type GetCommandLineA = extern "win64" fn() -> *const u8;
    type GetCommandLineW = extern "win64" fn() -> *const u16;
    let narrow: GetCommandLineA = load("GetCommandLineA");
    let wide: GetCommandLineW = load("GetCommandLineW");
    let narrow = narrow();
    let wide = wide();
    assert!(!narrow.is_null() && !wide.is_null());
    let text = unsafe { std::ffi::CStr::from_ptr(narrow.cast()) }
        .to_string_lossy()
        .into_owned();
    assert!(!text.is_empty(), "a command line has the program name");
    let mut units = Vec::new();
    let mut index = 0;
    unsafe {
        while *wide.add(index) != 0 {
            units.push(*wide.add(index));
            index += 1;
        }
    }
    assert!(!units.is_empty());
}

#[test]
fn the_api_set_names_route_to_the_native_table() {
    // The title loads `api-ms-win-core-synch-*` and friends by name; the
    // built-in module table must answer them, not `dlopen`.
    for dll in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "api-ms-win-core-processthreads-l1-1-0.dll",
        "api-ms-win-core-memory-l1-1-0.dll",
        "api-ms-win-core-com-l1-1-0.dll",
        "api-ms-win-core-localization-l1-2-0.dll",
        "api-ms-win-core-rtlsupport-l1-1-0.dll",
    ] {
        let name = std::ffi::CString::new(dll).expect("no NUL");
        let module = unsafe { LoadLibraryA(name.as_ptr().cast()) };
        assert!(!module.is_null(), "{dll} did not load");
    }
    let name = std::ffi::CString::new("api-ms-win-core-synch-l1-1-0.dll").expect("no NUL");
    let module = unsafe { LoadLibraryA(name.as_ptr().cast()) };
    for export in [
        "InitializeSRWLock",
        "AcquireSRWLockExclusive",
        "WaitForSingleObject",
        "CreateSemaphoreW",
    ] {
        let export = std::ffi::CString::new(export).expect("no NUL");
        assert!(
            unsafe { GetProcAddress(module, export.as_ptr().cast()) }.is_some(),
            "{export:?} not found in the routed API set"
        );
    }
}

// =====================================================================
// Code-page conversions
// =====================================================================

type MultiByteToWideChar =
    unsafe extern "win64" fn(u32, u32, *const u8, i32, *mut u16, i32) -> i32;
type WideCharToMultiByte =
    unsafe extern "win64" fn(u32, u32, *const u16, i32, *mut u8, i32, *const u8, *mut i32) -> i32;

const CP_UTF8: u32 = 65001;

/// `cbMultiByte`/`cchWideChar` of -1 means "NUL-terminated, and the
/// terminator is part of the transfer": the returned count includes it and
/// the output buffer receives it. The title's device path conversion asks
/// this way and reads the result as a C string, so a missing terminator
/// leaves whatever the buffer held before on the end of the path.
#[test]
fn code_page_conversions_carry_the_terminator_for_minus_one() {
    let wide_from_narrow: MultiByteToWideChar = load("MultiByteToWideChar");
    let narrow_from_wide: WideCharToMultiByte = load("WideCharToMultiByte");
    let input: &[u8] = b"G:/common.rpf\0";

    // Size query includes the terminator.
    // SAFETY: a NUL-terminated input and a null output asks for the length.
    let needed = unsafe { wide_from_narrow(CP_UTF8, 0, input.as_ptr(), -1, std::ptr::null_mut(), 0) };
    assert_eq!(needed, 14, "13 characters and the NUL");

    let mut wide = vec![0xAAAAu16; 32];
    // SAFETY: a NUL-terminated input and a buffer of 32 units.
    let written = unsafe {
        wide_from_narrow(CP_UTF8, 0, input.as_ptr(), -1, wide.as_mut_ptr(), wide.len() as i32)
    };
    assert_eq!(written, 14);
    let expected: Vec<u16> = "G:/common.rpf".encode_utf16().chain([0]).collect();
    assert_eq!(&wide[..written as usize], &expected[..]);
    assert_eq!(wide[13], 0, "the terminator is written");

    // An explicit length does not add one, and leaves the rest untouched.
    let mut short = vec![0xAAAAu16; 32];
    // SAFETY: 13 readable bytes and a buffer of 32 units.
    let written = unsafe {
        wide_from_narrow(CP_UTF8, 0, input.as_ptr(), 13, short.as_mut_ptr(), short.len() as i32)
    };
    assert_eq!(written, 13);
    assert_eq!(short[13], 0xAAAA, "no terminator for an explicit length");

    // The reverse direction has the same contract.
    // SAFETY: a NUL-terminated wide input and a null output asks for the length.
    let needed = unsafe {
        narrow_from_wide(CP_UTF8, 0, expected.as_ptr(), -1, std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null_mut())
    };
    assert_eq!(needed, 14);
    let mut narrow = vec![0xAAu8; 32];
    // SAFETY: a NUL-terminated input and a buffer of 32 bytes.
    let written = unsafe {
        narrow_from_wide(
            CP_UTF8, 0, expected.as_ptr(), -1, narrow.as_mut_ptr(), narrow.len() as i32,
            std::ptr::null(), std::ptr::null_mut(),
        )
    };
    assert_eq!(written, 14);
    assert_eq!(&narrow[..written as usize], input);
    assert_eq!(narrow[13], 0, "the terminator is written");
}

// =====================================================================
// The advapi32 / crypt32 / winhttp tables, and GlobalFree.
// =====================================================================

/// The pseudo module handle for a built-in DLL.
fn builtin_dll(dll: &str) -> usize {
    let name = std::ffi::CString::new(dll).expect("no NUL");
    let module = unsafe { LoadLibraryA(name.as_ptr().cast()) };
    assert!(!module.is_null(), "{dll} must be a built-in module");
    module as usize
}

/// `name` in `module`'s table.
fn dll_address(module: usize, name: &str) -> Option<usize> {
    let name = std::ffi::CString::new(name).expect("no NUL");
    let found = unsafe { GetProcAddress(module as *mut c_void, name.as_ptr().cast()) };
    found.map(|pointer| pointer as *const () as usize)
}

/// A Win64 function pointer for `name` in `module`.
fn dll_fn<T: Copy>(module: usize, name: &str) -> T {
    let address = dll_address(module, name).unwrap_or_else(|| panic!("{name} is not exported"));
    unsafe { std::mem::transmute_copy(&address) }
}

fn wide_text(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

#[test]
fn the_second_dll_families_bind_their_names() {
    let advapi32 = builtin_dll("advapi32.dll");
    for name in [
        "EventRegister",
        "EventSetInformation",
        "EventWriteTransfer",
        "EventUnregister",
    ] {
        assert!(dll_address(advapi32, name).is_some(), "advapi32!{name}");
    }
    let crypt32 = builtin_dll("crypt32.dll");
    for name in [
        "CertOpenSystemStoreW",
        "CertCloseStore",
        "CertFindChainInStore",
        "CertFreeCertificateChain",
    ] {
        assert!(dll_address(crypt32, name).is_some(), "crypt32!{name}");
    }
    let winhttp = builtin_dll("winhttp.dll");
    assert!(dll_address(winhttp, "WinHttpQueryOption").is_some());
}

type EventRegister = unsafe extern "win64" fn(*const c_void, *mut c_void, *mut c_void, *mut u64) -> u32;
type EventWriteTransfer =
    unsafe extern "win64" fn(u64, *const c_void, *const c_void, *const c_void, u32, *const c_void) -> u32;
type EventUnregister = unsafe extern "win64" fn(u64) -> u32;

#[test]
fn an_etw_registration_round_trips_through_the_loader() {
    let module = builtin_dll("advapi32.dll");
    let register: EventRegister = dll_fn(module, "EventRegister");
    let write: EventWriteTransfer = dll_fn(module, "EventWriteTransfer");
    let unregister: EventUnregister = dll_fn(module, "EventUnregister");

    let provider = [0x11u8; 16];
    let mut handle: u64 = 0;
    let code = unsafe {
        register(
            provider.as_ptr().cast(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            &mut handle,
        )
    };
    assert_eq!(code, 0, "a registration succeeds");
    assert_ne!(handle, 0);

    let descriptor = [0u8; 16];
    let code = unsafe {
        write(
            handle,
            descriptor.as_ptr().cast(),
            core::ptr::null(),
            core::ptr::null(),
            0,
            core::ptr::null(),
        )
    };
    assert_eq!(code, 0, "a write is accepted by the no-consumer sink");
    assert_eq!(unsafe { unregister(handle) }, 0);
    assert_eq!(unsafe { unregister(handle) }, 6, "ERROR_INVALID_HANDLE");
}

type CertOpenSystemStoreW = unsafe extern "win64" fn(usize, *const u16) -> *mut c_void;
type CertFindChainInStore =
    unsafe extern "win64" fn(*mut c_void, u32, u32, u32, *const c_void, *mut c_void) -> *mut c_void;
type CertCloseStore = unsafe extern "win64" fn(*mut c_void, u32) -> i32;

#[test]
fn a_system_certificate_store_is_real_but_empty() {
    let module = builtin_dll("crypt32.dll");
    let open: CertOpenSystemStoreW = dll_fn(module, "CertOpenSystemStoreW");
    let find: CertFindChainInStore = dll_fn(module, "CertFindChainInStore");
    let close: CertCloseStore = dll_fn(module, "CertCloseStore");

    let root = wide_text("ROOT");
    let store = unsafe { open(0, root.as_ptr()) };
    assert!(!store.is_null(), "the store object is real");
    let chain = unsafe { find(store, 0, 0, 0, core::ptr::null(), core::ptr::null_mut()) };
    assert!(chain.is_null(), "there are no certificates on this host");
    assert_eq!(unsafe { GetLastError() }, 1168, "ERROR_NOT_FOUND");
    assert_eq!(unsafe { close(store, 0) }, 1);
    assert_eq!(unsafe { close(store, 0) }, 0, "a closed store is invalid");
    assert_eq!(unsafe { GetLastError() }, 6, "ERROR_INVALID_HANDLE");
}

type WinHttpOpen = unsafe extern "win64" fn(*const u16, u32, *const u16, *const u16, u32) -> *mut c_void;
type WinHttpQueryOption = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut u32) -> i32;
type WinHttpCloseHandle = unsafe extern "win64" fn(*mut c_void) -> i32;

#[test]
fn winhttp_query_option_answers_timeouts_and_respects_the_size_contract() {
    let module = builtin_dll("winhttp.dll");
    let open: WinHttpOpen = dll_fn(module, "WinHttpOpen");
    let query: WinHttpQueryOption = dll_fn(module, "WinHttpQueryOption");
    let close: WinHttpCloseHandle = dll_fn(module, "WinHttpCloseHandle");

    let agent = wide_text("larp-test");
    let session = unsafe { open(agent.as_ptr(), 0, core::ptr::null(), core::ptr::null(), 0) };
    assert!(!session.is_null());

    // WINHTTP_OPTION_CONNECT_TIMEOUT (2): the documented default.
    let mut value: u32 = 0;
    let mut length = 4u32;
    assert_eq!(
        unsafe { query(session, 2, (&raw mut value).cast(), &mut length) },
        1
    );
    assert_eq!(value, 60_000);

    // WINHTTP_OPTION_SEND_TIMEOUT (5): 30 seconds by default.
    let mut length = 4u32;
    assert_eq!(
        unsafe { query(session, 5, (&raw mut value).cast(), &mut length) },
        1
    );
    assert_eq!(value, 30_000);

    // A too-small buffer reports the needed size and ERROR_INSUFFICIENT_BUFFER.
    let mut short = [0u8; 2];
    let mut length = short.len() as u32;
    assert_eq!(
        unsafe { query(session, 2, short.as_mut_ptr().cast(), &mut length) },
        0
    );
    assert_eq!(length, 4);
    assert_eq!(unsafe { GetLastError() }, 122);

    // An option this layer does not model is refused, not invented.
    let mut length = 4u32;
    assert_eq!(
        unsafe { query(session, 0xDEAD, (&raw mut value).cast(), &mut length) },
        0
    );
    assert_eq!(unsafe { GetLastError() }, 87, "ERROR_INVALID_PARAMETER");

    assert_eq!(unsafe { close(session) }, 1);
}

type GlobalFree = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
type LocalAlloc = unsafe extern "win64" fn(u32, usize) -> *mut c_void;

#[test]
fn global_free_releases_a_global_block_and_refuses_a_second_free() {
    let global_free: GlobalFree = load("GlobalFree");
    let local_alloc: LocalAlloc = load("LocalAlloc");
    let block = unsafe { local_alloc(0, 64) };
    assert!(!block.is_null());
    assert!(unsafe { global_free(block) }.is_null(), "the first free succeeds");
    assert!(
        !unsafe { global_free(block) }.is_null(),
        "a block already freed is reported, not freed again"
    );
}
