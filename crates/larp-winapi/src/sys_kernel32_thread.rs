//! `kernel32` threads, natively on Linux: `CreateThread` and the calls that
//! act on its handle, exported through [`crate::sys_kernel32::export`] so
//! larp-hle's host lookups find them.
//!
//! Signatures are the Win32 ones (`extern "win64"`, raw pointers and
//! integers), because the export table hands them out as addresses that
//! larp-hle transmutes to its own declaration. The entry point a title passes
//! is Win64 code, so it is called through [`ThreadStartRoutine`].
//!
//! Semantics, as far as a POSIX host can give them:
//!
//! - a thread runs with a TEB, static TLS (attach/detach callbacks included)
//!   and an SEH alt-stack ([`crate::threading::thread_table`]),
//! - `CREATE_SUSPENDED`, `ResumeThread` and `SuspendThread` are a counted
//!   gate before the entry point (a thread suspended after it is running
//!   only sees the count change; the gate is rechecked at each wakeup),
//! - affinity is `sched_setaffinity` on the thread's tid, priority is
//!   `setpriority` (nice), and a thread name is the kernel's `comm`
//!   (truncated to 15 bytes, as Linux does).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::Win32::Foundation::{
    BOOL, E_NOTIMPL, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, FALSE, HANDLE, SetLastError,
    TRUE,
};
use crate::threading::thread_table::{self, CURRENT_THREAD, ThreadObject};

/// `THREAD_PRIORITY_ERROR_RETURN`: what `GetThreadPriority` returns on error.
const THREAD_PRIORITY_ERROR_RETURN: i32 = 0x7fff_ffff;
/// `PRIO_PROCESS` of `getpriority`/`setpriority`.
const PRIO_PROCESS: i32 = 0;
/// `CPU_SETSIZE` (1024) bits: the kernel's `cpu_set_t`.
const CPU_SET_BYTES: usize = 128;

unsafe extern "C" {
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut c_void) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const c_void) -> i32;
    fn sched_yield() -> i32;
    fn getpriority(which: i32, who: u32) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    fn pthread_self() -> usize;
    fn pthread_setname_np(thread: usize, name: *const i8) -> i32;
}

/// `GROUP_AFFINITY`: a processor mask and its group.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GROUP_AFFINITY {
    pub Mask: usize,
    pub Group: u16,
    pub Reserved: [u16; 3],
}

/// `PROCESSOR_NUMBER`: a group and a processor in it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PROCESSOR_NUMBER {
    pub Group: u16,
    pub Number: u8,
    pub Reserved: u8,
}

/// The thread a handle names: the pseudo handle, a handle, or a thread id.
fn thread_id(handle: HANDLE) -> Option<u32> {
    if handle as isize == CURRENT_THREAD {
        return Some(thread_table::current_thread_id());
    }
    if let Some(thread) = crate::foundation::thread(handle) {
        return Some(thread.id());
    }
    let id = handle as usize as u32;
    thread_table::thread_by_id(id).map(|thread| thread.id())
}

fn thread_handle(handle: HANDLE) -> Option<std::sync::Arc<ThreadObject>> {
    thread_table::thread_or_current(handle)
}

/// Replaces the calling thread's CPU mask; returns the previous one.
fn set_affinity(tid: u32, mask: usize) -> Option<usize> {
    let mut current = [0u64; CPU_SET_BYTES / 8];
    // SAFETY: the kernel fills at most cpusetsize bytes of the buffer.
    let got =
        unsafe { sched_getaffinity(tid as i32, CPU_SET_BYTES, current.as_mut_ptr().cast()) } == 0;
    let previous = if got { current[0] as usize } else { 0 };
    let mut wanted = [0u64; CPU_SET_BYTES / 8];
    wanted[0] = mask as u64;
    // SAFETY: the kernel reads at most cpusetsize bytes of the buffer.
    let set = unsafe { sched_setaffinity(tid as i32, CPU_SET_BYTES, wanted.as_ptr().cast()) } == 0;
    set.then_some(previous)
}

/// Maps a Win32 thread priority to a nice value.
fn nice_from_priority(priority: i32) -> i32 {
    match priority {
        15 => -19,
        2 => -10,
        1 => -5,
        0 => 0,
        -1 => 5,
        -2 => 10,
        -15 => 19,
        other => other.clamp(-20, 19),
    }
}

/// Maps a nice value to a Win32 thread priority.
fn priority_from_nice(nice: i32) -> i32 {
    match nice {
        value if value <= -15 => 15,
        value if value <= -10 => 2,
        value if value < 0 => 1,
        0 => 0,
        value if value <= 5 => -1,
        value if value <= 10 => -2,
        _ => -15,
    }
}

/// Reads a NUL-terminated UTF-16 string.
fn wide_string(text: *const u16) -> String {
    let mut length = 0;
    // SAFETY: the caller passes a NUL-terminated wide string.
    while unsafe { *text.add(length) } != 0 {
        length += 1;
    }
    // SAFETY: `length` units are readable before the NUL.
    let units = unsafe { std::slice::from_raw_parts(text, length) };
    String::from_utf16_lossy(units)
}

/// Names the thread: its own name with `pthread_setname_np`, another
/// thread's through `/proc/self/task/<tid>/comm`. Linux keeps 15 bytes.
fn set_thread_name(tid: u32, name: &str) -> bool {
    let mut end = name.len().min(15);
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    let name = &name[..end];
    if tid == thread_table::current_thread_id() {
        let Ok(c_name) = std::ffi::CString::new(name) else {
            return false;
        };
        // SAFETY: the name is NUL-terminated and at most 15 bytes.
        return unsafe { pthread_setname_np(pthread_self(), c_name.as_ptr()) } == 0;
    }
    std::fs::write(format!("/proc/self/task/{tid}/comm"), name).is_ok()
}

// =====================================================================
// kernel32: thread creation and lifetime
// =====================================================================

/// `CreateThread`: a thread under a Windows thread environment.
pub extern "win64" fn CreateThread(
    _attributes: *const c_void,
    stack_size: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    thread_id: *mut u32,
) -> HANDLE {
    if start.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    // SAFETY: the entry point is Win64 code by the caller's contract.
    let start: crate::threading::ThreadStartRoutine = unsafe { std::mem::transmute(start) };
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
            std::ptr::null_mut()
        }
    }
}

/// `ResumeThread`: one less suspend, returning the previous count.
pub extern "win64" fn ResumeThread(thread: HANDLE) -> u32 {
    match thread_handle(thread) {
        Some(thread) => thread.resume(),
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            u32::MAX
        }
    }
}

/// `SuspendThread`: one more suspend, returning the previous count.
pub extern "win64" fn SuspendThread(thread: HANDLE) -> u32 {
    match thread_handle(thread) {
        Some(thread) => thread.suspend(),
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            u32::MAX
        }
    }
}

/// `ExitThread`: ends the calling thread with `code` as its exit code.
pub extern "win64" fn ExitThread(code: u32) -> ! {
    thread_table::exit_thread(code)
}

/// `GetExitCodeThread`: the exit code, `STILL_ACTIVE` while it runs.
pub extern "win64" fn GetExitCodeThread(thread: HANDLE, code: *mut u32) -> BOOL {
    if code.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    match thread_handle(thread) {
        Some(thread) => {
            // SAFETY: checked non-null above.
            unsafe { *code = thread.exit_code() };
            TRUE
        }
        // The main thread has no thread object of ours: it is still running.
        None if thread as isize == CURRENT_THREAD => {
            // SAFETY: checked non-null above.
            unsafe { *code = thread_table::STILL_ACTIVE };
            TRUE
        }
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            FALSE
        }
    }
}

/// `GetCurrentThread`: the pseudo handle (-2).
pub extern "win64" fn GetCurrentThread() -> HANDLE {
    CURRENT_THREAD as usize as HANDLE
}

/// `GetCurrentThreadId`: the TEB's thread id.
pub extern "win64" fn GetCurrentThreadId() -> u32 {
    thread_table::current_thread_id()
}

/// `GetProcessIdOfThread`: every thread is this process's.
pub extern "win64" fn GetProcessIdOfThread(thread: HANDLE) -> u32 {
    match thread_id(thread) {
        Some(_) => std::process::id(),
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            0
        }
    }
}

// =====================================================================
// kernel32: placement, priority, naming, waiting
// =====================================================================

/// `SetThreadAffinityMask`: sets the thread's CPU mask, returning the old
/// one (0 on failure).
pub extern "win64" fn SetThreadAffinityMask(thread: HANDLE, mask: usize) -> usize {
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return 0;
    };
    match set_affinity(tid, mask) {
        Some(previous) => previous,
        None => {
            SetLastError(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

/// `SetThreadGroupAffinity`: the same as [`SetThreadAffinityMask`] with the
/// group spelled out (all processors are group 0 here).
pub extern "win64" fn SetThreadGroupAffinity(
    thread: HANDLE,
    affinity: *const GROUP_AFFINITY,
    previous: *mut GROUP_AFFINITY,
) -> BOOL {
    if affinity.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller passes a `GROUP_AFFINITY`.
    let wanted = unsafe { (*affinity).Mask };
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    };
    let Some(old) = set_affinity(tid, wanted) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    };
    if !previous.is_null() {
        // SAFETY: the caller passed room for a `GROUP_AFFINITY`.
        unsafe {
            *previous = GROUP_AFFINITY {
                Mask: old,
                Group: 0,
                Reserved: [0; 3],
            }
        };
    }
    TRUE
}

/// The ideal processor each thread was last told to prefer. Linux has no
/// ideal-processor knob: the hint is recorded (so a later call reports the
/// previous one) and the scheduler stays free to place the thread, which is
/// what "ideal" means on Windows too.
fn ideal_processors() -> &'static Mutex<HashMap<u32, u8>> {
    static IDEALS: OnceLock<Mutex<HashMap<u32, u8>>> = OnceLock::new();
    IDEALS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `SetThreadIdealProcessorEx`: validates the processor against the host's
/// topology, records the hint and reports the previous one.
pub unsafe extern "win64" fn SetThreadIdealProcessorEx(
    thread: HANDLE,
    ideal: *const PROCESSOR_NUMBER,
    previous: *mut PROCESSOR_NUMBER,
) -> BOOL {
    if ideal.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    };
    // SAFETY: the caller passes a `PROCESSOR_NUMBER`.
    let wanted = unsafe { *ideal };
    let processors = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    // Linux reports one processor group; a number outside this host's
    // processors is invalid, as it is on the host Windows runs on.
    if wanted.Group != 0 || usize::from(wanted.Number) >= processors {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let mut ideals = ideal_processors()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let old = ideals.insert(tid, wanted.Number).unwrap_or(0);
    drop(ideals);
    if !previous.is_null() {
        // SAFETY: the caller passed room for a `PROCESSOR_NUMBER`.
        unsafe {
            *previous = PROCESSOR_NUMBER {
                Group: 0,
                Number: old,
                Reserved: 0,
            }
        };
    }
    TRUE
}

/// `GetThreadPriority`: the thread's priority class, from its nice value.
pub extern "win64" fn GetThreadPriority(thread: HANDLE) -> i32 {
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return THREAD_PRIORITY_ERROR_RETURN;
    };
    // SAFETY: a plain query of a thread in this process.
    let nice = unsafe { getpriority(PRIO_PROCESS, tid) };
    priority_from_nice(nice)
}

/// `SetThreadPriority`: sets the thread's nice value (best effort).
pub extern "win64" fn SetThreadPriority(thread: HANDLE, priority: i32) -> BOOL {
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    };
    // SAFETY: a plain operation on a thread of this process.
    if unsafe { setpriority(PRIO_PROCESS, tid, nice_from_priority(priority)) } == 0 {
        TRUE
    } else {
        FALSE
    }
}

/// `SetThreadDescription`: names the thread (Linux truncates to 15 bytes).
pub extern "win64" fn SetThreadDescription(thread: HANDLE, description: *const u16) -> i32 {
    let Some(tid) = thread_id(thread) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return crate::Win32::Foundation::E_FAIL.0;
    };
    let name = if description.is_null() {
        String::new()
    } else {
        wide_string(description)
    };
    if set_thread_name(tid, &name) {
        crate::Win32::Foundation::S_OK.0
    } else {
        crate::Win32::Foundation::E_FAIL.0
    }
}

/// `GetThreadDescription`: names are not read back here.
pub extern "win64" fn GetThreadDescription(_thread: HANDLE, description: *mut *mut u16) -> i32 {
    if !description.is_null() {
        // SAFETY: the caller passed a writable out pointer.
        unsafe { *description = std::ptr::null_mut() };
    }
    E_NOTIMPL.0
}

/// `Sleep`: pauses the thread (`INFINITE` never returns).
pub extern "win64" fn Sleep(milliseconds: u32) {
    if milliseconds == u32::MAX {
        loop {
            std::thread::park();
        }
    }
    std::thread::sleep(std::time::Duration::from_millis(u64::from(milliseconds)));
}

/// `SwitchToThread`: yields the processor.
pub extern "win64" fn SwitchToThread() -> BOOL {
    // SAFETY: a plain scheduler call.
    unsafe { sched_yield() };
    TRUE
}

// -----------------------------------------------------------------------
// Process identity and affinity: what larp-hle's placement and xasync path
// asks of the host by name.

/// The calling process's pseudo handle, `(HANDLE)-1` as on Windows.
pub extern "win64" fn GetCurrentProcess() -> *mut core::ffi::c_void {
    usize::MAX as *mut core::ffi::c_void
}

/// The calling process's id.
pub extern "win64" fn GetCurrentProcessId() -> u32 {
    std::process::id()
}

/// The process's and the system's processor masks, from
/// `sched_getaffinity` (Linux has one processor group).
pub unsafe extern "win64" fn GetProcessAffinityMask(
    _process: *mut core::ffi::c_void,
    process_mask: *mut usize,
    system_mask: *mut usize,
) -> i32 {
    let Some(mask) = affinity_of(0) else {
        crate::Win32::Foundation::SetLastError(crate::Win32::Foundation::ERROR_INVALID_PARAMETER);
        return 0;
    };
    // SAFETY: the caller passes its own out pointers.
    unsafe {
        if !process_mask.is_null() {
            *process_mask = mask;
        }
        if !system_mask.is_null() {
            *system_mask = mask;
        }
    }
    1
}

/// A thread's group affinity: group 0 with the calling thread's CPU mask.
pub unsafe extern "win64" fn GetThreadGroupAffinity(
    _thread: *mut core::ffi::c_void,
    affinity: *mut GROUP_AFFINITY,
) -> i32 {
    let Some(mask) = affinity_of(0) else {
        return 0;
    };
    // SAFETY: the caller passes its own out pointer.
    unsafe {
        if !affinity.is_null() {
            (*affinity).Mask = mask;
            (*affinity).Group = 0;
        }
    }
    1
}

/// `sched_getaffinity`'s mask for `pid` (0: the calling thread).
fn affinity_of(pid: i32) -> Option<usize> {
    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
    }
    // A 1024-CPU mask is far beyond any machine this runs on.
    let mut set = [0u64; 16];
    // SAFETY: a plain syscall with a buffer of the right size.
    let rc = unsafe { sched_getaffinity(pid, core::mem::size_of_val(&set), set.as_mut_ptr()) };
    (rc == 0).then(|| set[0] as usize)
}

/// The host's topology, by `relation`.
///
/// TODO(port): fill cores/caches/groups from `/sys/devices/system/cpu`.
/// Reporting nothing makes placement fall back to binding nothing (correct,
/// just untuned).
pub unsafe extern "win64" fn GetLogicalProcessorInformationEx(
    _relationship: u32,
    _buffer: *mut core::ffi::c_void,
    returned: *mut u32,
) -> i32 {
    // SAFETY: the caller passes its own out pointer.
    unsafe {
        if !returned.is_null() {
            *returned = 0;
        }
    }
    0
}
