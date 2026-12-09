//! `kernel32` process, thread, system information, memory and TLS calls,
//! natively on Linux, exported through
//! [`crate::sys_kernel32_extra::export`].
//!
//! The process is this process. Ids are the kernel's (`getpid`, the TEB
//! client id for threads), times are `CLOCK_MONOTONIC` and `CLOCK_REALTIME`,
//! memory is [`crate::Win32::System::Memory`], and TLS/FLS slots are
//! thread-local maps (FLS cleanup callbacks are recorded but not invoked at
//! thread exit: the title runtime owns no per-thread destructor hook here).

#![allow(non_camel_case_types, non_upper_case_globals)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::sys_extra_common::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, FALSE, FILETIME,
    SYSTEMTIME, TRUE, current_thread_id, fail, now_filetime, system_time_from_unix,
};
use crate::Win32::Foundation::{HANDLE, SetLastError};

/// `ERROR_NO_MORE_ITEMS`.
const ERROR_NO_MORE_ITEMS: u32 = 259;
/// `TLS_OUT_OF_INDEXES`.
const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
/// The largest TLS/FLS index Windows hands out (`TLS_MINIMUM_AVAILABLE`).
const TLS_SLOTS: u32 = 1088;
/// `STARTUPINFOA`/`STARTUPINFOW` size on x64.
const STARTUPINFO_SIZE: usize = 104;

// =====================================================================
// Process and threads
// =====================================================================

/// The process id that owns `handle`.
pub extern "win64" fn GetProcessId(handle: HANDLE) -> u32 {
    if handle as isize == -1 {
        return std::process::id();
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if crate::foundation::thread(handle).is_some() {
        return std::process::id();
    }
    if crate::foundation::event(handle).is_some() {
        return std::process::id();
    }
    if super::sys_sync::lookup_is_ours(handle) {
        return std::process::id();
    }
    SetLastError(ERROR_INVALID_HANDLE);
    0
}

/// The thread id behind `handle` (a thread handle or the pseudo handle).
pub extern "win64" fn GetThreadId(handle: HANDLE) -> u32 {
    if handle as isize == -2 {
        return current_thread_id();
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(thread) = crate::threading::thread_table::thread_or_current(handle) {
        return thread.id();
    }
    SetLastError(ERROR_INVALID_HANDLE);
    0
}

/// Opens a thread by id. Threads created here are in the runtime's table;
/// a std thread of ours is not addressable by id.
pub extern "win64" fn OpenThread(_access: u32, _inherit: i32, thread_id: u32) -> HANDLE {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if thread_id == current_thread_id() {
            return -2isize as HANDLE;
        }
        if let Some(thread) = crate::threading::thread_table::thread_by_id(thread_id) {
            return crate::foundation::make_handle(crate::foundation::Object::Thread(thread))
                as HANDLE;
        }
    }
    SetLastError(ERROR_INVALID_PARAMETER);
    core::ptr::null_mut()
}

/// `STARTUPINFOA`: a zeroed structure reporting no inherited handles, as a
/// console title has none.
pub unsafe extern "win64" fn GetStartupInfoA(info: *mut c_void) {
    if info.is_null() {
        return;
    }
    // SAFETY: the caller's STARTUPINFOA (104 bytes on x64).
    unsafe {
        std::ptr::write_bytes(info, 0, STARTUPINFO_SIZE);
        (info as *mut u32).write(STARTUPINFO_SIZE as u32);
    }
}

/// `STARTUPINFOW`, as [`GetStartupInfoA`].
pub unsafe extern "win64" fn GetStartupInfoW(info: *mut c_void) {
    unsafe { GetStartupInfoA(info) };
}

/// The command line, built once from `std::env::args` in both encodings.
fn command_line() -> &'static (Vec<u8>, Vec<u16>) {
    static LINE: OnceLock<(Vec<u8>, Vec<u16>)> = OnceLock::new();
    LINE.get_or_init(|| {
        let mut narrow = Vec::new();
        for (index, argument) in std::env::args_os().enumerate() {
            if index != 0 {
                narrow.push(b' ');
            }
            let text = argument.to_string_lossy();
            if text.is_empty() || text.contains([' ', '\t', '"']) {
                narrow.push(b'"');
                for byte in text.as_bytes() {
                    if *byte == b'"' {
                        narrow.push(b'\\');
                    }
                    narrow.push(*byte);
                }
                narrow.push(b'"');
            } else {
                narrow.extend_from_slice(text.as_bytes());
            }
        }
        let wide = String::from_utf8_lossy(&narrow)
            .encode_utf16()
            .collect::<Vec<u16>>();
        (narrow, wide)
    })
}

pub extern "win64" fn GetCommandLineA() -> *const u8 {
    command_line().0.as_ptr()
}

pub extern "win64" fn GetCommandLineW() -> *const u16 {
    command_line().1.as_ptr()
}

// =====================================================================
// Clocks and system time
// =====================================================================

/// A monotonic time as `(seconds, nanoseconds)`.
fn monotonic_now() -> (i64, i64) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a plain `timespec` for the kernel to fill.
        let mut time: libc::timespec = unsafe { std::mem::zeroed() };
        // SAFETY: as above; the clock id is valid.
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) } == 0 {
            return (time.tv_sec as i64, time.tv_nsec as i64);
        }
    }
    let elapsed = process_uptime();
    (elapsed.as_secs() as i64, i64::from(elapsed.subsec_nanos()))
}

fn process_uptime() -> Duration {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

pub unsafe extern "win64" fn QueryPerformanceCounter(counter: *mut i64) -> i32 {
    if counter.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let (seconds, nanoseconds) = monotonic_now();
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        *counter = seconds
            .saturating_mul(1_000_000_000)
            .saturating_add(nanoseconds)
    };
    TRUE
}

pub unsafe extern "win64" fn QueryPerformanceFrequency(frequency: *mut i64) -> i32 {
    if frequency.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *frequency = 1_000_000_000 };
    TRUE
}

pub extern "win64" fn GetTickCount() -> u32 {
    (process_uptime().as_millis() & u128::from(u32::MAX)) as u32
}

pub extern "win64" fn GetTickCount64() -> u64 {
    process_uptime().as_millis() as u64
}

/// Writes the current UTC time as a `FILETIME`.
pub unsafe extern "win64" fn GetSystemTimeAsFileTime(file_time: *mut FILETIME) {
    if !file_time.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { file_time.write(now_filetime()) };
    }
}

/// The same instant, read from `CLOCK_REALTIME` (the "precise" call).
pub unsafe extern "win64" fn GetSystemTimePreciseAsFileTime(file_time: *mut FILETIME) {
    unsafe { GetSystemTimeAsFileTime(file_time) };
}

/// The current UTC time, broken down.
pub unsafe extern "win64" fn GetSystemTime(time: *mut SYSTEMTIME) {
    if time.is_null() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        time.write(system_time_from_unix(
            now.as_secs() as i64,
            (now.subsec_millis()) as u16,
            false,
        ))
    };
}

/// The current local time, broken down.
pub unsafe extern "win64" fn GetLocalTime(time: *mut SYSTEMTIME) {
    if time.is_null() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        time.write(system_time_from_unix(
            now.as_secs() as i64,
            now.subsec_millis() as u16,
            true,
        ))
    };
}

/// The number of logical processors the machine reports.
fn processor_count() -> u32 {
    std::thread::available_parallelism().map_or(1, |count| count.get()) as u32
}

pub extern "win64" fn GetCurrentProcessorNumber() -> u32 {
    #[cfg(target_os = "linux")]
    {
        let mut cpu: u32 = 0;
        // SAFETY: the kernel writes one u32 at the pointer.
        let result = unsafe {
            libc::syscall(
                libc::SYS_getcpu,
                &mut cpu as *mut u32,
                core::ptr::null_mut::<u32>(),
                core::ptr::null_mut::<c_void>(),
            )
        };
        if result == 0 {
            return cpu;
        }
    }
    0
}

// =====================================================================
// System information
// =====================================================================

pub unsafe extern "win64" fn GetSystemInfo(info: *mut c_void) {
    // SAFETY: the caller's SYSTEM_INFO; the sys_info implementation checks null.
    unsafe { crate::Win32::System::SystemInformation::GetSystemInfo(info.cast()) };
}

pub unsafe extern "win64" fn GetNativeSystemInfo(info: *mut c_void) {
    unsafe { GetSystemInfo(info) };
}

pub unsafe extern "win64" fn GlobalMemoryStatusEx(buffer: *mut c_void) -> i32 {
    // SAFETY: the caller's MEMORYSTATUSEX.
    unsafe { crate::Win32::System::SystemInformation::GlobalMemoryStatusEx(buffer.cast()) }.0
}

/// `SYSTEM_LOGICAL_PROCESSOR_INFORMATION`: one processor mask and its
/// relationship to the others (the union is 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
    pub ProcessorMask: usize,
    pub Relationship: u32,
    pub Reserved: [u8; 4],
    pub Data: [u8; 16],
}

/// `RelationProcessorCore`.
const RELATION_PROCESSOR_CORE: u32 = 0;

pub unsafe extern "win64" fn GetLogicalProcessorInformation(
    buffer: *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    length: *mut u32,
) -> i32 {
    if length.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let count = processor_count();
    let needed = count as usize * core::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    if buffer.is_null() || (unsafe { *length } as usize) < needed {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *length = needed as u32 };
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return FALSE;
    }
    for index in 0..count as usize {
        // SAFETY: the caller's buffer has room for `count` entries.
        unsafe {
            buffer
                .add(index)
                .write(SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
                    ProcessorMask: if index < 64 { 1usize << index } else { 0 },
                    Relationship: RELATION_PROCESSOR_CORE,
                    Reserved: [0; 4],
                    Data: [0; 16],
                })
        };
    }
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *length = needed as u32 };
    TRUE
}

// =====================================================================
// Processor features, stack and priority
// =====================================================================

pub extern "win64" fn IsProcessorFeaturePresent(feature: u32) -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let present = match feature {
            // Compare-and-exchange double, MMX, RDTSC, PAE and the 128-bit
            // compare/exchange: x86-64 baseline.
            2 | 3 | 8 | 9 | 11 | 12 | 14 | 15 | 16 => true,
            6 => is_x86_feature_detected!("sse"),
            10 => is_x86_feature_detected!("sse2"),
            13 => is_x86_feature_detected!("sse3"),
            17 => is_x86_feature_detected!("xsave"),
            28 => is_x86_feature_detected!("rdrand"),
            // PF_RDTSCP_INSTRUCTION_AVAILABLE has no std detector here.
            _ => false,
        };
        i32::from(present)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = feature;
        FALSE
    }
}

/// The stack mapping holding the caller, from `/proc/self/maps`.
fn stack_bounds() -> (usize, usize) {
    let marker = 0u8;
    let address = &marker as *const u8 as usize;
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let Some(range) = fields.next() else { continue };
            let Some((start, end)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            ) else {
                continue;
            };
            if (start..end).contains(&address) {
                return (start, end);
            }
        }
    }
    let low = address.saturating_sub(1 << 20) & !0xFFF;
    (low, low + (8 << 20))
}

pub unsafe extern "win64" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    let (start, end) = stack_bounds();
    if !low.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *low = start };
    }
    if !high.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *high = end };
    }
}

pub unsafe extern "win64" fn SetThreadStackGuarantee(guarantee: *mut u32) -> i32 {
    if guarantee.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // The Linux stack grows on demand up to its rlimit; there is no reserve
    // to enlarge, so the request is accepted unchanged.
    TRUE
}

pub extern "win64" fn SetProcessPriorityBoost(_process: HANDLE, _disable: i32) -> i32 {
    TRUE
}

// =====================================================================
// TLS and FLS
// =====================================================================

fn tls_slots() -> &'static Mutex<Vec<bool>> {
    static SLOTS: OnceLock<Mutex<Vec<bool>>> = OnceLock::new();
    SLOTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn tls_slots_locked() -> MutexGuard<'static, Vec<bool>> {
    tls_slots()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

fn fls_slots() -> &'static Mutex<Vec<bool>> {
    static SLOTS: OnceLock<Mutex<Vec<bool>>> = OnceLock::new();
    SLOTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn fls_callbacks() -> &'static Mutex<Vec<Option<usize>>> {
    static CALLBACKS: OnceLock<Mutex<Vec<Option<usize>>>> = OnceLock::new();
    CALLBACKS.get_or_init(|| Mutex::new(Vec::new()))
}

thread_local! {
    static TLS_VALUES: RefCell<HashMap<u32, usize>> = RefCell::new(HashMap::new());
    static FLS_VALUES: RefCell<HashMap<u32, usize>> = RefCell::new(HashMap::new());
}

fn alloc_slot(slots: &mut Vec<bool>) -> u32 {
    if let Some(index) = slots.iter().position(|free| !free) {
        slots[index] = true;
        return index as u32;
    }
    if slots.len() as u32 >= TLS_SLOTS {
        return TLS_OUT_OF_INDEXES;
    }
    slots.push(true);
    (slots.len() - 1) as u32
}

pub extern "win64" fn TlsAlloc() -> u32 {
    let index = alloc_slot(&mut tls_slots_locked());
    if index == TLS_OUT_OF_INDEXES {
        SetLastError(ERROR_NO_MORE_ITEMS);
    }
    index
}

pub extern "win64" fn TlsFree(index: u32) -> i32 {
    let mut slots = tls_slots_locked();
    if slots.get(index as usize).copied() != Some(true) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    slots[index as usize] = false;
    TLS_VALUES.with(|values| {
        values.borrow_mut().remove(&index);
    });
    TRUE
}

pub extern "win64" fn TlsGetValue(index: u32) -> *mut c_void {
    if tls_slots_locked().get(index as usize).copied() != Some(true) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let value = TLS_VALUES.with(|values| values.borrow().get(&index).copied());
    value.unwrap_or(0) as *mut c_void
}

pub extern "win64" fn TlsSetValue(index: u32, value: *mut c_void) -> i32 {
    if tls_slots_locked().get(index as usize).copied() != Some(true) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    TLS_VALUES.with(|values| {
        if value.is_null() {
            values.borrow_mut().remove(&index);
        } else {
            values.borrow_mut().insert(index, value as usize);
        }
    });
    TRUE
}

pub extern "win64" fn FlsAlloc(callback: usize) -> u32 {
    let index = {
        let mut slots = fls_slots()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        alloc_slot(&mut slots)
    };
    if index == TLS_OUT_OF_INDEXES {
        SetLastError(ERROR_NO_MORE_ITEMS);
        return TLS_OUT_OF_INDEXES;
    }
    let mut callbacks = fls_callbacks()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if callbacks.len() <= index as usize {
        callbacks.resize(index as usize + 1, None);
    }
    callbacks[index as usize] = if callback == 0 { None } else { Some(callback) };
    index
}

pub extern "win64" fn FlsFree(index: u32) -> i32 {
    let mut slots = fls_slots()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if slots.get(index as usize).copied() != Some(true) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    slots[index as usize] = false;
    FLS_VALUES.with(|values| {
        values.borrow_mut().remove(&index);
    });
    TRUE
}

pub extern "win64" fn FlsGetValue(index: u32) -> *mut c_void {
    if fls_slots()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(index as usize)
        .copied()
        != Some(true)
    {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let value = FLS_VALUES.with(|values| values.borrow().get(&index).copied());
    value.unwrap_or(0) as *mut c_void
}

pub extern "win64" fn FlsSetValue(index: u32, value: *mut c_void) -> i32 {
    if fls_slots()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .get(index as usize)
        .copied()
        != Some(true)
    {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    FLS_VALUES.with(|values| {
        if value.is_null() {
            values.borrow_mut().remove(&index);
        } else {
            values.borrow_mut().insert(index, value as usize);
        }
    });
    TRUE
}

// =====================================================================
// InitOnce
// =====================================================================

/// The callback of `InitOnceExecuteOnce` (Win64 ABI: a BOOL result).
pub type INIT_ONCE_FN =
    Option<unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32>;

struct InitOnce {
    state: Mutex<(u8, usize)>,
    changed: Condvar,
}

impl InitOnce {
    fn new() -> Self {
        Self {
            state: Mutex::new((0, 0)),
            changed: Condvar::new(),
        }
    }
}

fn init_once(slot: *mut c_void) -> *mut InitOnce {
    // SAFETY: the caller's pointer-sized INIT_ONCE.
    unsafe { super::sys_sync::get_or_init(slot, InitOnce::new) }
}

pub unsafe extern "win64" fn InitOnceExecuteOnce(
    once: *mut c_void,
    callback: INIT_ONCE_FN,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let object = init_once(once);
    // SAFETY: `object` is the boxed object `init_once` returns.
    let object = unsafe { &*object };
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    loop {
        match state.0 {
            2 => {
                if !context.is_null() {
                    // SAFETY: the caller's out pointer.
                    unsafe { *context = state.1 as *mut c_void };
                }
                return TRUE;
            }
            1 => {
                state = object
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
            }
            _ => {
                state.0 = 1;
                break;
            }
        }
    }
    drop(state);
    let mut result_context: *mut c_void = core::ptr::null_mut();
    let result = match callback {
        // SAFETY: the caller's callback, called with its own parameter.
        Some(callback) => unsafe { callback(once, parameter, &mut result_context) },
        None => TRUE,
    };
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    state.0 = if result != 0 { 2 } else { 0 };
    state.1 = result_context as usize;
    object.changed.notify_all();
    if result != 0 && !context.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *context = result_context };
    }
    result
}

/// `INIT_ONCE_CHECK_ONLY`.
const INIT_ONCE_CHECK_ONLY: u32 = 1;
/// `INIT_ONCE_ASYNC`.
const INIT_ONCE_ASYNC: u32 = 2;
/// `INIT_ONCE_INIT_FAILED`.
const INIT_ONCE_INIT_FAILED: u32 = 4;

pub unsafe extern "win64" fn InitOnceBeginInitialize(
    once: *mut c_void,
    flags: u32,
    pending: *mut i32,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() || pending.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let object = init_once(once);
    // SAFETY: `object` is the boxed object `init_once` returns.
    let object = unsafe { &*object };
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    loop {
        match state.0 {
            2 => {
                // SAFETY: the caller's out pointer.
                unsafe {
                    *pending = FALSE;
                    if !context.is_null() {
                        *context = state.1 as *mut c_void;
                    }
                }
                return TRUE;
            }
            1 if flags & INIT_ONCE_CHECK_ONLY != 0 => {
                // SAFETY: the caller's out pointer.
                unsafe { *pending = TRUE };
                return TRUE;
            }
            1 if flags & INIT_ONCE_ASYNC != 0 => {
                // SAFETY: the caller's out pointer.
                unsafe { *pending = TRUE };
                return TRUE;
            }
            1 => {
                state = object
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
            }
            _ => {
                if flags & INIT_ONCE_CHECK_ONLY != 0 {
                    // SAFETY: the caller's out pointer.
                    unsafe { *pending = TRUE };
                    return TRUE;
                }
                state.0 = 1;
                // SAFETY: the caller's out pointer.
                unsafe { *pending = TRUE };
                return TRUE;
            }
        }
    }
}

pub unsafe extern "win64" fn InitOnceComplete(
    once: *mut c_void,
    flags: u32,
    context: *mut c_void,
) -> i32 {
    if once.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let object = init_once(once);
    // SAFETY: `object` is the boxed object `init_once` returns.
    let object = unsafe { &*object };
    let mut state = object
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if state.0 != 1 {
        // Completing an unstarted or already-complete once is not defined;
        // report success without changing what is there.
        return TRUE;
    }
    if flags & INIT_ONCE_INIT_FAILED != 0 {
        state.0 = 0;
        state.1 = 0;
    } else {
        state.0 = 2;
        state.1 = context as usize;
    }
    object.changed.notify_all();
    TRUE
}

// =====================================================================
// Virtual memory
// =====================================================================

pub unsafe extern "win64" fn VirtualAlloc(
    address: *const c_void,
    size: usize,
    allocation_type: u32,
    protect: u32,
) -> *mut c_void {
    // SAFETY: forwarded unchanged to the memory implementation.
    unsafe { crate::Win32::System::Memory::VirtualAlloc(address, size, allocation_type, protect) }
}

pub unsafe extern "win64" fn VirtualFree(address: *mut c_void, size: usize, free_type: u32) -> i32 {
    // SAFETY: forwarded unchanged to the memory implementation.
    unsafe { crate::Win32::System::Memory::VirtualFree(address, size, free_type) }.0
}

pub unsafe extern "win64" fn VirtualQueryEx(
    _process: HANDLE,
    address: *const c_void,
    buffer: *mut c_void,
    length: usize,
) -> usize {
    // SAFETY: the caller's MEMORY_BASIC_INFORMATION buffer; this process is
    // the only one there is here, so the handle is ignored.
    unsafe { crate::Win32::System::Memory::VirtualQuery(address, buffer.cast(), length) }
}

// =====================================================================
// Named pipes: no pipe namespace here
// =====================================================================

pub unsafe extern "win64" fn SetNamedPipeHandleState(
    _pipe: HANDLE,
    _mode: *const u32,
    _max_collection_count: *const u32,
    _collect_data_timeout: *const u32,
) -> i32 {
    fail(50) // ERROR_NOT_SUPPORTED
}

pub unsafe extern "win64" fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> i32 {
    fail(2) // ERROR_FILE_NOT_FOUND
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
        "GetProcessId" => GetProcessId,
        "GetThreadId" => GetThreadId,
        "OpenThread" => OpenThread,
        "GetStartupInfoA" => GetStartupInfoA,
        "GetStartupInfoW" => GetStartupInfoW,
        "GetCommandLineA" => GetCommandLineA,
        "GetCommandLineW" => GetCommandLineW,
        "QueryPerformanceCounter" => QueryPerformanceCounter,
        "QueryPerformanceFrequency" => QueryPerformanceFrequency,
        "GetTickCount" => GetTickCount,
        "GetTickCount64" => GetTickCount64,
        "GetSystemTimeAsFileTime" => GetSystemTimeAsFileTime,
        "GetSystemTimePreciseAsFileTime" => GetSystemTimePreciseAsFileTime,
        "GetSystemTime" => GetSystemTime,
        "GetLocalTime" => GetLocalTime,
        "GetCurrentProcessorNumber" => GetCurrentProcessorNumber,
        "GetSystemInfo" => GetSystemInfo,
        "GetNativeSystemInfo" => GetNativeSystemInfo,
        "GlobalMemoryStatusEx" => GlobalMemoryStatusEx,
        "GetLogicalProcessorInformation" => GetLogicalProcessorInformation,
        "IsProcessorFeaturePresent" => IsProcessorFeaturePresent,
        "GetCurrentThreadStackLimits" => GetCurrentThreadStackLimits,
        "SetThreadStackGuarantee" => SetThreadStackGuarantee,
        "SetProcessPriorityBoost" => SetProcessPriorityBoost,
        "TlsAlloc" => TlsAlloc,
        "TlsFree" => TlsFree,
        "TlsGetValue" => TlsGetValue,
        "TlsSetValue" => TlsSetValue,
        "FlsAlloc" => FlsAlloc,
        "FlsFree" => FlsFree,
        "FlsGetValue" => FlsGetValue,
        "FlsSetValue" => FlsSetValue,
        "InitOnceExecuteOnce" => InitOnceExecuteOnce,
        "InitOnceBeginInitialize" => InitOnceBeginInitialize,
        "InitOnceComplete" => InitOnceComplete,
        "VirtualAlloc" => VirtualAlloc,
        "VirtualFree" => VirtualFree,
        "VirtualQueryEx" => VirtualQueryEx,
        "SetNamedPipeHandleState" => SetNamedPipeHandleState,
        "WaitNamedPipeW" => WaitNamedPipeW,
    )
}
