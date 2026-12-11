//! The C runtime (`ucrtbase` / `api-ms-win-crt-*`) natively on Linux.
//!
//! larp-hle forwards a title's imports from the Windows API-set CRT DLLs to
//! the host's functions; on Windows those are `ucrtbase.dll`'s. On Linux
//! there is no such DLL, so this module is the static export table those
//! lookups land on: [`export`] maps a name to the implementation here or in
//! the family modules beside it ([`sys_msvcrt_string`], [`sys_msvcrt_math`],
//! [`sys_msvcrt_stdio`], [`sys_msvcrt_convert`], [`sys_msvcrt_time`]).
//!
//! What a POSIX host can give the title:
//!
//! - the heap is the host C library's (`malloc`/`realloc`/`free`), so memory
//!   crosses the boundary safely with `libc` allocations the rest of the
//!   port makes,
//! - `errno` is per thread, and the `_errno`/`_get_errno`/`_set_errno`
//!   accessors point at it exactly as UCRT's do,
//! - the start-up table walkers (`_initterm`, `_initterm_e`), the onexit /
//!   atexit tables and the argv/environment accessors are implemented over
//!   process-wide storage; the title's own PE start-up bytes are what the
//!   runtime calls,
//! - `localeconv`/`setlocale` are the C locale,
//! - `qsort` is an allocation-free heapsort (comparator called with the
//!   Win64 ABI), `bsearch` binary search, and `rand`/`srand` MSVC's exact
//!   linear congruential generator, so a seed reproduces the same sequence.

#![allow(non_camel_case_types, non_snake_case)]

use core::cell::Cell;
use core::ffi::{c_char, c_int, c_void};
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Mutex, OnceLock};

#[path = "sys_msvcrt_convert.rs"]
pub(crate) mod sys_msvcrt_convert;
#[path = "sys_msvcrt_math.rs"]
pub(crate) mod sys_msvcrt_math;
#[path = "sys_msvcrt_stdio.rs"]
pub(crate) mod sys_msvcrt_stdio;
#[path = "sys_msvcrt_string.rs"]
pub(crate) mod sys_msvcrt_string;
#[path = "sys_msvcrt_time.rs"]
pub(crate) mod sys_msvcrt_time;

use sys_msvcrt_convert as convert;
use sys_msvcrt_math as math;
use sys_msvcrt_stdio as stdio;
use sys_msvcrt_string as string;
use sys_msvcrt_time as time;

/// `EINVAL`/`ERANGE`, as the C runtime's `errno` spells them.
pub(crate) const EINVAL: c_int = 22;
pub(crate) const ERANGE: c_int = 34;

// =====================================================================
// Heap
// =====================================================================

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(pointer: *mut c_void, size: usize) -> *mut c_void;
    fn free(pointer: *mut c_void);
}

/// `void *malloc(size_t size)`.
///
/// # Safety
/// The returned block is the host allocator's; free it with [`free`].
pub unsafe extern "win64" fn malloc_export(size: usize) -> *mut c_void {
    if size == 0 {
        // C may return null or a unique pointer; a one-byte block is unique.
        return unsafe { malloc(1) };
    }
    unsafe { malloc(size) }
}

/// The allocator `strdup` and friends use.
pub(crate) unsafe fn crt_malloc(size: usize) -> *mut c_void {
    unsafe { malloc_export(size) }
}

/// `void *calloc(size_t count, size_t size)`.
///
/// # Safety
/// As `malloc`.
pub unsafe extern "win64" fn calloc(count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        return core::ptr::null_mut();
    };
    let memory = unsafe { malloc_export(total) };
    if !memory.is_null() && total != 0 {
        unsafe { core::ptr::write_bytes(memory as *mut u8, 0, total) };
    }
    memory
}

/// `void *realloc(void *block, size_t size)`.
///
/// # Safety
/// `block` must come from `malloc`/`calloc`/`realloc`, or be null.
pub unsafe extern "win64" fn realloc_export(block: *mut c_void, size: usize) -> *mut c_void {
    unsafe { realloc(block, size) }
}

/// `void free(void *block)`.
///
/// # Safety
/// `block` must come from this allocator, or be null.
pub unsafe extern "win64" fn free_export(block: *mut c_void) {
    if !block.is_null() {
        unsafe { free(block) };
    }
}

/// MSVC's `_set_new_mode`: whether `malloc` failure calls the new handler.
/// Nothing here allocates through `operator new`, so the mode is stored and
/// the previous value returned.
static NEW_MODE: AtomicI32 = AtomicI32::new(0);

/// `int _set_new_mode(int mode)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _set_new_mode(mode: c_int) -> c_int {
    NEW_MODE.swap(mode, Ordering::SeqCst)
}

// =====================================================================
// errno
// =====================================================================

thread_local! {
    /// This thread's `errno`.
    static ERRNO: Cell<c_int> = const { Cell::new(0) };
}

/// Sets this thread's `errno` (used by the conversion/time functions).
pub(crate) fn set_errno_value(value: c_int) {
    ERRNO.with(|errno| errno.set(value));
}

/// `int *_errno(void)`.
///
/// # Safety
/// The returned pointer is valid for this thread's lifetime.
pub unsafe extern "win64" fn _errno() -> *mut c_int {
    ERRNO.with(|errno| errno.as_ptr())
}

/// `errno_t _get_errno(int *value)`.
///
/// # Safety
/// `value` must be writable.
pub unsafe extern "win64" fn _get_errno(value: *mut c_int) -> c_int {
    if value.is_null() {
        return EINVAL;
    }
    unsafe { *value = ERRNO.with(|errno| errno.get()) };
    0
}

/// `errno_t _set_errno(int value)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _set_errno(value: c_int) -> c_int {
    set_errno_value(value);
    0
}

// =====================================================================
// Process start-up and exit
// =====================================================================

/// `_onexit_table_t`: three pointers the C runtime walks.
#[repr(C)]
pub struct OnexitTable {
    _first: *mut usize,
    _last: *mut usize,
    _end: *mut usize,
}

/// The functions registered through `_register_onexit_function`.
fn onexit_functions() -> &'static Mutex<Vec<usize>> {
    static FUNCTIONS: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
    FUNCTIONS.get_or_init(|| Mutex::new(Vec::new()))
}

/// The functions registered through `_crt_atexit`.
fn atexit_functions() -> &'static Mutex<Vec<usize>> {
    static FUNCTIONS: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
    FUNCTIONS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Calls a `void (*)(void)` registration (any ABI: these are Win64 code).
unsafe fn call_void(function: usize) {
    if function != 0 {
        let function: unsafe extern "win64" fn() = unsafe { core::mem::transmute(function) };
        unsafe { function() };
    }
}

/// Runs the registered exit functions, newest first.
fn run_exit_functions() {
    let onexit: Vec<usize> = {
        let mut list = onexit_functions().lock().unwrap_or_else(|e| e.into_inner());
        core::mem::take(&mut *list)
    };
    let atexit: Vec<usize> = {
        let mut list = atexit_functions().lock().unwrap_or_else(|e| e.into_inner());
        core::mem::take(&mut *list)
    };
    for function in atexit.into_iter().rev().chain(onexit.into_iter().rev()) {
        unsafe { call_void(function) };
    }
}

/// `void _initterm(_PVFV *begin, _PVFV *end)`.
///
/// # Safety
/// `begin..end` must be a readable array of function pointers terminated by
/// nulls, as the PE start-up tables are.
pub unsafe extern "win64" fn _initterm(begin: *mut usize, end: *mut usize) {
    if begin.is_null() || end.is_null() {
        return;
    }
    let mut cursor = begin;
    while cursor < end {
        let function = unsafe { *cursor };
        if function != 0 {
            unsafe { call_void(function) };
        }
        cursor = unsafe { cursor.add(1) };
    }
}

/// `int _initterm_e(_PIFV *begin, _PIFV *end)`: stops at the first failure.
///
/// # Safety
/// As [`_initterm`]; the functions return an `int` (0 is success).
pub unsafe extern "win64" fn _initterm_e(begin: *mut usize, end: *mut usize) -> c_int {
    if begin.is_null() || end.is_null() {
        return 0;
    }
    let mut cursor = begin;
    while cursor < end {
        let function = unsafe { *cursor };
        if function != 0 {
            let function: unsafe extern "win64" fn() -> c_int =
                unsafe { core::mem::transmute(function) };
            let result = unsafe { function() };
            if result != 0 {
                return result;
            }
        }
        cursor = unsafe { cursor.add(1) };
    }
    0
}

/// `void exit(int status)`: runs the exit tables, then ends the process.
///
/// # Safety
/// Never returns.
pub unsafe extern "win64" fn exit(status: c_int) -> ! {
    run_exit_functions();
    std::process::exit(status)
}

/// `void _exit(int status)`: ends the process without running the tables.
///
/// # Safety
/// Never returns.
pub unsafe extern "win64" fn _exit(status: c_int) -> ! {
    std::process::exit(status)
}

/// `void _cexit(void)`: runs the exit tables, does not end the process.
///
/// # Safety
/// The registered functions run here.
pub unsafe extern "win64" fn _cexit() {
    run_exit_functions();
}

/// `void _c_exit(void)`: ends the process without the tables.
///
/// # Safety
/// Never returns.
pub unsafe extern "win64" fn _c_exit() -> ! {
    std::process::exit(0)
}

/// `void abort(void)`.
///
/// # Safety
/// Never returns.
pub unsafe extern "win64" fn abort() -> ! {
    std::process::abort()
}

/// The text of a NUL-terminated wide string (empty for null).
unsafe fn wide_text(text: *const u16) -> String {
    if text.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while len < 65_536 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(text, len) })
}

/// `char *strerror(int errnum)`: the C locale's message for `errnum`, in a
/// thread-local buffer as UCRT's is (the next call on the thread overwrites
/// it).
pub unsafe extern "win64" fn strerror(errnum: c_int) -> *mut c_char {
    thread_local! {
        static MESSAGE: core::cell::RefCell<[u8; 96]> = const { core::cell::RefCell::new([0u8; 96]) };
    }
    let mut unknown = String::new();
    let text: &str = match errnum {
        0 => "Success",
        1 => "Operation not permitted",
        2 => "No such file or directory",
        4 => "Interrupted function call",
        5 => "Input/output error",
        6 => "No such device or address",
        8 => "Exec format error",
        9 => "Bad file descriptor",
        10 => "No child processes",
        11 => "Resource temporarily unavailable",
        12 => "Not enough memory",
        13 => "Permission denied",
        14 => "Bad address",
        16 => "Resource device",
        17 => "File exists",
        18 => "Improper link",
        19 => "No such device",
        20 => "Not a directory",
        21 => "Is a directory",
        22 => "Invalid argument",
        23 => "Too many open files in system",
        24 => "Too many open files",
        25 => "Inappropriate I/O control operation",
        27 => "File too large",
        28 => "No space left on device",
        29 => "Invalid seek",
        30 => "Read-only file system",
        31 => "Too many links",
        32 => "Broken pipe",
        33 => "Domain error",
        34 => "Result too large",
        36 => "Resource deadlock avoided",
        38 => "Filename too long",
        39 => "No locks available",
        40 => "Function not implemented",
        41 => "Directory not empty",
        42 => "Illegal byte sequence",
        _ => {
            unknown = format!("Unknown error {errnum}");
            &unknown
        }
    };
    MESSAGE.with(|cell| {
        let mut buffer = cell.borrow_mut();
        let bytes = text.as_bytes();
        let len = bytes.len().min(buffer.len() - 1);
        buffer[..len].copy_from_slice(&bytes[..len]);
        buffer[len] = 0;
        buffer.as_mut_ptr().cast::<c_char>()
    })
}

/// `void _wassert(const wchar_t *expression, const wchar_t *file, unsigned
/// line)`: the MSVC assertion report, then an abort.
///
/// # Safety
/// Both strings must be NUL-terminated (or null).
pub unsafe extern "win64" fn _wassert(expression: *const u16, file: *const u16, line: u32) {
    let expression = unsafe { wide_text(expression) };
    let file = unsafe { wide_text(file) };
    eprintln!("Assertion failed: {expression}, file {file}, line {line}");
    std::process::abort();
}

/// The functions registered for a quick exit, last registered first.
static QUICK_EXIT: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// `int _crt_at_quick_exit(void (__cdecl *function)(void))`: registers a
/// function for `quick_exit`. The title never calls `quick_exit` (nor
/// imports it); the table is here so a registration is real, and a future
/// `_crt_quick_exit` can run it last-in-first-out.
///
/// # Safety
/// `function` must be a Win64 function of no arguments.
pub unsafe extern "win64" fn _crt_at_quick_exit(function: usize) -> c_int {
    if function == 0 {
        return 22; // EINVAL
    }
    QUICK_EXIT
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(function);
    0
}

static ABORT_BEHAVIOR: AtomicU32 = AtomicU32::new(0);

/// `unsigned int _set_abort_behavior(unsigned int flags, unsigned int mask)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _set_abort_behavior(flags: u32, mask: u32) -> u32 {
    let mut previous = ABORT_BEHAVIOR.load(Ordering::SeqCst);
    loop {
        let next = (previous & !mask) | (flags & mask);
        match ABORT_BEHAVIOR.compare_exchange(previous, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return previous,
            Err(now) => previous = now,
        }
    }
}

static INVALID_PARAMETER_HANDLER: AtomicUsize = AtomicUsize::new(0);

/// `_invalid_parameter_handler _set_invalid_parameter_handler(handler)`.
///
/// # Safety
/// No pointers are dereferenced; always safe to call.
pub unsafe extern "win64" fn _set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_PARAMETER_HANDLER.swap(handler, Ordering::SeqCst)
}

/// `void _invalid_parameter_noinfo(void)`: the default handler, a no-op.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _invalid_parameter_noinfo() {}

/// `int _callnewh(size_t size)`: no new handler is installed.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _callnewh(_size: usize) -> c_int {
    0
}

/// `int _initialize_onexit_table(_onexit_table_t *table)`.
///
/// # Safety
/// `table` must be null or writable.
pub unsafe extern "win64" fn _initialize_onexit_table(table: *mut OnexitTable) -> c_int {
    if table.is_null() {
        return EINVAL;
    }
    unsafe {
        (*table)._first = core::ptr::null_mut();
        (*table)._last = core::ptr::null_mut();
        (*table)._end = core::ptr::null_mut();
    }
    0
}

/// `int _register_onexit_function(_onexit_table_t *table, _PVFV function)`.
///
/// The registrations live in one process-wide list; the table keeps its
/// null markers, which is all the emulator ever reads.
///
/// # Safety
/// `table` must be null or writable.
pub unsafe extern "win64" fn _register_onexit_function(
    _table: *mut OnexitTable,
    function: usize,
) -> c_int {
    if function == 0 {
        return EINVAL;
    }
    onexit_functions()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(function);
    0
}

/// `int _execute_onexit_table(_onexit_table_t *table)`.
///
/// # Safety
/// `table` must be null or writable; the registered functions run here.
pub unsafe extern "win64" fn _execute_onexit_table(_table: *mut OnexitTable) -> c_int {
    let functions: Vec<usize> = {
        let mut list = onexit_functions()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        core::mem::take(&mut *list)
    };
    for function in functions.into_iter().rev() {
        unsafe { call_void(function) };
    }
    0
}

/// `int _crt_atexit(_PVFV function)`.
///
/// # Safety
/// No pointers are dereferenced; the function runs at exit.
pub unsafe extern "win64" fn _crt_atexit(function: usize) -> c_int {
    if function == 0 {
        return EINVAL;
    }
    atexit_functions()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(function);
    0
}

static ARGC: AtomicI32 = AtomicI32::new(1);

/// The program name as a C string, leaked once.
fn program_name() -> *mut c_char {
    static NAME: OnceLock<usize> = OnceLock::new();
    *NAME.get_or_init(|| {
        CString::new("larp")
            .map(|name| name.into_raw() as usize)
            .unwrap_or(0)
    }) as *mut c_char
}

/// `char **argv`: `{"larp", null}`.
fn argv_array() -> *mut *mut c_char {
    static ARGV: OnceLock<usize> = OnceLock::new();
    *ARGV.get_or_init(|| {
        let array: Box<[*mut c_char; 2]> = Box::new([program_name(), core::ptr::null_mut()]);
        Box::into_raw(array) as usize
    }) as *mut *mut c_char
}

/// `char ***__p___argv(void)`.
///
/// # Safety
/// The return value points at process-wide storage.
pub unsafe extern "win64" fn __p___argv() -> *mut *mut *mut c_char {
    static SLOT: OnceLock<usize> = OnceLock::new();
    *SLOT.get_or_init(|| Box::into_raw(Box::new(argv_array())) as usize) as *mut *mut *mut c_char
}

/// `int *__p___argc(void)`.
///
/// # Safety
/// The return value points at process-wide storage.
pub unsafe extern "win64" fn __p___argc() -> *mut c_int {
    ARGC.as_ptr()
}

/// `char **_get_narrow_winmain_command_line(void)`.
///
/// # Safety
/// The return value points at process-wide storage.
pub unsafe extern "win64" fn _get_narrow_winmain_command_line() -> *mut *mut c_char {
    argv_array()
}

/// `char **_get_initial_narrow_environment(void)`: an empty environment.
///
/// # Safety
/// The return value points at process-wide storage.
pub unsafe extern "win64" fn _get_initial_narrow_environment() -> *mut *mut c_char {
    static ENVIRONMENT: OnceLock<usize> = OnceLock::new();
    *ENVIRONMENT.get_or_init(|| {
        let array: Box<[*mut c_char; 1]> = Box::new([core::ptr::null_mut()]);
        Box::into_raw(array) as usize
    }) as *mut *mut c_char
}

/// `int _initialize_narrow_environment(void)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _initialize_narrow_environment() -> c_int {
    0
}

/// `errno_t _configure_narrow_argv(_crt_argv_mode mode)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _configure_narrow_argv(_mode: c_int) -> c_int {
    0
}

/// `errno_t _configure_wide_argv(_crt_argv_mode mode)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _configure_wide_argv(_mode: c_int) -> c_int {
    0
}

/// `int _set_app_type(int type)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _set_app_type(_kind: c_int) -> c_int {
    0
}

/// `int _seh_filter_exe(unsigned int code, struct _EXCEPTION_POINTERS *info)`.
///
/// # Safety
/// `info` is not read; always safe to call.
pub unsafe extern "win64" fn _seh_filter_exe(_code: u32, _info: *mut c_void) -> c_int {
    // EXCEPTION_CONTINUE_SEARCH: no SEH tables are installed here.
    0
}

// =====================================================================
// Locale
// =====================================================================

thread_local! {
    /// The per-thread `_configthreadlocale` mode.
    static THREAD_LOCALE: Cell<c_int> = const { Cell::new(0) };
}

/// `int _configthreadlocale(int mode)`: returns the previous mode.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _configthreadlocale(mode: c_int) -> c_int {
    THREAD_LOCALE.with(|cell| {
        let previous = cell.get();
        if mode != 0 {
            cell.set(mode);
        }
        previous
    })
}

/// MSVC's `struct lconv` (the C locale: `.` decimal point, no grouping).
#[repr(C)]
struct Lconv {
    decimal_point: *mut c_char,
    thousands_sep: *mut c_char,
    grouping: *mut c_char,
    int_curr_symbol: *mut c_char,
    currency_symbol: *mut c_char,
    mon_decimal_point: *mut c_char,
    mon_thousands_sep: *mut c_char,
    mon_grouping: *mut c_char,
    positive_sign: *mut c_char,
    negative_sign: *mut c_char,
    int_frac_digits: c_char,
    frac_digits: c_char,
    p_cs_precedes: c_char,
    p_sep_by_space: c_char,
    n_cs_precedes: c_char,
    n_sep_by_space: c_char,
    p_sign_posn: c_char,
    n_sign_posn: c_char,
    w_decimal_point: *mut u16,
    w_thousands_sep: *mut u16,
    w_grouping: *mut u16,
    w_int_curr_symbol: *mut u16,
    w_currency_symbol: *mut u16,
    w_mon_decimal_point: *mut u16,
    w_mon_thousands_sep: *mut u16,
    w_mon_grouping: *mut u16,
    w_positive_sign: *mut u16,
    w_negative_sign: *mut u16,
}

static EMPTY: [u8; 1] = [0];
static EMPTY_WIDE: [u16; 1] = [0];
static DOT: [u8; 2] = [b'.', 0];
static DOT_WIDE: [u16; 2] = [0x2e, 0];

fn locale_storage() -> *mut Lconv {
    static STORAGE: OnceLock<usize> = OnceLock::new();
    let address = *STORAGE.get_or_init(|| {
        let value = Lconv {
            decimal_point: DOT.as_ptr() as *mut c_char,
            thousands_sep: EMPTY.as_ptr() as *mut c_char,
            grouping: EMPTY.as_ptr() as *mut c_char,
            int_curr_symbol: EMPTY.as_ptr() as *mut c_char,
            currency_symbol: EMPTY.as_ptr() as *mut c_char,
            mon_decimal_point: EMPTY.as_ptr() as *mut c_char,
            mon_thousands_sep: EMPTY.as_ptr() as *mut c_char,
            mon_grouping: EMPTY.as_ptr() as *mut c_char,
            positive_sign: EMPTY.as_ptr() as *mut c_char,
            negative_sign: EMPTY.as_ptr() as *mut c_char,
            int_frac_digits: 127,
            frac_digits: 127,
            p_cs_precedes: 127,
            p_sep_by_space: 127,
            n_cs_precedes: 127,
            n_sep_by_space: 127,
            p_sign_posn: 127,
            n_sign_posn: 127,
            w_decimal_point: DOT_WIDE.as_ptr() as *mut u16,
            w_thousands_sep: EMPTY_WIDE.as_ptr() as *mut u16,
            w_grouping: EMPTY_WIDE.as_ptr() as *mut u16,
            w_int_curr_symbol: EMPTY_WIDE.as_ptr() as *mut u16,
            w_currency_symbol: EMPTY_WIDE.as_ptr() as *mut u16,
            w_mon_decimal_point: EMPTY_WIDE.as_ptr() as *mut u16,
            w_mon_thousands_sep: EMPTY_WIDE.as_ptr() as *mut u16,
            w_mon_grouping: EMPTY_WIDE.as_ptr() as *mut u16,
            w_positive_sign: EMPTY_WIDE.as_ptr() as *mut u16,
            w_negative_sign: EMPTY_WIDE.as_ptr() as *mut u16,
        };
        Box::into_raw(Box::new(value)) as usize
    });
    address as *mut Lconv
}

/// `struct lconv *localeconv(void)`.
///
/// # Safety
/// The return value points at process-wide storage.
pub unsafe extern "win64" fn localeconv() -> *mut c_void {
    locale_storage() as *mut c_void
}

// =====================================================================
// qsort / bsearch / rand
// =====================================================================

type Compare = unsafe extern "win64" fn(*const c_void, *const c_void) -> c_int;

unsafe fn element(base: *mut u8, index: usize, width: usize) -> *mut u8 {
    unsafe { base.add(index * width) }
}

unsafe fn compare_at(
    compare: Compare,
    base: *mut u8,
    width: usize,
    left: usize,
    right: usize,
) -> c_int {
    unsafe {
        compare(
            element(base, left, width) as *const c_void,
            element(base, right, width) as *const c_void,
        )
    }
}

unsafe fn swap(base: *mut u8, width: usize, scratch: *mut u8, left: usize, right: usize) {
    unsafe {
        let a = element(base, left, width);
        let b = element(base, right, width);
        core::ptr::copy_nonoverlapping(a, scratch, width);
        core::ptr::copy_nonoverlapping(b, a, width);
        core::ptr::copy_nonoverlapping(scratch, b, width);
    }
}

/// `void qsort(void *base, size_t count, size_t width, int (*compare)(...))`.
///
/// Heapsort: O(n log n) worst case, no recursion and no allocation beyond
/// one element of scratch (so a comparator that sorts huge arrays cannot
/// overflow a stack).
///
/// # Safety
/// `base` must be writable for `count * width` bytes; `compare` must be a
/// Win64 function comparing two elements.
pub unsafe extern "win64" fn qsort(
    base: *mut c_void,
    count: usize,
    width: usize,
    compare: Option<Compare>,
) {
    let Some(compare) = compare else {
        return;
    };
    if base.is_null() || count < 2 || width == 0 {
        return;
    }
    let base = base as *mut u8;
    let mut scratch = vec![0u8; width];
    let scratch_pointer = scratch.as_mut_ptr();
    // Build a max-heap.
    let mut start = count / 2;
    while start > 0 {
        start -= 1;
        // Sift down from `start`.
        let mut root = start;
        loop {
            let mut child = 2 * root + 1;
            if child >= count {
                break;
            }
            if child + 1 < count
                && unsafe { compare_at(compare, base, width, child, child + 1) } < 0
            {
                child += 1;
            }
            if unsafe { compare_at(compare, base, width, root, child) } < 0 {
                unsafe { swap(base, width, scratch_pointer, root, child) };
                root = child;
            } else {
                break;
            }
        }
    }
    // Repeatedly move the maximum to the end.
    let mut end = count;
    while end > 1 {
        end -= 1;
        unsafe { swap(base, width, scratch_pointer, 0, end) };
        let mut root = 0usize;
        loop {
            let mut child = 2 * root + 1;
            if child >= end {
                break;
            }
            if child + 1 < end && unsafe { compare_at(compare, base, width, child, child + 1) } < 0
            {
                child += 1;
            }
            if unsafe { compare_at(compare, base, width, root, child) } < 0 {
                unsafe { swap(base, width, scratch_pointer, root, child) };
                root = child;
            } else {
                break;
            }
        }
    }
}

/// `void *bsearch(const void *key, const void *base, size_t count,
/// size_t width, int (*compare)(...))`.
///
/// # Safety
/// `key` must be readable as an element; `base` readable for
/// `count * width` bytes; `compare` as for [`qsort`].
pub unsafe extern "win64" fn bsearch(
    key: *const c_void,
    base: *const c_void,
    count: usize,
    width: usize,
    compare: Option<Compare>,
) -> *mut c_void {
    let Some(compare) = compare else {
        return core::ptr::null_mut();
    };
    if key.is_null() || base.is_null() || count == 0 || width == 0 {
        return core::ptr::null_mut();
    }
    let base = base as *const u8;
    let mut low = 0usize;
    let mut high = count;
    while low < high {
        let middle = low + (high - low) / 2;
        let element = unsafe { base.add(middle * width) };
        let ordering = unsafe { compare(key, element as *const c_void) };
        if ordering < 0 {
            high = middle;
        } else if ordering > 0 {
            low = middle + 1;
        } else {
            return element as *mut c_void;
        }
    }
    core::ptr::null_mut()
}

static RAND_STATE: AtomicU32 = AtomicU32::new(1);

/// `int rand(void)`: MSVC's sequence (`state = state * 214013 + 2531011`,
/// result `(state >> 16) & 0x7fff`).
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn rand() -> c_int {
    let mut state = RAND_STATE.load(Ordering::Relaxed);
    loop {
        let next = state.wrapping_mul(214_013).wrapping_add(2_531_011);
        match RAND_STATE.compare_exchange_weak(state, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return ((next >> 16) & 0x7fff) as c_int,
            Err(now) => state = now,
        }
    }
}

/// `void srand(unsigned int seed)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn srand(seed: u32) {
    RAND_STATE.store(seed, Ordering::Relaxed);
}

/// The digits of an unsigned magnitude, for `_itoa` and the number
/// formatter.
pub(crate) fn unsigned_digits(mut value: u64, radix: u32, upper: bool) -> String {
    const LOWER: &[u8; 16] = b"0123456789abcdef";
    const UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let table = if upper { UPPER } else { LOWER };
    if value == 0 {
        return "0".to_owned();
    }
    let mut digits = Vec::with_capacity(24);
    while value != 0 {
        digits.push(table[(value % u64::from(radix)) as usize]);
        value /= u64::from(radix);
    }
    digits.reverse();
    String::from_utf8(digits).unwrap_or_default()
}

// =====================================================================
// File locking
// =====================================================================

fn file_locks() -> &'static Mutex<HashMap<usize, u32>> {
    static LOCKS: OnceLock<Mutex<HashMap<usize, u32>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `void _lock_file(FILE *stream)`: streams already lock internally, so this
/// only records the nesting count for assertions and unlock symmetry.
///
/// # Safety
/// `stream` must be null or a stream pointer.
pub unsafe extern "win64" fn _lock_file(stream: *mut c_void) {
    if stream.is_null() {
        return;
    }
    let mut locks = file_locks()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *locks.entry(stream as usize).or_insert(0) += 1;
}

/// `void _unlock_file(FILE *stream)`.
///
/// # Safety
/// `stream` must be null or a stream pointer.
pub unsafe extern "win64" fn _unlock_file(stream: *mut c_void) {
    if stream.is_null() {
        return;
    }
    let mut locks = file_locks()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let remove = if let Some(count) = locks.get_mut(&(stream as usize)) {
        *count = count.saturating_sub(1);
        *count == 0
    } else {
        false
    };
    if remove {
        let _ = locks.remove(&(stream as usize));
    }
}

// =====================================================================
// Export table
// =====================================================================

/// The address of the export `name` in this table, if it is one of ours.
///
/// `GetProcAddress` (in [`crate::Win32::library`]) transmutes the result to
/// the caller's signature; names are exact and case-sensitive, as Windows
/// exports are.
pub fn export(name: &str) -> Option<usize> {
    macro_rules! exports {
        ($name:expr, { $($export:literal => $function:path),* $(,)? }) => {
            match $name {
                $($export => Some($function as *const () as usize),)*
                _ => None,
            }
        };
    }
    exports!(name, {
        // heap
        "malloc" => malloc_export,
        "calloc" => calloc,
        "realloc" => realloc_export,
        "free" => free_export,
        "_set_new_mode" => _set_new_mode,
        // string: narrow
        "strlen" => string::strlen,
        "strcpy" => string::strcpy,
        "strncpy" => string::strncpy,
        "strcat" => string::strcat,
        "strncat" => string::strncat,
        "strcmp" => string::strcmp,
        "strncmp" => string::strncmp,
        "strchr" => string::strchr,
        "strrchr" => string::strrchr,
        "strstr" => string::strstr,
        "strcspn" => string::strcspn,
        "strspn" => string::strspn,
        "strpbrk" => string::strpbrk,
        "strdup" => string::strdup,
        "stricmp" => string::stricmp,
        "_stricmp" => string::_stricmp,
        "_strnicmp" => string::_strnicmp,
        "strtok" => string::strtok,
        "strtok_s" => string::strtok_s,
        "strcpy_s" => string::strcpy_s,
        "strncpy_s" => string::strncpy_s,
        "strcat_s" => string::strcat_s,
        "strncat_s" => string::strncat_s,
        // string: wide
        "wcslen" => string::wcslen,
        "wcscpy" => string::wcscpy,
        "wcsncpy" => string::wcsncpy,
        "wcscat" => string::wcscat,
        "wcsncat" => string::wcsncat,
        "wcscmp" => string::wcscmp,
        "wcsncmp" => string::wcsncmp,
        "wcschr" => string::wcschr,
        "wcsrchr" => string::wcsrchr,
        "wcsstr" => string::wcsstr,
        "wcscoll" => string::wcscoll,
        "_wcsicmp" => string::_wcsicmp,
        "_wcsnicmp" => string::_wcsnicmp,
        "_wcsicoll" => string::_wcsicoll,
        "wcstok_s" => string::wcstok_s,
        "wcscat_s" => string::wcscat_s,
        "wcscpy_s" => string::wcscpy_s,
        "wcsncpy_s" => string::wcsncpy_s,
        // string: ctype and case
        "isalnum" => string::isalnum,
        "isalpha" => string::isalpha,
        "isdigit" => string::isdigit,
        "islower" => string::islower,
        "isspace" => string::isspace,
        "isupper" => string::isupper,
        "isxdigit" => string::isxdigit,
        "isprint" => string::isprint,
        "ispunct" => string::ispunct,
        "tolower" => string::tolower,
        "toupper" => string::toupper,
        // math
        "sin" => math::sin,
        "sinf" => math::sinf,
        "cos" => math::cos,
        "cosf" => math::cosf,
        "tan" => math::tan,
        "tanf" => math::tanf,
        "asin" => math::asin,
        "asinf" => math::asinf,
        "acos" => math::acos,
        "acosf" => math::acosf,
        "atan" => math::atan,
        "atanf" => math::atanf,
        "atan2" => math::atan2,
        "atan2f" => math::atan2f,
        "sinh" => math::sinh,
        "sinhf" => math::sinhf,
        "cosh" => math::cosh,
        "tanh" => math::tanh,
        "exp" => math::exp,
        "expf" => math::expf,
        "exp2" => math::exp2,
        "exp2f" => math::exp2f,
        "log" => math::log,
        "logf" => math::logf,
        "log10" => math::log10,
        "log10f" => math::log10f,
        "log2" => math::log2,
        "log2f" => math::log2f,
        "pow" => math::pow,
        "powf" => math::powf,
        "sqrt" => math::sqrt,
        "sqrtf" => math::sqrtf,
        "cbrt" => math::cbrt,
        "cbrtf" => math::cbrtf,
        "fabs" => math::fabs,
        "fabsf" => math::fabsf,
        "floor" => math::floor,
        "floorf" => math::floorf,
        "ceil" => math::ceil,
        "ceilf" => math::ceilf,
        "trunc" => math::trunc,
        "truncf" => math::truncf,
        "round" => math::round,
        "roundf" => math::roundf,
        "nearbyint" => math::nearbyint,
        "rint" => math::rint,
        "lround" => math::lround,
        "lroundf" => math::lroundf,
        "fmod" => math::fmod,
        "fmodf" => math::fmodf,
        "remainder" => math::remainder,
        "remainderf" => math::remainderf,
        "fmin" => math::fmin,
        "fmax" => math::fmax,
        "fdim" => math::fdim,
        "hypot" => math::hypot,
        "copysign" => math::copysign,
        "copysignf" => math::copysignf,
        "nextafter" => math::nextafter,
        "nextafterf" => math::nextafterf,
        "nexttowardf" => math::nexttowardf,
        "ldexp" => math::ldexp,
        "ldexpf" => math::ldexpf,
        "frexp" => math::frexp,
        "modf" => math::modf,
        "modff" => math::modff,
        "erff" => math::erff,
        "_isnan" => math::_isnan,
        "_dtest" => math::_dtest,
        "_fdtest" => math::_fdtest,
        "_fdsign" => math::_fdsign,
        "__setusermatherr" => math::__setusermatherr,
        // stdio: streams
        "ferror" => stdio::ferror,
        "fopen" => stdio::fopen,
        "fopen_s" => stdio::fopen_s,
        "_wfopen" => stdio::_wfopen,
        "_wfopen_s" => stdio::_wfopen_s,
        "_wfsopen" => stdio::_wfsopen,
        "fclose" => stdio::fclose,
        "fread" => stdio::fread,
        "fwrite" => stdio::fwrite,
        "fflush" => stdio::fflush,
        "fgetc" => stdio::fgetc,
        "fputc" => stdio::fputc,
        "fgets" => stdio::fgets,
        "fputs" => stdio::fputs,
        "puts" => stdio::puts,
        "ungetc" => stdio::ungetc,
        "fseek" => stdio::fseek,
        "_fseeki64" => stdio::_fseeki64,
        "ftell" => stdio::ftell,
        "_ftelli64" => stdio::_ftelli64,
        "fgetpos" => stdio::fgetpos,
        "fsetpos" => stdio::fsetpos,
        "rewind" => stdio::rewind,
        "setvbuf" => stdio::setvbuf,
        "_get_stream_buffer_pointers" => stdio::_get_stream_buffer_pointers,
        "__acrt_iob_func" => stdio::__acrt_iob_func,
        "__p__commode" => stdio::__p__commode,
        "_set_fmode" => stdio::_set_fmode,
        // stdio: the C++ filebuf opener (`_Fiopen`), sharing the stream world
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => stdio::fiopen_narrow,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z" => stdio::fiopen_wide,
        // stdio: formatted
        "__stdio_common_vfprintf" => stdio::__stdio_common_vfprintf,
        "__stdio_common_vsprintf" => stdio::__stdio_common_vsprintf,
        "__stdio_common_vsprintf_s" => stdio::__stdio_common_vsprintf_s,
        "__stdio_common_vsnprintf_s" => stdio::__stdio_common_vsnprintf_s,
        "__stdio_common_vfwprintf" => stdio::__stdio_common_vfwprintf,
        "__stdio_common_vswprintf" => stdio::__stdio_common_vswprintf,
        "__stdio_common_vswprintf_s" => stdio::__stdio_common_vswprintf_s,
        "__stdio_common_vsnwprintf_s" => stdio::__stdio_common_vsnwprintf_s,
        "__stdio_common_vsscanf" => stdio::__stdio_common_vsscanf,
        "__stdio_common_vswscanf" => stdio::__stdio_common_vswscanf,
        // conversion
        "atof" => convert::atof,
        "atoi" => convert::atoi,
        "atol" => convert::atol,
        "atoll" => convert::atoll,
        "strtod" => convert::strtod,
        "strtof" => convert::strtof,
        "strtol" => convert::strtol,
        "strtoul" => convert::strtoul,
        "strtoll" => convert::strtoll,
        "strtoull" => convert::strtoull,
        "_strtoi64" => convert::_strtoi64,
        "_strtoui64" => convert::_strtoui64,
        "_itoa" => convert::_itoa,
        "_wtoi" => convert::_wtoi,
        "wcstoull" => convert::wcstoull,
        "wcstombs" => convert::wcstombs,
        // time
        "_time64" => time::_time64,
        "_difftime64" => time::_difftime64,
        "_gmtime64" => time::_gmtime64,
        "_localtime64" => time::_localtime64,
        "_gmtime64_s" => time::_gmtime64_s,
        "_localtime64_s" => time::_localtime64_s,
        "_mktime64" => time::_mktime64,
        "_mkgmtime64" => time::_mkgmtime64,
        "_ftime64" => time::_ftime64,
        "strftime" => time::strftime,
        // runtime
        "_initterm" => _initterm,
        "_initterm_e" => _initterm_e,
        "__p___argc" => __p___argc,
        "__p___argv" => __p___argv,
        "_get_narrow_winmain_command_line" => _get_narrow_winmain_command_line,
        "_get_initial_narrow_environment" => _get_initial_narrow_environment,
        "_initialize_narrow_environment" => _initialize_narrow_environment,
        "_configure_narrow_argv" => _configure_narrow_argv,
        "_configure_wide_argv" => _configure_wide_argv,
        "_initialize_onexit_table" => _initialize_onexit_table,
        "_register_onexit_function" => _register_onexit_function,
        "_execute_onexit_table" => _execute_onexit_table,
        "_crt_atexit" => _crt_atexit,
        "exit" => exit,
        "_exit" => _exit,
        "_cexit" => _cexit,
        "_c_exit" => _c_exit,
        "abort" => abort,
        "strerror" => strerror,
        "_wassert" => _wassert,
        "_crt_at_quick_exit" => _crt_at_quick_exit,
        "_set_abort_behavior" => _set_abort_behavior,
        "_callnewh" => _callnewh,
        "_set_invalid_parameter_handler" => _set_invalid_parameter_handler,
        "_invalid_parameter_noinfo" => _invalid_parameter_noinfo,
        "_seh_filter_exe" => _seh_filter_exe,
        "_set_app_type" => _set_app_type,
        "_errno" => _errno,
        "_get_errno" => _get_errno,
        "_set_errno" => _set_errno,
        // locale
        "_configthreadlocale" => _configthreadlocale,
        "localeconv" => localeconv,
        // utility
        "qsort" => qsort,
        "bsearch" => bsearch,
        "rand" => rand,
        "srand" => srand,
        // filesystem locking
        "_lock_file" => _lock_file,
        "_unlock_file" => _unlock_file,
    })
}

#[cfg(test)]
mod coverage {
    /// Every import the title's census reported missing from the CRT
    /// families; all of them must resolve through the table.
    const MISSING_CRT: &[&str] = &[
        "atof",
        "atoi",
        "atoll",
        "_itoa",
        "strtod",
        "strtof",
        "_strtoi64",
        "strtol",
        "strtoll",
        "_strtoui64",
        "strtoul",
        "strtoull",
        "_lock_file",
        "_unlock_file",
        "calloc",
        "free",
        "malloc",
        "realloc",
        "_set_new_mode",
        "_configthreadlocale",
        "localeconv",
        "acos",
        "acosf",
        "asin",
        "asinf",
        "atan",
        "atan2",
        "atan2f",
        "atanf",
        "cbrtf",
        "ceilf",
        "cos",
        "cosf",
        "_dtest",
        "erff",
        "exp",
        "exp2",
        "exp2f",
        "expf",
        "_fdsign",
        "_fdtest",
        "fmod",
        "fmodf",
        "log",
        "log10f",
        "log2",
        "log2f",
        "logf",
        "lroundf",
        "modf",
        "modff",
        "nextafterf",
        "nexttowardf",
        "pow",
        "powf",
        "remainderf",
        "__setusermatherr",
        "sin",
        "sinf",
        "sinhf",
        "tan",
        "tanf",
        "_c_exit",
        "_cexit",
        "_configure_narrow_argv",
        "_crt_atexit",
        "_errno",
        "_exit",
        "_get_errno",
        "_get_narrow_winmain_command_line",
        "_initialize_narrow_environment",
        "_initialize_onexit_table",
        "_initterm",
        "_initterm_e",
        "_invalid_parameter_noinfo",
        "_register_onexit_function",
        "_seh_filter_exe",
        "_set_app_type",
        "_set_errno",
        "_set_invalid_parameter_handler",
        "__acrt_iob_func",
        "fflush",
        "fgetc",
        "fgetpos",
        "fputc",
        "fseek",
        "_fseeki64",
        "fsetpos",
        "ftell",
        "fwrite",
        "_get_stream_buffer_pointers",
        "__p__commode",
        "rewind",
        "_set_fmode",
        "setvbuf",
        "__stdio_common_vfprintf",
        "__stdio_common_vfwprintf",
        "__stdio_common_vsnwprintf_s",
        "__stdio_common_vsprintf",
        "__stdio_common_vsprintf_s",
        "__stdio_common_vsscanf",
        "__stdio_common_vswprintf",
        "__stdio_common_vswprintf_s",
        "__stdio_common_vswscanf",
        "ungetc",
        "isalnum",
        "isalpha",
        "isdigit",
        "islower",
        "isspace",
        "isxdigit",
        "strcat",
        "strcat_s",
        "strcmp",
        "strcpy",
        "strcpy_s",
        "strcspn",
        "_stricmp",
        "strlen",
        "strncat",
        "strncmp",
        "strncpy",
        "strncpy_s",
        "_strnicmp",
        "strpbrk",
        "strtok",
        "strtok_s",
        "tolower",
        "toupper",
        "wcscat_s",
        "wcscmp",
        "wcscoll",
        "_wcsicoll",
        "wcslen",
        "wcsncpy",
        "_wcsnicmp",
        "_difftime64",
        "_ftime64",
        "_gmtime64",
        "_gmtime64_s",
        "_localtime64_s",
        "_mkgmtime64",
        "_mktime64",
        "strftime",
        "_time64",
        "bsearch",
        "qsort",
        "rand",
        "srand",
    ];

    #[test]
    fn every_missing_crt_name_is_exported() {
        let mut absent = Vec::new();
        for name in MISSING_CRT {
            if super::export(name).is_none() {
                absent.push(*name);
            }
        }
        assert!(absent.is_empty(), "not exported: {absent:?}");
        assert_eq!(MISSING_CRT.len(), 149, "the census list has 149 names");
    }
}
