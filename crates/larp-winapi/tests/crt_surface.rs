//! The native CRT surface, reached the way larp-hle's host forwarding
//! reaches it: `LoadLibraryExA` + `GetProcAddress` of the built-in module,
//! then the export called with its Win64 ABI.
//!
//! `ucrtbase.dll` is the module the API-set CRTs forward to on Windows, so a
//! lookup there is the same table a title's `api-ms-win-crt-*` import lands
//! on. Every name the title's census listed (`target/missing-crt.txt`) must
//! be present, and the handful exercised below must also behave.

#![cfg(not(windows))]
#![allow(non_snake_case)]

use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;

use larp_winapi::Win32::Foundation::{FreeLibrary, HMODULE};
use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExA};

/// Every name in `target/missing-crt.txt` (149 entries, verified by the
/// module's own coverage test); the loader path must answer all of them.
const CRITICAL_NAMES: &[&str] = &[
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

/// The module the API-set CRT DLLs forward to on Windows; the facade answers
/// it from the native export table.
fn ucrt() -> HMODULE {
    let name = CString::new("ucrtbase.dll").unwrap();
    let module = unsafe { LoadLibraryExA(name.as_ptr().cast(), core::ptr::null_mut(), 0) };
    assert!(!module.is_null(), "ucrtbase.dll must be a built-in module");
    module
}

fn lookup(module: HMODULE, name: &str) -> Option<usize> {
    let symbol = CString::new(name).unwrap();
    unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }
        .map(|address| address as *const () as usize)
}

unsafe fn function<T: Copy>(module: HMODULE, name: &str) -> T {
    let address = lookup(module, name).unwrap_or_else(|| panic!("missing export {name}"));
    unsafe { core::mem::transmute_copy(&address) }
}

#[test]
fn every_census_name_resolves_through_get_proc_address() {
    let module = ucrt();
    let mut absent: Vec<&str> = Vec::new();
    for name in CRITICAL_NAMES {
        if lookup(module, name).is_none() {
            absent.push(name);
        }
    }
    assert!(absent.is_empty(), "not resolvable: {absent:?}");
    assert_eq!(CRITICAL_NAMES.len(), 149);
    let _ = FreeLibrary(module);
}

#[test]
fn unknown_name_is_null_not_a_crash() {
    let module = ucrt();
    assert!(lookup(module, "crt_function_that_does_not_exist").is_none());
    assert!(lookup(module, "").is_none());
    let _ = FreeLibrary(module);
}

#[test]
fn strings_copy_and_compare() {
    let module = ucrt();
    type Strlen = unsafe extern "win64" fn(*const c_char) -> usize;
    type Strcpy = unsafe extern "win64" fn(*mut c_char, *const c_char) -> *mut c_char;
    type Strcmp = unsafe extern "win64" fn(*const c_char, *const c_char) -> c_int;
    let strlen: Strlen = unsafe { function(module, "strlen") };
    let strcpy: Strcpy = unsafe { function(module, "strcpy") };
    let strcmp: Strcmp = unsafe { function(module, "strcmp") };
    let source = CString::new("hello").unwrap();
    let mut buffer = [0i8; 16];
    assert_eq!(unsafe { strlen(source.as_ptr()) }, 5);
    assert_eq!(
        unsafe { strcpy(buffer.as_mut_ptr(), source.as_ptr()) },
        buffer.as_mut_ptr()
    );
    assert_eq!(
        &buffer[..6],
        &[
            b'h' as i8, b'e' as i8, b'l' as i8, b'l' as i8, b'o' as i8, 0
        ]
    );
    let same = CString::new("hello").unwrap();
    let other = CString::new("hellp").unwrap();
    assert_eq!(unsafe { strcmp(source.as_ptr(), same.as_ptr()) }, 0);
    assert!(unsafe { strcmp(source.as_ptr(), other.as_ptr()) } < 0);
    let _ = FreeLibrary(module);
}

#[test]
fn malloc_and_free_round_trip() {
    let module = ucrt();
    type Malloc = unsafe extern "win64" fn(usize) -> *mut u8;
    type Calloc = unsafe extern "win64" fn(usize, usize) -> *mut u8;
    type Realloc = unsafe extern "win64" fn(*mut u8, usize) -> *mut u8;
    type Free = unsafe extern "win64" fn(*mut u8);
    let malloc: Malloc = unsafe { function(module, "malloc") };
    let calloc: Calloc = unsafe { function(module, "calloc") };
    let realloc: Realloc = unsafe { function(module, "realloc") };
    let free: Free = unsafe { function(module, "free") };
    let block = unsafe { malloc(64) };
    assert!(!block.is_null());
    unsafe { core::ptr::write_bytes(block, 0xab, 64) };
    let larger = unsafe { realloc(block, 4096) };
    assert!(!larger.is_null());
    let zeroed = unsafe { calloc(16, 4) };
    assert!(!zeroed.is_null());
    assert!(
        unsafe { core::slice::from_raw_parts(zeroed, 64) }
            .iter()
            .all(|&byte| byte == 0)
    );
    unsafe {
        free(larger);
        free(zeroed);
    }
    let _ = FreeLibrary(module);
}

#[test]
fn qsort_orders_ints_with_a_win64_comparator() {
    let module = ucrt();
    type Compare = unsafe extern "win64" fn(*const c_void, *const c_void) -> c_int;
    type Qsort = unsafe extern "win64" fn(*mut c_void, usize, usize, Option<Compare>);
    unsafe extern "win64" fn compare(left: *const c_void, right: *const c_void) -> c_int {
        let left = unsafe { *(left as *const i32) };
        let right = unsafe { *(right as *const i32) };
        left.cmp(&right) as c_int
    }
    let qsort: Qsort = unsafe { function(module, "qsort") };
    let mut values = [5, 1, 9, 3, 7, 2, 8, 6, 4, 0];
    unsafe {
        qsort(
            values.as_mut_ptr().cast(),
            values.len(),
            size_of::<i32>(),
            Some(compare),
        );
    }
    assert_eq!(values, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let _ = FreeLibrary(module);
}

/// Builds the Win64 `va_list` a caller would: a contiguous array of 8-byte
/// slots (floating-point varargs are duplicated into the integer slot).
fn vsprintf(module: HMODULE, format: &str, arguments: &[u64]) -> (String, c_int) {
    type Vsprintf = unsafe extern "win64" fn(
        u64,
        *mut c_char,
        usize,
        *const c_char,
        *mut c_void,
        *mut u8,
    ) -> c_int;
    let call: Vsprintf = unsafe { function(module, "__stdio_common_vsprintf") };
    let format = CString::new(format).unwrap();
    let mut output = vec![0i8; 256];
    let result = unsafe {
        call(
            0,
            output.as_mut_ptr(),
            output.len(),
            format.as_ptr(),
            core::ptr::null_mut(),
            arguments.as_ptr() as *mut u8,
        )
    };
    let text = unsafe { std::ffi::CStr::from_ptr(output.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    (text, result)
}

#[test]
fn printf_formats_numbers_strings_and_floats() {
    let module = ucrt();
    let word = CString::new("hi").unwrap();
    let arguments = [42u64, word.as_ptr() as u64, 3.25f64.to_bits()];
    let (text, count) = vsprintf(module, "%d %s %.2f", &arguments);
    assert_eq!(text, "42 hi 3.25");
    assert_eq!(count, text.len() as c_int);

    let (hex, _) = vsprintf(module, "%x|%#x|%05d|%-4d|", &[255, 255, 7, 7]);
    assert_eq!(hex, "ff|0xff|00007|7   |");
    let (point, _) = vsprintf(module, "%p", &[0x1234]);
    assert_eq!(point, "0000000000001234");
    let _ = FreeLibrary(module);
}

#[test]
fn strtod_parses_decimal_hex_and_infinity() {
    let module = ucrt();
    type Strtod = unsafe extern "win64" fn(*const c_char, *mut *mut c_char) -> f64;
    let strtod: Strtod = unsafe { function(module, "strtod") };
    let cases = [
        ("3.5", 3.5),
        ("-1e3", -1000.0),
        (" 2.5", 2.5),
        ("0x1.8p1", 3.0),
        ("0x10", 16.0),
        ("inf", f64::INFINITY),
    ];
    for (text, expected) in cases {
        let text = CString::new(text).unwrap();
        let mut end: *mut c_char = core::ptr::null_mut();
        let value = unsafe { strtod(text.as_ptr(), &mut end) };
        assert_eq!(value, expected, "strtod({:?})", text);
        assert!(!end.is_null());
    }
    let _ = FreeLibrary(module);
}

#[test]
fn sin_and_cos_match_the_host() {
    let module = ucrt();
    type DoubleFn = unsafe extern "win64" fn(f64) -> f64;
    let sin: DoubleFn = unsafe { function(module, "sin") };
    let cos: DoubleFn = unsafe { function(module, "cos") };
    let value = 0.75f64;
    assert_eq!(unsafe { sin(value) }, value.sin());
    assert_eq!(unsafe { cos(value) }, value.cos());
    assert!(unsafe { sin(f64::NAN) }.is_nan());
    let _ = FreeLibrary(module);
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Tm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
}

#[test]
fn localtime_and_strftime_on_a_fixed_time() {
    let module = ucrt();
    type LocaltimeS = unsafe extern "win64" fn(*mut Tm, *const i64) -> c_int;
    type GmtimeS = unsafe extern "win64" fn(*mut Tm, *const i64) -> c_int;
    type Mktime = unsafe extern "win64" fn(*mut Tm) -> i64;
    type Strftime = unsafe extern "win64" fn(*mut c_char, usize, *const c_char, *const Tm) -> usize;
    let localtime_s: LocaltimeS = unsafe { function(module, "_localtime64_s") };
    let gmtime_s: GmtimeS = unsafe { function(module, "_gmtime64_s") };
    let mktime: Mktime = unsafe { function(module, "_mktime64") };
    let strftime: Strftime = unsafe { function(module, "strftime") };
    let seconds: i64 = 1_577_934_245; // 2020-01-02T03:04:05Z
    let mut tm = Tm::default();
    // Local time is UTC in this port, so both accessors agree.
    assert_eq!(unsafe { localtime_s(&mut tm, &seconds) }, 0);
    assert_eq!(unsafe { gmtime_s(&mut tm, &seconds) }, 0);
    assert_eq!((tm.tm_year, tm.tm_mon, tm.tm_mday), (120, 0, 2));
    assert_eq!((tm.tm_hour, tm.tm_min, tm.tm_sec), (3, 4, 5));
    assert_eq!(tm.tm_wday, 4);
    let format = CString::new("%Y-%m-%d %H:%M:%S").unwrap();
    let mut output = [0i8; 64];
    let written = unsafe { strftime(output.as_mut_ptr(), output.len(), format.as_ptr(), &tm) };
    let rendered = unsafe { std::ffi::CStr::from_ptr(output.as_ptr()) }
        .to_str()
        .unwrap();
    assert_eq!(rendered, "2020-01-02 03:04:05");
    assert_eq!(written, rendered.len());
    assert_eq!(unsafe { mktime(&mut tm) }, seconds);
    let _ = FreeLibrary(module);
}

// ---------------------------------------------------------------------
// The second CRT batch (convert/string/stdio/runtime/math), reached the
// same way.
// ---------------------------------------------------------------------

/// The names added for the title's second census. `_wassert` aborts when
/// it is called, so only its binding is asserted.
const SECOND_BATCH: &[&str] = &[
    "ferror",
    "wcstok_s",
    "_wtoi",
    "wcstoull",
    "wcstombs",
    "strerror",
    "_crt_at_quick_exit",
    "_wassert",
    "_isnan",
];

#[test]
fn the_second_crt_batch_resolves() {
    let module = ucrt();
    let mut absent: Vec<&str> = Vec::new();
    for name in SECOND_BATCH {
        if lookup(module, name).is_none() {
            absent.push(name);
        }
    }
    assert!(absent.is_empty(), "not resolvable: {absent:?}");
    let _ = FreeLibrary(module);
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn read_wide(pointer: *const u16) -> String {
    let mut units = Vec::new();
    for index in 0..4096 {
        let unit = unsafe { *pointer.add(index) };
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    String::from_utf16(&units).expect("the result is UTF-16")
}

type WcstokS = unsafe extern "win64" fn(*mut u16, *const u16, *mut *mut u16) -> *mut u16;
type Wtoi = unsafe extern "win64" fn(*const u16) -> c_int;
type Wcstoull = unsafe extern "win64" fn(*const u16, *mut *mut u16, c_int) -> u64;
type Wcstombs = unsafe extern "win64" fn(*mut c_char, *const u16, usize) -> usize;
type Strerror = unsafe extern "win64" fn(c_int) -> *mut c_char;
type Isnan = unsafe extern "win64" fn(f64) -> c_int;
type AtQuickExit = unsafe extern "win64" fn(usize) -> c_int;
type Fopen = unsafe extern "win64" fn(*const c_char, *const c_char) -> *mut c_void;
type Fread = unsafe extern "win64" fn(*mut c_void, usize, usize, *mut c_void) -> usize;
type Fseek = unsafe extern "win64" fn(*mut c_void, i32, c_int) -> c_int;
type Ferror = unsafe extern "win64" fn(*mut c_void) -> c_int;
type Fclose = unsafe extern "win64" fn(*mut c_void) -> c_int;

#[test]
fn wcstok_s_splits_and_skips_empty_tokens() {
    let module = ucrt();
    let tokenize: WcstokS = unsafe { function(module, "wcstok_s") };
    let delimiters = wide(",");
    let mut text = wide("a,b,,c");
    let mut context: *mut u16 = core::ptr::null_mut();
    // The first call names the string; the rest continue from `context`
    // by passing NULL, as `wcstok_s` documents.
    let mut string = text.as_mut_ptr();
    let mut tokens = Vec::new();
    loop {
        let token = unsafe { tokenize(string, delimiters.as_ptr(), &mut context) };
        string = core::ptr::null_mut();
        if token.is_null() {
            break;
        }
        tokens.push(read_wide(token));
    }
    assert_eq!(tokens, ["a", "b", "c"]);
    let _ = FreeLibrary(module);
}

#[test]
fn the_wide_conversions_parse_and_clamp() {
    let module = ucrt();
    let to_int: Wtoi = unsafe { function(module, "_wtoi") };
    let to_ull: Wcstoull = unsafe { function(module, "wcstoull") };
    let to_narrow: Wcstombs = unsafe { function(module, "wcstombs") };

    let spaced = wide("  -42xyz");
    assert_eq!(unsafe { to_int(spaced.as_ptr()) }, -42);
    let overflow = wide("99999999999999999999999");
    assert_eq!(unsafe { to_int(overflow.as_ptr()) }, c_int::MAX, "clamped");

    let max = wide("18446744073709551615");
    let mut end: *mut u16 = core::ptr::null_mut();
    assert_eq!(unsafe { to_ull(max.as_ptr(), &mut end, 10) }, u64::MAX);
    assert_eq!(unsafe { *end }, 0, "the whole string was consumed");
    let hex = wide("0x1f");
    assert_eq!(unsafe { to_ull(hex.as_ptr(), core::ptr::null_mut(), 0) }, 31);
    let negative = wide("-1");
    assert_eq!(unsafe { to_ull(negative.as_ptr(), core::ptr::null_mut(), 10) }, u64::MAX);

    let text = wide("héllo");
    let needed = unsafe { to_narrow(core::ptr::null_mut(), text.as_ptr(), 0) };
    assert_eq!(needed, 6, "h + two bytes for é + l + l + o");
    let mut buffer = [0u8; 16];
    let written = unsafe { to_narrow(buffer.as_mut_ptr().cast(), text.as_ptr(), buffer.len()) };
    assert_eq!(written, 6);
    assert_eq!(&buffer[..6], b"h\xc3\xa9llo");
    assert_eq!(buffer[6], 0);
    let _ = FreeLibrary(module);
}

#[test]
fn strerror_names_the_error_and_isnan_sees_nan() {
    let module = ucrt();
    let describe: Strerror = unsafe { function(module, "strerror") };
    let message = unsafe { describe(22) };
    assert!(!message.is_null());
    let mut bytes = Vec::new();
    for index in 0..128 {
        let byte = unsafe { *message.add(index) };
        if byte == 0 {
            break;
        }
        bytes.push(byte as u8);
    }
    assert_eq!(String::from_utf8(bytes).unwrap(), "Invalid argument");

    let isnan: Isnan = unsafe { function(module, "_isnan") };
    assert_ne!(unsafe { isnan(f64::NAN) }, 0);
    // `_isnan` is the NaN predicate alone: an infinity is not a NaN.
    assert_eq!(unsafe { isnan(f64::INFINITY) }, 0);
    assert_eq!(unsafe { isnan(1.0) }, 0);
    let _ = FreeLibrary(module);
}

unsafe extern "win64" fn quick_exit_stub() {}

#[test]
fn a_quick_exit_registration_is_accepted_and_a_null_one_refused() {
    let module = ucrt();
    let register: AtQuickExit = unsafe { function(module, "_crt_at_quick_exit") };
    assert_eq!(unsafe { register(0) }, 22, "EINVAL");
    assert_eq!(
        unsafe { register(quick_exit_stub as *const () as usize) },
        0
    );
    let _ = FreeLibrary(module);
}

#[test]
fn ferror_reports_the_error_flag_and_seek_clears_it() {
    let module = ucrt();
    let open: Fopen = unsafe { function(module, "fopen") };
    let read: Fread = unsafe { function(module, "fread") };
    let seek: Fseek = unsafe { function(module, "fseek") };
    let error: Ferror = unsafe { function(module, "ferror") };
    let close: Fclose = unsafe { function(module, "fclose") };

    let directory = std::env::temp_dir();
    let name = format!(
        "larp-ferror-{}-{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let path = directory.join(name);
    let path_text = CString::new(path.to_str().unwrap()).unwrap();
    let mode = CString::new("w").unwrap();
    let stream = unsafe { open(path_text.as_ptr(), mode.as_ptr()) };
    assert!(!stream.is_null(), "the temporary file opens for writing");
    assert_eq!(unsafe { error(stream) }, 0, "a fresh stream has no error");

    let mut buffer = [0u8; 8];
    assert_eq!(
        unsafe { read(buffer.as_mut_ptr().cast(), 1, buffer.len(), stream) },
        0,
        "reading a write-only stream returns nothing"
    );
    assert_ne!(unsafe { error(stream) }, 0, "and sets the error flag");

    assert_eq!(unsafe { seek(stream, 0, 0) }, 0);
    assert_eq!(unsafe { error(stream) }, 0, "a successful seek clears it");

    assert_eq!(unsafe { close(stream) }, 0);
    let _ = std::fs::remove_file(&path);
    let _ = FreeLibrary(module);
}
