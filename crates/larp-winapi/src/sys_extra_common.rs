//! Small helpers shared by the native `kernel32` extras in
//! [`crate::sys_kernel32_extra`]: string marshalling, the Win32 error code
//! set, and the live-thread token used for mutex abandonment.

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::Win32::Foundation::SetLastError;

/// `TRUE`, as the raw `BOOL` the Win64 entry points return.
pub const TRUE: i32 = 1;
/// `FALSE`.
pub const FALSE: i32 = 0;

/// `S_OK`.
pub const S_OK: i32 = 0;

/// `ERROR_SUCCESS`.
pub const ERROR_SUCCESS: u32 = 0;
/// `ERROR_FILE_NOT_FOUND`.
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
/// `ERROR_ACCESS_DENIED`.
pub const ERROR_ACCESS_DENIED: u32 = 5;
/// `ERROR_INVALID_HANDLE`.
pub const ERROR_INVALID_HANDLE: u32 = 6;
/// `ERROR_NOT_ENOUGH_MEMORY`.
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// `ERROR_INVALID_PARAMETER`.
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// `ERROR_INSUFFICIENT_BUFFER`.
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
/// `ERROR_NOT_OWNER`.
pub const ERROR_NOT_OWNER: u32 = 288;
/// `ERROR_TOO_MANY_POSTS`.
pub const ERROR_TOO_MANY_POSTS: u32 = 298;
/// `ERROR_NO_UNICODE_TRANSLATION`.
pub const ERROR_NO_UNICODE_TRANSLATION: u32 = 1113;
/// `ERROR_TIMEOUT`.
pub const ERROR_TIMEOUT: u32 = 1460;
/// `ERROR_NOT_SUPPORTED`.
pub const ERROR_NOT_SUPPORTED: u32 = 50;

/// Reads the NUL-terminated UTF-16 string at `text` (bounded, so a missing
/// terminator cannot run away).
///
/// # Safety
/// `text` must be null or point to a NUL-terminated wide string.
pub unsafe fn wide_string(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 65_536 {
        // SAFETY: as above.
        if unsafe { *text.add(len) } == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: `len` units were read above.
    let units = unsafe { std::slice::from_raw_parts(text, len) };
    Some(String::from_utf16_lossy(units))
}

/// Reads the NUL-terminated byte string at `text` as UTF-8 (lossy).
///
/// # Safety
/// `text` must be null or point to a NUL-terminated string.
pub unsafe fn narrow_string(text: *const u8) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: the caller passed a NUL-terminated string.
    Some(
        unsafe { std::ffi::CStr::from_ptr(text.cast()) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Copies `text` (and a NUL) into `buffer`, which has room for `capacity`
/// wide units. Returns the length written including the NUL, or `None` when
/// it does not fit.
///
/// # Safety
/// `buffer` must be writable for `capacity` units when not null.
pub unsafe fn write_wide(text: &str, buffer: *mut u16, capacity: i32) -> Option<u32> {
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = units.len() + 1;
    if capacity < 0 || needed > capacity as usize {
        return None;
    }
    if buffer.is_null() {
        return None;
    }
    // SAFETY: the caller promised room for `capacity` units (checked above).
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        buffer.add(units.len()).write(0);
    }
    Some(needed as u32)
}

/// Copies `text` (and a NUL) into `buffer`, which has room for `capacity`
/// bytes. Returns the length written including the NUL, or `None`.
///
/// # Safety
/// `buffer` must be writable for `capacity` bytes when not null.
pub unsafe fn write_narrow(text: &str, buffer: *mut u8, capacity: i32) -> Option<u32> {
    let bytes = text.as_bytes();
    let needed = bytes.len() + 1;
    if capacity < 0 || needed > capacity as usize {
        return None;
    }
    if buffer.is_null() {
        return None;
    }
    // SAFETY: the caller promised room for `capacity` bytes (checked above).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        buffer.add(bytes.len()).write(0);
    }
    Some(needed as u32)
}

/// This thread's Win32 id: the TEB's client id on the title runtime, a stable
/// hash of the std thread otherwise.
pub fn current_thread_id() -> u32 {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        crate::threading::thread_table::current_thread_id()
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut hasher);
        hasher.finish() as u32
    }
}

/// A token that lives exactly as long as the thread that made it: the mutex
/// implementation uses it to tell a live owner from one that exited while
/// still owning the mutex (`WAIT_ABANDONED`).
pub struct Liveness(());

impl Liveness {
    /// A token that belongs to no live thread (a stand-in for one that has
    /// exited).
    pub fn dead() -> &'static Liveness {
        static DEAD: Liveness = Liveness(());
        &DEAD
    }
}

thread_local! {
    /// Keeps this thread's token alive until the thread exits.
    static MY_LIVENESS: RefCell<Option<Arc<Liveness>>> = const { RefCell::new(None) };
}

/// Live tokens by thread id (weak: the thread's own TLS owns the strong
/// reference).
fn liveness_registry() -> &'static Mutex<HashMap<u32, Weak<Liveness>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u32, Weak<Liveness>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// This thread's liveness token, made on first use.
pub fn liveness() -> Arc<Liveness> {
    MY_LIVENESS.with(|slot| {
        if let Some(token) = slot.borrow().as_ref() {
            return Arc::clone(token);
        }
        let token = Arc::new(Liveness(()));
        liveness_registry()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(current_thread_id(), Arc::downgrade(&token));
        *slot.borrow_mut() = Some(Arc::clone(&token));
        token
    })
}

/// Whether the token is still held by a live thread.
pub fn alive(token: &Weak<Liveness>) -> bool {
    token.upgrade().is_some()
}

/// Reports a Win32 failure.
pub fn fail(code: u32) -> i32 {
    SetLastError(code);
    FALSE
}

/// A Win32 `FILETIME` (100 ns ticks since 1601).
#[allow(clippy::upper_case_acronyms)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FILETIME {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

impl FILETIME {
    /// From 100 ns ticks since 1601.
    pub fn from_ticks(ticks: u64) -> Self {
        Self {
            dwLowDateTime: ticks as u32,
            dwHighDateTime: (ticks >> 32) as u32,
        }
    }

    /// The ticks since 1601.
    pub fn ticks(&self) -> u64 {
        (u64::from(self.dwHighDateTime) << 32) | u64::from(self.dwLowDateTime)
    }
}

/// Seconds between 1601-01-01 and 1970-01-01.
pub const WINDOWS_EPOCH_OFFSET: u64 = 11_644_473_600;

/// The current time as a `FILETIME`.
pub fn now_filetime() -> FILETIME {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    FILETIME::from_ticks(
        (now.as_secs() + WINDOWS_EPOCH_OFFSET)
            .saturating_mul(10_000_000)
            .saturating_add(u64::from(now.subsec_nanos() / 100)),
    )
}

/// A Win32 `SYSTEMTIME`.
#[allow(clippy::upper_case_acronyms)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SYSTEMTIME {
    pub wYear: u16,
    pub wMonth: u16,
    pub wDayOfWeek: u16,
    pub wDay: u16,
    pub wHour: u16,
    pub wMinute: u16,
    pub wSecond: u16,
    pub wMilliseconds: u16,
}

/// The `SYSTEMTIME` for Unix seconds in UTC (`local` names the local zone).
#[cfg(target_os = "linux")]
pub fn system_time_from_unix(seconds: i64, milliseconds: u16, local: bool) -> SYSTEMTIME {
    let time = seconds as libc::time_t;
    // SAFETY: a plain C time value and a zeroed `tm` for the library to fill.
    let tm = unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if local {
            libc::localtime_r(&time, &mut tm);
        } else {
            libc::gmtime_r(&time, &mut tm);
        }
        tm
    };
    SYSTEMTIME {
        wYear: (tm.tm_year + 1900).clamp(0, u16::MAX as i32) as u16,
        wMonth: (tm.tm_mon + 1).clamp(0, 12) as u16,
        wDayOfWeek: tm.tm_wday.clamp(0, 6) as u16,
        wDay: tm.tm_mday.clamp(0, 31) as u16,
        wHour: tm.tm_hour.clamp(0, 23) as u16,
        wMinute: tm.tm_min.clamp(0, 59) as u16,
        wSecond: tm.tm_sec.clamp(0, 60) as u16,
        wMilliseconds: milliseconds,
    }
}

/// Unix seconds for a `SYSTEMTIME` (days-from-civil arithmetic, proleptic
/// Gregorian, no timezone applied).
pub fn unix_from_system_time(time: &SYSTEMTIME) -> Option<i64> {
    let year = i64::from(time.wYear);
    let month = i64::from(time.wMonth);
    let day = i64::from(time.wDay);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || year < 1601 {
        return None;
    }
    // Howard Hinnant's days_from_civil.
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(
        days * 86_400
            + i64::from(time.wHour) * 3600
            + i64::from(time.wMinute) * 60
            + i64::from(time.wSecond),
    )
}

/// The UTC offset (seconds, east positive) in effect at `seconds`.
#[cfg(target_os = "linux")]
pub fn local_offset_seconds(seconds: i64) -> i64 {
    let time = seconds as libc::time_t;
    // SAFETY: a plain C time value and a zeroed `tm` for the library to fill.
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&time, &mut tm).is_null() {
            0
        } else {
            tm.tm_gmtoff
        }
    }
}
