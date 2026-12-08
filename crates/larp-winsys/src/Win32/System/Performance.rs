//! `Win32::System::Performance`: high-resolution timing.
//!
//! Real on Linux over [`std::time::Instant`]: a monotonic nanosecond
//! counter, with a frequency of one tick per nanosecond.

use crate::Win32::Foundation::{BOOL, FALSE, TRUE};

/// Reads the performance counter (nanoseconds since the first call).
///
/// # Safety
/// As Win32: `lpperformancecount` must be writable.
pub unsafe fn QueryPerformanceCounter(lpperformancecount: *mut i64) -> BOOL {
    if lpperformancecount.is_null() {
        return FALSE;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    let count = start.elapsed().as_nanos().min(i64::MAX as u128) as i64;
    unsafe { lpperformancecount.write(count) };
    TRUE
}

/// The counter's frequency: 1 GHz (one tick per nanosecond).
///
/// # Safety
/// As Win32: `lpfrequency` must be writable.
pub unsafe fn QueryPerformanceFrequency(lpfrequency: *mut i64) -> BOOL {
    if lpfrequency.is_null() {
        return FALSE;
    }
    unsafe { lpfrequency.write(1_000_000_000) };
    TRUE
}
