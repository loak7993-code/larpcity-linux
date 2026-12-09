//! The C runtime's time functions.
//!
//! `time_t` is 64-bit (`__time64_t`), `struct tm` is MSVC's nine `int`
//! fields, and the civil-date arithmetic is Howard Hinnant's
//! `days_from_civil`/`civil_from_days`: exact for every value a 64-bit
//! second count can name. Local time is UTC here (the port has no tz
//! database wired into the title's views yet); `_mktime64` interprets its
//! `struct tm` as UTC to match, so round trips are stable.
//!
//! `strftime` supports the C89 specifiers plus the common POSIX ones; `%Z`
//! is `UTC` and `%z` `+0000`.

#![allow(non_camel_case_types)]

use core::ffi::c_int;

/// MSVC's `struct tm` on x64: nine `int` fields, in this order.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Tm {
    pub tm_sec: c_int,
    pub tm_min: c_int,
    pub tm_hour: c_int,
    pub tm_mday: c_int,
    pub tm_mon: c_int,
    pub tm_year: c_int,
    pub tm_wday: c_int,
    pub tm_yday: c_int,
    pub tm_isdst: c_int,
}

/// `struct __timeb64`: the 64-bit `_ftime` result.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Timeb64 {
    pub time: i64,
    pub millitm: u16,
    pub timezone: u16,
    pub dstflag: u16,
}

const SECONDS_PER_DAY: i64 = 86_400;

/// `floor(a / b)` for a positive `b`.
fn floor_div(a: i64, b: i64) -> i64 {
    let quotient = a / b;
    if a % b != 0 && (a < 0) != (b < 0) {
        quotient - 1
    } else {
        quotient
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian date (`month` 1..=12).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let shifted_month = (month + 9) % 12;
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The proleptic Gregorian date for a count of days since 1970-01-01.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// Fills `tm` for a UTC second count.
fn fill_tm(seconds: i64, tm: &mut Tm) {
    let days = floor_div(seconds, SECONDS_PER_DAY);
    let within_day = seconds - days * SECONDS_PER_DAY;
    let (year, month, day) = civil_from_days(days);
    tm.tm_hour = (within_day / 3600) as c_int;
    tm.tm_min = ((within_day % 3600) / 60) as c_int;
    tm.tm_sec = (within_day % 60) as c_int;
    tm.tm_mday = day as c_int;
    tm.tm_mon = (month - 1) as c_int;
    tm.tm_year = (year - 1900) as c_int;
    // 1970-01-01 was a Thursday, and C numbers Sunday as 0.
    tm.tm_wday = ((days + 4).rem_euclid(7)) as c_int;
    tm.tm_yday = (days - days_from_civil(year, 1, 1)) as c_int;
    tm.tm_isdst = 0;
}

/// The second count a (possibly out-of-range) `tm` denotes, as UTC.
fn seconds_from_tm(tm: &Tm) -> i64 {
    let year = i64::from(tm.tm_year) + 1900;
    let month = i64::from(tm.tm_mon);
    let extra_years = floor_div(month, 12);
    let normalized_month = month - extra_years * 12;
    let days = days_from_civil(
        year + extra_years,
        normalized_month + 1,
        i64::from(tm.tm_mday),
    );
    days * SECONDS_PER_DAY
        + i64::from(tm.tm_hour) * 3600
        + i64::from(tm.tm_min) * 60
        + i64::from(tm.tm_sec)
}

thread_local! {
    /// The buffer `_gmtime64`/`_localtime64` hand back, per thread as in C.
    static BROKEN_DOWN: core::cell::UnsafeCell<Tm> =
        const { core::cell::UnsafeCell::new(Tm {
            tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 0, tm_mon: 0,
            tm_year: 0, tm_wday: 0, tm_yday: 0, tm_isdst: 0,
        }) };
}

/// `__time64_t _time64(__time64_t *result)`.
///
/// # Safety
/// `result` may be null or writable for a 64-bit second count.
pub unsafe extern "win64" fn _time64(result: *mut i64) -> i64 {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    if !result.is_null() {
        unsafe { *result = seconds };
    }
    seconds
}

/// `double _difftime64(__time64_t later, __time64_t earlier)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _difftime64(later: i64, earlier: i64) -> f64 {
    (later - earlier) as f64
}

/// `struct tm *_gmtime64(const __time64_t *seconds)`.
///
/// # Safety
/// `seconds` must be null or readable for a 64-bit second count.
pub unsafe extern "win64" fn _gmtime64(seconds: *const i64) -> *mut Tm {
    if seconds.is_null() {
        return core::ptr::null_mut();
    }
    let value = unsafe { *seconds };
    BROKEN_DOWN.with(|cell| {
        let tm = unsafe { &mut *cell.get() };
        fill_tm(value, tm);
        tm as *mut Tm
    })
}

/// `struct tm *_localtime64(const __time64_t *seconds)` (UTC here).
///
/// # Safety
/// `seconds` must be null or readable for a 64-bit second count.
pub unsafe extern "win64" fn _localtime64(seconds: *const i64) -> *mut Tm {
    unsafe { _gmtime64(seconds) }
}

/// `errno_t _gmtime64_s(struct tm *tm, const __time64_t *seconds)`.
///
/// # Safety
/// `tm` must be writable; `seconds` must be readable for a 64-bit count.
pub unsafe extern "win64" fn _gmtime64_s(tm: *mut Tm, seconds: *const i64) -> c_int {
    if tm.is_null() || seconds.is_null() {
        return 22; // EINVAL
    }
    let value = unsafe { *seconds };
    fill_tm(value, unsafe { &mut *tm });
    0
}

/// `errno_t _localtime64_s(struct tm *tm, const __time64_t *seconds)`.
///
/// # Safety
/// `tm` must be writable; `seconds` must be readable for a 64-bit count.
pub unsafe extern "win64" fn _localtime64_s(tm: *mut Tm, seconds: *const i64) -> c_int {
    unsafe { _gmtime64_s(tm, seconds) }
}

/// `__time64_t _mktime64(struct tm *tm)`.
///
/// # Safety
/// `tm` must be readable and writable (C normalizes the fields in place).
pub unsafe extern "win64" fn _mktime64(tm: *mut Tm) -> i64 {
    if tm.is_null() {
        return -1;
    }
    let seconds = seconds_from_tm(unsafe { &*tm });
    fill_tm(seconds, unsafe { &mut *tm });
    seconds
}

/// `__time64_t _mkgmtime64(struct tm *tm)`.
///
/// # Safety
/// `tm` must be readable and writable.
pub unsafe extern "win64" fn _mkgmtime64(tm: *mut Tm) -> i64 {
    unsafe { _mktime64(tm) }
}

/// `void _ftime64(struct __timeb64 *result)`.
///
/// # Safety
/// `result` must be null or writable for a `struct __timeb64`.
pub unsafe extern "win64" fn _ftime64(result: *mut Timeb64) {
    if result.is_null() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    unsafe {
        *result = Timeb64 {
            time: now.as_secs() as i64,
            millitm: (now.subsec_millis() % 1000) as u16,
            timezone: 0,
            dstflag: 0,
        };
    }
}

const DAY_NAMES_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const DAY_NAMES: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTH_NAMES_SHORT: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// `size_t strftime(char *buffer, size_t size, const char *format,
/// const struct tm *time)`.
///
/// # Safety
/// `buffer` must be writable for `size` bytes; `format` NUL-terminated;
/// `time` readable.
pub unsafe extern "win64" fn strftime(
    buffer: *mut core::ffi::c_char,
    size: usize,
    format: *const core::ffi::c_char,
    time: *const Tm,
) -> usize {
    if buffer.is_null() || format.is_null() || time.is_null() || size == 0 {
        return 0;
    }
    let format_len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(format) };
    let format_bytes = unsafe { core::slice::from_raw_parts(format as *const u8, format_len) };
    let tm = unsafe { &*time };
    let mut out = String::new();
    let mut index = 0usize;
    while index < format_bytes.len() {
        let byte = format_bytes[index];
        index += 1;
        if byte != b'%' {
            out.push(byte as char);
            continue;
        }
        if index >= format_bytes.len() {
            break;
        }
        let specifier = format_bytes[index];
        index += 1;
        // POSIX extensions with an `E` or `O` modifier behave as the base.
        let specifier = if (specifier == b'E' || specifier == b'O') && index < format_bytes.len() {
            let base = format_bytes[index];
            index += 1;
            base
        } else {
            specifier
        };
        let weekday = (tm.tm_wday.clamp(0, 6)) as usize;
        let month = (tm.tm_mon.clamp(0, 11)) as usize;
        match specifier {
            b'a' => out.push_str(DAY_NAMES_SHORT[weekday]),
            b'A' => out.push_str(DAY_NAMES[weekday]),
            b'b' | b'h' => out.push_str(MONTH_NAMES_SHORT[month]),
            b'B' => out.push_str(MONTH_NAMES[month]),
            b'c' => out.push_str(&format!(
                "{} {} {:>2} {:02}:{:02}:{:02} {}",
                DAY_NAMES_SHORT[weekday],
                MONTH_NAMES_SHORT[month],
                tm.tm_mday,
                tm.tm_hour,
                tm.tm_min,
                tm.tm_sec,
                tm.tm_year + 1900
            )),
            b'C' => out.push_str(&format!("{:02}", (tm.tm_year + 1900).div_euclid(100))),
            b'd' => out.push_str(&format!("{:02}", tm.tm_mday)),
            b'D' => out.push_str(&format!(
                "{:02}/{:02}/{:02}",
                tm.tm_mon + 1,
                tm.tm_mday,
                (tm.tm_year + 1900).rem_euclid(100)
            )),
            b'e' => out.push_str(&format!("{:>2}", tm.tm_mday)),
            b'F' => out.push_str(&format!(
                "{:04}-{:02}-{:02}",
                tm.tm_year + 1900,
                tm.tm_mon + 1,
                tm.tm_mday
            )),
            b'H' => out.push_str(&format!("{:02}", tm.tm_hour)),
            b'I' => {
                let hour = tm.tm_hour % 12;
                out.push_str(&format!("{:02}", if hour == 0 { 12 } else { hour }));
            }
            b'j' => out.push_str(&format!("{:03}", tm.tm_yday + 1)),
            b'm' => out.push_str(&format!("{:02}", tm.tm_mon + 1)),
            b'M' => out.push_str(&format!("{:02}", tm.tm_min)),
            b'n' => out.push('\n'),
            b'p' => out.push_str(if tm.tm_hour < 12 { "AM" } else { "PM" }),
            b'r' => {
                let hour = tm.tm_hour % 12;
                out.push_str(&format!(
                    "{:02}:{:02}:{:02} {}",
                    if hour == 0 { 12 } else { hour },
                    tm.tm_min,
                    tm.tm_sec,
                    if tm.tm_hour < 12 { "AM" } else { "PM" }
                ));
            }
            b'R' => out.push_str(&format!("{:02}:{:02}", tm.tm_hour, tm.tm_min)),
            b'S' => out.push_str(&format!("{:02}", tm.tm_sec)),
            b't' => out.push('\t'),
            b'T' => out.push_str(&format!(
                "{:02}:{:02}:{:02}",
                tm.tm_hour, tm.tm_min, tm.tm_sec
            )),
            b'u' => out.push_str(&format!("{}", if tm.tm_wday == 0 { 7 } else { tm.tm_wday })),
            b'U' => out.push_str(&format!("{:02}", (tm.tm_yday + 7 - tm.tm_wday) / 7)),
            b'V' => out.push_str(&format!("{:02}", iso_week(tm))),
            b'w' => out.push_str(&format!("{}", tm.tm_wday)),
            b'W' => out.push_str(&format!(
                "{:02}",
                (tm.tm_yday + 7 - (tm.tm_wday + 6) % 7) / 7
            )),
            b'x' => out.push_str(&format!(
                "{:02}/{:02}/{:02}",
                tm.tm_mon + 1,
                tm.tm_mday,
                (tm.tm_year + 1900).rem_euclid(100)
            )),
            b'X' => out.push_str(&format!(
                "{:02}:{:02}:{:02}",
                tm.tm_hour, tm.tm_min, tm.tm_sec
            )),
            b'y' => out.push_str(&format!("{:02}", (tm.tm_year + 1900).rem_euclid(100))),
            b'Y' => out.push_str(&format!("{}", tm.tm_year + 1900)),
            b'z' => out.push_str("+0000"),
            b'Z' => out.push_str("UTC"),
            b'%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other as char);
            }
        }
    }
    let room = size - 1;
    let bytes = out.as_bytes();
    if bytes.len() > room {
        return 0;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer as *mut u8, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len()
}

/// ISO 8601 week number, from the `tm` fields.
///
/// Week 1 is the week that contains January 4; the week a date belongs to is
/// named by its Thursday, which may fall in the neighbouring year.
fn iso_week(tm: &Tm) -> c_int {
    let year = i64::from(tm.tm_year) + 1900;
    let month = i64::from(tm.tm_mon) + 1;
    let day = i64::from(tm.tm_mday);
    let days = days_from_civil(year, month, day);
    let monday_based = (i64::from(tm.tm_wday) + 6) % 7;
    let thursday = days - monday_based + 3;
    let (iso_year, _, _) = civil_from_days(thursday);
    let january_fourth = days_from_civil(iso_year, 1, 4);
    let week_one_monday = january_fourth - (january_fourth + 3).rem_euclid(7);
    ((thursday - week_one_monday) / 7 + 1) as c_int
}
