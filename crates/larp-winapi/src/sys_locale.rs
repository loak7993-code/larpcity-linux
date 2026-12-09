//! Localization, date/time formatting and file times, natively on Linux,
//! exported through [`crate::sys_kernel32_extra::export`].
//!
//! The locale is `en-US` (the console has no locale database). Date and time
//! formatting understand the common `GetDateFormatEx`/`GetTimeFormatEx`
//! picture tokens, and file times read and write the real filesystem times
//! of handles opened by [`crate::sys_kernel32`].

#![allow(non_camel_case_types, non_upper_case_globals)]

use std::ffi::c_void;

use super::sys_extra_common::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NOT_ENOUGH_MEMORY, FALSE, FILETIME, SYSTEMTIME, TRUE, WINDOWS_EPOCH_OFFSET,
    local_offset_seconds, unix_from_system_time, wide_string, write_wide,
};
use crate::Win32::Foundation::{HANDLE, SetLastError};

/// `DATE_SHORTDATE`.
const DATE_SHORTDATE: u32 = 1;
/// `DATE_LONGDATE`.
const DATE_LONGDATE: u32 = 2;
/// `TIME_NOSECONDS`.
const TIME_NOSECONDS: u32 = 2;
/// `FORMAT_MESSAGE_ALLOCATE_BUFFER`.
const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x100;
/// `FORMAT_MESSAGE_IGNORE_INSERTS`.
const FORMAT_MESSAGE_IGNORE_INSERTS: u32 = 0x200;
/// `FORMAT_MESSAGE_FROM_STRING`.
const FORMAT_MESSAGE_FROM_STRING: u32 = 0x400;
/// `FORMAT_MESSAGE_FROM_SYSTEM`.
const FORMAT_MESSAGE_FROM_SYSTEM: u32 = 0x1000;

// =====================================================================
// Locale names
// =====================================================================

pub unsafe extern "win64" fn GetUserDefaultLocaleName(name: *mut u16, capacity: i32) -> i32 {
    match unsafe { write_wide("en-US", name, capacity) } {
        Some(written) => written as i32,
        None => {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            0
        }
    }
}

pub unsafe extern "win64" fn LocaleNameToLCID(name: *const u16, _flags: u32) -> u32 {
    let Some(name) = (unsafe { wide_string(name) }) else {
        // A null name asks for the user default.
        return 0x0409;
    };
    match name.to_ascii_lowercase().as_str() {
        "en" | "en-us" => 0x0409,
        "en-gb" => 0x0809,
        "en-ca" => 0x1009,
        "en-au" => 0x0C09,
        "en-nz" => 0x1409,
        "en-ie" => 0x1809,
        _ => {
            SetLastError(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

pub unsafe extern "win64" fn GetUserDefaultGeoName(name: *mut u16, capacity: i32) -> i32 {
    // The host has no Windows GeoID; an empty name is the honest answer.
    match unsafe { write_wide("", name, capacity) } {
        Some(written) => written as i32,
        None => {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            0
        }
    }
}

// =====================================================================
// Date and time formatting
// =====================================================================

const MONTHS: [&str; 12] = [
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
const WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

fn month_name(month: u16) -> &'static str {
    MONTHS[(month.clamp(1, 12) - 1) as usize]
}

fn weekday_name(day: u16) -> &'static str {
    WEEKDAYS[day.min(6) as usize]
}

/// Expands the picture tokens of a date format (`M`, `MM`, `MMM`, `MMMM`,
/// `d`, `dd`, `ddd`, `dddd`, `yyyy`, `yy`). Quoted text is literal.
fn format_date(date: &SYSTEMTIME, format: &str) -> String {
    let mut out = String::new();
    let mut chars = format.chars().peekable();
    let mut taken = String::new();
    while let Some(ch) = chars.next() {
        taken.clear();
        taken.push(ch);
        while chars.peek() == Some(&ch) {
            taken.push(chars.next().expect("peeked character"));
        }
        let run = taken.len();
        match ch {
            'y' if run >= 4 => out.push_str(&format!("{:04}", date.wYear)),
            'y' if run == 2 => out.push_str(&format!("{:02}", date.wYear % 100)),
            'y' => out.push_str(&date.wYear.to_string()),
            'M' if run >= 4 => out.push_str(month_name(date.wMonth)),
            'M' if run == 3 => out.push_str(&month_name(date.wMonth)[..3]),
            'M' if run == 2 => out.push_str(&format!("{:02}", date.wMonth)),
            'M' => out.push_str(&date.wMonth.to_string()),
            'd' if run >= 4 => out.push_str(weekday_name(date.wDayOfWeek)),
            'd' if run == 3 => out.push_str(&weekday_name(date.wDayOfWeek)[..3]),
            'd' if run == 2 => out.push_str(&format!("{:02}", date.wDay)),
            'd' => out.push_str(&date.wDay.to_string()),
            '\'' => {
                while let Some(next) = chars.next() {
                    if next == '\'' {
                        if chars.peek() == Some(&'\'') {
                            chars.next();
                            out.push('\'');
                            continue;
                        }
                        break;
                    }
                    out.push(next);
                }
            }
            _ => out.push_str(&taken),
        }
    }
    out
}

/// Expands the picture tokens of a time format (`H`/`HH`, `h`/`hh`, `m`/`mm`,
/// `s`/`ss`, `t`/`tt`).
fn format_time(time: &SYSTEMTIME, format: &str) -> String {
    let mut out = String::new();
    let mut chars = format.chars().peekable();
    while let Some(ch) = chars.next() {
        let mut run = 1usize;
        while chars.peek() == Some(&ch) {
            run += 1;
            let _ = chars.next();
        }
        match ch {
            'H' if run >= 2 => out.push_str(&format!("{:02}", time.wHour)),
            'H' => out.push_str(&time.wHour.to_string()),
            'h' => {
                let hour = match time.wHour % 12 {
                    0 => 12,
                    hour => hour,
                };
                if run >= 2 {
                    out.push_str(&format!("{hour:02}"));
                } else {
                    out.push_str(&hour.to_string());
                }
            }
            'm' if run >= 2 => out.push_str(&format!("{:02}", time.wMinute)),
            'm' => out.push_str(&time.wMinute.to_string()),
            's' if run >= 2 => out.push_str(&format!("{:02}", time.wSecond)),
            's' => out.push_str(&time.wSecond.to_string()),
            't' if run >= 2 => out.push_str(if time.wHour < 12 { "AM" } else { "PM" }),
            't' => out.push_str(if time.wHour < 12 { "A" } else { "P" }),
            other => out.extend(std::iter::repeat_n(other, run)),
        }
    }
    out
}

fn current_local() -> SYSTEMTIME {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    super::sys_extra_common::system_time_from_unix(
        now.as_secs() as i64,
        now.subsec_millis() as u16,
        true,
    )
}

pub unsafe extern "win64" fn GetDateFormatEx(
    _locale: *const u16,
    flags: u32,
    date: *const SYSTEMTIME,
    format: *const u16,
    buffer: *mut u16,
    capacity: i32,
    _calendar: *const u16,
) -> i32 {
    let date = if date.is_null() {
        current_local()
    } else {
        // SAFETY: the caller's SYSTEMTIME (checked above).
        unsafe { *date }
    };
    let format = match unsafe { wide_string(format) } {
        Some(format) if !format.is_empty() => format,
        _ if flags & DATE_LONGDATE != 0 => "dddd, MMMM d, yyyy".to_owned(),
        _ => "M/d/yyyy".to_owned(),
    };
    let _ = DATE_SHORTDATE;
    let text = format_date(&date, &format);
    match unsafe { write_wide(&text, buffer, capacity) } {
        Some(written) => written as i32,
        None => {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            0
        }
    }
}

pub unsafe extern "win64" fn GetTimeFormatEx(
    _locale: *const u16,
    flags: u32,
    time: *const SYSTEMTIME,
    format: *const u16,
    buffer: *mut u16,
    capacity: i32,
) -> i32 {
    let time = if time.is_null() {
        current_local()
    } else {
        // SAFETY: the caller's SYSTEMTIME (checked above).
        unsafe { *time }
    };
    let format = match unsafe { wide_string(format) } {
        Some(format) if !format.is_empty() => format,
        _ if flags & TIME_NOSECONDS != 0 => "HH:mm".to_owned(),
        _ => "HH:mm:ss".to_owned(),
    };
    let text = format_time(&time, &format);
    match unsafe { write_wide(&text, buffer, capacity) } {
        Some(written) => written as i32,
        None => {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            0
        }
    }
}

// =====================================================================
// FormatMessage
// =====================================================================

fn error_text(code: u32) -> &'static str {
    match code {
        0 => "The operation completed successfully.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        14 => "Not enough storage is available to complete this operation.",
        18 => "There are no more files.",
        32 => "The process cannot access the file because it is being used by another process.",
        50 => "The request is not supported.",
        87 => "The parameter is incorrect.",
        122 => "The data area passed to a system call is too small.",
        126 => "The specified module could not be found.",
        127 => "The specified procedure could not be found.",
        145 => "The directory is not empty.",
        183 => "Cannot create a file when that file already exists.",
        259 => "No more data is available.",
        288 => "Attempt to release mutex not owned by caller.",
        298 => "Too many posts were made to a semaphore.",
        998 => "Invalid access to memory location.",
        1113 => "No mapping for the Unicode character exists in the target code page.",
        1223 => "The operation was canceled by the user.",
        1460 => "This operation returned because the timeout period expired.",
        _ => "Unknown error.",
    }
}

/// Expands `%1`–`%9` from `arguments` (a `usize` array), leaving unknown
/// inserts as they are.
fn expand_inserts(text: &str, arguments: *const usize) -> String {
    if arguments.is_null() {
        return text.to_owned();
    }
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.peek().copied() {
            Some(digit @ '1'..='9') => {
                chars.next();
                let index = digit as usize - '1' as usize;
                // SAFETY: `arguments` is the caller's array for the message.
                let value = unsafe { *arguments.add(index) };
                out.push_str(&value.to_string());
            }
            Some('%') => {
                chars.next();
                out.push('%');
            }
            _ => out.push('%'),
        }
    }
    out
}

/// The message text for a `FormatMessage` call, if the source is one this
/// implementation understands.
unsafe fn message_text(
    flags: u32,
    source: *const c_void,
    message_id: u32,
    arguments: *const usize,
) -> Option<String> {
    let text = if flags & FORMAT_MESSAGE_FROM_STRING != 0 {
        if source.is_null() {
            return None;
        }
        // SAFETY: the caller passes a NUL-terminated string with this flag.
        unsafe { std::ffi::CStr::from_ptr(source.cast()) }
            .to_string_lossy()
            .into_owned()
    } else if flags & FORMAT_MESSAGE_FROM_SYSTEM != 0 {
        error_text(message_id).to_owned()
    } else {
        return None;
    };
    if flags & FORMAT_MESSAGE_IGNORE_INSERTS != 0 {
        Some(text)
    } else {
        Some(expand_inserts(&text, arguments))
    }
}

pub unsafe extern "win64" fn FormatMessageA(
    flags: u32,
    source: *const c_void,
    message_id: u32,
    _language: u32,
    buffer: *mut u8,
    size: u32,
    arguments: *const usize,
) -> u32 {
    let Some(text) = (unsafe { message_text(flags, source, message_id, arguments) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let bytes = text.as_bytes();
    if flags & FORMAT_MESSAGE_ALLOCATE_BUFFER != 0 {
        if buffer.is_null() {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: a fresh local allocation of the message plus its NUL;
        // `LocalFree` is what frees a `FORMAT_MESSAGE_ALLOCATE_BUFFER`
        // result on Windows.
        let pointer = unsafe { super::sys_rtl::LocalAlloc(0, bytes.len() + 1) };
        if pointer.is_null() {
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        // SAFETY: the allocation has room for `bytes` plus a NUL, and the
        // caller passed a pointer to its buffer pointer.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), pointer.cast::<u8>(), bytes.len());
            *pointer.cast::<u8>().add(bytes.len()) = 0;
            *(buffer as *mut *mut u8) = pointer.cast();
        }
        bytes.len() as u32
    } else {
        if size == 0 || buffer.is_null() || bytes.len() + 1 > size as usize {
            SetLastError(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: the caller promised `size` bytes (checked above).
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
            buffer.add(bytes.len()).write(0);
        }
        bytes.len() as u32
    }
}

pub unsafe extern "win64" fn FormatMessageW(
    flags: u32,
    source: *const c_void,
    message_id: u32,
    _language: u32,
    buffer: *mut u16,
    size: u32,
    arguments: *const usize,
) -> u32 {
    let Some(text) = (unsafe { message_text(flags, source, message_id, arguments) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if flags & FORMAT_MESSAGE_ALLOCATE_BUFFER != 0 {
        if buffer.is_null() {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let units: Vec<u16> = text.encode_utf16().collect();
        // SAFETY: a fresh local allocation the caller frees with LocalFree.
        let pointer =
            unsafe { super::sys_rtl::LocalAlloc(0, (units.len() + 1) * core::mem::size_of::<u16>()) };
        if pointer.is_null() {
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        // SAFETY: the allocation has room for `units` plus a NUL.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), pointer.cast::<u16>(), units.len());
            *pointer.cast::<u16>().add(units.len()) = 0;
            *(buffer as *mut *mut u16) = pointer.cast();
        }
        units.len() as u32
    } else {
        match unsafe { write_wide(&text, buffer, size as i32) } {
            Some(written) => written - 1,
            None => {
                SetLastError(ERROR_INSUFFICIENT_BUFFER);
                0
            }
        }
    }
}

// =====================================================================
// File times
// =====================================================================

/// 100 ns ticks for a `SystemTime` since 1601.
fn ticks_from_system_time(time: std::time::SystemTime) -> u64 {
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => (duration.as_secs() + WINDOWS_EPOCH_OFFSET)
            .saturating_mul(10_000_000)
            .saturating_add(u64::from(duration.subsec_nanos() / 100)),
        Err(_) => 0,
    }
}

/// The `SystemTime` for 100 ns ticks since 1601.
fn system_time_from_ticks(ticks: u64) -> std::time::SystemTime {
    let unix_ticks = i128::from(ticks) - (WINDOWS_EPOCH_OFFSET as i128) * 10_000_000;
    let seconds = unix_ticks.div_euclid(10_000_000);
    let nanos = (unix_ticks.rem_euclid(10_000_000) * 100) as u32;
    if seconds >= 0 {
        std::time::UNIX_EPOCH
            .checked_add(std::time::Duration::new(seconds as u64, nanos))
            .unwrap_or(std::time::UNIX_EPOCH)
    } else {
        std::time::UNIX_EPOCH
            .checked_sub(std::time::Duration::new((-seconds) as u64, 0))
            .and_then(|time| time.checked_add(std::time::Duration::from_nanos(u64::from(nanos))))
            .unwrap_or(std::time::UNIX_EPOCH)
    }
}

pub unsafe extern "win64" fn FileTimeToLocalFileTime(
    file_time: *const FILETIME,
    local: *mut FILETIME,
) -> i32 {
    if file_time.is_null() || local.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller's in and out structures.
    let ticks = unsafe { (*file_time).ticks() };
    let seconds = (ticks / 10_000_000) as i64 - WINDOWS_EPOCH_OFFSET as i64;
    let offset = local_offset_seconds(seconds) as i128 * 10_000_000;
    let local_ticks = (i128::from(ticks) + offset).clamp(0, i128::from(u64::MAX)) as u64;
    // SAFETY: the caller's out pointer (checked above).
    unsafe { local.write(FILETIME::from_ticks(local_ticks)) };
    TRUE
}

pub unsafe extern "win64" fn LocalFileTimeToFileTime(
    local: *const FILETIME,
    file_time: *mut FILETIME,
) -> i32 {
    if local.is_null() || file_time.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller's in and out structures.
    let ticks = unsafe { (*local).ticks() };
    let seconds = (ticks / 10_000_000) as i64 - WINDOWS_EPOCH_OFFSET as i64;
    let offset = local_offset_seconds(seconds) as i128 * 10_000_000;
    let utc_ticks = (i128::from(ticks) - offset).clamp(0, i128::from(u64::MAX)) as u64;
    // SAFETY: the caller's out pointer (checked above).
    unsafe { file_time.write(FILETIME::from_ticks(utc_ticks)) };
    TRUE
}

pub unsafe extern "win64" fn FileTimeToSystemTime(
    file_time: *const FILETIME,
    system_time: *mut SYSTEMTIME,
) -> i32 {
    if file_time.is_null() || system_time.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller's in structure.
    let ticks = unsafe { (*file_time).ticks() };
    let seconds = (ticks / 10_000_000) as i64 - WINDOWS_EPOCH_OFFSET as i64;
    if seconds < 0 {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let millis = (ticks % 10_000_000 / 10_000) as u16;
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        system_time.write(super::sys_extra_common::system_time_from_unix(
            seconds, millis, false,
        ))
    };
    TRUE
}

pub unsafe extern "win64" fn SystemTimeToFileTime(
    system_time: *const SYSTEMTIME,
    file_time: *mut FILETIME,
) -> i32 {
    if system_time.is_null() || file_time.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller's in structure.
    let Some(seconds) = unix_from_system_time(unsafe { &*system_time }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    };
    if seconds < 0 {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    // SAFETY: the caller's in structure.
    let millis = u64::from(unsafe { (*system_time).wMilliseconds });
    let ticks = (seconds as u64 + WINDOWS_EPOCH_OFFSET)
        .saturating_mul(10_000_000)
        .saturating_add(millis * 10_000);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { file_time.write(FILETIME::from_ticks(ticks)) };
    TRUE
}

pub unsafe extern "win64" fn GetFileTime(
    file: HANDLE,
    creation: *mut FILETIME,
    access: *mut FILETIME,
    write: *mut FILETIME,
) -> i32 {
    let Some((created, accessed, modified)) = crate::sys_kernel32::file_times(file) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return FALSE;
    };
    // SAFETY: the caller's out pointers, each checked before writing.
    unsafe {
        if !creation.is_null() {
            creation.write(FILETIME::from_ticks(ticks_from_system_time(created)));
        }
        if !access.is_null() {
            access.write(FILETIME::from_ticks(ticks_from_system_time(accessed)));
        }
        if !write.is_null() {
            write.write(FILETIME::from_ticks(ticks_from_system_time(modified)));
        }
    }
    TRUE
}

pub unsafe extern "win64" fn SetFileTime(
    file: HANDLE,
    creation: *const FILETIME,
    access: *const FILETIME,
    write: *const FILETIME,
) -> i32 {
    let _ = creation; // No portable creation-time setter on Linux.
    let accessed = if access.is_null() {
        None
    } else {
        // SAFETY: the caller's in structure (checked above).
        Some(system_time_from_ticks(unsafe { (*access).ticks() }))
    };
    let modified = if write.is_null() {
        None
    } else {
        // SAFETY: the caller's in structure (checked above).
        Some(system_time_from_ticks(unsafe { (*write).ticks() }))
    };
    if crate::sys_kernel32::set_file_times(file, accessed, modified) {
        TRUE
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        FALSE
    }
}

pub unsafe extern "win64" fn CompareFileTime(
    first: *const FILETIME,
    second: *const FILETIME,
) -> i32 {
    if first.is_null() || second.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's structures.
    let (first, second) = unsafe { ((*first).ticks(), (*second).ticks()) };
    match first.cmp(&second) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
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
        "GetUserDefaultLocaleName" => GetUserDefaultLocaleName,
        "LocaleNameToLCID" => LocaleNameToLCID,
        "GetUserDefaultGeoName" => GetUserDefaultGeoName,
        "GetDateFormatEx" => GetDateFormatEx,
        "GetTimeFormatEx" => GetTimeFormatEx,
        "FormatMessageA" => FormatMessageA,
        "FormatMessageW" => FormatMessageW,
        "FileTimeToLocalFileTime" => FileTimeToLocalFileTime,
        "LocalFileTimeToFileTime" => LocalFileTimeToFileTime,
        "FileTimeToSystemTime" => FileTimeToSystemTime,
        "SystemTimeToFileTime" => SystemTimeToFileTime,
        "GetFileTime" => GetFileTime,
        "SetFileTime" => SetFileTime,
        "CompareFileTime" => CompareFileTime,
    )
}
