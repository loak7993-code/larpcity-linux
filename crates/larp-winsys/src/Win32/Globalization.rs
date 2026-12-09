//! `Win32::Globalization`: code-page conversions.
//!
//! The ANSI code page has no meaning on Linux, where text is UTF-8:
//! `MultiByteToWideChar` reads both `CP_ACP` and `CP_UTF8` as UTF-8 (lossy
//! for bytes that are not).

#![allow(non_snake_case, non_upper_case_globals)]

use crate::Win32::Foundation::{
    ERROR_INSUFFICIENT_BUFFER, PCSTR, PWSTR, set_last_error,
};

/// Flags of `MultiByteToWideChar`.
pub type MULTI_BYTE_TO_WIDE_CHAR_FLAGS = u32;
/// Fail on bytes invalid in the code page instead of replacing them.
pub const MB_ERR_INVALID_CHARS: MULTI_BYTE_TO_WIDE_CHAR_FLAGS = 0x8;
/// No flags.
pub const MB_PRECOMPOSED: MULTI_BYTE_TO_WIDE_CHAR_FLAGS = 0x1;

/// The ANSI code page: on Linux, UTF-8.
pub const CP_ACP: u32 = 0;
/// UTF-8.
pub const CP_UTF8: u32 = 65001;

/// Converts narrow text to UTF-16. With `cchwidechar` 0, returns the length
/// the text needs (with its terminator only if the input had one).
///
/// # Safety
/// As Win32: `lpmultibytestr` must be readable for `cbmultibyte` bytes (or
/// NUL-terminated when negative), and `lpwidecharstr` writable for
/// `cchwidechar` units.
pub unsafe fn MultiByteToWideChar(
    _codepage: u32,
    _dwflags: MULTI_BYTE_TO_WIDE_CHAR_FLAGS,
    lpmultibytestr: PCSTR,
    cbmultibyte: i32,
    lpwidecharstr: PWSTR,
    cchwidechar: i32,
) -> i32 {
    if lpmultibytestr.is_null() {
        return 0;
    }
    let bytes: &[u8] = if cbmultibyte < 0 {
        // SAFETY: by the contract, a NUL-terminated string.
        unsafe { std::ffi::CStr::from_ptr(lpmultibytestr.cast()) }.to_bytes()
    } else {
        // SAFETY: by the contract, `cbmultibyte` readable bytes.
        unsafe { core::slice::from_raw_parts(lpmultibytestr, cbmultibyte as usize) }
    };
    let text = String::from_utf8_lossy(bytes);
    let wide: Vec<u16> = text.encode_utf16().collect();
    if cchwidechar == 0 {
        return wide.len() as i32;
    }
    if lpwidecharstr.is_null() {
        return 0;
    }
    let room = cchwidechar as usize;
    if wide.len() > room {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the caller's buffer, checked to have room above.
    unsafe { core::ptr::copy_nonoverlapping(wide.as_ptr(), lpwidecharstr, wide.len()) };
    wide.len() as i32
}
