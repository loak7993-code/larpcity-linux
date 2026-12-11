//! The C runtime's string-to-number and number-to-string conversions.
//!
//! The `strto*` family follows C: leading whitespace and a sign are skipped,
//! the base is detected for base 0 (and `0x` for base 16), `endptr` points at
//! the first unconverted character (or at the input when nothing converted),
//! and overflow clamps to the destination type and sets `errno` to `ERANGE`.
//! `strtod`/`strtof` accept decimal and hexadecimal (`0x1.8p3`) forms plus
//! `inf`/`infinity`/`nan`, as UCRT does; the decimal point is `.` (the C
//! locale).
//!
//! # Safety
//! Every function requires its pointer arguments to be valid for the access
//! the C signature implies; `endptr` and the output pointers may be null.

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int};

use crate::sys_msvcrt::sys_msvcrt_string::narrow_bytes;
use crate::sys_msvcrt::{ERANGE, set_errno_value};

/// `long` and `unsigned long` are 32-bit on Windows (LLP64).
type c_long = i32;
type c_ulong = u32;

/// Skips leading C whitespace.
unsafe fn skip_space(text: *const c_char) -> *const c_char {
    if text.is_null() {
        return text;
    }
    let mut cursor = text;
    loop {
        let byte = unsafe { *cursor } as u8;
        if byte.is_ascii_whitespace() {
            cursor = unsafe { cursor.add(1) };
        } else {
            return cursor;
        }
    }
}

unsafe fn store_end(endptr: *mut *mut c_char, at: *const c_char) {
    if !endptr.is_null() {
        unsafe { *endptr = at as *mut c_char };
    }
}

fn digit_value(byte: u8, base: u32) -> Option<u32> {
    let digit = match byte {
        b'0'..=b'9' => u32::from(byte - b'0'),
        b'a'..=b'z' => u32::from(byte - b'a') + 10,
        b'A'..=b'Z' => u32::from(byte - b'A') + 10,
        _ => return None,
    };
    (digit < base).then_some(digit)
}

struct Integer {
    value: u128,
    negative: bool,
    overflow: bool,
}

/// Parses an integer prefix; advances `*cursor` over what it consumed and
/// stores the original start in `started` for `endptr` on failure.
unsafe fn parse_integer(cursor: &mut *const c_char, base: c_int) -> Option<Integer> {
    if (*cursor).is_null() {
        return None;
    }
    let mut at = unsafe { skip_space(*cursor) };
    let mut negative = false;
    if matches!(unsafe { *at } as u8, b'+' | b'-') {
        negative = unsafe { *at } as u8 == b'-';
        at = unsafe { at.add(1) };
    }
    let mut radix = base as u32;
    // A consumed leading `0` (of base 0) is itself a digit: it makes the
    // conversion valid even when no octal digit follows.
    let mut saw_leading_zero = false;
    if radix == 0 {
        if unsafe { *at } as u8 == b'0' {
            at = unsafe { at.add(1) };
            saw_leading_zero = true;
            if matches!(unsafe { *at } as u8, b'x' | b'X') {
                if (unsafe { *at.add(1) } as u8).is_ascii_hexdigit() {
                    at = unsafe { at.add(1) };
                    radix = 16;
                }
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16
        && unsafe { *at } as u8 == b'0'
        && matches!(unsafe { *at.add(1) } as u8, b'x' | b'X')
        && (unsafe { *at.add(2) } as u8).is_ascii_hexdigit()
    {
        at = unsafe { at.add(2) };
    }
    if !(2..=36).contains(&radix) {
        set_errno_value(22);
        return None;
    }
    let digits_start = at;
    let mut value: u128 = 0;
    let mut overflow = false;
    loop {
        let byte = unsafe { *at } as u8;
        let Some(digit) = digit_value(byte, radix) else {
            break;
        };
        at = unsafe { at.add(1) };
        if !overflow {
            match value
                .checked_mul(u128::from(radix))
                .and_then(|value| value.checked_add(u128::from(digit)))
            {
                Some(next) => value = next,
                None => overflow = true,
            }
        }
    }
    if at == digits_start && !saw_leading_zero {
        return None;
    }
    *cursor = at;
    Some(Integer {
        value,
        negative,
        overflow,
    })
}

/// Signed result with C's clamping and `ERANGE`.
fn signed_result(integer: Integer, positive_max: u128, negative_min: u128) -> i64 {
    let limit = if integer.negative {
        negative_min
    } else {
        positive_max
    };
    if integer.overflow || integer.value > limit {
        set_errno_value(ERANGE);
        return if integer.negative {
            if negative_min == 0x8000_0000 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            }
        } else if positive_max == 0x7fff_ffff {
            i64::from(i32::MAX)
        } else {
            i64::MAX
        };
    }
    let magnitude = integer.value as i64;
    if integer.negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    }
}

/// `long strtol(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtol(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_long {
    let mut cursor = text;
    let parsed = unsafe { parse_integer(&mut cursor, base) };
    match parsed {
        Some(integer) => {
            unsafe { store_end(endptr, cursor) };
            signed_result(integer, 0x7fff_ffff, 0x8000_0000) as c_long
        }
        None => {
            unsafe { store_end(endptr, text) };
            0
        }
    }
}

/// `unsigned long strtoul(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtoul(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_ulong {
    let mut cursor = text;
    let parsed = unsafe { parse_integer(&mut cursor, base) };
    match parsed {
        Some(integer) => {
            unsafe { store_end(endptr, cursor) };
            if integer.overflow || integer.value > u128::from(u32::MAX) {
                set_errno_value(ERANGE);
                return c_ulong::MAX;
            }
            let magnitude = integer.value as c_ulong;
            if integer.negative {
                magnitude.wrapping_neg()
            } else {
                magnitude
            }
        }
        None => {
            unsafe { store_end(endptr, text) };
            0
        }
    }
}

/// `long long strtoll(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtoll(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> i64 {
    let mut cursor = text;
    let parsed = unsafe { parse_integer(&mut cursor, base) };
    match parsed {
        Some(integer) => {
            unsafe { store_end(endptr, cursor) };
            signed_result(integer, i64::MAX as u128, 0x8000_0000_0000_0000)
        }
        None => {
            unsafe { store_end(endptr, text) };
            0
        }
    }
}

/// `unsigned long long strtoull(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtoull(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> u64 {
    let mut cursor = text;
    let parsed = unsafe { parse_integer(&mut cursor, base) };
    match parsed {
        Some(integer) => {
            unsafe { store_end(endptr, cursor) };
            if integer.overflow || integer.value > u128::from(u64::MAX) {
                set_errno_value(ERANGE);
                return u64::MAX;
            }
            let magnitude = integer.value as u64;
            if integer.negative {
                magnitude.wrapping_neg()
            } else {
                magnitude
            }
        }
        None => {
            unsafe { store_end(endptr, text) };
            0
        }
    }
}

/// `__int64 _strtoi64(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn _strtoi64(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> i64 {
    unsafe { strtoll(text, endptr, base) }
}

/// `unsigned __int64 _strtoui64(const char *text, char **endptr, int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn _strtoui64(
    text: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> u64 {
    unsafe { strtoull(text, endptr, base) }
}

/// `double strtod(const char *text, char **endptr)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtod(text: *const c_char, endptr: *mut *mut c_char) -> f64 {
    if text.is_null() {
        unsafe { store_end(endptr, text) };
        return 0.0;
    }
    let start = text;
    let mut cursor = unsafe { skip_space(text) };
    let mut negative = false;
    if matches!(unsafe { *cursor } as u8, b'+' | b'-') {
        negative = unsafe { *cursor } as u8 == b'-';
        cursor = unsafe { cursor.add(1) };
    }
    let body_start = cursor;
    let Some(value) = (unsafe { parse_float_body(&mut cursor, negative, endptr) }) else {
        unsafe { store_end(endptr, start) };
        return 0.0;
    };
    let _ = body_start;
    value
}

/// Parses the body of a floating-point literal; advances `*cursor`.
unsafe fn parse_float_body(
    cursor: &mut *const c_char,
    negative: bool,
    endptr: *mut *mut c_char,
) -> Option<f64> {
    let mut at = *cursor;
    // inf / infinity / nan.
    if let Some(bytes) = unsafe { narrow_bytes(at, 8) } {
        let lower: Vec<u8> = bytes.iter().map(u8::to_ascii_lowercase).collect();
        if lower.starts_with(b"inf") {
            at = unsafe { at.add(3) };
            if unsafe { narrow_bytes(at, 5) }
                .map(|tail| tail.eq_ignore_ascii_case(b"inity"))
                .unwrap_or(false)
            {
                at = unsafe { at.add(5) };
            }
            *cursor = at;
            unsafe { store_end(endptr, at) };
            return Some(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        if lower.starts_with(b"nan") {
            at = unsafe { at.add(3) };
            if unsafe { *at } as u8 == b'(' {
                while unsafe { *at } as u8 != 0 && unsafe { *at } as u8 != b')' {
                    at = unsafe { at.add(1) };
                }
                if unsafe { *at } as u8 == b')' {
                    at = unsafe { at.add(1) };
                }
            }
            *cursor = at;
            unsafe { store_end(endptr, at) };
            return Some(if negative { -f64::NAN } else { f64::NAN });
        }
    }
    // Hexadecimal: 0x hex-digits [. hex-digits] [p exponent].
    if unsafe { *at } as u8 == b'0' && matches!(unsafe { *at.add(1) } as u8, b'x' | b'X') {
        let mut probe = unsafe { at.add(2) };
        let mut hex_digits = 0usize;
        while (unsafe { *probe } as u8).is_ascii_hexdigit() {
            probe = unsafe { probe.add(1) };
            hex_digits += 1;
        }
        if unsafe { *probe } as u8 == b'.' {
            probe = unsafe { probe.add(1) };
            while (unsafe { *probe } as u8).is_ascii_hexdigit() {
                probe = unsafe { probe.add(1) };
                hex_digits += 1;
            }
        }
        if hex_digits > 0 {
            let mantissa_end = probe;
            let mut exponent = 0i32;
            if matches!(unsafe { *probe } as u8, b'p' | b'P') {
                let mut after = unsafe { probe.add(1) };
                let negative_exponent = unsafe { *after } as u8 == b'-';
                if matches!(unsafe { *after } as u8, b'+' | b'-') {
                    after = unsafe { after.add(1) };
                }
                let mut digits = 0usize;
                while (unsafe { *after } as u8).is_ascii_digit() {
                    exponent = exponent
                        .saturating_mul(10)
                        .saturating_add(i32::from(unsafe { *after } as u8 - b'0'));
                    after = unsafe { after.add(1) };
                    digits += 1;
                }
                if digits > 0 {
                    probe = after;
                    if negative_exponent {
                        exponent = -exponent;
                    }
                }
            }
            let mut value = 0.0f64;
            let mut scale = 1.0f64;
            let mut in_fraction = false;
            let mut index = unsafe { at.add(2) };
            while index < mantissa_end {
                let byte = unsafe { *index } as u8;
                if byte == b'.' {
                    in_fraction = true;
                    index = unsafe { index.add(1) };
                    continue;
                }
                let digit = f64::from(digit_value(byte, 16).unwrap_or(0));
                if in_fraction {
                    scale /= 16.0;
                    value += digit * scale;
                } else {
                    value = value * 16.0 + digit;
                }
                index = unsafe { index.add(1) };
            }
            value *= 2.0f64.powi(exponent);
            *cursor = probe;
            unsafe { store_end(endptr, probe) };
            let signed = if negative { -value } else { value };
            if signed.is_infinite() || (signed == 0.0 && value != 0.0) {
                set_errno_value(ERANGE);
            }
            return Some(signed);
        }
    }
    // Decimal digits, point, digits, exponent.
    let mut token = String::with_capacity(32);
    let mut seen_digit = false;
    let mut seen_point = false;
    while unsafe { *at } as u8 != 0 {
        let byte = unsafe { *at } as u8;
        if byte.is_ascii_digit() {
            seen_digit = true;
            token.push(byte as char);
            at = unsafe { at.add(1) };
        } else if byte == b'.' && !seen_point {
            seen_point = true;
            token.push('.');
            at = unsafe { at.add(1) };
        } else {
            break;
        }
    }
    if !seen_digit {
        return None;
    }
    if matches!(unsafe { *at } as u8, b'e' | b'E') {
        let mut probe = unsafe { at.add(1) };
        let mut exponent = String::from("e");
        if matches!(unsafe { *probe } as u8, b'+' | b'-') {
            exponent.push(unsafe { *probe } as u8 as char);
            probe = unsafe { probe.add(1) };
        }
        let mut digits = 0usize;
        while (unsafe { *probe } as u8).is_ascii_digit() {
            exponent.push(unsafe { *probe } as u8 as char);
            probe = unsafe { probe.add(1) };
            digits += 1;
        }
        if digits > 0 {
            token.push_str(&exponent);
            at = probe;
        }
    }
    let magnitude = if let Some(dot) = token.find('.') {
        let (whole, fraction) = token.split_at(dot);
        format!(
            "{}.{}",
            if whole.is_empty() { "0" } else { whole },
            &fraction[1..]
        )
    } else {
        token
    };
    let mut value = match magnitude.parse::<f64>() {
        Ok(value) => value,
        Err(_) => {
            // Rust's parser reports overflow as an error; C clamps to inf.
            set_errno_value(ERANGE);
            f64::INFINITY
        }
    };
    if value.is_infinite()
        || (value == 0.0 && magnitude.bytes().any(|b| b.is_ascii_digit() && b != b'0'))
    {
        set_errno_value(ERANGE);
    }
    *cursor = at;
    unsafe { store_end(endptr, at) };
    if negative {
        value = -value;
    }
    Some(value)
}

/// `float strtof(const char *text, char **endptr)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null.
pub unsafe extern "win64" fn strtof(text: *const c_char, endptr: *mut *mut c_char) -> f32 {
    let value = unsafe { strtod(text, endptr) };
    let narrow = value as f32;
    if value.is_finite() && narrow.is_infinite() {
        set_errno_value(ERANGE);
        return if value < 0.0 {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    narrow
}

/// `double atof(const char *text)`.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn atof(text: *const c_char) -> f64 {
    unsafe { strtod(text, core::ptr::null_mut()) }
}

/// `int atoi(const char *text)`.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn atoi(text: *const c_char) -> c_int {
    unsafe { strtol(text, core::ptr::null_mut(), 10) }
}

/// `long atol(const char *text)`.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn atol(text: *const c_char) -> c_long {
    unsafe { strtol(text, core::ptr::null_mut(), 10) }
}

/// `long long atoll(const char *text)`.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn atoll(text: *const c_char) -> i64 {
    unsafe { strtoll(text, core::ptr::null_mut(), 10) }
}

/// `char *_itoa(int value, char *buffer, int radix)`.
///
/// # Safety
/// `buffer` must be writable for at least 34 bytes (a 32-bit value in base
/// 2 plus its sign and NUL).
pub unsafe extern "win64" fn _itoa(value: c_int, buffer: *mut c_char, radix: c_int) -> *mut c_char {
    if buffer.is_null() {
        return buffer;
    }
    let radix = radix as u32;
    if !(2..=36).contains(&radix) {
        unsafe { *buffer = 0 };
        return buffer;
    }
    let negative = value < 0;
    let magnitude = u64::from(value.unsigned_abs());
    let digits = crate::sys_msvcrt::unsigned_digits(magnitude, radix, false);
    let mut at = 0usize;
    if negative {
        unsafe { *buffer = b'-' as c_char };
        at = 1;
    }
    for byte in digits.bytes() {
        unsafe { *buffer.add(at) = byte as c_char };
        at += 1;
    }
    unsafe { *buffer.add(at) = 0 };
    buffer
}

// =====================================================================
// The wide conversions
// =====================================================================

/// The widest source `wcstombs` reads (a NUL-terminated string).
const MAX_WIDE: usize = 1 << 20;

unsafe fn store_end_wide(endptr: *mut *mut u16, at: *const u16) {
    if !endptr.is_null() {
        unsafe { *endptr = at as *mut u16 };
    }
}

fn wide_digit(unit: u16, base: u32) -> Option<u32> {
    let byte = u8::try_from(unit).ok()?;
    digit_value(byte, base)
}

/// The wide form of [`parse_integer`]: the same syntax over UTF-16 units
/// (ASCII digits, whitespace and sign).
unsafe fn parse_integer_wide(cursor: &mut *const u16, base: c_int) -> Option<Integer> {
    if (*cursor).is_null() {
        return None;
    }
    let mut at = *cursor;
    // Leading C whitespace.
    while unsafe { *at } != 0 && unsafe { *at } <= 0x20 {
        at = unsafe { at.add(1) };
    }
    let mut negative = false;
    match unsafe { *at } {
        0x2b | 0x2d => {
            negative = unsafe { *at } == 0x2d;
            at = unsafe { at.add(1) };
        }
        _ => {}
    }
    let mut radix = base as u32;
    let mut saw_leading_zero = false;
    if radix == 0 {
        if unsafe { *at } == 0x30 {
            at = unsafe { at.add(1) };
            saw_leading_zero = true;
            if matches!(unsafe { *at }, 0x78 | 0x58) && wide_digit(unsafe { *at.add(1) }, 16).is_some() {
                at = unsafe { at.add(1) };
                radix = 16;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16
        && unsafe { *at } == 0x30
        && matches!(unsafe { *at.add(1) }, 0x78 | 0x58)
        && wide_digit(unsafe { *at.add(2) }, 16).is_some()
    {
        at = unsafe { at.add(2) };
    }
    if !(2..=36).contains(&radix) {
        set_errno_value(22);
        return None;
    }
    let digits_start = at;
    let mut value: u128 = 0;
    let mut overflow = false;
    loop {
        let Some(digit) = wide_digit(unsafe { *at }, radix) else {
            break;
        };
        at = unsafe { at.add(1) };
        if !overflow {
            match value
                .checked_mul(u128::from(radix))
                .and_then(|value| value.checked_add(u128::from(digit)))
            {
                Some(next) => value = next,
                None => overflow = true,
            }
        }
    }
    if at == digits_start && !saw_leading_zero {
        return None;
    }
    *cursor = at;
    Some(Integer {
        value,
        negative,
        overflow,
    })
}

/// `unsigned long long wcstoull(const wchar_t *text, wchar_t **endptr,
/// int base)`.
///
/// # Safety
/// `text` must be NUL-terminated; `endptr` may be null or writable.
pub unsafe extern "win64" fn wcstoull(
    text: *const u16,
    endptr: *mut *mut u16,
    base: c_int,
) -> u64 {
    let mut cursor = text;
    let parsed = unsafe { parse_integer_wide(&mut cursor, base) };
    match parsed {
        Some(integer) => {
            unsafe { store_end_wide(endptr, cursor) };
            if integer.overflow || integer.value > u128::from(u64::MAX) {
                set_errno_value(ERANGE);
                return u64::MAX;
            }
            let magnitude = integer.value as u64;
            if integer.negative {
                magnitude.wrapping_neg()
            } else {
                magnitude
            }
        }
        None => {
            unsafe { store_end_wide(endptr, text) };
            0
        }
    }
}

/// `int _wtoi(const wchar_t *text)`: `(int)wcstol(text, NULL, 10)`,
/// clamped to `int` on overflow.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn _wtoi(text: *const u16) -> c_int {
    let mut cursor = text;
    match unsafe { parse_integer_wide(&mut cursor, 10) } {
        Some(integer) => {
            let signed = if integer.negative {
                -(integer.value as i128)
            } else {
                integer.value as i128
            };
            if integer.overflow {
                set_errno_value(ERANGE);
            }
            signed.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as c_int
        }
        None => 0,
    }
}

/// `size_t wcstombs(char *destination, const wchar_t *source, size_t
/// count)`: converts the wide string to the C locale's multibyte encoding
/// (UTF-8 here). A null destination asks for the length; a buffer too small
/// for the converted characters fails with `EILSEQ` and `(size_t)-1`.
///
/// # Safety
/// `destination` must hold `count` bytes when `count` is not zero.
pub unsafe extern "win64" fn wcstombs(
    destination: *mut c_char,
    source: *const u16,
    count: usize,
) -> usize {
    if source.is_null() {
        set_errno_value(22);
        return usize::MAX;
    }
    let mut units = Vec::new();
    let mut at = 0usize;
    while at < MAX_WIDE {
        let unit = unsafe { *source.add(at) };
        if unit == 0 {
            break;
        }
        units.push(unit);
        at += 1;
    }
    let Ok(text) = String::from_utf16(&units) else {
        // An unpaired surrogate is not a character in the C locale.
        set_errno_value(42);
        return usize::MAX;
    };
    let bytes = text.as_bytes();
    if destination.is_null() {
        return bytes.len();
    }
    if bytes.len() > count {
        set_errno_value(42);
        return usize::MAX;
    }
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), destination.cast::<u8>(), bytes.len()) };
    if bytes.len() < count {
        unsafe { *destination.add(bytes.len()) = 0 };
    }
    bytes.len()
}
