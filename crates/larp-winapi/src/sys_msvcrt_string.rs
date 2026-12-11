//! The C runtime's narrow-string, wide-string and character-class exports.
//!
//! Every function is the UCRT signature called with the Win64 ABI, implemented
//! over raw pointers the way the C library is: no allocation, no panics, and
//! C's answer for every input (a NUL terminator is assumed, as in C).
//!
//! The `_s` variants follow UCRT: on an invalid argument they return
//! `EINVAL` (22), on truncation `ERANGE` (34), and leave the destination
//! NUL-terminated when they can. They do not call the invalid-parameter
//! handler (the default handler ends the process; a title that passes a bad
//! buffer is better served by a documented error).
//!
//! Case folding is ASCII, which is the C locale; `_wcsicoll`/`wcscoll` are
//! code-unit order, not a collation database.

#![allow(non_camel_case_types)]

use core::cell::Cell;
use core::ffi::{c_char, c_int};

/// `errno_t` values the string functions answer with.
pub(crate) const EINVAL: c_int = 22;
pub(crate) const ERANGE: c_int = 34;

/// A hard bound on any scan, so a missing NUL cannot walk off into unmapped
/// memory forever (Win32 limits strings to 32K units; UTF-8 makes the narrow
/// bound larger).
const MAX_LEN: usize = 1 << 20;

/// The length of the NUL-terminated narrow string at `text` (0 for null).
///
/// # Safety
/// `text`, when not null, must point at a NUL-terminated string.
pub(crate) unsafe fn narrow_len(text: *const c_char) -> usize {
    if text.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while len < MAX_LEN && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    len
}

/// The length of the NUL-terminated UTF-16 string at `text` (0 for null).
///
/// # Safety
/// `text`, when not null, must point at a NUL-terminated wide string.
pub(crate) unsafe fn wide_len(text: *const u16) -> usize {
    if text.is_null() {
        return 0;
    }
    let mut len = 0usize;
    while len < MAX_LEN && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    len
}

/// Up to `max` bytes of the NUL-terminated string at `text`, as a `Vec`
/// (without the NUL). Null gives `None`; the vector stops at the NUL.
///
/// # Safety
/// `text`, when not null, must point at a string readable for up to `max`
/// bytes or up to its NUL, whichever comes first.
pub(crate) unsafe fn narrow_bytes(text: *const c_char, max: usize) -> Option<Vec<u8>> {
    if text.is_null() {
        return None;
    }
    let mut bytes = Vec::with_capacity(max.min(64));
    for index in 0..max {
        let byte = unsafe { *text.add(index) };
        if byte == 0 {
            break;
        }
        bytes.push(byte as u8);
    }
    Some(bytes)
}

#[inline]
fn ascii_lower(byte: u8) -> u8 {
    byte.to_ascii_lowercase()
}

// =====================================================================
// Narrow strings
// =====================================================================

/// `size_t strlen(const char *)`.
///
/// # Safety
/// `text` must point at a NUL-terminated string.
pub unsafe extern "win64" fn strlen(text: *const c_char) -> usize {
    unsafe { narrow_len(text) }
}

/// `char *strcpy(char *destination, const char *source)`.
///
/// # Safety
/// `destination` must hold `strlen(source) + 1` bytes and the two must not
/// overlap.
pub unsafe extern "win64" fn strcpy(
    destination: *mut c_char,
    source: *const c_char,
) -> *mut c_char {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut index = 0usize;
    loop {
        let byte = unsafe { *source.add(index) };
        unsafe { *destination.add(index) = byte };
        if byte == 0 {
            return destination;
        }
        index += 1;
    }
}

/// `char *strncpy(char *destination, const char *source, size_t count)`.
///
/// # Safety
/// `destination` must hold `count` bytes.
pub unsafe extern "win64" fn strncpy(
    destination: *mut c_char,
    source: *const c_char,
    count: usize,
) -> *mut c_char {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut index = 0usize;
    while index < count {
        let byte = unsafe { *source.add(index) };
        unsafe { *destination.add(index) = byte };
        if byte == 0 {
            // C pads the rest of the field with NULs.
            for rest in index + 1..count {
                unsafe { *destination.add(rest) = 0 };
            }
            return destination;
        }
        index += 1;
    }
    destination
}

/// `char *strcat(char *destination, const char *source)`.
///
/// # Safety
/// `destination` must hold `strlen(destination) + strlen(source) + 1` bytes.
pub unsafe extern "win64" fn strcat(
    destination: *mut c_char,
    source: *const c_char,
) -> *mut c_char {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut at = unsafe { narrow_len(destination) };
    let mut index = 0usize;
    loop {
        let byte = unsafe { *source.add(index) };
        unsafe { *destination.add(at) = byte };
        if byte == 0 {
            return destination;
        }
        at += 1;
        index += 1;
    }
}

/// `char *strncat(char *destination, const char *source, size_t count)`.
///
/// # Safety
/// `destination` must have room for `strlen(destination) + count + 1` bytes.
pub unsafe extern "win64" fn strncat(
    destination: *mut c_char,
    source: *const c_char,
    count: usize,
) -> *mut c_char {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut at = unsafe { narrow_len(destination) };
    let mut index = 0usize;
    while index < count {
        let byte = unsafe { *source.add(index) };
        if byte == 0 {
            break;
        }
        unsafe { *destination.add(at) = byte };
        at += 1;
        index += 1;
    }
    unsafe { *destination.add(at) = 0 };
    destination
}

/// `int strcmp(const char *left, const char *right)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn strcmp(left: *const c_char, right: *const c_char) -> c_int {
    if left.is_null() || right.is_null() {
        return 0;
    }
    let mut index = 0usize;
    loop {
        let a = unsafe { *left.add(index) } as u8;
        let b = unsafe { *right.add(index) } as u8;
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
        if index >= MAX_LEN {
            return 0;
        }
    }
}

/// `int strncmp(const char *left, const char *right, size_t count)`.
///
/// # Safety
/// Both arguments must point at strings readable for `count` bytes.
pub unsafe extern "win64" fn strncmp(
    left: *const c_char,
    right: *const c_char,
    count: usize,
) -> c_int {
    if left.is_null() || right.is_null() || count == 0 {
        return 0;
    }
    let mut index = 0usize;
    while index < count {
        let a = unsafe { *left.add(index) } as u8;
        let b = unsafe { *right.add(index) } as u8;
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
    }
    0
}

/// `int _stricmp(const char *left, const char *right)`: ASCII case-blind.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn _stricmp(left: *const c_char, right: *const c_char) -> c_int {
    if left.is_null() || right.is_null() {
        return 0;
    }
    let mut index = 0usize;
    loop {
        let a = ascii_lower(unsafe { *left.add(index) } as u8);
        let b = ascii_lower(unsafe { *right.add(index) } as u8);
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
        if index >= MAX_LEN {
            return 0;
        }
    }
}

/// `stricmp`, the historical spelling some code links against.
///
/// # Safety
/// As [`_stricmp`].
pub unsafe extern "win64" fn stricmp(left: *const c_char, right: *const c_char) -> c_int {
    unsafe { _stricmp(left, right) }
}

/// `int _strnicmp(const char *left, const char *right, size_t count)`.
///
/// # Safety
/// Both arguments must point at strings readable for `count` bytes.
pub unsafe extern "win64" fn _strnicmp(
    left: *const c_char,
    right: *const c_char,
    count: usize,
) -> c_int {
    if left.is_null() || right.is_null() || count == 0 {
        return 0;
    }
    let mut index = 0usize;
    while index < count {
        let a = ascii_lower(unsafe { *left.add(index) } as u8);
        let b = ascii_lower(unsafe { *right.add(index) } as u8);
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
    }
    0
}

/// `char *strchr(const char *text, int character)`.
///
/// # Safety
/// `text` must point at a NUL-terminated string.
pub unsafe extern "win64" fn strchr(text: *const c_char, character: c_int) -> *mut c_char {
    if text.is_null() {
        return core::ptr::null_mut();
    }
    let needle = character as u8;
    let mut index = 0usize;
    loop {
        let byte = unsafe { *text.add(index) } as u8;
        if byte == needle {
            return (unsafe { text.add(index) }) as *mut c_char;
        }
        if byte == 0 {
            return core::ptr::null_mut();
        }
        index += 1;
        if index >= MAX_LEN {
            return core::ptr::null_mut();
        }
    }
}

/// `char *strrchr(const char *text, int character)`.
///
/// # Safety
/// `text` must point at a NUL-terminated string.
pub unsafe extern "win64" fn strrchr(text: *const c_char, character: c_int) -> *mut c_char {
    if text.is_null() {
        return core::ptr::null_mut();
    }
    let needle = character as u8;
    let mut found = core::ptr::null_mut();
    let mut index = 0usize;
    loop {
        let byte = unsafe { *text.add(index) } as u8;
        if byte == needle {
            found = (unsafe { text.add(index) }) as *mut c_char;
        }
        if byte == 0 {
            return found;
        }
        index += 1;
        if index >= MAX_LEN {
            return found;
        }
    }
}

/// `char *strstr(const char *text, const char *needle)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn strstr(text: *const c_char, needle: *const c_char) -> *mut c_char {
    if text.is_null() || needle.is_null() {
        return core::ptr::null_mut();
    }
    let needle_len = unsafe { narrow_len(needle) };
    if needle_len == 0 {
        return text as *mut c_char;
    }
    let text_len = unsafe { narrow_len(text) };
    if needle_len > text_len {
        return core::ptr::null_mut();
    }
    for start in 0..=text_len - needle_len {
        let mut matches = true;
        for offset in 0..needle_len {
            if unsafe { *text.add(start + offset) } != unsafe { *needle.add(offset) } {
                matches = false;
                break;
            }
        }
        if matches {
            return (unsafe { text.add(start) }) as *mut c_char;
        }
    }
    core::ptr::null_mut()
}

/// `size_t strcspn(const char *text, const char *reject)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn strcspn(text: *const c_char, reject: *const c_char) -> usize {
    if text.is_null() || reject.is_null() {
        return 0;
    }
    let reject_len = unsafe { narrow_len(reject) };
    let mut index = 0usize;
    loop {
        let byte = unsafe { *text.add(index) } as u8;
        if byte == 0 {
            return index;
        }
        for candidate in 0..reject_len {
            if unsafe { *reject.add(candidate) } as u8 == byte {
                return index;
            }
        }
        index += 1;
        if index >= MAX_LEN {
            return index;
        }
    }
}

/// `size_t strspn(const char *text, const char *accept)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn strspn(text: *const c_char, accept: *const c_char) -> usize {
    if text.is_null() || accept.is_null() {
        return 0;
    }
    let accept_len = unsafe { narrow_len(accept) };
    let mut index = 0usize;
    loop {
        let byte = unsafe { *text.add(index) } as u8;
        if byte == 0 {
            return index;
        }
        let mut member = false;
        for candidate in 0..accept_len {
            if unsafe { *accept.add(candidate) } as u8 == byte {
                member = true;
                break;
            }
        }
        if !member {
            return index;
        }
        index += 1;
        if index >= MAX_LEN {
            return index;
        }
    }
}

/// `char *strpbrk(const char *text, const char *accept)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated strings.
pub unsafe extern "win64" fn strpbrk(text: *const c_char, accept: *const c_char) -> *mut c_char {
    if text.is_null() || accept.is_null() {
        return core::ptr::null_mut();
    }
    let offset = unsafe { strcspn(text, accept) };
    if unsafe { *text.add(offset) } == 0 {
        core::ptr::null_mut()
    } else {
        (unsafe { text.add(offset) }) as *mut c_char
    }
}

/// `char *strdup(const char *text)`: malloc'd copy, or null when out of
/// memory (UCRT's `_strdup`; the name some code imports).
///
/// # Safety
/// `text` must point at a NUL-terminated string.
pub unsafe extern "win64" fn strdup(text: *const c_char) -> *mut c_char {
    if text.is_null() {
        return core::ptr::null_mut();
    }
    let len = unsafe { narrow_len(text) };
    let memory = (unsafe { crate::sys_msvcrt::crt_malloc(len + 1) }) as *mut c_char;
    if memory.is_null() {
        return core::ptr::null_mut();
    }
    unsafe { core::ptr::copy_nonoverlapping(text, memory, len) };
    unsafe { *memory.add(len) = 0 };
    memory
}

fn is_delimiter(byte: u8, delimiters: *const c_char) -> bool {
    if delimiters.is_null() {
        return false;
    }
    let mut index = 0usize;
    while index < MAX_LEN {
        let candidate = unsafe { *delimiters.add(index) } as u8;
        if candidate == 0 {
            return false;
        }
        if candidate == byte {
            return true;
        }
        index += 1;
    }
    false
}

thread_local! {
    /// What `strtok` left to continue from on this thread.
    static STRTOK_CURSOR: Cell<*mut c_char> = const { Cell::new(core::ptr::null_mut()) };
}

/// `char *strtok(char *string, const char *delimiters)`.
///
/// # Safety
/// The delimiter string must be NUL-terminated; `string` may be null after
/// the first call.
pub unsafe extern "win64" fn strtok(string: *mut c_char, delimiters: *const c_char) -> *mut c_char {
    STRTOK_CURSOR.with(|cell| unsafe {
        let mut cursor = if string.is_null() { cell.get() } else { string };
        if cursor.is_null() {
            return core::ptr::null_mut();
        }
        while *cursor != 0 && is_delimiter(*cursor as u8, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            cell.set(core::ptr::null_mut());
            return core::ptr::null_mut();
        }
        let token = cursor;
        while *cursor != 0 && !is_delimiter(*cursor as u8, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            cell.set(core::ptr::null_mut());
        } else {
            *cursor = 0;
            cell.set(cursor.add(1));
        }
        token
    })
}

/// `char *strtok_s(char *string, const char *delimiters, char **context)`.
///
/// # Safety
/// `context` must point at a writable `char *`; the delimiter string must be
/// NUL-terminated.
pub unsafe extern "win64" fn strtok_s(
    string: *mut c_char,
    delimiters: *const c_char,
    context: *mut *mut c_char,
) -> *mut c_char {
    if context.is_null() {
        return core::ptr::null_mut();
    }
    unsafe {
        let mut cursor = if string.is_null() { *context } else { string };
        if cursor.is_null() {
            return core::ptr::null_mut();
        }
        while *cursor != 0 && is_delimiter(*cursor as u8, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            *context = core::ptr::null_mut();
            return core::ptr::null_mut();
        }
        let token = cursor;
        while *cursor != 0 && !is_delimiter(*cursor as u8, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            *context = core::ptr::null_mut();
        } else {
            *cursor = 0;
            *context = cursor.add(1);
        }
        token
    }
}

// =====================================================================
// The `_s` (secure) narrow variants
// =====================================================================

/// `errno_t strcpy_s(char *destination, size_t size, const char *source)`.
///
/// # Safety
/// `destination` must be writable for `size` bytes.
pub unsafe extern "win64" fn strcpy_s(
    destination: *mut c_char,
    size: usize,
    source: *const c_char,
) -> c_int {
    if destination.is_null() {
        return EINVAL;
    }
    if size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let source_len = unsafe { narrow_len(source) };
    if source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination, source_len) };
    unsafe { *destination.add(source_len) = 0 };
    0
}

/// `errno_t strncpy_s(char *destination, size_t size, const char *source, size_t count)`.
///
/// # Safety
/// `destination` must be writable for `size` bytes.
pub unsafe extern "win64" fn strncpy_s(
    destination: *mut c_char,
    size: usize,
    source: *const c_char,
    count: usize,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return if count == 0 { 0 } else { EINVAL };
    }
    // UCRT's `_TRUNCATE` is `(size_t)-1`: copy what fits and succeed.
    let truncate = count == usize::MAX;
    let limit = if truncate { size - 1 } else { count };
    let source_len = unsafe { narrow_len(source) }.min(limit);
    if !truncate && source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination, source_len) };
    unsafe { *destination.add(source_len) = 0 };
    0
}

/// `errno_t strcat_s(char *destination, size_t size, const char *source)`.
///
/// # Safety
/// `destination` must be writable for `size` bytes.
pub unsafe extern "win64" fn strcat_s(
    destination: *mut c_char,
    size: usize,
    source: *const c_char,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let used = unsafe { narrow_len(destination) };
    if used >= size {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let source_len = unsafe { narrow_len(source) };
    if used + source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination.add(used), source_len) };
    unsafe { *destination.add(used + source_len) = 0 };
    0
}

/// `errno_t strncat_s(char *destination, size_t size, const char *source, size_t count)`.
///
/// # Safety
/// `destination` must be writable for `size` bytes.
pub unsafe extern "win64" fn strncat_s(
    destination: *mut c_char,
    size: usize,
    source: *const c_char,
    count: usize,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let used = unsafe { narrow_len(destination) };
    if used >= size {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let truncate = count == usize::MAX;
    let room = size - used;
    let source_len = unsafe { narrow_len(source) };
    let copy = source_len.min(count);
    if !truncate && copy >= room {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    let copy = copy.min(room - 1);
    unsafe { core::ptr::copy_nonoverlapping(source, destination.add(used), copy) };
    unsafe { *destination.add(used + copy) = 0 };
    0
}

// =====================================================================
// Character classification and case conversion (C locale)
// =====================================================================

/// The classification UCRT's `isdigit` and friends answer with.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isdigit(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_digit())
}

/// `int isalpha(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isalpha(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_alphabetic())
}

/// `int isalnum(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isalnum(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_alphanumeric())
}

/// `int isspace(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isspace(character: c_int) -> c_int {
    let space = matches!(character, 0x09..=0x0d | 0x20);
    c_int::from(space)
}

/// `int islower(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn islower(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_lowercase())
}

/// `int isupper(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isupper(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_uppercase())
}

/// `int isxdigit(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isxdigit(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_hexdigit())
}

/// `int isprint(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn isprint(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_graphic())
}

/// `int ispunct(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn ispunct(character: c_int) -> c_int {
    c_int::from((0..=255).contains(&character) && (character as u8).is_ascii_punctuation())
}

/// `int tolower(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn tolower(character: c_int) -> c_int {
    if (0..=255).contains(&character) {
        c_int::from((character as u8).to_ascii_lowercase())
    } else {
        character
    }
}

/// `int toupper(int)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn toupper(character: c_int) -> c_int {
    if (0..=255).contains(&character) {
        c_int::from((character as u8).to_ascii_uppercase())
    } else {
        character
    }
}

// =====================================================================
// Wide strings
// =====================================================================

/// `size_t wcslen(const wchar_t *)`.
///
/// # Safety
/// `text` must point at a NUL-terminated wide string.
pub unsafe extern "win64" fn wcslen(text: *const u16) -> usize {
    unsafe { wide_len(text) }
}

/// `wchar_t *wcscpy(wchar_t *destination, const wchar_t *source)`.
///
/// # Safety
/// `destination` must hold `wcslen(source) + 1` units.
pub unsafe extern "win64" fn wcscpy(destination: *mut u16, source: *const u16) -> *mut u16 {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut index = 0usize;
    loop {
        let unit = unsafe { *source.add(index) };
        unsafe { *destination.add(index) = unit };
        if unit == 0 {
            return destination;
        }
        index += 1;
    }
}

/// `wchar_t *wcsncpy(wchar_t *destination, const wchar_t *source, size_t count)`.
///
/// # Safety
/// `destination` must hold `count` units.
pub unsafe extern "win64" fn wcsncpy(
    destination: *mut u16,
    source: *const u16,
    count: usize,
) -> *mut u16 {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut index = 0usize;
    while index < count {
        let unit = unsafe { *source.add(index) };
        unsafe { *destination.add(index) = unit };
        if unit == 0 {
            for rest in index + 1..count {
                unsafe { *destination.add(rest) = 0 };
            }
            return destination;
        }
        index += 1;
    }
    destination
}

/// `wchar_t *wcscat(wchar_t *destination, const wchar_t *source)`.
///
/// # Safety
/// `destination` must have room for `wcslen(destination) + wcslen(source) + 1`.
pub unsafe extern "win64" fn wcscat(destination: *mut u16, source: *const u16) -> *mut u16 {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut at = unsafe { wide_len(destination) };
    let mut index = 0usize;
    loop {
        let unit = unsafe { *source.add(index) };
        unsafe { *destination.add(at) = unit };
        if unit == 0 {
            return destination;
        }
        at += 1;
        index += 1;
    }
}

/// `wchar_t *wcsncat(wchar_t *destination, const wchar_t *source, size_t count)`.
///
/// # Safety
/// `destination` must have room for `wcslen(destination) + count + 1`.
pub unsafe extern "win64" fn wcsncat(
    destination: *mut u16,
    source: *const u16,
    count: usize,
) -> *mut u16 {
    if destination.is_null() || source.is_null() {
        return destination;
    }
    let mut at = unsafe { wide_len(destination) };
    let mut index = 0usize;
    while index < count {
        let unit = unsafe { *source.add(index) };
        if unit == 0 {
            break;
        }
        unsafe { *destination.add(at) = unit };
        at += 1;
        index += 1;
    }
    unsafe { *destination.add(at) = 0 };
    destination
}

/// `int wcscmp(const wchar_t *left, const wchar_t *right)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated wide strings.
pub unsafe extern "win64" fn wcscmp(left: *const u16, right: *const u16) -> c_int {
    if left.is_null() || right.is_null() {
        return 0;
    }
    let mut index = 0usize;
    loop {
        let a = unsafe { *left.add(index) };
        let b = unsafe { *right.add(index) };
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
        if index >= MAX_LEN {
            return 0;
        }
    }
}

/// `int wcsncmp(const wchar_t *left, const wchar_t *right, size_t count)`.
///
/// # Safety
/// Both arguments must point at strings readable for `count` units.
pub unsafe extern "win64" fn wcsncmp(left: *const u16, right: *const u16, count: usize) -> c_int {
    if left.is_null() || right.is_null() || count == 0 {
        return 0;
    }
    let mut index = 0usize;
    while index < count {
        let a = unsafe { *left.add(index) };
        let b = unsafe { *right.add(index) };
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
    }
    0
}

#[inline]
fn wide_lower(unit: u16) -> u16 {
    // ASCII case folding; UCRT's default C locale does the same.
    if (0x41..=0x5a).contains(&unit) {
        unit + 0x20
    } else {
        unit
    }
}

/// `int _wcsicmp(const wchar_t *left, const wchar_t *right)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated wide strings.
pub unsafe extern "win64" fn _wcsicmp(left: *const u16, right: *const u16) -> c_int {
    if left.is_null() || right.is_null() {
        return 0;
    }
    let mut index = 0usize;
    loop {
        let a = wide_lower(unsafe { *left.add(index) });
        let b = wide_lower(unsafe { *right.add(index) });
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
        if index >= MAX_LEN {
            return 0;
        }
    }
}

/// `int _wcsnicmp(const wchar_t *left, const wchar_t *right, size_t count)`.
///
/// # Safety
/// Both arguments must point at strings readable for `count` units.
pub unsafe extern "win64" fn _wcsnicmp(left: *const u16, right: *const u16, count: usize) -> c_int {
    if left.is_null() || right.is_null() || count == 0 {
        return 0;
    }
    let mut index = 0usize;
    while index < count {
        let a = wide_lower(unsafe { *left.add(index) });
        let b = wide_lower(unsafe { *right.add(index) });
        if a != b || a == 0 {
            return c_int::from(a) - c_int::from(b);
        }
        index += 1;
    }
    0
}

/// `int wcscoll(const wchar_t *left, const wchar_t *right)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated wide strings.
pub unsafe extern "win64" fn wcscoll(left: *const u16, right: *const u16) -> c_int {
    unsafe { wcscmp(left, right) }
}

/// `int _wcsicoll(const wchar_t *left, const wchar_t *right)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated wide strings.
pub unsafe extern "win64" fn _wcsicoll(left: *const u16, right: *const u16) -> c_int {
    unsafe { _wcsicmp(left, right) }
}

/// `wchar_t *wcschr(const wchar_t *text, wchar_t unit)`.
///
/// # Safety
/// `text` must point at a NUL-terminated wide string.
pub unsafe extern "win64" fn wcschr(text: *const u16, unit: u16) -> *mut u16 {
    if text.is_null() {
        return core::ptr::null_mut();
    }
    let mut index = 0usize;
    loop {
        let candidate = unsafe { *text.add(index) };
        if candidate == unit {
            return (unsafe { text.add(index) }) as *mut u16;
        }
        if candidate == 0 {
            return core::ptr::null_mut();
        }
        index += 1;
        if index >= MAX_LEN {
            return core::ptr::null_mut();
        }
    }
}

/// `wchar_t *wcsrchr(const wchar_t *text, wchar_t unit)`.
///
/// # Safety
/// `text` must point at a NUL-terminated wide string.
pub unsafe extern "win64" fn wcsrchr(text: *const u16, unit: u16) -> *mut u16 {
    if text.is_null() {
        return core::ptr::null_mut();
    }
    let mut found = core::ptr::null_mut();
    let mut index = 0usize;
    loop {
        let candidate = unsafe { *text.add(index) };
        if candidate == unit {
            found = (unsafe { text.add(index) }) as *mut u16;
        }
        if candidate == 0 {
            return found;
        }
        index += 1;
        if index >= MAX_LEN {
            return found;
        }
    }
}

/// `wchar_t *wcsstr(const wchar_t *text, const wchar_t *needle)`.
///
/// # Safety
/// Both arguments must point at NUL-terminated wide strings.
pub unsafe extern "win64" fn wcsstr(text: *const u16, needle: *const u16) -> *mut u16 {
    if text.is_null() || needle.is_null() {
        return core::ptr::null_mut();
    }
    let needle_len = unsafe { wide_len(needle) };
    if needle_len == 0 {
        return text as *mut u16;
    }
    let text_len = unsafe { wide_len(text) };
    if needle_len > text_len {
        return core::ptr::null_mut();
    }
    for start in 0..=text_len - needle_len {
        let mut matches = true;
        for offset in 0..needle_len {
            if unsafe { *text.add(start + offset) } != unsafe { *needle.add(offset) } {
                matches = false;
                break;
            }
        }
        if matches {
            return (unsafe { text.add(start) }) as *mut u16;
        }
    }
    core::ptr::null_mut()
}

/// `errno_t wcscat_s(wchar_t *destination, size_t size, const wchar_t *source)`.
///
/// # Safety
/// `destination` must be writable for `size` units.
pub unsafe extern "win64" fn wcscat_s(
    destination: *mut u16,
    size: usize,
    source: *const u16,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let used = unsafe { wide_len(destination) };
    if used >= size {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let source_len = unsafe { wide_len(source) };
    if used + source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination.add(used), source_len) };
    unsafe { *destination.add(used + source_len) = 0 };
    0
}

/// `errno_t wcscpy_s(wchar_t *destination, size_t size, const wchar_t *source)`.
///
/// # Safety
/// `destination` must be writable for `size` units.
pub unsafe extern "win64" fn wcscpy_s(
    destination: *mut u16,
    size: usize,
    source: *const u16,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let source_len = unsafe { wide_len(source) };
    if source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination, source_len) };
    unsafe { *destination.add(source_len) = 0 };
    0
}

/// `errno_t wcsncpy_s(wchar_t *destination, size_t size, const wchar_t *source, size_t count)`.
///
/// # Safety
/// `destination` must be writable for `size` units.
pub unsafe extern "win64" fn wcsncpy_s(
    destination: *mut u16,
    size: usize,
    source: *const u16,
    count: usize,
) -> c_int {
    if destination.is_null() || size == 0 {
        return EINVAL;
    }
    if source.is_null() {
        unsafe { *destination = 0 };
        return EINVAL;
    }
    let truncate = count == usize::MAX;
    let limit = if truncate { size - 1 } else { count };
    let source_len = unsafe { wide_len(source) }.min(limit);
    if !truncate && source_len >= size {
        unsafe { *destination = 0 };
        return ERANGE;
    }
    unsafe { core::ptr::copy_nonoverlapping(source, destination, source_len) };
    unsafe { *destination.add(source_len) = 0 };
    0
}

/// Whether `unit` is one of the wide delimiters.
unsafe fn is_delimiter_wide(unit: u16, delimiters: *const u16) -> bool {
    if delimiters.is_null() {
        return false;
    }
    let mut index = 0usize;
    while index < MAX_LEN {
        let candidate = unsafe { *delimiters.add(index) };
        if candidate == 0 {
            return false;
        }
        if candidate == unit {
            return true;
        }
        index += 1;
    }
    false
}

/// `wchar_t *wcstok_s(wchar_t *string, const wchar_t *delimiters,
/// wchar_t **context)`: the wide form of [`strtok_s`].
///
/// # Safety
/// The strings must be NUL-terminated and `context` writable.
pub unsafe extern "win64" fn wcstok_s(
    string: *mut u16,
    delimiters: *const u16,
    context: *mut *mut u16,
) -> *mut u16 {
    if context.is_null() {
        return core::ptr::null_mut();
    }
    unsafe {
        let mut cursor = if string.is_null() { *context } else { string };
        if cursor.is_null() {
            return core::ptr::null_mut();
        }
        while *cursor != 0 && is_delimiter_wide(*cursor, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            *context = core::ptr::null_mut();
            return core::ptr::null_mut();
        }
        let token = cursor;
        while *cursor != 0 && !is_delimiter_wide(*cursor, delimiters) {
            cursor = cursor.add(1);
        }
        if *cursor == 0 {
            *context = core::ptr::null_mut();
        } else {
            *cursor = 0;
            *context = cursor.add(1);
        }
        token
    }
}
