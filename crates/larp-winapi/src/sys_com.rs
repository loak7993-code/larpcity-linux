//! COM basics, GUIDs and code-page conversions, natively on Linux.
//!
//! The title only needs the apartment, GUID and string corners of COM: the
//! apartment calls succeed and do nothing (there is no OLE runtime here),
//! `CoCreateInstance` reports `E_NOINTERFACE` for every class (none is
//! registered), and GUID formatting/creation are the RFC 4122 v4 forms.

#![allow(non_camel_case_types, non_upper_case_globals)]

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::sys_extra_common::{ERROR_INSUFFICIENT_BUFFER, ERROR_NO_UNICODE_TRANSLATION, S_OK};
use crate::Win32::Foundation::SetLastError;
use crate::core::GUID;

/// `E_NOINTERFACE`.
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
/// `E_INVALIDARG`.
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
/// `MB_ERR_INVALID_CHARS`.
const MB_ERR_INVALID_CHARS: u32 = 0x8;
/// `WC_ERR_INVALID_CHARS`.
const WC_ERR_INVALID_CHARS: u32 = 0x80;

// =====================================================================
// Apartments and activation
// =====================================================================

pub unsafe extern "win64" fn CoInitializeEx(_reserved: *mut c_void, _flags: u32) -> i32 {
    S_OK
}

pub extern "win64" fn CoUninitialize() {}

pub unsafe extern "win64" fn CoCreateInstance(
    _class: *const GUID,
    _outer: *mut c_void,
    _context: u32,
    _interface: *const GUID,
    object: *mut *mut c_void,
) -> i32 {
    if !object.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *object = core::ptr::null_mut() };
    }
    E_NOINTERFACE
}

// =====================================================================
// GUIDs
// =====================================================================

fn random_bytes() -> [u8; 16] {
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        if file.read_exact(&mut bytes).is_ok() {
            return bytes;
        }
    }
    // Fall back to a splitmix64 stream seeded by the clock and a counter.
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut state = COUNTER.fetch_add(1, Ordering::Relaxed)
        ^ std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
    for chunk in bytes.chunks_mut(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes()[..chunk.len()]);
    }
    bytes
}

pub unsafe extern "win64" fn CoCreateGuid(guid: *mut GUID) -> i32 {
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let mut bytes = random_bytes();
    // RFC 4122 version 4, variant 1.
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    let value = u128::from_be_bytes(bytes);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { guid.write(GUID::from_u128(value)) };
    S_OK
}

/// `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}` (including the NUL): 39 units.
pub unsafe extern "win64" fn StringFromGUID2(
    guid: *const GUID,
    buffer: *mut u16,
    capacity: i32,
) -> i32 {
    if guid.is_null() {
        return 0;
    }
    // SAFETY: the caller's GUID.
    let value = unsafe { *guid };
    let text = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        value.data1,
        value.data2,
        value.data3,
        value.data4[0],
        value.data4[1],
        value.data4[2],
        value.data4[3],
        value.data4[4],
        value.data4[5],
        value.data4[6],
        value.data4[7],
    );
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = units.len() as i32 + 1;
    if capacity < needed || buffer.is_null() {
        return 0;
    }
    // SAFETY: the caller promised `capacity` units (checked above).
    unsafe {
        core::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        buffer.add(units.len()).write(0);
    }
    needed
}

// =====================================================================
// Task memory
// =====================================================================

fn task_allocations() -> &'static Mutex<HashSet<usize>> {
    static ALLOCATIONS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    ALLOCATIONS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// `CoTaskMemAlloc`: the C library's allocator, tracked so a free cannot
/// touch a pointer that did not come from here.
pub unsafe extern "win64" fn CoTaskMemAlloc(size: usize) -> *mut c_void {
    if size == 0 {
        return core::ptr::null_mut();
    }
    // SAFETY: a plain allocation of `size` bytes.
    let pointer = unsafe { libc::malloc(size) };
    if pointer.is_null() {
        return core::ptr::null_mut();
    }
    task_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(pointer as usize);
    pointer
}

pub unsafe extern "win64" fn CoTaskMemRealloc(pointer: *mut c_void, size: usize) -> *mut c_void {
    if pointer.is_null() {
        return unsafe { CoTaskMemAlloc(size) };
    }
    {
        let mut allocations = task_allocations()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !allocations.remove(&(pointer as usize)) {
            // Not ours: Windows would free it as a task allocation, but this
            // pointer's provenance is unknown, so it is left untouched.
            return core::ptr::null_mut();
        }
        allocations.insert(pointer as usize);
    }
    // SAFETY: `pointer` came from `CoTaskMemAlloc`/`CoTaskMemRealloc`.
    let resized = unsafe { libc::realloc(pointer, size) };
    let mut allocations = task_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    allocations.remove(&(pointer as usize));
    if resized.is_null() {
        // realloc kept the old block; forget the registry entry rather than
        // free a pointer the caller may still hold.
        return core::ptr::null_mut();
    }
    allocations.insert(resized as usize);
    resized
}

pub unsafe extern "win64" fn CoTaskMemFree(pointer: *mut c_void) {
    if pointer.is_null() {
        return;
    }
    let ours = task_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .remove(&(pointer as usize));
    if ours {
        // SAFETY: the pointer came from `CoTaskMemAlloc` and is not used after.
        unsafe { libc::free(pointer) };
    }
}

// =====================================================================
// PROPVARIANT
// =====================================================================

/// `PROPVARIANT` (24 bytes on x64).
#[repr(C)]
struct PropVariant {
    vt: u16,
    reserved1: u16,
    reserved2: u16,
    reserved3: u16,
    data: [u8; 16],
}

/// `VT_EMPTY`.
const VT_EMPTY: u16 = 0;
/// `VT_BSTR`.
const VT_BSTR: u16 = 8;
/// `VT_LPSTR`.
const VT_LPSTR: u16 = 30;
/// `VT_LPWSTR`.
const VT_LPWSTR: u16 = 31;

pub unsafe extern "win64" fn PropVariantClear(variant: *mut c_void) -> i32 {
    if variant.is_null() {
        return E_INVALIDARG;
    }
    let variant = variant.cast::<PropVariant>();
    // SAFETY: the caller's PROPVARIANT.
    let (vt, pointer) = unsafe {
        let vt = (*variant).vt;
        let data = (*variant).data;
        let pointer = u64::from_le_bytes(data[..8].try_into().unwrap_or([0; 8]));
        (vt, pointer as usize as *mut c_void)
    };
    match vt {
        VT_LPWSTR | VT_LPSTR | VT_BSTR if !pointer.is_null() => {
            // SAFETY: a task allocation (freed only if it is one of ours).
            unsafe { CoTaskMemFree(pointer) };
        }
        _ => {}
    }
    // SAFETY: the caller's structure; zero it, as a cleared variant.
    unsafe {
        std::ptr::write_bytes(variant, 0, 1);
        (*variant).vt = VT_EMPTY;
    }
    S_OK
}

// =====================================================================
// Code-page conversions and string comparison
// =====================================================================

fn decode(bytes: &[u8], flags: u32) -> Result<String, ()> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(text.to_owned()),
        Err(_) if flags & (MB_ERR_INVALID_CHARS | WC_ERR_INVALID_CHARS) != 0 => Err(()),
        Err(_) => Ok(String::from_utf8_lossy(bytes).into_owned()),
    }
}

pub unsafe extern "win64" fn MultiByteToWideChar(
    codepage: u32,
    flags: u32,
    input: *const u8,
    input_length: i32,
    output: *mut u16,
    output_length: i32,
) -> i32 {
    let _ = codepage; // CP_ACP and CP_UTF8 both read as UTF-8 here.
    if input.is_null() {
        return 0;
    }
    // `-1` means the input is NUL-terminated and the terminator is part of
    // the transfer: the count includes it and the output buffer gets it.
    let (bytes, terminated) = if input_length < 0 {
        // SAFETY: a NUL-terminated string by the contract.
        (unsafe { std::ffi::CStr::from_ptr(input.cast()) }.to_bytes(), true)
    } else {
        // SAFETY: `input_length` readable bytes by the contract.
        (unsafe { core::slice::from_raw_parts(input, input_length as usize) }, false)
    };
    let Ok(text) = decode(bytes, flags) else {
        SetLastError(ERROR_NO_UNICODE_TRANSLATION);
        return 0;
    };
    let mut units: Vec<u16> = text.encode_utf16().collect();
    if terminated {
        units.push(0);
    }
    if output_length == 0 {
        return units.len() as i32;
    }
    if output.is_null() || units.len() > output_length as usize {
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the caller promised `output_length` units (checked above).
    unsafe { core::ptr::copy_nonoverlapping(units.as_ptr(), output, units.len()) };
    units.len() as i32
}

pub unsafe extern "win64" fn WideCharToMultiByte(
    codepage: u32,
    flags: u32,
    input: *const u16,
    input_length: i32,
    output: *mut u8,
    output_length: i32,
    _default_char: *const u8,
    _used_default: *mut i32,
) -> i32 {
    let _ = codepage;
    if input.is_null() {
        return 0;
    }
    // `-1` means the input is NUL-terminated and the terminator is part of
    // the transfer: the count includes it and the output buffer gets it.
    let (units, terminated): (&[u16], bool) = if input_length < 0 {
        let mut len = 0usize;
        // SAFETY: a NUL-terminated string by the contract.
        while unsafe { *input.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: `len` units precede the NUL.
        (unsafe { core::slice::from_raw_parts(input, len) }, true)
    } else {
        // SAFETY: `input_length` readable units by the contract.
        (unsafe { core::slice::from_raw_parts(input, input_length as usize) }, false)
    };
    let text = String::from_utf16_lossy(units);
    if flags & WC_ERR_INVALID_CHARS != 0 && String::from_utf16(units).is_err() {
        SetLastError(ERROR_NO_UNICODE_TRANSLATION);
        return 0;
    }
    let mut bytes = text.into_bytes();
    if terminated {
        bytes.push(0);
    }
    if output_length == 0 {
        return bytes.len() as i32;
    }
    if output.is_null() || bytes.len() > output_length as usize {
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: the caller promised `output_length` bytes (checked above).
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), output, bytes.len()) };
    bytes.len() as i32
}

pub unsafe extern "win64" fn lstrcmpW(left: *const u16, right: *const u16) -> i32 {
    let text = |pointer: *const u16| -> Vec<u16> {
        if pointer.is_null() {
            return Vec::new();
        }
        let mut len = 0usize;
        // SAFETY: a NUL-terminated string by the contract.
        while len < 65_536 && unsafe { *pointer.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: `len` units precede the NUL.
        unsafe { core::slice::from_raw_parts(pointer, len) }.to_vec()
    };
    match text(left).cmp(&text(right)) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

pub unsafe extern "win64" fn lstrcmpiW(left: *const u16, right: *const u16) -> i32 {
    let text = |pointer: *const u16| -> String {
        if pointer.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        // SAFETY: a NUL-terminated string by the contract.
        while len < 65_536 && unsafe { *pointer.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: `len` units precede the NUL.
        String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(pointer, len) })
    };
    let left = text(left).to_lowercase();
    let right = text(right).to_lowercase();
    match left.cmp(&right) {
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
        "CoInitializeEx" => CoInitializeEx,
        "CoUninitialize" => CoUninitialize,
        "CoCreateInstance" => CoCreateInstance,
        "CoCreateGuid" => CoCreateGuid,
        "StringFromGUID2" => StringFromGUID2,
        "CoTaskMemAlloc" => CoTaskMemAlloc,
        "CoTaskMemRealloc" => CoTaskMemRealloc,
        "CoTaskMemFree" => CoTaskMemFree,
        "PropVariantClear" => PropVariantClear,
        "MultiByteToWideChar" => MultiByteToWideChar,
        "WideCharToMultiByte" => WideCharToMultiByte,
        "lstrcmpW" => lstrcmpW,
        "lstrcmpiW" => lstrcmpiW,
    )
}
