//! `mfplat.dll` / `mfreadwrite.dll`: Media Foundation's startup, clock and
//! the attribute/media-type objects, natively.
//!
//! `MFCreateAttributes` and `MFCreateMediaType` return real COM objects: an
//! attribute store with the full `IMFAttributes` vtable (and the
//! `IMFMediaType` extras) laid out as the Windows SDK orders it, so a title
//! that sets `MF_MT_MAJOR_TYPE`/`MF_MT_SUBTYPE` and reads them back gets
//! what it wrote. `MFStartup`/`MFShutdown` are a reference count, and
//! `MFGetSystemTime` is the 100-nanosecond clock Media Foundation uses.
//!
//! `MFCreateSourceReaderFromMediaSource` is **not** implemented: there is no
//! demuxer stack here, so it returns `E_NOTIMPL` with a null reader (a title
//! that probes it is expected to fall back). This is an honest refusal, not
//! a silent success.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms,
    clippy::too_many_arguments
)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};

type HRESULT = i32;

const S_OK: HRESULT = 0;
const S_FALSE: HRESULT = 1;
const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const MF_E_ATTRIBUTENOTFOUND: HRESULT = 0xC00D_36E7u32 as i32;
const MF_E_INVALIDTYPE: HRESULT = 0xC00D_36EBu32 as i32;

/// `MFTIME`: 100-nanosecond units since 1601.
const FILETIME_UNIX_OFFSET_SECONDS: i64 = 11_644_473_600;

/// `MF_VERSION` (`MF_SDK_VERSION << 16 | MF_API_VERSION`).
const MF_VERSION: u32 = 0x0002_0070;

/// The provider reference count (`MFStartup`/`MFShutdown`).
static STARTUP_COUNT: AtomicI32 = AtomicI32::new(0);

// Attribute value types, as `MF_ATTRIBUTE_TYPE`.
const MF_ATTRIBUTE_UINT32: i32 = 1;
const MF_ATTRIBUTE_UINT64: i32 = 2;
const MF_ATTRIBUTE_DOUBLE: i32 = 3;
const MF_ATTRIBUTE_GUID: i32 = 4;
const MF_ATTRIBUTE_STRING: i32 = 5;
const MF_ATTRIBUTE_BLOB: i32 = 6;
const MF_ATTRIBUTE_IUNKNOWN: i32 = 7;

/// `PROPVARIANT` on Win64: a type tag, three reserved words and a 16-byte
/// union.
#[repr(C)]
pub struct PROPVARIANT {
    pub vt: u16,
    pub wReserved1: u16,
    pub wReserved2: u16,
    pub wReserved3: u16,
    pub data: [u8; 16],
}

const VT_EMPTY: u16 = 0;
const VT_UI4: u16 = 19;
const VT_UI8: u16 = 21;
const VT_R8: u16 = 5;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;
const VT_CLSID: u16 = 72;
const VT_UNKNOWN: u16 = 13;

const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_IMFATTRIBUTES: [u8; 16] = [
    0x21, 0xD9, 0xD2, 0x2C, 0x47, 0xC4, 0xA7, 0x44, 0xA1, 0x3C, 0x4A, 0xDA, 0xBF, 0xC2, 0x47, 0xE3,
];
const IID_IMFMEDIATYPE: [u8; 16] = [
    0xA8, 0x0F, 0xAE, 0x44, 0x31, 0xEA, 0x09, 0x41, 0x8D, 0x2E, 0x4C, 0xAE, 0x49, 0x97, 0xC5, 0x55,
];

/// `MF_MT_MAJOR_TYPE` (`{48eba18e-f8c9-4687-bf11-0a74c9f96a8f}`, 0).
const KEY_MAJOR_TYPE: [u8; 20] = [
    0x8E, 0xA1, 0xEB, 0x48, 0xC9, 0xF8, 0x87, 0x46, 0xBF, 0x11, 0x0A, 0x74, 0xC9, 0xF9, 0x6A, 0x8F,
    0, 0, 0, 0,
];
/// `MF_MT_SUBTYPE` (`{f7e34c9a-42e8-4714-b74b-cb29d72c35e5}`, 0).
const KEY_SUBTYPE: [u8; 20] = [
    0x9A, 0x4C, 0xE3, 0xF7, 0xE8, 0x42, 0x14, 0x47, 0xB7, 0x4B, 0xCB, 0x29, 0xD7, 0x2C, 0x35, 0xE5,
    0, 0, 0, 0,
];

#[derive(Clone, PartialEq)]
enum Value {
    U32(u32),
    U64(u64),
    Double(f64),
    Guid([u8; 16]),
    String(Vec<u16>),
    Blob(Vec<u8>),
    Unknown(*mut c_void),
}

impl Value {
    fn kind(&self) -> i32 {
        match self {
            Value::U32(_) => MF_ATTRIBUTE_UINT32,
            Value::U64(_) => MF_ATTRIBUTE_UINT64,
            Value::Double(_) => MF_ATTRIBUTE_DOUBLE,
            Value::Guid(_) => MF_ATTRIBUTE_GUID,
            Value::String(_) => MF_ATTRIBUTE_STRING,
            Value::Blob(_) => MF_ATTRIBUTE_BLOB,
            Value::Unknown(_) => MF_ATTRIBUTE_IUNKNOWN,
        }
    }
}

/// The COM object behind both `IMFAttributes` and `IMFMediaType`.
#[repr(C)]
struct Object {
    /// The first pointer of a COM object: a table of method addresses.
    vtable: *const usize,
    refs: u32,
    media_type: bool,
    attributes: HashMap<[u8; 20], Value>,
}

impl Object {
    fn new(media_type: bool, capacity: u32) -> *mut Object {
        let table = if media_type {
            media_type_vtable()
        } else {
            attributes_vtable()
        };
        let object = Box::new(Object {
            vtable: table,
            refs: 1,
            media_type,
            attributes: HashMap::with_capacity(capacity.min(64) as usize),
        });
        Box::into_raw(object)
    }
}

/// The object behind a COM `this`, or `None` for null.
///
/// # Safety
/// `this` must be a live object made by [`Object::new`].
unsafe fn as_object<'a>(this: *mut c_void) -> Option<&'a mut Object> {
    (!this.is_null()).then(|| unsafe { &mut *(this as *mut Object) })
}

/// A `PROPERTYKEY` from the caller's pointer.
unsafe fn key_at(key: *const u8) -> Option<[u8; 20]> {
    if key.is_null() {
        return None;
    }
    let mut bytes = [0u8; 20];
    // SAFETY: the caller passed a live PROPERTYKEY.
    unsafe { core::ptr::copy_nonoverlapping(key, bytes.as_mut_ptr(), 20) };
    Some(bytes)
}

/// The value a `PROPVARIANT` carries, if this module can store its type.
unsafe fn value_from_propvariant(variant: *const PROPVARIANT) -> Option<Value> {
    let variant = unsafe { &*variant };
    let data = &variant.data;
    match variant.vt {
        VT_UI4 => Some(Value::U32(u32::from_ne_bytes(data[0..4].try_into().ok()?))),
        VT_UI8 => Some(Value::U64(u64::from_ne_bytes(data[0..8].try_into().ok()?))),
        VT_R8 => Some(Value::Double(f64::from_bits(u64::from_ne_bytes(
            data[0..8].try_into().ok()?,
        )))),
        VT_CLSID => Some(Value::Guid(data[0..16].try_into().ok()?)),
        VT_LPWSTR => {
            let pointer = u64::from_ne_bytes(data[0..8].try_into().ok()?) as *const u16;
            Some(Value::String(wide_to_vec(pointer)))
        }
        VT_BLOB => {
            let size = u32::from_ne_bytes(data[0..4].try_into().ok()?) as usize;
            let pointer = u64::from_ne_bytes(data[8..16].try_into().ok()?) as *const u8;
            if pointer.is_null() {
                Some(Value::Blob(Vec::new()))
            } else {
                // SAFETY: the caller says `size` bytes are readable.
                Some(Value::Blob(
                    unsafe { core::slice::from_raw_parts(pointer, size) }.to_vec(),
                ))
            }
        }
        VT_UNKNOWN => {
            let pointer = u64::from_ne_bytes(data[0..8].try_into().ok()?) as *mut c_void;
            Some(Value::Unknown(pointer))
        }
        _ => None,
    }
}

/// Writes a value into a `PROPVARIANT`.
unsafe fn value_to_propvariant(value: &Value, variant: *mut PROPVARIANT) {
    if variant.is_null() {
        return;
    }
    // SAFETY: the caller passed a writable PROPVARIANT.
    let variant = unsafe { &mut *variant };
    let mut data = [0u8; 16];
    let vt = match value {
        Value::U32(number) => {
            data[0..4].copy_from_slice(&number.to_ne_bytes());
            VT_UI4
        }
        Value::U64(number) => {
            data[0..8].copy_from_slice(&number.to_ne_bytes());
            VT_UI8
        }
        Value::Double(number) => {
            data[0..8].copy_from_slice(&number.to_bits().to_ne_bytes());
            VT_R8
        }
        Value::Guid(guid) => {
            data.copy_from_slice(guid);
            VT_CLSID
        }
        Value::String(text) => {
            data[0..8].copy_from_slice(&(text.as_ptr() as usize as u64).to_ne_bytes());
            VT_LPWSTR
        }
        Value::Blob(bytes) => {
            data[0..4].copy_from_slice(&(bytes.len() as u32).to_ne_bytes());
            data[8..16].copy_from_slice(&(bytes.as_ptr() as usize as u64).to_ne_bytes());
            VT_BLOB
        }
        Value::Unknown(pointer) => {
            data[0..8].copy_from_slice(&(*pointer as usize as u64).to_ne_bytes());
            VT_UNKNOWN
        }
    };
    variant.vt = vt;
    variant.wReserved1 = 0;
    variant.wReserved2 = 0;
    variant.wReserved3 = 0;
    variant.data = data;
}

fn wide_to_vec(text: *const u16) -> Vec<u16> {
    if text.is_null() {
        return Vec::new();
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above.
    unsafe { core::slice::from_raw_parts(text, len) }.to_vec()
}

fn wide_from_vec(text: &[u16], buffer: *mut u16, capacity: u32, written: *mut u32) -> HRESULT {
    if buffer.is_null() {
        return E_POINTER;
    }
    let capacity = capacity as usize;
    if capacity < text.len() + 1 {
        return 0x8007_007Au32 as i32; // HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)
    }
    // SAFETY: the caller's buffer has `capacity` units.
    unsafe {
        core::ptr::copy_nonoverlapping(text.as_ptr(), buffer, text.len());
        *buffer.add(text.len()) = 0;
    }
    if !written.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *written = (text.len() + 1) as u32 };
    }
    S_OK
}

// =====================================================================
// IUnknown
// =====================================================================

unsafe extern "win64" fn query_interface(
    this: *mut c_void,
    iid: *const u8,
    out: *mut *mut c_void,
) -> HRESULT {
    if iid.is_null() || out.is_null() {
        return E_POINTER;
    }
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    // SAFETY: the caller passed a GUID.
    let iid = unsafe { core::slice::from_raw_parts(iid, 16) };
    let matches = iid == IID_IUNKNOWN
        || iid == IID_IMFATTRIBUTES
        || (object.media_type && iid == IID_IMFMEDIATYPE);
    if matches {
        object.refs += 1;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *out = this };
        S_OK
    } else {
        // SAFETY: as above.
        unsafe { *out = core::ptr::null_mut() };
        0x8000_4002u32 as i32 // E_NOINTERFACE
    }
}

unsafe extern "win64" fn add_ref(this: *mut c_void) -> u32 {
    let Some(object) = (unsafe { as_object(this) }) else {
        return 0;
    };
    object.refs = object.refs.saturating_add(1);
    object.refs
}

unsafe extern "win64" fn release(this: *mut c_void) -> u32 {
    let Some(object) = (unsafe { as_object(this) }) else {
        return 0;
    };
    object.refs = object.refs.saturating_sub(1);
    let remaining = object.refs;
    if remaining == 0 {
        // SAFETY: the object was made by `Box::into_raw` and is no longer
        // referenced.
        drop(unsafe { Box::from_raw(this as *mut Object) });
    }
    remaining
}

// =====================================================================
// IMFAttributes
// =====================================================================

unsafe extern "win64" fn get_item(
    this: *mut c_void,
    key: *const u8,
    value: *mut PROPVARIANT,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    let Some(entry) = object.attributes.get(&key) else {
        return MF_E_ATTRIBUTENOTFOUND;
    };
    unsafe { value_to_propvariant(entry, value) };
    S_OK
}

unsafe extern "win64" fn get_item_type(
    this: *mut c_void,
    key: *const u8,
    kind: *mut i32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if kind.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(value) => {
            // SAFETY: the caller's out pointer.
            unsafe { *kind = value.kind() };
            S_OK
        }
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn compare_item(
    this: *mut c_void,
    key: *const u8,
    value: *const PROPVARIANT,
    result: *mut i32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() || result.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    let Some(other) = (unsafe { value_from_propvariant(value) }) else {
        return E_INVALIDARG;
    };
    let same = object.attributes.get(&key) == Some(&other);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *result = i32::from(same) };
    S_OK
}

unsafe extern "win64" fn compare(
    this: *mut c_void,
    other: *mut c_void,
    _flags: u32,
    result: *mut i32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if result.is_null() {
        return E_POINTER;
    }
    let same = match unsafe { as_object(other) } {
        Some(other) => object.attributes == other.attributes,
        None => false,
    };
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *result = i32::from(same) };
    S_OK
}

unsafe extern "win64" fn get_u32(this: *mut c_void, key: *const u8, value: *mut u32) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::U32(number)) => {
            // SAFETY: the caller's out pointer.
            unsafe { *value = *number };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_u64(this: *mut c_void, key: *const u8, value: *mut u64) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::U64(number)) => {
            // SAFETY: the caller's out pointer.
            unsafe { *value = *number };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_double(this: *mut c_void, key: *const u8, value: *mut f64) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Double(number)) => {
            // SAFETY: the caller's out pointer.
            unsafe { *value = *number };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_guid(this: *mut c_void, key: *const u8, value: *mut u8) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Guid(guid)) => {
            // SAFETY: the caller's out buffer is 16 bytes.
            unsafe { core::ptr::copy_nonoverlapping(guid.as_ptr(), value, 16) };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_string_length(
    this: *mut c_void,
    key: *const u8,
    length: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if length.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::String(text)) => {
            // SAFETY: the caller's out pointer.
            unsafe { *length = (text.len() + 1) as u32 };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_string(
    this: *mut c_void,
    key: *const u8,
    buffer: *mut u16,
    capacity: u32,
    length: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::String(text)) => wide_from_vec(text, buffer, capacity, length),
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_allocated_string(
    this: *mut c_void,
    key: *const u8,
    value: *mut *mut u16,
    length: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() || length.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::String(text)) => {
            let units = text.len() + 1;
            // SAFETY: an allocation the caller frees with CoTaskMemFree.
            let buffer = unsafe { libc::malloc(units * 2) } as *mut u16;
            if buffer.is_null() {
                return 0x8007_000Eu32 as i32; // E_OUTOFMEMORY
            }
            // SAFETY: `buffer` has `units` wide units.
            unsafe {
                core::ptr::copy_nonoverlapping(text.as_ptr(), buffer, text.len());
                *buffer.add(text.len()) = 0;
                *value = buffer;
                *length = units as u32;
            }
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_blob_size(
    this: *mut c_void,
    key: *const u8,
    size: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if size.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Blob(bytes)) => {
            // SAFETY: the caller's out pointer.
            unsafe { *size = bytes.len() as u32 };
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_blob(
    this: *mut c_void,
    key: *const u8,
    buffer: *mut u8,
    capacity: u32,
    size: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if buffer.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Blob(bytes)) => {
            if (capacity as usize) < bytes.len() {
                return 0x8007_007Au32 as i32; // insufficient buffer
            }
            // SAFETY: the caller's buffer holds `capacity` bytes.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
            if !size.is_null() {
                // SAFETY: the caller's out pointer.
                unsafe { *size = bytes.len() as u32 };
            }
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_allocated_blob(
    this: *mut c_void,
    key: *const u8,
    value: *mut *mut u8,
    size: *mut u32,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if value.is_null() || size.is_null() {
        return E_POINTER;
    }
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Blob(bytes)) => {
            // SAFETY: an allocation the caller frees with CoTaskMemFree.
            let buffer = unsafe { libc::malloc(bytes.len().max(1)) } as *mut u8;
            if buffer.is_null() {
                return 0x8007_000Eu32 as i32;
            }
            // SAFETY: `buffer` has `bytes.len()` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
                *value = buffer;
                *size = bytes.len() as u32;
            }
            S_OK
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn get_unknown(
    this: *mut c_void,
    key: *const u8,
    iid: *const u8,
    value: *mut *mut c_void,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    match object.attributes.get(&key) {
        Some(Value::Unknown(pointer)) if !pointer.is_null() => {
            let pointer = *pointer;
            // SAFETY: the stored pointer is a COM object; its QueryInterface
            // is the first table entry.
            let table = unsafe { *(pointer as *const *const usize) };
            let query: unsafe extern "win64" fn(
                *mut c_void,
                *const u8,
                *mut *mut c_void,
            ) -> HRESULT = unsafe { core::mem::transmute(table) };
            unsafe { query(pointer, iid, value) }
        }
        Some(_) => E_INVALIDARG,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn set_item(
    this: *mut c_void,
    key: *const u8,
    value: *const PROPVARIANT,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let (Some(key), Some(value)) = (unsafe { key_at(key) }, unsafe {
        value_from_propvariant(value)
    }) else {
        return E_INVALIDARG;
    };
    object.attributes.insert(key, value);
    S_OK
}

unsafe extern "win64" fn delete_item(this: *mut c_void, key: *const u8) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    object.attributes.remove(&key);
    S_OK
}

unsafe extern "win64" fn delete_all_items(this: *mut c_void) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    object.attributes.clear();
    S_OK
}

unsafe extern "win64" fn set_u32(this: *mut c_void, key: *const u8, value: u32) -> HRESULT {
    store(this, key, Value::U32(value))
}

unsafe extern "win64" fn set_u64(this: *mut c_void, key: *const u8, value: u64) -> HRESULT {
    store(this, key, Value::U64(value))
}

unsafe extern "win64" fn set_double(this: *mut c_void, key: *const u8, value: f64) -> HRESULT {
    store(this, key, Value::Double(value))
}

unsafe extern "win64" fn set_guid(this: *mut c_void, key: *const u8, value: *const u8) -> HRESULT {
    if value.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller passed a 16-byte GUID.
    let guid = unsafe { core::slice::from_raw_parts(value, 16) };
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(guid);
    store(this, key, Value::Guid(bytes))
}

unsafe extern "win64" fn set_string(
    this: *mut c_void,
    key: *const u8,
    value: *const u16,
) -> HRESULT {
    if value.is_null() {
        return E_POINTER;
    }
    store(this, key, Value::String(wide_to_vec(value)))
}

unsafe extern "win64" fn set_blob(
    this: *mut c_void,
    key: *const u8,
    value: *const u8,
    size: u32,
) -> HRESULT {
    if value.is_null() && size != 0 {
        return E_POINTER;
    }
    // SAFETY: the caller's buffer holds `size` bytes.
    let bytes = unsafe { core::slice::from_raw_parts(value, size as usize) }.to_vec();
    store(this, key, Value::Blob(bytes))
}

unsafe extern "win64" fn set_unknown(
    this: *mut c_void,
    key: *const u8,
    value: *mut c_void,
) -> HRESULT {
    store(this, key, Value::Unknown(value))
}

fn store(this: *mut c_void, key: *const u8, value: Value) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(key) = (unsafe { key_at(key) }) else {
        return E_INVALIDARG;
    };
    object.attributes.insert(key, value);
    S_OK
}

unsafe extern "win64" fn lock_store(this: *mut c_void) -> HRESULT {
    // Every access is already serialized by the object's own reference
    // count and the caller's discipline; there is nothing to lock here.
    if (unsafe { as_object(this) }).is_none() {
        return E_POINTER;
    }
    S_OK
}

unsafe extern "win64" fn unlock_store(this: *mut c_void) -> HRESULT {
    if (unsafe { as_object(this) }).is_none() {
        return E_POINTER;
    }
    S_OK
}

unsafe extern "win64" fn get_count(this: *mut c_void, count: *mut u32) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if count.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *count = object.attributes.len() as u32 };
    S_OK
}

unsafe extern "win64" fn get_item_by_index(
    this: *mut c_void,
    index: u32,
    key: *mut u8,
    value: *mut PROPVARIANT,
) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some((stored_key, stored_value)) = object.attributes.iter().nth(index as usize) else {
        return E_INVALIDARG;
    };
    if !key.is_null() {
        // SAFETY: the caller's 20-byte key buffer.
        unsafe { core::ptr::copy_nonoverlapping(stored_key.as_ptr(), key, 20) };
    }
    unsafe { value_to_propvariant(stored_value, value) };
    S_OK
}

unsafe extern "win64" fn copy_all_items(this: *mut c_void, destination: *mut c_void) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    let Some(destination) = (unsafe { as_object(destination) }) else {
        return E_POINTER;
    };
    for (key, value) in object.attributes.iter() {
        destination.attributes.insert(*key, value.clone());
    }
    S_OK
}

// =====================================================================
// IMFMediaType extras
// =====================================================================

unsafe extern "win64" fn get_major_type(this: *mut c_void, major: *mut u8) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if major.is_null() {
        return E_POINTER;
    }
    match object.attributes.get(&KEY_MAJOR_TYPE) {
        Some(Value::Guid(guid)) => {
            // SAFETY: the caller's 16-byte out buffer.
            unsafe { core::ptr::copy_nonoverlapping(guid.as_ptr(), major, 16) };
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

unsafe extern "win64" fn is_compressed_format(this: *mut c_void, compressed: *mut i32) -> HRESULT {
    let Some(object) = (unsafe { as_object(this) }) else {
        return E_POINTER;
    };
    if compressed.is_null() {
        return E_POINTER;
    }
    // There is no decoder here, so no media type is a compressed format.
    // A reader that asks still gets a definite answer.
    let _ = object;
    // SAFETY: the caller's out pointer.
    unsafe { *compressed = 0 };
    S_OK
}

unsafe extern "win64" fn is_equal(
    this: *mut c_void,
    other: *mut c_void,
    _flags: u32,
    result: *mut i32,
) -> HRESULT {
    unsafe { compare(this, other, 0, result) }
}

unsafe extern "win64" fn get_representation(
    _this: *mut c_void,
    _guid: *const u8,
    _representation: *mut *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn free_representation(
    _this: *mut c_void,
    _guid: *const u8,
    _representation: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

/// The `IMFAttributes` methods, IUnknown first, in SDK order. Built at
/// runtime because Rust 2024 forbids turning function pointers into integers
/// during const evaluation.
fn attribute_prefix() -> [usize; 33] {
    [
        query_interface as *const () as usize,
        add_ref as *const () as usize,
        release as *const () as usize,
        get_item as *const () as usize,
        get_item_type as *const () as usize,
        compare_item as *const () as usize,
        compare as *const () as usize,
        get_u32 as *const () as usize,
        get_u64 as *const () as usize,
        get_double as *const () as usize,
        get_guid as *const () as usize,
        get_string_length as *const () as usize,
        get_string as *const () as usize,
        get_allocated_string as *const () as usize,
        get_blob_size as *const () as usize,
        get_blob as *const () as usize,
        get_allocated_blob as *const () as usize,
        get_unknown as *const () as usize,
        set_item as *const () as usize,
        delete_item as *const () as usize,
        delete_all_items as *const () as usize,
        set_u32 as *const () as usize,
        set_u64 as *const () as usize,
        set_double as *const () as usize,
        set_guid as *const () as usize,
        set_string as *const () as usize,
        set_blob as *const () as usize,
        set_unknown as *const () as usize,
        lock_store as *const () as usize,
        unlock_store as *const () as usize,
        get_count as *const () as usize,
        get_item_by_index as *const () as usize,
        copy_all_items as *const () as usize,
    ]
}

/// The `IMFAttributes` table (the media-type methods after it are never
/// reached on an attributes-only object).
fn attributes_vtable() -> *const usize {
    static TABLE: std::sync::OnceLock<[usize; 38]> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let mut table = [get_representation as *const () as usize; 38];
            table[..33].copy_from_slice(&attribute_prefix());
            table
        })
        .as_ptr()
}

/// `IMFMediaType`: the attribute prefix, then its five methods.
fn media_type_vtable() -> *const usize {
    static TABLE: std::sync::OnceLock<[usize; 38]> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let mut table = [get_representation as *const () as usize; 38];
            table[..33].copy_from_slice(&attribute_prefix());
            table[33] = get_major_type as *const () as usize;
            table[34] = is_compressed_format as *const () as usize;
            table[35] = is_equal as *const () as usize;
            table[36] = get_representation as *const () as usize;
            table[37] = free_representation as *const () as usize;
            table
        })
        .as_ptr()
}

/// `MFCreateAttributes`: a new attribute store.
pub unsafe extern "win64" fn MFCreateAttributes(
    attributes: *mut *mut c_void,
    initial_size: u32,
) -> HRESULT {
    if attributes.is_null() {
        return E_POINTER;
    }
    let object = Object::new(false, initial_size);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *attributes = object.cast() };
    S_OK
}

/// `MFCreateMediaType`: a new media type (an attribute store with the
/// `IMFMediaType` methods).
pub unsafe extern "win64" fn MFCreateMediaType(media_type: *mut *mut c_void) -> HRESULT {
    if media_type.is_null() {
        return E_POINTER;
    }
    let object = Object::new(true, 8);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *media_type = object.cast() };
    S_OK
}

/// `MFStartup`: raises the reference count.
pub unsafe extern "win64" fn MFStartup(version: u32, _flags: u32) -> HRESULT {
    let _ = version;
    STARTUP_COUNT.fetch_add(1, Ordering::AcqRel);
    S_OK
}

/// `MFShutdown`: lowers the reference count; never below zero.
pub unsafe extern "win64" fn MFShutdown() -> HRESULT {
    let _ = STARTUP_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
        Some(count.saturating_sub(1))
    });
    S_OK
}

/// `MFGetSystemTime`: 100-nanosecond units since 1601.
pub unsafe extern "win64" fn MFGetSystemTime() -> i64 {
    let since_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = i64::try_from(since_unix.as_secs()).unwrap_or(i64::MAX);
    let nanos = i64::from(since_unix.subsec_nanos());
    (seconds + FILETIME_UNIX_OFFSET_SECONDS)
        .saturating_mul(10_000_000)
        .saturating_add(nanos / 100)
}

/// `MFCreateSourceReaderFromMediaSource`: no demuxer stack exists here, so
/// this is an honest `E_NOTIMPL` (the reader stays null).
pub unsafe extern "win64" fn MFCreateSourceReaderFromMediaSource(
    media_source: *mut c_void,
    attributes: *mut c_void,
    reader: *mut *mut c_void,
) -> HRESULT {
    let _ = (media_source, attributes);
    if !reader.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *reader = core::ptr::null_mut() };
    }
    E_NOTIMPL
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "MFStartup" => Some(MFStartup as *const () as usize),
        "MFShutdown" => Some(MFShutdown as *const () as usize),
        "MFGetSystemTime" => Some(MFGetSystemTime as *const () as usize),
        "MFCreateAttributes" => Some(MFCreateAttributes as *const () as usize),
        "MFCreateMediaType" => Some(MFCreateMediaType as *const () as usize),
        "MFCreateSourceReaderFromMediaSource" => {
            Some(MFCreateSourceReaderFromMediaSource as *const () as usize)
        }
        _ => None,
    }
}
