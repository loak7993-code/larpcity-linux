//! `windows::core`: results, errors, GUIDs, strings and the COM interface
//! helpers.
//!
//! Only what larp uses is here. The shapes follow the `windows` crate so
//! call sites written against it compile unchanged.
//!
//! The string types are the `windows` crate's newtypes (`PCWSTR(pub *const
//! u16)`), not bare pointers: the `windows-sys` face keeps the bare-pointer
//! aliases in [`crate::Win32::Foundation`], as the real `windows-sys` crate
//! has them.

use std::marker::PhantomData;
use std::ptr::NonNull;

/// A COM result: `Ok(())` for success, an [`Error`] otherwise.
pub type Result<T> = std::result::Result<T, Error>;

/// A Win32 error code, as the `windows` crate carries it.
#[derive(Clone, PartialEq, Eq)]
pub struct Error {
    code: HRESULT,
    message: Option<String>,
}

impl Error {
    /// The raw `HRESULT`.
    pub fn code(&self) -> HRESULT {
        self.code
    }

    /// An error from an `HRESULT`.
    pub fn from_hresult(code: HRESULT) -> Self {
        Self { code, message: None }
    }

    /// An error from an `HRESULT` and what it means.
    pub fn new<T: AsRef<str>>(code: HRESULT, message: T) -> Self {
        Self { code, message: Some(message.as_ref().to_owned()) }
    }

    /// An empty error, for out parameters that must be initialized.
    pub fn empty() -> Self {
        Self::from_hresult(HRESULT(0))
    }

    /// An error from the calling thread's last error.
    pub fn from_thread() -> Self {
        let code = crate::Win32::Foundation::GetLastError();
        // Win32 error codes become HRESULT_FROM_WIN32.
        Self::from_hresult(HRESULT(if code as i32 <= 0 {
            code as i32
        } else {
            (0x8007_0000u32 | code) as i32
        }))
    }

    /// Whether the code is a failure.
    pub fn is_err(&self) -> bool {
        self.code.is_err()
    }

    /// What the error means: the message it was made with, or the code's.
    pub fn message(&self) -> String {
        match &self.message {
            Some(message) => message.clone(),
            None => self.code.message(),
        }
    }
}

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Error {{ code: {:#010x}", self.code.0 as u32)?;
        if let Some(message) = &self.message {
            write!(f, ", message: {message:?}")?;
        }
        write!(f, " }}")
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({:#010x})", self.message(), self.code.0 as u32)
    }
}

impl std::error::Error for Error {}

/// Turns an `HRESULT` into a result.
pub fn hresult(code: HRESULT) -> Result<()> {
    if code.is_ok() { Ok(()) } else { Err(Error::from_hresult(code)) }
}

/// Turns an `HRESULT` and a value into a result.
pub fn hresult_value<T>(code: HRESULT, value: T) -> Result<T> {
    if code.is_ok() { Ok(value) } else { Err(Error::from_hresult(code)) }
}

/// A COM GUID.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl GUID {
    pub const fn from_u128(value: u128) -> Self {
        Self {
            data1: (value >> 96) as u32,
            data2: (value >> 80) as u16,
            data3: (value >> 64) as u16,
            data4: [
                (value >> 56) as u8,
                (value >> 48) as u8,
                (value >> 40) as u8,
                (value >> 32) as u8,
                (value >> 24) as u8,
                (value >> 16) as u8,
                (value >> 8) as u8,
                value as u8,
            ],
        }
    }

    pub const fn to_u128(&self) -> u128 {
        ((self.data1 as u128) << 96)
            | ((self.data2 as u128) << 80)
            | ((self.data3 as u128) << 64)
            | (u64::from_be_bytes(self.data4) as u128)
    }
}

/// The interface identity of a COM type, as the `windows` crate defines it.
///
/// On Linux the facade's objects are reference-counted Rust values behind a
/// raw pointer; `as_raw` and `from_raw` convert between the two, `cast`
/// checks the object's kind, and `Clone`/`Drop` are `AddRef`/`Release`.
pub trait Interface: Clone {
    /// The interface id.
    const IID: GUID;

    /// The raw pointer, without changing the reference count.
    fn as_raw(&self) -> *mut core::ffi::c_void;

    /// Takes a raw pointer's reference count.
    ///
    /// # Safety
    /// `raw` must have come from `as_raw`/`into_raw` of this interface and
    /// not be used again.
    unsafe fn from_raw(raw: *mut core::ffi::c_void) -> Self;

    /// The interface at `raw`, as a reference of its own: a count is taken,
    /// because the facade's interfaces own their references.
    ///
    /// # Safety
    /// `raw` must point at a live object of this interface's kind.
    unsafe fn from_raw_borrowed(raw: &*mut core::ffi::c_void) -> Option<Self>
    where
        Self: Sized + FromObject,
    {
        if raw.is_null() {
            return None;
        }
        // SAFETY: the caller promises the object is live; `try_from_object`
        // takes its own reference.
        Self::try_from_object(*raw as *const core::ffi::c_void).ok()
    }

    /// Casts to another interface of the same object.
    fn cast<T: Interface + FromObject>(&self) -> Result<T>;
}

/// A borrowed interface pointer that does not change the reference count,
/// as `windows-core` spells it.
///
/// The facade's interfaces carry their own reference, so this one takes it
/// over (and gives it back when dropped) instead of borrowing it: the
/// pointer behaves the same, only the count moves one step earlier.
pub struct InterfaceRef<'a, I: Interface> {
    interface: I,
    _lifetime: PhantomData<&'a I>,
}

impl<I: Interface> InterfaceRef<'_, I> {
    /// Creates an `InterfaceRef` from a raw pointer, taking its reference.
    ///
    /// # Safety
    /// The caller must guarantee the pointer is a live interface pointer and
    /// that the `'a` lifetime is bound by context to a correct lifetime.
    pub unsafe fn from_raw(ptr: NonNull<core::ffi::c_void>) -> Self {
        // SAFETY: the caller promises a live interface pointer.
        Self { interface: unsafe { I::from_raw(ptr.as_ptr()) }, _lifetime: PhantomData }
    }

    /// The interface, keeping the reference this one holds.
    pub fn to_owned(self) -> I {
        self.interface
    }
}

impl<I: Interface> std::ops::Deref for InterfaceRef<'_, I> {
    type Target = I;
    fn deref(&self) -> &I {
        &self.interface
    }
}

impl<I: Interface + std::fmt::Debug> std::fmt::Debug for InterfaceRef<'_, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.interface.fmt(f)
    }
}

/// The root COM interface, defined with the other facade interfaces.
pub use crate::Win32::Graphics::Direct3D12::IUnknown;

/// The kind of a parameter type, separating interfaces (passed by reference
/// or optionally) from plain copyable types (strings, integers).
pub trait TypeKind {}
/// An interface parameter.
pub struct InterfaceKind;
/// A plain copyable parameter.
pub struct CopyKind;

impl TypeKind for InterfaceKind {}
impl TypeKind for CopyKind {}

/// Marks a type as a valid parameter type (`windows-core`'s `Type<T>` exists
/// to keep the [`Param`] impls from overlapping).
pub trait Type<T> {
    type Kind: TypeKind;
}

/// An interface argument: a reference to the interface or an optional one.
/// Plain types are passed by value.
pub trait Param<T: Type<T>, C = <T as Type<T>>::Kind> {
    fn param(self) -> Option<T>;
}

impl<T: Type<T>> Param<T, CopyKind> for T {
    fn param(self) -> Option<T> {
        Some(self)
    }
}

impl<T> Param<T, CopyKind> for Option<T>
where
    T: Type<T, Kind = CopyKind>,
{
    fn param(self) -> Option<T> {
        self
    }
}

impl<T: Type<T> + Clone> Param<T, InterfaceKind> for Option<&T> {
    fn param(self) -> Option<T> {
        self.cloned()
    }
}

/// Interfaces that can stand in for another in a parameter, like
/// `windows-core`'s `CanInto` (every interface can be an `IUnknown`).
pub trait CanInto<T> {}

impl<T, U> Param<T, InterfaceKind> for &U
where
    T: Type<T> + FromObject,
    U: CanInto<T> + Clone + crate::Win32::Graphics::Direct3D12::HasObject,
{
    fn param(self) -> Option<T> {
        // The facade's interfaces of one object share it: make the asked
        // interface from the object pointer (which takes its own count).
        T::try_from_object(self.object_ptr().cast()).ok()
    }
}

/// An interface that can be made from an object pointer (the facade's
/// equivalent of `QueryInterface`).
pub trait FromObject: Interface + Sized {
    fn try_from_object(object: *const core::ffi::c_void) -> Result<Self>;
}

/// A COM interface pointer, as stored in out parameters.
pub type Raw = *mut core::ffi::c_void;

/// A pointer to a constant NUL-terminated 8-bit string, as `windows-core`
/// spells it.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PCSTR(pub *const u8);

impl PCSTR {
    /// From a raw pointer.
    pub const fn from_raw(ptr: *const u8) -> Self {
        Self(ptr)
    }

    /// The null string.
    pub const fn null() -> Self {
        Self(core::ptr::null())
    }

    /// The raw pointer.
    pub const fn as_ptr(&self) -> *const u8 {
        self.0
    }

    /// Whether it is null.
    pub fn is_null(&self) -> bool {
        self.0.is_null()
    }
}

/// A pointer to a constant NUL-terminated 16-bit string, as `windows-core`
/// spells it.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PCWSTR(pub *const u16);

impl PCWSTR {
    /// From a raw pointer.
    pub const fn from_raw(ptr: *const u16) -> Self {
        Self(ptr)
    }

    /// The null string.
    pub const fn null() -> Self {
        Self(core::ptr::null())
    }

    /// The raw pointer.
    pub const fn as_ptr(&self) -> *const u16 {
        self.0
    }

    /// Whether it is null.
    pub fn is_null(&self) -> bool {
        self.0.is_null()
    }

    /// The string's length, without the trailing NUL.
    ///
    /// # Safety
    /// The pointer must be valid for reads up to and including the NUL.
    pub unsafe fn len(&self) -> usize {
        let mut len = 0;
        // SAFETY: the caller promises a NUL-terminated string.
        while len < 32_768 && unsafe { *self.0.add(len) } != 0 {
            len += 1;
        }
        len
    }

    /// The string's units, without the trailing NUL.
    ///
    /// # Safety
    /// As [`Self::len`].
    pub unsafe fn as_wide(&self) -> &[u16] {
        // SAFETY: the caller promises a NUL-terminated string.
        unsafe { core::slice::from_raw_parts(self.0, self.len()) }
    }

    /// The string as a Rust `String`.
    ///
    /// # Safety
    /// As [`Self::len`].
    pub unsafe fn to_string(&self) -> std::result::Result<String, std::string::FromUtf16Error> {
        // SAFETY: the caller promises a NUL-terminated string.
        String::from_utf16(unsafe { self.as_wide() })
    }

    /// The string as something that displays, lossily.
    ///
    /// # Safety
    /// As [`Self::len`].
    pub unsafe fn display(&self) -> impl std::fmt::Display + '_ {
        // SAFETY: the caller promises a NUL-terminated string.
        String::from_utf16_lossy(unsafe { self.as_wide() })
    }
}

/// A pointer to a NUL-terminated 16-bit string, as `windows-core` spells it.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PWSTR(pub *mut u16);

impl PWSTR {
    /// From a raw pointer.
    pub const fn from_raw(ptr: *mut u16) -> Self {
        Self(ptr)
    }

    /// The null string.
    pub const fn null() -> Self {
        Self(core::ptr::null_mut())
    }

    /// The raw pointer.
    pub const fn as_ptr(&self) -> *mut u16 {
        self.0
    }

    /// Whether it is null.
    pub fn is_null(&self) -> bool {
        self.0.is_null()
    }
}

/// A WinRT string, as `windows-core` spells it: immutable UTF-16 with a
/// trailing NUL.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub struct HSTRING(Vec<u16>);

impl HSTRING {
    /// An empty string.
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// The UTF-16 units, without the trailing NUL.
    pub fn as_wide(&self) -> &[u16] {
        match self.0.last() {
            Some(0) => &self.0[..self.0.len() - 1],
            _ => &self.0,
        }
    }
}

impl From<&str> for HSTRING {
    fn from(value: &str) -> Self {
        Self(value.encode_utf16().chain(std::iter::once(0)).collect())
    }
}

impl From<String> for HSTRING {
    fn from(value: String) -> Self {
        Self::from(value.as_str())
    }
}

impl From<&String> for HSTRING {
    fn from(value: &String) -> Self {
        Self::from(value.as_str())
    }
}

impl std::fmt::Display for HSTRING {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", String::from_utf16_lossy(self.as_wide()))
    }
}

impl std::fmt::Debug for HSTRING {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", String::from_utf16_lossy(self.as_wide()))
    }
}

impl Param<PCWSTR, CopyKind> for &HSTRING {
    fn param(self) -> Option<PCWSTR> {
        Some(PCWSTR(self.0.as_ptr()))
    }
}

/// A Win32 boolean, as `windows-core` spells it: a newtype over `i32` with
/// the usual conversions (`as_bool`, `From<bool>`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BOOL(pub i32);

impl BOOL {
    pub const TRUE: Self = Self(1);
    pub const FALSE: Self = Self(0);

    /// As a Rust bool.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }

    /// Whether it is a success code (non-zero), as Win32's BOOL is used in
    /// some APIs.
    pub fn is_ok(self) -> bool {
        self.0 != 0
    }

    /// Whether it is a failure code.
    pub fn is_err(self) -> bool {
        self.0 == 0
    }
}

impl From<bool> for BOOL {
    fn from(value: bool) -> Self {
        Self(value as i32)
    }
}

impl From<BOOL> for bool {
    fn from(value: BOOL) -> Self {
        value.as_bool()
    }
}

impl From<i32> for BOOL {
    fn from(value: i32) -> Self {
        Self(value)
    }
}

impl From<BOOL> for i32 {
    fn from(value: BOOL) -> Self {
        value.0
    }
}

impl PartialEq<i32> for BOOL {
    fn eq(&self, other: &i32) -> bool {
        self.0 == *other
    }
}

impl PartialEq<BOOL> for i32 {
    fn eq(&self, other: &BOOL) -> bool {
        *self == other.0
    }
}

/// A Win32 result code, as `windows-core` spells it: a newtype over `i32`
/// with `is_ok`/`is_err`, `ok` and `message`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HRESULT(pub i32);

impl HRESULT {
    pub const S_OK: Self = Self(0);
    pub const S_FALSE: Self = Self(1);
    pub const E_FAIL: Self = Self(0x8000_4005_u32 as i32);

    pub fn is_ok(self) -> bool {
        self.0 >= 0
    }

    pub fn is_err(self) -> bool {
        self.0 < 0
    }

    /// `Ok(())` for a success code, the error otherwise.
    pub fn ok(self) -> Result<()> {
        if self.is_ok() { Ok(()) } else { Err(self.into()) }
    }

    /// The error this code means, or `None` for success.
    pub fn err(self) -> Option<Error> {
        self.is_err().then(|| Error::from_hresult(self))
    }

    /// What the code means, from the few codes this layer knows and the
    /// Win32 error it may wrap; the hex code otherwise.
    pub fn message(self) -> String {
        let code = self.0 as u32;
        let known = match code {
            0 => Some("The operation completed successfully."),
            1 => Some("The operation completed successfully, with a false result."),
            0x8000_4001 => Some("The method is not implemented."),
            0x8000_4002 => Some("No such interface supported."),
            0x8000_4005 => Some("Unspecified error."),
            0x8000_000E => Some("Ran out of memory."),
            0x8007_0005 => Some("Access is denied."),
            0x8007_0057 => Some("The parameter is incorrect."),
            0x887A_0001 => Some("The requested functionality is not supported by the device or driver."),
            0x887A_0002 => Some("The driver encountered a device removal that was not caused by it."),
            0x887A_0005 => Some("The GPU device instance has been suspended (device removed)."),
            0x887A_0006 => Some("The GPU will not respond to more commands (device hung)."),
            0x887A_0007 => Some("The GPU has been reset (device reset)."),
            0x887A_000A => Some("The hardware has stopped responding (driver internal error)."),
            0x887A_0022 => Some("An invalid call was made."),
            _ => None,
        };
        if let Some(known) = known {
            return known.to_owned();
        }
        // HRESULT_FROM_WIN32: show the Win32 code it wraps.
        if code & 0xFFFF_0000 == 0x8007_0000 {
            let win32 = code & 0xFFFF;
            let text = match win32 {
                2 => "The system cannot find the file specified.",
                6 => "The handle is invalid.",
                8 => "Not enough memory resources are available.",
                87 => "The parameter is incorrect.",
                122 => "The data area passed to a system call is too small.",
                126 => "The specified module could not be found.",
                127 => "The specified procedure could not be found.",
                _ => "",
            };
            return format!("Win32 error {win32}: {text}").trim_end_matches(": ").to_owned();
        }
        format!("HRESULT {code:#010x}")
    }
}

impl From<i32> for HRESULT {
    fn from(value: i32) -> Self {
        Self(value)
    }
}

impl From<HRESULT> for i32 {
    fn from(value: HRESULT) -> Self {
        value.0
    }
}

impl PartialEq<i32> for HRESULT {
    fn eq(&self, other: &i32) -> bool {
        self.0 == *other
    }
}

impl PartialEq<HRESULT> for i32 {
    fn eq(&self, other: &HRESULT) -> bool {
        *self == other.0
    }
}

impl From<HRESULT> for Error {
    fn from(value: HRESULT) -> Self {
        Error::from_hresult(value)
    }
}

/// A parameter that can be a string or nothing, like the `windows` crate's
/// `Param<PCWSTR>`.
pub trait ParamString {
    fn as_pcwstr(self) -> PCWSTR;
}

impl ParamString for PCWSTR {
    fn as_pcwstr(self) -> PCWSTR {
        self
    }
}

impl ParamString for Option<PCWSTR> {
    fn as_pcwstr(self) -> PCWSTR {
        self.unwrap_or(PCWSTR::null())
    }
}

/// The raw pointer, as the `windows-sys` face spells a wide string.
impl ParamString for *const u16 {
    fn as_pcwstr(self) -> PCWSTR {
        PCWSTR(self)
    }
}

impl ParamString for &str {
    fn as_pcwstr(self) -> PCWSTR {
        // Leaked on purpose: Win32 only reads the name during the call, but
        // handing out a pointer to a temporary would be worse.
        let wide: Vec<u16> = self.encode_utf16().chain(std::iter::once(0)).collect();
        PCWSTR(Box::leak(wide.into_boxed_slice()).as_ptr())
    }
}

impl Type<PCWSTR> for PCWSTR {
    type Kind = CopyKind;
}
impl Type<PCSTR> for PCSTR {
    type Kind = CopyKind;
}
impl Type<PWSTR> for PWSTR {
    type Kind = CopyKind;
}
impl CanInto<PCWSTR> for PCWSTR {}
impl CanInto<PCSTR> for PCSTR {}
impl CanInto<PWSTR> for PWSTR {}

pub use crate::{s, w};

/// One UTF-8 code point of `bytes` at `pos`, and the position after it.
///
/// The input is a string literal, so the bytes are valid UTF-8; this is the
/// smallest decoder that walks them in a `const` context (for [`w!`]).
pub const fn decode_utf8_char(bytes: &[u8], pos: usize) -> (u32, usize) {
    let first = bytes[pos] as u32;
    if first < 0x80 {
        (first, pos + 1)
    } else if first < 0xE0 {
        (((first & 0x1F) << 6) | (bytes[pos + 1] as u32 & 0x3F), pos + 2)
    } else if first < 0xF0 {
        (
            ((first & 0x0F) << 12)
                | ((bytes[pos + 1] as u32 & 0x3F) << 6)
                | (bytes[pos + 2] as u32 & 0x3F),
            pos + 3,
        )
    } else {
        (
            ((first & 0x07) << 18)
                | ((bytes[pos + 1] as u32 & 0x3F) << 12)
                | ((bytes[pos + 2] as u32 & 0x3F) << 6)
                | (bytes[pos + 3] as u32 & 0x3F),
            pos + 4,
        )
    }
}

/// How many UTF-16 units the UTF-8 in `bytes` takes (for [`w!`]).
pub const fn utf16_len(bytes: &[u8]) -> usize {
    let mut pos = 0;
    let mut len = 0;
    while pos < bytes.len() {
        let (code_point, next) = decode_utf8_char(bytes, pos);
        pos = next;
        len += if code_point <= 0xffff { 1 } else { 2 };
    }
    len
}
