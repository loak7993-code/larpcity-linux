//! `windows_sys::core`: the primitive aliases and COM GUID shared by the
//! raw Win32 modules.
//!
//! Shapes follow the `windows-sys` crate so call sites written against it
//! compile unchanged.

pub type BOOL = i32;
pub type HRESULT = i32;
pub type PSTR = *mut u8;
pub type PWSTR = *mut u16;
pub type PCSTR = *const u8;
pub type PCWSTR = *const u16;
pub type BSTR = *const u16;
pub type HSTRING = *mut core::ffi::c_void;

/// A COM GUID, with the same layout as `windows_sys::core::GUID`.
#[repr(C)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq, Hash)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl GUID {
    /// A GUID from its 128-bit form, most significant field first.
    pub const fn from_u128(uuid: u128) -> Self {
        Self {
            data1: (uuid >> 96) as u32,
            data2: (uuid >> 80 & 0xffff) as u16,
            data3: (uuid >> 64 & 0xffff) as u16,
            data4: (uuid as u64).to_be_bytes(),
        }
    }
}

pub const IID_IUnknown: GUID = GUID::from_u128(0x0000_0000_0000_0000_c000_0000_0000_0046);
