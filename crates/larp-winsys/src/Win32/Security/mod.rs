//! `Win32::Security`: security descriptors and code-signature trust.

use core::ffi::c_void;

use crate::Win32::Foundation::BOOL;

pub mod WinTrust;

/// Attributes for objects created with security.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SECURITY_ATTRIBUTES {
    pub nLength: u32,
    pub lpSecurityDescriptor: *mut c_void,
    pub bInheritHandle: BOOL,
}

impl Default for SECURITY_ATTRIBUTES {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
