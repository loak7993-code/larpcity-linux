//! `Win32::Security::WinTrust`: Authenticode verification.
//!
//! There is no Authenticode signature checking on Linux: `WinVerifyTrust`
//! is a stub that reports the file as untrusted (`TRUST_E_NOSIGNATURE`),
//! which callers treat as "not signed", never as an error.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{HANDLE, PCWSTR};
use crate::core::GUID;

/// What kind of object is verified.
pub type WINTRUST_DATA_UNION_CHOICE = u32;
/// What the dialog shows.
pub type WINTRUST_DATA_UICHOICE = u32;
/// Which revocation checks are done.
pub type WINTRUST_DATA_REVOCATION_CHECKS = u32;
/// What state the verification is in.
pub type WINTRUST_DATA_STATE_ACTION = u32;
/// Which checks are done.
pub type WINTRUST_DATA_PROVIDER_FLAGS = u32;
/// What the UI is told.
pub type WINTRUST_DATA_UICONTEXT = u32;

/// A file.
pub const WTD_CHOICE_FILE: WINTRUST_DATA_UNION_CHOICE = 1;
/// No UI.
pub const WTD_UI_NONE: WINTRUST_DATA_UICHOICE = 2;
/// No revocation checks.
pub const WTD_REVOKE_NONE: WINTRUST_DATA_REVOCATION_CHECKS = 0;
/// Start a verification.
pub const WTD_STATEACTION_VERIFY: WINTRUST_DATA_STATE_ACTION = 1;
/// Close the state a verification opened.
pub const WTD_STATEACTION_CLOSE: WINTRUST_DATA_STATE_ACTION = 2;
/// Retrieve from the cache only.
pub const WTD_CACHE_ONLY_URL_RETRIEVAL: WINTRUST_DATA_PROVIDER_FLAGS = 0x1000;
/// Do not check revocation.
pub const WTD_REVOCATION_CHECK_NONE: WINTRUST_DATA_PROVIDER_FLAGS = 0x10;

/// The Authenticode "generic verify" action id.
pub const WINTRUST_ACTION_GENERIC_VERIFY_V2: GUID =
    GUID::from_u128(0x00aa_c56b_cd44_11d0_8cc2_00c0_4fc2_95ee);

/// The file being verified.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WINTRUST_FILE_INFO {
    pub cbStruct: u32,
    pub pcwszFilePath: PCWSTR,
    pub hFile: HANDLE,
    pub pgKnownSubject: *mut GUID,
}

impl Default for WINTRUST_FILE_INFO {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// Signature settings (opaque: no caller here reads it).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WINTRUST_SIGNATURE_SETTINGS {
    pub Reserved: usize,
}

/// The union of the object kinds a [`WINTRUST_DATA`] can verify.
#[repr(C)]
#[derive(Clone, Copy)]
pub union WINTRUST_DATA_0 {
    pub pFile: *mut WINTRUST_FILE_INFO,
    pub pCatalog: *mut core::ffi::c_void,
    pub pBlob: *mut core::ffi::c_void,
    pub pSgnr: *mut core::ffi::c_void,
    pub pCert: *mut core::ffi::c_void,
}

impl Default for WINTRUST_DATA_0 {
    fn default() -> Self {
        Self {
            pFile: core::ptr::null_mut(),
        }
    }
}

/// What to verify and how.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WINTRUST_DATA {
    pub cbStruct: u32,
    pub pPolicyCallbackData: *mut core::ffi::c_void,
    pub pSIPClientData: *mut core::ffi::c_void,
    pub dwUIChoice: WINTRUST_DATA_UICHOICE,
    pub fdwRevocationChecks: WINTRUST_DATA_REVOCATION_CHECKS,
    pub dwUnionChoice: WINTRUST_DATA_UNION_CHOICE,
    pub Anonymous: WINTRUST_DATA_0,
    pub dwStateAction: WINTRUST_DATA_STATE_ACTION,
    pub hWVTStateData: HANDLE,
    pub pwszURLReference: *mut u16,
    pub dwProvFlags: WINTRUST_DATA_PROVIDER_FLAGS,
    pub dwUIContext: WINTRUST_DATA_UICONTEXT,
    pub pSignatureSettings: *mut WINTRUST_SIGNATURE_SETTINGS,
}

impl Default for WINTRUST_DATA {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// `TRUST_E_NOSIGNATURE`: the file has no signature that could be checked.
pub const TRUST_E_NOSIGNATURE: i32 = 0x800B_0100u32 as i32;

/// Verifies an object's signature.
///
/// Stub: no Authenticode verification exists here, so it reports
/// [`TRUST_E_NOSIGNATURE`] for every object.
///
/// # Safety
/// `action` must point to a live action GUID and `data` to the structure its
/// choice names.
pub unsafe fn WinVerifyTrust(
    _hwnd: *mut core::ffi::c_void,
    _action: *mut GUID,
    _data: *mut core::ffi::c_void,
) -> i32 {
    TRUST_E_NOSIGNATURE
}
