//! `Win32::Security::WinTrust`: Authenticode signature verification.
//!
//! Stubbed on Linux: there is no WinTrust provider. `WinVerifyTrust`
//! returns `TRUST_E_PROVIDER_UNKNOWN`, so callers must treat a signature as
//! unverified (have a fallback). The structures keep the `windows-sys`
//! layout so callers compile. Documented TODO: verify PE signatures with
//! `osslsigncode`-style parsing or a crypto crate.

use core::ffi::c_void;

use crate::Win32::Foundation::{HANDLE, HWND, PCWSTR, PWSTR};
use crate::core::GUID;

pub type WINTRUST_DATA_PROVIDER_FLAGS = u32;
pub type WINTRUST_DATA_REVOCATION_CHECKS = u32;
pub type WINTRUST_DATA_STATE_ACTION = u32;
pub type WINTRUST_DATA_UICHOICE = u32;
pub type WINTRUST_DATA_UICONTEXT = u32;
pub type WINTRUST_DATA_UNION_CHOICE = u32;

/// The generic "verify this file" action.
pub const WINTRUST_ACTION_GENERIC_VERIFY_V2: GUID =
    GUID::from_u128(0x00aac56b_cd44_11d0_8cc2_00c04fc295ee);

pub const WTD_UI_NONE: WINTRUST_DATA_UICHOICE = 2;
pub const WTD_REVOKE_NONE: WINTRUST_DATA_REVOCATION_CHECKS = 0;
pub const WTD_CHOICE_FILE: WINTRUST_DATA_UNION_CHOICE = 1;
pub const WTD_STATEACTION_VERIFY: WINTRUST_DATA_STATE_ACTION = 1;
pub const WTD_STATEACTION_CLOSE: WINTRUST_DATA_STATE_ACTION = 2;
pub const WTD_CACHE_ONLY_URL_RETRIEVAL: WINTRUST_DATA_PROVIDER_FLAGS = 0x1000;
pub const WTD_REVOCATION_CHECK_NONE: WINTRUST_DATA_PROVIDER_FLAGS = 0x10;

/// The signature could not be checked: no provider.
pub const TRUST_E_PROVIDER_UNKNOWN: i32 = 0x800B_0001_u32 as i32;
/// The file has no signature.
pub const TRUST_E_NOSIGNATURE: i32 = 0x800B_0100_u32 as i32;

/// The file to verify.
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
        unsafe { core::mem::zeroed() }
    }
}

/// What to verify: one of several object kinds.
#[repr(C)]
#[derive(Clone, Copy)]
pub union WINTRUST_DATA_0 {
    pub pFile: *mut WINTRUST_FILE_INFO,
    // The other members are not used by larp; kept as opaque pointers so
    // the union has the Windows size and the field names exist.
    pub pCatalog: *mut c_void,
    pub pBlob: *mut c_void,
    pub pSgnr: *mut c_void,
    pub pCert: *mut c_void,
}

impl Default for WINTRUST_DATA_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Extra signature-selection settings.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WINTRUST_SIGNATURE_SETTINGS {
    pub cbStruct: u32,
    pub dwIndex: u32,
    pub dwFlags: u32,
    pub cSecondarySigs: u32,
    pub dwVerifiedSigIndex: u32,
    pub pCryptoPolicy: *mut c_void,
}

impl Default for WINTRUST_SIGNATURE_SETTINGS {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Parameters for `WinVerifyTrust`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WINTRUST_DATA {
    pub cbStruct: u32,
    pub pPolicyCallbackData: *mut c_void,
    pub pSIPClientData: *mut c_void,
    pub dwUIChoice: WINTRUST_DATA_UICHOICE,
    pub fdwRevocationChecks: WINTRUST_DATA_REVOCATION_CHECKS,
    pub dwUnionChoice: WINTRUST_DATA_UNION_CHOICE,
    pub Anonymous: WINTRUST_DATA_0,
    pub dwStateAction: WINTRUST_DATA_STATE_ACTION,
    pub hWVTStateData: HANDLE,
    pub pwszURLReference: PWSTR,
    pub dwProvFlags: WINTRUST_DATA_PROVIDER_FLAGS,
    pub dwUIContext: WINTRUST_DATA_UICONTEXT,
    pub pSignatureSettings: *mut WINTRUST_SIGNATURE_SETTINGS,
}

impl Default for WINTRUST_DATA {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Verifies a subject's signature.
///
/// Stubbed on Linux: returns [`TRUST_E_PROVIDER_UNKNOWN`] (nonzero, so a
/// caller checking for success sees an unverified signature).
///
/// # Safety
/// As Win32: `pgactionid` must be readable and `pwvtdata` must point at
/// the structure `pgactionid` names.
pub unsafe fn WinVerifyTrust(hwnd: HWND, pgactionid: *mut GUID, pwvtdata: *mut c_void) -> i32 {
    let _ = (hwnd, pgactionid, pwvtdata);
    TRUST_E_PROVIDER_UNKNOWN
}
