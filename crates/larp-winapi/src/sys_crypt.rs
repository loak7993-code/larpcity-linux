//! `crypt32`'s system certificate stores, natively on Linux.
//!
//! There is no system certificate store here: [`CertOpenSystemStoreW`]
//! opens a real store object (a handle table entry named as the caller
//! asked), but it holds no certificates. [`CertFindChainInStore`] therefore
//! finds nothing and reports `ERROR_NOT_FOUND`, which is the truth; a
//! fabricated chain would make the title believe in a certificate it could
//! never verify. Closing the store and freeing a chain (there are none)
//! release the handles.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::Win32::Foundation::SetLastError;

const TRUE: i32 = 1;
const FALSE: i32 = 0;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOT_FOUND: u32 = 1168;

type HCERTSTORE = *mut c_void;
type PCCERT_CHAIN_CONTEXT = *mut c_void;

struct Store {
    /// The subsystem protocol the title asked for ("MY", "ROOT", ...).
    name: String,
}

fn stores() -> &'static Mutex<HashMap<usize, Store>> {
    static STORES: OnceLock<Mutex<HashMap<usize, Store>>> = OnceLock::new();
    STORES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stores_locked() -> MutexGuard<'static, HashMap<usize, Store>> {
    stores().lock().unwrap_or_else(|error| error.into_inner())
}

fn next_handle() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x7000_0000);
    NEXT.fetch_add(8, Ordering::Relaxed)
}

/// `HCERTSTORE CertOpenSystemStoreW(HCRYPTPROV_LEGACY hProv, LPCWSTR
/// szSubsystemProtocol)`.
///
/// # Safety
/// `name` must be a NUL-terminated wide string.
pub unsafe extern "win64" fn CertOpenSystemStoreW(
    _provider: usize,
    name: *const u16,
) -> HCERTSTORE {
    if name.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let mut len = 0usize;
    // SAFETY: the caller's NUL-terminated string.
    while len < 256 && unsafe { *name.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above.
    let name = String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(name, len) });
    if name.is_empty() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let handle = next_handle();
    stores_locked().insert(
        handle,
        Store { name },
    );
    handle as HCERTSTORE
}

/// `BOOL CertCloseStore(HCERTSTORE hCertStore, DWORD dwFlags)`.
pub extern "win64" fn CertCloseStore(store: HCERTSTORE, _flags: u32) -> i32 {
    if store.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    if stores_locked().remove(&(store as usize)).is_some() {
        TRUE
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        FALSE
    }
}

/// `PCCERT_CHAIN_CONTEXT CertFindChainInStore(HCERTSTORE hCertStore, DWORD
/// dwCertEncodingType, DWORD dwFindFlags, DWORD dwFindType, const void
/// *pvFindPara, PCCERT_CHAIN_CONTEXT pPrevChainContext)`.
///
/// The store has no certificates on Linux, so no chain can match: NULL
/// with `ERROR_NOT_FOUND`.
///
/// # Safety
/// `pv_find_para` is read according to `find_type` by Windows; here it is
/// unused.
pub unsafe extern "win64" fn CertFindChainInStore(
    store: HCERTSTORE,
    _encoding_type: u32,
    _find_flags: u32,
    _find_type: u32,
    _find_para: *const c_void,
    _previous: PCCERT_CHAIN_CONTEXT,
) -> PCCERT_CHAIN_CONTEXT {
    if store.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let known = stores_locked().contains_key(&(store as usize));
    if !known {
        SetLastError(ERROR_INVALID_HANDLE);
        return core::ptr::null_mut();
    }
    SetLastError(ERROR_NOT_FOUND);
    core::ptr::null_mut()
}

/// `void CertFreeCertificateChain(PCCERT_CHAIN_CONTEXT pChainContext)`.
///
/// No chain is ever handed out (see [`CertFindChainInStore`]); a null
/// pointer is a no-op, as on Windows.
///
/// # Safety
/// `chain` must be null or a chain from this table (there are none).
pub unsafe extern "win64" fn CertFreeCertificateChain(chain: PCCERT_CHAIN_CONTEXT) {
    if chain.is_null() {
        return;
    }
    // A chain this table did not make could come from a peer DLL; Windows
    // frees it, but freeing memory we did not allocate would be worse, so
    // it is left alone (no chain of ours exists to free).
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "CertOpenSystemStoreW" => Some(CertOpenSystemStoreW as *const () as usize),
        "CertCloseStore" => Some(CertCloseStore as *const () as usize),
        "CertFindChainInStore" => Some(CertFindChainInStore as *const () as usize),
        "CertFreeCertificateChain" => Some(CertFreeCertificateChain as *const () as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn a_system_store_opens_without_certificates_and_finds_no_chain() {
        let name = wide("ROOT");
        // SAFETY: a NUL-terminated wide name.
        let store = unsafe { CertOpenSystemStoreW(0, name.as_ptr()) };
        assert!(!store.is_null());
        // SAFETY: a live store.
        let chain = unsafe {
            CertFindChainInStore(store, 0, 0, 0, core::ptr::null(), core::ptr::null_mut())
        };
        assert!(chain.is_null());
        assert_eq!(crate::Win32::Foundation::GetLastError(), ERROR_NOT_FOUND);
        assert_eq!(CertCloseStore(store, 0), TRUE);
        assert_eq!(CertCloseStore(store, 0), FALSE);
    }

    #[test]
    fn an_empty_name_is_refused() {
        let name = wide("");
        // SAFETY: a NUL-terminated empty name.
        let store = unsafe { CertOpenSystemStoreW(0, name.as_ptr()) };
        assert!(store.is_null());
        assert_eq!(crate::Win32::Foundation::GetLastError(), ERROR_INVALID_PARAMETER);
    }
}
