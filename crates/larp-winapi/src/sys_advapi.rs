//! `advapi32`'s ETW provider surface, natively on Linux.
//!
//! The title's middleware (libHttpClient and friends) registers ETW
//! providers and writes events to them. There is no ETW consumer in this
//! layer (no `EtwRegister`/session stack: this process does not host
//! `wpr`/`logman`), so [`EventWriteTransfer`] is an honest sink: it
//! validates its arguments and returns `ERROR_SUCCESS` without delivering
//! the event anywhere. Registrations are real objects in a table, so
//! `EventUnregister` releases one and a write to a released handle reports
//! `ERROR_INVALID_HANDLE` instead of touching freed memory.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::Win32::Foundation::SetLastError;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;

/// A provider registration handle (`REGHANDLE`, pointer-sized).
type RegHandle = u64;
/// `PENABLECALLBACK`: never called (no session can enable the provider).
type EnableCallback = usize;

struct Registration {
    provider: [u8; 16],
    enable: EnableCallback,
    context: usize,
}

fn registrations() -> &'static Mutex<HashMap<RegHandle, Registration>> {
    static REGISTRATIONS: OnceLock<Mutex<HashMap<RegHandle, Registration>>> = OnceLock::new();
    REGISTRATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn registered() -> MutexGuard<'static, HashMap<RegHandle, Registration>> {
    registrations()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

/// Handles start above zero so a zeroed `REGHANDLE` is never valid.
fn next_handle() -> RegHandle {
    static NEXT: AtomicU64 = AtomicU64::new(0x1000);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn written(out: *mut RegHandle, value: RegHandle) -> u32 {
    if out.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller's out parameter (checked above).
    unsafe { out.write(value) };
    ERROR_SUCCESS
}

/// `ULONG EventRegister(LPCGUID ProviderId, PENABLECALLBACK EnableCallback,
/// PVOID CallbackContext, PREGHANDLE RegHandle)`.
///
/// # Safety
/// `provider_id` must point at a GUID and `reg_handle` be writable.
pub unsafe extern "win64" fn EventRegister(
    provider_id: *const c_void,
    enable_callback: *mut c_void,
    callback_context: *mut c_void,
    reg_handle: *mut RegHandle,
) -> u32 {
    if provider_id.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller passes a 16-byte GUID.
    let mut provider = [0u8; 16];
    unsafe { core::ptr::copy_nonoverlapping(provider_id.cast::<u8>(), provider.as_mut_ptr(), 16) };
    let handle = next_handle();
    registered().insert(
        handle,
        Registration {
            provider,
            enable: enable_callback as usize,
            context: callback_context as usize,
        },
    );
    written(reg_handle, handle)
}

/// `ULONG EventSetInformation(REGHANDLE RegHandle, EVENT_INFO_CLASS
/// InformationClass, PVOID EventInformation, ULONG InformationLength)`.
///
/// The per-provider traits and descriptor settings are remembered nowhere
/// because nothing reads them: they are validated and accepted.
///
/// # Safety
/// `event_information` must be readable for `information_length` bytes.
pub unsafe extern "win64" fn EventSetInformation(
    reg_handle: RegHandle,
    information_class: u32,
    event_information: *const c_void,
    information_length: u32,
) -> u32 {
    if !registered().contains_key(&reg_handle) {
        SetLastError(ERROR_INVALID_HANDLE);
        return ERROR_INVALID_HANDLE;
    }
    // EVENT_INFO_CLASS: 0..=2 are the defined classes (3 is MaxEventInfo).
    if information_class > 3 || (event_information.is_null() && information_length != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_SUCCESS
}

/// `ULONG EventWriteTransfer(REGHANDLE RegHandle, PCEVENT_DESCRIPTOR
/// EventDescriptor, LPCGUID ActivityId, LPCGUID RelatedActivityId, ULONG
/// UserDataCount, PEVENT_DATA_DESCRIPTOR UserData)`.
///
/// The no-consumer sink: the descriptor and data are checked, then the
/// event is dropped. Every provider in this process is unlistened (no
/// `wpr`/`logman` host), so a write has nowhere to go.
///
/// # Safety
/// `event_descriptor` must point at a descriptor; `user_data` must be an
/// array of `user_data_count` descriptors.
pub unsafe extern "win64" fn EventWriteTransfer(
    reg_handle: RegHandle,
    event_descriptor: *const c_void,
    _activity_id: *const c_void,
    _related_activity_id: *const c_void,
    user_data_count: u32,
    user_data: *const c_void,
) -> u32 {
    if !registered().contains_key(&reg_handle) {
        SetLastError(ERROR_INVALID_HANDLE);
        return ERROR_INVALID_HANDLE;
    }
    if event_descriptor.is_null() || (user_data_count != 0 && user_data.is_null()) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_SUCCESS
}

/// `ULONG EventUnregister(REGHANDLE RegHandle)`.
pub extern "win64" fn EventUnregister(reg_handle: RegHandle) -> u32 {
    if registered().remove(&reg_handle).is_none() {
        SetLastError(ERROR_INVALID_HANDLE);
        return ERROR_INVALID_HANDLE;
    }
    ERROR_SUCCESS
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "EventRegister" => Some(EventRegister as *const () as usize),
        "EventSetInformation" => Some(EventSetInformation as *const () as usize),
        "EventWriteTransfer" => Some(EventWriteTransfer as *const () as usize),
        "EventUnregister" => Some(EventUnregister as *const () as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_provider_registration_round_trips_and_releases() {
        let guid = [0x11u8; 16];
        let mut handle: RegHandle = 0;
        // SAFETY: a 16-byte GUID and a local out parameter.
        let code = unsafe {
            EventRegister(guid.as_ptr().cast(), core::ptr::null_mut(), core::ptr::null_mut(), &mut handle)
        };
        assert_eq!(code, ERROR_SUCCESS);
        assert_ne!(handle, 0);
        let descriptor = [0u8; 16];
        // SAFETY: a 16-byte descriptor, no user data.
        let code = unsafe {
            EventWriteTransfer(handle, descriptor.as_ptr().cast(), core::ptr::null(), core::ptr::null(), 0, core::ptr::null())
        };
        assert_eq!(code, ERROR_SUCCESS);
        // SAFETY: a 4-byte information word.
        let code = unsafe {
            EventSetInformation(handle, 1, b"traits".as_ptr().cast(), 6)
        };
        assert_eq!(code, ERROR_SUCCESS);
        assert_eq!(EventUnregister(handle), ERROR_SUCCESS);
        assert_eq!(EventUnregister(handle), ERROR_INVALID_HANDLE);
        // A write after release is refused, not a use-after-free.
        // SAFETY: as above.
        let code = unsafe {
            EventWriteTransfer(handle, descriptor.as_ptr().cast(), core::ptr::null(), core::ptr::null(), 0, core::ptr::null())
        };
        assert_eq!(code, ERROR_INVALID_HANDLE);
    }
}
