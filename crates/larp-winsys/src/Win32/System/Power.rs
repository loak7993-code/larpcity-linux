//! `Win32::System::Power`: power requests that keep the display on.
//!
//! A power request is a kernel object that asks Windows not to sleep or
//! blank the screen while a title runs. Linux has no such object through
//! this interface (the desktop's own inhibitors would be the way):
//! `PowerCreateRequest` fails with `ERROR_CALL_NOT_IMPLEMENTED`, and the
//! set/clear calls do nothing. A title that ignores the failure keeps
//! running; the display's own idle policy applies.

#![allow(non_snake_case, non_upper_case_globals)]

use crate::Win32::Foundation::{
    BOOL, ERROR_CALL_NOT_IMPLEMENTED, FALSE, HANDLE, INVALID_HANDLE_VALUE, set_last_error,
};
use crate::Win32::System::Threading::REASON_CONTEXT;

/// What a power request asks for.
pub type POWER_REQUEST_TYPE = i32;
pub const PowerRequestDisplayRequired: POWER_REQUEST_TYPE = 0;
pub const PowerRequestSystemRequired: POWER_REQUEST_TYPE = 1;
pub const PowerRequestAwayModeRequired: POWER_REQUEST_TYPE = 2;
pub const PowerRequestExecutionRequired: POWER_REQUEST_TYPE = 3;

/// Makes a power request object. Stubbed on Linux: fails with
/// `ERROR_CALL_NOT_IMPLEMENTED` and returns `INVALID_HANDLE_VALUE`.
///
/// # Safety
/// As Win32: `context` must point at a live `REASON_CONTEXT`; it is not
/// read here.
pub unsafe fn PowerCreateRequest(_context: *const REASON_CONTEXT) -> HANDLE {
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    INVALID_HANDLE_VALUE
}

/// Raises a request. Stubbed on Linux: fails, changing nothing.
///
/// # Safety
/// As Win32: `powerrequest` must be a request handle.
pub unsafe fn PowerSetRequest(
    _powerrequest: HANDLE,
    _requesttype: POWER_REQUEST_TYPE,
) -> BOOL {
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// Lowers a request. Stubbed on Linux: nothing was raised, so nothing is
/// done.
///
/// # Safety
/// As Win32: `powerrequest` must be a request handle.
pub unsafe fn PowerClearRequest(_powerrequest: HANDLE, _requesttype: POWER_REQUEST_TYPE) {}
