//! `Win32::Graphics::Dwm`: the desktop window manager.
//!
//! Stubbed on Linux: there is no DWM. `DwmFlush` is a successful no-op
//! (there is no compositor queue to wait for); the attribute get/set calls
//! return `E_NOTIMPL` and write nothing. Documented TODO: map window
//! attributes onto the compositor larp uses.

use core::ffi::c_void;

use crate::Win32::Foundation::{E_NOTIMPL, HRESULT, HWND};

pub const DWMWA_EXTENDED_FRAME_BOUNDS: u32 = 9;
pub const DWMWA_CLOAKED: u32 = 14;
pub const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
pub const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;

/// Waits for the compositor to finish.
///
/// Stubbed: returns `S_OK` at once.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn DwmFlush() -> HRESULT {
    0
}

/// Reads a window attribute.
///
/// Stubbed: returns `E_NOTIMPL`, writes nothing.
///
/// # Safety
/// As Win32: `pvattribute` must be writable for `cbattribute` bytes.
pub unsafe fn DwmGetWindowAttribute(
    hwnd: HWND,
    dwattribute: u32,
    pvattribute: *mut c_void,
    cbattribute: u32,
) -> HRESULT {
    let _ = (hwnd, dwattribute, pvattribute, cbattribute);
    E_NOTIMPL
}

/// Sets a window attribute.
///
/// Stubbed: returns `E_NOTIMPL`, reads nothing.
///
/// # Safety
/// As Win32: `pvattribute` must be readable for `cbattribute` bytes.
pub unsafe fn DwmSetWindowAttribute(
    hwnd: HWND,
    dwattribute: u32,
    pvattribute: *const c_void,
    cbattribute: u32,
) -> HRESULT {
    let _ = (hwnd, dwattribute, pvattribute, cbattribute);
    E_NOTIMPL
}
