//! `Win32::UI::Input::KeyboardAndMouse`: key state and virtual-key mapping.
//!
//! No keyboard is read on Linux (no window system feeds one here), so no
//! key is ever down and no key maps; the functions keep Win32's shapes.

#![allow(non_snake_case, non_upper_case_globals)]

use crate::Win32::Foundation::HWND;

pub use larp_winapi::Win32::ui::keyboard::{GetAsyncKeyState, GetKeyState};

/// `MapVirtualKeyW`'s `uMapType`: a virtual-key code to a scan code.
pub const MAPVK_VK_TO_VSC: u32 = 0;
/// As [`MAPVK_VK_TO_VSC`], extended keys distinguished.
pub const MAPVK_VK_TO_VSC_EX: u32 = 4;

/// Maps a virtual-key code. Stubbed: returns 0 (no mapping), as Windows
/// does for a code it cannot map.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn MapVirtualKeyW(_ucode: u32, _umaptype: u32) -> u32 {
    0
}

/// Sets the keyboard focus. Stubbed: the window table has no focus, so the
/// previous focus (none) is returned.
///
/// # Safety
/// As Win32: `hwnd` is only recorded on Windows; nothing is dereferenced.
pub unsafe fn SetFocus(_hwnd: HWND) -> HWND {
    core::ptr::null_mut()
}
