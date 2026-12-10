//! The `ext-ms-win-rtcore-ntuser-*` API sets: windows and messages, natively.
//!
//! The title imports the ANSI variants of the window API. larp-winapi cannot
//! depend on larp-winsys (larp-winsys depends on it), so these are thin
//! `extern "win64"` wrappers over this crate's own [`crate::Win32::ui`]
//! module: the same window table, message queue and class table every other
//! window call uses, so a handle and a posted message stay consistent
//! whichever spelling the title reaches for.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms
)]

use core::ffi::c_void;

use crate::Win32::Foundation::{BOOL, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use crate::Win32::ui::{
    DefWindowProcW, DispatchMessageW, MSG, PeekMessageW, RegisterClassExW, SHOW_WINDOW_CMD,
    ShowWindow as ShowWindowW, TranslateMessage as TranslateMessageW, WNDCLASS_STYLES, WNDCLASSEXW,
    WNDPROC,
};

/// `WNDCLASSEXA`: the wide `WNDCLASSEXW` with narrow class and menu names.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WNDCLASSEXA {
    pub cbSize: u32,
    pub style: WNDCLASS_STYLES,
    pub lpfnWndProc: WNDPROC,
    pub cbClsExtra: i32,
    pub cbWndExtra: i32,
    pub hInstance: HINSTANCE,
    pub hIcon: *mut c_void,
    pub hCursor: *mut c_void,
    pub hbrBackground: *mut c_void,
    pub lpszMenuName: *const u8,
    pub lpszClassName: *const u8,
    pub hIconSm: *mut c_void,
}

fn narrow_to_wide(text: *const u8) -> Vec<u16> {
    if text.is_null() {
        return Vec::new();
    }
    // SAFETY: the caller passed a NUL-terminated narrow string.
    let bytes = unsafe { std::ffi::CStr::from_ptr(text.cast()) }.to_bytes();
    let mut wide: Vec<u16> = bytes.iter().map(|&byte| u16::from(byte)).collect();
    wide.push(0);
    wide
}

/// `RegisterClassExA`: registers a class under its narrow name.
pub unsafe extern "win64" fn RegisterClassExA(class: *const WNDCLASSEXA) -> u16 {
    if class.is_null() {
        return 0;
    }
    // SAFETY: the caller passed a live WNDCLASSEXA (checked above).
    let class = unsafe { &*class };
    let class_name = narrow_to_wide(class.lpszClassName);
    let menu_name = narrow_to_wide(class.lpszMenuName);
    let wide = WNDCLASSEXW {
        cbSize: class.cbSize,
        style: class.style,
        lpfnWndProc: class.lpfnWndProc,
        cbClsExtra: class.cbClsExtra,
        cbWndExtra: class.cbWndExtra,
        hInstance: class.hInstance,
        hIcon: class.hIcon,
        hCursor: class.hCursor,
        hbrBackground: class.hbrBackground,
        lpszMenuName: if class.lpszMenuName.is_null() {
            crate::core::PCWSTR(core::ptr::null())
        } else {
            crate::core::PCWSTR(menu_name.as_ptr())
        },
        lpszClassName: crate::core::PCWSTR(class_name.as_ptr()),
        hIconSm: class.hIconSm,
    };
    // SAFETY: a live WNDCLASSEXW on this stack, for the call.
    unsafe { RegisterClassExW(&wide) }
}

/// `DefWindowProcA`: the default handling (nothing here), as the wide call.
pub unsafe extern "win64" fn DefWindowProcA(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// `TranslateMessage`.
pub unsafe extern "win64" fn TranslateMessage(message: *const MSG) -> BOOL {
    unsafe { TranslateMessageW(message) }
}

/// `DispatchMessageA`: sends the message to its window procedure. The
/// facade's message carries no text, so the ANSI and wide forms are the same.
pub unsafe extern "win64" fn DispatchMessageA(message: *const MSG) -> LRESULT {
    unsafe { DispatchMessageW(message) }
}

/// `PeekMessageA`: the next posted message, without waiting.
pub unsafe extern "win64" fn PeekMessageA(
    message: *mut MSG,
    hwnd: HWND,
    filter_min: u32,
    filter_max: u32,
    remove: u32,
) -> BOOL {
    let filtered = if hwnd.0.is_null() { None } else { Some(hwnd) };
    unsafe { PeekMessageW(message, filtered, filter_min, filter_max, remove) }
}

/// `ShowWindow`: shows or hides a window of the shared table.
pub unsafe extern "win64" fn ShowWindow(hwnd: HWND, command: i32) -> BOOL {
    unsafe { ShowWindowW(hwnd, SHOW_WINDOW_CMD(command)) }
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "RegisterClassExA" => Some(RegisterClassExA as *const () as usize),
        "DefWindowProcA" => Some(DefWindowProcA as *const () as usize),
        "TranslateMessage" => Some(TranslateMessage as *const () as usize),
        "DispatchMessageA" => Some(DispatchMessageA as *const () as usize),
        "PeekMessageA" => Some(PeekMessageA as *const () as usize),
        "ShowWindow" => Some(ShowWindow as *const () as usize),
        _ => None,
    }
}
