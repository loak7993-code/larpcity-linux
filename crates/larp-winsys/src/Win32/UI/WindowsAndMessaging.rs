//! `Win32::UI::WindowsAndMessaging`: windows, messages and dialogs, raw.
//!
//! The window table is [`larp_winapi`]'s `windows`-shaped one; these are the
//! plain-alias signatures `windows-sys` has, converting at the edge. There
//! is no real window system behind it (the table only keeps bookkeeping),
//! and the dialog and property calls are stubbed.

#![allow(non_snake_case, non_upper_case_globals, non_camel_case_types)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use larp_winapi::Win32::ui as host;
use larp_winapi::core as host_core;

pub use crate::Win32::Foundation::HMENU;
use crate::Win32::Foundation::{
    BOOL, FALSE, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, PCSTR, PCWSTR, POINT, PWSTR, RECT,
    TRUE, WPARAM,
};

pub type WINDOW_STYLE = u32;
pub type WINDOW_EX_STYLE = u32;
pub type SET_WINDOW_POS_FLAGS = u32;
pub type WINDOW_LONG_PTR_INDEX = i32;
pub type SYSTEM_PARAMETERS_INFO_ACTION = u32;
pub type SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS = u32;
pub type MESSAGEBOX_RESULT = i32;
pub type WNDCLASS_STYLES = u32;

/// A window's procedure.
pub type WNDPROC = Option<
    unsafe extern "system" fn(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT,
>;
/// A dialog's procedure.
pub type DLGPROC =
    Option<unsafe extern "system" fn(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> isize>;

/// An ANSI window class.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WNDCLASSA {
    pub style: WNDCLASS_STYLES,
    pub lpfnWndProc: WNDPROC,
    pub cbClsExtra: i32,
    pub cbWndExtra: i32,
    pub hInstance: HINSTANCE,
    pub hIcon: HANDLE,
    pub hCursor: HANDLE,
    pub hbrBackground: HANDLE,
    pub lpszMenuName: PCSTR,
    pub lpszClassName: PCSTR,
}

impl Default for WNDCLASSA {
    fn default() -> Self {
        // SAFETY: every field is plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// A dialog box template header.
#[repr(C, packed(2))]
#[derive(Clone, Copy, Default)]
pub struct DLGTEMPLATE {
    pub style: u32,
    pub dwExtendedStyle: u32,
    pub cdit: u16,
    pub x: i16,
    pub y: i16,
    pub cx: i16,
    pub cy: i16,
}

pub const WM_NULL: u32 = 0x0000;
pub const WM_DESTROY: u32 = 0x0002;
pub const WM_MOVE: u32 = 0x0003;
pub const WM_SIZE: u32 = 0x0005;
pub const WM_ACTIVATE: u32 = 0x0006;
pub const WM_SETFOCUS: u32 = 0x0007;
pub const WM_KILLFOCUS: u32 = 0x0008;
pub const WM_PAINT: u32 = 0x000F;
pub const WM_SETTINGCHANGE: u32 = 0x001A;
pub const WM_SETCURSOR: u32 = 0x0020;
pub const WM_INPUT: u32 = 0x00FF;
pub const WM_KEYDOWN: u32 = 0x0100;
pub const WM_SYSKEYDOWN: u32 = 0x0104;
pub const WM_INITDIALOG: u32 = 0x0110;
pub const WM_COMMAND: u32 = 0x0111;
pub const WM_SYSCOMMAND: u32 = 0x0112;
pub const WM_MOUSEMOVE: u32 = 0x0200;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_LBUTTONUP: u32 = 0x0202;
pub const WM_RBUTTONDOWN: u32 = 0x0204;
pub const WM_RBUTTONUP: u32 = 0x0205;
pub const WM_MBUTTONDOWN: u32 = 0x0207;
pub const WM_MBUTTONUP: u32 = 0x0208;
pub const WM_MOUSEWHEEL: u32 = 0x020A;
pub const WM_XBUTTONDOWN: u32 = 0x020B;
pub const WM_XBUTTONUP: u32 = 0x020C;
pub const WM_NCDESTROY: u32 = 0x0082;
pub const WM_APP: u32 = 0x8000;

pub const SC_CLOSE: u32 = 0xF060;
pub const SC_KEYMENU: u32 = 0xF100;

pub const HTCLIENT: u32 = 1;
pub const HTCAPTION: u32 = 2;
pub const HTLEFT: u32 = 10;

pub const GWLP_WNDPROC: WINDOW_LONG_PTR_INDEX = -4;
pub const GWLP_USERDATA: WINDOW_LONG_PTR_INDEX = -21;

pub const SWP_NOSIZE: SET_WINDOW_POS_FLAGS = 0x0001;
pub const SWP_NOMOVE: SET_WINDOW_POS_FLAGS = 0x0002;
pub const SWP_NOZORDER: SET_WINDOW_POS_FLAGS = 0x0004;
pub const SWP_NOACTIVATE: SET_WINDOW_POS_FLAGS = 0x0010;
pub const SWP_FRAMECHANGED: SET_WINDOW_POS_FLAGS = 0x0020;

pub const SPI_GETWORKAREA: SYSTEM_PARAMETERS_INFO_ACTION = 0x0030;

pub const IDOK: MESSAGEBOX_RESULT = 1;
pub const IDCANCEL: MESSAGEBOX_RESULT = 2;

pub const BS_PUSHBUTTON: i32 = 0;
pub const BS_DEFPUSHBUTTON: i32 = 1;
pub const DS_CENTER: i32 = 0x0800;
pub const DS_MODALFRAME: i32 = 0x0080;
pub const DS_SETFOREGROUND: i32 = 0x0200;
pub const ES_AUTOHSCROLL: i32 = 0x0080;

pub const WS_BORDER: WINDOW_STYLE = 0x0080_0000;
pub const WS_CAPTION: WINDOW_STYLE = 0x00C0_0000;
pub const WS_CHILD: WINDOW_STYLE = 0x4000_0000;
pub const WS_POPUP: WINDOW_STYLE = 0x8000_0000;
pub const WS_SYSMENU: WINDOW_STYLE = 0x0008_0000;
pub const WS_TABSTOP: WINDOW_STYLE = 0x0001_0000;
pub const WS_VISIBLE: WINDOW_STYLE = 0x1000_0000;
pub const WS_OVERLAPPEDWINDOW: WINDOW_STYLE = 0x00CF_0000;
pub const WS_EX_TOPMOST: WINDOW_EX_STYLE = 0x0000_0008;

/// A message.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MSG {
    pub hwnd: HWND,
    pub message: u32,
    pub wParam: WPARAM,
    pub lParam: LPARAM,
    pub time: u32,
    pub pt: POINT,
}

/// `PeekMessageW`'s remove flag.
pub const PM_REMOVE: u32 = 0x0001;
/// `PeekMessageW`'s no-remove flag.
pub const PM_NOREMOVE: u32 = 0x0000;

/// Takes a message if one is queued. Stubbed: the window table keeps no
/// queue in this face, so there is none; returns 0.
///
/// # Safety
/// As Win32: `lpmsg` must be writable when a message is returned.
pub unsafe fn PeekMessageW(
    _lpmsg: *mut MSG,
    _hwnd: HWND,
    _wmsgfiltermin: u32,
    _wmsgfiltermax: u32,
    _wremovemsg: u32,
) -> BOOL {
    FALSE
}

/// Translates a message: nothing here.
///
/// # Safety
/// As Win32: `lpmsg` is not read.
pub unsafe fn TranslateMessage(_lpmsg: *const MSG) -> BOOL {
    FALSE
}

/// Dispatches a message: nothing here.
///
/// # Safety
/// As Win32: `lpmsg` is not read.
pub unsafe fn DispatchMessageW(_lpmsg: *const MSG) -> LRESULT {
    0
}

fn to_host(hwnd: HWND) -> larp_winapi::Win32::Foundation::HWND {
    larp_winapi::Win32::Foundation::HWND(hwnd)
}

fn ansi_to_wide(text: PCSTR) -> Vec<u16> {
    if text.is_null() {
        return vec![0];
    }
    // SAFETY: by the Win32 contract, a NUL-terminated string.
    let text = unsafe { std::ffi::CStr::from_ptr(text.cast()) };
    text.to_string_lossy().encode_utf16().chain([0]).collect()
}

/// Per-window slots this face keeps (`GWLP_WNDPROC`, `GWLP_USERDATA`): the
/// window table of [`larp_winapi`] does not.
fn slots() -> &'static Mutex<HashMap<usize, isize>> {
    static SLOTS: OnceLock<Mutex<HashMap<usize, isize>>> = OnceLock::new();
    SLOTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The key of a slot: the window and the index.
fn slot_key(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX) -> usize {
    hwnd as usize ^ (index as usize) << 48
}

/// Creates a window. It is recorded in the window table; no window is drawn.
///
/// # Safety
/// As Win32: the strings must be NUL-terminated and the handles valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn CreateWindowExW(
    dwexstyle: WINDOW_EX_STYLE,
    lpclassname: PCWSTR,
    lpwindowname: PCWSTR,
    dwstyle: WINDOW_STYLE,
    x: i32,
    y: i32,
    nwidth: i32,
    nheight: i32,
    hwndparent: HWND,
    hmenu: HMENU,
    hinstance: HINSTANCE,
    lpparam: *const c_void,
) -> HWND {
    let made = unsafe {
        host::CreateWindowExW(
            host::WINDOW_EX_STYLE(dwexstyle),
            host_core::PCWSTR(lpclassname),
            host_core::PCWSTR(lpwindowname),
            host::WINDOW_STYLE(dwstyle),
            x,
            y,
            nwidth,
            nheight,
            (!hwndparent.is_null()).then(|| to_host(hwndparent)),
            (!hmenu.is_null()).then_some(hmenu),
            (!hinstance.is_null()).then_some(hinstance),
            (!lpparam.is_null()).then_some(lpparam),
        )
    };
    made.map_or(core::ptr::null_mut(), |h| h.0)
}

/// [`CreateWindowExW`] with an ANSI class and window name.
///
/// # Safety
/// As [`CreateWindowExW`]; the strings are NUL-terminated ANSI.
#[allow(clippy::too_many_arguments)]
pub unsafe fn CreateWindowExA(
    dwexstyle: WINDOW_EX_STYLE,
    lpclassname: PCSTR,
    lpwindowname: PCSTR,
    dwstyle: WINDOW_STYLE,
    x: i32,
    y: i32,
    nwidth: i32,
    nheight: i32,
    hwndparent: HWND,
    hmenu: HMENU,
    hinstance: HINSTANCE,
    lpparam: *const c_void,
) -> HWND {
    let class = ansi_to_wide(lpclassname);
    let name = ansi_to_wide(lpwindowname);
    unsafe {
        CreateWindowExW(
            dwexstyle,
            class.as_ptr(),
            name.as_ptr(),
            dwstyle,
            x,
            y,
            nwidth,
            nheight,
            hwndparent,
            hmenu,
            hinstance,
            lpparam,
        )
    }
}

/// Registers an ANSI window class in the window table. Returns 1 (the one
/// class table's atom), 0 for a null class.
///
/// # Safety
/// As Win32: `lpwndclass` must point to a live `WNDCLASSA`.
pub unsafe fn RegisterClassA(lpwndclass: *const WNDCLASSA) -> u16 {
    if lpwndclass.is_null() {
        return 0;
    }
    // SAFETY: the caller passed a live structure (checked above).
    let class = unsafe { &*lpwndclass };
    let name = ansi_to_wide(class.lpszClassName);
    let ex = host::WNDCLASSEXW {
        // The two procedure types have the same ABI (raw versus newtype
        // arguments).
        lpfnWndProc: unsafe {
            core::mem::transmute::<WNDPROC, host::WNDPROC>(class.lpfnWndProc)
        },
        hInstance: class.hInstance,
        lpszClassName: host_core::PCWSTR(name.as_ptr()),
        ..Default::default()
    };
    // SAFETY: a live class structure for the call.
    unsafe { host::RegisterClassExW(&ex) }
}

/// Unregisters a class. The table keeps classes for the process's life, so
/// this reports success without removing anything.
///
/// # Safety
/// As Win32: the strings are not read.
pub unsafe fn UnregisterClassA(_lpclassname: PCSTR, _hinstance: HINSTANCE) -> BOOL {
    TRUE
}

/// Destroys a window in the table.
///
/// # Safety
/// As Win32: `hwnd` is only looked up.
pub unsafe fn DestroyWindow(hwnd: HWND) -> BOOL {
    unsafe { host::DestroyWindow(to_host(hwnd)).0 }
}

/// The thread and process that own a window.
///
/// # Safety
/// As Win32: the out pointer, when non-null, must be writable.
pub unsafe fn GetWindowThreadProcessId(_hwnd: HWND, lpdwprocessid: *mut u32) -> u32 {
    if lpdwprocessid.is_null() {
        return 0;
    }
    // The window table is this process's: the owner is this process.
    // SAFETY: checked above.
    unsafe { lpdwprocessid.write(std::process::id()) };
    // A stable per-process thread number, as Win32 returns a thread id.
    unsafe { crate::Win32::System::Threading::GetCurrentThreadId() }
}

/// The foreground window: none, as no window is ever shown.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn GetForegroundWindow() -> HWND {
    unsafe { host::GetForegroundWindow().0 }
}

/// A window's client rectangle from the table; all zero if the window is
/// unknown.
///
/// # Safety
/// As Win32: `lprect` must be writable.
pub unsafe fn GetClientRect(hwnd: HWND, lprect: *mut RECT) -> BOOL {
    if lprect.is_null() {
        return FALSE;
    }
    let mut rect = larp_winapi::Win32::Foundation::RECT::default();
    // SAFETY: a local RECT.
    let made = unsafe { host::GetClientRect(to_host(hwnd), &mut rect) };
    // SAFETY: checked above.
    unsafe {
        lprect.write(RECT {
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
        })
    };
    made.map_or(FALSE, |_| TRUE)
}

/// A long value of a window: the style is not kept here, so only the slots
/// this face wrote (`GWLP_WNDPROC`, `GWLP_USERDATA`) have values.
///
/// # Safety
/// As Win32: `hwnd` is only looked up.
pub unsafe fn GetWindowLongPtrW(hwnd: HWND, nindex: WINDOW_LONG_PTR_INDEX) -> isize {
    slots()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&slot_key(hwnd, nindex))
        .copied()
        .unwrap_or(0)
}

/// Sets a long value of a window (see [`GetWindowLongPtrW`]); returns the
/// old one.
///
/// # Safety
/// As Win32: `hwnd` is only looked up.
pub unsafe fn SetWindowLongPtrW(hwnd: HWND, nindex: WINDOW_LONG_PTR_INDEX, dwnewlong: isize) -> isize {
    slots()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(slot_key(hwnd, nindex), dwnewlong)
        .unwrap_or(0)
}

/// Moves or sizes a window in the table.
///
/// # Safety
/// As Win32: the handles are only looked up.
#[allow(clippy::too_many_arguments)]
pub unsafe fn SetWindowPos(
    hwnd: HWND,
    hwndinsertafter: HWND,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    uflags: SET_WINDOW_POS_FLAGS,
) -> BOOL {
    let after = (!hwndinsertafter.is_null()).then(|| to_host(hwndinsertafter));
    unsafe {
        host::SetWindowPos(
            to_host(hwnd),
            after,
            x,
            y,
            cx,
            cy,
            host::SET_WINDOW_POS_FLAGS(uflags),
        )
    }
    .map_or(FALSE, |_| TRUE)
}

/// Sends a message to a window's procedure.
///
/// # Safety
/// As Win32: the procedure registered for the window is called.
pub unsafe fn SendMessageW(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let w = larp_winapi::Win32::Foundation::WPARAM(wparam);
    let l = larp_winapi::Win32::Foundation::LPARAM(lparam);
    unsafe { host::SendMessageW(to_host(hwnd), msg, w, l) }.0
}

/// The default procedure: nothing.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn DefWindowProcW(_hwnd: HWND, _msg: u32, _wparam: WPARAM, _lparam: LPARAM) -> LRESULT {
    0
}

/// The ANSI default procedure: nothing.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn DefWindowProcA(_hwnd: HWND, _msg: u32, _wparam: WPARAM, _lparam: LPARAM) -> LRESULT {
    0
}

/// Calls the procedure `lpprevwndfunc` (the window's real one, saved by a
/// subclassing hook), or the default procedure for none.
///
/// # Safety
/// As Win32: the procedure must be a live window procedure.
pub unsafe fn CallWindowProcW(
    lpprevwndfunc: WNDPROC,
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match lpprevwndfunc {
        Some(procedure) => unsafe { procedure(hwnd, msg, wparam, lparam) },
        None => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// A window property. Properties are not kept here: null.
///
/// # Safety
/// As Win32: the string must be NUL-terminated.
pub unsafe fn GetPropW(_hwnd: HWND, _lpstring: PCWSTR) -> HANDLE {
    core::ptr::null_mut()
}

/// A window's text length: 0 (no text is kept in this face).
///
/// # Safety
/// As Win32: `hwnd` is only looked up.
pub unsafe fn GetWindowTextLengthW(_hwnd: HWND) -> i32 {
    0
}

/// A window's text: none is kept in this face, so 0 is returned.
///
/// # Safety
/// As Win32: `lpstring` must be writable for `nmaxcount` units.
pub unsafe fn GetWindowTextW(_hwnd: HWND, _lpstring: PWSTR, _nmaxcount: i32) -> i32 {
    0
}

/// A dialog's control: the dialog table has no controls, so null.
///
/// # Safety
/// As Win32: `hdlg` is only looked up.
pub unsafe fn GetDlgItem(_hdlg: HWND, _niddlgitem: i32) -> HWND {
    core::ptr::null_mut()
}

/// Ends a dialog. Stubbed: the dialog machinery is Windows' (it runs a
/// message loop); returns success without doing anything.
///
/// # Safety
/// As Win32: `hdlg` is not dereferenced here.
pub unsafe fn EndDialog(_hdlg: HWND, _nresult: isize) -> BOOL {
    TRUE
}

/// Runs a modal dialog from an in-memory template. Stubbed on Linux (there
/// is no dialog manager): returns -1, as Windows does when it fails.
///
/// # Safety
/// As Win32: the template and procedure must be valid.
pub unsafe fn DialogBoxIndirectParamW(
    _hinstance: HINSTANCE,
    _hdialogtemplate: *const DLGTEMPLATE,
    _hwndparent: HWND,
    _lpdialogfunc: DLGPROC,
    _dwinitparam: LPARAM,
) -> isize {
    -1
}

/// Sets the mouse cursor. Stubbed: there is no cursor here; null.
///
/// # Safety
/// As Win32: `hcursor` is only recorded on Windows.
pub unsafe fn SetCursor(_hcursor: HANDLE) -> HANDLE {
    core::ptr::null_mut()
}

/// Shows or hides the cursor, counting as Windows does. Stubbed: returns
/// the old count (0).
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn ShowCursor(_bshow: BOOL) -> i32 {
    0
}

/// Confines the cursor. Stubbed: no cursor; fails.
///
/// # Safety
/// As Win32: `lprect` is not read.
pub unsafe fn ClipCursor(_lprect: *const RECT) -> BOOL {
    FALSE
}

/// Moves the cursor. Stubbed: no cursor; fails.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn SetCursorPos(_x: i32, _y: i32) -> BOOL {
    FALSE
}

/// Reads or sets a system-wide parameter.
///
/// Stubbed on Linux: `SPI_GETWORKAREA` zeroes the rectangle and reports
/// failure, so callers keep their own size; nothing else is changed.
///
/// # Safety
/// As Win32: `pvparam` must be as the action requires.
pub unsafe fn SystemParametersInfoW(
    _uiaction: SYSTEM_PARAMETERS_INFO_ACTION,
    _uiparam: u32,
    pvparam: *mut c_void,
    _fwinini: SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
) -> BOOL {
    if !pvparam.is_null() {
        // SAFETY: for `SPI_GETWORKAREA` the caller passes a writable RECT.
        unsafe { pvparam.cast::<RECT>().write(RECT::default()) };
    }
    FALSE
}
