//! `Win32::UI::WindowsAndMessaging` and `Win32::UI::Input::KeyboardAndMouse`:
//! windows, messages and the keyboard.
//!
//! A window handle is an id in a process-wide table, and the message loop,
//! posted messages and window styles behave as Windows' do. On Linux each
//! window is also a real X11 window ([`larp_window::Window`], opened when a
//! display is reachable), so an `HWND` names a live window a Vulkan surface
//! can be made on; without a display the table entry still exists and
//! nothing is drawn. The keyboard is not read, and the remaining window
//! calls are local bookkeeping.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// The `windows` face: `PCWSTR` is the newtype, as in the real crate.
use crate::core::PCWSTR;
use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_PARAMETER, FALSE, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, POINT,
    RECT, SetLastError, TRUE, WPARAM,
};

/// A window style (`WS_*`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WINDOW_STYLE(pub u32);

impl core::ops::BitOr for WINDOW_STYLE {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitAnd for WINDOW_STYLE {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl WINDOW_STYLE {
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// An extended window style (`WS_EX_*`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WINDOW_EX_STYLE(pub u32);

impl core::ops::BitOr for WINDOW_EX_STYLE {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A window class style (`CS_*`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WNDCLASS_STYLES(pub u32);

/// Flags of `SetWindowPos`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SET_WINDOW_POS_FLAGS(pub u32);

impl core::ops::BitOr for SET_WINDOW_POS_FLAGS {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// What `GetWindowLongPtrW`/`SetWindowLongPtrW` read or write.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WINDOW_LONG_PTR_INDEX(pub i32);

/// What `ShowWindow` does.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SHOW_WINDOW_CMD(pub i32);

/// An icon handle.
pub type HICON = HANDLE;
/// A cursor handle.
pub type HCURSOR = HANDLE;
/// A brush handle.
pub type HBRUSH = HANDLE;
/// A menu handle.
pub type HMENU = HANDLE;

/// A window's procedure.
pub type WNDPROC = Option<
    unsafe extern "system" fn(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT,
>;
/// A window enumeration callback.
pub type WNDENUMPROC =
    Option<unsafe extern "system" fn(hwnd: HWND, lparam: LPARAM) -> crate::core::BOOL>;

/// A registered window class.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WNDCLASSEXW {
    pub cbSize: u32,
    pub style: WNDCLASS_STYLES,
    pub lpfnWndProc: WNDPROC,
    pub cbClsExtra: i32,
    pub cbWndExtra: i32,
    pub hInstance: HINSTANCE,
    pub hIcon: HICON,
    pub hCursor: HCURSOR,
    pub hbrBackground: HBRUSH,
    pub lpszMenuName: PCWSTR,
    pub lpszClassName: PCWSTR,
    pub hIconSm: HICON,
}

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

/// Flags of a window's placement.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WINDOWPLACEMENT_FLAGS(pub u32);

/// How a window was placed, for `Get/SetWindowPlacement`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WINDOWPLACEMENT {
    pub length: u32,
    pub flags: WINDOWPLACEMENT_FLAGS,
    pub showCmd: u32,
    pub ptMinPosition: POINT,
    pub ptMaxPosition: POINT,
    pub rcNormalPosition: RECT,
}

// Window styles.
pub const WS_OVERLAPPEDWINDOW: WINDOW_STYLE = WINDOW_STYLE(0x00CF_0000);
pub const WS_VISIBLE: WINDOW_STYLE = WINDOW_STYLE(0x1000_0000);

pub const WS_EX_DLGMODALFRAME: WINDOW_EX_STYLE = WINDOW_EX_STYLE(0x0000_0001);
pub const WS_EX_WINDOWEDGE: WINDOW_EX_STYLE = WINDOW_EX_STYLE(0x0000_0100);
pub const WS_EX_CLIENTEDGE: WINDOW_EX_STYLE = WINDOW_EX_STYLE(0x0000_0200);
pub const WS_EX_STATICEDGE: WINDOW_EX_STYLE = WINDOW_EX_STYLE(0x0002_0000);

// SetWindowPos flags.
pub const SWP_NOSIZE: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0001);
pub const SWP_NOMOVE: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0002);
pub const SWP_NOZORDER: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0004);
pub const SWP_NOACTIVATE: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0010);
pub const SWP_FRAMECHANGED: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0020);
pub const SWP_NOOWNERZORDER: SET_WINDOW_POS_FLAGS = SET_WINDOW_POS_FLAGS(0x0200);

// Window long indexes.
pub const GWL_STYLE: WINDOW_LONG_PTR_INDEX = WINDOW_LONG_PTR_INDEX(-16);
pub const GWL_EXSTYLE: WINDOW_LONG_PTR_INDEX = WINDOW_LONG_PTR_INDEX(-20);

// Special window handles.
pub const HWND_TOP: HWND = HWND(core::ptr::null_mut());
pub const HWND_TOPMOST: HWND = HWND(-1isize as *mut core::ffi::c_void);
pub const HWND_NOTOPMOST: HWND = HWND(-2isize as *mut core::ffi::c_void);
pub const HWND_MESSAGE: HWND = HWND(-3isize as *mut core::ffi::c_void);

/// A default placement coordinate.
pub const CW_USEDEFAULT: i32 = i32::MIN;

// Messages.
pub const WM_ACTIVATE: u32 = 0x0006;
pub const WM_SYSKEYDOWN: u32 = 0x0104;
pub const WM_SYSCHAR: u32 = 0x0106;
pub const WM_SYSCOMMAND: u32 = 0x0112;
pub const WM_MOUSEMOVE: u32 = 0x0200;
pub const WM_LBUTTONDOWN: u32 = 0x0201;
pub const WM_APP: u32 = 0x8000;

// System commands.
pub const SC_KEYMENU: u32 = 0xF100;
pub const SC_RESTORE: u32 = 0xF120;

/// `WM_ACTIVATE`'s inactive code.
pub const WA_INACTIVE: u32 = 0;

/// The arrow cursor's resource id.
pub const IDC_ARROW: PCWSTR = PCWSTR(32512 as *const u16);

/// Show the window.
pub const SW_SHOW: SHOW_WINDOW_CMD = SHOW_WINDOW_CMD(5);
/// Hide the window.
pub const SW_HIDE: SHOW_WINDOW_CMD = SHOW_WINDOW_CMD(0);

/// One window of this process.
struct Window {
    visible: bool,
    client: (i32, i32),
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
    procedure: WNDPROC,
    title: Vec<u16>,
    /// The X11 window behind the handle, when a display connection could be
    /// opened. Shared with any swap chain presenting to the handle, which
    /// keeps the connection alive while its Vulkan surface exists.
    native: Option<Arc<NativeWindow>>,
}

/// The X11 window (and the display connection it owns) behind an `HWND`.
pub struct NativeWindow(larp_window::Window);

// SAFETY: every use of the window, including its Xlib connection, happens
// under the window table's mutex (or through a swap chain that holds this
// same mutex-serialized object), so no two threads touch the connection at
// once; the value is moved between owners, never shared concurrently.
unsafe impl Send for NativeWindow {}
// SAFETY: as `Send`: shared access only reads the Xlib handles (under the
// table's lock) or presents through the Vulkan swap chain, which serializes
// its own Xlib use; the window is not mutated through a shared reference.
unsafe impl Sync for NativeWindow {}

impl NativeWindow {
    /// The X11 window's client size.
    pub fn size(&self) -> (u32, u32) {
        self.0.size()
    }
}

/// The process's windows, by handle id.
fn windows() -> &'static Mutex<HashMap<usize, Window>> {
    static WINDOWS: OnceLock<Mutex<HashMap<usize, Window>>> = OnceLock::new();
    WINDOWS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Registered classes, by their wide name.
fn classes() -> &'static Mutex<HashMap<Vec<u16>, WNDPROC>> {
    static CLASSES: OnceLock<Mutex<HashMap<Vec<u16>, WNDPROC>>> = OnceLock::new();
    CLASSES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The messages posted to this process.
fn queue() -> &'static (Mutex<VecDeque<(usize, u32, usize, isize)>>, Condvar) {
    static QUEUE: OnceLock<(Mutex<VecDeque<(usize, u32, usize, isize)>>, Condvar)> =
        OnceLock::new();
    QUEUE.get_or_init(|| (Mutex::new(VecDeque::new()), Condvar::new()))
}

/// New window ids, away from the special negative handles.
fn next_window() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x2000);
    NEXT.fetch_add(4, Ordering::Relaxed)
}

/// The wide string at `text`, up to its NUL.
fn wide_to_vec(text: PCWSTR) -> Vec<u16> {
    if text.is_null() {
        return Vec::new();
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.0.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above and stop at the NUL.
    unsafe { core::slice::from_raw_parts(text.0, len) }.to_vec()
}

fn id(hwnd: HWND) -> usize {
    hwnd.0 as usize
}

/// Whether a handle names a window of this process.
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn IsWindow(hwnd: Option<HWND>) -> BOOL {
    let exists = hwnd.is_some_and(|hwnd| {
        windows()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&id(hwnd))
    });
    BOOL::from(exists)
}

/// Whether a window is visible.
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn IsWindowVisible(hwnd: HWND) -> BOOL {
    let visible = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id(hwnd))
        .is_some_and(|window| window.visible);
    BOOL::from(visible)
}

/// Calls `callback` for each window of this process, until it returns false.
///
/// # Safety
/// `callback` is called as the system would call it, and `lparam` is passed through untouched.
pub unsafe fn EnumWindows(callback: WNDENUMPROC, lparam: LPARAM) -> crate::core::Result<()> {
    let Some(callback) = callback else {
        return Ok(());
    };
    let handles: Vec<usize> = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .keys()
        .copied()
        .collect();
    for handle in handles {
        // SAFETY: a live window handle and the caller's parameter.
        if unsafe { callback(HWND(handle as *mut core::ffi::c_void), lparam) }.0 == 0 {
            break;
        }
    }
    Ok(())
}

/// The process id and thread id that made a window: always this one.
///
/// # Safety
/// `process_id`, when some, must be a writable `u32`.
pub unsafe fn GetWindowThreadProcessId(hwnd: HWND, process_id: Option<*mut u32>) -> u32 {
    let _ = hwnd;
    if let Some(process_id) = process_id {
        // SAFETY: the caller passed a writable out pointer.
        unsafe { *process_id = std::process::id() };
    }
    crate::Win32::System::Threading::GetCurrentThreadId()
}

/// The window in front, in this facade the first visible one.
///
/// # Safety
/// Nothing is dereferenced.
pub unsafe fn GetForegroundWindow() -> HWND {
    windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(_, window)| window.visible)
        .map_or(HWND(core::ptr::null_mut()), |(&handle, _)| {
            HWND(handle as *mut core::ffi::c_void)
        })
}

/// A window's client size.
///
/// # Safety
/// `rect` must be a writable `RECT`.
pub unsafe fn GetClientRect(hwnd: HWND, rect: *mut RECT) -> crate::core::Result<()> {
    if rect.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    }
    let client = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id(hwnd))
        .map(|window| window.client)
        .unwrap_or((0, 0));
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        *rect = RECT {
            left: 0,
            top: 0,
            right: client.0,
            bottom: client.1,
        }
    };
    Ok(())
}

/// Makes a window, from a class registered with [`RegisterClassExW`].
///
/// On Linux the window is also opened on the X server when a display is
/// reachable; otherwise the handle only lives in the window table, as before.
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `class_name` and `window_name` must be NUL-terminated wide strings; the other pointers are stored or ignored, never freed.
pub unsafe fn CreateWindowExW(
    ex_style: WINDOW_EX_STYLE,
    class_name: PCWSTR,
    window_name: PCWSTR,
    style: WINDOW_STYLE,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: Option<HWND>,
    menu: Option<HMENU>,
    instance: Option<HINSTANCE>,
    param: Option<*const core::ffi::c_void>,
) -> crate::core::Result<HWND> {
    let _ = (x, y, parent, menu, instance, param);
    let procedure = classes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&wide_to_vec(class_name))
        .copied()
        .flatten();
    // `CW_USEDEFAULT` asks the system to choose; a real window needs a size.
    let width = if width == CW_USEDEFAULT { 1280 } else { width.max(1) };
    let height = if height == CW_USEDEFAULT { 720 } else { height.max(1) };
    let title = wide_to_vec(window_name);
    let class = wide_to_vec(class_name);
    let caption = if title.is_empty() {
        String::from_utf16_lossy(&class)
    } else {
        String::from_utf16_lossy(&title)
    };
    // The X11 window is best effort: a process without a display (a test,
    // a server) still gets a working handle and message queue.
    let native = larp_window::Window::new(&caption, width as u32, height as u32)
        .ok()
        .map(|window| Arc::new(NativeWindow(window)));
    let handle = next_window();
    windows().lock().unwrap_or_else(|e| e.into_inner()).insert(
        handle,
        Window {
            visible: style.contains(WS_VISIBLE),
            client: (width, height),
            style: style.0 as isize,
            ex_style: ex_style.0 as isize,
            placement: WINDOWPLACEMENT::default(),
            procedure,
            title,
            native,
        },
    );
    Ok(HWND(handle as *mut core::ffi::c_void))
}

/// Registers a window class; its procedure is kept for the windows made
/// from it. Returns the class atom (1; there is one class table).
///
/// # Safety
/// `class` must point to a live `WNDCLASSEXW` for the call.
pub unsafe fn RegisterClassExW(class: *const WNDCLASSEXW) -> u16 {
    if class.is_null() {
        return 0;
    }
    // SAFETY: the caller passed a live structure (checked above).
    let class = unsafe { &*class };
    classes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(wide_to_vec(class.lpszClassName), class.lpfnWndProc);
    1
}

/// Destroys a window (on Linux, also its X11 window and display connection).
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn DestroyWindow(hwnd: HWND) -> BOOL {
    let removed = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id(hwnd));
    if removed.is_some() {
        // The X11 window closes here, outside the table's lock.
        drop(removed);
        queue().1.notify_all();
        TRUE
    } else {
        FALSE
    }
}

/// Shows or hides a window, returning whether it was visible before.
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn ShowWindow(hwnd: HWND, command: SHOW_WINDOW_CMD) -> BOOL {
    let mut windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get_mut(&id(hwnd)) else {
        return FALSE;
    };
    let was = window.visible;
    window.visible = command.0 != SW_HIDE.0;
    BOOL::from(was)
}

/// The style (or other long value) of a window.
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn GetWindowLongPtrW(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX) -> isize {
    let windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get(&id(hwnd)) else {
        return 0;
    };
    match index {
        GWL_STYLE => window.style,
        GWL_EXSTYLE => window.ex_style,
        _ => 0,
    }
}

/// Sets the style (or other long value) of a window, returning the old one.
///
/// # Safety
/// The handle is only looked up in the window table; no pointer is dereferenced.
pub unsafe fn SetWindowLongPtrW(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX, value: isize) -> isize {
    let mut windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get_mut(&id(hwnd)) else {
        return 0;
    };
    let slot = match index {
        GWL_STYLE => &mut window.style,
        GWL_EXSTYLE => &mut window.ex_style,
        _ => return 0,
    };
    core::mem::replace(slot, value)
}

/// A window's placement.
///
/// # Safety
/// `placement` must be a writable `WINDOWPLACEMENT`.
pub unsafe fn GetWindowPlacement(
    hwnd: HWND,
    placement: *mut WINDOWPLACEMENT,
) -> crate::core::Result<()> {
    if placement.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    }
    let windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get(&id(hwnd)) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    };
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *placement = window.placement };
    Ok(())
}

/// Puts a window back where a placement says.
///
/// # Safety
/// `placement` must point to a live `WINDOWPLACEMENT`.
pub unsafe fn SetWindowPlacement(
    hwnd: HWND,
    placement: *const WINDOWPLACEMENT,
) -> crate::core::Result<()> {
    if placement.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    }
    let mut windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get_mut(&id(hwnd)) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    };
    // SAFETY: the caller's pointer (checked above).
    window.placement = unsafe { *placement };
    Ok(())
}

/// Moves, sizes or restacks a window (all local bookkeeping: nothing is
/// drawn).
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The handles are ids read from the window table; nothing else is dereferenced.
pub unsafe fn SetWindowPos(
    hwnd: HWND,
    after: Option<HWND>,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: SET_WINDOW_POS_FLAGS,
) -> crate::core::Result<()> {
    let _ = (after, x, y);
    let mut windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get_mut(&id(hwnd)) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    };
    if flags.0 & SWP_NOSIZE.0 == 0 {
        window.client = (cx.max(0), cy.max(0));
    }
    Ok(())
}

/// The default handling of a message: nothing here.
///
/// # Safety
/// Message parameters are only passed through.
pub unsafe fn DefWindowProcW(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let _ = (hwnd, message, wparam, lparam);
    LRESULT(0)
}

/// Posts a message to a window's thread.
///
/// # Safety
/// The message is copied into the queue; nothing is dereferenced.
pub unsafe fn PostMessageW(
    hwnd: Option<HWND>,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> crate::core::Result<()> {
    let handle = hwnd.map_or(0, id);
    queue()
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((handle, message, wparam.0, lparam.0));
    queue().1.notify_all();
    Ok(())
}

/// Takes the next message, waiting while there are windows and none is
/// posted; returns 0 (WM_QUIT) once no window is left.
///
/// # Safety
/// `message` must be a writable `MSG`.
pub unsafe fn GetMessageW(
    message: *mut MSG,
    hwnd: Option<HWND>,
    filter_min: u32,
    filter_max: u32,
) -> BOOL {
    if message.is_null() {
        return BOOL(-1);
    }
    let _ = hwnd;
    let (queue_lock, posted) = queue();
    loop {
        // Asked before the queue is locked: no lock is ever held twice.
        let no_windows = windows()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        let mut queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = |code: u32| {
            (filter_min == 0 && filter_max == 0) || (filter_min..=filter_max).contains(&code)
        };
        if let Some(index) = queue.iter().position(|&(_, code, _, _)| wanted(code)) {
            let (window, code, wparam, lparam) = queue.remove(index).unwrap_or((0, 0, 0, 0));
            drop(queue);
            // SAFETY: the caller's out pointer (checked above).
            unsafe {
                *message = MSG {
                    hwnd: HWND(window as *mut core::ffi::c_void),
                    message: code,
                    wParam: WPARAM(wparam),
                    lParam: LPARAM(lparam),
                    time: 0,
                    pt: POINT::default(),
                }
            };
            return TRUE;
        }
        if no_windows {
            return FALSE;
        }
        queue = posted.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// `PeekMessageW`'s flag: leave the message in the queue.
pub const PM_NOREMOVE: u32 = 0;
/// `PeekMessageW`'s flag: take the message out of the queue.
pub const PM_REMOVE: u32 = 1;

/// Takes the next posted message without waiting, if one matches.
///
/// The ANSI message sets (`ext-ms-win-rtcore-ntuser-message-*`) answer
/// `PeekMessageA` through this one: the facade's `MSG` carries no text.
///
/// # Safety
/// `message` must be a writable `MSG`.
pub unsafe fn PeekMessageW(
    message: *mut MSG,
    hwnd: Option<HWND>,
    filter_min: u32,
    filter_max: u32,
    remove: u32,
) -> BOOL {
    if message.is_null() {
        return FALSE;
    }
    let _ = hwnd;
    let (queue_lock, _) = queue();
    let mut queue = queue_lock.lock().unwrap_or_else(|e| e.into_inner());
    let wanted = |code: u32| {
        (filter_min == 0 && filter_max == 0) || (filter_min..=filter_max).contains(&code)
    };
    let Some(index) = queue.iter().position(|&(_, code, _, _)| wanted(code)) else {
        return FALSE;
    };
    let (window, code, wparam, lparam) = if remove == PM_REMOVE {
        queue.remove(index).unwrap_or((0, 0, 0, 0))
    } else {
        queue[index]
    };
    drop(queue);
    // SAFETY: the caller's out pointer (checked above).
    unsafe {
        *message = MSG {
            hwnd: HWND(window as *mut core::ffi::c_void),
            message: code,
            wParam: WPARAM(wparam),
            lParam: LPARAM(lparam),
            time: 0,
            pt: POINT::default(),
        }
    };
    TRUE
}

/// Translates key messages into character messages (nothing here).
///
/// # Safety
/// `message` must point to a live `MSG` (it is not read here).
pub unsafe fn TranslateMessage(message: *const MSG) -> BOOL {
    let _ = message;
    FALSE
}

/// Sends a message to its window's procedure.
///
/// # Safety
/// `message` must point to a live `MSG`.
pub unsafe fn DispatchMessageW(message: *const MSG) -> LRESULT {
    if message.is_null() {
        return LRESULT(0);
    }
    // SAFETY: the caller passed a live message (checked above).
    let message = unsafe { *message };
    let procedure = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id(message.hwnd))
        .and_then(|window| window.procedure);
    match procedure {
        // SAFETY: a procedure registered for this window.
        Some(procedure) => unsafe {
            procedure(
                message.hwnd,
                message.message,
                message.wParam,
                message.lParam,
            )
        },
        None => LRESULT(0),
    }
}

/// A window's title (kept; the X11 title is set when the window is made).
///
/// # Safety
/// `text` must be a NUL-terminated wide string.
pub unsafe fn SetWindowTextW(hwnd: HWND, text: PCWSTR) -> crate::core::Result<()> {
    let title = wide_to_vec(text);
    if let Some(window) = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&id(hwnd))
    {
        window.title = title;
    }
    Ok(())
}

/// A window's title, read without going through its message queue.
///
/// # Safety
/// `pstring` is the caller's buffer; its length bounds how much is written.
pub unsafe fn InternalGetWindowText(hwnd: HWND, pstring: &mut [u16]) -> i32 {
    if pstring.is_empty() {
        return 0;
    }
    let windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(window) = windows.get(&id(hwnd)) else {
        return 0;
    };
    let count = window.title.len().min(pstring.len());
    pstring[..count].copy_from_slice(&window.title[..count]);
    count as i32
}

/// Adds a cursor to a class: the cursor resource id is the handle.
///
/// # Safety
/// `name` must be a NUL-terminated wide string, as on Windows.
pub unsafe fn LoadCursorW(
    instance: Option<HINSTANCE>,
    name: PCWSTR,
) -> crate::core::Result<HCURSOR> {
    let _ = instance;
    if name.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return Err(crate::core::Error::from_thread());
    }
    Ok(name.0 as usize as HCURSOR)
}

/// Fits a window rectangle around a client rectangle. The facade's windows
/// have no frame, so the rectangle is unchanged.
///
/// # Safety
/// `rect`, when not null, must be a live `RECT`.
pub unsafe fn AdjustWindowRect(
    rect: *mut RECT,
    style: WINDOW_STYLE,
    menu: bool,
) -> crate::core::Result<()> {
    let _ = (rect, style, menu);
    Ok(())
}

/// Sends a message and waits for the procedure's answer.
///
/// # Safety
/// The window procedure registered for the handle is called with these arguments.
pub unsafe fn SendMessageW(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let procedure = windows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id(hwnd))
        .and_then(|window| window.procedure);
    match procedure {
        // SAFETY: a procedure registered for this window.
        Some(procedure) => unsafe { procedure(hwnd, message, wparam, lparam) },
        None => LRESULT(0),
    }
}

/// The window-system instance extensions an `HWND`'s window needs before a
/// Vulkan surface can be made on it.
///
/// Empty when the window has no X11 connection (no display was reachable),
/// which callers read as "cannot present here".
pub fn instance_extensions(hwnd: HWND) -> Vec<&'static std::ffi::CStr> {
    let windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    let Some(native) = windows
        .get(&id(hwnd))
        .and_then(|window| window.native.as_ref())
    else {
        return Vec::new();
    };
    let (window, display) = native.0.raw_handles();
    larp_vk::swapchain::required_instance_extensions(&window, &display)
}

/// The X11 window behind an `HWND`, shared so a swap chain can keep the
/// display connection alive while its Vulkan surface exists.
pub fn native_window(hwnd: HWND) -> Option<Arc<NativeWindow>> {
    let windows = windows().lock().unwrap_or_else(|e| e.into_inner());
    windows
        .get(&id(hwnd))
        .and_then(|window| window.native.clone())
        // A console title presents on its one window; the handle it passes
        // there (the console's core-window handle, often 0) may name no
        // window this facade created, and that window is still the one to
        // present on.
        .or_else(|| windows.values().find_map(|window| window.native.clone()))
}

/// Makes a Vulkan surface for an `HWND`'s X11 window on `instance`.
///
/// `None` when the window has no X11 connection or the instance was not
/// made with the extensions [`instance_extensions`] asks for.
pub fn create_surface(
    hwnd: HWND,
    instance: &larp_vk::instance::Instance,
) -> Option<larp_vk::swapchain::Surface> {
    let native = native_window(hwnd)?;
    let (window, display) = native.0.raw_handles();
    larp_vk::swapchain::Surface::new(instance, &window, &display).ok()
}

/// The keyboard: `GetAsyncKeyState`, as `windows` spells it.
pub mod keyboard {
    /// Whether a key is down. There is no keyboard read here (no window
    /// system), so no key is ever down.
    ///
    /// # Safety
    /// As on Windows, though nothing is read here.
    pub unsafe fn GetAsyncKeyState(_key: i32) -> i16 {
        0
    }

    /// Whether a key is down, from the C library `termios` state: not
    /// implemented, no key is reported.
    ///
    /// # Safety
    /// As on Windows, though nothing is read here.
    pub unsafe fn GetKeyState(_key: i32) -> i16 {
        0
    }
}
