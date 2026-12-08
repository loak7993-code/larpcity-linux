//! `Win32::Graphics::Gdi`: handles, monitor information, and the text calls.
//!
//! There is no font rasterizer or display server behind this yet: the
//! monitor calls report none, and the drawing calls return null objects and
//! failure, which their callers handle by drawing nothing.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{BOOL, COLORREF, FALSE, HANDLE, HWND, PCWSTR, RECT, SIZE, TRUE};

/// A monitor handle, as `windows` spells it (the raw handle is `.0`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HMONITOR(pub *mut core::ffi::c_void);
/// A device context.
pub type HDC = HANDLE;
/// A GDI object.
pub type HGDIOBJ = HANDLE;
/// A font.
pub type HFONT = HANDLE;
/// A bitmap.
pub type HBITMAP = HANDLE;
/// A palette.
pub type HPALETTE = HANDLE;
/// A brush.
pub type HBRUSH = HANDLE;

/// Which monitor `MonitorFromWindow` picks.
pub type MONITOR_FROM_FLAGS = u32;
/// The nearest monitor.
pub const MONITOR_DEFAULTTONEAREST: MONITOR_FROM_FLAGS = 2;

/// What a monitor is.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MONITORINFO {
    pub cbSize: u32,
    pub rcMonitor: RECT,
    pub rcWork: RECT,
    pub dwFlags: u32,
}

/// The monitor a window is on.
///
/// Stub: with no display server there is no monitor to name, so null is
/// returned (callers handle it as "unknown").
///
/// # Safety
/// The handle is an id; nothing is dereferenced.
pub unsafe fn MonitorFromWindow(hwnd: HWND, flags: MONITOR_FROM_FLAGS) -> HMONITOR {
    let _ = (hwnd, flags);
    HMONITOR(core::ptr::null_mut())
}

/// A monitor's rectangle.
///
/// Stub: no monitor exists here ([`MonitorFromWindow`]), so it reports
/// failure.
///
/// # Safety
/// `info`, when it were written, must be a writable `MONITORINFO`.
pub unsafe fn GetMonitorInfoW(monitor: HMONITOR, info: *mut MONITORINFO) -> BOOL {
    let _ = (monitor, info);
    FALSE
}

/// How a DIB's bits are given to `CreateDIBSection`.
pub type DIB_USAGE = u32;
/// A DIB's color table is RGB.
pub const DIB_RGB_COLORS: DIB_USAGE = 0;
/// A bitmap's compression.
pub type BI_COMPRESSION = u32;
/// Uncompressed.
pub const BI_RGB: BI_COMPRESSION = 0;

/// One pixel of a color table.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RGBQUAD {
    pub rgbBlue: u8,
    pub rgbGreen: u8,
    pub rgbRed: u8,
    pub rgbReserved: u8,
}

/// A bitmap's header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BITMAPINFOHEADER {
    pub biSize: u32,
    pub biWidth: i32,
    pub biHeight: i32,
    pub biPlanes: u16,
    pub biBitCount: u16,
    pub biCompression: BI_COMPRESSION,
    pub biSizeImage: u32,
    pub biXPelsPerMeter: i32,
    pub biYPelsPerMeter: i32,
    pub biClrUsed: u32,
    pub biClrImportant: u32,
}

/// A bitmap's header and color table.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BITMAPINFO {
    pub bmiHeader: BITMAPINFOHEADER,
    pub bmiColors: [RGBQUAD; 1],
}

/// Text background mode.
pub type BACKGROUND_MODE = u32;
/// Leave the background alone.
pub const TRANSPARENT: BACKGROUND_MODE = 1;

/// A font's character set.
pub type FONT_CHARSET = u8;
/// The system's default.
pub const DEFAULT_CHARSET: FONT_CHARSET = 1;
/// A font's output precision.
pub type FONT_OUTPUT_PRECISION = u8;
/// TrueType only.
pub const OUT_TT_PRECIS: FONT_OUTPUT_PRECISION = 4;
/// A font's clipping precision.
pub type FONT_CLIP_PRECISION = u8;
/// The default clipping.
pub const CLIP_DEFAULT_PRECIS: FONT_CLIP_PRECISION = 0;
/// A font's quality.
pub type FONT_QUALITY = u8;
/// Antialiased glyphs.
pub const ANTIALIASED_QUALITY: FONT_QUALITY = 4;
/// A font's pitch.
pub type FONT_PITCH = u8;
/// Variable-width characters.
pub const VARIABLE_PITCH: FONT_PITCH = 2;
/// A font's family.
pub type FONT_FAMILY = u8;
/// The Swiss (sans-serif) family.
pub const FF_SWISS: FONT_FAMILY = 32;

/// Creates a memory device context.
///
/// Stub: no GDI is implemented, so it returns null (callers draw nothing).
///
/// # Safety
/// Nothing is dereferenced.
pub unsafe fn CreateCompatibleDC(hdc: HDC) -> HDC {
    let _ = hdc;
    core::ptr::null_mut()
}

/// Creates a DIB section.
///
/// Stub: returns null and no bits ([`CreateCompatibleDC`]).
///
/// # Safety
/// `bitmap_info` must be a valid `BITMAPINFO`; `bits`, when not null, must be writable for a pointer.
pub unsafe fn CreateDIBSection(
    hdc: HDC,
    bitmap_info: *const BITMAPINFO,
    usage: DIB_USAGE,
    bits: *mut *mut core::ffi::c_void,
    section: HANDLE,
    offset: u32,
) -> HBITMAP {
    let _ = (hdc, bitmap_info, usage, section, offset);
    if !bits.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *bits = core::ptr::null_mut() };
    }
    core::ptr::null_mut()
}

/// Selects an object into a device context.
///
/// Stub: returns null (the previous object is never needed since nothing
/// is drawn).
///
/// # Safety
/// The handles are opaque values; nothing is dereferenced.
pub unsafe fn SelectObject(hdc: HDC, object: HGDIOBJ) -> HGDIOBJ {
    let _ = (hdc, object);
    core::ptr::null_mut()
}

/// Sets the text background mode.
///
/// Stub: reports failure.
///
/// # Safety
/// The handle is an opaque value; nothing is dereferenced.
pub unsafe fn SetBkMode(hdc: HDC, mode: i32) -> i32 {
    let _ = (hdc, mode);
    0
}

/// Sets the text color.
///
/// Stub: reports the previous color as black.
///
/// # Safety
/// The handle is an opaque value; nothing is dereferenced.
pub unsafe fn SetTextColor(hdc: HDC, color: COLORREF) -> COLORREF {
    let _ = (hdc, color);
    0
}

/// The face name of the font selected in a device context.
///
/// Stub: no font is ever selected, so it returns 0 (no name).
///
/// # Safety
/// `name` must be writable for `count` wide units.
pub unsafe fn GetTextFaceW(hdc: HDC, count: i32, name: *mut u16) -> i32 {
    let _ = (hdc, count, name);
    0
}

/// Creates a font.
///
/// Stub: returns null (nothing can be drawn with it).
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `face` must be a NUL-terminated wide string.
pub unsafe fn CreateFontW(
    height: i32,
    width: i32,
    escapement: i32,
    orientation: i32,
    weight: i32,
    italic: u32,
    underline: u32,
    strike_out: u32,
    charset: u32,
    output_precision: u32,
    clip_precision: u32,
    quality: u32,
    pitch_and_family: u32,
    face: PCWSTR,
) -> HFONT {
    let _ = (
        height,
        width,
        escapement,
        orientation,
        weight,
        italic,
        underline,
        strike_out,
        charset,
        output_precision,
        clip_precision,
        quality,
        pitch_and_family,
        face,
    );
    core::ptr::null_mut()
}

/// The extent of a text in the selected font.
///
/// Stub: no font is selected, so the extent is zero and it reports failure.
///
/// # Safety
/// `text` must be valid for `count` units; `size` must be a writable `SIZE`.
pub unsafe fn GetTextExtentPoint32W(hdc: HDC, text: PCWSTR, count: i32, size: *mut SIZE) -> BOOL {
    let _ = (hdc, text, count);
    if !size.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *size = SIZE::default() };
    }
    FALSE
}

/// Draws a text.
///
/// Stub: nothing is drawn, so it reports failure.
///
/// # Safety
/// `text` must be valid for `count` wide units.
pub unsafe fn TextOutW(hdc: HDC, x: i32, y: i32, text: PCWSTR, count: i32) -> BOOL {
    let _ = (hdc, x, y, text, count);
    FALSE
}

/// Flushes GDI's batched calls.
///
/// Stub: nothing is batched, so it succeeds.
///
/// # Safety
/// Nothing is dereferenced.
pub unsafe fn GdiFlush() -> BOOL {
    TRUE
}

/// Deletes a device context.
///
/// # Safety
/// The handle is an opaque value; nothing is dereferenced.
pub unsafe fn DeleteDC(hdc: HDC) -> BOOL {
    let _ = hdc;
    TRUE
}

/// Deletes a GDI object.
///
/// # Safety
/// The handle is an opaque value; nothing is dereferenced.
pub unsafe fn DeleteObject(object: HGDIOBJ) -> BOOL {
    let _ = object;
    TRUE
}
