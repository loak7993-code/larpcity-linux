//! `Win32::Graphics::Gdi`: the device-context and bitmap surface larp's
//! overlay uses.
//!
//! Stubbed on Linux: text rendering needs a font engine and a real device
//! context, which this facade does not provide. The types, constants and
//! signatures are `windows-sys`-shaped so the overlay code compiles; the
//! calls return failure (null handles, zero sizes) and the overlay draws
//! nothing. Documented TODO: a software backend (a bitmap buffer and a
//! font rasterizer) behind the same calls.

use core::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Win32::Foundation::{BOOL, COLORREF, HANDLE, SIZE, TRUE};

/// A device context.
pub type HDC = *mut c_void;
/// A GDI object.
pub type HGDIOBJ = *mut c_void;
/// A bitmap.
pub type HBITMAP = *mut c_void;
/// A font.
pub type HFONT = *mut c_void;
/// A brush.
pub type HBRUSH = *mut c_void;
/// A pen.
pub type HPEN = *mut c_void;
/// A region.
pub type HRGN = *mut c_void;

/// Bitmap compression (`BI_RGB`, ...).
pub type BI_COMPRESSION = u32;
/// How a DIB's colors are given.
pub type DIB_USAGE = u32;
/// A background mode (`TRANSPARENT`, `OPAQUE`).
pub type BACKGROUND_MODE = u32;
pub type FONT_CHARSET = u8;
pub type FONT_OUTPUT_PRECISION = u8;
pub type FONT_CLIP_PRECISION = u8;
pub type FONT_QUALITY = u8;
pub type FONT_PITCH = u8;
pub type FONT_FAMILY = u8;

pub const BI_RGB: BI_COMPRESSION = 0;
pub const DIB_RGB_COLORS: DIB_USAGE = 0;
pub const TRANSPARENT: BACKGROUND_MODE = 1;
pub const OPAQUE: BACKGROUND_MODE = 2;

pub const DEFAULT_CHARSET: FONT_CHARSET = 1;
pub const OUT_TT_PRECIS: FONT_OUTPUT_PRECISION = 4;
pub const CLIP_DEFAULT_PRECIS: FONT_CLIP_PRECISION = 0;
pub const ANTIALIASED_QUALITY: FONT_QUALITY = 4;
pub const VARIABLE_PITCH: FONT_PITCH = 2;
pub const FF_SWISS: FONT_FAMILY = 32;

/// A color quad.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RGBQUAD {
    pub rgbBlue: u8,
    pub rgbGreen: u8,
    pub rgbRed: u8,
    pub rgbReserved: u8,
}

/// A bitmap's header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BITMAPINFOHEADER {
    pub biSize: u32,
    pub biWidth: i32,
    pub biHeight: i32,
    pub biPlanes: u16,
    pub biBitCount: u16,
    pub biCompression: u32,
    pub biSizeImage: u32,
    pub biXPelsPerMeter: i32,
    pub biYPelsPerMeter: i32,
    pub biClrUsed: u32,
    pub biClrImportant: u32,
}

/// A bitmap's header and palette.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BITMAPINFO {
    pub bmiHeader: BITMAPINFOHEADER,
    pub bmiColors: [RGBQUAD; 1],
}

impl Default for BITMAPINFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Creates a memory device context.
///
/// Stubbed: returns null. Documented TODO: a bitmap-backed DC.
///
/// # Safety
/// As Win32: `hdc` is a DC or null.
pub unsafe fn CreateCompatibleDC(hdc: HDC) -> HDC {
    let _ = hdc;
    core::ptr::null_mut()
}

/// Creates a DIB section.
///
/// Stubbed: writes a null bits pointer and returns null. Documented TODO:
/// allocate the pixel buffer described by `pbmi`.
///
/// # Safety
/// As Win32: `pbmi` must be readable and `ppvbits` writable.
pub unsafe fn CreateDIBSection(
    hdc: HDC,
    pbmi: *const BITMAPINFO,
    usage: DIB_USAGE,
    ppvbits: *mut *mut c_void,
    hsection: HANDLE,
    offset: u32,
) -> HBITMAP {
    let _ = (hdc, pbmi, usage, hsection, offset);
    if !ppvbits.is_null() {
        unsafe { ppvbits.write(core::ptr::null_mut()) };
    }
    core::ptr::null_mut()
}

/// Selects an object into a DC.
///
/// Stubbed: returns null (nothing selected).
///
/// # Safety
/// As Win32: `hdc` and `h` are GDI handles.
pub unsafe fn SelectObject(hdc: HDC, h: HGDIOBJ) -> HGDIOBJ {
    let _ = (hdc, h);
    core::ptr::null_mut()
}

/// Sets the background mode.
///
/// Stubbed: returns 0.
///
/// # Safety
/// As Win32: `hdc` is a DC.
pub unsafe fn SetBkMode(hdc: HDC, mode: i32) -> i32 {
    let _ = (hdc, mode);
    0
}

/// Sets the text color.
///
/// Stubbed: returns 0 (black).
///
/// # Safety
/// As Win32: `hdc` is a DC.
pub unsafe fn SetTextColor(hdc: HDC, color: COLORREF) -> COLORREF {
    let _ = (hdc, color);
    0
}

/// Creates a font.
///
/// Stubbed: returns a unique non-null opaque id (tracked by `DeleteObject`)
/// but no font exists behind it; text drawn with it is not rendered.
///
/// # Safety
/// As Win32: `pszfacename` must be a NUL-terminated wide string.
#[allow(clippy::too_many_arguments)]
pub unsafe fn CreateFontW(
    cheight: i32,
    cwidth: i32,
    cescapement: i32,
    corientation: i32,
    cweight: i32,
    bitalic: u32,
    bunderline: u32,
    bstrikeout: u32,
    icharset: u32,
    ioutprecision: u32,
    iclipprecision: u32,
    iquality: u32,
    ipitchandfamily: u32,
    pszfacename: crate::Win32::Foundation::PCWSTR,
) -> HFONT {
    let _ = (
        cheight,
        cwidth,
        cescapement,
        corientation,
        cweight,
        bitalic,
        bunderline,
        bstrikeout,
        icharset,
        ioutprecision,
        iclipprecision,
        iquality,
        ipitchandfamily,
        pszfacename,
    );
    static NEXT: AtomicUsize = AtomicUsize::new(0x1000);
    NEXT.fetch_add(1, Ordering::Relaxed) as HFONT
}

/// Draws text.
///
/// Stubbed: returns 0 without drawing.
///
/// # Safety
/// As Win32: the string must be readable for `c` units.
pub unsafe fn TextOutW(
    hdc: HDC,
    x: i32,
    y: i32,
    lpstring: crate::Win32::Foundation::PCWSTR,
    c: i32,
) -> BOOL {
    let _ = (hdc, x, y, lpstring, c);
    0
}

/// Measures text.
///
/// Stubbed: zeroes `psizl` and returns 0.
///
/// # Safety
/// As Win32: the string must be readable and `psizl` writable.
pub unsafe fn GetTextExtentPoint32W(
    hdc: HDC,
    lpstring: crate::Win32::Foundation::PCWSTR,
    c: i32,
    psizl: *mut SIZE,
) -> BOOL {
    let _ = (hdc, lpstring, c);
    if !psizl.is_null() {
        unsafe { psizl.write(SIZE::default()) };
    }
    0
}

/// The face name of the font selected into a DC.
///
/// Stubbed: writes an empty string and returns 0.
///
/// # Safety
/// As Win32: `lpname` must be writable for `c` units.
pub unsafe fn GetTextFaceW(hdc: HDC, c: i32, lpname: crate::Win32::Foundation::PWSTR) -> i32 {
    let _ = hdc;
    if !lpname.is_null() && c > 0 {
        unsafe { lpname.write(0) };
    }
    0
}

/// Waits for queued GDI operations.
///
/// Stubbed: returns success; nothing is batched.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn GdiFlush() -> BOOL {
    TRUE
}

/// Deletes a DC.
///
/// Stubbed: succeeds only for a non-null handle (nothing is behind it).
///
/// # Safety
/// As Win32: `hdc` is a DC handle.
pub unsafe fn DeleteDC(hdc: HDC) -> BOOL {
    (!hdc.is_null()) as BOOL
}

/// Deletes a GDI object.
///
/// Stubbed: succeeds only for a non-null handle (nothing is behind it).
///
/// # Safety
/// As Win32: `ho` is a GDI object handle.
pub unsafe fn DeleteObject(ho: HGDIOBJ) -> BOOL {
    (!ho.is_null()) as BOOL
}
