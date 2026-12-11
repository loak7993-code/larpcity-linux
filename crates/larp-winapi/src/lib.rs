//! The Win32 surface larp uses.
//!
//! Names mirror Win32 (`CreateEventW`, `HANDLE`), so the usual Rust casing
//! lints are off here as they are in the `windows` crate.
#![allow(non_snake_case)]
//!
//! On Windows this is the `windows` crate, re-exported unchanged: larp-gpu
//! and the rest of the code keep calling the real Win32.
//!
//! On Linux this crate provides the same paths, natively:
//!
//! - [`Win32::Foundation`] and [`Win32::System::Threading`] over POSIX
//!   primitives (handles, events, waits),
//! - [`Win32::Graphics::Direct3D12`] over Vulkan, backed by `larp-vk`, so
//!   the emulator's host GPU code runs without Wine or vkd3d-proton.
//!
//! The point is that source written for `windows` keeps compiling: the
//! call sites do not know which implementation they get.

#[cfg(windows)]
pub use windows::*;

/// The `windows-sys`-shaped face, for the few places that use raw handles.
#[cfg(windows)]
pub mod sys {
    pub use windows_sys::*;
}

#[cfg(not(windows))]
#[allow(non_snake_case)]
pub mod Win32;

#[cfg(not(windows))]
mod literals;
#[cfg(not(windows))]
mod d3d12;#[cfg(not(windows))]
mod d3d12_types;
#[cfg(not(windows))]
mod d3d_types;
#[cfg(not(windows))]
mod dxgi_types;
#[cfg(not(windows))]
mod gdi;
#[cfg(not(windows))]
mod dxgi;
#[cfg(not(windows))]
mod foundation;
#[cfg(not(windows))]
mod threading;

#[cfg(not(windows))]
pub mod core;

#[cfg(not(windows))]
pub mod sys;
#[cfg(not(windows))]
mod audio_sink;
#[cfg(not(windows))]
mod sys_kernel32;
#[cfg(not(windows))]
mod sys_kernel32_extra;
#[cfg(not(windows))]
mod sys_advapi;
#[cfg(not(windows))]
mod sys_crypt;
#[cfg(not(windows))]
mod sys_threadpool;
#[cfg(not(windows))]
mod sys_msvcrt;
#[cfg(not(windows))]
mod sys_vcruntime;
#[cfg(not(windows))]
mod sys_kernel32_path;
#[cfg(not(windows))]
mod sys_xaudio2;
// The networking, crypto, media and window API sets. The first three are
// POSIX-socket/`getrandom` implementations and are Linux-only; the window
// wrappers ride this crate's own `ui` module and are portable.
#[cfg(not(windows))]
mod sys_ntuser;
#[cfg(not(windows))]
mod sys_winhttp;
#[cfg(target_os = "linux")]
mod sys_bcrypt;
#[cfg(target_os = "linux")]
mod sys_mf;
#[cfg(target_os = "linux")]
mod sys_net;

/// Linux-only helpers: the objects behind the Win32 handles.
#[cfg(not(windows))]
pub mod host {
    pub use crate::foundation::{Event, handle_table_len};
}
