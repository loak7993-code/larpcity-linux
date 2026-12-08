//! The raw (`windows-sys`-shaped) Win32 surface larp uses.
//!
//! Names mirror Win32 (`VirtualAlloc`, `HANDLE`), so the usual Rust casing
//! lints are off here as they are in the `windows-sys` crate.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
//!
//! Unlike [`larp_winapi`], which mirrors the `windows` crate (newtype
//! handles, `Result` returns, COM interfaces), this is the plain-alias
//! face: `HANDLE` is `*mut c_void`, `BOOL` is `i32`, and functions return
//! the raw Win32 codes. larp-gpu aliases this crate as `windows_sys`, so
//! `windows_sys::Win32::...` paths resolve to it on Linux.
//!
//! On Windows this is the real `windows-sys`, re-exported unchanged.
//!
//! On Linux:
//!
//! - [`Win32::System::Memory`] is real, over `mmap`/`mprotect`/`munmap`,
//!   with a region table so `VirtualFree` finds what `VirtualAlloc` mapped
//!   and `VirtualQuery` reports it,
//! - [`Win32::System::LibraryLoader`] is real, over
//!   `dlopen`/`dlsym`/`dlclose`,
//! - [`Win32::System::Threading`] shares [`larp_winapi`]'s handle table:
//!   an event made through either face is the same object,
//! - the rest is shaped after `windows-sys` and stubbed where the real
//!   thing is Windows' (GDI, DWM, registry, process accounting), each stub
//!   documented with what it returns and a TODO.

#[cfg(windows)]
pub use windows_sys::*;

#[cfg(not(windows))]
pub mod core;

#[cfg(not(windows))]
pub mod Win32;
