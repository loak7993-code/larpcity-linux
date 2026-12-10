//! The `windows-sys`-shaped face is the same facade: larp's few raw uses
//! (event handles, last error) already live in [`crate::Win32`].
//!
//! Most names are the very same ones; the few the two crates spell
//! differently (a `Result` against a raw handle, for instance) are given
//! their `windows-sys` shape under [`Win32`].

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
pub use crate::Win32::*;

/// A duplicate of the std file behind a Win32 file handle, for layers that
/// read the file themselves (DirectStorage): `dup` semantics, positional
/// reads recommended.
pub fn duplicate_file(handle: *mut core::ffi::c_void) -> Option<std::fs::File> {
    crate::sys_kernel32::duplicate_file(handle)
}

/// The raw handle spelling `windows-sys` uses.
pub type HANDLE = crate::Win32::Foundation::HANDLE_RAW;

/// Sets an event, taking the raw handle.
pub fn SetEvent(handle: HANDLE) -> i32 {
    crate::Win32::System::Threading::SetEvent(handle as _).0
}

/// The `Win32` namespace with `windows-sys`' shapes.
pub mod Win32 {
    pub mod Foundation {
        pub use crate::Win32::Foundation::*;
        // `windows-sys` keeps these here, not in Threading.
        pub use crate::Win32::System::Threading::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    }
    pub mod System {
        pub use crate::Win32::System::{
            Diagnostics, Memory, Performance, ProcessStatus, Registry, SystemInformation, Threading,
        };
        pub mod LibraryLoader {
            pub use crate::Win32::library::sys::*;
        }
    }
    pub mod Graphics {
        pub mod Gdi {
            pub use crate::Win32::Graphics::Gdi::*;
        }
    }
    pub mod Security {
        pub mod WinTrust {
            pub use crate::Win32::Security::WinTrust::*;
        }
    }
}
