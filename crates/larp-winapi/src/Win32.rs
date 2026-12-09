//! The `Win32` namespace, as much of it as larp uses.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
// The non-GPU surface's files, kept beside the GPU ones and wired below.
#[path = "display.rs"]
pub mod display;
#[path = "foundation_ext.rs"]
pub mod foundation_ext;
#[path = "sys_info.rs"]
pub mod info;
#[path = "sys_library.rs"]
pub mod library;
#[path = "sys_memory.rs"]
pub mod memory;
#[path = "sys_process.rs"]
pub mod process;
#[path = "sys_registry.rs"]
pub mod registry;
#[path = "ui.rs"]
pub mod ui;
#[path = "wintrust.rs"]
pub mod wintrust;

pub mod Foundation {
    pub use crate::Win32::foundation_ext::*;
    pub use crate::Win32::library::sys::FreeLibrary;
    pub use crate::foundation::*;
}

pub mod System {
    pub mod Threading {
        pub use crate::Win32::process::threading::*;
        pub use crate::threading::*;
    }
    pub mod Memory {
        pub use crate::Win32::memory::*;
    }
    pub mod LibraryLoader {
        // Both faces are the same namespace here (`windows` and `windows_sys`
        // are both this crate), so the raw `windows-sys` shapes are the ones
        // the call sites take; `library::win` keeps the `windows` spellings.
        pub use crate::Win32::library::sys::*;
        pub use crate::Win32::library::win;
    }
    pub mod Registry {
        pub use crate::Win32::registry::*;
    }
    pub mod ProcessStatus {
        pub use crate::Win32::process::process_status::*;
    }
    pub mod Performance {
        pub use crate::Win32::process::performance::*;
    }
    pub mod SystemInformation {
        pub use crate::Win32::info::*;
    }
    pub mod Diagnostics {
        pub mod Debug {
            pub use crate::Win32::info::debug::*;
        }
    }
}

pub mod UI {
    pub mod WindowsAndMessaging {
        pub use crate::Win32::ui::*;
    }
    pub mod Input {
        pub mod KeyboardAndMouse {
            pub use crate::Win32::ui::keyboard::*;
        }
    }
}

pub mod Graphics {
    pub mod Direct3D12 {
        pub use crate::d3d12::*;
    }
    pub mod Dxgi {
        pub mod Common {
            pub use crate::dxgi::*;
        }
        pub use crate::dxgi::*;
    }
    pub mod Direct3D {
        pub use crate::d3d_types::*;
    }
    pub mod Gdi {
        pub use crate::gdi::*;
    }
}

pub mod Media {
    pub mod Audio {
        /// XAudio2: the 2.9 COM interfaces over the native mixer.
        pub mod XAudio2 {
            pub use crate::sys_xaudio2::*;
        }
    }
}

pub mod Security {
    pub mod WinTrust {
        pub use crate::Win32::wintrust::*;
    }
}

pub mod Devices {
    pub mod Display {
        pub use crate::Win32::display::*;
    }
}
