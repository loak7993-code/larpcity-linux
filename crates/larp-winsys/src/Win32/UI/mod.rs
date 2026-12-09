//! `Win32::UI`: the raw (`windows-sys`-shaped) window and input surface.
//!
//! The `windows`-shaped window table lives in [`larp_winapi`]; this is the
//! plain-alias face beside it, as `windows-sys` is beside `windows`.

pub mod Input;
pub mod WindowsAndMessaging;
