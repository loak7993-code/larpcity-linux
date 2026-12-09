//! Win64 entry points for HLE exports.
//!
//! Title code is x86-64 Windows code: every call it makes, including calls
//! into our implementations through its import table, follows the Win64
//! calling convention (the "x64 calling convention"):
//!
//! * the first four arguments go in RCX, RDX, R8, R9 (integers and
//!   pointers) or XMM0-XMM3 (floating point), counting both classes by
//!   position; the fifth and later arguments are on the stack above 32
//!   bytes of shadow space;
//! * the return value is in RAX or XMM0, aggregates larger than 8 bytes
//!   through a hidden *sret* pointer.
//!
//! On Windows `extern "system"` is exactly that ABI. On Linux
//! `extern "system"` is SysV (RDI, RSI, RDX, RCX, R8, R9, XMM0-7), so an
//! implementation declared `extern "system"` would read the title's
//! arguments from the wrong registers.
//!
//! Every export therefore gets a thin [`extern "win64"`](hle_win64) function
//! with the export's *exact* prototype that forwards to the implementation.
//! Because the wrapper repeats the real argument types, rustc places each
//! argument by the Win64 rules - registers, stack arguments past the
//! fourth, floats in XMM, sret - and the implementation by its own; no
//! hand-written trampoline is involved and a mixed float/integer prototype
//! is handled exactly.
//!
//! A module lists its exports after the implementations:
//!
//! ```ignore
//! #[cfg(all(not(windows), target_arch = "x86_64"))]
//! mod win64 {
//!     use super::*;
//!
//!     crate::hle_win64! {
//!         fn GetModuleHandleW(name: *const u16) -> *mut c_void;
//!     }
//! }
//! ```
//!
//! and registers them with [`hle_export_win64!`](crate::hle_export_win64),
//! which uses the wrapper's address on Linux and the function item itself on
//! Windows.
//!
//! A function whose body reads the return address from the stack (`Sleep`
//! in `modules::waits`) cannot sit behind a forwarding wrapper - the wrapper
//! would hide the title's return address - so it is declared `extern "win64"`
//! directly instead.

/// Declares Win64 entry points forwarding to the enclosing module's HLE
/// implementations.
///
/// Invoke it inside `mod win64`, which must `use super::*` for the
/// implementations' parameter types. Each entry repeats the implementation's
/// prototype exactly; the wrapper calls `super::NAME` with the same
/// arguments, so a mismatch is a compile error.
#[macro_export]
macro_rules! hle_win64 {
    (
        $(
            $(#[$meta:meta])*
            fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;
        )*
    ) => {
        $(
            $(#[$meta])*
            #[allow(non_snake_case)]
            pub extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
                super::$name($($arg),*)
            }
        )*
    };
    // Entries with a const parameter (`missing::<SLOT>`), forwarding to the
    // same instantiation of the generic implementation.
    (
        $(
            $(#[$meta:meta])*
            fn $name:ident < $(const $param:ident : $pty:ty),+ > ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;
        )*
    ) => {
        $(
            $(#[$meta])*
            #[allow(non_snake_case)]
            pub extern "win64" fn $name<$(const $param: $pty),+>($($arg: $ty),*) $(-> $ret)? {
                super::$name::<$($param),+>($($arg),*)
            }
        )*
    };
}

/// The title-visible entry point of the implementation `$f`.
///
/// On Linux x86-64 that is its Win64 wrapper (`win64::$f`, declared with
/// [`hle_win64!`](crate::hle_win64)); elsewhere the implementation itself,
/// which already uses the Windows ABI. For method-table entries and raw
/// addresses that [`hle_export_win64!`](crate::hle_export_win64) does not
/// cover.
#[cfg(all(not(windows), target_arch = "x86_64"))]
#[macro_export]
macro_rules! hle_entry {
    ($f:ident) => {
        win64::$f
    };
    ($f:ident :: < $($arg:tt)* >) => {
        win64::$f::<$($arg)*>
    };
}

/// See the Linux definition: the implementation itself.
#[cfg(not(all(not(windows), target_arch = "x86_64")))]
#[macro_export]
macro_rules! hle_entry {
    ($f:ident) => {
        $f
    };
    ($f:ident :: < $($arg:tt)* >) => {
        $f::<$($arg)*>
    };
}

/// [`hle_export_win64!`](crate::hle_export_win64) for an export whose
/// imported name (`$name`) differs from the implementation's Rust name, or
/// which is imported by ordinal.
#[cfg(all(not(windows), target_arch = "x86_64"))]
#[macro_export]
macro_rules! hle_export_win64_as {
    ($name:literal, $f:ident) => {
        $crate::HleExport {
            name: $name,
            address: win64::$f as *const () as usize,
        }
    };
}

/// See the Linux definition: the implementation itself.
#[cfg(not(all(not(windows), target_arch = "x86_64")))]
#[macro_export]
macro_rules! hle_export_win64_as {
    ($name:literal, $f:ident) => {
        $crate::HleExport {
            name: $name,
            address: $f as *const () as usize,
        }
    };
}
