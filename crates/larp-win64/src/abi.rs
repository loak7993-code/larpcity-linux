//! The Win64 calling convention, and thunks from title-facing exports to
//! Rust implementations.
//!
//! # The convention
//!
//! Title code is x86-64 Windows code, so every call it makes and every
//! function it calls follow the Win64 ABI (the "x64 calling convention"):
//!
//! * The first four arguments go in registers, by position: an integer or
//!   pointer argument takes RCX, RDX, R8 or R9; a floating-point argument
//!   takes XMM0-XMM3. Position counts both classes (the fifth argument,
//!   whatever its class, is on the stack).
//! * The caller allocates 32 bytes of *shadow space* above the return
//!   address; the callee may spill its register arguments there.
//! * The fifth and later arguments are on the stack at `[rsp + 0x28]`,
//!   `[rsp + 0x30]`, ... (eight bytes each).
//! * The return value is in RAX (integer or pointer) or XMM0 (floating
//!   point). A function returning an aggregate larger than 8 bytes gets a
//!   hidden pointer as its first argument (*sret*) and returns it in RAX.
//! * RBX, RBP, RDI, RSI, R12-R15, XMM6-XMM15 are callee-saved; the scratch
//!   registers are RAX, RCX, RDX, R8-R11 and XMM0-XMM5.
//!
//! Rust spells this ABI `extern "win64"`, so on x86-64 Linux a Rust
//! function with that ABI can be called by title code directly, and Rust
//! can call title code the same way.
//!
//! # Thunks
//!
//! [`crate::win64_thunk!`] declares an export for an implementation with
//! the common shape `fn(u64, u64, u64, u64) -> u64`; [`crate::win64_export!`]
//! declares one with the exact Windows prototype for everything else
//! (floating point, more than four arguments, narrower integers,
//! aggregates). Both define an `extern "win64"` function with the export's
//! name that forwards to the implementation:
//!
//! ```
//! fn add(a: u64, b: u64, c: u64, d: u64) -> u64 {
//!     a + b + c + d
//! }
//!
//! larp_win64::win64_thunk! {
//!     fn add_thunk(a, b, c, d) -> u64 = add;
//! }
//!
//! let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = add_thunk;
//! assert_eq!(f(1, 2, 3, 4), 10);
//! ```
//!
//! The general form names every parameter's type, so rustc places each one
//! exactly as Windows would (a `f64` in XMM0, the fifth integer on the
//! stack, a large return through sret):
//!
//! ```
//! fn weighted(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
//!     a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f
//! }
//!
//! larp_win64::win64_export! {
//!     fn weighted_thunk(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 = weighted;
//! }
//!
//! let f: extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 = weighted_thunk;
//! assert_eq!(f(1, 2, 3, 4, 5, 6), 91);
//! ```

use core::ffi::c_void;

/// `BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID reserved)`.
pub type DllMain = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32;

/// `void NTAPI TlsCallback(PVOID, DWORD reason, PVOID reserved)`.
pub type TlsCallback = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void);

/// An image's entry point. The loader passes the module handle; the ABI
/// ignores arguments the callee does not declare, as Windows does.
pub type Entry = unsafe extern "win64" fn(*mut c_void) -> u32;

/// Declares a title-facing export whose implementation has the shape
/// `fn(u64, u64, u64, u64) -> u64`.
///
/// The generated function is `extern "win64"` and `#[unsafe(no_mangle)]`, so
/// its name is the export name. For any other signature use
/// [`win64_export!`].
#[macro_export]
macro_rules! win64_thunk {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident($a:ident, $b:ident, $c:ident, $d:ident) -> u64 = $target:path;
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        $vis extern "win64" fn $name($a: u64, $b: u64, $c: u64, $d: u64) -> u64 {
            $target($a, $b, $c, $d)
        }
    };
}

/// Declares a title-facing export with its exact Windows prototype.
///
/// Write the prototype as Windows documents it, in Rust types: `u64` for
/// integers and pointers (`usize`, `*mut c_void` and references work too),
/// `f32`/`f64` for floating point, and a Rust type for an aggregate passed
/// or returned by value. rustc then applies the Win64 rules (register
/// classes, stack arguments, sret) to the thunk, and it forwards to the
/// implementation with the same arguments.
#[macro_export]
macro_rules! win64_export {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $target:path;
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        $vis extern "win64" fn $name($($arg: $ty),*) -> $ret {
            $target($($arg),*)
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) = $target:path;
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        $vis extern "win64" fn $name($($arg: $ty),*) {
            $target($($arg),*)
        }
    };
}
