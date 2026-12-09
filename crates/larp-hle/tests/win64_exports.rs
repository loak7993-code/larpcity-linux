//! The Win64 ABI of HLE exports.
//!
//! Title code is x86-64 Windows code and calls every import with the Win64
//! calling convention. The HLE implementations are Rust functions with
//! their own ABI, so each export is reached through a thin `extern "win64"`
//! wrapper (`larp_hle::hle_win64!`); these tests call through that ABI the
//! way the title does and check the arguments arrive.
#![cfg(all(not(windows), target_arch = "x86_64"))]

use std::ffi::c_void;

/// Six arguments: under Win64 the fifth and sixth are on the stack, under
/// SysV they are in R8 and R9.
mod six_args {
    pub extern "system" fn weighted(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f
    }

    mod win64 {
        use super::*;

        larp_hle::hle_win64! {
            fn weighted(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64;
        }
    }

    pub use win64::weighted as weighted_win64;
}

/// Mixed integer and floating point: Win64 numbers the register of each
/// class by the argument's position (an `f32` in position 2 is in XMM1 and
/// does not consume an integer register), SysV counts each class separately.
mod mixed {
    pub extern "system" fn blend(
        count: u32,
        scale: f32,
        offset: u64,
        bias: f64,
        extra: f64,
    ) -> f64 {
        f64::from(count) * f64::from(scale) + offset as f64 + bias * extra
    }

    mod win64 {
        use super::*;

        larp_hle::hle_win64! {
            fn blend(count: u32, scale: f32, offset: u64, bias: f64, extra: f64) -> f64;
        }
    }

    pub use win64::blend as blend_win64;
}

/// A return value larger than 8 bytes: Win64 returns it through a hidden
/// pointer in RCX (sret), SysV through RDI.
mod aggregate {
    #[repr(C)]
    #[derive(Debug, PartialEq)]
    pub struct Pair {
        pub first: u64,
        pub second: u64,
    }

    pub extern "system" fn make(first: u64, second: u64) -> Pair {
        Pair { first, second }
    }

    mod win64 {
        use super::*;

        larp_hle::hle_win64! {
            fn make(first: u64, second: u64) -> Pair;
        }
    }

    pub use win64::make as make_win64;
}

/// An entry with a const parameter, as method tables have (`missing::<SLOT>`
/// and the like): the wrapper must forward to the same instantiation.
mod generic {
    pub extern "system" fn scaled<const FACTOR: u64>(value: u64) -> u64 {
        value * FACTOR
    }

    mod win64 {
        larp_hle::hle_win64! {
            fn scaled<const FACTOR: u64>(value: u64) -> u64;
        }
    }

    pub use win64::scaled as scaled_win64;
}

/// An export as the title would reach it: looked up in the registry.
fn export(dll: &str, name: &str) -> Option<usize> {
    larp_hle::registry()
        .iter()
        .filter(|module| module.serves(dll))
        .flat_map(|module| module.exports.iter())
        .find(|export| export.name == name)
        .map(|export| export.address)
}

#[test]
fn six_arguments_arrive_with_stack_arguments_past_the_fourth() {
    let call: extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 = six_args::weighted_win64;
    let expected = six_args::weighted(1, 2, 3, 4, 5, 6);
    assert_eq!(call(1, 2, 3, 4, 5, 6), expected);
    assert_eq!(expected, 91);
}

#[test]
fn mixed_float_and_integer_arguments_keep_their_values() {
    let call: extern "win64" fn(u32, f32, u64, f64, f64) -> f64 = mixed::blend_win64;
    let expected = mixed::blend(3, 0.5, 7, 2.0, 4.0);
    assert_eq!(call(3, 0.5, 7, 2.0, 4.0), expected);
    assert_eq!(expected, 16.5);
}

#[test]
fn a_large_return_goes_through_the_win64_sret_pointer() {
    let call: extern "win64" fn(u64, u64) -> aggregate::Pair = aggregate::make_win64;
    assert_eq!(
        call(7, 9),
        aggregate::Pair {
            first: 7,
            second: 9
        }
    );
}

#[test]
fn a_const_parameter_entry_keeps_its_instantiation() {
    // `scaled::<3>` behind a Win64 entry point: 7 * 3, with the argument in
    // RCX as the title passes it.
    let seven: usize = 7;
    let call: extern "win64" fn(u64) -> u64 = generic::scaled_win64::<3>;
    assert_eq!(call(seven as u64), generic::scaled::<3>(seven as u64));
    assert_eq!(call(seven as u64), 21);
}

#[test]
fn the_registry_points_kernel_exports_at_their_win64_entry_points() {
    let address =
        export("kernel32.dll", "GetModuleHandleW").expect("GetModuleHandleW is registered");
    // The implementation is the SysV function; the registry must not hand
    // the title that address.
    assert_ne!(
        address,
        larp_hle::modules::kernel::GetModuleHandleW as *const () as usize,
        "the registry still points at the SysV implementation"
    );
    // SAFETY: the registry holds the Win64 entry point declared with this
    // prototype (GetModuleHandleW(name: *const u16) -> *mut c_void).
    let call: extern "win64" fn(*const u16) -> *mut c_void = unsafe {
        std::mem::transmute::<usize, extern "win64" fn(*const u16) -> *mut c_void>(address)
    };
    // No name: the title's main image (none in a test process) on both paths.
    assert_eq!(
        call(std::ptr::null()),
        larp_hle::modules::kernel::GetModuleHandleW(std::ptr::null())
    );
}

#[test]
fn the_registry_points_kernel_buffer_exports_at_their_win64_entry_points() {
    let address =
        export("kernel32.dll", "GetModuleFileNameW").expect("GetModuleFileNameW is registered");
    assert_ne!(
        address,
        larp_hle::modules::kernel::GetModuleFileNameW as *const () as usize,
        "the registry still points at the SysV implementation"
    );
    // SAFETY: the registry holds the Win64 entry point declared with this
    // prototype (module: *mut c_void, out: *mut u16, size: u32) -> u32.
    let call: extern "win64" fn(*mut c_void, *mut u16, u32) -> u32 = unsafe {
        std::mem::transmute::<usize, extern "win64" fn(*mut c_void, *mut u16, u32) -> u32>(address)
    };
    let mut via_win64 = [0u16; 260];
    let mut direct = [0u16; 260];
    let via = call(std::ptr::null_mut(), via_win64.as_mut_ptr(), 260);
    let dir = larp_hle::modules::kernel::GetModuleFileNameW(
        std::ptr::null_mut(),
        direct.as_mut_ptr(),
        260,
    );
    assert_eq!(
        via, dir,
        "the Win64 entry point diverged from the implementation"
    );
    assert_eq!(
        via_win64, direct,
        "the Win64 entry point filled a different buffer"
    );
}
