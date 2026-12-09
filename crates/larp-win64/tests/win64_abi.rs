//! The Win64 ABI bridge: thunks forward to Rust implementations with the
//! Windows register convention, including stack arguments and floats.

use larp_win64::{win64_export, win64_thunk};

fn add(a: u64, b: u64, c: u64, d: u64) -> u64 {
    a + b + c + d
}

win64_thunk! {
    fn thunk_add(a, b, c, d) -> u64 = add;
}

fn weighted(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f
}

win64_export! {
    fn thunk_weighted(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 = weighted;
}

fn scaled(x: f64, n: u64) -> f64 {
    x * n as f64
}

win64_export! {
    fn thunk_scaled(x: f64, n: u64) -> f64 = scaled;
}

#[test]
fn four_register_arguments() {
    let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = thunk_add;
    assert_eq!(f(1, 2, 3, 4), 10);
}

#[test]
fn stack_arguments_past_the_fourth() {
    let f: extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 = thunk_weighted;
    assert_eq!(f(1, 2, 3, 4, 5, 6), 91);
}

#[test]
fn floating_point_arguments() {
    let f: extern "win64" fn(f64, u64) -> f64 = thunk_scaled;
    assert_eq!(f(2.5, 4), 10.0);
}
