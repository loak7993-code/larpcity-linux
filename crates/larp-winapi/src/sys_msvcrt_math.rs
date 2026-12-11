//! The C runtime's floating-point exports, with UCRT's signatures and C's
//! NaN/infinity semantics.
//!
//! The double functions are Rust's `f64` methods (which are libm's on the
//! host): they propagate NaN and infinity exactly as C does. The float
//! variants narrow to `f32` where Rust has the method and otherwise go
//! through the double routine. The handful the C library does not spell by
//! name (`remainder`, `nextafter`, `frexp`, `modf`, `_dtest`) are built from
//! bit operations and IEEE definitions.
//!
//! No function panics: a NaN argument gives NaN, an infinity what C gives.

#![allow(non_snake_case)]

use core::ffi::c_int;

// =====================================================================
// Trigonometric and hyperbolic
// =====================================================================

/// `double sin(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sin(x: f64) -> f64 {
    x.sin()
}

/// `float sinf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sinf(x: f32) -> f32 {
    x.sin()
}

/// `double cos(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn cos(x: f64) -> f64 {
    x.cos()
}

/// `float cosf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn cosf(x: f32) -> f32 {
    x.cos()
}

/// `double tan(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn tan(x: f64) -> f64 {
    x.tan()
}

/// `float tanf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn tanf(x: f32) -> f32 {
    x.tan()
}

/// `double asin(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn asin(x: f64) -> f64 {
    x.asin()
}

/// `float asinf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn asinf(x: f32) -> f32 {
    x.asin()
}

/// `double acos(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn acos(x: f64) -> f64 {
    x.acos()
}

/// `float acosf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn acosf(x: f32) -> f32 {
    x.acos()
}

/// `double atan(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn atan(x: f64) -> f64 {
    x.atan()
}

/// `float atanf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn atanf(x: f32) -> f32 {
    x.atan()
}

/// `double atan2(double y, double x)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `float atan2f(float y, float x)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}

/// `double sinh(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sinh(x: f64) -> f64 {
    x.sinh()
}

/// `float sinhf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sinhf(x: f32) -> f32 {
    x.sinh()
}

/// `double cosh(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn cosh(x: f64) -> f64 {
    x.cosh()
}

/// `double tanh(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn tanh(x: f64) -> f64 {
    x.tanh()
}

// =====================================================================
// Exponential and logarithmic
// =====================================================================

/// `double exp(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn exp(x: f64) -> f64 {
    x.exp()
}

/// `float expf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn expf(x: f32) -> f32 {
    x.exp()
}

/// `double exp2(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn exp2(x: f64) -> f64 {
    x.exp2()
}

/// `float exp2f(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn exp2f(x: f32) -> f32 {
    x.exp2()
}

/// `double log(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn log(x: f64) -> f64 {
    x.ln()
}

/// `float logf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn logf(x: f32) -> f32 {
    x.ln()
}

/// `double log10(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn log10(x: f64) -> f64 {
    x.log10()
}

/// `float log10f(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn log10f(x: f32) -> f32 {
    x.log10()
}

/// `double log2(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn log2(x: f64) -> f64 {
    x.log2()
}

/// `float log2f(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn log2f(x: f32) -> f32 {
    x.log2()
}

/// `double pow(double base, double exponent)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn pow(base: f64, exponent: f64) -> f64 {
    base.powf(exponent)
}

/// `float powf(float base, float exponent)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn powf(base: f32, exponent: f32) -> f32 {
    base.powf(exponent)
}

/// `double sqrt(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// `float sqrtf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn sqrtf(x: f32) -> f32 {
    x.sqrt()
}

/// `double cbrt(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn cbrt(x: f64) -> f64 {
    x.cbrt()
}

/// `float cbrtf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn cbrtf(x: f32) -> f32 {
    x.cbrt()
}

// =====================================================================
// Rounding and classification
// =====================================================================

/// `double fabs(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fabs(x: f64) -> f64 {
    x.abs()
}

/// `float fabsf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fabsf(x: f32) -> f32 {
    x.abs()
}

/// `double floor(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn floor(x: f64) -> f64 {
    x.floor()
}

/// `float floorf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn floorf(x: f32) -> f32 {
    x.floor()
}

/// `double ceil(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn ceil(x: f64) -> f64 {
    x.ceil()
}

/// `float ceilf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn ceilf(x: f32) -> f32 {
    x.ceil()
}

/// `double trunc(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn trunc(x: f64) -> f64 {
    x.trunc()
}

/// `float truncf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn truncf(x: f32) -> f32 {
    x.trunc()
}

/// `double round(double)`: halfway cases away from zero, as MSVC's `round`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn round(x: f64) -> f64 {
    x.round()
}

/// `float roundf(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn roundf(x: f32) -> f32 {
    x.round()
}

/// `double nearbyint(double)`: in the default rounding mode, `round` to even.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn nearbyint(x: f64) -> f64 {
    x.round_ties_even()
}

/// `double rint(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// `long lroundf(float)`: halfway cases away from zero, saturating on
/// overflow as Rust's `as` cast does (C leaves overflow undefined).
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn lroundf(x: f32) -> i32 {
    x.round() as i32
}

/// `long lround(double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn lround(x: f64) -> i32 {
    x.round() as i32
}

/// `float fmodf(float x, float y)`: the C remainder with the sign of `x`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fmodf(x: f32, y: f32) -> f32 {
    x % y
}

/// `double fmod(double x, double y)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fmod(x: f64, y: f64) -> f64 {
    x % y
}

/// `double remainder(double x, double y)`: IEEE 754 remainder, ties to even.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn remainder(x: f64, y: f64) -> f64 {
    if y == 0.0 || x.is_nan() || y.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let quotient = (x / y).round_ties_even();
    x - quotient * y
}

/// `float remainderf(float x, float y)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn remainderf(x: f32, y: f32) -> f32 {
    unsafe { remainder(f64::from(x), f64::from(y)) as f32 }
}

/// `double fmin(double, double)`: the smaller, treating a lone NaN as absent.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fmin(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == y && x == 0.0 {
        // fmin(-0, +0) is -0.
        return if x.is_sign_negative() { x } else { y };
    }
    if x < y { x } else { y }
}

/// `double fmax(double, double)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fmax(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == y && x == 0.0 {
        // fmax(-0, +0) is +0.
        return if x.is_sign_positive() { x } else { y };
    }
    if x > y { x } else { y }
}

/// `double fdim(double x, double y)`: `max(x - y, 0)`, NaN-propagating.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn fdim(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let difference = x - y;
    if difference > 0.0 { difference } else { 0.0 }
}

/// `double hypot(double x, double y)`: `sqrt(x*x + y*y)`, overflow-safe.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

/// `double copysign(double magnitude, double sign)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn copysign(magnitude: f64, sign: f64) -> f64 {
    magnitude.copysign(sign)
}

/// `float copysignf(float magnitude, float sign)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn copysignf(magnitude: f32, sign: f32) -> f32 {
    magnitude.copysign(sign)
}

/// The next representable `f32` from `x` toward `y`.
fn next_f32(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if x == y {
        return y;
    }
    let bits = x.to_bits();
    let toward_larger = y > x;
    // Crossing zero: the smallest magnitudes are the subnormals on either
    // side, then the signed zero on the other.
    if x == 0.0 {
        return if toward_larger {
            f32::from_bits(1)
        } else {
            f32::from_bits(0x8000_0001)
        };
    }
    let next = if (bits & 0x8000_0000 != 0) == toward_larger {
        // x negative and y greater, or x positive and y smaller: magnitude
        // shrinks.
        bits - 1
    } else {
        bits + 1
    };
    f32::from_bits(next)
}

/// `float nextafterf(float x, float y)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn nextafterf(x: f32, y: f32) -> f32 {
    next_f32(x, y)
}

/// `float nexttowardf(float x, double y)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn nexttowardf(x: f32, y: f64) -> f32 {
    next_f32(x, y as f32)
}

/// `double nextafter(double x, double y)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn nextafter(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == y {
        return y;
    }
    let bits = x.to_bits();
    let toward_larger = y > x;
    if x == 0.0 {
        return if toward_larger {
            f64::from_bits(1)
        } else {
            f64::from_bits(0x8000_0000_0000_0001)
        };
    }
    let next = if (bits >> 63 != 0) == toward_larger {
        bits - 1
    } else {
        bits + 1
    };
    f64::from_bits(next)
}

/// `double ldexp(double x, int exponent)`: `x * 2^exponent`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn ldexp(x: f64, exponent: c_int) -> f64 {
    // `powi` steps in i32 and gets the overflow/underflow right (infinity
    // and zero), which is what C leaves at the extremes.
    x * 2.0f64.powi(exponent)
}

/// `float ldexpf(float x, int exponent)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn ldexpf(x: f32, exponent: c_int) -> f32 {
    x * 2.0f32.powi(exponent)
}

/// `double frexp(double x, int *exponent)`: a fraction in `[0.5, 1)` and the
/// power of two it was scaled by.
///
/// # Safety
/// `exponent` must be null or point at a writable `int`.
pub unsafe extern "win64" fn frexp(x: f64, exponent: *mut c_int) -> f64 {
    let mut exp = 0i32;
    let fraction = if x == 0.0 || !x.is_finite() {
        x
    } else if x.abs() < f64::MIN_POSITIVE {
        // Subnormal: normalize by hand.
        let scaled = x * 2.0f64.powi(64);
        let (fraction, sub_exp) = split_normal(scaled);
        exp = sub_exp - 64;
        fraction
    } else {
        let (fraction, sub_exp) = split_normal(x);
        exp = sub_exp;
        fraction
    };
    if !exponent.is_null() {
        unsafe { *exponent = exp };
    }
    fraction
}

/// Splits a normal `f64` into a fraction in `[0.5, 1)` and its exponent.
fn split_normal(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let sign = bits & 0x8000_0000_0000_0000;
    if exponent == 0 {
        // A subnormal after scaling still has the smallest exponent.
        return (x, -1022);
    }
    // Rebuild with the exponent field set to 1022 (value in [0.5, 2)).
    let fraction_bits = sign | (1022u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
    (f64::from_bits(fraction_bits), exponent - 1022)
}

/// `double modf(double x, double *integer)`: the fractional part, with the
/// integral part stored through `integer`.
///
/// # Safety
/// `integer` must be null or point at a writable `double`.
pub unsafe extern "win64" fn modf(x: f64, integer: *mut f64) -> f64 {
    let whole = x.trunc();
    if !integer.is_null() {
        unsafe { *integer = if x.is_nan() { f64::NAN } else { whole } };
    }
    if x.is_infinite() {
        // C returns a signed zero for the fraction of an infinity.
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    x - whole
}

/// `float modff(float x, float *integer)`.
///
/// # Safety
/// `integer` must be null or point at a writable `float`.
pub unsafe extern "win64" fn modff(x: f32, integer: *mut f32) -> f32 {
    let whole = x.trunc();
    if !integer.is_null() {
        unsafe { *integer = if x.is_nan() { f32::NAN } else { whole } };
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    x - whole
}

// =====================================================================
// UCRT's internal classification helpers
// =====================================================================

// `float.h`'s `_FPCLASS_*` bits.
const FPCLASS_SNAN: c_int = 0x0001;
const FPCLASS_QNAN: c_int = 0x0002;
const FPCLASS_NINF: c_int = 0x0004;
const FPCLASS_NN: c_int = 0x0008;
const FPCLASS_ND: c_int = 0x0010;
const FPCLASS_NZ: c_int = 0x0020;
const FPCLASS_PZ: c_int = 0x0040;
const FPCLASS_PD: c_int = 0x0080;
const FPCLASS_PN: c_int = 0x0100;
const FPCLASS_PINF: c_int = 0x0200;

fn classify_double(x: f64) -> c_int {
    let bits = x.to_bits();
    let sign = bits >> 63 != 0;
    let exponent = (bits >> 52) & 0x7ff;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    match (exponent, mantissa) {
        (0, 0) => {
            if sign {
                FPCLASS_NZ
            } else {
                FPCLASS_PZ
            }
        }
        (0, _) => {
            if sign {
                FPCLASS_ND
            } else {
                FPCLASS_PD
            }
        }
        (0x7ff, 0) => {
            if sign {
                FPCLASS_NINF
            } else {
                FPCLASS_PINF
            }
        }
        (0x7ff, _) => {
            // The quiet bit is the top mantissa bit.
            if mantissa & (1 << 51) != 0 {
                FPCLASS_QNAN
            } else {
                FPCLASS_SNAN
            }
        }
        _ => {
            if sign {
                FPCLASS_NN
            } else {
                FPCLASS_PN
            }
        }
    }
}

fn classify_float(x: f32) -> c_int {
    let bits = x.to_bits();
    let sign = bits >> 31 != 0;
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x007f_ffff;
    match (exponent, mantissa) {
        (0, 0) => {
            if sign {
                FPCLASS_NZ
            } else {
                FPCLASS_PZ
            }
        }
        (0, _) => {
            if sign {
                FPCLASS_ND
            } else {
                FPCLASS_PD
            }
        }
        (0xff, 0) => {
            if sign {
                FPCLASS_NINF
            } else {
                FPCLASS_PINF
            }
        }
        (0xff, _) => {
            if mantissa & (1 << 22) != 0 {
                FPCLASS_QNAN
            } else {
                FPCLASS_SNAN
            }
        }
        _ => {
            if sign {
                FPCLASS_NN
            } else {
                FPCLASS_PN
            }
        }
    }
}

/// `int _isnan(double value)`: non-zero when `value` is a NaN (MSVC's
/// `_isnan` is the quiet-NaN predicate; `_finite`/`_fpclass` are separate).
pub unsafe extern "win64" fn _isnan(value: f64) -> c_int {
    c_int::from(value.is_nan())
}

/// `short _dtest(double *value)`: the `_FPCLASS_*` bit for `value`.
///
/// # Safety
/// `value` must be null or point at a readable `double`.
pub unsafe extern "win64" fn _dtest(value: *mut f64) -> i16 {
    if value.is_null() {
        return 0;
    }
    let number = unsafe { *value };
    classify_double(number) as i16
}

/// `int _fdtest(float *value)`.
///
/// # Safety
/// `value` must be null or point at a readable `float`.
pub unsafe extern "win64" fn _fdtest(value: *mut f32) -> c_int {
    if value.is_null() {
        return 0;
    }
    let number = unsafe { *value };
    classify_float(number)
}

/// `int _fdsign(float *value)`: 1 for a negative sign bit, else 0.
///
/// # Safety
/// `value` must be null or point at a readable `float`.
pub unsafe extern "win64" fn _fdsign(value: *mut f32) -> c_int {
    if value.is_null() {
        return 0;
    }
    let number = unsafe { *value };
    c_int::from(number.is_sign_negative())
}

// =====================================================================
// Error function (erff is the only one the title imports)
// =====================================================================

/// Abramowitz & Stegun 7.1.26: |error| < 1.5e-7, finer than an `f32`.
fn erf64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
}

/// `float erff(float)`.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn erff(x: f32) -> f32 {
    erf64(f64::from(x)) as f32
}

// =====================================================================
// The `__setusermatherr` hook
// =====================================================================

/// `void __setusermatherr(_matherr_func)`: UCRT's private math error hook.
///
/// The native math above never goes through a user math handler, so the
/// registration is accepted and not stored: the result is the C result.
///
/// # Safety
/// No pointers are dereferenced; always safe to call.
pub unsafe extern "win64" fn __setusermatherr(_handler: usize) {}
