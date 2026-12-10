//! `bcrypt.dll`: the algorithm-provider and random-number surface, natively.
//!
//! The title only needs the system random generator (`BCRYPT_RNG_ALGORITHM`)
//! and the handles that name it, so that is what this module implements: a
//! provider is a small owned object, and `BCryptGenRandom` fills the caller's
//! buffer from `getrandom(2)` (falling back to `/dev/urandom` where the
//! syscall is unavailable). Hashing and signing providers open but are not
//! used for real work; there is no pretend cryptography here.

#![allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms
)]

use std::collections::HashSet;
use std::io::Read;
use std::sync::{Mutex, OnceLock};

type NTSTATUS = i32;

const STATUS_SUCCESS: NTSTATUS = 0;
const STATUS_INVALID_HANDLE: NTSTATUS = 0xC000_0008u32 as i32;
const STATUS_INVALID_PARAMETER: NTSTATUS = 0xC000_000Du32 as i32;
const STATUS_NOT_IMPLEMENTED: NTSTATUS = 0xC000_0002u32 as i32;

/// `BCRYPT_USE_SYSTEM_PREFERRED_RNG`: no provider needed.
const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

const BCRYPT_RNG_ALGORITHM: &str = "RNG";

/// A provider object: the algorithm it names (random, or accepted but not
/// exercised for the hashing providers the title only probes).
struct Provider {
    algorithm: String,
}

fn providers() -> &'static Mutex<HashSet<usize>> {
    static PROVIDERS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    PROVIDERS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn providers_locked() -> std::sync::MutexGuard<'static, HashSet<usize>> {
    providers()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

fn wide(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above.
    Some(String::from_utf16_lossy(unsafe {
        core::slice::from_raw_parts(text, len)
    }))
}

/// `BCryptOpenAlgorithmProvider`: opens a provider for `algorithm`.
pub unsafe extern "win64" fn BCryptOpenAlgorithmProvider(
    algorithm_handle: *mut usize,
    algorithm: *const u16,
    implementation: *const u16,
    _flags: u32,
) -> NTSTATUS {
    if algorithm_handle.is_null() || algorithm.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    let _ = implementation;
    let Some(name) = wide(algorithm) else {
        return STATUS_INVALID_PARAMETER;
    };
    let provider = Box::new(Provider {
        algorithm: name.clone(),
    });
    let handle = Box::into_raw(provider) as usize;
    providers_locked().insert(handle);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *algorithm_handle = handle };
    // The RNG algorithm is real; other names open so a probe can succeed,
    // but no operation is promised for them.
    let _ = BCRYPT_RNG_ALGORITHM;
    STATUS_SUCCESS
}

/// `BCryptGenRandom`: random bytes into `buffer`, from the system source.
pub unsafe extern "win64" fn BCryptGenRandom(
    algorithm_handle: usize,
    buffer: *mut u8,
    length: u32,
    flags: u32,
) -> NTSTATUS {
    if buffer.is_null() && length != 0 {
        return STATUS_INVALID_PARAMETER;
    }
    if length == 0 {
        return STATUS_SUCCESS;
    }
    if algorithm_handle == 0 {
        if flags & BCRYPT_USE_SYSTEM_PREFERRED_RNG == 0 {
            return STATUS_INVALID_HANDLE;
        }
    } else if !providers_locked().contains(&algorithm_handle) {
        return STATUS_INVALID_HANDLE;
    }
    // SAFETY: the caller's buffer holds `length` bytes.
    let output = unsafe { core::slice::from_raw_parts_mut(buffer, length as usize) };
    fill_random(output)
}

/// Fills `output` with random bytes.
fn fill_random(output: &mut [u8]) -> NTSTATUS {
    let mut filled = 0usize;
    while filled < output.len() {
        // SAFETY: a writable slice for the length passed to the kernel.
        let got = unsafe {
            libc::getrandom(
                output[filled..].as_mut_ptr().cast(),
                output.len() - filled,
                0,
            )
        };
        if got > 0 {
            filled += got as usize;
            continue;
        }
        let error = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if error == 4 {
            continue; // EINTR
        }
        // getrandom(2) may not exist on an old kernel: use the device.
        return match device_random(output) {
            Ok(()) => STATUS_SUCCESS,
            Err(()) => STATUS_NOT_IMPLEMENTED,
        };
    }
    STATUS_SUCCESS
}

fn device_random(output: &mut [u8]) -> Result<(), ()> {
    let mut file = std::fs::File::open("/dev/urandom").map_err(|_| ())?;
    file.read_exact(output).map_err(|_| ())
}

/// `BCryptCloseAlgorithmProvider`: releases a provider.
pub unsafe extern "win64" fn BCryptCloseAlgorithmProvider(
    algorithm_handle: usize,
    _flags: u32,
) -> NTSTATUS {
    if algorithm_handle == 0 || !providers_locked().remove(&algorithm_handle) {
        return STATUS_INVALID_HANDLE;
    }
    // SAFETY: a pointer this module made with `Box::into_raw` and just
    // removed from the live set.
    drop(unsafe { Box::from_raw(algorithm_handle as *mut Provider) });
    STATUS_SUCCESS
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "BCryptOpenAlgorithmProvider" => Some(BCryptOpenAlgorithmProvider as *const () as usize),
        "BCryptGenRandom" => Some(BCryptGenRandom as *const () as usize),
        "BCryptCloseAlgorithmProvider" => Some(BCryptCloseAlgorithmProvider as *const () as usize),
        _ => None,
    }
}
