//! Win32 path strings into Unix paths, shared by the kernel32 exports
//! ([`crate::sys_kernel32`]).
//!
//! The HLE layer rewrites the console's virtual drives to host folders
//! before a call reaches the facade, so the text here is already a host
//! path: `\` and `/` both separate, a `\\?\` (or `\??\`) prefix is a
//! length-limit escape and is dropped, `.`/`..` collapse lexically, and a
//! drive letter the title still prepends is an ordinary component (Linux
//! has no Windows drive roots; the layer has already mapped the ones it
//! mounted).
//!
//! Windows paths are case-insensitive and POSIX ones are not: an open
//! first tries the exact name, then walks the directory listing folding
//! ASCII case ([`resolve_existing`]). Nothing is cached: a directory may
//! change between calls, and Windows' full Unicode case folding is not
//! implemented (ASCII only, documented).

#![allow(dead_code)]
#![allow(clippy::upper_case_acronyms)]

use std::ffi::{CStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_PATH_NOT_FOUND: u32 = 3;
pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_NOT_SAME_DEVICE: u32 = 17;
pub const ERROR_NO_MORE_FILES: u32 = 18;
pub const ERROR_SHARING_VIOLATION: u32 = 32;
pub const ERROR_GEN_FAILURE: u32 = 31;
pub const ERROR_FILE_EXISTS: u32 = 80;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_DISK_FULL: u32 = 112;
pub const ERROR_INVALID_NAME: u32 = 123;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_DIR_NOT_EMPTY: u32 = 145;
pub const ERROR_ALREADY_EXISTS: u32 = 183;
pub const ERROR_FILENAME_EXCED_RANGE: u32 = 206;
pub const ERROR_DIRECTORY: u32 = 267;

/// Reads a NUL-terminated UTF-16 string (at most 32K units, as Win32).
///
/// # Safety
/// `text`, when not null, must point at a NUL-terminated wide string.
pub unsafe fn wide_string(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above and stop at the NUL.
    let units = unsafe { core::slice::from_raw_parts(text, len) };
    Some(String::from_utf16_lossy(units))
}

/// Reads a NUL-terminated narrow string as UTF-8 (lossy).
///
/// # Safety
/// `text`, when not null, must point at a NUL-terminated string.
pub unsafe fn narrow_string(text: *const u8) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: a C string, as the caller promised.
    let text = unsafe { CStr::from_ptr(text.cast()) };
    Some(text.to_string_lossy().into_owned())
}

/// The Unix path a Win32 path string names.
///
/// `\` and `/` both separate; `\\?\`, `\??\` and `//?/` prefixes are
/// dropped; `\\?\UNC\server\share` becomes `//server/share`; `.` and `..`
/// collapse (a leading `..` of a relative path is kept); an empty path is
/// `ERROR_PATH_NOT_FOUND` and an embedded NUL `ERROR_INVALID_NAME`.
pub fn to_unix(text: &str) -> Result<PathBuf, u32> {
    if text.contains('\0') {
        return Err(ERROR_INVALID_NAME);
    }
    let mut rest = text;
    while let Some(tail) = rest
        .strip_prefix(r"\\?\")
        .or_else(|| rest.strip_prefix("//?/"))
        .or_else(|| rest.strip_prefix(r"\??\"))
    {
        rest = tail;
    }
    // The verbatim spelling of a network path keeps its UNC meaning.
    let rest = if rest.len() >= 4
        && (rest[..4].eq_ignore_ascii_case(r"UNC\") || rest[..4].eq_ignore_ascii_case("UNC/"))
    {
        format!("//{}", &rest[4..])
    } else {
        rest.to_owned()
    };
    let slashed = rest.replace('\\', "/");
    if slashed.is_empty() {
        return Err(ERROR_PATH_NOT_FOUND);
    }
    Ok(normalize_path(Path::new(&slashed)))
}

/// Lexically normalizes `path`: drops `.`, folds `..` into the previous
/// component (clamped at `/` for absolute paths, kept at the front of a
/// relative one), collapses repeated separators.
pub fn normalize_path(path: &Path) -> PathBuf {
    let absolute = path.is_absolute();
    let mut parts: Vec<OsString> = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if parts.last().is_some_and(|last| last.as_os_str() != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push(OsString::from(".."));
                }
            }
            Component::Normal(name) => parts.push(name.to_os_string()),
        }
    }
    let mut out = PathBuf::new();
    if absolute {
        out.push("/");
    }
    for part in parts {
        out.push(part);
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// `path` with every component's case corrected to what the directory
/// listing has, when it exists under some casing. `None` if a component
/// has no case-insensitive match either.
pub fn resolve_existing(path: &Path) -> Option<PathBuf> {
    let mut current = if path.is_absolute() {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for component in path.components() {
        match component {
            Component::Prefix(_) => {}
            Component::RootDir => current = PathBuf::from("/"),
            Component::CurDir => {}
            Component::ParentDir => current.push(".."),
            Component::Normal(name) => {
                let candidate = current.join(name);
                if candidate.exists() {
                    current = candidate;
                    continue;
                }
                let directory = if current.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    current.as_path()
                };
                let found = std::fs::read_dir(directory)
                    .ok()?
                    .filter_map(|entry| entry.ok())
                    .find(|entry| {
                        entry
                            .file_name()
                            .as_bytes()
                            .eq_ignore_ascii_case(name.as_bytes())
                    })?
                    .file_name();
                current.push(found);
            }
        }
    }
    if current.as_os_str().is_empty() {
        current.push(".");
    }
    Some(current)
}

/// [`resolve_existing`] but the exact path wins without a directory walk
/// when it exists.
pub fn existing(path: &Path) -> Option<PathBuf> {
    if path.exists() {
        Some(path.to_path_buf())
    } else {
        resolve_existing(path)
    }
}

/// The path a new file would be created at: the parent resolved as
/// [`exists`] would, with the requested leaf kept as given.
pub fn resolve_parent(path: &Path) -> Option<PathBuf> {
    let parent = path.parent()?;
    let name = path.file_name()?;
    let parent = if parent.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        resolve_existing(parent)?
    };
    Some(parent.join(name))
}

/// `path` as NUL-terminated UTF-16 (lossy for non-UTF-8 names).
pub fn to_wide(path: &Path) -> Vec<u16> {
    let mut wide: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
    wide.push(0);
    wide
}

/// The Win32 error a failed filesystem call maps to.
pub fn io_code(error: &std::io::Error, path: &Path) -> u32 {
    match error.raw_os_error() {
        // ENOENT: the file or one of its directories is missing.
        Some(2) => not_found_code(path),
        // EACCES, EPERM, EISDIR, EROFS.
        Some(13) | Some(1) | Some(21) | Some(30) => ERROR_ACCESS_DENIED,
        // EEXIST.
        Some(17) => ERROR_ALREADY_EXISTS,
        // ENOTDIR.
        Some(20) => ERROR_PATH_NOT_FOUND,
        // EXDEV.
        Some(18) => ERROR_NOT_SAME_DEVICE,
        // ENOSPC, EDQUOT.
        Some(28) | Some(122) => ERROR_DISK_FULL,
        // ENOTEMPTY.
        Some(39) => ERROR_DIR_NOT_EMPTY,
        // ENAMETOOLONG.
        Some(36) => ERROR_FILENAME_EXCED_RANGE,
        // EBUSY, ETXTBSY.
        Some(16) | Some(26) => ERROR_SHARING_VIOLATION,
        _ => match error.kind() {
            std::io::ErrorKind::NotFound => not_found_code(path),
            std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
            std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
            _ => ERROR_GEN_FAILURE,
        },
    }
}

/// `ERROR_PATH_NOT_FOUND` when a directory above `path` is missing,
/// `ERROR_FILE_NOT_FOUND` otherwise.
pub fn not_found_code(path: &Path) -> u32 {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() && !parent.exists() => ERROR_PATH_NOT_FOUND,
        _ => ERROR_FILE_NOT_FOUND,
    }
}

/// A Win32 `FILETIME` (100 ns ticks since 1601), in the field layout the
/// title reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FILETIME {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

/// Seconds between 1601-01-01 and 1970-01-01.
const WINDOWS_EPOCH_OFFSET: u64 = 11_644_473_600;

/// `time` as a Win32 `FILETIME`.
pub fn filetime(time: std::time::SystemTime) -> FILETIME {
    let ticks = match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => {
            (duration.as_secs() + WINDOWS_EPOCH_OFFSET) * 10_000_000
                + u64::from(duration.subsec_nanos() / 100)
        }
        // Before 1970: clamp to the Windows epoch (no real file predates it).
        Err(_) => WINDOWS_EPOCH_OFFSET * 10_000_000,
    };
    FILETIME {
        dwLowDateTime: ticks as u32,
        dwHighDateTime: (ticks >> 32) as u32,
    }
}

/// `time` as Unix seconds (negative before 1970).
pub fn unix_seconds(time: std::time::SystemTime) -> i64 {
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => duration.as_secs() as i64,
        Err(error) => -(error.duration().as_secs() as i64),
    }
}

/// A metadata timestamp, or the Unix epoch when the filesystem has none.
pub fn metadata_time(time: Result<std::time::SystemTime, std::io::Error>) -> std::time::SystemTime {
    time.unwrap_or(std::time::UNIX_EPOCH)
}

/// Bytes on the filesystem holding `path`, in the three totals
/// `GetDiskFreeSpaceExW` reports.
#[derive(Clone, Copy, Debug)]
pub struct DiskSpace {
    /// Bytes free to the caller (`f_bavail`).
    pub available: u64,
    /// Bytes on the volume (`f_blocks`).
    pub total: u64,
    /// Bytes free (`f_bfree`).
    pub free: u64,
    /// Fragment (block) size (`f_frsize`), the unit the cluster counts use.
    pub fragment: u64,
}

/// `statvfs`'s struct: glibc and musl agree on the leading fields (all
/// `unsigned long` on x86_64), and the tail is spare space we never read.
/// The buffer is oversized so a libc that appends fields still fits.
#[repr(C)]
struct StatVfs {
    words: [u64; 16],
}

unsafe extern "C" {
    fn statvfs(path: *const core::ffi::c_char, buffer: *mut StatVfs) -> core::ffi::c_int;
}

/// The space on the volume holding `path`, through `statvfs`.
pub fn disk_space(path: &Path) -> Option<DiskSpace> {
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut buffer = StatVfs { words: [0; 16] };
    // SAFETY: a NUL-terminated path and a buffer larger than the C struct.
    if unsafe { statvfs(path.as_ptr(), &mut buffer) } != 0 {
        return None;
    }
    // f_bsize, f_frsize, f_blocks, f_bfree, f_bavail.
    let fragment = buffer.words[1];
    Some(DiskSpace {
        total: buffer.words[2].saturating_mul(fragment),
        free: buffer.words[3].saturating_mul(fragment),
        available: buffer.words[4].saturating_mul(fragment),
        fragment,
    })
}
