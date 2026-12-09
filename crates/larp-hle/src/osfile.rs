//! The few `std::os::windows` file APIs larp-hle uses, on both hosts.
//!
//! Windows keeps them in `std::os::windows`; Linux has the same operations
//! under `std::os::unix`, with other names. These wrappers pick one, so the
//! call sites stay the same.

use std::ffi::OsStr;
use std::fs::{File, Metadata, OpenOptions};

/// `path` as UTF-16 without a terminator.
pub(crate) fn wide_no_nul(path: &OsStr) -> Vec<u16> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        path.encode_wide().collect()
    }
    #[cfg(not(windows))]
    {
        path.to_string_lossy().encode_utf16().collect()
    }
}

/// Positional read: `FileExt::seek_read` on Windows, `FileExt::read_at`
/// on Linux.
pub(crate) fn read_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, at)
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(buf, at)
    }
}

/// Positional write: `FileExt::seek_write` on Windows,
/// `FileExt::write_at` on Linux.
pub(crate) fn write_at(file: &File, buf: &[u8], at: u64) -> std::io::Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_write(buf, at)
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt;
        file.write_at(buf, at)
    }
}

/// Opens sharing reads (and writes when `write`): `share_mode` on Windows,
/// nothing on Linux (a POSIX descriptor is not locked against readers).
pub(crate) fn shared(opts: &mut OpenOptions, write: bool) -> &mut OpenOptions {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        let share = FILE_SHARE_READ | if write { FILE_SHARE_WRITE } else { 0 };
        opts.share_mode(share)
    }
    #[cfg(not(windows))]
    {
        let _ = write;
        opts
    }
}

/// A file's size: `MetadataExt::file_size` on Windows,
/// `Metadata::len` on Linux.
pub(crate) fn file_size(meta: &Metadata) -> u64 {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_size()
    }
    #[cfg(not(windows))]
    {
        meta.len()
    }
}

/// A file's last write time as a comparable number: the Windows FILETIME,
/// or nanoseconds since the Unix epoch.
pub(crate) fn last_write_time(meta: &Metadata) -> u64 {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.last_write_time()
    }
    #[cfg(not(windows))]
    {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64)
    }
}
