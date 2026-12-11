//! `kernel32`, `kernelbase`, `ucrtbase` and `msvcp140` file and path calls,
//! natively on Linux.
//!
//! larp-hle forwards the title's Win32 file API through `LoadLibraryExA` +
//! `GetProcAddress` of the host's own kernel32. On Linux there is no such
//! DLL, so this module is the static export table those lookups land on
//! (see [`crate::Win32::library`]): [`export`] maps an export name to the
//! function here.
//!
//! Semantics, as far as a POSIX host can give them:
//!
//! - paths go through [`crate::sys_kernel32_path`] (both separators, the
//!   `\\?\` prefix, lexical `.`/`..`, ASCII-case-insensitive retry),
//! - handles are ids into a process-wide table, like the event handles in
//!   [`crate::foundation`]; sharing modes are accepted and ignored (POSIX
//!   has no mandatory sharing), `FILE_FLAG_OVERLAPPED` is accepted but
//!   every I/O stays synchronous; an `OVERLAPPED`'s offset (0 included) is
//!   used for that transfer and the file pointer is left where it was,
//! - security descriptors and ACLs are not modelled; a read-only attribute
//!   is the owner write bit,
//! - CRT streams are a [`File`] in a box handed out as a `FILE *`, and CRT
//!   descriptors are a small table, so the title's `fread`/`_read` work.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::collections::HashMap;
use std::ffi::{OsString, c_void};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::Win32::Foundation::SetLastError;
use crate::sys_kernel32_path as p;
use crate::sys_kernel32_path::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_DIR_NOT_EMPTY, ERROR_DIRECTORY,
    ERROR_FILE_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NO_MORE_FILES, ERROR_NOT_SAME_DEVICE, FILETIME,
};

type Handle = *mut c_void;

/// `INVALID_HANDLE_VALUE`, as Win32 spells a failed open.
const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
/// `INVALID_FILE_ATTRIBUTES`, as `GetFileAttributes` spells failure.
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
/// `INVALID_SET_FILE_POINTER`, as `SetFilePointer` spells failure.
const INVALID_SET_FILE_POINTER: u32 = u32::MAX;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_READ_DATA: u32 = 0x0001;
const FILE_WRITE_DATA: u32 = 0x0002;
const FILE_APPEND_DATA: u32 = 0x0004;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

const FILE_ATTRIBUTE_READONLY: u32 = 0x1;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x20;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

const FILE_TYPE_UNKNOWN: u32 = 0;
const FILE_TYPE_DISK: u32 = 1;

// Creation dispositions.
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

// Seek methods.
const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

// =====================================================================
// Handle tables
// =====================================================================

/// An open file handle: the file plus what the access flags allow.
struct FileHandle {
    file: File,
    readable: bool,
    writable: bool,
    /// `FILE_APPEND_DATA` without a plain write right: every write goes to
    /// the end, wherever the file pointer is.
    append: bool,
    delete_on_close: bool,
    path: PathBuf,
}

impl Drop for FileHandle {
    fn drop(&mut self) {
        if self.delete_on_close {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn files() -> &'static Mutex<HashMap<usize, FileHandle>> {
    static FILES: OnceLock<Mutex<HashMap<usize, FileHandle>>> = OnceLock::new();
    FILES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn files_locked() -> MutexGuard<'static, HashMap<usize, FileHandle>> {
    files().lock().unwrap_or_else(|error| error.into_inner())
}

/// Registers a file and returns its handle.
///
/// Ids start far above the event table's (which begins at 0x100): the two
/// tables share `CloseHandle` but never an id, so a handle is unambiguous.
fn add_file(handle: FileHandle) -> Handle {
    static NEXT: AtomicUsize = AtomicUsize::new(0x4000_0000);
    let id = NEXT.fetch_add(8, Ordering::Relaxed);
    files_locked().insert(id, handle);
    id as Handle
}

/// The creation, access and write times of a file handle of ours, for the
/// kernel32 extras' `GetFileTime` (Linux has no birth time on every
/// filesystem, so creation falls back to the modification time).
pub(crate) fn file_times(
    handle: Handle,
) -> Option<(
    std::time::SystemTime,
    std::time::SystemTime,
    std::time::SystemTime,
)> {
    with_file(handle, |entry| {
        let metadata = entry.file.metadata().ok()?;
        let modified = metadata.modified().unwrap_or(std::time::UNIX_EPOCH);
        let created = metadata.created().unwrap_or(modified);
        let accessed = metadata.accessed().unwrap_or(modified);
        Some((created, accessed, modified))
    })
    .flatten()
}

/// Sets the access and/or write time of a file handle of ours, for the
/// kernel32 extras' `SetFileTime`. Creation time has no portable setter on
/// Linux and is ignored.
pub(crate) fn set_file_times(
    handle: Handle,
    accessed: Option<std::time::SystemTime>,
    modified: Option<std::time::SystemTime>,
) -> bool {
    with_file(handle, |entry| {
        let mut times = std::fs::FileTimes::new();
        if let Some(accessed) = accessed {
            times = times.set_accessed(accessed);
        }
        if let Some(modified) = modified {
            times = times.set_modified(modified);
        }
        entry.file.set_times(times).is_ok()
    })
    .unwrap_or(false)
}

/// A duplicate of the std file behind a Win32 file handle, for a layer that
/// reads the file itself (DirectStorage). The duplicate shares the file
/// offset with the original (`dup`), so callers use positional reads; the
/// handle table keeps ownership, so closing this one does not close ours.
pub fn duplicate_file(handle: *mut core::ffi::c_void) -> Option<std::fs::File> {
    let table = files_locked();
    table.get(&(handle as usize))?.file.try_clone().ok()
}

/// Runs `action` on the file behind `handle`, if it is one of ours.
fn with_file<T>(handle: Handle, action: impl FnOnce(&mut FileHandle) -> T) -> Option<T> {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut table = files_locked();
    table.get_mut(&(handle as usize)).map(action)
}

/// One directory enumeration.
struct FindHandle {
    entries: Vec<FindEntry>,
    next: usize,
}

/// One entry of a directory enumeration, snapshotted at `FindFirst`.
struct FindEntry {
    name: OsString,
    attributes: u32,
    size: u64,
    created: FILETIME,
    accessed: FILETIME,
    written: FILETIME,
}

fn finds() -> &'static Mutex<HashMap<usize, FindHandle>> {
    static FINDS: OnceLock<Mutex<HashMap<usize, FindHandle>>> = OnceLock::new();
    FINDS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn finds_locked() -> MutexGuard<'static, HashMap<usize, FindHandle>> {
    finds().lock().unwrap_or_else(|error| error.into_inner())
}

fn add_find(handle: FindHandle) -> Handle {
    static NEXT: AtomicUsize = AtomicUsize::new(0x5000_0000);
    let id = NEXT.fetch_add(8, Ordering::Relaxed);
    finds_locked().insert(id, handle);
    id as Handle
}

/// The file descriptors `_open` hands out.
struct CrtFd {
    file: File,
    append: bool,
}

fn crt_fds() -> &'static Mutex<HashMap<i32, CrtFd>> {
    static FDS: OnceLock<Mutex<HashMap<i32, CrtFd>>> = OnceLock::new();
    FDS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn crt_fds_locked() -> MutexGuard<'static, HashMap<i32, CrtFd>> {
    crt_fds().lock().unwrap_or_else(|error| error.into_inner())
}

/// A CRT stream (`FILE *`): the file in a box, the pointer handed out.
struct CrtStream {
    file: File,
}

// =====================================================================
// kernel32: files
// =====================================================================

/// Opens `requested` with Win32 access, disposition and flags.
fn open_path(requested: &Path, access: u32, disposition: u32, flags: u32) -> Handle {
    if !matches!(disposition, CREATE_NEW..=TRUNCATE_EXISTING) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    }
    let readable = access & (GENERIC_READ | FILE_READ_DATA) != 0;
    let writable = access & (GENERIC_WRITE | FILE_WRITE_DATA | FILE_APPEND_DATA) != 0;
    // A handle opened only for FILE_APPEND_DATA appends every write; a
    // handle with a plain write right uses the file pointer.
    let append = access & FILE_APPEND_DATA != 0 && access & (GENERIC_WRITE | FILE_WRITE_DATA) == 0;
    let delete_on_close = flags & FILE_FLAG_DELETE_ON_CLOSE != 0;

    if disposition == CREATE_NEW && p::existing(requested).is_some() {
        SetLastError(ERROR_ALREADY_EXISTS);
        return INVALID_HANDLE_VALUE;
    }
    let target = if matches!(disposition, OPEN_EXISTING | TRUNCATE_EXISTING) {
        match p::existing(requested) {
            Some(found) => found,
            None => {
                SetLastError(p::not_found_code(requested));
                return INVALID_HANDLE_VALUE;
            }
        }
    } else {
        // Creating: reuse an existing name under any case, else resolve the
        // parent's case and keep the leaf as asked.
        p::existing(requested)
            .or_else(|| p::resolve_parent(requested))
            .unwrap_or_else(|| requested.to_path_buf())
    };

    let mut options = OpenOptions::new();
    // A zero-access handle still has to be opened somehow; the flags on the
    // table entry keep the I/O calls honest.
    if readable || !writable {
        options.read(true);
    }
    if writable {
        options.write(true);
    }
    match disposition {
        CREATE_NEW => {
            options.create_new(true);
            options.write(true);
        }
        CREATE_ALWAYS => {
            options.create(true).truncate(true);
            options.write(true);
        }
        OPEN_EXISTING => {}
        OPEN_ALWAYS => {
            // Reuse an existing file read-only if that is all the caller
            // asked for; only a new one needs a write handle.
            if !target.exists() {
                options.create(true);
                options.write(true);
            }
        }
        TRUNCATE_EXISTING => {
            options.truncate(true);
            options.write(true);
        }
        _ => unreachable!(),
    }
    match options.open(&target) {
        Ok(file) => {
            if let Ok(metadata) = file.metadata()
                && metadata.is_dir()
                && flags & FILE_FLAG_BACKUP_SEMANTICS == 0
            {
                SetLastError(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            }
            add_file(FileHandle {
                file,
                readable,
                writable,
                append,
                delete_on_close,
                path: target,
            })
        }
        Err(error) => {
            SetLastError(p::io_code(&error, &target));
            INVALID_HANDLE_VALUE
        }
    }
}

pub unsafe extern "win64" fn CreateFileW(
    lpfilename: *const u16,
    dwdesiredaccess: u32,
    dwsharemode: u32,
    lpsecurityattributes: *const c_void,
    dwcreationdisposition: u32,
    dwflagsandattributes: u32,
    htemplatefile: Handle,
) -> Handle {
    let _ = (dwsharemode, lpsecurityattributes, htemplatefile);
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return INVALID_HANDLE_VALUE;
        }
    };
    open_path(
        &requested,
        dwdesiredaccess,
        dwcreationdisposition,
        dwflagsandattributes,
    )
}

pub unsafe extern "win64" fn CreateFileA(
    lpfilename: *const u8,
    dwdesiredaccess: u32,
    dwsharemode: u32,
    lpsecurityattributes: *const c_void,
    dwcreationdisposition: u32,
    dwflagsandattributes: u32,
    htemplatefile: Handle,
) -> Handle {
    let _ = (dwsharemode, lpsecurityattributes, htemplatefile);
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return INVALID_HANDLE_VALUE;
        }
    };
    open_path(
        &requested,
        dwdesiredaccess,
        dwcreationdisposition,
        dwflagsandattributes,
    )
}

/// `CreateFile2`: the extended parameters carry attributes and flags.
pub unsafe extern "win64" fn CreateFile2(
    lpfilename: *const u16,
    dwdesiredaccess: u32,
    dwsharemode: u32,
    dwcreationdisposition: u32,
    pcreatefileparams: *const c_void,
) -> Handle {
    let mut flags = 0u32;
    if !pcreatefileparams.is_null() {
        // CREATEFILE2_EXTENDED_PARAMETERS: dwSize, dwFileAttributes,
        // dwFlagsAndAttributes, ...
        let base = pcreatefileparams as *const u8;
        // SAFETY: the caller passed the struct; its size is checked first.
        let size = unsafe { core::ptr::read_unaligned(base as *const u32) };
        if size >= 12 {
            // SAFETY: the field is inside the struct when dwSize says so.
            flags = unsafe { core::ptr::read_unaligned(base.add(8) as *const u32) };
        }
    }
    let _ = dwsharemode;
    unsafe {
        CreateFileW(
            lpfilename,
            dwdesiredaccess,
            0,
            core::ptr::null(),
            dwcreationdisposition,
            flags,
            core::ptr::null_mut(),
        )
    }
}

/// The offset an `OVERLAPPED` asks for, if the caller passed one.
///
/// OVERLAPPED is { Internal, InternalHigh, union { Offset/OffsetHigh,
/// Pointer }, hEvent } on x64: the offset is two u32 at byte 16. `Some(0)`
/// is a real answer (read at the start): Win32 uses the overlapped offset
/// whenever the structure is given, whatever the file pointer holds. The
/// title's file reads pass an `OVERLAPPED` naming the offset and expect it
/// honoured even after a plain read moved the pointer (`fiDevice` pages).
unsafe fn overlapped_offset(overlapped: *mut c_void) -> Option<u64> {
    if overlapped.is_null() {
        return None;
    }
    let base = overlapped as *const u8;
    // SAFETY: the caller passed a live OVERLAPPED (or null, checked above).
    let low = unsafe { core::ptr::read_unaligned(base.add(16) as *const u32) };
    // SAFETY: as above.
    let high = unsafe { core::ptr::read_unaligned(base.add(20) as *const u32) };
    Some(u64::from(low) | (u64::from(high) << 32))
}

/// A positional read: the file pointer stays where it is, as Win32's
/// overlapped I/O leaves it (`ReadFile` with an `OVERLAPPED` neither uses
/// nor updates the pointer).
fn read_at(file: &File, buffer: &mut [u8], at: u64) -> std::io::Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        file.seek_read(buffer, at)
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt as _;
        file.read_at(buffer, at)
    }
}

/// A positional write, as [`read_at`] is for reads.
fn write_at(file: &File, buffer: &[u8], at: u64) -> std::io::Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        file.seek_write(buffer, at)
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt as _;
        file.write_at(buffer, at)
    }
}

/// Records bytes transferred in an `OVERLAPPED` (InternalHigh), if any.
unsafe fn overlapped_transferred(overlapped: *mut c_void, transferred: usize) {
    if overlapped.is_null() {
        return;
    }
    // SAFETY: the caller passed a live OVERLAPPED (InternalHigh is usize).
    unsafe {
        core::ptr::write_unaligned((overlapped as *mut u8).add(8) as *mut usize, transferred)
    };
}

pub unsafe extern "win64" fn ReadFile(
    hfile: Handle,
    lpbuffer: *mut u8,
    nnumberofbytestoread: u32,
    lpnumberofbytesread: *mut u32,
    lpoverlapped: *mut c_void,
) -> i32 {
    if !lpnumberofbytesread.is_null() {
        // SAFETY: the caller passed a writable out pointer.
        unsafe { *lpnumberofbytesread = 0 };
    }
    let result = with_file(hfile, |handle| {
        if !handle.readable {
            SetLastError(ERROR_ACCESS_DENIED);
            return 0;
        }
        if lpbuffer.is_null() && nnumberofbytestoread != 0 {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if nnumberofbytestoread == 0 {
            return 1;
        }
        // SAFETY: the caller's buffer holds that many bytes.
        let buffer =
            unsafe { core::slice::from_raw_parts_mut(lpbuffer, nnumberofbytestoread as usize) };
        // An OVERLAPPED names the offset (0 included) and leaves the file
        // pointer alone; without one the read starts at the pointer.
        let read = match unsafe { overlapped_offset(lpoverlapped) } {
            Some(offset) => read_at(&handle.file, buffer, offset),
            None => handle.file.read(buffer),
        };
        match read {
            Ok(read) => {
                if !lpnumberofbytesread.is_null() {
                    // SAFETY: a writable out pointer, checked above.
                    unsafe { *lpnumberofbytesread = read as u32 };
                }
                // SAFETY: the caller's OVERLAPPED, if any.
                unsafe { overlapped_transferred(lpoverlapped, read) };
                1
            }
            Err(error) => {
                SetLastError(p::io_code(&error, Path::new("")));
                0
            }
        }
    });
    match result {
        Some(done) => done,
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            0
        }
    }
}

pub unsafe extern "win64" fn WriteFile(
    hfile: Handle,
    lpbuffer: *const u8,
    nnumberofbytestowrite: u32,
    lpnumberofbyteswritten: *mut u32,
    lpoverlapped: *mut c_void,
) -> i32 {
    if !lpnumberofbyteswritten.is_null() {
        // SAFETY: the caller passed a writable out pointer.
        unsafe { *lpnumberofbyteswritten = 0 };
    }
    let result = with_file(hfile, |handle| {
        if !handle.writable {
            SetLastError(ERROR_ACCESS_DENIED);
            return 0;
        }
        if lpbuffer.is_null() && nnumberofbytestowrite != 0 {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if nnumberofbytestowrite == 0 {
            return 1;
        }
        if handle.append {
            // FILE_APPEND_DATA: every write goes to the end, wherever the
            // pointer is (an OVERLAPPED offset does not move it).
            if let Err(error) = handle.file.seek(SeekFrom::End(0)) {
                SetLastError(p::io_code(&error, Path::new("")));
                return 0;
            }
        }
        // SAFETY: the caller's buffer holds that many bytes.
        let buffer =
            unsafe { core::slice::from_raw_parts(lpbuffer, nnumberofbytestowrite as usize) };
        // An OVERLAPPED names the offset (0 included) and leaves the file
        // pointer alone; without one the write starts at the pointer.
        let written = if handle.append {
            handle.file.write(buffer)
        } else {
            match unsafe { overlapped_offset(lpoverlapped) } {
                Some(offset) => write_at(&handle.file, buffer, offset),
                None => handle.file.write(buffer),
            }
        };
        match written {
            Ok(written) => {
                if !lpnumberofbyteswritten.is_null() {
                    // SAFETY: a writable out pointer, checked above.
                    unsafe { *lpnumberofbyteswritten = written as u32 };
                }
                // SAFETY: the caller's OVERLAPPED, if any.
                unsafe { overlapped_transferred(lpoverlapped, written) };
                1
            }
            Err(error) => {
                SetLastError(p::io_code(&error, Path::new("")));
                0
            }
        }
    });
    match result {
        Some(done) => done,
        None => {
            SetLastError(ERROR_INVALID_HANDLE);
            0
        }
    }
}

pub unsafe extern "win64" fn SetFilePointerEx(
    hfile: Handle,
    lidistancetomove: i64,
    lpnewfilepointer: *mut i64,
    dwmovemethod: u32,
) -> i32 {
    let result = with_file(hfile, |handle| {
        let seek = match dwmovemethod {
            FILE_BEGIN => SeekFrom::Start(lidistancetomove.max(0) as u64),
            FILE_CURRENT => SeekFrom::Current(lidistancetomove),
            FILE_END => SeekFrom::End(lidistancetomove),
            _ => {
                SetLastError(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };
        match handle.file.seek(seek) {
            Ok(position) => {
                if !lpnewfilepointer.is_null() {
                    // SAFETY: the caller passed a writable out pointer.
                    unsafe { *lpnewfilepointer = position as i64 };
                }
                1
            }
            Err(error) => {
                SetLastError(p::io_code(&error, Path::new("")));
                0
            }
        }
    });
    result.unwrap_or_else(|| {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    })
}

pub unsafe extern "win64" fn SetFilePointer(
    hfile: Handle,
    ldistancetomove: i32,
    lpdistancetomovehigh: *mut i32,
    dwmovemethod: u32,
) -> u32 {
    let distance = if lpdistancetomovehigh.is_null() {
        i64::from(ldistancetomove)
    } else {
        // SAFETY: the caller passed the high half when it is not null.
        let high = unsafe { *lpdistancetomovehigh };
        (i64::from(high) << 32) | i64::from(ldistancetomove as u32)
    };
    let mut new_position = 0i64;
    // SAFETY: a local out parameter.
    if unsafe { SetFilePointerEx(hfile, distance, &mut new_position, dwmovemethod) } == 0 {
        return INVALID_SET_FILE_POINTER;
    }
    if !lpdistancetomovehigh.is_null() {
        // SAFETY: the caller passed the high half when it is not null.
        unsafe { *lpdistancetomovehigh = (new_position >> 32) as i32 };
    }
    new_position as u32
}

pub unsafe extern "win64" fn GetFileSizeEx(hfile: Handle, lpfilesize: *mut i64) -> i32 {
    if lpfilesize.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let result = with_file(hfile, |handle| match handle.file.metadata() {
        Ok(metadata) => {
            // SAFETY: a writable out pointer, checked above.
            unsafe { *lpfilesize = metadata.len() as i64 };
            1
        }
        Err(error) => {
            SetLastError(p::io_code(&error, Path::new("")));
            0
        }
    });
    result.unwrap_or_else(|| {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    })
}

pub unsafe extern "win64" fn GetFileSize(hfile: Handle, lpfilesizehigh: *mut u32) -> u32 {
    let mut size = 0i64;
    // SAFETY: a local out parameter.
    if unsafe { GetFileSizeEx(hfile, &mut size) } == 0 {
        return u32::MAX;
    }
    if !lpfilesizehigh.is_null() {
        // SAFETY: the caller passed the high half when it is not null.
        unsafe { *lpfilesizehigh = (size >> 32) as u32 };
    }
    size as u32
}

pub unsafe extern "win64" fn SetEndOfFile(hfile: Handle) -> i32 {
    let result = with_file(hfile, |handle| {
        let position = match handle.file.stream_position() {
            Ok(position) => position,
            Err(error) => {
                SetLastError(p::io_code(&error, Path::new("")));
                return 0;
            }
        };
        match handle.file.set_len(position) {
            Ok(()) => 1,
            Err(error) => {
                SetLastError(p::io_code(&error, Path::new("")));
                0
            }
        }
    });
    result.unwrap_or_else(|| {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    })
}

pub unsafe extern "win64" fn FlushFileBuffers(hfile: Handle) -> i32 {
    let result = with_file(hfile, |handle| match handle.file.sync_data() {
        Ok(()) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, Path::new("")));
            0
        }
    });
    result.unwrap_or_else(|| {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    })
}

pub unsafe extern "win64" fn GetFileType(hfile: Handle) -> u32 {
    if with_file(hfile, |_| ()).is_some() {
        FILE_TYPE_DISK
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        FILE_TYPE_UNKNOWN
    }
}

pub unsafe extern "win64" fn LockFile(
    hfile: Handle,
    dwfileoffsetlow: u32,
    dwfileoffsethigh: u32,
    nnumberofbytestolocklow: u32,
    nnumberofbytestolockhigh: u32,
) -> i32 {
    let _ = (
        dwfileoffsetlow,
        dwfileoffsethigh,
        nnumberofbytestolocklow,
        nnumberofbytestolockhigh,
    );
    lock_result(hfile)
}

pub unsafe extern "win64" fn UnlockFile(
    hfile: Handle,
    dwfileoffsetlow: u32,
    dwfileoffsethigh: u32,
    nnumberofbytestounlocklow: u32,
    nnumberofbytestounlockhigh: u32,
) -> i32 {
    let _ = (
        dwfileoffsetlow,
        dwfileoffsethigh,
        nnumberofbytestounlocklow,
        nnumberofbytestounlockhigh,
    );
    lock_result(hfile)
}

pub unsafe extern "win64" fn LockFileEx(
    hfile: Handle,
    dwflags: u32,
    dwreserved: u32,
    nnumberofbytestolocklow: u32,
    nnumberofbytestolockhigh: u32,
    lpoverlapped: *mut c_void,
) -> i32 {
    let _ = (
        dwflags,
        dwreserved,
        nnumberofbytestolocklow,
        nnumberofbytestolockhigh,
        lpoverlapped,
    );
    lock_result(hfile)
}

pub unsafe extern "win64" fn UnlockFileEx(
    hfile: Handle,
    dwreserved: u32,
    nnumberofbytestounlocklow: u32,
    nnumberofbytestounlockhigh: u32,
    lpoverlapped: *mut c_void,
) -> i32 {
    let _ = (
        dwreserved,
        nnumberofbytestounlocklow,
        nnumberofbytestounlockhigh,
        lpoverlapped,
    );
    lock_result(hfile)
}

/// Byte-range locks have no POSIX mandatory equivalent here: a valid handle
/// succeeds and nothing is locked.
fn lock_result(handle: Handle) -> i32 {
    if with_file(handle, |_| ()).is_some() {
        1
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    }
}

// =====================================================================
// kernel32: find
// =====================================================================

/// `WIN32_FIND_DATAW`, as the title reads it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WIN32_FIND_DATAW {
    pub dwFileAttributes: u32,
    pub ftCreationTime: FILETIME,
    pub ftLastAccessTime: FILETIME,
    pub ftLastWriteTime: FILETIME,
    pub nFileSizeHigh: u32,
    pub nFileSizeLow: u32,
    pub dwReserved0: u32,
    pub dwReserved1: u32,
    pub cFileName: [u16; 260],
    pub cAlternateFileName: [u16; 14],
}

/// `WIN32_FIND_DATAA` (narrow names are UTF-8 here).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WIN32_FIND_DATAA {
    pub dwFileAttributes: u32,
    pub ftCreationTime: FILETIME,
    pub ftLastAccessTime: FILETIME,
    pub ftLastWriteTime: FILETIME,
    pub nFileSizeHigh: u32,
    pub nFileSizeLow: u32,
    pub dwReserved0: u32,
    pub dwReserved1: u32,
    pub cFileName: [u8; 260],
    pub cAlternateFileName: [u8; 14],
}

/// `WIN32_FILE_ATTRIBUTE_DATA`, as `GetFileAttributesExW` fills it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WIN32_FILE_ATTRIBUTE_DATA {
    pub dwFileAttributes: u32,
    pub ftCreationTime: FILETIME,
    pub ftLastAccessTime: FILETIME,
    pub ftLastWriteTime: FILETIME,
    pub nFileSizeHigh: u32,
    pub nFileSizeLow: u32,
}

/// The attributes `metadata` carries: directory or archive, read-only and
/// reparse point where POSIX has them.
fn attributes(metadata: &std::fs::Metadata) -> u32 {
    let mut attributes = if metadata.is_dir() {
        FILE_ATTRIBUTE_DIRECTORY
    } else {
        FILE_ATTRIBUTE_ARCHIVE
    };
    if metadata.permissions().readonly() {
        attributes |= FILE_ATTRIBUTE_READONLY;
    }
    if metadata.file_type().is_symlink() {
        attributes |= FILE_ATTRIBUTE_REPARSE_POINT;
    }
    if attributes == 0 {
        FILE_ATTRIBUTE_NORMAL
    } else {
        attributes
    }
}

fn entry(entry: &std::fs::DirEntry) -> Option<FindEntry> {
    let name = entry.file_name();
    let metadata = entry.metadata().ok()?;
    Some(FindEntry {
        name,
        attributes: attributes(&metadata),
        size: metadata.len(),
        created: p::filetime(p::metadata_time(metadata.created())),
        accessed: p::filetime(p::metadata_time(metadata.accessed())),
        written: p::filetime(p::metadata_time(metadata.modified())),
    })
}

/// DOS wildcard match, case-insensitive: `*` any run, `?` one byte.
///
/// Byte-oriented rather than UTF-16: exact for ASCII names (the common case)
/// and for a non-ASCII name matched by a literal pattern, since both sides
/// are UTF-8; `?` over a multi-byte character does not match.
fn dos_match(pattern: &str, name: &[u8]) -> bool {
    let mut pattern = pattern.as_bytes().to_vec();
    // DOS quirks: `*.*` is every name, and a trailing dot means "any
    // extension" (so `foo.` matches `foo`).
    if pattern == b"*.*" {
        pattern = b"*".to_vec();
    } else if pattern.last() == Some(&b'.') {
        pattern.push(b'*');
    }
    let mut p = 0usize;
    let mut n = 0usize;
    let mut star: Option<usize> = None;
    let mut star_name = 0usize;
    while n < name.len() {
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p].eq_ignore_ascii_case(&name[n])) {
            p += 1;
            n += 1;
        } else if p < pattern.len() && pattern[p] == b'*' {
            star = Some(p);
            star_name = n;
            p += 1;
        } else if let Some(star_p) = star {
            p = star_p + 1;
            star_name += 1;
            n = star_name;
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&unit| unit == b'*')
}

/// Splits `pattern` (an already-normalized Unix path) into the directory to
/// list and the wildcard for the names in it.
fn split_pattern(pattern: &Path) -> (PathBuf, String) {
    let text = pattern.to_string_lossy();
    match text.rfind('/') {
        Some(index) => {
            let directory = if index == 0 { "/" } else { &text[..index] };
            let wildcard = &text[index + 1..];
            (
                PathBuf::from(directory),
                if wildcard.is_empty() {
                    "*".to_owned()
                } else {
                    wildcard.to_owned()
                },
            )
        }
        None => (PathBuf::from("."), text.into_owned()),
    }
}

fn find_first(pattern: &Path, data: *mut c_void, wide: bool) -> Handle {
    let (directory, wildcard) = split_pattern(pattern);
    let directory = p::existing(&directory).unwrap_or(directory);
    let listing = match std::fs::read_dir(&directory) {
        Ok(listing) => listing,
        Err(error) => {
            SetLastError(p::io_code(&error, &directory));
            return INVALID_HANDLE_VALUE;
        }
    };
    let mut entries: Vec<FindEntry> = listing
        .filter_map(|entry| entry.ok())
        .filter(|entry| dos_match(&wildcard, entry.file_name().as_bytes()))
        .filter_map(|entry| self::entry(&entry))
        .collect();
    // NTFS enumerates in name order; do the same for determinism.
    entries.sort_by(|a, b| {
        a.name
            .to_string_lossy()
            .to_ascii_lowercase()
            .cmp(&b.name.to_string_lossy().to_ascii_lowercase())
    });
    if entries.is_empty() {
        SetLastError(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }
    if wide {
        // SAFETY: the caller passed room for a WIN32_FIND_DATAW.
        unsafe { write_find_data_w(data, &entries[0]) };
    } else {
        // SAFETY: the caller passed room for a WIN32_FIND_DATAA.
        unsafe { write_find_data_a(data, &entries[0]) };
    }
    add_find(FindHandle { entries, next: 1 })
}

/// A pattern path that ends in a separator lists the directory itself.
fn pattern_path(text: &str) -> Result<PathBuf, u32> {
    if text.ends_with(['\\', '/']) {
        p::to_unix(&format!("{text}*"))
    } else {
        p::to_unix(text)
    }
}

pub unsafe extern "win64" fn FindFirstFileW(
    lpfilename: *const u16,
    lpfindfiledata: *mut c_void,
) -> Handle {
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    };
    match pattern_path(&text) {
        Ok(pattern) => find_first(&pattern, lpfindfiledata, true),
        Err(error) => {
            SetLastError(error);
            INVALID_HANDLE_VALUE
        }
    }
}

pub unsafe extern "win64" fn FindFirstFileA(
    lpfilename: *const u8,
    lpfindfiledata: *mut c_void,
) -> Handle {
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    };
    match pattern_path(&text) {
        Ok(pattern) => find_first(&pattern, lpfindfiledata, false),
        Err(error) => {
            SetLastError(error);
            INVALID_HANDLE_VALUE
        }
    }
}

pub unsafe extern "win64" fn FindFirstFileExW(
    lpfilename: *const u16,
    finfolevelid: i32,
    lpfindfiledata: *mut c_void,
    fsearchop: i32,
    lpsearchfilter: *const c_void,
    dwadditionalflags: u32,
) -> Handle {
    let _ = (finfolevelid, fsearchop, lpsearchfilter, dwadditionalflags);
    unsafe { FindFirstFileW(lpfilename, lpfindfiledata) }
}

pub unsafe extern "win64" fn FindNextFileW(hfindfile: Handle, lpfindfiledata: *mut c_void) -> i32 {
    let mut table = finds_locked();
    let Some(find) = table.get_mut(&(hfindfile as usize)) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(entry) = find.entries.get(find.next) else {
        SetLastError(ERROR_NO_MORE_FILES);
        return 0;
    };
    find.next += 1;
    // SAFETY: the caller passed room for a WIN32_FIND_DATAW.
    unsafe { write_find_data_w(lpfindfiledata, entry) };
    1
}

pub unsafe extern "win64" fn FindNextFileA(hfindfile: Handle, lpfindfiledata: *mut c_void) -> i32 {
    let mut table = finds_locked();
    let Some(find) = table.get_mut(&(hfindfile as usize)) else {
        SetLastError(ERROR_INVALID_HANDLE);
        return 0;
    };
    let Some(entry) = find.entries.get(find.next) else {
        SetLastError(ERROR_NO_MORE_FILES);
        return 0;
    };
    find.next += 1;
    // SAFETY: the caller passed room for a WIN32_FIND_DATAA.
    unsafe { write_find_data_a(lpfindfiledata, entry) };
    1
}

pub unsafe extern "win64" fn FindClose(hfindfile: Handle) -> i32 {
    if finds_locked().remove(&(hfindfile as usize)).is_some() {
        1
    } else {
        SetLastError(ERROR_INVALID_HANDLE);
        0
    }
}

unsafe fn write_find_data_w(data: *mut c_void, entry: &FindEntry) {
    if data.is_null() {
        return;
    }
    // SAFETY: the caller passed room for a WIN32_FIND_DATAW.
    let out = unsafe { &mut *(data as *mut WIN32_FIND_DATAW) };
    out.dwFileAttributes = entry.attributes;
    out.ftCreationTime = entry.created;
    out.ftLastAccessTime = entry.accessed;
    out.ftLastWriteTime = entry.written;
    out.nFileSizeHigh = (entry.size >> 32) as u32;
    out.nFileSizeLow = entry.size as u32;
    out.dwReserved0 = 0;
    out.dwReserved1 = 0;
    out.cFileName = [0; 260];
    let name: Vec<u16> = entry.name.to_string_lossy().encode_utf16().collect();
    let len = name.len().min(259);
    out.cFileName[..len].copy_from_slice(&name[..len]);
    out.cAlternateFileName = [0; 14];
}

unsafe fn write_find_data_a(data: *mut c_void, entry: &FindEntry) {
    if data.is_null() {
        return;
    }
    // SAFETY: the caller passed room for a WIN32_FIND_DATAA.
    let out = unsafe { &mut *(data as *mut WIN32_FIND_DATAA) };
    out.dwFileAttributes = entry.attributes;
    out.ftCreationTime = entry.created;
    out.ftLastAccessTime = entry.accessed;
    out.ftLastWriteTime = entry.written;
    out.nFileSizeHigh = (entry.size >> 32) as u32;
    out.nFileSizeLow = entry.size as u32;
    out.dwReserved0 = 0;
    out.dwReserved1 = 0;
    out.cFileName = [0; 260];
    let name = entry.name.to_string_lossy();
    let bytes = name.as_bytes();
    let len = bytes.len().min(259);
    out.cFileName[..len].copy_from_slice(&bytes[..len]);
    out.cAlternateFileName = [0; 14];
}

// =====================================================================
// kernel32: attributes, directories, names
// =====================================================================

pub unsafe extern "win64" fn GetFileAttributesW(lpfilename: *const u16) -> u32 {
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return INVALID_FILE_ATTRIBUTES;
        }
    };
    match p::existing(&requested) {
        Some(path) => match std::fs::metadata(&path) {
            Ok(metadata) => attributes(&metadata),
            Err(error) => {
                SetLastError(p::io_code(&error, &path));
                INVALID_FILE_ATTRIBUTES
            }
        },
        None => {
            SetLastError(p::not_found_code(&requested));
            INVALID_FILE_ATTRIBUTES
        }
    }
}

pub unsafe extern "win64" fn GetFileAttributesA(lpfilename: *const u8) -> u32 {
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return INVALID_FILE_ATTRIBUTES;
        }
    };
    match p::existing(&requested) {
        Some(path) => match std::fs::metadata(&path) {
            Ok(metadata) => attributes(&metadata),
            Err(error) => {
                SetLastError(p::io_code(&error, &path));
                INVALID_FILE_ATTRIBUTES
            }
        },
        None => {
            SetLastError(p::not_found_code(&requested));
            INVALID_FILE_ATTRIBUTES
        }
    }
}

pub unsafe extern "win64" fn GetFileAttributesExW(
    lpfilename: *const u16,
    finfolevelid: i32,
    lpfileinformation: *mut c_void,
) -> i32 {
    const GET_FILEEX_INFO_LEVELS_STANDARD: i32 = 0;
    if lpfileinformation.is_null() || finfolevelid != GET_FILEEX_INFO_LEVELS_STANDARD {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    let Some(path) = p::existing(&requested) else {
        SetLastError(p::not_found_code(&requested));
        return 0;
    };
    let metadata = match std::fs::metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) => {
            SetLastError(p::io_code(&error, &path));
            return 0;
        }
    };
    // SAFETY: the caller passed room for a WIN32_FILE_ATTRIBUTE_DATA.
    let out = unsafe { &mut *(lpfileinformation as *mut WIN32_FILE_ATTRIBUTE_DATA) };
    out.dwFileAttributes = attributes(&metadata);
    out.ftCreationTime = p::filetime(p::metadata_time(metadata.created()));
    out.ftLastAccessTime = p::filetime(p::metadata_time(metadata.accessed()));
    out.ftLastWriteTime = p::filetime(p::metadata_time(metadata.modified()));
    out.nFileSizeHigh = (metadata.len() >> 32) as u32;
    out.nFileSizeLow = metadata.len() as u32;
    1
}

pub unsafe extern "win64" fn SetFileAttributesW(
    lpfilename: *const u16,
    dwfileattributes: u32,
) -> i32 {
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    set_attributes(&requested, dwfileattributes)
}

pub unsafe extern "win64" fn SetFileAttributesA(
    lpfilename: *const u8,
    dwfileattributes: u32,
) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    set_attributes(&requested, dwfileattributes)
}

/// Only the read-only attribute has a POSIX meaning (the write bits); the
/// rest are accepted and dropped.
fn set_attributes(requested: &Path, attributes: u32) -> i32 {
    let Some(path) = p::existing(requested) else {
        SetLastError(p::not_found_code(requested));
        return 0;
    };
    let Ok(metadata) = std::fs::metadata(&path) else {
        SetLastError(p::not_found_code(requested));
        return 0;
    };
    let mut permissions = metadata.permissions();
    permissions.set_readonly(attributes & FILE_ATTRIBUTE_READONLY != 0);
    match std::fs::set_permissions(&path, permissions) {
        Ok(()) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, &path));
            0
        }
    }
}

pub unsafe extern "win64" fn CreateDirectoryW(
    lppathname: *const u16,
    lpsecurityattributes: *const c_void,
) -> i32 {
    let _ = lpsecurityattributes;
    let Some(text) = (unsafe { p::wide_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    create_directory(&requested)
}

pub unsafe extern "win64" fn CreateDirectoryA(
    lppathname: *const u8,
    lpsecurityattributes: *const c_void,
) -> i32 {
    let _ = lpsecurityattributes;
    let Some(text) = (unsafe { p::narrow_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    create_directory(&requested)
}

fn create_directory(requested: &Path) -> i32 {
    if p::existing(requested).is_some() {
        SetLastError(ERROR_ALREADY_EXISTS);
        return 0;
    }
    let target = p::resolve_parent(requested).unwrap_or_else(|| requested.to_path_buf());
    match std::fs::create_dir(&target) {
        Ok(()) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, &target));
            0
        }
    }
}

pub unsafe extern "win64" fn RemoveDirectoryW(lppathname: *const u16) -> i32 {
    let Some(text) = (unsafe { p::wide_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    remove_directory(&requested)
}

pub unsafe extern "win64" fn RemoveDirectoryA(lppathname: *const u8) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    remove_directory(&requested)
}

fn remove_directory(requested: &Path) -> i32 {
    let Some(path) = p::existing(requested) else {
        SetLastError(p::not_found_code(requested));
        return 0;
    };
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(error) => {
            let code = match error.raw_os_error() {
                // ENOTDIR: it is a file, not a directory.
                Some(20) => ERROR_DIRECTORY,
                // ENOTEMPTY.
                Some(39) => ERROR_DIR_NOT_EMPTY,
                _ => p::io_code(&error, &path),
            };
            SetLastError(code);
            0
        }
    }
}

pub unsafe extern "win64" fn DeleteFileW(lpfilename: *const u16) -> i32 {
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    delete_file(&requested)
}

pub unsafe extern "win64" fn DeleteFileA(lpfilename: *const u8) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    delete_file(&requested)
}

fn delete_file(requested: &Path) -> i32 {
    let Some(path) = p::existing(requested) else {
        SetLastError(p::not_found_code(requested));
        return 0;
    };
    if path.is_dir() {
        SetLastError(ERROR_ACCESS_DENIED);
        return 0;
    }
    // Windows refuses to delete a read-only file; POSIX would not.
    if std::fs::metadata(&path)
        .map(|metadata| metadata.permissions().readonly())
        .unwrap_or(false)
    {
        SetLastError(ERROR_ACCESS_DENIED);
        return 0;
    }
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, &path));
            0
        }
    }
}

pub unsafe extern "win64" fn MoveFileExW(
    lpexistingfilename: *const u16,
    lpnewfilename: *const u16,
    dwflags: u32,
) -> i32 {
    let (Some(from), Some(to)) = (unsafe { p::wide_string(lpexistingfilename) }, unsafe {
        p::wide_string(lpnewfilename)
    }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file(&from, &to, dwflags)
}

pub unsafe extern "win64" fn MoveFileExA(
    lpexistingfilename: *const u8,
    lpnewfilename: *const u8,
    dwflags: u32,
) -> i32 {
    let (Some(from), Some(to)) = (unsafe { p::narrow_string(lpexistingfilename) }, unsafe {
        p::narrow_string(lpnewfilename)
    }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file(&from, &to, dwflags)
}

fn move_file(from: &str, to: &str, flags: u32) -> i32 {
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_COPY_ALLOWED: u32 = 0x2;
    let (Ok(source), Ok(target)) = (p::to_unix(from), p::to_unix(to)) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(source) = p::existing(&source) else {
        SetLastError(p::not_found_code(&source));
        return 0;
    };
    let replace = flags & MOVEFILE_REPLACE_EXISTING != 0;
    let copy_allowed = flags & MOVEFILE_COPY_ALLOWED != 0;
    let target = if replace {
        p::existing(&target)
            .or_else(|| p::resolve_parent(&target))
            .unwrap_or(target)
    } else {
        if p::existing(&target).is_some() {
            SetLastError(ERROR_ALREADY_EXISTS);
            return 0;
        }
        p::resolve_parent(&target).unwrap_or(target)
    };
    match std::fs::rename(&source, &target) {
        Ok(()) => 1,
        // EXDEV: another filesystem; copy when the caller allows it.
        Err(error) if error.raw_os_error() == Some(18) && copy_allowed && source.is_file() => {
            match std::fs::copy(&source, &target) {
                Ok(_) => {
                    let _ = std::fs::remove_file(&source);
                    1
                }
                Err(error) => {
                    SetLastError(p::io_code(&error, &target));
                    0
                }
            }
        }
        Err(error) if error.raw_os_error() == Some(18) => {
            SetLastError(ERROR_NOT_SAME_DEVICE);
            0
        }
        Err(error) => {
            SetLastError(p::io_code(&error, &source));
            0
        }
    }
}

pub unsafe extern "win64" fn CopyFileW(
    lpexistingfilename: *const u16,
    lpnewfilename: *const u16,
    bfailifexists: i32,
) -> i32 {
    let (Some(from), Some(to)) = (unsafe { p::wide_string(lpexistingfilename) }, unsafe {
        p::wide_string(lpnewfilename)
    }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let (Ok(source), Ok(target)) = (p::to_unix(&from), p::to_unix(&to)) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(source) = p::existing(&source) else {
        SetLastError(p::not_found_code(&source));
        return 0;
    };
    let target = p::resolve_parent(&target).unwrap_or(target);
    if bfailifexists != 0 && p::existing(&target).is_some() {
        SetLastError(ERROR_FILE_EXISTS);
        return 0;
    }
    match std::fs::copy(&source, &target) {
        Ok(_) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, &target));
            0
        }
    }
}

pub unsafe extern "win64" fn GetDiskFreeSpaceExW(
    lpdirectoryname: *const u16,
    lpfreebytesavailabletocaller: *mut u64,
    lptotalnumberofbytes: *mut u64,
    lptotalnumberoffreebytes: *mut u64,
) -> i32 {
    let path = if lpdirectoryname.is_null() {
        PathBuf::from("/")
    } else {
        let Some(text) = (unsafe { p::wide_string(lpdirectoryname) }) else {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        };
        match p::to_unix(&text) {
            Ok(path) => path,
            Err(error) => {
                SetLastError(error);
                return 0;
            }
        }
    };
    let resolved = p::existing(&path);
    let Some(space) = p::disk_space(resolved.as_deref().unwrap_or(&path)) else {
        SetLastError(if resolved.is_none() {
            p::not_found_code(&path)
        } else {
            ERROR_ACCESS_DENIED
        });
        return 0;
    };
    if !lpfreebytesavailabletocaller.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lpfreebytesavailabletocaller = space.available };
    }
    if !lptotalnumberofbytes.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lptotalnumberofbytes = space.total };
    }
    if !lptotalnumberoffreebytes.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lptotalnumberoffreebytes = space.free };
    }
    1
}

pub unsafe extern "win64" fn GetDiskFreeSpaceW(
    lprootpathname: *const u16,
    lpsectorspercluster: *mut u32,
    lpbytespersector: *mut u32,
    lpnumberoffreeclusters: *mut u32,
    lptotalnumberofclusters: *mut u32,
) -> i32 {
    let path = if lprootpathname.is_null() {
        PathBuf::from("/")
    } else {
        let Some(text) = (unsafe { p::wide_string(lprootpathname) }) else {
            SetLastError(ERROR_INVALID_PARAMETER);
            return 0;
        };
        match p::to_unix(&text) {
            Ok(path) => path,
            Err(error) => {
                SetLastError(error);
                return 0;
            }
        }
    };
    let resolved = p::existing(&path);
    let Some(space) = p::disk_space(resolved.as_deref().unwrap_or(&path)) else {
        SetLastError(if resolved.is_none() {
            p::not_found_code(&path)
        } else {
            ERROR_ACCESS_DENIED
        });
        return 0;
    };
    let bytes_per_sector = 512u32;
    let sectors_per_cluster = (space.fragment / u64::from(bytes_per_sector)).max(1) as u32;
    if !lpsectorspercluster.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lpsectorspercluster = sectors_per_cluster };
    }
    if !lpbytespersector.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lpbytespersector = bytes_per_sector };
    }
    if !lpnumberoffreeclusters.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lpnumberoffreeclusters = (space.free / space.fragment.max(1)) as u32 };
    }
    if !lptotalnumberofclusters.is_null() {
        // SAFETY: a writable out pointer.
        unsafe { *lptotalnumberofclusters = (space.total / space.fragment.max(1)) as u32 };
    }
    1
}

/// Copies `wide` into a caller's buffer and reports what Win32 does: the
/// length without its NUL on success, the required length (with NUL) when
/// the buffer is too small or absent.
unsafe fn copy_wide_out(wide: &[u16], length: u32, buffer: *mut u16) -> u32 {
    let needed = wide.len() as u32;
    if buffer.is_null() || length == 0 {
        return needed;
    }
    if length < needed {
        // Truncate to what fits, and report the size that would be needed.
        let room = (length as usize) - 1;
        // SAFETY: the caller's buffer holds `length` units.
        unsafe {
            core::ptr::copy_nonoverlapping(wide.as_ptr(), buffer, room);
            *buffer.add(room) = 0;
        }
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    // SAFETY: the caller's buffer holds `length >= needed` units.
    unsafe { core::ptr::copy_nonoverlapping(wide.as_ptr(), buffer, wide.len()) };
    needed - 1
}

pub unsafe extern "win64" fn GetFullPathNameW(
    lpfilename: *const u16,
    nbufferlength: u32,
    lpbuffer: *mut u16,
    lpfilepart: *mut *mut u16,
) -> u32 {
    let Some(text) = (unsafe { p::wide_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let relative = if text.is_empty() {
        PathBuf::from(".")
    } else {
        match p::to_unix(&text) {
            Ok(path) => path,
            Err(error) => {
                SetLastError(error);
                return 0;
            }
        }
    };
    let absolute = if relative.is_absolute() {
        relative
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(relative),
            Err(_) => relative,
        }
    };
    let absolute = p::normalize_path(&absolute);
    let wide = p::to_wide(&absolute);
    let result = unsafe { copy_wide_out(&wide, nbufferlength, lpbuffer) };
    if !lpfilepart.is_null() && !lpbuffer.is_null() {
        let mut part = 0usize;
        for (index, unit) in wide.iter().enumerate() {
            if *unit == u16::from(b'/') {
                part = index + 1;
            }
        }
        // SAFETY: a writable out pointer, checked above.
        unsafe { *lpfilepart = lpbuffer.add(part.min(wide.len() - 1)) };
    }
    result
}

pub unsafe extern "win64" fn GetFullPathNameA(
    lpfilename: *const u8,
    nbufferlength: u32,
    lpbuffer: *mut u8,
    lpfilepart: *mut *mut u8,
) -> u32 {
    let Some(text) = (unsafe { p::narrow_string(lpfilename) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let relative = if text.is_empty() {
        PathBuf::from(".")
    } else {
        match p::to_unix(&text) {
            Ok(path) => path,
            Err(error) => {
                SetLastError(error);
                return 0;
            }
        }
    };
    let absolute = if relative.is_absolute() {
        relative
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(relative),
            Err(_) => relative,
        }
    };
    let absolute = p::normalize_path(&absolute);
    let bytes = absolute.to_string_lossy();
    let mut narrow = bytes.as_bytes().to_vec();
    narrow.push(0);
    let needed = narrow.len() as u32;
    if lpbuffer.is_null() || nbufferlength == 0 {
        return needed;
    }
    if nbufferlength < needed {
        let room = (nbufferlength as usize) - 1;
        // SAFETY: the caller's buffer holds `nbufferlength` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(narrow.as_ptr(), lpbuffer, room);
            *lpbuffer.add(room) = 0;
        }
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    // SAFETY: the caller's buffer holds `nbufferlength >= needed` bytes.
    unsafe { core::ptr::copy_nonoverlapping(narrow.as_ptr(), lpbuffer, narrow.len()) };
    if !lpfilepart.is_null() {
        let mut part = 0usize;
        for (index, unit) in narrow.iter().enumerate() {
            if *unit == b'/' {
                part = index + 1;
            }
        }
        // SAFETY: a writable out pointer, checked above.
        unsafe { *lpfilepart = lpbuffer.add(part.min(narrow.len() - 1)) };
    }
    needed - 1
}

/// The process working directory as UTF-16, NUL-terminated.
fn current_directory_wide() -> Result<Vec<u16>, u32> {
    let cwd = std::env::current_dir().map_err(|error| p::io_code(&error, Path::new("")))?;
    Ok(p::to_wide(&cwd))
}

pub unsafe extern "win64" fn GetCurrentDirectoryW(nbufferlength: u32, lpbuffer: *mut u16) -> u32 {
    match current_directory_wide() {
        Ok(wide) => unsafe { copy_wide_out(&wide, nbufferlength, lpbuffer) },
        Err(error) => {
            SetLastError(error);
            0
        }
    }
}

pub unsafe extern "win64" fn GetCurrentDirectoryA(nbufferlength: u32, lpbuffer: *mut u8) -> u32 {
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            SetLastError(p::io_code(&error, Path::new("")));
            return 0;
        }
    };
    let text = cwd.to_string_lossy();
    let mut narrow = text.as_bytes().to_vec();
    narrow.push(0);
    let needed = narrow.len() as u32;
    if lpbuffer.is_null() || nbufferlength == 0 {
        return needed;
    }
    if nbufferlength < needed {
        let room = (nbufferlength as usize) - 1;
        // SAFETY: the caller's buffer holds `nbufferlength` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(narrow.as_ptr(), lpbuffer, room);
            *lpbuffer.add(room) = 0;
        }
        SetLastError(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    // SAFETY: the caller's buffer holds `nbufferlength >= needed` bytes.
    unsafe { core::ptr::copy_nonoverlapping(narrow.as_ptr(), lpbuffer, narrow.len()) };
    needed - 1
}

pub unsafe extern "win64" fn SetCurrentDirectoryW(lppathname: *const u16) -> i32 {
    let Some(text) = (unsafe { p::wide_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    set_current_directory(&requested)
}

pub unsafe extern "win64" fn SetCurrentDirectoryA(lppathname: *const u8) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(lppathname) }) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let requested = match p::to_unix(&text) {
        Ok(path) => path,
        Err(error) => {
            SetLastError(error);
            return 0;
        }
    };
    set_current_directory(&requested)
}

fn set_current_directory(requested: &Path) -> i32 {
    let Some(path) = p::existing(requested) else {
        SetLastError(p::not_found_code(requested));
        return 0;
    };
    match std::env::set_current_dir(&path) {
        Ok(()) => 1,
        Err(error) => {
            SetLastError(p::io_code(&error, &path));
            0
        }
    }
}

// =====================================================================
// kernel32: handles
// =====================================================================

/// Closes a file or find handle of ours, else falls back to the
/// kernel-object table (`foundation`) the event handles live in.
pub unsafe extern "win64" fn CloseHandle(hobject: Handle) -> i32 {
    if hobject.is_null() {
        SetLastError(ERROR_INVALID_HANDLE);
        return 0;
    }
    if files_locked().remove(&(hobject as usize)).is_some()
        || finds_locked().remove(&(hobject as usize)).is_some()
    {
        return 1;
    }
    crate::Win32::Foundation::CloseHandle(hobject).0
}

// =====================================================================
// ucrtbase: streams, descriptors, stat
// =====================================================================

/// Opens a CRT stream from a C mode string (`"rb"`, `"w+"`, `"ab"`).
fn open_stream(path: &Path, mode: &str) -> *mut c_void {
    let first = mode.chars().next().unwrap_or('r');
    let plus = mode.contains('+');
    let read = first == 'r' || plus;
    let write = first == 'w' || first == 'a' || plus;
    let mut options = OpenOptions::new();
    options.read(read).write(write);
    if first == 'w' {
        options.create(true).truncate(true);
    } else if first == 'a' {
        options.create(true);
    }
    if mode.contains('x') && (first == 'w') {
        options.create_new(true);
    }
    let target = p::existing(path)
        .or_else(|| p::resolve_parent(path))
        .unwrap_or_else(|| path.to_path_buf());
    match options.open(&target) {
        Ok(file) => Box::into_raw(Box::new(CrtStream { file })) as *mut c_void,
        Err(error) => {
            SetLastError(p::io_code(&error, &target));
            core::ptr::null_mut()
        }
    }
}

pub unsafe extern "win64" fn _wfopen(pathname: *const u16, mode: *const u16) -> *mut c_void {
    let (Some(path), Some(mode)) = (unsafe { p::wide_string(pathname) }, unsafe {
        p::wide_string(mode)
    }) else {
        return core::ptr::null_mut();
    };
    let Ok(path) = p::to_unix(&path) else {
        return core::ptr::null_mut();
    };
    open_stream(&path, &mode)
}

pub unsafe extern "win64" fn _wfopen_s(
    pfile: *mut *mut c_void,
    pathname: *const u16,
    mode: *const u16,
) -> i32 {
    if pfile.is_null() {
        return 22; // EINVAL
    }
    let stream = unsafe { _wfopen(pathname, mode) };
    if stream.is_null() {
        // ENOENT is the common case; the Win32 error is in LastError.
        return 2;
    }
    // SAFETY: a writable out pointer, checked above.
    unsafe { *pfile = stream };
    0
}

pub unsafe extern "win64" fn _wfsopen(
    pathname: *const u16,
    mode: *const u16,
    shflag: i32,
) -> *mut c_void {
    let _ = shflag;
    unsafe { _wfopen(pathname, mode) }
}

pub unsafe extern "win64" fn fopen(pathname: *const u8, mode: *const u8) -> *mut c_void {
    let (Some(path), Some(mode)) = (unsafe { p::narrow_string(pathname) }, unsafe {
        p::narrow_string(mode)
    }) else {
        return core::ptr::null_mut();
    };
    let Ok(path) = p::to_unix(&path) else {
        return core::ptr::null_mut();
    };
    open_stream(&path, &mode)
}

pub unsafe extern "win64" fn fopen_s(
    pfile: *mut *mut c_void,
    pathname: *const u8,
    mode: *const u8,
) -> i32 {
    if pfile.is_null() {
        return 22; // EINVAL
    }
    let stream = unsafe { fopen(pathname, mode) };
    if stream.is_null() {
        return 2;
    }
    // SAFETY: a writable out pointer, checked above.
    unsafe { *pfile = stream };
    0
}

pub unsafe extern "win64" fn fread(
    buffer: *mut u8,
    elementsize: usize,
    elementcount: usize,
    stream: *mut c_void,
) -> usize {
    let Some(total) = elementsize.checked_mul(elementcount) else {
        return 0;
    };
    if stream.is_null() || buffer.is_null() || total == 0 || elementsize == 0 {
        return 0;
    }
    // SAFETY: the caller got the stream from an open function and owns it.
    let stream = unsafe { &mut *(stream as *mut CrtStream) };
    // SAFETY: the caller's buffer holds `size * count` bytes.
    let buffer = unsafe { core::slice::from_raw_parts_mut(buffer, total) };
    let mut done = 0;
    while done < total {
        match stream.file.read(&mut buffer[done..]) {
            Ok(0) => break,
            Ok(read) => done += read,
            Err(_) => break,
        }
    }
    done / elementsize
}

pub unsafe extern "win64" fn fclose(stream: *mut c_void) -> i32 {
    if stream.is_null() {
        return -1;
    }
    // SAFETY: the caller got the stream from an open function and closes it once.
    drop(unsafe { Box::from_raw(stream as *mut CrtStream) });
    0
}

/// `_open` flag bits (MSVC's `fcntl.h`).
const O_RDONLY: i32 = 0;
const O_WRONLY: i32 = 1;
const O_RDWR: i32 = 2;
const O_APPEND: i32 = 0x8;
const O_CREAT: i32 = 0x100;
const O_TRUNC: i32 = 0x200;
const O_EXCL: i32 = 0x400;

fn open_fd(path: &Path, oflag: i32, mode: i32) -> i32 {
    let mut options = OpenOptions::new();
    match oflag & 3 {
        O_WRONLY => {
            options.write(true);
        }
        O_RDWR => {
            options.read(true).write(true);
        }
        _ => {
            options.read(true);
        }
    }
    if oflag & O_CREAT != 0 {
        options.create(true);
    }
    if oflag & O_TRUNC != 0 {
        options.truncate(true);
    }
    if oflag & O_EXCL != 0 {
        options.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(mode as u32 & 0o777);
    }
    let target = p::existing(path)
        .or_else(|| p::resolve_parent(path))
        .unwrap_or_else(|| path.to_path_buf());
    match options.open(&target) {
        Ok(file) => {
            static NEXT: AtomicI32 = AtomicI32::new(3);
            let descriptor = NEXT.fetch_add(1, Ordering::Relaxed);
            crt_fds_locked().insert(
                descriptor,
                CrtFd {
                    file,
                    append: oflag & O_APPEND != 0,
                },
            );
            descriptor
        }
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _open(pathname: *const u8, oflag: i32, mode: i32) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(pathname) }) else {
        return -1;
    };
    let Ok(path) = p::to_unix(&text) else {
        return -1;
    };
    open_fd(&path, oflag, mode)
}

pub unsafe extern "win64" fn _wopen(pathname: *const u16, oflag: i32, mode: i32) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    let Ok(path) = p::to_unix(&text) else {
        return -1;
    };
    open_fd(&path, oflag, mode)
}

pub unsafe extern "win64" fn _read(descriptor: i32, buffer: *mut u8, count: u32) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    let mut table = crt_fds_locked();
    let Some(fd) = table.get_mut(&descriptor) else {
        return -1;
    };
    // SAFETY: the caller's buffer holds `count` bytes.
    let buffer = unsafe { core::slice::from_raw_parts_mut(buffer, count as usize) };
    match fd.file.read(buffer) {
        Ok(read) => read as i32,
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _write(descriptor: i32, buffer: *const u8, count: u32) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    let mut table = crt_fds_locked();
    let Some(fd) = table.get_mut(&descriptor) else {
        return -1;
    };
    if fd.append {
        let _ = fd.file.seek(SeekFrom::End(0));
    }
    // SAFETY: the caller's buffer holds `count` bytes.
    let buffer = unsafe { core::slice::from_raw_parts(buffer, count as usize) };
    match fd.file.write(buffer) {
        Ok(written) => written as i32,
        Err(_) => -1,
    }
}

fn seek_origin(origin: i32) -> Option<SeekFrom> {
    match origin {
        0 => Some(SeekFrom::Start(0)),
        1 => Some(SeekFrom::Current(0)),
        2 => Some(SeekFrom::End(0)),
        _ => None,
    }
}

pub unsafe extern "win64" fn _lseek(descriptor: i32, offset: i32, origin: i32) -> i32 {
    match seek_origin(origin) {
        Some(SeekFrom::Start(_)) => {
            if let Some(fd) = crt_fds_locked().get_mut(&descriptor)
                && let Ok(position) = fd.file.seek(SeekFrom::Start(offset.max(0) as u64))
            {
                return position as i32;
            }
            -1
        }
        Some(SeekFrom::Current(_)) => {
            if let Some(fd) = crt_fds_locked().get_mut(&descriptor)
                && let Ok(position) = fd.file.seek(SeekFrom::Current(i64::from(offset)))
            {
                return position as i32;
            }
            -1
        }
        Some(SeekFrom::End(_)) => {
            if let Some(fd) = crt_fds_locked().get_mut(&descriptor)
                && let Ok(position) = fd.file.seek(SeekFrom::End(i64::from(offset)))
            {
                return position as i32;
            }
            -1
        }
        None => -1,
    }
}

pub unsafe extern "win64" fn _lseeki64(descriptor: i32, offset: i64, origin: i32) -> i64 {
    let seek = match origin {
        0 => SeekFrom::Start(offset.max(0) as u64),
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => return -1,
    };
    if let Some(fd) = crt_fds_locked().get_mut(&descriptor)
        && let Ok(position) = fd.file.seek(seek)
    {
        return position as i64;
    }
    -1
}

pub unsafe extern "win64" fn _telli(descriptor: i32) -> i32 {
    unsafe { _lseeki64(descriptor, 0, 1) as i32 }
}

pub unsafe extern "win64" fn _telli64(descriptor: i32) -> i64 {
    unsafe { _lseeki64(descriptor, 0, 1) }
}

pub unsafe extern "win64" fn _eof(descriptor: i32) -> i32 {
    let mut table = crt_fds_locked();
    let Some(fd) = table.get_mut(&descriptor) else {
        return -1;
    };
    let position = fd.file.stream_position().unwrap_or(0);
    let length = fd
        .file
        .metadata()
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    i32::from(position >= length)
}

pub unsafe extern "win64" fn _close(descriptor: i32) -> i32 {
    if crt_fds_locked().remove(&descriptor).is_some() {
        0
    } else {
        -1
    }
}

/// `struct _stat64`: the fields the title reads, in MSVC's x64 layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stat64 {
    st_dev: u32,
    st_ino: u16,
    st_mode: u16,
    st_nlink: i16,
    st_uid: i16,
    st_gid: i16,
    st_rdev: u32,
    st_size: i64,
    st_atime: i64,
    st_mtime: i64,
    st_ctime: i64,
}

/// `struct _stat64i32`: `_stat64` with a 32-bit size.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stat64i32 {
    st_dev: u32,
    st_ino: u16,
    st_mode: u16,
    st_nlink: i16,
    st_uid: i16,
    st_gid: i16,
    st_rdev: u32,
    st_size: i32,
    st_atime: i64,
    st_mtime: i64,
    st_ctime: i64,
}

/// The MSVC `st_mode` bits the layer reads.
const S_IFDIR: u16 = 0x4000;
const S_IFREG: u16 = 0x8000;
const S_IREAD: u16 = 0x100;
const S_IWRITE: u16 = 0x80;
const S_IEXEC: u16 = 0x40;

fn stat_mode(metadata: &std::fs::Metadata) -> u16 {
    let mut mode = if metadata.is_dir() { S_IFDIR } else { S_IFREG };
    mode |= S_IREAD;
    if !metadata.permissions().readonly() {
        mode |= S_IWRITE;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 != 0 {
            mode |= S_IEXEC;
        }
    }
    mode
}

fn stat_times(metadata: &std::fs::Metadata) -> (i64, i64, i64) {
    let modified = p::unix_seconds(p::metadata_time(metadata.modified()));
    let accessed = p::unix_seconds(p::metadata_time(metadata.accessed()));
    let created = p::unix_seconds(p::metadata_time(metadata.created()));
    // Linux filesystems often have no birth time: fall back to the change time
    // we can get (mtime), never to 0.
    (
        accessed,
        modified,
        if created != 0 { created } else { modified },
    )
}

fn stat64(path: &Path, buffer: *mut c_void) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    let path = p::existing(path).unwrap_or_else(|| path.to_path_buf());
    let Ok(metadata) = std::fs::metadata(&path) else {
        return -1;
    };
    let (atime, mtime, ctime) = stat_times(&metadata);
    // SAFETY: the caller passed room for the struct its CRT uses.
    let out = unsafe { &mut *(buffer as *mut Stat64) };
    *out = Stat64 {
        st_dev: 0,
        st_ino: 0,
        st_mode: stat_mode(&metadata),
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: metadata.len() as i64,
        st_atime: atime,
        st_mtime: mtime,
        st_ctime: ctime,
    };
    0
}

fn stat64i32(path: &Path, buffer: *mut c_void) -> i32 {
    if buffer.is_null() {
        return -1;
    }
    let path = p::existing(path).unwrap_or_else(|| path.to_path_buf());
    let Ok(metadata) = std::fs::metadata(&path) else {
        return -1;
    };
    let (atime, mtime, ctime) = stat_times(&metadata);
    // SAFETY: the caller passed room for the struct its CRT uses.
    let out = unsafe { &mut *(buffer as *mut Stat64i32) };
    *out = Stat64i32 {
        st_dev: 0,
        st_ino: 0,
        st_mode: stat_mode(&metadata),
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: metadata.len().min(i32::MAX as u64) as i32,
        st_atime: atime,
        st_mtime: mtime,
        st_ctime: ctime,
    };
    0
}

pub unsafe extern "win64" fn _wstat64(pathname: *const u16, buffer: *mut c_void) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    match p::to_unix(&text) {
        Ok(path) => stat64(&path, buffer),
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _wstat64i32(pathname: *const u16, buffer: *mut c_void) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    match p::to_unix(&text) {
        Ok(path) => stat64i32(&path, buffer),
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _stat64i32(pathname: *const u8, buffer: *mut c_void) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(pathname) }) else {
        return -1;
    };
    match p::to_unix(&text) {
        Ok(path) => stat64i32(&path, buffer),
        Err(_) => -1,
    }
}

fn remove_any(path: &Path) -> i32 {
    let path = p::existing(path).unwrap_or_else(|| path.to_path_buf());
    if std::fs::remove_file(&path).is_ok() {
        return 0;
    }
    if std::fs::remove_dir(&path).is_ok() {
        return 0;
    }
    -1
}

pub unsafe extern "win64" fn remove(pathname: *const u8) -> i32 {
    let Some(text) = (unsafe { p::narrow_string(pathname) }) else {
        return -1;
    };
    match p::to_unix(&text) {
        Ok(path) => remove_any(&path),
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _wremove(pathname: *const u16) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    match p::to_unix(&text) {
        Ok(path) => remove_any(&path),
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _wchmod(pathname: *const u16, mode: i32) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    let Ok(path) = p::to_unix(&text) else {
        return -1;
    };
    let path = p::existing(&path).unwrap_or(path);
    let Ok(metadata) = std::fs::metadata(&path) else {
        return -1;
    };
    let mut permissions = metadata.permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut unix = 0;
        if mode & i32::from(S_IREAD) != 0 {
            unix |= 0o444;
        }
        if mode & i32::from(S_IWRITE) != 0 {
            unix |= 0o222;
        }
        if mode & i32::from(S_IEXEC) != 0 {
            unix |= 0o111;
        }
        permissions.set_mode(unix);
    }
    #[cfg(not(unix))]
    permissions.set_readonly(mode & i32::from(S_IWRITE) == 0);
    match std::fs::set_permissions(&path, permissions) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

pub unsafe extern "win64" fn _wutime64(pathname: *const u16, times: *mut c_void) -> i32 {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return -1;
    };
    let Ok(path) = p::to_unix(&text) else {
        return -1;
    };
    let path = p::existing(&path).unwrap_or(path);
    let (accessed, modified) = if times.is_null() {
        let now = p::unix_seconds(std::time::SystemTime::now());
        (now, now)
    } else {
        // SAFETY: the caller passed `struct __utimbuf64 { __time64_t
        // actime; __time64_t modtime; }` when it is not null.
        let times = unsafe { &*(times as *const [i64; 2]) };
        (times[0], times[1])
    };
    let Ok(file) = OpenOptions::new().write(true).open(&path) else {
        return -1;
    };
    let epoch = std::time::UNIX_EPOCH;
    let times = std::fs::FileTimes::new()
        .set_accessed(epoch + std::time::Duration::from_secs(accessed.max(0) as u64))
        .set_modified(epoch + std::time::Duration::from_secs(modified.max(0) as u64));
    match file.set_times(times) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// `std::ios_base::openmode` bits as MSVC's `_Fiopen` reads them.
const IOS_APP: i32 = 0x01;
const IOS_ATE: i32 = 0x02;
const IOS_BINARY: i32 = 0x04;
const IOS_IN: i32 = 0x08;
const IOS_OUT: i32 = 0x10;
const IOS_TRUNC: i32 = 0x20;

fn fiopen(path: &Path, mode: i32, protection: i32) -> *mut c_void {
    let _ = protection;
    let mut text = String::new();
    if mode & IOS_APP != 0 {
        text.push('a');
    } else if mode & IOS_TRUNC != 0 {
        text.push('w');
    } else if mode & IOS_OUT != 0 {
        text.push('r');
        text.push('+');
    } else {
        text.push('r');
    }
    if mode & IOS_BINARY != 0 {
        text.push('b');
    }
    let stream = open_stream(path, &text);
    if !stream.is_null() && mode & IOS_ATE != 0 && mode & IOS_APP == 0 {
        // ATE: start at the end after opening.
        // SAFETY: a stream just opened above.
        let stream_ref = unsafe { &mut *(stream as *mut CrtStream) };
        let _ = stream_ref.file.seek(SeekFrom::End(0));
    }
    stream
}

pub unsafe extern "win64" fn fiopen_narrow(
    pathname: *const u8,
    mode: i32,
    protection: i32,
) -> *mut c_void {
    let Some(text) = (unsafe { p::narrow_string(pathname) }) else {
        return core::ptr::null_mut();
    };
    match p::to_unix(&text) {
        Ok(path) => fiopen(&path, mode, protection),
        Err(_) => core::ptr::null_mut(),
    }
}

pub unsafe extern "win64" fn fiopen_wide(
    pathname: *const u16,
    mode: i32,
    protection: i32,
) -> *mut c_void {
    let Some(text) = (unsafe { p::wide_string(pathname) }) else {
        return core::ptr::null_mut();
    };
    match p::to_unix(&text) {
        Ok(path) => fiopen(&path, mode, protection),
        Err(_) => core::ptr::null_mut(),
    }
}

// =====================================================================
// Vectored exception handlers: the title's first-chance callbacks, run by
// larp-win64's signal bridge.
// =====================================================================

/// `AddVectoredExceptionHandler`: registers a title handler. The title's
/// pointers are Win64 code, which is the bridge's handler type; the token
/// is the handle `RemoveVectoredExceptionHandler` takes back.
pub unsafe extern "win64" fn AddVectoredExceptionHandler(
    first: u32,
    handler: *const core::ffi::c_void,
) -> *mut core::ffi::c_void {
    if handler.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: the title passes a handler with the console's Win64 signature.
    let handler: larp_win64::seh::dispatch::VectoredHandler =
        unsafe { core::mem::transmute(handler) };
    match larp_win64::seh::dispatch::add_vectored_exception_handler(first != 0, handler) {
        Some(token) => token as *mut core::ffi::c_void,
        None => core::ptr::null_mut(),
    }
}

/// `RemoveVectoredExceptionHandler`: removes the handler its token names.
pub unsafe extern "win64" fn RemoveVectoredExceptionHandler(
    handle: *mut core::ffi::c_void,
) -> u32 {
    larp_win64::seh::dispatch::remove_vectored_exception_handler(handle as usize) as u32
}

// =====================================================================
// Export table
// =====================================================================

/// The address of `name` in the export table of the built-in DLL `dll`.
///
/// Each DLL keeps its own table: `ws2_32.dll!socket` must not answer a
/// `kernel32.dll!socket` lookup. The kernel32/kernelbase tables (and the
/// XAudio2 ordinal table) remain the fallback for names that live there.
pub fn export_for(dll: &str, name: &str) -> Option<usize> {
    let base = dll
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(dll)
        .to_ascii_lowercase();
    if base.starts_with("ws2_32") {
        return net_export(name);
    }
    if base.starts_with("winhttp") {
        return crate::sys_winhttp::export(name);
    }
    if base.starts_with("bcrypt") || base.starts_with("ncrypt") {
        return bcrypt_export(name);
    }
    if base.starts_with("mfplat") || base.starts_with("mfreadwrite") {
        return mf_export(name);
    }
    if base.starts_with("ext-ms-win-rtcore-ntuser") {
        return crate::sys_ntuser::export(name);
    }
    if base.starts_with("advapi32") {
        return crate::sys_advapi::export(name).or_else(|| export(name));
    }
    if base.starts_with("crypt32") {
        return crate::sys_crypt::export(name).or_else(|| export(name));
    }
    export(name).or_else(|| crate::sys_xaudio2::export(name))
}

/// The address of `ordinal` in the export table of the built-in DLL `dll`.
///
/// Only the DLLs with a public ordinal table have one (Winsock here; XAudio2
/// is answered directly by [`crate::sys_library`] for its ordinal 1).
pub fn export_ordinal(dll: &str, ordinal: u32) -> Option<usize> {
    let base = dll
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(dll)
        .to_ascii_lowercase();
    if base.starts_with("ws2_32") {
        return net_export_ordinal(ordinal);
    }
    None
}

#[cfg(target_os = "linux")]
fn net_export(name: &str) -> Option<usize> {
    crate::sys_net::export(name)
}

#[cfg(not(target_os = "linux"))]
fn net_export(_name: &str) -> Option<usize> {
    None
}

#[cfg(target_os = "linux")]
fn net_export_ordinal(ordinal: u32) -> Option<usize> {
    crate::sys_net::export_ordinal(ordinal)
}

#[cfg(not(target_os = "linux"))]
fn net_export_ordinal(_ordinal: u32) -> Option<usize> {
    None
}

#[cfg(target_os = "linux")]
fn bcrypt_export(name: &str) -> Option<usize> {
    crate::sys_bcrypt::export(name)
}

#[cfg(not(target_os = "linux"))]
fn bcrypt_export(_name: &str) -> Option<usize> {
    None
}

#[cfg(target_os = "linux")]
fn mf_export(name: &str) -> Option<usize> {
    crate::sys_mf::export(name)
}

#[cfg(not(target_os = "linux"))]
fn mf_export(_name: &str) -> Option<usize> {
    None
}

/// The address of the export `name` in this table, if it is one of ours.
///
/// `GetProcAddress` (in [`crate::Win32::library`]) transmutes the result to
/// the caller's signature; names are exact and case-sensitive, as Windows
/// exports are.
pub fn export(name: &str) -> Option<usize> {
    macro_rules! exports {
        ($name:expr, { $($export:literal => $function:path),* $(,)? }) => {
            match $name {
                $($export => Some($function as *const () as usize),)*
                _ => None,
            }
        };
    }
    if let Some(address) = crate::sys_msvcrt::export(name)
        .or_else(|| crate::sys_vcruntime::export(name))
        .or_else(|| crate::sys_kernel32_extra::export(name))
    {
        return Some(address);
    }
    exports!(name, {
        // kernel32 / kernelbase: files.
        "CreateFileW" => CreateFileW,
        "CreateFileA" => CreateFileA,
        "CreateFile2" => CreateFile2,
        "ReadFile" => ReadFile,
        "WriteFile" => WriteFile,
        "SetFilePointer" => SetFilePointer,
        "SetFilePointerEx" => SetFilePointerEx,
        "GetFileSize" => GetFileSize,
        "GetFileSizeEx" => GetFileSizeEx,
        "SetEndOfFile" => SetEndOfFile,
        "GetFileType" => GetFileType,
        "FlushFileBuffers" => FlushFileBuffers,
        "LockFile" => LockFile,
        "UnlockFile" => UnlockFile,
        "LockFileEx" => LockFileEx,
        "UnlockFileEx" => UnlockFileEx,
        // kernel32 / kernelbase: find.
        "FindFirstFileW" => FindFirstFileW,
        "FindFirstFileA" => FindFirstFileA,
        "FindFirstFileExW" => FindFirstFileExW,
        "FindNextFileW" => FindNextFileW,
        "FindNextFileA" => FindNextFileA,
        "FindClose" => FindClose,
        // kernel32 / kernelbase: attributes, directories, names.
        "GetFileAttributesW" => GetFileAttributesW,
        "GetFileAttributesA" => GetFileAttributesA,
        "GetFileAttributesExW" => GetFileAttributesExW,
        "SetFileAttributesW" => SetFileAttributesW,
        "SetFileAttributesA" => SetFileAttributesA,
        "CreateDirectoryW" => CreateDirectoryW,
        "CreateDirectoryA" => CreateDirectoryA,
        "RemoveDirectoryW" => RemoveDirectoryW,
        "RemoveDirectoryA" => RemoveDirectoryA,
        "DeleteFileW" => DeleteFileW,
        "DeleteFileA" => DeleteFileA,
        "MoveFileExW" => MoveFileExW,
        "MoveFileExA" => MoveFileExA,
        "CopyFileW" => CopyFileW,
        "GetDiskFreeSpaceExW" => GetDiskFreeSpaceExW,
        "GetDiskFreeSpaceW" => GetDiskFreeSpaceW,
        "GetFullPathNameW" => GetFullPathNameW,
        "GetFullPathNameA" => GetFullPathNameA,
        "GetCurrentDirectoryW" => GetCurrentDirectoryW,
        "GetCurrentDirectoryA" => GetCurrentDirectoryA,
        "SetCurrentDirectoryW" => SetCurrentDirectoryW,
        "SetCurrentDirectoryA" => SetCurrentDirectoryA,
        "CloseHandle" => CloseHandle,
        // kernel32 / kernelbase: first-chance exception handlers.
        "AddVectoredExceptionHandler" => AddVectoredExceptionHandler,
        "RemoveVectoredExceptionHandler" => RemoveVectoredExceptionHandler,
        // ucrtbase: streams.
        "_wfopen" => _wfopen,
        "_wfopen_s" => _wfopen_s,
        "_wfsopen" => _wfsopen,
        "fopen" => fopen,
        "fopen_s" => fopen_s,
        "fread" => fread,
        "fclose" => fclose,
        // ucrtbase: descriptors.
        "_open" => _open,
        "_wopen" => _wopen,
        "_read" => _read,
        "_write" => _write,
        "_lseek" => _lseek,
        "_lseeki64" => _lseeki64,
        "_telli" => _telli,
        "_telli64" => _telli64,
        "_eof" => _eof,
        "_close" => _close,
        // ucrtbase: stat, remove, chmod, utime.
        "_wstat64" => _wstat64,
        "_wstat64i32" => _wstat64i32,
        "_stat64i32" => _stat64i32,
        "remove" => remove,
        "_wremove" => _wremove,
        "_wchmod" => _wchmod,
        "_wutime64" => _wutime64,
        // msvcp140: the C++ filebuf opener (narrow and wide).
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => fiopen_narrow,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z" => fiopen_wide,
    })
    .or_else(|| thread_export(name))
}

/// `kernel32` threads, from [`crate::threading::sys_kernel32_thread`]: the
/// runtime larp-hle's title `CreateThread` lands on.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn thread_export(name: &str) -> Option<usize> {
    use crate::threading::sys_kernel32_thread as thread;
    match name {
        "CreateThread" => Some(thread::CreateThread as *const () as usize),
        "ResumeThread" => Some(thread::ResumeThread as *const () as usize),
        "SuspendThread" => Some(thread::SuspendThread as *const () as usize),
        "ExitThread" => Some(thread::ExitThread as *const () as usize),
        "GetExitCodeThread" => Some(thread::GetExitCodeThread as *const () as usize),
        "GetCurrentProcess" => Some(thread::GetCurrentProcess as *const () as usize),
        "GetCurrentProcessId" => Some(thread::GetCurrentProcessId as *const () as usize),
        "GetProcessAffinityMask" => Some(thread::GetProcessAffinityMask as *const () as usize),
        "GetThreadGroupAffinity" => Some(thread::GetThreadGroupAffinity as *const () as usize),
        "GetLogicalProcessorInformationEx" => {
            Some(thread::GetLogicalProcessorInformationEx as *const () as usize)
        }
        "GetCurrentThread" => Some(thread::GetCurrentThread as *const () as usize),
        "GetCurrentThreadId" => Some(thread::GetCurrentThreadId as *const () as usize),
        "GetProcessIdOfThread" => Some(thread::GetProcessIdOfThread as *const () as usize),
        "SetThreadAffinityMask" => Some(thread::SetThreadAffinityMask as *const () as usize),
        "SetThreadGroupAffinity" => Some(thread::SetThreadGroupAffinity as *const () as usize),
        "SetThreadIdealProcessorEx" => {
            Some(thread::SetThreadIdealProcessorEx as *const () as usize)
        }
        "GetThreadPriority" => Some(thread::GetThreadPriority as *const () as usize),
        "SetThreadPriority" => Some(thread::SetThreadPriority as *const () as usize),
        "SetThreadDescription" => Some(thread::SetThreadDescription as *const () as usize),
        "GetThreadDescription" => Some(thread::GetThreadDescription as *const () as usize),
        "Sleep" => Some(thread::Sleep as *const () as usize),
        "SwitchToThread" => Some(thread::SwitchToThread as *const () as usize),
        _ => None,
    }
}

/// No thread runtime outside Linux x86-64.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn thread_export(_name: &str) -> Option<usize> {
    None
}
