//! The C runtime's stdio: `FILE *` streams and the UCRT's formatted I/O
//! entry points.
//!
//! A `FILE *` here is a boxed [`CrtFile`] over a host [`File`] (or a duplicate
//! of fd 0/1/2 for the three standard streams): reads are buffered in 4 KiB
//! chunks with `ungetc` pushback, writes go straight to the file. The three
//! standard streams are stable pointers from `__acrt_iob_func`.
//!
//! The formatted functions are the `__stdio_common_*` entry points MSVC's
//! headers compile `printf`/`sprintf`/`sscanf` into, so a variadic shim is
//! not needed: the title builds the `va_list` and calls these. On Win64 a
//! `va_list` is a pointer to a contiguous array of 8-byte argument slots
//! (floating-point varargs are duplicated into the integer slot), which is
//! what [`Args`] walks.
//!
//! Format support (`printf` side): `%d %i %u %o %x %X %c %C %s %S %p %n
//! %f %F %e %E %g %G %a %A %%`, all flags (`-+ #0`), `*` width/precision,
//! the `hh h l ll z j t L I64 I32 I w` length modifiers. Not supported:
//! positional (`%1$d`) arguments, `%m`, and locale-specific grouping or
//! currency digits (the C locale's `.` and no grouping).
//!
//! Format support (`scanf` side): `%d %i %u %o %x %X %c %s %p %n %f %e %g
//! %a` and bracketed scansets (`%[a-z]`, `%[^,]`), with `*` suppression,
//! widths and the length modifiers that change the destination type.
//! `%s`/`%c` without `l` write bytes, with `l` UTF-16 units.

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};
use core::sync::atomic::{AtomicI32, Ordering};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::io::FromRawFd;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::sys_kernel32_path as path;

unsafe extern "C" {
    /// `dup(2)`: the standard streams are shared with the host process.
    fn dup(fd: c_int) -> c_int;
}

const EOF: c_int = -1;
const EINVAL: c_int = 22;
const SEEK_SET: c_int = 0;
const SEEK_CUR: c_int = 1;
const SEEK_END: c_int = 2;

/// `_TRUNCATE`: `(size_t)-1` for the `_s` formatting functions.
const TRUNCATE: usize = usize::MAX;

// =====================================================================
// Streams
// =====================================================================

/// The read/write state behind one `FILE *`.
struct Inner {
    file: File,
    read_buffer: Vec<u8>,
    read_pos: usize,
    read_len: usize,
    eof: bool,
    error: bool,
    pushback: Option<u8>,
}

impl Inner {
    fn new(file: File) -> Self {
        Inner {
            file,
            read_buffer: vec![0u8; 4096],
            read_pos: 0,
            read_len: 0,
            eof: false,
            error: false,
            pushback: None,
        }
    }

    /// Clears buffered read-ahead and pushback; returns the logical offset
    /// back to the file by seeking (the caller may have read ahead).
    fn rewind_buffers(&mut self) {
        self.pushback = None;
        self.read_pos = 0;
        self.read_len = 0;
    }

    fn fill(&mut self) -> bool {
        if self.read_pos < self.read_len {
            return true;
        }
        self.read_pos = 0;
        self.read_len = 0;
        match self.file.read(&mut self.read_buffer) {
            Ok(0) => {
                self.eof = true;
                false
            }
            Ok(read) => {
                self.read_len = read;
                true
            }
            Err(_) => {
                self.error = true;
                false
            }
        }
    }

    fn get_byte(&mut self) -> c_int {
        if let Some(byte) = self.pushback.take() {
            return c_int::from(byte);
        }
        if !self.fill() {
            return EOF;
        }
        let byte = self.read_buffer[self.read_pos];
        self.read_pos += 1;
        c_int::from(byte)
    }

    fn unget_byte(&mut self, byte: u8) {
        self.pushback = Some(byte);
        self.eof = false;
    }

    /// Where the next read would come from, accounting for buffered bytes.
    fn logical_position(&mut self) -> i64 {
        let physical = self.file.stream_position().map(|p| p as i64).unwrap_or(-1);
        if physical < 0 {
            return -1;
        }
        let unread = (self.read_len - self.read_pos) as i64;
        let pushback = i64::from(self.pushback.is_some());
        physical - unread - pushback
    }

    fn write_all(&mut self, bytes: &[u8]) -> Option<usize> {
        match self.file.write_all(bytes) {
            Ok(()) => Some(bytes.len()),
            Err(_) => {
                self.error = true;
                None
            }
        }
    }
}

/// One open stream. The mutex is what makes a `FILE *` safe to share, as
/// the C library's own internal lock does.
pub(crate) struct CrtFile {
    inner: Mutex<Inner>,
}

impl CrtFile {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|error| error.into_inner())
    }
}

/// The stream a `FILE *` names, or null for a null pointer.
unsafe fn stream_ref<'a>(pointer: *mut c_void) -> Option<&'a CrtFile> {
    if pointer.is_null() {
        None
    } else {
        Some(unsafe { &*(pointer as *const CrtFile) })
    }
}

fn new_stream(file: File) -> *mut c_void {
    Box::into_raw(Box::new(CrtFile {
        inner: Mutex::new(Inner::new(file)),
    })) as *mut c_void
}

/// A stream over a duplicate of the process's standard descriptor.
fn standard_stream(fd: c_int) -> *mut c_void {
    let duplicate = unsafe { dup(fd) };
    if duplicate < 0 {
        return core::ptr::null_mut();
    }
    let file = unsafe { File::from_raw_fd(duplicate) };
    new_stream(file)
}

/// `FILE *` values for `__acrt_iob_func`.
fn standard_streams() -> &'static [usize; 3] {
    static STREAMS: OnceLock<[usize; 3]> = OnceLock::new();
    STREAMS.get_or_init(|| {
        [
            standard_stream(0) as usize,
            standard_stream(1) as usize,
            standard_stream(2) as usize,
        ]
    })
}

fn is_standard(pointer: *mut c_void) -> bool {
    standard_streams()
        .iter()
        .any(|&s| s as *mut c_void == pointer)
}

/// Opens a stream for `path` in C `mode` (`"rb"`, `"w+"`, `"ab"`, `"wx"`).
fn open_stream(path: &Path, mode: &str) -> *mut c_void {
    let mut characters = mode.chars().filter(|c| !matches!(c, 'b' | 't' | 'c' | 'n'));
    let first = characters.next().unwrap_or('r');
    let rest: String = characters.collect();
    let plus = rest.contains('+');
    let exclusive = rest.contains('x');
    let read = first == 'r' || plus;
    let write = first == 'w' || first == 'a' || plus;
    if !read && !write {
        return core::ptr::null_mut();
    }
    let mut options = OpenOptions::new();
    options.read(read).write(write);
    if first == 'w' {
        options.create(true).truncate(true);
        if exclusive {
            options.create_new(true);
        }
    } else if first == 'a' {
        options.create(true).append(true);
    }
    let target = path::existing(path)
        .or_else(|| path::resolve_parent(path))
        .unwrap_or_else(|| path.to_path_buf());
    match options.open(&target) {
        Ok(file) => new_stream(file),
        Err(_) => core::ptr::null_mut(),
    }
}

fn open_narrow(pathname: *const c_char, mode: *const c_char) -> *mut c_void {
    let Some(text) = (unsafe { path::narrow_string(pathname.cast()) }) else {
        return core::ptr::null_mut();
    };
    let Some(mode) = (unsafe { path::narrow_string(mode.cast()) }) else {
        return core::ptr::null_mut();
    };
    match path::to_unix(&text) {
        Ok(path) => open_stream(&path, &mode),
        Err(_) => core::ptr::null_mut(),
    }
}

/// `FILE *fopen(const char *path, const char *mode)`.
///
/// # Safety
/// Both arguments must be NUL-terminated strings.
pub unsafe extern "win64" fn fopen(pathname: *const c_char, mode: *const c_char) -> *mut c_void {
    open_narrow(pathname, mode)
}

/// `int ferror(FILE *stream)`: non-zero when the stream's error flag is
/// set (a failed read/write/seek since the last `clearerr`).
///
/// # Safety
/// `stream` must be a `FILE *` from this module (or null).
pub unsafe extern "win64" fn ferror(stream: *mut c_void) -> c_int {
    match unsafe { stream_ref(stream) } {
        // SAFETY: a live stream.
        Some(file) => c_int::from(file.lock().error),
        None => 0,
    }
}

/// `errno_t fopen_s(FILE **stream, const char *path, const char *mode)`.
///
/// # Safety
/// `stream` must be writable; the strings must be NUL-terminated.
pub unsafe extern "win64" fn fopen_s(
    stream: *mut *mut c_void,
    pathname: *const c_char,
    mode: *const c_char,
) -> c_int {
    if stream.is_null() || pathname.is_null() || mode.is_null() {
        return EINVAL;
    }
    let opened = unsafe { fopen(pathname, mode) };
    if opened.is_null() {
        return 2; // ENOENT is the common failure
    }
    unsafe { *stream = opened };
    0
}

/// `FILE *_wfopen(const wchar_t *path, const wchar_t *mode)`.
///
/// # Safety
/// Both arguments must be NUL-terminated wide strings.
pub unsafe extern "win64" fn _wfopen(pathname: *const u16, mode: *const u16) -> *mut c_void {
    let Some(text) = (unsafe { path::wide_string(pathname) }) else {
        return core::ptr::null_mut();
    };
    let Some(mode) = (unsafe { path::wide_string(mode) }) else {
        return core::ptr::null_mut();
    };
    match path::to_unix(&text) {
        Ok(path) => open_stream(&path, &mode),
        Err(_) => core::ptr::null_mut(),
    }
}

/// `errno_t _wfopen_s(FILE **stream, const wchar_t *path, const wchar_t *mode)`.
///
/// # Safety
/// `stream` must be writable; the strings must be NUL-terminated wide strings.
pub unsafe extern "win64" fn _wfopen_s(
    stream: *mut *mut c_void,
    pathname: *const u16,
    mode: *const u16,
) -> c_int {
    if stream.is_null() || pathname.is_null() || mode.is_null() {
        return EINVAL;
    }
    let opened = unsafe { _wfopen(pathname, mode) };
    if opened.is_null() {
        return 2;
    }
    unsafe { *stream = opened };
    0
}

/// `FILE *_wfsopen(const wchar_t *path, const wchar_t *mode, int share)`.
///
/// # Safety
/// Both strings must be NUL-terminated wide strings.
pub unsafe extern "win64" fn _wfsopen(
    pathname: *const u16,
    mode: *const u16,
    _sharing: c_int,
) -> *mut c_void {
    unsafe { _wfopen(pathname, mode) }
}

/// `std::ios_base::openmode` bits as MSVC's `_Fiopen` reads them.
const IOS_APP: c_int = 0x01;
const IOS_ATE: c_int = 0x02;
const IOS_BINARY: c_int = 0x04;
const IOS_OUT: c_int = 0x10;
const IOS_TRUNC: c_int = 0x20;

/// The mode string `_Fiopen`'s bits spell.
fn fiopen_mode(mode: c_int) -> String {
    let mut text = String::new();
    if mode & IOS_APP != 0 {
        text.push('a');
    } else if mode & IOS_TRUNC != 0 {
        text.push('w');
    } else if mode & IOS_OUT != 0 {
        text.push_str("r+");
    } else {
        text.push('r');
    }
    if mode & IOS_BINARY != 0 {
        text.push('b');
    }
    text
}

fn fiopen(path: &Path, mode: c_int) -> *mut c_void {
    let stream = open_stream(path, &fiopen_mode(mode));
    if !stream.is_null()
        && mode & IOS_ATE != 0
        && mode & IOS_APP == 0
        && let Some(file) = unsafe { stream_ref(stream) }
    {
        let _ = file.lock().file.seek(SeekFrom::End(0));
    }
    stream
}

/// `FILE *_Fiopen(const char *path, ios_base::openmode mode, int protection)`:
/// the C++ filebuf opener, so C++ streams share this stream representation.
///
/// # Safety
/// `pathname` must be NUL-terminated.
pub unsafe extern "win64" fn fiopen_narrow(
    pathname: *const c_char,
    mode: c_int,
    _protection: c_int,
) -> *mut c_void {
    let Some(text) = (unsafe { path::narrow_string(pathname.cast()) }) else {
        return core::ptr::null_mut();
    };
    match path::to_unix(&text) {
        Ok(path) => fiopen(&path, mode),
        Err(_) => core::ptr::null_mut(),
    }
}

/// `FILE *_Fiopen(const wchar_t *path, ios_base::openmode mode, int protection)`.
///
/// # Safety
/// `pathname` must be NUL-terminated.
pub unsafe extern "win64" fn fiopen_wide(
    pathname: *const u16,
    mode: c_int,
    _protection: c_int,
) -> *mut c_void {
    let Some(text) = (unsafe { path::wide_string(pathname) }) else {
        return core::ptr::null_mut();
    };
    match path::to_unix(&text) {
        Ok(path) => fiopen(&path, mode),
        Err(_) => core::ptr::null_mut(),
    }
}

/// `int fclose(FILE *stream)`.
///
/// # Safety
/// `stream` must come from one of the open functions and is closed once.
pub unsafe extern "win64" fn fclose(stream: *mut c_void) -> c_int {
    if stream.is_null() {
        return EOF;
    }
    if is_standard(stream) {
        // Closing a standard stream closes the duplicate, not the process's.
        if let Some(file) = unsafe { stream_ref(stream) } {
            let mut inner = file.lock();
            let _ = inner.file.flush();
        }
        return 0;
    }
    // SAFETY: a stream from `new_stream`, freed here exactly once.
    drop(unsafe { Box::from_raw(stream as *mut CrtFile) });
    0
}

/// `size_t fread(void *buffer, size_t size, size_t count, FILE *stream)`.
///
/// # Safety
/// `buffer` must hold `size * count` bytes; `stream` must be open.
pub unsafe extern "win64" fn fread(
    buffer: *mut u8,
    size: usize,
    count: usize,
    stream_pointer: *mut c_void,
) -> usize {
    let Some(total) = size.checked_mul(count) else {
        return 0;
    };
    if buffer.is_null() || size == 0 || count == 0 {
        return 0;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return 0;
    };
    let mut inner = file.lock();
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, total) };
    let mut done = 0usize;
    // Pushback precedes the buffer.
    if let Some(byte) = inner.pushback.take() {
        bytes[0] = byte;
        done = 1;
    }
    while done < total {
        if inner.read_pos < inner.read_len {
            let available = inner.read_len - inner.read_pos;
            let take = available.min(total - done);
            bytes[done..done + take]
                .copy_from_slice(&inner.read_buffer[inner.read_pos..inner.read_pos + take]);
            inner.read_pos += take;
            done += take;
            continue;
        }
        match inner.file.read(&mut bytes[done..]) {
            Ok(0) => {
                inner.eof = true;
                break;
            }
            Ok(read) => done += read,
            Err(_) => {
                inner.error = true;
                break;
            }
        }
    }
    done / size
}

/// `size_t fwrite(const void *buffer, size_t size, size_t count, FILE *stream)`.
///
/// # Safety
/// `buffer` must hold `size * count` readable bytes; `stream` must be open.
pub unsafe extern "win64" fn fwrite(
    buffer: *const u8,
    size: usize,
    count: usize,
    stream_pointer: *mut c_void,
) -> usize {
    let Some(total) = size.checked_mul(count) else {
        return 0;
    };
    if buffer.is_null() || size == 0 || count == 0 {
        return 0;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return 0;
    };
    let mut inner = file.lock();
    let bytes = unsafe { core::slice::from_raw_parts(buffer, total) };
    match inner.write_all(bytes) {
        Some(_) => count,
        None => 0,
    }
}

/// `int fflush(FILE *stream)` (null flushes every stream; writes are
/// unbuffered here, so it only reports the last write error).
///
/// # Safety
/// `stream` must be null or open.
pub unsafe extern "win64" fn fflush(stream_pointer: *mut c_void) -> c_int {
    if stream_pointer.is_null() {
        return 0;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return EOF;
    };
    let mut inner = file.lock();
    match inner.file.flush() {
        Ok(()) => 0,
        Err(_) => {
            inner.error = true;
            EOF
        }
    }
}

/// `int fgetc(FILE *stream)`.
///
/// # Safety
/// `stream` must be open for reading.
pub unsafe extern "win64" fn fgetc(stream_pointer: *mut c_void) -> c_int {
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return EOF;
    };
    file.lock().get_byte()
}

/// `int fputc(int character, FILE *stream)`.
///
/// # Safety
/// `stream` must be open for writing.
pub unsafe extern "win64" fn fputc(character: c_int, stream_pointer: *mut c_void) -> c_int {
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return EOF;
    };
    let byte = (character as u32 & 0xff) as u8;
    let mut inner = file.lock();
    match inner.write_all(&[byte]) {
        Some(_) => c_int::from(byte),
        None => EOF,
    }
}

/// `char *fgets(char *buffer, int size, FILE *stream)`.
///
/// # Safety
/// `buffer` must be writable for `size` bytes; `stream` must be open.
pub unsafe extern "win64" fn fgets(
    buffer: *mut c_char,
    size: c_int,
    stream_pointer: *mut c_void,
) -> *mut c_char {
    if buffer.is_null() || size <= 1 {
        return core::ptr::null_mut();
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return core::ptr::null_mut();
    };
    let limit = (size - 1) as usize;
    let mut inner = file.lock();
    let mut written = 0usize;
    while written < limit {
        let byte = inner.get_byte();
        if byte == EOF {
            break;
        }
        unsafe { *buffer.add(written) = byte as u8 as c_char };
        written += 1;
        if byte == b'\n' as c_int {
            break;
        }
    }
    if written == 0 {
        return core::ptr::null_mut();
    }
    unsafe { *buffer.add(written) = 0 };
    buffer
}

/// `int fputs(const char *text, FILE *stream)`.
///
/// # Safety
/// `text` must be NUL-terminated; `stream` must be open.
pub unsafe extern "win64" fn fputs(text: *const c_char, stream_pointer: *mut c_void) -> c_int {
    if text.is_null() {
        return EOF;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return EOF;
    };
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(text) };
    let bytes = unsafe { core::slice::from_raw_parts(text as *const u8, len) };
    let mut inner = file.lock();
    match inner.write_all(bytes) {
        Some(_) => 0,
        None => EOF,
    }
}

/// `int puts(const char *text)`.
///
/// # Safety
/// `text` must be NUL-terminated.
pub unsafe extern "win64" fn puts(text: *const c_char) -> c_int {
    let stdout = unsafe { __acrt_iob_func(1) };
    if unsafe { fputs(text, stdout) } == EOF {
        return EOF;
    }
    if unsafe { fputc(c_int::from(b'\n'), stdout) } == EOF {
        return EOF;
    }
    0
}

/// `int ungetc(int character, FILE *stream)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn ungetc(character: c_int, stream_pointer: *mut c_void) -> c_int {
    if character == EOF {
        return EOF;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return EOF;
    };
    let byte = (character as u32 & 0xff) as u8;
    file.lock().unget_byte(byte);
    c_int::from(byte)
}

/// `int fseek(FILE *stream, long offset, int origin)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn fseek(
    stream_pointer: *mut c_void,
    offset: i32,
    origin: c_int,
) -> c_int {
    unsafe { _fseeki64(stream_pointer, i64::from(offset), origin) as c_int }
}

fn seek_target(origin: c_int, offset: i64) -> Option<SeekFrom> {
    match origin {
        SEEK_SET => Some(SeekFrom::Start(offset.max(0) as u64)),
        SEEK_CUR => Some(SeekFrom::Current(offset)),
        SEEK_END => Some(SeekFrom::End(offset)),
        _ => None,
    }
}

/// `int _fseeki64(FILE *stream, __int64 offset, int origin)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn _fseeki64(
    stream_pointer: *mut c_void,
    offset: i64,
    origin: c_int,
) -> c_int {
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return -1;
    };
    let Some(target) = seek_target(origin, offset) else {
        return -1;
    };
    let mut inner = file.lock();
    inner.rewind_buffers();
    match inner.file.seek(target) {
        Ok(_) => {
            inner.eof = false;
            inner.error = false;
            0
        }
        Err(_) => {
            inner.error = true;
            -1
        }
    }
}

/// `long ftell(FILE *stream)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn ftell(stream_pointer: *mut c_void) -> i32 {
    unsafe { _ftelli64(stream_pointer) as i32 }
}

/// `__int64 _ftelli64(FILE *stream)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn _ftelli64(stream_pointer: *mut c_void) -> i64 {
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return -1;
    };
    file.lock().logical_position()
}

/// `int fgetpos(FILE *stream, fpos_t *position)` (`fpos_t` is `__int64`).
///
/// # Safety
/// `position` must be writable; `stream` must be open.
pub unsafe extern "win64" fn fgetpos(stream_pointer: *mut c_void, position: *mut i64) -> c_int {
    if position.is_null() {
        return -1;
    }
    let where_ = unsafe { _ftelli64(stream_pointer) };
    if where_ < 0 {
        return -1;
    }
    unsafe { *position = where_ };
    0
}

/// `int fsetpos(FILE *stream, const fpos_t *position)`.
///
/// # Safety
/// `position` must be readable; `stream` must be open.
pub unsafe extern "win64" fn fsetpos(stream_pointer: *mut c_void, position: *const i64) -> c_int {
    if position.is_null() {
        return -1;
    }
    let where_ = unsafe { *position };
    unsafe { _fseeki64(stream_pointer, where_, SEEK_SET) }
}

/// `void rewind(FILE *stream)`.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn rewind(stream_pointer: *mut c_void) {
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return;
    };
    let mut inner = file.lock();
    inner.rewind_buffers();
    if inner.file.seek(SeekFrom::Start(0)).is_ok() {
        inner.eof = false;
    }
    inner.error = false;
}

/// `int setvbuf(FILE *stream, char *buffer, int mode, size_t size)`.
///
/// Buffering policy is fixed here (the read buffer is 4 KiB, writes are
/// unbuffered), so the request is accepted and the stream unchanged.
///
/// # Safety
/// `stream` must be open.
pub unsafe extern "win64" fn setvbuf(
    _stream: *mut c_void,
    _buffer: *mut c_char,
    _mode: c_int,
    _size: usize,
) -> c_int {
    0
}

/// `int _get_stream_buffer_pointers(FILE *, char ***base, char ***ptr, int **count)`.
///
/// # Safety
/// The out pointers must be null or writable.
pub unsafe extern "win64" fn _get_stream_buffer_pointers(
    _stream: *mut c_void,
    base: *mut *mut c_char,
    pointer: *mut *mut c_char,
    count: *mut c_int,
) -> c_int {
    if !base.is_null() {
        unsafe { *base = core::ptr::null_mut() };
    }
    if !pointer.is_null() {
        unsafe { *pointer = core::ptr::null_mut() };
    }
    if !count.is_null() {
        unsafe { *count = 0 };
    }
    0
}

/// `FILE *__acrt_iob_func(unsigned index)`: 0 stdin, 1 stdout, 2 stderr.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn __acrt_iob_func(index: u32) -> *mut c_void {
    match index {
        0..=2 => standard_streams()[index as usize] as *mut c_void,
        _ => core::ptr::null_mut(),
    }
}

/// The global default file mode (`_set_fmode`'s storage).
static FMODE: AtomicI32 = AtomicI32::new(0);

/// `int *__p__commode(void)`: points at the default translation mode.
///
/// # Safety
/// The returned pointer is to a process-wide `int`.
pub unsafe extern "win64" fn __p__commode() -> *mut c_int {
    FMODE.as_ptr()
}

/// `errno_t _set_fmode(int mode)`: stores the default file-translation mode.
///
/// # Safety
/// No pointers; always safe to call.
pub unsafe extern "win64" fn _set_fmode(mode: c_int) -> c_int {
    FMODE.store(mode, Ordering::SeqCst);
    0
}

// =====================================================================
// The argument cursor
// =====================================================================

/// A Win64 `va_list`: a pointer to 8-byte argument slots.
struct Args {
    pointer: *mut u8,
}

impl Args {
    unsafe fn slot(&mut self) -> u64 {
        if self.pointer.is_null() {
            return 0;
        }
        let value = unsafe { *(self.pointer as *const u64) };
        self.pointer = unsafe { self.pointer.add(8) };
        value
    }

    unsafe fn int(&mut self) -> c_int {
        unsafe { self.slot() as u32 as c_int }
    }

    unsafe fn pointer<T>(&mut self) -> *mut T {
        unsafe { self.slot() as usize as *mut T }
    }

    unsafe fn double(&mut self) -> f64 {
        f64::from_bits(unsafe { self.slot() })
    }
}

// =====================================================================
// Formatting
// =====================================================================

#[derive(Default, Clone, Copy)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alternate: bool,
    zero: bool,
    width: Option<usize>,
    precision: Option<usize>,
}

impl Spec {
    fn pad(&self, out: &mut Vec<u8>, body: Vec<u8>, prefix_len: usize, numeric: bool) {
        let width = self.width.unwrap_or(0);
        let total = body.len();
        if total >= width {
            out.extend_from_slice(&body);
            return;
        }
        let fill = width - total;
        if self.left {
            out.extend_from_slice(&body);
            out.extend(core::iter::repeat_n(b' ', fill));
        } else if numeric && self.zero && self.precision.is_none() {
            // Zeros go after the sign/prefix.
            out.extend_from_slice(&body[..prefix_len]);
            out.extend(core::iter::repeat_n(b'0', fill));
            out.extend_from_slice(&body[prefix_len..]);
        } else {
            out.extend(core::iter::repeat_n(b' ', fill));
            out.extend_from_slice(&body);
        }
    }
}

fn push_char(out: &mut Vec<u8>, character: char) {
    let mut buffer = [0u8; 4];
    out.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
}

/// Formats an unsigned magnitude in `radix` 2..=16.
fn unsigned_digits(mut value: u64, radix: u32, upper: bool) -> String {
    const LOWER: &[u8; 16] = b"0123456789abcdef";
    const UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let table = if upper { UPPER } else { LOWER };
    if value == 0 {
        return "0".to_owned();
    }
    let mut digits = Vec::with_capacity(24);
    while value != 0 {
        let digit = (value % u64::from(radix)) as usize;
        digits.push(table[digit]);
        value /= u64::from(radix);
    }
    digits.reverse();
    // SAFETY: `digits` holds ASCII.
    String::from_utf8(digits).unwrap_or_default()
}

/// Formats a double in `%f` style.
fn float_fixed(value: f64, precision: usize) -> String {
    format!("{value:.precision$}")
}

/// Formats a double in `%e` style with C's two-digit exponent.
fn float_exponential(value: f64, precision: usize, upper: bool) -> String {
    let rendered = format!("{value:.precision$e}");
    let (mantissa, exponent) = match rendered.split_once('e') {
        Some((mantissa, exponent)) => (mantissa, exponent),
        None => (rendered.as_str(), "0"),
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let marker = if upper { 'E' } else { 'e' };
    format!(
        "{mantissa}{marker}{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

/// `%g`: `%e` or `%f` depending on the exponent, trailing zeros removed
/// unless `#`.
fn float_general(value: f64, precision: usize, alternate: bool, upper: bool) -> String {
    let precision = precision.max(1);
    let exponent = if value == 0.0 {
        0
    } else {
        value.abs().log10().floor() as i32
    };
    let mut rendered = if exponent < -4 || exponent >= precision as i32 {
        let digits = precision.saturating_sub(1);
        float_exponential(value, digits, upper)
    } else {
        let digits = (precision as i32 - 1 - exponent).max(0) as usize;
        float_fixed(value, digits)
    };
    if !alternate {
        let exponent_at = rendered.find(['e', 'E']).unwrap_or(rendered.len());
        let (mantissa, exponent_part) = rendered.split_at(exponent_at);
        let mantissa = if mantissa.contains('.') {
            mantissa.trim_end_matches('0').trim_end_matches('.')
        } else {
            mantissa
        };
        rendered = format!("{mantissa}{exponent_part}");
    }
    rendered
}

/// `%a`: an exact hexadecimal significand and a decimal power of two.
fn float_hex(value: f64, precision: Option<usize>, alternate: bool, upper: bool) -> String {
    if value == 0.0 {
        let (prefix, marker) = if upper { ("0X", 'P') } else { ("0x", 'p') };
        let digits = match precision {
            Some(0) => String::new(),
            Some(p) => format!(".{}", "0".repeat(p)),
            None => String::new(),
        };
        return format!("{prefix}0{digits}{marker}+0");
    }
    let bits = value.to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    let (lead, exponent) = if exponent_bits == 0 {
        (0u8, -1022)
    } else {
        (1u8, exponent_bits - 1023)
    };
    const LOWER: &[u8; 16] = b"0123456789abcdef";
    const UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let table = if upper { UPPER } else { LOWER };
    let mut fraction: Vec<u8> = (0..13)
        .map(|index| table[((mantissa >> (48 - 4 * index)) & 0xf) as usize])
        .collect();
    if let Some(p) = precision {
        fraction.truncate(p);
    } else {
        while fraction.last() == Some(&b'0') {
            fraction.pop();
        }
    }
    let (prefix, marker) = if upper { ("0X", 'P') } else { ("0x", 'p') };
    let fraction_text = if fraction.is_empty() && !alternate {
        String::new()
    } else {
        format!(".{}", String::from_utf8_lossy(&fraction))
    };
    format!(
        "{prefix}{lead}{fraction_text}{marker}{}{}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

fn pad_numeric_text(
    out: &mut Vec<u8>,
    spec: &Spec,
    negative: bool,
    magnitude: String,
    prefix: &str,
    finite: bool,
) {
    let mut body = Vec::with_capacity(magnitude.len() + 4);
    if negative {
        body.push(b'-');
    } else if spec.plus {
        body.push(b'+');
    } else if spec.space {
        body.push(b' ');
    }
    let prefix_len = body.len() + prefix.len();
    body.extend_from_slice(prefix.as_bytes());
    body.extend_from_slice(magnitude.as_bytes());
    if !finite {
        // C pads inf/nan with spaces, never zeros.
        let width = spec.width.unwrap_or(0);
        let fill = width.saturating_sub(body.len());
        if spec.left {
            out.extend_from_slice(&body);
            out.extend(core::iter::repeat_n(b' ', fill));
        } else {
            out.extend(core::iter::repeat_n(b' ', fill));
            out.extend_from_slice(&body);
        }
        return;
    }
    spec.pad(out, body, prefix_len, true);
}

unsafe fn read_narrow_string(pointer: *const c_char) -> Vec<u8> {
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(pointer) };
    unsafe { core::slice::from_raw_parts(pointer as *const u8, len) }.to_vec()
}

unsafe fn read_wide_string(pointer: *const u16) -> Vec<u8> {
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(pointer) };
    let units = unsafe { core::slice::from_raw_parts(pointer, len) };
    String::from_utf16_lossy(units).into_bytes()
}

/// Formats `format` (already decoded to characters) with `args` into UTF-8.
unsafe fn format_into(
    format: &[char],
    wide_format: bool,
    args: &mut Args,
    out: &mut Vec<u8>,
) -> bool {
    let mut index = 0usize;
    while index < format.len() {
        let character = format[index];
        index += 1;
        if character != '%' {
            push_char(out, character);
            continue;
        }
        if index >= format.len() {
            break;
        }
        // `%%` writes one percent sign.
        if format[index] == '%' {
            out.push(b'%');
            index += 1;
            continue;
        }
        let mut spec = Spec::default();
        loop {
            if index >= format.len() {
                break;
            }
            match format[index] {
                '-' => spec.left = true,
                '+' => spec.plus = true,
                ' ' => spec.space = true,
                '#' => spec.alternate = true,
                '0' => spec.zero = true,
                _ => break,
            }
            index += 1;
        }
        if index < format.len() && format[index] == '*' {
            let width = unsafe { args.int() };
            spec.width = Some(width.unsigned_abs() as usize);
            spec.left |= width < 0;
            index += 1;
        } else {
            let mut width = 0usize;
            while index < format.len() && format[index].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add(format[index] as usize - '0' as usize);
                index += 1;
            }
            if width != 0 {
                spec.width = Some(width);
            }
        }
        if index < format.len() && format[index] == '.' {
            index += 1;
            if index < format.len() && format[index] == '*' {
                let precision = unsafe { args.int() };
                if precision >= 0 {
                    spec.precision = Some(precision as usize);
                }
                index += 1;
            } else {
                let mut precision = 0usize;
                while index < format.len() && format[index].is_ascii_digit() {
                    precision = precision
                        .saturating_mul(10)
                        .saturating_add(format[index] as usize - '0' as usize);
                    index += 1;
                }
                spec.precision = Some(precision);
            }
        }
        // Length modifiers.
        let mut length = Length::Default;
        if index < format.len() {
            match format[index] {
                'h' => {
                    index += 1;
                    if index < format.len() && format[index] == 'h' {
                        index += 1;
                        length = Length::Char;
                    } else {
                        length = Length::Short;
                    }
                }
                'l' => {
                    index += 1;
                    if index < format.len() && format[index] == 'l' {
                        index += 1;
                        length = Length::LongLong;
                    } else {
                        length = Length::Long;
                    }
                }
                'z' | 'j' | 't' => {
                    length = Length::LongLong;
                    index += 1;
                }
                'L' => {
                    length = Length::LongDouble;
                    index += 1;
                }
                'w' => {
                    length = Length::Wide;
                    index += 1;
                }
                'I' => {
                    index += 1;
                    if index + 1 < format.len() && format[index] == '6' && format[index + 1] == '4'
                    {
                        index += 2;
                        length = Length::LongLong;
                    } else if index < format.len() && format[index] == '3' {
                        index += 1;
                        if index < format.len() && format[index] == '2' {
                            index += 1;
                        }
                        length = Length::Long;
                    } else {
                        length = Length::LongLong;
                    }
                }
                _ => {}
            }
        }
        if index >= format.len() {
            break;
        }
        let conversion = format[index];
        index += 1;
        match conversion {
            'd' | 'i' => {
                let raw = unsafe { args.slot() };
                let value = match length {
                    Length::Char => i64::from(raw as i8),
                    Length::Short => i64::from(raw as i16),
                    Length::Long | Length::Wide => i64::from(raw as u32 as i32),
                    Length::LongLong | Length::LongDouble => raw as i64,
                    Length::Default => i64::from(raw as u32 as i32),
                };
                let negative = value < 0;
                let magnitude = unsigned_digits(value.unsigned_abs(), 10, false);
                pad_numeric_text(out, &spec, negative, magnitude, "", true);
            }
            'u' | 'o' | 'x' | 'X' => {
                let raw = unsafe { args.slot() };
                let value = match length {
                    Length::Char => u64::from(raw as u8),
                    Length::Short => u64::from(raw as u16),
                    Length::Long | Length::Wide => u64::from(raw as u32),
                    Length::LongLong | Length::LongDouble => raw,
                    Length::Default => u64::from(raw as u32),
                };
                let radix = match conversion {
                    'u' => 10,
                    'o' => 8,
                    _ => 16,
                };
                let mut magnitude = unsigned_digits(value, radix, conversion == 'X');
                if let Some(precision) = spec.precision
                    && magnitude.len() < precision
                {
                    magnitude = format!("{}{magnitude}", "0".repeat(precision - magnitude.len()));
                }
                let mut prefix = String::new();
                if spec.alternate {
                    match conversion {
                        'x' if value != 0 => prefix.push_str("0x"),
                        'X' if value != 0 => prefix.push_str("0X"),
                        'o' if !magnitude.starts_with('0') => prefix.push('0'),
                        _ => {}
                    }
                }
                pad_numeric_text(out, &spec, false, magnitude, &prefix, true);
            }
            'c' | 'C' => {
                let wide_char = match (conversion, length) {
                    ('C', _) => !wide_format,
                    ('c', Length::Long) | ('c', Length::Wide) => true,
                    _ => wide_format,
                };
                let raw = unsafe { args.slot() };
                let mut content = Vec::new();
                if wide_char {
                    let unit = raw as u16;
                    if let Some(character) = char::from_u32(u32::from(unit)) {
                        push_char(&mut content, character);
                    }
                } else {
                    content.push(raw as u8);
                }
                let width = spec.width.unwrap_or(0);
                let fill = width.saturating_sub(content.len());
                if spec.left {
                    out.extend_from_slice(&content);
                    out.extend(core::iter::repeat_n(b' ', fill));
                } else {
                    out.extend(core::iter::repeat_n(b' ', fill));
                    out.extend_from_slice(&content);
                }
            }
            's' | 'S' => {
                let wide_string = match (conversion, length) {
                    ('S', _) => !wide_format,
                    ('s', Length::Long) | ('s', Length::Wide) => true,
                    _ => wide_format,
                };
                let pointer = unsafe { args.slot() } as usize;
                if pointer == 0 {
                    let width = spec.width.unwrap_or(0);
                    let content = b"(null)".to_vec();
                    let fill = width.saturating_sub(content.len());
                    if spec.left {
                        out.extend_from_slice(&content);
                        out.extend(core::iter::repeat_n(b' ', fill));
                    } else {
                        out.extend(core::iter::repeat_n(b' ', fill));
                        out.extend_from_slice(&content);
                    }
                    continue;
                }
                let mut content = if wide_string {
                    unsafe { read_wide_string(pointer as *const u16) }
                } else {
                    unsafe { read_narrow_string(pointer as *const c_char) }
                };
                if let Some(precision) = spec.precision
                    && content.len() > precision
                {
                    content.truncate(precision);
                }
                let width = spec.width.unwrap_or(0);
                let fill = width.saturating_sub(content.len());
                if spec.left {
                    out.extend_from_slice(&content);
                    out.extend(core::iter::repeat_n(b' ', fill));
                } else {
                    out.extend(core::iter::repeat_n(b' ', fill));
                    out.extend_from_slice(&content);
                }
            }
            'p' => {
                let value = unsafe { args.slot() };
                let digits = format!("{value:016X}");
                pad_numeric_text(out, &spec, false, digits, "", true);
            }
            'n' => {
                let pointer = unsafe { args.pointer::<u8>() };
                if !pointer.is_null() {
                    match length {
                        Length::Char => unsafe { *pointer = out.len() as u8 },
                        Length::Short => unsafe { *(pointer as *mut i16) = out.len() as i16 },
                        Length::Long | Length::Wide => unsafe {
                            *(pointer as *mut i32) = out.len() as i32
                        },
                        _ => unsafe { *(pointer as *mut i64) = out.len() as i64 },
                    }
                }
            }
            'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'a' | 'A' => {
                let value = unsafe { args.double() };
                let upper = matches!(conversion, 'F' | 'E' | 'G' | 'A');
                let precision = spec.precision.unwrap_or(6);
                if value.is_nan() {
                    pad_numeric_text(
                        out,
                        &spec,
                        false,
                        if upper { "NAN".into() } else { "nan".into() },
                        "",
                        false,
                    );
                    continue;
                }
                if value.is_infinite() {
                    pad_numeric_text(
                        out,
                        &spec,
                        value.is_sign_negative(),
                        if upper { "INF".into() } else { "inf".into() },
                        "",
                        false,
                    );
                    continue;
                }
                let magnitude = match conversion {
                    'f' | 'F' => {
                        let mut text = float_fixed(value.abs(), precision);
                        if precision == 0 && spec.alternate {
                            text.push('.');
                        }
                        text
                    }
                    'e' | 'E' => float_exponential(value.abs(), precision, upper),
                    'g' | 'G' => float_general(value.abs(), precision, spec.alternate, upper),
                    _ => float_hex(value.abs(), spec.precision, spec.alternate, upper),
                };
                pad_numeric_text(out, &spec, value.is_sign_negative(), magnitude, "", true);
            }
            other => {
                // Unknown conversion: emit it verbatim, as a lenient CRT does.
                out.push(b'%');
                push_char(out, other);
            }
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq)]
enum Length {
    Default,
    Char,
    Short,
    Long,
    LongLong,
    LongDouble,
    Wide,
}

/// Decodes a narrow format string byte by byte (bytes above 127 become the
/// U+0080..U+00FF range so they round-trip through `%c`/`%s`).
fn narrow_chars(text: &[u8]) -> Vec<char> {
    text.iter().map(|&byte| byte as char).collect()
}

/// Decodes a UTF-16 format string.
fn wide_chars(units: &[u16]) -> Vec<char> {
    char::decode_utf16(units.iter().copied())
        .map(|character| character.unwrap_or('\u{fffd}'))
        .collect()
}

/// Copies UTF-8 to a narrow buffer with `printf`'s size semantics.
///
/// `options` bits: `0x1` legacy `vsprintf` (unbounded, NUL-terminated),
/// `0x2` standard `snprintf` (truncate, return the would-be length), `0x4`
/// legacy `_snprintf` (truncate, return -1). No bits is `sprintf_s`
/// (truncation is an error).
unsafe fn copy_narrow(options: u64, buffer: *mut c_char, size: usize, bytes: &[u8]) -> c_int {
    let legacy_sprintf = options & 0x1 != 0;
    let standard_snprintf = options & 0x2 != 0;
    let legacy_snprintf = options & 0x4 != 0;
    if buffer.is_null() {
        return if size == 0 && (standard_snprintf || legacy_snprintf) {
            bytes.len() as c_int
        } else {
            -1
        };
    }
    if size == 0 {
        return if standard_snprintf {
            bytes.len() as c_int
        } else {
            -1
        };
    }
    let room = size - 1;
    let copy = bytes.len().min(room);
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer as *mut u8, copy) };
    unsafe { *buffer.add(copy) = 0 };
    if legacy_snprintf && bytes.len() > room {
        return -1;
    }
    if !legacy_sprintf && !standard_snprintf && !legacy_snprintf && bytes.len() > room {
        return -1;
    }
    bytes.len() as c_int
}

/// Copies UTF-8 to a wide buffer with the same size semantics.
unsafe fn copy_wide(options: u64, buffer: *mut u16, size: usize, bytes: &[u8]) -> c_int {
    let text: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
    let legacy_sprintf = options & 0x1 != 0;
    let standard_snprintf = options & 0x2 != 0;
    let legacy_snprintf = options & 0x4 != 0;
    if buffer.is_null() {
        return if size == 0 && (standard_snprintf || legacy_snprintf) {
            text.len() as c_int
        } else {
            -1
        };
    }
    if size == 0 {
        return if standard_snprintf {
            text.len() as c_int
        } else {
            -1
        };
    }
    let room = size - 1;
    let copy = text.len().min(room);
    unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), buffer, copy) };
    unsafe { *buffer.add(copy) = 0 };
    if legacy_snprintf && text.len() > room {
        return -1;
    }
    if !legacy_sprintf && !standard_snprintf && !legacy_snprintf && text.len() > room {
        return -1;
    }
    text.len() as c_int
}

/// The secure buffer limit: `size` and `maxcount`, with `_TRUNCATE` meaning
/// "copy what fits".
fn secure_limit(size: usize, maxcount: usize) -> (usize, bool) {
    if maxcount == TRUNCATE {
        (size, true)
    } else {
        (size.min(maxcount.saturating_add(1)), false)
    }
}

/// `int __stdio_common_vfprintf(unsigned __int64 options, FILE *stream,
/// const char *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `stream` must be open; `format` NUL-terminated; `args` a live `va_list`.
pub unsafe extern "win64" fn __stdio_common_vfprintf(
    _options: u64,
    stream_pointer: *mut c_void,
    format: *const c_char,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if format.is_null() {
        return -1;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return -1;
    };
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(format) };
    let text = unsafe { core::slice::from_raw_parts(format as *const u8, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    if !unsafe { format_into(&narrow_chars(text), false, &mut cursor, &mut out) } {
        return -1;
    }
    let mut inner = file.lock();
    match inner.write_all(&out) {
        Some(_) => out.len() as c_int,
        None => -1,
    }
}

/// `int __stdio_common_vsprintf(unsigned __int64 options, char *buffer,
/// size_t size, const char *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` bytes; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vsprintf(
    options: u64,
    buffer: *mut c_char,
    size: usize,
    format: *const c_char,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if format.is_null() || (buffer.is_null() && size != 0) {
        return -1;
    }
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(format) };
    let text = unsafe { core::slice::from_raw_parts(format as *const u8, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    unsafe { format_into(&narrow_chars(text), false, &mut cursor, &mut out) };
    unsafe { copy_narrow(options, buffer, size, &out) }
}

/// `int __stdio_common_vsprintf_s(unsigned __int64 options, char *buffer,
/// size_t size, const char *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` bytes; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vsprintf_s(
    options: u64,
    buffer: *mut c_char,
    size: usize,
    format: *const c_char,
    locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if buffer.is_null() || size == 0 {
        return -1;
    }
    unsafe { __stdio_common_vsprintf(options, buffer, size, format, locale, args) }
}

/// `int __stdio_common_vsnprintf_s(unsigned __int64 options, char *buffer,
/// size_t size, size_t maxcount, const char *format, _locale_t locale,
/// va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` bytes; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vsnprintf_s(
    _options: u64,
    buffer: *mut c_char,
    size: usize,
    maxcount: usize,
    format: *const c_char,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if buffer.is_null() || size == 0 || format.is_null() {
        return -1;
    }
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(format) };
    let text = unsafe { core::slice::from_raw_parts(format as *const u8, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    unsafe { format_into(&narrow_chars(text), false, &mut cursor, &mut out) };
    let (limit, truncate) = secure_limit(size, maxcount);
    let room = limit.saturating_sub(1);
    let copy = out.len().min(room);
    unsafe { core::ptr::copy_nonoverlapping(out.as_ptr(), buffer as *mut u8, copy) };
    unsafe { *buffer.add(copy) = 0 };
    if !truncate && out.len() > room {
        return -1;
    }
    copy as c_int
}

/// `int __stdio_common_vfwprintf(unsigned __int64 options, FILE *stream,
/// const wchar_t *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `stream` must be open; `format` NUL-terminated; `args` a live `va_list`.
pub unsafe extern "win64" fn __stdio_common_vfwprintf(
    _options: u64,
    stream_pointer: *mut c_void,
    format: *const u16,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if format.is_null() {
        return -1;
    }
    let Some(file) = (unsafe { stream_ref(stream_pointer) }) else {
        return -1;
    };
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(format) };
    let units = unsafe { core::slice::from_raw_parts(format, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    unsafe { format_into(&wide_chars(units), true, &mut cursor, &mut out) };
    let mut inner = file.lock();
    match inner.write_all(&out) {
        Some(_) => out.len() as c_int,
        None => -1,
    }
}

/// `int __stdio_common_vswprintf(unsigned __int64 options, wchar_t *buffer,
/// size_t size, const wchar_t *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` units; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vswprintf(
    options: u64,
    buffer: *mut u16,
    size: usize,
    format: *const u16,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if format.is_null() || (buffer.is_null() && size != 0) {
        return -1;
    }
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(format) };
    let units = unsafe { core::slice::from_raw_parts(format, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    unsafe { format_into(&wide_chars(units), true, &mut cursor, &mut out) };
    unsafe { copy_wide(options, buffer, size, &out) }
}

/// `int __stdio_common_vswprintf_s(unsigned __int64 options, wchar_t *buffer,
/// size_t size, const wchar_t *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` units; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vswprintf_s(
    options: u64,
    buffer: *mut u16,
    size: usize,
    format: *const u16,
    locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if buffer.is_null() || size == 0 {
        return -1;
    }
    unsafe { __stdio_common_vswprintf(options, buffer, size, format, locale, args) }
}

/// `int __stdio_common_vsnwprintf_s(unsigned __int64 options, wchar_t *buffer,
/// size_t size, size_t maxcount, const wchar_t *format, _locale_t locale,
/// va_list args)`.
///
/// # Safety
/// `buffer` writable for `size` units; `format` NUL-terminated; `args` live.
pub unsafe extern "win64" fn __stdio_common_vsnwprintf_s(
    _options: u64,
    buffer: *mut u16,
    size: usize,
    maxcount: usize,
    format: *const u16,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if buffer.is_null() || size == 0 || format.is_null() {
        return -1;
    }
    let len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(format) };
    let units = unsafe { core::slice::from_raw_parts(format, len) };
    let mut out = Vec::with_capacity(len + 32);
    let mut cursor = Args { pointer: args };
    unsafe { format_into(&wide_chars(units), true, &mut cursor, &mut out) };
    let text: Vec<u16> = String::from_utf8_lossy(&out).encode_utf16().collect();
    let (limit, truncate) = secure_limit(size, maxcount);
    let room = limit.saturating_sub(1);
    let copy = text.len().min(room);
    unsafe { core::ptr::copy_nonoverlapping(text.as_ptr(), buffer, copy) };
    unsafe { *buffer.add(copy) = 0 };
    if !truncate && text.len() > room {
        return -1;
    }
    copy as c_int
}

// =====================================================================
// Scanning
// =====================================================================

struct Scanner<'a> {
    input: &'a [u32],
    position: usize,
}

impl Scanner<'_> {
    fn peek(&self) -> Option<u32> {
        self.input.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<u32> {
        let value = self.peek();
        if value.is_some() {
            self.position += 1;
        }
        value
    }

    fn skip_space(&mut self) {
        while let Some(character) = self.peek() {
            if character <= 0x20 && (character as u8).is_ascii_whitespace() {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    fn at_space(&self) -> bool {
        self.peek()
            .map(|character| character <= 0x20 && (character as u8).is_ascii_whitespace())
            .unwrap_or(false)
    }

    fn exhausted(&self) -> bool {
        self.position >= self.input.len()
    }
}

fn store_signed(pointer: *mut c_void, length: Length, value: i64) {
    if pointer.is_null() {
        return;
    }
    unsafe {
        match length {
            Length::Char => *(pointer as *mut i8) = value as i8,
            Length::Short => *(pointer as *mut i16) = value as i16,
            Length::Long | Length::Wide => *(pointer as *mut i32) = value as i32,
            _ => *(pointer as *mut i64) = value,
        }
    }
}

fn store_unsigned(pointer: *mut c_void, length: Length, value: u64) {
    if pointer.is_null() {
        return;
    }
    unsafe {
        match length {
            Length::Char => *(pointer as *mut u8) = value as u8,
            Length::Short => *(pointer as *mut u16) = value as u16,
            Length::Long | Length::Wide => *(pointer as *mut u32) = value as u32,
            _ => *(pointer as *mut u64) = value,
        }
    }
}

/// Parses an optionally signed integer from `scanner` in `base`.
fn scan_integer(
    scanner: &mut Scanner<'_>,
    base: u32,
    width: Option<usize>,
    allow_sign: bool,
) -> Option<(bool, u64)> {
    let start = scanner.position;
    let limit = width.map(|w| start + w).unwrap_or(usize::MAX);
    let mut negative = false;
    if allow_sign
        && let Some(character) = scanner.peek()
        && (character == '-' as u32 || character == '+' as u32)
        && scanner.position < limit
    {
        negative = character == '-' as u32;
        scanner.position += 1;
    }
    let mut base = base;
    if base == 0 {
        // `%i`: 0x -> 16, 0 -> 8, else 10.
        if scanner.peek() == Some('0' as u32) {
            scanner.position += 1;
            if matches!(scanner.peek(), Some(c) if c == 'x' as u32 || c == 'X' as u32) {
                scanner.position += 1;
                base = 16;
            } else {
                // The leading zero is a digit.
                let mut value = 0u64;
                while scanner.position < limit {
                    let Some(character) = scanner.peek() else {
                        break;
                    };
                    let Some(digit) = digit_value(character, 8) else {
                        break;
                    };
                    value = value.saturating_mul(8).saturating_add(u64::from(digit));
                    scanner.position += 1;
                }
                return Some((negative, value));
            }
        } else {
            base = 10;
        }
    } else if base == 16 && scanner.peek() == Some('0' as u32) {
        // `%x` accepts a 0x prefix.
        if scanner.position + 1 < limit
            && matches!(scanner.input.get(scanner.position + 1), Some(&c) if c == 'x' as u32 || c == 'X' as u32)
        {
            scanner.position += 2;
        }
    }
    let digits_start = scanner.position;
    let mut value: u64 = 0;
    while scanner.position < limit {
        let Some(character) = scanner.peek() else {
            break;
        };
        let Some(digit) = digit_value(character, base) else {
            break;
        };
        value = value
            .saturating_mul(u64::from(base))
            .saturating_add(u64::from(digit));
        scanner.position += 1;
    }
    if scanner.position == digits_start {
        scanner.position = start;
        return None;
    }
    Some((negative, value))
}

fn digit_value(character: u32, base: u32) -> Option<u32> {
    let digit = match character {
        0x30..=0x39 => character - 0x30,
        0x41..=0x46 => character - 0x41 + 10,
        0x61..=0x66 => character - 0x61 + 10,
        _ => return None,
    };
    (digit < base).then_some(digit)
}

/// Parses a floating-point number: decimal or hexadecimal, `inf`, `nan`.
fn scan_float(scanner: &mut Scanner<'_>, width: Option<usize>) -> Option<f64> {
    let start = scanner.position;
    let limit = width.map(|w| start + w).unwrap_or(usize::MAX);
    let mut text = String::new();
    if let Some(character) = scanner.peek()
        && (character == '-' as u32 || character == '+' as u32)
    {
        text.push(character as u8 as char);
        scanner.position += 1;
    }
    let lowered: String = scanner.input[scanner.position..limit.min(scanner.input.len())]
        .iter()
        .take(3)
        .map(|&c| (c as u8 as char).to_ascii_lowercase())
        .collect();
    if lowered.starts_with("inf") {
        scanner.position += 3;
        if scanner.input[scanner.position..limit.min(scanner.input.len())]
            .iter()
            .take(5)
            .map(|&c| (c as u8 as char).to_ascii_lowercase())
            .collect::<String>()
            .starts_with("inity")
        {
            scanner.position += 5;
        }
        return Some(if text.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if lowered.starts_with("nan") {
        scanner.position += 3;
        return Some(f64::NAN);
    }
    let mut seen_digit = false;
    let mut seen_point = false;
    let mut seen_exponent = false;
    while scanner.position < limit {
        let Some(character) = scanner.peek() else {
            break;
        };
        let byte = character as u8 as char;
        let is_hex_prefix = (byte == 'x' || byte == 'X')
            && text.trim_start_matches(['+', '-']) == "0"
            && !seen_exponent;
        if byte.is_ascii_digit() {
            seen_digit = true;
            text.push(byte);
            scanner.position += 1;
        } else if byte == '.' && !seen_point && !seen_exponent {
            seen_point = true;
            text.push('.');
            scanner.position += 1;
        } else if is_hex_prefix {
            text.push('x');
            scanner.position += 1;
        } else if (byte == 'e' || byte == 'E' || byte == 'p' || byte == 'P')
            && seen_digit
            && !seen_exponent
            && text.to_ascii_lowercase().contains('x') != (byte == 'e' || byte == 'E')
        {
            seen_exponent = true;
            text.push(byte);
            scanner.position += 1;
            if matches!(scanner.peek(), Some(c) if c == '+' as u32 || c == '-' as u32) {
                text.push(scanner.peek().unwrap() as u8 as char);
                scanner.position += 1;
            }
        } else if byte.is_ascii_hexdigit() && text.to_ascii_lowercase().contains('x') {
            text.push(byte);
            scanner.position += 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        scanner.position = start;
        return None;
    }
    if text.to_ascii_lowercase().contains('x') {
        // Rust's parser has no hexadecimal float; convert by hand.
        return parse_hex_float(&text);
    }
    text.parse::<f64>().ok().or(Some(0.0))
}

fn parse_hex_float(text: &str) -> Option<f64> {
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))?;
    let (mantissa, exponent) = match rest.split_once(['p', 'P']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().unwrap_or(0)),
        None => (rest, 0),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((whole, fraction)) => (whole, fraction),
        None => (mantissa, ""),
    };
    let mut value = 0.0f64;
    for character in whole.chars() {
        value = value * 16.0 + f64::from(character.to_digit(16).unwrap_or(0));
    }
    let mut scale = 1.0f64 / 16.0;
    for character in fraction.chars() {
        value += f64::from(character.to_digit(16).unwrap_or(0)) * scale;
        scale /= 16.0;
    }
    value *= 2.0f64.powi(exponent);
    Some(if negative { -value } else { value })
}

/// The body of both `vsscanf` entry points.
/// `wide_text`: the default width of `%c`/`%s`/`%[` output: a wide scanf
/// writes wide text, a narrow one narrow text; `l` forces wide and `h`
/// forces narrow in either (MSVC's `wscanf`/`scanf` split).
unsafe fn scan_into(input: &[u32], format: &[char], wide_text: bool, args: &mut Args) -> c_int {
    let mut scanner = Scanner { input, position: 0 };
    let mut assigned: c_int = 0;
    let mut index = 0usize;
    while index < format.len() {
        let character = format[index];
        index += 1;
        if character.is_whitespace() {
            scanner.skip_space();
            continue;
        }
        if character != '%' {
            match scanner.peek() {
                Some(next) if next == character as u32 => {
                    scanner.position += 1;
                    continue;
                }
                _ => break,
            }
        }
        if index >= format.len() {
            break;
        }
        if format[index] == '%' {
            if scanner.peek() == Some('%' as u32) {
                scanner.position += 1;
                index += 1;
                continue;
            }
            break;
        }
        let mut suppress = false;
        if format[index] == '*' {
            suppress = true;
            index += 1;
        }
        let mut width = 0usize;
        while index < format.len() && format[index].is_ascii_digit() {
            width = width
                .saturating_mul(10)
                .saturating_add(format[index] as usize - '0' as usize);
            index += 1;
        }
        let width = (width != 0).then_some(width);
        let mut length = Length::Default;
        if index < format.len() {
            match format[index] {
                'h' => {
                    index += 1;
                    if index < format.len() && format[index] == 'h' {
                        index += 1;
                        length = Length::Char;
                    } else {
                        length = Length::Short;
                    }
                }
                'l' => {
                    index += 1;
                    if index < format.len() && format[index] == 'l' {
                        index += 1;
                        length = Length::LongLong;
                    } else {
                        length = Length::Long;
                    }
                }
                'z' | 'j' | 't' => {
                    length = Length::LongLong;
                    index += 1;
                }
                'L' => {
                    length = Length::LongDouble;
                    index += 1;
                }
                'w' => {
                    length = Length::Wide;
                    index += 1;
                }
                'I' => {
                    index += 1;
                    if index + 1 < format.len() && format[index] == '6' && format[index + 1] == '4'
                    {
                        index += 2;
                        length = Length::LongLong;
                    } else if index < format.len() && format[index] == '3' {
                        index += 1;
                        if index < format.len() && format[index] == '2' {
                            index += 1;
                        }
                        length = Length::Long;
                    } else {
                        length = Length::LongLong;
                    }
                }
                _ => {}
            }
        }
        if index >= format.len() {
            break;
        }
        let conversion = format[index];
        index += 1;
        // Every conversion but `c`, `n` and `[` skips leading whitespace.
        if !matches!(conversion, 'c' | 'n' | '[') {
            scanner.skip_space();
        }
        if scanner.exhausted() {
            break;
        }
        match conversion {
            'd' | 'i' | 'u' | 'o' | 'x' | 'X' => {
                let base = match conversion {
                    'o' => 8,
                    'x' | 'X' => 16,
                    'i' => 0,
                    _ => 10,
                };
                let Some((negative, value)) = scan_integer(&mut scanner, base, width, true) else {
                    break;
                };
                if !suppress {
                    let pointer = unsafe { args.pointer::<c_void>() };
                    if conversion == 'd' || conversion == 'i' {
                        let signed = if negative {
                            (value as i64).wrapping_neg()
                        } else {
                            value as i64
                        };
                        store_signed(pointer, length, signed);
                    } else {
                        let value = if negative {
                            value.wrapping_neg()
                        } else {
                            value
                        };
                        store_unsigned(pointer, length, value);
                    }
                    assigned += 1;
                }
            }
            'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'a' | 'A' => {
                let Some(value) = scan_float(&mut scanner, width) else {
                    break;
                };
                if !suppress {
                    let pointer = unsafe { args.pointer::<c_void>() };
                    if length == Length::Long || length == Length::LongDouble {
                        if !pointer.is_null() {
                            unsafe { *(pointer as *mut f64) = value };
                        }
                    } else if !pointer.is_null() {
                        unsafe { *(pointer as *mut f32) = value as f32 };
                    }
                    assigned += 1;
                }
            }
            'c' => {
                let count = width.unwrap_or(1);
                let wide = match length {
                    Length::Long | Length::Wide => true,
                    Length::Short | Length::Char => false,
                    _ => wide_text,
                };
                let pointer = if suppress {
                    core::ptr::null_mut()
                } else {
                    unsafe { args.pointer::<c_void>() }
                };
                let mut written = 0usize;
                for _ in 0..count {
                    let Some(character) = scanner.bump() else {
                        break;
                    };
                    if !pointer.is_null() {
                        if wide {
                            unsafe { *(pointer as *mut u16).add(written) = character as u16 };
                        } else {
                            unsafe { *(pointer as *mut u8).add(written) = character as u8 };
                        }
                    }
                    written += 1;
                }
                if written == 0 {
                    break;
                }
                if !suppress {
                    assigned += 1;
                }
            }
            's' => {
                let wide = match length {
                    Length::Long | Length::Wide => true,
                    Length::Short | Length::Char => false,
                    _ => wide_text,
                };
                let pointer = if suppress {
                    core::ptr::null_mut()
                } else {
                    unsafe { args.pointer::<c_void>() }
                };
                let mut written = 0usize;
                let limit = width.unwrap_or(usize::MAX);
                while written < limit && !scanner.at_space() {
                    let Some(character) = scanner.bump() else {
                        break;
                    };
                    if !pointer.is_null() {
                        if wide {
                            unsafe { *(pointer as *mut u16).add(written) = character as u16 };
                        } else {
                            unsafe { *(pointer as *mut u8).add(written) = character as u8 };
                        }
                    }
                    written += 1;
                }
                if written == 0 {
                    break;
                }
                if !pointer.is_null() {
                    if wide {
                        unsafe { *(pointer as *mut u16).add(written) = 0 };
                    } else {
                        unsafe { *(pointer as *mut u8).add(written) = 0 };
                    }
                }
                if !suppress {
                    assigned += 1;
                }
            }
            '[' => {
                // Bracketed scanset: `%[...]`, `%[^...]`, ranges `a-z`.
                let mut negate = false;
                if index < format.len() && format[index] == '^' {
                    negate = true;
                    index += 1;
                }
                let set_start = index;
                if index < format.len() && format[index] == ']' {
                    index += 1;
                }
                while index < format.len() && format[index] != ']' {
                    index += 1;
                }
                let set = &format[set_start..index];
                if index < format.len() {
                    index += 1;
                }
                let matches = |character: u32| -> bool {
                    let character = character as u8 as char;
                    let mut member = false;
                    let mut at = 0usize;
                    while at < set.len() {
                        if at + 2 < set.len() && set[at + 1] == '-' {
                            if set[at] <= character && character <= set[at + 2] {
                                member = true;
                            }
                            at += 3;
                        } else {
                            if set[at] == character {
                                member = true;
                            }
                            at += 1;
                        }
                    }
                    member != negate
                };
                let pointer = if suppress {
                    core::ptr::null_mut()
                } else {
                    unsafe { args.pointer::<c_void>() }
                };
                let wide = match length {
                    Length::Long | Length::Wide => true,
                    Length::Short | Length::Char => false,
                    _ => wide_text,
                };
                let limit = width.unwrap_or(usize::MAX);
                let mut written = 0usize;
                while written < limit {
                    let Some(character) = scanner.peek() else {
                        break;
                    };
                    if !matches(character) {
                        break;
                    }
                    scanner.position += 1;
                    if !pointer.is_null() {
                        if wide {
                            unsafe { *(pointer as *mut u16).add(written) = character as u16 };
                        } else {
                            unsafe { *(pointer as *mut u8).add(written) = character as u8 };
                        }
                    }
                    written += 1;
                }
                if written == 0 {
                    break;
                }
                if !pointer.is_null() {
                    if wide {
                        unsafe { *(pointer as *mut u16).add(written) = 0 };
                    } else {
                        unsafe { *(pointer as *mut u8).add(written) = 0 };
                    }
                }
                if !suppress {
                    assigned += 1;
                }
            }
            'p' => {
                let Some((_, value)) = scan_integer(&mut scanner, 16, width, false) else {
                    break;
                };
                if !suppress {
                    let pointer = unsafe { args.pointer::<c_void>() };
                    if !pointer.is_null() {
                        unsafe { *(pointer as *mut usize) = value as usize };
                    }
                    assigned += 1;
                }
            }
            'n' => {
                if !suppress {
                    let pointer = unsafe { args.pointer::<c_void>() };
                    store_signed(pointer, length, scanner.position as i64);
                }
            }
            other => {
                // Unknown conversion: stop, as a strict scanf does.
                let _ = other;
                break;
            }
        }
    }
    if assigned == 0 && scanner.exhausted() && scanner.position > 0 {
        return -1;
    }
    assigned
}

/// `int __stdio_common_vsscanf(unsigned __int64 options, const char *input,
/// size_t length, const char *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `input` readable for `length` bytes (or NUL-terminated); `format`
/// NUL-terminated; `args` a live `va_list`.
pub unsafe extern "win64" fn __stdio_common_vsscanf(
    _options: u64,
    input: *const c_char,
    length: usize,
    format: *const c_char,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if input.is_null() || format.is_null() {
        return -1;
    }
    // UCRT's `sscanf` passes `SIZE_MAX` (and some callers 0): the source
    // is NUL-terminated then, not a `length`-byte buffer.
    let input_len = if length == 0 || length == usize::MAX {
        unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(input) }
    } else {
        length
    };
    let input_bytes = unsafe { core::slice::from_raw_parts(input as *const u8, input_len) };
    let format_len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::narrow_len(format) };
    let format_bytes = unsafe { core::slice::from_raw_parts(format as *const u8, format_len) };
    let input: Vec<u32> = input_bytes.iter().map(|&byte| u32::from(byte)).collect();
    let mut cursor = Args { pointer: args };
    unsafe { scan_into(&input, &narrow_chars(format_bytes), false, &mut cursor) }
}

/// `int __stdio_common_vswscanf(unsigned __int64 options, const wchar_t *input,
/// size_t length, const wchar_t *format, _locale_t locale, va_list args)`.
///
/// # Safety
/// `input` readable for `length` units (or NUL-terminated); `format`
/// NUL-terminated; `args` a live `va_list`.
pub unsafe extern "win64" fn __stdio_common_vswscanf(
    _options: u64,
    input: *const u16,
    length: usize,
    format: *const u16,
    _locale: *mut c_void,
    args: *mut u8,
) -> c_int {
    if input.is_null() || format.is_null() {
        return -1;
    }
    // UCRT's `swscanf` passes `SIZE_MAX` (and some callers 0): the source
    // is NUL-terminated then, not a `length`-unit buffer.
    let input_len = if length == 0 || length == usize::MAX {
        unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(input) }
    } else {
        length
    };
    let input_units = unsafe { core::slice::from_raw_parts(input, input_len) };
    let format_len = unsafe { crate::sys_msvcrt::sys_msvcrt_string::wide_len(format) };
    let format_units = unsafe { core::slice::from_raw_parts(format, format_len) };
    let decoded: Vec<u32> = char::decode_utf16(input_units.iter().copied())
        .map(|character| character.unwrap_or('\u{fffd}') as u32)
        .collect();
    let mut cursor = Args { pointer: args };
    unsafe { scan_into(&decoded, &wide_chars(format_units), true, &mut cursor) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sscanf` reaches `__stdio_common_vsscanf` with `SIZE_MAX` as the
    /// length (and 0 seen from other callers): both mean "NUL-terminated".
    /// Treating the sentinel as a buffer size made a `Vec` of it: the
    /// title's `[VERSION_NUMBER]` parse aborted with a capacity overflow.
    #[test]
    fn vsscanf_takes_the_size_max_length_as_nul_terminated() {
        let input = b"[VERSION_NUMBER]\0";
        let format = b"%s\0";
        let mut out = [0u8; 32];
        let mut args = [out.as_mut_ptr() as u64];
        // SAFETY: NUL-terminated input/format, and a one-slot flat va_list
        // holding the `%s` destination.
        let scanned = unsafe {
            __stdio_common_vsscanf(
                0,
                input.as_ptr().cast(),
                usize::MAX,
                format.as_ptr().cast(),
                std::ptr::null_mut(),
                args.as_mut_ptr().cast(),
            )
        };
        assert_eq!(scanned, 1);
        assert_eq!(&out[..16], b"[VERSION_NUMBER]");
        assert_eq!(out[16], 0);

        // The wide form has the same sentinel handling.
        let wide_input: Vec<u16> = "[VERSION_NUMBER]".encode_utf16().chain([0]).collect();
        let wide_format: Vec<u16> = "%s".encode_utf16().chain([0]).collect();
        let mut wide_out = [0u16; 32];
        let mut wide_args = [wide_out.as_mut_ptr() as u64];
        // SAFETY: NUL-terminated inputs and a one-slot flat va_list.
        let scanned = unsafe {
            __stdio_common_vswscanf(
                0,
                wide_input.as_ptr(),
                usize::MAX,
                wide_format.as_ptr(),
                std::ptr::null_mut(),
                wide_args.as_mut_ptr().cast(),
            )
        };
        assert_eq!(scanned, 1);
        let written: Vec<u16> = wide_out[..16].to_vec();
        assert_eq!(String::from_utf16(&written).unwrap(), "[VERSION_NUMBER]");
        assert_eq!(wide_out[16], 0);
    }
}
