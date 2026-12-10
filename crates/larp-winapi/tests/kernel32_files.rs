//! The native kernel32/ucrtbase file exports, reached the same way
//! larp-hle's host forwarding reaches them: `LoadLibraryExW` +
//! `GetProcAddress` of `kernel32.dll`/`ucrtbase.dll` through the facade.

#![cfg(not(windows))]
#![allow(non_snake_case)]

use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};

use larp_winapi::Win32::Foundation::{FreeLibrary, GetLastError, HANDLE, HMODULE, TRUE};
use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExA, LoadLibraryExW};

const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_APPEND_DATA: u32 = 0x0004;

const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const FILE_BEGIN: u32 = 0;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_ALREADY_EXISTS: u32 = 183;

type CreateFileW = unsafe extern "win64" fn(
    *const u16,
    u32,
    u32,
    *const c_void,
    u32,
    u32,
    *mut c_void,
) -> *mut c_void;
type ReadFile = unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32, *mut c_void) -> i32;
type WriteFile =
    unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32, *mut c_void) -> i32;
type SetFilePointerEx = unsafe extern "win64" fn(*mut c_void, i64, *mut i64, u32) -> i32;
type GetFileSizeEx = unsafe extern "win64" fn(*mut c_void, *mut i64) -> i32;
type CloseHandleFn = unsafe extern "win64" fn(*mut c_void) -> i32;
type GetFileAttributesW = unsafe extern "win64" fn(*const u16) -> u32;
type SetFileAttributesW = unsafe extern "win64" fn(*const u16, u32) -> i32;
type CreateDirectoryW = unsafe extern "win64" fn(*const u16, *const c_void) -> i32;
type RemoveDirectoryW = unsafe extern "win64" fn(*const u16) -> i32;
type DeleteFileW = unsafe extern "win64" fn(*const u16) -> i32;
type MoveFileExW = unsafe extern "win64" fn(*const u16, *const u16, u32) -> i32;
type FindFirstFileW = unsafe extern "win64" fn(*const u16, *mut c_void) -> *mut c_void;
type FindNextFileW = unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32;
type FindCloseFn = unsafe extern "win64" fn(*mut c_void) -> i32;
type GetDiskFreeSpaceExW =
    unsafe extern "win64" fn(*const u16, *mut u64, *mut u64, *mut u64) -> i32;
type GetFullPathNameW = unsafe extern "win64" fn(*const u16, u32, *mut u16, *mut *mut u16) -> u32;
type GetCurrentDirectoryW = unsafe extern "win64" fn(u32, *mut u16) -> u32;
type SetCurrentDirectoryW = unsafe extern "win64" fn(*const u16) -> i32;
type Wfopen = unsafe extern "win64" fn(*const u16, *const u16) -> *mut c_void;
type Fread = unsafe extern "win64" fn(*mut u8, usize, usize, *mut c_void) -> usize;
type Fclose = unsafe extern "win64" fn(*mut c_void) -> i32;
type Wopen = unsafe extern "win64" fn(*const u16, i32, i32) -> i32;
type CrtRead = unsafe extern "win64" fn(i32, *mut u8, u32) -> i32;
type CrtClose = unsafe extern "win64" fn(i32) -> i32;
type Wstat64 = unsafe extern "win64" fn(*const u16, *mut c_void) -> i32;

/// `WIN32_FIND_DATAW`, as the implementation fills it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FindDataW {
    dwFileAttributes: u32,
    ftCreationTime: [u32; 2],
    ftLastAccessTime: [u32; 2],
    ftLastWriteTime: [u32; 2],
    nFileSizeHigh: u32,
    nFileSizeLow: u32,
    dwReserved0: u32,
    dwReserved1: u32,
    cFileName: [u16; 260],
    cAlternateFileName: [u16; 14],
}

impl Default for Win32FindDataW {
    fn default() -> Self {
        // SAFETY: all fields are plain integers and arrays.
        unsafe { std::mem::zeroed() }
    }
}

impl Win32FindDataW {
    fn name(&self) -> String {
        let len = self
            .cFileName
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(260);
        String::from_utf16_lossy(&self.cFileName[..len])
    }
}

/// `struct _stat64`, as the implementation fills it.
#[repr(C)]
#[derive(Default)]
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

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn module(name: &str) -> HMODULE {
    let wide_name = wide(name);
    // SAFETY: a NUL-terminated wide name.
    let module = unsafe { LoadLibraryExW(wide_name.as_ptr(), std::ptr::null_mut(), 0) };
    assert!(!module.is_null(), "LoadLibraryExW({name})");
    module
}

fn export(module: HMODULE, name: &str) -> usize {
    let narrow_name = CString::new(name).unwrap();
    // SAFETY: a module handle from LoadLibrary and a NUL-terminated name.
    let address = unsafe { GetProcAddress(module, narrow_name.as_ptr() as *const u8) };
    address
        .map(|function| function as usize)
        .unwrap_or_else(|| panic!("no export {name}"))
}

fn call<T>(module: HMODULE, name: &str) -> T {
    let address = export(module, name);
    // SAFETY: each caller declares the Win32 signature of the export, and
    // every export is a function pointer (one pointer wide).
    unsafe { std::mem::transmute_copy::<usize, T>(&address) }
}

struct Kernel(HMODULE);

impl Kernel {
    fn new() -> Self {
        Kernel(module("kernel32.dll"))
    }

    fn call<T>(&self, name: &str) -> T {
        call(self.0, name)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: a module handle this test loaded.
        FreeLibrary(self.0);
    }
}

fn temp_dir(test: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("larp-kernel32-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn open_file(kernel: &Kernel, path: &Path, access: u32, disposition: u32) -> *mut c_void {
    let create: CreateFileW = kernel.call("CreateFileW");
    let path = wide(&path.to_string_lossy());
    // SAFETY: a NUL-terminated path and the Win32 argument shapes.
    unsafe {
        create(
            path.as_ptr(),
            access,
            0,
            std::ptr::null(),
            disposition,
            0,
            std::ptr::null_mut(),
        )
    }
}

fn read_all(kernel: &Kernel, handle: *mut c_void, len: usize) -> Vec<u8> {
    let read_file: ReadFile = kernel.call("ReadFile");
    let mut buffer = vec![0u8; len];
    let mut read = 0u32;
    // SAFETY: a live handle, a buffer of `len` bytes and out-parameters.
    let done = unsafe {
        read_file(
            handle,
            buffer.as_mut_ptr(),
            len as u32,
            &mut read,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(done, 0, "ReadFile failed: {}", GetLastError());
    buffer.truncate(read as usize);
    buffer
}

fn write_all(kernel: &Kernel, handle: *mut c_void, bytes: &[u8]) -> u32 {
    let write_file: WriteFile = kernel.call("WriteFile");
    let mut written = 0u32;
    // SAFETY: a live handle, a buffer of that length and out-parameters.
    let done = unsafe {
        write_file(
            handle,
            bytes.as_ptr(),
            bytes.len() as u32,
            &mut written,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(done, 0, "WriteFile failed: {}", GetLastError());
    written
}

fn close(kernel: &Kernel, handle: *mut c_void) {
    let close_handle: CloseHandleFn = kernel.call("CloseHandle");
    // SAFETY: a handle opened above, closed once.
    assert_eq!(unsafe { close_handle(handle) }, 1);
}

#[test]
fn builtin_dlls_answer_through_load_library() {
    let kernel = module("kernel32.dll");
    assert!(export(kernel, "CreateFileW") != 0);
    assert!(export(kernel, "ReadFile") != 0);
    // Unknown names still fail, as they would from dlopen.
    let missing = CString::new("NoSuchExport").unwrap();
    // SAFETY: a valid module and a NUL-terminated name.
    let address = unsafe { GetProcAddress(kernel, missing.as_ptr() as *const u8) };
    assert!(address.is_none());
    // The same native table answers the narrow entry, in any case (each DLL
    // has its own pseudo handle now that ordinals need the DLL identity).
    let name = CString::new("KERNELBASE.DLL").unwrap();
    // SAFETY: a NUL-terminated name.
    let base = unsafe { LoadLibraryExA(name.as_ptr() as *const u8, std::ptr::null_mut(), 0) };
    assert!(!base.is_null());
    assert_ne!(base, kernel);
    assert!(export(base, "CreateFileW") != 0);
    // SAFETY: a handle this test loaded (the built-in table has nothing to release).
    assert_eq!(FreeLibrary(kernel), TRUE);
    // An API-set name larp-hle forwards maps to the same table.
    let api = module("api-ms-win-core-file-l1-2-0.dll");
    assert!(export(api, "CreateFileW") != 0);
    // SAFETY: as above.
    assert_eq!(FreeLibrary(api), TRUE);
    // A normal ELF library still goes through dlopen: libc is loaded.
    let libc = module("libc.so.6");
    assert!(!libc.is_null());
    // SAFETY: a handle from dlopen.
    FreeLibrary(libc);
}

#[test]
fn write_read_seek_and_append() {
    let kernel = Kernel::new();
    let path = temp_dir("roundtrip").join("file.bin");

    let handle = open_file(&kernel, &path, GENERIC_READ | GENERIC_WRITE, CREATE_ALWAYS);
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(write_all(&kernel, handle, b"hello"), 5);

    let set_pointer: SetFilePointerEx = kernel.call("SetFilePointerEx");
    let mut position = -1i64;
    // SAFETY: a live handle and a local out parameter.
    assert_ne!(
        unsafe { set_pointer(handle, 0, &mut position, FILE_BEGIN) },
        0
    );
    assert_eq!(position, 0);
    assert_eq!(read_all(&kernel, handle, 5), b"hello");
    close(&kernel, handle);

    // FILE_APPEND_DATA: the write goes to the end whatever the pointer is.
    let handle = open_file(&kernel, &path, FILE_APPEND_DATA, OPEN_EXISTING);
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(write_all(&kernel, handle, b" world"), 6);
    close(&kernel, handle);

    let handle = open_file(&kernel, &path, GENERIC_READ, OPEN_EXISTING);
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    let get_size: GetFileSizeEx = kernel.call("GetFileSizeEx");
    let mut size = 0i64;
    // SAFETY: a live handle and a local out parameter.
    assert_ne!(unsafe { get_size(handle, &mut size) }, 0);
    assert_eq!(size, 11);
    assert_eq!(read_all(&kernel, handle, 11), b"hello world");
    close(&kernel, handle);
}

#[test]
fn find_enumerates_wildcards() {
    let kernel = Kernel::new();
    let dir = temp_dir("find");
    std::fs::write(dir.join("a.bin"), b"a").unwrap();
    std::fs::write(dir.join("b.bin"), b"bb").unwrap();
    std::fs::write(dir.join("c.txt"), b"ccc").unwrap();

    let find_first: FindFirstFileW = kernel.call("FindFirstFileW");
    let find_next: FindNextFileW = kernel.call("FindNextFileW");
    let find_close: FindCloseFn = kernel.call("FindClose");

    // Backslashes in the pattern, as the title sends them.
    let pattern = wide(&format!(r"{}\*.bin", dir.display()));
    let mut data = Win32FindDataW::default();
    // SAFETY: a NUL-terminated pattern and room for a WIN32_FIND_DATAW.
    let handle = unsafe { find_first(pattern.as_ptr(), &mut data as *mut _ as *mut c_void) };
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(data.name(), "a.bin");
    assert_eq!(data.nFileSizeLow, 1);
    assert_ne!(data.dwFileAttributes & 0x20, 0, "a file is an archive");

    let mut data = Win32FindDataW::default();
    // SAFETY: a live find handle and room for a WIN32_FIND_DATAW.
    assert_ne!(
        unsafe { find_next(handle, &mut data as *mut _ as *mut c_void) },
        0
    );
    assert_eq!(data.name(), "b.bin");
    assert_eq!(data.nFileSizeLow, 2);

    let mut data = Win32FindDataW::default();
    // SAFETY: as above.
    assert_eq!(
        unsafe { find_next(handle, &mut data as *mut _ as *mut c_void) },
        0
    );
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_NO_MORE_FILES);
    // SAFETY: a find handle, closed once.
    assert_ne!(unsafe { find_close(handle) }, 0);

    // No match: the Win32 failure, not an empty enumeration.
    let pattern = wide(&format!(r"{}\*.nope", dir.display()));
    let mut data = Win32FindDataW::default();
    // SAFETY: as above.
    let handle = unsafe { find_first(pattern.as_ptr(), &mut data as *mut _ as *mut c_void) };
    assert_eq!(handle, INVALID_HANDLE_VALUE);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_FILE_NOT_FOUND);
}

#[test]
fn move_replace_stat_and_delete() {
    let kernel = Kernel::new();
    let dir = temp_dir("move");
    let one = dir.join("one.txt");
    let two = dir.join("two.txt");
    let three = dir.join("three.txt");
    std::fs::write(&one, b"12345").unwrap();
    std::fs::write(&two, b"old").unwrap();
    std::fs::write(&three, b"third").unwrap();

    let move_file: MoveFileExW = kernel.call("MoveFileExW");
    let (one_w, two_w, three_w) = (
        wide(&one.to_string_lossy()),
        wide(&two.to_string_lossy()),
        wide(&three.to_string_lossy()),
    );
    // SAFETY: NUL-terminated paths.
    assert_ne!(
        unsafe { move_file(one_w.as_ptr(), two_w.as_ptr(), MOVEFILE_REPLACE_EXISTING) },
        0
    );
    assert_eq!(std::fs::read(&two).unwrap(), b"12345");
    assert!(!one.exists(), "the source is gone after a move");

    // Without REPLACE_EXISTING an existing target is the documented failure.
    // SAFETY: as above.
    assert_eq!(unsafe { move_file(two_w.as_ptr(), three_w.as_ptr(), 0) }, 0);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_ALREADY_EXISTS);

    let stat: Wstat64 = call(module("ucrtbase.dll"), "_wstat64");
    let mut info = Stat64::default();
    // SAFETY: a NUL-terminated path and room for a _stat64.
    assert_eq!(
        unsafe { stat(two_w.as_ptr(), &mut info as *mut _ as *mut c_void) },
        0
    );
    assert_eq!(info.st_size, 5);
    assert_ne!(info.st_mode & 0x8000, 0, "_S_IFREG");

    let delete: DeleteFileW = kernel.call("DeleteFileW");
    // SAFETY: NUL-terminated paths.
    assert_ne!(unsafe { delete(two_w.as_ptr()) }, 0);
    assert_eq!(unsafe { delete(two_w.as_ptr()) }, 0);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_FILE_NOT_FOUND);
}

#[test]
fn open_error_paths() {
    let kernel = Kernel::new();
    let dir = temp_dir("errors");
    let missing = dir.join("missing.txt");
    let orphan = dir.join("no-such-dir").join("file.txt");

    let handle = open_file(&kernel, &missing, GENERIC_READ, OPEN_EXISTING);
    assert_eq!(handle, INVALID_HANDLE_VALUE);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_FILE_NOT_FOUND);

    let handle = open_file(&kernel, &orphan, GENERIC_READ, OPEN_EXISTING);
    assert_eq!(handle, INVALID_HANDLE_VALUE);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_PATH_NOT_FOUND);

    let existing = dir.join("existing.txt");
    std::fs::write(&existing, b"x").unwrap();
    let handle = open_file(&kernel, &existing, GENERIC_READ, CREATE_NEW);
    assert_eq!(handle, INVALID_HANDLE_VALUE);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_ALREADY_EXISTS);

    let attributes: GetFileAttributesW = kernel.call("GetFileAttributesW");
    let path_w = wide(&missing.to_string_lossy());
    // SAFETY: a NUL-terminated path.
    assert_eq!(
        unsafe { attributes(path_w.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );
}

#[test]
fn verbatim_backslash_path() {
    let kernel = Kernel::new();
    let dir = temp_dir("verbatim");
    std::fs::create_dir(dir.join("sub")).unwrap();
    // The `\\?\` form with backslashes, as larp-hle builds long paths.
    let path = format!(r"\\?\{}\sub\file.txt", dir.display());
    let path_w = wide(&path);

    let create: CreateFileW = kernel.call("CreateFileW");
    // SAFETY: a NUL-terminated path and the Win32 argument shapes.
    let handle = unsafe {
        create(
            path_w.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            std::ptr::null(),
            CREATE_ALWAYS,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(write_all(&kernel, handle, b"verbatim"), 8);
    close(&kernel, handle);
    assert_eq!(
        std::fs::read(dir.join("sub").join("file.txt")).unwrap(),
        b"verbatim"
    );

    let attributes: GetFileAttributesW = kernel.call("GetFileAttributesW");
    // SAFETY: a NUL-terminated path.
    assert_ne!(
        unsafe { attributes(path_w.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );

    let full: GetFullPathNameW = kernel.call("GetFullPathNameW");
    // Absolute, with `.` and `..` to collapse (a relative path would race
    // the test that changes the process working directory).
    let messy = wide(&format!(r"{}\sub\..\sub\.\file.txt", dir.display()));
    let mut buffer = vec![0u16; 512];
    // SAFETY: a NUL-terminated path and a buffer of 512 units.
    let len = unsafe {
        full(
            messy.as_ptr(),
            512,
            buffer.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let absolute = String::from_utf16_lossy(&buffer[..len as usize]);
    assert_eq!(Path::new(&absolute), dir.join("sub").join("file.txt"));

    let delete: DeleteFileW = kernel.call("DeleteFileW");
    // SAFETY: a NUL-terminated path.
    assert_ne!(unsafe { delete(path_w.as_ptr()) }, 0);
}

#[test]
fn case_insensitive_open() {
    let kernel = Kernel::new();
    let dir = temp_dir("case");
    std::fs::write(dir.join("MixedCase.TXT"), b"case").unwrap();
    let lower = dir.join("mixedcase.txt");
    assert!(!lower.exists(), "POSIX itself is case-sensitive");

    let handle = open_file(&kernel, &lower, GENERIC_READ, OPEN_EXISTING);
    assert_ne!(handle, INVALID_HANDLE_VALUE);
    assert_eq!(read_all(&kernel, handle, 4), b"case");
    close(&kernel, handle);

    let attributes: GetFileAttributesW = kernel.call("GetFileAttributesW");
    let path_w = wide(&lower.to_string_lossy());
    // SAFETY: a NUL-terminated path.
    assert_ne!(
        unsafe { attributes(path_w.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );
}

#[test]
fn directories_and_attributes() {
    let kernel = Kernel::new();
    let dir = temp_dir("directories");
    let sub = dir.join("sub");
    let sub_w = wide(&sub.to_string_lossy());

    let create_dir: CreateDirectoryW = kernel.call("CreateDirectoryW");
    // SAFETY: a NUL-terminated path; no security descriptor.
    assert_ne!(unsafe { create_dir(sub_w.as_ptr(), std::ptr::null()) }, 0);
    let attributes: GetFileAttributesW = kernel.call("GetFileAttributesW");
    // SAFETY: a NUL-terminated path.
    let flags = unsafe { attributes(sub_w.as_ptr()) };
    assert_ne!(flags & 0x10, 0, "FILE_ATTRIBUTE_DIRECTORY");
    // SAFETY: as above.
    assert_eq!(unsafe { create_dir(sub_w.as_ptr(), std::ptr::null()) }, 0);
    // SAFETY: the thread's last error.
    assert_eq!(GetLastError(), ERROR_ALREADY_EXISTS);

    let remove_dir: RemoveDirectoryW = kernel.call("RemoveDirectoryW");
    // SAFETY: a NUL-terminated empty directory.
    assert_ne!(unsafe { remove_dir(sub_w.as_ptr()) }, 0);
    // SAFETY: a NUL-terminated path.
    assert_eq!(
        unsafe { attributes(sub_w.as_ptr()) },
        INVALID_FILE_ATTRIBUTES
    );

    let file = dir.join("attr.bin");
    std::fs::write(&file, b"x").unwrap();
    let file_w = wide(&file.to_string_lossy());
    let set_attributes: SetFileAttributesW = kernel.call("SetFileAttributesW");
    // SAFETY: a NUL-terminated path and a FILE_ATTRIBUTE_READONLY word.
    assert_ne!(unsafe { set_attributes(file_w.as_ptr(), 0x1) }, 0);
    // SAFETY: a NUL-terminated path.
    assert_ne!(unsafe { attributes(file_w.as_ptr()) } & 0x1, 0);
    // SAFETY: as above, back to normal.
    assert_ne!(unsafe { set_attributes(file_w.as_ptr(), 0x80) }, 0);
    // SAFETY: a NUL-terminated path.
    assert_eq!(unsafe { attributes(file_w.as_ptr()) } & 0x1, 0);
}

#[test]
fn crt_streams_and_descriptors() {
    let ucrt = module("ucrtbase.dll");
    let dir = temp_dir("crt");
    let path = dir.join("crt.bin");
    std::fs::write(&path, [1u8, 2, 3, 4, 5]).unwrap();
    let path_w = wide(&path.to_string_lossy());

    let wfopen: Wfopen = call(ucrt, "_wfopen");
    let mode = wide("rb");
    // SAFETY: NUL-terminated path and mode.
    let stream = unsafe { wfopen(path_w.as_ptr(), mode.as_ptr()) };
    assert!(!stream.is_null());
    let fread: Fread = call(ucrt, "fread");
    let mut buffer = [0u8; 5];
    // SAFETY: a stream from _wfopen and a 5-byte buffer.
    assert_eq!(unsafe { fread(buffer.as_mut_ptr(), 1, 5, stream) }, 5);
    assert_eq!(buffer, [1, 2, 3, 4, 5]);
    // SAFETY: as above; the stream is at its end.
    assert_eq!(unsafe { fread(buffer.as_mut_ptr(), 1, 5, stream) }, 0);
    let fclose: Fclose = call(ucrt, "fclose");
    // SAFETY: a stream from _wfopen, closed once.
    assert_eq!(unsafe { fclose(stream) }, 0);

    let wopen: Wopen = call(ucrt, "_wopen");
    // SAFETY: a NUL-terminated path, _O_RDONLY and no create mode.
    let descriptor = unsafe { wopen(path_w.as_ptr(), 0, 0) };
    assert!(descriptor >= 3, "descriptor {descriptor}");
    let read: CrtRead = call(ucrt, "_read");
    let mut buffer = [0u8; 3];
    // SAFETY: an open descriptor and a 3-byte buffer.
    assert_eq!(unsafe { read(descriptor, buffer.as_mut_ptr(), 3) }, 3);
    assert_eq!(buffer, [1, 2, 3]);
    let crt_close: CrtClose = call(ucrt, "_close");
    // SAFETY: an open descriptor, closed once.
    assert_eq!(unsafe { crt_close(descriptor) }, 0);

    // SAFETY: a handle from dlopen.
    FreeLibrary(ucrt);
}

#[test]
fn current_directory_and_disk_space() {
    let kernel = Kernel::new();
    let get_current: GetCurrentDirectoryW = kernel.call("GetCurrentDirectoryW");
    let set_current: SetCurrentDirectoryW = kernel.call("SetCurrentDirectoryW");

    // SAFETY: a null buffer asks for the length.
    let needed = unsafe { get_current(0, std::ptr::null_mut()) };
    assert!(needed > 1);
    let mut buffer = vec![0u16; needed as usize];
    // SAFETY: a buffer of the length just asked for.
    let len = unsafe { get_current(needed, buffer.as_mut_ptr()) };
    let original = PathBuf::from(String::from_utf16_lossy(&buffer[..len as usize]));

    let dir = std::fs::canonicalize(temp_dir("cwd")).unwrap();
    let dir_w = wide(&dir.to_string_lossy());
    // SAFETY: a NUL-terminated existing directory.
    assert_ne!(unsafe { set_current(dir_w.as_ptr()) }, 0);
    // The new directory can be longer than the old one: ask again.
    // SAFETY: a null buffer asks for the length.
    let needed = unsafe { get_current(0, std::ptr::null_mut()) };
    buffer.resize(needed as usize, 0);
    // SAFETY: a buffer of the length just asked for.
    let len = unsafe { get_current(needed, buffer.as_mut_ptr()) };
    assert_eq!(
        PathBuf::from(String::from_utf16_lossy(&buffer[..len as usize])),
        dir
    );

    let original_w = wide(&original.to_string_lossy());
    // SAFETY: put the process back where it was.
    unsafe { set_current(original_w.as_ptr()) };

    let free_space: GetDiskFreeSpaceExW = kernel.call("GetDiskFreeSpaceExW");
    let root = wide("/");
    let (mut available, mut total, mut free) = (0u64, 0u64, 0u64);
    // SAFETY: a NUL-terminated path and local out parameters.
    assert_ne!(
        unsafe { free_space(root.as_ptr(), &mut available, &mut total, &mut free) },
        0
    );
    assert!(total > 0);
    assert!(available <= total);
    let _ = free;
}

/// `OVERLAPPED` on x64: `Internal`, `InternalHigh`, then the offset's two
/// halves at byte 16 and the event at 24.
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset_low: u32,
    offset_high: u32,
    event: *mut c_void,
}

#[test]
fn overlapped_reads_name_their_offset_and_leave_the_pointer() {
    let kernel = Kernel::new();
    let path = temp_dir("overlapped").join("file.bin");
    std::fs::write(&path, b"header0000toc-data").unwrap();
    let handle = open_file(&kernel, &path, GENERIC_READ, OPEN_EXISTING);
    assert_ne!(handle, INVALID_HANDLE_VALUE);

    let read_file: ReadFile = kernel.call("ReadFile");

    // A plain read of the header moves the file pointer to 16.
    assert_eq!(read_all(&kernel, handle, 10), b"header0000");

    // An overlapped read at 0 must read at 0 even though the pointer is at
    // 16 (the title's fiDevice pages ask this way after its own header
    // read), and must leave the pointer at 16.
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset_low: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    let mut header = [0u8; 10];
    let mut read = 0u32;
    // SAFETY: a live handle, a buffer of that length, out-parameters, and a
    // live OVERLAPPED naming offset 0.
    let done = unsafe {
        read_file(
            handle,
            header.as_mut_ptr(),
            10,
            &mut read,
            &mut overlapped as *mut Overlapped as *mut c_void,
        )
    };
    assert_ne!(done, 0, "overlapped ReadFile failed: {}", GetLastError());
    assert_eq!(read, 10);
    assert_eq!(&header, b"header0000");
    assert_eq!(overlapped.internal_high, 10, "transferred count recorded");
    // The pointer did not move: the next plain read continues after it.
    assert_eq!(read_all(&kernel, handle, 8), b"toc-data");

    // An overlapped read from a non-zero offset is positional too.
    overlapped.offset_low = 6;
    let mut tail = [0u8; 4];
    // SAFETY: as above; offset 6 is inside the file.
    let done = unsafe {
        read_file(
            handle,
            tail.as_mut_ptr(),
            4,
            &mut read,
            &mut overlapped as *mut Overlapped as *mut c_void,
        )
    };
    assert_ne!(done, 0, "overlapped ReadFile failed: {}", GetLastError());
    assert_eq!(&tail, b"0000");
    // And the plain read still continues where it was (offset 18: EOF).
    assert!(read_all(&kernel, handle, 4).is_empty());

    close(&kernel, handle);
}

#[test]
fn a_duplicate_read_does_not_disturb_the_handles_position() {
    let kernel = Kernel::new();
    let path = temp_dir("duplicate").join("file.bin");
    let bytes: Vec<u8> = (0..64u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let handle = open_file(&kernel, &path, GENERIC_READ, OPEN_EXISTING);
    assert_ne!(handle, INVALID_HANDLE_VALUE);

    // DirectStorage's Linux path duplicates the facade's file and reads it
    // positionally (`pread`); a read at 40 must leave the handle's own
    // position at 0 for the title's next plain ReadFile.
    let mut duplicate = larp_winapi::sys::duplicate_file(handle).expect("a duplicate of the file");
    use std::os::unix::fs::FileExt;
    let mut tail = [0u8; 4];
    assert_eq!(duplicate.read_at(&mut tail, 40).unwrap(), 4);
    assert_eq!(&tail, &bytes[40..44]);

    assert_eq!(read_all(&kernel, handle, 4), bytes[0..4]);
    assert_eq!(read_all(&kernel, handle, 4), bytes[4..8]);
    close(&kernel, handle);
}
