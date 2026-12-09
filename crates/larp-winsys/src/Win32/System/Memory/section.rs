//! Section objects: the shared memory behind `CreateFileMappingW`.
//!
//! A section is a sparse shared-memory file (`memfd_create` on Linux), so
//! `SEC_COMMIT` pages are zero from the start and `SEC_RESERVE` pages are
//! the file's untouched holes, written when first touched. A view is an
//! `mmap` of that file: every view of a section, and every new view after
//! an old one is gone, shows the same pages.
//!
//! Handles are entries of [`larp_winapi`]'s handle table (events, whose only
//! role here is to be a closeable kernel object), so `CloseHandle` releases
//! them like any other handle. The section itself is reference-counted
//! ([`Arc`]) and kept alive by the handle's registry entry and by every
//! mapped view; an entry whose handle was closed is dropped lazily, when a
//! section is next created or looked up, and the section with it once no
//! view holds it.

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use super::SEC_RESERVE;
use crate::Win32::Foundation::{
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS, HANDLE,
    INVALID_HANDLE_VALUE, PCWSTR, WAIT_FAILED, set_last_error,
};

/// `CreateFileMappingW` of a name that is already open.
const ERROR_ALREADY_EXISTS: u32 = 183;

/// A file mapping object: a sparse shared-memory file of `size` bytes.
pub struct Section {
    fd: i32,
    size: usize,
    /// `SEC_RESERVE`: pages are uncommitted until first touched.
    reserve: bool,
}

impl Section {
    /// The file descriptor views are mapped from.
    pub fn fd(&self) -> i32 {
        self.fd
    }

    /// The section's size in bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Whether its pages start reserved (`SEC_RESERVE`).
    pub fn reserve(&self) -> bool {
        self.reserve
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our descriptor, closed once (the field is not used after).
        unsafe { libc::close(self.fd) };
    }
}

/// A sparse shared-memory file of `size` bytes, or `None`.
fn backing(size: usize) -> Option<i32> {
    #[cfg(target_os = "linux")]
    // SAFETY: plain syscalls on a fresh descriptor.
    unsafe {
        let fd = libc::memfd_create(c"larp-section".as_ptr(), libc::MFD_CLOEXEC);
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, size as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        Some(fd)
    }
    #[cfg(not(target_os = "linux"))]
    // SAFETY: plain syscalls on a fresh descriptor.
    unsafe {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let name = std::ffi::CString::new(format!(
            "/larp-section-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
        .ok()?;
        let fd = libc::shm_open(
            name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
            0o600,
        );
        if fd < 0 {
            return None;
        }
        libc::shm_unlink(name.as_ptr());
        if libc::ftruncate(fd, size as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        Some(fd)
    }
}

/// The sections behind open handles, and the named ones.
struct Registry {
    /// One entry per open handle.
    by_handle: HashMap<usize, Arc<Section>>,
    /// Named sections, shared by every open of the name. Weak: the section
    /// goes when its last handle and view do.
    by_name: HashMap<Vec<u16>, Weak<Section>>,
}

fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        Mutex::new(Registry {
            by_handle: HashMap::new(),
            by_name: HashMap::new(),
        })
    })
}

fn lock_registry() -> MutexGuard<'static, Registry> {
    registry().lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a handle is still open. Section handles are event handles of
/// [`larp_winapi`]'s table; a closed one is gone from it, and waiting on it
/// fails.
fn handle_open(handle: usize) -> bool {
    // SAFETY: a handle value; the call only reads the table.
    unsafe { crate::Win32::System::Threading::WaitForSingleObject(handle as HANDLE, 0) != WAIT_FAILED }
}

/// Makes a section of `size` bytes.
fn make_section(size: usize, protect: u32) -> Option<Arc<Section>> {
    Some(Arc::new(Section {
        fd: backing(size)?,
        size,
        reserve: protect & SEC_RESERVE != 0,
    }))
}

/// A new handle for a section: an event of [`larp_winapi`]'s table (see the
/// module comment), or null.
fn new_handle() -> HANDLE {
    // SAFETY: an unnamed, manual-reset event, initially unsignalled; the
    // name is null.
    unsafe {
        crate::Win32::System::Threading::CreateEventW(
            core::ptr::null(),
            crate::Win32::Foundation::TRUE,
            crate::Win32::Foundation::FALSE,
            core::ptr::null(),
        )
    }
}

/// Drops the entries of closed handles (and the dead named sections with
/// them). Called when a section is made, so the registry stays bounded by
/// the handles open.
fn purge(registry: &mut Registry) {
    let dead: Vec<usize> = registry
        .by_handle
        .keys()
        .copied()
        .filter(|&handle| !handle_open(handle))
        .collect();
    for handle in dead {
        registry.by_handle.remove(&handle);
    }
    registry
        .by_name
        .retain(|_, section| section.strong_count() > 0);
}

/// A NUL-terminated wide name, or `None` for a null pointer.
fn wide_name(name: PCWSTR) -> Option<Vec<u16>> {
    if name.is_null() {
        return None;
    }
    let mut len = 0;
    while unsafe { *name.add(len) } != 0 {
        len += 1;
        if len > 32_768 {
            break;
        }
    }
    Some(unsafe { core::slice::from_raw_parts(name, len) }.to_vec())
}

/// `CreateFileMappingW`: a pagefile-backed section of the given size, or
/// the named one already there, and its handle.
///
/// # Safety
/// As Win32: the handle and attributes must be valid, `name` a
/// NUL-terminated wide string or null.
pub unsafe fn create(
    hfile: HANDLE,
    _attributes: *const c_void,
    protect: u32,
    high: u32,
    low: u32,
    name: PCWSTR,
) -> HANDLE {
    if hfile != INVALID_HANDLE_VALUE {
        // A section of a real file would need the file's descriptor from
        // the storage layer; only pagefile-backed sections are made here.
        set_last_error(ERROR_INVALID_HANDLE);
        return core::ptr::null_mut();
    }
    let size = ((high as u64) << 32 | low as u64) as usize;
    if size == 0 || protect & 0xFF == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let name = wide_name(name);
    let mut registry = lock_registry();
    purge(&mut registry);
    let mut existing = false;
    let section = match &name {
        Some(name) => match registry.by_name.get(name).and_then(Weak::upgrade) {
            Some(section) => {
                existing = true;
                section
            }
            None => {
                let Some(section) = make_section(size, protect) else {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return core::ptr::null_mut();
                };
                registry.by_name.insert(name.clone(), Arc::downgrade(&section));
                section
            }
        },
        None => {
            let Some(section) = make_section(size, protect) else {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return core::ptr::null_mut();
            };
            section
        }
    };
    let handle = new_handle();
    if handle.is_null() {
        return handle;
    }
    registry.by_handle.insert(handle as usize, section);
    set_last_error(if existing {
        ERROR_ALREADY_EXISTS
    } else {
        ERROR_SUCCESS
    });
    handle
}

/// The section an open handle names.
pub fn lookup(handle: HANDLE) -> Option<Arc<Section>> {
    if handle.is_null() {
        return None;
    }
    let mut registry = lock_registry();
    let key = handle as usize;
    match registry.by_handle.get(&key).cloned() {
        Some(section) if handle_open(key) => Some(section),
        Some(_) => {
            // Closed since it was registered: forget it.
            registry.by_handle.remove(&key);
            None
        }
        None => None,
    }
}

