//! `Win32::System::Memory` (the `windows-sys` face): virtual memory over
//! Linux's `mmap`, `mprotect` and `munmap`.
//!
//! The addresses are the process's own. `VirtualAlloc` reserves and commits
//! with `mmap` (or makes a reservation accessible with `mprotect`),
//! `VirtualFree` gives memory back with `munmap` or drops access with
//! `mprotect`, `VirtualProtect` changes a range's access, and `VirtualQuery`
//! answers from `/proc/self/maps`. The page size is Linux x86-64's 4 KiB.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE, SetLastError, TRUE,
};

/// A page access mask (`PAGE_*`).
pub type PAGE_PROTECTION_FLAGS = u32;
/// An allocation type (`MEM_*` passed to `VirtualAlloc`).
pub type VIRTUAL_ALLOCATION_TYPE = u32;
/// A free type (`MEM_*` passed to `VirtualFree`).
pub type VIRTUAL_FREE_TYPE = u32;
/// A mapping kind (`MEM_*` reported by `VirtualQuery`).
pub type PAGE_TYPE = u32;

pub const MEM_COMMIT: VIRTUAL_ALLOCATION_TYPE = 0x1000;
pub const MEM_RESERVE: VIRTUAL_ALLOCATION_TYPE = 0x2000;
pub const MEM_DECOMMIT: VIRTUAL_FREE_TYPE = 0x4000;
pub const MEM_RELEASE: VIRTUAL_FREE_TYPE = 0x8000;
pub const MEM_FREE: VIRTUAL_ALLOCATION_TYPE = 0x10000;
pub const MEM_PRIVATE: PAGE_TYPE = 0x20000;
pub const MEM_MAPPED: PAGE_TYPE = 0x40000;
pub const MEM_RESET: VIRTUAL_ALLOCATION_TYPE = 0x80000;
pub const MEM_IMAGE: PAGE_TYPE = 0x100_0000;

pub const PAGE_NOACCESS: PAGE_PROTECTION_FLAGS = 0x01;
pub const PAGE_READONLY: PAGE_PROTECTION_FLAGS = 0x02;
pub const PAGE_READWRITE: PAGE_PROTECTION_FLAGS = 0x04;
pub const PAGE_WRITECOPY: PAGE_PROTECTION_FLAGS = 0x08;
pub const PAGE_EXECUTE: PAGE_PROTECTION_FLAGS = 0x10;
pub const PAGE_EXECUTE_READ: PAGE_PROTECTION_FLAGS = 0x20;
pub const PAGE_EXECUTE_READWRITE: PAGE_PROTECTION_FLAGS = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: PAGE_PROTECTION_FLAGS = 0x80;
pub const PAGE_GUARD: PAGE_PROTECTION_FLAGS = 0x100;
pub const PAGE_NOCACHE: PAGE_PROTECTION_FLAGS = 0x200;
pub const PAGE_WRITECOMBINE: PAGE_PROTECTION_FLAGS = 0x400;

/// One page.
const PAGE: usize = 4096;

/// A region of the address space, as `VirtualQuery` reports it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut core::ffi::c_void,
    pub AllocationBase: *mut core::ffi::c_void,
    pub AllocationProtect: PAGE_PROTECTION_FLAGS,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: VIRTUAL_ALLOCATION_TYPE,
    pub Protect: PAGE_PROTECTION_FLAGS,
    pub Type: PAGE_TYPE,
}

impl Default for MEMORY_BASIC_INFORMATION {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is a valid value.
        unsafe { core::mem::zeroed() }
    }
}

/// The C library calls behind the memory API.
mod c {
    use core::ffi::{c_int, c_void};

    pub const PROT_NONE: c_int = 0;
    pub const PROT_READ: c_int = 1;
    pub const PROT_WRITE: c_int = 2;
    pub const PROT_EXEC: c_int = 4;

    pub const MAP_SHARED: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_FIXED: c_int = 0x10;
    pub const MAP_ANONYMOUS: c_int = 0x20;
    pub const MAP_FIXED_NOREPLACE: c_int = 0x10_0000;

    pub const MADV_DONTNEED: c_int = 4;

    pub const MAP_FAILED: *mut c_void = -1isize as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

/// Reservations made through [`VirtualAlloc`], so that [`VirtualFree`] with
/// `MEM_RELEASE` (whose size argument is 0 on Windows) knows what to unmap.
fn reservations() -> &'static std::sync::Mutex<Vec<(usize, usize)>> {
    static RESERVATIONS: std::sync::OnceLock<std::sync::Mutex<Vec<(usize, usize)>>> =
        std::sync::OnceLock::new();
    RESERVATIONS.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

fn round_up(value: usize, to: usize) -> Option<usize> {
    Some(value.checked_add(to - 1)? / to * to)
}

/// The Linux protection a Win32 page mask means (guard and cache bits have
/// no Linux equivalent and are ignored).
fn protection(flags: PAGE_PROTECTION_FLAGS) -> i32 {
    let base = flags & 0xFF;
    if base == PAGE_NOACCESS {
        c::PROT_NONE
    } else if base & PAGE_EXECUTE != 0 {
        let mut prot = c::PROT_EXEC;
        if base
            & (PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY)
            != 0
        {
            prot |= c::PROT_READ;
        }
        if base
            & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
            != 0
        {
            prot |= c::PROT_WRITE;
        }
        prot
    } else if base & (PAGE_READWRITE | PAGE_WRITECOPY) != 0 {
        c::PROT_READ | c::PROT_WRITE
    } else if base & PAGE_READONLY != 0 {
        c::PROT_READ
    } else {
        c::PROT_NONE
    }
}

/// The Win32 page mask a line of `/proc/self/maps` means.
fn page_mask(perms: &str, shared: bool) -> PAGE_PROTECTION_FLAGS {
    let read = perms.as_bytes().first() == Some(&b'r');
    let write = perms.as_bytes().get(1) == Some(&b'w');
    let execute = perms.as_bytes().get(2) == Some(&b'x');
    match (read, write, execute) {
        (false, _, _) => PAGE_NOACCESS,
        (true, true, true) => PAGE_EXECUTE_READWRITE,
        (true, false, true) => PAGE_EXECUTE_READ,
        (true, true, false) if shared => PAGE_READWRITE,
        (true, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
    }
}

/// One line of `/proc/self/maps`.
struct Mapping {
    start: usize,
    end: usize,
    protect: PAGE_PROTECTION_FLAGS,
    file: Option<String>,
}

fn mappings() -> Vec<Mapping> {
    let Ok(text) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(range) = fields.next() else { continue };
        let Some(perms) = fields.next() else { continue };
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        // offset, dev, inode, then the path.
        let _ = fields.next();
        let _ = fields.next();
        let _ = fields.next();
        let file = fields.next().map(str::to_owned);
        out.push(Mapping {
            start,
            end,
            protect: page_mask(perms, perms.as_bytes().get(3) == Some(&b's')),
            file,
        });
    }
    out
}

/// The mapping holding `address`.
fn mapping_at(address: usize) -> Option<Mapping> {
    mappings()
        .into_iter()
        .find(|mapping| mapping.start <= address && address < mapping.end)
}

/// Reserves or commits memory.
///
/// # Safety
/// The returned memory is the caller's to free.
pub unsafe fn VirtualAlloc(
    lpaddress: *const core::ffi::c_void,
    dwsize: usize,
    flallocationtype: VIRTUAL_ALLOCATION_TYPE,
    flprotect: PAGE_PROTECTION_FLAGS,
) -> *mut core::ffi::c_void {
    let Some(size) = round_up(dwsize.max(1), PAGE) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    let address = lpaddress as *mut core::ffi::c_void;
    if flallocationtype & MEM_RESET != 0 && !address.is_null() {
        // The contents are not needed: drop them in place, as Windows does.
        // SAFETY: the caller names memory it owns.
        unsafe { c::madvise(address, size, c::MADV_DONTNEED) };
        return address;
    }
    // A reservation alone is inaccessible until committed.
    let prot = if flallocationtype & MEM_COMMIT == 0 {
        c::PROT_NONE
    } else {
        protection(flprotect)
    };
    let done = if address.is_null() {
        // SAFETY: a fresh anonymous mapping, which the kernel places.
        unsafe {
            c::mmap(
                core::ptr::null_mut(),
                size,
                prot,
                c::MAP_PRIVATE | c::MAP_ANONYMOUS,
                -1,
                0,
            )
        }
    } else if flallocationtype & MEM_COMMIT != 0 && flallocationtype & MEM_RESERVE == 0 {
        // Committing inside a reservation of ours: give the range access.
        // SAFETY: the caller names a range it reserved.
        if unsafe { c::mprotect(address, size, prot) } == 0 {
            address
        } else {
            c::MAP_FAILED
        }
    } else {
        // Reserving at a named address: never over an existing mapping.
        // SAFETY: as above; MAP_FIXED_NOREPLACE refuses to clobber.
        unsafe {
            c::mmap(
                address,
                size,
                prot,
                c::MAP_PRIVATE | c::MAP_ANONYMOUS | c::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        }
    };
    if done == c::MAP_FAILED {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return core::ptr::null_mut();
    }
    // Only whole reservations are remembered: a commit inside one keeps
    // the reservation's entry for `VirtualFree(MEM_RELEASE)`.
    if lpaddress.is_null() || flallocationtype & MEM_RESERVE != 0 {
        reservations()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((done as usize, size));
    }
    done
}

/// Gives memory back (`MEM_RELEASE`) or drops its access (`MEM_DECOMMIT`).
///
/// # Safety
/// `lpaddress` must name memory the caller allocated.
pub unsafe fn VirtualFree(
    lpaddress: *mut core::ffi::c_void,
    dwsize: usize,
    dwfreetype: VIRTUAL_FREE_TYPE,
) -> BOOL {
    if dwfreetype & MEM_RELEASE != 0 {
        let mut reservations = reservations().lock().unwrap_or_else(|e| e.into_inner());
        let Some(index) = reservations
            .iter()
            .position(|&(base, _)| base == lpaddress as usize)
        else {
            SetLastError(ERROR_INVALID_PARAMETER);
            return FALSE;
        };
        let (base, size) = reservations.remove(index);
        // SAFETY: the range was mapped by VirtualAlloc and is not used after.
        if unsafe { c::munmap(base as *mut core::ffi::c_void, size) } == 0 {
            TRUE
        } else {
            FALSE
        }
    } else if dwfreetype & MEM_DECOMMIT != 0 {
        // The reservation stays; its pages are dropped and made inaccessible.
        // SAFETY: the caller names a range it reserved.
        unsafe {
            c::madvise(lpaddress, dwsize, c::MADV_DONTNEED);
            if c::mprotect(lpaddress, dwsize, c::PROT_NONE) == 0 {
                TRUE
            } else {
                FALSE
            }
        }
    } else {
        SetLastError(ERROR_INVALID_PARAMETER);
        FALSE
    }
}

/// Changes the access of a committed range, reporting the old one.
///
/// # Safety
/// `lpfloldprotect` must be a writable out pointer.
pub unsafe fn VirtualProtect(
    lpaddress: *const core::ffi::c_void,
    dwsize: usize,
    flnewprotect: PAGE_PROTECTION_FLAGS,
    lpfloldprotect: *mut PAGE_PROTECTION_FLAGS,
) -> BOOL {
    if lpfloldprotect.is_null() {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let old = mapping_at(lpaddress as usize).map_or(PAGE_NOACCESS, |mapping| mapping.protect);
    // SAFETY: the caller passed a writable out pointer (checked above).
    unsafe { *lpfloldprotect = old };
    // SAFETY: the caller names a range it owns.
    if unsafe {
        c::mprotect(
            lpaddress as *mut core::ffi::c_void,
            dwsize,
            protection(flnewprotect),
        )
    } == 0
    {
        TRUE
    } else {
        FALSE
    }
}

/// Describes the region holding `lpaddress`.
///
/// # Safety
/// `lpbuffer` must point to `dwlength` writable bytes.
pub unsafe fn VirtualQuery(
    lpaddress: *const core::ffi::c_void,
    lpbuffer: *mut MEMORY_BASIC_INFORMATION,
    dwlength: usize,
) -> usize {
    if lpbuffer.is_null() || dwlength < core::mem::size_of::<MEMORY_BASIC_INFORMATION>() {
        return 0;
    }
    let address = lpaddress as usize;
    let info = match mapping_at(address) {
        Some(mapping) => {
            // Inaccessible anonymous memory is a reservation (or a
            // decommitted range), as Windows reports it; anything with access
            // is committed.
            let reserved = mapping.protect == PAGE_NOACCESS && mapping.file.is_none();
            MEMORY_BASIC_INFORMATION {
                BaseAddress: mapping.start as *mut core::ffi::c_void,
                AllocationBase: mapping.start as *mut core::ffi::c_void,
                AllocationProtect: mapping.protect,
                PartitionId: 0,
                RegionSize: mapping.end - mapping.start,
                State: if reserved { MEM_RESERVE } else { MEM_COMMIT },
                Protect: mapping.protect,
                Type: match mapping.file {
                    None => MEM_PRIVATE,
                    Some(ref file) if file.ends_with(".so") || file.contains(".so.") => MEM_IMAGE,
                    Some(_) => MEM_MAPPED,
                },
            }
        }
        None => {
            // A hole: free up to the next mapping (or a page at least).
            let next = mappings()
                .into_iter()
                .map(|mapping| mapping.start)
                .filter(|&start| start > address)
                .min()
                .unwrap_or(address + PAGE);
            MEMORY_BASIC_INFORMATION {
                BaseAddress: (address / PAGE * PAGE) as *mut core::ffi::c_void,
                AllocationBase: core::ptr::null_mut(),
                AllocationProtect: 0,
                PartitionId: 0,
                RegionSize: next.saturating_sub(address / PAGE * PAGE).max(PAGE),
                State: MEM_FREE,
                Protect: PAGE_NOACCESS,
                Type: 0,
            }
        }
    };
    // SAFETY: the caller promised `dwlength` writable bytes (checked above).
    unsafe { lpbuffer.write(info) };
    core::mem::size_of::<MEMORY_BASIC_INFORMATION>()
}

/// Drops a range's contents, keeping its address (Linux: `madvise`).
///
/// # Safety
/// `virtualaddress` must name memory the caller owns.
pub unsafe fn DiscardVirtualMemory(virtualaddress: *mut core::ffi::c_void, size: usize) -> u32 {
    // SAFETY: the caller owns the range.
    if unsafe { c::madvise(virtualaddress, size, c::MADV_DONTNEED) } == 0 {
        0
    } else {
        crate::Win32::Foundation::GetLastError()
    }
}

/// The addresses written since the last reset, by a tracking mechanism
/// Linux has not got here: the call fails, as `GetWriteWatch` does when it
/// cannot track.
///
/// # Safety
/// The out pointers must be writable for the counts given.
pub unsafe fn GetWriteWatch(
    _dwflags: u32,
    _lpbaseaddress: *const core::ffi::c_void,
    _dwregionsize: usize,
    _lpaddresses: *mut *mut core::ffi::c_void,
    lpdwcount: *mut usize,
    _lpdwgranularity: *mut u32,
) -> u32 {
    if !lpdwcount.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *lpdwcount = 0 };
    }
    u32::MAX
}
