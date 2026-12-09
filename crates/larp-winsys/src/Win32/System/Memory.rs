//! `Win32::System::Memory`: virtual memory over `mmap`/`mprotect`/`munmap`.
//!
//! `VirtualAlloc`, `VirtualFree`, `VirtualProtect` and `VirtualQuery` are
//! real on Linux. A small region table (base address -> reserved range and
//! its committed spans) lets `VirtualFree` find the mapping `VirtualAlloc`
//! made, keeps each page's state and protection for `VirtualQuery`, and
//! makes decommit/protect work on parts of a reservation.
//!
//! `VirtualQuery` and `VirtualProtect` also serve memory this crate did
//! not map (the title's views, shared libraries): they fall back to
//! `/proc/self/maps`, as Windows' calls work on any of the process's pages.

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS, FALSE, TRUE, set_last_error,
};

mod section;
use section::Section;

pub type PAGE_PROTECTION_FLAGS = u32;
pub type VIRTUAL_ALLOCATION_TYPE = u32;
pub type VIRTUAL_FREE_TYPE = u32;
pub type PAGE_TYPE = u32;

pub const MEM_COMMIT: VIRTUAL_ALLOCATION_TYPE = 0x1000;
pub const MEM_RESERVE: VIRTUAL_ALLOCATION_TYPE = 0x2000;
pub const MEM_DECOMMIT: VIRTUAL_FREE_TYPE = 0x4000;
pub const MEM_RELEASE: VIRTUAL_FREE_TYPE = 0x8000;
pub const MEM_FREE: VIRTUAL_ALLOCATION_TYPE = 0x10000;
pub const MEM_PRIVATE: PAGE_TYPE = 0x20000;
pub const MEM_MAPPED: PAGE_TYPE = 0x40000;
pub const MEM_IMAGE: PAGE_TYPE = 0x1000000;
pub const MEM_RESET: VIRTUAL_ALLOCATION_TYPE = 0x80000;
pub const MEM_RESET_UNDO: VIRTUAL_ALLOCATION_TYPE = 0x1000000;
pub const MEM_TOP_DOWN: VIRTUAL_ALLOCATION_TYPE = 0x100000;
pub const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = 0x200000;
pub const MEM_LARGE_PAGES: VIRTUAL_ALLOCATION_TYPE = 0x2000_0000;
pub const MEM_PHYSICAL: VIRTUAL_ALLOCATION_TYPE = 0x400000;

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

/// Reset the write-watch bits after reading them (`GetWriteWatch`).
pub const WRITE_WATCH_FLAG_RESET: u32 = 0x1;

/// What a range of address space is.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut c_void,
    pub AllocationBase: *mut c_void,
    pub AllocationProtect: PAGE_PROTECTION_FLAGS,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: VIRTUAL_ALLOCATION_TYPE,
    pub Protect: PAGE_PROTECTION_FLAGS,
    pub Type: PAGE_TYPE,
}

impl Default for MEMORY_BASIC_INFORMATION {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// One span of a reservation with a state and protection.
#[derive(Clone, Copy, Debug)]
struct Span {
    offset: usize,
    len: usize,
    state: u32,
    protect: u32,
}

/// What a reservation's address range is.
enum Backing {
    /// Address space of `VirtualAlloc`'s own.
    Private,
    /// `MEM_RESERVE_PLACEHOLDER`: address space a view can replace, that can
    /// be split and joined.
    Placeholder,
    /// A mapped view of a section. The section is held while the view is
    /// mapped, so its file stays open for the mapping's lifetime.
    View(#[allow(dead_code)] Arc<Section>),
}

/// A reservation made by `VirtualAlloc` or a view mapped by
/// `MapViewOfFile3`.
struct Region {
    base: usize,
    size: usize,
    allocation_protect: u32,
    spans: Vec<Span>,
    backing: Backing,
}

fn region(
    base: usize,
    size: usize,
    allocation_protect: u32,
    backing: Backing,
    state: u32,
    protect: u32,
) -> Region {
    Region {
        base,
        size,
        allocation_protect,
        spans: vec![Span {
            offset: 0,
            len: size,
            state,
            protect,
        }],
        backing,
    }
}

/// A placeholder: reserved address space, no pages, no backing.
fn placeholder(base: usize, size: usize) -> Region {
    region(
        base,
        size,
        PAGE_NOACCESS,
        Backing::Placeholder,
        MEM_RESERVE,
        PAGE_NOACCESS,
    )
}

/// A mapped view of `section`.
fn view(base: usize, size: usize, section: &Arc<Section>, protect: u32) -> Region {
    let state = if section.reserve() {
        MEM_RESERVE
    } else {
        MEM_COMMIT
    };
    region(
        base,
        size,
        protect,
        Backing::View(section.clone()),
        state,
        protect,
    )
}

fn regions() -> &'static Mutex<BTreeMap<usize, Region>> {
    static REGIONS: OnceLock<Mutex<BTreeMap<usize, Region>>> = OnceLock::new();
    REGIONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn lock_regions() -> MutexGuard<'static, BTreeMap<usize, Region>> {
    regions().lock().unwrap_or_else(|e| e.into_inner())
}

/// The host page size.
pub(crate) fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if size > 0 { size as usize } else { 4096 }
    })
}

fn round_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

fn region_at(table: &BTreeMap<usize, Region>, at: usize) -> Option<(usize, &Region)> {
    let (&base, region) = table.range(..=at).next_back()?;
    (at < base + region.size).then_some((base, region))
}

fn region_at_mut(table: &mut BTreeMap<usize, Region>, at: usize) -> Option<usize> {
    let (&base, region) = table.range(..=at).next_back()?;
    (at < base + region.size).then_some(base)
}

fn span_at(region: &Region, at: usize) -> Span {
    let offset = at - region.base;
    region
        .spans
        .iter()
        .find(|span| offset >= span.offset && offset < span.offset + span.len)
        .copied()
        .unwrap_or(Span {
            offset,
            len: region.size - offset,
            state: MEM_RESERVE,
            protect: PAGE_NOACCESS,
        })
}

/// Records `[offset, offset + len)` as `state`/`protect`, splitting and
/// merging spans so the region stays a sorted, non-overlapping cover.
fn apply_span(region: &mut Region, offset: usize, len: usize, state: u32, protect: u32) {
    let end = offset + len;
    let mut spans = Vec::with_capacity(region.spans.len() + 2);
    for span in &region.spans {
        let (start, stop) = (span.offset, span.offset + span.len);
        if stop <= offset || start >= end {
            spans.push(*span);
        } else {
            if start < offset {
                spans.push(Span {
                    offset: start,
                    len: offset - start,
                    ..*span
                });
            }
            if stop > end {
                spans.push(Span {
                    offset: end,
                    len: stop - end,
                    ..*span
                });
            }
        }
    }
    spans.push(Span {
        offset,
        len,
        state,
        protect,
    });
    spans.sort_by_key(|span| span.offset);
    let mut merged: Vec<Span> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut()
            && last.offset + last.len == span.offset
            && last.state == span.state
            && last.protect == span.protect
        {
            last.len += span.len;
            continue;
        }
        merged.push(span);
    }
    region.spans = merged;
}

/// A line of `/proc/self/maps`.
#[derive(Clone, Copy, Debug)]
struct Mapping {
    start: usize,
    end: usize,
    protect: u32,
    kind: u32,
}

fn mappings() -> Vec<Mapping> {
    let Ok(text) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        let path = fields.nth(3).unwrap_or("");
        let kind = if path.is_empty() || path.starts_with('[') {
            MEM_PRIVATE
        } else {
            MEM_MAPPED
        };
        out.push(Mapping {
            start,
            end,
            protect: protect_of(perms),
            kind,
        });
    }
    out
}

fn protect_of(perms: &str) -> u32 {
    let bytes = perms.as_bytes();
    let read = bytes.first() == Some(&b'r');
    let write = bytes.get(1) == Some(&b'w');
    let execute = bytes.get(2) == Some(&b'x');
    match (read, write, execute) {
        (false, false, false) => PAGE_NOACCESS,
        (true, false, false) => PAGE_READONLY,
        (true, true, false) => PAGE_READWRITE,
        (false, false, true) => PAGE_EXECUTE,
        (true, false, true) => PAGE_EXECUTE_READ,
        (true, true, true) => PAGE_EXECUTE_READWRITE,
        _ => PAGE_READWRITE,
    }
}

fn mapping_at(at: usize) -> Option<Mapping> {
    mappings().into_iter().find(|m| at >= m.start && at < m.end)
}

fn next_mapping_start(at: usize) -> Option<usize> {
    mappings()
        .into_iter()
        .filter(|m| m.start > at)
        .map(|m| m.start)
        .min()
}

fn to_mmap_prot(protect: u32) -> i32 {
    match protect & 0xFF {
        PAGE_NOACCESS => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => libc::PROT_EXEC | libc::PROT_READ,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_EXEC | libc::PROT_READ | libc::PROT_WRITE
        }
        _ => libc::PROT_NONE,
    }
}

/// Maps `size` bytes at exactly `at`, or fails.
fn map_at(at: usize, size: usize, prot: i32) -> Option<*mut c_void> {
    #[cfg(target_os = "linux")]
    {
        let mapped = unsafe {
            libc::mmap(
                at as *mut c_void,
                size,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped as usize != at {
            if mapped != libc::MAP_FAILED {
                unsafe { libc::munmap(mapped, size) };
            }
            return None;
        }
        Some(mapped)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mapped = unsafe {
            libc::mmap(
                at as *mut c_void,
                size,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped as usize != at {
            if mapped != libc::MAP_FAILED {
                unsafe { libc::munmap(mapped, size) };
            }
            return None;
        }
        Some(mapped)
    }
}

fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
    let page = page_size();
    let aligned = at & !(page - 1);
    {
        let table = lock_regions();
        if let Some((_base, region)) = region_at(&table, at) {
            // Windows reports the page-run with one state/protection: its
            // base is the span's start inside the reservation, and its size
            // the span's, not the whole reservation's (a caller walking the
            // range must be able to stop at the committed runs).
            let span = span_at(region, at);
            let kind = match &region.backing {
                Backing::View(_) => MEM_MAPPED,
                Backing::Private | Backing::Placeholder => MEM_PRIVATE,
            };
            return MEMORY_BASIC_INFORMATION {
                BaseAddress: (region.base + span.offset) as *mut c_void,
                AllocationBase: region.base as *mut c_void,
                AllocationProtect: region.allocation_protect,
                PartitionId: 0,
                RegionSize: span.len,
                State: span.state,
                Protect: span.protect,
                Type: kind,
            };
        }
    }
    if let Some(mapping) = mapping_at(at) {
        return MEMORY_BASIC_INFORMATION {
            BaseAddress: mapping.start as *mut c_void,
            AllocationBase: mapping.start as *mut c_void,
            AllocationProtect: mapping.protect,
            PartitionId: 0,
            RegionSize: mapping.end - mapping.start,
            State: MEM_COMMIT,
            Protect: mapping.protect,
            Type: mapping.kind,
        };
    }
    let end = next_mapping_start(at)
        .unwrap_or(aligned + 64 * 1024)
        .max(aligned + page);
    MEMORY_BASIC_INFORMATION {
        BaseAddress: aligned as *mut c_void,
        AllocationBase: core::ptr::null_mut(),
        AllocationProtect: 0,
        PartitionId: 0,
        RegionSize: end - aligned,
        State: MEM_FREE,
        Protect: PAGE_NOACCESS,
        Type: 0,
    }
}

/// Reserves, commits, or does both, anywhere or at a given address.
///
/// Real on Linux: `MEM_RESERVE` is an anonymous `PROT_NONE` mapping,
/// `MEM_COMMIT` an `mprotect` of the reserved range, `MEM_RESET` an
/// `madvise(MADV_DONTNEED)`. Fixed addresses use `MAP_FIXED_NOREPLACE`.
///
/// # Safety
/// As Win32: if `lpaddress` is non-null it must be a free page-aligned
/// range or a range this process reserved.
pub unsafe fn VirtualAlloc(
    lpaddress: *const c_void,
    dwsize: usize,
    flallocationtype: VIRTUAL_ALLOCATION_TYPE,
    flprotect: PAGE_PROTECTION_FLAGS,
) -> *mut c_void {
    let page = page_size();
    if dwsize == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let size = round_up(dwsize, page);
    let placeholder = flallocationtype & MEM_RESERVE_PLACEHOLDER != 0;
    if placeholder && (flallocationtype & MEM_RESERVE == 0 || flallocationtype & MEM_COMMIT != 0) {
        // A placeholder is reserved address space only.
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }

    if flallocationtype & MEM_RESET != 0 {
        // Discard the contents but keep the address committed.
        if lpaddress.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return core::ptr::null_mut();
        }
        unsafe { libc::madvise(lpaddress as *mut c_void, size, libc::MADV_DONTNEED) };
        return lpaddress as *mut c_void;
    }

    let commit = flallocationtype & MEM_COMMIT != 0;
    let reserve = flallocationtype & MEM_RESERVE != 0;

    if !lpaddress.is_null() {
        let at = lpaddress as usize;
        if !at.is_multiple_of(page) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return core::ptr::null_mut();
        }
        // Committing inside a reservation of ours; a `MEM_RESERVE` at a
        // fixed address always asks for a fresh region (and must fail if
        // the range is taken, not commit inside whatever is there).
        if commit && !reserve {
            let mut table = lock_regions();
            if let Some(base) = region_at_mut(&mut table, at) {
                let region = table.get_mut(&base).expect("just looked up");
                if matches!(region.backing, Backing::Placeholder) {
                    // Placeholder pages are committed by mapping a view over
                    // them, never directly.
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return core::ptr::null_mut();
                }
                if at + size > region.base + region.size {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return core::ptr::null_mut();
                }
                if unsafe { libc::mprotect(at as *mut c_void, size, to_mmap_prot(flprotect)) } != 0
                {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return core::ptr::null_mut();
                }
                apply_span(region, at - base, size, MEM_COMMIT, flprotect);
                drop(table);
                return at as *mut c_void;
            }
            if !reserve {
                set_last_error(ERROR_INVALID_ADDRESS);
                return core::ptr::null_mut();
            }
        }
        // A fresh reservation at a fixed address.
        let protect = if commit {
            to_mmap_prot(flprotect)
        } else {
            libc::PROT_NONE
        };
        let Some(mapped) = map_at(at, size, protect) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return core::ptr::null_mut();
        };
        {
            let mut table = lock_regions();
            table.insert(
                at,
                region(
                    at,
                    size,
                    flprotect,
                    if placeholder {
                        Backing::Placeholder
                    } else {
                        Backing::Private
                    },
                    if commit { MEM_COMMIT } else { MEM_RESERVE },
                    flprotect,
                ),
            );
        }
        return mapped;
    }

    if !reserve {
        // A commit with no reservation to commit.
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    let protect = if commit {
        to_mmap_prot(flprotect)
    } else {
        libc::PROT_NONE
    };
    let mapped = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            size,
            protect,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if mapped == libc::MAP_FAILED {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return core::ptr::null_mut();
    }
    let base = mapped as usize;
    {
        let mut table = lock_regions();
        table.insert(
            base,
            region(
                base,
                size,
                flprotect,
                if placeholder {
                    Backing::Placeholder
                } else {
                    Backing::Private
                },
                if commit { MEM_COMMIT } else { MEM_RESERVE },
                flprotect,
            ),
        );
    }
    mapped
}

/// Releases a reservation (`MEM_RELEASE`, size 0) or decommits part of
/// one (`MEM_DECOMMIT`), returning the pages to `PROT_NONE`.
///
/// # Safety
/// As Win32: `lpaddress` must be a range this process reserved.
pub unsafe fn VirtualFree(
    lpaddress: *mut c_void,
    dwsize: usize,
    dwfreetype: VIRTUAL_FREE_TYPE,
) -> BOOL {
    if lpaddress.is_null() {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    }
    let at = lpaddress as usize;

    if dwfreetype & MEM_RELEASE != 0 {
        // Placeholders are released with a size, and a say in what is kept.
        if dwfreetype & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) != 0 {
            return unsafe { free_placeholder(at, dwsize, dwfreetype) };
        }
        if dwsize != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return FALSE;
        }
        let mut table = lock_regions();
        let Some(region) = table.remove(&at) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        };
        if matches!(region.backing, Backing::View(_)) {
            // A view goes with UnmapViewOfFile2, not VirtualFree.
            table.insert(at, region);
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        drop(table);
        if unsafe { libc::munmap(at as *mut c_void, region.size) } != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        return TRUE;
    }

    if dwfreetype & MEM_DECOMMIT != 0 {
        let page = page_size();
        let mut table = lock_regions();
        let Some(base) = region_at_mut(&mut table, at) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        };
        let region = table.get_mut(&base).expect("just looked up");
        if matches!(region.backing, Backing::Placeholder) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        let size = if dwsize == 0 {
            region.base + region.size - at
        } else {
            round_up(dwsize, page)
        };
        if size == 0 || at + size > region.base + region.size {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        if unsafe { libc::mprotect(at as *mut c_void, size, libc::PROT_NONE) } != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        apply_span(region, at - base, size, MEM_RESERVE, PAGE_NOACCESS);
        return TRUE;
    }

    if dwfreetype & MEM_RESET != 0 {
        unsafe { libc::madvise(at as *mut c_void, dwsize, libc::MADV_DONTNEED) };
        return TRUE;
    }

    set_last_error(ERROR_INVALID_PARAMETER);
    FALSE
}

/// `VirtualFree` of a placeholder with a size:
///
/// - `MEM_PRESERVE_PLACEHOLDER`: split `[at, at + size)` out of the
///   placeholder holding it; every part stays a placeholder, each its own
///   allocation. No address space changes.
/// - `MEM_COALESCE_PLACEHOLDERS`: join the adjacent placeholders covering
///   exactly `[at, at + size)` into one.
unsafe fn free_placeholder(at: usize, dwsize: usize, flags: u32) -> BOOL {
    let page = page_size();
    if dwsize == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let size = round_up(dwsize, page);
    let preserve = flags & MEM_PRESERVE_PLACEHOLDER != 0;
    let coalesce = flags & MEM_COALESCE_PLACEHOLDERS != 0;
    if preserve == coalesce {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let mut table = lock_regions();
    if preserve {
        let Some((base, _)) = region_at(&table, at) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        };
        let Some(region) = table.remove(&base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        };
        let end = region.base + region.size;
        let fits = at
            .checked_add(size)
            .is_some_and(|past| at >= region.base && past <= end);
        if !matches!(region.backing, Backing::Placeholder) || !fits {
            table.insert(base, region);
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        if region.base < at {
            table.insert(region.base, placeholder(region.base, at - region.base));
        }
        table.insert(at, placeholder(at, size));
        if at + size < end {
            table.insert(at + size, placeholder(at + size, end - (at + size)));
        }
        return TRUE;
    }
    // Coalesce: the range must be exactly tiled by adjacent placeholders.
    let Some(end) = at.checked_add(size) else {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    };
    let mut covered = at;
    let mut starts = Vec::new();
    while covered < end {
        match table.range(..=covered).next_back() {
            Some((&base, region))
                if base == covered
                    && matches!(region.backing, Backing::Placeholder)
                    && base + region.size <= end =>
            {
                starts.push(base);
                covered = base + region.size;
            }
            _ => {
                set_last_error(ERROR_INVALID_ADDRESS);
                return FALSE;
            }
        }
    }
    for start in starts {
        table.remove(&start);
    }
    table.insert(at, placeholder(at, size));
    TRUE
}

/// Changes the protection of committed pages.
///
/// Works on any mapping of the process, ours or not: the old protection is
/// read from the region table or `/proc/self/maps`.
///
/// # Safety
/// As Win32: `lpaddress` must name mapped pages and `lpfloldprotect` must
/// be writable.
pub unsafe fn VirtualProtect(
    lpaddress: *const c_void,
    dwsize: usize,
    flnewprotect: PAGE_PROTECTION_FLAGS,
    lpfloldprotect: *mut PAGE_PROTECTION_FLAGS,
) -> BOOL {
    if lpaddress.is_null() || dwsize == 0 || lpfloldprotect.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let page = page_size();
    let start = (lpaddress as usize) & !(page - 1);
    let size = round_up(lpaddress as usize + dwsize - start, page);

    let (old, old_state) = {
        let table = lock_regions();
        if let Some((_base, region)) = region_at(&table, lpaddress as usize) {
            let span = span_at(region, lpaddress as usize);
            (span.protect, span.state)
        } else {
            match mapping_at(lpaddress as usize) {
                Some(mapping) => (mapping.protect, MEM_COMMIT),
                None => {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                }
            }
        }
    };

    if unsafe { libc::mprotect(start as *mut c_void, size, to_mmap_prot(flnewprotect)) } != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    unsafe { lpfloldprotect.write(old) };

    let mut table = lock_regions();
    if let Some(base) = region_at_mut(&mut table, lpaddress as usize) {
        let region = table.get_mut(&base).expect("just looked up");
        let offset = start.max(region.base) - region.base;
        let end = (start + size).min(region.base + region.size);
        if end > offset {
            apply_span(region, offset, end - offset, old_state, flnewprotect);
        }
    }
    TRUE
}

/// Fills `lpbuffer` with what is at `lpaddress`.
///
/// Real on Linux for this crate's reservations and, through
/// `/proc/self/maps`, for every other mapping; free address space is
/// reported as `MEM_FREE` up to the next mapping.
///
/// # Safety
/// As Win32: `lpbuffer` must be writable for `dwlength` bytes.
pub unsafe fn VirtualQuery(
    lpaddress: *const c_void,
    lpbuffer: *mut MEMORY_BASIC_INFORMATION,
    dwlength: usize,
) -> usize {
    if lpbuffer.is_null() || dwlength < core::mem::size_of::<MEMORY_BASIC_INFORMATION>() {
        return 0;
    }
    let info = query(lpaddress as usize);
    unsafe { lpbuffer.write(info) };
    core::mem::size_of::<MEMORY_BASIC_INFORMATION>()
}

/// Asks which pages have been written since the last call.
///
/// Stubbed: Linux has no write-watch equivalent used here (soft-dirty bits
/// would be the way). Writes count 0 and the page size, returns
/// `(u32)-1` (failure). Documented TODO: `madvise`/`/proc/self/pagemap`
/// soft-dirty tracking.
///
/// # Safety
/// As Win32: the out pointers must be writable.
pub unsafe fn GetWriteWatch(
    dwflags: u32,
    lpbaseaddress: *const c_void,
    dwregionsize: usize,
    lpaddresses: *mut *mut c_void,
    lpdwcount: *mut usize,
    lpdwgranularity: *mut u32,
) -> u32 {
    let _ = (dwflags, lpbaseaddress, dwregionsize, lpaddresses);
    if !lpdwcount.is_null() {
        unsafe { lpdwcount.write(0) };
    }
    if !lpdwgranularity.is_null() {
        unsafe { lpdwgranularity.write(page_size() as u32) };
    }
    u32::MAX
}

/// Discards a range's contents (it reads as zero afterwards), keeping it
/// committed.
///
/// Real on Linux via `madvise(MADV_DONTNEED)`; returns the Win32 error
/// code (`0` on success).
///
/// # Safety
/// As Win32: `virtualaddress` must name committed pages.
pub unsafe fn DiscardVirtualMemory(virtualaddress: *mut c_void, size: usize) -> u32 {
    if virtualaddress.is_null() || size == 0 {
        return ERROR_INVALID_PARAMETER;
    }
    let page = page_size();
    let at = virtualaddress as usize & !(page - 1);
    let end = round_up(virtualaddress as usize + size, page);
    if unsafe { libc::madvise(at as *mut c_void, end - at, libc::MADV_DONTNEED) } == 0 {
        ERROR_SUCCESS
    } else {
        ERROR_INVALID_PARAMETER
    }
}

/// With `MEM_RELEASE` of `VirtualFree`: keep a placeholder behind.
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
/// With `MEM_RELEASE` of `VirtualFree`: join placeholders lying side by side.
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
/// A reservation that a view can replace (`MapViewOfFile3`).
pub const MEM_REPLACE_PLACEHOLDER: VIRTUAL_ALLOCATION_TYPE = 0x4000;
/// A reservation that can be split and have views mapped into it.
pub const MEM_RESERVE_PLACEHOLDER: VIRTUAL_ALLOCATION_TYPE = 0x40000;

/// A file mapping's pages are committed up front.
pub const SEC_COMMIT: PAGE_PROTECTION_FLAGS = 0x0800_0000;
/// A file mapping's pages are reserved, committed on demand.
pub const SEC_RESERVE: PAGE_PROTECTION_FLAGS = 0x0400_0000;

/// A `MEM_EXTENDED_PARAMETER`'s kind.
pub type MEM_EXTENDED_PARAMETER_TYPE = i32;
/// The parameter is a `*mut MEM_ADDRESS_REQUIREMENTS`.
pub const MemExtendedParameterAddressRequirements: MEM_EXTENDED_PARAMETER_TYPE = 1;

/// What address the allocation wants.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_ADDRESS_REQUIREMENTS {
    pub LowestStartingAddress: *mut c_void,
    pub HighestEndingAddress: *mut c_void,
    pub Alignment: usize,
}

impl Default for MEM_ADDRESS_REQUIREMENTS {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// An extra argument to `VirtualAlloc2`/`MapViewOfFile3`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_EXTENDED_PARAMETER {
    pub Anonymous1: MEM_EXTENDED_PARAMETER_0,
    pub Anonymous2: MEM_EXTENDED_PARAMETER_1,
}

impl Default for MEM_EXTENDED_PARAMETER {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// The parameter's kind and flags, packed as Win32 packs them.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MEM_EXTENDED_PARAMETER_0 {
    pub _bitfield: u64,
}

/// The parameter's value.
#[repr(C)]
#[derive(Clone, Copy)]
pub union MEM_EXTENDED_PARAMETER_1 {
    pub ULong64: u64,
    pub Pointer: *mut c_void,
    pub Size: usize,
    pub Handle: crate::Win32::Foundation::HANDLE,
    pub ULong: u32,
}

impl Default for MEM_EXTENDED_PARAMETER_1 {
    fn default() -> Self {
        // SAFETY: the union is all plain data.
        unsafe { core::mem::zeroed() }
    }
}

/// A mapped view, as `MapViewOfFile3` returns it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MEMORY_MAPPED_VIEW_ADDRESS {
    pub Value: *mut c_void,
}

/// `VirtualAlloc` with extended parameters.
///
/// Real on Linux for the allocation itself: a `MEM_RESERVE_PLACEHOLDER`
/// reservation can be split and joined by [`VirtualFree`] and have views
/// mapped into it. The address requirements (a preferred/required base and
/// alignment) are not honoured - the parameters are ignored and
/// [`VirtualAlloc`] decides. Documented TODO: honour the alignment by
/// over-allocating and trimming, with the region table told.
///
/// # Safety
/// As [`VirtualAlloc`].
pub unsafe fn VirtualAlloc2(
    process: crate::Win32::Foundation::HANDLE,
    baseaddress: *const c_void,
    size: usize,
    allocationtype: VIRTUAL_ALLOCATION_TYPE,
    pageprotection: u32,
    _extendedparameters: *mut MEM_EXTENDED_PARAMETER,
    _parametercount: u32,
) -> *mut c_void {
    // A null handle is the calling process, as on Win32.
    if !process.is_null()
        && process != unsafe { crate::Win32::System::Threading::GetCurrentProcess() }
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    }
    unsafe { VirtualAlloc(baseaddress, size, allocationtype, pageprotection) }
}

/// [`VirtualQuery`] for this process; another process has no address space
/// here and reports 0.
///
/// # Safety
/// As [`VirtualQuery`].
pub unsafe fn VirtualQueryEx(
    hprocess: crate::Win32::Foundation::HANDLE,
    lpaddress: *const c_void,
    lpbuffer: *mut MEMORY_BASIC_INFORMATION,
    dwlength: usize,
) -> usize {
    if hprocess != unsafe { crate::Win32::System::Threading::GetCurrentProcess() } {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { VirtualQuery(lpaddress, lpbuffer, dwlength) }
}

/// Creates a file mapping object: a section of shared memory, pagefile-backed
/// when `hfile` is `INVALID_HANDLE_VALUE`, named or not.
///
/// Real on Linux over a sparse shared-memory file (`memfd_create`): a
/// second open of the same name shares its pages, `SEC_COMMIT` pages are
/// zero from the start and `SEC_RESERVE` pages are untouched holes written
/// on first touch. The handle is an entry of the process's handle table, so
/// `CloseHandle` releases it.
///
/// # Safety
/// As Win32: the handle and attributes must be valid.
pub unsafe fn CreateFileMappingW(
    hfile: crate::Win32::Foundation::HANDLE,
    lpfilemappingattributes: *const c_void,
    flprotect: PAGE_PROTECTION_FLAGS,
    dwmaximumsizehigh: u32,
    dwmaximumsizelow: u32,
    lpname: crate::Win32::Foundation::PCWSTR,
) -> crate::Win32::Foundation::HANDLE {
    // SAFETY: this function's contract.
    unsafe {
        section::create(
            hfile,
            lpfilemappingattributes,
            flprotect,
            dwmaximumsizehigh,
            dwmaximumsizelow,
            lpname,
        )
    }
}

/// Maps `size` bytes of a section at exactly `at`: with `replace` what is
/// there is replaced (the caller checked it), else it must be free.
fn map_section_at(
    at: usize,
    size: usize,
    prot: i32,
    fd: i32,
    offset: usize,
    replace: bool,
) -> Option<*mut c_void> {
    #[cfg(target_os = "linux")]
    let flags = libc::MAP_SHARED
        | if replace {
            libc::MAP_FIXED
        } else {
            libc::MAP_FIXED_NOREPLACE
        };
    #[cfg(not(target_os = "linux"))]
    let flags = {
        let _ = replace;
        libc::MAP_SHARED | libc::MAP_FIXED
    };
    let mapped = unsafe {
        libc::mmap(
            at as *mut c_void,
            size,
            prot,
            flags,
            fd,
            offset as libc::off_t,
        )
    };
    if mapped == libc::MAP_FAILED || mapped as usize != at {
        if mapped != libc::MAP_FAILED {
            unsafe { libc::munmap(mapped, size) };
        }
        return None;
    }
    Some(mapped)
}

/// Maps `size` bytes of a section anywhere.
fn map_section_anywhere(size: usize, prot: i32, fd: i32, offset: usize) -> Option<*mut c_void> {
    let mapped = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            size,
            prot,
            libc::MAP_SHARED,
            fd,
            offset as libc::off_t,
        )
    };
    (mapped != libc::MAP_FAILED).then_some(mapped)
}

/// Maps a view of a file mapping: at a placeholder it replaces
/// (`MEM_REPLACE_PLACEHOLDER`), over free address space at `baseaddress`,
/// or anywhere when that is null. With `MEM_RESERVE` only the address
/// space is reserved, for a later map of the same range.
///
/// Real on Linux: the view is an `mmap(MAP_SHARED)` of the section's file,
/// so it shares the section's pages with every other view. The region table
/// keeps what `VirtualQuery` reports (state, protection, `MEM_MAPPED`) and
/// what `UnmapViewOfFile2` unmaps.
///
/// # Safety
/// As Win32: the handles and parameters must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn MapViewOfFile3(
    filemapping: crate::Win32::Foundation::HANDLE,
    process: crate::Win32::Foundation::HANDLE,
    baseaddress: *const c_void,
    offset: u64,
    viewsize: usize,
    allocationtype: VIRTUAL_ALLOCATION_TYPE,
    pageprotection: u32,
    _extendedparameters: *mut MEM_EXTENDED_PARAMETER,
    _parametercount: u32,
) -> MEMORY_MAPPED_VIEW_ADDRESS {
    let fail = |code: u32| {
        set_last_error(code);
        MEMORY_MAPPED_VIEW_ADDRESS::default()
    };
    // SAFETY: a pseudo handle, as on Win32; null is the calling process too.
    if !process.is_null() && process != unsafe { crate::Win32::System::Threading::GetCurrentProcess() }
    {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let Some(section) = section::lookup(filemapping) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    let page = page_size();
    let offset = offset as usize;
    if !offset.is_multiple_of(page) || offset >= section.size() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let size = if viewsize == 0 {
        section.size() - offset
    } else {
        round_up(viewsize, page)
    };
    if size == 0 || offset.checked_add(size).is_none_or(|end| end > section.size()) {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let at = baseaddress as usize;
    if at != 0 && !at.is_multiple_of(page) {
        return fail(ERROR_INVALID_ADDRESS);
    }
    let prot = to_mmap_prot(pageprotection);
    let replace = allocationtype & MEM_REPLACE_PLACEHOLDER != 0;
    let reserve_only = allocationtype & MEM_RESERVE != 0 && allocationtype & MEM_COMMIT == 0;

    if replace {
        if at == 0 {
            return fail(ERROR_INVALID_PARAMETER);
        }
        let mut table = lock_regions();
        let Some(region) = table.get(&at) else {
            return fail(ERROR_INVALID_ADDRESS);
        };
        if region.size != size || !matches!(region.backing, Backing::Placeholder) {
            return fail(ERROR_INVALID_ADDRESS);
        }
        // Take the placeholder's mapping away, then map the section there;
        // if that fails the placeholder is put back.
        if unsafe { libc::munmap(at as *mut c_void, size) } != 0 {
            return fail(ERROR_INVALID_ADDRESS);
        }
        if map_section_at(at, size, prot, section.fd(), offset, false).is_none() {
            if map_at(at, size, libc::PROT_NONE).is_none() {
                table.remove(&at);
            }
            return fail(ERROR_NOT_ENOUGH_MEMORY);
        }
        table.insert(at, view(at, size, &section, pageprotection));
        return MEMORY_MAPPED_VIEW_ADDRESS {
            Value: at as *mut c_void,
        };
    }

    if reserve_only {
        let mapped = if at != 0 {
            map_at(at, size, libc::PROT_NONE)
        } else {
            let mapped = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    size,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            (mapped != libc::MAP_FAILED).then_some(mapped)
        };
        let Some(mapped) = mapped else {
            return fail(ERROR_NOT_ENOUGH_MEMORY);
        };
        let base = mapped as usize;
        let mut table = lock_regions();
        table.insert(base, placeholder(base, size));
        return MEMORY_MAPPED_VIEW_ADDRESS { Value: mapped };
    }

    // A plain map: over free address space, or over a reserved one of the
    // section's.
    let mut table = lock_regions();
    let mapped = if at == 0 {
        let Some(mapped) = map_section_anywhere(size, prot, section.fd(), offset) else {
            return fail(ERROR_NOT_ENOUGH_MEMORY);
        };
        mapped
    } else {
        let reserved = table
            .get(&at)
            .is_some_and(|region| region.size == size && matches!(region.backing, Backing::Placeholder));
        if reserved && allocationtype & MEM_COMMIT != 0 {
            if unsafe { libc::munmap(at as *mut c_void, size) } != 0 {
                return fail(ERROR_INVALID_ADDRESS);
            }
            match map_section_at(at, size, prot, section.fd(), offset, false) {
                Some(mapped) => mapped,
                None => {
                    if map_at(at, size, libc::PROT_NONE).is_none() {
                        table.remove(&at);
                    }
                    return fail(ERROR_NOT_ENOUGH_MEMORY);
                }
            }
        } else {
            let Some(mapped) = map_section_at(at, size, prot, section.fd(), offset, false) else {
                return fail(ERROR_INVALID_ADDRESS);
            };
            mapped
        }
    };
    let base = mapped as usize;
    table.insert(base, view(base, size, &section, pageprotection));
    MEMORY_MAPPED_VIEW_ADDRESS { Value: mapped }
}

/// Unmaps a view of a file mapping. With `MEM_PRESERVE_PLACEHOLDER` a
/// placeholder of exactly the view's range is left behind; without it the
/// address space is free.
///
/// # Safety
/// As Win32: `baseaddress` must be a view.
pub unsafe fn UnmapViewOfFile2(
    process: crate::Win32::Foundation::HANDLE,
    baseaddress: MEMORY_MAPPED_VIEW_ADDRESS,
    unmapflags: u32,
) -> crate::Win32::Foundation::BOOL {
    // SAFETY: a pseudo handle, as on Win32; null is the calling process too.
    if !process.is_null() && process != unsafe { crate::Win32::System::Threading::GetCurrentProcess() }
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    let at = baseaddress.Value as usize;
    let page = page_size();
    if at == 0 || !at.is_multiple_of(page) {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    }
    let mut table = lock_regions();
    let Some(region) = table.get(&at) else {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    };
    if !matches!(region.backing, Backing::View(_)) {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    }
    let size = region.size;
    if unsafe { libc::munmap(at as *mut c_void, size) } != 0 {
        set_last_error(ERROR_INVALID_ADDRESS);
        return FALSE;
    }
    if unmapflags & MEM_PRESERVE_PLACEHOLDER != 0 {
        if map_at(at, size, libc::PROT_NONE).is_none() {
            table.remove(&at);
            set_last_error(ERROR_INVALID_ADDRESS);
            return FALSE;
        }
        table.insert(at, placeholder(at, size));
    } else {
        table.remove(&at);
    }
    TRUE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    /// The region table is process-wide; the tests share it, so they run
    /// one at a time.
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn query_at(at: *const c_void) -> MEMORY_BASIC_INFORMATION {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a local structure of the right size.
        let n = unsafe { VirtualQuery(at, &mut info, core::mem::size_of_val(&info)) };
        assert_eq!(n, core::mem::size_of_val(&info));
        info
    }

    #[test]
    fn commit_write_protect_decommit_release() {
        let _serial = serial();
        let page = page_size();
        // SAFETY: a fresh private reservation of three pages.
        let memory = unsafe {
            VirtualAlloc(
                core::ptr::null(),
                3 * page,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null(), "{}", std::io::Error::last_os_error());

        // SAFETY: three committed pages of ours.
        unsafe { core::ptr::write_bytes(memory, 0xAB, 3 * page) };
        // SAFETY: as above; the first byte.
        assert_eq!(unsafe { memory.cast::<u8>().read() }, 0xAB);

        let info = query_at(memory);
        assert_eq!(info.State, MEM_COMMIT);
        assert_eq!(info.Protect, PAGE_READWRITE);
        assert_eq!(info.Type, MEM_PRIVATE);
        assert!(info.RegionSize >= 3 * page);

        let mut old = 0u32;
        // SAFETY: our committed page; `old` is writable.
        assert_eq!(
            unsafe { VirtualProtect(memory, page, PAGE_READONLY, &mut old) },
            TRUE
        );
        assert_eq!(old, PAGE_READWRITE);
        assert_eq!(query_at(memory).Protect, PAGE_READONLY);

        // Decommit the second page: it goes back to reserved, inaccessible.
        // SAFETY: inside our reservation.
        assert_eq!(
            unsafe { VirtualFree(memory.add(page), page, MEM_DECOMMIT) },
            TRUE
        );
        let info = query_at(unsafe { memory.add(page) });
        assert_eq!(info.State, MEM_RESERVE);
        assert_eq!(info.Protect, PAGE_NOACCESS);
        // The first page is still committed.
        assert_eq!(query_at(memory).State, MEM_COMMIT);

        // SAFETY: the base of our reservation; size 0 for MEM_RELEASE.
        assert_eq!(unsafe { VirtualFree(memory, 0, MEM_RELEASE) }, TRUE);
        // The range is no longer ours: it is free, or another thread's
        // allocator has already taken the address (the test binary's other
        // threads map memory while this runs).
        let after = query_at(memory);
        assert!(
            after.State == MEM_FREE || after.AllocationBase != memory,
            "the release forgot our region (state {}, base {:?})",
            after.State,
            after.AllocationBase
        );
    }

    #[test]
    fn reserve_then_commit_parts() {
        let _serial = serial();
        let page = page_size();
        // SAFETY: a fresh two-page reservation.
        let memory =
            unsafe { VirtualAlloc(core::ptr::null(), 2 * page, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!memory.is_null());
        assert_eq!(query_at(memory).State, MEM_RESERVE);
        assert_eq!(query_at(memory).Protect, PAGE_NOACCESS);

        // SAFETY: the first page of our reservation.
        let committed = unsafe { VirtualAlloc(memory, page, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, memory);
        assert_eq!(query_at(memory).State, MEM_COMMIT);
        assert_eq!(query_at(memory).Protect, PAGE_READWRITE);
        // The second page is still only reserved.
        assert_eq!(query_at(unsafe { memory.add(page) }).State, MEM_RESERVE);

        // Writing the committed page works.
        // SAFETY: committed read-write memory.
        unsafe { memory.cast::<u32>().write(0x1234_5678) };
        // SAFETY: as above.
        assert_eq!(unsafe { memory.cast::<u32>().read() }, 0x1234_5678);

        // SAFETY: the base of our reservation.
        assert_eq!(unsafe { VirtualFree(memory, 0, MEM_RELEASE) }, TRUE);
    }

    #[test]
    fn protect_a_foreign_mapping() {
        let _serial = serial();
        let page = page_size();
        // SAFETY: a private anonymous mapping of our own, outside the table.
        let foreign = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                page,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(foreign, libc::MAP_FAILED);

        let mut old = 0u32;
        // SAFETY: a mapped page; `old` is writable.
        assert_eq!(
            unsafe { VirtualProtect(foreign, page, PAGE_READONLY, &mut old) },
            TRUE
        );
        assert_eq!(old, PAGE_READWRITE);
        assert_eq!(query_at(foreign).Protect, PAGE_READONLY);

        // SAFETY: back to writable, then unmap.
        assert_eq!(
            unsafe { VirtualProtect(foreign, page, PAGE_READWRITE, &mut old) },
            TRUE
        );
        assert_eq!(old, PAGE_READONLY);
        // SAFETY: our own mapping, unmapped once.
        assert_eq!(unsafe { libc::munmap(foreign, page) }, 0);
    }

    #[test]
    fn invalid_requests_fail() {
        let _serial = serial();
        // SAFETY: null is always invalid.
        assert_eq!(
            unsafe { VirtualFree(core::ptr::null_mut(), 0, MEM_RELEASE) },
            FALSE
        );
        let mut old = 0u32;
        // SAFETY: address 0 is not mapped; the call must refuse.
        assert_eq!(
            unsafe {
                VirtualProtect(
                    std::ptr::dangling::<c_void>(),
                    4096,
                    PAGE_READONLY,
                    &mut old,
                )
            },
            FALSE
        );
        // SAFETY: zero size is refused.
        assert!(
            unsafe {
                VirtualAlloc(
                    core::ptr::null(),
                    0,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            }
            .is_null()
        );
    }
}
