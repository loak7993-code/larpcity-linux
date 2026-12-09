//! Native mapping of a PE32+ image: reserve, copy, relocate, protect.
//!
//! [`map_image`] does what the Windows loader does for a prepared image,
//! without the Windows loader:
//!
//! 1. reserve `SizeOfImage` bytes at the image's preferred base (or anywhere
//!    if that is taken);
//! 2. copy the headers and every section, honouring `VirtualSize` against
//!    `SizeOfRawData` (the tail is zeroed), then give each its protection
//!    from its characteristics;
//! 3. apply the base relocations for the difference between the actual and
//!    the preferred base;
//! 4. register the module and its exports (see [`crate::registry`]).

use std::ffi::c_void;
use std::io;

use larp_pe::layout::{self, dir};
use larp_pe::{ImageInfo, SectionInfo};

use crate::reader::{Reader, section_len};
use crate::registry::{self, RegistryError};

/// A PE32+ image mapped into this process at `base`.
///
/// The mapping is registered with the crate's module registry, so its
/// exports are visible to [`crate::export`]. A clone names the same mapping
/// and owns nothing: [`unmap`] one copy only.
#[derive(Debug, Clone, Copy)]
pub struct MappedImage {
    base: usize,
    size: usize,
}

impl MappedImage {
    /// Where the image is mapped (its `HMODULE`).
    pub fn base(&self) -> usize {
        self.base
    }

    /// The mapped extent: the image's `SizeOfImage`.
    pub fn size(&self) -> usize {
        self.size
    }

    /// `GetProcAddress` by name (see [`crate::export`]).
    pub fn export(&self, name: &str) -> Option<usize> {
        registry::export(self.base, name)
    }

    /// `GetProcAddress` by ordinal (see [`crate::export_ordinal`]).
    pub fn export_ordinal(&self, ordinal: u16) -> Option<usize> {
        registry::export_ordinal(self.base, ordinal)
    }
}

/// Why an image could not be mapped.
#[derive(Debug, thiserror::Error)]
pub enum MapError {
    #[error("the image cannot be parsed: {0}")]
    Pe(#[from] larp_pe::PeError),
    #[error("the image headers cannot be read")]
    Headers,
    #[error("the image is empty (SizeOfImage is 0)")]
    Empty,
    #[error("cannot reserve {size:#x} bytes for the image: {error}")]
    Reserve { size: usize, error: io::Error },
    #[error("cannot set the protection of the image at {rva:#x}: {error}")]
    Protect { rva: u32, error: io::Error },
    #[error(
        "section at {rva:#x} reads file data past the end of the image (offset {offset:#x}, {len:#x} bytes)"
    )]
    SectionData { rva: u32, offset: usize, len: usize },
    #[error(
        "the image has no base relocations, so it cannot be mapped away from its preferred base {preferred:#x}"
    )]
    NoRelocations { preferred: u64 },
    #[error("the relocation block at {rva:#x} is malformed (size {size})")]
    RelocationBlock { rva: u32, size: u32 },
    #[error("base relocation type {kind} at {rva:#x} is not supported")]
    UnsupportedRelocation { kind: u32, rva: u32 },
    #[error("a relocation names {rva:#x}, outside the mapped image")]
    RelocationOutside { rva: u32 },
    #[error("the export registry rejects the image: {0}")]
    Registry(#[from] RegistryError),
}

/// `MAP_FIXED_NOREPLACE` where the platform has it; 0 elsewhere (the address
/// is then a plain hint).
#[cfg(target_os = "linux")]
const FIXED_NOREPLACE: libc::c_int = libc::MAP_FIXED_NOREPLACE;
#[cfg(not(target_os = "linux"))]
const FIXED_NOREPLACE: libc::c_int = 0;

fn page_size() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: a plain query.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size)
            .ok()
            .filter(|&s| s.is_power_of_two())
            .unwrap_or(4096)
    })
}

/// Maps `bytes` (a complete PE32+ file) and registers it under `name`.
pub fn map_image(bytes: &[u8], name: &str) -> Result<MappedImage, MapError> {
    let info = ImageInfo::parse(bytes)?;
    let size = info.size_of_image as usize;
    if size == 0 {
        return Err(MapError::Empty);
    }
    let headers = headers_size(bytes, info.size_of_image)?;
    let base = reserve(&info)?;
    match map_contents(base, bytes, &info, headers, name) {
        Ok(()) => {
            tracing::debug!(
                base = format_args!("{base:#x}"),
                preferred = format_args!("{:#x}", info.image_base),
                size,
                name,
                "PE image mapped"
            );
            Ok(MappedImage { base, size })
        }
        Err(error) => {
            // SAFETY: the reservation made in `reserve`, which nothing kept.
            unsafe { libc::munmap(base as *mut c_void, size) };
            Err(error)
        }
    }
}

/// Unmaps the image at `base` and forgets its exports; returns whether a
/// registered image was there.
///
/// # Safety
/// No title code may be running or run later, and no pointer into the image
/// may be used afterwards.
pub unsafe fn unmap(base: usize) -> bool {
    let Some(size) = registry::unregister(base) else {
        return false;
    };
    // SAFETY: the registry only holds mappings made by `map_image`, and the
    // caller says nothing uses this one any more.
    unsafe { libc::munmap(base as *mut c_void, size) == 0 }
}

/// The image's `SizeOfHeaders`, clipped to `SizeOfImage`.
fn headers_size(bytes: &[u8], size_of_image: u32) -> Result<u32, MapError> {
    let optional = layout::optional_header_offset(bytes).ok_or(MapError::Headers)?;
    let size =
        layout::read_u32(bytes, optional + layout::OPT_SIZE_OF_HEADERS).ok_or(MapError::Headers)?;
    if size as usize > bytes.len() {
        return Err(MapError::Headers);
    }
    Ok(size.min(size_of_image))
}

/// Reserves `SizeOfImage` bytes, preferably at the image's base.
fn reserve(info: &ImageInfo) -> Result<usize, MapError> {
    let size = info.size_of_image as usize;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    let page = page_size();
    let preferred = usize::try_from(info.image_base)
        .ok()
        .filter(|&base| base != 0 && base % page == 0);
    if let Some(preferred) = preferred {
        // MAP_FIXED_NOREPLACE never displaces an existing mapping: if the
        // preferred base is taken the call fails and the plain hint (which
        // the kernel moves) is tried.
        // SAFETY: a fresh anonymous reservation of free address space.
        let at = unsafe {
            libc::mmap(
                preferred as *mut c_void,
                size,
                libc::PROT_NONE,
                flags | FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if at != libc::MAP_FAILED && at as usize == preferred {
            return Ok(preferred);
        }
        if at != libc::MAP_FAILED {
            // SAFETY: the mapping just made.
            unsafe { libc::munmap(at, size) };
        }
        // SAFETY: as above; a hint the kernel may ignore.
        let at = unsafe {
            libc::mmap(
                preferred as *mut c_void,
                size,
                libc::PROT_NONE,
                flags,
                -1,
                0,
            )
        };
        if at != libc::MAP_FAILED {
            return Ok(at as usize);
        }
    } else {
        // SAFETY: as above, anywhere.
        let at = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_NONE, flags, -1, 0) };
        if at != libc::MAP_FAILED {
            return Ok(at as usize);
        }
    }
    Err(MapError::Reserve {
        size,
        error: io::Error::last_os_error(),
    })
}

fn map_contents(
    base: usize,
    bytes: &[u8],
    info: &ImageInfo,
    headers: u32,
    name: &str,
) -> Result<(), MapError> {
    commit(
        base,
        0,
        headers as usize,
        libc::PROT_READ | libc::PROT_WRITE,
    )?;
    // SAFETY: `headers` bytes of `bytes` exist (checked in `headers_size`)
    // and the range was just committed.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, headers as usize) };

    for section in &info.sections {
        let len = section_len(section, info.size_of_image);
        if len == 0 {
            continue;
        }
        // SAFETY: the section lies inside the reservation, and
        // `copy_section` commits it before writing.
        unsafe { copy_section(base, bytes, section, len)? };
    }

    let relocated = relocate(base, info, headers)?;
    protect(base, info, headers)?;
    registry::register(name, base, info.size_of_image as usize, info, headers)?;
    tracing::trace!(relocated, "base relocations applied");
    Ok(())
}

/// # Safety
/// `base..base + SizeOfImage` is a live reservation.
unsafe fn copy_section(
    base: usize,
    bytes: &[u8],
    section: &SectionInfo,
    len: usize,
) -> Result<(), MapError> {
    commit(base, section.rva, len, libc::PROT_READ | libc::PROT_WRITE)?;
    // Only the part backed by file data is copied; the rest of VirtualSize
    // is zero (the loader's behaviour when SizeOfRawData is smaller).
    let raw = (section.file_size as usize).min(len);
    if raw > 0 {
        let offset = section.file_offset as usize;
        let data = bytes
            .get(offset..offset + raw)
            .ok_or(MapError::SectionData {
                rva: section.rva,
                offset,
                len: raw,
            })?;
        // SAFETY: `len` bytes at the section RVA were committed above and
        // `raw <= len`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (base + section.rva as usize) as *mut u8,
                raw,
            )
        };
    }
    if raw < len {
        // SAFETY: as above; the tail is inside the committed section.
        unsafe {
            std::ptr::write_bytes((base + section.rva as usize + raw) as *mut u8, 0, len - raw)
        };
    }
    Ok(())
}

/// Makes `[rva, rva + len)` accessible with `prot`, page-rounded.
fn commit(base: usize, rva: u32, len: usize, prot: libc::c_int) -> Result<(), MapError> {
    if len == 0 {
        return Ok(());
    }
    let page = page_size();
    let start = (rva as usize) & !(page - 1);
    let end = (rva as usize + len).next_multiple_of(page);
    // SAFETY: the range lies inside the reservation made in `reserve`.
    let ok = unsafe { libc::mprotect((base + start) as *mut c_void, end - start, prot) };
    if ok != 0 {
        return Err(MapError::Protect {
            rva,
            error: io::Error::last_os_error(),
        });
    }
    Ok(())
}

/// The Linux protection for a section's `Characteristics`.
fn protection(characteristics: u32) -> libc::c_int {
    const MEM_EXECUTE: u32 = 0x2000_0000;
    const MEM_READ: u32 = 0x4000_0000;
    const MEM_WRITE: u32 = 0x8000_0000;
    let mut prot = 0;
    if characteristics & MEM_READ != 0 {
        prot |= libc::PROT_READ;
    }
    if characteristics & MEM_WRITE != 0 {
        prot |= libc::PROT_WRITE;
    }
    if characteristics & MEM_EXECUTE != 0 {
        prot |= libc::PROT_EXEC;
    }
    if prot == 0 { libc::PROT_NONE } else { prot }
}

/// Applies the base relocations for the difference between `base` and the
/// image's preferred base; returns how many fixups were applied.
fn relocate(base: usize, info: &ImageInfo, headers: u32) -> Result<usize, MapError> {
    let delta = (base as u64).wrapping_sub(info.image_base);
    if delta == 0 {
        return Ok(0);
    }
    let reader = Reader::new(base, info, headers);
    let (rva, size) = reader
        .data_directory(dir::BASERELOC)
        .filter(|&(rva, size)| rva != 0 && size != 0)
        .ok_or(MapError::NoRelocations {
            preferred: info.image_base,
        })?;
    let end = rva
        .checked_add(size)
        .ok_or(MapError::RelocationBlock { rva, size })? as usize;
    let mut applied = 0usize;
    let mut at = rva as usize;
    while at + 8 <= end {
        let page = reader.u32(at as u32).ok_or(MapError::RelocationBlock {
            rva: at as u32,
            size,
        })?;
        let block = reader.u32(at as u32 + 4).ok_or(MapError::RelocationBlock {
            rva: at as u32,
            size,
        })? as usize;
        if block < 8 || at + block > end {
            return Err(MapError::RelocationBlock {
                rva: at as u32,
                size: block as u32,
            });
        }
        let mut entry = at + 8;
        while entry + 2 <= at + block {
            let raw = reader.u16(entry as u32).ok_or(MapError::RelocationBlock {
                rva: at as u32,
                size: block as u32,
            })?;
            let kind = u32::from(raw >> 12);
            let target = page
                .checked_add(u32::from(raw & 0xFFF))
                .ok_or(MapError::RelocationOutside { rva: page })?;
            match kind {
                // IMAGE_REL_BASED_ABSOLUTE: padding, nothing to fix up.
                0 => {}
                // IMAGE_REL_BASED_HIGHLOW: a 32-bit absolute address.
                3 => {
                    let slot = reader
                        .address(target, 4)
                        .ok_or(MapError::RelocationOutside { rva: target })?
                        as *mut u32;
                    // SAFETY: `address` proved the slot is committed, and the
                    // whole image is writable until `protect` runs.
                    unsafe {
                        slot.write_unaligned(slot.read_unaligned().wrapping_add(delta as u32))
                    };
                    applied += 1;
                }
                // IMAGE_REL_BASED_DIR64: a 64-bit absolute address.
                10 => {
                    let slot = reader
                        .address(target, 8)
                        .ok_or(MapError::RelocationOutside { rva: target })?
                        as *mut u64;
                    // SAFETY: as above.
                    unsafe { slot.write_unaligned(slot.read_unaligned().wrapping_add(delta)) };
                    applied += 1;
                }
                kind => return Err(MapError::UnsupportedRelocation { kind, rva: target }),
            }
            entry += 2;
        }
        at += block;
    }
    Ok(applied)
}

/// Gives the headers and every section its final protection.
fn protect(base: usize, info: &ImageInfo, headers: u32) -> Result<(), MapError> {
    commit(base, 0, headers as usize, libc::PROT_READ)?;
    for section in &info.sections {
        let len = section_len(section, info.size_of_image);
        if len == 0 {
            continue;
        }
        commit(base, section.rva, len, protection(section.characteristics))?;
    }
    Ok(())
}
