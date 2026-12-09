//! Bounds-checked reads from a mapped image.
//!
//! Header values are untrusted: a directory RVA or a table count can point
//! anywhere. Every read here is checked against the ranges the loader
//! actually committed (the headers and each section), so a corrupt image
//! yields `None` instead of a fault.

use std::ops::Range;

use larp_pe::ImageInfo;

/// The bytes a section occupies in the mapped image: its virtual size (or
/// its raw size when the virtual size is 0), clipped to the image.
pub(crate) fn section_len(section: &larp_pe::SectionInfo, size_of_image: u32) -> usize {
    let virtual_size = if section.virtual_size == 0 {
        section.file_size
    } else {
        section.virtual_size
    };
    virtual_size.min(size_of_image.saturating_sub(section.rva)) as usize
}

/// Reads the headers and sections of an image mapped at `base`.
pub(crate) struct Reader {
    base: usize,
    size: u32,
    spans: Vec<Range<u32>>,
}

impl Reader {
    pub(crate) fn new(base: usize, info: &ImageInfo, headers: u32) -> Self {
        let mut spans = Vec::with_capacity(info.sections.len() + 1);
        spans.push(0..headers.min(info.size_of_image));
        spans.extend(info.sections.iter().map(|s| {
            let len = section_len(s, info.size_of_image) as u32;
            s.rva..s.rva.saturating_add(len)
        }));
        Self {
            base,
            size: info.size_of_image,
            spans,
        }
    }

    /// The image's `SizeOfImage`.
    pub(crate) fn size(&self) -> u32 {
        self.size
    }

    /// Absolute address of `len` bytes at `rva`, if the loader committed
    /// them all.
    pub(crate) fn address(&self, rva: u32, len: usize) -> Option<usize> {
        let end = rva.checked_add(u32::try_from(len).ok()?)?;
        if end > self.size {
            return None;
        }
        let (start, end) = (rva as usize, end as usize);
        self.spans
            .iter()
            .any(|span| span.start as usize <= start && end <= span.end as usize)
            .then_some(self.base + start)
    }

    pub(crate) fn u16(&self, rva: u32) -> Option<u16> {
        let at = self.address(rva, 2)?;
        // SAFETY: `address` proved the two bytes are committed and mapped;
        // unaligned because RVAs need not be aligned.
        Some(unsafe { (at as *const u16).read_unaligned() })
    }

    pub(crate) fn u32(&self, rva: u32) -> Option<u32> {
        let at = self.address(rva, 4)?;
        // SAFETY: as `u16`.
        Some(unsafe { (at as *const u32).read_unaligned() })
    }

    pub(crate) fn bytes(&self, rva: u32, len: usize) -> Option<&[u8]> {
        let at = self.address(rva, len)?;
        // SAFETY: `address` proved `len` bytes are committed and mapped,
        // and the image outlives every borrow of it.
        Some(unsafe { std::slice::from_raw_parts(at as *const u8, len) })
    }

    /// A NUL-terminated string at `rva`, at most `max` bytes (header values
    /// are untrusted, so an unterminated string ends the read).
    pub(crate) fn cstr(&self, rva: u32, max: usize) -> Option<String> {
        let mut out = Vec::new();
        for i in 0..max {
            let at = rva.checked_add(i as u32)?;
            let byte = *self.bytes(at, 1)?.first()?;
            if byte == 0 {
                return String::from_utf8(out).ok();
            }
            out.push(byte);
        }
        None
    }

    /// `(rva, size)` of data directory `index` of the optional header.
    pub(crate) fn data_directory(&self, index: usize) -> Option<(u32, u32)> {
        use larp_pe::layout;
        let pe = self.u32(layout::DOS_E_LFANEW as u32)?;
        let optional =
            pe.checked_add((layout::NT_SIGNATURE_SIZE + layout::FILE_HEADER_SIZE) as u32)?;
        let count = self.u32(optional.checked_add(layout::OPT_NUMBER_OF_RVA_AND_SIZES as u32)?)?;
        if index >= count as usize {
            return None;
        }
        let at = optional
            .checked_add(layout::OPT_DATA_DIRECTORY as u32)?
            .checked_add((index * layout::DATA_DIRECTORY_SIZE) as u32)?;
        Some((self.u32(at)?, self.u32(at + 4)?))
    }
}
