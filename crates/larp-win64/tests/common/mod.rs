//! Helpers for the synthetic PE images the integration tests map and run
//! (no game data).

pub fn put(bytes: &mut [u8], at: usize, data: &[u8]) {
    bytes[at..at + data.len()].copy_from_slice(data);
}

pub fn put16(bytes: &mut [u8], at: usize, value: u16) {
    put(bytes, at, &value.to_le_bytes());
}

pub fn put32(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

pub fn put64(bytes: &mut [u8], at: usize, value: u64) {
    put(bytes, at, &value.to_le_bytes());
}

/// Writes one `IMAGE_SECTION_HEADER`.
#[allow(clippy::too_many_arguments)]
pub fn section(
    bytes: &mut [u8],
    at: usize,
    name: &[u8],
    virtual_size: u32,
    rva: u32,
    raw_size: u32,
    raw: u32,
    characteristics: u32,
) {
    put(bytes, at, name);
    put32(bytes, at + 8, virtual_size);
    put32(bytes, at + 12, rva);
    put32(bytes, at + 16, raw_size);
    put32(bytes, at + 20, raw);
    put32(bytes, at + 36, characteristics);
}

/// The DOS header, PE signature, file header and optional header shared by the
/// synthetic images: `sections` sections, `size_of_image` bytes, the entry
/// point at `entry_rva`.
pub fn headers(
    bytes: &mut [u8],
    sections: u16,
    entry_rva: u32,
    image_base: u64,
    size_of_image: u32,
    size_of_headers: u32,
) {
    put(bytes, 0, b"MZ");
    put32(bytes, 0x3C, 0x80);
    let pe = 0x80;
    put(bytes, pe, b"PE\0\0");
    put16(bytes, pe + 4, 0x8664); // AMD64
    put16(bytes, pe + 6, sections);
    put16(bytes, pe + 20, 240); // SizeOfOptionalHeader
    put16(bytes, pe + 22, 0x0022); // executable | large address aware
    let opt = pe + 24;
    put16(bytes, opt, 0x20B); // PE32+
    put32(bytes, opt + 16, entry_rva);
    put64(bytes, opt + 24, image_base);
    put32(bytes, opt + 32, 0x1000); // SectionAlignment
    put32(bytes, opt + 36, 0x200); // FileAlignment
    put32(bytes, opt + 56, size_of_image);
    put32(bytes, opt + 60, size_of_headers);
    put16(bytes, opt + 68, 3); // subsystem: console
    put32(bytes, opt + 108, 16); // NumberOfRvaAndSizes
}

/// Writes data directory `index` (RVA and size).
pub fn directory(bytes: &mut [u8], index: usize, rva: u32, size: u32) {
    let at = 0x98 + 112 + index * 8;
    put32(bytes, at, rva);
    put32(bytes, at + 4, size);
}

/// The file offset of a section header (`index` 0-based).
pub fn section_header(index: usize) -> usize {
    0x98 + 240 + index * 40
}
