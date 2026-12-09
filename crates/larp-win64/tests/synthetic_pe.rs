//! Maps a synthetic PE32+ image, built here (no game data), and runs it.
//!
//! The image has:
//! * `.text`: an entry point that calls the exported helper through a
//!   pointer slot and adds 7, and the helper itself (`a + b + c + d`);
//! * `.rdata`: the export directory of `synthetic.dll` naming `entry`
//!   (ordinal 2) and `helper` (ordinal 1);
//! * `.reloc`: one `IMAGE_REL_BASED_DIR64` for the slot.

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard};

use larp_win64::{add_alias, export, export_ordinal, map_image, module_handle, unmap};

const IMAGE_BASE: u64 = 0x1_8000_0000;
const SIZE_OF_IMAGE: u32 = 0x4000;
const SIZE_OF_HEADERS: u32 = 0x400;

const TEXT_RVA: u32 = 0x1000;
const TEXT_FILE: usize = 0x400;
const TEXT_VIRTUAL_SIZE: u32 = 0x300;
const TEXT_RAW_SIZE: u32 = 0x200;
const RDATA_RVA: u32 = 0x2000;
const RDATA_FILE: usize = 0x600;
const RELOC_RVA: u32 = 0x3000;
const RELOC_FILE: usize = 0x800;

/// Entry point: `extern "win64" fn(u64, u64, u64, u64) -> u64`.
const ENTRY_RVA: u32 = TEXT_RVA;
/// The pointer slot the entry calls through (relocated by `.reloc`).
const SLOT_RVA: u32 = TEXT_RVA + 0x80;
/// A 32-bit absolute pointer, fixed up by a HIGHLOW relocation.
const LOW_RVA: u32 = TEXT_RVA + 0x90;
/// The exported "import": the sum of its four arguments.
const HELPER_RVA: u32 = TEXT_RVA + 0x100;

fn put(bytes: &mut [u8], at: usize, data: &[u8]) {
    bytes[at..at + data.len()].copy_from_slice(data);
}

fn put16(bytes: &mut [u8], at: usize, value: u16) {
    put(bytes, at, &value.to_le_bytes());
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

fn put64(bytes: &mut [u8], at: usize, value: u64) {
    put(bytes, at, &value.to_le_bytes());
}

/// File offset of `rva` in `.text`.
fn text(rva: u32) -> usize {
    TEXT_FILE + (rva - TEXT_RVA) as usize
}

/// File offset of `rva` in `.rdata`.
fn rdata(rva: u32) -> usize {
    RDATA_FILE + (rva - RDATA_RVA) as usize
}

#[allow(clippy::too_many_arguments)]
fn section(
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

fn synthetic_pe() -> Vec<u8> {
    let mut bytes = vec![0u8; 0xA00];

    // DOS header.
    put(&mut bytes, 0, b"MZ");
    put32(&mut bytes, 0x3C, 0x80);

    // PE signature and file header.
    let pe = 0x80;
    put(&mut bytes, pe, b"PE\0\0");
    put16(&mut bytes, pe + 4, 0x8664); // AMD64
    put16(&mut bytes, pe + 6, 3); // sections
    put16(&mut bytes, pe + 20, 240); // SizeOfOptionalHeader
    put16(&mut bytes, pe + 22, 0x0022); // executable | large address aware

    // Optional header.
    let opt = pe + 24;
    put16(&mut bytes, opt, 0x20B); // PE32+
    put32(&mut bytes, opt + 16, ENTRY_RVA);
    put64(&mut bytes, opt + 24, IMAGE_BASE);
    put32(&mut bytes, opt + 32, 0x1000); // SectionAlignment
    put32(&mut bytes, opt + 36, 0x200); // FileAlignment
    put32(&mut bytes, opt + 56, SIZE_OF_IMAGE);
    put32(&mut bytes, opt + 60, SIZE_OF_HEADERS);
    put16(&mut bytes, opt + 68, 3); // subsystem: console
    put32(&mut bytes, opt + 108, 16); // NumberOfRvaAndSizes
    // Data directory 0 (export) and 5 (base relocations).
    put32(&mut bytes, opt + 112, RDATA_RVA);
    put32(&mut bytes, opt + 116, 0x100);
    put32(&mut bytes, opt + 112 + 40, RELOC_RVA);
    put32(&mut bytes, opt + 112 + 44, 12);

    // Section headers.
    let sh = opt + 240;
    section(
        &mut bytes,
        sh,
        b".text",
        TEXT_VIRTUAL_SIZE,
        TEXT_RVA,
        TEXT_RAW_SIZE,
        0x400,
        0x6000_0020,
    );
    section(
        &mut bytes,
        sh + 40,
        b".rdata",
        0x200,
        RDATA_RVA,
        0x200,
        0x600,
        0x4000_0040,
    );
    section(
        &mut bytes,
        sh + 80,
        b".reloc",
        0x200,
        RELOC_RVA,
        0x200,
        0x800,
        0x4200_0040,
    );

    // Entry: sub rsp, 0x28; call [rip + slot]; add rax, 7; add rsp, 0x28; ret.
    let entry = text(ENTRY_RVA);
    put(&mut bytes, entry, &[0x48, 0x83, 0xEC, 0x28]);
    put(&mut bytes, entry + 4, &[0xFF, 0x15]);
    put32(&mut bytes, entry + 6, SLOT_RVA - (ENTRY_RVA + 10));
    put(&mut bytes, entry + 10, &[0x48, 0x83, 0xC0, 0x07]);
    put(&mut bytes, entry + 14, &[0x48, 0x83, 0xC4, 0x28]);
    put(&mut bytes, entry + 18, &[0xC3]);

    // Helper: lea rax, [rcx + rdx]; add rax, r8; add rax, r9; ret.
    let helper = text(HELPER_RVA);
    put(&mut bytes, helper, &[0x48, 0x8D, 0x04, 0x11]);
    put(&mut bytes, helper + 4, &[0x4C, 0x01, 0xC0]);
    put(&mut bytes, helper + 7, &[0x4C, 0x01, 0xC8]);
    put(&mut bytes, helper + 10, &[0xC3]);

    // The slot: the helper's VA at the preferred base, fixed up on mapping;
    // and a 32-bit absolute pointer for the HIGHLOW fixup.
    put64(&mut bytes, text(SLOT_RVA), IMAGE_BASE + HELPER_RVA as u64);
    put32(
        &mut bytes,
        text(LOW_RVA),
        (IMAGE_BASE + HELPER_RVA as u64) as u32,
    );

    // Export directory.
    let edata = rdata(RDATA_RVA);
    put32(&mut bytes, edata + 12, RDATA_RVA + 0x80); // Name
    put32(&mut bytes, edata + 16, 1); // OrdinalBase
    put32(&mut bytes, edata + 20, 3); // NumberOfFunctions
    put32(&mut bytes, edata + 24, 2); // NumberOfNames
    put32(&mut bytes, edata + 28, RDATA_RVA + 0x50); // AddressOfFunctions
    put32(&mut bytes, edata + 32, RDATA_RVA + 0x60); // AddressOfNames
    put32(&mut bytes, edata + 36, RDATA_RVA + 0x70); // AddressOfNameOrdinals
    put32(&mut bytes, rdata(0x2050), HELPER_RVA); // ordinal 1
    put32(&mut bytes, rdata(0x2054), ENTRY_RVA); // ordinal 2
    put32(&mut bytes, rdata(0x2058), RDATA_RVA + 0xB0); // ordinal 3: forwarder
    put32(&mut bytes, rdata(0x2060), RDATA_RVA + 0x90); // "entry"
    put32(&mut bytes, rdata(0x2064), RDATA_RVA + 0xA0); // "helper"
    put16(&mut bytes, rdata(0x2070), 1); // "entry" -> function 1
    put16(&mut bytes, rdata(0x2072), 0); // "helper" -> function 0
    put(&mut bytes, rdata(0x2080), b"synthetic.dll\0");
    put(&mut bytes, rdata(0x2090), b"entry\0");
    put(&mut bytes, rdata(0x20A0), b"helper\0");
    put(&mut bytes, rdata(0x20B0), b"SELF.helper\0");

    // Base relocations: one DIR64 for the slot, one HIGHLOW for the 32-bit
    // pointer (real PE32+ images use DIR64; HIGHLOW is supported for old ones).
    put32(&mut bytes, RELOC_FILE, TEXT_RVA); // page
    put32(&mut bytes, RELOC_FILE + 4, 12); // block size
    put16(
        &mut bytes,
        RELOC_FILE + 8,
        0xA000 | (SLOT_RVA as u16 & 0xFFF),
    );
    put16(
        &mut bytes,
        RELOC_FILE + 10,
        0x3000 | (LOW_RVA as u16 & 0xFFF),
    );

    bytes
}

/// The tests share the process's address space, so they run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

type Function4 = extern "win64" fn(u64, u64, u64, u64) -> u64;

fn function(base: usize, rva: u32) -> Function4 {
    // SAFETY: the test's own machine code at `rva` follows the Win64 ABI and
    // touches only registers and its own stack.
    unsafe { std::mem::transmute(base + rva as usize) }
}

fn exercise(base: usize, name: &str) {
    // Entry: helper(1, 2, 3, 4) + 7, called through the relocated slot.
    assert_eq!(function(base, ENTRY_RVA)(1, 2, 3, 4), 17);
    // The export the entry calls, found by name and by ordinal.
    assert_eq!(export(base, "helper"), Some(base + HELPER_RVA as usize));
    assert_eq!(export(base, "entry"), Some(base + ENTRY_RVA as usize));
    assert_eq!(export(base, "missing"), None);
    assert_eq!(export_ordinal(base, 1), Some(base + HELPER_RVA as usize));
    assert_eq!(export_ordinal(base, 2), Some(base + ENTRY_RVA as usize));
    assert_eq!(module_handle(&name.to_uppercase()), Some(base));
    // Calling the export directly: same ABI, same sum.
    assert_eq!(function(base, HELPER_RVA)(5, 6, 7, 8), 26);
    // The 32-bit pointer got its HIGHLOW fixup.
    // SAFETY: inside the mapped .text.
    let low = unsafe { ((base + LOW_RVA as usize) as *const u32).read_unaligned() };
    assert_eq!(low, (base + HELPER_RVA as usize) as u32);
    // Ordinal 3 is a forwarder ("SELF.helper"), resolved through an alias.
    assert!(add_alias(base, "self"));
    assert_eq!(export_ordinal(base, 3), Some(base + HELPER_RVA as usize));
}

#[test]
fn maps_at_the_preferred_base_and_runs() {
    let _serial = serial();
    let bytes = synthetic_pe();
    let image = map_image(&bytes, "synthetic.dll").expect("map");
    assert_eq!(
        image.base() as u64,
        IMAGE_BASE,
        "the preferred base should be free"
    );
    exercise(image.base(), "synthetic.dll");
    // SAFETY: no title code runs after this, and nothing else holds the image.
    unsafe { assert!(unmap(image.base())) };
    assert_eq!(
        module_handle("synthetic.dll"),
        None,
        "unmap forgets the module"
    );
}

#[test]
fn maps_elsewhere_and_relocates_when_the_preferred_base_is_taken() {
    let _serial = serial();
    let bytes = synthetic_pe();
    // Take the preferred base: the loader must map elsewhere and fix up.
    // SAFETY: a fresh anonymous reservation of free address space.
    let taken = unsafe {
        libc::mmap(
            IMAGE_BASE as usize as *mut c_void,
            SIZE_OF_IMAGE as usize,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    assert_ne!(
        taken,
        libc::MAP_FAILED,
        "cannot reserve the preferred base: {}",
        std::io::Error::last_os_error()
    );

    let image = map_image(&bytes, "synthetic-relocated.dll").expect("map");
    assert_ne!(
        image.base() as u64,
        IMAGE_BASE,
        "must not map over the guard"
    );
    // The DIR64 relocation turned the slot's preferred-base VA into the
    // actual one.
    // SAFETY: the slot is inside the mapped .text.
    let slot = unsafe { ((image.base() + SLOT_RVA as usize) as *const u64).read_unaligned() };
    assert_eq!(slot, image.base() as u64 + HELPER_RVA as u64);
    exercise(image.base(), "synthetic-relocated.dll");
    // SAFETY: no title code runs after this, and nothing else holds the image.
    unsafe { assert!(unmap(image.base())) };
    // SAFETY: the guard reservation made above.
    unsafe { libc::munmap(taken, SIZE_OF_IMAGE as usize) };
}

#[test]
fn virtual_size_tail_past_raw_data_is_zero() {
    let _serial = serial();
    let bytes = synthetic_pe();
    let image = map_image(&bytes, "synthetic-tail.dll").expect("map");
    // .text: 0x200 raw bytes, 0x300 virtual: the last 0x100 is zero-filled.
    // SAFETY: inside the mapped .text.
    let tail = unsafe {
        std::slice::from_raw_parts(
            (image.base() + TEXT_RVA as usize + 0x200) as *const u8,
            0x100,
        )
    };
    assert!(tail.iter().all(|&b| b == 0), "tail not zeroed");
    // The raw part before it is mapped intact.
    // SAFETY: inside the mapped .text.
    let code =
        unsafe { std::slice::from_raw_parts((image.base() + ENTRY_RVA as usize) as *const u8, 4) };
    assert_eq!(code, [0x48, 0x83, 0xEC, 0x28]);
    // SAFETY: no title code runs after this, and nothing else holds the image.
    unsafe { assert!(unmap(image.base())) };
}
