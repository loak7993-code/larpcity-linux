//! The TEB/PEB and static TLS of natively mapped images.
//!
//! A synthetic PE32+ image (built here, no game data) carries a TLS
//! directory whose template, index slot and callback array are relocated on
//! mapping; its callback stub in `.text` jumps to a Rust callback through a
//! slot in `.data`. Threads install a TEB, read the Windows fields through
//! `gs`, reach their TLS block through `gs:[0x58]`, and the callbacks count
//! their attach/detach.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use common::{directory, headers, put, put16, put32, put64, section, section_header};
use larp_pe::ImageInfo;
use larp_win64::teb::{self, Peb, Teb};
use larp_win64::tls;
use larp_win64::{map_image, unmap};

const IMAGE_BASE: u64 = 0x2_8000_0000;
const SIZE_OF_IMAGE: u32 = 0x4000;
const SIZE_OF_HEADERS: u32 = 0x400;

const TEXT_RVA: u32 = 0x1000;
const TEXT_FILE: usize = 0x400;
const DATA_RVA: u32 = 0x2000;
const DATA_FILE: usize = 0x600;
const RELOC_RVA: u32 = 0x3000;
const RELOC_FILE: usize = 0x800;

const TLS_DIRECTORY_RVA: u32 = DATA_RVA;
const TEMPLATE_RVA: u32 = DATA_RVA + 0x40;
const INDEX_RVA: u32 = DATA_RVA + 0x60;
const CALLBACKS_RVA: u32 = DATA_RVA + 0x70;
const SLOT_RVA: u32 = DATA_RVA + 0x80;

const TEMPLATE: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
const ZERO_FILL: u32 = 16;

fn synthetic_tls_pe() -> Vec<u8> {
    let mut bytes = vec![0u8; 0xA00];
    headers(
        &mut bytes,
        3,
        TEXT_RVA,
        IMAGE_BASE,
        SIZE_OF_IMAGE,
        SIZE_OF_HEADERS,
    );
    directory(&mut bytes, 9, TLS_DIRECTORY_RVA, 0x28); // TLS
    directory(&mut bytes, 5, RELOC_RVA, 0x20); // base relocations

    let sh = section_header(0);
    section(
        &mut bytes,
        sh,
        b".text",
        0x200,
        TEXT_RVA,
        0x200,
        0x400,
        0x6000_0020,
    );
    section(
        &mut bytes,
        sh + 40,
        b".data",
        0x200,
        DATA_RVA,
        0x200,
        0x600,
        0xC000_0040,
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

    // The callback stub: mov rax, [rip+slot]; jmp rax.
    let stub = TEXT_FILE;
    put(&mut bytes, stub, &[0x48, 0x8B, 0x05]);
    put32(&mut bytes, stub + 3, SLOT_RVA.wrapping_sub(TEXT_RVA + 7));
    put(&mut bytes, stub + 7, &[0xFF, 0xE0]);

    // IMAGE_TLS_DIRECTORY64.
    let tls = DATA_FILE;
    put64(&mut bytes, tls, IMAGE_BASE + u64::from(TEMPLATE_RVA));
    put64(
        &mut bytes,
        tls + 8,
        IMAGE_BASE + u64::from(TEMPLATE_RVA) + TEMPLATE.len() as u64,
    );
    put64(&mut bytes, tls + 16, IMAGE_BASE + u64::from(INDEX_RVA));
    put64(&mut bytes, tls + 24, IMAGE_BASE + u64::from(CALLBACKS_RVA));
    put32(&mut bytes, tls + 32, ZERO_FILL);
    put32(&mut bytes, tls + 36, 0);

    put(
        &mut bytes,
        DATA_FILE + (TEMPLATE_RVA - DATA_RVA) as usize,
        &TEMPLATE,
    );
    // The callback array: the stub, then the terminator.
    put64(
        &mut bytes,
        DATA_FILE + (CALLBACKS_RVA - DATA_RVA) as usize,
        IMAGE_BASE + u64::from(TEXT_RVA),
    );

    // Base relocations: the four TLS directory VAs, the callback array entry,
    // and a padding no-op.
    let reloc = RELOC_FILE;
    put32(&mut bytes, reloc, TLS_DIRECTORY_RVA);
    put32(&mut bytes, reloc + 4, 20);
    for (i, offset) in [0u16, 8, 16, 24, 0x70].into_iter().enumerate() {
        put16(&mut bytes, reloc + 8 + i * 2, 0xA000 | offset);
    }
    put16(&mut bytes, reloc + 18, 0);
    bytes
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

static ATTACH: AtomicUsize = AtomicUsize::new(0);
static DETACH: AtomicUsize = AtomicUsize::new(0);
static UNEXPECTED: AtomicUsize = AtomicUsize::new(0);
static CALLBACK_BASE: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn on_tls(hinstance: *mut c_void, reason: u32, _reserved: *mut c_void) {
    CALLBACK_BASE.store(hinstance as usize, Ordering::SeqCst);
    match reason {
        tls::DLL_THREAD_ATTACH => {
            ATTACH.fetch_add(1, Ordering::SeqCst);
        }
        tls::DLL_THREAD_DETACH => {
            DETACH.fetch_add(1, Ordering::SeqCst);
        }
        _ => {
            UNEXPECTED.fetch_add(1, Ordering::SeqCst);
        }
    }
}

fn gs_peb() -> *mut Peb {
    let peb: *mut Peb;
    // SAFETY: reads the GS base (null when no TEB is installed).
    unsafe {
        std::arch::asm!("mov {}, gs:[0x60]", out(reg) peb, options(nostack, readonly, preserves_flags))
    };
    peb
}

fn gs_teb() -> *mut Teb {
    let teb: *mut Teb;
    // SAFETY: reads the GS base.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb, options(nostack, readonly, preserves_flags))
    };
    teb
}

/// What one thread saw of its environment.
struct Seen {
    teb: usize,
    self_pointer: usize,
    peb: usize,
    process_id: u64,
    thread_id: u64,
    reported_thread_id: u32,
    stack_base: usize,
    stack_limit: usize,
    deallocation_stack: usize,
    gs_teb: usize,
    gs_tls: usize,
    gs_peb: usize,
    tls_pointer: usize,
    block: usize,
    content: Vec<u8>,
}

fn see(index: u32) -> Seen {
    let teb = teb::current_teb();
    assert!(!teb.is_null(), "install_thread must set GS");
    let array = teb::tls_array();
    let block = unsafe { *array.add(index as usize) };
    assert!(!block.is_null(), "the TLS block must be in the array");
    // The template then the zero fill.
    let content = unsafe {
        std::slice::from_raw_parts(block as *const u8, TEMPLATE.len() + ZERO_FILL as usize)
    }
    .to_vec();
    unsafe {
        Seen {
            teb: teb as usize,
            self_pointer: (*teb).self_pointer as usize,
            peb: (*teb).process_environment_block as usize,
            process_id: (*teb).client_id_process,
            thread_id: (*teb).client_id_thread,
            reported_thread_id: teb::current_thread_id(),
            stack_base: (*teb).stack_base as usize,
            stack_limit: (*teb).stack_limit as usize,
            deallocation_stack: (*teb).deallocation_stack as usize,
            gs_teb: gs_teb() as usize,
            gs_tls: array as usize,
            gs_peb: gs_peb() as usize,
            tls_pointer: (*teb).thread_local_storage_pointer as usize,
            block: block as usize,
            content,
        }
    }
}

#[test]
fn teb_gs_fields_and_process_environment() {
    let _serial = serial();
    let peb = teb::peb();
    assert!(!peb.is_null());

    // The process parameters carry the host's command line and paths.
    // SAFETY: the PEB and its parameters live for the process.
    unsafe {
        let environment = &*peb;
        assert!(!environment.process_parameters.is_null());
        assert!(!environment.ldr.is_null());
        let parameters = &*environment.process_parameters;
        assert!(parameters.command_line.length > 0);
        assert!(parameters.image_path_name.length > 0);
        assert!(!parameters.current_directory.dos_path.buffer.is_null());
        assert!(!parameters.environment.is_null());
        let ldr = &*environment.ldr;
        let head = &ldr.in_load_order_module_list as *const _ as usize;
        assert_eq!(ldr.in_load_order_module_list.flink as usize, head);
        assert_eq!(ldr.in_load_order_module_list.blink as usize, head);
    }

    teb::set_main_image_base(0x1_2345_0000);
    let main = teb::install_main().expect("install main");
    assert!(main.is_main());
    assert_eq!(main.teb(), teb::current_teb());
    assert_eq!(main.peb(), peb);
    assert_eq!(gs_peb(), peb, "gs:[0x60] must be the process's PEB");
    assert_eq!(gs_teb(), main.teb(), "gs:[0x30] must be the TEB");
    // SAFETY: the installed TEB.
    unsafe {
        let teb = &*main.teb();
        assert_eq!(teb.self_pointer as usize, main.teb() as usize);
        assert_eq!(teb.process_environment_block, peb);
        assert_eq!(teb.client_id_process, u64::from(std::process::id()));
        assert_eq!(teb.client_id_thread, u64::from(teb::current_thread_id()));
        assert!(teb.stack_base as usize > teb.stack_limit as usize);
        assert!(teb.stack_limit as usize >= teb.deallocation_stack as usize);
        assert_eq!((*peb).image_base_address as usize, 0x1_2345_0000);
    }
}

#[test]
fn threads_get_their_own_teb_and_share_the_peb_and_tls_callbacks() {
    let _serial = serial();
    ATTACH.store(0, Ordering::SeqCst);
    DETACH.store(0, Ordering::SeqCst);
    UNEXPECTED.store(0, Ordering::SeqCst);
    CALLBACK_BASE.store(0, Ordering::SeqCst);

    let bytes = synthetic_tls_pe();
    let info = ImageInfo::parse(&bytes).expect("parse");
    let image = map_image(&bytes, "tls-test.dll").expect("map");
    let base = image.base();
    // Point the stub's slot at the Rust callback.
    unsafe { ((base + SLOT_RVA as usize) as *mut u64).write(on_tls as *const () as u64) };
    let index = tls::register_image(base, &info)
        .expect("register TLS")
        .expect("the image has TLS")
        .index();
    // The image's _tls_index got the index.
    let written = unsafe { ((base + INDEX_RVA as usize) as *const u32).read_unaligned() };
    assert_eq!(written, index);

    let peb = teb::peb();
    let (tx, rx) = std::sync::mpsc::channel();
    // Both threads stay attached until both have one, so their TLS blocks
    // are alive at the same time (a freed block could be reused).
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
    let threads: Vec<_> = (0..2)
        .map(|_| {
            let tx = tx.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let environment = teb::install_thread().expect("install thread");
                assert_eq!(environment.peb(), teb::peb());
                let seen = see(index);
                tx.send(seen).expect("send");
                barrier.wait();
                drop(environment); // DLL_THREAD_DETACH
            })
        })
        .collect();
    drop(tx);
    barrier.wait();
    let seen: Vec<Seen> = rx.iter().collect();
    for thread in threads {
        thread.join().expect("thread");
    }

    assert_eq!(seen.len(), 2);
    for s in &seen {
        assert_eq!(s.teb, s.self_pointer, "TEB.Self must be its own address");
        assert_eq!(s.teb, s.gs_teb, "gs:[0x30] must be the TEB");
        assert_eq!(s.peb, peb as usize, "every thread shares the PEB");
        assert_eq!(s.gs_peb, peb as usize, "gs:[0x60] must be the PEB");
        assert_eq!(s.gs_tls, s.tls_pointer, "gs:[0x58] must be the TLS array");
        assert_eq!(s.process_id, u64::from(std::process::id()));
        assert_eq!(s.thread_id, u64::from(s.reported_thread_id));
        assert!(s.stack_base > s.stack_limit);
        assert!(s.stack_limit >= s.deallocation_stack);
        assert_eq!(
            &s.content[..TEMPLATE.len()],
            &TEMPLATE,
            "the TLS template must be copied"
        );
        assert!(
            s.content[TEMPLATE.len()..].iter().all(|&b| b == 0),
            "the zero fill must be zero"
        );
    }
    assert_ne!(seen[0].teb, seen[1].teb, "one TEB per thread");
    assert_ne!(seen[0].block, seen[1].block, "one TLS block per thread");
    assert_eq!(ATTACH.load(Ordering::SeqCst), 2);
    assert_eq!(DETACH.load(Ordering::SeqCst), 2);
    assert_eq!(UNEXPECTED.load(Ordering::SeqCst), 0);
    assert_eq!(CALLBACK_BASE.load(Ordering::SeqCst), base);

    assert!(tls::unregister_image(base));
    // SAFETY: both threads ended, and nothing else uses the image.
    unsafe { assert!(unmap(base)) };
}

#[test]
fn main_thread_tls_is_allocated_without_callbacks() {
    let _serial = serial();
    ATTACH.store(0, Ordering::SeqCst);
    DETACH.store(0, Ordering::SeqCst);

    let bytes = synthetic_tls_pe();
    let info = ImageInfo::parse(&bytes).expect("parse");
    let image = map_image(&bytes, "tls-main-test.dll").expect("map");
    let base = image.base();
    unsafe { ((base + SLOT_RVA as usize) as *mut u64).write(on_tls as *const () as u64) };
    let index = tls::register_image(base, &info)
        .expect("register TLS")
        .expect("the image has TLS")
        .index();

    let main = teb::install_main().expect("install main");
    let array = teb::tls_array();
    let block = unsafe { *array.add(index as usize) };
    assert!(!block.is_null());
    let content = unsafe { std::slice::from_raw_parts(block as *const u8, TEMPLATE.len()) };
    assert_eq!(content, TEMPLATE);
    assert_eq!(
        ATTACH.load(Ordering::SeqCst),
        0,
        "main attach runs no callbacks"
    );
    assert_eq!(DETACH.load(Ordering::SeqCst), 0);
    drop(main);

    assert!(tls::unregister_image(base));
    // SAFETY: no thread runs the image's code.
    unsafe { assert!(unmap(base)) };
}
