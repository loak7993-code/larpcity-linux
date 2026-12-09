//! Static TLS of natively mapped PE images.
//!
//! A PE image with a TLS directory gets one TLS index and, on every thread
//! that runs its code, one block of thread-local storage: the image's TLS
//! template followed by `SizeOfZeroFill` zero bytes. The thread's blocks are
//! reachable the Windows way: `gs:[0x58]` is the array of block pointers and
//! the image's `_tls_index` (`IMAGE_TLS_DIRECTORY64::AddressOfIndex`) selects
//! the slot.
//!
//! [`register_image`] reads the mapped image's TLS directory, assigns the
//! index and writes it where the image's code reads it. [`attach`] is called
//! by [`crate::teb::install_thread`]/[`crate::teb::install_main`]: it
//! allocates the blocks of the current thread and, for ordinary threads,
//! runs the images' TLS callbacks with `DLL_THREAD_ATTACH` /
//! `DLL_THREAD_DETACH` (the Win64 ABI callbacks named by the TLS
//! directory).

use std::cell::RefCell;
use std::ffi::c_void;
use std::io;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use larp_pe::ImageInfo;

/// `DLL_PROCESS_ATTACH`.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_THREAD_ATTACH`.
pub const DLL_THREAD_ATTACH: u32 = 2;
/// `DLL_THREAD_DETACH`.
pub const DLL_THREAD_DETACH: u32 = 3;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;

/// `IMAGE_TLS_DIRECTORY64` field offsets.
const TLS64_START_ADDRESS_OF_RAW_DATA: usize = 0;
const TLS64_END_ADDRESS_OF_RAW_DATA: usize = 8;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
const TLS64_ADDRESS_OF_CALLBACKS: usize = 24;
const TLS64_SIZE_OF_ZERO_FILL: usize = 32;
const TLS64_CHARACTERISTICS: usize = 36;
/// Size of `IMAGE_TLS_DIRECTORY64`.
const TLS64_SIZE: u32 = 40;

/// The most TLS indices Windows supports (64 inline slots plus 1024 in the
/// expansion array).
pub const MAX_TLS_INDEX: u32 = 1088;
/// The most callbacks we read from one image's callback array.
const MAX_CALLBACKS: usize = 256;
/// The largest TLS template (raw data + zero fill) we allocate.
const MAX_TEMPLATE: usize = 16 << 20;

/// A TLS index assigned to a registered image (`_tls_index`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsIndex(u32);

impl TlsIndex {
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A TLS callback, as the TLS directory names it: `extern "win64"` code.
pub type TlsCallback = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void);

/// Why an image's static TLS could not be registered or a thread's blocks
/// could not be made.
#[derive(Debug, thiserror::Error)]
pub enum TlsError {
    #[error("the image's TLS directory at {rva:#x} is outside the image")]
    Directory { rva: u32 },
    #[error("the image's TLS field {field} points outside the image ({value:#x})")]
    Pointer { field: &'static str, value: usize },
    #[error("the image's TLS template at {start:#x}..{end:#x} is invalid")]
    Template { start: usize, end: usize },
    #[error("the template of {size} bytes is larger than the {max} bytes we accept")]
    TooLarge { size: usize, max: usize },
    #[error("no TLS index is left (all {MAX_TLS_INDEX} are used)")]
    IndexExhausted,
    #[error("cannot allocate a TLS block: {0}")]
    Allocate(io::Error),
    #[error("this thread has no TEB: install one first")]
    NoTeb,
}

/// One registered image's static TLS.
struct Module {
    base: usize,
    index: u32,
    /// The TLS template: copied into each thread's block.
    template: Vec<u8>,
    zero_fill: usize,
    /// Absolute callback addresses, in call order.
    callbacks: Vec<usize>,
}

static MODULES: Mutex<Vec<Module>> = Mutex::new(Vec::new());
static NEXT_INDEX: AtomicU32 = AtomicU32::new(0);

fn modules() -> MutexGuard<'static, Vec<Module>> {
    MODULES.lock().unwrap_or_else(|e| e.into_inner())
}

fn read_u64(at: usize) -> u64 {
    // SAFETY: the caller checked that the address lies inside a mapped image
    // (or is a relocated pointer of it); unaligned reads are fine on x86-64.
    unsafe { (at as *const u64).read_unaligned() }
}

fn read_u32(at: usize) -> u32 {
    // SAFETY: as `read_u64`.
    unsafe { (at as *const u32).read_unaligned() }
}

/// Registers the static TLS of the image mapped at `base`.
///
/// The index is written to the image's `_tls_index`, and the returned one
/// selects its block in `gs:[0x58]` on every thread.
pub fn register_image(base: usize, info: &ImageInfo) -> Result<Option<TlsIndex>, TlsError> {
    if info.tls.is_none() {
        return Ok(None);
    }
    let mut modules = modules();
    if let Some(module) = modules.iter().find(|m| m.base == base) {
        return Ok(Some(TlsIndex(module.index)));
    }
    let directory_rva = info.tls.as_ref().expect("checked above").directory_rva;
    if directory_rva
        .checked_add(TLS64_SIZE)
        .is_none_or(|end| end > info.size_of_image)
    {
        return Err(TlsError::Directory { rva: directory_rva });
    }
    let directory = base + directory_rva as usize;
    let start = read_u64(directory + TLS64_START_ADDRESS_OF_RAW_DATA) as usize;
    let end = read_u64(directory + TLS64_END_ADDRESS_OF_RAW_DATA) as usize;
    let index_slot = read_u64(directory + TLS64_ADDRESS_OF_INDEX) as usize;
    let callbacks_slot = read_u64(directory + TLS64_ADDRESS_OF_CALLBACKS) as usize;
    let zero_fill = read_u32(directory + TLS64_SIZE_OF_ZERO_FILL) as usize;
    let _characteristics = read_u32(directory + TLS64_CHARACTERISTICS);

    let image_end = base.saturating_add(info.size_of_image as usize);
    let in_image = |address: usize, len: usize| {
        address >= base && address.checked_add(len).is_some_and(|end| end <= image_end)
    };
    if end < start {
        return Err(TlsError::Template { start, end });
    }
    let raw = if start == 0 { 0 } else { end - start };
    if raw != 0 && !in_image(start, raw) {
        return Err(TlsError::Template { start, end });
    }
    if index_slot != 0 && !in_image(index_slot, 4) {
        return Err(TlsError::Pointer {
            field: "AddressOfIndex",
            value: index_slot,
        });
    }
    if callbacks_slot != 0 && !in_image(callbacks_slot, 8) {
        return Err(TlsError::Pointer {
            field: "AddressOfCallbacks",
            value: callbacks_slot,
        });
    }
    if raw.saturating_add(zero_fill) > MAX_TEMPLATE {
        return Err(TlsError::TooLarge {
            size: raw + zero_fill,
            max: MAX_TEMPLATE,
        });
    }
    // The template is in the image (relocated to `base` by the mapper).
    let template = if raw == 0 {
        Vec::new()
    } else {
        // SAFETY: `start..end` is the image's own TLS raw-data range.
        unsafe { std::slice::from_raw_parts(start as *const u8, raw) }.to_vec()
    };

    // The callbacks: the mapped array when it is there, else the ones the
    // file parser found (a prepared image's array pointer is cleared so the
    // OS does not call them; the loader calls them itself).
    let mut callbacks = Vec::new();
    if callbacks_slot != 0 {
        for i in 0..MAX_CALLBACKS {
            let at = callbacks_slot + i * 8;
            if !in_image(at, 8) {
                break;
            }
            let callback = read_u64(at) as usize;
            if callback == 0 {
                break;
            }
            callbacks.push(callback);
        }
    }
    if callbacks.is_empty()
        && let Some(tls) = &info.tls
    {
        callbacks.extend(tls.callback_rvas.iter().map(|&rva| base + rva as usize));
    }

    let index = NEXT_INDEX.fetch_add(1, Ordering::SeqCst);
    if index >= MAX_TLS_INDEX {
        return Err(TlsError::IndexExhausted);
    }
    if index_slot != 0 {
        // SAFETY: `AddressOfIndex` is a pointer into the image's writable
        // data (the loader relocated it); no thread reads it yet for this
        // image.
        unsafe { (index_slot as *mut u32).write(index) };
    }
    let callback_count = callbacks.len();
    modules.push(Module {
        base,
        index,
        template,
        zero_fill,
        callbacks,
    });
    tracing::debug!(
        base = format_args!("{base:#x}"),
        index,
        callbacks = callback_count,
        "static TLS registered"
    );
    Ok(Some(TlsIndex(index)))
}

/// Forgets the static TLS of the image at `base`; returns whether one was
/// registered.
pub fn unregister_image(base: usize) -> bool {
    let mut modules = modules();
    let Some(at) = modules.iter().position(|m| m.base == base) else {
        return false;
    };
    modules.remove(at);
    true
}

/// The TLS index of the image at `base`, if registered.
pub fn image_index(base: usize) -> Option<TlsIndex> {
    modules()
        .iter()
        .find(|m| m.base == base)
        .map(|m| TlsIndex(m.index))
}

fn allocate(size: usize) -> Result<*mut u8, TlsError> {
    // One page minimum, so the mapping can always be released.
    let page = 4096usize;
    let len = size.max(1).next_multiple_of(page);
    // SAFETY: a fresh anonymous mapping, checked before use.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(TlsError::Allocate(io::Error::last_os_error()));
    }
    Ok(p.cast())
}

/// The static-TLS blocks of one thread.
struct Block {
    /// The image's base, which its callbacks receive as `hinstance`.
    base: usize,
    /// The `gs:[0x58]` slot holding the block.
    slot: *mut *mut c_void,
    memory: *mut u8,
    len: usize,
    callbacks: Vec<usize>,
}

/// The static-TLS state of one thread: its blocks, and whether it is the
/// process's first thread (whose blocks live for the process).
pub struct ThreadTls {
    blocks: Vec<Block>,
    main: bool,
}

// Not `Send`: the blocks belong to the thread that attached them.

impl ThreadTls {
    /// Runs the images' TLS callbacks with `reason` (in registration order).
    fn call(&self, reason: u32) {
        for block in &self.blocks {
            for &callback in &block.callbacks {
                // SAFETY: the TLS directory's callback pointers are code with
                // the Win64 TLS callback ABI, and the image is mapped.
                let callback: TlsCallback = unsafe { std::mem::transmute(callback) };
                // SAFETY: forwarded from the image's own TLS directory.
                unsafe { callback(block.base as *mut c_void, reason, std::ptr::null_mut()) };
            }
        }
    }

    /// Runs `DLL_THREAD_DETACH` (in reverse registration order), clears the
    /// thread's slots and releases its blocks.
    pub fn detach(self) {
        if self.main {
            return; // leaked for the process's life
        }
        for block in self.blocks.iter().rev() {
            detach_block(block);
        }
        // Images attached to this thread after it started (a DLL the title
        // loaded at run time) are detached too, in reverse attach order.
        let late = LATE.with(|late| std::mem::take(&mut *late.borrow_mut()));
        for block in late.iter().rev() {
            detach_block(block);
        }
    }
}

fn detach_block(block: &Block) {
    for &callback in &block.callbacks {
        // SAFETY: as in `ThreadTls::call`.
        let callback: TlsCallback = unsafe { std::mem::transmute(callback) };
        // SAFETY: as in `ThreadTls::call`.
        unsafe {
            callback(
                block.base as *mut c_void,
                DLL_THREAD_DETACH,
                std::ptr::null_mut(),
            )
        };
    }
    // SAFETY: the slot is this thread's, and the block is ours.
    unsafe {
        block.slot.write(std::ptr::null_mut());
        libc::munmap(block.memory.cast(), block.len);
    }
}

thread_local! {
    /// Blocks attached after the thread's environment was installed: an
    /// image loaded at run time. Freed with the thread's own blocks.
    static LATE: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
}

/// Attaches the static TLS of the image at `base` to the calling thread if
/// it is not there yet; returns whether a block was made.
///
/// The image's TLS callbacks are not run here: the loader runs them right
/// after (with `DLL_PROCESS_ATTACH` for a DLL). Nothing happens on a thread
/// with no TEB.
pub fn attach_for_current_thread(base: usize) -> Result<bool, TlsError> {
    let teb = crate::teb::current_teb();
    if teb.is_null() {
        return Ok(false);
    }
    let modules = modules();
    let Some(module) = modules.iter().find(|m| m.base == base) else {
        return Ok(false);
    };
    let Some(slot) = crate::teb::tls_slot(teb, module.index) else {
        return Err(TlsError::IndexExhausted);
    };
    // SAFETY: the slot is this thread's.
    if !unsafe { *slot }.is_null() {
        return Ok(false);
    }
    let size = module.template.len() + module.zero_fill;
    let memory = allocate(size)?;
    // SAFETY: the block is `size` bytes; the template fits and the rest is
    // zero (mmap).
    unsafe {
        std::ptr::copy_nonoverlapping(module.template.as_ptr(), memory, module.template.len());
        slot.write(memory.cast());
    }
    let block = Block {
        base: module.base,
        slot,
        memory,
        len: size.max(1).next_multiple_of(4096),
        callbacks: module.callbacks.clone(),
    };
    drop(modules);
    LATE.with(|late| late.borrow_mut().push(block));
    Ok(true)
}

/// Attaches the static TLS of every registered image to the calling thread.
/// For the process's main thread (`main`) the blocks are allocated but no
/// callbacks run: the loader runs each image's `DLL_PROCESS_ATTACH`
/// callbacks itself. For any other thread the callbacks run with
/// `DLL_THREAD_ATTACH`, and [`ThreadTls::detach`] runs `DLL_THREAD_DETACH`.
///
/// `slot` finds the thread's `gs:[0x58]` slot for an index (the TEB owns the
/// inline and expansion arrays).
pub fn attach(
    main: bool,
    slot: fn(*mut crate::teb::Teb, u32) -> Option<*mut *mut c_void>,
) -> Result<ThreadTls, TlsError> {
    let teb = crate::teb::current_teb();
    if teb.is_null() {
        return Err(TlsError::NoTeb);
    }
    let modules = modules();
    let mut blocks = Vec::with_capacity(modules.len());
    for module in modules.iter() {
        let Some(slot) = slot(teb, module.index) else {
            release(&mut blocks);
            return Err(TlsError::IndexExhausted);
        };
        let size = module.template.len() + module.zero_fill;
        let memory = match allocate(size) {
            Ok(memory) => memory,
            Err(error) => {
                release(&mut blocks);
                return Err(error);
            }
        };
        // SAFETY: the block is `size` bytes; the template fits it and the
        // rest is already zero (mmap).
        unsafe {
            std::ptr::copy_nonoverlapping(module.template.as_ptr(), memory, module.template.len());
            slot.write(memory.cast());
        }
        blocks.push(Block {
            base: module.base,
            slot,
            memory,
            len: size.max(1).next_multiple_of(4096),
            callbacks: module.callbacks.clone(),
        });
    }
    drop(modules);
    let tls = ThreadTls { blocks, main };
    if !main {
        tls.call(DLL_THREAD_ATTACH);
    }
    Ok(tls)
}

fn release(blocks: &mut Vec<Block>) {
    for block in blocks.drain(..) {
        // SAFETY: the block was allocated by `allocate` and its slot is the
        // thread's.
        unsafe {
            block.slot.write(std::ptr::null_mut());
            libc::munmap(block.memory.cast(), block.len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_limit_is_windows() {
        assert_eq!(MAX_TLS_INDEX, 64 + 1024);
    }
}
