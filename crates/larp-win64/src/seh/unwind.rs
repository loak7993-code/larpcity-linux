//! `.pdata` lookup and virtual unwinding of Windows x64 frames.
//!
//! Every PE32+ image built for Windows has an exception directory
//! (`IMAGE_DIRECTORY_ENTRY_EXCEPTION`): a sorted array of
//! `RUNTIME_FUNCTION { BeginAddress, EndAddress, UnwindInfoAddress }`. The
//! `UNWIND_INFO` at each entry records the function's prologue as a list of
//! operations in reverse order, so a faulting frame can be undone one
//! operation at a time to recover the caller's register state.
//!
//! [`register_image`] makes a mapped image's table known; [`unwind_frame`]
//! does one virtual unwind of a [`Context`] (the Windows
//! `RtlVirtualUnwind`), and [`caller_context`] returns a copy unwound once.

use std::sync::Mutex;
use std::sync::MutexGuard;

use larp_pe::ImageInfo;
use larp_pe::layout::dir;

use crate::reader::Reader;
use crate::seh::context::Context;

/// One entry of the exception directory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin_address: u32,
    pub end_address: u32,
    pub unwind_info_address: u32,
}

impl RuntimeFunction {
    fn read(reader: &Reader, rva: u32) -> Option<Self> {
        Some(RuntimeFunction {
            begin_address: reader.u32(rva)?,
            end_address: reader.u32(rva.checked_add(4)?)?,
            unwind_info_address: reader.u32(rva.checked_add(8)?)?,
        })
    }

    /// Whether `rva` lies in this function.
    pub fn contains(&self, rva: u32) -> bool {
        self.begin_address <= rva && rva < self.end_address
    }
}

struct Registered {
    base: usize,
    info: ImageInfo,
    /// `SizeOfHeaders`, so bounded reads can reach the NT headers.
    headers: u32,
}

static IMAGES: Mutex<Vec<Registered>> = Mutex::new(Vec::new());

fn images() -> MutexGuard<'static, Vec<Registered>> {
    IMAGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// `SizeOfHeaders` of the mapped image at `base` (0 if the header is not
/// sane). The image's headers are mapped readable by the mapper.
fn headers_size(base: usize, size_of_image: u32) -> u32 {
    use larp_pe::layout;
    // SAFETY: a mapped image has its DOS and NT headers at these offsets;
    // the offsets are read from the image itself and checked against its
    // mapped size before the second read.
    unsafe {
        let lfanew = ((base + layout::DOS_E_LFANEW) as *const u32).read_unaligned() as usize;
        let optional = lfanew
            .checked_add(layout::NT_SIGNATURE_SIZE + layout::FILE_HEADER_SIZE)
            .filter(|&opt| opt + layout::OPT_SIZE_OF_HEADERS + 4 <= size_of_image as usize);
        let Some(optional) = optional else {
            return 0;
        };
        ((base + optional + layout::OPT_SIZE_OF_HEADERS) as *const u32).read_unaligned()
    }
}

/// Registers the image mapped at `base` so its `.pdata` is searched for
/// faulting addresses; returns whether it was new.
pub fn register_image(base: usize, info: &ImageInfo) -> bool {
    let mut images = images();
    if images.iter().any(|i| i.base == base) {
        return false;
    }
    let headers = headers_size(base, info.size_of_image);
    images.push(Registered {
        base,
        info: info.clone(),
        headers,
    });
    true
}

/// Forgets the image at `base`; returns whether one was registered.
pub fn unregister_image(base: usize) -> bool {
    let mut images = images();
    let Some(at) = images.iter().position(|i| i.base == base) else {
        return false;
    };
    images.remove(at);
    true
}

/// The `RUNTIME_FUNCTION` of `wanted` (an RVA) in the sorted `.pdata` table
/// of `reader`, if one contains it.
fn search(reader: &Reader, wanted: u32) -> Option<RuntimeFunction> {
    let (rva, size) = reader.data_directory(dir::EXCEPTION)?;
    if rva == 0 || size < 12 {
        return None;
    }
    let count = size / 12;
    let (mut low, mut high) = (0u32, count);
    while low < high {
        let middle = low + (high - low) / 2;
        let at = middle
            .checked_mul(12)
            .and_then(|offset| rva.checked_add(offset))?;
        let function = RuntimeFunction::read(reader, at)?;
        if wanted < function.begin_address {
            high = middle;
        } else if wanted >= function.end_address {
            low = middle + 1;
        } else {
            return Some(function);
        }
    }
    None
}

/// The image (`base`, `RUNTIME_FUNCTION`) whose address range contains
/// `rip`, if any is registered there.
pub fn lookup_function(rip: usize) -> Option<(usize, RuntimeFunction)> {
    let images = images();
    for image in images.iter() {
        if rip < image.base || rip >= image.base.wrapping_add(image.info.size_of_image as usize) {
            continue;
        }
        let wanted = u32::try_from(rip - image.base).ok()?;
        let reader = Reader::new(image.base, &image.info, image.headers);
        if let Some(function) = search(&reader, wanted) {
            return Some((image.base, function));
        }
    }
    None
}

/// The base of the registered image that contains `rip`, if any (whether or
/// not there is unwind info for that exact address).
pub fn image_containing(rip: usize) -> Option<usize> {
    images()
        .iter()
        .find(|image| {
            rip >= image.base && rip < image.base.wrapping_add(image.info.size_of_image as usize)
        })
        .map(|image| image.base)
}

/// Why a frame could not be unwound.
#[derive(Debug, thiserror::Error)]
pub enum UnwindError {
    #[error("the unwind information of the function at {rva:#x} is malformed: {what}")]
    Malformed { rva: u32, what: &'static str },
    #[error("the unwind codes are malformed: {what}")]
    MalformedCodes { what: &'static str },
    #[error("unwind operation {operation} at prologue offset {offset} is not supported")]
    Unsupported { operation: u8, offset: u8 },
    #[error("unwind register {index} does not exist")]
    Register { index: u8 },
    #[error("the stack pointer {rsp:#x} is outside the thread's stack")]
    StackOutside { rsp: u64 },
    #[error("the unwind info chain at {rva:#x} is too long (a cycle?)")]
    ChainTooLong { rva: u32 },
}

const UNW_FLAG_EHANDLER: u8 = 1;
const UNW_FLAG_UHANDLER: u8 = 2;
const UNW_FLAG_CHAININFO: u8 = 4;

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
const UWOP_SAVE_NONVOL: u8 = 4;
const UWOP_SAVE_XMM128: u8 = 8;

/// The most chained `UNWIND_INFO`s one frame may follow.
const MAX_CHAIN: usize = 64;

/// A parsed `UNWIND_INFO`.
struct UnwindInfo {
    frame_register: u8,
    frame_offset: u8,
    /// The raw `UNWIND_CODE` array (two bytes per slot).
    codes: Vec<u8>,
    chained: Option<RuntimeFunction>,
}

fn align4(value: u32) -> Option<u32> {
    value.checked_add(3).map(|v| v & !3)
}

impl UnwindInfo {
    fn parse(reader: &Reader, rva: u32) -> Result<Self, UnwindError> {
        let malformed = |what| UnwindError::Malformed { rva, what };
        let header = reader.bytes(rva, 4).ok_or_else(|| malformed("header"))?;
        let version = header[0] & 7;
        let flags = header[0] >> 3;
        if version != 1 && version != 2 {
            return Err(malformed("version"));
        }
        let count = header[2] as u32;
        let frame_register = header[3] & 0xF;
        let frame_offset = header[3] >> 4;
        let codes_at = rva.checked_add(4).ok_or_else(|| malformed("codes"))?;
        let codes = reader
            .bytes(codes_at, count as usize * 2)
            .ok_or_else(|| malformed("codes"))?
            .to_vec();
        let mut at = align4(4 + count * 2).ok_or_else(|| malformed("handler"))?;
        if flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0 {
            at = at.checked_add(4).ok_or_else(|| malformed("handler"))?;
        }
        let chained = if flags & UNW_FLAG_CHAININFO != 0 {
            let chain_at = rva.checked_add(at).ok_or_else(|| malformed("chain"))?;
            Some(RuntimeFunction::read(reader, chain_at).ok_or_else(|| malformed("chain"))?)
        } else {
            None
        };
        Ok(UnwindInfo {
            frame_register,
            frame_offset,
            codes,
            chained,
        })
    }
}

/// The thread's stack `(lowest usable, highest)`, if a TEB is installed.
fn stack_range() -> Option<(u64, u64)> {
    let teb = crate::teb::current_teb();
    if teb.is_null() {
        return None;
    }
    // SAFETY: the TEB is this thread's and alive while installed.
    let (base, limit) = unsafe { ((*teb).stack_base as u64, (*teb).stack_limit as u64) };
    (base > limit && limit != 0).then_some((limit, base))
}

fn stack_read(rsp: u64, len: u64) -> Result<u64, UnwindError> {
    let end = rsp
        .checked_add(len)
        .ok_or(UnwindError::StackOutside { rsp })?;
    if let Some((low, high)) = stack_range()
        && (rsp < low || end > high)
    {
        return Err(UnwindError::StackOutside { rsp });
    }
    // SAFETY: either inside the thread's stack (checked) or, without a TEB,
    // a value the unwinder trusts like Windows' own does; the read is
    // unaligned because unwind offsets need not be aligned.
    Ok(unsafe { (rsp as *const u64).read_unaligned() })
}

fn stack_read_xmm(rsp: u64) -> Result<[u8; 16], UnwindError> {
    let end = rsp
        .checked_add(16)
        .ok_or(UnwindError::StackOutside { rsp })?;
    if let Some((low, high)) = stack_range()
        && (rsp < low || end > high)
    {
        return Err(UnwindError::StackOutside { rsp });
    }
    let mut bytes = [0u8; 16];
    // SAFETY: as `stack_read`; 16 readable bytes.
    unsafe { std::ptr::copy_nonoverlapping(rsp as *const u8, bytes.as_mut_ptr(), 16) };
    Ok(bytes)
}

/// Applies one `UNWIND_INFO`'s operations to `context`, advancing `rsp`.
fn apply(context: &mut Context, rsp: &mut u64, info: &UnwindInfo) -> Result<(), UnwindError> {
    let mut slot = 0usize;
    let slots = info.codes.len() / 2;
    while slot < slots {
        let at = slot * 2;
        let offset = info.codes[at];
        let op_info = info.codes[at + 1];
        let operation = op_info & 0xF;
        let operand = op_info >> 4;
        match operation {
            UWOP_PUSH_NONVOL => {
                let value = stack_read(*rsp, 8)?;
                if !context.set_reg(operand, value) {
                    return Err(UnwindError::Register { index: operand });
                }
                *rsp = rsp.wrapping_add(8);
                slot += 1;
            }
            UWOP_ALLOC_SMALL => {
                *rsp = rsp.wrapping_add(u64::from(operand) * 8 + 8);
                slot += 1;
            }
            UWOP_ALLOC_LARGE => match operand {
                0 => {
                    let raw =
                        info.codes
                            .get(at + 2..at + 4)
                            .ok_or(UnwindError::MalformedCodes {
                                what: "alloc large size",
                            })?;
                    let size = u64::from(u16::from_le_bytes([raw[0], raw[1]])) * 8;
                    *rsp = rsp.wrapping_add(size);
                    slot += 2;
                }
                1 => {
                    let raw =
                        info.codes
                            .get(at + 2..at + 6)
                            .ok_or(UnwindError::MalformedCodes {
                                what: "alloc large size",
                            })?;
                    let size = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as u64;
                    *rsp = rsp.wrapping_add(size);
                    slot += 3;
                }
                _ => {
                    return Err(UnwindError::MalformedCodes {
                        what: "alloc large operand",
                    });
                }
            },
            UWOP_SET_FPREG => {
                if info.frame_register == 0 {
                    return Err(UnwindError::MalformedCodes {
                        what: "set fpreg without a frame register",
                    });
                }
                let frame = context
                    .reg(info.frame_register)
                    .ok_or(UnwindError::Register {
                        index: info.frame_register,
                    })?;
                *rsp = frame.wrapping_sub(u64::from(info.frame_offset) * 16);
                slot += 1;
            }
            UWOP_SAVE_NONVOL => {
                let raw = info
                    .codes
                    .get(at + 2..at + 4)
                    .ok_or(UnwindError::MalformedCodes {
                        what: "save nonvol offset",
                    })?;
                let offset = u64::from(u16::from_le_bytes([raw[0], raw[1]])) * 8;
                let value = stack_read(rsp.wrapping_add(offset), 8)?;
                if !context.set_reg(operand, value) {
                    return Err(UnwindError::Register { index: operand });
                }
                slot += 2;
            }
            UWOP_SAVE_XMM128 => {
                let raw = info
                    .codes
                    .get(at + 2..at + 4)
                    .ok_or(UnwindError::MalformedCodes {
                        what: "save xmm offset",
                    })?;
                let offset = u64::from(u16::from_le_bytes([raw[0], raw[1]])) * 16;
                let bytes = stack_read_xmm(rsp.wrapping_add(offset))?;
                let low = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
                let high = i64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
                if !context.set_xmm(operand, crate::seh::context::M128A { low, high }) {
                    return Err(UnwindError::Register { index: operand });
                }
                slot += 2;
            }
            _ => return Err(UnwindError::Unsupported { operation, offset }),
        }
    }
    Ok(())
}

/// Unwinds `context` by one frame: its prologue is undone from the image's
/// `.pdata` (a function with no entry is treated as a leaf) and its return
/// address becomes the new RIP.
pub fn unwind_frame(context: &mut Context) -> Result<(), UnwindError> {
    let rip = context.rip as usize;
    let images = images();
    let found = images.iter().find_map(|image| {
        if rip < image.base || rip >= image.base.wrapping_add(image.info.size_of_image as usize) {
            return None;
        }
        let wanted = u32::try_from(rip - image.base).ok()?;
        let reader = Reader::new(image.base, &image.info, image.headers);
        search(&reader, wanted).map(|function| (reader, function))
    });
    let Some((reader, function)) = found else {
        // Leaf function: the return address is at the top of the stack.
        let return_address = stack_read(context.rsp, 8)?;
        context.rip = return_address;
        context.rsp = context.rsp.wrapping_add(8);
        return Ok(());
    };

    let mut rsp = context.rsp;
    let mut unwind_rva = function.unwind_info_address;
    for chain in 0..=MAX_CHAIN {
        if unwind_rva == 0 {
            return Err(UnwindError::MalformedCodes {
                what: "no unwind info",
            });
        }
        let info = UnwindInfo::parse(&reader, unwind_rva)?;
        apply(context, &mut rsp, &info)?;
        match info.chained {
            Some(chained) => unwind_rva = chained.unwind_info_address,
            None => {
                let return_address = stack_read(rsp, 8)?;
                context.rip = return_address;
                context.rsp = rsp.wrapping_add(8);
                return Ok(());
            }
        }
        if chain == MAX_CHAIN {
            return Err(UnwindError::ChainTooLong { rva: unwind_rva });
        }
    }
    unreachable!("the loop returns at MAX_CHAIN")
}

/// A copy of `context` unwound by one frame (the caller's context).
pub fn caller_context(context: &Context) -> Result<Context, UnwindError> {
    let mut caller = *context;
    unwind_frame(&mut caller)?;
    Ok(caller)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align4_rounds_up() {
        assert_eq!(align4(0), Some(0));
        assert_eq!(align4(1), Some(4));
        assert_eq!(align4(4), Some(4));
        assert_eq!(align4(5), Some(8));
        assert_eq!(align4(u32::MAX), None);
    }

    #[test]
    fn runtime_function_contains_its_range() {
        let function = RuntimeFunction {
            begin_address: 0x1000,
            end_address: 0x1100,
            unwind_info_address: 0x2000,
        };
        assert!(!function.contains(0xFFF));
        assert!(function.contains(0x1000));
        assert!(function.contains(0x10FF));
        assert!(!function.contains(0x1100));
    }

    fn info(codes: Vec<u8>) -> UnwindInfo {
        UnwindInfo {
            frame_register: 0,
            frame_offset: 0,
            codes,
            chained: None,
        }
    }

    #[test]
    fn push_nonvol_restores_the_register_and_advances() {
        let mut stack = [0u64; 4];
        stack[0] = 0x1234_5678;
        let mut context = Context::default();
        let mut rsp = stack.as_ptr() as u64;
        apply(&mut context, &mut rsp, &info(vec![0x04, 0x50])).unwrap();
        assert_eq!(context.rbp, 0x1234_5678);
        assert_eq!(rsp, stack.as_ptr() as u64 + 8);
    }

    #[test]
    fn save_nonvol_reads_its_stack_slot() {
        let mut stack = [0u64; 4];
        stack[2] = 0xABCD;
        let mut context = Context::default();
        let mut rsp = stack.as_ptr() as u64;
        // SAVE_NONVOL rbx at [rsp + 2*8].
        apply(&mut context, &mut rsp, &info(vec![0x04, 0x34, 0x02, 0x00])).unwrap();
        assert_eq!(context.rbx, 0xABCD);
        assert_eq!(rsp, stack.as_ptr() as u64, "a save does not move the stack");
    }

    #[test]
    fn save_xmm128_reads_sixteen_bytes() {
        let mut stack = [0u64; 8];
        stack[4] = 0x1111;
        stack[5] = 0x2222;
        let mut context = Context::default();
        let mut rsp = stack.as_ptr() as u64;
        // SAVE_XMM128 xmm1 at [rsp + 2*16].
        apply(&mut context, &mut rsp, &info(vec![0x04, 0x18, 0x02, 0x00])).unwrap();
        let xmm = context.xmm(1).expect("xmm1");
        assert_eq!((xmm.low, xmm.high), (0x1111, 0x2222));
    }

    #[test]
    fn alloc_large_small_and_far_forms() {
        let stack = [0u64; 4];
        let mut context = Context::default();
        let start = stack.as_ptr() as u64;
        let mut rsp = start;
        // ALLOC_LARGE, 16-bit size: 0x10 * 8.
        apply(&mut context, &mut rsp, &info(vec![0x04, 0x01, 0x10, 0x00])).unwrap();
        assert_eq!(rsp, start + 0x80);
        // ALLOC_LARGE, 32-bit size.
        let mut rsp = start;
        apply(
            &mut context,
            &mut rsp,
            &info(vec![0x04, 0x11, 0x00, 0x01, 0x00, 0x00]),
        )
        .unwrap();
        assert_eq!(rsp, start + 0x100);
        // ALLOC_SMALL: operand * 8 + 8.
        let mut rsp = start;
        apply(&mut context, &mut rsp, &info(vec![0x04, 0x22])).unwrap();
        assert_eq!(rsp, start + 0x18);
    }

    #[test]
    fn unsupported_operation_is_reported() {
        let stack = [0u64; 4];
        let mut context = Context::default();
        let mut rsp = stack.as_ptr() as u64;
        // UWOP_PUSH_MACHFRAME is not implemented.
        let error = apply(&mut context, &mut rsp, &info(vec![0x04, 0x0A])).unwrap_err();
        assert!(matches!(
            error,
            UnwindError::Unsupported {
                operation: 10,
                offset: 4
            }
        ));
    }

    #[test]
    fn a_leaf_frame_pops_its_return_address() {
        let mut stack = [0u64; 4];
        stack[0] = 0xDEAD_BEEF;
        let mut context = Context {
            rip: 0x1111_2222_3333_4444,
            rsp: stack.as_ptr() as u64,
            ..Context::default()
        };
        unwind_frame(&mut context).unwrap();
        assert_eq!(context.rip, 0xDEAD_BEEF);
        assert_eq!(context.rsp, stack.as_ptr() as u64 + 8);
    }
}
