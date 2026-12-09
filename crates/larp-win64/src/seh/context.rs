//! The Windows x64 `CONTEXT`, `EXCEPTION_RECORD` and `EXCEPTION_POINTERS`,
//! and their conversion from a Linux `ucontext_t`.
//!
//! The layout is Windows' own (`CONTEXT` is 0x4D0 bytes, XMM0 at 0x1A0, RIP
//! at 0xF8), so title code and handlers see the fields where they expect
//! them. The signal handler fills it from the `ucontext_t` the kernel
//! delivers and, when a handler resumes execution, writes the (possibly
//! modified) registers back.

use std::ffi::c_void;

/// `CONTEXT_AMD64`.
pub const CONTEXT_AMD64: u32 = 0x0010_0000;
/// `CONTEXT_CONTROL`.
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x1;
/// `CONTEXT_INTEGER`.
pub const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x2;
/// `CONTEXT_SEGMENTS`.
pub const CONTEXT_SEGMENTS: u32 = CONTEXT_AMD64 | 0x4;
/// `CONTEXT_FLOATING_POINT`.
pub const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x8;
/// `CONTEXT_DEBUG_REGISTERS`.
pub const CONTEXT_DEBUG_REGISTERS: u32 = CONTEXT_AMD64 | 0x10;
/// `CONTEXT_FULL`.
pub const CONTEXT_FULL: u32 = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

/// A 128-bit value (one XMM register or x87/SSE save slot).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct M128A {
    pub low: u64,
    pub high: i64,
}

impl M128A {
    fn from_xmm(reg: &libc::_libc_xmmreg) -> Self {
        let e = reg.element;
        M128A {
            low: u64::from(e[0]) | u64::from(e[1]) << 32,
            high: (u64::from(e[2]) | u64::from(e[3]) << 32) as i64,
        }
    }

    fn write_xmm(self, reg: &mut libc::_libc_xmmreg) {
        let low = self.low;
        let high = self.high as u64;
        reg.element = [
            low as u32,
            (low >> 32) as u32,
            high as u32,
            (high >> 32) as u32,
        ];
    }
}

/// `XMM_SAVE_AREA32`: the floating-point save area of the CONTEXT (the
/// FXSAVE layout).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct XmmSaveArea32 {
    pub control_word: u16,
    pub status_word: u16,
    pub tag_word: u8,
    pub reserved1: u8,
    pub error_opcode: u16,
    pub error_offset: u32,
    pub error_selector: u16,
    pub reserved2: u16,
    pub data_offset: u32,
    pub data_selector: u16,
    pub reserved3: u16,
    pub mx_csr: u32,
    pub mx_csr_mask: u32,
    pub float_registers: [M128A; 8],
    pub xmm_registers: [M128A; 16],
    pub reserved4: [u8; 96],
}

impl Default for XmmSaveArea32 {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is a valid value.
        unsafe { std::mem::zeroed() }
    }
}

/// The Windows x64 `CONTEXT`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub p1_home: u64,
    pub p2_home: u64,
    pub p3_home: u64,
    pub p4_home: u64,
    pub p5_home: u64,
    pub p6_home: u64,
    pub context_flags: u32,
    pub mx_csr: u32,
    pub seg_cs: u16,
    pub seg_ds: u16,
    pub seg_es: u16,
    pub seg_fs: u16,
    pub seg_gs: u16,
    pub seg_ss: u16,
    pub eflags: u32,
    pub dr0: u64,
    pub dr1: u64,
    pub dr2: u64,
    pub dr3: u64,
    pub dr6: u64,
    pub dr7: u64,
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub flt_save: XmmSaveArea32,
    pub vector_register: [M128A; 26],
    pub vector_control: u64,
    pub debug_control: u64,
    pub last_branch_to_rip: u64,
    pub last_branch_from_rip: u64,
    pub last_exception_to_rip: u64,
    pub last_exception_from_rip: u64,
}

// The offsets handlers and title code hardcode.
const _: () = {
    assert!(std::mem::offset_of!(Context, context_flags) == 0x30);
    assert!(std::mem::offset_of!(Context, mx_csr) == 0x34);
    assert!(std::mem::offset_of!(Context, seg_cs) == 0x38);
    assert!(std::mem::offset_of!(Context, eflags) == 0x44);
    assert!(std::mem::offset_of!(Context, rax) == 0x78);
    assert!(std::mem::offset_of!(Context, rcx) == 0x80);
    assert!(std::mem::offset_of!(Context, rdx) == 0x88);
    assert!(std::mem::offset_of!(Context, rbx) == 0x90);
    assert!(std::mem::offset_of!(Context, rsp) == 0x98);
    assert!(std::mem::offset_of!(Context, rbp) == 0xA0);
    assert!(std::mem::offset_of!(Context, rsi) == 0xA8);
    assert!(std::mem::offset_of!(Context, rdi) == 0xB0);
    assert!(std::mem::offset_of!(Context, r8) == 0xB8);
    assert!(std::mem::offset_of!(Context, r15) == 0xF0);
    assert!(std::mem::offset_of!(Context, rip) == 0xF8);
    assert!(std::mem::offset_of!(Context, flt_save) == 0x100);
    assert!(std::mem::offset_of!(Context, vector_register) == 0x300);
    assert!(std::mem::size_of::<Context>() == 0x4D0);
    assert!(std::mem::offset_of!(XmmSaveArea32, mx_csr) == 0x18);
    assert!(std::mem::offset_of!(XmmSaveArea32, float_registers) == 0x20);
    assert!(std::mem::offset_of!(XmmSaveArea32, xmm_registers) == 0xA0);
    assert!(std::mem::size_of::<XmmSaveArea32>() == 0x200);
};

impl Default for Context {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is a valid value.
        unsafe { std::mem::zeroed() }
    }
}

impl Context {
    /// The register `index` in the Win64 unwind numbering (`RAX` 0, `RCX`
    /// 1, ..., `R15` 15).
    pub fn reg(&self, index: u8) -> Option<u64> {
        Some(match index {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            8 => self.r8,
            9 => self.r9,
            10 => self.r10,
            11 => self.r11,
            12 => self.r12,
            13 => self.r13,
            14 => self.r14,
            15 => self.r15,
            _ => return None,
        })
    }

    /// Sets register `index` (see [`Self::reg`]).
    pub fn set_reg(&mut self, index: u8, value: u64) -> bool {
        let slot = match index {
            0 => &mut self.rax,
            1 => &mut self.rcx,
            2 => &mut self.rdx,
            3 => &mut self.rbx,
            4 => &mut self.rsp,
            5 => &mut self.rbp,
            6 => &mut self.rsi,
            7 => &mut self.rdi,
            8 => &mut self.r8,
            9 => &mut self.r9,
            10 => &mut self.r10,
            11 => &mut self.r11,
            12 => &mut self.r12,
            13 => &mut self.r13,
            14 => &mut self.r14,
            15 => &mut self.r15,
            _ => return false,
        };
        *slot = value;
        true
    }

    /// XMM register `index` (0-15).
    pub fn xmm(&self, index: u8) -> Option<M128A> {
        self.flt_save.xmm_registers.get(usize::from(index)).copied()
    }

    /// Sets XMM register `index` (0-15).
    pub fn set_xmm(&mut self, index: u8, value: M128A) -> bool {
        match self.flt_save.xmm_registers.get_mut(usize::from(index)) {
            Some(slot) => {
                *slot = value;
                true
            }
            None => false,
        }
    }

    /// Builds a CONTEXT from the `ucontext_t` of a Linux signal.
    ///
    /// # Safety
    /// `uc` points at the `ucontext_t` the kernel passed to a signal handler.
    pub unsafe fn from_ucontext(uc: &libc::ucontext_t) -> Context {
        let m = &uc.uc_mcontext;
        let g = |reg: libc::c_int| m.gregs[reg as usize] as u64;
        let mut context = Context {
            context_flags: CONTEXT_FULL,
            eflags: g(libc::REG_EFL) as u32,
            seg_cs: g(libc::REG_CSGSFS) as u16,
            seg_gs: (g(libc::REG_CSGSFS) >> 16) as u16,
            seg_fs: (g(libc::REG_CSGSFS) >> 32) as u16,
            seg_ss: (g(libc::REG_CSGSFS) >> 48) as u16,
            rax: g(libc::REG_RAX),
            rcx: g(libc::REG_RCX),
            rdx: g(libc::REG_RDX),
            rbx: g(libc::REG_RBX),
            rsp: g(libc::REG_RSP),
            rbp: g(libc::REG_RBP),
            rsi: g(libc::REG_RSI),
            rdi: g(libc::REG_RDI),
            r8: g(libc::REG_R8),
            r9: g(libc::REG_R9),
            r10: g(libc::REG_R10),
            r11: g(libc::REG_R11),
            r12: g(libc::REG_R12),
            r13: g(libc::REG_R13),
            r14: g(libc::REG_R14),
            r15: g(libc::REG_R15),
            rip: g(libc::REG_RIP),
            ..Context::default()
        };
        if !m.fpregs.is_null() {
            // SAFETY: the kernel filled the floating-point state of this
            // signal frame.
            let fp = unsafe { &*m.fpregs };
            context.mx_csr = fp.mxcsr;
            context.flt_save.mx_csr = fp.mxcsr;
            for (i, reg) in fp._xmm.iter().enumerate() {
                context.flt_save.xmm_registers[i] = M128A::from_xmm(reg);
            }
        }
        context
    }

    /// Writes the registers (as a handler may have changed them) back into
    /// the signal frame, so returning from the handler resumes with them.
    ///
    /// # Safety
    /// `uc` is the live `ucontext_t` of the running signal handler.
    pub unsafe fn write_ucontext(&self, uc: &mut libc::ucontext_t) {
        let m = &mut uc.uc_mcontext;
        let mut set = |reg: libc::c_int, value: u64| m.gregs[reg as usize] = value as libc::greg_t;
        set(libc::REG_RAX, self.rax);
        set(libc::REG_RCX, self.rcx);
        set(libc::REG_RDX, self.rdx);
        set(libc::REG_RBX, self.rbx);
        set(libc::REG_RSP, self.rsp);
        set(libc::REG_RBP, self.rbp);
        set(libc::REG_RSI, self.rsi);
        set(libc::REG_RDI, self.rdi);
        set(libc::REG_R8, self.r8);
        set(libc::REG_R9, self.r9);
        set(libc::REG_R10, self.r10);
        set(libc::REG_R11, self.r11);
        set(libc::REG_R12, self.r12);
        set(libc::REG_R13, self.r13);
        set(libc::REG_R14, self.r14);
        set(libc::REG_R15, self.r15);
        set(libc::REG_RIP, self.rip);
        set(libc::REG_EFL, u64::from(self.eflags));
        let segments = u64::from(self.seg_cs)
            | u64::from(self.seg_gs) << 16
            | u64::from(self.seg_fs) << 32
            | u64::from(self.seg_ss) << 48;
        set(libc::REG_CSGSFS, segments);
        if !m.fpregs.is_null() {
            // SAFETY: as in `from_ucontext`.
            let fp = unsafe { &mut *m.fpregs };
            fp.mxcsr = self.flt_save.mx_csr;
            for (i, reg) in fp._xmm.iter_mut().enumerate() {
                self.flt_save.xmm_registers[i].write_xmm(reg);
            }
        }
    }
}

/// The Windows x64 `EXCEPTION_RECORD`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: *mut ExceptionRecord,
    pub exception_address: *mut c_void,
    pub number_parameters: u32,
    pub exception_information: [u64; 15],
}

impl Default for ExceptionRecord {
    fn default() -> Self {
        ExceptionRecord {
            exception_code: 0,
            exception_flags: 0,
            exception_record: std::ptr::null_mut(),
            exception_address: std::ptr::null_mut(),
            number_parameters: 0,
            exception_information: [0; 15],
        }
    }
}

/// The Windows x64 `EXCEPTION_POINTERS`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExceptionPointers {
    pub exception_record: *mut ExceptionRecord,
    pub context_record: *mut Context,
}

// Exception codes, as Windows defines them.
pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const EXCEPTION_IN_PAGE_ERROR: u32 = 0xC000_0006;
pub const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
pub const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const EXCEPTION_FLT_DIVIDE_BY_ZERO: u32 = 0xC000_008E;
pub const EXCEPTION_FLT_INVALID_OPERATION: u32 = 0xC000_0090;
pub const EXCEPTION_FLT_OVERFLOW: u32 = 0xC000_0091;
pub const EXCEPTION_FLT_STACK_CHECK: u32 = 0xC000_0092;
pub const EXCEPTION_FLT_UNDERFLOW: u32 = 0xC000_0093;
pub const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_accessors_round_trip() {
        let mut context = Context::default();
        for index in 0..16u8 {
            assert!(context.set_reg(index, u64::from(index) + 0x100));
        }
        assert!(!context.set_reg(16, 0));
        for index in 0..16u8 {
            assert_eq!(context.reg(index), Some(u64::from(index) + 0x100));
        }
        assert_eq!(context.reg(16), None);
        assert_eq!(context.reg(4), Some(context.rsp));
    }

    #[test]
    fn xmm_accessors_round_trip() {
        let mut context = Context::default();
        let value = M128A {
            low: 0x1122_3344_5566_7788,
            high: -1,
        };
        assert!(context.set_xmm(3, value));
        assert_eq!(context.xmm(3), Some(value));
        assert!(!context.set_xmm(16, value));
        assert_eq!(context.xmm(16), None);
    }
}
