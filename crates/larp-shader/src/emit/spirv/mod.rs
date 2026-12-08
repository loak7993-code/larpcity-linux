//! SPIR-V assembly for the Vulkan backend: the emitter beside the DXIL one
//! ([`crate::emit`]), which writes the same [`crate::ir::Program`] as an LLVM
//! bitcode module in a DXBC container.
//!
//! What is shared with the DXIL emitter: the IR is the same SSA form of the
//! console program ([`crate::ir`]), one value per register dword and phis at
//! joins; and so are the stages after it - [`crate::structure`] (the per-lane
//! CFG, guards and lane masks), [`crate::io`] (inputs, interpolations,
//! exports), [`crate::resource`] (which descriptors a value comes from) and
//! [`crate::native`] (stage, wave size, thread group). A SPIR-V lowering
//! takes the same bundle and walks the same blocks and instructions as
//! `emit::lower` does.
//!
//! What differs from the DXIL emitter:
//!
//! * No DXBC container, root signature or DXIL metadata: a bare SPIR-V
//!   module ([`Module`]) with an `OpEntryPoint` and execution modes.
//! * Descriptor sets and bindings (`DescriptorSet`/`Binding` decorations)
//!   in place of D3D12 register spaces and root parameters. The title's
//!   view and sampler heaps become descriptor arrays (`RuntimeDescriptorArray`,
//!   with `NonUniform` where an index comes from a lane), and the user-data
//!   dwords a table's address is computed from become offsets in a set the
//!   host pipeline layout knows.
//! * Push constants in place of root constants for the user-data dwords
//!   (`PushConstant` storage, a `Block` struct of dwords).
//! * Built-in and location variables in place of DXIL signature semantics:
//!   `BuiltIn` (`Position`, `VertexIndex`, `FragCoord`, `GlobalInvocationId`...)
//!   and `Location` per signature row, with the interpolation decorations of
//!   the element (`Flat`, `NoPerspective`, `Centroid`, `Sample`, `Invariant`).
//! * Structured control flow as merge instructions (`OpSelectionMerge`,
//!   `OpLoopMerge`) around the structure the existing structuriser finds,
//!   where DXIL is LLVM branches (SPIR-V before 1.4 requires it, and Vulkan
//!   drivers take it best).
//! * Execution modes for what DXIL keeps in metadata: `LocalSize` for a
//!   compute thread group, `OriginUpperLeft`/`DepthReplacing` for pixels, and
//!   `SubgroupSize`/`SubgroupsPerWorkgroup` for the wave size a program needs
//!   (Vulkan 1.3, `SPV_KHR_subgroup_size`), where DXIL declares `WaveSize`.
//! * Cross-lane operations as `GroupNonUniform*` at `Subgroup` scope (DXIL
//!   wave intrinsics). A console wave64 run as two host waves keeps the
//!   exchange the existing lowering makes with group barriers, which are
//!   `OpControlBarrier` here.
//! * No `dxil.dll` validator: `spirv-val` checks modules, and the tests run
//!   it when it is on `PATH`.
//!
//! The tree: `enums` (opcodes and the enums operands are coded with),
//! `module` ([`Module`]: ids, sections, types, constants, decorations,
//! globals) and `function` ([`FunctionBuilder`]: blocks, phis, instructions).

use std::fmt;

mod enums;
mod function;
mod lower;
mod module;
#[cfg(test)]
mod tests;

pub use enums::*;
pub use function::{BlockId, FunctionBuilder, Merge};
pub use lower::{Parts, lower};
pub use module::Module;

/// The magic number every SPIR-V module starts with.
pub const MAGIC: u32 = 0x0723_0203;

/// The SPIR-V version of a module's header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Version {
    V1_0,
    V1_1,
    V1_2,
    /// The default: what Vulkan 1.1 accepts.
    #[default]
    V1_3,
    V1_4,
    V1_5,
    V1_6,
}

impl Version {
    /// The header word: major in bits 16-23, minor in bits 8-15.
    pub fn word(self) -> u32 {
        let minor = match self {
            Version::V1_0 => 0,
            Version::V1_1 => 1,
            Version::V1_2 => 2,
            Version::V1_3 => 3,
            Version::V1_4 => 4,
            Version::V1_5 => 5,
            Version::V1_6 => 6,
        };
        (1 << 16) | (minor << 8)
    }
}

/// A result or operand id of a module. Ids are made by [`Module::id`] (or one
/// of the builders that need one); 0 is never one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// The id's number, as the instruction word holds it.
    pub fn index(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// The id counter of a module, shared by the tables that make results.
#[derive(Debug)]
pub(crate) struct Ids {
    next: u32,
}

impl Ids {
    pub(crate) fn new() -> Self {
        // 0 is not a valid id: the header's first id is 1.
        Self { next: 1 }
    }

    /// A fresh id, for a result that is emitted later (forward references are
    /// the caller's to define, exactly once).
    pub(crate) fn fresh(&mut self) -> Id {
        let id = Id(self.next);
        self.next = self.next.checked_add(1).expect("SPIR-V id space exhausted");
        id
    }

    /// The header's bound: one past the last id.
    pub(crate) fn bound(&self) -> u32 {
        self.next
    }
}

/// One instruction's words: the word count and opcode, then the operands.
fn instruction(opcode: u32, operands: &[u32]) -> Vec<u32> {
    assert!(opcode <= 0xffff, "opcode {opcode:#x} does not fit a word");
    let count = operands.len() + 1;
    assert!(count <= 0xffff, "an instruction of {count} words is too long");
    let mut words = Vec::with_capacity(count);
    words.push((count as u32) << 16 | opcode);
    words.extend_from_slice(operands);
    words
}

/// `s` as the words of a SPIR-V literal string: UTF-8 bytes, a NUL, then
/// padding to a word (a full word when the NUL ends a word).
fn string_words(s: &str) -> Vec<u32> {
    debug_assert!(!s.contains('\0'), "a SPIR-V string cannot hold a NUL");
    let mut words = Vec::with_capacity(s.len() / 4 + 1);
    let mut word = 0u32;
    let mut shift = 0u32;
    for &byte in s.as_bytes() {
        word |= u32::from(byte) << shift;
        shift += 8;
        if shift == 32 {
            words.push(word);
            word = 0;
            shift = 0;
        }
    }
    // The terminator (and the padding after it, if the string did not end the
    // word) is the last word, zero when the string filled a word exactly.
    words.push(word);
    words
}

#[cfg(test)]
mod tests_of_encoding {
    use super::*;

    #[test]
    fn strings_are_nul_terminated_and_padded() {
        assert_eq!(string_words(""), [0]);
        assert_eq!(string_words("main"), [0x6e69_616d, 0]);
        assert_eq!(string_words("abc"), [0x0063_6261]);
        assert_eq!(string_words("abcd"), [0x6463_6261, 0]);
    }

    #[test]
    fn instructions_carry_their_word_count() {
        assert_eq!(instruction(Op::Nop as u32, &[]), [0x0001_0000]);
        assert_eq!(instruction(Op::Capability as u32, &[1]), [0x0002_0011, 1]);
    }
}
