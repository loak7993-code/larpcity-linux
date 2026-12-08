//! Functions, blocks and instructions under construction: labels, phis,
//! structured merges, terminators, and the helpers for the instructions a
//! lowering emits most.

use super::enums::{
    FunctionControl, LoopControl, MemoryAccess, MemorySemantics, Op, Scope, SelectionControl,
    StorageClass,
};
use super::module::Module;
use super::{Id, instruction};

/// A block of a function under construction, by index. Its label id is
/// [`FunctionBuilder::label`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(usize);

impl BlockId {
    /// Its index in the function.
    pub fn index(self) -> usize {
        self.0
    }
}

/// The structured merge instruction that closes a block's region: it is
/// emitted just before the block's branch.
#[derive(Debug, Clone)]
pub enum Merge {
    /// OpSelectionMerge: a branch's join.
    Selection { merge: BlockId, control: SelectionControl },
    /// OpLoopMerge: a loop's merge and continue targets.
    Loop {
        merge: BlockId,
        continue_target: BlockId,
        control: LoopControl,
        /// The literals of the flags in `control` that take one.
        params: Vec<u32>,
    },
}

/// How a block ends: what its terminator is, kept to know the predecessors.
#[derive(Debug, Clone)]
enum Term {
    Branch(BlockId),
    BranchConditional { condition: Id, taken: BlockId, not_taken: BlockId, weights: Option<[u32; 2]> },
    Switch { selector: Id, default: BlockId, cases: Vec<(u32, BlockId)> },
    Return,
    ReturnValue(Id),
    Kill,
    Unreachable,
    TerminateInvocation,
}

/// One block under construction: its label, phis, instructions, merge and
/// terminator, each emitted in that order.
#[derive(Debug)]
struct Block {
    label: Id,
    phis: Vec<Vec<u32>>,
    insts: Vec<Vec<u32>>,
    merge: Option<Vec<u32>>,
    term: Option<Term>,
}

/// A function under construction: blocks in emission order, a current one
/// to emit into, and the module for types, constants and ids.
pub struct FunctionBuilder<'m> {
    m: &'m mut Module,
    id: Id,
    result_type: Id,
    function_type: Id,
    control: FunctionControl,
    /// (type, id) of each parameter.
    params: Vec<(Id, Id)>,
    blocks: Vec<Block>,
    current: Option<BlockId>,
}

impl<'m> FunctionBuilder<'m> {
    /// A function of `result_type` and `function_type` with a parameter per
    /// entry in `param_types`, its id `id`.
    pub(super) fn new(m: &'m mut Module, id: Id, result_type: Id, function_type: Id, param_types: &[Id]) -> Self {
        let params: Vec<(Id, Id)> = param_types.iter().map(|&ty| (ty, m.id())).collect();
        Self {
            m,
            id,
            result_type,
            function_type,
            control: FunctionControl::NONE,
            params,
            blocks: Vec::new(),
            current: None,
        }
    }

    /// The function's id.
    pub fn id(&self) -> Id {
        self.id
    }

    /// The module, for types and constants made while the body is written.
    pub fn module(&mut self) -> &mut Module {
        self.m
    }

    /// The id of parameter `n`.
    pub fn param(&self, n: usize) -> Id {
        self.params[n].1
    }

    /// The function control operand of OpFunction.
    pub fn control(&mut self, control: FunctionControl) {
        self.control = control;
    }

    // Types and constants, from the module.

    /// [`Module::void`].
    pub fn void_type(&mut self) -> Id {
        self.m.void()
    }

    /// [`Module::bool_type`].
    pub fn bool_type(&mut self) -> Id {
        self.m.bool_type()
    }

    /// [`Module::int`].
    pub fn int_type(&mut self, width: u32, signed: bool) -> Id {
        self.m.int(width, signed)
    }

    /// [`Module::float`].
    pub fn float_type(&mut self, width: u32) -> Id {
        self.m.float(width)
    }

    /// [`Module::vector`].
    pub fn vector_type(&mut self, component: Id, count: u32) -> Id {
        self.m.vector(component, count)
    }

    /// [`Module::pointer`].
    pub fn pointer_type(&mut self, storage: StorageClass, pointee: Id) -> Id {
        self.m.pointer(storage, pointee)
    }

    /// [`Module::constant_u32`].
    pub fn constant_u32(&mut self, value: u32) -> Id {
        self.m.constant_u32(value)
    }

    /// [`Module::constant_i32`].
    pub fn constant_i32(&mut self, value: i32) -> Id {
        self.m.constant_i32(value)
    }

    /// [`Module::constant_f32`].
    pub fn constant_f32(&mut self, value: f32) -> Id {
        self.m.constant_f32(value)
    }

    // Blocks.

    /// A new block, not made current: for a forward reference (a branch to a
    /// block filled later).
    pub fn new_block(&mut self) -> BlockId {
        let label = self.m.id();
        self.blocks.push(Block {
            label,
            phis: Vec::new(),
            insts: Vec::new(),
            merge: None,
            term: None,
        });
        BlockId(self.blocks.len() - 1)
    }

    /// A new block, made current.
    pub fn block(&mut self) -> BlockId {
        let block = self.new_block();
        self.select_block(block);
        block
    }

    /// Makes `block` current: instructions go into it until it is terminated.
    pub fn select_block(&mut self, block: BlockId) {
        assert!(block.0 < self.blocks.len(), "no block {}", block.0);
        assert!(self.blocks[block.0].term.is_none(), "block {} already has a terminator", block.0);
        self.current = Some(block);
    }

    /// The current block.
    pub fn current(&self) -> BlockId {
        self.current.expect("no current block")
    }

    /// The label id of `block`.
    pub fn label(&self, block: BlockId) -> Id {
        self.blocks[block.0].label
    }

    /// Whether the current block has its terminator.
    pub fn terminated(&self) -> bool {
        self.current.is_some_and(|b| self.blocks[b.0].term.is_some())
    }

    /// The predecessor blocks of `block`, in the order their branches appear
    /// in the function (the order OpPhi pairs follow): one per edge, so a
    /// block that reaches it twice is listed twice.
    pub fn predecessors(&self, block: BlockId) -> Vec<BlockId> {
        let mut preds = Vec::new();
        for (i, from) in self.blocks.iter().enumerate() {
            let mut reach = |t: BlockId| {
                if t == block {
                    preds.push(BlockId(i));
                }
            };
            match &from.term {
                Some(Term::Branch(t)) => reach(*t),
                Some(Term::BranchConditional { taken, not_taken, .. }) => {
                    reach(*taken);
                    reach(*not_taken);
                }
                Some(Term::Switch { default, cases, .. }) => {
                    reach(*default);
                    for &(_, t) in cases {
                        reach(t);
                    }
                }
                _ => {}
            }
        }
        preds
    }

    // Instructions.

    /// Pushes an encoded instruction into the current block.
    fn push(&mut self, words: Vec<u32>) {
        let current = self.current();
        let block = &mut self.blocks[current.0];
        assert!(block.term.is_none(), "instruction after the block's terminator");
        block.insts.push(words);
    }

    /// An instruction without a result.
    pub fn inst(&mut self, op: Op, operands: &[u32]) {
        self.push(instruction(op as u32, operands));
    }

    /// An instruction with a result: `op result-type result-id operands...`.
    pub fn inst_result(&mut self, op: Op, ty: Id, operands: &[u32]) -> Id {
        let id = self.m.id();
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(ty.0);
        ops.push(id.0);
        ops.extend_from_slice(operands);
        self.push(instruction(op as u32, &ops));
        id
    }

    /// An instruction by raw opcode, without a result.
    pub fn raw(&mut self, opcode: u32, operands: &[u32]) {
        self.push(instruction(opcode, operands));
    }

    /// An instruction by raw opcode, with a result.
    pub fn raw_result(&mut self, opcode: u32, ty: Id, operands: &[u32]) -> Id {
        let id = self.m.id();
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(ty.0);
        ops.push(id.0);
        ops.extend_from_slice(operands);
        self.push(instruction(opcode, &ops));
        id
    }

    /// OpUndef of `ty`.
    pub fn undef(&mut self, ty: Id) -> Id {
        self.inst_result(Op::Undef, ty, &[])
    }

    /// OpFunctionCall of `function` with `args`.
    pub fn call(&mut self, ty: Id, function: Id, args: &[Id]) -> Id {
        let mut ops = vec![function.0];
        ops.extend(args.iter().map(|a| a.0));
        self.inst_result(Op::FunctionCall, ty, &ops)
    }

    /// OpExtInst of `set`'s instruction `number` with `args`.
    pub fn ext_inst(&mut self, ty: Id, set: Id, number: u32, args: &[Id]) -> Id {
        let mut ops = vec![set.0, number];
        ops.extend(args.iter().map(|a| a.0));
        self.inst_result(Op::ExtInst, ty, &ops)
    }

    // Memory.

    /// OpVariable in the current block (Function storage variables belong in
    /// the entry block).
    pub fn variable(&mut self, pointer: Id, storage: StorageClass) -> Id {
        self.inst_result(Op::Variable, pointer, &[storage as u32])
    }

    /// OpLoad.
    pub fn load(&mut self, ty: Id, pointer: Id) -> Id {
        self.inst_result(Op::Load, ty, &[pointer.0])
    }

    /// OpLoad with memory access flags and their operands.
    pub fn load_with(&mut self, ty: Id, pointer: Id, access: MemoryAccess, operands: &[u32]) -> Id {
        let mut ops = vec![pointer.0, access.bits()];
        ops.extend_from_slice(operands);
        self.inst_result(Op::Load, ty, &ops)
    }

    /// OpStore.
    pub fn store(&mut self, pointer: Id, value: Id) {
        self.inst(Op::Store, &[pointer.0, value.0]);
    }

    /// OpStore with memory access flags and their operands.
    pub fn store_with(&mut self, pointer: Id, value: Id, access: MemoryAccess, operands: &[u32]) {
        let mut ops = vec![pointer.0, value.0, access.bits()];
        ops.extend_from_slice(operands);
        self.inst(Op::Store, &ops);
    }

    /// OpAccessChain.
    pub fn access_chain(&mut self, ty: Id, base: Id, indices: &[Id]) -> Id {
        let mut ops = vec![base.0];
        ops.extend(indices.iter().map(|i| i.0));
        self.inst_result(Op::AccessChain, ty, &ops)
    }

    /// OpInBoundsAccessChain.
    pub fn in_bounds_access_chain(&mut self, ty: Id, base: Id, indices: &[Id]) -> Id {
        let mut ops = vec![base.0];
        ops.extend(indices.iter().map(|i| i.0));
        self.inst_result(Op::InBoundsAccessChain, ty, &ops)
    }

    /// OpPtrAccessChain: `element` picks the element, `indices` go in from
    /// there.
    pub fn ptr_access_chain(&mut self, ty: Id, base: Id, element: Id, indices: &[Id]) -> Id {
        let mut ops = vec![base.0, element.0];
        ops.extend(indices.iter().map(|i| i.0));
        self.inst_result(Op::PtrAccessChain, ty, &ops)
    }

    /// OpArrayLength of member `member` of the structure `structure`.
    pub fn array_length(&mut self, ty: Id, structure: Id, member: u32) -> Id {
        self.inst_result(Op::ArrayLength, ty, &[structure.0, member])
    }

    /// OpCopyMemory.
    pub fn copy_memory(&mut self, target: Id, source: Id) {
        self.inst(Op::CopyMemory, &[target.0, source.0]);
    }

    // Conversions.

    /// OpBitcast.
    pub fn bitcast(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::Bitcast, ty, &[value.0])
    }

    /// OpUConvert.
    pub fn u_convert(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::UConvert, ty, &[value.0])
    }

    /// OpSConvert.
    pub fn s_convert(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::SConvert, ty, &[value.0])
    }

    /// OpFConvert.
    pub fn f_convert(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::FConvert, ty, &[value.0])
    }

    /// OpConvertUToF.
    pub fn convert_u_to_f(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::ConvertUToF, ty, &[value.0])
    }

    /// OpConvertSToF.
    pub fn convert_s_to_f(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::ConvertSToF, ty, &[value.0])
    }

    /// OpConvertFToU.
    pub fn convert_f_to_u(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::ConvertFToU, ty, &[value.0])
    }

    /// OpConvertFToS.
    pub fn convert_f_to_s(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::ConvertFToS, ty, &[value.0])
    }

    /// OpQuantizeToF16.
    pub fn quantize_to_f16(&mut self, ty: Id, value: Id) -> Id {
        self.inst_result(Op::QuantizeToF16, ty, &[value.0])
    }

    // Arithmetic and bit operations.

    fn binary(&mut self, op: Op, ty: Id, a: Id, b: Id) -> Id {
        self.inst_result(op, ty, &[a.0, b.0])
    }

    fn unary(&mut self, op: Op, ty: Id, a: Id) -> Id {
        self.inst_result(op, ty, &[a.0])
    }

    /// OpIAdd.
    pub fn iadd(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::IAdd, ty, a, b)
    }

    /// OpFAdd.
    pub fn fadd(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FAdd, ty, a, b)
    }

    /// OpISub.
    pub fn isub(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::ISub, ty, a, b)
    }

    /// OpFSub.
    pub fn fsub(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FSub, ty, a, b)
    }

    /// OpIMul.
    pub fn imul(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::IMul, ty, a, b)
    }

    /// OpFMul.
    pub fn fmul(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FMul, ty, a, b)
    }

    /// OpUDiv.
    pub fn udiv(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::UDiv, ty, a, b)
    }

    /// OpSDiv.
    pub fn sdiv(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::SDiv, ty, a, b)
    }

    /// OpFDiv.
    pub fn fdiv(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FDiv, ty, a, b)
    }

    /// OpUMod.
    pub fn umod(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::UMod, ty, a, b)
    }

    /// OpSRem.
    pub fn srem(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::SRem, ty, a, b)
    }

    /// OpSMod.
    pub fn smod(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::SMod, ty, a, b)
    }

    /// OpFRem.
    pub fn frem(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FRem, ty, a, b)
    }

    /// OpFMod.
    pub fn fmod(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::FMod, ty, a, b)
    }

    /// OpDot.
    pub fn dot(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::Dot, ty, a, b)
    }

    /// OpVectorTimesScalar.
    pub fn vector_times_scalar(&mut self, ty: Id, vector: Id, scalar: Id) -> Id {
        self.binary(Op::VectorTimesScalar, ty, vector, scalar)
    }

    /// OpSNegate.
    pub fn sneg(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::SNegate, ty, value)
    }

    /// OpFNegate.
    pub fn fneg(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::FNegate, ty, value)
    }

    /// OpBitwiseAnd.
    pub fn and(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::BitwiseAnd, ty, a, b)
    }

    /// OpBitwiseOr.
    pub fn or(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::BitwiseOr, ty, a, b)
    }

    /// OpBitwiseXor.
    pub fn xor(&mut self, ty: Id, a: Id, b: Id) -> Id {
        self.binary(Op::BitwiseXor, ty, a, b)
    }

    /// OpNot.
    pub fn not(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::Not, ty, value)
    }

    /// OpShiftLeftLogical.
    pub fn shl(&mut self, ty: Id, base: Id, shift: Id) -> Id {
        self.binary(Op::ShiftLeftLogical, ty, base, shift)
    }

    /// OpShiftRightLogical.
    pub fn shr_u(&mut self, ty: Id, base: Id, shift: Id) -> Id {
        self.binary(Op::ShiftRightLogical, ty, base, shift)
    }

    /// OpShiftRightArithmetic.
    pub fn shr_s(&mut self, ty: Id, base: Id, shift: Id) -> Id {
        self.binary(Op::ShiftRightArithmetic, ty, base, shift)
    }

    /// OpBitCount.
    pub fn bit_count(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::BitCount, ty, value)
    }

    /// OpBitReverse.
    pub fn bit_reverse(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::BitReverse, ty, value)
    }

    // Comparisons: the result is a bool.

    fn compare(&mut self, op: Op, a: Id, b: Id) -> Id {
        let ty = self.m.bool_type();
        self.binary(op, ty, a, b)
    }

    /// OpIEqual.
    pub fn i_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::IEqual, a, b)
    }

    /// OpINotEqual.
    pub fn i_not_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::INotEqual, a, b)
    }

    /// OpULessThan.
    pub fn u_less_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::ULessThan, a, b)
    }

    /// OpSLessThan.
    pub fn s_less_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::SLessThan, a, b)
    }

    /// OpUGreaterThan.
    pub fn u_greater_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::UGreaterThan, a, b)
    }

    /// OpSGreaterThan.
    pub fn s_greater_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::SGreaterThan, a, b)
    }

    /// OpULessThanEqual.
    pub fn u_less_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::ULessThanEqual, a, b)
    }

    /// OpSLessThanEqual.
    pub fn s_less_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::SLessThanEqual, a, b)
    }

    /// OpUGreaterThanEqual.
    pub fn u_greater_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::UGreaterThanEqual, a, b)
    }

    /// OpSGreaterThanEqual.
    pub fn s_greater_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::SGreaterThanEqual, a, b)
    }

    /// OpFOrdEqual.
    pub fn f_ord_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::FOrdEqual, a, b)
    }

    /// OpFOrdNotEqual.
    pub fn f_ord_not_equal(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::FOrdNotEqual, a, b)
    }

    /// OpFOrdLessThan.
    pub fn f_ord_less_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::FOrdLessThan, a, b)
    }

    /// OpFOrdGreaterThan.
    pub fn f_ord_greater_than(&mut self, a: Id, b: Id) -> Id {
        self.compare(Op::FOrdGreaterThan, a, b)
    }

    /// OpLogicalAnd.
    pub fn logical_and(&mut self, a: Id, b: Id) -> Id {
        let ty = self.m.bool_type();
        self.binary(Op::LogicalAnd, ty, a, b)
    }

    /// OpLogicalOr.
    pub fn logical_or(&mut self, a: Id, b: Id) -> Id {
        let ty = self.m.bool_type();
        self.binary(Op::LogicalOr, ty, a, b)
    }

    /// OpLogicalNot.
    pub fn logical_not(&mut self, value: Id) -> Id {
        let ty = self.m.bool_type();
        self.unary(Op::LogicalNot, ty, value)
    }

    /// OpSelect: `condition` picks between two values of `ty`.
    pub fn select(&mut self, ty: Id, condition: Id, when_true: Id, when_false: Id) -> Id {
        self.inst_result(Op::Select, ty, &[condition.0, when_true.0, when_false.0])
    }

    // Composites.

    /// OpCompositeConstruct.
    pub fn composite_construct(&mut self, ty: Id, parts: &[Id]) -> Id {
        let ops: Vec<u32> = parts.iter().map(|p| p.0).collect();
        self.inst_result(Op::CompositeConstruct, ty, &ops)
    }

    /// OpCompositeExtract.
    pub fn composite_extract(&mut self, ty: Id, composite: Id, indices: &[u32]) -> Id {
        let mut ops = vec![composite.0];
        ops.extend_from_slice(indices);
        self.inst_result(Op::CompositeExtract, ty, &ops)
    }

    /// OpCompositeInsert.
    pub fn composite_insert(&mut self, ty: Id, object: Id, composite: Id, indices: &[u32]) -> Id {
        let mut ops = vec![object.0, composite.0];
        ops.extend_from_slice(indices);
        self.inst_result(Op::CompositeInsert, ty, &ops)
    }

    /// OpVectorShuffle: components past the first vector's length read the
    /// second.
    pub fn vector_shuffle(&mut self, ty: Id, first: Id, second: Id, components: &[u32]) -> Id {
        let mut ops = vec![first.0, second.0];
        ops.extend_from_slice(components);
        self.inst_result(Op::VectorShuffle, ty, &ops)
    }

    /// OpVectorExtractDynamic.
    pub fn vector_extract_dynamic(&mut self, ty: Id, vector: Id, index: Id) -> Id {
        self.inst_result(Op::VectorExtractDynamic, ty, &[vector.0, index.0])
    }

    /// OpVectorInsertDynamic.
    pub fn vector_insert_dynamic(&mut self, ty: Id, vector: Id, component: Id, index: Id) -> Id {
        self.inst_result(Op::VectorInsertDynamic, ty, &[vector.0, component.0, index.0])
    }

    /// OpCopyObject.
    pub fn copy_object(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::CopyObject, ty, value)
    }

    /// OpTranspose.
    pub fn transpose(&mut self, ty: Id, matrix: Id) -> Id {
        self.unary(Op::Transpose, ty, matrix)
    }

    // Derivatives.

    /// OpDPdx.
    pub fn dpdx(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::DPdx, ty, value)
    }

    /// OpDPdy.
    pub fn dpdy(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::DPdy, ty, value)
    }

    /// OpFwidth.
    pub fn fwidth(&mut self, ty: Id, value: Id) -> Id {
        self.unary(Op::Fwidth, ty, value)
    }

    // Barriers.

    /// OpControlBarrier.
    pub fn control_barrier(&mut self, execution: Scope, memory: Scope, semantics: MemorySemantics) {
        self.inst(Op::ControlBarrier, &[execution as u32, memory as u32, semantics.bits()]);
    }

    /// OpMemoryBarrier.
    pub fn memory_barrier(&mut self, memory: Scope, semantics: MemorySemantics) {
        self.inst(Op::MemoryBarrier, &[memory as u32, semantics.bits()]);
    }

    /// A workgroup barrier: every invocation of the group reaches it, with
    /// its workgroup memory visible.
    pub fn group_barrier(&mut self, execution: Scope) {
        self.control_barrier(
            execution,
            Scope::Workgroup,
            MemorySemantics::ACQUIRE_RELEASE.union(MemorySemantics::WORKGROUP_MEMORY),
        );
    }

    // Structured control flow.

    /// Sets the current block's merge instruction.
    pub fn merge(&mut self, merge: Merge) {
        match merge {
            Merge::Selection { merge, control } => self.selection_merge_with(merge, control),
            Merge::Loop { merge, continue_target, control, params } => {
                self.loop_merge_with(merge, continue_target, control, &params)
            }
        }
    }

    /// OpSelectionMerge before the branch that closes a selection.
    pub fn selection_merge(&mut self, merge: BlockId) {
        self.selection_merge_with(merge, SelectionControl::NONE);
    }

    /// OpSelectionMerge with a selection control hint.
    pub fn selection_merge_with(&mut self, merge: BlockId, control: SelectionControl) {
        let label = self.label(merge);
        self.set_merge(instruction(Op::SelectionMerge as u32, &[label.0, control.bits()]));
    }

    /// OpLoopMerge before the branch that closes a loop header.
    pub fn loop_merge(&mut self, merge: BlockId, continue_target: BlockId) {
        self.loop_merge_with(merge, continue_target, LoopControl::NONE, &[]);
    }

    /// OpLoopMerge with loop control flags and their literal parameters.
    pub fn loop_merge_with(
        &mut self,
        merge: BlockId,
        continue_target: BlockId,
        control: LoopControl,
        params: &[u32],
    ) {
        let merge = self.label(merge);
        let continue_target = self.label(continue_target);
        let mut ops = vec![merge.0, continue_target.0, control.bits()];
        ops.extend_from_slice(params);
        self.set_merge(instruction(Op::LoopMerge as u32, &ops));
    }

    /// Sets the current block's merge instruction.
    fn set_merge(&mut self, words: Vec<u32>) {
        let current = self.current();
        let block = &mut self.blocks[current.0];
        assert!(block.term.is_none(), "merge after the block's terminator");
        assert!(block.merge.is_none(), "two merge instructions in a block");
        block.merge = Some(words);
    }

    /// Sets the current block's terminator.
    fn terminate(&mut self, term: Term) {
        let current = self.current();
        let block = &mut self.blocks[current.0];
        assert!(block.term.is_none(), "block already terminated");
        block.term = Some(term);
    }

    /// OpBranch.
    pub fn branch(&mut self, target: BlockId) {
        self.terminate(Term::Branch(target));
    }

    /// OpBranchConditional.
    pub fn branch_if(&mut self, condition: Id, taken: BlockId, not_taken: BlockId) {
        self.terminate(Term::BranchConditional { condition, taken, not_taken, weights: None });
    }

    /// OpBranchConditional with branch weights.
    pub fn branch_if_weighted(&mut self, condition: Id, taken: BlockId, not_taken: BlockId, weights: [u32; 2]) {
        self.terminate(Term::BranchConditional { condition, taken, not_taken, weights: Some(weights) });
    }

    /// OpSwitch: `selector` picks `cases`' literal or `default`.
    pub fn switch(&mut self, selector: Id, default: BlockId, cases: &[(u32, BlockId)]) {
        self.terminate(Term::Switch { selector, default, cases: cases.to_vec() });
    }

    /// OpReturn.
    pub fn ret(&mut self) {
        self.terminate(Term::Return);
    }

    /// OpReturnValue.
    pub fn ret_value(&mut self, value: Id) {
        self.terminate(Term::ReturnValue(value));
    }

    /// OpKill: ends the invocation (a fragment shader's discard).
    pub fn kill(&mut self) {
        self.terminate(Term::Kill);
    }

    /// OpUnreachable.
    pub fn unreachable(&mut self) {
        self.terminate(Term::Unreachable);
    }

    /// OpTerminateInvocation (a fragment shader's discard, SPIR-V 1.4+).
    pub fn terminate_invocation(&mut self) {
        self.terminate(Term::TerminateInvocation);
    }

    // Phis.

    /// OpPhi in the current block, which must not have other instructions
    /// yet: one incoming `(block, value)` per predecessor, in the order of
    /// [`predecessors`](Self::predecessors).
    pub fn phi(&mut self, ty: Id, incoming: &[(BlockId, Id)]) -> Id {
        let current = self.current();
        assert!(
            self.blocks[current.0].insts.is_empty(),
            "OpPhi must precede the block's other instructions"
        );
        let id = self.m.id();
        let mut ops = Vec::with_capacity(2 + incoming.len() * 2);
        ops.push(ty.0);
        ops.push(id.0);
        for &(block, value) in incoming {
            ops.push(value.0);
            ops.push(self.blocks[block.0].label.0);
        }
        self.blocks[current.0].phis.push(instruction(Op::Phi as u32, &ops));
        id
    }

    /// Sets the incoming `(value, block)` pairs of the phi with result `id`
    /// (made by [`Self::phi`]), in the order [`Self::predecessors`] lists the
    /// edges.
    pub fn set_phi(&mut self, id: Id, incoming: &[(Id, BlockId)]) {
        let labels: Vec<u32> = self.blocks.iter().map(|b| b.label.0).collect();
        for block in &mut self.blocks {
            for phi in &mut block.phis {
                if phi.get(2) == Some(&id.0) {
                    phi.truncate(3);
                    for &(value, from) in incoming {
                        phi.push(value.0);
                        phi.push(labels[from.0]);
                    }
                    phi[0] = (phi.len() as u32) << 16 | Op::Phi as u32;
                    return;
                }
            }
        }
        panic!("no phi with id {id}");
    }

    /// Ends the function: its header, parameters, blocks and OpFunctionEnd
    /// go to the module.
    pub(super) fn finish(self) {
        assert!(!self.blocks.is_empty(), "a function needs a block");
        let mut words = Vec::new();
        words.extend(instruction(
            Op::Function as u32,
            &[self.result_type.0, self.id.0, self.control.bits(), self.function_type.0],
        ));
        for &(ty, id) in &self.params {
            words.extend(instruction(Op::FunctionParameter as u32, &[ty.0, id.0]));
        }
        for block in &self.blocks {
            words.extend(instruction(Op::Label as u32, &[block.label.0]));
            for phi in &block.phis {
                words.extend_from_slice(phi);
            }
            for inst in &block.insts {
                words.extend_from_slice(inst);
            }
            if let Some(merge) = &block.merge {
                words.extend_from_slice(merge);
            }
            let term = block.term.as_ref().expect("a block without a terminator");
            words.extend(term_words(term, &self.blocks));
        }
        words.extend(instruction(Op::FunctionEnd as u32, &[]));
        self.m.functions.extend(words);
    }
}

impl Module {
    /// Builds a function of `result_type` and `function_type`, with a
    /// parameter per entry in `param_types`, by running `body` on its
    /// builder; gives the function's id and what `body` returns.
    pub fn function<R>(
        &mut self,
        result_type: Id,
        function_type: Id,
        param_types: &[Id],
        body: impl FnOnce(&mut FunctionBuilder<'_>) -> R,
    ) -> (Id, R) {
        let id = self.id();
        let mut f = FunctionBuilder::new(self, id, result_type, function_type, param_types);
        let r = body(&mut f);
        f.finish();
        (id, r)
    }
}

/// The words of a block's terminator, with its targets' labels.
fn term_words(term: &Term, blocks: &[Block]) -> Vec<u32> {
    let label = |b: BlockId| blocks[b.0].label.0;
    match term {
        Term::Branch(target) => instruction(Op::Branch as u32, &[label(*target)]),
        Term::BranchConditional { condition, taken, not_taken, weights } => {
            let mut ops = vec![condition.0, label(*taken), label(*not_taken)];
            if let Some(weights) = weights {
                ops.extend_from_slice(weights);
            }
            instruction(Op::BranchConditional as u32, &ops)
        }
        Term::Switch { selector, default, cases } => {
            let mut ops = vec![selector.0, label(*default)];
            for &(literal, target) in cases {
                ops.push(literal);
                ops.push(label(target));
            }
            instruction(Op::Switch as u32, &ops)
        }
        Term::Return => instruction(Op::Return as u32, &[]),
        Term::ReturnValue(value) => instruction(Op::ReturnValue as u32, &[value.0]),
        Term::Kill => instruction(Op::Kill as u32, &[]),
        Term::Unreachable => instruction(Op::Unreachable as u32, &[]),
        Term::TerminateInvocation => instruction(Op::TerminateInvocation as u32, &[]),
    }
}
