//! IR to SPIR-V, one machine instruction at a time (the Vulkan counterpart of
//! [`crate::emit::lower`]).
//!
//! The same [`crate::ir::Program`] the DXIL emitter walks is lowered here to
//! the SPIR-V module of [`super::Module`]: every register dword becomes an
//! `i32` value (SCC a `bool`), and float operations bitcast their operands,
//! exactly as the DXIL lowering does. Lane masks are not data: the
//! structurisation ([`crate::structure`]) already turned them into per-lane
//! booleans, so a compare records its lane's answer and a mask operation emits
//! no code. A value written under a guard (`EXEC`) is the DXIL `select`:
//! `OpSelect(guard, new, old)`, so a lane outside the guard keeps its old
//! register value.
//!
//! # What is lowered
//!
//! * Vertex, fragment and compute entry points, with their execution modes
//!   (`OriginUpperLeft`, `DepthReplacing`, `LocalSize`) and interface
//!   variables: inputs and outputs at `Location`s, plus the built-ins the
//!   stages need (`Position`, `VertexIndex`, `InstanceIndex`, `FragCoord`,
//!   `FrontFacing`, `LocalInvocationId`, `WorkgroupId`).
//! * `gl_Position` / `Location` / `FragDepth` writes from the IR's exports.
//!   Channels are staged in `Function`-storage variables, so a channel written
//!   at several export sites (or on several paths) accumulates exactly as the
//!   hardware's output registers do; the staged value is stored to the output
//!   variable at every `s_endpgm`.
//! * Integer arithmetic (`s_*`/`v_*` add, sub, mul, min/max, bit operations,
//!   shifts), float arithmetic (add, sub, mul, min/max, fused multiply-add,
//!   reciprocal, rounding), compares, `v_cndmask_b32`, conversions, and the
//!   usual bit-field helpers.
//! * Structured control flow: natural loops get `OpLoopMerge` with a
//!   synthetic continue block, selections get `OpSelectionMerge`, and every
//!   join gets `OpPhi` (data joins and lane-mask joins alike).
//!
//! # Gaps (returned as `Err` naming the op, never as a panic)
//!
//! * Memory: `buffer_load/store`, `image_*`, `ds_*`, `s_load`/`s_store`,
//!   `global_*`, `scratch_*`, `flat_*`. Resource tracking and the view model
//!   are not part of this milestone.
//! * Interpolation: `v_interp_*` (`v_interp` declarations exist, the fetch
//!   does not). Barycentric and pixel system inputs beyond `FragCoord` and
//!   `FrontFacing` are `Missing`.
//! * Cross-lane operations: `v_readlane`, `v_readfirstlane`, `v_writelane`,
//!   DPP, `v_mbcnt`, ballots, subgroup operations. Lane masks as *data* are
//!   refused (`Atom::Opaque` and constant masks included).
//! * `v_movrel*`, `v_swap`, `v_permlane*`, `v_perm` and other lane-indexed
//!   moves.
//! * 16-bit (`v_*_f16`, `v_cvt_f16_*`, `v_cvt_f32_f16`) and 64-bit
//!   (`*_b64`, `*_f64`, `v_*_u64`) arithmetic; `v_mul_hi_i32`.
//! * Exports: compressed (f16) exports, conditional exports (`EXEC` at the
//!   `done` export means "discard" in DXIL; here it is refused), per-primitive
//!   outputs, clip/cull distance exports (`pos1`/`pos2`), stencil/sample-mask
//!   depth channels, and mesh/geometry stages. Integer render targets are
//!   declared as `vec4` floats.
//! * Divisions (`v_div_scale/fmas/fixup`), transcendental instructions
//!   (`v_sin/cos/log/exp`) are not lowered; `v_rcp_f32` is lowered as `1/x`.
//! * Root parameters (user SGPRs) are not bound: a read of a hardware SGPR no
//!   input names is `Missing` (the resource/user-data model is a later step).
//! * Float-to-integer conversions are plain `OpConvertFToS/U` (Vulkan leaves
//!   out-of-range results undefined; the console saturates).
//! * The wave size (`SubgroupSize`) is not declared.
//! * `OpVectorShuffle` has no IR counterpart yet: a register is one scalar
//!   dword, so the vector composites that appear are the interface staging
//!   vectors (`OpConstantComposite`, `OpCompositeInsert`, `OpCompositeExtract`).
//!
//! The lowerer deliberately mirrors [`crate::emit::lower`]'s value model
//! rather than reusing its DOM tree: it is a separate walk with SPIR-V's own
//! structural requirements, but every arithmetic, conversion and guard rule
//! is copied from there.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::function::FunctionBuilder;
use super::module::Decorate;
use super::{
    BlockId, BuiltIn, Capability, ExecutionMode, ExecutionModel, Id, LoopControl, Merge, Module,
    Op, StorageClass, Version,
};
use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::io::{Attribute, Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::structure::{Atom, Bool, LaneExit, Structured};

#[cfg(test)]
mod tests;

/// GLSL.std.450 numbers the lowering uses.
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMA: u32 = 50;

/// The stage inputs and outputs, the structure and the program.
pub struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
}

/// Lowers `parts` to a SPIR-V module with one entry point, `main`.
pub fn lower(parts: &Parts<'_>) -> Result<Module, ShaderError> {
    let _zone = larp_tracy::zone!("shader: spirv lower");
    let stage = match parts.native.stage {
        HwStage::Vs => ExecutionModel::Vertex,
        HwStage::Ps => ExecutionModel::Fragment,
        HwStage::Cs => ExecutionModel::GLCompute,
        HwStage::Ms => return Err(unsupported_at(0, "the mesh stage")),
        HwStage::Gs => return Err(unsupported_at(0, "the geometry stage")),
        HwStage::Hs => return Err(unsupported_at(0, "the hull stage")),
        HwStage::Ls => return Err(unsupported_at(0, "the local stage")),
        HwStage::Es => return Err(unsupported_at(0, "the export stage")),
    };

    let mut module = Module::new(Version::V1_3);
    module.capability(Capability::Shader);
    module.memory_model(super::AddressingModel::Logical, super::MemoryModel::GLSL450);

    let void = module.void();
    let fn_ty = module.function_type(void, &[]);
    let main = module.id();
    let (interface, modes) = {
        let mut builder = FunctionBuilder::new(&mut module, main, void, fn_ty, &[]);
        let mut lower = Lower::new(parts, &mut builder)?;
        lower.run()?;
        let interface = std::mem::take(&mut lower.interface);
        let modes = std::mem::take(&mut lower.modes);
        builder.finish();
        (interface, modes)
    };

    module.entry_point(stage, main, "main", &interface);
    module.name(main, "main");
    for (mode, operands) in modes {
        module.execution_mode(main, mode, &operands);
    }
    Ok(module)
}

fn unsupported_at(offset: usize, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset, what }
}

/// An IR value's SPIR-V form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Val {
    /// A register dword.
    I32(Id),
    /// SCC, a per-lane boolean.
    Bit(Id),
    /// A lane mask: the structure knows its lane's bit, but it is not a number.
    Mask,
    /// A value with no form (an unsupported input): an error only if read.
    Missing(&'static str),
}

/// A block whose instructions are made by the lowering rather than the IR.
#[derive(Debug, Clone, Copy)]
enum Extra {
    /// The single back-edge target of a natural loop; branches to the header.
    Continue { header: usize },
    /// The selection of a loop header whose own exit has two in-loop targets.
    LoopBody { header: usize },
    /// A merge for branches from which every path ends the program.
    Return,
}

struct NaturalLoop {
    header: usize,
    /// Latches, one per back edge (a block with both edges back is listed twice).
    latches: Vec<usize>,
    body: Vec<bool>,
    /// The loop's continue construct: every back edge branches here.
    continue_block: BlockId,
    /// The loop's merge block.
    merge: BlockId,
}

/// A natural loop before its synthetic blocks exist.
struct LoopPlan {
    header: usize,
    latches: Vec<usize>,
    body: Vec<bool>,
    /// The IR block the loop merges at; `None`: every way out ends the program.
    merge: Option<usize>,
}

/// What the CFG analysis finds, before any block is made.
struct Plan {
    ipdom: Vec<Option<usize>>,
    loops: Vec<LoopPlan>,
    loop_of_header: HashMap<usize, usize>,
    inner: Vec<Option<usize>>,
    /// Headers whose own branch has two in-loop targets.
    split_headers: HashSet<usize>,
}

struct Lower<'a, 'f, 'm> {
    x: &'a Parts<'a>,
    f: &'f mut FunctionBuilder<'m>,
    interface: Vec<Id>,
    modes: Vec<(ExecutionMode, Vec<u32>)>,

    i32_ty: Id,
    u32_ty: Id,
    f32_ty: Id,
    bool_ty: Id,
    v4_ty: Id,
    glsl_set: Option<Id>,

    /// SPIR-V block per IR block, `None` where unreachable.
    block: Vec<Option<BlockId>>,
    /// Synthetic blocks (continue/selection/return), filled after the IR blocks.
    extras: Vec<(BlockId, Extra)>,
    loops: Vec<NaturalLoop>,
    loop_of_header: HashMap<usize, usize>,
    inner: Vec<Option<usize>>,
    split: HashMap<usize, BlockId>,
    ipdom: Vec<Option<usize>>,
    order: Vec<usize>,

    vals: HashMap<Value, Val>,
    lane_bits: HashMap<Value, Id>,
    lane_fail: HashMap<Value, &'static str>,
    bools: HashMap<(BlockId, Bool), Id>,
    mask_phis: HashMap<Value, (BlockId, Id)>,
    continue_bools: HashMap<Value, Id>,
    data_phis: HashMap<(usize, usize), Id>,
    continue_phis: HashMap<(usize, usize), Id>,
    bool_args: HashMap<(Value, usize), Id>,

    color_out: BTreeMap<u8, Id>,
    param_out: BTreeMap<u8, Id>,
    position_out: Option<Id>,
    depth_out: Option<Id>,
    color_stage: BTreeMap<u8, Id>,
    param_stage: BTreeMap<u8, Id>,
    position_stage: Option<Id>,
    depth_stage: Option<Id>,
    depth_replacing: bool,
    exports: HashMap<(usize, usize), &'a Export>,

    /// The declared variable for each input meaning (a location row, a
    /// built-in), shared by the registers that read it.
    input_vars: HashMap<InputKey, Id>,
    /// (value, its variable), for `input_value`.
    inputs: Vec<(crate::io::Input, Value, Id)>,
    /// The IR block and instruction being lowered.
    cur_ir: usize,
    cur_inst: usize,
}

/// The identity of an input interface variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum InputKey {
    VertexId,
    InstanceId,
    FragCoord,
    FrontFace,
    Attribute(u8),
    LocalInvocationId,
    WorkgroupId,
    PrimitiveId,
    Barycentric,
}

impl<'a, 'f, 'm> Lower<'a, 'f, 'm> {
    fn new(x: &'a Parts<'a>, f: &'f mut FunctionBuilder<'m>) -> Result<Self, ShaderError> {
        let p = x.p;
        let order = crate::ir::reverse_postorder(&p.blocks);
        if x.st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
            return Err(unsupported_at(0, "an indirect exit"));
        }
        let plan = analyse_cfg(x, &order);
        // Blocks are made in dominance order: an IR block, then (for a split
        // loop header) the selection block its two in-loop targets need, so
        // the selection's label precedes the blocks it dominates. Continue
        // and return merges come after every IR block; only back edges and
        // unreachable merges point at them.
        let mut block = vec![None; p.blocks.len()];
        let mut extras: Vec<(BlockId, Extra)> = Vec::new();
        let mut split: HashMap<usize, BlockId> = HashMap::new();
        for &b in &order {
            block[b] = Some(f.new_block());
            if plan.split_headers.contains(&b) {
                let s = f.new_block();
                split.insert(b, s);
                extras.push((s, Extra::LoopBody { header: b }));
            }
        }
        let mut continue_blocks = Vec::with_capacity(plan.loops.len());
        for lp in &plan.loops {
            let c = f.new_block();
            extras.push((c, Extra::Continue { header: lp.header }));
            continue_blocks.push(c);
        }
        let mut loops = Vec::with_capacity(plan.loops.len());
        for (n, lp) in plan.loops.into_iter().enumerate() {
            let merge = match lp.merge {
                // A loop that leaves at another loop's header continues that
                // loop: its merge is the outer loop's continue block (which
                // branches on to the same header).
                Some(j) if plan.loop_of_header.contains_key(&j) => {
                    continue_blocks[plan.loop_of_header[&j]]
                }
                Some(j) => block[j].expect("reachable merge"),
                None => {
                    let r = f.new_block();
                    extras.push((r, Extra::Return));
                    r
                }
            };
            let continue_block = continue_blocks[n];
            loops.push(NaturalLoop {
                header: lp.header,
                latches: lp.latches,
                body: lp.body,
                continue_block,
                merge,
            });
        }
        let i32_ty = f.module().int(32, true);
        let u32_ty = f.module().int(32, false);
        let f32_ty = f.module().float(32);
        let bool_ty = f.module().bool_type();
        let v4_ty = f.module().vector(f32_ty, 4);
        let mut this = Lower {
            x,
            f,
            interface: Vec::new(),
            modes: Vec::new(),
            i32_ty,
            u32_ty,
            f32_ty,
            bool_ty,
            v4_ty,
            glsl_set: None,
            block,
            extras,
            loops,
            loop_of_header: plan.loop_of_header,
            inner: plan.inner,
            split,
            ipdom: plan.ipdom,
            order,
            vals: HashMap::new(),
            lane_bits: HashMap::new(),
            lane_fail: HashMap::new(),
            bools: HashMap::new(),
            mask_phis: HashMap::new(),
            continue_bools: HashMap::new(),
            data_phis: HashMap::new(),
            continue_phis: HashMap::new(),
            bool_args: HashMap::new(),
            color_out: BTreeMap::new(),
            param_out: BTreeMap::new(),
            position_out: None,
            depth_out: None,
            color_stage: BTreeMap::new(),
            param_stage: BTreeMap::new(),
            position_stage: None,
            depth_stage: None,
            depth_replacing: false,
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            input_vars: HashMap::new(),
            inputs: Vec::new(),
            cur_ir: 0,
            cur_inst: 0,
        };
        this.declare_io()?;
        this.precreate_phis()?;
        Ok(this)
    }

    fn run(&mut self) -> Result<(), ShaderError> {
        self.emit_entry()?;
        for k in 0..self.order.len() {
            let b = self.order[k];
            if self.block[b].is_some() {
                self.emit_block(b)?;
            }
        }
        self.emit_extras()?;
        self.fill_phis()?;
        Ok(())
    }

    // ---- interface ----

    fn push_interface(&mut self, var: Id) {
        if !self.interface.contains(&var) {
            self.interface.push(var);
        }
    }

    /// Declares the input/output variables the program needs and records the
    /// interface list and execution modes.
    fn declare_io(&mut self) -> Result<(), ShaderError> {
        self.declare_interpolation_inputs()?;
        match self.x.native.stage {
            HwStage::Ps => self
                .modes
                .push((ExecutionMode::OriginUpperLeft, Vec::new())),
            HwStage::Cs => {
                let threads = match &self.x.native.io {
                    StageIo::Cs(cs) => cs.threads,
                    _ => [1, 1, 1],
                };
                self.modes
                    .push((ExecutionMode::LocalSize, threads.to_vec()));
            }
            _ => {}
        }

        let inputs = self.x.io.inputs.clone();
        for (value, input) in inputs {
            let Some(var) = self.input_var(input)? else {
                continue;
            };
            self.push_interface(var);
            self.inputs.push((input, value, var));
        }

        for export in &self.x.io.exports {
            let at = self.x.p.blocks[export.site.0].offset;
            match export.target {
                Target::Color(n) => {
                    if self.color_out.contains_key(&n) {
                        continue;
                    }
                    let ptr = self.f.module().pointer(StorageClass::Output, self.v4_ty);
                    let var = self.f.module().variable(ptr, StorageClass::Output, None);
                    self.f.module().location(var, u32::from(n));
                    self.push_interface(var);
                    self.color_out.insert(n, var);
                }
                Target::Param { row, .. } => {
                    if self.param_out.contains_key(&row) {
                        continue;
                    }
                    let ptr = self.f.module().pointer(StorageClass::Output, self.v4_ty);
                    let var = self.f.module().variable(ptr, StorageClass::Output, None);
                    self.f.module().location(var, u32::from(row));
                    self.push_interface(var);
                    self.param_out.insert(row, var);
                }
                Target::Position(0) => {
                    if self.position_out.is_some() {
                        continue;
                    }
                    let ptr = self.f.module().pointer(StorageClass::Output, self.v4_ty);
                    let var = self.f.module().variable(ptr, StorageClass::Output, None);
                    self.f.module().builtin(var, BuiltIn::Position);
                    self.f.module().name(var, "gl_Position");
                    self.push_interface(var);
                    self.position_out = Some(var);
                }
                Target::Depth => {
                    if export.values[1].is_some() || export.values[2].is_some() {
                        return Err(unsupported_at(at, "a stencil or sample-mask export"));
                    }
                    if export.values[0].is_some() && self.depth_out.is_none() {
                        let ptr = self.f.module().pointer(StorageClass::Output, self.f32_ty);
                        let var = self.f.module().variable(ptr, StorageClass::Output, None);
                        self.f.module().builtin(var, BuiltIn::FragDepth);
                        self.push_interface(var);
                        self.depth_out = Some(var);
                    }
                }
                Target::Null | Target::Unread => {}
                // A disabled export of a target this subset does not carry is
                // harmless: only an enabled channel is an error.
                Target::Position(1..=2) if export.values.iter().all(Option::is_none) => {}
                Target::Position(1..=2) => {
                    return Err(unsupported_at(at, "clip or cull distance exports"));
                }
                Target::Position(_) if export.values.iter().all(Option::is_none) => {}
                Target::Position(_) => {
                    return Err(unsupported_at(at, "a vertex position export"));
                }
                Target::Primitive | Target::PrimitiveParam { .. }
                    if export.values.iter().all(Option::is_none) => {}
                Target::Primitive | Target::PrimitiveParam { .. } => {
                    return Err(unsupported_at(at, "a primitive export"));
                }
            }
        }
        if self.depth_out.is_some() {
            self.depth_replacing = true;
            self.modes.push((ExecutionMode::DepthReplacing, Vec::new()));
        }
        Ok(())
    }

    /// Declares the attributes the interpolation sites name, with the
    /// interpolation decorations of their barycentric kind. (`v_interp` itself
    /// is not lowered yet, so such a module validates but its fetch is a gap.)
    fn declare_interpolation_inputs(&mut self) -> Result<(), ShaderError> {
        let interps = self.x.io.interps.clone();
        let mut decorated: HashSet<Id> = HashSet::new();
        for (_, interp) in interps {
            let Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } = interp
            else {
                continue;
            };
            let key = InputKey::Attribute(attribute.row);
            let var = match self.input_vars.get(&key) {
                Some(&var) => var,
                None => {
                    let var = self.declare_attribute(attribute);
                    self.input_vars.insert(key, var);
                    self.push_interface(var);
                    var
                }
            };
            if !decorated.insert(var) {
                // One variable per location: the first interpolation mode
                // declared there fixes its decorations.
                continue;
            }
            match barycentric {
                Barycentric::LinearSample => {
                    self.f.module().decorate(var, Decorate::NoPerspective);
                    self.f.module().decorate(var, Decorate::Sample);
                }
                Barycentric::LinearCenter => {
                    self.f.module().decorate(var, Decorate::NoPerspective);
                }
                Barycentric::LinearCentroid => {
                    self.f.module().decorate(var, Decorate::NoPerspective);
                    self.f.module().decorate(var, Decorate::Centroid);
                }
                Barycentric::PerspectiveSample => {
                    self.f.module().decorate(var, Decorate::Sample);
                }
                Barycentric::PerspectiveCentroid => {
                    self.f.module().decorate(var, Decorate::Centroid);
                }
                Barycentric::PerspectiveCenter | Barycentric::PerspectivePullModel => {}
            }
        }
        Ok(())
    }

    fn declare_attribute(&mut self, attribute: Attribute) -> Id {
        let ptr = self.f.module().pointer(StorageClass::Input, self.v4_ty);
        let var = self.f.module().variable(ptr, StorageClass::Input, None);
        self.f.module().location(var, u32::from(attribute.row));
        var
    }

    /// The interface variable for `input`, if this stage can express it.
    fn input_var(&mut self, input: Input) -> Result<Option<Id>, ShaderError> {
        let key = match input {
            Input::VertexId => InputKey::VertexId,
            Input::InstanceId => InputKey::InstanceId,
            Input::Position(_) => InputKey::FragCoord,
            Input::FrontFace => InputKey::FrontFace,
            Input::Attribute { row, .. } => InputKey::Attribute(row),
            Input::ThreadIdInGroup(_) => InputKey::LocalInvocationId,
            Input::GroupId(_) => InputKey::WorkgroupId,
            Input::PrimitiveId => InputKey::PrimitiveId,
            Input::Barycentric { .. } => InputKey::Barycentric,
            _ => return Ok(None),
        };
        if let Some(&var) = self.input_vars.get(&key) {
            return Ok(Some(var));
        }
        let var = match key {
            InputKey::VertexId => {
                let ptr = self.f.module().pointer(StorageClass::Input, self.i32_ty);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::VertexIndex);
                self.f.module().name(var, "gl_VertexIndex");
                var
            }
            InputKey::InstanceId => {
                let ptr = self.f.module().pointer(StorageClass::Input, self.i32_ty);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::InstanceIndex);
                var
            }
            InputKey::FragCoord => {
                let ptr = self.f.module().pointer(StorageClass::Input, self.v4_ty);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::FragCoord);
                var
            }
            InputKey::FrontFace => {
                let ptr = self.f.module().pointer(StorageClass::Input, self.bool_ty);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::FrontFacing);
                var
            }
            InputKey::Attribute(row) => {
                // A row is one Vulkan location of four floats. The console
                // signature's component types are not raised here (gap).
                let ptr = self.f.module().pointer(StorageClass::Input, self.v4_ty);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().location(var, u32::from(row));
                var
            }
            InputKey::LocalInvocationId => {
                let uvec3 = self.f.module().vector(self.u32_ty, 3);
                let ptr = self.f.module().pointer(StorageClass::Input, uvec3);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::LocalInvocationId);
                var
            }
            InputKey::WorkgroupId => {
                let uvec3 = self.f.module().vector(self.u32_ty, 3);
                let ptr = self.f.module().pointer(StorageClass::Input, uvec3);
                let var = self.f.module().variable(ptr, StorageClass::Input, None);
                self.f.module().builtin(var, BuiltIn::WorkgroupId);
                var
            }
            // These have no direct Vulkan variable in this subset.
            InputKey::PrimitiveId | InputKey::Barycentric => return Ok(None),
        };
        self.input_vars.insert(key, var);
        Ok(Some(var))
    }

    /// The value of `input` in the entry block.
    fn input_value(&mut self, input: Input) -> Result<Val, ShaderError> {
        let Some(&(_, _, var)) = self.inputs.iter().find(|(i, _, _)| *i == input) else {
            return Ok(Val::Missing("a stage input"));
        };
        Ok(match input {
            Input::VertexId | Input::InstanceId => Val::I32(self.f.load(self.i32_ty, var)),
            Input::Position(c) => {
                let v = self.f.load(self.v4_ty, var);
                let x = self.f.composite_extract(self.f32_ty, v, &[u32::from(c)]);
                Val::I32(self.f.bitcast(self.i32_ty, x))
            }
            Input::FrontFace => {
                let b = self.f.load(self.bool_ty, var);
                let one = self.const_i32(1);
                let zero = self.const_i32(0);
                Val::I32(self.f.select(self.i32_ty, b, one, zero))
            }
            Input::Attribute { channel, .. } => {
                let v = self.f.load(self.v4_ty, var);
                let x = self
                    .f
                    .composite_extract(self.f32_ty, v, &[u32::from(channel)]);
                Val::I32(self.f.bitcast(self.i32_ty, x))
            }
            Input::ThreadIdInGroup(c) | Input::GroupId(c) => {
                let uvec3 = self.f.module().vector(self.u32_ty, 3);
                let v = self.f.load(uvec3, var);
                Val::I32(self.f.composite_extract(self.u32_ty, v, &[u32::from(c)]))
            }
            _ => Val::Missing("a stage input"),
        })
    }

    // ---- phis ----

    /// Creates every OpPhi the body needs before any instruction, since
    /// SPIR-V requires phis at the head of their block.
    fn precreate_phis(&mut self) -> Result<(), ShaderError> {
        let p = self.x.p;
        let st = self.x.st;
        let phi_at: HashMap<Value, (usize, usize)> = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block
                    .phis
                    .iter()
                    .enumerate()
                    .map(move |(i, phi)| (phi.value, (b, i)))
            })
            .collect();

        // The lane-mask joins the structure's conditions read.
        let mut roots: Vec<Bool> = Vec::new();
        for (b, exit) in st.exits.iter().enumerate() {
            if self.block[b].is_none() {
                continue;
            }
            if let LaneExit::Branch { when, .. } = exit {
                roots.push(*when);
            }
        }
        for (b, guards) in st.guards.iter().enumerate() {
            if self.block[b].is_none() {
                continue;
            }
            roots.extend(guards.iter().flatten().copied());
        }
        let mut seen: HashSet<Value> = HashSet::new();
        let mut mask_phi_at: Vec<(Value, usize)> = Vec::new();
        // Every lane-mask join gets a bool phi, whether a condition names it
        // or a select reads it. (The structurisation also records joins for
        // number phis it probed as possible masks; those are not masks and
        // are skipped.)
        for &b in &self.order {
            for phi in &p.blocks[b].phis {
                if (st.masks.contains_key(&phi.value) || st.highs.contains_key(&phi.value))
                    && seen.insert(phi.value)
                {
                    mask_phi_at.push((phi.value, b));
                    if let Some(args) = st.phi_masks.get(&phi.value) {
                        roots.extend(args.iter().copied());
                    }
                }
            }
        }
        while let Some(b) = roots.pop() {
            for atom in st.bools.support(b) {
                if let Atom::Phi(v) = atom
                    && seen.insert(v)
                {
                    let &(pb, _) = phi_at
                        .get(&v)
                        .ok_or_else(|| unsupported_at(0, "a lane-mask join without a phi"))?;
                    mask_phi_at.push((v, pb));
                    if let Some(args) = st.phi_masks.get(&v) {
                        roots.extend(args.iter().copied());
                    }
                }
            }
        }

        for k in 0..self.order.len() {
            let b = self.order[k];
            let Some(spv) = self.block[b] else {
                continue;
            };
            self.f.select_block(spv);
            for &(v, pb) in &mask_phi_at {
                if pb == b && !self.mask_phis.contains_key(&v) {
                    let id = self.f.phi(self.bool_ty, &[]);
                    self.mask_phis.insert(v, (spv, id));
                }
            }
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let value = phi.value;
                if st.masks.contains_key(&value) || st.highs.contains_key(&value) {
                    self.vals.insert(value, Val::Mask);
                    continue;
                }
                let ty = if phi.reg == Reg::Scc {
                    self.bool_ty
                } else {
                    self.i32_ty
                };
                let id = self.f.phi(ty, &[]);
                self.data_phis.insert((b, i), id);
                self.vals.insert(
                    value,
                    if phi.reg == Reg::Scc {
                        Val::Bit(id)
                    } else {
                        Val::I32(id)
                    },
                );
            }
        }

        // A header joined from several latches needs one phi at the continue
        // block per header phi (and a bool phi for a mask join).
        let loops: Vec<(usize, BlockId)> = self
            .loops
            .iter()
            .filter(|l| l.latches.len() > 1)
            .map(|l| (l.header, l.continue_block))
            .collect();
        for (header, cont) in loops {
            self.f.select_block(cont);
            for (i, phi) in p.blocks[header].phis.iter().enumerate() {
                if st.masks.contains_key(&phi.value) || st.highs.contains_key(&phi.value) {
                    if self.mask_phis.contains_key(&phi.value)
                        && !self.continue_bools.contains_key(&phi.value)
                    {
                        let id = self.f.phi(self.bool_ty, &[]);
                        self.continue_bools.insert(phi.value, id);
                    }
                    continue;
                }
                let ty = if phi.reg == Reg::Scc {
                    self.bool_ty
                } else {
                    self.i32_ty
                };
                let id = self.f.phi(ty, &[]);
                self.continue_phis.insert((header, i), id);
            }
        }
        Ok(())
    }

    /// Fills every phi's incoming pairs, after all values and blocks exist.
    fn fill_phis(&mut self) -> Result<(), ShaderError> {
        let p = self.x.p;
        let st = self.x.st;

        // Data phis of IR blocks.
        for k in 0..self.order.len() {
            let b = self.order[k];
            if self.block[b].is_none() {
                continue;
            }
            let header_loop = self
                .loop_of_header
                .get(&b)
                .copied()
                .filter(|&l| self.loops[l].header == b);
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let Some(&id) = self.data_phis.get(&(b, i)) else {
                    continue;
                };
                let scc = phi.reg == Reg::Scc;
                let mut incoming = Vec::new();
                let mut continue_done = false;
                for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let arg = phi.args[n];
                    if let Some(l) = header_loop
                        && self.loops[l].latches.contains(&q)
                    {
                        // Every back edge branches to the single continue
                        // block: one pair names it, however many latches feed it.
                        if continue_done {
                            continue;
                        }
                        let cont = self.loops[l].continue_block;
                        if self.loops[l].latches.len() > 1 {
                            let cid = *self.continue_phis.get(&(b, i)).ok_or_else(|| {
                                unsupported_at(0, "a loop join without a continue phi")
                            })?;
                            incoming.push((cid, cont));
                        } else {
                            incoming.push((self.get_typed(arg, scc)?, cont));
                        }
                        continue_done = true;
                    } else {
                        incoming.push((self.get_typed(arg, scc)?, self.edge_source(q, b)));
                    }
                }
                self.f.set_phi(id, &incoming);
            }
        }

        // Continue-block data phis (several latches).
        for l in 0..self.loops.len() {
            if self.loops[l].latches.len() <= 1 {
                continue;
            }
            let header = self.loops[l].header;
            for (i, phi) in p.blocks[header].phis.iter().enumerate() {
                let Some(&id) = self.continue_phis.get(&(header, i)) else {
                    continue;
                };
                let scc = phi.reg == Reg::Scc;
                let mut incoming = Vec::new();
                for (n, &q) in p.blocks[header].preds.iter().enumerate() {
                    if !self.is_latch(header, q) || self.block[q].is_none() {
                        continue;
                    }
                    incoming.push((self.get_typed(phi.args[n], scc)?, self.continue_source(q)));
                }
                self.f.set_phi(id, &incoming);
            }
        }

        // Bool phis of lane-mask joins.
        let mask_values: Vec<Value> = self.mask_phis.keys().copied().collect();
        for v in mask_values {
            let &(_, id) = self.mask_phis.get(&v).expect("collected");
            if !st.phi_masks.contains_key(&v) {
                return Err(unsupported_at(0, "a lane-mask join of an untracked mask"));
            }
            let (b, _) = p
                .blocks
                .iter()
                .enumerate()
                .find_map(|(b, block)| {
                    block
                        .phis
                        .iter()
                        .position(|phi| phi.value == v)
                        .map(|i| (b, i))
                })
                .ok_or_else(|| unsupported_at(0, "a lane-mask join without a phi"))?;
            let header_loop = self
                .loop_of_header
                .get(&b)
                .copied()
                .filter(|&l| self.loops[l].header == b);
            let mut incoming = Vec::new();
            let mut continue_done = false;
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                if self.block[q].is_none() {
                    continue;
                }
                let value = *self
                    .bool_args
                    .get(&(v, n))
                    .ok_or_else(|| unsupported_at(0, "a lane-mask join without its edge"))?;
                if header_loop.is_some() && self.is_latch(b, q) {
                    if continue_done {
                        continue;
                    }
                    let l = header_loop.expect("checked");
                    let merged = if self.loops[l].latches.len() > 1 {
                        *self.continue_bools.get(&v).ok_or_else(|| {
                            unsupported_at(0, "a lane-mask join without its continue phi")
                        })?
                    } else {
                        value
                    };
                    incoming.push((merged, self.loops[l].continue_block));
                    continue_done = true;
                } else {
                    incoming.push((value, self.edge_source(q, b)));
                }
            }
            self.f.set_phi(id, &incoming);
        }

        // Continue-block bool phis (several latches).
        let bools: Vec<(Value, Id)> = self
            .continue_bools
            .iter()
            .map(|(&v, &id)| (v, id))
            .collect();
        for (v, id) in bools {
            if !st.phi_masks.contains_key(&v) {
                return Err(unsupported_at(0, "a lane-mask join of an untracked mask"));
            }
            let (b, _) = p
                .blocks
                .iter()
                .enumerate()
                .find_map(|(b, block)| {
                    block
                        .phis
                        .iter()
                        .position(|phi| phi.value == v)
                        .map(|i| (b, i))
                })
                .ok_or_else(|| unsupported_at(0, "a lane-mask join without a phi"))?;
            if self
                .loop_of_header
                .get(&b)
                .copied()
                .filter(|&l| self.loops[l].header == b)
                .is_none()
            {
                return Err(unsupported_at(0, "a lane-mask continue without a loop"));
            }
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                if !self.is_latch(b, q) || self.block[q].is_none() {
                    continue;
                }
                let value = *self
                    .bool_args
                    .get(&(v, n))
                    .ok_or_else(|| unsupported_at(0, "a lane-mask join without its edge"))?;
                incoming.push((value, self.continue_source(q)));
            }
            self.f.set_phi(id, &incoming);
        }
        Ok(())
    }

    fn get_typed(&mut self, v: Value, scc: bool) -> Result<Id, ShaderError> {
        if scc {
            self.get_bool(v)
        } else {
            self.get_i32(v)
        }
    }

    // ---- blocks and exits ----

    fn emit_entry(&mut self) -> Result<(), ShaderError> {
        let entry = self.order.first().copied().unwrap_or(0);
        let spv = self
            .block
            .get(entry)
            .and_then(|b| *b)
            .ok_or_else(|| unsupported_at(0, "a program with no entry"))?;
        self.f.select_block(spv);

        // Staging variables, one per output target, in the entry block.
        let colors: Vec<u8> = self.color_out.keys().copied().collect();
        for n in colors {
            let ptr = self.f.module().pointer(StorageClass::Function, self.v4_ty);
            let var = self.f.variable(ptr, StorageClass::Function);
            let zero = self.zero_v4();
            self.f.store(var, zero);
            self.color_stage.insert(n, var);
        }
        let params: Vec<u8> = self.param_out.keys().copied().collect();
        for row in params {
            let ptr = self.f.module().pointer(StorageClass::Function, self.v4_ty);
            let var = self.f.variable(ptr, StorageClass::Function);
            let zero = self.zero_v4();
            self.f.store(var, zero);
            self.param_stage.insert(row, var);
        }
        if self.position_out.is_some() {
            let ptr = self.f.module().pointer(StorageClass::Function, self.v4_ty);
            let var = self.f.variable(ptr, StorageClass::Function);
            let zero = self.zero_v4();
            self.f.store(var, zero);
            self.position_stage = Some(var);
        }
        if self.depth_out.is_some() {
            let ptr = self.f.module().pointer(StorageClass::Function, self.f32_ty);
            let var = self.f.variable(ptr, StorageClass::Function);
            let zero = self.f.constant_f32(0.0);
            self.f.store(var, zero);
            self.depth_stage = Some(var);
        }

        // Entry values of the registers.
        let inputs = self.x.p.inputs.clone();
        for (reg, value) in inputs {
            let val = match reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Mask,
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::S(_) => match self.x.io.inputs.iter().find(|i| i.0 == value).map(|i| i.1) {
                    Some(input) => self.input_value(input)?,
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::V(_) => match self.x.io.inputs.iter().find(|i| i.0 == value).map(|i| i.1) {
                    Some(input) => self.input_value(input)?,
                    // Registers nobody set read as zero, as on the console
                    // and as the DXIL lowering assumes.
                    None => Val::I32(self.const_i32(0)),
                },
            };
            self.vals.insert(value, val);
        }
        Ok(())
    }

    fn emit_block(&mut self, b: usize) -> Result<(), ShaderError> {
        let spv = self.block[b].expect("reachable");
        self.f.select_block(spv);
        self.cur_ir = b;
        let p = self.x.p;
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            self.cur_inst = i;
            match self.emit_inst(b, i, inst) {
                Ok(()) => {}
                Err(ShaderError::Unsupported { offset: 0, what }) => {
                    return Err(unsupported_at(inst.machine.offset, what));
                }
                Err(error) => return Err(error),
            }
        }
        // The Boolean expressions an edge brings to a lane-mask join are
        // computed here, where their atoms dominate the edge.
        for s in p.blocks[b].exit.successors() {
            self.edge_bools(b, s)?;
        }
        self.emit_exit(b)
    }

    fn emit_exit(&mut self, b: usize) -> Result<(), ShaderError> {
        let exit = self.x.st.exits[b];
        let header_loop = self
            .loop_of_header
            .get(&b)
            .copied()
            .filter(|&l| self.loops[l].header == b);
        match exit {
            LaneExit::Jump(target) => {
                let to = self.edge_target(b, target);
                if let Some(l) = header_loop {
                    self.emit_loop_merge(l);
                }
                self.f.branch(to);
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                if let Some(l) = header_loop {
                    self.emit_loop_merge(l);
                    if let Some(&s) = self.split.get(&b) {
                        let _ = (&taken, &not_taken);
                        self.f.branch(s);
                    } else {
                        let cond = self.lower_bool(when, self.block[b].expect("reachable"))?;
                        let (t, n) = (self.edge_target(b, taken), self.edge_target(b, not_taken));
                        self.f.branch_if(cond, t, n);
                    }
                } else {
                    let cond = self.lower_bool(when, self.block[b].expect("reachable"))?;
                    let merge = self.selection_merge(b);
                    self.f.selection_merge(merge);
                    let (t, n) = (self.edge_target(b, taken), self.edge_target(b, not_taken));
                    self.f.branch_if(cond, t, n);
                }
            }
            LaneExit::End => {
                self.flush_outputs();
                self.f.ret();
            }
            LaneExit::Indirect => {
                return Err(unsupported_at(
                    self.x.p.blocks[b].offset,
                    "an indirect exit",
                ));
            }
        }
        Ok(())
    }

    fn emit_loop_merge(&mut self, l: usize) {
        let merge = self.loops[l].merge;
        let continue_target = self.loops[l].continue_block;
        self.f.merge(Merge::Loop {
            merge,
            continue_target,
            control: LoopControl::NONE,
            params: Vec::new(),
        });
    }

    /// The merge block of a selection.
    fn selection_merge(&mut self, b: usize) -> BlockId {
        let j = self.ipdom.get(b).copied().flatten();
        if let Some(j) = j
            && let Some(&l) = self.loop_of_header.get(&j)
            && self.loops[l].body.get(b).copied().unwrap_or(false)
        {
            return self.loops[l].continue_block;
        }
        match j {
            Some(j) if j != b && self.block.get(j).is_some_and(|x| x.is_some()) => {
                self.block[j].expect("checked")
            }
            _ => {
                if let Some(l) = self.inner.get(b).copied().flatten() {
                    return self.loops[l].continue_block;
                }
                let block = self.f.new_block();
                self.extras.push((block, Extra::Return));
                block
            }
        }
    }

    /// Where the edge from `q` to `target` goes in SPIR-V: through the loop's
    /// continue block for a back edge.
    fn edge_target(&self, q: usize, target: usize) -> BlockId {
        if let Some(l) = self.loop_of_header.get(&target).copied()
            && self.loops[l].latches.contains(&q)
        {
            return self.loops[l].continue_block;
        }
        self.block[target].expect("reachable successor")
    }

    /// The block a phi's incoming pair names for predecessor `q`.
    fn edge_source(&self, q: usize, target: usize) -> BlockId {
        if let Some(&s) = self.split.get(&q) {
            return s;
        }
        if let Some(l) = self.loop_of_header.get(&target).copied()
            && self.loops[l].latches.contains(&q)
        {
            return self.loops[l].continue_block;
        }
        self.block[q].expect("reachable predecessor")
    }

    /// The block from which a latch's edge into the loop's continue block
    /// branches.
    fn continue_source(&self, q: usize) -> BlockId {
        if let Some(&s) = self.split.get(&q) {
            return s;
        }
        self.block[q].expect("reachable latch")
    }

    fn is_latch(&self, header: usize, q: usize) -> bool {
        self.loop_of_header
            .get(&header)
            .is_some_and(|&l| self.loops[l].latches.contains(&q))
    }

    /// The Boolean a lane-mask phi's edge from `q` to `s` brings, lowered in `q`.
    fn edge_bools(&mut self, q: usize, s: usize) -> Result<(), ShaderError> {
        let p = self.x.p;
        let st = self.x.st;
        if self.block[s].is_none() {
            return Ok(());
        }
        let preds: Vec<usize> = p.blocks[s]
            .preds
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x == q)
            .map(|(n, _)| n)
            .collect();
        if preds.is_empty() {
            return Ok(());
        }
        for phi in &p.blocks[s].phis {
            let v = phi.value;
            if !self.mask_phis.contains_key(&v) {
                continue;
            }
            let Some(args) = st.phi_masks.get(&v) else {
                continue;
            };
            for &n in &preds {
                let Some(&arg) = args.get(n) else {
                    continue;
                };
                let block = self.block[q].expect("reachable");
                let id = self.lower_bool(arg, block)?;
                self.bool_args.insert((v, n), id);
            }
        }
        Ok(())
    }

    fn emit_extras(&mut self) -> Result<(), ShaderError> {
        let mut k = 0;
        while k < self.extras.len() {
            let (spv, extra) = self.extras[k];
            self.f.select_block(spv);
            match extra {
                Extra::Continue { header } => {
                    let h = self.block[header].expect("reachable header");
                    self.f.branch(h);
                }
                Extra::LoopBody { header } => {
                    let st = self.x.st;
                    let LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    } = st.exits[header]
                    else {
                        return Err(unsupported_at(
                            self.x.p.blocks[header].offset,
                            "a loop body without a branch",
                        ));
                    };
                    let l = self
                        .loop_of_header
                        .get(&header)
                        .copied()
                        .ok_or_else(|| unsupported_at(0, "a loop body without a loop"))?;
                    let cond = self.lower_bool(when, spv)?;
                    let j = self.ipdom.get(header).copied().flatten();
                    let merge = match j {
                        Some(j)
                            if j != header
                                && self.loops[l].body.get(j).copied().unwrap_or(false) =>
                        {
                            self.block[j].expect("reachable join")
                        }
                        _ => self.loops[l].continue_block,
                    };
                    let (t, n) = (
                        self.loop_successor(header, taken),
                        self.loop_successor(header, not_taken),
                    );
                    self.f.selection_merge(merge);
                    self.f.branch_if(cond, t, n);
                }
                Extra::Return => {
                    self.flush_outputs();
                    self.f.ret();
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// A split header's successor: through a loop's continue block for a back
    /// edge, else its own block.
    fn loop_successor(&self, header: usize, target: usize) -> BlockId {
        if let Some(l) = self.loop_of_header.get(&target).copied()
            && self.loops[l].latches.contains(&header)
        {
            return self.loops[l].continue_block;
        }
        self.block[target].expect("reachable loop successor")
    }

    fn flush_outputs(&mut self) {
        let colors: Vec<(Id, Id)> = self
            .color_stage
            .iter()
            .filter_map(|(&n, &stage)| self.color_out.get(&n).map(|&out| (stage, out)))
            .collect();
        for (stage, out) in colors {
            let v = self.f.load(self.v4_ty, stage);
            self.f.store(out, v);
        }
        let params: Vec<(Id, Id)> = self
            .param_stage
            .iter()
            .filter_map(|(&n, &stage)| self.param_out.get(&n).map(|&out| (stage, out)))
            .collect();
        for (stage, out) in params {
            let v = self.f.load(self.v4_ty, stage);
            self.f.store(out, v);
        }
        if let (Some(stage), Some(out)) = (self.position_stage, self.position_out) {
            let v = self.f.load(self.v4_ty, stage);
            self.f.store(out, v);
        }
        if let (Some(stage), Some(out)) = (self.depth_stage, self.depth_out) {
            let v = self.f.load(self.f32_ty, stage);
            self.f.store(out, v);
        }
    }

    // ---- values ----

    fn const_i32(&mut self, x: u32) -> Id {
        self.f.constant_i32(x as i32)
    }

    fn const_bool(&mut self, x: bool) -> Id {
        self.f.module().constant_bool(x)
    }

    fn zero_v4(&mut self) -> Id {
        let z = self.f.constant_f32(0.0);
        self.f
            .module()
            .constant_composite(self.v4_ty, &[z, z, z, z])
    }

    fn get_i32(&mut self, v: Value) -> Result<Id, ShaderError> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(b) => {
                let one = self.const_i32(1);
                let zero = self.const_i32(0);
                Ok(self.f.select(self.i32_ty, b, one, zero))
            }
            Val::Missing(what) => Err(unsupported_at(0, what)),
            Val::Mask => Err(unsupported_at(0, "a lane mask read as data")),
        }
    }

    fn get_bool(&mut self, v: Value) -> Result<Id, ShaderError> {
        match self.get(v)? {
            Val::Bit(b) => Ok(b),
            Val::I32(x) => {
                let zero = self.const_i32(0);
                Ok(self.f.i_not_equal(x, zero))
            }
            Val::Missing(what) => Err(unsupported_at(0, what)),
            Val::Mask => {
                let st = self.x.st;
                if let Some(&lo) = st
                    .highs
                    .get(&v)
                    .filter(|lo| self.lane_bits.contains_key(lo))
                {
                    return Ok(self.lane_bits[&lo]);
                }
                if let Some(&b) = st.masks.get(&v) {
                    let block = self.f.current();
                    self.lower_bool(b, block)
                } else {
                    Err(unsupported_at(0, "an opaque lane mask"))
                }
            }
        }
    }

    fn get(&self, v: Value) -> Result<Val, ShaderError> {
        if let Some(&val) = self.vals.get(&v) {
            return Ok(val);
        }
        if let Some(what) = self.lane_fail.get(&v) {
            return Ok(Val::Missing(what));
        }
        if self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v) {
            return Ok(Val::Mask);
        }
        Err(unsupported_at(0, "a value defined after its use"))
    }

    /// A lane mask's per-lane Boolean.
    fn mask_bool(&mut self, v: Value) -> Result<Id, ShaderError> {
        if let Some(&b) = self.lane_bits.get(&v) {
            return Ok(b);
        }
        let st = self.x.st;
        if let Some(&b) = st.masks.get(&v) {
            let block = self.f.current();
            return self.lower_bool(b, block);
        }
        if let Some(&lo) = st.highs.get(&v) {
            if let Some(&b) = self.lane_bits.get(&lo) {
                return Ok(b);
            }
            if let Some(&b) = st.masks.get(&lo) {
                let block = self.f.current();
                return self.lower_bool(b, block);
            }
        }
        Err(unsupported_at(0, "a select on an untracked mask"))
    }

    fn lower_bool(&mut self, b: Bool, at: BlockId) -> Result<Id, ShaderError> {
        if b == Bool::TRUE {
            return Ok(self.const_bool(true));
        }
        if b == Bool::FALSE {
            return Ok(self.const_bool(false));
        }
        if let Some(&id) = self.bools.get(&(at, b)) {
            return Ok(id);
        }
        let node = self
            .x
            .st
            .bools
            .node(b)
            .ok_or_else(|| unsupported_at(0, "a lane boolean"))?;
        let (atom, lo, hi) = node;
        let a = self.atom_bool(atom)?;
        let id = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => self.f.logical_not(a),
            (Bool::FALSE, h) => {
                let h = self.lower_bool(h, at)?;
                self.f.logical_and(a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.lower_bool(l, at)?;
                self.f.logical_or(a, l)
            }
            (l, h) => {
                let l = self.lower_bool(l, at)?;
                let h = self.lower_bool(h, at)?;
                self.f.select(self.bool_ty, a, h, l)
            }
        };
        self.bools.insert((at, b), id);
        Ok(id)
    }

    fn atom_bool(&mut self, atom: Atom) -> Result<Id, ShaderError> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                unsupported_at(
                    0,
                    self.lane_fail
                        .get(&v)
                        .copied()
                        .unwrap_or("a lane mask from a carry"),
                )
            }),
            Atom::Uniform(v) => self.get_bool(v),
            Atom::Phi(v) => self
                .mask_phis
                .get(&v)
                .map(|&(_, id)| id)
                .ok_or_else(|| unsupported_at(0, "a lane-mask join without a phi")),
            Atom::Quad(_) | Atom::QuadLive(_) => Err(unsupported_at(0, "a pixel quad lane mask")),
            Atom::Opaque(..) => Err(unsupported_at(0, "an opaque lane mask")),
            Atom::Constant(k) => {
                if k == 0 {
                    Ok(self.const_bool(false))
                } else if k == u64::MAX {
                    Ok(self.const_bool(true))
                } else {
                    Err(unsupported_at(0, "a constant lane mask"))
                }
            }
        }
    }

    fn value_of(&mut self, inst: &Inst, op: Operand) -> Result<Id, ShaderError> {
        match op {
            Operand::Scalar {
                code: crate::gfx10::NULL,
                ..
            } => Ok(self.const_i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or_else(|| {
                    unsupported_at(inst.machine.offset, "an unread scalar operand")
                })?;
                self.get_i32(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or_else(|| {
                    unsupported_at(inst.machine.offset, "an unread vector operand")
                })?;
                self.get_i32(v)
            }
            Operand::Const(c) => {
                let x = crate::resource::inline(c)
                    .ok_or_else(|| unsupported_at(inst.machine.offset, "a special operand"))?;
                Ok(self.const_i32(x))
            }
            Operand::Literal(x) => Ok(self.const_i32(x)),
            Operand::Attr { .. } => {
                Err(unsupported_at(inst.machine.offset, "an attribute operand"))
            }
        }
    }

    fn float_of(&mut self, inst: &Inst, op: Operand) -> Result<Id, ShaderError> {
        let x = self.value_of(inst, op)?;
        Ok(self.f.bitcast(self.f32_ty, x))
    }

    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<Id, ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "a float operand"));
        };
        let op = *v
            .src
            .get(k)
            .ok_or_else(|| unsupported_at(inst.machine.offset, "a missing operand"))?;
        let mut f = self.float_of(inst, op)?;
        if v.abs >> k & 1 != 0 {
            let set = self.glsl()?;
            f = self.f.ext_inst(self.f32_ty, set, GLSL_FABS, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.f.fneg(self.f32_ty, f);
        }
        Ok(f)
    }

    fn glsl(&mut self) -> Result<Id, ShaderError> {
        if self.glsl_set.is_none() {
            let set = self.f.module().ext_inst_import("GLSL.std.450");
            self.glsl_set = Some(set);
        }
        Ok(self.glsl_set.expect("set"))
    }

    // ---- instruction lowering ----

    fn emit_inst(&mut self, b: usize, i: usize, inst: &Inst) -> Result<(), ShaderError> {
        let name = inst.name();
        if name.is_empty() {
            return Err(unsupported_at(inst.machine.offset, "an unknown opcode"));
        }
        match &inst.fields {
            Fields::Sopp { .. } => {
                if is_skippable_sopp(name) {
                    Ok(())
                } else {
                    Err(unsupported_at(inst.machine.offset, name))
                }
            }
            Fields::Exp { .. } => self.export(b, i, inst),
            Fields::Valu(_) => self.valu(inst),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Smem { .. }
            | Fields::Ds { .. }
            | Fields::Buffer { .. }
            | Fields::Image { .. }
            | Fields::Flat { .. }
            | Fields::Vintrp { .. } => Err(unsupported_at(inst.machine.offset, name)),
        }
    }

    fn is_mask(&self, v: Value) -> bool {
        self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v)
    }

    fn set_write(&mut self, value: Value, id: Id) {
        if self.is_mask(value) {
            self.vals.insert(value, Val::Mask);
        } else {
            self.vals.insert(value, Val::I32(id));
        }
    }

    fn set_scc(&mut self, inst: &Inst, id: Id) {
        if let Some(v) = inst.write(Reg::Scc) {
            self.vals.insert(v, Val::Bit(id));
        }
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<Id>, ShaderError> {
        let Some(g) = self.x.st.guards[b][i] else {
            return Ok(None);
        };
        let block = self.block[b].expect("reachable");
        Ok(Some(self.lower_bool(g, block)?))
    }

    /// The register's old value, what a lane outside a guard keeps. Like the
    /// DXIL lowering's `kept`, a value with no form (an unsupported hardware
    /// input) reads as zero.
    fn old_value(&mut self, inst: &Inst, reg: Reg) -> Result<Id, ShaderError> {
        let Some(v) = inst.read(reg) else {
            return Ok(self.const_i32(0));
        };
        Ok(match self.get_i32(v) {
            Ok(x) => x,
            Err(_) => self.const_i32(0),
        })
    }

    /// A VGPR write: under a guard, the lane keeps the old value.
    fn write_vec(
        &mut self,
        inst: &Inst,
        reg: Reg,
        new: Id,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let Some(value) = inst.write(reg) else {
            return Ok(());
        };
        let new = match guard {
            Some(g) => {
                let old = self.old_value(inst, reg)?;
                self.f.select(self.i32_ty, g, new, old)
            }
            None => new,
        };
        self.set_write(value, new);
        Ok(())
    }

    fn write_scalar(&mut self, inst: &Inst, _reg: Reg, new: Id) -> Result<(), ShaderError> {
        let Some(value) = inst.write(_reg) else {
            return Ok(());
        };
        self.set_write(value, new);
        Ok(())
    }

    fn vdst(inst: &Inst) -> Result<Reg, ShaderError> {
        match &inst.fields {
            Fields::Valu(v) => match v.dst {
                Some(Operand::Vector { reg, .. }) => Ok(Reg::V(reg)),
                Some(Operand::Scalar { code, .. }) => Ok(Reg::S(code)),
                _ => Err(unsupported_at(
                    inst.machine.offset,
                    "a result without a register",
                )),
            },
            _ => Err(unsupported_at(inst.machine.offset, "a value result")),
        }
    }

    fn write_float(
        &mut self,
        inst: &Inst,
        mut f: Id,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "a float result"));
        };
        if v.omod != 0 {
            let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
            let c = self.f.constant_f32(factor);
            f = self.f.fmul(self.f32_ty, f, c);
        }
        if v.clamp {
            let set = self.glsl()?;
            let zero = self.f.constant_f32(0.0);
            let one = self.f.constant_f32(1.0);
            f = self
                .f
                .ext_inst(self.f32_ty, set, GLSL_FCLAMP, &[f, zero, one]);
        }
        let bits = self.f.bitcast(self.i32_ty, f);
        let reg = Self::vdst(inst)?;
        match reg {
            Reg::V(_) => self.write_vec(inst, reg, bits, guard),
            Reg::S(_) => self.write_scalar(inst, reg, bits),
            Reg::Scc => Err(unsupported_at(inst.machine.offset, "a float SCC result")),
        }
    }

    fn write_int(&mut self, inst: &Inst, x: Id, guard: Option<Id>) -> Result<(), ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "an integer result"));
        };
        if v.omod != 0 || v.clamp {
            return Err(unsupported_at(
                inst.machine.offset,
                "integer output modifiers",
            ));
        }
        match Self::vdst(inst)? {
            Reg::V(_) => self.write_vec(inst, Self::vdst(inst)?, x, guard),
            Reg::S(_) => self.write_scalar(inst, Self::vdst(inst)?, x),
            Reg::Scc => Err(unsupported_at(inst.machine.offset, "an integer SCC result")),
        }
    }

    // ---- VALU ----

    fn valu(&mut self, inst: &Inst) -> Result<(), ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let at = inst.machine.offset;
        if v.dpp.is_some() {
            return Err(unsupported_at(at, name));
        }
        if v.sdwa.is_some() {
            return Err(unsupported_at(at, name));
        }
        if let Some(rest) = name
            .strip_prefix("v_cmp_")
            .or_else(|| name.strip_prefix("v_cmpx_"))
        {
            return self.compare(inst, rest);
        }
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        if v.opsel != 0 {
            return Err(unsupported_at(at, name));
        }
        let src = |l: &mut Self, k: usize| -> Result<Id, ShaderError> {
            let op = *v
                .src
                .get(k)
                .ok_or_else(|| unsupported_at(at, "a missing operand"))?;
            l.value_of(inst, op)
        };
        if let Some((op, _signed)) = integer_op(name) {
            if v.abs != 0 || v.neg != 0 {
                return Err(unsupported_at(at, name));
            }
            let (a, b) = (src(self, 0)?, src(self, 1)?);
            let x = self.binary_int(op, a, b);
            return self.write_int(inst, x, guard);
        }
        match name {
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let f = self.fsrc(inst, 0)?;
                    return self.write_float(inst, f, guard);
                }
                let a = src(self, 0)?;
                self.write_int(inst, a, guard)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                let x = match name {
                    "v_add_f32" => self.f.fadd(self.f32_ty, a, b),
                    "v_sub_f32" => self.f.fsub(self.f32_ty, a, b),
                    "v_subrev_f32" => self.f.fsub(self.f32_ty, b, a),
                    "v_mul_f32" | "v_mul_legacy_f32" => self.f.fmul(self.f32_ty, a, b),
                    "v_max_f32" => self.float_max_min(true, a, b),
                    _ => self.float_max_min(false, a, b),
                };
                self.write_float(inst, x, guard)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let set = self.glsl()?;
                let x = self.f.ext_inst(self.f32_ty, set, GLSL_FMA, &[a, b, c]);
                self.write_float(inst, x, guard)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                let src_reg = Self::vdst(inst)?;
                let old = match self.old_value(inst, src_reg) {
                    Ok(bits) => self.f.bitcast(self.f32_ty, bits),
                    Err(_) => self.f.constant_f32(0.0),
                };
                let x = match name {
                    "v_fmac_f32" => {
                        let set = self.glsl()?;
                        self.f.ext_inst(self.f32_ty, set, GLSL_FMA, &[a, b, old])
                    }
                    _ => {
                        let m = self.f.fmul(self.f32_ty, a, b);
                        self.f.fadd(self.f32_ty, m, old)
                    }
                };
                self.write_float(inst, x, guard)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let m = self.f.fmul(self.f32_ty, a, b);
                let x = self.f.fadd(self.f32_ty, m, c);
                self.write_float(inst, x, guard)
            }
            "v_max3_f32" | "v_min3_f32" => {
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let t = self.float_max_min(name == "v_max3_f32", a, b);
                let x = self.float_max_min(name == "v_max3_f32", t, c);
                self.write_float(inst, x, guard)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = self.fsrc(inst, 0)?;
                let one = self.f.constant_f32(1.0);
                let x = self.f.fdiv(self.f32_ty, one, a);
                self.write_float(inst, x, guard)
            }
            "v_sqrt_f32" | "v_rsq_f32" | "v_rndne_f32" | "v_floor_f32" | "v_ceil_f32"
            | "v_trunc_f32" | "v_fract_f32" => {
                let a = self.fsrc(inst, 0)?;
                let set = self.glsl()?;
                let op = match name {
                    "v_sqrt_f32" => GLSL_SQRT,
                    "v_rsq_f32" => GLSL_INVERSE_SQRT,
                    "v_rndne_f32" => GLSL_ROUND_EVEN,
                    "v_floor_f32" => GLSL_FLOOR,
                    "v_ceil_f32" => GLSL_CEIL,
                    "v_trunc_f32" => GLSL_TRUNC,
                    _ => GLSL_FRACT,
                };
                let x = self.f.ext_inst(self.f32_ty, set, op, &[a]);
                self.write_float(inst, x, guard)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_i32_f32" | "v_cvt_u32_f32"
            | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = self.fsrc(inst, 0)?;
                if name == "v_cvt_rpi_i32_f32" {
                    let h = self.f.constant_f32(0.5);
                    a = self.f.fadd(self.f32_ty, a, h);
                }
                if name == "v_cvt_flr_i32_f32" || name == "v_cvt_rpi_i32_f32" {
                    let set = self.glsl()?;
                    a = self.f.ext_inst(self.f32_ty, set, GLSL_FLOOR, &[a]);
                }
                let x = match name {
                    "v_cvt_f32_i32" => {
                        let bits = self.value_of(inst, v.src[0])?;
                        self.f.convert_s_to_f(self.f32_ty, bits)
                    }
                    "v_cvt_f32_u32" => {
                        let bits = self.value_of(inst, v.src[0])?;
                        self.f.convert_u_to_f(self.f32_ty, bits)
                    }
                    "v_cvt_u32_f32" => self.f.convert_f_to_u(self.i32_ty, a),
                    _ => self.f.convert_f_to_s(self.i32_ty, a),
                };
                if name.starts_with("v_cvt_f32") {
                    self.write_float(inst, x, guard)
                } else {
                    self.write_int(inst, x, guard)
                }
            }
            "v_cndmask_b32" => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                let cond = match mask {
                    Some(m) => self.mask_bool(m)?,
                    None => return Err(unsupported_at(at, "a select on an untracked mask")),
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                    let x = self.f.select(self.f32_ty, cond, b, a);
                    return self.write_float(inst, x, guard);
                }
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let x = self.f.select(self.i32_ty, cond, b, a);
                self.write_int(inst, x, guard)
            }
            "v_not_b32" => {
                let a = src(self, 0)?;
                let ones = self.const_i32(u32::MAX);
                let x = self.f.xor(self.i32_ty, a, ones);
                self.write_int(inst, x, guard)
            }
            "v_bfrev_b32" => {
                let a = src(self, 0)?;
                let x = self.f.bit_reverse(self.i32_ty, a);
                self.write_int(inst, x, guard)
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let n = self.f.bit_count(self.i32_ty, a);
                let x = self.f.iadd(self.i32_ty, n, b);
                self.write_int(inst, x, guard)
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
                let x = self.bfe(a, off, w, name == "v_bfe_i32");
                self.write_int(inst, x, guard)
            }
            "v_bfi_b32" => {
                let (m, a, b) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
                let ones = self.const_i32(u32::MAX);
                let nm = self.f.xor(self.i32_ty, m, ones);
                let x = self.f.and(self.i32_ty, m, a);
                let y = self.f.and(self.i32_ty, nm, b);
                let r = self.f.or(self.i32_ty, x, y);
                self.write_int(inst, r, guard)
            }
            "v_bfm_b32" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let k31 = self.const_i32(31);
                let a = self.f.and(self.i32_ty, a, k31);
                let b = self.f.and(self.i32_ty, b, k31);
                let one = self.const_i32(1);
                let m = self.f.shl(self.i32_ty, one, a);
                let m = self.f.isub(self.i32_ty, m, one);
                let x = self.f.shl(self.i32_ty, m, b);
                self.write_int(inst, x, guard)
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                let (a, b, sh) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
                let k31 = self.const_i32(31);
                let sh = if name == "v_alignbyte_b32" {
                    let three = self.const_i32(3);
                    let t = self.f.and(self.i32_ty, sh, three);
                    self.f.shl(self.i32_ty, t, three)
                } else {
                    self.f.and(self.i32_ty, sh, k31)
                };
                let k32 = self.const_i32(32);
                let lo = self.f.shr_u(self.i32_ty, b, sh);
                let left = self.f.isub(self.i32_ty, k32, sh);
                let left = self.f.and(self.i32_ty, left, k31);
                let hi = self.f.shl(self.i32_ty, a, left);
                let zero = self.const_i32(0);
                let none = self.f.i_equal(sh, zero);
                let hi = self.f.select(self.i32_ty, none, zero, hi);
                let x = self.f.or(self.i32_ty, lo, hi);
                self.write_int(inst, x, guard)
            }
            "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let signed = name.contains("_i32_");
                let sh = self.const_i32(8);
                let ta = self.f.shl(self.i32_ty, a, sh);
                let a = if signed {
                    self.f.shr_s(self.i32_ty, ta, sh)
                } else {
                    self.f.shr_u(self.i32_ty, ta, sh)
                };
                let tb = self.f.shl(self.i32_ty, b, sh);
                let b = if signed {
                    self.f.shr_s(self.i32_ty, tb, sh)
                } else {
                    self.f.shr_u(self.i32_ty, tb, sh)
                };
                let m = self.f.imul(self.i32_ty, a, b);
                let x = if name.starts_with("v_mad") {
                    let d = src(self, 2)?;
                    self.f.iadd(self.i32_ty, m, d)
                } else {
                    m
                };
                self.write_int(inst, x, guard)
            }
            "v_mul_hi_u32" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let x = self.mul_hi_u32(a, b);
                self.write_int(inst, x, guard)
            }
            "v_min_i32" | "v_max_i32" | "v_min_u32" | "v_max_u32" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let cond = match name {
                    "v_min_i32" => self.f.s_less_than(a, b),
                    "v_max_i32" => self.f.s_greater_than(a, b),
                    "v_min_u32" => self.f.u_less_than(a, b),
                    _ => self.f.u_greater_than(a, b),
                };
                let x = self.f.select(self.i32_ty, cond, a, b);
                self.write_int(inst, x, guard)
            }
            "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => {
                let (a, b, c) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
                let signed = name.ends_with("i32");
                let lt = |l: &mut Self, x: Id, y: Id| {
                    if signed {
                        l.f.s_less_than(x, y)
                    } else {
                        l.f.u_less_than(x, y)
                    }
                };
                let gt = |l: &mut Self, x: Id, y: Id| {
                    if signed {
                        l.f.s_greater_than(x, y)
                    } else {
                        l.f.u_greater_than(x, y)
                    }
                };
                let x = if name.starts_with("v_min3") {
                    let p = lt(self, a, b);
                    let t = self.f.select(self.i32_ty, p, a, b);
                    let p = lt(self, t, c);
                    self.f.select(self.i32_ty, p, t, c)
                } else if name.starts_with("v_max3") {
                    let p = gt(self, a, b);
                    let t = self.f.select(self.i32_ty, p, a, b);
                    let p = gt(self, t, c);
                    self.f.select(self.i32_ty, p, t, c)
                } else {
                    let lo_p = lt(self, a, b);
                    let lo = self.f.select(self.i32_ty, lo_p, a, b);
                    let hi_p = gt(self, a, b);
                    let hi = self.f.select(self.i32_ty, hi_p, a, b);
                    let p = lt(self, hi, c);
                    let t = self.f.select(self.i32_ty, p, hi, c);
                    let p = gt(self, lo, t);
                    self.f.select(self.i32_ty, p, lo, t)
                };
                self.write_int(inst, x, guard)
            }
            _ => Err(unsupported_at(at, name)),
        }
    }

    fn binary_int(&mut self, op: BinOp, a: Id, b: Id) -> Id {
        match op {
            BinOp::Add => self.f.iadd(self.i32_ty, a, b),
            BinOp::Sub => self.f.isub(self.i32_ty, a, b),
            BinOp::SubRev => self.f.isub(self.i32_ty, b, a),
            BinOp::Mul => self.f.imul(self.i32_ty, a, b),
            BinOp::And => self.f.and(self.i32_ty, a, b),
            BinOp::Or => self.f.or(self.i32_ty, a, b),
            BinOp::Xor => self.f.xor(self.i32_ty, a, b),
            // The reversed VALU shifts name the shift first: `a` shifts `b`.
            BinOp::Shl => {
                let k31 = self.const_i32(31);
                let shift = self.f.and(self.i32_ty, a, k31);
                self.f.shl(self.i32_ty, b, shift)
            }
            BinOp::ShrU => {
                let k31 = self.const_i32(31);
                let shift = self.f.and(self.i32_ty, a, k31);
                self.f.shr_u(self.i32_ty, b, shift)
            }
            BinOp::ShrS => {
                let k31 = self.const_i32(31);
                let shift = self.f.and(self.i32_ty, a, k31);
                self.f.shr_s(self.i32_ty, b, shift)
            }
        }
    }

    fn bfe(&mut self, a: Id, off: Id, width: Id, signed: bool) -> Id {
        let k31 = self.const_i32(31);
        let k32 = self.const_i32(32);
        let zero = self.const_i32(0);
        let one = self.const_i32(1);
        let ones = self.const_i32(u32::MAX);
        let off = self.f.and(self.i32_ty, off, k31);
        let shifted = if signed {
            self.f.shr_s(self.i32_ty, a, off)
        } else {
            self.f.shr_u(self.i32_ty, a, off)
        };
        let full = self.f.u_greater_equal(width, k32);
        let w = self.f.and(self.i32_ty, width, k31);
        let mask = self.f.shl(self.i32_ty, one, w);
        let mask = self.f.isub(self.i32_ty, mask, one);
        let mask = self.f.select(self.i32_ty, full, ones, mask);
        let r = self.f.and(self.i32_ty, shifted, mask);
        if !signed {
            return r;
        }
        let left = self.f.isub(self.i32_ty, k32, w);
        let left = self.f.and(self.i32_ty, left, k31);
        let t = self.f.shl(self.i32_ty, r, left);
        let t = self.f.shr_s(self.i32_ty, t, left);
        let is0 = self.f.i_equal(w, zero);
        let keep = self.f.logical_or(full, is0);
        self.f.select(self.i32_ty, keep, r, t)
    }

    fn mul_hi_u32(&mut self, a: Id, b: Id) -> Id {
        let k16 = self.const_i32(16);
        let mask = self.const_i32(0xFFFF);
        let a_lo = self.f.and(self.i32_ty, a, mask);
        let a_hi = self.f.shr_u(self.i32_ty, a, k16);
        let b_lo = self.f.and(self.i32_ty, b, mask);
        let b_hi = self.f.shr_u(self.i32_ty, b, k16);
        let p0 = self.f.imul(self.i32_ty, a_lo, b_lo);
        let p1 = self.f.imul(self.i32_ty, a_hi, b_lo);
        let p2 = self.f.imul(self.i32_ty, a_lo, b_hi);
        let p3 = self.f.imul(self.i32_ty, a_hi, b_hi);
        let t0 = self.f.shr_u(self.i32_ty, p0, k16);
        let t1 = self.f.and(self.i32_ty, p1, mask);
        let t2 = self.f.and(self.i32_ty, p2, mask);
        let mid = self.f.iadd(self.i32_ty, t0, t1);
        let mid = self.f.iadd(self.i32_ty, mid, t2);
        let s1 = self.f.shr_u(self.i32_ty, p1, k16);
        let hi = self.f.iadd(self.i32_ty, p3, s1);
        let s2 = self.f.shr_u(self.i32_ty, p2, k16);
        let hi = self.f.iadd(self.i32_ty, hi, s2);
        let s3 = self.f.shr_u(self.i32_ty, mid, k16);
        self.f.iadd(self.i32_ty, hi, s3)
    }

    fn float_max_min(&mut self, max: bool, a: Id, b: Id) -> Id {
        let set = self.glsl().expect("ext inst import");
        let r = self.f.ext_inst(
            self.f32_ty,
            set,
            if max { GLSL_FMAX } else { GLSL_FMIN },
            &[a, b],
        );
        let (ia, ib) = (
            self.f.bitcast(self.i32_ty, a),
            self.f.bitcast(self.i32_ty, b),
        );
        let either = self.f.or(self.i32_ty, ia, ib);
        let magnitude = self.const_i32(0x7FFF_FFFF);
        let either = self.f.and(self.i32_ty, either, magnitude);
        let zero = self.const_i32(0);
        let zeros = self.f.i_equal(either, zero);
        let sign = if max {
            self.f.and(self.i32_ty, ia, ib)
        } else {
            self.f.or(self.i32_ty, ia, ib)
        };
        let signed = self.f.bitcast(self.f32_ty, sign);
        self.f.select(self.f32_ty, zeros, signed, r)
    }

    fn fcmp(&mut self, op: u32, a: Id, b: Id) -> Id {
        self.f.raw_result(op, self.bool_ty, &[a.0, b.0])
    }

    fn is_nan(&mut self, f: Id) -> Id {
        // NaN is unordered with itself.
        self.fcmp(Op::FUnordNotEqual as u32, f, f)
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "a compare"));
        };
        let at = inst.machine.offset;
        let name = inst.name();
        let (op, ty) = rest
            .rsplit_once('_')
            .ok_or_else(|| unsupported_at(at, "a compare"))?;
        let cond = match ty {
            "u32" | "i32" => {
                let a = self.value_of(inst, v.src[0])?;
                let b = self.value_of(inst, v.src[1])?;
                let signed = ty == "i32";
                match op {
                    "eq" => self.f.i_equal(a, b),
                    "ne" | "lg" => self.f.i_not_equal(a, b),
                    "lt" if signed => self.f.s_less_than(a, b),
                    "le" if signed => self.f.s_less_equal(a, b),
                    "gt" if signed => self.f.s_greater_than(a, b),
                    "ge" if signed => self.f.s_greater_equal(a, b),
                    "lt" => self.f.u_less_than(a, b),
                    "le" => self.f.u_less_equal(a, b),
                    "gt" => self.f.u_greater_than(a, b),
                    "ge" => self.f.u_greater_equal(a, b),
                    "f" => self.const_bool(false),
                    "t" => self.const_bool(true),
                    _ => return Err(unsupported_at(at, name)),
                }
            }
            "f32" => {
                if op == "f" {
                    self.const_bool(false)
                } else if op == "tru" || op == "t" {
                    self.const_bool(true)
                } else {
                    let a = self.fsrc(inst, 0)?;
                    let b = self.fsrc(inst, 1)?;
                    let unordered = {
                        let x = self.is_nan(a);
                        let y = self.is_nan(b);
                        self.f.logical_or(x, y)
                    };
                    match op {
                        "lt" => self.f.f_ord_less_than(a, b),
                        "eq" => self.f.f_ord_equal(a, b),
                        "le" => self.fcmp(Op::FOrdLessThanEqual as u32, a, b),
                        "gt" => self.f.f_ord_greater_than(a, b),
                        "ge" => self.fcmp(Op::FOrdGreaterThanEqual as u32, a, b),
                        "lg" => {
                            let x = self.f.f_ord_less_than(a, b);
                            let y = self.f.f_ord_greater_than(a, b);
                            self.f.logical_or(x, y)
                        }
                        "neq" => self.fcmp(Op::FUnordNotEqual as u32, a, b),
                        "nge" => {
                            let x = self.f.f_ord_less_than(a, b);
                            self.f.logical_or(unordered, x)
                        }
                        "ngt" => {
                            let x = self.fcmp(Op::FOrdLessThanEqual as u32, a, b);
                            self.f.logical_or(unordered, x)
                        }
                        "nle" => {
                            let x = self.f.f_ord_greater_than(a, b);
                            self.f.logical_or(unordered, x)
                        }
                        "nlt" => {
                            let x = self.fcmp(Op::FOrdGreaterThanEqual as u32, a, b);
                            self.f.logical_or(unordered, x)
                        }
                        "nlg" => {
                            let x = self.f.f_ord_equal(a, b);
                            self.f.logical_or(unordered, x)
                        }
                        "o" => {
                            let x = self.is_nan(a);
                            let y = self.is_nan(b);
                            let x = self.f.logical_not(x);
                            let y = self.f.logical_not(y);
                            self.f.logical_and(x, y)
                        }
                        "u" => unordered,
                        _ => return Err(unsupported_at(at, name)),
                    }
                }
            }
            _ => return Err(unsupported_at(at, name)),
        };
        self.lane_bits_for(inst, cond);
        Ok(())
    }

    fn lane_bits_for(&mut self, inst: &Inst, cond: Id) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, cond);
        }
        for &(_, w) in &inst.writes {
            self.vals.insert(w, Val::Mask);
        }
    }

    // ---- SALU ----

    fn sop(&mut self, inst: &Inst) -> Result<(), ShaderError> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "a scalar instruction"));
        };
        let name = inst.name();
        let at = inst.machine.offset;
        let dst_value = match *dst {
            Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
            _ => None,
        };
        if dst_value.is_some_and(|v| self.is_mask(v)) {
            return Ok(());
        }
        if matches!(
            name,
            "s_setreg_b32"
                | "s_setreg_imm32_b32"
                | "s_getreg_b32"
                | "s_setpc_b64"
                | "s_swappc_b64"
                | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            return Err(unsupported_at(at, name));
        }
        if name == "s_branch" || name.starts_with("s_cbranch") || name == "s_endpgm" {
            return Ok(());
        }
        let src32 = |l: &mut Self, k: usize| -> Result<Id, ShaderError> {
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.ok_or_else(|| unsupported_at(at, "a missing operand"))?;
                return l.value_of(inst, d);
            }
            let op = *src
                .get(k)
                .ok_or_else(|| unsupported_at(at, "a missing operand"))?;
            l.value_of(inst, op)
        };
        let sext16 = |l: &mut Self| {
            let x = i32::from(imm.unwrap_or(0) as i16) as u32;
            l.const_i32(x)
        };
        if let Some(op) = name.strip_prefix("s_cmp_") {
            if op.ends_with("_u64") || op.ends_with("_i64") {
                return Err(unsupported_at(at, name));
            }
            let (a, b) = (src32(self, 0)?, src32(self, 1)?);
            let signed = op.ends_with("_i32");
            let cond = match &op[..2] {
                "eq" => self.f.i_equal(a, b),
                "lg" => self.f.i_not_equal(a, b),
                "gt" if signed => self.f.s_greater_than(a, b),
                "ge" if signed => self.f.s_greater_equal(a, b),
                "lt" if signed => self.f.s_less_than(a, b),
                "le" if signed => self.f.s_less_equal(a, b),
                "gt" => self.f.u_greater_than(a, b),
                "ge" => self.f.u_greater_equal(a, b),
                "lt" => self.f.u_less_than(a, b),
                "le" => self.f.u_less_equal(a, b),
                _ => return Err(unsupported_at(at, name)),
            };
            self.set_scc(inst, cond);
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmpk_") {
            let a = src32(self, 0)?;
            let b = if op.ends_with("_i32") {
                sext16(self)
            } else {
                self.const_i32(u32::from(imm.unwrap_or(0)))
            };
            let signed = op.ends_with("_i32");
            let cond = match &op[..2] {
                "eq" => self.f.i_equal(a, b),
                "lg" => self.f.i_not_equal(a, b),
                "gt" if signed => self.f.s_greater_than(a, b),
                "ge" if signed => self.f.s_greater_equal(a, b),
                "lt" if signed => self.f.s_less_than(a, b),
                "le" if signed => self.f.s_less_equal(a, b),
                "gt" => self.f.u_greater_than(a, b),
                "ge" => self.f.u_greater_equal(a, b),
                "lt" => self.f.u_less_than(a, b),
                "le" => self.f.u_less_equal(a, b),
                _ => return Err(unsupported_at(at, name)),
            };
            self.set_scc(inst, cond);
            return Ok(());
        }

        let (r, carry): (Id, Option<Id>) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (sext16(self), None),
            "s_cselect_b32" => {
                let cond = self.scc(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.f.select(self.i32_ty, cond, a, b), None)
            }
            "s_cmov_b32" => {
                let cond = self.scc(inst)?;
                let old = match *dst {
                    Some(d) => self.value_of(inst, d)?,
                    None => self.const_i32(0),
                };
                let a = src32(self, 0)?;
                (self.f.select(self.i32_ty, cond, a, old), None)
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = src32(self, 0)?;
                let bits = if name.ends_with("i8") { 8 } else { 16 };
                let sh = self.const_i32(32 - bits);
                let x = self.f.shl(self.i32_ty, a, sh);
                (self.f.shr_s(self.i32_ty, x, sh), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                (self.f.bit_reverse(self.i32_ty, a), None)
            }
            "s_not_b32" => {
                let a = src32(self, 0)?;
                let ones = self.const_i32(u32::MAX);
                (self.f.xor(self.i32_ty, a, ones), None)
            }
            "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_addk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                let r = self.f.iadd(self.i32_ty, a, b);
                let c = (name == "s_add_u32").then(|| self.f.u_less_than(r, a));
                (r, c)
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r = self.f.isub(self.i32_ty, a, b);
                let c = (name == "s_sub_u32").then(|| self.f.u_less_than(a, b));
                (r, c)
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_mulk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                (self.f.imul(self.i32_ty, a, b), None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (a, mut b) = (src32(self, 0)?, src32(self, 1)?);
                let ones = self.const_i32(u32::MAX);
                if name.contains("n2") {
                    b = self.f.xor(self.i32_ty, b, ones);
                }
                let x = match &name[2..5] {
                    "and" | "nan" => self.f.and(self.i32_ty, a, b),
                    "or_" | "orn" | "nor" => self.f.or(self.i32_ty, a, b),
                    _ => self.f.xor(self.i32_ty, a, b),
                };
                let x = if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    self.f.xor(self.i32_ty, x, ones)
                } else {
                    x
                };
                (x, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.const_i32(31);
                let b = self.f.and(self.i32_ty, b, k31);
                let x = match name {
                    "s_lshl_b32" => self.f.shl(self.i32_ty, a, b),
                    "s_lshr_b32" => self.f.shr_u(self.i32_ty, a, b),
                    _ => self.f.shr_s(self.i32_ty, a, b),
                };
                (x, None)
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cond = match name {
                    "s_min_u32" => self.f.u_less_than(a, b),
                    "s_max_u32" => self.f.u_greater_than(a, b),
                    "s_min_i32" => self.f.s_less_than(a, b),
                    _ => self.f.s_greater_than(a, b),
                };
                (self.f.select(self.i32_ty, cond, a, b), Some(cond))
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let zero = self.const_i32(0);
                let neg = self.f.s_less_than(a, zero);
                let n = self.f.isub(self.i32_ty, zero, a);
                (self.f.select(self.i32_ty, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let old = match *dst {
                    Some(d) => self.value_of(inst, d)?,
                    None => self.const_i32(0),
                };
                let a = src32(self, 0)?;
                let k31 = self.const_i32(31);
                let a = self.f.and(self.i32_ty, a, k31);
                let one = self.const_i32(1);
                let bit = self.f.shl(self.i32_ty, one, a);
                let x = if name == "s_bitset0_b32" {
                    let ones = self.const_i32(u32::MAX);
                    let n = self.f.xor(self.i32_ty, bit, ones);
                    self.f.and(self.i32_ty, old, n)
                } else {
                    self.f.or(self.i32_ty, old, bit)
                };
                (x, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k16 = self.const_i32(16);
                let k127 = self.const_i32(0x7F);
                let w = self.f.shr_u(self.i32_ty, b, k16);
                let w = self.f.and(self.i32_ty, w, k127);
                (self.bfe(a, b, w, name == "s_bfe_i32"), None)
            }
            _ => return Err(unsupported_at(at, name)),
        };
        if let Some(c) = carry {
            self.set_scc(inst, c);
        }
        if let Some(v) = dst_value {
            self.set_write(v, r);
        }
        Ok(())
    }

    fn scc(&mut self, inst: &Inst) -> Result<Id, ShaderError> {
        let v = inst
            .read(Reg::Scc)
            .ok_or_else(|| unsupported_at(inst.machine.offset, "SCC"))?;
        self.get_bool(v)
    }

    // ---- exports ----

    fn export(&mut self, b: usize, i: usize, inst: &Inst) -> Result<(), ShaderError> {
        let e = *self.exports.get(&(b, i)).ok_or_else(|| {
            unsupported_at(inst.machine.offset, "an export I/O raising did not see")
        })?;
        if e.compressed {
            return Err(unsupported_at(inst.machine.offset, "a compressed export"));
        }
        if self.x.st.guards[b][i].is_some() {
            // DXIL discards the lanes the guard excludes at a pixel export;
            // this subset has no structural split for it (doc gap).
            return Err(unsupported_at(inst.machine.offset, "a conditional export"));
        }
        match e.target {
            Target::Null | Target::Unread => Ok(()),
            Target::Color(n) => {
                let stage = *self.color_stage.get(&n).ok_or_else(|| {
                    unsupported_at(inst.machine.offset, "a color export without a staging slot")
                })?;
                let parts = self.float_parts(inst, &e)?;
                self.stage_channels(stage, &parts);
                Ok(())
            }
            Target::Param { row, .. } => {
                let stage = *self.param_stage.get(&row).ok_or_else(|| {
                    unsupported_at(
                        inst.machine.offset,
                        "a parameter export without a staging slot",
                    )
                })?;
                let parts = self.float_parts(inst, &e)?;
                self.stage_channels(stage, &parts);
                Ok(())
            }
            Target::Position(0) => {
                let stage = self.position_stage.ok_or_else(|| {
                    unsupported_at(
                        inst.machine.offset,
                        "a position export without a staging slot",
                    )
                })?;
                let parts = self.float_parts(inst, &e)?;
                self.stage_channels(stage, &parts);
                Ok(())
            }
            Target::Depth => {
                if e.values[1].is_some() || e.values[2].is_some() {
                    return Err(unsupported_at(
                        inst.machine.offset,
                        "a stencil or sample-mask export",
                    ));
                }
                if let Some(v) = e.values[0] {
                    let bits = self.get_i32(v)?;
                    let f = self.f.bitcast(self.f32_ty, bits);
                    let stage = self.depth_stage.ok_or_else(|| {
                        unsupported_at(inst.machine.offset, "a depth export without a staging slot")
                    })?;
                    self.f.store(stage, f);
                }
                Ok(())
            }
            Target::Position(_) => Err(unsupported_at(
                inst.machine.offset,
                "clip or cull distance exports",
            )),
            Target::Primitive | Target::PrimitiveParam { .. } => {
                Err(unsupported_at(inst.machine.offset, "a primitive export"))
            }
        }
    }

    fn float_parts(&mut self, inst: &Inst, e: &Export) -> Result<[Option<Id>; 4], ShaderError> {
        let mut parts = [None; 4];
        for ch in 0..4 {
            if let Some(v) = e.values[ch] {
                let bits = self.get_i32(v).map_err(|_| {
                    unsupported_at(inst.machine.offset, "an export value without a form")
                })?;
                parts[ch] = Some(self.f.bitcast(self.f32_ty, bits));
            }
        }
        Ok(parts)
    }

    fn stage_channels(&mut self, stage: Id, parts: &[Option<Id>; 4]) {
        let old = self.f.load(self.v4_ty, stage);
        let mut v = old;
        for (ch, part) in parts.iter().enumerate() {
            if let Some(x) = part {
                v = self.f.composite_insert(self.v4_ty, *x, v, &[ch as u32]);
            }
        }
        self.f.store(stage, v);
    }
}

/// Integer two-operand operations shared by the VALU forms.
#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    SubRev,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrU,
    ShrS,
}

fn integer_op(name: &str) -> Option<(BinOp, bool)> {
    Some(match name {
        "v_and_b32" => (BinOp::And, false),
        "v_or_b32" => (BinOp::Or, false),
        "v_xor_b32" => (BinOp::Xor, false),
        "v_add_nc_u32" | "v_add_i32" => (BinOp::Add, true),
        "v_sub_nc_u32" | "v_sub_i32" => (BinOp::Sub, true),
        "v_subrev_nc_u32" => (BinOp::SubRev, false),
        "v_mul_lo_u32" => (BinOp::Mul, true),
        "v_lshlrev_b32" => (BinOp::Shl, false),
        "v_lshrrev_b32" => (BinOp::ShrU, false),
        "v_ashrrev_i32" => (BinOp::ShrS, true),
        _ => return None,
    })
}

fn is_skippable_sopp(name: &str) -> bool {
    name == "s_endpgm"
        || name == "s_endpgm_saved"
        || name == "s_nop"
        || name.starts_with("s_branch")
        || name.starts_with("s_cbranch")
        || name.starts_with("s_waitcnt")
        || name == "s_inst_prefetch"
        || name == "s_clause"
        || name == "s_wakeup"
        || name == "s_setprio"
}

// ---- control-flow analysis ----

type Bits = Vec<u64>;

fn bits_new(n: usize) -> Bits {
    vec![0u64; n.div_ceil(64)]
}

fn bits_set(b: &mut Bits, i: usize) {
    b[i / 64] |= 1 << (i % 64);
}

fn bits_has(b: &Bits, i: usize) -> bool {
    b[i / 64] >> (i % 64) & 1 == 1
}

fn bits_and_into(a: &mut Bits, b: &Bits) {
    for (x, y) in a.iter_mut().zip(b) {
        *x &= *y;
    }
}

fn bits_all(n: usize) -> Bits {
    let mut b = vec![u64::MAX; n.div_ceil(64)];
    if n % 64 != 0
        && let Some(last) = b.last_mut()
    {
        *last = (1u64 << (n % 64)) - 1;
    }
    b
}

fn bits_count(b: &Bits) -> usize {
    b.iter().map(|x| x.count_ones() as usize).sum()
}

/// Dominance and post-dominance, and natural loops.
fn analyse_cfg(x: &Parts<'_>, order: &[usize]) -> Plan {
    let p = x.p;
    let n = p.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, block) in p.blocks.iter().enumerate() {
        for s in block.exit.successors() {
            preds[s].push(b);
        }
    }

    // Dominators.
    let mut dom: Vec<Bits> = (0..n).map(|_| bits_all(n)).collect();
    let entry = order.first().copied().unwrap_or(0);
    dom[entry] = bits_new(n);
    bits_set(&mut dom[entry], entry);
    loop {
        let mut changed = false;
        for &b in order {
            if b == entry {
                continue;
            }
            let mut d = bits_all(n);
            for &q in &preds[b] {
                bits_and_into(&mut d, &dom[q]);
            }
            bits_set(&mut d, b);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Post-dominators, with a virtual exit at `n`.
    let exit = n;
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for (b, block) in p.blocks.iter().enumerate() {
        succ[b] = block.exit.successors().to_vec();
    }
    let mut pdom: Vec<Bits> = (0..=n).map(|_| bits_all(n + 1)).collect();
    pdom[exit] = bits_new(n + 1);
    bits_set(&mut pdom[exit], exit);
    loop {
        let mut changed = false;
        for &b in order.iter().rev() {
            let mut d = bits_all(n + 1);
            if succ[b].is_empty() {
                d = bits_new(n + 1);
                bits_set(&mut d, b);
                bits_set(&mut d, exit);
            } else {
                for &s in &succ[b] {
                    bits_and_into(&mut d, &pdom[s]);
                }
                bits_set(&mut d, b);
            }
            if d != pdom[b] {
                pdom[b] = d;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut ipdom: Vec<Option<usize>> = vec![None; n];
    for &b in order {
        let mut best: Option<usize> = None;
        let mut best_count = 0usize;
        for q in 0..=n {
            if q == b || !bits_has(&pdom[b], q) {
                continue;
            }
            let count = bits_count(&pdom[q]);
            if count >= best_count {
                best_count = count;
                best = Some(q);
            }
        }
        ipdom[b] = best.filter(|&q| q != exit);
    }

    // Natural loops from back edges.
    let mut by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &q in order {
        for s in p.blocks[q].exit.successors() {
            // s is a back edge's header when it dominates q.
            if bits_has(&dom[q], s) {
                by_header.entry(s).or_default().push(q);
            }
        }
    }
    let mut loops: Vec<LoopPlan> = Vec::new();
    let mut loop_of_header: HashMap<usize, usize> = HashMap::new();
    for (&header, latches) in &by_header {
        let mut body = vec![false; n];
        body[header] = true;
        for &latch in latches {
            let mut stack = vec![latch];
            while let Some(node) = stack.pop() {
                if body[node] {
                    continue;
                }
                body[node] = true;
                for &q in &preds[node] {
                    if q != header {
                        stack.push(q);
                    }
                }
            }
        }
        let merge = match ipdom[header] {
            Some(j) if j != header && j < n && !body[j] => Some(j),
            _ => None,
        };
        loop_of_header.insert(header, loops.len());
        loops.push(LoopPlan {
            header,
            latches: latches.clone(),
            body,
            merge,
        });
    }
    // Headers whose own branch has two in-loop targets need a selection.
    let mut split_headers: HashSet<usize> = HashSet::new();
    for lp in &loops {
        if let LaneExit::Branch {
            taken, not_taken, ..
        } = x.st.exits[lp.header]
            && lp.body.get(taken).copied().unwrap_or(false)
            && lp.body.get(not_taken).copied().unwrap_or(false)
        {
            split_headers.insert(lp.header);
        }
    }
    let mut inner: Vec<Option<usize>> = vec![None; n];
    for (l, lp) in loops.iter().enumerate() {
        let size = lp.body.iter().filter(|&&x| x).count();
        for b in 0..n {
            if lp.body[b] {
                match inner[b] {
                    Some(old) if loops[old].body.iter().filter(|&&x| x).count() <= size => {}
                    _ => inner[b] = Some(l),
                }
            }
        }
    }
    Plan {
        ipdom,
        loops,
        loop_of_header,
        inner,
        split_headers,
    }
}
