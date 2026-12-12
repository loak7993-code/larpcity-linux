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
//! # Descriptors
//!
//! The module's pipeline layout is fixed, and the host builds it from the
//! module's decorations:
//!
//! * The **push-constant block** is a `PushConstant`-storage variable (it
//!   occupies no descriptor set or binding): a `Block` struct with one
//!   member, `uint user_data[N]` (`ArrayStride` 4, `Offset` 0). `N` is the
//!   user-data dwords the root signature's layout covers (the largest
//!   `user_data + sgprs` of [`crate::native::RootParam`], and every dword a
//!   constant-root `s_load`/`s_store` reads). Vulkan's `PushConstant` storage
//!   is read-only, so the entry block copies the block to a `Private`
//!   `uint[N]` window once; every user-data read and write, including the
//!   hardware SGPRs the layout names (see [`Lower::emit_entry`]), uses that
//!   window. The copy is `N` loads and stores; a store updates the local
//!   window only, as the console's user-data registers are registers.
//! * **Descriptor set 0** holds the resources, one binding per entry of
//!   [`crate::resource::Resources::descriptors`], in that order: binding `i`
//!   is the descriptor the tracker recorded at `descriptors[i].site`. A
//!   descriptor read at one place is therefore one binding even when the
//!   same title view feeds several instructions (each use is its own entry,
//!   and the host may bind the same range at several bindings). Set 0 is the
//!   set the D3D12 facade writes through `vkCmdPushDescriptorSetKHR`
//!   (`d3d12_list::flush_roots`), which always pushes set 0; the facade
//!   reflects the module's decorations to build the matching layout and maps
//!   its root parameters onto these bindings in order.
//!   - A buffer read raw or with dwords (`buffer_load_dword*`,
//!     `buffer_store_*`, `s_buffer_load_*`) is a `StorageBuffer` block of
//!     one `uint[]`; `s_buffer_load` reads it too. A typed buffer
//!     (`buffer_load_format_*`, `tbuffer_*`) is a storage texel buffer, an
//!     `OpTypeImage` with `Dim` `Buffer` and `Sampled` 2, its format from
//!     the instruction's format field where it has one.
//!   - An image read through a sampler is a sampled image (`Sampled` 1) and
//!     the sampler of the same site is a separate binding of `OpTypeSampler`;
//!     a store or atomic goes through a storage image (`Sampled` 2). The
//!     dimension, arrayedness and MSAA-ness come from the mimg `dim` field,
//!     so 1D, 2D, 3D, cube, arrayed and MSAA images all map to the same
//!     Vulkan type the title's view has.
//!   - A descriptor loaded from a *table at a computed address* (the view
//!     heap a root parameter points at) becomes a `RuntimeDescriptorArray`
//!     binding (an unbounded array of the same element type) only when its
//!     address is dynamic; the index is the descriptor's byte address in
//!     that heap over 32 (the D3D12 descriptor increment), i.e. the array
//!     index is the descriptor's ordinal in the range the root parameter
//!     describes. The index is decorated `NonUniform` so drivers keep the
//!     array access divergent; `SPV_EXT_descriptor_indexing` is declared.
//!   - Samplers follow the same rule (`OpTypeSampler`, arrayed when the
//!     address is dynamic).
//!
//! A `s_load_*` at a table or heap address is the code reading a descriptor
//! as data. When every reader of those dwords builds a descriptor operand
//! (which the tracker resolves to one of the bindings above) the load emits
//! nothing and its registers are opaque; a consumer that reads one as a
//! number is refused. Title memory a compute program reaches through a
//! descriptor's base address (`MEMORY`) is a gap.
//!
//! `global_*` accesses use `PhysicalStorageBuffer` pointers built from the
//! 64-bit title address with `OpConvertUToPtr`, under the
//! `PhysicalStorageBufferAddresses` capability and the
//! `PhysicalStorageBuffer64` addressing model (Vulkan 1.2 buffer device
//! addresses: the host must map the title's GPU address space there).
//! `flat_*` generic addresses are refused (the LDS/global split is not
//! known); `scratch_*` is `Private` storage per invocation, a fixed 4 KiB
//! window (the console's compiler spills only small values).
//!
//! # Gaps (returned as `Err` naming the op, never as a panic)
//!
//! * Descriptors the tracker cannot place at one binding: `Source::Lanes`,
//!   `Source::LanePhi`, `Source::Select`/`Phi` of several addresses, and a
//!   descriptor built from constants or a root descriptor's address. A
//!   descriptor whose dwords are read as numbers (sizes, formats) is
//!   refused: the host does not expose the D3D12 descriptor layout, so the
//!   size fields `getDimensions`-style code reads cannot be rebuilt yet.
//! * `s_load`/`s_store` at a descriptor's own address (`RESOURCE` memory) or
//!   at the program's code (`CODE`); a title address a compute program
//!   computes (`MEMORY`) is only a user-data base when a root-constant SGPR
//!   names it, otherwise refused.
//! * A raw or typed *buffer* picked from a heap by a computed address: only
//!   images and samplers get runtime descriptor arrays (a buffer array needs
//!   an opaque block array the SPIR-V layout does not describe). `flat_*`
//!   generic addresses are refused too: whether the address is LDS or global
//!   is not known, and LDS (`ds_*`) is not lowered.
//! * `global_*` uses physical storage buffers, but a title GPU address is
//!   only a host address when the host maps the title's address space (a
//!   later host milestone); `s_scratch_*` ignores the wave's scratch base
//!   (Private storage is already per invocation).
//! * Images: cube-array and gather (`image_gather4*`), comparison sampling
//!   and gradients (`image_sample_c*`, `image_sample_d*`), programmable
//!   offsets (`_o`), `image_store_mip`, MSAA sampling, `unorm` texel
//!   coordinates (`a16` coordinates elsewhere), 64-bit image atomics, and
//!   formats the SPIR-V image format list does not carry (10-bit packed,
//!   uscaled and sscaled) are refused. Raw dword stores to typed float views
//!   are taken as `uint`; integer and float views of one UAV need distinct
//!   host views. Buffer atomics take the 32-bit forms only (`_x2`,
//!   `fmin`/`fmax`/`fcmpswap` refused).
//! * Typed accesses whose format is only in the descriptor (`buffer_*_format_*`)
//!   and sampled integer textures are typed as 32-bit unsigned/float views
//!   respectively; a host view of the other component type needs its own
//!   binding. Non-format `d16` forms (`buffer_load_ubyte_d16`...) are refused,
//!   as are user-data reads through a *copy* of a root-constant SGPR (only
//!   the layout's own SGPRs are recognised).
//! * `d16` data through typed buffer/image paths is packed/unpacked with
//!   `OpFConvert` (relies on `Float16` for the conversion only; no f16
//!   arithmetic is used).
//! * `ds_*` (LDS, cross-lane data exchange), `s_barrier` and other
//!   workgroup operations.
//! * Interpolation: `v_interp_p*` fetches the declared attribute variable
//!   with the mode its first interpolation declared, so plain perspective,
//!   linear, centroid and sample inputs and the provoking vertex
//!   (`v_interp_mov_f32` P0) are lowered. Barycentrics the program computes
//!   itself (`Interp::Weighted`, P10/P20 moves) are refused: Vulkan needs
//!   per-vertex inputs (`PerVertexKHR`) for them. The barycentric VGPRs
//!   (`Input::Barycentric`) and packed 16-bit input signatures are not
//!   declared; only the direct interpolation fetch is lowered.
//! * Cross-lane operations: `v_readlane`, `v_writelane`, DPP, `v_mbcnt`,
//!   ballots, subgroup operations. Lane masks as *data* are refused
//!   (`Atom::Opaque` and constant masks included). `v_readfirstlane_b32` is
//!   lowered to a host subgroup broadcast under `LARP_APPROX_LANES=1` only
//!   (see `approx_lanes`): it reads the first active host invocation, so it
//!   differs from the console when the console's lane 0 is masked off.
//! * `v_movrel*`, `v_swap`, `v_permlane*`, `v_perm` and other lane-indexed
//!   moves.
//! * 16-bit (`v_*_f16`, `v_cvt_f16_*`, `v_cvt_f32_f16`) and 64-bit
//!   (`*_b64`, `*_f64`, `v_*_u64`) arithmetic.
//! * Exports: compressed (f16) exports, conditional exports (`EXEC` at the
//!   `done` export means "discard" in DXIL; here it is refused), per-primitive
//!   outputs, clip/cull distance exports (`pos1`/`pos2`), stencil/sample-mask
//!   depth channels, and mesh/geometry stages. Integer render targets are
//!   declared as `vec4` floats.
//! * Divisions (`v_div_scale/fmas/fixup`) are not lowered; `v_rcp_f32` is
//!   lowered as `1/x`, and `v_sin/cos/exp/log` through GLSL.std.450 (base two
//!   for `exp`/`log`).
//! * Float-to-integer conversions are plain `OpConvertFToS/U` (Vulkan leaves
//!   out-of-range results undefined; the console saturates).
//! * The wave size (`SubgroupSize`) is not declared.
//! * SDWA instructions are lowered: each source is its selected byte/word
//!   (sign- or zero-extended), and only the selected destination byte/word is
//!   written, with `dst_unused` zeroing, sign-extending or preserving the
//!   rest. DPP (cross-lane swizzles) stays unsupported.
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
    AddressingModel, BlockId, BuiltIn, Capability, Dim, ExecutionMode, ExecutionModel, Id,
    ImageFormat, ImageOperands, LoopControl, MemoryAccess, MemorySemantics, Merge, Module, Op,
    Scope, StorageClass, Version,
};
use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::io::{Attribute, Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo};
use crate::resource::{self, Address, Descriptor, Resources, Role, Source, CODE, MEMORY};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// A resource instruction's place in the program.
type Site = (usize, usize);

#[cfg(test)]
mod tests;

/// The dwords of per-invocation scratch storage (4 KiB).
const SCRATCH_DWORDS: u32 = 1024;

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
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;

/// Whether hardware SGPRs the entry map does not name read as zero and the
/// console's vertex-fetch call (`s_swappc_b64`) is treated as the no-op its
/// results arrive from the program's inputs as (`LARP_APPROX_FETCH=1`).
///
/// This is a bring-up switch, not the console's semantics: it lets a title
/// whose fetch model is not lowered yet produce pipelines and frames, at the
/// cost of the values those registers would have carried.
fn approx_fetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_APPROX_FETCH").is_some_and(|value| value != "0")
    })
}

/// Whether `v_readfirstlane_b32` may lower to a host subgroup broadcast
/// (`LARP_APPROX_LANES=1`).
///
/// The console reads the value held by the wave's first active lane. The
/// emitter runs every lane (the EXEC mask is data) and Vulkan's
/// `OpGroupNonUniformBroadcastFirst` broadcasts the first active host
/// invocation, which is lane 0 as long as the shader's first lane is not
/// masked off in the console's EXEC. Values the compiler broadcasts are
/// uniform in practice; this is a bring-up approximation, not the
/// console's semantics, and it is off unless asked for.
fn approx_lanes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_APPROX_LANES").is_some_and(|value| value != "0")
    })
}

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

    // `global_*` pointers are title GPU addresses: the module then uses the
    // physical addressing model so an `OpConvertUToPtr` can make them.
    let physical = parts.p.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(i.fields, Fields::Flat { .. }) && i.name().starts_with("global_")
        })
    });
    let mut module = Module::new(Version::V1_3);
    module.capability(Capability::Shader);
    if physical {
        module.capability(Capability::PhysicalStorageBufferAddresses);
        module.extension("SPV_EXT_physical_storage_buffer");
    }
    module.memory_model(
        if physical {
            AddressingModel::PhysicalStorageBuffer64
        } else {
            AddressingModel::Logical
        },
        super::MemoryModel::GLSL450,
    );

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

/// The dword count a `s_load_dword*`/`s_store_dword*` suffix names.
fn smem_dwords(suffix: &str) -> Option<u32> {
    Some(match suffix {
        "" => 1,
        "x2" => 2,
        "x4" => 4,
        "x8" => 8,
        "x16" => 16,
        _ => return None,
    })
}

/// How many dwords a scalar memory instruction reads or writes, for the
/// push-constant block's size.
fn smem_count(inst: &Inst) -> u32 {
    let name = inst.name();
    if let Some(rest) = name.strip_prefix("s_load_dword") {
        return smem_dwords(rest).unwrap_or(1);
    }
    if let Some(rest) = name.strip_prefix("s_store_dword") {
        return smem_dwords(rest).unwrap_or(1);
    }
    1
}

/// The image type an mimg instruction needs. `sampled` is 1 unless the
/// instruction writes or atomically updates the image; the caller turns an
/// `image_load` through a UAV descriptor into a storage image as well.
fn image_shape(inst: &Inst) -> Result<ImageShape, ShaderError> {
    let Fields::Image { dim, .. } = &inst.fields else {
        return Err(unsupported_at(inst.machine.offset, "an image instruction"));
    };
    let name = inst.name();
    let storage = name.starts_with("image_store") || name.starts_with("image_atomic");
    let source = *dim;
    let (dim, arrayed) = match source {
        0 => (Dim::D1, false),
        1 => (Dim::D2, false),
        2 => (Dim::D3, false),
        3 => (Dim::Cube, false),
        4 => (Dim::D1, true),
        5 => (Dim::D2, true),
        6 => (Dim::D2, false),
        7 => (Dim::D2, true),
        _ => return Err(unsupported_at(inst.machine.offset, "an image dimension")),
    };
    let ms = source >= 6;
    Ok(ImageShape {
        dim,
        arrayed,
        ms,
        sampled: if storage { 2 } else { 1 },
        component: if storage { Component::Uint } else { Component::Float },
        format: ImageFormat::Unknown,
    })
}

/// The buffer atomic operations the IR distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomicOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Smin,
    Smax,
    Umin,
    Umax,
    Swap,
    Cmpswap,
}

fn atomic_op(name: &str) -> Option<AtomicOp> {
    let rest = name
        .strip_prefix("buffer_atomic_")
        .or_else(|| name.strip_prefix("global_atomic_"))?;
    Some(match rest {
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "smin" => AtomicOp::Smin,
        "smax" => AtomicOp::Smax,
        "umin" => AtomicOp::Umin,
        "umax" => AtomicOp::Umax,
        "swap" => AtomicOp::Swap,
        "cmpswap" => AtomicOp::Cmpswap,
        _ => return None,
    })
}

/// A narrow raw buffer access: bits, whether a load extends the sign, and
/// whether the value sits in the high half of the dword.
fn narrow_width(name: &str) -> Option<(u32, bool, bool)> {
    Some(match name {
        "buffer_load_ubyte" | "scratch_load_ubyte" => (8, false, false),
        "buffer_load_sbyte" | "scratch_load_sbyte" => (8, true, false),
        "buffer_load_ushort" | "scratch_load_ushort" => (16, false, false),
        "buffer_load_sshort" | "scratch_load_sshort" => (16, true, false),
        "buffer_store_byte" | "scratch_store_byte" => (8, false, false),
        "buffer_store_short" | "scratch_store_short" => (16, false, false),
        _ => return None,
    })
}

/// Whether a scalar operand is the inline zero (`null` or constant 0).
fn is_zero_scalar(op: &Operand) -> bool {
    matches!(op, Operand::Scalar { code: crate::gfx10::NULL, .. } | Operand::Const(128))
}

/// The direction and channel count of a raw/typed buffer opcode.
fn buffer_shape(name: &str) -> Option<(bool, u32)> {
    if name.contains("_atomic_") {
        return Some((false, 1));
    }
    let (store, rest) = if let Some(r) = name.strip_prefix("buffer_store_") {
        (true, r)
    } else if let Some(r) = name.strip_prefix("tbuffer_store_") {
        (true, r)
    } else if let Some(r) = name.strip_prefix("buffer_load_") {
        (false, r)
    } else if let Some(r) = name.strip_prefix("tbuffer_load_") {
        (false, r)
    } else {
        return None;
    };
    let count = match rest {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
        "format_x" => 1,
        "format_xy" => 2,
        "format_xyz" => 3,
        "format_xyzw" => 4,
        "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short" => 1,
        _ => return None,
    };
    Some((store, count))
}

/// The direction and dword count of a `global_*` access.
fn global_shape(name: &str) -> Option<(bool, u32)> {
    let (load, rest) = if let Some(r) = name.strip_prefix("global_load_") {
        (true, r)
    } else if let Some(r) = name.strip_prefix("global_store_") {
        (false, r)
    } else {
        return None;
    };
    let count = match rest {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
        "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short" => 1,
        _ => return None,
    };
    Some((load, count))
}

/// The width and signedness of a narrow `global_*` access.
fn global_narrow(name: &str) -> Option<(u32, bool)> {
    Some(match name {
        "global_load_ubyte" => (8, false),
        "global_load_sbyte" => (8, true),
        "global_load_ushort" => (16, false),
        "global_load_sshort" => (16, true),
        "global_store_byte" => (8, false),
        "global_store_short" => (16, false),
        _ => return None,
    })
}

/// The direction and dword count of a `scratch_*` access.
fn scratch_shape(name: &str) -> Option<(bool, u32)> {
    let (load, rest) = if let Some(r) = name.strip_prefix("scratch_load_") {
        (true, r)
    } else if let Some(r) = name.strip_prefix("scratch_store_") {
        (false, r)
    } else {
        return None;
    };
    let count = match rest {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
        _ => return None,
    };
    Some((load, count))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 format's SPIR-V image format, component type and channel width.
/// The numbering is the console's (LLVM's `UfmtGFX10`, as the DXIL emitter's
/// `buffer_format`): families in bit order, each with its numeric formats.
fn texel_format(format: u8) -> Option<(ImageFormat, Component, u32)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (widths, numerics) in FAMILIES {
        if n < numerics.len() {
            let (fmt, component) = match (widths, numerics[n]) {
                (&[8], Unorm) => (ImageFormat::R8, Component::Float),
                (&[8], Snorm) => (ImageFormat::R8Snorm, Component::Float),
                (&[8], Uint) => (ImageFormat::R8ui, Component::Uint),
                (&[8], Sint) => (ImageFormat::R8i, Component::Sint),
                (&[16], Unorm) => (ImageFormat::R16, Component::Float),
                (&[16], Snorm) => (ImageFormat::R16Snorm, Component::Float),
                (&[16], Uint) => (ImageFormat::R16ui, Component::Uint),
                (&[16], Sint) => (ImageFormat::R16i, Component::Sint),
                (&[16], Float) => (ImageFormat::R16f, Component::Float),
                (&[8, 8], Unorm) => (ImageFormat::Rg8, Component::Float),
                (&[8, 8], Snorm) => (ImageFormat::Rg8Snorm, Component::Float),
                (&[8, 8], Uint) => (ImageFormat::Rg8ui, Component::Uint),
                (&[8, 8], Sint) => (ImageFormat::Rg8i, Component::Sint),
                (&[32], Uint) => (ImageFormat::R32ui, Component::Uint),
                (&[32], Sint) => (ImageFormat::R32i, Component::Sint),
                (&[32], Float) => (ImageFormat::R32f, Component::Float),
                (&[16, 16], Unorm) => (ImageFormat::Rg16, Component::Float),
                (&[16, 16], Snorm) => (ImageFormat::Rg16Snorm, Component::Float),
                (&[16, 16], Uint) => (ImageFormat::Rg16ui, Component::Uint),
                (&[16, 16], Sint) => (ImageFormat::Rg16i, Component::Sint),
                (&[16, 16], Float) => (ImageFormat::Rg16f, Component::Float),
                (&[8, 8, 8, 8], Unorm) => (ImageFormat::Rgba8, Component::Float),
                (&[8, 8, 8, 8], Snorm) => (ImageFormat::Rgba8Snorm, Component::Float),
                (&[8, 8, 8, 8], Uint) => (ImageFormat::Rgba8ui, Component::Uint),
                (&[8, 8, 8, 8], Sint) => (ImageFormat::Rgba8i, Component::Sint),
                (&[32, 32], Uint) => (ImageFormat::Rg32ui, Component::Uint),
                (&[32, 32], Sint) => (ImageFormat::Rg32i, Component::Sint),
                (&[32, 32], Float) => (ImageFormat::Rg32f, Component::Float),
                (&[16, 16, 16, 16], Unorm) => (ImageFormat::Rgba16, Component::Float),
                (&[16, 16, 16, 16], Snorm) => (ImageFormat::Rgba16Snorm, Component::Float),
                (&[16, 16, 16, 16], Uint) => (ImageFormat::Rgba16ui, Component::Uint),
                (&[16, 16, 16, 16], Sint) => (ImageFormat::Rgba16i, Component::Sint),
                (&[16, 16, 16, 16], Float) => (ImageFormat::Rgba16f, Component::Float),
                (&[32, 32, 32, 32], Uint) => (ImageFormat::Rgba32ui, Component::Uint),
                (&[32, 32, 32, 32], Sint) => (ImageFormat::Rgba32i, Component::Sint),
                (&[32, 32, 32, 32], Float) => (ImageFormat::Rgba32f, Component::Float),
                _ => return None,
            };
            return Some((fmt, component, widths[0]));
        }
        n -= numerics.len();
    }
    None
}

/// The spatial coordinate count of a dimension (a cube's face included in
/// the integer path; sampled cube coordinates are built by
/// [`Lower::cube_direction`]).
fn image_spatial(shape: ImageShape) -> usize {
    match shape.dim {
        Dim::D1 => 1,
        Dim::D2 => 2,
        Dim::D3 | Dim::Cube => 3,
        Dim::Buffer => 1,
        _ => 1,
    }
}

/// The result operand of an image instruction.
fn data_operand(inst: &Inst) -> Option<Operand> {
    match &inst.fields {
        Fields::Image { data, .. } => Some(*data),
        _ => None,
    }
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

    /// Resource tracking: where every descriptor and scalar address comes
    /// from, made once when the first resource instruction is lowered.
    res: Option<Result<Resources, (usize, &'static str)>>,
    /// The descriptor reads (`s_load_*` of a table or heap) whose dwords the
    /// IR only passes on to a resource instruction.
    descriptor_loads: HashSet<Site>,
    /// The binding of each resource instruction's descriptor, by site and
    /// whether it is the sampler of a sampling instruction.
    bindings: HashMap<(Site, bool), Binding>,
    /// The runtime descriptor arrays made so far: by root-parameter layout
    /// index, sampler or not, and the image category.
    arrays: HashMap<(usize, bool, ArrayKind), Id>,
    /// The push-constant block variable and the number of dwords it holds.
    push: Option<Id>,
    push_words: u32,
    /// The per-invocation scratch variable.
    scratch: Option<Id>,
    /// Cached types: the storage-buffer block and its pointer, a physical
    /// pointer to a dword, 64-bit integers and the 16-bit pair.
    buffer_ty: Option<Id>,
    buffer_ptr: Option<Id>,
    physical_ptr: Option<Id>,
    u64_ty: Option<Id>,
    f16_ty: Option<Id>,
    v2h_ty: Option<Id>,
    /// The IR block and instruction being lowered.
    cur_ir: usize,
    cur_inst: usize,
}

/// How one descriptor is reached: a binding of its own, or an element of a
/// runtime descriptor array (a heap address the program computes).
#[derive(Debug, Clone, Copy)]
struct Binding {
    var: Id,
    array: bool,
    /// For an array: the descriptor's byte offset within its range and the
    /// dword the loaded descriptor starts at.
    offset: u32,
    first: u8,
    /// The program-computed part of the address, when there is one.
    dynamic: Option<Value>,
}

/// How a descriptor is reached.
#[derive(Debug, Clone, Copy)]
enum Placement {
    /// One binding of its own.
    Direct,
    /// An element of a runtime descriptor array over a table range.
    Dynamic {
        param: usize,
        offset: u32,
        first: u8,
        dynamic: Option<Value>,
    },
}

/// The kind of element a runtime descriptor array holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ArrayKind {
    Sampler,
    Image(ImageShape),
}

/// The SPIR-V image type one access needs, from the mimg fields and the
/// descriptor's use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ImageShape {
    dim: Dim,
    arrayed: bool,
    ms: bool,
    /// `Sampled`: 1 for a sampled image, 2 for a storage image.
    sampled: u32,
    /// The component type: float for sampled images and float formats,
    /// unsigned for storage images and integer formats.
    component: Component,
    format: ImageFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Component {
    Float,
    Uint,
    Sint,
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
            res: None,
            descriptor_loads: HashSet::new(),
            bindings: HashMap::new(),
            arrays: HashMap::new(),
            push: None,
            push_words: 0,
            scratch: None,
            buffer_ty: None,
            buffer_ptr: None,
            physical_ptr: None,
            u64_ty: None,
            f16_ty: None,
            v2h_ty: None,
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
            let (attribute, barycentric) = match interp {
                Interp::Interpolated {
                    attribute,
                    barycentric,
                    ..
                } => (attribute, Some(barycentric)),
                // The provoking vertex of a `nointerpolation` input.
                Interp::Vertex {
                    attribute,
                    vertex: 2,
                } => (attribute, None),
                _ => continue,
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
            let Some(barycentric) = barycentric else {
                self.f.module().decorate(var, Decorate::Flat);
                continue;
            };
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

        // The writable user-data window, copied from the push constants
        // after the entry block's variables are all declared.
        if !self.x.native.layout.is_empty() && self.ensure_resources().is_ok() {
            let _ = self.push_var()?;
        }

        // Entry values of the registers.
        let inputs = self.x.p.inputs.clone();
        for (reg, value) in inputs {
            let val = match reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Mask,
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::S(_) => match self.x.io.inputs.iter().find(|i| i.0 == value).map(|i| i.1) {
                    Some(input) => self.input_value(input)?,
                    None if approx_fetch() => Val::I32(self.const_i32(0)),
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
        // User-data dwords the root signature names are the push-constant
        // block's dwords: an SGPR the code reads directly is one.
        if !self.x.native.layout.is_empty() && self.ensure_resources().is_ok() {
            let params: Vec<(Value, usize, u32)> = match &self.res {
                Some(Ok(res)) => res.params.clone(),
                _ => Vec::new(),
            };
            for (value, param, dword) in params {
                if self
                    .vals
                    .get(&value)
                    .is_some_and(|v| !matches!(v, Val::Missing(_)))
                {
                    continue;
                }
                let Some(rp) = self.x.native.layout.get(param).copied() else {
                    continue;
                };
                let index = self.const_i32(u32::from(rp.user_data) + dword);
                if let Ok(x) = self.push_dword(index) {
                    self.vals.insert(value, Val::I32(x));
                }
            }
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
        let bits = self.raw_source(inst, k)?;
        let mut f = self.f.bitcast(self.f32_ty, bits);
        if v.abs >> k & 1 != 0 {
            let set = self.glsl()?;
            f = self.f.ext_inst(self.f32_ty, set, GLSL_FABS, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.f.fneg(self.f32_ty, f);
        }
        Ok(f)
    }

    /// A source dword with the instruction's SDWA selection applied: the
    /// byte or word `sel` names, zero- or sign-extended to 32 bits.
    fn sdwa_bits(&mut self, value: Id, sel: u8, sext: bool) -> Id {
        let ty = self.i32_ty;
        let (shift, width) = match sel {
            0..=3 => (8 * u32::from(sel), 8u32),
            4 => (0, 16),
            5 => (16, 16),
            // 6 (dword) and compares' default read the whole dword.
            _ => return value,
        };
        let x = if shift == 0 {
            value
        } else {
            let k = self.const_i32(shift);
            self.f.shr_u(ty, value, k)
        };
        let mask = if width == 8 { 0xff } else { 0xffff };
        let k = self.const_i32(mask);
        let x = self.f.and(ty, x, k);
        if sext {
            let k = self.const_i32(32 - width);
            let x = self.f.shl(ty, x, k);
            self.f.shr_s(ty, x, k)
        } else {
            x
        }
    }

    /// [`Self::value_of`] with the instruction's SDWA source selection.
    fn raw_source(&mut self, inst: &Inst, k: usize) -> Result<Id, ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Err(unsupported_at(inst.machine.offset, "a value operand"));
        };
        let op = *v
            .src
            .get(k)
            .ok_or_else(|| unsupported_at(inst.machine.offset, "a missing operand"))?;
        let x = self.value_of(inst, op)?;
        let Some(sdwa) = v.sdwa else {
            return Ok(x);
        };
        let sel = sdwa.src_sel.get(k).copied().unwrap_or(6);
        let sext = sdwa.sext >> k & 1 != 0;
        Ok(self.sdwa_bits(x, sel, sext))
    }

    /// The SDWA destination merge: only `dst_sel`'s byte or word of the
    /// result is written, and `dst_unused` says what the other bits become
    /// (zero, the sign extension of the field, or the destination's old
    /// value). A compare's result is a lane mask and has no field.
    fn sdwa_result(&mut self, inst: &Inst, bits: Id) -> Result<Id, ShaderError> {
        let Fields::Valu(v) = &inst.fields else {
            return Ok(bits);
        };
        let Some(sdwa) = v.sdwa else {
            return Ok(bits);
        };
        if !matches!(v.dst, Some(Operand::Vector { .. })) {
            return Ok(bits);
        }
        let reg = Self::vdst(inst)?;
        let old = self.old_value(inst, reg)?;
        let (shift, width) = match sdwa.dst_sel {
            0..=3 => (8 * u32::from(sdwa.dst_sel), 8u32),
            4 => (0, 16),
            5 => (16, 16),
            _ => return Ok(bits),
        };
        let ty = self.i32_ty;
        let mask = (if width == 8 { 0xffu32 } else { 0xffffu32 }) << shift;
        let keep = self.const_i32(mask);
        let part = self.f.and(ty, bits, keep);
        Ok(match sdwa.dst_unused {
            // Preserve: the bits outside the field stay as they were.
            2 => {
                let outside = self.const_i32(!mask);
                let rest = self.f.and(ty, old, outside);
                self.f.or(ty, rest, part)
            }
            // Sign-extend the written field over the whole destination.
            1 => {
                let field = if shift == 0 {
                    part
                } else {
                    let k = self.const_i32(shift);
                    self.f.shr_u(ty, part, k)
                };
                let k = self.const_i32(32 - width);
                let shifted = self.f.shl(ty, field, k);
                self.f.shr_s(ty, shifted, k)
            }
            // Zero the bits outside the field.
            _ => part,
        })
    }

    fn glsl(&mut self) -> Result<Id, ShaderError> {
        if self.glsl_set.is_none() {
            let set = self.f.module().ext_inst_import("GLSL.std.450");
            self.glsl_set = Some(set);
        }
        Ok(self.glsl_set.expect("set"))
    }

    // ---- resources ----

    /// Resource tracking, run once when the first resource instruction is
    /// lowered. Programs without one never pay for it.
    fn ensure_resources(&mut self) -> Result<(), ShaderError> {
        if self.res.is_none() {
            let tracked = resource::track(
                self.x.p,
                &self.x.native.layout,
                self.x.native.stage,
                Some(self.x.st),
            );
            let mut loads = HashSet::new();
            let mut words = 0u32;
            if let Ok(res) = &tracked {
                for d in &res.descriptors {
                    for leaf in d.source.leaves() {
                        if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = leaf {
                            loads.insert(*load);
                        }
                    }
                }
                for (value, param, dword) in &res.params {
                    let _ = value;
                    if let Some(rp) = self.x.native.layout.get(*param) {
                        words = words.max(u32::from(rp.user_data) + dword + 1);
                    }
                }
                for (site, address) in &res.scalar {
                    let Some(rp) = self.x.native.layout.get(address.param) else {
                        continue;
                    };
                    if rp.root != RootType::Constants || address.offset % 4 != 0 {
                        continue;
                    }
                    let count = smem_count(&self.x.p.blocks[site.0].insts[site.1]);
                    let base = u32::from(rp.user_data) + address.offset / 4;
                    words = words.max(base + count);
                }
                // A constant-root base the tracker took for no address (the
                // root-constant SGPR pair) counts every dword the access
                // moves too, including `s_load_dwordx16`.
                for block in &self.x.p.blocks {
                    for inst in &block.insts {
                        let Fields::Smem { base, offset, .. } = &inst.fields else {
                            continue;
                        };
                        let Operand::Scalar { code, .. } = *base else {
                            continue;
                        };
                        let Some(value) = inst.read(Reg::S(code)) else {
                            continue;
                        };
                        let Some((_, param, dword)) =
                            res.params.iter().find(|(v, _, _)| *v == value)
                        else {
                            continue;
                        };
                        let Some(rp) = self.x.native.layout.get(*param) else {
                            continue;
                        };
                        if rp.root != RootType::Constants || offset.rem_euclid(4) != 0 {
                            continue;
                        }
                        let base = u32::from(rp.user_data) + dword + (*offset as u32) / 4;
                        words = words.max(base + smem_count(inst));
                    }
                }
            }
            for rp in &self.x.native.layout {
                words = words.max(u32::from(rp.user_data) + rp.sgprs);
            }
            self.push_words = words;
            self.descriptor_loads = loads;
            self.res = Some(match tracked {
                Ok(res) => Ok(res),
                Err(ShaderError::Unsupported { offset, what }) => Err((offset, what)),
                Err(_) => Err((0, "resource tracking")),
            });
        }
        match &self.res {
            Some(Ok(_)) => Ok(()),
            Some(Err((offset, what))) => Err(unsupported_at(*offset, what)),
            None => unreachable!(),
        }
    }

    /// The tracked descriptor of `role` at `site`, with its binding number
    /// (its index in [`Resources::descriptors`]).
    fn descriptor_at(
        &mut self,
        site: Site,
        role: Role,
        what: &'static str,
    ) -> Result<(usize, Descriptor), ShaderError> {
        self.ensure_resources()?;
        let (index, d) = {
            let res = match &self.res {
                Some(Ok(res)) => res,
                _ => unreachable!(),
            };
            match res
                .descriptors
                .iter()
                .enumerate()
                .find(|(_, d)| d.site == site && d.role == role)
            {
                Some((i, d)) => (i, d.clone()),
                None => return Err(unsupported_at(0, what)),
            }
        };
        Ok((index, d))
    }

    fn scalar_address(&mut self, site: Site) -> Result<Address, ShaderError> {
        self.ensure_resources()?;
        let res = match &self.res {
            Some(Ok(res)) => res,
            _ => unreachable!(),
        };
        res.scalar
            .iter()
            .find(|(s, _)| *s == site)
            .map(|(_, a)| *a)
            .ok_or_else(|| unsupported_at(0, "a scalar memory address the tracker did not record"))
    }

    /// How a descriptor is reached: at one binding, or through a runtime
    /// array at the address the code computes.
    fn placement(&mut self, d: &Descriptor) -> Result<Placement, ShaderError> {
        let from_address = |l: &mut Self, address: Address, first: u8| {
            if address.param == CODE || address.param == MEMORY {
                return Err(unsupported_at(0, "a descriptor in the program's code or title memory"));
            }
            let Some(rp) = l.x.native.layout.get(address.param) else {
                return Err(unsupported_at(0, "a descriptor outside the root signature"));
            };
            match address.dynamic {
                None => Ok(Placement::Direct),
                Some(dynamic) if rp.root == RootType::Table => Ok(Placement::Dynamic {
                    param: address.param,
                    offset: address.offset,
                    first,
                    dynamic: Some(dynamic),
                }),
                Some(_) => Err(unsupported_at(
                    0,
                    "a descriptor address computed from a root descriptor",
                )),
            }
        };
        match &d.source {
            Source::Loaded { load, first } => {
                let address = self.scalar_address(*load)?;
                let Some(rp) = self.x.native.layout.get(address.param) else {
                    return Err(unsupported_at(0, "a descriptor outside the root signature"));
                };
                if address.dynamic.is_none() && rp.root != RootType::Table && rp.root != RootType::ResourceHeap {
                    // A root descriptor built in the code is bound directly.
                    return Ok(Placement::Direct);
                }
                from_address(self, address, *first)
            }
            Source::Built { address, .. } => {
                if address.dynamic.is_none() {
                    Ok(Placement::Direct)
                } else {
                    from_address(self, *address, 0)
                }
            }
            Source::Constant(_) => Err(unsupported_at(
                0,
                "a descriptor built from constants (it names no host view)",
            )),
            _ => Err(unsupported_at(
                0,
                "a descriptor that differs between lanes or paths",
            )),
        }
    }

    /// The binding number of a direct descriptor: its index in the tracker's
    /// descriptor list, which keeps every binding stable across the module.
    fn direct_binding(&mut self, site: Site, role: Role, what: &'static str) -> Result<(usize, Descriptor, Placement), ShaderError> {
        let (index, d) = self.descriptor_at(site, role, what)?;
        let placement = self.placement(&d)?;
        Ok((index, d, placement))
    }

    fn make_binding(&mut self, set: u32, binding: u32, ty: Id) -> Id {
        let ptr = self.f.module().pointer(StorageClass::UniformConstant, ty);
        let var = self.f.module().variable(ptr, StorageClass::UniformConstant, None);
        self.f.module().descriptor(var, set, binding);
        var
    }

    /// A storage-buffer binding: `StorageBuffer` storage, a `Block` struct.
    fn make_storage_binding(&mut self, binding: u32, block: Id) -> Id {
        let ptr = self.f.module().pointer(StorageClass::StorageBuffer, block);
        let var = self.f.module().variable(ptr, StorageClass::StorageBuffer, None);
        self.f.module().descriptor(var, 0, binding);
        var
    }

    /// The index expression of a dynamic descriptor array: the descriptor's
    /// byte address in the heap over the 32-byte D3D12 increment.
    fn binding_index(
        &mut self,
        offset: u32,
        first: u8,
        dynamic: Option<Value>,
    ) -> Result<Id, ShaderError> {
        let base = offset.wrapping_add(u32::from(first) * 4);
        let mut byte = self.const_i32(base);
        if let Some(v) = dynamic {
            let x = self.get_i32(v)?;
            byte = self.f.iadd(self.i32_ty, byte, x);
        }
        let step = self.f.constant_u32(32);
        let u = self.f.bitcast(self.u32_ty, byte);
        let d = self.f.udiv(self.u32_ty, u, step);
        Ok(self.f.bitcast(self.i32_ty, d))
    }

    /// The image type of `shape`, declaring the capabilities it needs.
    fn image_type(&mut self, shape: ImageShape) -> Id {
        let component = match shape.component {
            Component::Float => self.f32_ty,
            Component::Uint => self.u32_ty,
            Component::Sint => self.i32_ty,
        };
        let m = self.f.module();
        match shape.dim {
            Dim::D1 if shape.sampled == 1 => m.capability(Capability::Sampled1D),
            Dim::D1 => m.capability(Capability::Image1D),
            Dim::Buffer if shape.sampled == 1 => m.capability(Capability::SampledBuffer),
            Dim::Buffer => {
                m.capability(Capability::SampledBuffer);
                m.capability(Capability::ImageBuffer);
            }
            _ => {}
        }
        if shape.sampled == 2 && shape.format == ImageFormat::Unknown {
            m.capability(Capability::StorageImageReadWithoutFormat);
            m.capability(Capability::StorageImageWriteWithoutFormat);
        }
        if shape.sampled == 2
            && !matches!(
                shape.format,
                ImageFormat::Unknown | ImageFormat::R32f | ImageFormat::R32i | ImageFormat::R32ui
            )
        {
            m.capability(Capability::StorageImageExtendedFormats);
        }
        m.image(
            component,
            shape.dim,
            0,
            shape.arrayed,
            shape.ms,
            shape.sampled,
            shape.format,
        )
    }

    /// The image binding of the resource descriptor at `site`, declaring the
    /// variable (or its runtime array) the first time the site is lowered.
    fn image_binding(&mut self, inst: &Inst, site: Site) -> Result<(Binding, ImageShape), ShaderError> {
        let mut shape = image_shape(inst)?;
        if let Some(&b) = self.bindings.get(&(site, false)) {
            return Ok((b, shape));
        }
        let (index, d, placement) = self.direct_binding(site, Role::Resource, "an untracked image")?;
        let name = inst.name();
        if (name.starts_with("image_load") || name == "image_get_resinfo")
            && self
                .used_resource(&d.source)
                .is_some_and(|u| u.kind == ResourceType::Uav)
        {
            shape.sampled = 2;
            shape.component = Component::Uint;
        }
        if name.starts_with("image_atomic") {
            // Vulkan only allows texel pointers into R32f/R32i/R32ui images.
            shape.sampled = 2;
            shape.component = Component::Uint;
            shape.format = ImageFormat::R32ui;
        }
        let b = match placement {
            Placement::Direct => {
                let ty = self.image_type(shape);
                let var = self.make_binding(0, index as u32, ty);
                Binding { var, array: false, offset: 0, first: 0, dynamic: None }
            }
            Placement::Dynamic { param, offset, first, dynamic } => {
                let ty = self.image_type(shape);
                let kind = ArrayKind::Image(shape);
                let key = (param, false, kind);
                let var = match self.arrays.get(&key) {
                    Some(&v) => v,
                    None => {
                        let m = self.f.module();
                        m.capability(Capability::RuntimeDescriptorArray);
                        m.capability(Capability::ShaderNonUniform);
                        m.extension("SPV_EXT_descriptor_indexing");
                        let rt = m.runtime_array(ty);
                        let ptr = m.pointer(StorageClass::UniformConstant, rt);
                        let var = m.variable(ptr, StorageClass::UniformConstant, None);
                        m.descriptor(var, 0, index as u32);
                        self.arrays.insert(key, var);
                        var
                    }
                };
                Binding { var, array: true, offset, first, dynamic }
            }
        };
        self.bindings.insert((site, false), b);
        Ok((b, shape))
    }

    /// The sampler binding of the sampler descriptor at `site`.
    fn sampler_binding(&mut self, site: Site) -> Result<Binding, ShaderError> {
        if let Some(&b) = self.bindings.get(&(site, true)) {
            return Ok(b);
        }
        let (index, _d, placement) = self.direct_binding(site, Role::Sampler, "an untracked sampler")?;
        let b = match placement {
            Placement::Direct => {
                let ty = self.f.module().sampler();
                let var = self.make_binding(0, index as u32, ty);
                Binding { var, array: false, offset: 0, first: 0, dynamic: None }
            }
            Placement::Dynamic { param, offset, first, dynamic } => {
                let key = (param, true, ArrayKind::Sampler);
                let var = match self.arrays.get(&key) {
                    Some(&v) => v,
                    None => {
                        let m = self.f.module();
                        m.capability(Capability::RuntimeDescriptorArray);
                        m.capability(Capability::ShaderNonUniform);
                        m.extension("SPV_EXT_descriptor_indexing");
                        let smp = m.sampler();
                        let rt = m.runtime_array(smp);
                        let ptr = m.pointer(StorageClass::UniformConstant, rt);
                        let var = m.variable(ptr, StorageClass::UniformConstant, None);
                        m.descriptor(var, 0, index as u32);
                        self.arrays.insert(key, var);
                        var
                    }
                };
                Binding { var, array: true, offset, first, dynamic }
            }
        };
        self.bindings.insert((site, true), b);
        Ok(b)
    }

    /// The handle a binding names at this point in the program.
    fn binding_value(&mut self, b: Binding, ty: Id) -> Result<Id, ShaderError> {
        if !b.array {
            return Ok(self.f.load(ty, b.var));
        }
        let index = self.binding_index(b.offset, b.first, b.dynamic)?;
        let ptr = self.f.module().pointer(StorageClass::UniformConstant, ty);
        let p = self.f.access_chain(ptr, b.var, &[index]);
        self.f.module().decorate(p, Decorate::NonUniform);
        Ok(self.f.load(ty, p))
    }

    /// The writable user-data window, declared on first use: the
    /// push-constant block (`set 0, binding 0`) is copied to a `Private`
    /// array on entry, because Vulkan's `PushConstant` storage is read-only
    /// while the console's `s_store` writes user data.
    fn push_var(&mut self) -> Result<Id, ShaderError> {
        if let Some(v) = self.push {
            return Ok(v);
        }
        self.ensure_resources()?;
        let n = self.push_words.max(1);
        let uint = self.u32_ty;
        let m = self.f.module();
        let arr = m.array_of(uint, n);
        m.decorate(arr, Decorate::ArrayStride(4));
        let block = m.struct_type(&[arr]);
        m.decorate(block, Decorate::Block);
        m.member_decorate(block, 0, Decorate::Offset(0));
        let ptr = m.pointer(StorageClass::PushConstant, block);
        let push = m.variable(ptr, StorageClass::PushConstant, None);
        m.name(push, "user_data");
        let local = m.array_of(uint, n);
        let lptr = m.pointer(StorageClass::Private, local);
        let var = m.variable(lptr, StorageClass::Private, None);
        m.name(var, "user_data_copy");
        let pc_ptr = self.f.module().pointer(StorageClass::PushConstant, uint);
        let lc_ptr = self.f.module().pointer(StorageClass::Private, uint);
        let zero = self.const_i32(0);
        for k in 0..n {
            let index = self.const_i32(k);
            let p = self.f.access_chain(pc_ptr, push, &[zero, index]);
            let x = self
                .f
                .load_with(self.u32_ty, p, MemoryAccess::ALIGNED, &[4]);
            let q = self.f.access_chain(lc_ptr, var, &[index]);
            self.f.store_with(q, x, MemoryAccess::ALIGNED, &[4]);
        }
        self.push = Some(var);
        Ok(var)
    }

    /// The dword at `index` of the user-data window.
    fn push_dword(&mut self, index: Id) -> Result<Id, ShaderError> {
        let var = self.push_var()?;
        let ptr = self.f.module().pointer(StorageClass::Private, self.u32_ty);
        let p = self.f.access_chain(ptr, var, &[index]);
        let x = self
            .f
            .load_with(self.u32_ty, p, MemoryAccess::ALIGNED, &[4]);
        Ok(self.f.bitcast(self.i32_ty, x))
    }

    fn push_store(&mut self, index: Id, value: Id) -> Result<(), ShaderError> {
        let var = self.push_var()?;
        let ptr = self.f.module().pointer(StorageClass::Private, self.u32_ty);
        let p = self.f.access_chain(ptr, var, &[index]);
        let value = self.f.bitcast(self.u32_ty, value);
        self.f.store_with(p, value, MemoryAccess::ALIGNED, &[4]);
        Ok(())
    }

    /// The storage-buffer block type and its pointer (one `uint[]`).
    fn buffer_types(&mut self) -> (Id, Id) {
        if let (Some(ty), Some(ptr)) = (self.buffer_ty, self.buffer_ptr) {
            return (ty, ptr);
        }
        let uint = self.u32_ty;
        let m = self.f.module();
        let rt = m.runtime_array(uint);
        m.decorate(rt, Decorate::ArrayStride(4));
        let block = m.struct_type(&[rt]);
        m.decorate(block, Decorate::Block);
        m.member_decorate(block, 0, Decorate::Offset(0));
        let ptr = m.pointer(StorageClass::StorageBuffer, block);
        self.buffer_ty = Some(block);
        self.buffer_ptr = Some(ptr);
        (block, ptr)
    }

    /// A pointer to dword `index` of the storage buffer `b`.
    fn buffer_dword_ptr(&mut self, b: Binding, index: Id) -> Id {
        self.buffer_types();
        let zero = self.const_i32(0);
        let uint = self.u32_ty;
        let p = self.f.module().pointer(StorageClass::StorageBuffer, uint);
        self.f.access_chain(p, b.var, &[zero, index])
    }

    /// The dword index of a byte offset (an unsigned divide by four).
    fn byte_index(&mut self, byte: Id) -> Id {
        let four = self.f.constant_u32(4);
        let u = self.f.bitcast(self.u32_ty, byte);
        let d = self.f.udiv(self.u32_ty, u, four);
        self.f.bitcast(self.i32_ty, d)
    }

    /// The `<id> Scope` operand of an atomic (a constant, not a literal).
    fn scope_id(&mut self) -> Id {
        self.f.constant_u32(Scope::Device as u32)
    }

    /// The `<id> MemorySemantics` operand of an atomic.
    fn semantics_id(&mut self, image: bool) -> Id {
        let mut sem = MemorySemantics::NONE;
        if image {
            sem = MemorySemantics::ACQUIRE_RELEASE.union(MemorySemantics::IMAGE_MEMORY);
        }
        self.f.constant_u32(sem.bits())
    }

    fn load_dword(&mut self, ptr: Id) -> Id {
        let x = self
            .f
            .load_with(self.u32_ty, ptr, MemoryAccess::ALIGNED, &[4]);
        self.f.bitcast(self.i32_ty, x)
    }

    fn store_dword(&mut self, ptr: Id, value: Id) {
        let value = self.f.bitcast(self.u32_ty, value);
        self.f.store_with(ptr, value, MemoryAccess::ALIGNED, &[4]);
    }

    /// Runs `body` with the memory effect only where `guard` is true: the
    /// branch is a real (possibly divergent) selection, because a store,
    /// atomic or out-of-range load must not run for a lane outside EXEC.
    /// Returns the values `body` defines, phi-merged with undef on the
    /// guard's false edge (a caller that keeps the old register selects
    /// them again, as every VGPR write under a guard does).
    fn guarded(
        &mut self,
        guard: Option<Id>,
        body: impl FnOnce(&mut Self) -> Result<Vec<(Id, Id)>, ShaderError>,
    ) -> Result<Vec<Id>, ShaderError> {
        let Some(g) = guard else {
            return Ok(body(self)?.into_iter().map(|(_, v)| v).collect());
        };
        if g == self.const_bool(true) {
            return Ok(body(self)?.into_iter().map(|(_, v)| v).collect());
        }
        if g == self.const_bool(false) {
            return Ok(Vec::new());
        }
        let start = self.f.current();
        let then = self.f.new_block();
        let join = self.f.new_block();
        self.f.selection_merge(join);
        self.f.branch_if(g, then, join);
        self.f.select_block(then);
        let values = body(self)?;
        // A nested guard's last block (not `then`) is what reaches the
        // join, so name the block the phi's second pair comes from.
        let from = self.f.current();
        self.f.branch(join);
        self.f.select_block(join);
        let mut out = Vec::new();
        for (ty, value) in values {
            // A constant null is in the types section, not this block: a
            // phi must be the first instruction of the join.
            let none = self.f.module().constant_null(ty);
            let phi = self.f.phi(ty, &[(start, none), (from, value)]);
            out.push(phi);
        }
        Ok(out)
    }

    // ---- scalar memory ----

    /// The push-constant dword a scalar access through a root-constant SGPR
    /// pair names: `(first dword, computed dword offset)`. `None` when the
    /// base is not a root constant the layout or the tracker recorded.
    fn user_data_index(&mut self, inst: &Inst) -> Option<(u32, Option<Id>)> {
        let Fields::Smem { base, offset, soffset, .. } = &inst.fields else {
            return None;
        };
        let Operand::Scalar { code, .. } = *base else {
            return None;
        };
        let value = inst.read(Reg::S(code))?;
        let params = match &self.res {
            Some(Ok(res)) => res.params.clone(),
            _ => return None,
        };
        let (_, param, dword) = params.iter().copied().find(|(v, _, _)| *v == value)?;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Constants || offset.rem_euclid(4) != 0 {
            return None;
        }
        let base = u32::from(rp.user_data) + dword + (*offset as u32) / 4;
        let dynamic = if is_zero_scalar(soffset) {
            None
        } else {
            let x = self.value_of(inst, *soffset).ok()?;
            let four = self.const_i32(4);
            Some(self.f.udiv(self.i32_ty, x, four))
        };
        Some((base, dynamic))
    }

    /// A scalar memory instruction: user data through the push-constant
    /// block, a constant buffer through its storage-buffer binding, or a
    /// descriptor read the resource instructions consume as a handle.
    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), ShaderError> {
        let name = inst.name();
        let at = inst.machine.offset;
        let Fields::Smem { data, offset, soffset, .. } = &inst.fields else {
            unreachable!()
        };
        if self.descriptor_loads.contains(&site) {
            // The dwords of a descriptor the code loads and passes to a
            // resource instruction: the binding comes from the tracker, not
            // from the descriptor's bytes. Reading one as a number is a gap.
            for (_, v) in &inst.writes {
                self.vals
                    .insert(*v, Val::Missing("a descriptor dword read as data"));
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("s_buffer_load_dword") {
            let count = smem_dwords(rest).ok_or_else(|| unsupported_at(at, name))?;
            return self.s_buffer_load(inst, site, count, *offset, soffset);
        }
        if let Some(rest) = name.strip_prefix("s_buffer_store_dword") {
            let count = smem_dwords(rest).ok_or_else(|| unsupported_at(at, name))?;
            return self.s_buffer_store(inst, site, count, *offset, soffset);
        }
        if name.starts_with("s_scratch_") {
            return self.s_scratch(inst, name);
        }
        let count = if name == "s_store_dword" || name == "s_load_dword" {
            1
        } else {
            let stem = if let Some(rest) = name.strip_prefix("s_load_dword") {
                rest
            } else if let Some(rest) = name.strip_prefix("s_store_dword") {
                rest
            } else {
                return Err(unsupported_at(at, name));
            };
            smem_dwords(stem).ok_or_else(|| unsupported_at(at, name))?
        };
        let store = name.starts_with("s_store");
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(unsupported_at(at, "a scalar memory result"));
        };
        let address = self.scalar_address(site)?;
        // The tracker takes a root-constant base for no address (its value is
        // the user data itself, not a pointer): read the dword the base
        // register names as a push-constant dword.
        let (base, delta) = if address.param == MEMORY || address.param == CODE {
            let Some((base, dynamic)) = self.user_data_index(inst) else {
                return Err(unsupported_at(at, name));
            };
            (base, dynamic)
        } else {
            let Some(rp) = self.x.native.layout.get(address.param).copied() else {
                return Err(unsupported_at(at, "a scalar address outside the root signature"));
            };
            if rp.root != RootType::Constants {
                return Err(unsupported_at(
                    at,
                    "scalar memory at a root descriptor or table address",
                ));
            }
            if address.offset % 4 != 0 {
                return Err(unsupported_at(at, "an unaligned scalar memory access"));
            }
            let delta = match address.dynamic {
                Some(v) => {
                    let x = self.get_i32(v)?;
                    let four = self.const_i32(4);
                    Some(self.f.udiv(self.i32_ty, x, four))
                }
                None => None,
            };
            (u32::from(rp.user_data) + address.offset / 4, delta)
        };
        let index = |l: &mut Self, k: u32| -> Id {
            let mut x = l.const_i32(base + k);
            if let Some(d) = delta {
                x = l.f.iadd(l.i32_ty, x, d);
            }
            x
        };
        for k in 0..count {
            if store {
                let v = inst
                    .read(Reg::S(code + k as u8))
                    .ok_or_else(|| unsupported_at(at, "a scalar store value"))?;
                let x = self.get_i32(v)?;
                let i = index(self, k);
                self.push_store(i, x)?;
            } else {
                let i = index(self, k);
                let x = self.push_dword(i)?;
                if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                    self.vals.insert(v, Val::I32(x));
                }
            }
        }
        Ok(())
    }

    fn s_buffer_load(
        &mut self,
        inst: &Inst,
        site: Site,
        count: u32,
        offset: i32,
        soffset: &Operand,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Fields::Smem { data, .. } = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(unsupported_at(at, "a scalar buffer load result"));
        };
        let binding = self.buffer_binding(site, at)?;
        let mut byte = self.const_i32(offset as u32);
        if !matches!(soffset, Operand::Scalar { code: crate::gfx10::NULL, .. }) {
            let so = self.value_of(inst, *soffset)?;
            byte = self.f.iadd(self.i32_ty, byte, so);
        }
        let first = self.byte_index(byte);
        for k in 0..count {
            let idx = if k == 0 {
                first
            } else {
                let k = self.const_i32(k);
                self.f.iadd(self.i32_ty, first, k)
            };
            let p = self.buffer_dword_ptr(binding, idx);
            let x = self.load_dword(p);
            if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                self.vals.insert(v, Val::I32(x));
            }
        }
        Ok(())
    }

    fn s_buffer_store(
        &mut self,
        inst: &Inst,
        site: Site,
        count: u32,
        offset: i32,
        soffset: &Operand,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Fields::Smem { data, .. } = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(unsupported_at(at, "a scalar buffer store value"));
        };
        let binding = self.buffer_binding(site, at)?;
        let mut byte = self.const_i32(offset as u32);
        if !matches!(soffset, Operand::Scalar { code: crate::gfx10::NULL, .. }) {
            let so = self.value_of(inst, *soffset)?;
            byte = self.f.iadd(self.i32_ty, byte, so);
        }
        let first = self.byte_index(byte);
        for k in 0..count {
            let v = inst
                .read(Reg::S(code + k as u8))
                .ok_or_else(|| unsupported_at(at, "a scalar buffer store value"))?;
            let x = self.get_i32(v)?;
            let idx = if k == 0 {
                first
            } else {
                let k = self.const_i32(k);
                self.f.iadd(self.i32_ty, first, k)
            };
            let p = self.buffer_dword_ptr(binding, idx);
            self.store_dword(p, x);
        }
        Ok(())
    }

    /// Scalar scratch (`s_scratch_*`): the same per-invocation window the
    /// vector scratch accesses use, at the byte offset the SGPR base and
    /// soffset compute.
    fn s_scratch(&mut self, inst: &Inst, name: &'static str) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Fields::Smem { data, offset, soffset, base, .. } = &inst.fields else {
            unreachable!()
        };
        let count = if name.ends_with("x2") {
            2
        } else if name.ends_with("x4") {
            4
        } else {
            1
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(unsupported_at(at, "a scalar scratch operand"));
        };
        // The base pair is the wave's scratch offset; Private storage is
        // already per invocation, so only the instruction's offset counts.
        let _ = base;
        let mut byte = self.const_i32(*offset as u32);
        if !matches!(soffset, Operand::Scalar { code: crate::gfx10::NULL, .. }) {
            let so = self.value_of(inst, *soffset)?;
            byte = self.f.iadd(self.i32_ty, byte, so);
        }
        let first = self.byte_index(byte);
        let var = self.scratch_var();
        let store = name.starts_with("s_scratch_store");
        for k in 0..count {
            let idx = if k == 0 {
                first
            } else {
                let k = self.const_i32(k);
                self.f.iadd(self.i32_ty, first, k)
            };
            let ptr = self.f.module().pointer(StorageClass::Private, self.u32_ty);
            let p = self.f.access_chain(ptr, var, &[idx]);
            if store {
                let v = inst
                    .read(Reg::S(code + k as u8))
                    .ok_or_else(|| unsupported_at(at, "a scalar scratch store value"))?;
                let x = self.get_i32(v)?;
                self.store_dword(p, x);
            } else {
                let x = self.load_dword(p);
                if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                    self.vals.insert(v, Val::I32(x));
                }
            }
        }
        Ok(())
    }

    fn scratch_var(&mut self) -> Id {
        if let Some(v) = self.scratch {
            return v;
        }
        // 4 KiB per invocation: the compiler spills a few dwords, and a
        // Private array needs a static size.
        let arr = self.f.module().array_of(self.u32_ty, SCRATCH_DWORDS);
        let ptr = self.f.module().pointer(StorageClass::Private, arr);
        let var = self.f.module().variable(ptr, StorageClass::Private, None);
        self.f.module().name(var, "scratch");
        self.scratch = Some(var);
        var
    }

    fn buffer_binding(&mut self, site: Site, at: usize) -> Result<Binding, ShaderError> {
        if let Some(&b) = self.bindings.get(&(site, false)) {
            return Ok(b);
        }
        let (index, _d, placement) =
            self.direct_binding(site, Role::Resource, "an untracked buffer")?;
        let b = match placement {
            Placement::Direct => {
                let (ty, _) = self.buffer_types();
                let var = self.make_storage_binding(index as u32, ty);
                Binding { var, array: false, offset: 0, first: 0, dynamic: None }
            }
            Placement::Dynamic { .. } => {
                return Err(unsupported_at(
                    at,
                    "a buffer picked from a heap by a computed address",
                ));
            }
        };
        self.bindings.insert((site, false), b);
        Ok(b)
    }

    // ---- buffers ----

    /// The used-resource entry a descriptor source falls in (the DXIL
    /// emitter's `used_kind`, copied): it carries the element stride a
    /// structured buffer access multiplies its index by.
    fn used_resource(&self, src: &Source) -> Option<crate::native::UsedResource> {
        match src {
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
                self.used_resource(args.first()?)
            }
            Source::LanePhi { args, .. } => {
                args.iter().flatten().find_map(|a| self.used_resource(a))
            }
            Source::Built { address, .. } => {
                let rp = self.x.native.layout.get(address.param)?;
                self.x
                    .native
                    .used
                    .iter()
                    .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
                    .copied()
            }
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let res = match &self.res {
                    Some(Ok(res)) => res,
                    _ => return None,
                };
                let a = res.scalar.iter().find(|(s, _)| s == load)?.1;
                let rp = self.x.native.layout.get(a.param)?;
                if rp.root != RootType::Table {
                    return None;
                }
                let dword = a.offset / 4 + u32::from(*first);
                self.x
                    .native
                    .used
                    .iter()
                    .filter(|u| {
                        u.root == RootType::Table
                            && u.user_data == rp.user_data
                            && u.table_offset_dwords <= dword
                    })
                    .max_by_key(|u| u.table_offset_dwords)
                    .copied()
            }
            Source::Constant(_) => None,
        }
    }

    /// A buffer instruction: raw dwords through a storage buffer, typed
    /// formats through a storage texel buffer, and atomics.
    fn buffer(&mut self, inst: &Inst, site: Site) -> Result<(), ShaderError> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let at = inst.machine.offset;
        let name = inst.name();
        if name.ends_with("_inv") {
            return Ok(());
        }
        if *lds || *tfe {
            return Err(unsupported_at(at, "a buffer access to LDS or with tfe"));
        }
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        let d16 = name.contains("_format_d16_");
        let plain = if d16 {
            name.replace("_format_d16_", "_format_")
        } else {
            name.to_owned()
        };
        let (store, count) = buffer_shape(&plain).ok_or_else(|| unsupported_at(at, name))?;
        let atomic = atomic_op(name);
        if name.contains("_atomic_") && atomic.is_none() {
            return Err(unsupported_at(at, name));
        }
        let typed = name.starts_with("tbuffer_") || name.contains("format");
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err(unsupported_at(at, "a buffer address"));
        };
        let element = if *idxen {
            let v = inst
                .read(Reg::V(areg))
                .ok_or_else(|| unsupported_at(at, "a buffer index"))?;
            Some(self.get_i32(v)?)
        } else {
            None
        };
        let (binding_index, desc, placement) =
            self.direct_binding(site, Role::Resource, "an untracked buffer")?;
        if typed {
            if *offen || *offset != 0 {
                return Err(unsupported_at(at, "a typed buffer access at an offset"));
            }
            let Placement::Direct = placement else {
                return Err(unsupported_at(
                    at,
                    "a typed buffer picked from a heap by a computed address",
                ));
            };
            return self.typed_buffer(
                inst,
                binding_index,
                *format,
                d16,
                count,
                element,
                store,
                guard,
            );
        }
        let mut byte = self.const_i32(u32::from(*offset));
        if *offen {
            let v = inst
                .read(Reg::V(areg + u8::from(*idxen)))
                .ok_or_else(|| unsupported_at(at, "a buffer offset"))?;
            let x = self.get_i32(v)?;
            byte = self.f.iadd(self.i32_ty, byte, x);
        }
        if !is_zero_scalar(soffset) {
            let x = self.value_of(inst, *soffset)?;
            byte = self.f.iadd(self.i32_ty, byte, x);
        }
        let binding = match self.bindings.get(&(site, false)) {
            Some(&b) => b,
            None => {
                let Placement::Direct = placement else {
                    return Err(unsupported_at(
                        at,
                        "a buffer picked from a heap by a computed address",
                    ));
                };
                let (ty, _) = self.buffer_types();
                let var = self.make_storage_binding(binding_index as u32, ty);
                let b = Binding { var, array: false, offset: 0, first: 0, dynamic: None };
                self.bindings.insert((site, false), b);
                b
            }
        };
        let stride = self.used_resource(&desc.source).map(|u| u.stride).filter(|s| *s > 0);
        if let Some(e) = element {
            let Some(stride) = stride else {
                return Err(unsupported_at(
                    at,
                    "a buffer indexed by an element of unknown stride",
                ));
            };
            let s = self.const_i32(stride);
            let at_byte = self.f.imul(self.i32_ty, e, s);
            byte = self.f.iadd(self.i32_ty, byte, at_byte);
        }
        if let Some(op) = atomic {
            return self.buffer_atomic(inst, binding, op, byte, guard);
        }
        let dword = self.byte_index(byte);
        if let Some((bits, signed, high)) = narrow_width(name) {
            if high {
                return Err(unsupported_at(at, name));
            }
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err(unsupported_at(at, "a buffer narrow access"));
            };
            if store {
                let v = inst
                    .read(Reg::V(reg))
                    .ok_or_else(|| unsupported_at(at, "a buffer store value"))?;
                let x = self.get_i32(v)?;
                self.narrow_store(binding, byte, x, bits, guard)?;
            } else {
                let values = self.guarded(guard, |l| {
                    let x = l.narrow_load(binding, byte, bits, signed)?;
                    Ok(vec![(l.i32_ty, x)])
                })?;
                if let Some(&x) = values.first() {
                    self.write_vec(inst, Reg::V(reg), x, guard)?;
                }
            }
            return Ok(());
        }
        if store {
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err(unsupported_at(at, "a buffer store value"));
            };
            let values: Vec<Id> = (0..count)
                .map(|k| {
                    let v = inst
                        .read(Reg::V(reg + k as u8))
                        .ok_or_else(|| unsupported_at(at, "a buffer store value"))?;
                    self.get_i32(v)
                })
                .collect::<Result<_, _>>()?;
            self.guarded(guard, |l| {
                for (k, x) in values.into_iter().enumerate() {
                    let idx = if k == 0 {
                        dword
                    } else {
                        let k = l.const_i32(k as u32);
                        l.f.iadd(l.i32_ty, dword, k)
                    };
                    let p = l.buffer_dword_ptr(binding, idx);
                    l.store_dword(p, x);
                }
                Ok(Vec::new())
            })?;
            return Ok(());
        }
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err(unsupported_at(at, "a buffer load result"));
        };
        let values = self.guarded(guard, |l| {
            let mut out = Vec::new();
            for k in 0..count {
                let idx = if k == 0 {
                    dword
                } else {
                    let k = l.const_i32(k as u32);
                    l.f.iadd(l.i32_ty, dword, k)
                };
                let p = l.buffer_dword_ptr(binding, idx);
                let x = l.load_dword(p);
                out.push((l.i32_ty, x));
            }
            Ok(out)
        })?;
        for (k, x) in values.into_iter().enumerate() {
            self.write_vec(inst, Reg::V(reg + k as u8), x, guard)?;
        }
        Ok(())
    }

    /// A typed buffer access through a storage texel buffer. `channels` are
    /// the format's channels the instruction moves (1 to 4); `d16` packs two
    /// 16-bit channels per dword.
    #[allow(clippy::too_many_arguments)]
    fn typed_buffer(
        &mut self,
        inst: &Inst,
        binding: usize,
        format: Option<u8>,
        d16: bool,
        channels: u32,
        element: Option<Id>,
        store: bool,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let (fmt, component, width) = match format {
            Some(f) => texel_format(f).ok_or_else(|| unsupported_at(at, "a buffer format"))?,
            // The descriptor carries the format: the host view's is the
            // module-visible Unknown one, taken as 32-bit integers.
            None => (ImageFormat::Unknown, Component::Uint, 32),
        };
        if d16 && width != 16 {
            return Err(unsupported_at(at, "a d16 access of a format that is not 16-bit"));
        }
        let shape = ImageShape {
            dim: Dim::Buffer,
            arrayed: false,
            ms: false,
            sampled: 2,
            component,
            format: fmt,
        };
        let ty = self.image_type(shape);
        let var = self.make_binding(0, binding as u32, ty);
        let image = self.f.load(ty, var);
        let index = match element {
            Some(x) => x,
            None => self.const_i32(0),
        };
        let Fields::Buffer { data, .. } = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err(unsupported_at(at, "a typed buffer operand"));
        };
        let dwords = if d16 { channels.div_ceil(2) } else { channels };
        let vec_ty = match component {
            Component::Float => self.v4_ty,
            Component::Uint => self.f.module().vector(self.u32_ty, 4),
            Component::Sint => self.f.module().vector(self.i32_ty, 4),
        };
        if store {
            let values: Vec<Id> = (0..dwords)
                .map(|k| {
                    let v = inst
                        .read(Reg::V(reg + k as u8))
                        .ok_or_else(|| unsupported_at(at, "a typed buffer store value"))?;
                    self.get_i32(v)
                })
                .collect::<Result<_, _>>()?;
            self.guarded(guard, |l| {
                let texel = l.texel_from_dwords(component, d16, channels, &values)?;
                l.f.inst(Op::ImageWrite, &[image.0, index.0, texel.0]);
                Ok(Vec::new())
            })?;
            return Ok(());
        }
        let values = self.guarded(guard, |l| {
            let texel = l.f.inst_result(Op::ImageRead, vec_ty, &[image.0, index.0]);
            let mut out = Vec::new();
            if d16 {
                for k in 0..dwords {
                    let x = l.texel_pack(component, texel, 2 * k, 2 * k + 1)?;
                    out.push((l.i32_ty, x));
                }
            } else {
                for k in 0..channels {
                    let x = l.texel_channel(component, texel, k)?;
                    out.push((l.i32_ty, x));
                }
            }
            Ok(out)
        })?;
        for (k, x) in values.into_iter().enumerate() {
            self.write_vec(inst, Reg::V(reg + k as u8), x, guard)?;
        }
        Ok(())
    }

    /// One channel of a texel read, as register bits.
    fn texel_channel(&mut self, component: Component, texel: Id, k: u32) -> Result<Id, ShaderError> {
        let ty = match component {
            Component::Float => self.f32_ty,
            Component::Uint => self.u32_ty,
            Component::Sint => self.i32_ty,
        };
        let x = self.f.composite_extract(ty, texel, &[k]);
        Ok(match component {
            Component::Float | Component::Uint => self.f.bitcast(self.i32_ty, x),
            Component::Sint => x,
        })
    }

    /// Two 16-bit texel channels packed into one dword, low channel first.
    fn texel_pack(
        &mut self,
        component: Component,
        texel: Id,
        low: u32,
        high: u32,
    ) -> Result<Id, ShaderError> {
        let a = self.texel_channel(component, texel, low)?;
        let b = self.texel_channel(component, texel, high)?;
        match component {
            Component::Float => {
                let (h, v2h) = self.f16_types();
                let fa = self.f.bitcast(self.f32_ty, a);
                let fb = self.f.bitcast(self.f32_ty, b);
                let ha = self.f.f_convert(h, fa);
                let hb = self.f.f_convert(h, fb);
                let pair = self.f.composite_construct(v2h, &[ha, hb]);
                let bits = self.f.bitcast(self.u32_ty, pair);
                Ok(self.f.bitcast(self.i32_ty, bits))
            }
            Component::Uint | Component::Sint => {
                let mask = self.const_i32(0xFFFF);
                let lo = self.f.and(self.i32_ty, a, mask);
                let sixteen = self.const_i32(16);
                let hi = self.f.shl(self.i32_ty, b, sixteen);
                Ok(self.f.or(self.i32_ty, lo, hi))
            }
        }
    }

    /// A texel vec4 built from `dwords` register values (d16 pairs unpacked
    /// when needed). Channels the format does not move are zero.
    fn texel_from_dwords(
        &mut self,
        component: Component,
        d16: bool,
        channels: u32,
        dwords: &[Id],
    ) -> Result<Id, ShaderError> {
        let ty = match component {
            Component::Float => self.f32_ty,
            Component::Uint => self.u32_ty,
            Component::Sint => self.i32_ty,
        };
        let vec_ty = match component {
            Component::Float => self.v4_ty,
            Component::Uint => self.f.module().vector(self.u32_ty, 4),
            Component::Sint => self.f.module().vector(self.i32_ty, 4),
        };
        let mut parts = Vec::with_capacity(4);
        let mut k = 0u32;
        while k < 4 {
            if k >= channels {
                parts.push(self.zero_of(ty));
                k += 1;
                continue;
            }
            let word = dwords[(k / if d16 { 2 } else { 1 }) as usize];
            let lane = if d16 { k % 2 } else { 0 };
            let bits = if d16 && lane == 1 {
                let sixteen = self.const_i32(16);
                self.f.shr_u(self.i32_ty, word, sixteen)
            } else {
                word
            };
            let x = match component {
                Component::Float if d16 => {
                    let (h, v2h) = self.f16_types();
                    let bits = self.f.bitcast(self.u32_ty, word);
                    let pair = self.f.bitcast(v2h, bits);
                    let hv = self.f.composite_extract(h, pair, &[lane]);
                    self.f.f_convert(self.f32_ty, hv)
                }
                Component::Float => self.f.bitcast(self.f32_ty, bits),
                Component::Uint if d16 => {
                    let mask = self.const_i32(0xFFFF);
                    let t = self.f.and(self.i32_ty, bits, mask);
                    self.f.bitcast(self.u32_ty, t)
                }
                Component::Uint => self.f.bitcast(self.u32_ty, bits),
                Component::Sint if d16 => {
                    let mask = self.const_i32(0xFFFF);
                    self.f.and(self.i32_ty, bits, mask)
                }
                Component::Sint => bits,
            };
            parts.push(x);
            k += 1;
        }
        Ok(self.f.composite_construct(vec_ty, &parts))
    }

    fn zero_of(&mut self, ty: Id) -> Id {
        match ty {
            t if t == self.f32_ty => self.f.constant_f32(0.0),
            t if t == self.u32_ty => self.f.constant_u32(0),
            _ => self.const_i32(0),
        }
    }

    fn f16_types(&mut self) -> (Id, Id) {
        if let (Some(f), Some(v)) = (self.f16_ty, self.v2h_ty) {
            return (f, v);
        }
        let m = self.f.module();
        m.capability(Capability::Float16);
        let f = m.float(16);
        let v = m.vector(f, 2);
        self.f16_ty = Some(f);
        self.v2h_ty = Some(v);
        (f, v)
    }

    fn buffer_atomic(
        &mut self,
        inst: &Inst,
        binding: Binding,
        op: AtomicOp,
        byte: Id,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Fields::Buffer { data, cache, .. } = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err(unsupported_at(at, "a buffer atomic value"));
        };
        let cmpswap = matches!(op, AtomicOp::Cmpswap);
        let values: Vec<Id> = (0..if cmpswap { 2 } else { 1 })
            .map(|k| {
                let v = inst
                    .read(Reg::V(reg + k))
                    .ok_or_else(|| unsupported_at(at, "a buffer atomic value"))?;
                self.get_i32(v)
            })
            .collect::<Result<_, _>>()?;
        let values: Vec<Id> = values
            .into_iter()
            .map(|v| self.f.bitcast(self.u32_ty, v))
            .collect();
        let dword = self.byte_index(byte);
        let p = self.buffer_dword_ptr(binding, dword);
        let scope = self.scope_id();
        let semantics = self.semantics_id(false);
        let old = self.guarded(guard, |l| {
            let r = match op {
                AtomicOp::Add => l.f.inst_result(Op::AtomicIAdd, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Sub => l.f.inst_result(Op::AtomicISub, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::And => l.f.inst_result(Op::AtomicAnd, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Or => l.f.inst_result(Op::AtomicOr, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Xor => l.f.inst_result(Op::AtomicXor, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Smin => l.f.inst_result(Op::AtomicSMin, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Smax => l.f.inst_result(Op::AtomicSMax, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Umin => l.f.inst_result(Op::AtomicUMin, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Umax => l.f.inst_result(Op::AtomicUMax, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Swap => l.f.inst_result(Op::AtomicExchange, l.u32_ty, &[p.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Cmpswap => l.f.inst_result(
                    Op::AtomicCompareExchange,
                    l.u32_ty,
                    &[p.0, scope.0, semantics.0, values[0].0, values[1].0],
                ),
            };
            let r = l.f.bitcast(l.i32_ty, r);
            Ok(vec![(l.i32_ty, r)])
        })?;
        if cache.glc && let Some(&r) = old.first() {
            self.write_vec(inst, Reg::V(reg), r, guard)?;
        }
        Ok(())
    }

    fn narrow_load(
        &mut self,
        binding: Binding,
        byte: Id,
        bits: u32,
        signed: bool,
    ) -> Result<Id, ShaderError> {
        let three = self.const_i32(3);
        let not_three = self.const_i32(!3);
        let within = self.f.and(self.i32_ty, byte, three);
        let aligned_byte = self.f.and(self.i32_ty, byte, not_three);
        let aligned = self.byte_index(aligned_byte);
        let p = self.buffer_dword_ptr(binding, aligned);
        let low = self.load_dword(p);
        let shift = self.f.shl(self.i32_ty, within, three);
        let mut x = self.f.shr_u(self.i32_ty, low, shift);
        if bits == 16 {
            let straddles = self.f.i_equal(within, three);
            let one = self.const_i32(1);
            let next = self.f.iadd(self.i32_ty, aligned, one);
            let p = self.buffer_dword_ptr(binding, next);
            let high = self.load_dword(p);
            let eight = self.const_i32(8);
            let high = self.f.shl(self.i32_ty, high, eight);
            x = self.f.select(self.i32_ty, straddles, high, x);
        }
        let ones = self.const_i32(if bits == 8 { 0xFF } else { 0xFFFF });
        let x = self.f.and(self.i32_ty, x, ones);
        if signed {
            let up = self.const_i32(32 - bits);
            let t = self.f.shl(self.i32_ty, x, up);
            Ok(self.f.shr_s(self.i32_ty, t, up))
        } else {
            Ok(x)
        }
    }

    fn narrow_store(
        &mut self,
        binding: Binding,
        byte: Id,
        value: Id,
        bits: u32,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let three = self.const_i32(3);
        let not_three = self.const_i32(!3);
        let within = self.f.and(self.i32_ty, byte, three);
        let aligned_byte = self.f.and(self.i32_ty, byte, not_three);
        let aligned = self.byte_index(aligned_byte);
        let shift = self.f.shl(self.i32_ty, within, three);
        let ones = self.const_i32(if bits == 8 { 0xFF } else { 0xFFFF });
        let v = self.f.and(self.i32_ty, value, ones);
        let all = self.const_i32(u32::MAX);
        let clear = self.f.shl(self.i32_ty, ones, shift);
        let keep = self.f.xor(self.i32_ty, clear, all);
        let set = self.f.shl(self.i32_ty, v, shift);
        let straddles = (bits == 16).then(|| self.f.i_equal(within, three));
        let one = self.const_i32(1);
        let next = self.f.iadd(self.i32_ty, aligned, one);
        let eight = self.const_i32(8);
        let keep_next = self.const_i32(0xFFFF_FF00);
        let set_next = self.f.shr_u(self.i32_ty, v, eight);
        let p = self.buffer_dword_ptr(binding, aligned);
        let q = self.buffer_dword_ptr(binding, next);
        let scope = self.scope_id();
        let sem = self.semantics_id(false);
        self.guarded(guard, |l| {
            let atomic = |l: &mut Self, ptr: Id, op: Op, x: Id| {
                let x = l.f.bitcast(l.u32_ty, x);
                l.f.inst_result(op, l.u32_ty, &[ptr.0, scope.0, sem.0, x.0]);
            };
            atomic(l, p, Op::AtomicAnd, keep);
            atomic(l, p, Op::AtomicOr, set);
            if let Some(straddles) = straddles {
                let inner = l.guarded(Some(straddles), |l| {
                    atomic(l, q, Op::AtomicAnd, keep_next);
                    atomic(l, q, Op::AtomicOr, set_next);
                    Ok(Vec::new())
                })?;
                let _ = inner;
            }
            Ok(Vec::new())
        })?;
        Ok(())
    }

    // ---- images ----

    /// One dword of an image address as register bits.
    fn image_word(&mut self, inst: &Inst, regs: &[u8], k: usize) -> Result<Id, ShaderError> {
        let at = inst.machine.offset;
        let r = *regs
            .get(k)
            .ok_or_else(|| unsupported_at(at, "an image address"))?;
        let v = inst
            .read(Reg::V(r))
            .ok_or_else(|| unsupported_at(at, "an image address"))?;
        self.get_i32(v)
    }

    fn image_float(&mut self, inst: &Inst, regs: &[u8], k: usize) -> Result<Id, ShaderError> {
        let x = self.image_word(inst, regs, k)?;
        Ok(self.f.bitcast(self.f32_ty, x))
    }

    /// The float coordinates of a sampled image (and a cube's face
    /// direction), from address word `offset`.
    fn sample_coords(
        &mut self,
        inst: &Inst,
        regs: &[u8],
        shape: ImageShape,
        offset: usize,
    ) -> Result<Id, ShaderError> {
        let mut values = Vec::new();
        match shape.dim {
            Dim::Cube => {
                let s = self.image_float(inst, regs, offset)?;
                let t = self.image_float(inst, regs, offset + 1)?;
                let face = self.image_word(inst, regs, offset + 2)?;
                return self.cube_direction(s, t, face);
            }
            Dim::D1 => values.push(self.image_float(inst, regs, offset)?),
            Dim::D2 => {
                values.push(self.image_float(inst, regs, offset)?);
                values.push(self.image_float(inst, regs, offset + 1)?);
            }
            Dim::D3 => {
                for k in 0..3 {
                    values.push(self.image_float(inst, regs, offset + k)?);
                }
            }
            _ => return Err(unsupported_at(inst.machine.offset, "an image dimension")),
        }
        if shape.arrayed {
            // Array layers are the last coordinate; the console keeps the
            // integer layer in the bits of a float.
            values.push(self.image_float(inst, regs, offset + values.len())?);
        }
        Ok(self.vector_of(self.f32_ty, &values))
    }

    /// The integer coordinates of an image read/store/atomic from address
    /// word `offset` (array layers included; a cube's face included).
    fn int_coords(
        &mut self,
        inst: &Inst,
        regs: &[u8],
        shape: ImageShape,
        offset: usize,
    ) -> Result<Id, ShaderError> {
        let mut values = Vec::new();
        let count = match shape.dim {
            Dim::D1 => 1,
            Dim::D2 => 2,
            Dim::D3 | Dim::Cube => 3,
            Dim::Buffer => {
                values.push(self.image_word(inst, regs, offset)?);
                return Ok(values[0]);
            }
            _ => return Err(unsupported_at(inst.machine.offset, "an image dimension")),
        };
        for k in 0..count {
            values.push(self.image_word(inst, regs, offset + k)?);
        }
        if shape.arrayed && shape.dim != Dim::Cube {
            values.push(self.image_word(inst, regs, offset + count)?);
        }
        Ok(self.vector_of(self.i32_ty, &values))
    }

    fn vector_of(&mut self, component: Id, values: &[Id]) -> Id {
        if values.len() == 1 {
            return values[0];
        }
        let ty = self.f.module().vector(component, values.len() as u32);
        self.f.composite_construct(ty, values)
    }

    /// A cube's `(s, t, face)` to the direction vector Vulkan samples with
    /// (the DXIL emitter's `cube_direction`).
    fn cube_direction(&mut self, s: Id, t: Id, face: Id) -> Result<Id, ShaderError> {
        let two = self.f.constant_f32(2.0);
        let three = self.f.constant_f32(3.0);
        let one = self.f.constant_f32(1.0);
        let mone = self.f.constant_f32(-1.0);
        let su = self.f.fmul(self.f32_ty, s, two);
        let tv = self.f.fmul(self.f32_ty, t, two);
        let u = self.f.fsub(self.f32_ty, su, three);
        let v = self.f.fsub(self.f32_ty, tv, three);
        let z = self.f.constant_f32(-0.0);
        let nu = self.f.fsub(self.f32_ty, z, u);
        let nv = self.f.fsub(self.f32_ty, z, v);
        let face_bits = self.f.bitcast(self.f32_ty, face);
        let f = self.f.convert_f_to_u(self.u32_ty, face_bits);
        let rows: [[Id; 6]; 3] = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        let mut out = [one; 3];
        for (axis, row) in rows.into_iter().enumerate() {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let k = self.f.constant_u32(n as u32);
                let is = self.f.i_equal(f, k);
                r = self.f.select(self.f32_ty, is, x, r);
            }
            out[axis] = r;
        }
        Ok(self.vector_of(self.f32_ty, &out))
    }

    /// An image instruction: sample, load/fetch, store, atomics and the two
    /// queries.
    fn image(&mut self, inst: &Inst, site: Site) -> Result<(), ShaderError> {
        let Fields::Image {
            data,
            addr,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let at = inst.machine.offset;
        let name = inst.name();
        if *tfe || *lwe {
            return Err(unsupported_at(at, "an image access with tfe or lwe"));
        }
        if name.contains("_pck") {
            return Err(unsupported_at(at, "a packed image format access"));
        }
        if *a16 {
            return Err(unsupported_at(at, "16-bit image coordinates"));
        }
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let (binding, shape) = self.image_binding(inst, site)?;
        if shape.ms
            && (name.starts_with("image_sample")
                || name.starts_with("image_store")
                || name.starts_with("image_atomic"))
        {
            return Err(unsupported_at(at, "a multisampled image access of this kind"));
        }
        let ty = self.image_type(shape);
        let image = self.binding_value(binding, ty)?;
        if let Some(op) = name.strip_prefix("image_atomic_") {
            if binding.array {
                return Err(unsupported_at(at, "an image atomic through a descriptor array"));
            }
            if dmask == 3 && op != "cmpswap" {
                return Err(unsupported_at(at, "a 64-bit image atomic"));
            }
            return self.image_atomic(inst, regs, shape, binding.var, dmask, op, cache.glc, guard);
        }
        if name == "image_get_resinfo" {
            return self.image_resinfo(inst, regs, shape, image, dmask, guard);
        }
        if name.starts_with("image_store") {
            if name == "image_store_mip" {
                return Err(unsupported_at(at, name));
            }
            if dmask != 0xF {
                return Err(unsupported_at(at, "an image store of some channels"));
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err(unsupported_at(at, "an image store value"));
            };
            let dwords = if *d16 { 2 } else { 4 };
            let values: Vec<Id> = (0..dwords)
                .map(|k| {
                    let v = inst
                        .read(Reg::V(reg + k))
                        .ok_or_else(|| unsupported_at(at, "an image store value"))?;
                    self.get_i32(v)
                })
                .collect::<Result<_, _>>()?;
            let coords = self.int_coords(inst, &regs, shape, 0)?;
            let texel = self.texel_from_dwords(shape.component, *d16, 4, &values)?;
            self.guarded(guard, |l| {
                l.f.inst(Op::ImageWrite, &[image.0, coords.0, texel.0]);
                Ok(Vec::new())
            })?;
            return Ok(());
        }
        if name.starts_with("image_sample") {
            return self.image_sample(inst, site, regs, shape, image, dmask, d16, guard);
        }
        if name == "image_get_lod" {
            return self.image_lod(inst, site, regs, shape, image, dmask, guard);
        }
        if name.starts_with("image_load") {
            return self.image_load(inst, regs, shape, image, dmask, *d16, guard);
        }
        Err(unsupported_at(at, name))
    }

    #[allow(clippy::too_many_arguments)]
    fn image_sample(
        &mut self,
        inst: &Inst,
        site: Site,
        regs: Vec<u8>,
        shape: ImageShape,
        image: Id,
        dmask: u8,
        d16: &bool,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let name = inst.name();
        let (bias, lod, coord_offset) = match name {
            "image_sample" => (false, None, 0),
            "image_sample_lz" => (false, Some(false), 0),
            "image_sample_l" => (false, Some(true), 0),
            "image_sample_b" => (true, None, 1),
            _ => {
                return Err(unsupported_at(
                    at,
                    "an image sample form (gradients, comparison or offset)",
                ));
            }
        };
        if self.x.native.stage != HwStage::Ps && lod.is_none() {
            return Err(unsupported_at(
                at,
                "implicit image derivatives outside a pixel shader",
            ));
        }
        let coords = self.sample_coords(inst, &regs, shape, coord_offset)?;
        let (s_binding, _) = (self.sampler_binding(site)?, ());
        let smp_ty = self.f.module().sampler();
        let smp = self.binding_value(s_binding, smp_ty)?;
        let img_ty = self.image_type(shape);
        let si_ty = self.f.module().sampled_image(img_ty);
        let si = self.f.inst_result(Op::SampledImage, si_ty, &[image.0, smp.0]);
        let result_ty = self.v4_ty;
        let x = self.guarded(guard, |l| {
            let (op, operands) = match (bias, lod) {
                (true, _) => {
                    let b = l.image_float(inst, &regs, 0)?;
                    (Op::ImageSampleImplicitLod, Some((ImageOperands::BIAS, vec![b])))
                }
                (false, Some(explicit)) => {
                    let lod = if explicit {
                        let dwords = image_spatial(shape);
                        l.image_float(inst, &regs, dwords)?
                    } else {
                        l.f.constant_f32(0.0)
                    };
                    (Op::ImageSampleExplicitLod, Some((ImageOperands::LOD, vec![lod])))
                }
                (false, None) => (Op::ImageSampleImplicitLod, None),
            };
            let mut ops = vec![si.0, coords.0];
            if let Some((mask, operands)) = operands {
                ops.push(mask.bits());
                ops.extend(operands.iter().map(|x| x.0));
            }
            let id = l.f.inst_result(op, result_ty, &ops);
            Ok(vec![(result_ty, id)])
        })?;
        let Some(texel) = x.first().copied() else {
            return Ok(());
        };
        self.write_channels(inst, dmask, texel, Component::Float, *d16, guard)
    }

    #[allow(clippy::too_many_arguments)]
    fn image_load(
        &mut self,
        inst: &Inst,
        regs: Vec<u8>,
        shape: ImageShape,
        image: Id,
        dmask: u8,
        d16: bool,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let name = inst.name();
        let mip = name == "image_load_mip";
        let coords = self.int_coords(inst, &regs, shape, 0)?;
        let ms = shape.ms;
        let sample = if ms {
            let k = image_spatial(shape) + usize::from(shape.arrayed);
            Some(self.image_word(inst, &regs, k)?)
        } else {
            None
        };
        let lod = if mip {
            let k = image_spatial(shape) + usize::from(shape.arrayed);
            Some(self.image_word(inst, &regs, k)?)
        } else {
            None
        };
        let storage = shape.sampled == 2;
        let component = shape.component;
        let result_ty = match component {
            Component::Float => self.v4_ty,
            Component::Uint => self.f.module().vector(self.u32_ty, 4),
            Component::Sint => self.f.module().vector(self.i32_ty, 4),
        };
        let x = self.guarded(guard, |l| {
            if storage {
                let mut ops = vec![image.0, coords.0];
                if let Some(sample) = sample {
                    ops.push(ImageOperands::SAMPLE.bits());
                    ops.push(sample.0);
                }
                let id = l.f.inst_result(Op::ImageRead, result_ty, &ops);
                return Ok(vec![(result_ty, id)]);
            }
            let mut ops = vec![image.0, coords.0];
            if shape.dim != Dim::Buffer {
                let lod = match lod {
                    Some(l) => l,
                    None => l.const_i32(0),
                };
                ops.push(ImageOperands::LOD.bits());
                ops.push(lod.0);
            }
            if let Some(sample) = sample {
                ops.push(ImageOperands::SAMPLE.bits());
                ops.push(sample.0);
            }
            let id = l.f.inst_result(Op::ImageFetch, result_ty, &ops);
            Ok(vec![(result_ty, id)])
        })?;
        let Some(texel) = x.first().copied() else {
            return Ok(());
        };
        let _ = at;
        self.write_channels(inst, dmask, texel, component, d16, guard)
    }

    fn image_resinfo(
        &mut self,
        inst: &Inst,
        regs: Vec<u8>,
        shape: ImageShape,
        image: Id,
        dmask: u8,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        self.f.module().capability(Capability::ImageQuery);
        let base = match shape.dim {
            Dim::D1 => 1u32,
            Dim::D2 | Dim::Cube => 2,
            Dim::D3 => 3,
            Dim::Buffer => 1,
            _ => return Err(unsupported_at(at, "an image dimension")),
        };
        let n = base + u32::from(shape.arrayed);
        let qty = if n == 1 {
            self.u32_ty
        } else {
            self.f.module().vector(self.u32_ty, n)
        };
        let storage = shape.sampled == 2;
        let queried = self.guarded(guard, |l| {
            let q = if storage {
                l.f.inst_result(Op::ImageQuerySize, qty, &[image.0])
            } else {
                let lod = l.image_word(inst, &regs, 0)?;
                l.f.inst_result(Op::ImageQuerySizeLod, qty, &[image.0, lod.0])
            };
            let comp = |l: &mut Self, k: u32| -> Id {
                if n == 1 {
                    q
                } else {
                    l.f.composite_extract(l.u32_ty, q, &[k])
                }
            };
            let width = comp(l, 0);
            let height = if n >= 2 { comp(l, 1) } else { l.const_i32(1) };
            let depth = match shape.dim {
                Dim::D3 => comp(l, 2),
                _ if shape.arrayed => comp(l, base),
                _ => l.const_i32(1),
            };
            let levels = if storage {
                l.const_i32(1)
            } else {
                l.f.inst_result(Op::ImageQueryLevels, l.u32_ty, &[image.0])
            };
            Ok(vec![
                (l.u32_ty, width),
                (l.u32_ty, height),
                (l.u32_ty, depth),
                (l.u32_ty, levels),
            ])
        })?;
        if queried.len() < 4 {
            return Ok(());
        }
        let width = queried[0];
        let height = queried[1];
        let depth = queried[2];
        let levels = queried[3];
        let values = [width, height, depth, levels];
        let Some(Operand::Vector { reg, .. }) = data_operand(inst) else {
            return Err(unsupported_at(at, "an image result"));
        };
        let mut n = 0u8;
        for ch in 0..4u8 {
            if dmask >> ch & 1 == 0 {
                continue;
            }
            if let Some(&x) = values.get(ch as usize) {
                let bits = self.f.bitcast(self.i32_ty, x);
                self.write_vec(inst, Reg::V(reg + n), bits, guard)?;
            }
            n += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn image_lod(
        &mut self,
        inst: &Inst,
        site: Site,
        regs: Vec<u8>,
        shape: ImageShape,
        image: Id,
        dmask: u8,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        if self.x.native.stage != HwStage::Ps {
            return Err(unsupported_at(at, "an image level query outside a pixel shader"));
        }
        self.f.module().capability(Capability::ImageQuery);
        let coords = self.sample_coords(inst, &regs, shape, 0)?;
        let s_binding = self.sampler_binding(site)?;
        let smp_ty = self.f.module().sampler();
        let smp = self.binding_value(s_binding, smp_ty)?;
        let img_ty = self.image_type(shape);
        let si_ty = self.f.module().sampled_image(img_ty);
        let si = self.f.inst_result(Op::SampledImage, si_ty, &[image.0, smp.0]);
        let v2 = self.f.module().vector(self.f32_ty, 2);
        let x = self.guarded(guard, |l| {
            let q = l.f.inst_result(Op::ImageQueryLod, v2, &[si.0, coords.0]);
            Ok(vec![(v2, q)])
        })?;
        let Some(q) = x.first().copied() else {
            return Ok(());
        };
        let Some(Operand::Vector { reg, .. }) = data_operand(inst) else {
            return Err(unsupported_at(at, "an image result"));
        };
        let mut n = 0u8;
        for ch in 0..2u8 {
            if dmask >> ch & 1 == 0 {
                continue;
            }
            let f = self.f.composite_extract(self.f32_ty, q, &[u32::from(ch)]);
            let bits = self.f.bitcast(self.i32_ty, f);
            self.write_vec(inst, Reg::V(reg + n), bits, guard)?;
            n += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn image_atomic(
        &mut self,
        inst: &Inst,
        regs: Vec<u8>,
        shape: ImageShape,
        image: Id,
        dmask: u8,
        op: &str,
        glc: bool,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let op = match op {
            "add" => AtomicOp::Add,
            "sub" => AtomicOp::Sub,
            "and" => AtomicOp::And,
            "or" => AtomicOp::Or,
            "xor" => AtomicOp::Xor,
            "smin" => AtomicOp::Smin,
            "smax" => AtomicOp::Smax,
            "umin" => AtomicOp::Umin,
            "umax" => AtomicOp::Umax,
            "swap" => AtomicOp::Swap,
            "cmpswap" => AtomicOp::Cmpswap,
            _ => return Err(unsupported_at(at, "an image atomic")),
        };
        if dmask != 1 && dmask != 3 {
            return Err(unsupported_at(at, "an image atomic data mask"));
        }
        let coords = self.int_coords(inst, &regs, shape, 0)?;
        let sample = if shape.ms {
            let k = image_spatial(shape) + usize::from(shape.arrayed);
            Some(self.image_word(inst, &regs, k)?)
        } else {
            None
        };
        let Fields::Image { data, .. } = &inst.fields else {
            unreachable!()
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported_at(at, "an image atomic value"));
        };
        let cmpswap = matches!(op, AtomicOp::Cmpswap);
        let values: Vec<Id> = (0..if cmpswap { 2 } else { 1 })
            .map(|k| {
                let v = inst
                    .read(Reg::V(reg + k))
                    .ok_or_else(|| unsupported_at(at, "an image atomic value"))?;
                self.get_i32(v)
            })
            .collect::<Result<_, _>>()?;
        let ptr = self.f.module().pointer(StorageClass::Image, self.u32_ty);
        let sample_id = match sample {
            Some(s) => s,
            None => self.const_i32(0),
        };
        let ptr = self.f.inst_result(
            Op::ImageTexelPointer,
            ptr,
            &[image.0, coords.0, sample_id.0],
        );
        let values: Vec<Id> = values
            .into_iter()
            .map(|v| self.f.bitcast(self.u32_ty, v))
            .collect();
        let scope = self.scope_id();
        let semantics = self.semantics_id(true);
        let old = self.guarded(guard, |l| {
            let r = match op {
                AtomicOp::Add => l.f.inst_result(Op::AtomicIAdd, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Sub => l.f.inst_result(Op::AtomicISub, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::And => l.f.inst_result(Op::AtomicAnd, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Or => l.f.inst_result(Op::AtomicOr, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Xor => l.f.inst_result(Op::AtomicXor, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Smin => l.f.inst_result(Op::AtomicSMin, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Smax => l.f.inst_result(Op::AtomicSMax, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Umin => l.f.inst_result(Op::AtomicUMin, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Umax => l.f.inst_result(Op::AtomicUMax, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Swap => l.f.inst_result(Op::AtomicExchange, l.u32_ty, &[ptr.0, scope.0, semantics.0, values[0].0]),
                AtomicOp::Cmpswap => l.f.inst_result(
                    Op::AtomicCompareExchange,
                    l.u32_ty,
                    &[ptr.0, scope.0, semantics.0, values[0].0, values[1].0],
                ),
            };
            let r = l.f.bitcast(l.i32_ty, r);
            Ok(vec![(l.i32_ty, r)])
        })?;
        if glc && let Some(&r) = old.first() {
            self.write_vec(inst, Reg::V(reg), r, guard)?;
        }
        Ok(())
    }

    /// Writes the channels `dmask` enables of `texel` to the instruction's
    /// result registers, packing two 16-bit channels per dword for d16.
    fn write_channels(
        &mut self,
        inst: &Inst,
        dmask: u8,
        texel: Id,
        component: Component,
        d16: bool,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Some(Operand::Vector { reg, .. }) = data_operand(inst) else {
            return Err(unsupported_at(at, "an image result"));
        };
        if d16 {
            let channels = dmask.count_ones();
            let dwords = channels.div_ceil(2);
            for k in 0..dwords {
                let low = 2 * k;
                let high = low + 1;
                let x = if high < 4 {
                    self.texel_pack(component, texel, low, high)?
                } else {
                    self.texel_channel(component, texel, low)?
                };
                self.write_vec(inst, Reg::V(reg + k as u8), x, guard)?;
            }
            return Ok(());
        }
        let mut n = 0u8;
        for ch in 0..4u32 {
            if dmask >> ch & 1 == 0 {
                continue;
            }
            let x = self.texel_channel(component, texel, ch)?;
            self.write_vec(inst, Reg::V(reg + n), x, guard)?;
            n += 1;
        }
        Ok(())
    }
    // ---- global and scratch memory ----

    fn u64_type(&mut self) -> Id {
        if let Some(t) = self.u64_ty {
            return t;
        }
        self.f.module().capability(Capability::Int64);
        let t = self.f.module().uint(64);
        self.u64_ty = Some(t);
        t
    }

    fn combine64(&mut self, lo: Id, hi: Id) -> Id {
        let u64 = self.u64_type();
        let lo = self.f.u_convert(u64, lo);
        let hi = self.f.u_convert(u64, hi);
        let shift = self.f.module().constant_u64(32);
        let hi = self.f.shl(u64, hi, shift);
        self.f.or(u64, lo, hi)
    }

    fn add64_const(&mut self, value: Id, c: i64) -> Id {
        let u64 = self.u64_type();
        let k = self.f.module().constant_u64(c as u64);
        self.f.iadd(u64, value, k)
    }

    fn physical_u32_ptr(&mut self, address: Id) -> Id {
        if let Some(ptr) = self.physical_ptr {
            return self.f.inst_result(Op::ConvertUToPtr, ptr, &[address.0]);
        }
        let ptr = self.f.module().pointer(StorageClass::PhysicalStorageBuffer, self.u32_ty);
        self.physical_ptr = Some(ptr);
        self.f.inst_result(Op::ConvertUToPtr, ptr, &[address.0])
    }

    fn load_physical_dword(&mut self, address: Id) -> Id {
        let p = self.physical_u32_ptr(address);
        let x = self
            .f
            .load_with(self.u32_ty, p, MemoryAccess::ALIGNED, &[4]);
        self.f.bitcast(self.i32_ty, x)
    }

    fn store_physical_dword(&mut self, address: Id, value: Id) {
        let p = self.physical_u32_ptr(address);
        let v = self.f.bitcast(self.u32_ty, value);
        self.f.store_with(p, v, MemoryAccess::ALIGNED, &[4]);
    }

    /// The 64-bit title address of a `global_*` access: an SGPR pair plus a
    /// VGPR byte offset, or a VGPR pair, plus the signed immediate.
    fn global_address(
        &mut self,
        inst: &Inst,
        addr: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
    ) -> Result<Id, ShaderError> {
        let at = inst.machine.offset;
        let word = |l: &mut Self, reg: Reg| -> Result<Id, ShaderError> {
            let v = inst
                .read(reg)
                .ok_or_else(|| unsupported_at(at, "a global address"))?;
            l.get_i32(v)
        };
        let base = match saddr {
            Some(Operand::Scalar { code, .. }) if code != crate::gfx10::NULL => {
                let lo = word(self, Reg::S(code))?;
                let hi = word(self, Reg::S(code + 1))?;
                let mut a = self.combine64(lo, hi);
                if let Some(Operand::Vector { reg, .. }) = addr {
                    let x = word(self, Reg::V(reg))?;
                    let u64 = self.u64_type();
                    let x = self.f.u_convert(u64, x);
                    a = self.f.iadd(u64, a, x);
                }
                a
            }
            _ => {
                let Some(Operand::Vector { reg, .. }) = addr else {
                    return Err(unsupported_at(at, "a global address"));
                };
                let lo = word(self, Reg::V(reg))?;
                let hi = word(self, Reg::V(reg + 1))?;
                self.combine64(lo, hi)
            }
        };
        Ok(self.add64_const(base, i64::from(offset)))
    }

    fn flat_memory(&mut self, inst: &Inst, _site: Site) -> Result<(), ShaderError> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let at = inst.machine.offset;
        let name = inst.name();
        if name.starts_with("scratch_") {
            return self.scratch_memory(inst);
        }
        if !name.starts_with("global_") {
            return Err(unsupported_at(at, name));
        }
        if *lds {
            return Err(unsupported_at(at, "a global access to LDS"));
        }
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        let address = self.global_address(inst, *addr, *saddr, *offset)?;
        if let Some(op) = name.strip_prefix("global_atomic_") {
            return self.global_atomic(inst, op, address, guard);
        }
        let (load, count) = global_shape(name).ok_or_else(|| unsupported_at(at, name))?;
        if let Some((bits, signed)) = global_narrow(name) {
            if !load {
                let d = data.as_ref().ok_or_else(|| unsupported_at(at, "a global store value"))?;
                let Operand::Vector { reg: dreg, .. } = *d else {
                    return Err(unsupported_at(at, "a global store value"));
                };
                let v = inst
                    .read(Reg::V(dreg))
                    .ok_or_else(|| unsupported_at(at, "a global store value"))?;
                let v = self.get_i32(v)?;
                self.guarded(guard, |l| {
                    l.narrow_global_store(address, v, bits)?;
                    Ok(Vec::new())
                })?;
                return Ok(());
            }
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported_at(at, "a global load result"));
            };
            let values = self.guarded(guard, |l| {
                let x = l.narrow_global_load(address, bits, signed)?;
                Ok(vec![(l.i32_ty, x)])
            })?;
            if let Some(&x) = values.first() {
                self.write_vec(inst, Reg::V(reg), x, guard)?;
            }
            return Ok(());
        }
        if load {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported_at(at, "a global load result"));
            };
            let values = self.guarded(guard, |l| {
                let mut out = Vec::new();
                for k in 0..count {
                    let a = if k == 0 {
                        address
                    } else {
                        l.add64_const(address, 4 * i64::from(k))
                    };
                    let x = l.load_physical_dword(a);
                    out.push((l.i32_ty, x));
                }
                Ok(out)
            })?;
            for (k, x) in values.into_iter().enumerate() {
                self.write_vec(inst, Reg::V(reg + k as u8), x, guard)?;
            }
            return Ok(());
        }
        let d = data.as_ref().ok_or_else(|| unsupported_at(at, "a global store value"))?;
        let Operand::Vector { reg, .. } = *d else {
            return Err(unsupported_at(at, "a global store value"));
        };
        let values: Vec<Id> = (0..count)
            .map(|k| {
                let v = inst
                    .read(Reg::V(reg + k as u8))
                    .ok_or_else(|| unsupported_at(at, "a global store value"))?;
                self.get_i32(v)
            })
            .collect::<Result<_, _>>()?;
        self.guarded(guard, |l| {
            for (k, x) in values.into_iter().enumerate() {
                let a = if k == 0 {
                    address
                } else {
                    l.add64_const(address, 4 * k as i64)
                };
                l.store_physical_dword(a, x);
            }
            Ok(Vec::new())
        })?;
        Ok(())
    }

    fn narrow_global_load(
        &mut self,
        address: Id,
        bits: u32,
        signed: bool,
    ) -> Result<Id, ShaderError> {
        let u64 = self.u64_type();
        let u32_ty = self.u32_ty;
        let three = self.f.module().constant_u64(3);
        let not_three = self.f.module().constant_u64(!3);
        let aligned = self.f.and(u64, address, not_three);
        let low = self.load_physical_dword(aligned);
        let within = {
            let a = self.f.and(u64, address, three);
            self.f.u_convert(u32_ty, a)
        };
        let three32 = self.f.constant_u32(3);
        let shift = self.f.shl(u32_ty, within, three32);
        let low = self.f.bitcast(u32_ty, low);
        let mut x = self.f.shr_u(u32_ty, low, shift);
        if bits == 16 {
            let straddles = self.f.i_equal(within, three32);
            let next = self.add64_const(aligned, 4);
            let high = self.load_physical_dword(next);
            let high = self.f.bitcast(u32_ty, high);
            let eight = self.f.constant_u32(8);
            let high = self.f.shl(u32_ty, high, eight);
            x = self.f.select(u32_ty, straddles, high, x);
        }
        let ones = self.f.constant_u32(if bits == 8 { 0xFF } else { 0xFFFF });
        let x = self.f.and(u32_ty, x, ones);
        let x = self.f.bitcast(self.i32_ty, x);
        if signed {
            let up = self.const_i32(32 - bits);
            let t = self.f.shl(self.i32_ty, x, up);
            Ok(self.f.shr_s(self.i32_ty, t, up))
        } else {
            Ok(x)
        }
    }

    fn narrow_global_store(&mut self, address: Id, value: Id, bits: u32) -> Result<(), ShaderError> {
        let u64 = self.u64_type();
        let u32_ty = self.u32_ty;
        let three = self.f.module().constant_u64(3);
        let within = {
            let a = self.f.and(u64, address, three);
            self.f.u_convert(u32_ty, a)
        };
        let three32 = self.f.constant_u32(3);
        let shift = self.f.shl(u32_ty, within, three32);
        let ones = self.f.constant_u32(if bits == 8 { 0xFF } else { 0xFFFF });
        let mask = self.const_i32(if bits == 8 { 0xFF } else { 0xFFFF });
        let v = self.f.and(self.i32_ty, value, mask);
        let v = self.f.bitcast(u32_ty, v);
        let all = self.f.constant_u32(u32::MAX);
        let clear = self.f.shl(u32_ty, ones, shift);
        let keep = self.f.xor(u32_ty, clear, all);
        let set = self.f.shl(u32_ty, v, shift);
        let not_three = self.f.module().constant_u64(!3);
        let aligned = self.f.and(u64, address, not_three);
        let p = self.physical_u32_ptr(aligned);
        let scope = self.scope_id();
        let sem = self.semantics_id(false);
        self.f.inst_result(Op::AtomicAnd, u32_ty, &[p.0, scope.0, sem.0, keep.0]);
        self.f.inst_result(Op::AtomicOr, u32_ty, &[p.0, scope.0, sem.0, set.0]);
        if bits == 16 {
            let straddles = self.f.i_equal(within, three32);
            self.guarded(Some(straddles), |l| {
                let next = l.add64_const(aligned, 4);
                let p = l.physical_u32_ptr(next);
                let eight = l.f.constant_u32(8);
                let keep_next = l.f.constant_u32(0xFFFF_FF00);
                let set_next = l.f.shr_u(u32_ty, v, eight);
                l.f.inst_result(Op::AtomicAnd, u32_ty, &[p.0, scope.0, sem.0, keep_next.0]);
                l.f.inst_result(Op::AtomicOr, u32_ty, &[p.0, scope.0, sem.0, set_next.0]);
                Ok(Vec::new())
            })?;
        }
        Ok(())
    }

    fn global_atomic(
        &mut self,
        inst: &Inst,
        name: &str,
        address: Id,
        guard: Option<Id>,
    ) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let Some(op) = atomic_op(&format!("global_atomic_{name}")) else {
            return Err(unsupported_at(at, inst.name()));
        };
        let Fields::Flat { data, .. } = &inst.fields else {
            unreachable!()
        };
        let d = data
            .as_ref()
            .ok_or_else(|| unsupported_at(at, "a global atomic value"))?;
        let Operand::Vector { reg, .. } = *d else {
            return Err(unsupported_at(at, "a global atomic value"));
        };
        let cmpswap = matches!(op, AtomicOp::Cmpswap);
        let values: Vec<Id> = (0..if cmpswap { 2 } else { 1 })
            .map(|k| {
                let v = inst
                    .read(Reg::V(reg + k))
                    .ok_or_else(|| unsupported_at(at, "a global atomic value"))?;
                self.get_i32(v)
            })
            .collect::<Result<_, _>>()?;
        let values: Vec<Id> = values
            .into_iter()
            .map(|v| self.f.bitcast(self.u32_ty, v))
            .collect();
        let p = self.physical_u32_ptr(address);
        let scope = self.scope_id();
        let sem = self.semantics_id(false);
        let old = self.guarded(guard, |l| {
            let r = match op {
                AtomicOp::Add => l.f.inst_result(Op::AtomicIAdd, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Sub => l.f.inst_result(Op::AtomicISub, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::And => l.f.inst_result(Op::AtomicAnd, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Or => l.f.inst_result(Op::AtomicOr, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Xor => l.f.inst_result(Op::AtomicXor, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Smin => l.f.inst_result(Op::AtomicSMin, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Smax => l.f.inst_result(Op::AtomicSMax, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Umin => l.f.inst_result(Op::AtomicUMin, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Umax => l.f.inst_result(Op::AtomicUMax, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Swap => l.f.inst_result(Op::AtomicExchange, l.u32_ty, &[p.0, scope.0, sem.0, values[0].0]),
                AtomicOp::Cmpswap => l.f.inst_result(
                    Op::AtomicCompareExchange,
                    l.u32_ty,
                    &[p.0, scope.0, sem.0, values[0].0, values[1].0],
                ),
            };
            let r = l.f.bitcast(l.i32_ty, r);
            Ok(vec![(l.i32_ty, r)])
        })?;
        if let Some(&r) = old.first() {
            self.write_vec(inst, Reg::V(reg), r, guard)?;
        }
        Ok(())
    }

    fn scratch_memory(&mut self, inst: &Inst) -> Result<(), ShaderError> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let at = inst.machine.offset;
        let name = inst.name();
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        // `saddr` is the wave's scratch base, not a per-invocation offset:
        // Private storage is already per invocation, so only the VGPR byte
        // offset and the immediate count.
        let _ = saddr;
        let byte = match *addr {
            Some(Operand::Vector { reg, .. }) => {
                let v = inst
                    .read(Reg::V(reg))
                    .ok_or_else(|| unsupported_at(at, "a scratch address"))?;
                self.get_i32(v)?
            }
            _ => self.const_i32(0),
        };
        let mut byte = byte;
        if *offset != 0 {
            let k = self.const_i32(*offset as u32);
            byte = self.f.iadd(self.i32_ty, byte, k);
        }
        let first = self.byte_index(byte);
        let var = self.scratch_var();
        let ptr_ty = self.f.module().pointer(StorageClass::Private, self.u32_ty);
        if let Some((bits, signed, high)) = narrow_width(name) {
            if high {
                return Err(unsupported_at(at, name));
            }
            if name.starts_with("scratch_store") {
                let d = data
                    .as_ref()
                    .ok_or_else(|| unsupported_at(at, "a scratch store value"))?;
                let Operand::Vector { reg, .. } = *d else {
                    return Err(unsupported_at(at, "a scratch store value"));
                };
                let v = inst
                    .read(Reg::V(reg))
                    .ok_or_else(|| unsupported_at(at, "a scratch store value"))?;
                let v = self.get_i32(v)?;
                let three = self.const_i32(3);
                let not_three = self.const_i32(!3);
                let within = self.f.and(self.i32_ty, byte, three);
                let aligned_byte = self.f.and(self.i32_ty, byte, not_three);
                let aligned = self.byte_index(aligned_byte);
                let shift = self.f.shl(self.i32_ty, within, three);
                let ones = self.const_i32(if bits == 8 { 0xFF } else { 0xFFFF });
                let v = self.f.and(self.i32_ty, v, ones);
                let all = self.const_i32(u32::MAX);
                let clear = self.f.shl(self.i32_ty, ones, shift);
                let keep = self.f.xor(self.i32_ty, clear, all);
                let set = self.f.shl(self.i32_ty, v, shift);
                self.guarded(guard, |l| {
                    let p = l.f.access_chain(ptr_ty, var, &[aligned]);
                    let old = l.load_dword(p);
                    let x = l.f.and(l.i32_ty, old, keep);
                    let x = l.f.or(l.i32_ty, x, set);
                    l.store_dword(p, x);
                    Ok(Vec::new())
                })?;
                return Ok(());
            }
            let values = self.guarded(guard, |l| {
                let three = l.const_i32(3);
                let not_three = l.const_i32(!3);
                let within = l.f.and(l.i32_ty, byte, three);
                let aligned_byte = l.f.and(l.i32_ty, byte, not_three);
                let aligned = l.byte_index(aligned_byte);
                let p = l.f.access_chain(ptr_ty, var, &[aligned]);
                let low = l.load_dword(p);
                let shift = l.f.shl(l.i32_ty, within, three);
                let mut x = l.f.shr_u(l.i32_ty, low, shift);
                let ones = l.const_i32(if bits == 8 { 0xFF } else { 0xFFFF });
                x = l.f.and(l.i32_ty, x, ones);
                if signed {
                    let up = l.const_i32(32 - bits);
                    let t = l.f.shl(l.i32_ty, x, up);
                    x = l.f.shr_s(l.i32_ty, t, up);
                }
                Ok(vec![(l.i32_ty, x)])
            })?;
            if let (Some(&x), Some(Operand::Vector { reg, .. })) = (values.first(), *dst) {
                self.write_vec(inst, Reg::V(reg), x, guard)?;
            }
            return Ok(());
        }
        let (load, count) = scratch_shape(name).ok_or_else(|| unsupported_at(at, name))?;
        if load {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported_at(at, "a scratch load result"));
            };
            let values = self.guarded(guard, |l| {
                let mut out = Vec::new();
                for k in 0..count {
                    let idx = if k == 0 {
                        first
                    } else {
                        let k = l.const_i32(k as u32);
                        l.f.iadd(l.i32_ty, first, k)
                    };
                    let p = l.f.access_chain(ptr_ty, var, &[idx]);
                    let x = l.load_dword(p);
                    out.push((l.i32_ty, x));
                }
                Ok(out)
            })?;
            for (k, x) in values.into_iter().enumerate() {
                self.write_vec(inst, Reg::V(reg + k as u8), x, guard)?;
            }
            return Ok(());
        }
        let d = data
            .as_ref()
            .ok_or_else(|| unsupported_at(at, "a scratch store value"))?;
        let Operand::Vector { reg, .. } = *d else {
            return Err(unsupported_at(at, "a scratch store value"));
        };
        let values: Vec<Id> = (0..count)
            .map(|k| {
                let v = inst
                    .read(Reg::V(reg + k as u8))
                    .ok_or_else(|| unsupported_at(at, "a scratch store value"))?;
                self.get_i32(v)
            })
            .collect::<Result<_, _>>()?;
        self.guarded(guard, |l| {
            for (k, x) in values.into_iter().enumerate() {
                let idx = if k == 0 {
                    first
                } else {
                    let k = l.const_i32(k as u32);
                    l.f.iadd(l.i32_ty, first, k)
                };
                let p = l.f.access_chain(ptr_ty, var, &[idx]);
                l.store_dword(p, x);
            }
            Ok(Vec::new())
        })?;
        Ok(())
    }

    // ---- interpolation ----

    /// The attribute variable a fetch reads, declared (and decorated) if the
    /// interpolation raising did not name it.
    fn attribute_var(&mut self, attribute: Attribute, flat: bool) -> Id {
        let key = InputKey::Attribute(attribute.row);
        if let Some(&var) = self.input_vars.get(&key) {
            return var;
        }
        let var = self.declare_attribute(attribute);
        if flat {
            self.f.module().decorate(var, Decorate::Flat);
        }
        self.input_vars.insert(key, var);
        self.push_interface(var);
        var
    }

    /// `v_interp_*`: fetch the declared input at the location the raising
    /// resolved. Vulkan does the interpolation the console's barycentrics
    /// express, so the value the program computed is not read.
    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), ShaderError> {
        let at = inst.machine.offset;
        let name = inst.name();
        let (dst, _src) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err(unsupported_at(at, "interpolation operand modifiers"));
                }
                (v.dst.ok_or_else(|| unsupported_at(at, "an interpolation"))?, v.src.get(1).copied())
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err(unsupported_at(at, "an interpolation"));
        };
        let Some(interp) = self
            .x
            .io
            .interps
            .iter()
            .find(|(s, _)| *s == site)
            .map(|(_, i)| i.clone())
        else {
            // A p1 half the paired p2 replaces: its value is never read.
            if self.x.io.interps.iter().any(|(_, i)| {
                matches!(i, Interp::Interpolated { first, .. } if first.contains(&site))
            }) {
                let zero = self.const_i32(0);
                return self.write_vec(inst, Reg::V(reg), zero, None);
            }
            return Err(unsupported_at(at, "the first half of an interpolation"));
        };
        let (attribute, flat) = match &interp {
            Interp::Interpolated { attribute, .. } => (*attribute, false),
            Interp::Vertex {
                attribute,
                vertex: 2,
            } => (*attribute, true),
            Interp::Vertex { .. } => {
                return Err(unsupported_at(at, "a non-provoking vertex interpolation"));
            }
            Interp::Weighted { .. } => {
                return Err(unsupported_at(
                    at,
                    "an interpolation with computed barycentrics",
                ));
            }
        };
        // A packed 16-bit input signature is a different host input type;
        // the direct load would need `PerVertexKHR`/f16 locations.
        if attribute.high {
            return Err(unsupported_at(at, "a packed 16-bit interpolation half"));
        }
        if let StageIo::Ps { inputs, .. } = &self.x.native.io
            && inputs
                .iter()
                .any(|i| i.row == attribute.row && (i.fp16 || i.pack2))
        {
            return Err(unsupported_at(at, "an interpolation of a 16-bit input"));
        }
        // One location cannot be both flat and smoothly interpolated in
        // Vulkan; refuse the attribute when the program asks for both.
        if flat
            && self.x.io.interps.iter().any(|(_, i)| match i {
                Interp::Interpolated { attribute: a, .. } => a.row == attribute.row,
                _ => false,
            })
        {
            return Err(unsupported_at(
                at,
                "an attribute read both flat and interpolated",
            ));
        }
        let var = self.attribute_var(attribute, flat);
        let v = self.f.load(self.v4_ty, var);
        let ch = u32::from(attribute.channel);
        let x = self.f.composite_extract(self.f32_ty, v, &[ch]);
        let f16 = name.ends_with("_f16");
        let bits = if f16 {
            if flat {
                // The flat dword holds both 16-bit halves of the channel.
                let low = 2 * ch;
                self.texel_pack(Component::Float, v, low, low + 1)?
            } else {
                let (h, v2h) = self.f16_types();
                let h = self.f.f_convert(h, x);
                let zero_f = self.f.constant_f32(0.0);
                let zero = self.f.f_convert(h, zero_f);
                let pair = self.f.composite_construct(v2h, &[h, zero]);
                let u = self.f.bitcast(self.u32_ty, pair);
                self.f.bitcast(self.i32_ty, u)
            }
        } else {
            self.f.bitcast(self.i32_ty, x)
        };
        self.write_vec(inst, Reg::V(reg), bits, None)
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
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Buffer { .. } => self.buffer(inst, (b, i)),
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                Err(unsupported_at(inst.machine.offset, name))
            }
            Fields::Image { .. } => self.image(inst, (b, i)),
            Fields::Flat { .. } => self.flat_memory(inst, (b, i)),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            Fields::Ds { .. } => Err(unsupported_at(inst.machine.offset, name)),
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
        let bits = self.sdwa_result(inst, bits)?;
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
        // On an SDWA instruction those bits are its destination fields, not
        // float modifiers.
        if (v.omod != 0 || v.clamp) && v.sdwa.is_none() {
            return Err(unsupported_at(
                inst.machine.offset,
                "integer output modifiers",
            ));
        }
        let x = self.sdwa_result(inst, x)?;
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
            return Err(unsupported_at(at, "a DPP cross-lane instruction"));
        }
        if let Some(rest) = name
            .strip_prefix("v_cmp_")
            .or_else(|| name.strip_prefix("v_cmpx_"))
        {
            return self.compare(inst, rest);
        }
        let guard = self.guard(self.cur_ir, self.cur_inst)?;
        if v.opsel != 0 {
            return Err(unsupported_at(at, "an operand-select instruction"));
        }
        let src = |l: &mut Self, k: usize| -> Result<Id, ShaderError> { l.raw_source(inst, k) };
        if matches!(
            name,
            "v_lshl_add_u32"
                | "v_lshl_or_b32"
                | "v_add_lshl_u32"
                | "v_and_or_b32"
                | "v_or3_b32"
                | "v_xad_u32"
                | "v_add3_u32"
                | "v_xor3_b32"
        ) {
            if v.abs != 0 || v.neg != 0 {
                return Err(unsupported_at(at, name));
            }
            let (a, b, d) = (src(self, 0)?, src(self, 1)?, src(self, 2)?);
            let k31 = self.const_i32(31);
            let x = match name {
                // D = (S0 << (S1 & 31)) + S2 (and the `or` twin).
                "v_lshl_add_u32" | "v_lshl_or_b32" => {
                    let shift = self.f.and(self.i32_ty, b, k31);
                    let t = self.f.shl(self.i32_ty, a, shift);
                    if name == "v_lshl_add_u32" {
                        self.f.iadd(self.i32_ty, t, d)
                    } else {
                        self.f.or(self.i32_ty, t, d)
                    }
                }
                // D = (S0 + S1) << (S2 & 31).
                "v_add_lshl_u32" => {
                    let t = self.f.iadd(self.i32_ty, a, b);
                    let shift = self.f.and(self.i32_ty, d, k31);
                    self.f.shl(self.i32_ty, t, shift)
                }
                _ => {
                    let ty = self.i32_ty;
                    let first = match name {
                        "v_and_or_b32" => self.f.and(ty, a, b),
                        "v_or3_b32" => self.f.or(ty, a, b),
                        "v_xad_u32" => self.f.xor(ty, a, b),
                        "v_add3_u32" => self.f.iadd(ty, a, b),
                        _ => self.f.xor(ty, a, b),
                    };
                    match name {
                        "v_and_or_b32" | "v_or3_b32" => self.f.or(ty, first, d),
                        "v_xad_u32" | "v_add3_u32" => self.f.iadd(ty, first, d),
                        _ => self.f.xor(ty, first, d),
                    }
                }
            };
            return self.write_int(inst, x, guard);
        }
        if name == "v_readfirstlane_b32" {
            if !approx_lanes() {
                return Err(unsupported_at(at, name));
            }
            let a = src(self, 0)?;
            self.f
                .module()
                .capability(Capability::GroupNonUniformBallot);
            let scope = self.f.constant_u32(Scope::Subgroup as u32);
            // The first active host invocation's value, broadcast to the
            // wave (see `approx_lanes` for the console difference).
            let x = self.f.raw_result(
                Op::GroupNonUniformBroadcastFirst as u32,
                self.i32_ty,
                &[scope.0, a.0],
            );
            return self.write_int(inst, x, guard);
        }
        if let Some((op, _signed)) = integer_op(name) {
            // GFX10's ABS/NEG modifier bits are meaningful on floating
            // instructions only: the integer opcodes ignore them, and the
            // compiler leaves them set, so they do not refuse the shader.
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
            "v_med3_f32" => {
                // D = max(min(S0, S1), min(max(S0, S1), S2)).
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let lo = self.float_max_min(false, a, b);
                let hi = self.float_max_min(true, a, b);
                let t = self.float_max_min(false, hi, c);
                let x = self.float_max_min(true, lo, t);
                self.write_float(inst, x, guard)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = self.fsrc(inst, 0)?;
                let one = self.f.constant_f32(1.0);
                let x = self.f.fdiv(self.f32_ty, one, a);
                self.write_float(inst, x, guard)
            }
            "v_sqrt_f32" | "v_rsq_f32" | "v_rndne_f32" | "v_floor_f32" | "v_ceil_f32"
            | "v_trunc_f32" | "v_fract_f32" | "v_sin_f32" | "v_cos_f32" | "v_exp_f32"
            | "v_log_f32" => {
                let a = self.fsrc(inst, 0)?;
                let set = self.glsl()?;
                let op = match name {
                    "v_sqrt_f32" => GLSL_SQRT,
                    "v_rsq_f32" => GLSL_INVERSE_SQRT,
                    "v_rndne_f32" => GLSL_ROUND_EVEN,
                    "v_floor_f32" => GLSL_FLOOR,
                    "v_ceil_f32" => GLSL_CEIL,
                    "v_trunc_f32" => GLSL_TRUNC,
                    "v_sin_f32" => GLSL_SIN,
                    "v_cos_f32" => GLSL_COS,
                    // AMD's `v_exp_f32`/`v_log_f32` are base two.
                    "v_exp_f32" => GLSL_EXP2,
                    "v_log_f32" => GLSL_LOG2,
                    _ => GLSL_FRACT,
                };
                let x = self.f.ext_inst(self.f32_ty, set, op, &[a]);
                self.write_float(inst, x, guard)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_i32_f32" | "v_cvt_u32_f32"
            | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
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
                        let bits = self.raw_source(inst, 0)?;
                        self.f.convert_s_to_f(self.f32_ty, bits)
                    }
                    "v_cvt_f32_u32" => {
                        let bits = self.raw_source(inst, 0)?;
                        self.f.convert_u_to_f(self.f32_ty, bits)
                    }
                    "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2"
                    | "v_cvt_f32_ubyte3" => {
                        // D = (float)((S0 >> (8 * n)) & 0xff)
                        let bits = self.raw_source(inst, 0)?;
                        let shift = match name {
                            "v_cvt_f32_ubyte1" => 8,
                            "v_cvt_f32_ubyte2" => 16,
                            "v_cvt_f32_ubyte3" => 24,
                            _ => 0,
                        };
                        let byte = if shift == 0 {
                            let mask = self.const_i32(0xff);
                            self.f.and(self.i32_ty, bits, mask)
                        } else {
                            let k = self.const_i32(shift);
                            let shifted = self.f.shr_u(self.i32_ty, bits, k);
                            let mask = self.const_i32(0xff);
                            self.f.and(self.i32_ty, shifted, mask)
                        };
                        self.f.convert_u_to_f(self.f32_ty, byte)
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
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (src(self, 0)?, src(self, 1)?);
                let x = if name == "v_mul_hi_i32" {
                    self.mul_hi_i32(a, b)
                } else {
                    self.mul_hi_u32(a, b)
                };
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

    /// The high 32 bits of a signed 32x32 multiply: the unsigned high minus
    /// one whole factor for each negative side.
    fn mul_hi_i32(&mut self, a: Id, b: Id) -> Id {
        let high = self.mul_hi_u32(a, b);
        let ty = self.i32_ty;
        let zero = self.const_i32(0);
        let a_neg = self.f.s_less_than(a, zero);
        let b_neg = self.f.s_less_than(b, zero);
        let corr_a = self.f.select(ty, a_neg, b, zero);
        let corr_b = self.f.select(ty, b_neg, a, zero);
        let corr = self.f.iadd(ty, corr_a, corr_b);
        self.f.isub(ty, high, corr)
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
                let a = self.raw_source(inst, 0)?;
                let b = self.raw_source(inst, 1)?;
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
        if matches!(name, "s_setreg_b32" | "s_setreg_imm32_b32") {
            // A write to a hardware register: the float MODE's round,
            // denormal and clamp bits, or a scratch base. The IR does not
            // carry hardware state (the emitter never models the round mode
            // of 16-bit results either), so the write is accepted as the
            // mode the emitter already assumes rather than failing the
            // whole shader.
            return Ok(());
        }
        if name == "s_swappc_b64" && approx_fetch() {
            // The console's vertex-fetch call: its results are supplied as
            // the program's inputs, so with the bring-up switch the call
            // itself emits nothing.
            return Ok(());
        }
        if matches!(
            name,
            "s_getreg_b32" | "s_setpc_b64" | "s_swappc_b64" | "s_version"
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
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let x = if name == "s_mul_hi_i32" {
                    self.mul_hi_i32(a, b)
                } else {
                    self.mul_hi_u32(a, b)
                };
                (x, None)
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
