//! Lowering whole IR programs: the hand-assembled GFX10 fixtures below go
//! through [`crate::ir::build`] (so their SSA is the real builder's),
//! [`crate::structure`] and [`crate::io`], then through [`super::lower`].
//! Every module is validated by `spirv-val` when it is on PATH.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::spirv::{MAGIC, Module};
use crate::{io, ir, structure};

const S_ENDPGM: u16 = 0x001;

/// A GFX10 assembler for the fixture instructions.
struct Asm {
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str)>,
}

impl Asm {
    fn new() -> Self {
        Asm {
            words: Vec::new(),
            labels: HashMap::new(),
            fixups: Vec::new(),
        }
    }

    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
    }

    fn word(&mut self, w: u32) {
        self.words.push(w);
    }

    /// A VOP1 instruction (a literal source is `0xFF` plus a second word).
    fn vop1(&mut self, op: u16, dst: u8, src0: u32, literal: Option<u32>) {
        self.word(0x7E00_0000 | u32::from(dst) << 17 | u32::from(op) << 9 | (src0 & 0x1FF));
        if let Some(lit) = literal {
            self.word(lit);
        }
    }

    /// A VOP2 instruction (`src1` is a VGPR number, `src0` a 9-bit source).
    fn vop2(&mut self, op: u16, dst: u8, src1: u8, src0: u32, literal: Option<u32>) {
        self.word(
            u32::from(op) << 25 | u32::from(dst) << 17 | u32::from(src1) << 9 | (src0 & 0x1FF),
        );
        if let Some(lit) = literal {
            self.word(lit);
        }
    }

    /// A VOPC compare (its destination is VCC or EXEC).
    fn vopc(&mut self, op: u16, src1: u8, src0: u32, literal: Option<u32>) {
        self.word(0x7C00_0000 | u32::from(op & 0xFF) << 17 | u32::from(src1) << 9 | (src0 & 0x1FF));
        if let Some(lit) = literal {
            self.word(lit);
        }
    }

    /// A VOP3 instruction.
    fn vop3(&mut self, op: u16, dst: u8, s0: u32, s1: u32, s2: u32) {
        self.word(0x35 << 26 | u32::from(op & 0x3FF) << 16 | u32::from(dst));
        self.word((s2 & 0x1FF) << 18 | (s1 & 0x1FF) << 9 | (s0 & 0x1FF));
    }

    /// A SOP1 instruction (`s_mov_b32`, `s_not_b32`, ...).
    fn sop1(&mut self, op: u16, dst: u8, src0: u32) {
        self.word(0xBE80_0000 | u32::from(dst) << 16 | u32::from(op) << 8 | (src0 & 0xFF));
    }

    /// A SOP2 instruction.
    fn sop2(&mut self, op: u16, dst: u8, src0: u32, src1: u32) {
        self.word(
            0x8000_0000
                | u32::from(op) << 23
                | u32::from(dst) << 16
                | (src1 & 0xFF) << 8
                | (src0 & 0xFF),
        );
    }

    /// A SOPC compare, setting SCC.
    fn sopc(&mut self, op: u16, src0: u32, src1: u32) {
        self.word(0xBF00_0000 | u32::from(op) << 16 | (src1 & 0xFF) << 8 | (src0 & 0xFF));
    }

    /// A SOPP instruction with no target.
    fn sopp(&mut self, op: u16, imm: i16) {
        self.word(0xBF80_0000 | u32::from(op) << 16 | u32::from(imm as u16));
    }

    /// A SOPP branch to a label (relative to the next instruction).
    fn branch(&mut self, op: u16, label: &'static str) {
        let at = self.words.len();
        self.word(0xBF80_0000 | u32::from(op) << 16);
        self.fixups.push((at, label));
    }

    /// An `exp` to `target`, one source VGPR per enabled channel.
    fn exp(&mut self, target: u8, src: [Option<u8>; 4]) {
        let enables = u32::from(src[0].is_some())
            | u32::from(src[1].is_some()) << 1
            | u32::from(src[2].is_some()) << 2
            | u32::from(src[3].is_some()) << 3;
        self.word(0xF800_0000 | u32::from(target) << 4 | enables | 1 << 11);
        let mut w = 0u32;
        for (i, s) in src.iter().enumerate() {
            if let Some(reg) = s {
                w |= u32::from(*reg) << (8 * i);
            }
        }
        self.word(w);
    }

    fn finish(mut self) -> Vec<u8> {
        for (at, label) in &self.fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("no label {label}"));
            let rel = target as i64 - (*at as i64 + 1);
            let imm = i16::try_from(rel).expect("branch in range");
            self.words[*at] |= u32::from(imm as u16);
        }
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

fn native(code: Vec<u8>, stage: HwStage) -> NativeProgram {
    let io = match stage {
        HwStage::Ps => StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        HwStage::Cs => StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 7 << 1,
            threads: [64, 1, 1],
        }),
        _ => StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
    };
    NativeProgram {
        stage,
        wave64: false,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io,
        code,
    }
}

/// Lowers the assembled code, after the real IR and structure passes.
fn lower_code(code: Vec<u8>, stage: HwStage) -> Result<Module, ShaderError> {
    let native = native(code, stage);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
    })
}

fn validate_with_spirv_val(module: &Module) {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "larp-spirv-lower-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, module.to_bytes()).expect("write the module");
    let out = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.1")
        .arg(&path)
        .output();
    if std::env::var_os("LARP_SPIRV_KEEP").is_some() {
        eprintln!("kept {}", path.display());
    } else {
        let _ = std::fs::remove_file(&path);
    }
    match out {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val rejected the module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("spirv-val is not on PATH: structural checks only");
        }
        Err(e) => panic!("could not run spirv-val: {e}"),
    }
}

/// `v_mov_b32 vN, <f32>`.
fn float_const(a: &mut Asm, dst: u8, value: f32) {
    a.vop1(0x001, dst, 0xFF, Some(value.to_bits()));
}

/// The triangle of `larp-vk`'s test, computed without a table: the positions
/// are selected from the vertex index. It also feeds integer and/xor/or,
/// add/sub, a shift, a conversion, a reciprocal and float add/sub/mul into
/// the w component, so a correct rendered triangle depends on all of them.
fn triangle_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    // s0 = 0, s3 = 1, s4 = 2.
    a.sop1(0x003, 0, 128);
    a.sop1(0x003, 3, 129);
    a.sop1(0x003, 4, 130);
    // x: index 0 -> -0.8, 1 -> 0.8, 2 -> 0.0.
    float_const(&mut a, 1, 0.0);
    float_const(&mut a, 2, -0.8);
    a.vopc(0x0C2, 1, 256, None); // v_cmp_eq_u32 vcc, v0, v1 (0)
    a.vop2(0x001, 3, 2, 257, None); // v_cndmask_b32 v3, v1, v2, vcc
    a.vop1(0x001, 14, 3, None); // v_mov_b32 v14, s3 (1)
    a.vopc(0x0C2, 14, 256, None); // v_cmp_eq_u32 vcc, v0, v14
    float_const(&mut a, 4, 0.8);
    a.vop2(0x001, 3, 4, 259, None); // v_cndmask_b32 v3, v3, v4, vcc
    a.vop1(0x001, 15, 4, None); // v_mov_b32 v15, s4 (2)
    a.vopc(0x0C2, 15, 256, None); // v_cmp_eq_u32 vcc, v0, v15
    // y: index 2 -> 0.8, else -0.8.
    float_const(&mut a, 5, -0.8);
    float_const(&mut a, 6, 0.8);
    a.vop2(0x001, 7, 6, 261, None); // v_cndmask_b32 v7, v5, v6, vcc

    // Integer and bit arithmetic feeding w:
    // v8 = (v0 & 3) ^ 0 | 0; v9 = (v8 + v0) - v0; v9 = v8 << 0
    a.sop1(0x003, 5, 131); // s5 = 3
    a.vop1(0x001, 16, 5, None); // v_mov_b32 v16, s5
    a.vop2(0x01B, 8, 16, 256, None); // v_and_b32 v8, v0, v16
    float_const(&mut a, 17, 0.0);
    a.vop2(0x01D, 8, 17, 264, None); // v_xor_b32 v8, v8, v17
    a.vop2(0x01C, 8, 17, 264, None); // v_or_b32 v8, v8, v17
    a.vop2(0x025, 9, 0, 264, None); // v_add_nc_u32 v9, v8, v0
    a.vop2(0x026, 9, 0, 265, None); // v_sub_nc_u32 v9, v9, v0
    a.vop2(0x01A, 9, 9, 273, None); // v_lshlrev_b32 v9, v9, v17 (shift 0)
    a.vop1(0x006, 10, 265, None); // v_cvt_f32_u32 v10, v9
    a.vop1(0x02A, 11, 0xFF, Some(4.0f32.to_bits())); // v_rcp_f32 v11, 4.0
    a.vop2(0x008, 11, 11, 266, None); // v_mul_f32 v11, v11, v10
    a.vop2(0x004, 11, 11, 267, None); // v_sub_f32 v11, v11, v11
    float_const(&mut a, 13, 1.0);
    a.vop2(0x003, 12, 13, 267, None); // v_add_f32 v12, v11, 1.0
    // w also checks the integer chain: v9 must equal the vertex index.
    a.vopc(0x0C2, 0, 265, None); // v_cmp_eq_u32 vcc, v9, v0
    float_const(&mut a, 18, 10.0);
    float_const(&mut a, 19, 0.0);
    a.vop2(0x001, 19, 19, 274, None); // v_cndmask_b32 v19, v18, v19, vcc
    a.vop2(0x003, 12, 19, 268, None); // v_add_f32 v12, v12, v19
    a.exp(12, [Some(3), Some(7), Some(1), Some(12)]); // pos0
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_the_triangle_vertex_shader() {
    let module = lower_code(triangle_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
    assert_eq!(module.assemble()[0], MAGIC);
}

/// A pixel shader writing opaque green to color 0, without inputs.
fn green_fragment() -> Vec<u8> {
    let mut a = Asm::new();
    float_const(&mut a, 0, 0.0);
    float_const(&mut a, 1, 1.0);
    float_const(&mut a, 2, 0.0);
    float_const(&mut a, 3, 1.0);
    a.exp(0, [Some(0), Some(1), Some(2), Some(3)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_a_fragment_colour_export() {
    let module = lower_code(green_fragment(), HwStage::Ps).expect("lower");
    validate_with_spirv_val(&module);
}

/// A loop counting to three, then a uniform selection between an offset of
/// zero and 4.0. Only a correct loop and phi selection render the same
/// triangle as the test above.
fn loop_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.sop1(0x003, 0, 128); // s0 = 0 (counter)
    a.sop1(0x003, 1, 131); // s1 = 3 (limit)
    a.sop1(0x003, 2, 129); // s2 = 1 (step)
    a.sop1(0x003, 3, 129); // s3 = 1
    a.sop1(0x003, 4, 130); // s4 = 2
    a.label("loop");
    a.sopc(0x00A, 0, 1); // s_cmp_lt_u32 s0, s1
    a.branch(0x004, "done"); // s_cbranch_scc0 done
    a.sop2(0x000, 0, 0, 2); // s_add_u32 s0, s0, s2
    a.branch(0x002, "loop");
    a.label("done");
    // x/y of the triangle by index.
    float_const(&mut a, 1, 0.0);
    float_const(&mut a, 2, -0.8);
    a.vopc(0x0C2, 1, 256, None); // v_cmp_eq_u32 vcc, v0, v1 (0)
    a.vop2(0x001, 3, 2, 257, None); // v3 = m0 ? -0.8 : 0
    a.vop1(0x001, 14, 3, None); // v14 = s3 (1)
    a.vopc(0x0C2, 14, 256, None); // v_cmp_eq_u32 vcc, v0, v14
    float_const(&mut a, 4, 0.8);
    a.vop2(0x001, 3, 4, 259, None); // v3 = m1 ? 0.8 : v3 (x)
    a.vop1(0x001, 15, 4, None); // v15 = s4 (2)
    a.vopc(0x0C2, 15, 256, None); // v_cmp_eq_u32 vcc, v0, v15
    float_const(&mut a, 5, -0.8);
    float_const(&mut a, 6, 0.8);
    a.vop2(0x001, 7, 6, 261, None); // v7 = m2 ? 0.8 : -0.8 (y)
    // The loop's count: s0 == 3 selects an offset of 0.0, else 4.0.
    a.sopc(0x006, 0, 1); // s_cmp_eq_u32 s0, s1
    a.branch(0x004, "skip"); // s_cbranch_scc0 skip
    a.sop1(0x003, 6, 128); // s6 = 0 (0.0 bits)
    a.branch(0x002, "join");
    a.label("skip");
    a.sop1(0x003, 6, 246); // s6 = 4.0 bits (inline float constant)
    a.label("join");
    a.vop1(0x001, 8, 6, None); // v_mov_b32 v8, s6
    a.vop2(0x003, 3, 8, 259, None); // v_add_f32 v3, v3, v8
    a.vop2(0x003, 7, 8, 263, None); // v_add_f32 v7, v7, v8
    float_const(&mut a, 9, 0.0);
    float_const(&mut a, 10, 1.0);
    a.exp(12, [Some(3), Some(7), Some(9), Some(10)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_a_loop_and_a_selection_with_phis() {
    let module = lower_code(loop_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
}

/// The same triangle, but position channels x/y and z/w are written by two
/// separate exports. The lowering stages the four channels in a Function
/// variable, so the second export keeps the first one's values.
fn split_export_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.sop1(0x003, 3, 129); // s3 = 1
    a.sop1(0x003, 4, 130); // s4 = 2
    float_const(&mut a, 1, 0.0);
    float_const(&mut a, 2, -0.8);
    a.vopc(0x0C2, 1, 256, None); // v0 == 0
    a.vop2(0x001, 3, 2, 257, None);
    a.vop1(0x001, 14, 3, None); // v14 = s3
    a.vopc(0x0C2, 14, 256, None);
    float_const(&mut a, 4, 0.8);
    a.vop2(0x001, 3, 4, 259, None);
    a.vop1(0x001, 15, 4, None); // v15 = s4
    a.vopc(0x0C2, 15, 256, None);
    float_const(&mut a, 5, -0.8);
    float_const(&mut a, 6, 0.8);
    a.vop2(0x001, 7, 6, 261, None);
    float_const(&mut a, 8, 0.0);
    float_const(&mut a, 9, 1.0);
    // x, y first, then z, w: the staged vector accumulates.
    a.exp(12, [Some(3), Some(7), None, None]);
    a.exp(12, [None, None, Some(8), Some(9)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn stages_channels_written_by_separate_exports() {
    let module = lower_code(split_export_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
}

/// A vertex shader reading attribute row 0 channel 0 (Location 0) and
/// exporting it as x.
fn attribute_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.vop1(0x001, 1, 256 + 4, None); // v_mov_b32 v1, v4 (the attribute)
    float_const(&mut a, 2, -0.8);
    float_const(&mut a, 3, 0.8);
    float_const(&mut a, 4, 0.0);
    float_const(&mut a, 5, 1.0);
    a.exp(12, [Some(1), Some(2), Some(4), Some(5)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_a_vertex_attribute_input() {
    let mut native = native(attribute_vertex(), HwStage::Vs);
    native.io = StageIo::Vs {
        inputs: vec![crate::native::VsInput {
            usage: crate::native::Usage::Generic,
            row: 0,
            mask: 1,
            vgpr: 4,
        }],
        outputs: Vec::new(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let module = super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
    })
    .expect("lower");
    validate_with_spirv_val(&module);
}

/// A compute program: no exports, arithmetic on the thread id, `s_endpgm`.
fn compute_shader() -> Vec<u8> {
    let mut a = Asm::new();
    a.vop2(0x025, 1, 0, 256, None); // v_add_nc_u32 v1, v0, v0
    a.vop2(0x01B, 2, 1, 256, None); // v_and_b32 v2, v1, v0
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn interpolated_inputs_carry_their_decorations() {
    let native = native(green_fragment(), HwStage::Ps);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let mut io = io::raise(&p, &native).expect("io::raise");
    io.interps.push((
        (0, 0),
        Interp::Interpolated {
            attribute: Attribute {
                usage: crate::native::Usage::Generic,
                row: 3,
                channel: 0,
                high: false,
            },
            barycentric: Barycentric::LinearCentroid,
            first: Vec::new(),
        },
    ));
    let module = super::lower(&super::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
    })
    .expect("lower");
    validate_with_spirv_val(&module);

    // Decoration codes: 13 NoPerspective, 16 Centroid, 30 Location.
    let words = module.assemble();
    let mut decorations: HashMap<u32, Vec<(u32, Vec<u32>)>> = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 71 {
            decorations
                .entry(words[at + 1])
                .or_default()
                .push((words[at + 2], words[at + 3..at + count].to_vec()));
        }
        at += count;
    }
    assert!(
        decorations.values().any(|d| {
            d.iter().any(|(c, _)| *c == 13)
                && d.iter().any(|(c, _)| *c == 16)
                && d.iter().any(|(c, o)| *c == 30 && o.first() == Some(&3))
        }),
        "a NoPerspective + Centroid input at Location 3: {decorations:?}"
    );
}

#[test]
fn lowers_a_compute_entry_point() {
    let module = lower_code(compute_shader(), HwStage::Cs).expect("lower");
    validate_with_spirv_val(&module);
    let words = module.assemble();
    let mut at = 5;
    let mut local_size = false;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 16 // OpExecutionMode
            && words[at + 2] == 17
            && &words[at + 3..at + 6] == [64, 1, 1]
        {
            local_size = true;
        }
        at += count;
    }
    assert!(local_size, "LocalSize 64,1,1");
}

/// A loop whose header's two arms are the body (a latch) and a block that
/// leaves the loop without being the loop's merge. The header's branch is
/// neither a plain "enter or leave" nor two in-loop targets.
fn awkward_loop_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.sop1(0x003, 0, 128); // s0 = 0
    a.sop1(0x003, 1, 131); // s1 = 3
    a.sop1(0x003, 2, 129); // s2 = 1
    a.branch(0x002, "header");
    a.label("header");
    a.sopc(0x00A, 0, 1); // s_cmp_lt_u32 s0, s1
    a.branch(0x005, "body"); // s_cbranch_scc1 body
    a.branch(0x002, "leave");
    a.label("body");
    a.sop2(0x000, 0, 0, 2); // s_add_u32 s0, s0, s2
    a.branch(0x002, "header");
    a.label("leave");
    float_const(&mut a, 0, 0.0);
    float_const(&mut a, 1, 1.0);
    a.exp(12, [Some(0), Some(0), Some(0), Some(1)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_a_loop_whose_leave_is_not_the_merge() {
    let module = lower_code(awkward_loop_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
}

/// A loop header with two in-loop successors (both reach the latch), so the
/// header's own selection is moved to a synthetic block and its join needs a
/// continue-block phi (the two latches bring different counter values).
fn split_loop_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.sop1(0x003, 0, 128); // s0 = 0
    a.sop1(0x003, 1, 131); // s1 = 3
    a.sop1(0x003, 2, 129); // s2 = 1
    a.sop1(0x003, 3, 134); // s3 = 6
    a.sop1(0x003, 4, 130); // s4 = 2
    a.branch(0x002, "header");
    a.label("header");
    a.sopc(0x00A, 0, 1); // s_cmp_lt_u32 s0, s1
    a.branch(0x005, "body1"); // s_cbranch_scc1 body1
    a.branch(0x002, "body2");
    a.label("body1");
    a.sop2(0x000, 0, 0, 2); // s0 += 1
    a.branch(0x002, "header");
    a.label("body2");
    a.sop2(0x000, 0, 0, 4); // s0 += 2
    a.sopc(0x00A, 0, 3); // s_cmp_lt_u32 s0, s3 (6)
    a.branch(0x005, "header"); // s_cbranch_scc1 header
    float_const(&mut a, 0, 0.0);
    float_const(&mut a, 1, 1.0);
    a.exp(12, [Some(0), Some(0), Some(0), Some(1)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_a_split_loop_header_with_a_continue_phi() {
    let module = lower_code(split_loop_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
}

/// A partial-EXEC write: `s_and_saveexec_b32` narrows EXEC to the lanes where
/// the vertex index is 0, so only those lanes receive `v2 = v0 + 1`; the
/// others must keep the old `v2` (0), which `OpSelect` does.
fn guarded_write_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.sop1(0x003, 4, 130); // s4 = 2
    float_const(&mut a, 1, 0.0);
    a.vopc(0x0C2, 1, 256, None); // vcc = v0 == 0
    a.sop1(0x03C, 2, 106); // s_and_saveexec_b32 s2, vcc
    float_const(&mut a, 3, 1.0);
    a.vop2(0x025, 2, 3, 256, None); // v_add_nc_u32 v2, v0, v3 (guarded)
    a.sop1(0x003, 126, 2); // s_mov_b32 exec_lo, s2 (restore EXEC)
    // x: v2 is 1 only for vertex index 0, 0 for the others -> -0.8 / 0.8.
    a.vopc(0x0C2, 3, 258, None); // v_cmp_eq_u32 vcc, v2, v3
    float_const(&mut a, 4, -0.8);
    float_const(&mut a, 5, 0.8);
    a.vop2(0x001, 6, 5, 260, None); // v6 = vcc ? 0.8 : -0.8
    // y: index 2 -> 0.8, else -0.8.
    a.vop1(0x001, 7, 4, None); // v7 = s4 (2)
    a.vopc(0x0C2, 7, 256, None); // v_cmp_eq_u32 vcc, v0, v7
    a.vop2(0x001, 8, 5, 260, None); // v8 = vcc ? 0.8 : -0.8
    float_const(&mut a, 9, 0.0);
    float_const(&mut a, 10, 1.0);
    a.exp(12, [Some(6), Some(8), Some(9), Some(10)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn guarded_writes_select_the_old_value() {
    let module = lower_code(guarded_write_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
    // The guarded write is an OpSelect (169) of the new and old values.
    let words = module.assemble();
    let mut at = 5;
    let mut selects = 0;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if words[at] & 0xffff == 169 {
            selects += 1;
        }
        at += count;
    }
    assert!(selects > 0, "a guarded write lowers to OpSelect");
}

/// The bit-field and three-operand integer helpers, and the scalar SOP forms
/// that are not on the triangle's path. Only lowering and validation are
/// checked here (the GPU triangle proves the arithmetic path).
fn bit_ops_vertex() -> Vec<u8> {
    let mut a = Asm::new();
    a.vop3(0x148, 1, 256, 128, 129); // v_bfe_u32 v1, v0, 0, 1
    a.vop3(0x14A, 2, 256, 257, 256); // v_bfi_b32 v2, v0, v1, v0
    a.vop3(0x363, 3, 256, 256, 0); // v_bfm_b32 v3, v0, v0
    a.vop1(0x038, 4, 256, None); // v_bfrev_b32 v4, v0
    a.vop3(0x14E, 5, 256, 256, 256); // v_alignbit_b32 v5, v0, v0, v0
    a.vop3(0x153, 6, 256, 257, 258); // v_min3_u32 v6, v0, v1, v2
    a.vop3(0x155, 7, 256, 257, 258); // v_max3_i32 v7, v0, v1, v2
    a.vop3(0x159, 8, 256, 257, 258); // v_med3_u32 v8, v0, v1, v2
    a.vop1(0x037, 9, 256, None); // v_not_b32 v9, v0
    // Scalar forms.
    a.sop1(0x003, 0, 128); // s0 = 0
    a.sop1(0x007, 1, 0); // s_not_b32 s1, s0
    a.sop1(0x00B, 2, 1); // s_brev_b32 s2, s1
    a.sop2(0x027, 3, 2, 0); // s_bfe_u32 s3, s2, s0
    a.sop2(0x01E, 4, 3, 0); // s_lshl_b32 s4, s3, s0
    a.sop2(0x007, 5, 4, 3); // s_min_u32 s5, s4, s3
    a.sop2(0x00A, 6, 5, 4); // s_cselect_b32 s6, s5, s4
    a.sop1(0x003, 7, 128); // s7 = 0
    a.sop1(0x005, 7, 0); // s_cmov_b32 s7, s0
    a.vop1(0x001, 10, 6, None); // v_mov_b32 v10, s6
    float_const(&mut a, 11, 0.0);
    float_const(&mut a, 12, 1.0);
    a.exp(12, [Some(11), Some(11), Some(11), Some(12)]);
    a.sopp(S_ENDPGM, 0);
    a.finish()
}

#[test]
fn lowers_bit_fields_and_scalar_helpers() {
    let module = lower_code(bit_ops_vertex(), HwStage::Vs).expect("lower");
    validate_with_spirv_val(&module);
}

#[test]
fn an_unsupported_op_names_itself() {
    let mut a = Asm::new();
    a.sopp(0x00A, 0); // s_barrier
    a.sopp(S_ENDPGM, 0);
    let err = lower_code(a.finish(), HwStage::Cs).expect_err("a barrier is a gap");
    assert!(err.to_string().contains("s_barrier"), "{err}");
}
