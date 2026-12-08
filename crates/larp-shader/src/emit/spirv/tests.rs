//! Assembling whole modules: the vertex shader of `larp-vk`'s tests, one
//! with a phi, and the tables' dedup. Every module made here is checked
//! structurally (header, word counts, id uniqueness) and, when `spirv-val`
//! is on PATH, by the validator itself.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// triangle.vert of `larp-vk`'s tests: three positions picked by
/// gl_VertexIndex, written to gl_Position.
fn triangle_vertex() -> Module {
    let mut m = Module::new(Version::V1_3);
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let f32_ty = m.float(32);
    let v2 = m.vector(f32_ty, 2);
    let v4 = m.vector(f32_ty, 4);
    let i32_ty = m.int(32, true);
    let void = m.void();
    let fn_ty = m.function_type(void, &[]);

    let positions_ty = m.array_of(v2, 3);
    let ptr_fn_positions = m.pointer(StorageClass::Function, positions_ty);
    let ptr_fn_v2 = m.pointer(StorageClass::Function, v2);
    let ptr_out_v4 = m.pointer(StorageClass::Output, v4);
    let ptr_in_i32 = m.pointer(StorageClass::Input, i32_ty);

    let position = m.variable(ptr_out_v4, StorageClass::Output, None);
    let vertex_index = m.variable(ptr_in_i32, StorageClass::Input, None);
    m.builtin(position, BuiltIn::Position);
    m.builtin(vertex_index, BuiltIn::VertexIndex);
    m.name(position, "gl_Position");
    m.name(vertex_index, "gl_VertexIndex");

    let a = m.constant_f32(-0.8);
    let b = m.constant_f32(0.8);
    let zero = m.constant_f32(0.0);
    let p0 = m.constant_composite(v2, &[a, a]);
    let p1 = m.constant_composite(v2, &[b, a]);
    let p2 = m.constant_composite(v2, &[zero, b]);
    let positions = m.constant_composite(positions_ty, &[p0, p1, p2]);

    let (main, _) = m.function(void, fn_ty, &[], |f| {
        f.block();
        let array = f.variable(ptr_fn_positions, StorageClass::Function);
        f.store(array, positions);
        let index = f.load(i32_ty, vertex_index);
        let element = f.access_chain(ptr_fn_v2, array, &[index]);
        let picked = f.load(v2, element);
        let x = f.composite_extract(f32_ty, picked, &[0]);
        let y = f.composite_extract(f32_ty, picked, &[1]);
        let z = f.constant_f32(0.0);
        let w = f.constant_f32(1.0);
        let out = f.composite_construct(v4, &[x, y, z, w]);
        f.store(position, out);
        f.ret();
    });
    m.entry_point(ExecutionModel::Vertex, main, "main", &[position, vertex_index]);
    m.name(main, "main");
    m
}

/// A vertex shader that picks x with a branch and a phi: the merge block is
/// made before the blocks that branch to it.
fn branch_vertex() -> Module {
    let mut m = Module::new(Version::V1_3);
    m.capability(Capability::Shader);
    m.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let f32_ty = m.float(32);
    let i32_ty = m.int(32, true);
    let v4 = m.vector(f32_ty, 4);
    let void = m.void();
    let fn_ty = m.function_type(void, &[]);
    let ptr_out_v4 = m.pointer(StorageClass::Output, v4);
    let ptr_in_i32 = m.pointer(StorageClass::Input, i32_ty);
    let position = m.variable(ptr_out_v4, StorageClass::Output, None);
    let vertex_index = m.variable(ptr_in_i32, StorageClass::Input, None);
    m.builtin(position, BuiltIn::Position);
    m.builtin(vertex_index, BuiltIn::VertexIndex);

    let zero = m.constant_i32(0);
    let zero_f = m.constant_f32(0.0);
    let one_f = m.constant_f32(1.0);

    let (main, _) = m.function(void, fn_ty, &[], |f| {
        let entry = f.block();
        let merge = f.new_block();
        let then = f.new_block();
        let other = f.new_block();
        f.select_block(entry);
        let index = f.load(i32_ty, vertex_index);
        let below = f.s_less_than(index, zero);
        f.selection_merge(merge);
        f.branch_if(below, then, other);
        f.select_block(then);
        f.branch(merge);
        f.select_block(other);
        f.branch(merge);
        f.select_block(merge);
        assert_eq!(f.predecessors(merge), [then, other]);
        let x = f.phi(f32_ty, &[(then, zero_f), (other, one_f)]);
        let out = f.composite_construct(v4, &[x, x, x, one_f]);
        f.store(position, out);
        f.ret();
    });
    m.entry_point(ExecutionModel::Vertex, main, "main", &[position, vertex_index]);
    m
}

/// The index of a result id in an instruction's operands, for the opcodes
/// the test modules use.
fn result_index(opcode: u32) -> Option<usize> {
    let types = [
        Op::TypeVoid,
        Op::TypeBool,
        Op::TypeInt,
        Op::TypeFloat,
        Op::TypeVector,
        Op::TypeArray,
        Op::TypePointer,
        Op::TypeFunction,
        Op::Label,
    ];
    if types.iter().any(|op| *op as u32 == opcode) {
        return Some(1);
    }
    let values = [
        Op::Constant,
        Op::ConstantComposite,
        Op::Variable,
        Op::Function,
        Op::Load,
        Op::AccessChain,
        Op::CompositeExtract,
        Op::CompositeConstruct,
        Op::SLessThan,
        Op::Phi,
    ];
    if values.iter().any(|op| *op as u32 == opcode) {
        return Some(2);
    }
    None
}

/// The string starting at word `at`.
fn string_at(words: &[u32], mut at: usize) -> String {
    let mut bytes = Vec::new();
    'outer: loop {
        let word = words[at];
        at += 1;
        for shift in (0..32).step_by(8) {
            let byte = (word >> shift) as u8;
            if byte == 0 {
                break 'outer;
            }
            bytes.push(byte);
        }
    }
    String::from_utf8(bytes).expect("a UTF-8 name")
}

/// Checks a module's header and instruction stream, that each id is defined
/// once below the bound, and that its entry point is named, then validates it
/// with `spirv-val` if it is on PATH.
fn assert_valid(module: &Module) {
    let words = module.assemble();
    assert!(words.len() >= 5, "a module has its header");
    assert_eq!(words[0], MAGIC);
    assert_eq!(words[1], module.version().word());
    assert_eq!(words[1] >> 16, 1, "SPIR-V version 1");
    assert_eq!(words[4], 0, "schema");
    let bound = words[3];
    assert!(bound > 1, "bound {bound}");
    assert_eq!(bound, module.bound(), "the header's bound is the ids made");

    let mut defined = HashSet::new();
    let mut entry_points = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        assert!(count >= 1, "instruction at {at} has no words");
        assert!(at + count <= words.len(), "instruction at {at} overruns the module");
        if let Some(index) = result_index(opcode) {
            let id = words[at + index];
            assert!(id != 0 && id < bound, "result id {id} outside 1..{bound}");
            assert!(defined.insert(id), "id {id} defined twice");
        }
        if opcode == Op::EntryPoint as u32 {
            entry_points.push(string_at(&words, at + 3));
        }
        at += count;
    }
    assert_eq!(at, words.len(), "the last instruction ends the module");
    assert_eq!(entry_points, ["main"]);
    assert!(!defined.is_empty());

    validate_with_spirv_val(module);
}

fn validate_with_spirv_val(module: &Module) {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "larp-spirv-test-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, module.to_bytes()).expect("write the module");
    let out = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.1")
        .arg(&path)
        .output();
    // LARP_SPIRV_KEEP: leave the assembled module for spirv-dis and the like.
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

#[test]
fn assembles_the_triangle_vertex_shader() {
    assert_valid(&triangle_vertex());
}

#[test]
fn assembles_a_phi_after_a_selection() {
    assert_valid(&branch_vertex());
}

#[test]
fn types_and_constants_are_deduplicated() {
    let mut m = Module::new(Version::V1_3);
    assert_eq!(m.void(), m.void());
    assert_eq!(m.bool_type(), m.bool_type());
    assert_eq!(m.uint(32), m.uint(32));
    assert_ne!(m.uint(32), m.uint(64));
    assert_ne!(m.int(32, true), m.int(32, false));
    let f32_ty = m.float(32);
    assert_eq!(m.vector(f32_ty, 4), m.vector(f32_ty, 4));
    assert_ne!(m.vector(f32_ty, 4), m.vector(f32_ty, 3));
    assert_eq!(
        m.pointer(StorageClass::Function, f32_ty),
        m.pointer(StorageClass::Function, f32_ty)
    );
    assert_ne!(
        m.pointer(StorageClass::Function, f32_ty),
        m.pointer(StorageClass::Uniform, f32_ty)
    );
    assert_eq!(m.array_of(f32_ty, 4), m.array_of(f32_ty, 4));
    assert_eq!(
        m.struct_type(&[f32_ty, f32_ty]),
        m.struct_type(&[f32_ty, f32_ty])
    );
    assert_ne!(
        m.struct_type(&[f32_ty, f32_ty]),
        m.struct_type(&[f32_ty])
    );

    assert_eq!(m.constant_u32(7), m.constant_u32(7));
    assert_ne!(m.constant_u32(7), m.constant_u32(8));
    assert_eq!(m.constant_i32(-1), m.constant_i32(-1));
    assert_eq!(m.constant_f32(1.0), m.constant_f32(1.0));
    // Equal numbers of different bit patterns (and so of different bytes).
    assert_ne!(m.constant_f32(0.0), m.constant_f32(-0.0));
    let v4 = m.vector(f32_ty, 4);
    let one = m.constant_f32(1.0);
    assert_eq!(
        m.constant_composite(v4, &[one, one, one, one]),
        m.constant_composite(v4, &[one, one, one, one])
    );
}
