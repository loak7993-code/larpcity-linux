//! The SPIR-V module under construction: its ids, its sections in the
//! order the specification lays them out, and the tables that give types
//! and constants one id each.

use std::collections::HashMap;

use super::enums::{
    AddressingModel, BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel,
    ImageFormat, MemoryModel, Op, StorageClass,
};
use super::{Id, Ids, MAGIC, Version, instruction, string_words};

/// A decoration with its operands. The bare codes are [`Decoration`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decorate {
    Block,
    BufferBlock,
    BuiltIn(BuiltIn),
    Location(u32),
    Component(u32),
    Binding(u32),
    DescriptorSet(u32),
    Offset(u32),
    ArrayStride(u32),
    MatrixStride(u32),
    Index(u32),
    InputAttachmentIndex(u32),
    Flat,
    NoPerspective,
    Centroid,
    Sample,
    Invariant,
    RelaxedPrecision,
    NonUniform,
    /// Any other code, with its operand words.
    Raw(u32, Vec<u32>),
}

impl Decorate {
    /// The decoration code and the operand words after it.
    fn code(&self) -> (u32, Vec<u32>) {
        let plain = |c: Decoration| (c as u32, Vec::new());
        match self {
            Decorate::Block => plain(Decoration::Block),
            Decorate::BufferBlock => plain(Decoration::BufferBlock),
            Decorate::BuiltIn(b) => (Decoration::BuiltIn as u32, vec![*b as u32]),
            Decorate::Location(n) => (Decoration::Location as u32, vec![*n]),
            Decorate::Component(n) => (Decoration::Component as u32, vec![*n]),
            Decorate::Binding(n) => (Decoration::Binding as u32, vec![*n]),
            Decorate::DescriptorSet(n) => (Decoration::DescriptorSet as u32, vec![*n]),
            Decorate::Offset(n) => (Decoration::Offset as u32, vec![*n]),
            Decorate::ArrayStride(n) => (Decoration::ArrayStride as u32, vec![*n]),
            Decorate::MatrixStride(n) => (Decoration::MatrixStride as u32, vec![*n]),
            Decorate::Index(n) => (Decoration::Index as u32, vec![*n]),
            Decorate::InputAttachmentIndex(n) => (Decoration::InputAttachmentIndex as u32, vec![*n]),
            Decorate::Flat => plain(Decoration::Flat),
            Decorate::NoPerspective => plain(Decoration::NoPerspective),
            Decorate::Centroid => plain(Decoration::Centroid),
            Decorate::Sample => plain(Decoration::Sample),
            Decorate::Invariant => plain(Decoration::Invariant),
            Decorate::RelaxedPrecision => plain(Decoration::RelaxedPrecision),
            Decorate::NonUniform => plain(Decoration::NonUniform),
            Decorate::Raw(code, operands) => (*code, operands.clone()),
        }
    }
}

/// An entry point declaration.
#[derive(Debug)]
struct EntryPoint {
    model: ExecutionModel,
    function: Id,
    name: String,
    /// The global variables the entry point uses (only Input and Output
    /// variables before SPIR-V 1.4).
    interface: Vec<Id>,
}

/// The identity of a type: equal keys are the same type, and get one id.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { component: Id, count: u32 },
    Matrix { column: Id, count: u32 },
    Image { sampled: Id, dim: Dim, depth: u32, arrayed: bool, ms: bool, sampled_tex: u32, format: ImageFormat },
    Sampler,
    SampledImage { image: Id },
    Array { element: Id, length: Id },
    RuntimeArray { element: Id },
    Struct(Vec<Id>),
    Pointer { storage: StorageClass, pointee: Id },
    Function { result: Id, params: Vec<Id> },
    AccelerationStructure,
}

/// The types made so far, each with the id that declares it once.
#[derive(Debug, Default)]
struct TypeTable {
    map: HashMap<TypeKey, Id>,
}

impl TypeTable {
    /// The id of `key`, declared in `out` by `opcode` with `operands` if it
    /// is new.
    fn add(&mut self, ids: &mut Ids, out: &mut Vec<u32>, key: TypeKey, opcode: Op, operands: &[u32]) -> Id {
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        let id = ids.fresh();
        let mut ops = Vec::with_capacity(operands.len() + 1);
        ops.push(id.0);
        ops.extend_from_slice(operands);
        out.extend(instruction(opcode as u32, &ops));
        self.map.insert(key, id);
        id
    }
}

/// The identity of a constant: equal keys are the same constant, and get one
/// id (the type ids are themselves unique).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstantKey {
    Bool { ty: Id, value: bool },
    Scalar { ty: Id, words: Vec<u32> },
    Composite { ty: Id, parts: Vec<Id> },
    Null(Id),
}

/// The constants made so far, each with the id that declares it once.
#[derive(Debug, Default)]
struct ConstantTable {
    map: HashMap<ConstantKey, Id>,
}

impl ConstantTable {
    fn add(&mut self, ids: &mut Ids, out: &mut Vec<u32>, key: ConstantKey, opcode: Op, ty: Id, operands: &[u32]) -> Id {
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        let id = ids.fresh();
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(ty.0);
        ops.push(id.0);
        ops.extend_from_slice(operands);
        out.extend(instruction(opcode as u32, &ops));
        self.map.insert(key, id);
        id
    }
}

/// A SPIR-V module: make ids, declare capabilities, types, constants,
/// decorations and globals, then build functions with [`super::FunctionBuilder`]
/// and [`assemble`](Module::assemble) it.
#[derive(Debug)]
pub struct Module {
    version: Version,
    /// The generator magic in the header (0: unspecified).
    generator: u32,
    ids: Ids,
    capabilities: Vec<Capability>,
    extensions: Vec<String>,
    ext_inst_imports: Vec<(Id, String)>,
    memory_model: Option<(AddressingModel, MemoryModel)>,
    entry_points: Vec<EntryPoint>,
    execution_modes: Vec<Vec<u32>>,
    names: Vec<(Id, String)>,
    member_names: Vec<(Id, u32, String)>,
    decorations: Vec<Vec<u32>>,
    types: TypeTable,
    constants: ConstantTable,
    /// The type and constant declarations, in the order they were made (a
    /// type may refer to a constant, so they are not two sections).
    declarations: Vec<u32>,
    globals: Vec<Vec<u32>>,
    /// The assembled functions, in declaration order.
    pub(super) functions: Vec<u32>,
}

impl Module {
    /// An empty module of `version`.
    pub fn new(version: Version) -> Self {
        Self {
            version,
            generator: 0,
            ids: Ids::new(),
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_inst_imports: Vec::new(),
            memory_model: None,
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            names: Vec::new(),
            member_names: Vec::new(),
            decorations: Vec::new(),
            types: TypeTable::default(),
            constants: ConstantTable::default(),
            declarations: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
        }
    }

    /// The module's version.
    pub fn version(&self) -> Version {
        self.version
    }

    /// The generator magic of the header.
    pub fn with_generator(mut self, generator: u32) -> Self {
        self.generator = generator;
        self
    }

    /// A fresh id, for a result defined later (forward references).
    pub fn id(&mut self) -> Id {
        self.ids.fresh()
    }

    /// The header's bound: one past the last id made.
    pub fn bound(&self) -> u32 {
        self.ids.bound()
    }

    /// Declares a capability (once).
    pub fn capability(&mut self, capability: Capability) {
        if !self.capabilities.contains(&capability) {
            self.capabilities.push(capability);
        }
    }

    /// Declares an extension (once), e.g. `SPV_KHR_subgroup_size`.
    pub fn extension(&mut self, name: &str) {
        if !self.extensions.iter().any(|n| n == name) {
            self.extensions.push(name.to_owned());
        }
    }

    /// Imports an extended instruction set (e.g. `GLSL.std.450`), once per
    /// name, and gives its id for OpExtInst.
    pub fn ext_inst_import(&mut self, name: &str) -> Id {
        if let Some((id, _)) = self.ext_inst_imports.iter().find(|(_, n)| n == name) {
            return *id;
        }
        let id = self.ids.fresh();
        self.ext_inst_imports.push((id, name.to_owned()));
        id
    }

    /// The addressing and memory models of the module (required).
    pub fn memory_model(&mut self, addressing: AddressingModel, memory: MemoryModel) {
        self.memory_model = Some((addressing, memory));
    }

    /// Declares an entry point: `function` is the OpFunction of `name`, and
    /// `interface` the global variables it uses (Input and Output variables
    /// only before SPIR-V 1.4).
    pub fn entry_point(&mut self, model: ExecutionModel, function: Id, name: &str, interface: &[Id]) {
        self.entry_points.push(EntryPoint {
            model,
            function,
            name: name.to_owned(),
            interface: interface.to_vec(),
        });
    }

    /// OpExecutionMode: `mode` with its literal `operands`.
    pub fn execution_mode(&mut self, function: Id, mode: ExecutionMode, operands: &[u32]) {
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(function.0);
        ops.push(mode as u32);
        ops.extend_from_slice(operands);
        self.execution_modes.push(instruction(Op::ExecutionMode as u32, &ops));
    }

    /// The thread-group size of a compute entry point.
    pub fn local_size(&mut self, function: Id, x: u32, y: u32, z: u32) {
        self.execution_mode(function, ExecutionMode::LocalSize, &[x, y, z]);
    }

    /// OpExecutionModeId: `mode` with `operands` ids (SPIR-V 1.2), e.g.
    /// `LocalSizeId`.
    pub fn execution_mode_id(&mut self, function: Id, mode: ExecutionMode, operands: &[Id]) {
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(function.0);
        ops.push(mode as u32);
        ops.extend(operands.iter().map(|id| id.0));
        self.execution_modes.push(instruction(Op::ExecutionModeId as u32, &ops));
    }

    /// OpName for debugging tools.
    pub fn name(&mut self, id: Id, name: &str) {
        self.names.push((id, name.to_owned()));
    }

    /// OpMemberName for debugging tools.
    pub fn member_name(&mut self, ty: Id, member: u32, name: &str) {
        self.member_names.push((ty, member, name.to_owned()));
    }

    /// OpDecorate.
    pub fn decorate(&mut self, id: Id, decoration: Decorate) {
        let (code, operands) = decoration.code();
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(id.0);
        ops.push(code);
        ops.extend_from_slice(&operands);
        self.decorations.push(instruction(Op::Decorate as u32, &ops));
    }

    /// OpDecorate with a bare code and its operand words.
    pub fn decorate_raw(&mut self, id: Id, decoration: u32, operands: &[u32]) {
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.push(id.0);
        ops.push(decoration);
        ops.extend_from_slice(operands);
        self.decorations.push(instruction(Op::Decorate as u32, &ops));
    }

    /// OpMemberDecorate.
    pub fn member_decorate(&mut self, ty: Id, member: u32, decoration: Decorate) {
        let (code, operands) = decoration.code();
        let mut ops = Vec::with_capacity(operands.len() + 3);
        ops.push(ty.0);
        ops.push(member);
        ops.push(code);
        ops.extend_from_slice(&operands);
        self.decorations.push(instruction(Op::MemberDecorate as u32, &ops));
    }

    /// BuiltIn decoration.
    pub fn builtin(&mut self, id: Id, builtin: BuiltIn) {
        self.decorate(id, Decorate::BuiltIn(builtin));
    }

    /// Location decoration.
    pub fn location(&mut self, id: Id, location: u32) {
        self.decorate(id, Decorate::Location(location));
    }

    /// DescriptorSet and Binding decorations of a resource.
    pub fn descriptor(&mut self, id: Id, set: u32, binding: u32) {
        self.decorate(id, Decorate::DescriptorSet(set));
        self.decorate(id, Decorate::Binding(binding));
    }

    /// OpVariable at module scope (a global), in `storage`, with an optional
    /// initializer.
    pub fn variable(&mut self, pointer: Id, storage: StorageClass, initializer: Option<Id>) -> Id {
        let id = self.ids.fresh();
        let mut ops = vec![pointer.0, id.0, storage as u32];
        if let Some(init) = initializer {
            ops.push(init.0);
        }
        self.globals.push(instruction(Op::Variable as u32, &ops));
        id
    }

    // Types. Each is declared once: the same request gives the same id.

    /// OpTypeVoid.
    pub fn void(&mut self) -> Id {
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Void, Op::TypeVoid, &[])
    }

    /// OpTypeBool.
    pub fn bool_type(&mut self) -> Id {
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Bool, Op::TypeBool, &[])
    }

    /// OpTypeInt.
    pub fn int(&mut self, width: u32, signed: bool) -> Id {
        let key = TypeKey::Int { width, signed };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeInt, &[width, u32::from(signed)])
    }

    /// OpTypeInt, unsigned.
    pub fn uint(&mut self, width: u32) -> Id {
        self.int(width, false)
    }

    /// OpTypeFloat.
    pub fn float(&mut self, width: u32) -> Id {
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Float { width }, Op::TypeFloat, &[width])
    }

    /// OpTypeVector.
    pub fn vector(&mut self, component: Id, count: u32) -> Id {
        let key = TypeKey::Vector { component, count };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeVector, &[component.0, count])
    }

    /// OpTypeMatrix.
    pub fn matrix(&mut self, column: Id, count: u32) -> Id {
        let key = TypeKey::Matrix { column, count };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeMatrix, &[column.0, count])
    }

    /// OpTypeImage: `depth` is 0 (not depth), 1 (depth) or 2 (unknown);
    /// `sampled_tex` is the `Sampled` operand: 1 (sampled image) or 2
    /// (storage image; Vulkan refuses 0).
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &mut self,
        sampled: Id,
        dim: Dim,
        depth: u32,
        arrayed: bool,
        ms: bool,
        sampled_tex: u32,
        format: ImageFormat,
    ) -> Id {
        let key = TypeKey::Image { sampled, dim, depth, arrayed, ms, sampled_tex, format };
        let operands = [
            sampled.0,
            dim as u32,
            depth,
            u32::from(arrayed),
            u32::from(ms),
            sampled_tex,
            format as u32,
        ];
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeImage, &operands)
    }

    /// OpTypeSampler.
    pub fn sampler(&mut self) -> Id {
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Sampler, Op::TypeSampler, &[])
    }

    /// OpTypeSampledImage.
    pub fn sampled_image(&mut self, image: Id) -> Id {
        let key = TypeKey::SampledImage { image };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeSampledImage, &[image.0])
    }

    /// OpTypeArray, `length` a constant id.
    pub fn array(&mut self, element: Id, length: Id) -> Id {
        let key = TypeKey::Array { element, length };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeArray, &[element.0, length.0])
    }

    /// OpTypeArray of `length` elements: makes the uint32 constant.
    pub fn array_of(&mut self, element: Id, length: u32) -> Id {
        let length = self.constant_u32(length);
        self.array(element, length)
    }

    /// OpTypeRuntimeArray.
    pub fn runtime_array(&mut self, element: Id) -> Id {
        let key = TypeKey::RuntimeArray { element };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypeRuntimeArray, &[element.0])
    }

    /// OpTypeStruct.
    pub fn struct_type(&mut self, members: &[Id]) -> Id {
        let operands: Vec<u32> = members.iter().map(|m| m.0).collect();
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Struct(members.to_vec()), Op::TypeStruct, &operands)
    }

    /// OpTypePointer.
    pub fn pointer(&mut self, storage: StorageClass, pointee: Id) -> Id {
        let key = TypeKey::Pointer { storage, pointee };
        self.types.add(&mut self.ids, &mut self.declarations, key, Op::TypePointer, &[storage as u32, pointee.0])
    }

    /// OpTypeFunction.
    pub fn function_type(&mut self, result: Id, params: &[Id]) -> Id {
        let mut operands = Vec::with_capacity(params.len() + 1);
        operands.push(result.0);
        operands.extend(params.iter().map(|p| p.0));
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::Function { result, params: params.to_vec() }, Op::TypeFunction, &operands)
    }

    /// OpTypeAccelerationStructureKHR (needs the ray query or tracing capability).
    pub fn acceleration_structure(&mut self) -> Id {
        self.types.add(&mut self.ids, &mut self.declarations, TypeKey::AccelerationStructure, Op::TypeAccelerationStructureKHR, &[])
    }

    // Constants. Each is declared once: the same request gives the same id.

    /// OpConstantTrue / OpConstantFalse.
    pub fn constant_bool(&mut self, value: bool) -> Id {
        let ty = self.bool_type();
        let opcode = if value { Op::ConstantTrue } else { Op::ConstantFalse };
        self.constants.add(&mut self.ids, &mut self.declarations, ConstantKey::Bool { ty, value }, opcode, ty, &[])
    }

    /// OpConstant of `ty` with `words` as its value (low word first).
    pub fn constant(&mut self, ty: Id, words: &[u32]) -> Id {
        let key = ConstantKey::Scalar { ty, words: words.to_vec() };
        self.constants.add(&mut self.ids, &mut self.declarations, key, Op::Constant, ty, words)
    }

    /// OpConstant uint32.
    pub fn constant_u32(&mut self, value: u32) -> Id {
        let ty = self.uint(32);
        self.constant(ty, &[value])
    }

    /// OpConstant int32.
    pub fn constant_i32(&mut self, value: i32) -> Id {
        let ty = self.int(32, true);
        self.constant(ty, &[value as u32])
    }

    /// OpConstant uint64.
    pub fn constant_u64(&mut self, value: u64) -> Id {
        let ty = self.uint(64);
        self.constant(ty, &[value as u32, (value >> 32) as u32])
    }

    /// OpConstant int64.
    pub fn constant_i64(&mut self, value: i64) -> Id {
        let ty = self.int(64, true);
        let bits = value as u64;
        self.constant(ty, &[bits as u32, (bits >> 32) as u32])
    }

    /// OpConstant float32.
    pub fn constant_f32(&mut self, value: f32) -> Id {
        let ty = self.float(32);
        self.constant(ty, &[value.to_bits()])
    }

    /// OpConstant float64.
    pub fn constant_f64(&mut self, value: f64) -> Id {
        let ty = self.float(64);
        let bits = value.to_bits();
        self.constant(ty, &[bits as u32, (bits >> 32) as u32])
    }

    /// OpConstant float16 from its bits.
    pub fn constant_f16(&mut self, bits: u16) -> Id {
        let ty = self.float(16);
        self.constant(ty, &[u32::from(bits)])
    }

    /// OpConstantComposite.
    pub fn constant_composite(&mut self, ty: Id, parts: &[Id]) -> Id {
        let operands: Vec<u32> = parts.iter().map(|p| p.0).collect();
        let key = ConstantKey::Composite { ty, parts: parts.to_vec() };
        self.constants.add(&mut self.ids, &mut self.declarations, key, Op::ConstantComposite, ty, &operands)
    }

    /// OpConstantNull.
    pub fn constant_null(&mut self, ty: Id) -> Id {
        self.constants.add(&mut self.ids, &mut self.declarations, ConstantKey::Null(ty), Op::ConstantNull, ty, &[])
    }

    /// The module's words: the header, then the sections in the order the
    /// specification requires.
    pub fn assemble(&self) -> Vec<u32> {
        let mut words = vec![MAGIC, self.version.word(), self.generator, self.ids.bound(), 0];
        for capability in &self.capabilities {
            words.extend(instruction(Op::Capability as u32, &[*capability as u32]));
        }
        for extension in &self.extensions {
            words.extend(instruction(Op::Extension as u32, &string_words(extension)));
        }
        for (id, name) in &self.ext_inst_imports {
            let mut ops = vec![id.0];
            ops.extend(string_words(name));
            words.extend(instruction(Op::ExtInstImport as u32, &ops));
        }
        if let Some((addressing, memory)) = self.memory_model {
            words.extend(instruction(Op::MemoryModel as u32, &[addressing as u32, memory as u32]));
        }
        for entry in &self.entry_points {
            let mut ops = vec![entry.model as u32, entry.function.0];
            ops.extend(string_words(&entry.name));
            ops.extend(entry.interface.iter().map(|id| id.0));
            words.extend(instruction(Op::EntryPoint as u32, &ops));
        }
        for mode in &self.execution_modes {
            words.extend_from_slice(mode);
        }
        for (id, name) in &self.names {
            let mut ops = vec![id.0];
            ops.extend(string_words(name));
            words.extend(instruction(Op::Name as u32, &ops));
        }
        for (ty, member, name) in &self.member_names {
            let mut ops = vec![ty.0, *member];
            ops.extend(string_words(name));
            words.extend(instruction(Op::MemberName as u32, &ops));
        }
        for decoration in &self.decorations {
            words.extend_from_slice(decoration);
        }
        words.extend_from_slice(&self.declarations);
        for global in &self.globals {
            words.extend_from_slice(global);
        }
        words.extend_from_slice(&self.functions);
        words
    }

    /// The module as bytes: its words, little-endian.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.assemble().into_iter().flat_map(u32::to_le_bytes).collect()
    }
}
