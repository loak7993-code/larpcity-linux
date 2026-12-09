//! Reflection over a SPIR-V module: the descriptor bindings and the
//! push-constant block a module actually declares.
//!
//! The D3D12 facade receives shaders from two sources and cannot assume
//! either's numbering:
//!
//! * the console container lowered by `larp_shader::emit::translate_spirv`
//!   (`spirv::lower`), whose resources sit at descriptor set 0, one binding
//!   per tracked descriptor in the order the tracker recorded them;
//! * replacement/host SPIR-V (dxc), whose compiler chooses its own set 0
//!   bindings from HLSL register classes.
//!
//! Rather than guess the layout from the D3D12 root signature (whose
//! parameter order need not match either), pipeline creation reflects the
//! module it was handed and builds the `VkPipelineLayout` from that. The
//! command list pushes descriptors at set 0 (`d3d12_list::flush_roots`), so
//! only set 0 is bound; the reflection records every set for completeness and
//! the layout builder uses the set-0 entries.
//!
//! This is a decoder, not a validator: a truncated or malformed module is a
//! miss (`None`), never a panic. It reads only what the layout needs:
//! `OpVariable`, `OpDecorate`/`OpMemberDecorate`, the type instructions and
//! `OpConstant` lengths.

use std::collections::HashMap;

use ash::vk;

/// A descriptor binding a module declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub ty: vk::DescriptorType,
    /// The variable is an array (fixed or runtime) of `ty`.
    pub array: bool,
    /// The number of elements for a fixed array, 0 for a runtime array.
    pub count: u32,
}

/// What a module declares: its descriptor bindings (sorted by set, binding)
/// and the byte size of its push-constant block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reflection {
    pub bindings: Vec<Binding>,
    pub push_constant_size: u32,
}

impl Reflection {
    /// Reflects a SPIR-V module (little-endian words).
    pub fn of(words: &[u32]) -> Option<Self> {
        if words.len() < 5 || words[0] != super::d3d12_shader::SPIRV_MAGIC {
            return None;
        }
        let mut module = Raw::default();
        module.scan(words)?;
        Some(module.finish())
    }

    /// Adds `other`'s bindings that are not here yet and the larger
    /// push-constant block. Used to combine a pipeline's stages into one
    /// layout: a binding both stages declare keeps the first type.
    pub fn merge(&mut self, other: &Reflection) {
        for binding in &other.bindings {
            if !self
                .bindings
                .iter()
                .any(|b| b.set == binding.set && b.binding == binding.binding)
            {
                self.bindings.push(*binding);
            }
        }
        self.bindings.sort_by_key(|b| (b.set, b.binding));
        self.push_constant_size = self.push_constant_size.max(other.push_constant_size);
    }

    /// The set-0 bindings in ascending order: the order the facade maps its
    /// root parameters onto.
    pub fn bound_bindings(&self) -> impl Iterator<Item = &Binding> {
        self.bindings.iter().filter(|b| b.set == 0)
    }
}

/// The raw instructions reflection needs, by id.
#[derive(Default)]
struct Raw {
    types: HashMap<u32, RawType>,
    constants: HashMap<u32, u64>,
    decorations: HashMap<u32, Vec<(u32, Vec<u32>)>>,
    members: HashMap<(u32, u32), Vec<(u32, Vec<u32>)>>,
    variables: Vec<RawVariable>,
}

struct RawType {
    op: u16,
    /// Operands after the result id.
    operands: Vec<u32>,
}

struct RawVariable {
    id: u32,
    pointee: u32,
    storage: u32,
}

const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

/// The deepest type nesting reflection follows (a guard for malformed
/// modules, not a limit real shaders hit: arrays and matrices nest a few
/// levels).
const MAX_DEPTH: u32 = 32;

impl Raw {
    /// Reads the instructions of `words` into the maps above.
    fn scan(&mut self, words: &[u32]) -> Option<()> {
        let mut at = 5usize;
        while at < words.len() {
            let head = words[at];
            let count = (head >> 16) as usize;
            let op = (head & 0xffff) as u16;
            if count == 0 || at.checked_add(count)? > words.len() {
                return None;
            }
            let operands = &words[at + 1..at + count];
            match op {
                OP_TYPE_INT
                | OP_TYPE_FLOAT
                | OP_TYPE_VECTOR
                | OP_TYPE_MATRIX
                | OP_TYPE_IMAGE
                | OP_TYPE_SAMPLER
                | OP_TYPE_SAMPLED_IMAGE
                | OP_TYPE_ARRAY
                | OP_TYPE_RUNTIME_ARRAY
                | OP_TYPE_STRUCT
                | OP_TYPE_POINTER => {
                    let (result, rest) = operands.split_first()?;
                    self.types.insert(
                        *result,
                        RawType {
                            op,
                            operands: rest.to_vec(),
                        },
                    );
                }
                OP_CONSTANT => {
                    let (_, rest) = operands.split_first()?;
                    let (result, values) = rest.split_first()?;
                    let mut constant = u64::from(*values.first()?);
                    if let Some(high) = values.get(1) {
                        constant |= u64::from(*high) << 32;
                    }
                    self.constants.insert(*result, constant);
                }
                OP_VARIABLE => {
                    let (pointee, rest) = operands.split_first()?;
                    let (id, rest) = rest.split_first()?;
                    let (storage, _) = rest.split_first()?;
                    self.variables.push(RawVariable {
                        id: *id,
                        pointee: *pointee,
                        storage: *storage,
                    });
                }
                OP_DECORATE => {
                    let (target, rest) = operands.split_first()?;
                    let (decoration, literals) = rest.split_first()?;
                    self.decorations
                        .entry(*target)
                        .or_default()
                        .push((*decoration, literals.to_vec()));
                }
                OP_MEMBER_DECORATE => {
                    let (target, rest) = operands.split_first()?;
                    let (member, rest) = rest.split_first()?;
                    let (decoration, literals) = rest.split_first()?;
                    self.members
                        .entry((*target, *member))
                        .or_default()
                        .push((*decoration, literals.to_vec()));
                }
                _ => {}
            }
            at += count;
        }
        Some(())
    }

    fn finish(&self) -> Reflection {
        let mut reflection = Reflection::default();
        for variable in &self.variables {
            match variable.storage {
                STORAGE_PUSH_CONSTANT => {
                    if let Some(size) = self.size(variable.pointee, 0) {
                        reflection.push_constant_size = reflection.push_constant_size.max(size);
                    }
                }
                STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_STORAGE_BUFFER => {
                    let (Some(set), Some(binding)) = (
                        self.decoration(variable.id, DECORATION_DESCRIPTOR_SET),
                        self.decoration(variable.id, DECORATION_BINDING),
                    ) else {
                        continue;
                    };
                    let Some((ty, array, count)) =
                        self.descriptor(variable.pointee, variable.storage)
                    else {
                        continue;
                    };
                    reflection.bindings.push(Binding {
                        set,
                        binding,
                        ty,
                        array,
                        count,
                    });
                }
                _ => {}
            }
        }
        reflection.bindings.sort_by_key(|b| (b.set, b.binding));
        reflection
    }

    fn decoration(&self, id: u32, decoration: u32) -> Option<u32> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|(d, _)| *d == decoration)?
            .1
            .first()
            .copied()
    }

    fn has_decoration(&self, id: u32, decoration: u32) -> bool {
        self.decorations
            .get(&id)
            .is_some_and(|list| list.iter().any(|(d, _)| *d == decoration))
    }

    fn member_decoration(&self, id: u32, member: u32, decoration: u32) -> Option<u32> {
        self.members
            .get(&(id, member))?
            .iter()
            .find(|(d, _)| *d == decoration)?
            .1
            .first()
            .copied()
    }

    /// The byte size of type `id`, as the layout needs it (push constants).
    fn size(&self, id: u32, depth: u32) -> Option<u32> {
        if depth > MAX_DEPTH {
            return None;
        }
        let ty = self.types.get(&id)?;
        match ty.op {
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                let width = *ty.operands.first()?;
                Some(width.div_ceil(8))
            }
            OP_TYPE_VECTOR => {
                let element = *ty.operands.first()?;
                let count = *ty.operands.get(1)?;
                self.size(element, depth + 1)?.checked_mul(count)
            }
            OP_TYPE_MATRIX => {
                let column = *ty.operands.first()?;
                let count = *ty.operands.get(1)?;
                self.size(column, depth + 1)?.checked_mul(count)
            }
            OP_TYPE_ARRAY => {
                let element = *ty.operands.first()?;
                let length = *ty.operands.get(1)?;
                let length = u32::try_from(*self.constants.get(&length)?).ok()?;
                self.size(element, depth + 1)?.checked_mul(length)
            }
            OP_TYPE_RUNTIME_ARRAY => self.size(*ty.operands.first()?, depth + 1),
            OP_TYPE_POINTER => self.size(*ty.operands.get(1)?, depth + 1),
            OP_TYPE_STRUCT => {
                let mut end = 0u32;
                let mut packed = 0u32;
                for (member, &member_ty) in ty.operands.iter().enumerate() {
                    let size = self.size(member_ty, depth + 1)?;
                    let offset = self
                        .member_decoration(id, member as u32, DECORATION_OFFSET)
                        .unwrap_or(packed);
                    end = end.max(offset.checked_add(size)?);
                    packed = packed.checked_add(size)?;
                }
                Some(end)
            }
            _ => None,
        }
    }

    /// The Vulkan descriptor type of a variable's pointee, following arrays
    /// and pointers. Returns `(type, is_array, fixed_count)`.
    fn descriptor(&self, id: u32, storage: u32) -> Option<(vk::DescriptorType, bool, u32)> {
        let ty = self.types.get(&id)?;
        match ty.op {
            OP_TYPE_POINTER => self.descriptor(*ty.operands.get(1)?, storage),
            OP_TYPE_ARRAY => {
                let element = *ty.operands.first()?;
                let (descriptor, _, _) = self.descriptor(element, storage)?;
                let length = ty
                    .operands
                    .get(1)
                    .and_then(|length| self.constants.get(length))
                    .copied()
                    .unwrap_or(0) as u32;
                Some((descriptor, true, length))
            }
            OP_TYPE_RUNTIME_ARRAY => {
                let (descriptor, _, _) = self.descriptor(*ty.operands.first()?, storage)?;
                Some((descriptor, true, 0))
            }
            OP_TYPE_STRUCT => {
                let buffer = self.has_decoration(id, DECORATION_BUFFER_BLOCK)
                    || storage == STORAGE_STORAGE_BUFFER;
                Some((
                    if buffer {
                        vk::DescriptorType::STORAGE_BUFFER
                    } else {
                        vk::DescriptorType::UNIFORM_BUFFER
                    },
                    false,
                    0,
                ))
            }
            OP_TYPE_SAMPLER => Some((vk::DescriptorType::SAMPLER, false, 0)),
            OP_TYPE_SAMPLED_IMAGE => Some((vk::DescriptorType::COMBINED_IMAGE_SAMPLER, false, 0)),
            OP_TYPE_IMAGE => {
                let dim = *ty.operands.get(1)?;
                let sampled = *ty.operands.get(5)?;
                let descriptor = if dim == 6 {
                    // Dim.Buffer: a texel buffer.
                    if sampled == 2 {
                        vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    } else {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    }
                } else if sampled == 2 {
                    vk::DescriptorType::STORAGE_IMAGE
                } else {
                    vk::DescriptorType::SAMPLED_IMAGE
                };
                Some((descriptor, false, 0))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(w: &mut Vec<u32>, op: u16, operands: &[u32]) {
        w.push(((operands.len() + 1) as u32) << 16 | u32::from(op));
        w.extend_from_slice(operands);
    }

    /// A minimal module with a 16-byte push block and one storage-buffer
    /// runtime array at set 0 binding 3.
    fn words() -> Vec<u32> {
        let mut w = vec![super::super::d3d12_shader::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0];
        inst(&mut w, OP_TYPE_INT, &[1, 32, 0]);
        inst(&mut w, OP_CONSTANT, &[1, 4, 4]);
        inst(&mut w, OP_TYPE_ARRAY, &[3, 1, 4]);
        inst(&mut w, OP_TYPE_STRUCT, &[5, 3]);
        inst(&mut w, OP_DECORATE, &[5, DECORATION_BLOCK]);
        inst(&mut w, OP_MEMBER_DECORATE, &[5, 0, DECORATION_OFFSET, 0]);
        inst(&mut w, OP_TYPE_POINTER, &[6, STORAGE_PUSH_CONSTANT, 5]);
        inst(&mut w, OP_VARIABLE, &[6, 7, STORAGE_PUSH_CONSTANT]);
        inst(&mut w, OP_TYPE_RUNTIME_ARRAY, &[8, 1]);
        inst(&mut w, OP_TYPE_STRUCT, &[9, 8]);
        inst(&mut w, OP_DECORATE, &[9, DECORATION_BLOCK]);
        inst(&mut w, OP_MEMBER_DECORATE, &[9, 0, DECORATION_OFFSET, 0]);
        inst(&mut w, OP_TYPE_POINTER, &[10, STORAGE_STORAGE_BUFFER, 9]);
        inst(&mut w, OP_VARIABLE, &[10, 11, STORAGE_STORAGE_BUFFER]);
        inst(&mut w, OP_DECORATE, &[11, DECORATION_DESCRIPTOR_SET, 0]);
        inst(&mut w, OP_DECORATE, &[11, DECORATION_BINDING, 3]);
        w
    }

    #[test]
    fn a_module_reflects_its_binding_and_push_block() {
        let reflection = Reflection::of(&words()).expect("well-formed");
        assert_eq!(reflection.push_constant_size, 16);
        let bindings: Vec<_> = reflection.bound_bindings().copied().collect();
        // A storage buffer's runtime array is a member of its Block, not a
        // descriptor array: the variable is one descriptor.
        assert_eq!(
            bindings,
            vec![Binding {
                set: 0,
                binding: 3,
                ty: vk::DescriptorType::STORAGE_BUFFER,
                array: false,
                count: 0,
            }]
        );
    }

    #[test]
    fn a_module_it_cannot_read_is_a_miss() {
        assert!(Reflection::of(&[]).is_none());
        assert!(Reflection::of(&[0xdead_beef; 8]).is_none());
        let mut truncated = words();
        truncated.truncate(6);
        assert!(Reflection::of(&truncated).is_none());
    }

    /// Prints what reflecting a module costs (run with `--nocapture`). The
    /// parse is one pass over the instructions; this fixture is small, a
    /// title module is tens of thousands of words.
    #[test]
    fn reflection_cost() {
        use std::time::Instant;
        let module = words();
        let rounds = 20_000u32;
        let started = Instant::now();
        for _ in 0..rounds {
            let reflection = Reflection::of(&module).expect("well-formed");
            std::hint::black_box(reflection);
        }
        eprintln!(
            "reflection: {:?} per {} words",
            started.elapsed() / rounds,
            module.len()
        );
    }

    #[test]
    fn merging_keeps_a_binding_once() {
        let a = Binding {
            set: 0,
            binding: 0,
            ty: vk::DescriptorType::STORAGE_BUFFER,
            array: false,
            count: 0,
        };
        let mut left = Reflection {
            bindings: vec![a],
            push_constant_size: 4,
        };
        let right = Reflection {
            bindings: vec![
                a,
                Binding {
                    set: 0,
                    binding: 1,
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    array: true,
                    count: 4,
                },
            ],
            push_constant_size: 16,
        };
        left.merge(&right);
        assert_eq!(left.bindings.len(), 2);
        assert_eq!(left.push_constant_size, 16);
        assert_eq!(left.bound_bindings().count(), 2);
    }
}
