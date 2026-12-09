//! The shader bridge of pipeline creation: DXIL (a DXBC container) to the
//! SPIR-V a Vulkan pipeline consumes.
//!
//! The title's pipelines carry DXBC containers. [`translate`] runs them
//! through `larp-shader`'s SPIR-V emitter and caches the result by container
//! hash, so a pipeline rebuilt from the same shader translates once. A
//! container the translator does not cover yet is remembered as its error
//! too: it is logged once (with the unsupported operation's name), and the
//! pipeline falls back to a stub.
//!
//! Only the vertex, pixel and compute stages are bridged; hull, domain,
//! geometry, mesh and amplification shaders answer `E_NOTIMPL` from pipeline
//! creation (the Vulkan pipeline builders here take no such stages). SPIR-V
//! blobs never reach this module: pipeline creation hands them straight to
//! `larp-vk`.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::emit::translate_spirv;
use larp_shader::{HwStage, ShaderError};

/// The SPIR-V magic every module starts with.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// What a shader blob is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bytecode {
    /// SPIR-V words (magic [`SPIRV_MAGIC`]).
    Spirv,
    /// A DXBC container (`DXBC`), holding DXIL to translate.
    Dxbc,
    /// Neither: nothing pipeline creation can use.
    Unknown,
}

/// What a shader blob is, by its first bytes.
pub fn sniff(bytes: &[u8]) -> Bytecode {
    if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
    {
        Bytecode::Spirv
    } else if bytes.len() >= 4 && &bytes[..4] == b"DXBC" {
        Bytecode::Dxbc
    } else {
        Bytecode::Unknown
    }
}

/// The pipeline stage a shader blob is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    /// A stage this bridge does not map (hull, domain, geometry, mesh,
    /// amplification): pipeline creation answers `E_NOTIMPL` for it.
    // The facade's pipeline builders take no such stage, so nothing passes
    // it today; it keeps the mapping complete and testable.
    #[allow(dead_code)]
    Other(&'static str),
}

impl Stage {
    /// The hardware stage the program must run as, if the bridge maps it.
    fn hardware(self) -> Option<HwStage> {
        match self {
            Stage::Vertex => Some(HwStage::Vs),
            Stage::Fragment => Some(HwStage::Ps),
            Stage::Compute => Some(HwStage::Cs),
            Stage::Other(_) => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Stage::Vertex => "vertex",
            Stage::Fragment => "pixel",
            Stage::Compute => "compute",
            Stage::Other(name) => name,
        }
    }
}

/// Why [`translate`] returned no SPIR-V.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    /// The stage has no Vulkan stage in this bridge (pipeline creation maps
    /// this to `E_NOTIMPL`).
    UnsupportedStage(&'static str),
    /// The container did not translate (already logged once): the pipeline
    /// stays a stub.
    Failed(CachedError),
}

/// A translation error kept in the cache: `ShaderError` is not cloneable,
/// and every caller of a cached failure gets the same answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CachedError {
    NotDxbc,
    Malformed(&'static str),
    Isa {
        offset: usize,
        reason: &'static str,
    },
    Unsupported {
        offset: usize,
        what: &'static str,
    },
    /// The container's program runs as a different stage than the pipeline
    /// asks for.
    StageMismatch {
        found: HwStage,
        wanted: HwStage,
    },
}

impl From<ShaderError> for CachedError {
    fn from(error: ShaderError) -> Self {
        match error {
            ShaderError::NotDxbc => CachedError::NotDxbc,
            ShaderError::Malformed(reason) => CachedError::Malformed(reason),
            ShaderError::Isa { offset, reason } => CachedError::Isa { offset, reason },
            ShaderError::Unsupported { offset, what } => CachedError::Unsupported { offset, what },
        }
    }
}

impl std::fmt::Display for CachedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CachedError::NotDxbc => write!(f, "not a DXBC container"),
            CachedError::Malformed(reason) => write!(f, "malformed shader: {reason}"),
            CachedError::Isa { offset, reason } => {
                write!(f, "GFX10 code at {offset:#x}: {reason}")
            }
            CachedError::Unsupported { offset, what } => {
                write!(f, "GFX10 code at {offset:#x}: {what} is not supported")
            }
            CachedError::StageMismatch { found, wanted } => {
                write!(f, "the program runs as {found:?}, not {wanted:?}")
            }
        }
    }
}

/// A translated program: the stage it runs as and its SPIR-V words.
#[derive(Clone, Debug)]
struct Translated {
    stage: HwStage,
    words: Vec<u32>,
}

/// One cache slot per container; [`OnceLock`] makes concurrent requests for
/// the same shader wait for one translation instead of racing it.
type Entry = Arc<OnceLock<Result<Translated, CachedError>>>;

static CACHE: OnceLock<Mutex<HashMap<(u64, u64), Entry>>> = OnceLock::new();

fn cache() -> &'static Mutex<HashMap<(u64, u64), Entry>> {
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A 128-bit key of the container: two `DefaultHasher` values, one over the
/// bytes and one over them backwards, so a collision needs agreement on
/// both. Not cryptographic: the cache only tells shaders apart within a run.
fn key(bytes: &[u8]) -> (u64, u64) {
    let mut forward = DefaultHasher::new();
    forward.write_usize(bytes.len());
    forward.write(bytes);
    let mut backward = DefaultHasher::new();
    backward.write_usize(bytes.len());
    backward.write_u64(0x9e37_79b9_7f4a_7c15);
    for chunk in bytes.rchunks(8) {
        backward.write(chunk);
    }
    (forward.finish(), backward.finish())
}

/// Translates a DXBC container to SPIR-V words for `stage`, through the
/// cache. `Err` says what the caller does with it: `E_NOTIMPL` for a stage
/// the bridge does not map, a stub for a translation failure.
pub fn translate(container: &[u8], stage: Stage) -> Result<Vec<u32>, TranslateError> {
    let Some(wanted) = stage.hardware() else {
        return Err(TranslateError::UnsupportedStage(stage.name()));
    };
    let translated = cached(container).map_err(TranslateError::Failed)?;
    if translated.stage != wanted {
        let error = CachedError::StageMismatch {
            found: translated.stage,
            wanted,
        };
        eprintln!("warn: DXIL shader: {error}; leaving a stub pipeline");
        return Err(TranslateError::Failed(error));
    }
    Ok(translated.words)
}

fn cached(container: &[u8]) -> Result<Translated, CachedError> {
    let entry = {
        let mut map = cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.entry(key(container)).or_default().clone()
    };
    entry.get_or_init(|| translate_uncached(container)).clone()
}

/// The one translation of a container: the emitter's answer, logged when it
/// is an error (the cache calls this once per unique container).
fn translate_uncached(container: &[u8]) -> Result<Translated, CachedError> {
    match translate_spirv(container) {
        Ok(shader) => Ok(Translated {
            stage: shader.stage,
            words: shader.words(),
        }),
        Err(error) => {
            let error = CachedError::from(error);
            match &error {
                CachedError::Unsupported { offset, what } => eprintln!(
                    "warn: DXIL shader: {what} at {offset:#x} is not supported by the SPIR-V translator; leaving a stub pipeline"
                ),
                other => eprintln!(
                    "warn: DXIL shader did not translate ({other}); leaving a stub pipeline"
                ),
            }
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed DXBC header with no parts: it parses, then fails for
    /// the missing DXIL part.
    fn empty_container() -> Vec<u8> {
        let mut bytes = vec![0u8; 0x20];
        bytes[0..4].copy_from_slice(b"DXBC");
        bytes[0x18..0x1c].copy_from_slice(&0x20u32.to_le_bytes());
        bytes
    }

    #[test]
    fn sniffing_tells_the_three_kinds_apart() {
        assert_eq!(sniff(&[]), Bytecode::Unknown);
        assert_eq!(sniff(b"DXB"), Bytecode::Unknown);
        assert_eq!(sniff(b"DXBC"), Bytecode::Dxbc);
        assert_eq!(sniff(b"junk"), Bytecode::Unknown);
        assert_eq!(sniff(&SPIRV_MAGIC.to_le_bytes()), Bytecode::Spirv);
        assert_eq!(sniff(&[0x03, 0x02, 0x23, 0x08]), Bytecode::Unknown);
    }

    #[test]
    fn the_stage_mapping_is_vertex_pixel_compute() {
        assert_eq!(Stage::Vertex.hardware(), Some(HwStage::Vs));
        assert_eq!(Stage::Fragment.hardware(), Some(HwStage::Ps));
        assert_eq!(Stage::Compute.hardware(), Some(HwStage::Cs));
        assert_eq!(Stage::Other("hull").hardware(), None);
        assert_eq!(
            translate(&[], Stage::Other("hull")),
            Err(TranslateError::UnsupportedStage("hull"))
        );
    }

    #[test]
    fn the_key_tells_containers_apart() {
        assert_ne!(key(b"one shader"), key(b"another"));
        assert_ne!(key(b"ab"), key(b"ba"));
        assert_eq!(key(b"same"), key(b"same"));
    }

    #[test]
    fn a_translation_failure_is_kept_and_reused() {
        let container = empty_container();
        let first = translate(&container, Stage::Compute);
        assert_eq!(
            first,
            Err(TranslateError::Failed(CachedError::Malformed(
                "no DXIL part"
            )))
        );
        // The second request takes the cached answer, not the translator.
        let second = translate(&container, Stage::Compute);
        assert_eq!(first, second);
        let entry = cache()
            .lock()
            .unwrap()
            .get(&key(&container))
            .cloned()
            .expect("the failure is cached");
        assert!(matches!(entry.get(), Some(Err(CachedError::Malformed(_)))));
    }
}
