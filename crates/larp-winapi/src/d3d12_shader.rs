//! The shader bridge of pipeline creation: DXIL (a DXBC container) to the
//! SPIR-V a Vulkan pipeline consumes.
//!
//! The title's pipelines carry DXBC containers. [`translate`] runs them
//! through `larp-shader`'s SPIR-V emitter and caches the result by container
//! hash, so a pipeline rebuilt from the same shader translates once. The
//! cache is also kept on disk ([`disk`]), so the next run starts with the
//! translations of the last. A container the translator does not cover yet
//! is remembered as its error too: it is logged once (with the unsupported
//! operation's name), and the pipeline falls back to a stub.
//!
//! Only the vertex, pixel and compute stages are bridged; hull, domain,
//! geometry, mesh and amplification shaders answer `E_NOTIMPL` from pipeline
//! creation (the Vulkan pipeline builders here take no such stages). SPIR-V
//! blobs never reach this module: pipeline creation hands them straight to
//! `larp-vk`.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::emit::translate_spirv;
use larp_shader::{HwStage, ShaderError};

#[path = "d3d12_shader_disk.rs"]
mod disk;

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

/// The in-process cache: one slot per container hash.
struct MemoryCache {
    slots: Mutex<HashMap<(u64, u64), Entry>>,
}

impl MemoryCache {
    fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
        }
    }

    /// The slot of `key`, made empty when it does not exist.
    fn slot(&self, key: (u64, u64)) -> Entry {
        self.slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(key)
            .or_default()
            .clone()
    }
}

fn memory() -> &'static MemoryCache {
    static MEMORY: OnceLock<MemoryCache> = OnceLock::new();
    MEMORY.get_or_init(MemoryCache::new)
}

/// Translations run since the start (a cache hit runs none): what the
/// benchmark tests count.
static TRANSLATIONS: AtomicU64 = AtomicU64::new(0);

/// The translations the emitter ran so far.
#[cfg(test)]
pub(crate) fn translation_count() -> u64 {
    TRANSLATIONS.load(Ordering::Relaxed)
}

/// Disk cache lookups that found an entry and those that did not.
static DISK_HITS: AtomicU64 = AtomicU64::new(0);
static DISK_MISSES: AtomicU64 = AtomicU64::new(0);

/// `(hits, misses)` of the disk cache so far.
#[cfg(test)]
pub(crate) fn disk_counts() -> (u64, u64) {
    (
        DISK_HITS.load(Ordering::Relaxed),
        DISK_MISSES.load(Ordering::Relaxed),
    )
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

/// What identifies this translator on disk: the hash of `larp-shader`'s
/// sources, of the switches a translation reads ([`larp_shader::SWITCHES`]),
/// of the loop limit and of the clean-up passes it runs with - the same
/// ingredients `larp-gpu`'s shader cache keys its translations on. A changed
/// translator never serves an old translation; one that did not change keeps
/// them through a rebuild.
fn translator_version() -> u64 {
    static VERSION: OnceLock<u64> = OnceLock::new();
    *VERSION.get_or_init(|| {
        let mut hasher = DefaultHasher::new();
        hasher.write(b"larp-winapi spirv cache 1");
        for source in larp_shader::sources() {
            hasher.write_usize(source.len());
            hasher.write(source.as_bytes());
        }
        hasher.write_u32(larp_shader::emit::loop_limit());
        hasher.write_u32(larp_shader::emit::shader_opt());
        for name in larp_shader::SWITCHES {
            hasher.write(name.as_bytes());
            hasher.write(b"=");
            if let Some(value) = std::env::var_os(name) {
                hasher.write(value.as_encoded_bytes());
            }
            hasher.write(&[0]);
        }
        hasher.finish()
    })
}

/// The rules by hash that apply to the container's program
/// (`larp_shader::emit::rules_for`), folded to 64 bits: a rule edited,
/// added or removed re-translates only the programs it applies to.
fn rules_digest(container: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(&larp_shader::emit::rules_for(container));
    hasher.finish()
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
    cached_with(memory(), disk::cache(), container, translate_uncached)
}

/// [`cached`] over a given memory and disk cache, with `translate` in place
/// of the emitter (so tests can count translations and go without shaders).
fn cached_with(
    memory: &MemoryCache,
    disk: Option<&disk::DiskCache>,
    container: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<Translated, CachedError>,
) -> Result<Translated, CachedError> {
    let key = key(container);
    memory
        .slot(key)
        .get_or_init(|| {
            let disk_key = disk.map(|_| disk::Key {
                container: key,
                version: translator_version(),
                rules: rules_digest(container),
            });
            if let (Some(disk), Some(disk_key)) = (disk, disk_key.as_ref()) {
                match disk.lookup(disk_key) {
                    Some(hit) => {
                        DISK_HITS.fetch_add(1, Ordering::Relaxed);
                        return Ok(hit);
                    }
                    None => {
                        DISK_MISSES.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            let translated = translate(container);
            if let (Some(disk), Some(disk_key), Ok(translated)) =
                (disk, disk_key.as_ref(), &translated)
            {
                disk.store(disk_key, translated);
            }
            translated
        })
        .clone()
}

/// The one translation of a container: the emitter's answer, logged when it
/// is an error (the cache calls this once per unique container).
fn translate_uncached(container: &[u8]) -> Result<Translated, CachedError> {
    TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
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
        let entry = memory().slot(key(&container));
        assert!(matches!(entry.get(), Some(Err(CachedError::Malformed(_)))));
    }

    /// A folder of this test's own under the system's temporary folder.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-shader-disk-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn fake(n: u32) -> Translated {
        Translated {
            stage: HwStage::Cs,
            words: vec![SPIRV_MAGIC, n, n + 1],
        }
    }

    /// (a) A translation runs once; the same request, and one from a fresh
    /// memory cache (a restart), run none.
    #[test]
    fn a_translation_is_made_once_then_served_from_disk() {
        let dir = scratch("hit");
        let container = b"a container the counting translator knows";
        let calls = AtomicU64::new(0);

        let disk = disk::DiskCache::open(dir.clone());
        let memory = MemoryCache::new();
        let first = cached_with(&memory, Some(&disk), container, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(fake(41))
        })
        .expect("translated");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.words, fake(41).words);

        // The same memory cache answers without the translator or the disk.
        let again = cached_with(&memory, Some(&disk), container, |_| {
            panic!("translated again")
        })
        .expect("from memory");
        assert_eq!(again.words, first.words);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // A fresh memory cache (the next run) reads the disk entry.
        let memory = MemoryCache::new();
        let disk = disk::DiskCache::open(dir.clone());
        let from_disk = cached_with(&memory, Some(&disk), container, |_| {
            panic!("the disk cache did not serve the translation")
        })
        .expect("from disk");
        assert_eq!(from_disk.words, first.words);
        assert_eq!(from_disk.stage, first.stage);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // A failed translation is not kept on disk.
        let dir = scratch("failure");
        let disk = disk::DiskCache::open(dir.clone());
        let memory = MemoryCache::new();
        let failure = cached_with(&memory, Some(&disk), &empty_container(), |_| {
            Err(CachedError::Malformed("no DXIL part"))
        });
        assert!(failure.is_err());
        assert_eq!(
            std::fs::read_dir(&dir)
                .map(|entries| entries.count())
                .unwrap_or(0),
            0,
            "nothing written for a failure"
        );
    }

    /// Prints what the cache paths cost (run with `--nocapture`): a memory
    /// hit, a disk hit, and a disk miss of a container. A real container
    /// needs game data (the translator eats the console's XDAT native code),
    /// so `translate` is a stand-in and these are the caching layers' costs.
    #[test]
    fn cache_path_costs() {
        use std::time::Instant;

        let dir = scratch("costs");
        let disk = disk::DiskCache::open(dir.clone());
        let container = b"a container, for the cache's costs";
        let memory = MemoryCache::new();
        cached_with(&memory, Some(&disk), container, |_| Ok(fake(9))).expect("miss");

        let rounds = 2_000;
        let started = Instant::now();
        for _ in 0..rounds {
            cached_with(&memory, Some(&disk), container, |_| panic!("memory miss")).expect("hit");
        }
        let memory_hit = started.elapsed() / rounds;

        let started = Instant::now();
        for _ in 0..rounds {
            let memory = MemoryCache::new();
            cached_with(&memory, Some(&disk), container, |_| panic!("disk miss")).expect("hit");
        }
        let disk_hit = started.elapsed() / rounds;

        let started = Instant::now();
        for _ in 0..rounds {
            let memory = MemoryCache::new();
            let _ = cached_with(&memory, Some(&disk), b"another container", |_| {
                Err(CachedError::Malformed("no DXIL part"))
            });
        }
        let disk_miss = started.elapsed() / rounds;

        eprintln!(
            "cache costs: memory hit {memory_hit:?}, disk hit {disk_hit:?}, disk miss {disk_miss:?}"
        );
        let (hits, misses) = disk_counts();
        eprintln!(
            "cache counts: {} translations, {hits} disk hits, {misses} disk misses",
            translation_count()
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
