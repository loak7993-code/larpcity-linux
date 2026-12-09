//! Translated shaders kept on disk: the SPIR-V words of a DXBC container,
//! keyed by the container's hash, the translator's version and the rules by
//! hash that apply to its program, so a changed translator or a changed rule
//! never serves an old translation.
//!
//! The translator's version hashes what `larp-shader` exposes of itself
//! (its sources, the switches a translation reads, the loop limit and the
//! clean-up passes), the way `larp-gpu`'s `shader_cache` keys its own
//! translations; the rules come from `larp_shader::emit::rules_for`.
//!
//! Entries are written atomically (a temporary file, then a rename) and read
//! back defensively: a missing, truncated, corrupt or foreign entry is a
//! miss, never an error, and the shader is translated again. A size cap
//! keeps the folder bounded, pruning the least recently used entries (by
//! modification time) first.
//!
//! Only translated shader code is stored, keyed by its hash: nothing of the
//! title, same policy as `larp-gpu`'s shader cache.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::HwStage;

use super::SPIRV_MAGIC;
use super::Translated;

/// The entry format: its magic and version. A change to the layout bumps
/// the version (old entries then miss).
const MAGIC: &[u8; 4] = b"LSV1";
const FORMAT: u32 = 1;
/// The most SPIR-V words an entry may hold (256 MiB): a larger length field
/// is corruption.
const MAX_WORDS: u32 = 1 << 26;
/// The folder's cap: 512 MiB.
const DEFAULT_CAP: u64 = 512 * 1024 * 1024;
/// How many stores go by between prunes of the folder.
const PRUNE_EVERY: u64 = 64;

/// The stages as the entry stores them: the `larp-shader` stage, in the order
/// `larp-gpu`'s shader cache numbers them.
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn stage_code(stage: HwStage) -> Option<u32> {
    STAGES
        .iter()
        .position(|&known| known == stage)
        .map(|index| index as u32)
}

fn stage_of(code: u32) -> Option<HwStage> {
    STAGES.get(code as usize).copied()
}

/// What a disk entry is looked up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    /// The container's 128-bit hash ([`super::key`]).
    pub container: (u64, u64),
    /// The translator's version ([`super::translator_version`]).
    pub version: u64,
    /// The rules by hash that apply to the container's program
    /// (`larp_shader::emit::rules_for`), folded to 64 bits.
    pub rules: u64,
}

impl Key {
    /// The entry's file name, a 64-bit digest of the whole key (the entry
    /// stores the key itself, so a name collision only costs a re-translation).
    fn digest(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.container.hash(&mut hasher);
        self.version.hash(&mut hasher);
        self.rules.hash(&mut hasher);
        hasher.finish()
    }
}

/// The translations kept in one folder.
pub(crate) struct DiskCache {
    dir: PathBuf,
    cap: u64,
    prune_every: u64,
    stores: AtomicU64,
}

impl DiskCache {
    pub(crate) fn open(dir: PathBuf) -> Self {
        Self {
            dir,
            cap: DEFAULT_CAP,
            prune_every: PRUNE_EVERY,
            stores: AtomicU64::new(0),
        }
    }

    /// A cache of another folder and cap (tests).
    #[cfg(test)]
    pub(crate) fn with_cap(dir: PathBuf, cap: u64) -> Self {
        Self {
            dir,
            cap,
            prune_every: 1,
            stores: AtomicU64::new(0),
        }
    }

    fn path(&self, key: &Key) -> PathBuf {
        self.dir.join(format!("{:016x}.spv", key.digest()))
    }

    /// The entry of `key`, if the folder holds one that reads back.
    pub(crate) fn lookup(&self, key: &Key) -> Option<Translated> {
        let path = self.path(key);
        let bytes = std::fs::read(&path).ok()?;
        let translated = decode(key, &bytes)?;
        // Least recently used first when pruning: a hit is a use.
        if let Ok(file) = std::fs::File::options().write(true).open(&path) {
            let _ = file.set_modified(std::time::SystemTime::now());
        }
        Some(translated)
    }

    /// Writes the translation of `key` for the next run.
    pub(crate) fn store(&self, key: &Key, translated: &Translated) {
        let Some(bytes) = encode(key, translated) else {
            return;
        };
        if super::super::d3d12_cache::write_atomic(&self.path(key), &bytes).is_err() {
            return;
        }
        if (self.stores.fetch_add(1, Ordering::Relaxed) + 1) % self.prune_every == 0 {
            self.prune();
        }
    }

    /// Deletes the oldest entries until the folder is at most `cap` bytes.
    fn prune(&self) {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
        let mut total = 0u64;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|extension| extension != "spv") {
                continue;
            }
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            let modified = metadata.modified().unwrap_or(std::time::UNIX_EPOCH);
            total += metadata.len();
            files.push((modified, metadata.len(), path));
        }
        if total <= self.cap {
            return;
        }
        files.sort_by_key(|(modified, _, _)| *modified);
        for (_, size, path) in files {
            if total <= self.cap {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total -= size;
            }
        }
    }
}

/// The process's disk cache, if a cache folder resolves.
pub(crate) fn cache() -> Option<&'static DiskCache> {
    static CACHE: OnceLock<Option<DiskCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| super::super::d3d12_cache::spirv_dir().map(DiskCache::open))
        .as_ref()
}

fn encode(key: &Key, translated: &Translated) -> Option<Vec<u8>> {
    let stage = stage_code(translated.stage)?;
    let count = u32::try_from(translated.words.len()).ok()?;
    if count == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(4 + 4 + 8 * 4 + 8 + count as usize * 4 + 8);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT.to_le_bytes());
    out.extend_from_slice(&key.container.0.to_le_bytes());
    out.extend_from_slice(&key.container.1.to_le_bytes());
    out.extend_from_slice(&key.version.to_le_bytes());
    out.extend_from_slice(&key.rules.to_le_bytes());
    out.extend_from_slice(&stage.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    for word in &translated.words {
        out.extend_from_slice(&word.to_le_bytes());
    }
    let checksum = super::super::d3d12_cache::checksum(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Some(out)
}

/// Little-endian reads that never go past the entry: a truncated one is a
/// miss.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

fn decode(key: &Key, bytes: &[u8]) -> Option<Translated> {
    let (body, check) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(check.try_into().ok()?) != super::super::d3d12_cache::checksum(body) {
        return None;
    }
    let mut reader = Reader(body);
    if reader.take(4)? != MAGIC {
        return None;
    }
    if reader.u32()? != FORMAT {
        return None;
    }
    let container = (reader.u64()?, reader.u64()?);
    let version = reader.u64()?;
    let rules = reader.u64()?;
    if container != key.container || version != key.version || rules != key.rules {
        return None;
    }
    let stage = stage_of(reader.u32()?)?;
    let count = reader.u32()?;
    if count == 0 || count > MAX_WORDS {
        return None;
    }
    let words_bytes = reader.take(count as usize * 4)?;
    let words: Vec<u32> = words_bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("4 bytes")))
        .collect();
    if !reader.0.is_empty() || words[0] != SPIRV_MAGIC {
        return None;
    }
    Some(Translated { stage, words })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-spirv-cache-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn key(n: u64) -> Key {
        Key {
            container: (n, !n),
            version: 0xabcd,
            rules: n * 3,
        }
    }

    fn translated(n: u32) -> Translated {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, n];
        words.resize(8, n);
        Translated {
            stage: HwStage::Cs,
            words,
        }
    }

    /// A cache written by one instance reads back from a fresh one: the
    /// translation survives a process-like restart.
    #[test]
    fn an_entry_survives_a_restart() {
        let dir = scratch("restart");
        let first = DiskCache::open(dir.clone());
        first.store(&key(1), &translated(7));
        drop(first);

        let next = DiskCache::open(dir.clone());
        let read = next.lookup(&key(1)).expect("the entry reads back");
        assert_eq!(read.stage, HwStage::Cs);
        assert_eq!(read.words, translated(7).words);
        // Another key, or another translator version, is another entry.
        assert!(next.lookup(&key(2)).is_none());
        let mut other = key(1);
        other.version += 1;
        assert!(next.lookup(&other).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_corrupt_or_truncated_entry_is_a_miss() {
        let dir = scratch("corrupt");
        let cache = DiskCache::open(dir.clone());
        let k = key(3);
        cache.store(&k, &translated(1));
        let path = cache.path(&k);
        let good = std::fs::read(&path).expect("the entry");

        // Truncated at every interesting length.
        for cut in [0, 1, 4, 20, good.len() - 1] {
            std::fs::write(&path, &good[..cut]).expect("write");
            assert!(cache.lookup(&k).is_none(), "truncated to {cut}");
        }
        // A flipped word in the middle.
        let mut flipped = good.clone();
        let middle = flipped.len() / 2;
        flipped[middle] ^= 1;
        std::fs::write(&path, &flipped).expect("write");
        assert!(cache.lookup(&k).is_none());
        // Garbage of the right length.
        std::fs::write(&path, vec![0x5a; good.len()]).expect("write");
        assert!(cache.lookup(&k).is_none());
        // And the intact entry still reads.
        std::fs::write(&path, &good).expect("write");
        assert!(cache.lookup(&k).is_some());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The folder is capped: storing past it deletes the oldest entries
    /// first.
    #[test]
    fn the_size_cap_prunes_the_oldest() {
        let dir = scratch("prune");
        std::fs::create_dir_all(&dir).expect("the folder");
        // Each entry is 8 words: a bit over 100 bytes.
        let one = encode(&key(1), &translated(1)).expect("encoded").len() as u64;
        let cache = DiskCache::with_cap(dir.clone(), one * 2 + one / 2);
        for n in 1..=4 {
            cache.store(&key(n), &translated(n as u32));
            // Distinct modification times, oldest first.
            let path = cache.path(&key(n));
            if let Ok(file) = std::fs::File::options().write(true).open(&path) {
                let _ = file
                    .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(n * 10));
            }
        }
        let total: u64 = std::fs::read_dir(&dir)
            .expect("the folder")
            .flatten()
            .map(|entry| entry.metadata().map(|m| m.len()).unwrap_or(0))
            .sum();
        assert!(total <= cache.cap, "{total} bytes left, cap {}", cache.cap);
        // The newest two survive, the oldest are gone.
        assert!(cache.lookup(&key(4)).is_some());
        assert!(cache.lookup(&key(3)).is_some());
        assert!(cache.lookup(&key(1)).is_none());
        assert!(cache.lookup(&key(2)).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Prints the cost of an entry's write and read (run with `--nocapture`),
    /// for entry sizes around a translated shader's.
    #[test]
    fn entry_costs() {
        use std::time::Instant;

        for words in [1_024usize, 16 * 1_024, 256 * 1_024] {
            let dir = scratch(&format!("costs-{words}"));
            let cache = DiskCache::open(dir.clone());
            let mut big = translated(1);
            big.words.resize(words, 7);
            let rounds: u32 = if words > 100_000 { 20 } else { 100 };
            let started = Instant::now();
            for n in 0..rounds {
                cache.store(
                    &Key {
                        container: (u64::from(n), 0),
                        ..key(1)
                    },
                    &big,
                );
            }
            let store = started.elapsed() / rounds;
            let started = Instant::now();
            for n in 0..rounds {
                cache
                    .lookup(&Key {
                        container: (u64::from(n), 0),
                        ..key(1)
                    })
                    .expect("stored");
            }
            let lookup = started.elapsed() / rounds;
            eprintln!(
                "{} KiB entry: store {store:?}, lookup {lookup:?}",
                words * 4 / 1024
            );
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
