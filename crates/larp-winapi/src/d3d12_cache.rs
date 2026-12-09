//! The facade's persistent caches: where they live on disk, how entries are
//! written, and the Vulkan pipeline cache blob.
//!
//! Two caches survive a run, both under the folder `larp-core` resolves
//! (`LARP_CACHE_DIR`, else `<LOCALAPPDATA|XDG_CACHE_HOME|~/.cache>/larp`):
//!
//! - the SPIR-V translations of DXBC containers, beside the host's own
//!   shader translations in `<cache>/shaders/spirv` (the `shader_cache`
//!   module of `larp-gpu` keeps its files in `<cache>/shaders`),
//! - the Vulkan pipeline cache blob, with the compiled pipeline blobs in
//!   `<cache>/pipelines` (`LARP_PIPELINE_CACHE_DIR` names another folder,
//!   as `larp_core::config` reads it for the title's settings).
//!
//! This crate cannot depend on `larp-core` (it is below it in the graph),
//! so it resolves the two folders with the same rules: the environment
//! value trimmed and unquoted, the platform's user cache folder otherwise.
//!
//! Nothing of the title is stored: a translation is keyed by its
//! container's hash and the translator's version, and the pipeline blob is
//! the Vulkan driver's own opaque cache for this adapter and driver.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use larp_vk::device::{AdapterInfo, Device};
use larp_vk::instance::Instance;

/// An environment value as a path: surrounding spaces and quotes go (cmd
/// keeps them: `set LARP_CACHE_DIR="D:\my cache"`), empty is unset.
fn env_path(name: &str) -> Option<PathBuf> {
    let value = std::env::var_os(name)?;
    let value = value.to_str().map_or(value.as_os_str(), |text| {
        OsStr::new(text.trim().trim_matches('"'))
    });
    (!value.is_empty()).then(|| PathBuf::from(value))
}

/// The root of every cache, resolved once: `LARP_CACHE_DIR`, else the
/// platform's user cache folder (`<LOCALAPPDATA|XDG_CACHE_HOME|~/.cache>/larp`),
/// as `larp-core`'s `Config` resolves it.
pub(crate) fn root() -> Option<&'static Path> {
    static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();
    ROOT.get_or_init(|| {
        if let Some(dir) = env_path("LARP_CACHE_DIR") {
            return Some(dir);
        }
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
        Some(base.join("larp"))
    })
    .as_deref()
}

/// Where translated shaders are kept: `<cache>/shaders/spirv`, beside the
/// host's own shader translations (`larp-gpu`'s `shader_cache`).
pub(crate) fn spirv_dir() -> Option<PathBuf> {
    root().map(|root| root.join("shaders").join("spirv"))
}

/// Where compiled pipeline blobs are kept: `LARP_PIPELINE_CACHE_DIR`, else
/// `<cache>/pipelines`, as `larp_core::config` resolves the pipelines
/// folder (the settings file's value is not visible from here).
pub(crate) fn pipelines_dir() -> Option<PathBuf> {
    env_path("LARP_PIPELINE_CACHE_DIR").or_else(|| root().map(|root| root.join("pipelines")))
}

/// Writes `bytes` to `path` atomically: a temporary file beside it, then a
/// rename, so a crash never leaves a torn entry behind (the same scheme
/// `larp-vk`'s `save_pipeline_cache` uses).
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&temporary, bytes)?;
    std::fs::rename(&temporary, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

/// What identifies the Vulkan device a run uses, for the pipeline cache's
/// file name and header: the adapter's name, vendor and device ids and
/// driver version (a driver update makes its blob unusable, so it must not
/// be loaded).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdapterIdentity {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub driver_version: u32,
}

impl AdapterIdentity {
    fn text(&self) -> String {
        format!(
            "{}|{:04x}:{:04x}|{}",
            self.name, self.vendor, self.device, self.driver_version
        )
    }

    fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.text().hash(&mut hasher);
        hasher.finish()
    }

    fn of_adapter(adapter: &AdapterInfo) -> Self {
        Self {
            name: adapter.name.clone(),
            vendor: adapter.vendor_id,
            device: adapter.device_id,
            driver_version: adapter.driver_version,
        }
    }

    fn of_properties(properties: &vk::PhysicalDeviceProperties) -> Self {
        Self {
            name: properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|_| format!("device {:04x}", properties.device_id)),
            vendor: properties.vendor_id,
            device: properties.device_id,
            driver_version: properties.driver_version,
        }
    }
}

/// `larp-vk`'s adapter choice, mirrored so the cache can be named before the
/// device exists: it picks the highest score, NVIDIA first when preferred
/// (`ID3D12Device::new` asks for that), discrete before integrated, and
/// keeps the first on a tie. A mismatch only costs a cache miss (the file's
/// identity is checked again on load); `larp-vk`'s own tests keep it honest.
fn score_device(properties: &vk::PhysicalDeviceProperties) -> u64 {
    let mut score = 0u64;
    if properties.vendor_id == larp_vk::device::VENDOR_NVIDIA {
        score += 10_000;
    }
    score += match properties.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 1_000,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 100,
        _ => 0,
    };
    score
}

/// The adapter [`Device::new`] will pick on `instance` with `prefer_nvidia`
/// set, as its name and driver version identify it.
pub(crate) fn predicted_adapter(instance: &Instance) -> Option<AdapterIdentity> {
    let physical_devices = instance.physical_devices().ok()?;
    let mut best: Option<(u64, AdapterIdentity)> = None;
    for physical in physical_devices {
        // SAFETY: the instance and the physical device it listed are alive.
        let properties = unsafe {
            let mut properties = vk::PhysicalDeviceProperties2::default();
            instance
                .raw()
                .get_physical_device_properties2(physical, &mut properties);
            properties.properties
        };
        if properties.api_version < larp_vk::REQUIRED_API {
            continue;
        }
        // SAFETY: as above.
        let families = unsafe {
            instance
                .raw()
                .get_physical_device_queue_family_properties(physical)
        };
        if !families
            .iter()
            .any(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        {
            continue;
        }
        let score = score_device(&properties);
        match &best {
            Some((best_score, _)) if *best_score >= score => {}
            _ => best = Some((score, AdapterIdentity::of_properties(&properties))),
        }
    }
    best.map(|(_, identity)| identity)
}

/// The pipeline cache files of one folder.
pub(crate) struct PipelineCacheDisk {
    dir: PathBuf,
}

impl PipelineCacheDisk {
    pub(crate) fn open(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn path(&self, identity: &AdapterIdentity) -> PathBuf {
        self.dir.join(format!(
            "vulkan-pipeline-cache-{:016x}.bin",
            identity.digest()
        ))
    }

    /// The cache data kept for `identity`, if a file exists and reads back.
    pub(crate) fn load(&self, identity: &AdapterIdentity) -> Option<Vec<u8>> {
        let bytes = std::fs::read(self.path(identity)).ok()?;
        decode_pipeline_cache(identity, &bytes)
    }

    /// Keeps `data` for `identity`: returns the file written.
    pub(crate) fn save(&self, identity: &AdapterIdentity, data: &[u8]) -> Option<PathBuf> {
        if data.is_empty() {
            return None;
        }
        let path = self.path(identity);
        let bytes = encode_pipeline_cache(identity, data);
        write_atomic(&path, &bytes).ok().map(|()| path)
    }
}

/// The process's pipeline cache folder, if one resolves.
pub(crate) fn pipeline_cache_disk() -> Option<&'static PipelineCacheDisk> {
    static DISK: OnceLock<Option<PipelineCacheDisk>> = OnceLock::new();
    DISK.get_or_init(|| pipelines_dir().map(PipelineCacheDisk::open))
        .as_ref()
}

const PIPELINE_MAGIC: &[u8; 4] = b"LPC1";
/// The file layout's version: entries of other versions are ignored.
const PIPELINE_FORMAT: u32 = 1;

/// Encodes the driver's cache data for `identity`.
fn encode_pipeline_cache(identity: &AdapterIdentity, data: &[u8]) -> Vec<u8> {
    let text = identity.text();
    let mut out = Vec::with_capacity(8 + 2 + text.len() + 8 + data.len() + 8);
    out.extend_from_slice(PIPELINE_MAGIC);
    out.extend_from_slice(&PIPELINE_FORMAT.to_le_bytes());
    out.extend_from_slice(&(text.len() as u16).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
    let checksum = checksum(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    out
}

/// Decodes a pipeline cache file made for `identity`: `None` when it is
/// missing, truncated, corrupt or for another adapter or driver.
fn decode_pipeline_cache(identity: &AdapterIdentity, bytes: &[u8]) -> Option<Vec<u8>> {
    let (body, check) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(check.try_into().ok()?) != checksum(body) {
        return None;
    }
    let mut reader = body;
    if reader.get(..4)? != PIPELINE_MAGIC {
        return None;
    }
    reader = &reader[4..];
    let (format, rest) = reader.split_at_checked(4)?;
    if u32::from_le_bytes(format.try_into().ok()?) != PIPELINE_FORMAT {
        return None;
    }
    reader = rest;
    let (len, rest) = reader.split_at_checked(2)?;
    let (text, rest) = rest.split_at_checked(u16::from_le_bytes(len.try_into().ok()?) as usize)?;
    if text != identity.text().as_bytes() {
        return None;
    }
    let (len, rest) = rest.split_at_checked(8)?;
    let len = usize::try_from(u64::from_le_bytes(len.try_into().ok()?)).ok()?;
    (rest.len() == len).then(|| rest.to_vec())
}

/// A 64-bit checksum of `bytes` (not cryptographic: entries are validated,
/// not trusted). FNV-1a over 8-byte words, so a megabyte costs little.
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        hash = (hash ^ word).wrapping_mul(PRIME);
    }
    for &byte in chunks.remainder() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(PRIME);
    }
    hash
}

/// The pipeline cache data of the device a run will make on `instance`, if a
/// file for its adapter and driver exists and reads back.
///
/// This is passed to `DeviceOptions::pipeline_cache` at device creation; the
/// adapter is predicted before it exists ([`predicted_adapter`]).
pub(crate) fn load_pipeline_cache(instance: &Instance) -> Option<Vec<u8>> {
    let identity = predicted_adapter(instance)?;
    pipeline_cache_disk()?.load(&identity)
}

/// Saves `device`'s pipeline cache for the next run, if it holds anything.
/// Called when the last pipeline state of the process goes and when enough
/// new pipelines were made. Returns the file written.
pub(crate) fn save_pipeline_cache(device: &Device) -> Option<PathBuf> {
    let disk = pipeline_cache_disk()?;
    let identity = AdapterIdentity::of_adapter(device.adapter());
    device
        .pipeline_cache_data()
        .ok()
        .and_then(|data| disk.save(&identity, &data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> AdapterIdentity {
        AdapterIdentity {
            name: "Test Adapter".to_owned(),
            vendor: 0x10de,
            device: 0x2504,
            driver_version: 535 * 1000,
        }
    }

    #[test]
    fn a_pipeline_cache_entry_round_trips() {
        let data = [0u8, 1, 2, 3, 0xff, 0xfe];
        let bytes = encode_pipeline_cache(&identity(), &data);
        assert_eq!(
            decode_pipeline_cache(&identity(), &bytes),
            Some(data.to_vec())
        );
    }

    #[test]
    fn another_adapter_or_a_corrupt_entry_is_a_miss() {
        let bytes = encode_pipeline_cache(&identity(), &[9, 9, 9, 9]);
        let mut other = identity();
        other.driver_version += 1;
        assert_eq!(decode_pipeline_cache(&other, &bytes), None);
        for cut in [0, 1, 4, 10, bytes.len() - 1] {
            assert_eq!(
                decode_pipeline_cache(&identity(), &bytes[..cut]),
                None,
                "truncated to {cut}"
            );
        }
        let mut flipped = bytes.clone();
        let middle = flipped.len() / 2;
        flipped[middle] ^= 0x40;
        assert_eq!(decode_pipeline_cache(&identity(), &flipped), None);
    }

    #[test]
    fn the_adapter_identity_names_the_choice() {
        assert_eq!(identity().text(), "Test Adapter|10de:2504|535000");
        assert_ne!(identity().digest(), {
            let mut other = identity();
            other.name.push(' ');
            other.digest()
        });
    }

    /// The pipeline cache file survives a process-like restart, belongs to
    /// one adapter and driver, and a corrupt one is a miss.
    #[test]
    fn a_pipeline_cache_file_round_trips() {
        let dir = std::env::temp_dir().join(format!(
            "larp-pipeline-cache-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let disk = PipelineCacheDisk::open(dir.clone());
        assert_eq!(disk.save(&identity(), &[]), None, "nothing to save");
        let data = [1u8, 2, 3, 4, 5, 6, 7];
        let path = disk.save(&identity(), &data).expect("saved");
        assert_eq!(
            PipelineCacheDisk::open(dir.clone()).load(&identity()),
            Some(data.to_vec())
        );
        let mut other = identity();
        other.driver_version += 1;
        assert_eq!(disk.load(&other), None, "another driver's blob is not read");
        std::fs::write(&path, b"garbage").expect("write");
        assert_eq!(disk.load(&identity()), None, "a corrupt file is a miss");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The mirrored choice is `larp-vk`'s: on this host, the device it makes
    /// is the one predicted here. (Skipped when there is no Vulkan device.)
    #[test]
    fn the_predicted_adapter_is_the_made_one() {
        let Ok(instance) = Instance::new(&larp_vk::instance::InstanceOptions::from_env()) else {
            eprintln!("skipping: no Vulkan instance");
            return;
        };
        let Some(predicted) = predicted_adapter(&instance) else {
            eprintln!("skipping: no Vulkan device");
            return;
        };
        let Ok(device) = Device::new(
            &instance,
            &larp_vk::device::DeviceOptions {
                prefer_nvidia: true,
                ..Default::default()
            },
        ) else {
            eprintln!("skipping: no Vulkan device");
            return;
        };
        assert_eq!(predicted, AdapterIdentity::of_adapter(device.adapter()));
    }
}
