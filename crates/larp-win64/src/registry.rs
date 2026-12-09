//! The module registry: mapped images and their exports.
//!
//! The Windows loader keeps a list of loaded modules so that
//! `GetProcAddress` can find an export by name or ordinal and
//! `GetModuleHandle` can find a module by name. This is that list for
//! natively mapped images: [`register`] reads the export directory of a
//! freshly mapped image, and the lookups resolve names against it
//! (including forwarded exports, `"other.dll.function"`).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use larp_pe::ImageInfo;
use larp_pe::layout::dir;

use crate::reader::Reader;

/// Most modules one forwarder chain may pass through.
const MAX_FORWARD_DEPTH: usize = 8;
/// Longest export or forwarder name we accept.
const MAX_NAME: usize = 256;

#[derive(Debug)]
enum Target {
    /// An address in the mapped image.
    Address(usize),
    /// A forwarder: `"dll.function"` or `"dll.#ordinal"`.
    Forward(String),
}

#[derive(Debug)]
struct Module {
    /// Registered names, primary first: the file name and any aliases.
    names: Vec<String>,
    base: usize,
    size: usize,
    exports: HashMap<String, Target>,
    ordinals: HashMap<u16, Target>,
}

static MODULES: Mutex<Vec<Module>> = Mutex::new(Vec::new());

fn modules() -> MutexGuard<'static, Vec<Module>> {
    MODULES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why an image could not be registered.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("an image is already registered at {0:#x}")]
    AlreadyMapped(usize),
    #[error("the export directory is malformed: {0}")]
    Malformed(&'static str),
}

/// Reads the export directory of the image mapped at `base` and registers
/// the module under `name`.
pub(crate) fn register(
    name: &str,
    base: usize,
    size: usize,
    info: &ImageInfo,
    headers: u32,
) -> Result<(), RegistryError> {
    let reader = Reader::new(base, info, headers);
    let mut exports = HashMap::new();
    let mut ordinals = HashMap::new();
    if let Some((rva, directory_size)) = reader.data_directory(dir::EXPORT)
        && rva != 0
        && directory_size != 0
    {
        parse_exports(
            &reader,
            rva,
            directory_size,
            base,
            &mut exports,
            &mut ordinals,
        )?;
    }

    let mut modules = modules();
    if modules.iter().any(|m| m.base == base) {
        return Err(RegistryError::AlreadyMapped(base));
    }
    modules.push(Module {
        names: vec![name.to_owned()],
        base,
        size,
        exports,
        ordinals,
    });
    Ok(())
}

/// Removes the module at `base`; returns the size of its mapping.
pub(crate) fn unregister(base: usize) -> Option<usize> {
    let mut modules = modules();
    let at = modules.iter().position(|m| m.base == base)?;
    Some(modules.remove(at).size)
}

fn parse_exports(
    reader: &Reader,
    rva: u32,
    size: u32,
    base: usize,
    exports: &mut HashMap<String, Target>,
    ordinals: &mut HashMap<u16, Target>,
) -> Result<(), RegistryError> {
    // IMAGE_EXPORT_DIRECTORY: 40 bytes.
    let malformed = |what| RegistryError::Malformed(what);
    let field = |offset: u32| -> Result<u32, RegistryError> {
        let at = rva
            .checked_add(offset)
            .ok_or(malformed("directory RVA overflow"))?;
        reader
            .u32(at)
            .ok_or(malformed("directory outside the image"))
    };
    let table = |base: u32, index: u32, stride: u32| -> Result<u32, RegistryError> {
        let at = u64::from(base) + u64::from(index) * u64::from(stride);
        u32::try_from(at).map_err(|_| malformed("export table RVA overflow"))
    };
    let ordinal_base = field(16)?;
    let functions = field(20)?;
    let names = field(24)?;
    let addresses = field(28)?;
    let name_pointers = field(32)?;
    let name_ordinals = field(36)?;
    // Every function and name entry is at least 2 bytes of the image:
    // reject counts that could only come from a corrupt header before
    // allocating or looping.
    let most = (reader.size() as usize / 2).max(1);
    if functions as usize > most || names as usize > most {
        return Err(malformed("export counts exceed the image"));
    }
    let end = rva
        .checked_add(size)
        .ok_or(malformed("directory RVA overflow"))?;

    // An address inside the export directory is a forwarder string.
    let target = |function: u32| -> Result<Target, RegistryError> {
        if (rva..end).contains(&function) {
            let forward = reader
                .cstr(function, MAX_NAME)
                .ok_or(malformed("forwarder name outside the image"))?;
            Ok(Target::Forward(forward))
        } else if function < reader.size() {
            Ok(Target::Address(base + function as usize))
        } else {
            Err(malformed("export address outside the image"))
        }
    };

    for i in 0..functions {
        let function = reader
            .u32(table(addresses, i, 4)?)
            .ok_or(malformed("function table outside the image"))?;
        if function == 0 {
            continue; // unused ordinal slot
        }
        let ordinal = ordinal_base.wrapping_add(i);
        if let Ok(ordinal) = u16::try_from(ordinal) {
            ordinals.insert(ordinal, target(function)?);
        }
    }
    for i in 0..names {
        let name = reader
            .u32(table(name_pointers, i, 4)?)
            .ok_or(malformed("name table outside the image"))?;
        let index = reader
            .u16(table(name_ordinals, i, 2)?)
            .ok_or(malformed("ordinal table outside the image"))? as u32;
        if index >= functions {
            return Err(malformed("name ordinal past the function table"));
        }
        let function = reader
            .u32(table(addresses, index, 4)?)
            .ok_or(malformed("function table outside the image"))?;
        if function == 0 {
            continue;
        }
        let name = reader
            .cstr(name, MAX_NAME)
            .ok_or(malformed("export name outside the image"))?;
        exports.insert(name, target(function)?);
    }
    Ok(())
}

fn resolve(modules: &[Module], target: &Target, depth: usize) -> Option<usize> {
    if depth > MAX_FORWARD_DEPTH {
        return None;
    }
    match target {
        Target::Address(address) => Some(*address),
        Target::Forward(forward) => {
            let (module, symbol) = forward.rsplit_once('.')?;
            let module = modules
                .iter()
                .find(|m| m.names.iter().any(|n| n.eq_ignore_ascii_case(module)))?;
            let next = match symbol.strip_prefix('#') {
                Some(ordinal) => module.ordinals.get(&ordinal.parse().ok()?)?,
                None => module.exports.get(symbol)?,
            };
            resolve(modules, next, depth + 1)
        }
    }
}

/// `GetProcAddress` by name: the address of export `name` of the image at
/// `base`, following forwarders.
pub fn export(base: usize, name: &str) -> Option<usize> {
    let modules = modules();
    let module = modules.iter().find(|m| m.base == base)?;
    let target = module.exports.get(name)?;
    resolve(&modules, target, 0)
}

/// `GetProcAddress` by ordinal: the address of export `ordinal` of the
/// image at `base`, following forwarders.
pub fn export_ordinal(base: usize, ordinal: u16) -> Option<usize> {
    let modules = modules();
    let module = modules.iter().find(|m| m.base == base)?;
    let target = module.ordinals.get(&ordinal)?;
    resolve(&modules, target, 0)
}

/// `GetModuleHandle` by name: the base of the loaded image registered under
/// `name` (or an alias, or its file stem), case-insensitively.
pub fn module_handle(name: &str) -> Option<usize> {
    let modules = modules();
    modules
        .iter()
        .find(|m| m.names.iter().any(|n| name_matches(n, name)))
        .map(|m| m.base)
}

fn name_matches(registered: &str, wanted: &str) -> bool {
    registered.eq_ignore_ascii_case(wanted)
        || std::path::Path::new(registered)
            .file_stem()
            .is_some_and(|stem| stem.to_string_lossy().eq_ignore_ascii_case(wanted))
}

/// The primary name of the module at `base`.
pub fn module_name(base: usize) -> Option<String> {
    let modules = modules();
    modules
        .iter()
        .find(|m| m.base == base)
        .and_then(|m| m.names.first().cloned())
}

/// Registers `name` as another name of the module at `base` (a title DLL
/// keeps its original name even though the mapped copy has a derived one).
pub fn add_alias(base: usize, name: &str) -> bool {
    let mut modules = modules();
    let Some(module) = modules.iter_mut().find(|m| m.base == base) else {
        return false;
    };
    if !module.names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
        module.names.push(name.to_owned());
    }
    true
}
