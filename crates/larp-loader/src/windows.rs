//! Loading a prepared image as a real Windows module and binding it, or
//! mapping it natively on Linux (see `larp-win64`).

use std::collections::HashSet;
#[cfg(windows)]
use std::ffi::CString;
use std::ffi::c_void;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use anyhow::{Context, Result, bail};
use larp_pe::{ImageInfo, ImportSymbol};
#[cfg(windows)]
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::Foundation::HMODULE;
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::thunks::{ImportSite, ThunkBlock, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

/// A title image mapped into this process. A clone names the same mapping
/// (no reference of its own): unload one copy only.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    module: HMODULE,
    path: PathBuf,
    info: ImageInfo,
}

// SAFETY: HMODULE is a process-wide handle (the base address); using it from
// any thread is fine.
unsafe impl Send for LoadedImage {}
// SAFETY: as above; `LoadedImage` has no interior mutability.
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

/// Outcome of [`LoadedImage::bind_imports`].
#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

/// Writes the prepared copy into `dir` and maps it with the Windows loader
/// on Windows; on Linux the native mapper maps the prepared bytes directly
/// (and `dir` is unused).
///
/// `dir` receives derived game data, so it must be outside the repository.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    #[cfg(windows)]
    {
        larp_core::ensure_outside_repo(dir)?;
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let path = dir.join(prepared.file_name());
        write_if_changed(&path, &prepared.bytes)?;

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated path. The image has no entry
        // point and no imports, so loading it runs no title code.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
        if module.is_null() {
            bail!(
                "LoadLibraryExW({}) failed: {}{}",
                path.display(),
                std::io::Error::last_os_error(),
                if prepared.info.has_relocations {
                    ""
                } else {
                    " (image has no relocations; its preferred base may be taken)"
                }
            );
        }
        let loaded = LoadedImage {
            module,
            path,
            info: prepared.info.clone(),
        };
        // A DLL indexes its TLS properly; only an exe assumes index 0.
        if !loaded.info.is_dll() {
            // SAFETY: just mapped, and no title code has run.
            unsafe { crate::tls::redirect(loaded.base(), &loaded.info) }?;
        }
        tracing::debug!(
            base = format_args!("{:#x}", loaded.base()),
            preferred = format_args!("{:#x}", loaded.info.image_base),
            path = %loaded.path.display(),
            "image mapped"
        );
        crate::threads::mapped(&loaded);
        return Ok(loaded);
    }

    #[cfg(not(windows))]
    {
        // No copy on disk and no Windows loader: the native mapper reserves,
        // copies, relocates and protects the prepared bytes itself.
        let _ = dir;
        let image = larp_win64::map_image(&prepared.bytes, &prepared.file_name())
            .with_context(|| format!("mapping {}", prepared.file_name()))?;
        let loaded = LoadedImage {
            // The image's base address is its module handle.
            module: image.base() as HMODULE,
            path: PathBuf::from(prepared.file_name()),
            info: prepared.info.clone(),
        };
        // The main image is what PEB.ImageBaseAddress names (a title DLL is
        // not).
        if !loaded.info.is_dll() {
            larp_win64::teb::set_main_image_base(loaded.base());
        }
        // Static TLS and the .pdata exception table of the mapped image.
        larp_win64::tls::register_image(loaded.base(), &loaded.info)
            .with_context(|| format!("registering the TLS of {}", prepared.file_name()))?;
        larp_win64::seh::register_image(loaded.base(), &loaded.info);
        tracing::debug!(
            base = format_args!("{:#x}", loaded.base()),
            preferred = format_args!("{:#x}", loaded.info.image_base),
            path = %loaded.path.display(),
            "image mapped natively"
        );
        crate::threads::mapped(&loaded);
        return Ok(loaded);
    }
}

/// Maps the DLLs the title ships in `title_dir` that `main` imports,
/// directly or through each other, in initialisation order (dependencies
/// first). Only DLL names `wanted` accepts are considered, so DLLs the host
/// or our runtime provide stay with them. Imports are not bound.
pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_imports(main, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

/// Maps the DLL `name` from `title_dir` like [`load_title_dlls`] does, with
/// the title DLLs it imports (dependencies first, `name` last); empty if
/// `wanted` refuses it or the folder has no such file. For DLLs a title
/// loads itself; `wanted` must refuse those already mapped.
pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_dll(name, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    Ok(())
}

/// Finds `name` in `dir`: the exact spelling first, then each path
/// component case-insensitively (Windows' loader is case-insensitive).
///
/// The returned path keeps the spelling on disk, which is what the mapped
/// copy and the registry entry want.
fn title_dll_path(dir: &Path, name: &str) -> Result<Option<PathBuf>> {
    let exact = dir.join(name);
    if exact.is_file() {
        return Ok(Some(exact));
    }
    let mut parts = Vec::new();
    for component in Path::new(name).components() {
        match component {
            std::path::Component::Normal(part) => parts.push(part.to_os_string()),
            // A rooted or parent-relative name is not a title DLL path.
            std::path::Component::CurDir => {}
            _ => return Ok(None),
        }
    }
    if parts.is_empty() {
        return Ok(None);
    }
    let mut current = dir.to_path_buf();
    for (index, part) in parts.iter().enumerate() {
        let leaf = index + 1 == parts.len();
        match match_component(&current, part, leaf)? {
            Some(path) => current = path,
            None => return Ok(None),
        }
    }
    Ok(current.is_file().then_some(current))
}

/// One component of a case-insensitive lookup: the exact spelling when the
/// directory has it, otherwise the only spelling that matches ignoring case.
fn match_component(dir: &Path, part: &std::ffi::OsStr, leaf: bool) -> Result<Option<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("listing {}", dir.display())),
    };
    let mut exact = None;
    let mut folded = None;
    for entry in entries {
        let entry = entry?;
        if !entry.file_name().eq_ignore_ascii_case(part) {
            continue;
        }
        let path = entry.path();
        if leaf {
            if !path.is_file() {
                continue;
            }
        } else if !path.is_dir() {
            continue;
        }
        if entry.file_name() == part {
            exact = Some(path);
            break;
        }
        anyhow::ensure!(
            folded.is_none(),
            "ambiguous path component {} in {}",
            part.to_string_lossy(),
            dir.display()
        );
        folded = Some(path);
    }
    Ok(exact.or(folded))
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn title_dll_lookup_keeps_the_case_on_disk() {
    let dir = std::env::temp_dir().join(format!("larp-dll-case-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("SubDir")).unwrap();
    let dll = dir.join("Example.DLL");
    std::fs::write(&dll, []).unwrap();
    let nested = dir.join("SubDir").join("Nested.dll");
    std::fs::write(&nested, []).unwrap();
    // The exact spelling wins; otherwise each component is matched ignoring
    // case and the on-disk spelling is returned.
    assert_eq!(title_dll_path(&dir, "Example.DLL").unwrap(), Some(dll.clone()));
    assert_eq!(title_dll_path(&dir, "EXAMPLE.dll").unwrap(), Some(dll));
    assert_eq!(title_dll_path(&dir, "subdir/NESTED.DLL").unwrap(), Some(nested));
    assert_eq!(title_dll_path(&dir, "subdir/Missing.dll").unwrap(), None);
    assert_eq!(title_dll_path(&dir, "missing.dll").unwrap(), None);
    std::fs::remove_dir_all(dir).unwrap();
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let key = name.to_ascii_lowercase();
    if !seen.insert(key.clone()) || !wanted(&key) {
        return Ok(());
    }
    let Some(path) = title_dll_path(dirs.0, name)? else { return Ok(()) };
    let name = path.strip_prefix(dirs.0).unwrap_or(&path).to_string_lossy().into_owned();
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = prepare(&original).with_context(|| format!("preparing {}", path.display()))?;
    let image = load(&prepared, dirs.1).with_context(|| format!("loading {}", path.display()))?;
    // The mapped copy has a derived file name; the title knows the DLL by
    // its original one.
    #[cfg(not(windows))]
    larp_win64::add_alias(image.base(), &name);
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((name, image));
    Ok(())
}

/// Resolves through `inner`, then through the exports of the title's DLLs.
pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

#[cfg(windows)]
fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    if std::fs::read(path).is_ok_and(|existing| existing == bytes) {
        return Ok(());
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

/// The ABI of title functions we call. On Windows `extern "system"` is the
/// Windows convention; on Linux it is SysV, so the native path names Win64.
#[cfg(windows)]
type TitleEntry = unsafe extern "system" fn(*mut c_void) -> u32;
#[cfg(not(windows))]
type TitleEntry = larp_win64::abi::Entry;

#[cfg(windows)]
type TitleDllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
#[cfg(not(windows))]
type TitleDllMain = larp_win64::abi::DllMain;

#[cfg(windows)]
type TitleTlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
#[cfg(not(windows))]
type TitleTlsCallback = larp_win64::abi::TlsCallback;

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.module as usize
    }

    /// Parsed from the original image (imports, entry point, TLS callbacks).
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Address of an export of the image, if it has one by that name.
    pub fn export(&self, name: &str) -> Option<usize> {
        #[cfg(windows)]
        {
            let name = CString::new(name).ok()?;
            // SAFETY: valid module handle and NUL-terminated name.
            return unsafe { GetProcAddress(self.module, name.as_ptr().cast()) }
                .map(|f| f as *const () as usize);
        }
        #[cfg(not(windows))]
        {
            larp_win64::export(self.base(), name)
        }
    }

    /// Address of an export, by name or ordinal.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            ImportSymbol::Ordinal(o) => {
                #[cfg(windows)]
                {
                    // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
                    return unsafe { GetProcAddress(self.module, *o as usize as _) }
                        .map(|f| f as *const () as usize);
                }
                #[cfg(not(windows))]
                {
                    larp_win64::export_ordinal(self.base(), *o)
                }
            }
        }
    }

    /// Fills every IAT slot of the image.
    ///
    /// Each import goes to `resolver`; whatever it cannot resolve gets an
    /// unimplemented-import stub that behaves according to `policy`.
    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Delay-load slots are bound eagerly too, so the title's own
        // delay-load helper (which would ask the host) never runs.
        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        self.write_slots(&slots)?;
        Ok(report)
    }

    /// The IAT slot (RVA) of the import of a DLL whose name holds `dll`
    /// (any case) and whose symbol name holds `symbol`, and the address it
    /// was bound to; None if the image has no such import.
    pub fn bound_import(&self, dll: &str, symbol: &str) -> Option<(u32, usize)> {
        let dll = dll.to_ascii_lowercase();
        let entry = self
            .info
            .imports
            .iter()
            .filter(|m| m.dll.to_ascii_lowercase().contains(&dll))
            .flat_map(|m| &m.entries)
            .find(
                |e| matches!(&e.symbol, ImportSymbol::Name { name, .. } if name.contains(symbol)),
            )?;
        let slot = (self.base() + entry.iat_slot_rva as usize) as *const u64;
        // SAFETY: the parser only yields slots inside the image, which are
        // readable once mapped.
        Some((entry.iat_slot_rva, unsafe { slot.read_volatile() } as usize))
    }

    /// Puts `hook` in the IAT slot [`Self::bound_import`] finds, once
    /// imports are bound; returns what the slot held (the function to call
    /// on). None if the image has no such import. The title must not run
    /// yet.
    pub fn hook_import(&self, dll: &str, symbol: &str, hook: usize) -> Result<Option<usize>> {
        let Some((rva, original)) = self.bound_import(dll, symbol) else {
            return Ok(None);
        };
        self.write_slots(&[(rva, hook)])?;
        Ok(Some(original))
    }

    fn in_code(&self, rva: u32, len: u32) -> Option<bool> {
        const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
        let end = rva.checked_add(len)?;
        self.info
            .sections
            .iter()
            .find(|section| {
                let section_end = section.rva.checked_add(section.virtual_size);
                rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
            })
            .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
    }

    fn pointer_slot(&self, rva: u32) -> Result<*mut usize, SlotError> {
        if !rva
            .checked_add(8)
            .is_some_and(|end| end <= self.info.size_of_image)
        {
            return Err(SlotError::OutsideImage { rva });
        }
        if !rva.is_multiple_of(8) {
            return Err(SlotError::Misaligned { rva });
        }
        if self.in_code(rva, 8) != Some(false) {
            return Err(SlotError::NotData { rva });
        }
        Ok((self.base() + rva as usize) as *mut usize)
    }

    /// The address of the code at `rva`, in a code section.
    pub fn code_address(&self, rva: u32) -> Result<usize, SlotError> {
        if rva >= self.info.size_of_image {
            return Err(SlotError::OutsideImage { rva });
        }
        if self.in_code(rva, 1) != Some(true) {
            return Err(SlotError::NotCode { rva });
        }
        Ok(self.base() + rva as usize)
    }

    /// The pointer in the slot at `rva`, read before a hook is placed there.
    ///
    /// # Safety
    /// No title thread runs yet, and the slot's page is readable.
    pub unsafe fn read_pointer(&self, rva: u32) -> Result<usize, SlotError> {
        let slot = self.pointer_slot(rva)?;
        Ok(unsafe { slot.read_volatile() })
    }

    /// Puts `pointer` in the slot at `rva`, for a hook placed before the
    /// title runs.
    ///
    /// # Safety
    /// No title thread runs yet.
    pub unsafe fn write_pointer(&self, rva: u32, pointer: usize) -> Result<(), SlotError> {
        let slot = self.pointer_slot(rva)?;
        unsafe { write_slot(slot, rva, pointer) }
    }

    /// Protects and restores each slot on its own: import tables can sit in
    /// sections with different protections (delay-load tables in `.didat`).
    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        for &(rva, address) in slots {
            let slot = (self.base() + rva as usize) as *mut u64;
            let mut old = 0;
            // SAFETY: the parser only yields slots inside the image.
            if unsafe { VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut old) } == 0 {
                bail!(
                    "VirtualProtect(IAT slot {rva:#x}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: inside the image, now writable, 8-byte aligned by the PE format.
            unsafe { slot.write_volatile(address as u64) };
            let mut ignored = 0;
            // SAFETY: restoring the protection we just changed.
            unsafe { VirtualProtect(slot as *const c_void, 8, old, &mut ignored) };
        }
        Ok(())
    }

    /// Calls the image's TLS callbacks with `reason` (e.g. `DLL_PROCESS_ATTACH`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, std::ptr::null_mut()) }
    }

    /// # Safety
    /// See [`Self::run_tls_callbacks`].
    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        #[cfg(not(windows))]
        {
            // The thread's static-TLS block for this image must exist before
            // its callbacks read gs:[0x58][index] (a DLL attached after the
            // thread started has none yet).
            if let Err(error) = larp_win64::tls::attach_for_current_thread(self.base()) {
                tracing::warn!(
                    base = format_args!("{:#x}", self.base()),
                    %error,
                    "static TLS could not be attached to this thread"
                );
            }
        }
        for &rva in &tls.callback_rvas {
            // SAFETY: the RVA came from the image's own TLS directory.
            let callback: TitleTlsCallback =
                unsafe { std::mem::transmute(self.base() + rva as usize) };
            // SAFETY: the caller guarantees imports are bound.
            unsafe { callback(self.module, reason, reserved) };
        }
    }

    /// Initialises a DLL as the Windows loader would: its TLS callbacks,
    /// then `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every
    /// thread start and end (see `threads`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first, and the DLLs this one
    /// depends on attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: forwarded from the caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        crate::threads::attached(self.base());
        Ok(())
    }

    /// `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
    /// `DllMain`); the image hears of no more threads.
    ///
    /// # Safety
    /// Runs title code. The image must have been attached (or its attach
    /// failed), and no other thread may be using it.
    pub unsafe fn detach(&self) {
        crate::threads::detached(self.base());
        // SAFETY: forwarded from the caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, std::ptr::null_mut()) };
    }

    /// Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
    /// the image is a DLL with an entry point, its `DllMain`, whose result
    /// is returned. `reserved` is the entry points' third argument.
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        // SAFETY: the entry RVA came from the original image header.
        let main: TitleDllMain =
            unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(self.module, reason, reserved) })
    }

    /// Starts the title: on a new thread with the stack size from the image
    /// header, attaches `dlls` in order (see [`Self::attach`]), runs the
    /// image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its original entry
    /// point. `on_start` runs first on that thread, before any title code.
    /// Returns the thread so the caller can join it.
    ///
    /// # Safety
    /// Runs title code. Imports of the image and of `dlls` must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
        on_start: fn(),
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                // The Windows execution environment of this thread: a TEB
                // (GS), the process's PEB, static TLS for every mapped image,
                // and the signal bridge for SEH.
                #[cfg(not(windows))]
                let _environment = larp_win64::teb::install_main()
                    .context("installing the Windows thread environment")?;
                #[cfg(not(windows))]
                let _alt_stack = larp_win64::seh::install_for_thread()
                    .context("installing the exception bridge")?;
                on_start();
                #[cfg(all(feature = "diagnostics", windows))]
                crate::tls_watch::arm_this_thread();
                for (name, dll) in &dlls {
                    // SAFETY: forwarded from the caller of `spawn_main`.
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                // SAFETY: forwarded from the caller of `spawn_main`.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                crate::threads::attached(self.base());
                // SAFETY: the entry RVA came from the original image header.
                let entry: TitleEntry =
                    unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
                // SAFETY: forwarded from the caller of `spawn_main`.
                Ok(unsafe { entry(std::ptr::null_mut()) })
            })
            .context("spawning title main thread")
    }

    /// Unmaps the image.
    ///
    /// # Safety
    /// No title code may be running or run later, and no pointer into the
    /// image may be used afterwards.
    pub unsafe fn unload(self) {
        crate::threads::unmapped(self.base());
        #[cfg(windows)]
        // SAFETY: guaranteed by the caller.
        unsafe {
            FreeLibrary(self.module)
        };
        #[cfg(not(windows))]
        // SAFETY: guaranteed by the caller.
        unsafe {
            larp_win64::tls::unregister_image(self.base());
            larp_win64::seh::unregister_image(self.base());
            larp_win64::unmap(self.base())
        };
    }
}

/// Why an address in an image could not be used for a hook.
#[derive(Debug, thiserror::Error)]
pub enum SlotError {
    #[error("{rva:#x} is outside the image")]
    OutsideImage { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not 8-byte aligned")]
    Misaligned { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not in a data section")]
    NotData { rva: u32 },
    #[error("{rva:#x} is not in a code section")]
    NotCode { rva: u32 },
    #[error("the page of the slot at {rva:#x} could not be made writable: {error}")]
    Unwritable { rva: u32, error: std::io::Error },
}

unsafe fn write_slot(slot: *mut usize, rva: u32, value: usize) -> Result<(), SlotError> {
    let mut old = 0;
    if unsafe { VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut old) } == 0 {
        return Err(SlotError::Unwritable {
            rva,
            error: std::io::Error::last_os_error(),
        });
    }
    unsafe { slot.write_volatile(value) };
    let mut ignored = 0;
    unsafe { VirtualProtect(slot as *const c_void, 8, old, &mut ignored) };
    Ok(())
}
