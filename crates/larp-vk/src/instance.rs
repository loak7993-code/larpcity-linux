//! The Vulkan instance: the loader, the instance itself, and debug output.
//!
//! One instance is made per process and shared by every device through an
//! [`std::sync::Arc`].

use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

use ash::vk;

use crate::{REQUIRED_API, Result};

/// What to ask of the instance.
#[derive(Clone, Debug, Default)]
pub struct InstanceOptions {
    /// Extra instance extensions (surface extensions, for a window).
    pub extensions: Vec<&'static CStr>,
    /// Extensions enabled when the loader offers them, for the
    /// window-system surface extensions a windowed app needs without asking.
    pub optional_extensions: Vec<&'static CStr>,
    /// Turn on the validation layer (and debug output) when it is
    /// installed. Also read from `LARP_VK_VALIDATION`.
    pub validation: bool,
}

impl InstanceOptions {
    /// Options with the platform's surface extensions when available, and
    /// validation on when `LARP_VK_VALIDATION` says so.
    pub fn from_env() -> Self {
        let validation = std::env::var("LARP_VK_VALIDATION")
            .map(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        Self {
            extensions: Vec::new(),
            optional_extensions: platform_surface_extensions(),
            validation,
        }
    }

    /// Adds an instance extension.
    pub fn extension(mut self, name: &'static CStr) -> Self {
        self.extensions.push(name);
        self
    }
}

/// The window-system surface extensions of the platform, so an app that
/// made a window can present even when it did not name them itself (the
/// loader filters out the ones the driver does not have).
fn platform_surface_extensions() -> Vec<&'static CStr> {
    if cfg!(target_os = "linux") {
        vec![
            vk::KHR_SURFACE_NAME,
            vk::KHR_XLIB_SURFACE_NAME,
            vk::KHR_XCB_SURFACE_NAME,
            vk::KHR_WAYLAND_SURFACE_NAME,
        ]
    } else if cfg!(windows) {
        vec![vk::KHR_SURFACE_NAME, vk::KHR_WIN32_SURFACE_NAME]
    } else {
        Vec::new()
    }
}

struct InstanceInner {
    entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<vk::DebugUtilsMessengerEXT>,
    debug_loader: Option<ash::ext::debug_utils::Instance>,
    api_version: u32,
    validation: bool,
    /// The instance extensions that were enabled.
    extensions: Vec<String>,
}

impl Drop for InstanceInner {
    fn drop(&mut self) {
        // SAFETY: the messenger was made with this instance, and nothing is
        // using it any more: every device holds this `InstanceInner` alive,
        // so devices are already gone.
        unsafe {
            if let (Some(loader), Some(messenger)) = (&self.debug_loader, self.debug) {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// A Vulkan instance, shared by reference count.
#[derive(Clone)]
pub struct Instance {
    inner: Arc<InstanceInner>,
}

impl Instance {
    /// Loads the Vulkan loader and makes an instance.
    ///
    /// Fails if the loader is missing or the ICD does not support Vulkan
    /// 1.3.
    pub fn new(options: &InstanceOptions) -> Result<Self> {
        // SAFETY: loading the loader has no preconditions beyond the library
        // being present, which the result reports.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| anyhow::anyhow!("loading the Vulkan loader: {error}"))?;

        // The loader's own version bounds what we may ask for; the instance
        // gets the highest version both sides support.
        // SAFETY: the entry point is loaded; the call only reads the
        // loader's version.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|error| anyhow::anyhow!("the loader's version: {error:?}"))?
            .unwrap_or(vk::API_VERSION_1_0);
        // The headers this crate is built against know Vulkan 1.3; a newer
        // loader is asked for 1.3 and features beyond it come from
        // extensions.
        let api_version = loader_version.min(vk::API_VERSION_1_3).max(REQUIRED_API);
        anyhow::ensure!(
            api_version >= REQUIRED_API,
            "Vulkan 1.3 is required, the loader offers {loader_version:?}"
        );

        // SAFETY: the entry point is loaded; the call allocates and returns
        // the layer list.
        let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
            .map_err(|error| anyhow::anyhow!("listing instance layers: {error}"))?;
        let validation_available = available_layers.iter().any(|layer| {
            layer
                .layer_name_as_c_str()
                .is_ok_and(|name| name == c"VK_LAYER_KHRONOS_validation")
        });
        let validation = options.validation && validation_available;
        if options.validation && !validation_available {
            tracing::warn!(
                "validation was asked for but VK_LAYER_KHRONOS_validation is not installed"
            );
        }

        // SAFETY: as above, with no layer name to look under.
        let available_extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|error| anyhow::anyhow!("listing instance extensions: {error}"))?;
        let extension_available = |wanted: &CStr| {
            available_extensions.iter().any(|extension| {
                extension
                    .extension_name_as_c_str()
                    .is_ok_and(|name| name == wanted)
            })
        };

        let mut extensions: Vec<*const c_char> = Vec::new();
        let mut enabled: Vec<String> = Vec::new();
        let mut enable = |extension: &'static CStr| {
            let name = extension.to_string_lossy().into_owned();
            if !enabled.contains(&name) {
                enabled.push(name);
                extensions.push(extension.as_ptr());
            }
        };
        for extension in &options.extensions {
            anyhow::ensure!(
                extension_available(extension),
                "instance extension {} is not available",
                extension.to_string_lossy()
            );
            enable(extension);
        }
        // The optional ones are the window-system surface extensions: a
        // headless loader may lack some, and a windowed app only needs the
        // ones its window handle speaks.
        for extension in &options.optional_extensions {
            if extension_available(extension) {
                enable(extension);
            }
        }
        let debug_utils = validation && extension_available(c"VK_EXT_debug_utils");
        if debug_utils {
            enable(c"VK_EXT_debug_utils");
        }

        let layers: Vec<*const c_char> = if validation {
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            Vec::new()
        };

        let application = vk::ApplicationInfo::default()
            .application_name(c"larp")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"larp-vk")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(api_version);
        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);

        // SAFETY: the create info borrows only locals that outlive the call.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating the Vulkan instance: {error}"))?;

        let (debug, debug_loader) = if debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let create_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            // SAFETY: the loader belongs to this instance; the callback is a
            // plain function with no captured state.
            let messenger = unsafe { loader.create_debug_utils_messenger(&create_info, None) }
                .map_err(|error| anyhow::anyhow!("creating the debug messenger: {error}"))?;
            (Some(messenger), Some(loader))
        } else {
            (None, None)
        };

        Ok(Self {
            inner: Arc::new(InstanceInner {
                entry,
                instance,
                debug,
                debug_loader,
                api_version,
                validation,
                extensions: enabled,
            }),
        })
    }

    /// The raw instance.
    pub fn handle(&self) -> vk::Instance {
        self.inner.instance.handle()
    }

    /// Whether an instance extension was enabled.
    pub fn has_extension(&self, name: &str) -> bool {
        self.inner.extensions.iter().any(|extension| extension == name)
    }

    /// The ash instance.
    pub fn raw(&self) -> &ash::Instance {
        &self.inner.instance
    }

    /// The loader entry point.
    pub fn entry(&self) -> &ash::Entry {
        &self.inner.entry
    }

    /// The version the instance was created with.
    pub fn api_version(&self) -> u32 {
        self.inner.api_version
    }

    /// Whether the validation layer is on.
    pub fn validation(&self) -> bool {
        self.inner.validation
    }

    /// The physical devices this instance can see.
    pub fn physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>> {
        // SAFETY: the instance is alive for the duration of the call.
        unsafe { self.inner.instance.enumerate_physical_devices() }
            .map_err(|error| anyhow::anyhow!("listing physical devices: {error}"))
    }
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instance")
            .field("api_version", &self.inner.api_version)
            .field("validation", &self.inner.validation)
            .finish()
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kinds: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the Vulkan loader passes a valid callback data pointer.
    let data = unsafe { &*data };
    // SAFETY: the message pointer is valid for the duration of the callback.
    let message = unsafe { data.message_as_c_str() }
        .map(|text| text.to_string_lossy())
        .unwrap_or_default();
    let id = data.message_id_number;
    match severity {
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => {
            tracing::error!(target: "larp_vk::validation", id, kinds = ?kinds, "{message}")
        }
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => {
            tracing::warn!(target: "larp_vk::validation", id, kinds = ?kinds, "{message}")
        }
        _ => tracing::debug!(target: "larp_vk::validation", id, kinds = ?kinds, "{message}"),
    }
    vk::FALSE
}
