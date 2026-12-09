//! DXGI formats as Vulkan formats.
//!
//! D3D12 resources are described by a `DXGI_FORMAT`; Vulkan needs a
//! `VkFormat` at creation time. This module is the one table, covering every
//! format the facade names (see [`NAMED_FORMATS`]); the test beside it reads
//! `dxgi_types.rs` and fails when a constant is added there without a row
//! here.

use ash::vk;

use crate::Win32::Graphics::Dxgi::Common::*;

/// The Vulkan format of a DXGI format.
///
/// Typeless DXGI formats become one concrete format: Vulkan has no typeless
/// formats, and a resource made with one is viewed through typed views
/// (which need `MUTABLE_FORMAT`, see [`is_typeless`]).
pub fn vk_format(format: DXGI_FORMAT) -> vk::Format {
    use vk::Format as F;
    let value = format.0;
    match value {
        0 => F::UNDEFINED,                                  // UNKNOWN
        1 => F::R32G32B32A32_SFLOAT,                        // R32G32B32A32_TYPELESS
        2 => F::R32G32B32A32_SFLOAT,                        // R32G32B32A32_FLOAT
        3 => F::R32G32B32A32_UINT,                          // R32G32B32A32_UINT
        4 => F::R32G32B32A32_SINT,                          // R32G32B32A32_SINT
        5 => F::R32G32B32_SFLOAT,                           // R32G32B32_TYPELESS
        6 => F::R32G32B32_SFLOAT,                           // R32G32B32_FLOAT
        7 => F::R32G32B32_UINT,                             // R32G32B32_UINT
        8 => F::R32G32B32_SINT,                             // R32G32B32_SINT
        9 => F::R16G16B16A16_SFLOAT,                        // R16G16B16A16_TYPELESS
        10 => F::R16G16B16A16_SFLOAT,                       // R16G16B16A16_FLOAT
        11 => F::R16G16B16A16_UNORM,                        // R16G16B16A16_UNORM
        12 => F::R16G16B16A16_UINT,                         // R16G16B16A16_UINT
        13 => F::R16G16B16A16_SNORM,                        // R16G16B16A16_SNORM
        14 => F::R16G16B16A16_SINT,                         // R16G16B16A16_SINT
        15 => F::R32G32_SFLOAT,                             // R32G32_TYPELESS
        16 => F::R32G32_SFLOAT,                             // R32G32_FLOAT
        17 => F::R32G32_UINT,                               // R32G32_UINT
        18 => F::R32G32_SINT,                               // R32G32_SINT
        19 => F::D32_SFLOAT_S8_UINT,                        // R32G8X24_TYPELESS
        20 => F::D32_SFLOAT_S8_UINT,                        // D32_FLOAT_S8X24_UINT
        21 => F::D32_SFLOAT_S8_UINT,                        // R32_FLOAT_X8X24_TYPELESS
        22 => F::D32_SFLOAT_S8_UINT,                        // X32_TYPELESS_G8X24_UINT
        23 => F::A2B10G10R10_UNORM_PACK32,                  // R10G10B10A2_TYPELESS
        24 => F::A2B10G10R10_UNORM_PACK32,                  // R10G10B10A2_UNORM
        25 => F::A2B10G10R10_UINT_PACK32,                   // R10G10B10A2_UINT
        26 => F::B10G11R11_UFLOAT_PACK32,                   // R11G11B10_FLOAT
        27 => F::R8G8B8A8_UNORM,                            // R8G8B8A8_TYPELESS
        28 => F::R8G8B8A8_UNORM,                            // R8G8B8A8_UNORM
        29 => F::R8G8B8A8_SRGB,                             // R8G8B8A8_UNORM_SRGB
        30 => F::R8G8B8A8_UINT,                             // R8G8B8A8_UINT
        31 => F::R8G8B8A8_SNORM,                            // R8G8B8A8_SNORM
        32 => F::R8G8B8A8_SINT,                             // R8G8B8A8_SINT
        33 => F::R16G16_SFLOAT,                             // R16G16_TYPELESS
        34 => F::R16G16_SFLOAT,                             // R16G16_FLOAT
        35 => F::R16G16_UNORM,                              // R16G16_UNORM
        36 => F::R16G16_UINT,                               // R16G16_UINT
        37 => F::R16G16_SNORM,                              // R16G16_SNORM
        38 => F::R16G16_SINT,                               // R16G16_SINT
        39 => F::R32_SFLOAT,                                // R32_TYPELESS
        40 => F::D32_SFLOAT,                                // D32_FLOAT
        41 => F::R32_SFLOAT,                                // R32_FLOAT
        42 => F::R32_UINT,                                  // R32_UINT
        43 => F::R32_SINT,                                  // R32_SINT
        44 => F::D24_UNORM_S8_UINT,                         // R24G8_TYPELESS
        45 => F::D24_UNORM_S8_UINT,                         // D24_UNORM_S8_UINT
        46 => F::D24_UNORM_S8_UINT,                         // R24_UNORM_X8_TYPELESS
        47 => F::D24_UNORM_S8_UINT,                         // X24_TYPELESS_G8_UINT
        48 => F::R8G8_UNORM,                                // R8G8_TYPELESS
        49 => F::R8G8_UNORM,                                // R8G8_UNORM
        50 => F::R8G8_UINT,                                 // R8G8_UINT
        51 => F::R8G8_SNORM,                                // R8G8_SNORM
        52 => F::R8G8_SINT,                                 // R8G8_SINT
        53 => F::R16_UNORM,                                 // R16_TYPELESS
        54 => F::R16_SFLOAT,                                // R16_FLOAT
        55 => F::D16_UNORM,                                 // D16_UNORM
        56 => F::R16_UNORM,                                 // R16_UNORM
        57 => F::R16_UINT,                                  // R16_UINT
        58 => F::R16_SNORM,                                 // R16_SNORM
        59 => F::R16_SINT,                                  // R16_SINT
        60 => F::R8_UNORM,                                  // R8_TYPELESS
        61 => F::R8_UNORM,                                  // R8_UNORM
        62 => F::R8_UINT,                                   // R8_UINT
        63 => F::R8_SNORM,                                  // R8_SNORM
        64 => F::R8_SINT,                                   // R8_SINT
        65 => F::R8_UNORM,                                  // A8_UNORM (TODO(port): alpha-only views need a swizzle)
        67 => F::E5B9G9R9_UFLOAT_PACK32,                     // R9G9B9E5_SHAREDEXP
        87 => F::B8G8R8A8_UNORM,                            // B8G8R8A8_UNORM
        90 => F::B8G8R8A8_UNORM,                            // B8G8R8A8_TYPELESS
        91 => F::B8G8R8A8_SRGB,                             // B8G8R8A8_UNORM_SRGB
        // TODO(port): sampler feedback formats have no Vulkan format.
        189 | 190 => F::UNDEFINED,
        _ => F::UNDEFINED,
    }
}

/// Whether a DXGI format is typeless (its views choose the type).
pub fn is_typeless(format: DXGI_FORMAT) -> bool {
    matches!(
        format.0,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 90
    )
}

/// Whether a DXGI format is a depth (or depth-stencil) format.
pub fn is_depth(format: DXGI_FORMAT) -> bool {
    matches!(format.0, 19 | 20 | 21 | 22 | 40 | 44 | 45 | 46 | 47 | 55)
}

/// Whether a DXGI format has a stencil aspect.
pub fn has_stencil(format: DXGI_FORMAT) -> bool {
    matches!(format.0, 19 | 20 | 22 | 44 | 45 | 47)
}

/// The Vulkan aspect mask of a DXGI format.
pub fn aspect(format: DXGI_FORMAT) -> vk::ImageAspectFlags {
    if has_stencil(format) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else if is_depth(format) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// Bytes one texel takes, for the formats whose copies are plain texel
/// grids (`None` for block-compressed and multi-aspect formats).
pub fn texel_size(format: DXGI_FORMAT) -> Option<u64> {
    larp_vk::memory::format_texel_size(vk_format(format))
}

/// Every `DXGI_FORMAT_*` constant of `dxgi_types.rs`, by name.
///
/// The exhaustiveness test checks this list against the source file, so a
/// format added there must be added here (and to [`vk_format`]).
pub const NAMED_FORMATS: &[(&str, DXGI_FORMAT)] = &[
    ("DXGI_FORMAT_A8_UNORM", DXGI_FORMAT_A8_UNORM),
    ("DXGI_FORMAT_B8G8R8A8_TYPELESS", DXGI_FORMAT_B8G8R8A8_TYPELESS),
    ("DXGI_FORMAT_B8G8R8A8_UNORM", DXGI_FORMAT_B8G8R8A8_UNORM),
    ("DXGI_FORMAT_B8G8R8A8_UNORM_SRGB", DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
    ("DXGI_FORMAT_D16_UNORM", DXGI_FORMAT_D16_UNORM),
    ("DXGI_FORMAT_D24_UNORM_S8_UINT", DXGI_FORMAT_D24_UNORM_S8_UINT),
    ("DXGI_FORMAT_D32_FLOAT", DXGI_FORMAT_D32_FLOAT),
    ("DXGI_FORMAT_D32_FLOAT_S8X24_UINT", DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
    ("DXGI_FORMAT_R10G10B10A2_TYPELESS", DXGI_FORMAT_R10G10B10A2_TYPELESS),
    ("DXGI_FORMAT_R10G10B10A2_UINT", DXGI_FORMAT_R10G10B10A2_UINT),
    ("DXGI_FORMAT_R10G10B10A2_UNORM", DXGI_FORMAT_R10G10B10A2_UNORM),
    ("DXGI_FORMAT_R11G11B10_FLOAT", DXGI_FORMAT_R11G11B10_FLOAT),
    ("DXGI_FORMAT_R16_FLOAT", DXGI_FORMAT_R16_FLOAT),
    ("DXGI_FORMAT_R16G16B16A16_FLOAT", DXGI_FORMAT_R16G16B16A16_FLOAT),
    ("DXGI_FORMAT_R16G16B16A16_SINT", DXGI_FORMAT_R16G16B16A16_SINT),
    ("DXGI_FORMAT_R16G16B16A16_TYPELESS", DXGI_FORMAT_R16G16B16A16_TYPELESS),
    ("DXGI_FORMAT_R16G16B16A16_UINT", DXGI_FORMAT_R16G16B16A16_UINT),
    ("DXGI_FORMAT_R16G16_FLOAT", DXGI_FORMAT_R16G16_FLOAT),
    ("DXGI_FORMAT_R16G16_SINT", DXGI_FORMAT_R16G16_SINT),
    ("DXGI_FORMAT_R16G16_TYPELESS", DXGI_FORMAT_R16G16_TYPELESS),
    ("DXGI_FORMAT_R16G16_UINT", DXGI_FORMAT_R16G16_UINT),
    ("DXGI_FORMAT_R16_SINT", DXGI_FORMAT_R16_SINT),
    ("DXGI_FORMAT_R16_SNORM", DXGI_FORMAT_R16_SNORM),
    ("DXGI_FORMAT_R16_TYPELESS", DXGI_FORMAT_R16_TYPELESS),
    ("DXGI_FORMAT_R16_UINT", DXGI_FORMAT_R16_UINT),
    ("DXGI_FORMAT_R16_UNORM", DXGI_FORMAT_R16_UNORM),
    ("DXGI_FORMAT_R24G8_TYPELESS", DXGI_FORMAT_R24G8_TYPELESS),
    ("DXGI_FORMAT_R24_UNORM_X8_TYPELESS", DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
    ("DXGI_FORMAT_R32_FLOAT", DXGI_FORMAT_R32_FLOAT),
    ("DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS", DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
    ("DXGI_FORMAT_R32G32B32A32_FLOAT", DXGI_FORMAT_R32G32B32A32_FLOAT),
    ("DXGI_FORMAT_R32G32B32A32_SINT", DXGI_FORMAT_R32G32B32A32_SINT),
    ("DXGI_FORMAT_R32G32B32A32_TYPELESS", DXGI_FORMAT_R32G32B32A32_TYPELESS),
    ("DXGI_FORMAT_R32G32B32A32_UINT", DXGI_FORMAT_R32G32B32A32_UINT),
    ("DXGI_FORMAT_R32G32B32_FLOAT", DXGI_FORMAT_R32G32B32_FLOAT),
    ("DXGI_FORMAT_R32G32B32_SINT", DXGI_FORMAT_R32G32B32_SINT),
    ("DXGI_FORMAT_R32G32B32_TYPELESS", DXGI_FORMAT_R32G32B32_TYPELESS),
    ("DXGI_FORMAT_R32G32B32_UINT", DXGI_FORMAT_R32G32B32_UINT),
    ("DXGI_FORMAT_R32G32_FLOAT", DXGI_FORMAT_R32G32_FLOAT),
    ("DXGI_FORMAT_R32G32_SINT", DXGI_FORMAT_R32G32_SINT),
    ("DXGI_FORMAT_R32G32_TYPELESS", DXGI_FORMAT_R32G32_TYPELESS),
    ("DXGI_FORMAT_R32G32_UINT", DXGI_FORMAT_R32G32_UINT),
    ("DXGI_FORMAT_R32G8X24_TYPELESS", DXGI_FORMAT_R32G8X24_TYPELESS),
    ("DXGI_FORMAT_R32_SINT", DXGI_FORMAT_R32_SINT),
    ("DXGI_FORMAT_R32_TYPELESS", DXGI_FORMAT_R32_TYPELESS),
    ("DXGI_FORMAT_R32_UINT", DXGI_FORMAT_R32_UINT),
    ("DXGI_FORMAT_R8G8B8A8_SINT", DXGI_FORMAT_R8G8B8A8_SINT),
    ("DXGI_FORMAT_R8G8B8A8_SNORM", DXGI_FORMAT_R8G8B8A8_SNORM),
    ("DXGI_FORMAT_R8G8B8A8_TYPELESS", DXGI_FORMAT_R8G8B8A8_TYPELESS),
    ("DXGI_FORMAT_R8G8B8A8_UINT", DXGI_FORMAT_R8G8B8A8_UINT),
    ("DXGI_FORMAT_R8G8B8A8_UNORM", DXGI_FORMAT_R8G8B8A8_UNORM),
    ("DXGI_FORMAT_R8G8B8A8_UNORM_SRGB", DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
    ("DXGI_FORMAT_R8G8_SINT", DXGI_FORMAT_R8G8_SINT),
    ("DXGI_FORMAT_R8G8_TYPELESS", DXGI_FORMAT_R8G8_TYPELESS),
    ("DXGI_FORMAT_R8G8_UINT", DXGI_FORMAT_R8G8_UINT),
    ("DXGI_FORMAT_R8G8_UNORM", DXGI_FORMAT_R8G8_UNORM),
    ("DXGI_FORMAT_R8_SINT", DXGI_FORMAT_R8_SINT),
    ("DXGI_FORMAT_R8_SNORM", DXGI_FORMAT_R8_SNORM),
    ("DXGI_FORMAT_R8_TYPELESS", DXGI_FORMAT_R8_TYPELESS),
    ("DXGI_FORMAT_R8_UINT", DXGI_FORMAT_R8_UINT),
    ("DXGI_FORMAT_R8_UNORM", DXGI_FORMAT_R8_UNORM),
    ("DXGI_FORMAT_R9G9B9E5_SHAREDEXP", DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
    ("DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE", DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE),
    ("DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE", DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE),
    ("DXGI_FORMAT_UNKNOWN", DXGI_FORMAT_UNKNOWN),
    ("DXGI_FORMAT_X24_TYPELESS_G8_UINT", DXGI_FORMAT_X24_TYPELESS_G8_UINT),
    ("DXGI_FORMAT_X32_TYPELESS_G8X24_UINT", DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every constant named in `dxgi_types.rs` has a row in
    /// [`NAMED_FORMATS`].
    #[test]
    fn the_table_covers_every_named_dxgi_format() {
        let source = include_str!("dxgi_types.rs");
        let mut found = Vec::new();
        for line in source.lines() {
            if let Some(rest) = line.trim().strip_prefix("pub const DXGI_FORMAT_") {
                let name = rest.split(':').next().unwrap_or(rest).trim();
                found.push(format!("DXGI_FORMAT_{name}"));
            }
        }
        assert!(!found.is_empty(), "no DXGI_FORMAT constants parsed from dxgi_types.rs");
        for name in &found {
            assert!(
                NAMED_FORMATS.iter().any(|(known, _)| known == name),
                "{name} is in dxgi_types.rs but missing from NAMED_FORMATS"
            );
        }
        assert_eq!(found.len(), NAMED_FORMATS.len(), "NAMED_FORMATS has rows dxgi_types.rs does not name");
    }

    /// Every named format maps to something (the two sampler-feedback
    /// formats excepted, which have no Vulkan equivalent).
    #[test]
    fn every_named_format_maps() {
        for (name, format) in NAMED_FORMATS {
            let mapped = vk_format(*format);
            if format.0 == DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE.0
                || format.0 == DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE.0
                || format.0 == DXGI_FORMAT_UNKNOWN.0
            {
                assert_eq!(mapped, vk::Format::UNDEFINED, "{name}");
            } else {
                assert_ne!(mapped, vk::Format::UNDEFINED, "{name} has no Vulkan format");
            }
        }
    }

    /// Depth formats keep their aspect, typeless ones are recognised.
    #[test]
    fn depth_and_typeless_formats_are_classified() {
        assert!(is_depth(DXGI_FORMAT_D32_FLOAT));
        assert!(has_stencil(DXGI_FORMAT_D24_UNORM_S8_UINT));
        assert_eq!(
            aspect(DXGI_FORMAT_D24_UNORM_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert!(is_typeless(DXGI_FORMAT_R8G8B8A8_TYPELESS));
        assert!(!is_typeless(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert_eq!(texel_size(DXGI_FORMAT_R8G8B8A8_UNORM), Some(4));
    }
}
