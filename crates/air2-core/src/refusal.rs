// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Typed compiler capability refusals for fail-closed shader lowering.
//!
//! Instead of silently miscompiling unsupported Metal shader constructs or returning
//! opaque text errors, `air2` emits structured [`Air2Refusal`] values carrying a stable
//! [`RefusalReason`] code, required hardware or runtime capability, entry-point context,
//! and human-readable diagnostic detail.

use std::fmt;

use crate::error::AirError;
use crate::quirks::GpuQuirkFlags;

/// Apple Metal AIR address space reserved for `threadgroup_imageblock` memory.
pub const AIR_ADDR_SPACE_IMAGEBLOCK: u32 = 4;

/// Machine-readable classification for fail-closed shader capability refusals.
///
/// Numeric discriminants are part of the stable C99 ABI (`air2_refusal_code_t` in `include/air2.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RefusalReason {
    /// Sentinel indicating no refusal has occurred on the current thread.
    None = 0,
    /// Shader requires native 64-bit integer operations (e.g., 64-bit atomics) unavailable on target.
    MissingInt64 = 1,
    /// Shader requires native 16-bit floating-point support unavailable on target.
    MissingFloat16 = 2,
    /// Shader requires hardware subgroup operations unavailable in the target execution context.
    MissingSubgroupOps = 3,
    /// Shader requires extended subgroup types (`shaderSubgroupExtendedTypes`) unavailable on target.
    MissingSubgroupExtendedTypes = 4,
    /// Fragment shader uses framebuffer fetch (`[[color(n)]]`) on a target without attachment readback.
    MissingFramebufferFetch = 5,
    /// Shader uses Metal tile shaders or `threadgroup_imageblock` memory unsupported on target.
    UnsupportedTileImageblock = 6,
    /// Shader uses ray queries or acceleration structures unsupported on target.
    UnsupportedRayTracing = 7,
    /// Requested Metal pixel format cannot be lowered directly on the target backend or driver.
    UnsupportedPixelFormat = 8,
    /// Shader exceeds target workgroup shared memory or workgroup invocation limits.
    WorkgroupLimitExceeded = 9,
    /// Fragment shader exports `[[stencil]]` without `SPV_EXT_shader_stencil_export`.
    MissingStencilExport = 10,
    /// Vertex shader outputs `[[clip_distance]]` without `shaderClipDistance`.
    MissingClipDistance = 11,
    /// Vertex shader writes storage buffers or images without `vertexPipelineStoresAndAtomics`.
    MissingVertexStores = 12,
    /// Active GPU driver quirk policy explicitly blocks the shader construct.
    DriverQuirkBlocked = 13,
    /// Shader exceeds target per-stage storage buffer binding count limit.
    StorageBufferLimitExceeded = 14,
    /// Storage texture format is unsupported or requires explicit format specialization.
    UnsupportedStorageTextureFormat = 15,
}

impl RefusalReason {
    /// Convert a raw C ABI integer code into a [`RefusalReason`].
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::MissingInt64),
            2 => Some(Self::MissingFloat16),
            3 => Some(Self::MissingSubgroupOps),
            4 => Some(Self::MissingSubgroupExtendedTypes),
            5 => Some(Self::MissingFramebufferFetch),
            6 => Some(Self::UnsupportedTileImageblock),
            7 => Some(Self::UnsupportedRayTracing),
            8 => Some(Self::UnsupportedPixelFormat),
            9 => Some(Self::WorkgroupLimitExceeded),
            10 => Some(Self::MissingStencilExport),
            11 => Some(Self::MissingClipDistance),
            12 => Some(Self::MissingVertexStores),
            13 => Some(Self::DriverQuirkBlocked),
            14 => Some(Self::StorageBufferLimitExceeded),
            15 => Some(Self::UnsupportedStorageTextureFormat),
            _ => Option::None,
        }
    }

    /// Stable machine-readable uppercase token for telemetry and diagnostics.
    pub const fn as_code_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::MissingInt64 => "MISSING_INT64",
            Self::MissingFloat16 => "MISSING_FLOAT16",
            Self::MissingSubgroupOps => "MISSING_SUBGROUP_OPS",
            Self::MissingSubgroupExtendedTypes => "MISSING_SUBGROUP_EXTENDED_TYPES",
            Self::MissingFramebufferFetch => "MISSING_FRAMEBUFFER_FETCH",
            Self::UnsupportedTileImageblock => "UNSUPPORTED_TILE_IMAGEBLOCK",
            Self::UnsupportedRayTracing => "UNSUPPORTED_RAY_TRACING",
            Self::UnsupportedPixelFormat => "UNSUPPORTED_PIXEL_FORMAT",
            Self::WorkgroupLimitExceeded => "WORKGROUP_LIMIT_EXCEEDED",
            Self::MissingStencilExport => "MISSING_STENCIL_EXPORT",
            Self::MissingClipDistance => "MISSING_CLIP_DISTANCE",
            Self::MissingVertexStores => "MISSING_VERTEX_STORES",
            Self::DriverQuirkBlocked => "DRIVER_QUIRK_BLOCKED",
            Self::StorageBufferLimitExceeded => "STORAGE_BUFFER_LIMIT_EXCEEDED",
            Self::UnsupportedStorageTextureFormat => "UNSUPPORTED_STORAGE_TEXTURE_FORMAT",
        }
    }

    /// Canonical hardware or runtime capability name associated with this refusal reason.
    pub const fn default_capability(self) -> &'static str {
        match self {
            Self::None => "",
            Self::MissingInt64 => "shaderInt64",
            Self::MissingFloat16 => "shaderFloat16",
            Self::MissingSubgroupOps => "subgroups",
            Self::MissingSubgroupExtendedTypes => "shaderSubgroupExtendedTypes",
            Self::MissingFramebufferFetch => "framebuffer_fetch",
            Self::UnsupportedTileImageblock => "metal.tile_imageblock",
            Self::UnsupportedRayTracing => "VK_KHR_ray_query",
            Self::UnsupportedPixelFormat => "pixel_format",
            Self::WorkgroupLimitExceeded => "maxComputeWorkGroupSize",
            Self::MissingStencilExport => "SPV_EXT_shader_stencil_export",
            Self::MissingClipDistance => "shaderClipDistance",
            Self::MissingVertexStores => "vertexPipelineStoresAndAtomics",
            Self::DriverQuirkBlocked => "driver_quirk_policy",
            Self::StorageBufferLimitExceeded => "maxStorageBuffersPerShaderStage",
            Self::UnsupportedStorageTextureFormat => "shaderStorageImageReadWithoutFormat",
        }
    }
}

/// Structured fail-closed refusal diagnostic emitted when a shader requires a capability
/// unavailable on the target GPU or runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Air2Refusal {
    /// Machine-readable refusal classification.
    pub reason: RefusalReason,
    /// Specific missing hardware/runtime capability identifier.
    pub required_capability: String,
    /// Shader entry point or function name where the refusal occurred (empty if unknown).
    pub shader_name: String,
    /// Concise technical description of why lowering refused to proceed.
    pub detail: String,
}

impl Air2Refusal {
    /// Construct a new [`Air2Refusal`] using the reason's canonical default capability name.
    pub fn new(
        reason: RefusalReason,
        shader_name: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            reason,
            required_capability: reason.default_capability().to_string(),
            shader_name: shader_name.into(),
            detail: detail.into(),
        }
    }

    /// Override the default required capability string with a more specific capability token.
    pub fn with_capability(mut self, capability: impl Into<String>) -> Self {
        self.required_capability = capability.into();
        self
    }

    /// Wrap this refusal into an [`AirError::Refused`].
    pub fn into_error(self) -> AirError {
        AirError::Refused(Box::new(self))
    }
}

impl fmt::Display for Air2Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "refused [{}]", self.reason.as_code_str())?;
        if !self.shader_name.is_empty() {
            write!(f, " in '{}'", self.shader_name)?;
        }
        if !self.required_capability.is_empty() {
            write!(f, " (requires {})", self.required_capability)?;
        }
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        Ok(())
    }
}

impl std::error::Error for Air2Refusal {}

/// Return true if an AIR entry/argument/output metadata tag refers to Metal tile shaders
/// or `threadgroup_imageblock` memory.
pub fn is_tile_or_imageblock_metadata(tag: &str) -> bool {
    tag == "air.tile"
        || tag == "air.imageblock"
        || tag == "air.threadgroup_imageblock"
        || tag == "air.imageblock_data"
        || tag == "air.pixel_position_in_tile"
        || tag == "air.pixels_per_tile"
        || tag.starts_with("air.imageblock.")
        || tag.starts_with("air.imageblock_")
        || tag.starts_with("air.threadgroup_imageblock.")
        || tag.starts_with("air.threadgroup_imageblock_")
        || tag.starts_with("air.tile_")
}

/// Return true if an AIR intrinsic or callee symbol refers to Metal tile shaders
/// or `threadgroup_imageblock` operations.
pub fn is_tile_or_imageblock_intrinsic(name: &str) -> bool {
    name.starts_with("air.imageblock.")
        || name.starts_with("air.imageblock_")
        || name.starts_with("air.get_imageblock_")
        || name.starts_with("air.read_imageblock_")
        || name.starts_with("air.write_imageblock_")
        || name.starts_with("air.color_imageblock_")
        || name.starts_with("air.tile_")
        || name.starts_with("air.get_tile_")
        || name.starts_with("air.dispatch_threads_per_tile")
        || name.contains("imageblock_slice")
}

/// High-level classification of Apple `MTLPixelFormat` numeric codes relevant to
/// compositor capability gating and GPU driver quirk checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalPixelFormatClass {
    /// Standard uncompressed color/depth format supported across Vulkan and WebGPU.
    Standard,
    /// Apple extended-range 10-bit format (`BGRA10_XR`, `BGRA10_XR_sRGB`, `BGR10_XR`, `BGR10_XR_sRGB`).
    Xr10,
    /// 2-plane YCbCr format (`YCBCR8_420_2P` / NV12, `YCBCR10_420_2P` / P010).
    YCbCr2Plane,
    /// ASTC LDR block-compressed format (`MTLPixelFormatASTC_*_LDR` / `_sRGB`).
    AstcLdr,
    /// ASTC HDR block-compressed format (`MTLPixelFormatASTC_*_HDR`).
    AstcHdr,
    /// BC1..BC7 block-compressed format (`MTLPixelFormatBC*`).
    BcCompressed,
    /// ETC2 / EAC mobile block-compressed format (`MTLPixelFormatEAC_*` / `MTLPixelFormatETC2_*`).
    Etc2Eac,
    /// Legacy PVRTC mobile block-compressed format (`MTLPixelFormatPVRTC_*`).
    Pvrtc,
    /// Combined 24-bit depth + 8-bit stencil (`MTLPixelFormatDepth24Unorm_Stencil8` / `X24_Stencil8`).
    Depth24Stencil8,
    /// Combined 32-bit float depth + 8-bit stencil (`MTLPixelFormatDepth32Float_Stencil8` / `X32_Stencil8`).
    Depth32Stencil8,
    /// Standalone 8-bit stencil (`MTLPixelFormatStencil8`).
    Stencil8,
    /// Unrecognized or invalid `MTLPixelFormat` code.
    Unknown,
}

/// Classify an Apple `MTLPixelFormat` numeric code into its capability family.
pub const fn classify_metal_pixel_format(mtl_pixel_format: u32) -> MetalPixelFormatClass {
    match mtl_pixel_format {
        // Common uncompressed color/depth formats (including R8Unorm_sRGB=11, RG8Unorm_sRGB=31).
        1 | 10..=14 | 20 | 22..=25 | 30..=34 | 40..=43 | 53..=55 | 60 | 62..=65 | 70..=74
        | 80..=81 | 90..=94 | 103..=105 | 110 | 112..=115 | 123..=125 | 250 | 252 => {
            MetalPixelFormatClass::Standard
        }
        // BC1..BC7 compressed formats.
        130..=135 | 140..=143 | 150..=153 => MetalPixelFormatClass::BcCompressed,
        // Legacy PVRTC compressed formats (160..=167).
        160..=167 => MetalPixelFormatClass::Pvrtc,
        // EAC / ETC2 compressed formats (exact Metal SDK enumerants).
        170 | 172 | 174 | 176 | 178..=183 => MetalPixelFormatClass::Etc2Eac,
        // ASTC LDR sRGB (186..=190, 192..=200; 191 reserved) and LDR linear (204..=208, 210..=218; 209 reserved).
        186..=190 | 192..=200 | 204..=208 | 210..=218 => MetalPixelFormatClass::AstcLdr,
        // ASTC HDR (222..=226, 228..=236; 227 reserved).
        222..=226 | 228..=236 => MetalPixelFormatClass::AstcHdr,
        // Depth / stencil formats (including X32_Stencil8=261, X24_Stencil8=262).
        253 => MetalPixelFormatClass::Stencil8,
        255 | 262 => MetalPixelFormatClass::Depth24Stencil8,
        260 | 261 => MetalPixelFormatClass::Depth32Stencil8,
        // 2-plane YCbCr internal compositor format IDs (NV12 = 500, P010 = 505).
        500 | 505 => MetalPixelFormatClass::YCbCr2Plane,
        // Extended-range XR10 formats (BGRA10_XR[_sRGB], BGR10_XR[_sRGB]).
        552..=555 => MetalPixelFormatClass::Xr10,
        _ => MetalPixelFormatClass::Unknown,
    }
}

/// Validate whether a Metal pixel format is natively supported under `quirks` when
/// software/transcode fallback is disabled (`allow_fallback == false`).
///
/// Returns `Ok(class)` when natively supported or when `allow_fallback` permits host
/// conversion (e.g., XR10->RGBA16F, 2-plane YCbCr plane views, ASTC/BC transcoding,
/// D24S8/D32S8 format remapping), and returns a typed [`RefusalReason::UnsupportedPixelFormat`]
/// refusal when native support is absent and fallback is disallowed.
pub fn validate_pixel_format_support(
    mtl_pixel_format: u32,
    allow_fallback: bool,
    quirks: GpuQuirkFlags,
    shader_name: &str,
) -> Result<MetalPixelFormatClass, AirError> {
    let class = classify_metal_pixel_format(mtl_pixel_format);
    match class {
        MetalPixelFormatClass::Unknown => Err(Air2Refusal::new(
            RefusalReason::UnsupportedPixelFormat,
            shader_name,
            format!("unrecognized MTLPixelFormat {mtl_pixel_format}"),
        )
        .with_capability("MTLPixelFormat")
        .into_error()),
        MetalPixelFormatClass::AstcLdr
            if !allow_fallback
                && quirks.contains(GpuQuirkFlags::NO_HW_ASTC)
                && !quirks.contains(GpuQuirkFlags::ENABLE_HW_ASTC) =>
        {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                format!(
                    "MTLPixelFormat {mtl_pixel_format} (ASTC LDR) requires hardware ASTC or software decode fallback"
                ),
            )
            .with_capability("textureCompressionASTC_LDR")
            .into_error())
        }
        MetalPixelFormatClass::AstcHdr if !allow_fallback => Err(Air2Refusal::new(
            RefusalReason::UnsupportedPixelFormat,
            shader_name,
            format!(
                "MTLPixelFormat {mtl_pixel_format} (ASTC HDR) requires VK_EXT_texture_compression_astc_hdr or decode fallback"
            ),
        )
        .with_capability("textureCompressionASTC_HDR")
        .into_error()),
        MetalPixelFormatClass::BcCompressed
            if !allow_fallback && quirks.contains(GpuQuirkFlags::NO_HW_BC_COMPRESSION) =>
        {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                format!(
                    "MTLPixelFormat {mtl_pixel_format} (BC1-BC7) requires hardware BC compression or software decode fallback"
                ),
            )
            .with_capability("textureCompressionBC")
            .into_error())
        }
        MetalPixelFormatClass::Etc2Eac if !allow_fallback => Err(Air2Refusal::new(
            RefusalReason::UnsupportedPixelFormat,
            shader_name,
            format!(
                "MTLPixelFormat {mtl_pixel_format} (ETC2/EAC) requires hardware ETC2 or software decode fallback"
            ),
        )
        .with_capability("textureCompressionETC2")
        .into_error()),
        MetalPixelFormatClass::Pvrtc if !allow_fallback => Err(Air2Refusal::new(
            RefusalReason::UnsupportedPixelFormat,
            shader_name,
            format!(
                "MTLPixelFormat {mtl_pixel_format} (PVRTC) requires software decode fallback"
            ),
        )
        .with_capability("pvrtc_software_decode")
        .into_error()),
        MetalPixelFormatClass::Depth24Stencil8
            if !allow_fallback && quirks.contains(GpuQuirkFlags::NO_D24S8_FORMAT) =>
        {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                "MTLPixelFormatDepth24Unorm_Stencil8 is unsupported natively on target without D32S8 fallback",
            )
            .with_capability("VK_FORMAT_D24_UNORM_S8_UINT")
            .into_error())
        }
        MetalPixelFormatClass::Depth32Stencil8
            if !allow_fallback && quirks.contains(GpuQuirkFlags::FALLBACK_D24S8_ONLY) =>
        {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                format!(
                    "MTLPixelFormat {mtl_pixel_format} is unsupported natively on D24S8-only target without fallback"
                ),
            )
            .with_capability("VK_FORMAT_D32_SFLOAT_S8_UINT")
            .into_error())
        }
        MetalPixelFormatClass::Stencil8
            if !allow_fallback && quirks.contains(GpuQuirkFlags::FALLBACK_D24S8_ONLY) =>
        {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                format!(
                    "MTLPixelFormat {mtl_pixel_format} (Stencil8) is unsupported natively on D24S8-only target without fallback"
                ),
            )
            .with_capability("VK_FORMAT_S8_UINT")
            .into_error())
        }
        MetalPixelFormatClass::Xr10 | MetalPixelFormatClass::YCbCr2Plane if !allow_fallback => {
            Err(Air2Refusal::new(
                RefusalReason::UnsupportedPixelFormat,
                shader_name,
                format!(
                    "MTLPixelFormat {mtl_pixel_format} ({class:?}) requires host format conversion or multi-plane view lowering"
                ),
            )
            .with_capability(match class {
                MetalPixelFormatClass::Xr10 => "metal.pixel_format.xr10",
                MetalPixelFormatClass::YCbCr2Plane => "metal.pixel_format.ycbcr_2p",
                _ => "pixel_format",
            })
            .into_error())
        }
        _ => Ok(class),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_reason_roundtrips_and_defaults() {
        for raw in 0u32..=15 {
            let reason = RefusalReason::from_u32(raw).expect("valid reason discriminant");
            assert_eq!(reason as u32, raw);
            assert!(!reason.as_code_str().is_empty());
            if raw > 0 {
                assert!(!reason.default_capability().is_empty());
            }
        }
        assert_eq!(RefusalReason::from_u32(16), Option::None);
        assert_eq!(RefusalReason::from_u32(u32::MAX), Option::None);
    }

    #[test]
    fn refusal_display_includes_code_shader_capability_and_detail() {
        let r = Air2Refusal::new(
            RefusalReason::UnsupportedTileImageblock,
            "glass_tile_blend",
            "threadgroup_imageblock address space 4 is unsupported on Vulkan",
        );
        let msg = r.to_string();
        assert!(msg.contains("UNSUPPORTED_TILE_IMAGEBLOCK"));
        assert!(msg.contains("glass_tile_blend"));
        assert!(msg.contains("metal.tile_imageblock"));
        assert!(msg.contains("address space 4"));

        let err = r.clone().into_error();
        assert!(err.is_refusal());
        assert_eq!(err.refusal(), Some(&r));
    }

    #[test]
    fn tile_and_imageblock_detectors_match_metal_air_forms() {
        assert!(is_tile_or_imageblock_metadata("air.tile"));
        assert!(is_tile_or_imageblock_metadata("air.imageblock"));
        assert!(is_tile_or_imageblock_metadata("air.threadgroup_imageblock"));
        assert!(is_tile_or_imageblock_metadata("air.tile_size"));
        assert!(is_tile_or_imageblock_metadata("air.pixel_position_in_tile"));
        assert!(is_tile_or_imageblock_metadata("air.pixels_per_tile"));
        assert!(!is_tile_or_imageblock_metadata("air.render_target"));
        assert!(!is_tile_or_imageblock_metadata("air.buffer"));

        assert!(is_tile_or_imageblock_intrinsic("air.read_imageblock_data.v4f16"));
        assert!(is_tile_or_imageblock_intrinsic("air.write_imageblock_data.v4f32"));
        assert!(is_tile_or_imageblock_intrinsic("air.get_imageblock_width"));
        assert!(is_tile_or_imageblock_intrinsic("air.get_tile_size"));
        assert!(is_tile_or_imageblock_intrinsic("air.tile_barrier"));
        assert!(!is_tile_or_imageblock_intrinsic("air.sample_texture_2d.v4f32"));
        assert!(!is_tile_or_imageblock_intrinsic("air.wg.barrier"));
    }

    #[test]
    fn pixel_format_classification_matches_exact_metal_sdk_boundaries() {
        assert_eq!(classify_metal_pixel_format(11), MetalPixelFormatClass::Standard);
        assert_eq!(classify_metal_pixel_format(31), MetalPixelFormatClass::Standard);
        assert_eq!(classify_metal_pixel_format(160), MetalPixelFormatClass::Pvrtc);
        assert_eq!(classify_metal_pixel_format(167), MetalPixelFormatClass::Pvrtc);
        assert_eq!(classify_metal_pixel_format(170), MetalPixelFormatClass::Etc2Eac);
        assert_eq!(classify_metal_pixel_format(183), MetalPixelFormatClass::Etc2Eac);
        assert_eq!(classify_metal_pixel_format(190), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(191), MetalPixelFormatClass::Unknown);
        assert_eq!(classify_metal_pixel_format(192), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(200), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(208), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(209), MetalPixelFormatClass::Unknown);
        assert_eq!(classify_metal_pixel_format(210), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(218), MetalPixelFormatClass::AstcLdr);
        assert_eq!(classify_metal_pixel_format(226), MetalPixelFormatClass::AstcHdr);
        assert_eq!(classify_metal_pixel_format(227), MetalPixelFormatClass::Unknown);
        assert_eq!(classify_metal_pixel_format(228), MetalPixelFormatClass::AstcHdr);
        assert_eq!(classify_metal_pixel_format(236), MetalPixelFormatClass::AstcHdr);
        assert_eq!(classify_metal_pixel_format(261), MetalPixelFormatClass::Depth32Stencil8);
        assert_eq!(classify_metal_pixel_format(262), MetalPixelFormatClass::Depth24Stencil8);
        let s8_err = validate_pixel_format_support(
            253,
            false,
            GpuQuirkFlags::FALLBACK_D24S8_ONLY,
            "stencil_only",
        )
        .unwrap_err();
        assert_eq!(
            s8_err.refusal().map(|r| r.required_capability.as_str()),
            Some("VK_FORMAT_S8_UINT")
        );
    }

    #[test]
    fn pixel_format_validation_respects_quirks_and_fallback_flag() {
        // ASTC LDR blocked on desktop NVIDIA/AMD when fallback disabled, allowed with fallback.
        let desktop_quirks = GpuQuirkFlags::NO_HW_ASTC | GpuQuirkFlags::NO_D24S8_FORMAT;
        let err = validate_pixel_format_support(186, false, desktop_quirks, "cg_astc_sample")
            .unwrap_err();
        assert_eq!(
            err.refusal().map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
        assert_eq!(
            validate_pixel_format_support(186, true, desktop_quirks, "cg_astc_sample").unwrap(),
            MetalPixelFormatClass::AstcLdr
        );

        // ASTC LDR passes natively on ARM Mali / V3D with ENABLE_HW_ASTC.
        let mali_quirks = GpuQuirkFlags::ENABLE_HW_ASTC;
        assert_eq!(
            validate_pixel_format_support(204, false, mali_quirks, "cg_astc_sample").unwrap(),
            MetalPixelFormatClass::AstcLdr
        );

        // BC1 blocked natively on V3D without fallback.
        let v3d_quirks = GpuQuirkFlags::NO_HW_BC_COMPRESSION | GpuQuirkFlags::FALLBACK_D24S8_ONLY;
        let bc_err = validate_pixel_format_support(130, false, v3d_quirks, "bc_tex").unwrap_err();
        assert_eq!(
            bc_err.refusal().map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );

        // XR10 and 2-plane YCbCr require host conversion/multi-plane lowering.
        assert_eq!(
            validate_pixel_format_support(552, true, GpuQuirkFlags::NONE, "xr10_fs").unwrap(),
            MetalPixelFormatClass::Xr10
        );
        assert_eq!(
            validate_pixel_format_support(554, false, GpuQuirkFlags::NONE, "xr10_fs")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
        assert_eq!(
            validate_pixel_format_support(500, true, GpuQuirkFlags::NONE, "ycbcr_fs").unwrap(),
            MetalPixelFormatClass::YCbCr2Plane
        );
        assert_eq!(
            validate_pixel_format_support(505, false, GpuQuirkFlags::NONE, "ycbcr_fs")
                .unwrap_err()
                .refusal()
                .map(|r| r.reason),
            Some(RefusalReason::UnsupportedPixelFormat)
        );
    }
}
