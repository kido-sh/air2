// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Target GPU capability profiles and capability flags shared across all `air2` backends.

use crate::error::AirError;
use crate::quirks::GpuQuirkFlags;

/// Deterministic graphics binding base for Metal `[[texture(i)]]` (`AIR2_TEX_BIND_BASE`).
pub const TEX_BIND_BASE: u32 = 32;

/// Deterministic graphics binding base for Metal `[[sampler(i)]]` (`AIR2_SAMP_BIND_BASE`).
pub const SAMP_BIND_BASE: u32 = 48;

/// Deterministic fragment binding base for Metal `[[color(i)]]` input attachments (`AIR2_INPUT_ATT_BIND_BASE`).
pub const INPUT_ATT_BIND_BASE: u32 = 64;

/// Default SPIR-V Specialization Constant base ID for compute workgroup size
/// `(LocalSizeId X, Y, Z)` (`AIR2_LOCAL_SIZE_ID_BASE`). Outside Metal's `0..=65535` range.
pub const LOCAL_SIZE_ID_BASE: u32 = 65536;

/// SPIR-V Specialization Constant base ID for Hikari G18 (`1000, 1001, 1002`).
pub const G18_LOCAL_SIZE_ID: u32 = 1000;

/// Maximum Metal `[[function_constant(N)]]` specialization ID (`AIR2_MAX_FC_SPEC_ID`).
pub const MAX_FC_SPEC_ID: u32 = 65535;

/// Maximum byte size eligible for opt-in `AddressSpace::Immediate` / PushConstant promotion.
pub const MAX_IMMEDIATE_BYTES: u32 = 256;

/// Default Vulkan guaranteed minimum `maxStorageBufferRange` (128 MiB).
pub const DEFAULT_MAX_STORAGE_BUFFER_RANGE: u32 = 128 * 1024 * 1024;

/// Synthetic `ptrtoint` hi32 namespace tags matching `include/air2.h` (`AIR2_PTR_TAG_*`).
pub const PTR_TAG_BYTES: u32 = 0x8000_0000;
pub const PTR_TAG_TG: u32 = 0x4000_0000;
pub const PTR_TAG_FN: u32 = 0x2000_0000;
pub const PTR_TAG_LUT: u32 = 0x1000_0000;

/// Backward-compatible alias for [`LOCAL_SIZE_ID_BASE`].
pub const DEFAULT_LOCAL_SIZE_SPEC_ID_BASE: u32 = LOCAL_SIZE_ID_BASE;

/// Backward-compatible alias for [`G18_LOCAL_SIZE_ID`].
pub const HIKARI_G18_LOCAL_SIZE_SPEC_ID_BASE: u32 = G18_LOCAL_SIZE_ID;

const VK_DEF_WG_MEM: u32 = 32 * 1024;
const V3D_WG_MEM: u32 = 16 * 1024;
const WEBGPU_MIN_WG_MEM: u32 = 16 * 1024;
const DEF_SUBGROUP_SIZE: u32 = 32;
const HALF_SUBGROUP_SIZE: u32 = 16;
const ARM_SSBO_ALIGN: u32 = 64;
const WEBGPU_SSBO_ALIGN: u32 = 256;

const _: () = {
    assert!(TEX_BIND_BASE < SAMP_BIND_BASE);
    assert!(SAMP_BIND_BASE < INPUT_ATT_BIND_BASE);
    assert!(LOCAL_SIZE_ID_BASE > MAX_FC_SPEC_ID);
    assert!((PTR_TAG_BYTES & PTR_TAG_TG) == 0);
    assert!((PTR_TAG_BYTES & PTR_TAG_FN) == 0);
    assert!((PTR_TAG_BYTES & PTR_TAG_LUT) == 0);
    assert!((PTR_TAG_TG & PTR_TAG_FN) == 0);
    assert!((PTR_TAG_TG & PTR_TAG_LUT) == 0);
    assert!((PTR_TAG_FN & PTR_TAG_LUT) == 0);
};

/// Vulkan subgroup capability bitmask matching `VkSubgroupFeatureFlagBits`.
pub const SUBGROUP_BASIC: u32 = 1 << 0;
pub const SUBGROUP_VOTE: u32 = 1 << 1;
pub const SUBGROUP_ARITHMETIC: u32 = 1 << 2;
pub const SUBGROUP_BALLOT: u32 = 1 << 3;
pub const SUBGROUP_SHUFFLE: u32 = 1 << 4;
pub const SUBGROUP_SHUFFLE_RELATIVE: u32 = 1 << 5;
pub const SUBGROUP_CLUSTERED: u32 = 1 << 6;
pub const SUBGROUP_ALL: u32 = SUBGROUP_BASIC
    | SUBGROUP_VOTE
    | SUBGROUP_ARITHMETIC
    | SUBGROUP_BALLOT
    | SUBGROUP_SHUFFLE
    | SUBGROUP_SHUFFLE_RELATIVE;

/// Preset target profiles for common GPU execution environments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TargetProfile {
    /// Generic Vulkan 1.3 compute GPU (SpecId base 65536, 32-lane subgroup).
    VulkanGeneric = 0,
    /// Apple Silicon G18 native SPIR-V backend (SpecId base 1000, BF16 capable).
    HikariG18 = 1,
    /// ARM Mali PanVK Vulkan 1.3 driver (16-lane subgroup emulated to 32 lanes).
    MaliPanvk = 2,
    /// Broadcom VideoCore VII / V3D 7.1 (zero Int64, 16-lane subgroup emulation).
    BroadcomV3d = 3,
    /// Browser / native WebGPU WGSL target.
    WebGpu = 4,
}

impl TargetProfile {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::VulkanGeneric),
            1 => Some(Self::HikariG18),
            2 => Some(Self::MaliPanvk),
            3 => Some(Self::BroadcomV3d),
            4 => Some(Self::WebGpu),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "vulkan" | "vulkan-generic" | "generic" => Some(Self::VulkanGeneric),
            "hikari-g18" | "hikari" | "g18" => Some(Self::HikariG18),
            "mali" | "mali-panvk" | "panvk" => Some(Self::MaliPanvk),
            "v3d" | "broadcom-v3d" | "rpi5" => Some(Self::BroadcomV3d),
            "webgpu" | "wgsl" => Some(Self::WebGpu),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::VulkanGeneric => "vulkan",
            Self::HikariG18 => "hikari-g18",
            Self::MaliPanvk => "mali",
            Self::BroadcomV3d => "v3d",
            Self::WebGpu => "webgpu",
        }
    }
}

/// Adaptive lowering tier for Apple `simdgroup_matrix_8x8` operations in WebGPU WGSL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum SubgroupMatrixTier {
    /// Select best supported tier from `TargetCaps` (SubgroupMatrix, Subgroups, then Baseline).
    #[default]
    Auto = 0,
    /// Tier 0: Hardware-native `chromium_experimental_subgroup_matrix`.
    SubgroupMatrix = 1,
    /// Tier 1: Zero-shared-memory register-tiled `enable subgroups;` with `subgroupShuffle`.
    Subgroups = 2,
    /// Tier 2: Universal WebGPU 1.0 fallback using a compact reused stride-9 workgroup scratchpad.
    Baseline = 3,
}

impl SubgroupMatrixTier {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::SubgroupMatrix),
            2 => Some(Self::Subgroups),
            3 => Some(Self::Baseline),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "subgroup-matrix" | "subgroup_matrix" | "tier0" | "hw" => Some(Self::SubgroupMatrix),
            "subgroups" | "subgroup" | "shuffle" | "tier1" => Some(Self::Subgroups),
            "baseline" | "fallback" | "webgpu1" | "tier2" => Some(Self::Baseline),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SubgroupMatrix => "subgroup-matrix",
            Self::Subgroups => "subgroups",
            Self::Baseline => "baseline",
        }
    }

    /// Resolve `Auto` into a concrete execution tier using `TargetCaps`.
    pub fn resolve(self, caps: &TargetCaps) -> Self {
        match self {
            Self::Auto => {
                if caps.has_coop_matrix_fp32_8x8 || caps.has_coop_matrix_fp16_8x8 {
                    Self::SubgroupMatrix
                } else if (caps.subgroup_ops & (SUBGROUP_BASIC | SUBGROUP_SHUFFLE))
                    == (SUBGROUP_BASIC | SUBGROUP_SHUFFLE)
                {
                    Self::Subgroups
                } else {
                    Self::Baseline
                }
            }
            concrete => concrete,
        }
    }
}

/// Hardware and runtime capability descriptor passed to `air2` compiler backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCaps {
    /// Base SPIR-V SpecId for `LocalSizeId` `(base, base + 1, base + 2)`.
    /// A value of `0` resolves to `DEFAULT_LOCAL_SIZE_SPEC_ID_BASE` (`65536`).
    pub local_size_spec_id_base: u32,
    /// Native IEEE-754 half-precision (`f16`) arithmetic support.
    pub has_float16: bool,
    /// Native `bfloat16` support (when false, software FP32 emulation is used).
    pub has_bfloat16: bool,
    /// Native 16-bit integer arithmetic support.
    pub has_int16: bool,
    /// Native 8-bit integer arithmetic support.
    pub has_int8: bool,
    /// 16-bit storage buffer access (`StorageBuffer16BitAccess`).
    pub has_storage_16bit: bool,
    /// 8-bit storage buffer access (`StorageBuffer8BitAccess`).
    pub has_storage_8bit: bool,
    /// Native 64-bit integer arithmetic support (when false, index narrowing is active).
    pub has_int64: bool,
    /// Probe-gated `SPV_KHR_cooperative_matrix` / `chromium_experimental_subgroup_matrix` FP16 8x8 support.
    pub has_coop_matrix_fp16_8x8: bool,
    /// Probe-gated `SPV_KHR_cooperative_matrix` / `chromium_experimental_subgroup_matrix` FP32 8x8 support.
    pub has_coop_matrix_fp32_8x8: bool,
    /// Probe-gated `SPV_KHR_ray_query` (`VK_KHR_ray_query` + `VK_KHR_acceleration_structure`) support.
    pub has_ray_query: bool,
    /// Probe-gated Vulkan 1.2 `shaderSubgroupExtendedTypes` support (`f16`/`i8`/`i16`/`i64` subgroup ops).
    pub has_subgroup_extended_types: bool,
    /// Probe-gated `SPV_EXT_shader_stencil_export` (`VK_EXT_shader_stencil_export`) support.
    pub has_stencil_export: bool,
    /// Probe-gated `VK_EXT_robustness2` `robustBufferAccess2` support for Push-SSBO fast path.
    pub has_robust_buffer_access2: bool,
    /// Probe-gated `shaderStorageImageReadWithoutFormat` support (false on Intel ANV).
    pub has_storage_image_read_without_format: bool,
    /// Probe-gated `shaderClipDistance` support (false on Mali PanVK).
    pub has_clip_distance: bool,
    /// Probe-gated `vertexPipelineStoresAndAtomics` support (false on Mali PanVK).
    pub has_vertex_stores_and_atomics: bool,
    /// Device `VkPhysicalDeviceLimits::maxStorageBufferRange` in bytes (`0` -> 128 MiB default).
    pub max_storage_buffer_range: u32,
    /// Maximum threadgroup / workgroup shared memory in bytes.
    pub max_workgroup_memory: u32,
    /// Bitmask of supported subgroup operations (`SUBGROUP_*`).
    pub subgroup_ops: u32,
    /// Hardware subgroup width (e.g. `32`, or `16` on Mali/V3D triggering 32-lane emulation).
    pub subgroup_size: u32,
    /// Minimum storage buffer offset alignment (power of 2; `0` or `1` disables sub-offset tracking).
    pub ssbo_offset_align: u32,
    /// Opt-in byte budget (`<= 256`) for promoting a small read-only `constant` buffer into
    /// `AddressSpace::Immediate` / SPIR-V `PushConstant`. `0` disables promotion.
    pub max_immediate_bytes: u32,
    /// Adaptive `simdgroup_matrix_8x8` tier selection for WGSL output.
    pub wgsl_matrix_tier: SubgroupMatrixTier,
    /// Resolved GPU driver quirk bitmask propagated alongside hardware caps.
    pub quirk_flags: GpuQuirkFlags,
}

impl Default for TargetCaps {
    fn default() -> Self {
        Self::from_profile(TargetProfile::VulkanGeneric)
    }
}

impl TargetCaps {
    /// Build a `TargetCaps` preset for the given `TargetProfile`.
    ///
    /// Note that hardware cooperative matrix flags (`has_coop_matrix_fp16_8x8` and
    /// `has_coop_matrix_fp32_8x8`) default to `false` across all presets so callers
    /// enable them only after probing host driver capability, guaranteeing zero
    /// regressions on drivers without `VK_KHR_cooperative_matrix`.
    pub fn from_profile(profile: TargetProfile) -> Self {
        match profile {
            TargetProfile::VulkanGeneric => Self {
                local_size_spec_id_base: LOCAL_SIZE_ID_BASE,
                has_float16: true,
                has_bfloat16: false,
                has_int16: true,
                has_int8: true,
                has_storage_16bit: true,
                has_storage_8bit: true,
                has_int64: true,
                has_coop_matrix_fp16_8x8: false,
                has_coop_matrix_fp32_8x8: false,
                has_ray_query: false,
                has_subgroup_extended_types: false,
                has_stencil_export: false,
                has_robust_buffer_access2: false,
                has_storage_image_read_without_format: true,
                has_clip_distance: true,
                has_vertex_stores_and_atomics: true,
                max_storage_buffer_range: DEFAULT_MAX_STORAGE_BUFFER_RANGE,
                max_workgroup_memory: VK_DEF_WG_MEM,
                subgroup_ops: SUBGROUP_ALL,
                subgroup_size: DEF_SUBGROUP_SIZE,
                ssbo_offset_align: 0,
                max_immediate_bytes: 0,
                wgsl_matrix_tier: SubgroupMatrixTier::Auto,
                quirk_flags: GpuQuirkFlags::NONE,
            },
            TargetProfile::HikariG18 => Self {
                local_size_spec_id_base: G18_LOCAL_SIZE_ID,
                has_float16: true,
                has_bfloat16: true,
                has_int16: true,
                has_int8: true,
                has_storage_16bit: true,
                has_storage_8bit: true,
                has_int64: true,
                has_coop_matrix_fp16_8x8: false,
                has_coop_matrix_fp32_8x8: false,
                has_ray_query: false,
                has_subgroup_extended_types: false,
                has_stencil_export: false,
                has_robust_buffer_access2: false,
                has_storage_image_read_without_format: true,
                has_clip_distance: true,
                has_vertex_stores_and_atomics: true,
                max_storage_buffer_range: DEFAULT_MAX_STORAGE_BUFFER_RANGE,
                max_workgroup_memory: VK_DEF_WG_MEM,
                subgroup_ops: SUBGROUP_ALL,
                subgroup_size: DEF_SUBGROUP_SIZE,
                ssbo_offset_align: 0,
                max_immediate_bytes: 0,
                wgsl_matrix_tier: SubgroupMatrixTier::Auto,
                quirk_flags: GpuQuirkFlags::NONE,
            },
            TargetProfile::MaliPanvk => Self {
                local_size_spec_id_base: LOCAL_SIZE_ID_BASE,
                has_float16: true,
                has_bfloat16: false,
                has_int16: true,
                has_int8: true,
                has_storage_16bit: true,
                has_storage_8bit: true,
                has_int64: true,
                has_coop_matrix_fp16_8x8: false,
                has_coop_matrix_fp32_8x8: false,
                has_ray_query: false,
                has_subgroup_extended_types: false,
                has_stencil_export: false,
                has_robust_buffer_access2: false,
                has_storage_image_read_without_format: true,
                has_clip_distance: false,
                has_vertex_stores_and_atomics: false,
                max_storage_buffer_range: DEFAULT_MAX_STORAGE_BUFFER_RANGE,
                max_workgroup_memory: VK_DEF_WG_MEM,
                subgroup_ops: SUBGROUP_ALL,
                subgroup_size: HALF_SUBGROUP_SIZE,
                ssbo_offset_align: ARM_SSBO_ALIGN,
                max_immediate_bytes: 0,
                wgsl_matrix_tier: SubgroupMatrixTier::Auto,
                quirk_flags: GpuQuirkFlags::NONE,
            },
            TargetProfile::BroadcomV3d => Self {
                local_size_spec_id_base: LOCAL_SIZE_ID_BASE,
                has_float16: true,
                has_bfloat16: false,
                has_int16: true,
                has_int8: true,
                has_storage_16bit: true,
                has_storage_8bit: true,
                has_int64: false,
                has_coop_matrix_fp16_8x8: false,
                has_coop_matrix_fp32_8x8: false,
                has_ray_query: false,
                has_subgroup_extended_types: false,
                has_stencil_export: false,
                has_robust_buffer_access2: false,
                has_storage_image_read_without_format: false,
                has_clip_distance: false,
                has_vertex_stores_and_atomics: false,
                max_storage_buffer_range: DEFAULT_MAX_STORAGE_BUFFER_RANGE,
                max_workgroup_memory: V3D_WG_MEM,
                subgroup_ops: SUBGROUP_ALL,
                subgroup_size: HALF_SUBGROUP_SIZE,
                ssbo_offset_align: ARM_SSBO_ALIGN,
                max_immediate_bytes: 0,
                wgsl_matrix_tier: SubgroupMatrixTier::Auto,
                quirk_flags: GpuQuirkFlags::NONE,
            },
            TargetProfile::WebGpu => Self {
                local_size_spec_id_base: LOCAL_SIZE_ID_BASE,
                has_float16: false,
                has_bfloat16: false,
                has_int16: false,
                has_int8: false,
                has_storage_16bit: false,
                has_storage_8bit: false,
                has_int64: false,
                has_coop_matrix_fp16_8x8: false,
                has_coop_matrix_fp32_8x8: false,
                has_ray_query: false,
                has_subgroup_extended_types: false,
                has_stencil_export: false,
                has_robust_buffer_access2: false,
                has_storage_image_read_without_format: false,
                has_clip_distance: false,
                has_vertex_stores_and_atomics: false,
                max_storage_buffer_range: DEFAULT_MAX_STORAGE_BUFFER_RANGE,
                max_workgroup_memory: WEBGPU_MIN_WG_MEM,
                subgroup_ops: 0,
                subgroup_size: DEF_SUBGROUP_SIZE,
                ssbo_offset_align: WEBGPU_SSBO_ALIGN,
                max_immediate_bytes: 0,
                wgsl_matrix_tier: SubgroupMatrixTier::Auto,
                quirk_flags: GpuQuirkFlags::NONE,
            },
        }
    }

    /// Resolve effective `LocalSizeId` SpecId base (mapping `0` to `65536`).
    pub fn effective_local_size_spec_id_base(&self) -> u32 {
        if self.local_size_spec_id_base == 0 {
            DEFAULT_LOCAL_SIZE_SPEC_ID_BASE
        } else {
            self.local_size_spec_id_base
        }
    }

    /// Resolve effective `maxStorageBufferRange` (mapping `0` to Vulkan minimum 128 MiB).
    pub fn effective_max_storage_buffer_range(&self) -> u32 {
        if self.max_storage_buffer_range == 0 {
            DEFAULT_MAX_STORAGE_BUFFER_RANGE
        } else {
            self.max_storage_buffer_range
        }
    }

    /// Validate invariants on capability fields before compilation.
    pub fn validate(&self) -> Result<(), AirError> {
        let base = self.effective_local_size_spec_id_base();
        if base > u32::MAX - 2 {
            return Err(AirError::InvalidInput(
                "local_size_spec_id_base overflows u32 range".to_string(),
            ));
        }
        if self.ssbo_offset_align > 1 && !self.ssbo_offset_align.is_power_of_two() {
            return Err(AirError::InvalidInput(
                "ssbo_offset_align must be zero, one, or a power of two".to_string(),
            ));
        }
        if self.max_immediate_bytes > MAX_IMMEDIATE_BYTES {
            return Err(AirError::InvalidInput(format!(
                "max_immediate_bytes {} exceeds {MAX_IMMEDIATE_BYTES}",
                self.max_immediate_bytes
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_profiles_match_expected_defaults() {
        let vk = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        assert_eq!(vk.effective_local_size_spec_id_base(), 65536);
        assert!(vk.has_int64);
        assert!(!vk.has_coop_matrix_fp16_8x8);
        assert!(!vk.has_coop_matrix_fp32_8x8);
        assert!(vk.validate().is_ok());

        let g18 = TargetCaps::from_profile(TargetProfile::HikariG18);
        assert_eq!(g18.effective_local_size_spec_id_base(), 1000);
        assert!(g18.has_bfloat16);
        assert!(g18.validate().is_ok());

        let v3d = TargetCaps::from_profile(TargetProfile::BroadcomV3d);
        assert!(!v3d.has_int64);
        assert_eq!(v3d.subgroup_size, 16);
        assert!(v3d.validate().is_ok());

        let mali = TargetCaps::from_profile(TargetProfile::MaliPanvk);
        assert!(mali.has_int64);
        assert_eq!(mali.subgroup_size, 16);
        assert!(mali.validate().is_ok());

        let webgpu = TargetCaps::from_profile(TargetProfile::WebGpu);
        assert_eq!(webgpu.subgroup_ops, 0);
        assert!(webgpu.validate().is_ok());
    }

    #[test]
    fn validation_rejects_bad_spec_id_base_and_alignment() {
        let caps = TargetCaps {
            local_size_spec_id_base: u32::MAX,
            ..Default::default()
        };
        assert!(caps.validate().is_err());

        let caps2 = TargetCaps {
            ssbo_offset_align: 48,
            ..Default::default()
        };
        assert!(caps2.validate().is_err());

        let caps3 = TargetCaps {
            local_size_spec_id_base: 0,
            ..Default::default()
        };
        assert_eq!(caps3.effective_local_size_spec_id_base(), 65536);
        assert!(caps3.validate().is_ok());
    }
}
