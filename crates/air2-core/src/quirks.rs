// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Data-driven GPU driver quirk table keyed by `(vendor, driver_id, device_arch, version_range)`.
//!
//! Provides zero-allocation resolution of shader-lowering and runtime capability quirks
//! across all eight supported GPU families (AMD RADV, Intel ANV, NVIDIA Proprietary & NVK,
//! ARM Mali Valhall/CSF & PanVK, Qualcomm Adreno Turnip, Broadcom V3D 7.1, Apple
//! Honeykrisp/AGX, and WebGPU Dawn & WebKit).

use std::fmt;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use crate::caps::{SubgroupMatrixTier, TargetCaps};

/// Canonical PCI vendor IDs used for GPU classification.
pub const PCI_VID_AMD: u32 = 0x1002;
pub const PCI_VID_APPLE: u32 = 0x106B;
pub const PCI_VID_NVIDIA: u32 = 0x10DE;
pub const PCI_VID_ARM: u32 = 0x13B5;
pub const PCI_VID_BROADCOM: u32 = 0x14E4;
pub const PCI_VID_QUALCOMM_PCIE: u32 = 0x17CB;
pub const PCI_VID_QUALCOMM: u32 = 0x5143;
pub const PCI_VID_INTEL: u32 = 0x8086;

const MAX_VERSION_STR_BYTES: usize = 64;
const MAX_DEVICE_NAME_SCAN_BYTES: usize = 256;
const V3D_MAX_WG_MEM_BYTES: u32 = 16 * 1024;
const V3D_MAX_WG_INVOCATIONS: u32 = 256;
const DEFAULT_WG_MEM_BYTES: u32 = 32 * 1024;

/// Coarse hardware vendor or runtime family classification.
///
/// Numeric values match `AIR2_GPU_VENDOR_*` in `include/air2.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GpuVendor {
    Unknown = 0,
    Amd = 1,
    Intel = 2,
    Nvidia = 3,
    Arm = 4,
    Qualcomm = 5,
    Broadcom = 6,
    Apple = 7,
    WebGpu = 8,
    Software = 9,
}

impl GpuVendor {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Amd),
            2 => Some(Self::Intel),
            3 => Some(Self::Nvidia),
            4 => Some(Self::Arm),
            5 => Some(Self::Qualcomm),
            6 => Some(Self::Broadcom),
            7 => Some(Self::Apple),
            8 => Some(Self::WebGpu),
            9 => Some(Self::Software),
            _ => None,
        }
    }

    /// Map a standard PCI vendor ID to [`GpuVendor`].
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            PCI_VID_AMD => Self::Amd,
            PCI_VID_INTEL => Self::Intel,
            PCI_VID_NVIDIA => Self::Nvidia,
            PCI_VID_ARM => Self::Arm,
            PCI_VID_QUALCOMM | PCI_VID_QUALCOMM_PCIE => Self::Qualcomm,
            PCI_VID_BROADCOM => Self::Broadcom,
            PCI_VID_APPLE => Self::Apple,
            _ => Self::Unknown,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Amd => "amd",
            Self::Intel => "intel",
            Self::Nvidia => "nvidia",
            Self::Arm => "arm",
            Self::Qualcomm => "qualcomm",
            Self::Broadcom => "broadcom",
            Self::Apple => "apple",
            Self::WebGpu => "webgpu",
            Self::Software => "software",
        }
    }
}

/// Graphics driver identifier aligned with Khronos `VkDriverId` values for Vulkan drivers
/// and a disjoint `0x10000+` namespace for WebGPU runtimes.
///
/// Numeric values match `AIR2_DRIVER_ID_*` in `include/air2.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GpuDriverId {
    Unknown = 0,
    AmdProprietary = 1,
    AmdOpenSource = 2,
    MesaRadv = 3,
    NvidiaProprietary = 4,
    IntelProprietaryWindows = 5,
    IntelOpenSourceMesa = 6,
    QualcommProprietary = 8,
    ArmProprietary = 9,
    GoogleSwiftshader = 10,
    BroadcomProprietary = 12,
    MesaLlvmPipe = 13,
    MoltenVk = 14,
    MesaTurnip = 18,
    MesaV3dv = 19,
    MesaPanvk = 20,
    MesaNvk = 24,
    MesaHoneykrisp = 26,
    /// Chrome / Chromium Dawn WebGPU runtime.
    WebGpuDawn = 0x1_0001,
    /// Apple Safari WebKit WebGPU runtime.
    WebGpuWebKit = 0x1_0002,
    /// Native / Firefox `wgpu` WebGPU runtime.
    WebGpuWgpu = 0x1_0003,
}

impl GpuDriverId {
    /// Convert a raw Khronos `VkDriverId` or `AIR2_DRIVER_ID_*` value.
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            1 => Self::AmdProprietary,
            2 => Self::AmdOpenSource,
            3 => Self::MesaRadv,
            4 => Self::NvidiaProprietary,
            5 => Self::IntelProprietaryWindows,
            6 => Self::IntelOpenSourceMesa,
            8 => Self::QualcommProprietary,
            9 => Self::ArmProprietary,
            10 => Self::GoogleSwiftshader,
            12 => Self::BroadcomProprietary,
            13 => Self::MesaLlvmPipe,
            14 => Self::MoltenVk,
            18 => Self::MesaTurnip,
            19 => Self::MesaV3dv,
            20 => Self::MesaPanvk,
            24 => Self::MesaNvk,
            26 => Self::MesaHoneykrisp,
            0x1_0001 => Self::WebGpuDawn,
            0x1_0002 => Self::WebGpuWebKit,
            0x1_0003 => Self::WebGpuWgpu,
            _ => Self::Unknown,
        }
    }

    /// Infer the primary [`GpuVendor`] from a driver identifier when PCI vendor ID is absent.
    pub const fn vendor_hint(self) -> GpuVendor {
        match self {
            Self::AmdProprietary | Self::AmdOpenSource | Self::MesaRadv => GpuVendor::Amd,
            Self::IntelProprietaryWindows | Self::IntelOpenSourceMesa => GpuVendor::Intel,
            Self::NvidiaProprietary | Self::MesaNvk => GpuVendor::Nvidia,
            Self::ArmProprietary | Self::MesaPanvk => GpuVendor::Arm,
            Self::QualcommProprietary | Self::MesaTurnip => GpuVendor::Qualcomm,
            Self::BroadcomProprietary | Self::MesaV3dv => GpuVendor::Broadcom,
            Self::MoltenVk | Self::MesaHoneykrisp => GpuVendor::Apple,
            Self::WebGpuDawn | Self::WebGpuWebKit | Self::WebGpuWgpu => GpuVendor::WebGpu,
            Self::GoogleSwiftshader | Self::MesaLlvmPipe => GpuVendor::Software,
            Self::Unknown => GpuVendor::Unknown,
        }
    }

    /// Return true when this driver ID identifies a browser or standalone WebGPU runtime.
    pub const fn is_webgpu(self) -> bool {
        matches!(self, Self::WebGpuDawn | Self::WebGpuWebKit | Self::WebGpuWgpu)
    }

    /// Return true when this driver ID identifies a CPU software rasterizer.
    pub const fn is_software(self) -> bool {
        matches!(self, Self::GoogleSwiftshader | Self::MesaLlvmPipe)
    }
}

/// Semantic `(major, minor, patch)` driver version tuple with total lexicographical ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(C)]
pub struct DriverVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl DriverVersion {
    pub const ZERO: Self = Self {
        major: 0,
        minor: 0,
        patch: 0,
    };

    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Decode standard Vulkan/Mesa `VK_MAKE_VERSION(major, minor, patch)` bit packing.
    pub const fn from_vk_standard(raw: u32) -> Self {
        Self {
            major: (raw >> 22) & 0x3FF,
            minor: (raw >> 12) & 0x3FF,
            patch: raw & 0xFFF,
        }
    }

    /// Decode NVIDIA proprietary Vulkan `driverVersion` bit packing.
    pub const fn from_nvidia_raw(raw: u32) -> Self {
        Self {
            major: (raw >> 22) & 0x3FF,
            minor: (raw >> 14) & 0xFF,
            patch: (raw >> 6) & 0xFF,
        }
    }

    /// Decode Intel proprietary Windows Vulkan `driverVersion` bit packing (`major=bits[31:14]`,
    /// `minor=bits[13:0]`).
    pub const fn from_intel_windows_raw(raw: u32) -> Self {
        Self {
            major: raw >> 14,
            minor: raw & 0x3FFF,
            patch: 0,
        }
    }

    /// Construct a version from an ARM Mali release pair (`r{release}p{patch}`).
    pub const fn from_arm_mali_release(release: u32, patch: u32) -> Self {
        Self {
            major: release,
            minor: patch,
            patch: 0,
        }
    }

    /// Decode a raw `VkPhysicalDeviceProperties::driverVersion` using driver-specific packing.
    ///
    /// Returns `None` for zero or drivers with non-standard decimal packing (such as MoltenVK).
    pub const fn from_vk_raw(driver_id: GpuDriverId, raw: u32) -> Option<Self> {
        if raw == 0 {
            return None;
        }
        match driver_id {
            GpuDriverId::NvidiaProprietary => Some(Self::from_nvidia_raw(raw)),
            GpuDriverId::IntelProprietaryWindows => Some(Self::from_intel_windows_raw(raw)),
            GpuDriverId::MoltenVk => None,
            _ => Some(Self::from_vk_standard(raw)),
        }
    }

    /// Parse an untrusted driver version string safely (`"26.2.4"`, `"Mesa 26.2.4"`,
    /// `"26.2.4-1ubuntu1"`, `"560.35.03"`, `"27.2"`, or ARM Mali `"r53p0"` / `"v1.r53p0-01eac0"`).
    ///
    /// Pre-release suffixes such as `-devel` or `-rc1` are stripped after the numeric core,
    /// so `"26.3.0-devel"` parses as `26.3.0`.
    /// Rejects inputs longer than 64 bytes (checked before trimming), empty strings, unknown
    /// prefixes, trailing garbage in release tags, and integer overflows.
    pub fn parse(input: &str) -> Option<Self> {
        if input.len() > MAX_VERSION_STR_BYTES {
            return None;
        }
        let mut trimmed = input.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip common real-world Vulkan `driverInfo` prefixes (`"Mesa 26.2.4"`, `"v1.r53p0-..."`).
        if trimmed.len() > 5
            && trimmed.as_bytes()[..4].eq_ignore_ascii_case(b"mesa")
            && trimmed.as_bytes()[4].is_ascii_whitespace()
        {
            trimmed = trimmed[5..].trim_start();
        } else if trimmed.len() > 3 && matches!(trimmed.as_bytes()[0], b'v' | b'V') {
            if let Some(dot) = trimmed.find('.') {
                if dot > 1
                    && trimmed.as_bytes()[1..dot].iter().all(|b| b.is_ascii_digit())
                    && trimmed
                        .as_bytes()
                        .get(dot + 1)
                        .is_some_and(|&b| matches!(b, b'r' | b'R'))
                {
                    trimmed = &trimmed[dot + 1..];
                }
            }
        }
        if trimmed.is_empty() {
            return None;
        }
        let bytes = trimmed.as_bytes();

        // ARM Mali release format: `r<release>p<patch>` (optionally followed by `-...` or space).
        if matches!(bytes[0], b'r' | b'R') {
            let rest = &trimmed[1..];
            let p_idx = rest.find(['p', 'P'])?;
            let rel_str = &rest[..p_idx];
            let after_p = &rest[p_idx + 1..];
            let patch_end = after_p
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(after_p.len());
            if rel_str.is_empty() || patch_end == 0 {
                return None;
            }
            if !rel_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let suffix = &after_p[patch_end..];
            if !suffix.is_empty() && !matches!(suffix.as_bytes()[0], b'-' | b'_' | b' ' | b'+') {
                return None;
            }
            let release = rel_str.parse::<u32>().ok()?;
            let patch = after_p[..patch_end].parse::<u32>().ok()?;
            return Some(Self::from_arm_mali_release(release, patch));
        }

        // Standard dotted decimal version: `major[.minor[.patch]][-distro-suffix]`.
        let core_end = trimmed
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(trimmed.len());
        if core_end == 0 {
            return None;
        }
        let suffix = &trimmed[core_end..];
        if !suffix.is_empty() && !matches!(suffix.as_bytes()[0], b'-' | b'_' | b' ' | b'+' | b'~')
        {
            return None;
        }
        let core = &trimmed[..core_end];
        let mut parts = core.split('.');
        let major_s = parts.next()?;
        if major_s.is_empty() {
            return None;
        }
        let major = major_s.parse::<u32>().ok()?;

        let minor = match parts.next() {
            Some(s) => {
                if s.is_empty() {
                    return None;
                }
                s.parse::<u32>().ok()?
            }
            None => 0,
        };
        let patch = match parts.next() {
            Some(s) => {
                if s.is_empty() {
                    return None;
                }
                s.parse::<u32>().ok()?
            }
            None => 0,
        };
        // Reject malformed trailing empty dots like "26.2.4." while tolerating a 4th numeric build digit.
        if let Some(fourth) = parts.next() {
            if fourth.is_empty() || fourth.parse::<u32>().is_err() || parts.next().is_some() {
                return None;
            }
        }
        Some(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for DriverVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Endpoint constraint for a [`VersionRange`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VersionBound {
    Unbounded,
    Inclusive(DriverVersion),
    Exclusive(DriverVersion),
}

/// Half-open, closed, or unbounded driver version range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VersionRange {
    pub min: VersionBound,
    pub max: VersionBound,
}

impl VersionRange {
    /// Matches every version, including unknown versions.
    pub const ANY: Self = Self {
        min: VersionBound::Unbounded,
        max: VersionBound::Unbounded,
    };

    /// Matches versions `>= min`.
    pub const fn at_least(min: DriverVersion) -> Self {
        Self {
            min: VersionBound::Inclusive(min),
            max: VersionBound::Unbounded,
        }
    }

    /// Matches versions `< max`.
    pub const fn below(max: DriverVersion) -> Self {
        Self {
            min: VersionBound::Unbounded,
            max: VersionBound::Exclusive(max),
        }
    }

    /// Matches versions `<= max`.
    pub const fn at_most(max: DriverVersion) -> Self {
        Self {
            min: VersionBound::Unbounded,
            max: VersionBound::Inclusive(max),
        }
    }

    /// Matches versions in `[min, max]`.
    pub const fn inclusive(min: DriverVersion, max: DriverVersion) -> Self {
        Self {
            min: VersionBound::Inclusive(min),
            max: VersionBound::Inclusive(max),
        }
    }

    /// Matches versions in `[min, max)`.
    pub const fn half_open(min: DriverVersion, max: DriverVersion) -> Self {
        Self {
            min: VersionBound::Inclusive(min),
            max: VersionBound::Exclusive(max),
        }
    }

    /// Return true when neither lower nor upper bound is constrained.
    pub const fn is_unbounded(&self) -> bool {
        matches!(
            (self.min, self.max),
            (VersionBound::Unbounded, VersionBound::Unbounded)
        )
    }

    /// Evaluate whether `version` satisfies this range.
    pub const fn contains(&self, version: DriverVersion) -> bool {
        let min_ok = match self.min {
            VersionBound::Unbounded => true,
            VersionBound::Inclusive(lo) => version_cmp(version, lo) >= 0,
            VersionBound::Exclusive(lo) => version_cmp(version, lo) > 0,
        };
        if !min_ok {
            return false;
        }
        match self.max {
            VersionBound::Unbounded => true,
            VersionBound::Inclusive(hi) => version_cmp(version, hi) <= 0,
            VersionBound::Exclusive(hi) => version_cmp(version, hi) < 0,
        }
    }

    /// Evaluate membership for an optional driver version with explicit unknown-version policy.
    pub const fn matches(&self, version: Option<DriverVersion>, apply_when_unknown: bool) -> bool {
        match version {
            Some(v) => self.contains(v),
            None => self.is_unbounded() || apply_when_unknown,
        }
    }
}

const fn version_cmp(a: DriverVersion, b: DriverVersion) -> i8 {
    if a.major != b.major {
        return if a.major < b.major { -1 } else { 1 };
    }
    if a.minor != b.minor {
        return if a.minor < b.minor { -1 } else { 1 };
    }
    if a.patch != b.patch {
        return if a.patch < b.patch { -1 } else { 1 };
    }
    0
}

/// Zero-allocation bounded ASCII case-insensitive architecture matcher against GPU device names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchPattern {
    Any,
    Contains(&'static str),
    AnyOf(&'static [&'static str]),
}

impl ArchPattern {
    pub fn matches(self, device_name: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Contains(needle) => ascii_contains_ignore_case(device_name, needle),
            Self::AnyOf(needles) => needles
                .iter()
                .any(|&n| ascii_contains_ignore_case(device_name, n)),
        }
    }
}

fn ascii_contains_ignore_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let h = haystack.as_bytes();
    let h_len = h.len().min(MAX_DEVICE_NAME_SCAN_BYTES);
    let h = &h[..h_len];
    let n = needle.as_bytes();
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n.iter()).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}

/// Typed bitset of GPU driver and shader-lowering quirks.
///
/// Bit positions match `AIR2_QUIRK_*` in `include/air2.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct GpuQuirkFlags(u64);

impl GpuQuirkFlags {
    pub const NONE: Self = Self(0);
    /// Request 32-lane subgroups via `subgroupSizeControl` (AMD RADV 64->32, Intel ANV 8/16->32).
    pub const PREFER_SUBGROUP_SIZE_32: Self = Self(1 << 0);
    /// Emulate 32-lane Metal simdgroups on 16-lane hardware or without subgroup extensions.
    pub const EMULATE_32_LANE_SUBGROUPS: Self = Self(1 << 1);
    /// Pin 64-lane subgroups on 64/128-lane Adreno Turnip to prevent 128-lane ballot truncation.
    pub const CLAMP_SUBGROUP_SIZE_64: Self = Self(1 << 2);
    /// Rewrite `OpLogicalNotEqual` to avoid ARM `libmali` boolean inversion miscompilation.
    pub const AVOID_LOGICAL_NOT_EQUAL: Self = Self(1 << 3);
    /// Enable `OpSpecConstant` control-flow header specialization for register-starved compilers (V3D).
    pub const ENABLE_HEADER_SPEC_OPT: Self = Self(1 << 4);
    /// Target lacks native `shaderInt64`; activate 32-bit index narrowing and split-u32 64-bit math.
    pub const NO_SHADER_INT64: Self = Self(1 << 5);
    /// Target lacks `VK_KHR_shader_subgroup_extended_types`; widen narrow/64-bit subgroup ops.
    pub const NO_SUBGROUP_EXTENDED_TYPES: Self = Self(1 << 6);
    /// Target lacks hardware `textureCompressionASTC_LDR`; require software/transcode fallback.
    pub const NO_HW_ASTC: Self = Self(1 << 7);
    /// Target lacks hardware BC1..BC7 compression (`textureCompressionBC`); require decode fallback.
    pub const NO_HW_BC_COMPRESSION: Self = Self(1 << 8);
    /// Target lacks `shaderStorageImage{Read,Write}WithoutFormat`; specialize explicit image formats.
    pub const REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT: Self = Self(1 << 9);
    /// Prefer `VK_EXT_external_memory_host` zero-copy tier (NVIDIA proprietary / `nvgpu`).
    pub const REQUIRE_HOST_PTR_EXT_MEMORY: Self = Self(1 << 10);
    /// Target lacks `shaderClipDistance` (Mali PanVK, Mali-G720, Broadcom V3D 7.1).
    pub const DISABLE_CLIP_DISTANCE: Self = Self(1 << 11);
    /// Target lacks `vertexPipelineStoresAndAtomics` (Mali PanVK, Broadcom V3D 7.1, WebGPU).
    pub const DISABLE_VERTEX_STORES: Self = Self(1 << 12);
    /// Target caps compute workgroups at 256 invocations (Broadcom V3D 7.1).
    pub const CAP_WORKGROUP_INVOCATIONS_256: Self = Self(1 << 13);
    /// Avoid WGSL `atomicCompareExchangeWeak` to work around WebKit MSL address-space bug.
    pub const AVOID_ATOMIC_CMPXCHG_WEAK: Self = Self(1 << 14);
    /// Cap active storage buffers per shader stage to 10 (Chrome Dawn WebGPU limit).
    pub const CAP_STORAGE_BUFFERS_10: Self = Self(1 << 15);
    /// Emit `diagnostic(off, derivative_uniformity)` / `subgroup_uniformity` for WebGPU control flow.
    pub const REQUIRE_NON_UNIFORM_DERIVATIVE_DIAG: Self = Self(1 << 16);
    /// Enforce 16 KiB page alignment for external memory and allocations (Apple Silicon / Honeykrisp).
    pub const REQUIRE_16K_PAGE_ALIGNMENT: Self = Self(1 << 17);
    /// Target lacks native `D32_SFLOAT_S8_UINT` and `S8_UINT`; fall back to `D24_UNORM_S8_UINT`.
    pub const FALLBACK_D24S8_ONLY: Self = Self(1 << 18);
    /// Target lacks `VK_FORMAT_D24_UNORM_S8_UINT`; map to `D32_SFLOAT_S8_UINT` (AMD RADV).
    pub const NO_D24S8_FORMAT: Self = Self(1 << 19);
    /// Append page-aligned tail guard to imported DMA-buf buffers for TMU over-read safety (V3D).
    pub const REQUIRE_TAIL_GUARD_PAGE: Self = Self(1 << 20);
    /// Target lacks `storageBuffer8BitAccess` (Qualcomm Adreno Turnip).
    pub const DISABLE_STORAGE_BUFFER_8BIT: Self = Self(1 << 21);
    /// Target lacks `VK_KHR_dynamic_rendering_local_read`; use render-pass or split-pass FB fetch.
    pub const REQUIRE_FBFETCH_RENDERPASS_FALLBACK: Self = Self(1 << 22);
    /// Disable WebGPU 64-bit loop-bounding counters in SPIR-V output to cut register pressure.
    pub const FORCE_NO_LOOP_BOUNDING_SPIRV: Self = Self(1 << 23);
    /// Prefer `PhysicalStorageBuffer64` BDA for buffers above 128 MiB `maxStorageBufferRange` (Turnip).
    pub const PREFER_BDA_OVER_SSBO_RANGE: Self = Self(1 << 24);
    /// Serialize concurrent `wgpu`/Vulkan instance creation and teardown on Mesa < 26.3.
    pub const SERIALIZE_WGPU_INSTANCE_TEARDOWN: Self = Self(1 << 25);
    /// Target lacks native Metal tile/imageblock lowering; refuse tile/imageblock shaders fail-closed.
    pub const BLOCK_TILE_IMAGEBLOCK: Self = Self(1 << 26);
    /// Target hardware natively supports `textureCompressionASTC_LDR` (Mali, Adreno, V3D, Apple).
    pub const ENABLE_HW_ASTC: Self = Self(1 << 27);
    /// Target caps compute workgroup shared memory at 16 KiB (Broadcom V3D 7.1, WebGPU baseline).
    pub const CAP_WORKGROUP_MEM_16K: Self = Self(1 << 28);
    /// Target does not expose subgroup extensions; force Baseline workgroup-scratchpad emulation.
    pub const DISABLE_SUBGROUPS: Self = Self(1 << 29);

    pub const ALL_KNOWN_MASK: u64 = (1u64 << 30) - 1;

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub const fn from_bits_truncate(bits: u64) -> Self {
        Self(bits & Self::ALL_KNOWN_MASK)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Apply conservative capability restrictions implied by these quirks onto [`TargetCaps`].
    pub fn apply_to_caps(self, caps: &mut TargetCaps) {
        caps.quirk_flags |= self;
        if self.contains(Self::NO_SHADER_INT64) {
            caps.has_int64 = false;
        }
        if self.contains(Self::NO_SUBGROUP_EXTENDED_TYPES) {
            caps.has_subgroup_extended_types = false;
        }
        if self.contains(Self::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT) {
            caps.has_storage_image_read_without_format = false;
        }
        if self.contains(Self::DISABLE_CLIP_DISTANCE) {
            caps.has_clip_distance = false;
        }
        if self.contains(Self::DISABLE_VERTEX_STORES) {
            caps.has_vertex_stores_and_atomics = false;
        }
        if self.contains(Self::DISABLE_STORAGE_BUFFER_8BIT) {
            caps.has_storage_8bit = false;
        }
        if self.contains(Self::CAP_WORKGROUP_MEM_16K)
            && (caps.max_workgroup_memory == 0 || caps.max_workgroup_memory > V3D_MAX_WG_MEM_BYTES)
        {
            caps.max_workgroup_memory = V3D_MAX_WG_MEM_BYTES;
        }
        if self.contains(Self::DISABLE_SUBGROUPS) {
            caps.subgroup_ops = 0;
            caps.wgsl_matrix_tier = SubgroupMatrixTier::Baseline;
        } else if self.contains(Self::EMULATE_32_LANE_SUBGROUPS) {
            if caps.subgroup_size == 0 || caps.subgroup_size > 16 {
                caps.subgroup_size = 16;
            }
        } else if self.contains(Self::CLAMP_SUBGROUP_SIZE_64) {
            caps.subgroup_size = 64;
        } else if self.contains(Self::PREFER_SUBGROUP_SIZE_32) {
            caps.subgroup_size = 32;
        }
    }
}

impl BitOr for GpuQuirkFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for GpuQuirkFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for GpuQuirkFlags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for GpuQuirkFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// One static row in the data-driven [`GPU_DRIVER_QUIRK_TABLE`].
///
/// Rules apply in deterministic `(priority, table_index)` order. Later or higher-priority
/// rules may add flags via `add_flags` and clear inherited flags via `clear_flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDriverQuirkEntry {
    pub id: &'static str,
    pub vendor: Option<GpuVendor>,
    pub driver_id: Option<GpuDriverId>,
    pub arch_pattern: ArchPattern,
    pub version_range: VersionRange,
    /// Whether this rule applies conservatively when the caller provides `driver_version = None`.
    pub apply_when_version_unknown: bool,
    /// Precedence rank: lower values apply first, higher values override earlier entries.
    pub priority: u16,
    pub add_flags: GpuQuirkFlags,
    pub clear_flags: GpuQuirkFlags,
    pub rationale: &'static str,
}

impl GpuDriverQuirkEntry {
    /// Check whether this table entry matches a resolved device descriptor.
    pub fn matches(&self, resolved_vendor: GpuVendor, desc: &GpuDeviceDescriptor<'_>) -> bool {
        if let Some(v) = self.vendor {
            if v != resolved_vendor {
                return false;
            }
        }
        if let Some(d) = self.driver_id {
            if d != desc.driver_id {
                return false;
            }
        }
        if !self.arch_pattern.matches(desc.device_name) {
            return false;
        }
        self.version_range
            .matches(desc.driver_version, self.apply_when_version_unknown)
    }
}

/// Input device and driver identity passed to [`resolve_gpu_quirks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDeviceDescriptor<'a> {
    pub vendor_id: u32,
    pub vendor: Option<GpuVendor>,
    pub driver_id: GpuDriverId,
    pub driver_version: Option<DriverVersion>,
    pub device_name: &'a str,
}

impl<'a> GpuDeviceDescriptor<'a> {
    pub const fn new(
        vendor_id: u32,
        driver_id: GpuDriverId,
        driver_version: Option<DriverVersion>,
        device_name: &'a str,
    ) -> Self {
        Self {
            vendor_id,
            vendor: None,
            driver_id,
            driver_version,
            device_name,
        }
    }

    /// Resolve effective vendor from explicit non-Unknown override, WebGPU runtime check,
    /// software driver/adapter check, PCI ID, or driver hint.
    pub fn resolved_vendor(&self) -> GpuVendor {
        if let Some(v) = self.vendor.filter(|&v| v != GpuVendor::Unknown) {
            return v;
        }
        if self.driver_id.is_webgpu() {
            return GpuVendor::WebGpu;
        }
        if self.driver_id.is_software()
            || ascii_contains_ignore_case(self.device_name, "llvmpipe")
            || ascii_contains_ignore_case(self.device_name, "lavapipe")
            || ascii_contains_ignore_case(self.device_name, "swiftshader")
        {
            return GpuVendor::Software;
        }
        let from_pci = GpuVendor::from_pci_vendor_id(self.vendor_id);
        if from_pci != GpuVendor::Unknown {
            return from_pci;
        }
        self.driver_id.vendor_hint()
    }
}

/// Complete resolved quirk set, recommended limits, and audit trail of matched table rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGpuQuirks {
    pub vendor: GpuVendor,
    pub driver_id: GpuDriverId,
    pub driver_version: Option<DriverVersion>,
    pub flags: GpuQuirkFlags,
    pub matched_rules: Vec<&'static GpuDriverQuirkEntry>,
    pub recommended_subgroup_size: u32,
    pub recommended_max_workgroup_memory: u32,
    pub recommended_max_workgroup_invocations: u32,
}

impl ResolvedGpuQuirks {
    /// Apply resolved quirks onto a [`TargetCaps`] instance without shrinking probed
    /// workgroup shared memory unless `CAP_WORKGROUP_MEM_16K` is set.
    pub fn apply_to_caps(&self, caps: &mut TargetCaps) {
        self.flags.apply_to_caps(caps);
    }
}

// Priority tiers for deterministic rule layering:
const PRIO_GLOBAL_BASELINE: u16 = 50;
const PRIO_VENDOR_BASELINE: u16 = 100;
const PRIO_DRIVER_BASELINE: u16 = 200;
const PRIO_DRIVER_VERSION: u16 = 300;
const PRIO_ARCH_OVERRIDE: u16 = 400;

/// Canonical data-driven GPU driver quirk table covering all eight GPU families plus
/// conservative unknown-driver and software-rasterizer defaults.
///
/// Entries are strictly sorted in non-decreasing `priority` order so resolution runs in a
/// single zero-allocation linear pass.
pub static GPU_DRIVER_QUIRK_TABLE: &[GpuDriverQuirkEntry] = &[
    // =========================================================================
    // Priority 50: Global fail-closed baseline
    // =========================================================================
    GpuDriverQuirkEntry {
        id: "global-block-tile-imageblock",
        vendor: None,
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_GLOBAL_BASELINE,
        add_flags: GpuQuirkFlags::BLOCK_TILE_IMAGEBLOCK,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Metal tile shaders and threadgroup_imageblock have no direct Vulkan or WebGPU lowering and must fail closed.",
    },
    // =========================================================================
    // Priority 100: Vendor & runtime baselines (all 8 GPU families + fallback)
    // =========================================================================
    GpuDriverQuirkEntry {
        id: "unknown-driver-conservative-defaults",
        vendor: Some(GpuVendor::Unknown),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_HW_ASTC
            .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES)
            .union(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K)
            .union(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Unknown drivers default conservatively to Vulkan 1.3 minimum shared memory/invocation floor, no HW ASTC, and no extended subgroup types until probed.",
    },
    GpuDriverQuirkEntry {
        id: "software-rasterizer-baseline",
        vendor: Some(GpuVendor::Software),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV
            .union(GpuQuirkFlags::DISABLE_SUBGROUPS)
            .union(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS)
            .union(GpuQuirkFlags::NO_HW_ASTC),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Software Vulkan rasterizers (Lavapipe/SwiftShader) use narrow 4/8-lane SIMD and use scratchpad subgroup emulation with no SPIR-V loop bounding.",
    },
    GpuDriverQuirkEntry {
        id: "amd-vendor-baseline",
        vendor: Some(GpuVendor::Amd),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_HW_ASTC
            .union(GpuQuirkFlags::NO_D24S8_FORMAT)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "AMD desktop/integrated GPUs lack hardware ASTC and D24_UNORM_S8_UINT and benefit from disabling SPIR-V loop bounding.",
    },
    GpuDriverQuirkEntry {
        id: "intel-vendor-baseline",
        vendor: Some(GpuVendor::Intel),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_HW_ASTC.union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Intel desktop/integrated GPUs lack hardware ASTC LDR and benefit from disabling SPIR-V loop bounding.",
    },
    GpuDriverQuirkEntry {
        id: "nvidia-vendor-baseline",
        vendor: Some(GpuVendor::Nvidia),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_HW_ASTC
            .union(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "NVIDIA GPUs natively execute 32-lane warps and lack hardware ASTC LDR support.",
    },
    GpuDriverQuirkEntry {
        id: "arm-mali-vendor-baseline",
        vendor: Some(GpuVendor::Arm),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS
            .union(GpuQuirkFlags::ENABLE_HW_ASTC)
            .union(GpuQuirkFlags::DISABLE_CLIP_DISTANCE)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NO_HW_ASTC,
        rationale: "ARM Mali Valhall/CSF uses 16-lane warps (emulated to 32 lanes), natively decodes ASTC LDR, and omits shaderClipDistance.",
    },
    GpuDriverQuirkEntry {
        id: "qualcomm-adreno-vendor-baseline",
        vendor: Some(GpuVendor::Qualcomm),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::ENABLE_HW_ASTC
            .union(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NO_HW_ASTC,
        rationale: "Qualcomm Adreno natively supports ASTC LDR and uses 64/128-lane fibers where clamping to 64 preserves 64-bit ballot semantics.",
    },
    GpuDriverQuirkEntry {
        id: "broadcom-v3d-vendor-baseline",
        vendor: Some(GpuVendor::Broadcom),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_SHADER_INT64
            .union(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS)
            .union(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256)
            .union(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K)
            .union(GpuQuirkFlags::ENABLE_HW_ASTC)
            .union(GpuQuirkFlags::NO_HW_BC_COMPRESSION)
            .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES)
            .union(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT)
            .union(GpuQuirkFlags::DISABLE_CLIP_DISTANCE)
            .union(GpuQuirkFlags::DISABLE_VERTEX_STORES)
            .union(GpuQuirkFlags::FALLBACK_D24S8_ONLY)
            .union(GpuQuirkFlags::REQUIRE_TAIL_GUARD_PAGE)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NO_HW_ASTC,
        rationale: "Broadcom V3D 7.1 has no shaderInt64 or HW BC, caps workgroups at 256 invocations / 16 KiB, uses 16-lane QPU SIMD, requires D24S8 and TMU tail guard, and has HW ASTC.",
    },
    GpuDriverQuirkEntry {
        id: "apple-vendor-baseline",
        vendor: Some(GpuVendor::Apple),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::ENABLE_HW_ASTC
            .union(GpuQuirkFlags::NO_D24S8_FORMAT)
            .union(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32)
            .union(GpuQuirkFlags::REQUIRE_16K_PAGE_ALIGNMENT)
            .union(GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV),
        clear_flags: GpuQuirkFlags::NO_HW_ASTC,
        rationale: "Apple AGX / Honeykrisp uses 32-lane SIMD, 16 KiB page alignment, native HW ASTC LDR, and lacks hardware D24S8.",
    },
    GpuDriverQuirkEntry {
        id: "webgpu-vendor-baseline",
        vendor: Some(GpuVendor::WebGpu),
        driver_id: None,
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_VENDOR_BASELINE,
        add_flags: GpuQuirkFlags::NO_SHADER_INT64
            .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES)
            .union(GpuQuirkFlags::NO_HW_ASTC)
            .union(GpuQuirkFlags::NO_HW_BC_COMPRESSION)
            .union(GpuQuirkFlags::DISABLE_CLIP_DISTANCE)
            .union(GpuQuirkFlags::DISABLE_VERTEX_STORES)
            .union(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT)
            .union(GpuQuirkFlags::REQUIRE_NON_UNIFORM_DERIVATIVE_DIAG)
            .union(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK)
            .union(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K)
            .union(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "W3C WebGPU WGSL baseline lacks i64, vertex writable storage, native SubpassData FB fetch, and optional ASTC/BC, and defaults to 256 invocations / 16 KiB shared memory.",
    },
    // =========================================================================
    // Priority 200: Driver-family baselines
    // =========================================================================
    GpuDriverQuirkEntry {
        id: "amd-radv-prefer-32-lane-subgroups",
        vendor: Some(GpuVendor::Amd),
        driver_id: Some(GpuDriverId::MesaRadv),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::at_least(DriverVersion::new(23, 0, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "RADV defaults to 64-lane SIMD on RDNA2/3/4; pinning 32-lane via subgroupSizeControl matches Apple 32-lane simdgroups.",
    },
    GpuDriverQuirkEntry {
        id: "intel-anv-pin-simd32-and-explicit-storage-fmt",
        vendor: Some(GpuVendor::Intel),
        driver_id: Some(GpuDriverId::IntelOpenSourceMesa),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32
            .union(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa ANV selects SIMD16 unless requiredSubgroupSize=32 is pinned and requires explicit storage image formats on read-without-format gaps.",
    },
    GpuDriverQuirkEntry {
        id: "nvidia-proprietary-host-ptr-tier",
        vendor: Some(GpuVendor::Nvidia),
        driver_id: Some(GpuDriverId::NvidiaProprietary),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::REQUIRE_HOST_PTR_EXT_MEMORY,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "NVIDIA proprietary Vulkan and Tegra nvgpu use VK_EXT_external_memory_host when udmabuf is absent.",
    },
    GpuDriverQuirkEntry {
        id: "arm-panvk-baseline",
        vendor: Some(GpuVendor::Arm),
        driver_id: Some(GpuDriverId::MesaPanvk),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::DISABLE_VERTEX_STORES
            .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa PanVK omits vertexPipelineStoresAndAtomics and defaults conservatively on extended subgroup types.",
    },
    GpuDriverQuirkEntry {
        id: "qualcomm-turnip-ssbo-range-and-no-8bit-ssbo",
        vendor: Some(GpuVendor::Qualcomm),
        driver_id: Some(GpuDriverId::MesaTurnip),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::DISABLE_STORAGE_BUFFER_8BIT
            .union(GpuQuirkFlags::PREFER_BDA_OVER_SSBO_RANGE),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa Turnip (Adreno 643) lacks storageBuffer8BitAccess and caps maxStorageBufferRange at 128 MiB while supporting 4 GiB via BDA.",
    },
    GpuDriverQuirkEntry {
        id: "broadcom-v3dv-header-spec-opt",
        vendor: Some(GpuVendor::Broadcom),
        driver_id: Some(GpuDriverId::MesaV3dv),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::ENABLE_HEADER_SPEC_OPT,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa v3dv QPU register allocator spills severely on monolithic compositor switch shaders unless header OpSpecConstant specialization is active.",
    },
    GpuDriverQuirkEntry {
        id: "webgpu-dawn-storage-buffer-cap",
        vendor: Some(GpuVendor::WebGpu),
        driver_id: Some(GpuDriverId::WebGpuDawn),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::CAP_STORAGE_BUFFERS_10,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Chrome Dawn reports maxStorageBuffersPerShaderStage = 10 on desktop Apple/Vulkan adapters, requiring dead buffer pruning.",
    },
    GpuDriverQuirkEntry {
        id: "webgpu-webkit-safari-cmpxchg-and-no-subgroups",
        vendor: Some(GpuVendor::WebGpu),
        driver_id: Some(GpuDriverId::WebGpuWebKit),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_BASELINE,
        add_flags: GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK
            .union(GpuQuirkFlags::DISABLE_SUBGROUPS)
            .union(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Safari WebKit WebGPU miscompiles atomicCompareExchangeWeak decltype address-space qualifiers in MSL and omits the subgroups feature.",
    },
    // =========================================================================
    // Priority 300: Driver version-range quirks (all restrictive `below(..)` rules fail closed)
    // =========================================================================
    GpuDriverQuirkEntry {
        id: "amd-radv-pre-24-2-fallback-fbfetch",
        vendor: Some(GpuVendor::Amd),
        driver_id: Some(GpuDriverId::MesaRadv),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(24, 2, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa RADV prior to 24.2 predates VK_KHR_dynamic_rendering_local_read and requires render-pass input attachments.",
    },
    GpuDriverQuirkEntry {
        id: "amd-radv-pre-26-3-serialize-instance-teardown",
        vendor: Some(GpuVendor::Amd),
        driver_id: Some(GpuDriverId::MesaRadv),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(26, 3, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa RADV 26.2.x exhibited cold shader-cache races under parallel multi-instance initialization.",
    },
    GpuDriverQuirkEntry {
        id: "intel-anv-pre-24-2-no-dynamic-local-read",
        vendor: Some(GpuVendor::Intel),
        driver_id: Some(GpuDriverId::IntelOpenSourceMesa),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(24, 2, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES
            .union(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa ANV releases prior to 24.2 predate VK_KHR_dynamic_rendering_local_read and require conservative subgroup widening.",
    },
    GpuDriverQuirkEntry {
        id: "intel-anv-pre-26-3-serialize-teardown",
        vendor: Some(GpuVendor::Intel),
        driver_id: Some(GpuDriverId::IntelOpenSourceMesa),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(26, 3, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa ANV 26.2.x can SIGSEGV when four or more wgpu/Vulkan instances destroy concurrently.",
    },
    GpuDriverQuirkEntry {
        id: "nvidia-proprietary-pre-550-renderpass-fbfetch",
        vendor: Some(GpuVendor::Nvidia),
        driver_id: Some(GpuDriverId::NvidiaProprietary),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(550, 0, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "NVIDIA proprietary drivers before 550 (including Tegra L4T R35) lack VK_KHR_dynamic_rendering_local_read.",
    },
    GpuDriverQuirkEntry {
        id: "nvidia-nvk-pre-25-no-sg-extended-types",
        vendor: Some(GpuVendor::Nvidia),
        driver_id: Some(GpuDriverId::MesaNvk),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(25, 0, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES
            .union(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK),
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Early Mesa NVK releases (< 25.0) require conservative extended-type widening and render-pass FB fetch fallback.",
    },
    GpuDriverQuirkEntry {
        id: "arm-libmali-avoid-logical-not-equal",
        vendor: Some(GpuVendor::Arm),
        driver_id: Some(GpuDriverId::ArmProprietary),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "ARM proprietary libmali (verified on r53p0 / VK 1.3.296 Mali-G720) inverts OpLogicalNotEqual on bool vs true; kept active until a fixed release is verified.",
    },
    GpuDriverQuirkEntry {
        id: "arm-libmali-pre-r53p0-no-sg-extended-types",
        vendor: Some(GpuVendor::Arm),
        driver_id: Some(GpuDriverId::ArmProprietary),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::from_arm_mali_release(53, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Pre-r53p0 ARM Mali DDK builds lack full VK_KHR_shader_subgroup_extended_types support.",
    },
    GpuDriverQuirkEntry {
        id: "arm-panvk-pre-26-explicit-storage-fmt",
        vendor: Some(GpuVendor::Arm),
        driver_id: Some(GpuDriverId::MesaPanvk),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(26, 0, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Mesa PanVK prior to 26.0 lacks shaderStorageImageWriteWithoutFormat on some formats.",
    },
    GpuDriverQuirkEntry {
        id: "qualcomm-turnip-pre-25-explicit-storage-fmt",
        vendor: Some(GpuVendor::Qualcomm),
        driver_id: Some(GpuDriverId::MesaTurnip),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(25, 0, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Earlier Mesa Turnip releases (< 25.0) require explicit storage image formats on read/write paths.",
    },
    GpuDriverQuirkEntry {
        id: "apple-honeykrisp-pre-25-2-fbfetch-fallback",
        vendor: Some(GpuVendor::Apple),
        driver_id: Some(GpuDriverId::MesaHoneykrisp),
        arch_pattern: ArchPattern::Any,
        version_range: VersionRange::below(DriverVersion::new(25, 2, 0)),
        apply_when_version_unknown: true,
        priority: PRIO_DRIVER_VERSION,
        add_flags: GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK,
        clear_flags: GpuQuirkFlags::NONE,
        rationale: "Earlier Mesa Honeykrisp builds require render-pass fallback for input attachment framebuffer fetch.",
    },
    // =========================================================================
    // Priority 400: Architecture-specific overrides
    // =========================================================================
    GpuDriverQuirkEntry {
        id: "amd-radv-gcn-force-64-lane",
        vendor: Some(GpuVendor::Amd),
        driver_id: Some(GpuDriverId::MesaRadv),
        arch_pattern: ArchPattern::AnyOf(&[
            "POLARIS",
            "VEGA",
            "RAVEN",
            "RENOIR",
            "CEZANNE",
            "BARCELO",
            "LUCIEN",
            "ELLESMERE",
            "BAFFIN",
            "FIJI",
            "HAWAII",
            "GFX8",
            "GFX9",
        ]),
        version_range: VersionRange::ANY,
        apply_when_version_unknown: true,
        priority: PRIO_ARCH_OVERRIDE,
        add_flags: GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64,
        clear_flags: GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32,
        rationale: "AMD GCN (GFX8/GFX9) GPUs on RADV only support 64-lane subgroups (minSubgroupSize=64) and must override the 32-lane RDNA default.",
    },
];

// Compile-time invariants ensuring GPU_DRIVER_QUIRK_TABLE is strictly sorted by priority
// (zero-allocation linear resolution) and every restrictive upper-bounded version rule
// fails closed when driver_version is unknown.
const _: () = {
    let mut i = 0usize;
    while i < GPU_DRIVER_QUIRK_TABLE.len() {
        let entry = &GPU_DRIVER_QUIRK_TABLE[i];
        if i > 0 {
            assert!(
                GPU_DRIVER_QUIRK_TABLE[i - 1].priority <= entry.priority,
                "GPU_DRIVER_QUIRK_TABLE must be sorted in non-decreasing priority order"
            );
        }
        let is_upper_bounded_only = matches!(entry.version_range.min, VersionBound::Unbounded)
            && !matches!(entry.version_range.max, VersionBound::Unbounded);
        if is_upper_bounded_only && !entry.add_flags.is_empty() {
            assert!(
                entry.apply_when_version_unknown,
                "restrictive upper-bounded version rule must set apply_when_version_unknown = true"
            );
        }
        i += 1;
    }
};

/// Fast, zero-allocation resolution of [`GpuQuirkFlags`] against an arbitrary priority-sorted table.
pub fn resolve_gpu_quirk_flags_from_table(
    desc: &GpuDeviceDescriptor<'_>,
    table: &[GpuDriverQuirkEntry],
) -> GpuQuirkFlags {
    let resolved_vendor = desc.resolved_vendor();
    let mut flags = GpuQuirkFlags::NONE;
    for entry in table {
        if entry.matches(resolved_vendor, desc) {
            flags.insert(entry.add_flags);
            flags.remove(entry.clear_flags);
        }
    }
    flags
}

/// Fast, zero-allocation resolution of [`GpuQuirkFlags`] for a GPU device descriptor.
pub fn resolve_gpu_quirk_flags(desc: &GpuDeviceDescriptor<'_>) -> GpuQuirkFlags {
    resolve_gpu_quirk_flags_from_table(desc, GPU_DRIVER_QUIRK_TABLE)
}

/// Derive recommended subgroup width, workgroup shared memory ceiling, and invocation cap
/// from resolved [`GpuQuirkFlags`].
pub const fn recommended_limits_from_quirks(flags: GpuQuirkFlags) -> (u32, u32, u32) {
    let subgroup_size = if flags.contains(GpuQuirkFlags::DISABLE_SUBGROUPS) {
        0
    } else if flags.contains(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS) {
        16
    } else if flags.contains(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64) {
        64
    } else {
        32
    };
    let max_wg_mem = if flags.contains(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K) {
        V3D_MAX_WG_MEM_BYTES
    } else {
        DEFAULT_WG_MEM_BYTES
    };
    let max_wg_invocations = if flags.contains(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256) {
        V3D_MAX_WG_INVOCATIONS
    } else {
        1024
    };
    (subgroup_size, max_wg_mem, max_wg_invocations)
}

/// Resolve full [`ResolvedGpuQuirks`] against an arbitrary static priority-sorted table.
///
/// Note: Unlike [`resolve_gpu_quirk_flags`], this allocates a `Vec` for the matched-rule audit trail.
pub fn resolve_gpu_quirks_from_table(
    desc: &GpuDeviceDescriptor<'_>,
    table: &'static [GpuDriverQuirkEntry],
) -> ResolvedGpuQuirks {
    let resolved_vendor = desc.resolved_vendor();
    let mut flags = GpuQuirkFlags::NONE;
    let mut matched_rules = Vec::new();
    for entry in table {
        if entry.matches(resolved_vendor, desc) {
            flags.insert(entry.add_flags);
            flags.remove(entry.clear_flags);
            matched_rules.push(entry);
        }
    }
    let (
        recommended_subgroup_size,
        recommended_max_workgroup_memory,
        recommended_max_workgroup_invocations,
    ) = recommended_limits_from_quirks(flags);
    ResolvedGpuQuirks {
        vendor: resolved_vendor,
        driver_id: desc.driver_id,
        driver_version: desc.driver_version,
        flags,
        matched_rules,
        recommended_subgroup_size,
        recommended_max_workgroup_memory,
        recommended_max_workgroup_invocations,
    }
}

/// Resolve full [`ResolvedGpuQuirks`] including matched rule metadata and recommended limits.
pub fn resolve_gpu_quirks(desc: &GpuDeviceDescriptor<'_>) -> ResolvedGpuQuirks {
    resolve_gpu_quirks_from_table(desc, GPU_DRIVER_QUIRK_TABLE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_version_parsing_and_binary_decoders() {
        assert_eq!(DriverVersion::parse("26.2.4"), Some(DriverVersion::new(26, 2, 4)));
        assert_eq!(
            DriverVersion::parse("Mesa 26.2.4"),
            Some(DriverVersion::new(26, 2, 4))
        );
        assert_eq!(
            DriverVersion::parse("26.2.4-1ubuntu1~26.04.1"),
            Some(DriverVersion::new(26, 2, 4))
        );
        assert_eq!(DriverVersion::parse("27.2"), Some(DriverVersion::new(27, 2, 0)));
        assert_eq!(DriverVersion::parse("560.35.03"), Some(DriverVersion::new(560, 35, 3)));
        assert_eq!(DriverVersion::parse("1.4.354.0"), Some(DriverVersion::new(1, 4, 354)));
        assert_eq!(
            DriverVersion::parse("r53p0"),
            Some(DriverVersion::from_arm_mali_release(53, 0))
        );
        assert_eq!(
            DriverVersion::parse("v1.r53p0-01eac0"),
            Some(DriverVersion::from_arm_mali_release(53, 0))
        );
        assert_eq!(
            DriverVersion::parse("R53p1-00eac0"),
            Some(DriverVersion::from_arm_mali_release(53, 1))
        );

        // Malformed and adversarial untrusted strings must fail closed with None.
        assert_eq!(DriverVersion::parse(""), None);
        assert_eq!(DriverVersion::parse("   "), None);
        assert_eq!(DriverVersion::parse("abc"), None);
        assert_eq!(DriverVersion::parse("26..4"), None);
        assert_eq!(DriverVersion::parse("26.2.4."), None);
        assert_eq!(DriverVersion::parse("26.2.4x"), None);
        assert_eq!(DriverVersion::parse("r53"), None);
        assert_eq!(DriverVersion::parse("r53p"), None);
        assert_eq!(DriverVersion::parse("r53p0xyz"), None);
        assert_eq!(DriverVersion::parse("99999999999999.0.0"), None);
        assert_eq!(DriverVersion::parse(&"1".repeat(65)), None);
        // Oversized input padded with whitespace must be rejected before trimming.
        let padded = format!("{}26.2.4", " ".repeat(64));
        assert_eq!(DriverVersion::parse(&padded), None);

        // Binary decoders for Vulkan standard, NVIDIA, Intel Windows, and MoltenVK.
        let vk_raw = (26u32 << 22) | (2u32 << 12) | 4u32;
        assert_eq!(
            DriverVersion::from_vk_raw(GpuDriverId::MesaRadv, vk_raw),
            Some(DriverVersion::new(26, 2, 4))
        );
        let nv_raw = (560u32 << 22) | (35u32 << 14) | (3u32 << 6);
        assert_eq!(
            DriverVersion::from_vk_raw(GpuDriverId::NvidiaProprietary, nv_raw),
            Some(DriverVersion::new(560, 35, 3))
        );
        let intel_win_raw = (101u32 << 14) | 5333u32;
        assert_eq!(
            DriverVersion::from_vk_raw(GpuDriverId::IntelProprietaryWindows, intel_win_raw),
            Some(DriverVersion::new(101, 5333, 0))
        );
        assert_eq!(DriverVersion::from_vk_raw(GpuDriverId::MoltenVk, 10203), None);
        assert_eq!(DriverVersion::from_vk_raw(GpuDriverId::MesaRadv, 0), None);
    }

    #[test]
    fn version_range_bounds_inclusive_exclusive_and_unbounded() {
        let v24 = DriverVersion::new(24, 0, 0);
        let v25 = DriverVersion::new(25, 0, 0);
        let v26 = DriverVersion::new(26, 0, 0);

        let half = VersionRange::half_open(v24, v26);
        assert!(!half.contains(DriverVersion::new(23, 9, 9)));
        assert!(half.contains(v24));
        assert!(half.contains(v25));
        assert!(!half.contains(v26));

        let closed = VersionRange::inclusive(v24, v26);
        assert!(closed.contains(v24));
        assert!(closed.contains(v26));
        assert!(!closed.contains(DriverVersion::new(26, 0, 1)));

        let lower = VersionRange::at_least(v25);
        assert!(!lower.contains(DriverVersion::new(24, 9, 9)));
        assert!(lower.contains(v25));
        assert!(lower.contains(v26));

        let upper = VersionRange::below(v25);
        assert!(upper.contains(DriverVersion::new(24, 9, 9)));
        assert!(!upper.contains(v25));

        assert!(VersionRange::ANY.matches(None, false));
        assert!(!half.matches(None, false));
        assert!(half.matches(None, true));
    }

    #[test]
    fn unknown_driver_uses_conservative_safe_defaults() {
        let desc = GpuDeviceDescriptor::new(0, GpuDriverId::Unknown, None, "");
        let res = resolve_gpu_quirks(&desc);
        assert_eq!(res.vendor, GpuVendor::Unknown);
        assert!(res.flags.contains(GpuQuirkFlags::BLOCK_TILE_IMAGEBLOCK));
        assert!(res.flags.contains(GpuQuirkFlags::NO_HW_ASTC));
        assert!(res.flags.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES));
        assert!(res.flags.contains(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K));
        assert!(res.flags.contains(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256));
        assert!(!res.flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert_eq!(resolve_gpu_quirk_flags(&desc), res.flags);

        // Explicit `Some(GpuVendor::Unknown)` falls back to PCI / driver inference.
        let mut explicit_unknown = GpuDeviceDescriptor::new(
            PCI_VID_NVIDIA,
            GpuDriverId::NvidiaProprietary,
            Some(DriverVersion::new(560, 0, 0)),
            "RTX",
        );
        explicit_unknown.vendor = Some(GpuVendor::Unknown);
        assert_eq!(explicit_unknown.resolved_vendor(), GpuVendor::Nvidia);

        // WebGPU runtime running over SwiftShader / Lavapipe must keep WebGPU vendor baseline.
        let dawn_swift = GpuDeviceDescriptor::new(
            0,
            GpuDriverId::WebGpuDawn,
            Some(DriverVersion::new(135, 0, 0)),
            "Google SwiftShader WebGPU",
        );
        let dawn_res = resolve_gpu_quirks(&dawn_swift);
        assert_eq!(dawn_res.vendor, GpuVendor::WebGpu);
        assert!(dawn_res.flags.contains(GpuQuirkFlags::CAP_STORAGE_BUFFERS_10));
        assert!(dawn_res.flags.contains(GpuQuirkFlags::NO_SHADER_INT64));
        assert!(dawn_res.flags.contains(GpuQuirkFlags::NO_HW_BC_COMPRESSION));
        assert!(dawn_res.flags.contains(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256));

        // Software Vulkan rasterizer uses DISABLE_SUBGROUPS (recommended_subgroup_size == 0).
        let sw_res = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            0,
            GpuDriverId::MesaLlvmPipe,
            None,
            "llvmpipe",
        ));
        assert_eq!(sw_res.vendor, GpuVendor::Software);
        assert!(sw_res.flags.contains(GpuQuirkFlags::DISABLE_SUBGROUPS));
        assert_eq!(sw_res.recommended_subgroup_size, 0);
    }

    #[test]
    fn all_eight_gpu_families_resolve_verified_quirks() {
        // 1. AMD RADV (Mesa 26.2.4 vs 26.3.0)
        let radv_old = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_AMD,
            GpuDriverId::MesaRadv,
            Some(DriverVersion::new(26, 2, 4)),
            "AMD Radeon 610M (RADV RAPHAEL_MENDOCINO)",
        ));
        assert_eq!(radv_old.vendor, GpuVendor::Amd);
        assert!(radv_old.flags.contains(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32));
        assert!(radv_old.flags.contains(GpuQuirkFlags::NO_HW_ASTC));
        assert!(radv_old.flags.contains(GpuQuirkFlags::NO_D24S8_FORMAT));
        assert!(radv_old.flags.contains(GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN));
        assert!(!radv_old.flags.contains(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK));

        let radv_new = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_AMD,
            GpuDriverId::MesaRadv,
            Some(DriverVersion::new(26, 3, 0)),
            "AMD Radeon RDNA4",
        ));
        assert!(!radv_new.flags.contains(GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN));

        // 2. Intel ANV (Mesa 26.2.4)
        let anv = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_INTEL,
            GpuDriverId::IntelOpenSourceMesa,
            Some(DriverVersion::new(26, 2, 4)),
            "Intel(R) Iris(R) Xe Graphics (RPL-P)",
        ));
        assert_eq!(anv.vendor, GpuVendor::Intel);
        assert!(anv.flags.contains(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32));
        assert!(anv.flags.contains(GpuQuirkFlags::NO_HW_ASTC));
        assert!(anv.flags.contains(GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT));
        assert!(anv.flags.contains(GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN));

        // 3. NVIDIA Proprietary (L4T 35.6.4 vs desktop 560.35.3) & Mesa NVK
        let nv_tegra = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_NVIDIA,
            GpuDriverId::NvidiaProprietary,
            Some(DriverVersion::new(35, 6, 4)),
            "NVIDIA Tegra Xavier (nvgpu)",
        ));
        assert!(nv_tegra.flags.contains(GpuQuirkFlags::NO_HW_ASTC));
        assert!(nv_tegra.flags.contains(GpuQuirkFlags::REQUIRE_HOST_PTR_EXT_MEMORY));
        assert!(nv_tegra.flags.contains(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK));
        assert_eq!(nv_tegra.recommended_subgroup_size, 32);

        let nv_desktop = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_NVIDIA,
            GpuDriverId::NvidiaProprietary,
            Some(DriverVersion::new(560, 35, 3)),
            "NVIDIA GeForce RTX Desktop",
        ));
        assert!(!nv_desktop.flags.contains(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK));
        assert!(nv_desktop.flags.contains(GpuQuirkFlags::NO_HW_ASTC));

        let nvk = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_NVIDIA,
            GpuDriverId::MesaNvk,
            Some(DriverVersion::new(24, 3, 1)),
            "NVIDIA NVK",
        ));
        assert!(nvk.flags.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES));
        assert!(!nvk.flags.contains(GpuQuirkFlags::REQUIRE_HOST_PTR_EXT_MEMORY));

        // 4. ARM Mali Valhall/CSF (r53p0) & PanVK
        let mali_r53 = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_ARM,
            GpuDriverId::ArmProprietary,
            Some(DriverVersion::from_arm_mali_release(53, 0)),
            "Mali-G720-Immortalis MC10",
        ));
        assert!(mali_r53.flags.contains(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS));
        assert!(mali_r53.flags.contains(GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL));
        assert!(mali_r53.flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert!(!mali_r53.flags.contains(GpuQuirkFlags::NO_HW_ASTC));
        assert!(!mali_r53.flags.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES));
        assert_eq!(mali_r53.recommended_subgroup_size, 16);

        let panvk = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_ARM,
            GpuDriverId::MesaPanvk,
            Some(DriverVersion::new(27, 0, 0)),
            "Mali-G610 (Panfrost)",
        ));
        assert!(panvk.flags.contains(GpuQuirkFlags::DISABLE_CLIP_DISTANCE));
        assert!(panvk.flags.contains(GpuQuirkFlags::DISABLE_VERTEX_STORES));
        assert!(!panvk.flags.contains(GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL));

        // 5. Qualcomm Adreno Turnip
        let turnip = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_QUALCOMM,
            GpuDriverId::MesaTurnip,
            Some(DriverVersion::new(26, 2, 7)),
            "Turnip Adreno (TM) 643",
        ));
        assert!(turnip.flags.contains(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64));
        assert!(turnip.flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert!(turnip.flags.contains(GpuQuirkFlags::DISABLE_STORAGE_BUFFER_8BIT));
        assert!(turnip.flags.contains(GpuQuirkFlags::PREFER_BDA_OVER_SSBO_RANGE));
        assert_eq!(turnip.recommended_subgroup_size, 64);

        // 6. Broadcom V3D 7.1 (RPi5)
        let v3d = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_BROADCOM,
            GpuDriverId::MesaV3dv,
            Some(DriverVersion::new(26, 2, 8)),
            "V3D 7.1.10.2",
        ));
        assert!(v3d.flags.contains(GpuQuirkFlags::NO_SHADER_INT64));
        assert!(v3d.flags.contains(GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256));
        assert!(v3d.flags.contains(GpuQuirkFlags::CAP_WORKGROUP_MEM_16K));
        assert!(v3d.flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert!(v3d.flags.contains(GpuQuirkFlags::NO_HW_BC_COMPRESSION));
        assert!(v3d.flags.contains(GpuQuirkFlags::ENABLE_HEADER_SPEC_OPT));
        assert_eq!(v3d.recommended_max_workgroup_invocations, 256);
        assert_eq!(v3d.recommended_max_workgroup_memory, 16 * 1024);

        // 7. Apple Honeykrisp / AGX
        let apple = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_APPLE,
            GpuDriverId::MesaHoneykrisp,
            Some(DriverVersion::new(26, 1, 0)),
            "Apple G16 (Honeykrisp)",
        ));
        assert!(apple.flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert!(apple.flags.contains(GpuQuirkFlags::REQUIRE_16K_PAGE_ALIGNMENT));
        assert!(apple.flags.contains(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32));
        assert!(!apple.flags.contains(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK));

        // 8. WebGPU Dawn (Chrome) & WebKit (Safari)
        let dawn = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            0,
            GpuDriverId::WebGpuDawn,
            Some(DriverVersion::new(135, 0, 0)),
            "WebGPU Dawn",
        ));
        assert_eq!(dawn.vendor, GpuVendor::WebGpu);
        assert!(dawn.flags.contains(GpuQuirkFlags::CAP_STORAGE_BUFFERS_10));
        assert!(dawn.flags.contains(GpuQuirkFlags::NO_SHADER_INT64));
        assert!(!dawn.flags.contains(GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK));

        let safari = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            0,
            GpuDriverId::WebGpuWebKit,
            Some(DriverVersion::new(27, 2, 0)),
            "Apple WebKit WebGPU",
        ));
        assert!(safari.flags.contains(GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK));
        assert!(safari.flags.contains(GpuQuirkFlags::DISABLE_SUBGROUPS));
        assert!(safari.flags.contains(GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS));
        assert_eq!(safari.recommended_subgroup_size, 0);
    }

    #[test]
    fn precedence_allows_arch_and_version_clear_overrides() {
        // Synthetic 3-row table verifies add -> clear -> re-add deterministic priority ordering.
        static SYNTH_TABLE: &[GpuDriverQuirkEntry] = &[
            GpuDriverQuirkEntry {
                id: "p100-add",
                vendor: Some(GpuVendor::Amd),
                driver_id: None,
                arch_pattern: ArchPattern::Any,
                version_range: VersionRange::ANY,
                apply_when_version_unknown: true,
                priority: 100,
                add_flags: GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32
                    .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES),
                clear_flags: GpuQuirkFlags::NONE,
                rationale: "add base flags",
            },
            GpuDriverQuirkEntry {
                id: "p200-clear",
                vendor: Some(GpuVendor::Amd),
                driver_id: None,
                arch_pattern: ArchPattern::Any,
                version_range: VersionRange::ANY,
                apply_when_version_unknown: true,
                priority: 200,
                add_flags: GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64,
                clear_flags: GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32
                    .union(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES),
                rationale: "clear both base flags",
            },
            GpuDriverQuirkEntry {
                id: "p300-readd",
                vendor: Some(GpuVendor::Amd),
                driver_id: None,
                arch_pattern: ArchPattern::Contains("POLARIS"),
                version_range: VersionRange::ANY,
                apply_when_version_unknown: true,
                priority: 300,
                add_flags: GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES,
                clear_flags: GpuQuirkFlags::NONE,
                rationale: "re-add extended-type restriction on Polaris",
            },
        ];
        let desc = GpuDeviceDescriptor::new(
            PCI_VID_AMD,
            GpuDriverId::MesaRadv,
            Some(DriverVersion::new(26, 2, 4)),
            "AMD Radeon RX 580 (RADV POLARIS10)",
        );
        let synth = resolve_gpu_quirks_from_table(&desc, SYNTH_TABLE);
        assert!(synth.flags.contains(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64));
        assert!(!synth.flags.contains(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32));
        assert!(synth.flags.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES));
        assert_eq!(synth.matched_rules.len(), 3);

        // Real production table: RADV GCN (Polaris/Vega) clears PREFER_SUBGROUP_SIZE_32 -> 64 lanes.
        let gcn = resolve_gpu_quirks(&desc);
        assert!(gcn.flags.contains(GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64));
        assert!(!gcn.flags.contains(GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32));
        assert_eq!(gcn.recommended_subgroup_size, 64);
        let mut gcn_caps = TargetCaps::default();
        assert_eq!(gcn_caps.subgroup_size, 32);
        gcn.apply_to_caps(&mut gcn_caps);
        assert_eq!(gcn_caps.subgroup_size, 64);

        // Unknown driver version fails closed on restrictive upper-bounded rules (e.g. ANV).
        let anv_unknown_ver = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_INTEL,
            GpuDriverId::IntelOpenSourceMesa,
            None,
            "Intel Iris Xe",
        ));
        assert!(anv_unknown_ver.flags.contains(GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN));
        assert!(anv_unknown_ver.flags.contains(GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES));
        assert!(anv_unknown_ver.flags.contains(GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK));

        // Probed 64 KiB workgroup shared memory is NOT shrunk to 32 KiB when CAP_WORKGROUP_MEM_16K is unset.
        let radv_rdna = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_AMD,
            GpuDriverId::MesaRadv,
            Some(DriverVersion::new(26, 3, 0)),
            "AMD Radeon RDNA3",
        ));
        let mut big_wg_caps = TargetCaps {
            max_workgroup_memory: 64 * 1024,
            ..Default::default()
        };
        radv_rdna.apply_to_caps(&mut big_wg_caps);
        assert_eq!(big_wg_caps.max_workgroup_memory, 64 * 1024);
        assert_eq!(big_wg_caps.quirk_flags, radv_rdna.flags);
    }

    #[test]
    fn apply_to_caps_enforces_resolved_quirks() {
        let v3d = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            PCI_VID_BROADCOM,
            GpuDriverId::MesaV3dv,
            Some(DriverVersion::new(26, 2, 8)),
            "V3D 7.1",
        ));
        let mut caps = TargetCaps::default();
        v3d.apply_to_caps(&mut caps);
        assert!(!caps.has_int64);
        assert!(!caps.has_clip_distance);
        assert!(!caps.has_vertex_stores_and_atomics);
        assert!(!caps.has_storage_image_read_without_format);
        assert_eq!(caps.subgroup_size, 16);
        assert_eq!(caps.max_workgroup_memory, 16 * 1024);

        let safari = resolve_gpu_quirks(&GpuDeviceDescriptor::new(
            0,
            GpuDriverId::WebGpuWebKit,
            None,
            "Safari WebKit",
        ));
        let mut web_caps = TargetCaps::default();
        safari.apply_to_caps(&mut web_caps);
        assert_eq!(web_caps.subgroup_ops, 0);
        assert_eq!(web_caps.wgsl_matrix_tier, SubgroupMatrixTier::Baseline);
        assert!(!web_caps.has_int64);
    }
}
