// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Content-addressed cache key derivation with exhaustive canonical capability hashing.

use std::collections::BTreeMap;
use std::fmt;

use air2_core::{
    FunctionConstantValue, TargetCaps, TARGET_AIRN, TARGET_SPIRV_BDA, TARGET_WGSL,
};

use crate::sha256::{hex_encode_32, Sha256};

/// Current on-disk binary envelope schema version and epoch directory version (`v<N>/`).
pub const AIR2_CACHE_SCHEMA_VERSION: u32 = 1;

/// Monotonic codegen epoch bumped whenever key semantics or backend codegen change.
pub const AIR2_CACHE_COMPILER_EPOCH: u32 = 2;

/// Default optimizer pass mask matching `air2_naga::opt::OptPasses::all()` (`cfg|algebra|local_fwd|dce`).
pub const DEFAULT_OPT_PASSES_BITS: u32 = 0x0f;

const KEY_DOMAIN_TAG: &[u8] = b"AIR2-CACHE-KEY-V2\0";
const INPUT_DOMAIN_TAG: &[u8] = b"AIR2-INPUT-V1\0";
const DEFAULT_WGSL_WORKGROUP: [u32; 3] = [64, 1, 1];

/// 256-bit content-addressed shader compilation key.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheKey(pub [u8; 32]);

impl CacheKey {
    /// Construct a `CacheKey` from raw digest bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Raw 32-byte digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// 64-character lowercase hexadecimal key string.
    pub fn to_hex(&self) -> String {
        hex_encode_32(&self.0)
    }
}

impl fmt::Debug for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CacheKey({})", self.to_hex())
    }
}

impl fmt::Display for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Pre-hashed input payload digest (`SHA-256("AIR2-INPUT-V1\0" || len || bytes)`).
///
/// Callers compiling multiple entry points from the same large `.metallib` archive
/// can hash the archive once via [`hash_input_bytes`] and reuse the digest across
/// all kernels to avoid redundant hashing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InputDigest(pub [u8; 32]);

/// Compute the canonical domain-separated SHA-256 digest of an input payload.
pub fn hash_input_bytes(bytes: &[u8]) -> InputDigest {
    let mut h = Sha256::new();
    h.update(INPUT_DOMAIN_TAG);
    h.update_len_prefixed(bytes);
    InputDigest(h.finalize())
}

/// Preprocessor macro definition for MSL source compilation keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MslMacroKey<'a> {
    pub key: &'a [u8],
    pub val: &'a [u8],
}

/// Canonical compilation options outside [`TargetCaps`] that affect shader codegen.
#[derive(Debug, Clone)]
pub struct CompileCacheOptions<'a> {
    /// Static WGSL workgroup size (`[0, 0, 0]` for dynamic SPIR-V LocalSizeId).
    pub wgsl_workgroup_size: [u32; 3],
    /// Specialized Metal `[[function_constant(index)]]` bindings (canonically sorted by index).
    pub function_constants: &'a BTreeMap<u32, FunctionConstantValue>,
    /// Ordered MSL preprocessor macros (for `INPUT_MSL_SOURCE`).
    pub msl_macros: &'a [MslMacroKey<'a>],
    /// Dynamic threadgroup workgroup byte budget override (`0` = backend default).
    pub dynamic_tg_bytes: u32,
    /// Structured GPU quirk bitmask affecting codegen/workarounds.
    pub quirk_flags: u64,
    /// Resolved Naga IR optimization pass bitmask (bit 0=cfg, 1=algebra, 2=local_fwd, 3=dce).
    pub opt_passes_bits: u32,
    /// Opaque canonical caller-specific option bytes (e.g. producer namespace tag, varying map,
    /// storage format map, BDA-only override).
    pub extra_options: &'a [u8],
}

static EMPTY_FC_MAP: BTreeMap<u32, FunctionConstantValue> = BTreeMap::new();

impl Default for CompileCacheOptions<'static> {
    fn default() -> Self {
        Self {
            wgsl_workgroup_size: [0, 0, 0],
            function_constants: &EMPTY_FC_MAP,
            msl_macros: &[],
            dynamic_tg_bytes: 0,
            quirk_flags: 0,
            opt_passes_bits: DEFAULT_OPT_PASSES_BITS,
            extra_options: &[],
        }
    }
}

/// Build the default compiler identity fingerprint string for cache key derivation,
/// combining crate version, schema, epoch, LLVM feature state, and the build-time
/// codegen source fingerprint from `build.rs`.
pub fn default_compiler_version(has_llvm: bool) -> String {
    format!(
        "air2-{}-s{}-e{}-llvm{}-{}",
        env!("CARGO_PKG_VERSION"),
        AIR2_CACHE_SCHEMA_VERSION,
        AIR2_CACHE_COMPILER_EPOCH,
        u8::from(has_llvm),
        env!("AIR2_BUILD_FINGERPRINT"),
    )
}

/// Inputs required to derive a collision-free [`CacheKey`].
#[derive(Debug, Clone)]
pub struct CacheKeyInput<'a> {
    pub input_digest: InputDigest,
    pub input_format: u32,
    pub entry_point: &'a str,
    pub target_backend: u32,
    pub target_caps: &'a TargetCaps,
    pub compiler_version: &'a str,
    pub options: CompileCacheOptions<'a>,
}

impl<'a> CacheKeyInput<'a> {
    /// Construct a key input directly from raw AIR / `.metallib` / MSL input bytes.
    pub fn from_input_bytes(
        input_bytes: &[u8],
        input_format: u32,
        entry_point: &'a str,
        target_backend: u32,
        target_caps: &'a TargetCaps,
        compiler_version: &'a str,
        options: CompileCacheOptions<'a>,
    ) -> Self {
        Self {
            input_digest: hash_input_bytes(input_bytes),
            input_format,
            entry_point,
            target_backend,
            target_caps,
            compiler_version,
            options,
        }
    }

    /// Derive the deterministic 256-bit [`CacheKey`].
    pub fn compute_key(&self) -> CacheKey {
        let mut h = Sha256::new();
        h.update(KEY_DOMAIN_TAG);
        h.update_u32_le(AIR2_CACHE_SCHEMA_VERSION);
        h.update_u32_le(AIR2_CACHE_COMPILER_EPOCH);
        h.update_len_prefixed(self.compiler_version.as_bytes());
        h.update_u32_le(self.input_format);
        h.update(&self.input_digest.0);
        h.update_len_prefixed(self.entry_point.as_bytes());
        h.update_u32_le(self.target_backend);
        hash_target_caps(&mut h, self.target_caps);
        hash_compile_options(&mut h, self.target_backend, &self.options);
        CacheKey(h.finalize())
    }
}

/// Exhaustively hash every field of [`TargetCaps`] in canonical resolved form.
///
/// The exhaustive struct destructure intentionally causes a compile error if any
/// new field is added to `TargetCaps` without updating cache key derivation.
fn hash_target_caps(h: &mut Sha256, caps: &TargetCaps) {
    let TargetCaps {
        local_size_spec_id_base: _,
        has_float16,
        has_bfloat16,
        has_int16,
        has_int8,
        has_storage_16bit,
        has_storage_8bit,
        has_int64,
        has_coop_matrix_fp16_8x8,
        has_coop_matrix_fp32_8x8,
        has_ray_query,
        has_subgroup_extended_types,
        has_stencil_export,
        has_robust_buffer_access2,
        has_storage_image_read_without_format,
        has_clip_distance,
        has_vertex_stores_and_atomics,
        max_storage_buffer_range: _,
        max_workgroup_memory,
        subgroup_ops,
        subgroup_size,
        ssbo_offset_align,
        max_immediate_bytes,
        wgsl_matrix_tier,
        quirk_flags,
    } = *caps;

    let eff_local_size_base = caps.effective_local_size_spec_id_base();
    let eff_max_ssbo_range = caps.effective_max_storage_buffer_range();
    let eff_wgsl_tier = wgsl_matrix_tier.resolve(caps) as u32;
    let eff_ssbo_align = if ssbo_offset_align <= 1 {
        0
    } else {
        ssbo_offset_align
    };

    let mut flags = 0u64;
    let bools = [
        has_float16,
        has_bfloat16,
        has_int16,
        has_int8,
        has_storage_16bit,
        has_storage_8bit,
        has_int64,
        has_coop_matrix_fp16_8x8,
        has_coop_matrix_fp32_8x8,
        has_ray_query,
        has_subgroup_extended_types,
        has_stencil_export,
        has_robust_buffer_access2,
        has_storage_image_read_without_format,
        has_clip_distance,
        has_vertex_stores_and_atomics,
    ];
    for (bit, &flag) in bools.iter().enumerate() {
        if flag {
            flags |= 1u64 << bit;
        }
    }

    h.update_u32_le(eff_local_size_base);
    h.update_u32_le(max_workgroup_memory);
    h.update_u32_le(subgroup_ops);
    h.update_u32_le(subgroup_size);
    h.update_u32_le(eff_ssbo_align);
    h.update_u32_le(max_immediate_bytes);
    h.update_u32_le(eff_max_ssbo_range);
    h.update_u32_le(eff_wgsl_tier);
    h.update_u64_le(flags);
    h.update_u64_le(quirk_flags.bits());
}

fn hash_compile_options(h: &mut Sha256, target_backend: u32, opts: &CompileCacheOptions<'_>) {
    let wg = if matches!(target_backend, TARGET_WGSL | TARGET_AIRN | TARGET_SPIRV_BDA) {
        if opts.wgsl_workgroup_size[0] > 0
            && opts.wgsl_workgroup_size[1] > 0
            && opts.wgsl_workgroup_size[2] > 0
        {
            opts.wgsl_workgroup_size
        } else {
            DEFAULT_WGSL_WORKGROUP
        }
    } else {
        // SPIR-V and GLSL targets use dynamic LocalSizeId specialization rather than static workgroup size.
        [0, 0, 0]
    };

    h.update_u32_le(wg[0]);
    h.update_u32_le(wg[1]);
    h.update_u32_le(wg[2]);
    h.update_u32_le(opts.dynamic_tg_bytes);
    h.update_u64_le(opts.quirk_flags);
    h.update_u32_le(opts.opt_passes_bits);

    // Function constants are stored in a BTreeMap, guaranteeing deterministic ascending key order.
    h.update_u64_le(opts.function_constants.len() as u64);
    for (&idx, &val) in opts.function_constants {
        h.update_u32_le(idx);
        let (tag, bits): (u8, u64) = match val {
            FunctionConstantValue::Bool(b) => (1, u64::from(b)),
            FunctionConstantValue::U32(v) => (2, u64::from(v)),
            FunctionConstantValue::I32(v) => (3, u64::from(v as u32)),
            FunctionConstantValue::F32(v) => (4, u64::from(v.to_bits())),
            FunctionConstantValue::U64(v) => (5, v),
            FunctionConstantValue::I64(v) => (6, v as u64),
        };
        h.update_u8(tag);
        h.update_u64_le(bits);
    }

    h.update_u64_le(opts.msl_macros.len() as u64);
    for m in opts.msl_macros {
        h.update_len_prefixed(m.key);
        h.update_len_prefixed(m.val);
    }

    h.update_len_prefixed(opts.extra_options);
}

#[cfg(test)]
mod tests {
    use super::*;
    use air2_core::{
        SubgroupMatrixTier, TargetProfile, INPUT_AIR_BITCODE, INPUT_METALLIB, TARGET_SPIRV,
        TARGET_SPIRV_BDA,
    };

    #[test]
    fn canonical_caps_equivalences_and_distinctness() {
        let mut caps_a = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        caps_a.local_size_spec_id_base = 0;
        caps_a.max_storage_buffer_range = 0;
        caps_a.ssbo_offset_align = 1;

        let mut caps_b = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        caps_b.local_size_spec_id_base = air2_core::LOCAL_SIZE_ID_BASE;
        caps_b.max_storage_buffer_range = air2_core::DEFAULT_MAX_STORAGE_BUFFER_RANGE;
        caps_b.ssbo_offset_align = 0;

        let k_a = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_SPIRV,
            &caps_a,
            "air2-0.1.0",
            CompileCacheOptions::default(),
        )
        .compute_key();
        let k_b = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_SPIRV,
            &caps_b,
            "air2-0.1.0",
            CompileCacheOptions::default(),
        )
        .compute_key();
        assert_eq!(k_a, k_b, "canonical zero/default fields must hash identically");

        // Pre-hashed input digest produces identical key.
        let k_pre = CacheKeyInput {
            input_digest: hash_input_bytes(b"fake-air"),
            input_format: INPUT_METALLIB,
            entry_point: "k_main",
            target_backend: TARGET_SPIRV,
            target_caps: &caps_b,
            compiler_version: "air2-0.1.0",
            options: CompileCacheOptions::default(),
        }
        .compute_key();
        assert_eq!(k_a, k_pre);

        // Changing opt_passes_bits or MSL macros changes key.
        let k_no_opt = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_SPIRV,
            &caps_b,
            "air2-0.1.0",
            CompileCacheOptions {
                opt_passes_bits: 0,
                ..CompileCacheOptions::default()
            },
        )
        .compute_key();
        assert_ne!(k_a, k_no_opt);

        let macros = [MslMacroKey {
            key: b"USE_FP16",
            val: b"1",
        }];
        let k_mac = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_SPIRV,
            &caps_b,
            "air2-0.1.0",
            CompileCacheOptions {
                msl_macros: &macros,
                ..CompileCacheOptions::default()
            },
        )
        .compute_key();
        assert_ne!(k_a, k_mac);

        // Changing ANY capability, backend, input format, entry point, compiler version, quirk, or FC changes key.
        let mut caps_diff = caps_b;
        caps_diff.has_float16 = !caps_diff.has_float16;
        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV,
                &caps_diff,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        let mut caps_clip = caps_b;
        caps_clip.has_clip_distance = !caps_clip.has_clip_distance;
        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV,
                &caps_clip,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_AIR_BITCODE,
                "k_main",
                TARGET_SPIRV,
                &caps_b,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV_BDA,
                &caps_b,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV,
                &caps_b,
                "air2-0.1.1",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        let mut caps_quirk = caps_b;
        caps_quirk.quirk_flags = air2_core::GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL;
        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV,
                &caps_quirk,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        let opts_quirk = CompileCacheOptions {
            quirk_flags: 1 << 3,
            ..CompileCacheOptions::default()
        };
        assert_ne!(
            k_a,
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_SPIRV,
                &caps_b,
                "air2-0.1.0",
                opts_quirk,
            )
            .compute_key()
        );

        // Signed zero F32 function constants must not collide.
        let mut fc_pos = BTreeMap::new();
        fc_pos.insert(0, FunctionConstantValue::F32(0.0));
        let mut fc_neg = BTreeMap::new();
        fc_neg.insert(0, FunctionConstantValue::F32(-0.0));
        let k_pos = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_WGSL,
            &TargetCaps::from_profile(TargetProfile::WebGpu),
            "air2-0.1.0",
            CompileCacheOptions {
                function_constants: &fc_pos,
                ..CompileCacheOptions::default()
            },
        )
        .compute_key();
        let k_neg = CacheKeyInput::from_input_bytes(
            b"fake-air",
            INPUT_METALLIB,
            "k_main",
            TARGET_WGSL,
            &TargetCaps::from_profile(TargetProfile::WebGpu),
            "air2-0.1.0",
            CompileCacheOptions {
                function_constants: &fc_neg,
                ..CompileCacheOptions::default()
            },
        )
        .compute_key();
        assert_ne!(k_pos, k_neg);

        // Resolved WGSL matrix tier Auto == Baseline when WebGPU caps lack subgroups.
        let mut wg_auto = TargetCaps::from_profile(TargetProfile::WebGpu);
        wg_auto.wgsl_matrix_tier = SubgroupMatrixTier::Auto;
        let mut wg_base = TargetCaps::from_profile(TargetProfile::WebGpu);
        wg_base.wgsl_matrix_tier = SubgroupMatrixTier::Baseline;
        assert_eq!(
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_WGSL,
                &wg_auto,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key(),
            CacheKeyInput::from_input_bytes(
                b"fake-air",
                INPUT_METALLIB,
                "k_main",
                TARGET_WGSL,
                &wg_base,
                "air2-0.1.0",
                CompileCacheOptions::default(),
            )
            .compute_key()
        );

        // Build fingerprint is non-empty and distinguishes llvm=false vs llvm=true.
        let v0 = default_compiler_version(false);
        let v1 = default_compiler_version(true);
        assert_ne!(v0, v1);
        assert!(v0.len() > 32);
    }
}
