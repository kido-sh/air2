// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust, zero-LLVM Apple AIR (`.metallib`) and `MTLBinaryArchive` core compiler crate.
//!
//! Compiles cleanly on native platforms and `wasm32-unknown-unknown` with zero external
//! dependencies. Provides:
//! - `.metallib` (MTLB and Mach-O FAT) container parsing ([`metallib`])
//! - Tier-0 `MTLBinaryArchive` / Mach-O 64 `__TEXT,__text` native extraction ([`archive`])
//! - LLVM bitstream and Apple AIR bitcode decoding into typed IR ([`bitstream`], [`bitcode`], [`air_ir`])
//! - Control-flow graph analysis and structurization ([`cfg`])
//! - Hardware target capability profiles ([`caps`])
//! - Hub-and-spoke pluggable [`Frontend`] and [`Backend`] pipeline traits ([`pipeline`])

pub mod air_ir;
pub mod archive;
pub mod bitcode;
pub mod bitstream;
pub mod caps;
pub mod cfg;
pub mod error;
pub mod graphics_ir;
pub mod link;
pub mod metallib;
pub mod pipeline;

pub use air_ir::{AirVersion, FunctionConstantValue, MetalLanguageVersion};
pub use archive::{extract_native_binary, ExtractedNativeBinary, GpuArch};
pub use caps::{
    SubgroupMatrixTier, TargetCaps, TargetProfile, DEFAULT_LOCAL_SIZE_SPEC_ID_BASE,
    G18_LOCAL_SIZE_ID, HIKARI_G18_LOCAL_SIZE_SPEC_ID_BASE, INPUT_ATT_BIND_BASE,
    LOCAL_SIZE_ID_BASE, MAX_FC_SPEC_ID, MAX_IMMEDIATE_BYTES, PTR_TAG_BYTES, PTR_TAG_FN,
    PTR_TAG_LUT, PTR_TAG_TG, SAMP_BIND_BASE, SUBGROUP_ALL, SUBGROUP_ARITHMETIC, SUBGROUP_BALLOT,
    SUBGROUP_BASIC, SUBGROUP_CLUSTERED, SUBGROUP_SHUFFLE, SUBGROUP_SHUFFLE_RELATIVE,
    SUBGROUP_VOTE, TEX_BIND_BASE,
};
pub use error::{AirError, ArchiveError};
pub use graphics_ir::{
    detect_air_entry_stage, is_signed_metal_type_name, parse_air_entry, parse_texture_type_name,
    parse_user_locn, strip_user_tag, AccelStructArgMeta, ConstexprSamplerMeta,
    ConstexprSamplerState, InterpolationMode, SamplerAddressMode, SamplerArgMeta,
    SamplerBorderColor, SamplerMipFilter, SamplingMode, ShaderArgKind, ShaderEntryMeta,
    ShaderStageKind,
    StageOutputKind, StageOutputMeta, TextureAccess, TextureArgMeta, TextureDim, TextureSampleKind,
    VaryingMeta, VertexInputMeta,
};
pub use link::{
    air_types_compatible, link_visible_functions, parse_visible_function_refs,
    parse_visible_function_refs_for_entry, visible_callee_signature_compatible,
};
pub use metallib::{
    extract_metallib_subset, extract_metallib_subset_with_spec, fn_type_name, match_subset_pattern,
    unwrap_bitcode_slice, MetallibArchive, MetallibFunc, MetallibFuncInfo, SubsetReport,
    SubsetSpec, METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_INTERSECTION,
    METALLIB_FN_VERTEX, METALLIB_FN_VISIBLE,
};
pub use pipeline::{
    AirPayload, Backend, CompiledOutput, CompilerContext, Frontend, INPUT_AIR_BITCODE,
    INPUT_CUDA_PTX, INPUT_CUSTOM_BASE, INPUT_METALLIB, INPUT_MSL_SOURCE, INPUT_ROCM_BC,
    TARGET_CUSTOM_BASE, TARGET_GLSL, TARGET_SPIRV, TARGET_WGSL,
};
