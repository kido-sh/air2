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
pub mod quirks;
pub mod refusal;

pub use air_ir::{AirVersion, FunctionConstantValue, MetalLanguageVersion};
pub use archive::{extract_native_binary, ExtractedNativeBinary, GpuArch};
pub use caps::{
    SubgroupMatrixTier, TargetCaps, TargetProfile, DEFAULT_LOCAL_SIZE_SPEC_ID_BASE,
    DEFAULT_MAX_STORAGE_BUFFER_RANGE, G18_LOCAL_SIZE_ID, HIKARI_G18_LOCAL_SIZE_SPEC_ID_BASE,
    INPUT_ATT_BIND_BASE, LOCAL_SIZE_ID_BASE, MAX_FC_SPEC_ID, MAX_IMMEDIATE_BYTES, PTR_TAG_BYTES,
    PTR_TAG_FN, PTR_TAG_LUT, PTR_TAG_TG, SAMP_BIND_BASE, SUBGROUP_ALL, SUBGROUP_ARITHMETIC,
    SUBGROUP_BALLOT, SUBGROUP_BASIC, SUBGROUP_CLUSTERED, SUBGROUP_SHUFFLE,
    SUBGROUP_SHUFFLE_RELATIVE, SUBGROUP_VOTE, TEX_BIND_BASE,
};
pub use error::{AirError, ArchiveError};
pub use quirks::{
    recommended_limits_from_quirks, resolve_gpu_quirk_flags, resolve_gpu_quirk_flags_from_table,
    resolve_gpu_quirks, resolve_gpu_quirks_from_table, ArchPattern, DriverVersion,
    GpuDeviceDescriptor, GpuDriverId, GpuDriverQuirkEntry, GpuQuirkFlags, GpuVendor,
    ResolvedGpuQuirks, VersionBound, VersionRange, GPU_DRIVER_QUIRK_TABLE, PCI_VID_AMD,
    PCI_VID_APPLE, PCI_VID_ARM, PCI_VID_BROADCOM, PCI_VID_INTEL, PCI_VID_NVIDIA, PCI_VID_QUALCOMM,
    PCI_VID_QUALCOMM_PCIE,
};
pub use refusal::{
    classify_metal_pixel_format, is_tile_or_imageblock_intrinsic, is_tile_or_imageblock_metadata,
    validate_pixel_format_support, Air2Refusal, MetalPixelFormatClass, RefusalReason,
    AIR_ADDR_SPACE_IMAGEBLOCK,
};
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
    air_types_compatible, link_visible_functions, link_visible_functions_strict,
    parse_visible_function_refs, parse_visible_function_refs_for_entry, verify_closed_call_graph,
    visible_callee_signature_compatible,
};
pub use metallib::{
    extract_metallib_subset, extract_metallib_subset_with_spec, fn_type_name, match_subset_pattern,
    unwrap_bitcode_slice, MetallibArchive, MetallibFunc, MetallibFuncInfo, SubsetReport,
    SubsetSpec, METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_INTERSECTION,
    METALLIB_FN_VERTEX, METALLIB_FN_VISIBLE,
};
pub use pipeline::{
    AirPayload, Backend, CompiledOutput, CompilerContext, Frontend, AIRN_MAGIC,
    AIRN_SPV_COMPAT_VERSION, BDA_GFX_FRAG_SSBO_BASE, BDA_GFX_MAX_STAGE_SSBOS, BDA_SET_ACCEL_STRUCT,
    BDA_SET_PUSH_SSBO, BDA_SET_RING_INPUT, BDA_SET_TEXTURES, GUEST_VA_ENTRY_STRIDE,
    INPUT_AIR_BITCODE, INPUT_CUDA_PTX, INPUT_CUSTOM_BASE, INPUT_METALLIB, INPUT_MSL_SOURCE,
    INPUT_ROCM_BC, ROOT_BLOCK_ALIGNED_BYTES, ROOT_BLOCK_BUF_STRIDE, ROOT_BLOCK_BYTES,
    ROOT_BLOCK_GRID_SIZE_OFF, ROOT_BLOCK_MAX_BUFFERS, ROOT_BLOCK_TG_BASE_OFF,
    ROOT_BLOCK_TG_LEN_OFF, ROOT_BLOCK_TG_TOTAL_OFF, ROOT_BLOCK_V2_BYTES, ROOT_BUF_ACCESS_READ,
    ROOT_BUF_ACCESS_WRITE, ROOT_PUSH_CONST_BYTES, ROOT_PUSH_CONST_GFX_BYTES,
    ROOT_PUSH_FLAG_HAS_TG_BASES, ROOT_PUSH_FRAGMENT_OFF, ROOT_PUSH_VERTEX_OFF,
    ROOT_VA_DIR_COMPUTE_OFF, ROOT_VA_DIR_FRAGMENT_OFF, ROOT_VA_DIR_STRIDE, ROOT_VA_DIR_VERTEX_OFF,
    SHADER_FLAG_USES_CLIP_DISTANCE, SHADER_FLAG_USES_FBFETCH, SHADER_FLAG_USES_GUEST_VA_TABLE,
    SHADER_FLAG_USES_RAY_QUERY, SHADER_FLAG_USES_SUBGROUPS, SHADER_FLAG_USES_VERTEX_STORES,
    SHADER_FLAG_USES_VFT, TARGET_AIRN, TARGET_CUSTOM_BASE, TARGET_GLSL, TARGET_SPIRV,
    TARGET_SPIRV_BDA, TARGET_WGSL,
};
