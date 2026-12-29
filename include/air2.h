/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Stable C99 ABI for kido-sh/air2 (Apple AIR and MTLBinaryArchive compiler).
 */
#ifndef AIR2_H
#define AIR2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AIR2_ABI_VERSION 1u

#define AIR2_SUBGROUP_BASIC            (1u << 0)
#define AIR2_SUBGROUP_VOTE             (1u << 1)
#define AIR2_SUBGROUP_ARITHMETIC       (1u << 2)
#define AIR2_SUBGROUP_BALLOT           (1u << 3)
#define AIR2_SUBGROUP_SHUFFLE          (1u << 4)
#define AIR2_SUBGROUP_SHUFFLE_RELATIVE (1u << 5)
#define AIR2_SUBGROUP_CLUSTERED        (1u << 6)
#define AIR2_SUBGROUP_ALL                                                      \
  (AIR2_SUBGROUP_BASIC | AIR2_SUBGROUP_VOTE | AIR2_SUBGROUP_ARITHMETIC |       \
   AIR2_SUBGROUP_BALLOT | AIR2_SUBGROUP_SHUFFLE |                              \
   AIR2_SUBGROUP_SHUFFLE_RELATIVE)

/* Built-in and reserved hub-and-spoke input format IDs. */
#define AIR2_INPUT_METALLIB    1u
#define AIR2_INPUT_AIR_BITCODE 2u
#define AIR2_INPUT_MSL_SOURCE  3u
#define AIR2_INPUT_CUDA_PTX    4u
#define AIR2_INPUT_ROCM_BC     5u
#define AIR2_INPUT_CUSTOM_BASE 0x10000u

/* Built-in and custom hub-and-spoke target format IDs. */
#define AIR2_TARGET_SPIRV       1u
#define AIR2_TARGET_WGSL        2u
#define AIR2_TARGET_GLSL        3u
#define AIR2_TARGET_AIRN        4u
#define AIR2_TARGET_SPIRV_BDA   5u
#define AIR2_TARGET_CUSTOM_BASE 0x10000u

/* Target capability bitmask flags returned by air2_supported_targets(). */
#define AIR2_TARGET_BIT_SPIRV     (1u << (AIR2_TARGET_SPIRV - 1u))
#define AIR2_TARGET_BIT_WGSL      (1u << (AIR2_TARGET_WGSL - 1u))
#define AIR2_TARGET_BIT_GLSL      (1u << (AIR2_TARGET_GLSL - 1u))
#define AIR2_TARGET_BIT_AIRN      (1u << (AIR2_TARGET_AIRN - 1u))
#define AIR2_TARGET_BIT_SPIRV_BDA (1u << (AIR2_TARGET_SPIRV_BDA - 1u))

/* Versioned AIRN binary blob identification and locked Root Block BDA layout constants. */
#define AIR2_AIRN_MAGIC                0x4E524941u
#define AIR2_AIRN_SPV_COMPAT_VERSION   0x00010500u
#define AIR2_ROOT_PUSH_CONST_BYTES     16u
#define AIR2_ROOT_PUSH_FLAG_HAS_TG     (1u << 0)
#define AIR2_ROOT_BLOCK_MAX_BUFFERS    32u
#define AIR2_ROOT_BLOCK_BUF_STRIDE     32u
#define AIR2_ROOT_BUF_ACCESS_READ      (1u << 0)
#define AIR2_ROOT_BUF_ACCESS_WRITE     (1u << 1)
#define AIR2_ROOT_BLOCK_TG_BASE_OFF    1024u
#define AIR2_ROOT_BLOCK_TG_LEN_OFF     1152u
#define AIR2_ROOT_BLOCK_GRID_SIZE_OFF   1280u
#define AIR2_ROOT_BLOCK_TG_TOTAL_OFF    1292u
#define AIR2_ROOT_BLOCK_BYTES           1296u
#define AIR2_ROOT_BLOCK_ALIGNED_BYTES   1344u
#define AIR2_ROOT_BLOCK_V2_BYTES        1344u
#define AIR2_ROOT_VA_DIR_COMPUTE_OFF    1296u
#define AIR2_ROOT_VA_DIR_VERTEX_OFF     1312u
#define AIR2_ROOT_VA_DIR_FRAGMENT_OFF   1328u
#define AIR2_ROOT_VA_DIR_STRIDE         16u
#define AIR2_GUEST_VA_ENTRY_STRIDE      32u
#define AIR2_ROOT_PUSH_CONST_GFX_BYTES  32u
#define AIR2_ROOT_PUSH_VERTEX_OFF       0u
#define AIR2_ROOT_PUSH_FRAGMENT_OFF     16u

/* Universal 4-set Vulkan descriptor layout for AIR2_TARGET_SPIRV_BDA (VUID-00293). */
#define AIR2_BDA_SET_PUSH_SSBO          0u
#define AIR2_BDA_SET_RING_INPUT         1u
#define AIR2_BDA_SET_TEXTURES           2u
#define AIR2_BDA_SET_ACCEL_STRUCT       3u
#define AIR2_BDA_GFX_FRAG_SSBO_BASE     16u
#define AIR2_BDA_GFX_MAX_STAGE_SSBOS    16u

/* Shader feature reflection flags in air2_graphics_info_t.shader_flags. */
#define AIR2_SHADER_FLAG_USES_SUBGROUPS      (1u << 0)
#define AIR2_SHADER_FLAG_USES_GUEST_VA_TABLE (1u << 1)
#define AIR2_SHADER_FLAG_USES_VFT            (1u << 2)
#define AIR2_SHADER_FLAG_USES_RAY_QUERY      (1u << 3)
#define AIR2_SHADER_FLAG_USES_FBFETCH        (1u << 4)
#define AIR2_SHADER_FLAG_USES_CLIP_DISTANCE  (1u << 5)
#define AIR2_SHADER_FLAG_USES_VERTEX_STORES  (1u << 6)

/* Metal [[function_constant(index)]] scalar value types for air2_compile_with_fc(). */
#define AIR2_FC_TYPE_BOOL 1u
#define AIR2_FC_TYPE_U32  2u
#define AIR2_FC_TYPE_I32  3u
#define AIR2_FC_TYPE_F32  4u
#define AIR2_FC_TYPE_U64  5u
#define AIR2_FC_TYPE_I64  6u

/* Metal library function types. */
#define AIR2_FN_VERTEX   0u
#define AIR2_FN_FRAGMENT 1u
#define AIR2_FN_COMPUTE  2u

/* Deterministic graphics binding bases inside each stage's bind group / descriptor set. */
#define AIR2_TEX_BIND_BASE        32u
#define AIR2_SAMP_BIND_BASE       48u
#define AIR2_INPUT_ATT_BIND_BASE  64u
#define AIR2_TEXTURE_BINDING_BASE AIR2_TEX_BIND_BASE
#define AIR2_SAMPLER_BINDING_BASE AIR2_SAMP_BIND_BASE

/* SPIR-V LocalSizeId specialization constant bases and Metal function constant ceiling. */
#define AIR2_LOCAL_SIZE_ID_BASE 65536u
#define AIR2_G18_LOCAL_SIZE_ID  1000u
#define AIR2_MAX_FC_SPEC_ID     65535u
#define AIR2_MAX_IMMEDIATE_BYTES 256u
#define AIR2_MAX_TG_SLOTS        32u

/* Synthetic ptrtoint hi32 namespace tags shared between SPIR-V shaders and Vulkan runtimes. */
#define AIR2_PTR_TAG_BYTES 0x80000000u
#define AIR2_PTR_TAG_TG    0x40000000u
#define AIR2_PTR_TAG_FN    0x20000000u
#define AIR2_PTR_TAG_LUT   0x10000000u

/* GPU vendor family identifiers for air2_resolve_gpu_quirks(). */
#define AIR2_GPU_VENDOR_UNKNOWN  0u
#define AIR2_GPU_VENDOR_AMD      1u
#define AIR2_GPU_VENDOR_INTEL    2u
#define AIR2_GPU_VENDOR_NVIDIA   3u
#define AIR2_GPU_VENDOR_ARM      4u
#define AIR2_GPU_VENDOR_QUALCOMM 5u
#define AIR2_GPU_VENDOR_BROADCOM 6u
#define AIR2_GPU_VENDOR_APPLE    7u
#define AIR2_GPU_VENDOR_WEBGPU   8u
#define AIR2_GPU_VENDOR_SOFTWARE 9u

/* GPU driver identifiers aligned with Khronos VkDriverId plus WebGPU runtime IDs. */
#define AIR2_DRIVER_ID_UNKNOWN                   0u
#define AIR2_DRIVER_ID_AMD_PROPRIETARY           1u
#define AIR2_DRIVER_ID_AMD_OPEN_SOURCE           2u
#define AIR2_DRIVER_ID_MESA_RADV                 3u
#define AIR2_DRIVER_ID_NVIDIA_PROPRIETARY        4u
#define AIR2_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS 5u
#define AIR2_DRIVER_ID_INTEL_OPEN_SOURCE_MESA    6u
#define AIR2_DRIVER_ID_QUALCOMM_PROPRIETARY      8u
#define AIR2_DRIVER_ID_ARM_PROPRIETARY           9u
#define AIR2_DRIVER_ID_GOOGLE_SWIFTSHADER        10u
#define AIR2_DRIVER_ID_BROADCOM_PROPRIETARY      12u
#define AIR2_DRIVER_ID_MESA_LLVMPIPE             13u
#define AIR2_DRIVER_ID_MOLTENVK                  14u
#define AIR2_DRIVER_ID_MESA_TURNIP               18u
#define AIR2_DRIVER_ID_MESA_V3DV                 19u
#define AIR2_DRIVER_ID_MESA_PANVK                20u
#define AIR2_DRIVER_ID_MESA_NVK                  24u
#define AIR2_DRIVER_ID_MESA_HONEYKRISP           26u
#define AIR2_DRIVER_ID_WEBGPU_DAWN               0x10001u
#define AIR2_DRIVER_ID_WEBGPU_WEBKIT             0x10002u
#define AIR2_DRIVER_ID_WEBGPU_WGPU               0x10003u

/* GPU driver quirk bitflags (uint64_t bitmask matching air2_core::GpuQuirkFlags). */
#define AIR2_QUIRK_NONE                                0ULL
#define AIR2_QUIRK_PREFER_SUBGROUP_SIZE_32             (1ULL << 0)
#define AIR2_QUIRK_EMULATE_32_LANE_SUBGROUPS           (1ULL << 1)
#define AIR2_QUIRK_CLAMP_SUBGROUP_SIZE_64              (1ULL << 2)
#define AIR2_QUIRK_AVOID_LOGICAL_NOT_EQUAL             (1ULL << 3)
#define AIR2_QUIRK_ENABLE_HEADER_SPEC_OPT              (1ULL << 4)
#define AIR2_QUIRK_NO_SHADER_INT64                     (1ULL << 5)
#define AIR2_QUIRK_NO_SUBGROUP_EXTENDED_TYPES          (1ULL << 6)
#define AIR2_QUIRK_NO_HW_ASTC                          (1ULL << 7)
#define AIR2_QUIRK_NO_HW_BC_COMPRESSION                (1ULL << 8)
#define AIR2_QUIRK_REQUIRE_EXPLICIT_STORAGE_IMAGE_FMT  (1ULL << 9)
#define AIR2_QUIRK_REQUIRE_HOST_PTR_EXT_MEMORY         (1ULL << 10)
#define AIR2_QUIRK_DISABLE_CLIP_DISTANCE               (1ULL << 11)
#define AIR2_QUIRK_DISABLE_VERTEX_STORES               (1ULL << 12)
#define AIR2_QUIRK_CAP_WORKGROUP_INVOCATIONS_256       (1ULL << 13)
#define AIR2_QUIRK_AVOID_ATOMIC_CMPXCHG_WEAK           (1ULL << 14)
#define AIR2_QUIRK_CAP_STORAGE_BUFFERS_10              (1ULL << 15)
#define AIR2_QUIRK_REQUIRE_NON_UNIFORM_DERIVATIVE_DIAG (1ULL << 16)
#define AIR2_QUIRK_REQUIRE_16K_PAGE_ALIGNMENT          (1ULL << 17)
#define AIR2_QUIRK_FALLBACK_D24S8_ONLY                 (1ULL << 18)
#define AIR2_QUIRK_NO_D24S8_FORMAT                     (1ULL << 19)
#define AIR2_QUIRK_REQUIRE_TAIL_GUARD_PAGE             (1ULL << 20)
#define AIR2_QUIRK_DISABLE_STORAGE_BUFFER_8BIT         (1ULL << 21)
#define AIR2_QUIRK_REQUIRE_FBFETCH_RENDERPASS_FALLBACK (1ULL << 22)
#define AIR2_QUIRK_FORCE_NO_LOOP_BOUNDING_SPIRV        (1ULL << 23)
#define AIR2_QUIRK_PREFER_BDA_OVER_SSBO_RANGE          (1ULL << 24)
#define AIR2_QUIRK_SERIALIZE_WGPU_INSTANCE_TEARDOWN    (1ULL << 25)
#define AIR2_QUIRK_BLOCK_TILE_IMAGEBLOCK               (1ULL << 26)
#define AIR2_QUIRK_ENABLE_HW_ASTC                      (1ULL << 27)
#define AIR2_QUIRK_CAP_WORKGROUP_MEM_16K               (1ULL << 28)
#define AIR2_QUIRK_DISABLE_SUBGROUPS                   (1ULL << 29)

/* Fixed-size string capacities in air2_refusal_info_t (NUL-terminated). */
#define AIR2_REFUSAL_CAP_MAX    64u
#define AIR2_REFUSAL_SHADER_MAX 128u
#define AIR2_REFUSAL_DETAIL_MAX 256u

typedef enum air2_status {
  AIR2_OK = 0,
  AIR2_ERR_INVALID_ARG = 1,
  AIR2_ERR_PARSE = 2,
  AIR2_ERR_NOT_FOUND = 3,
  AIR2_ERR_ARCH_MISMATCH = 4,
  AIR2_ERR_COMPILE = 5,
  AIR2_ERR_UNSUPPORTED = 6,
  AIR2_ERR_NO_FRONTEND = 7,
  AIR2_ERR_NO_BACKEND = 8,
  AIR2_ERR_INTERNAL = 9
} air2_status_t;

typedef enum air2_profile {
  AIR2_PROFILE_VULKAN_GENERIC = 0,
  AIR2_PROFILE_HIKARI_G18 = 1,
  AIR2_PROFILE_MALI_PANVK = 2,
  AIR2_PROFILE_BROADCOM_V3D = 3,
  AIR2_PROFILE_WEBGPU = 4
} air2_profile_t;

typedef enum air2_gpu_arch {
  AIR2_ARCH_ANY = 0,
  AIR2_ARCH_APPLE_G13 = 1,
  AIR2_ARCH_APPLE_G14 = 2,
  AIR2_ARCH_APPLE_G15 = 3,
  AIR2_ARCH_APPLE_G16 = 4,
  AIR2_ARCH_APPLE_G17 = 5,
  AIR2_ARCH_APPLE_G18 = 6
} air2_gpu_arch_t;

/* Machine-readable typed refusal reasons returned via air2_last_refusal_info(). */
typedef enum air2_refusal_code {
  AIR2_REFUSAL_NONE = 0,
  AIR2_REFUSAL_MISSING_INT64 = 1,
  AIR2_REFUSAL_MISSING_FLOAT16 = 2,
  AIR2_REFUSAL_MISSING_SUBGROUP_OPS = 3,
  AIR2_REFUSAL_MISSING_SUBGROUP_EXTENDED_TYPES = 4,
  AIR2_REFUSAL_MISSING_FRAMEBUFFER_FETCH = 5,
  AIR2_REFUSAL_UNSUPPORTED_TILE_IMAGEBLOCK = 6,
  AIR2_REFUSAL_UNSUPPORTED_RAY_TRACING = 7,
  AIR2_REFUSAL_UNSUPPORTED_PIXEL_FORMAT = 8,
  AIR2_REFUSAL_WORKGROUP_LIMIT_EXCEEDED = 9,
  AIR2_REFUSAL_MISSING_STENCIL_EXPORT = 10,
  AIR2_REFUSAL_MISSING_CLIP_DISTANCE = 11,
  AIR2_REFUSAL_MISSING_VERTEX_STORES = 12,
  AIR2_REFUSAL_DRIVER_QUIRK_BLOCKED = 13,
  AIR2_REFUSAL_STORAGE_BUFFER_LIMIT_EXCEEDED = 14,
  AIR2_REFUSAL_UNSUPPORTED_STORAGE_TEXTURE_FORMAT = 15
} air2_refusal_code_t;

/*
 * Thread-local structured capability refusal diagnostic populated when a shader
 * compilation fails closed due to an unsupported target capability or quirk policy.
 * Callers MUST zero-initialize (= {0}) or set struct_size = sizeof(air2_refusal_info_t)
 * and abi_version = AIR2_ABI_VERSION before calling air2_last_refusal_info().
 */
typedef struct air2_refusal_info {
  uint32_t struct_size; /* sizeof(air2_refusal_info_t) == 464 */
  uint32_t abi_version; /* AIR2_ABI_VERSION */
  uint32_t code;        /* air2_refusal_code_t */
  uint32_t _pad;
  char capability[AIR2_REFUSAL_CAP_MAX];
  char shader_name[AIR2_REFUSAL_SHADER_MAX];
  char detail[AIR2_REFUSAL_DETAIL_MAX];
} air2_refusal_info_t;

/*
 * Versioned GPU identity descriptor passed to air2_resolve_gpu_quirks().
 * Zero-initialize and set struct_size = sizeof(air2_gpu_device_desc_t) and
 * abi_version = AIR2_ABI_VERSION before populating fields.
 * For ARM Mali releases (`rXXpY`), pass major = XX, minor = Y, patch = 0 when
 * has_driver_version is true, or pass driver_version_str ("r53p0", "v1.r53p0-01eac0",
 * "26.2.4", "Mesa 26.2.4"; max 64 bytes) when has_driver_version is false.
 */
typedef struct air2_gpu_device_desc {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t vendor_id;            /* PCI vendor ID (e.g., 0x1002, 0x10de) or 0 */
  uint32_t driver_id;            /* Khronos VkDriverId or AIR2_DRIVER_ID_* */
  uint32_t driver_version_major; /* Major driver version when has_driver_version is true */
  uint32_t driver_version_minor; /* Minor driver version when has_driver_version is true */
  uint32_t driver_version_patch; /* Patch driver version when has_driver_version is true */
  bool has_driver_version;       /* True when numeric major/minor/patch fields are valid */
  uint8_t _pad[3];
  const char *device_name;       /* Optional UTF-8 device name slice (NULL allowed when len == 0) */
  size_t device_name_len;        /* Exact byte length of device_name (max 256) */
  const char *driver_version_str;/* Optional version string parsed when !has_driver_version (max 64) */
  size_t driver_version_str_len; /* Exact byte length of driver_version_str */
  uint32_t reserved[4];
} air2_gpu_device_desc_t;

/*
 * Versioned output returned by air2_resolve_gpu_quirks().
 * Callers MUST zero-initialize (= {0}) or set struct_size = sizeof(air2_gpu_quirk_result_t)
 * and abi_version = AIR2_ABI_VERSION before calling air2_resolve_gpu_quirks().
 */
typedef struct air2_gpu_quirk_result {
  uint32_t struct_size; /* sizeof(air2_gpu_quirk_result_t) == 48 */
  uint32_t abi_version; /* AIR2_ABI_VERSION */
  uint32_t resolved_vendor; /* AIR2_GPU_VENDOR_* */
  uint32_t matched_rule_count;
  uint64_t quirk_flags; /* AIR2_QUIRK_* bitmask */
  uint32_t recommended_subgroup_size;
  uint32_t recommended_max_workgroup_memory;
  uint32_t recommended_max_workgroup_invocations;
  uint32_t reserved[3];
} air2_gpu_quirk_result_t;

/*
 * Forward-compatible versioned target capability descriptor.
 * Always initialize with air2_caps_init_preset() before customizing fields.
 */
typedef struct air2_target_caps {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t local_size_spec_id_base; /* 0 -> 65536 default; Hikari G18 uses 1000. */
  uint32_t max_workgroup_memory;
  uint32_t subgroup_ops;
  uint32_t subgroup_size;
  uint32_t ssbo_offset_align;
  uint32_t wgsl_workgroup_size[3]; /* Optional static WGSL workgroup size (0 -> 64,1,1). */
  bool has_float16;
  bool has_bfloat16;
  bool has_int16;
  bool has_int8;
  bool has_storage_16bit;
  bool has_storage_8bit;
  bool has_int64;
  bool has_coop_matrix_fp16_8x8;
  bool has_coop_matrix_fp32_8x8;
  bool has_ray_query;
  bool has_subgroup_extended_types;
  bool has_stencil_export;
  uint32_t max_immediate_bytes; /* Opt-in <= 256B small constant buffer PushConstant cap (0 = off). */
  bool has_robust_buffer_access2; /* VK_EXT_robustness2 robustBufferAccess2 for Set 0 Push-SSBO. */
  bool has_storage_image_read_without_format; /* False on ANV: emit explicit SPIR-V image format. */
  bool has_clip_distance; /* VkPhysicalDeviceFeatures::shaderClipDistance (false on PanVK). */
  bool has_vertex_stores_and_atomics; /* VkPhysicalDeviceFeatures::vertexPipelineStoresAndAtomics. */
  uint32_t max_storage_buffer_range; /* VkPhysicalDeviceLimits::maxStorageBufferRange (0 = 128 MiB). */
  uint32_t quirk_flags_lo;           /* Lower 32 bits of resolved AIR2_QUIRK_* bitmask. */
  uint32_t quirk_flags_hi;           /* Upper 32 bits of resolved AIR2_QUIRK_* bitmask. */
  uint32_t reserved[3];
} air2_target_caps_t;

typedef struct air2_metallib_func {
  char *name;
  uint8_t fn_type;
  uint8_t _pad[7];
  size_t bitcode_len;
} air2_metallib_func_t;

typedef struct air2_metallib_index {
  air2_metallib_func_t *funcs;
  size_t count;
} air2_metallib_index_t;

typedef struct air2_compile_result {
  uint8_t *data;
  size_t data_len;
  uint32_t target_format;
  uint32_t binding_mask;
  uint32_t readonly_mask;
  uint32_t workgroup_size[3];
  char *entry_point;
} air2_compile_result_t;

/*
 * Append-only graphics and texture/sampler reflection metadata associated with a
 * live air2_compile_result_t (queried before calling air2_result_free).
 */
typedef struct air2_graphics_info {
  uint32_t struct_size;
  uint32_t abi_version;
  uint8_t fn_type;            /* AIR2_FN_VERTEX / AIR2_FN_FRAGMENT / AIR2_FN_COMPUTE */
  uint8_t _pad[3];
  uint32_t bind_group;        /* 0 for compute/vertex, 1 for fragment */
  uint32_t texture_mask;      /* bit i => Metal [[texture(i)]] at binding 32 + i */
  uint32_t sampler_mask;      /* bit i => Metal [[sampler(i)]] at binding 48 + i */
  uint32_t vertex_input_mask; /* bit i => Metal [[attribute(i)]] at @location(i) */
  uint32_t color_output_mask; /* bit i => Metal [[color(i)]] at @location(i) */
  uint32_t varying_count;     /* number of inter-stage varyings */
  bool writes_depth;          /* fragment writes [[depth(...)]] */
  bool early_fragment_tests;
  bool writes_stencil;        /* fragment writes [[stencil]] (SPV_EXT_shader_stencil_export) */
  bool uses_layer;            /* shader writes/reads [[render_target_array_index]] */
  uint32_t immediate_slot;    /* Promoted Metal [[buffer(N)]] slot when immediate_size > 0 */
  uint32_t immediate_size;    /* Promoted PushConstant byte size (<= 256, 4B-aligned; 0 = none) */
  uint32_t accel_struct_mask; /* bit i => Metal [[buffer(i)]] is acceleration_structure */
  uint32_t color_input_mask;  /* bit i => fragment [[color(i)]] input at binding 64 + i */
  uint32_t num_tg_slots;      /* number of active dynamic [[threadgroup(slot)]] descriptors */
  uint32_t tg_slot_mask;      /* bit i => Metal [[threadgroup(i)]] dynamic slot used */
  uint32_t push_ssbo_mask;    /* bit i => Metal [[buffer(i)]] eligible for Set 0 PUSH_SSBO */
  uint32_t shader_flags;      /* AIR2_SHADER_FLAG_* bitmask */
} air2_graphics_info_t;

/*
 * Fixed-size 16-byte Metal [[function_constant(index)]] specialization value
 * passed to air2_compile_with_fc().
 */
typedef struct air2_func_const {
  uint32_t index;      /* Metal [[function_constant(index)]] ID (0..AIR2_MAX_FC_SPEC_ID) */
  uint32_t type;       /* AIR2_FC_TYPE_* */
  uint64_t value_bits; /* Bool (0/1), u32/i32/f32 in low 32 bits, u64/i64 in all 64 bits */
} air2_func_const_t;

/*
 * Fixed-size 32-byte dynamic Metal [[threadgroup(slot)]] pointer parameter
 * descriptor exported by compiler reflection (versioned C99 ABI).
 */
typedef struct air2_tg_slot_info {
  uint32_t struct_size; /* sizeof(air2_tg_slot_info_t) == 32 */
  uint32_t abi_version; /* AIR2_ABI_VERSION */
  uint32_t slot;        /* Metal [[threadgroup(slot)]] index (0..AIR2_MAX_TG_SLOTS-1) */
  uint32_t elem_size;   /* Pointee or lowered element size in bytes (0 if opaque) */
  uint32_t elem_align;  /* Element alignment in bytes (power of two, >= 1) */
  uint32_t alloc_bytes; /* Allocated workgroup byte budget for this slot */
  bool atomic;          /* True when slot requires atomic 32-bit backing */
  uint8_t _pad[3];
  uint32_t reserved[1];
} air2_tg_slot_info_t;

typedef struct air2_native_binary {
  uint8_t *code;
  size_t code_len;
  uint32_t arch;
  uint32_t cputype;
  uint32_t cpusubtype;
  bool preamble_stripped;
  uint8_t _pad[3];
  size_t macho_offset;
} air2_native_binary_t;

/* Opaque, thread-safe reusable compiler session handle. */
typedef struct air2_context air2_context_t;

/*
 * Pluggable frontend callback converting foreign shader input into Apple AIR
 * (either AIR2_INPUT_METALLIB or AIR2_INPUT_AIR_BITCODE).
 */
typedef air2_status_t (*air2_lower_to_air_fn)(void *user_ctx,
                                              const uint8_t *input,
                                              size_t input_len,
                                              const char *kernel_name,
                                              uint8_t **out_air,
                                              size_t *out_air_len,
                                              uint32_t *out_air_format,
                                              char *err_buf,
                                              size_t err_cap);

/* Callback releasing intermediate AIR allocated by air2_lower_to_air_fn. */
typedef void (*air2_free_air_fn)(void *user_ctx, uint8_t *air, size_t air_len);

typedef struct air2_frontend {
  uint32_t struct_size;
  uint32_t abi_version;
  const char *name;
  uint32_t input_format;
  uint32_t flags;
  air2_lower_to_air_fn lower_to_air;
  air2_free_air_fn free_air;
  void *user_ctx;
  uint64_t reserved[4];
} air2_frontend_t;

/* Query the compiled library ABI version (AIR2_ABI_VERSION). */
uint32_t air2_abi_version(void);

/*
 * Query the bitmask of built-in target formats (AIR2_TARGET_BIT_*) supported
 * for a built-in input_format (AIR2_INPUT_*). Returns 0 for unknown or
 * unsupported input formats. Probing AIR2_INPUT_MSL_SOURCE reads AIR2_GLSLANG_PATH
 * and PATH to verify glslangValidator availability for SPIR-V output.
 */
uint32_t air2_supported_targets(uint32_t input_format);

/*
 * Query whether compiling input_format -> target_format is supported by ctx
 * (accounting for any custom frontends registered on ctx). If ctx is NULL,
 * queries built-in frontend and backend support only. Probing built-in
 * AIR2_INPUT_MSL_SOURCE reads AIR2_GLSLANG_PATH and PATH.
 */
bool air2_context_supports_target(const air2_context_t *ctx,
                                  uint32_t input_format,
                                  uint32_t target_format);

/* Initialize a versioned air2_target_caps_t struct from a preset profile. */
air2_status_t air2_caps_init_preset(air2_target_caps_t *caps, air2_profile_t profile);

/*
 * Resolve GPU driver quirks and recommended limits from vendor/driver/version/device metadata.
 */
air2_status_t air2_resolve_gpu_quirks(const air2_gpu_device_desc_t *desc,
                                      air2_gpu_quirk_result_t *out,
                                      char *err_buf,
                                      size_t err_cap);

/*
 * Apply conservative capability restrictions from a resolved AIR2_QUIRK_* bitmask
 * onto an initialized air2_target_caps_t struct.
 */
air2_status_t air2_caps_apply_gpu_quirks(air2_target_caps_t *caps, uint64_t quirk_flags);

/*
 * Read the current thread's most recent structured capability refusal diagnostic.
 * If the last API call on this thread did not fail with a typed refusal, populates
 * out->code = AIR2_REFUSAL_NONE and empty NUL-terminated strings.
 */
air2_status_t air2_last_refusal_info(air2_refusal_info_t *out);

typedef struct air2_msl_macro {
  const char *key;
  size_t key_len;
  const char *val;
  size_t val_len;
} air2_msl_macro_t;

/* Inspect all functions inside a .metallib (MTLB or Mach-O FAT) archive. */
air2_status_t air2_metallib_inspect(const uint8_t *mlib,
                                    size_t mlib_len,
                                    air2_metallib_index_t *out,
                                    char *err_buf,
                                    size_t err_cap);

/* Inspect shader entry points in MSL source (compute, and optionally vertex/fragment). */
air2_status_t air2_msl_inspect(const char *src,
                               size_t src_len,
                               bool include_graphics,
                               air2_metallib_index_t *out,
                               char *err_buf,
                               size_t err_cap);

void air2_index_free(air2_metallib_index_t *idx);

/* Stateless convenience compilation entrypoints. */
air2_status_t air2_compile_msl(const char *src,
                               size_t src_len,
                               const air2_msl_macro_t *macros,
                               size_t num_macros,
                               const char *kernel_name,
                               uint32_t target_format,
                               const air2_target_caps_t *caps,
                               air2_compile_result_t *out,
                               char *err_buf,
                               size_t err_cap);
air2_status_t air2_compile_metallib_spirv(const uint8_t *mlib,
                                          size_t mlib_len,
                                          const char *kernel_name,
                                          const air2_target_caps_t *caps,
                                          air2_compile_result_t *out,
                                          char *err_buf,
                                          size_t err_cap);

air2_status_t air2_compile_bitcode_spirv(const uint8_t *bc,
                                         size_t bc_len,
                                         const char *kernel_name,
                                         const air2_target_caps_t *caps,
                                         air2_compile_result_t *out,
                                         char *err_buf,
                                         size_t err_cap);

air2_status_t air2_compile_metallib_wgsl(const uint8_t *mlib,
                                         size_t mlib_len,
                                         const char *kernel_name,
                                         const air2_target_caps_t *caps,
                                         air2_compile_result_t *out,
                                         char *err_buf,
                                         size_t err_cap);

air2_status_t air2_compile_bitcode_wgsl(const uint8_t *bc,
                                        size_t bc_len,
                                        const char *kernel_name,
                                        const air2_target_caps_t *caps,
                                        air2_compile_result_t *out,
                                        char *err_buf,
                                        size_t err_cap);

void air2_result_free(air2_compile_result_t *res);

/*
 * Query stage, texture/sampler, vertex input, varying, and color output reflection
 * metadata for a live air2_compile_result_t (prior to air2_result_free).
 */
air2_status_t air2_result_get_graphics_info(const air2_compile_result_t *res,
                                            air2_graphics_info_t *out);

/*
 * Query dynamic Metal [[threadgroup(slot)]] reflection entries for a live
 * air2_compile_result_t (prior to air2_result_free).
 *
 * On AIR2_OK or buffer-too-small AIR2_ERR_INVALID_ARG, writes the total dynamic
 * threadgroup slot count into *out_num_slots. Pass out_slots=NULL and max_slots=0
 * to query only the count. Returns AIR2_ERR_NOT_FOUND if reflection metadata is
 * unavailable for this result.
 */
air2_status_t air2_result_get_tg_slots(const air2_compile_result_t *res,
                                       air2_tg_slot_info_t *out_slots,
                                       size_t max_slots,
                                       size_t *out_num_slots);

/*
 * Inspect dynamic Metal [[threadgroup(slot)]] pointer parameters directly from
 * a .metallib (AIR2_INPUT_METALLIB) or AIR bitcode (AIR2_INPUT_AIR_BITCODE)
 * payload via air2-lower without invoking a full backend compiler.
 *
 * On AIR2_OK or buffer-too-small AIR2_ERR_INVALID_ARG, writes the total slot
 * count into *out_num_slots. Pass out_slots=NULL and max_slots=0 to query only
 * the count.
 */
air2_status_t air2_inspect_tg_slots(const uint8_t *input,
                                    size_t input_len,
                                    uint32_t input_format,
                                    const char *kernel_name,
                                    const air2_target_caps_t *caps,
                                    air2_tg_slot_info_t *out_slots,
                                    size_t max_slots,
                                    size_t *out_num_slots,
                                    char *err_buf,
                                    size_t err_cap);

/* Tier-0 MTLBinaryArchive / Mach-O 64 __TEXT,__text native binary extractor. */
air2_status_t air2_archive_extract_native(const uint8_t *archive,
                                          size_t archive_len,
                                          air2_gpu_arch_t arch_filter,
                                          air2_native_binary_t *out,
                                          char *err_buf,
                                          size_t err_cap);

void air2_binary_free(air2_native_binary_t *bin);

/* Reusable hub-and-spoke compilation context and pluggable frontend API. */
air2_context_t *air2_context_create(void);
void air2_context_destroy(air2_context_t *ctx);

air2_status_t air2_context_register_frontend(air2_context_t *ctx,
                                             const air2_frontend_t *frontend);

air2_status_t air2_context_compile(air2_context_t *ctx,
                                   const uint8_t *input,
                                   size_t input_len,
                                   uint32_t input_format,
                                   uint32_t target_format,
                                   const char *kernel_name,
                                   const air2_target_caps_t *caps,
                                   air2_compile_result_t *out,
                                   char *err_buf,
                                   size_t err_cap);

/*
 * Compile with optional Metal [[function_constant(N)]] specialization values.
 * Passing ctx == NULL compiles directly via built-in frontends and backends.
 * Passing fc == NULL with num_fc == 0 behaves identically to air2_context_compile().
 */
air2_status_t air2_compile_with_fc(air2_context_t *ctx,
                                   const uint8_t *input,
                                   size_t input_len,
                                   uint32_t input_format,
                                   uint32_t target_format,
                                   const char *kernel_name,
                                   const air2_func_const_t *fc,
                                   size_t num_fc,
                                   const air2_target_caps_t *caps,
                                   air2_compile_result_t *out,
                                   char *err_buf,
                                   size_t err_cap);

/* --- Persistent content-addressed compilation cache C99 ABI --- */

#define AIR2_CACHE_SCHEMA_VERSION 1u
#define AIR2_CACHE_DEFAULT_MAX_BYTES (256ULL * 1024ULL * 1024ULL)
#define AIR2_CACHE_DEFAULT_MAX_ENTRY_BYTES (32u * 1024u * 1024u)
/* Set bit 31 in opt_passes_bits to pass an explicit 4-bit Naga opt pass mask
 * (bit 0=cfg, bit 1=algebra, bit 2=local_fwd, bit 3=dce). Leaving opt_passes_bits == 0
 * auto-resolves the active runtime AIR2_OPT_PASSES configuration (default 0x0f). */
#define AIR2_CACHE_OPT_PASSES_EXPLICIT 0x80000000u

typedef enum air2_cache_mode {
  AIR2_CACHE_MODE_OFF = 0,
  AIR2_CACHE_MODE_READ_ONLY = 1,
  AIR2_CACHE_MODE_READ_WRITE = 2
} air2_cache_mode_t;

typedef struct air2_cache air2_cache_t;

typedef struct air2_cache_config {
  uint32_t struct_size;         /* sizeof(air2_cache_config_t) */
  uint32_t abi_version;         /* AIR2_ABI_VERSION */
  uint32_t mode;                /* AIR2_CACHE_MODE_* (default: AIR2_CACHE_MODE_OFF) */
  uint32_t max_entry_bytes;     /* Per-entry hard cap (0 -> 32 MiB default) */
  uint64_t max_bytes;           /* Bounded disk budget in bytes (0 -> 256 MiB default) */
  const char *dir;              /* Absolute cache dir path (ignored when mode == OFF) */
  bool fsync_writes;            /* True to fsync temp file and shard dir before rename (default: false) */
  uint8_t _pad[3];
  uint32_t touch_interval_secs; /* Min seconds between hit mtime refreshes (default: 3600; 0 = always) */
  uint32_t reserved[4];         /* Must be zero */
} air2_cache_config_t;

typedef struct air2_cache_key_desc {
  uint32_t struct_size;            /* sizeof(air2_cache_key_desc_t) */
  uint32_t abi_version;            /* AIR2_ABI_VERSION */
  uint32_t input_format;           /* AIR2_INPUT_METALLIB or AIR2_INPUT_AIR_BITCODE */
  uint32_t target_format;          /* AIR2_TARGET_* */
  const uint8_t *input;            /* AIR / metallib bytes (ignored when has_input_digest is true) */
  size_t input_len;
  const char *entry_point;         /* Shader entry point name */
  const air2_target_caps_t *caps;  /* Target capabilities (NULL -> profile default) */
  const air2_func_const_t *fc;     /* Optional Metal function constants */
  size_t num_fc;
  const uint8_t *extra_opts;       /* Optional canonical caller-specific option bytes */
  size_t extra_opts_len;
  const char *compiler_version;    /* Optional override; NULL -> built-in air2 fingerprint */
  uint64_t quirk_flags;            /* Structured GPU quirk bitmask */
  uint32_t dynamic_tg_bytes;       /* Optional dynamic threadgroup memory override */
  uint32_t opt_passes_bits;        /* 0 -> runtime default; else AIR2_CACHE_OPT_PASSES_EXPLICIT | mask */
  uint8_t input_digest[32];        /* Precomputed SHA-256 of input (used when has_input_digest is true) */
  bool has_input_digest;           /* True to reuse input_digest instead of hashing input */
  uint8_t _digest_pad[3];
  uint32_t reserved[3];            /* Must be zero */
} air2_cache_key_desc_t;

typedef struct air2_cache_stats {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t hits;
  uint64_t misses;
  uint64_t puts;
  uint64_t evictions;
  uint64_t corruptions;
  uint64_t io_errors;
  uint64_t bytes_read;
  uint64_t bytes_written;
  uint64_t estimated_bytes;
} air2_cache_stats_t;

/* Compute SHA-256 of input AIR / metallib bytes once for reuse in air2_cache_key_desc_t.input_digest. */
air2_status_t air2_cache_hash_input(const uint8_t *input,
                                    size_t input_len,
                                    uint8_t out_digest[32]);

/* Initialize a versioned air2_cache_config_t with safe defaults. */
air2_status_t air2_cache_config_init(air2_cache_config_t *cfg,
                                     air2_cache_mode_t mode,
                                     const char *dir);

/* Open a content-addressed persistent compilation cache.
 * When cfg->mode == AIR2_CACHE_MODE_OFF, returns AIR2_OK with zero filesystem I/O. */
air2_status_t air2_cache_open(const air2_cache_config_t *cfg,
                              air2_cache_t **out_cache,
                              char *err_buf,
                              size_t err_cap);

/* Close and release a cache handle opened by air2_cache_open(). */
void air2_cache_close(air2_cache_t *cache);

/* Look up compiled bytecode + reflection metadata in the cache.
 * Returns AIR2_OK on hit (populate *out + reflection side-table; free via air2_result_free()).
 * Returns AIR2_ERR_NOT_FOUND on miss, disabled mode, or corrupted/invalid entry. */
air2_status_t air2_cache_get(air2_cache_t *cache,
                             const air2_cache_key_desc_t *key,
                             air2_compile_result_t *out,
                             char *err_buf,
                             size_t err_cap);

/* Store compiled bytecode + reflection metadata into the cache.
 * Pass gfx_info == NULL (with num_tg_slots == 0) to reuse live reflection metadata registered
 * for *res, or pass explicit gfx_info and matching tg_slots (gfx_info->num_tg_slots == num_tg_slots).
 * No-op returning AIR2_OK in AIR2_CACHE_MODE_OFF and AIR2_CACHE_MODE_READ_ONLY. */
air2_status_t air2_cache_put(air2_cache_t *cache,
                             const air2_cache_key_desc_t *key,
                             const air2_compile_result_t *res,
                             const air2_graphics_info_t *gfx_info,
                             const air2_tg_slot_info_t *tg_slots,
                             size_t num_tg_slots,
                             char *err_buf,
                             size_t err_cap);

/* Query cumulative cache counters.
 * Caller must zero-initialize *out_stats (or pre-populate struct_size and abi_version). */
air2_status_t air2_cache_stats(const air2_cache_t *cache,
                               air2_cache_stats_t *out_stats);

/* Purge all entries in the active schema epoch directory (no-op unless ReadWrite). */
air2_status_t air2_cache_purge(air2_cache_t *cache,
                               uint64_t *out_removed,
                               char *err_buf,
                               size_t err_cap);

/* Attach a persistent cache to an air2_context_t (pass NULL to detach).
 * Retains an internal reference so ctx and cache may be closed in any order. */
air2_status_t air2_context_set_cache(air2_context_t *ctx, air2_cache_t *cache);

#ifdef __cplusplus
}
#endif

#endif /* AIR2_H */
