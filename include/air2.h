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
  uint32_t reserved[5];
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

#ifdef __cplusplus
}
#endif

#endif /* AIR2_H */
