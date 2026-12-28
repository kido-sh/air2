/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Default and ceiling threadgroup shared-memory budgets for GLSL emission. */
#define MSL_DEF_TG_MEM_BYTES 16384u
#define MSL_MAX_TG_MEM_BYTES 65536u

/* Compute workgroup specialization constant IDs and graphics descriptor bases. */
#define MSL_LOCAL_SIZE_ID_X 65536u
#define MSL_LOCAL_SIZE_ID_Y 65537u
#define MSL_LOCAL_SIZE_ID_Z 65538u
#define MSL_TEX_BIND_BASE 32u
#define MSL_SAMP_BIND_BASE 48u
#define MSL_MAX_TG_SLOTS 32u

/* Matches Apple MTLFunctionType numeric values (MTLLibrary.h). */
typedef enum {
  MSL_STAGE_UNKNOWN = 0,
  MSL_STAGE_VERTEX = 1,
  MSL_STAGE_FRAGMENT = 2,
  MSL_STAGE_COMPUTE = 3,
} msl_stage_t;

typedef struct {
  const char *key;
  size_t key_len;
  const char *val;
  size_t val_len;
} msl_macro_t;

typedef struct {
  uint32_t slot;
  uint32_t elem_size;
  uint32_t elem_align;
  uint32_t alloc_bytes;
  uint32_t is_atomic;
} msl_tg_slot_t;

typedef struct {
  char *glsl;
  size_t glsl_len;
  msl_stage_t stage;
  uint32_t binding_mask;
  uint32_t readonly_mask;
  uint32_t texture_mask;
  uint32_t storage_tex_mask;
  uint32_t sampler_mask;
  uint32_t vertex_input_mask;
  uint32_t color_output_mask;
  uint32_t varying_count;
  bool writes_depth;
  uint32_t num_tg_slots;
  msl_tg_slot_t tg_slots[MSL_MAX_TG_SLOTS];
} msl_translate_result_t;

typedef struct {
  char name[128];
  msl_stage_t stage;
} msl_func_info_t;

/* Internal C symbols are prefixed `air2_msl_*` and hidden to avoid link collisions. */
#if defined(__GNUC__) || defined(__clang__)
#define AIR2_MSL_HIDDEN __attribute__((visibility("hidden")))
#else
#define AIR2_MSL_HIDDEN
#endif

/*
 * List shader entry points with their stage metadata.
 * Caller releases *out_funcs with air2_msl_free().
 */
AIR2_MSL_HIDDEN bool air2_msl_list_functions(const char *src,
                                             size_t src_len,
                                             bool include_graphics,
                                             msl_func_info_t **out_funcs,
                                             size_t *out_count);

/* Release buffers returned by air2_msl_list_functions() or air2_msl_translate_*() (glsl). */
AIR2_MSL_HIDDEN void air2_msl_free(void *ptr);

/*
 * Scan MSL source for `kernel void <name>(` declarations and encode NUL-separated
 * names into out_buf (matching encodeFunctionNames in vmm/metal.m). When out_buf
 * is NULL, returns the exact byte length required for all discovered kernel names.
 */
AIR2_MSL_HIDDEN size_t air2_msl_extract_kernel_names(const char *src,
                                                     size_t src_len,
                                                     char *out_buf,
                                                     size_t out_cap);

/*
 * Scan MSL source for shader entry points (`kernel`, and when include_graphics is
 * true also `vertex` and `fragment`) and encode NUL-separated names into out_buf.
 */
AIR2_MSL_HIDDEN size_t air2_msl_extract_function_names(const char *src,
                                                       size_t src_len,
                                                       bool include_graphics,
                                                       char *out_buf,
                                                       size_t out_cap);

/*
 * Translate a single named compute kernel from an MSL library into a GLSL 450
 * compute shader using specialization constants 65536/65537/65538 for local_size.
 * On success returns true and sets out->glsl (caller must air2_msl_free(out->glsl)).
 * On failure returns false and writes a diagnostic into err_buf.
 */
AIR2_MSL_HIDDEN bool air2_msl_translate_kernel(const char *src,
                                               size_t src_len,
                                               const msl_macro_t *macros,
                                               size_t num_macros,
                                               const char *kernel_name,
                                               msl_translate_result_t *out,
                                               char *err_buf,
                                               size_t err_cap);

/*
 * Translate a single named compute, vertex, or fragment function from an MSL
 * library into GLSL 450 matching the Vulkan graphics binding ABI:
 *   - Compute / Vertex: set = 0, buffers 0..30, textures 32..47, samplers 48..63
 *   - Fragment:         set = 1, buffers 0..30, textures 32..47, samplers 48..63
 * When allow_graphics is false, vertex and fragment functions are rejected.
 */
AIR2_MSL_HIDDEN bool air2_msl_translate_function(const char *src,
                                                 size_t src_len,
                                                 const msl_macro_t *macros,
                                                 size_t num_macros,
                                                 const char *fn_name,
                                                 bool allow_graphics,
                                                 msl_translate_result_t *out,
                                                 char *err_buf,
                                                 size_t err_cap);

/*
 * Extended variant of air2_msl_translate_function accepting the target device's
 * maxComputeSharedMemorySize budget (0 defaults to MSL_DEF_TG_MEM_BYTES).
 */
AIR2_MSL_HIDDEN bool air2_msl_translate_function_ex(const char *src,
                                                    size_t src_len,
                                                    const msl_macro_t *macros,
                                                    size_t num_macros,
                                                    const char *fn_name,
                                                    bool allow_graphics,
                                                    uint32_t max_tg_mem_bytes,
                                                    msl_translate_result_t *out,
                                                    char *err_buf,
                                                    size_t err_cap);

/*
 * Full-options variant additionally configuring the compute LocalSizeId
 * specialization constant base (0 defaults to MSL_LOCAL_SIZE_ID_X = 65536;
 * custom SpecId-1000 profiles use 1000).
 */
AIR2_MSL_HIDDEN bool air2_msl_translate_function_opts(const char *src,
                                                      size_t src_len,
                                                      const msl_macro_t *macros,
                                                      size_t num_macros,
                                                      const char *fn_name,
                                                      bool allow_graphics,
                                                      uint32_t max_tg_mem_bytes,
                                                      uint32_t local_size_spec_id_base,
                                                      msl_translate_result_t *out,
                                                      char *err_buf,
                                                      size_t err_cap);
