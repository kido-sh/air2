/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone C99 integration test linking directly against include/air2.h and libair2.a.
 */
#include "air2.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Always-active assertion macro (never compiled out under -DNDEBUG). */
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "capi_test: check failed at %s:%d: %s\n", __FILE__,      \
              __LINE__, #cond);                                                \
      abort();                                                                 \
    }                                                                          \
  } while (0)

/* Length-bounded byte substring search (safe for non-NUL-terminated shader outputs). */
static int bytes_contain(const uint8_t *hay, size_t hay_len, const char *needle) {
  size_t nlen = strlen(needle);
  if (nlen == 0u) return 1;
  if (hay == NULL || hay_len < nlen) return 0;
  for (size_t i = 0; i <= hay_len - nlen; ++i) {
    if (memcmp(hay + i, needle, nlen) == 0) return 1;
  }
  return 0;
}

/* C99 compile-time checks for canonical shader ABI constants exported by air2.h. */
typedef char chk_tex_bind[(AIR2_TEX_BIND_BASE == 32u &&
                           AIR2_CACHE_SCHEMA_VERSION == 1u &&
                           sizeof(air2_cache_stats_t) == 80u &&
                           AIR2_TEXTURE_BINDING_BASE == AIR2_TEX_BIND_BASE)
                              ? 1
                              : -1];
typedef char chk_samp_bind[(AIR2_SAMP_BIND_BASE == 48u &&
                            AIR2_SAMPLER_BINDING_BASE == AIR2_SAMP_BIND_BASE &&
                            AIR2_INPUT_ATT_BIND_BASE == 64u)
                               ? 1
                               : -1];
typedef char chk_ls_base[(AIR2_LOCAL_SIZE_ID_BASE == 65536u &&
                          AIR2_G18_LOCAL_SIZE_ID == 1000u &&
                          AIR2_MAX_FC_SPEC_ID == 65535u &&
                          AIR2_MAX_IMMEDIATE_BYTES == 256u &&
                          AIR2_MAX_TG_SLOTS == 32u)
                             ? 1
                             : -1];
typedef char chk_tg_slot_abi[(sizeof(air2_tg_slot_info_t) == 32u &&
                              offsetof(air2_tg_slot_info_t, struct_size) == 0u &&
                              offsetof(air2_tg_slot_info_t, abi_version) == 4u &&
                              offsetof(air2_tg_slot_info_t, slot) == 8u &&
                              offsetof(air2_tg_slot_info_t, elem_size) == 12u &&
                              offsetof(air2_tg_slot_info_t, elem_align) == 16u &&
                              offsetof(air2_tg_slot_info_t, alloc_bytes) == 20u &&
                              offsetof(air2_tg_slot_info_t, atomic) == 24u &&
                              offsetof(air2_tg_slot_info_t, _pad) == 25u &&
                              offsetof(air2_tg_slot_info_t, reserved) == 28u &&
                              sizeof(air2_target_caps_t) == 84u &&
                              offsetof(air2_target_caps_t, has_robust_buffer_access2) == 56u &&
                              offsetof(air2_target_caps_t, has_storage_image_read_without_format) == 57u &&
                              offsetof(air2_target_caps_t, has_clip_distance) == 58u &&
                              offsetof(air2_target_caps_t, has_vertex_stores_and_atomics) == 59u &&
                              offsetof(air2_target_caps_t, max_storage_buffer_range) == 60u &&
                              offsetof(air2_target_caps_t, quirk_flags_lo) == 64u &&
                              offsetof(air2_target_caps_t, quirk_flags_hi) == 68u &&
                              offsetof(air2_target_caps_t, reserved) == 72u &&
                              sizeof(air2_graphics_info_t) == 72u &&
                              offsetof(air2_graphics_info_t, num_tg_slots) == 56u &&
                              offsetof(air2_graphics_info_t, tg_slot_mask) == 60u &&
                              offsetof(air2_graphics_info_t, push_ssbo_mask) == 64u &&
                              offsetof(air2_graphics_info_t, shader_flags) == 68u &&
                              sizeof(air2_func_const_t) == 16u &&
                              offsetof(air2_func_const_t, index) == 0u &&
                              offsetof(air2_func_const_t, type) == 4u &&
                              offsetof(air2_func_const_t, value_bits) == 8u)
                                 ? 1
                                 : -1];
typedef char chk_root_v2[(AIR2_ROOT_BLOCK_V2_BYTES == 1344u &&
                          AIR2_ROOT_VA_DIR_COMPUTE_OFF == 1296u &&
                          AIR2_ROOT_VA_DIR_VERTEX_OFF == 1312u &&
                          AIR2_ROOT_VA_DIR_FRAGMENT_OFF == 1328u &&
                          AIR2_ROOT_VA_DIR_STRIDE == 16u &&
                          AIR2_GUEST_VA_ENTRY_STRIDE == 32u &&
                          AIR2_ROOT_PUSH_CONST_GFX_BYTES == 32u &&
                          AIR2_BDA_SET_PUSH_SSBO == 0u &&
                          AIR2_BDA_SET_RING_INPUT == 1u &&
                          AIR2_BDA_SET_TEXTURES == 2u &&
                          AIR2_BDA_SET_ACCEL_STRUCT == 3u)
                             ? 1
                             : -1];
typedef char chk_ptr_tags[(AIR2_PTR_TAG_BYTES == 0x80000000u &&
                           AIR2_PTR_TAG_TG == 0x40000000u &&
                           AIR2_PTR_TAG_FN == 0x20000000u &&
                           AIR2_PTR_TAG_LUT == 0x10000000u &&
                           AIR2_TARGET_GLSL == 3u &&
                           AIR2_TARGET_AIRN == 4u &&
                           AIR2_TARGET_SPIRV_BDA == 5u &&
                           AIR2_TARGET_BIT_SPIRV == (1u << 0) &&
                           AIR2_TARGET_BIT_WGSL == (1u << 1) &&
                           AIR2_TARGET_BIT_GLSL == (1u << 2) &&
                           AIR2_TARGET_BIT_AIRN == (1u << 3) &&
                           AIR2_TARGET_BIT_SPIRV_BDA == (1u << 4) &&
                           AIR2_AIRN_MAGIC == 0x4E524941u &&
                           AIR2_AIRN_SPV_COMPAT_VERSION == 0x00010500u &&
                           AIR2_ROOT_PUSH_CONST_BYTES == 16u &&
                           AIR2_ROOT_BLOCK_BYTES == 1296u &&
                           AIR2_ROOT_BLOCK_ALIGNED_BYTES == 1344u)
                              ? 1
                              : -1];
typedef char chk_quirk_refusal_abi[
    (sizeof(air2_refusal_info_t) == 464u &&
     offsetof(air2_refusal_info_t, struct_size) == 0u &&
     offsetof(air2_refusal_info_t, abi_version) == 4u &&
     offsetof(air2_refusal_info_t, code) == 8u &&
     offsetof(air2_refusal_info_t, capability) == 16u &&
     offsetof(air2_refusal_info_t, shader_name) == 80u &&
     offsetof(air2_refusal_info_t, detail) == 208u &&
     sizeof(air2_gpu_quirk_result_t) == 48u &&
     offsetof(air2_gpu_quirk_result_t, struct_size) == 0u &&
     offsetof(air2_gpu_quirk_result_t, abi_version) == 4u &&
     offsetof(air2_gpu_quirk_result_t, resolved_vendor) == 8u &&
     offsetof(air2_gpu_quirk_result_t, matched_rule_count) == 12u &&
     offsetof(air2_gpu_quirk_result_t, quirk_flags) == 16u &&
     sizeof(air2_gpu_device_desc_t) == (48u + 4u * sizeof(void *)) &&
     offsetof(air2_gpu_device_desc_t, has_driver_version) == 28u &&
     offsetof(air2_gpu_device_desc_t, device_name) == 32u &&
     offsetof(air2_gpu_quirk_result_t, recommended_subgroup_size) == 24u &&
     offsetof(air2_gpu_quirk_result_t, recommended_max_workgroup_memory) == 28u &&
     offsetof(air2_gpu_quirk_result_t, recommended_max_workgroup_invocations) == 32u &&
     AIR2_DRIVER_ID_MESA_RADV == 3u &&
     AIR2_DRIVER_ID_MESA_NVK == 24u &&
     AIR2_DRIVER_ID_MESA_HONEYKRISP == 26u &&
     AIR2_DRIVER_ID_WEBGPU_DAWN == 0x10001u &&
     AIR2_DRIVER_ID_WEBGPU_WEBKIT == 0x10002u &&
     AIR2_REFUSAL_UNSUPPORTED_TILE_IMAGEBLOCK == 6u &&
     AIR2_REFUSAL_UNSUPPORTED_STORAGE_TEXTURE_FORMAT == 15u &&
     AIR2_QUIRK_AVOID_LOGICAL_NOT_EQUAL == (1ULL << 3) &&
     AIR2_QUIRK_DISABLE_SUBGROUPS == (1ULL << 29))
        ? 1
        : -1];

#define SPV_MAGIC          0x07230203u
#define SPV_OP_CAPABILITY  17u
#define SPV_OP_DECORATE    71u
#define SPV_DEC_SPEC_ID    1u
#define SPV_CAP_PHYS_BUF   5347u
#define SPV_CAP_COOP_MAT   6022u
#define MACHO_64_MAGIC     0xFEEDFACFu
#define CPU_TYPE_APPLEGPU  0x01000013u
#define SUBTYPE_APPLE_G18  0x01C3u
#define LC_SEGMENT_64      0x19u

static uint8_t *read_file_all(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "capi_test: failed to open %s\n", path);
    return NULL;
  }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  CHECK(sz > 0);
  uint8_t *buf = (uint8_t *)malloc((size_t)sz);
  CHECK(buf != NULL);
  size_t rd = fread(buf, 1, (size_t)sz, f);
  fclose(f);
  CHECK(rd == (size_t)sz);
  *out_len = (size_t)sz;
  return buf;
}

static bool spirv_has_spec_id(const uint8_t *bytes, size_t len, uint32_t target_id) {
  CHECK(len >= 20 && (len & 3u) == 0);
  size_t words = len / 4u;
  uint32_t magic = 0;
  memcpy(&magic, bytes, 4);
  CHECK(magic == SPV_MAGIC);
  size_t i = 5;
  while (i < words) {
    uint32_t hdr = 0;
    memcpy(&hdr, bytes + i * 4u, 4);
    uint32_t wc = hdr >> 16;
    uint32_t op = hdr & 0xFFFFu;
    CHECK(wc >= 1 && i + wc <= words);
    if (op == SPV_OP_DECORATE && wc >= 4u) {
      uint32_t dec = 0, val = 0;
      memcpy(&dec, bytes + (i + 2u) * 4u, 4);
      memcpy(&val, bytes + (i + 3u) * 4u, 4);
      if (dec == SPV_DEC_SPEC_ID && val == target_id) {
        return true;
      }
    }
    i += wc;
  }
  return false;
}

static bool spirv_has_capability(const uint8_t *bytes, size_t len, uint32_t cap) {
  size_t words = len / 4u;
  size_t i = 5;
  while (i < words) {
    uint32_t hdr = 0;
    memcpy(&hdr, bytes + i * 4u, 4);
    uint32_t wc = hdr >> 16;
    uint32_t op = hdr & 0xFFFFu;
    CHECK(wc >= 1 && i + wc <= words);
    if (op == SPV_OP_CAPABILITY && wc >= 2u) {
      uint32_t c = 0;
      memcpy(&c, bytes + (i + 1u) * 4u, 4);
      if (c == cap) return true;
    }
    i += wc;
  }
  return false;
}

/* Mock C frontend returning a copy of a preloaded .metallib to verify hub-and-spoke + free_air. */
typedef struct {
  const uint8_t *mlib;
  size_t mlib_len;
  int lower_calls;
  int free_calls;
} mock_frontend_ctx_t;

static air2_status_t mock_lower_to_air(void *user_ctx,
                                       const uint8_t *input,
                                       size_t input_len,
                                       const char *kernel_name,
                                       uint8_t **out_air,
                                       size_t *out_air_len,
                                       uint32_t *out_air_format,
                                       char *err_buf,
                                       size_t err_cap) {
  (void)input;
  (void)input_len;
  (void)kernel_name;
  mock_frontend_ctx_t *mc = (mock_frontend_ctx_t *)user_ctx;
  mc->lower_calls++;
  uint8_t *copy = (uint8_t *)malloc(mc->mlib_len);
  if (!copy) {
    snprintf(err_buf, err_cap, "OOM in mock frontend");
    return AIR2_ERR_INTERNAL;
  }
  memcpy(copy, mc->mlib, mc->mlib_len);
  *out_air = copy;
  *out_air_len = mc->mlib_len;
  *out_air_format = AIR2_INPUT_METALLIB;
  return AIR2_OK;
}

static void mock_free_air(void *user_ctx, uint8_t *air, size_t air_len) {
  (void)air_len;
  mock_frontend_ctx_t *mc = (mock_frontend_ctx_t *)user_ctx;
  mc->free_calls++;
  free(air);
}

static void write_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_le64(uint8_t *p, uint64_t v) {
  write_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
  write_le32(p + 4, (uint32_t)(v >> 32));
}

static void test_tier0_archive_extraction(void) {
  /* Build synthetic Mach-O 64 for Apple G18 with 0x40 NOP preamble + 8-byte kernel. */
  uint8_t payload[0x48];
  memset(payload, 0, sizeof(payload));
  payload[0] = 0xA3u;
  payload[1] = 0x00u;
  payload[2] = 0x01u;
  payload[3] = 0x00u;
  payload[10] = 0x08u;
  payload[11] = 0x04u;
  for (size_t k = 12; k < 0x40; k += 2) {
    payload[k] = 0x08u;
    payload[k + 1] = 0x00u;
  }
  const uint8_t body[8] = {0x00, 0xD1, 0xCA, 0xFE, 0xBA, 0xBE, 0x12, 0x34};
  memcpy(payload + 0x40, body, sizeof(body));

  const uint32_t seg_sz = 72u + 80u;
  const uint32_t text_foff = 32u + seg_sz;
  uint8_t bin[32u + 72u + 80u + sizeof(payload)];
  memset(bin, 0, sizeof(bin));

  /* Mach-O 64 header */
  write_le32(bin + 0, MACHO_64_MAGIC);
  write_le32(bin + 4, CPU_TYPE_APPLEGPU);
  write_le32(bin + 8, SUBTYPE_APPLE_G18);
  write_le32(bin + 12, 1u);         /* MH_OBJECT */
  write_le32(bin + 16, 1u);         /* ncmds */
  write_le32(bin + 20, seg_sz);     /* sizeofcmds */

  /* LC_SEGMENT_64 */
  uint8_t *seg = bin + 32;
  write_le32(seg + 0, LC_SEGMENT_64);
  write_le32(seg + 4, seg_sz);
  memcpy(seg + 8, "__TEXT", 6);
  write_le64(seg + 32, sizeof(payload));
  write_le64(seg + 40, text_foff);
  write_le64(seg + 48, sizeof(payload));
  write_le32(seg + 64, 1u);

  /* section_64 */
  uint8_t *sec = seg + 72;
  memcpy(sec + 0, "__text", 6);
  memcpy(sec + 16, "__TEXT", 6);
  write_le64(sec + 40, sizeof(payload));
  write_le32(sec + 48, text_foff);

  memcpy(bin + text_foff, payload, sizeof(payload));

  char err[256] = {0};
  air2_native_binary_t out;
  air2_status_t st =
      air2_archive_extract_native(bin, sizeof(bin), AIR2_ARCH_APPLE_G18, &out, err, sizeof(err));
  CHECK(st == AIR2_OK);
  CHECK(out.preamble_stripped == true);
  CHECK(out.arch == AIR2_ARCH_APPLE_G18);
  CHECK(out.code_len == sizeof(body));
  CHECK(memcmp(out.code, body, sizeof(body)) == 0);
  air2_binary_free(&out);
  CHECK(out.code == NULL && out.code_len == 0);

  /* Architecture mismatch must return AIR2_ERR_ARCH_MISMATCH for Tier-1 fallthrough. */
  st = air2_archive_extract_native(bin, sizeof(bin), AIR2_ARCH_APPLE_G14, &out, err, sizeof(err));
  CHECK(st == AIR2_ERR_ARCH_MISMATCH);

  /* Truncated input must return AIR2_ERR_PARSE cleanly. */
  st = air2_archive_extract_native(bin, 16, AIR2_ARCH_ANY, &out, err, sizeof(err));
  CHECK(st == AIR2_ERR_PARSE);
}

static char *alloc_non_nul_slice(const char *src, size_t len) {
  char *buf = (char *)malloc(len);
  CHECK(buf != NULL);
  memcpy(buf, src, len);
  return buf;
}

static void test_msl_bounded_slice_matching(const air2_target_caps_t *caps) {
  const char base_msl[] =
      "#include <metal_stdlib>\n"
      "using namespace metal;\n"
      "constant float FC_VAL [[function_constant(0)]];\n"
      "kernel void slice_k(device float *out [[buffer(0)]],\n"
      "                    texture2d<float, access::read_write> img [[texture(0)]],\n"
      "                    uint tid [[thread_position_in_grid]]) {\n"
      "  float4 v = img.read(uint2(tid, 0));\n"
      "  out[tid] = v.x * SCALE_VAL + FC_VAL;\n"
      "}\n";
  const size_t base_len = sizeof(base_msl) - 1u;
  char err[512] = {0};

  /* 1. Exact-size non-NUL-terminated source and macro buffers must not OOB-read. */
  {
    char *src_exact = alloc_non_nul_slice(base_msl, base_len);
    const char k1_lit[] = "SCALE_VAL";
    const char v1_lit[] = "2.5f";
    const char k2_lit[] = "LONG_BENIGN_MACRO_NAME";
    const char v2_lit[] = "float4(1.0f, 2.0f, 3.0f, 4.0f)";
    char *k1 = alloc_non_nul_slice(k1_lit, sizeof(k1_lit) - 1u);
    char *v1 = alloc_non_nul_slice(v1_lit, sizeof(v1_lit) - 1u);
    char *k2 = alloc_non_nul_slice(k2_lit, sizeof(k2_lit) - 1u);
    char *v2 = alloc_non_nul_slice(v2_lit, sizeof(v2_lit) - 1u);

    air2_metallib_index_t idx = {NULL, 0u};
    CHECK(air2_msl_inspect(src_exact, base_len, false, &idx, err, sizeof(err)) == AIR2_OK);
    CHECK(idx.count == 1u && strcmp(idx.funcs[0].name, "slice_k") == 0);
    air2_index_free(&idx);

    air2_msl_macro_t macros[2];
    macros[0].key = k1;
    macros[0].key_len = sizeof(k1_lit) - 1u;
    macros[0].val = v1;
    macros[0].val_len = sizeof(v1_lit) - 1u;
    macros[1].key = k2;
    macros[1].key_len = sizeof(k2_lit) - 1u;
    macros[1].val = v2;
    macros[1].val_len = sizeof(v2_lit) - 1u;

    air2_compile_result_t res;
    CHECK(air2_compile_msl(src_exact, base_len, macros, 2u, "slice_k", AIR2_TARGET_GLSL, caps,
                           &res, err, sizeof(err)) == AIR2_OK);
    CHECK(bytes_contain(res.data, res.data_len, "#define SCALE_VAL 2.5f"));
    CHECK(bytes_contain(res.data, res.data_len,
                        "#define LONG_BENIGN_MACRO_NAME float4(1.0f, 2.0f, 3.0f, 4.0f)"));
    CHECK(bytes_contain(res.data, res.data_len, "imageLoad(_kmtl_tex0"));
    air2_result_free(&res);

    free(src_exact);
    free(k1);
    free(v1);
    free(k2);
    free(v2);
  }

  /* 2. Forbidden extension strings placed immediately after slice len must not match. */
  {
    const char suffix_google[] = "GL_GOOGLE_include_directive";
    const size_t suffix_len = sizeof(suffix_google) - 1u;
    char *src_adj = (char *)malloc(base_len + suffix_len);
    CHECK(src_adj != NULL);
    memcpy(src_adj, base_msl, base_len);
    memcpy(src_adj + base_len, suffix_google, suffix_len);

    const char adj_k1[] = "SCALE_VALGL_GOOGLE_include_directive";
    const char adj_v1[] = "4.0fGL_ARB_shading_language_include";
    /* 1 byte short of matching forbidden tokens at the exact slice boundary. */
    const char adj_k2[] = "GL_GOOGLE_include_directive";
    const char adj_v2[] = "GL_ARB_shading_language_include";

    air2_msl_macro_t macros[2];
    macros[0].key = adj_k1;
    macros[0].key_len = 9u; /* "SCALE_VAL" */
    macros[0].val = adj_v1;
    macros[0].val_len = 4u; /* "4.0f" */
    macros[1].key = adj_k2;
    macros[1].key_len = 9u; /* "GL_GOOGLE" (missing trailing '_') */
    macros[1].val = adj_v2;
    macros[1].val_len = 30u; /* "GL_ARB_shading_language_includ" (missing trailing 'e') */

    air2_compile_result_t res;
    CHECK(air2_compile_msl(src_adj, base_len, macros, 2u, "slice_k", AIR2_TARGET_GLSL, caps, &res,
                           err, sizeof(err)) == AIR2_OK);
    CHECK(bytes_contain(res.data, res.data_len, "#define SCALE_VAL 4.0f"));
    CHECK(!bytes_contain(res.data, res.data_len, "GL_GOOGLE_"));
    CHECK(!bytes_contain(res.data, res.data_len, "GL_ARB_shading_language_include"));
    air2_result_free(&res);
    free(src_adj);
  }

  /* 3. Forbidden include extensions inside exact-size non-NUL slices must be rejected. */
  {
    const char bad_key_g[] = "GL_GOOGLE_macro";
    const char bad_key_arb[] = "GL_ARB_shading_language_include";
    const char ok_key[] = "SCALE_VAL";
    const char bad_val_g[] = "GL_GOOGLE_include_directive";
    const char bad_val_arb[] = "GL_ARB_shading_language_include";

    char *bk_g = alloc_non_nul_slice(bad_key_g, sizeof(bad_key_g) - 1u);
    char *bk_arb = alloc_non_nul_slice(bad_key_arb, sizeof(bad_key_arb) - 1u);
    char *ok_k = alloc_non_nul_slice(ok_key, sizeof(ok_key) - 1u);
    char *bv_g = alloc_non_nul_slice(bad_val_g, sizeof(bad_val_g) - 1u);
    char *bv_arb = alloc_non_nul_slice(bad_val_arb, sizeof(bad_val_arb) - 1u);

    air2_msl_macro_t bad_cases[4];
    bad_cases[0].key = bk_g;
    bad_cases[0].key_len = sizeof(bad_key_g) - 1u;
    bad_cases[0].val = NULL;
    bad_cases[0].val_len = 0u;

    bad_cases[1].key = bk_arb;
    bad_cases[1].key_len = sizeof(bad_key_arb) - 1u;
    bad_cases[1].val = NULL;
    bad_cases[1].val_len = 0u;

    bad_cases[2].key = ok_k;
    bad_cases[2].key_len = sizeof(ok_key) - 1u;
    bad_cases[2].val = bv_g;
    bad_cases[2].val_len = sizeof(bad_val_g) - 1u;

    bad_cases[3].key = ok_k;
    bad_cases[3].key_len = sizeof(ok_key) - 1u;
    bad_cases[3].val = bv_arb;
    bad_cases[3].val_len = sizeof(bad_val_arb) - 1u;

    for (size_t i = 0; i < 4u; i++) {
      air2_compile_result_t res;
      memset(err, 0, sizeof(err));
      CHECK(air2_compile_msl(base_msl, base_len, &bad_cases[i], 1u, "slice_k", AIR2_TARGET_GLSL,
                             caps, &res, err, sizeof(err)) != AIR2_OK);
      CHECK(res.data == NULL && res.data_len == 0u);
      CHECK(err[0] != '\0');
    }

    const char bad_src_g[] =
        "kernel void k(uint i [[thread_position_in_grid]]) { /* */ int GL_GOOGLE_x = 0; }";
    const char bad_src_arb[] =
        "kernel void k(uint i [[thread_position_in_grid]]) { int GL_ARB_shading_language_include = 0; }";
    char *bs_g = alloc_non_nul_slice(bad_src_g, sizeof(bad_src_g) - 1u);
    char *bs_arb = alloc_non_nul_slice(bad_src_arb, sizeof(bad_src_arb) - 1u);
    air2_compile_result_t res;
    CHECK(air2_compile_msl(bs_g, sizeof(bad_src_g) - 1u, NULL, 0u, "k", AIR2_TARGET_GLSL, caps,
                           &res, err, sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(air2_compile_msl(bs_arb, sizeof(bad_src_arb) - 1u, NULL, 0u, "k", AIR2_TARGET_GLSL, caps,
                           &res, err, sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);

    free(bk_g);
    free(bk_arb);
    free(ok_k);
    free(bv_g);
    free(bv_arb);
    free(bs_g);
    free(bs_arb);
  }
}

static char *build_repeated_wrap(const char *prefix,
                                 const char *open_tok,
                                 const char *core,
                                 const char *close_tok,
                                 const char *suffix,
                                 size_t depth,
                                 size_t *out_len) {
  size_t plen = strlen(prefix);
  size_t olen = strlen(open_tok);
  size_t clen = strlen(core);
  size_t rlen = strlen(close_tok);
  size_t slen = strlen(suffix);
  size_t total = plen + depth * olen + clen + depth * rlen + slen;
  char *buf = (char *)malloc(total + 1u);
  CHECK(buf != NULL);
  size_t pos = 0;
  memcpy(buf + pos, prefix, plen);
  pos += plen;
  for (size_t i = 0; i < depth; i++) {
    memcpy(buf + pos, open_tok, olen);
    pos += olen;
  }
  memcpy(buf + pos, core, clen);
  pos += clen;
  for (size_t i = 0; i < depth; i++) {
    memcpy(buf + pos, close_tok, rlen);
    pos += rlen;
  }
  memcpy(buf + pos, suffix, slen);
  pos += slen;
  buf[pos] = '\0';
  *out_len = total;
  return buf;
}

static void test_msl_recursion_and_nesting_limits(const air2_target_caps_t *caps) {
  char err[512] = {0};
  air2_compile_result_t res;

  /* 1. Nested saturate() exceeding direct token-rewrite recursion depth (70 > 64, <= 128 parens). */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = ",
        "saturate(", "out[i]", ")", "; }", 70u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(strstr(err, "recursion depth") != NULL);
    free(src);
  }

  /* 2. Extreme nested saturate() depth (2000) must fail closed without stack overflow. */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = ",
        "saturate(", "out[i]", ")", "; }", 2000u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');
    free(src);
  }

  /* 3. Nested atomic_fetch_add_explicit() exceeding direct recursion depth (70 > 64). */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device atomic_uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { uint v = ",
        "atomic_fetch_add_explicit(&a[0], ", "1u", ", memory_order_relaxed)", "; }", 70u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(strstr(err, "recursion depth") != NULL);
    free(src);
  }

  /* 4. Nested texture read() exceeding direct recursion depth (70 > 64, <= 128 parens). */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device uint *out [[buffer(0)]], texture1d<uint> t [[texture(0)]], uint i [[thread_position_in_grid]]) { out[i] = ",
        "t.read(", "i", ")", ".x; }", 70u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(strstr(err, "recursion depth") != NULL);
    free(src);
  }

  /* 5. Deeply nested top-level expression exceeding direct recursion depth (70 > 64). */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "const float G = ", "saturate(", "0.5f", ")",
        ";\nkernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = G; }\n",
        70u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(strstr(err, "recursion depth") != NULL);
    free(src);
  }

  /* 6. Deeply nested blocks (200 braces) must fail closed on both compile and inspect. */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) ",
        "{", "out[i] = 1.0f;", "}", "", 200u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');

    air2_metallib_index_t idx = {NULL, 0u};
    CHECK(air2_msl_inspect(src, len, false, &idx, err, sizeof(err)) != AIR2_OK);
    CHECK(idx.funcs == NULL && idx.count == 0u);
    free(src);
  }

  /* 7. Deeply nested #if preprocessor conditionals (200 levels) must fail closed. */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "", "#if 1\n",
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = 1.0f; }\n",
        "#endif\n", "", 200u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');
    free(src);
  }

  /* 8. Deeply nested macro value delimiters (200 parens, non-NUL slice) must fail closed. */
  {
    size_t mlen = 0;
    char *mval_nul = build_repeated_wrap("", "(", "1.0f", ")", "", 200u, &mlen);
    char *mval = alloc_non_nul_slice(mval_nul, mlen);
    free(mval_nul);
    const char simple_msl[] =
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = DEEP_M; }";
    air2_msl_macro_t macro = {"DEEP_M", 6u, mval, mlen};
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(simple_msl, sizeof(simple_msl) - 1u, &macro, 1u, "k", AIR2_TARGET_GLSL,
                           caps, &res, err, sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');
    free(mval);
  }

  /* 9. Nested simd_vote::vote_t() exceeding direct recursion depth (70 > 64) must fail closed. */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = ",
        "simd_vote::vote_t(", "simd_ballot(true)", ")", "; }", 70u, &len);
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(strstr(err, "recursion depth") != NULL);
    free(src);
  }

  /* 10. Cyclic struct in threadgroup layout and overflowing function_constant index must fail closed. */
  {
    const char cyclic_msl[] =
        "struct LoopNode { LoopNode next; };\n"
        "kernel void k(device float *out [[buffer(0)]],\n"
        "              threadgroup LoopNode *tg [[threadgroup(0)]],\n"
        "              uint i [[thread_position_in_grid]]) {\n"
        "  out[i] = float(i);\n"
        "}\n";
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(cyclic_msl, sizeof(cyclic_msl) - 1u, NULL, 0u, "k", AIR2_TARGET_GLSL,
                           caps, &res, err, sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');

    const char ovf_fc_msl[] =
        "constant float FC [[function_constant(99999999999999999999999999999)]];\n"
        "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = FC; }\n";
    memset(err, 0, sizeof(err));
    CHECK(air2_compile_msl(ovf_fc_msl, sizeof(ovf_fc_msl) - 1u, NULL, 0u, "k", AIR2_TARGET_GLSL,
                           caps, &res, err, sizeof(err)) != AIR2_OK);
    CHECK(res.data == NULL && res.data_len == 0u);
    CHECK(err[0] != '\0');
  }

  /* 11. Moderate nesting within limits must continue to translate cleanly. */
  {
    size_t len = 0;
    char *src = build_repeated_wrap(
        "#if 1\n#if 1\nkernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { { out[i] = ",
        "saturate(", "out[i]", ")", "; } }\n#endif\n#endif\n", 16u, &len);
    CHECK(air2_compile_msl(src, len, NULL, 0u, "k", AIR2_TARGET_GLSL, caps, &res, err,
                           sizeof(err)) == AIR2_OK);
    CHECK(bytes_contain(res.data, res.data_len, "clamp(("));
    air2_result_free(&res);
    free(src);
  }
}

/* Verify libair2.a exports zero unprefixed msl_* symbols by defining colliding externs here. */
void msl_free(void *ptr);
size_t msl_extract_kernel_names(const char *src, size_t src_len, char *out_buf, size_t out_cap);
void msl_free(void *ptr) { (void)ptr; }
size_t msl_extract_kernel_names(const char *src, size_t src_len, char *out_buf, size_t out_cap) {
  (void)src;
  (void)src_len;
  (void)out_buf;
  (void)out_cap;
  return 0;
}

int main(int argc, char **argv) {
  msl_free(NULL);
  CHECK(msl_extract_kernel_names("", 0, NULL, 0) == 0);
  const char *mlib_path =
      (argc > 1) ? argv[1] : "crates/air2-naga/tests/fixtures/real_apple_kernels.metallib";
  const char *coop_bc_path = (argc > 2) ? argv[2] : NULL;

  CHECK(air2_abi_version() == AIR2_ABI_VERSION);

  /* 1. Inspect real Apple .metallib */
  size_t mlib_len = 0;
  uint8_t *mlib = read_file_all(mlib_path, &mlib_len);
  CHECK(mlib != NULL);

  char err[512] = {0};
  air2_metallib_index_t idx = {NULL, 0u};
  CHECK(air2_metallib_inspect(mlib, mlib_len, &idx, err, sizeof(err)) == AIR2_OK);
  CHECK(idx.count == 6);
  air2_index_free(&idx);
  CHECK(idx.funcs == NULL && idx.count == 0);

  /* 2. Compile SPIR-V under VulkanGeneric (SpecId 65536) and HikariG18 (SpecId 1000) */
  air2_target_caps_t vk_caps;
  CHECK(air2_caps_init_preset(&vk_caps, AIR2_PROFILE_VULKAN_GENERIC) == AIR2_OK);
  CHECK(vk_caps.struct_size == sizeof(air2_target_caps_t));
  CHECK(vk_caps.local_size_spec_id_base == AIR2_LOCAL_SIZE_ID_BASE);

  air2_compile_result_t spv_vk;
  CHECK(air2_compile_metallib_spirv(mlib, mlib_len, "vec_add", &vk_caps, &spv_vk, err,
                                    sizeof(err)) == AIR2_OK);
  CHECK(spv_vk.target_format == AIR2_TARGET_SPIRV);
  CHECK(spv_vk.binding_mask == 0xFu);
  CHECK(spirv_has_spec_id(spv_vk.data, spv_vk.data_len, AIR2_LOCAL_SIZE_ID_BASE));
  {
    air2_graphics_info_t ginfo;
    memset(&ginfo, 0, sizeof(ginfo));
    CHECK(air2_result_get_graphics_info(&spv_vk, &ginfo) == AIR2_OK);
    CHECK(ginfo.struct_size == sizeof(air2_graphics_info_t));
    CHECK(ginfo.num_tg_slots == 0u && ginfo.tg_slot_mask == 0u);

    size_t tg_count = 99u;
    CHECK(air2_result_get_tg_slots(&spv_vk, NULL, 0u, &tg_count) == AIR2_OK);
    CHECK(tg_count == 0u);

    size_t inspect_count = 99u;
    CHECK(air2_inspect_tg_slots(mlib, mlib_len, AIR2_INPUT_METALLIB, "vec_add", &vk_caps, NULL, 0u,
                                &inspect_count, err, sizeof(err)) == AIR2_OK);
    CHECK(inspect_count == 0u);
    CHECK(air2_inspect_tg_slots(mlib, mlib_len, AIR2_INPUT_METALLIB, "vec_add", &vk_caps, NULL, 1u,
                                &inspect_count, err, sizeof(err)) == AIR2_ERR_INVALID_ARG);
    CHECK(air2_inspect_tg_slots(mlib, mlib_len, AIR2_INPUT_MSL_SOURCE, "vec_add", &vk_caps, NULL,
                                0u, &inspect_count, err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
  }
  air2_result_free(&spv_vk);
  {
    size_t stale_count = 0u;
    CHECK(air2_result_get_tg_slots(&spv_vk, NULL, 0u, &stale_count) == AIR2_ERR_NOT_FOUND);
  }

  air2_target_caps_t g18_caps;
  CHECK(air2_caps_init_preset(&g18_caps, AIR2_PROFILE_HIKARI_G18) == AIR2_OK);
  CHECK(g18_caps.local_size_spec_id_base == AIR2_G18_LOCAL_SIZE_ID);

  air2_compile_result_t spv_g18;
  CHECK(air2_compile_metallib_spirv(mlib, mlib_len, "matmul_tiled", &g18_caps, &spv_g18, err,
                                    sizeof(err)) == AIR2_OK);
  CHECK(spirv_has_spec_id(spv_g18.data, spv_g18.data_len, AIR2_G18_LOCAL_SIZE_ID));
  air2_result_free(&spv_g18);

  /* 3. Compile WGSL from .metallib */
  air2_target_caps_t webgpu_caps;
  CHECK(air2_caps_init_preset(&webgpu_caps, AIR2_PROFILE_WEBGPU) == AIR2_OK);
  air2_compile_result_t wgsl_res;
  CHECK(air2_compile_metallib_wgsl(mlib, mlib_len, "vec_add", &webgpu_caps, &wgsl_res, err,
                                   sizeof(err)) == AIR2_OK);
  CHECK(wgsl_res.target_format == AIR2_TARGET_WGSL);
  CHECK(wgsl_res.data != NULL && wgsl_res.data_len > 32);
  CHECK(bytes_contain(wgsl_res.data, wgsl_res.data_len, "@compute"));
  air2_result_free(&wgsl_res);

  /* 4. Reject bad struct_size and truncated/invalid inputs cleanly */
  air2_target_caps_t bad_caps = vk_caps;
  bad_caps.struct_size = 8u;
  air2_compile_result_t bad_res;
  CHECK(air2_compile_metallib_spirv(mlib, mlib_len, "vec_add", &bad_caps, &bad_res, err,
                                    sizeof(err)) == AIR2_ERR_INVALID_ARG);
  air2_target_caps_t bad_imm = vk_caps;
  bad_imm.max_immediate_bytes = AIR2_MAX_IMMEDIATE_BYTES + 4u;
  CHECK(air2_compile_metallib_spirv(mlib, mlib_len, "vec_add", &bad_imm, &bad_res, err,
                                    sizeof(err)) == AIR2_ERR_INVALID_ARG);
  CHECK(air2_compile_metallib_spirv(mlib, 16, "vec_add", &vk_caps, &bad_res, err, sizeof(err)) ==
            AIR2_ERR_COMPILE ||
        air2_compile_metallib_spirv(mlib, 16, "vec_add", &vk_caps, &bad_res, err, sizeof(err)) ==
            AIR2_ERR_PARSE);
  CHECK(air2_compile_bitcode_wgsl((const uint8_t *)"NOPE", 4, "k", &webgpu_caps, &bad_res, err,
                                  sizeof(err)) == AIR2_ERR_PARSE);

  /* 5. Optional coop-matrix bitcode test (ON vs OFF) when path passed as argv[2] */
  if (coop_bc_path) {
    size_t bc_len = 0;
    uint8_t *bc = read_file_all(coop_bc_path, &bc_len);
    CHECK(bc != NULL);

    air2_target_caps_t cm_on = g18_caps;
    cm_on.has_coop_matrix_fp16_8x8 = true;
    air2_compile_result_t r_on;
    CHECK(air2_compile_bitcode_spirv(bc, bc_len, "gemm_fp16_8x8", &cm_on, &r_on, err,
                                     sizeof(err)) == AIR2_OK);
    CHECK(spirv_has_capability(r_on.data, r_on.data_len, SPV_CAP_COOP_MAT));
    CHECK(spirv_has_spec_id(r_on.data, r_on.data_len, AIR2_G18_LOCAL_SIZE_ID));
    air2_result_free(&r_on);

    air2_target_caps_t cm_off = vk_caps;
    cm_off.has_coop_matrix_fp16_8x8 = false;
    air2_compile_result_t r_off;
    CHECK(air2_compile_bitcode_spirv(bc, bc_len, "gemm_fp16_8x8", &cm_off, &r_off, err,
                                     sizeof(err)) == AIR2_OK);
    CHECK(!spirv_has_capability(r_off.data, r_off.data_len, SPV_CAP_COOP_MAT));
    CHECK(spirv_has_spec_id(r_off.data, r_off.data_len, AIR2_LOCAL_SIZE_ID_BASE));
    air2_result_free(&r_off);
    free(bc);
  }

  /* 6. Tier-0 MTLBinaryArchive Mach-O extraction tests */
  test_tier0_archive_extraction();

  /* 6b. Bounded MSL slice matching and recursion/nesting limit regression tests */
  test_msl_bounded_slice_matching(&vk_caps);
  test_msl_recursion_and_nesting_limits(&vk_caps);

  /* 7. Hub-and-spoke air2_context_t + target probe + built-in MSL + pluggable air2_frontend_t */
  {
    const uint32_t expected_air_targets = AIR2_TARGET_BIT_SPIRV | AIR2_TARGET_BIT_WGSL |
                                          AIR2_TARGET_BIT_AIRN | AIR2_TARGET_BIT_SPIRV_BDA;
    CHECK(air2_supported_targets(AIR2_INPUT_METALLIB) == expected_air_targets);
    CHECK(air2_supported_targets(AIR2_INPUT_AIR_BITCODE) == expected_air_targets);
    CHECK((air2_supported_targets(AIR2_INPUT_MSL_SOURCE) & AIR2_TARGET_BIT_GLSL) != 0u);
    CHECK((air2_supported_targets(AIR2_INPUT_MSL_SOURCE) &
           (AIR2_TARGET_BIT_AIRN | AIR2_TARGET_BIT_SPIRV_BDA | AIR2_TARGET_BIT_WGSL)) == 0u);
    CHECK(air2_supported_targets(AIR2_INPUT_CUDA_PTX) == 0u);
    CHECK(air2_supported_targets(0u) == 0u);

    CHECK(air2_context_supports_target(NULL, AIR2_INPUT_METALLIB, AIR2_TARGET_AIRN));
    CHECK(air2_context_supports_target(NULL, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA));
    CHECK(!air2_context_supports_target(NULL, AIR2_INPUT_METALLIB, AIR2_TARGET_GLSL));
    CHECK(!air2_context_supports_target(NULL, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_AIRN));
    CHECK(!air2_context_supports_target(NULL, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_SPIRV_BDA));
    CHECK(air2_context_supports_target(NULL, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_GLSL));
  }

  air2_context_t *ctx = air2_context_create();
  CHECK(ctx != NULL);
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_METALLIB, AIR2_TARGET_AIRN));
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA));
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_AIR_BITCODE, AIR2_TARGET_AIRN));
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_AIR_BITCODE, AIR2_TARGET_SPIRV_BDA));
  CHECK(!air2_context_supports_target(ctx, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_AIRN));
  CHECK(!air2_context_supports_target(ctx, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_SPIRV_BDA));
  CHECK(!air2_context_supports_target(ctx, AIR2_INPUT_CUDA_PTX, AIR2_TARGET_AIRN));

  /* Unregistered foreign format -> AIR2_ERR_NO_FRONTEND */
  const uint8_t fake_src[] = ".version 8.0\n.entry vec_add() {}";
  air2_compile_result_t ctx_res;
  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, AIR2_INPUT_CUDA_PTX,
                             AIR2_TARGET_SPIRV, "vec_add", &vk_caps, &ctx_res, err,
                             sizeof(err)) == AIR2_ERR_NO_FRONTEND);

  /* Built-in MSL frontend: inspect + dynamic 16 KiB (V3D) vs 32 KiB (G18, SpecId 1000) GLSL */
  const char msl_src[] =
      "#include <metal_stdlib>\n"
      "using namespace metal;\n"
      "kernel void tg_copy(device float4 *out [[buffer(0)]],\n"
      "                    threadgroup float4 *smem [[threadgroup(0)]],\n"
      "                    uint tid [[thread_index_in_threadgroup]]) {\n"
      "  smem[tid] = float4(float(tid)) * SCALE_C;\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  out[tid] = smem[tid];\n"
      "}\n";
  air2_metallib_index_t msl_idx = {NULL, 0u};
  CHECK(air2_msl_inspect(msl_src, sizeof(msl_src) - 1, false, &msl_idx, err, sizeof(err)) ==
        AIR2_OK);
  CHECK(msl_idx.count == 1 && strcmp(msl_idx.funcs[0].name, "tg_copy") == 0 &&
        msl_idx.funcs[0].fn_type == AIR2_FN_COMPUTE);
  air2_index_free(&msl_idx);

  air2_target_caps_t v3d_caps;
  CHECK(air2_caps_init_preset(&v3d_caps, AIR2_PROFILE_BROADCOM_V3D) == AIR2_OK);
  air2_msl_macro_t msl_macro = {"SCALE_C", 7, "3.0f", 4};
  air2_compile_result_t msl_v3d;
  CHECK(air2_compile_msl(msl_src, sizeof(msl_src) - 1, &msl_macro, 1, "tg_copy", AIR2_TARGET_GLSL,
                         &v3d_caps, &msl_v3d, err, sizeof(err)) == AIR2_OK);
  CHECK(msl_v3d.target_format == AIR2_TARGET_GLSL && msl_v3d.binding_mask == 1u);
  char *v3d_text = (char *)malloc(msl_v3d.data_len + 1u);
  CHECK(v3d_text != NULL);
  memcpy(v3d_text, msl_v3d.data, msl_v3d.data_len);
  v3d_text[msl_v3d.data_len] = '\0';
  CHECK(strstr(v3d_text, "shared vec4 _kmtl_tg0[1024];") != NULL);
  CHECK(strstr(v3d_text, "local_size_x_id = 65536") != NULL);
  CHECK(strstr(v3d_text, "#define SCALE_C 3.0f") != NULL);
  free(v3d_text);
  {
    air2_graphics_info_t tg_ginfo;
    memset(&tg_ginfo, 0, sizeof(tg_ginfo));
    CHECK(air2_result_get_graphics_info(&msl_v3d, &tg_ginfo) == AIR2_OK);
    CHECK(tg_ginfo.num_tg_slots == 1u && tg_ginfo.tg_slot_mask == 1u);
    air2_tg_slot_info_t tg_slots[4];
    size_t n_tg = 0u;
    CHECK(air2_result_get_tg_slots(&msl_v3d, tg_slots, 4u, &n_tg) == AIR2_OK);
    CHECK(n_tg == 1u && tg_slots[0].slot == 0u && tg_slots[0].elem_size == 16u &&
          tg_slots[0].alloc_bytes == 16384u);
  }
  air2_result_free(&msl_v3d);

  /* Context compile AIR2_INPUT_MSL_SOURCE -> AIR2_TARGET_GLSL under 32 KiB / SpecId 1000 profile */
  CHECK(air2_context_compile(ctx, (const uint8_t *)msl_src, sizeof(msl_src) - 1,
                             AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_GLSL, "tg_copy", &g18_caps,
                             &ctx_res, err, sizeof(err)) == AIR2_OK);
  char *g18_text = (char *)malloc(ctx_res.data_len + 1u);
  CHECK(g18_text != NULL);
  memcpy(g18_text, ctx_res.data, ctx_res.data_len);
  g18_text[ctx_res.data_len] = '\0';
  CHECK(strstr(g18_text, "shared vec4 _kmtl_tg0[2048];") != NULL);
  CHECK(strstr(g18_text, "local_size_x_id = 1000, local_size_y_id = 1001, local_size_z_id = 1002") != NULL);
  free(g18_text);
  {
    air2_tg_slot_info_t tg_slots[4];
    size_t n_tg = 0u;
    CHECK(air2_result_get_tg_slots(&ctx_res, tg_slots, 4u, &n_tg) == AIR2_OK);
    CHECK(n_tg == 1u && tg_slots[0].slot == 0u && tg_slots[0].elem_size == 16u &&
          tg_slots[0].alloc_bytes == 32768u);
  }
  air2_result_free(&ctx_res);

  /* Raw MSL routed to AIRN / SPIRV_BDA must fail closed with AIR2_ERR_UNSUPPORTED */
  memset(&ctx_res, 0, sizeof(ctx_res));
  CHECK(air2_compile_msl(msl_src, sizeof(msl_src) - 1, NULL, 0, "tg_copy", AIR2_TARGET_AIRN,
                         &vk_caps, &ctx_res, err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
  CHECK(ctx_res.data == NULL && ctx_res.data_len == 0);
  CHECK(air2_compile_msl(msl_src, sizeof(msl_src) - 1, NULL, 0, "tg_copy", AIR2_TARGET_SPIRV_BDA,
                         &vk_caps, &ctx_res, err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
  CHECK(ctx_res.data == NULL && ctx_res.data_len == 0);
  CHECK(air2_context_compile(ctx, (const uint8_t *)msl_src, sizeof(msl_src) - 1,
                             AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_AIRN, "tg_copy", &vk_caps, &ctx_res,
                             err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
  CHECK(ctx_res.data == NULL && ctx_res.data_len == 0);
  CHECK(air2_context_compile(ctx, (const uint8_t *)msl_src, sizeof(msl_src) - 1,
                             AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_SPIRV_BDA, "tg_copy", &vk_caps,
                             &ctx_res, err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
  CHECK(ctx_res.data == NULL && ctx_res.data_len == 0);

  /* SPIRV_BDA without shaderInt64 (Broadcom V3D preset) must fail closed with AIR2_ERR_UNSUPPORTED */
  CHECK(air2_context_compile(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                             "vec_add", &v3d_caps, &ctx_res, err, sizeof(err)) ==
        AIR2_ERR_UNSUPPORTED);
  CHECK(ctx_res.data == NULL && ctx_res.data_len == 0);

  /* Compile ALL 6 real Apple .metallib kernels to BOTH AIR2_TARGET_AIRN and AIR2_TARGET_SPIRV_BDA */
  {
    air2_metallib_index_t all_idx = {NULL, 0u};
    air2_status_t st = air2_metallib_inspect(mlib, mlib_len, &all_idx, err, sizeof(err));
    CHECK(st == AIR2_OK);
    CHECK(all_idx.count == 6u);
    for (size_t k = 0; k < all_idx.count; k++) {
      const char *kname = all_idx.funcs[k].name;
      CHECK(kname != NULL && all_idx.funcs[k].fn_type == AIR2_FN_COMPUTE);

      /* Target 4: AIR2_TARGET_AIRN */
      st = air2_context_compile(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_AIRN, kname,
                                &vk_caps, &ctx_res, err, sizeof(err));
      CHECK(st == AIR2_OK);
      CHECK(ctx_res.target_format == AIR2_TARGET_AIRN);
      CHECK(ctx_res.data != NULL && ctx_res.data_len >= 64u && (ctx_res.data_len & 3u) == 0u);
      CHECK(ctx_res.entry_point != NULL && strcmp(ctx_res.entry_point, kname) == 0);
      {
        uint32_t w0 = 0, w1 = 0;
        memcpy(&w0, ctx_res.data, 4);
        memcpy(&w1, ctx_res.data + 4, 4);
        CHECK(w0 == AIR2_AIRN_MAGIC && w1 == AIR2_AIRN_SPV_COMPAT_VERSION);
        air2_graphics_info_t ginfo;
        memset(&ginfo, 0, sizeof(ginfo));
        CHECK(air2_result_get_graphics_info(&ctx_res, &ginfo) == AIR2_OK);
        CHECK(ginfo.fn_type == AIR2_FN_COMPUTE);
        size_t n_tg = 99u;
        CHECK(air2_result_get_tg_slots(&ctx_res, NULL, 0u, &n_tg) == AIR2_OK);
        CHECK(n_tg == ginfo.num_tg_slots);
      }
      air2_result_free(&ctx_res);

      /* Target 5: AIR2_TARGET_SPIRV_BDA under both VulkanGeneric (65536) and HikariG18 (1000) */
      st = air2_context_compile(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                                kname, &vk_caps, &ctx_res, err, sizeof(err));
      CHECK(st == AIR2_OK);
      CHECK(ctx_res.target_format == AIR2_TARGET_SPIRV_BDA);
      CHECK(ctx_res.entry_point != NULL && strcmp(ctx_res.entry_point, kname) == 0);
      CHECK(spirv_has_capability(ctx_res.data, ctx_res.data_len, SPV_CAP_PHYS_BUF));
      CHECK(spirv_has_spec_id(ctx_res.data, ctx_res.data_len, AIR2_LOCAL_SIZE_ID_BASE));
      {
        air2_graphics_info_t ginfo;
        memset(&ginfo, 0, sizeof(ginfo));
        CHECK(air2_result_get_graphics_info(&ctx_res, &ginfo) == AIR2_OK);
        CHECK(ginfo.fn_type == AIR2_FN_COMPUTE);
        size_t n_tg = 99u;
        CHECK(air2_result_get_tg_slots(&ctx_res, NULL, 0u, &n_tg) == AIR2_OK);
        CHECK(n_tg == ginfo.num_tg_slots);
      }
      air2_result_free(&ctx_res);

      st = air2_context_compile(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                                kname, &g18_caps, &ctx_res, err, sizeof(err));
      CHECK(st == AIR2_OK);
      CHECK(ctx_res.target_format == AIR2_TARGET_SPIRV_BDA);
      CHECK(spirv_has_capability(ctx_res.data, ctx_res.data_len, SPV_CAP_PHYS_BUF));
      CHECK(spirv_has_spec_id(ctx_res.data, ctx_res.data_len, AIR2_G18_LOCAL_SIZE_ID));
      air2_result_free(&ctx_res);
    }
    air2_index_free(&all_idx);
  }

  /* Register mock custom frontend -> compile to SPIR-V, WGSL, AIRN, SPIRV_BDA; verify free_air */
  mock_frontend_ctx_t mctx = {mlib, mlib_len, 0, 0};
  const uint32_t custom_fmt = AIR2_INPUT_CUSTOM_BASE + 7u;
  CHECK(!air2_context_supports_target(ctx, custom_fmt, AIR2_TARGET_AIRN));
  air2_frontend_t fe;
  memset(&fe, 0, sizeof(fe));
  fe.struct_size = sizeof(air2_frontend_t);
  fe.abi_version = AIR2_ABI_VERSION;
  fe.name = "mock-c-frontend";
  fe.input_format = custom_fmt;
  fe.lower_to_air = mock_lower_to_air;
  fe.free_air = mock_free_air;
  fe.user_ctx = &mctx;
  CHECK(air2_context_register_frontend(ctx, &fe) == AIR2_OK);
  CHECK(air2_context_supports_target(ctx, custom_fmt, AIR2_TARGET_AIRN));
  CHECK(air2_context_supports_target(ctx, custom_fmt, AIR2_TARGET_SPIRV_BDA));
  CHECK(!air2_context_supports_target(ctx, custom_fmt, AIR2_TARGET_GLSL));

  /* One-shot custom -> SPIR-V */
  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, custom_fmt, AIR2_TARGET_SPIRV,
                             "vec_add", &g18_caps, &ctx_res, err, sizeof(err)) == AIR2_OK);
  CHECK(spirv_has_spec_id(ctx_res.data, ctx_res.data_len, AIR2_G18_LOCAL_SIZE_ID));
  {
    air2_graphics_info_t cginfo;
    memset(&cginfo, 0, sizeof(cginfo));
    CHECK(air2_result_get_graphics_info(&ctx_res, &cginfo) == AIR2_OK);
    size_t cn_tg = 99u;
    CHECK(air2_result_get_tg_slots(&ctx_res, NULL, 0u, &cn_tg) == AIR2_OK);
    CHECK(cn_tg == 0u);
  }
  air2_result_free(&ctx_res);
  CHECK(mctx.lower_calls == 1 && mctx.free_calls == 1);

  /* One-shot custom -> WGSL */
  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, custom_fmt, AIR2_TARGET_WGSL,
                             "vec_add", &webgpu_caps, &ctx_res, err, sizeof(err)) == AIR2_OK);
  CHECK(ctx_res.data_len > 32);
  air2_result_free(&ctx_res);
  CHECK(mctx.lower_calls == 2 && mctx.free_calls == 2);

  /* One-shot custom -> AIRN & SPIRV_BDA */
  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, custom_fmt, AIR2_TARGET_AIRN,
                             "vec_add", &vk_caps, &ctx_res, err, sizeof(err)) == AIR2_OK);
  CHECK(ctx_res.target_format == AIR2_TARGET_AIRN && ctx_res.data_len >= 64u);
  air2_result_free(&ctx_res);
  CHECK(mctx.lower_calls == 3 && mctx.free_calls == 3);

  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, custom_fmt,
                             AIR2_TARGET_SPIRV_BDA, "vec_add", &vk_caps, &ctx_res, err,
                             sizeof(err)) == AIR2_OK);
  CHECK(ctx_res.target_format == AIR2_TARGET_SPIRV_BDA &&
        spirv_has_capability(ctx_res.data, ctx_res.data_len, SPV_CAP_PHYS_BUF));
  air2_result_free(&ctx_res);
  CHECK(mctx.lower_calls == 4 && mctx.free_calls == 4);

  /* Backend error still invokes free_air cleanly (missing kernel name) */
  CHECK(air2_context_compile(ctx, fake_src, sizeof(fake_src) - 1, custom_fmt, AIR2_TARGET_SPIRV,
                             "does_not_exist", &vk_caps, &ctx_res, err, sizeof(err)) != AIR2_OK);
  CHECK(mctx.lower_calls == 5 && mctx.free_calls == 5);

  /* Custom frontend override on AIR2_INPUT_MSL_SOURCE takes priority over built-in MSL frontend */
  fe.input_format = AIR2_INPUT_MSL_SOURCE;
  fe.name = "custom-msl-air-override";
  CHECK(air2_context_register_frontend(ctx, &fe) == AIR2_OK);
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_AIRN));
  CHECK(air2_context_supports_target(ctx, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_SPIRV_BDA));
  CHECK(!air2_context_supports_target(ctx, AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_GLSL));
  CHECK(air2_context_compile(ctx, (const uint8_t *)msl_src, sizeof(msl_src) - 1,
                             AIR2_INPUT_MSL_SOURCE, AIR2_TARGET_WGSL, "vec_add", &webgpu_caps,
                             &ctx_res, err, sizeof(err)) == AIR2_OK);
  CHECK(ctx_res.target_format == AIR2_TARGET_WGSL && ctx_res.data_len > 32);
  air2_result_free(&ctx_res);
  CHECK(mctx.lower_calls == 6 && mctx.free_calls == 6);

  /* Function constant specialization via air2_compile_with_fc (NULL ctx + live ctx). */
  {
    air2_func_const_t fcs[2];
    fcs[0].index = 0u;
    fcs[0].type = AIR2_FC_TYPE_BOOL;
    fcs[0].value_bits = 1u;
    fcs[1].index = 1u;
    fcs[1].type = AIR2_FC_TYPE_F32;
    uint32_t f32_bits = 0x40200000u; /* 2.5f */
    fcs[1].value_bits = f32_bits;

    air2_compile_result_t fc_res;
    CHECK(air2_compile_with_fc(NULL, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                               "saxpy_fc", fcs, 2u, &vk_caps, &fc_res, err, sizeof(err)) ==
          AIR2_OK);
    CHECK(fc_res.target_format == AIR2_TARGET_SPIRV_BDA && fc_res.data_len >= 20u);
    air2_result_free(&fc_res);

    /* AIR2_TARGET_SPIRV via air2-naga must specialize function constants instead of zero-folding. */
    air2_func_const_t fcs_false[2];
    fcs_false[0].index = 0u;
    fcs_false[0].type = AIR2_FC_TYPE_BOOL;
    fcs_false[0].value_bits = 0u;
    fcs_false[1].index = 1u;
    fcs_false[1].type = AIR2_FC_TYPE_F32;
    fcs_false[1].value_bits = 0x3F800000u; /* 1.0f */
    air2_compile_result_t spv_fc_true, spv_fc_false;
    CHECK(air2_compile_with_fc(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV,
                               "saxpy_fc", fcs, 2u, &vk_caps, &spv_fc_true, err, sizeof(err)) ==
          AIR2_OK);
    CHECK(air2_compile_with_fc(ctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV,
                               "saxpy_fc", fcs_false, 2u, &vk_caps, &spv_fc_false, err,
                               sizeof(err)) == AIR2_OK);
    CHECK(spv_fc_true.target_format == AIR2_TARGET_SPIRV && spv_fc_true.data_len >= 20u);
    CHECK(spv_fc_false.target_format == AIR2_TARGET_SPIRV && spv_fc_false.data_len >= 20u);
    CHECK(spv_fc_true.data_len != spv_fc_false.data_len ||
          memcmp(spv_fc_true.data, spv_fc_false.data, spv_fc_true.data_len) != 0);
    air2_result_free(&spv_fc_true);
    air2_result_free(&spv_fc_false);

    /* Reject null fc with non-zero count and invalid fc type. */
    CHECK(air2_compile_with_fc(NULL, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                               "saxpy_fc", NULL, 1u, &vk_caps, &fc_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);
    air2_func_const_t bad_fc = {0u, 99u, 0u};
    CHECK(air2_compile_with_fc(NULL, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                               "saxpy_fc", &bad_fc, 1u, &vk_caps, &fc_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);
  }

  /* GPU driver quirk resolution, caps application, and typed refusal inspection. */
  {
    const char dev_mali[] = "Mali-G720-Immortalis MC10";
    const char ver_mali[] = "r53p0";
    air2_gpu_device_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(air2_gpu_device_desc_t);
    desc.abi_version = AIR2_ABI_VERSION;
    desc.vendor_id = 0x13B5u;
    desc.driver_id = AIR2_DRIVER_ID_ARM_PROPRIETARY;
    desc.has_driver_version = false;
    desc.device_name = dev_mali;
    desc.device_name_len = sizeof(dev_mali) - 1u;
    desc.driver_version_str = ver_mali;
    desc.driver_version_str_len = sizeof(ver_mali) - 1u;

    air2_gpu_quirk_result_t qres;
    memset(&qres, 0, sizeof(qres));
    CHECK(air2_resolve_gpu_quirks(&desc, &qres, err, sizeof(err)) == AIR2_OK);
    CHECK(qres.resolved_vendor == AIR2_GPU_VENDOR_ARM);
    CHECK((qres.quirk_flags & AIR2_QUIRK_AVOID_LOGICAL_NOT_EQUAL) != 0ULL);
    CHECK((qres.quirk_flags & AIR2_QUIRK_ENABLE_HW_ASTC) != 0ULL);
    CHECK(qres.recommended_subgroup_size == 16u);

    air2_target_caps_t patched_caps = vk_caps;
    CHECK(air2_caps_apply_gpu_quirks(&patched_caps, qres.quirk_flags) == AIR2_OK);
    CHECK(!patched_caps.has_clip_distance);
    CHECK(patched_caps.subgroup_size == 16u);
    CHECK((((uint64_t)patched_caps.quirk_flags_hi << 32) | (uint64_t)patched_caps.quirk_flags_lo) ==
          qres.quirk_flags);

    /* Trigger a real typed refusal across C ABI: workgroup invocation cap 256 vs 512 WGSL size. */
    air2_target_caps_t capped_wgsl_caps;
    CHECK(air2_caps_init_preset(&capped_wgsl_caps, AIR2_PROFILE_WEBGPU) == AIR2_OK);
    CHECK(air2_caps_apply_gpu_quirks(&capped_wgsl_caps, AIR2_QUIRK_CAP_WORKGROUP_INVOCATIONS_256) ==
          AIR2_OK);
    capped_wgsl_caps.wgsl_workgroup_size[0] = 512u;
    capped_wgsl_caps.wgsl_workgroup_size[1] = 1u;
    capped_wgsl_caps.wgsl_workgroup_size[2] = 1u;
    air2_compile_result_t refused_res;
    memset(&refused_res, 0, sizeof(refused_res));
    CHECK(air2_compile_metallib_wgsl(mlib, mlib_len, "vec_add", &capped_wgsl_caps, &refused_res,
                                     err, sizeof(err)) == AIR2_ERR_UNSUPPORTED);
    air2_refusal_info_t rinfo;
    memset(&rinfo, 0, sizeof(rinfo));
    CHECK(air2_last_refusal_info(&rinfo) == AIR2_OK);
    CHECK(rinfo.code == AIR2_REFUSAL_WORKGROUP_LIMIT_EXCEEDED);
    CHECK(rinfo.capability[0] != '\0');
    CHECK(strcmp(rinfo.shader_name, "vec_add") == 0);
    CHECK(rinfo.detail[0] != '\0');

    /* Subsequent non-refusal API call clears thread-local refusal state. */
    CHECK(air2_supported_targets(AIR2_INPUT_METALLIB) != 0u);
    memset(&rinfo, 0, sizeof(rinfo));
    CHECK(air2_last_refusal_info(&rinfo) == AIR2_OK);
    CHECK(rinfo.code == AIR2_REFUSAL_NONE);

    /* Invalid version string rejected cleanly. */
    desc.driver_version_str = "bad-ver";
    desc.driver_version_str_len = 7u;
    CHECK(air2_resolve_gpu_quirks(&desc, &qres, err, sizeof(err)) == AIR2_ERR_INVALID_ARG);

    /* Last refusal info remains AIR2_REFUSAL_NONE after non-refusal invalid-arg error. */
    memset(&rinfo, 0, sizeof(rinfo));
    CHECK(air2_last_refusal_info(&rinfo) == AIR2_OK);
    CHECK(rinfo.code == AIR2_REFUSAL_NONE);
  }

  /* Persistent compilation cache C99 ABI: Off / ReadWrite / ReadOnly / context integration. */
  {
    _Static_assert(sizeof(air2_cache_stats_t) == 80u, "air2_cache_stats_t size mismatch");
#if defined(__LP64__) || defined(_WIN64)
    _Static_assert(sizeof(air2_cache_config_t) == 56u, "air2_cache_config_t size mismatch");
    _Static_assert(sizeof(air2_cache_key_desc_t) == 152u, "air2_cache_key_desc_t size mismatch");
#endif

    air2_cache_config_t off_cfg;
    CHECK(air2_cache_config_init(&off_cfg, AIR2_CACHE_MODE_OFF,
                                 "/tmp/air2-capi-off-must-not-exist-99999") == AIR2_OK);
    CHECK(off_cfg.fsync_writes == false);
    CHECK(off_cfg.touch_interval_secs == 3600u);
    air2_cache_t *off_cache = NULL;
    CHECK(air2_cache_open(&off_cfg, &off_cache, err, sizeof(err)) == AIR2_OK);
    CHECK(off_cache != NULL);

    air2_cache_key_desc_t kdesc;
    memset(&kdesc, 0, sizeof(kdesc));
    kdesc.struct_size = (uint32_t)sizeof(kdesc);
    kdesc.abi_version = AIR2_ABI_VERSION;
    kdesc.input_format = AIR2_INPUT_METALLIB;
    kdesc.target_format = AIR2_TARGET_SPIRV;
    kdesc.input = mlib;
    kdesc.input_len = mlib_len;
    kdesc.entry_point = "vec_add";
    kdesc.caps = &vk_caps;

    air2_compile_result_t cache_res;
    CHECK(air2_cache_get(off_cache, &kdesc, &cache_res, err, sizeof(err)) == AIR2_ERR_NOT_FOUND);
    air2_cache_stats_t cstats;
    memset(&cstats, 0, sizeof(cstats));
    CHECK(air2_cache_stats(off_cache, &cstats) == AIR2_OK);
    CHECK(cstats.hits == 0 && cstats.misses == 0 && cstats.puts == 0);
    air2_cache_close(off_cache);

    /* Hash input once for pre-hashed key lookups. */
    uint8_t digest[32];
    memset(digest, 0, sizeof(digest));
    CHECK(air2_cache_hash_input(mlib, mlib_len, digest) == AIR2_OK);
    CHECK(air2_cache_hash_input(NULL, mlib_len, digest) == AIR2_ERR_INVALID_ARG);
    CHECK(air2_cache_hash_input(mlib, mlib_len, NULL) == AIR2_ERR_INVALID_ARG);

#if !defined(_WIN32)
    char cache_dir[256];
    snprintf(cache_dir, sizeof(cache_dir), "/tmp/air2-capi-cache-test-%ld", (long)getpid());
    air2_cache_config_t rw_cfg;
    CHECK(air2_cache_config_init(&rw_cfg, AIR2_CACHE_MODE_READ_WRITE, cache_dir) == AIR2_OK);
    air2_cache_t *rw_cache = NULL;
    CHECK(air2_cache_open(&rw_cfg, &rw_cache, err, sizeof(err)) == AIR2_OK);
    CHECK(rw_cache != NULL);

    uint64_t purged0 = 0;
    CHECK(air2_cache_purge(rw_cache, &purged0, err, sizeof(err)) == AIR2_OK);

    /* Context-attached cache: first compile misses & populates, second compile hits! */
    air2_context_t *cctx = air2_context_create();
    CHECK(cctx != NULL);
    CHECK(air2_context_set_cache(cctx, rw_cache) == AIR2_OK);

    air2_compile_result_t r_cold, r_warm;
    CHECK(air2_context_compile(cctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV,
                               "vec_add", &vk_caps, &r_cold, err, sizeof(err)) == AIR2_OK);
    air2_graphics_info_t gi_cold;
    memset(&gi_cold, 0, sizeof(gi_cold));
    CHECK(air2_result_get_graphics_info(&r_cold, &gi_cold) == AIR2_OK);

    CHECK(air2_context_compile(cctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV,
                               "vec_add", &vk_caps, &r_warm, err, sizeof(err)) == AIR2_OK);
    air2_graphics_info_t gi_warm;
    memset(&gi_warm, 0, sizeof(gi_warm));
    CHECK(air2_result_get_graphics_info(&r_warm, &gi_warm) == AIR2_OK);
    CHECK(r_cold.data_len == r_warm.data_len);
    CHECK(memcmp(r_cold.data, r_warm.data, r_cold.data_len) == 0);
    CHECK(r_cold.binding_mask == r_warm.binding_mask);
    CHECK(r_cold.readonly_mask == r_warm.readonly_mask);
    CHECK(memcmp(r_cold.workgroup_size, r_warm.workgroup_size, sizeof(r_cold.workgroup_size)) == 0);
    CHECK(r_cold.entry_point != NULL && r_warm.entry_point != NULL &&
          strcmp(r_cold.entry_point, r_warm.entry_point) == 0);
    CHECK(memcmp(&gi_cold, &gi_warm, sizeof(gi_cold)) == 0);

    memset(&cstats, 0, sizeof(cstats));
    CHECK(air2_cache_stats(rw_cache, &cstats) == AIR2_OK);
    CHECK(cstats.misses == 1 && cstats.puts == 1 && cstats.hits == 1);

    /* Pre-hashed input_digest lookup must hit the exact same entry without raw input bytes. */
    air2_cache_key_desc_t kdesc_pre = kdesc;
    kdesc_pre.input = NULL;
    kdesc_pre.input_len = 0u;
    memcpy(kdesc_pre.input_digest, digest, 32u);
    kdesc_pre.has_input_digest = true;
    air2_compile_result_t r_pre;
    CHECK(air2_cache_get(rw_cache, &kdesc_pre, &r_pre, err, sizeof(err)) == AIR2_OK);
    CHECK(r_pre.data_len == r_cold.data_len && memcmp(r_pre.data, r_cold.data, r_cold.data_len) == 0);
    air2_result_free(&r_pre);

    /* Explicit opt_passes_bits=0 (none) must NOT collide with default (all=0x0f). */
    air2_cache_key_desc_t kdesc_noopt = kdesc_pre;
    kdesc_noopt.opt_passes_bits = AIR2_CACHE_OPT_PASSES_EXPLICIT | 0u;
    CHECK(air2_cache_get(rw_cache, &kdesc_noopt, &cache_res, err, sizeof(err)) ==
          AIR2_ERR_NOT_FOUND);
    /* Missing AIR2_CACHE_OPT_PASSES_EXPLICIT bit on non-zero opt_passes_bits must error. */
    air2_cache_key_desc_t kdesc_bad_opt = kdesc_pre;
    kdesc_bad_opt.opt_passes_bits = 0x0fu;
    CHECK(air2_cache_get(rw_cache, &kdesc_bad_opt, &cache_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);

    /* Reject target_format mismatch, MSL input, reserved != 0, and tg_slots mismatches. */
    air2_cache_key_desc_t kdesc_wgsl = kdesc_pre;
    kdesc_wgsl.target_format = AIR2_TARGET_WGSL;
    CHECK(air2_cache_put(rw_cache, &kdesc_wgsl, &r_cold, &gi_cold, NULL, 0u, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);

    air2_cache_key_desc_t kdesc_msl = kdesc_pre;
    kdesc_msl.input_format = AIR2_INPUT_MSL_SOURCE;
    CHECK(air2_cache_get(rw_cache, &kdesc_msl, &cache_res, err, sizeof(err)) ==
          AIR2_ERR_UNSUPPORTED);

    air2_cache_key_desc_t kdesc_res = kdesc_pre;
    kdesc_res.reserved[0] = 1u;
    CHECK(air2_cache_get(rw_cache, &kdesc_res, &cache_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);

    /* Round-trip explicit tg_slots through air2_cache_put + air2_cache_get + air2_result_get_tg_slots. */
    air2_tg_slot_info_t slot0;
    memset(&slot0, 0, sizeof(slot0));
    slot0.struct_size = (uint32_t)sizeof(slot0);
    slot0.abi_version = AIR2_ABI_VERSION;
    slot0.slot = 0u;
    slot0.elem_size = 4u;
    slot0.elem_align = 4u;
    slot0.alloc_bytes = 2048u;
    slot0.atomic = false;

    /* Reject gfx_info == NULL with non-zero num_tg_slots, and num_tg_slots mismatch. */
    CHECK(air2_cache_put(rw_cache, &kdesc_pre, &r_cold, NULL, &slot0, 1u, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);
    air2_graphics_info_t gi_mismatch = gi_cold;
    gi_mismatch.num_tg_slots = 1u;
    gi_mismatch.tg_slot_mask = 1u;
    CHECK(air2_cache_put(rw_cache, &kdesc_pre, &r_cold, &gi_mismatch, NULL, 0u, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);

    const uint8_t tg_tag[] = "TG-ROUNDTRIP-TEST";
    air2_cache_key_desc_t kdesc_tg = kdesc_pre;
    kdesc_tg.extra_opts = tg_tag;
    kdesc_tg.extra_opts_len = sizeof(tg_tag) - 1u;
    CHECK(air2_cache_put(rw_cache, &kdesc_tg, &r_cold, &gi_mismatch, &slot0, 1u, err,
                         sizeof(err)) == AIR2_OK);
    air2_compile_result_t r_tg;
    CHECK(air2_cache_get(rw_cache, &kdesc_tg, &r_tg, err, sizeof(err)) == AIR2_OK);
    air2_graphics_info_t gi_tg_out;
    memset(&gi_tg_out, 0, sizeof(gi_tg_out));
    CHECK(air2_result_get_graphics_info(&r_tg, &gi_tg_out) == AIR2_OK);
    CHECK(memcmp(&gi_tg_out, &gi_mismatch, sizeof(gi_mismatch)) == 0);
    air2_tg_slot_info_t out_slots[2];
    size_t n_out_slots = 0u;
    CHECK(air2_result_get_tg_slots(&r_tg, out_slots, 2u, &n_out_slots) == AIR2_OK);
    CHECK(n_out_slots == 1u && out_slots[0].slot == 0u && out_slots[0].elem_size == 4u &&
          out_slots[0].elem_align == 4u && out_slots[0].alloc_bytes == 2048u &&
          !out_slots[0].atomic);
    air2_result_free(&r_tg);

    /* Explicit air2_cache_put + air2_cache_get in ReadOnly mode. */
    air2_cache_config_t ro_cfg;
    CHECK(air2_cache_config_init(&ro_cfg, AIR2_CACHE_MODE_READ_ONLY, cache_dir) == AIR2_OK);
    air2_cache_t *ro_cache = NULL;
    CHECK(air2_cache_open(&ro_cfg, &ro_cache, err, sizeof(err)) == AIR2_OK);
    air2_compile_result_t r_ro;
    CHECK(air2_cache_get(ro_cache, &kdesc, &r_ro, err, sizeof(err)) == AIR2_OK);
    CHECK(r_ro.data_len == r_cold.data_len && memcmp(r_ro.data, r_cold.data, r_cold.data_len) == 0);
    CHECK(air2_cache_put(ro_cache, &kdesc, &r_cold, &gi_cold, NULL, 0, err, sizeof(err)) ==
          AIR2_OK);
    air2_result_free(&r_ro);
    air2_cache_close(ro_cache);

    /* Caps quirk_flags must partition cache keys, and typed refusals must never be cached. */
    {
      air2_target_caps_t quirk_caps = vk_caps;
      CHECK(air2_caps_apply_gpu_quirks(&quirk_caps, AIR2_QUIRK_AVOID_LOGICAL_NOT_EQUAL) == AIR2_OK);
      air2_cache_key_desc_t kdesc_quirk = kdesc_pre;
      kdesc_quirk.caps = &quirk_caps;
      CHECK(air2_cache_get(rw_cache, &kdesc_quirk, &cache_res, err, sizeof(err)) ==
            AIR2_ERR_NOT_FOUND);

      air2_target_caps_t ref_caps;
      CHECK(air2_caps_init_preset(&ref_caps, AIR2_PROFILE_WEBGPU) == AIR2_OK);
      CHECK(air2_caps_apply_gpu_quirks(&ref_caps, AIR2_QUIRK_CAP_WORKGROUP_INVOCATIONS_256) ==
            AIR2_OK);
      ref_caps.wgsl_workgroup_size[0] = 512u;
      ref_caps.wgsl_workgroup_size[1] = 1u;
      ref_caps.wgsl_workgroup_size[2] = 1u;

      air2_cache_stats_t before_ref;
      memset(&before_ref, 0, sizeof(before_ref));
      CHECK(air2_cache_stats(rw_cache, &before_ref) == AIR2_OK);
      for (int attempt = 0; attempt < 2; ++attempt) {
        air2_compile_result_t r_ref;
        CHECK(air2_context_compile(cctx, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_WGSL,
                                   "vec_add", &ref_caps, &r_ref, err, sizeof(err)) ==
              AIR2_ERR_UNSUPPORTED);
        air2_refusal_info_t rinfo;
        memset(&rinfo, 0, sizeof(rinfo));
        CHECK(air2_last_refusal_info(&rinfo) == AIR2_OK);
        CHECK(rinfo.code == AIR2_REFUSAL_WORKGROUP_LIMIT_EXCEEDED);
      }
      air2_cache_stats_t after_ref;
      memset(&after_ref, 0, sizeof(after_ref));
      CHECK(air2_cache_stats(rw_cache, &after_ref) == AIR2_OK);
      CHECK(after_ref.puts == before_ref.puts);
      CHECK(after_ref.hits == before_ref.hits);
    }

    /* Purge cleans entries and subsequent get misses cleanly. */
    uint64_t purged1 = 0;
    CHECK(air2_cache_purge(rw_cache, &purged1, err, sizeof(err)) == AIR2_OK);
    CHECK(purged1 >= 2u);
    CHECK(air2_cache_get(rw_cache, &kdesc, &cache_res, err, sizeof(err)) == AIR2_ERR_NOT_FOUND);

    air2_result_free(&r_cold);
    air2_result_free(&r_warm);
    CHECK(air2_context_set_cache(cctx, NULL) == AIR2_OK);
    air2_context_destroy(cctx);
    air2_cache_close(rw_cache);
    {
      char v1_dir[300];
      snprintf(v1_dir, sizeof(v1_dir), "%s/v1", cache_dir);
      for (unsigned s = 0u; s < 256u; ++s) {
        char sdir[320];
        snprintf(sdir, sizeof(sdir), "%s/%02x", v1_dir, s);
        (void)rmdir(sdir);
      }
      (void)rmdir(v1_dir);
      (void)rmdir(cache_dir);
    }
#endif
  }

  air2_context_destroy(ctx);
  free(mlib);

  printf("capi_test: ALL C99 ABI checks passed\n");
  return 0;
}
