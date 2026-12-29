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
                              offsetof(air2_target_caps_t, reserved) == 64u &&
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

    /* Reject null fc with non-zero count and invalid fc type. */
    CHECK(air2_compile_with_fc(NULL, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                               "saxpy_fc", NULL, 1u, &vk_caps, &fc_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);
    air2_func_const_t bad_fc = {0u, 99u, 0u};
    CHECK(air2_compile_with_fc(NULL, mlib, mlib_len, AIR2_INPUT_METALLIB, AIR2_TARGET_SPIRV_BDA,
                               "saxpy_fc", &bad_fc, 1u, &vk_caps, &fc_res, err, sizeof(err)) ==
          AIR2_ERR_INVALID_ARG);
  }

  air2_context_destroy(ctx);
  free(mlib);

  printf("capi_test: ALL C99 ABI checks passed\n");
  return 0;
}
