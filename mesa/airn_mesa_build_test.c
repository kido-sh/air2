/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Host ASan+UBSan compile-and-run test for the AIRN_MESA_BUILD code path in
 * mesa/airn_to_nir.c + mesa/airn_nir_emit.h using mesa/test_mesa_nir_stub.h.
 */
#include "airn_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static size_t push_u32(uint8_t *buf, size_t pos, uint32_t v) {
  write_le32(buf + pos, v);
  return pos + 4u;
}

static size_t build_sized_object_blob(uint8_t *buf,
                                      size_t cap,
                                      bool use_private_const_global,
                                      uint32_t byte_size) {
  assert(cap >= 512u);
  memset(buf, 0, cap);
  size_t p = AIRN_HEADER_BYTES;

  p = push_u32(buf, p, 1u);
  buf[p++] = 'k';
  buf[p++] = 0u;
  buf[p++] = 0u;
  buf[p++] = 0u;
  for (int i = 0; i < 8; ++i) p = push_u32(buf, p, 0u);

  buf[p++] = AIRN_TY_VOID; buf[p++] = 0u; buf[p++] = 0u; buf[p++] = 0u;
  p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u);
  buf[p++] = AIRN_TY_UINT; buf[p++] = 32u; buf[p++] = 1u; buf[p++] = 0u;
  p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u); p = push_u32(buf, p, 4u);
  p = push_u32(buf, p, 0u); /* num_struct_fields */

  if (use_private_const_global) {
    p = push_u32(buf, p, 0u);
    p = push_u32(buf, p, AIRN_SPACE_PRIVATE_CONST);
    p = push_u32(buf, p, 1u);
    p = push_u32(buf, p, byte_size);
    p = push_u32(buf, p, 4u);
    p = push_u32(buf, p, 0u);
    p = push_u32(buf, p, 0u);
    p = push_u32(buf, p, 0u);
  }

  p = push_u32(buf, p, 1u);
  buf[p++] = 'k';
  buf[p++] = 0u;
  buf[p++] = 0u;
  buf[p++] = 0u;
  p = push_u32(buf, p, 1u);
  p = push_u32(buf, p, 0u);
  p = push_u32(buf, p, 0u);
  p = push_u32(buf, p, 0u);
  p = push_u32(buf, p, use_private_const_global ? 0u : 1u);
  p = push_u32(buf, p, 1u);
  p = push_u32(buf, p, 0u);

  if (!use_private_const_global) {
    p = push_u32(buf, p, 0u);
    p = push_u32(buf, p, 1u);
    p = push_u32(buf, p, 1u);
    p = push_u32(buf, p, byte_size);
  }

  p = push_u32(buf, p, AIRN_OP_RETURN);
  p = push_u32(buf, p, AIRN_NO_SSA);
  p = push_u32(buf, p, 0u);
  p = push_u32(buf, p, 0u);

  size_t h = 0u;
  h = push_u32(buf, h, AIRN_MAGIC);
  h = push_u32(buf, h, AIRN_SPV_COMPAT_VERSION);
  h = push_u32(buf, h, AIRN_VERSION);
  h = push_u32(buf, h, 0u);
  h = push_u32(buf, h, (uint32_t)(p - AIRN_HEADER_BYTES));
  h = push_u32(buf, h, airn_crc32_ieee(buf + AIRN_HEADER_BYTES, p - AIRN_HEADER_BYTES));
  h = push_u32(buf, h, AIRN_ROOT_BLOCK_VERSION);
  h = push_u32(buf, h, AIRN_STAGE_COMPUTE);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 0u);
  h = push_u32(buf, h, 2u);
  h = push_u32(buf, h, 0u);
  h = push_u32(buf, h, use_private_const_global ? 1u : 0u);
  h = push_u32(buf, h, 1u);
  assert(h == AIRN_HEADER_BYTES);
  return p;
}

static int verify_u32_cap_rejection(const struct spirv_to_nir_options *sopt,
                                    const nir_shader_compiler_options *nopt) {
  static const uint32_t valid_sizes[] = {0u, 1u, 4u, AIRN_MAX_CONST_DATA_BYTES};
  static const uint32_t overflow_sizes[] = {
      AIRN_MAX_CONST_DATA_BYTES + 1u,
      0xFFFFFFFDu,
      0xFFFFFFFEu,
      0xFFFFFFFFu,
  };
  uint8_t blob[512];
  for (int is_global = 0; is_global <= 1; ++is_global) {
    for (size_t i = 0; i < sizeof(valid_sizes) / sizeof(valid_sizes[0]); ++i) {
      size_t len = build_sized_object_blob(blob, sizeof(blob), is_global != 0, valid_sizes[i]);
#ifdef AIRN_MESA_26_SPEC
      nir_shader *s = airn_to_nir((const uint32_t *)blob, len / 4u, NULL, MESA_SHADER_COMPUTE,
                                  NULL, sopt, nopt);
#else
      nir_shader *s = airn_to_nir((const uint32_t *)blob, len / 4u, NULL, 0u, MESA_SHADER_COMPUTE,
                                  NULL, sopt, nopt);
#endif
      if (!s) {
        fprintf(stderr, "FAIL: rejected valid %s byte_size=%u\n",
                is_global ? "private_const" : "local", valid_sizes[i]);
        return 1;
      }
      ralloc_free(s);
    }
    for (size_t i = 0; i < sizeof(overflow_sizes) / sizeof(overflow_sizes[0]); ++i) {
      size_t len = build_sized_object_blob(blob, sizeof(blob), is_global != 0, overflow_sizes[i]);
#ifdef AIRN_MESA_26_SPEC
      nir_shader *s = airn_to_nir((const uint32_t *)blob, len / 4u, NULL, MESA_SHADER_COMPUTE,
                                  NULL, sopt, nopt);
#else
      nir_shader *s = airn_to_nir((const uint32_t *)blob, len / 4u, NULL, 0u, MESA_SHADER_COMPUTE,
                                  NULL, sopt, nopt);
#endif
      if (s != NULL) {
        fprintf(stderr, "FAIL: accepted oversized %s byte_size=0x%08x\n",
                is_global ? "private_const" : "local", overflow_sizes[i]);
        ralloc_free(s);
        return 1;
      }
    }
  }
  return 0;
}

static uint8_t *read_all(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  long sz = ftell(f);
  if (sz < 0) { fclose(f); return NULL; }
  rewind(f);
  uint8_t *buf = (uint8_t *)malloc((size_t)sz);
  if (!buf) { fclose(f); return NULL; }
  if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <airn-blob>...\n", argv[0]);
    return 1;
  }
  /* Vulkan vk_spec_info_to_nir_spirv zero-initializes defined_on_module (it is an output flag). */
  struct spirv_to_nir_options sopt = {0};
#ifdef AIRN_MESA_26_SPEC
  sopt.float_controls_execution_mode = 0x1234u;
  sopt.group_non_uniform_subgroup_size = 32u;
#endif
  nir_shader_compiler_options nopt = {0};

  if (verify_u32_cap_rejection(&sopt, &nopt) != 0) {
    return 1;
  }

  for (int i = 1; i < argc; ++i) {
    size_t len = 0;
    uint8_t *buf = read_all(argv[i], &len);
    if (!buf || len < AIRN_HEADER_BYTES || (len & 3u) != 0u) {
      fprintf(stderr, "FAIL: unable to read %s\n", argv[i]);
      free(buf);
      return 1;
    }
    uint32_t hdr_flags = 0;
    memcpy(&hdr_flags, buf + 12u, 4u);
    uint32_t ls_base = 0;
    memcpy(&ls_base, buf + 44u, 4u);
    if (ls_base == 0u) {
      /* Exercise workgroup specialization override even when compiled with static default profile. */
      ls_base = 65536u;
      memcpy(buf + 44u, &ls_base, 4u);
    }
#ifdef AIRN_MESA_26_SPEC
    uint32_t spec_vals[4] = {32u, 2u, 1u, 4096u};
    struct nir_spirv_specialization_entry entries[4];
    memset(entries, 0, sizeof(entries));
    for (unsigned k = 0; k < 4u; ++k) {
      entries[k].id = ls_base + k;
      entries[k].size = sizeof(uint32_t);
      entries[k].data = (const uint8_t *)&spec_vals[k];
      entries[k].defined_on_module = false;
    }
    struct nir_spirv_specialization spec = {4u, entries};
    nir_shader *s = airn_to_nir((const uint32_t *)buf, len / 4u, &spec, MESA_SHADER_COMPUTE,
                                NULL, &sopt, &nopt);
#else
    struct nir_spirv_specialization specs[4];
    memset(specs, 0, sizeof(specs));
    specs[0].id = ls_base + 0u; specs[0].value.u32 = 32; specs[0].defined_on_module = false;
    specs[1].id = ls_base + 1u; specs[1].value.u32 = 2;  specs[1].defined_on_module = false;
    specs[2].id = ls_base + 2u; specs[2].value.u32 = 1;  specs[2].defined_on_module = false;
    specs[3].id = ls_base + 3u; specs[3].value.u32 = 4096u; specs[3].defined_on_module = false;

    nir_shader *s = airn_to_nir((const uint32_t *)buf, len / 4u, specs, 4u, MESA_SHADER_COMPUTE,
                                NULL, &sopt, &nopt);
#endif
    if (!s) {
      fprintf(stderr, "FAIL: airn_to_nir returned NULL for %s\n", argv[i]);
      free(buf);
      return 1;
    }
    if (s->if_depth != 0 || s->loop_depth != 0 || s->op_count == 0 || s->info.internal ||
        s->num_uniforms != AIRN_ROOT_PUSH_CONST_BYTES) {
      fprintf(stderr, "FAIL: invalid shader metadata/CFG for %s (if=%d loop=%d ops=%zu)\n",
              argv[i], s->if_depth, s->loop_depth, s->op_count);
      ralloc_free(s);
      free(buf);
      return 1;
    }
#ifdef AIRN_MESA_26_SPEC
    if (s->info.float_controls_execution_mode != sopt.float_controls_execution_mode ||
        !s->lowered_continue_constructs || !s->ran_opt_dce ||
        s->continue_construct_count != s->loop_count) {
      fprintf(stderr, "FAIL: Mesa 26.2 invariants missed for %s (loops=%zu cont=%zu)\n",
              argv[i], s->loop_count, s->continue_construct_count);
      ralloc_free(s);
      free(buf);
      return 1;
    }
    if ((hdr_flags & AIRN_FLAG_HAS_SUBGROUPS) != 0u &&
        (s->info.api_subgroup_size != 32u || s->info.max_subgroup_size != 32u)) {
      fprintf(stderr, "FAIL: Mesa 26.2 subgroup size propagation missed for %s\n", argv[i]);
      ralloc_free(s);
      free(buf);
      return 1;
    }
#else
    (void)hdr_flags;
    if (s->continue_construct_count != 0u || s->lowered_continue_constructs || s->ran_opt_dce) {
      fprintf(stderr, "FAIL: Mesa 25 build unexpectedly invoked Mesa 26.2 passes for %s\n", argv[i]);
      ralloc_free(s);
      free(buf);
      return 1;
    }
#endif
    if (s->info.workgroup_size[0] != 32u || s->info.workgroup_size[1] != 2u ||
        s->info.workgroup_size[2] != 1u) {
      fprintf(stderr, "FAIL: spec workgroup_size override missed for %s (%u,%u,%u)\n", argv[i],
              s->info.workgroup_size[0], s->info.workgroup_size[1], s->info.workgroup_size[2]);
      ralloc_free(s);
      free(buf);
      return 1;
    }
    /* Non-matching entry point name must be rejected cleanly. */
#ifdef AIRN_MESA_26_SPEC
    nir_shader *bad = airn_to_nir((const uint32_t *)buf, len / 4u, &spec, MESA_SHADER_COMPUTE,
                                  "nonexistent_entry", &sopt, &nopt);
#else
    nir_shader *bad = airn_to_nir((const uint32_t *)buf, len / 4u, specs, 3u, MESA_SHADER_COMPUTE,
                                  "nonexistent_entry", &sopt, &nopt);
#endif
    if (bad != NULL) {
      fprintf(stderr, "FAIL: mismatched entry point name was accepted for %s\n", argv[i]);
      ralloc_free(bad);
      ralloc_free(s);
      free(buf);
      return 1;
    }
    ralloc_free(s);
    free(buf);
  }

#ifdef AIRN_MESA_26_SPEC
  printf("airn_mesa_build_test (Mesa 26.2 ABI): %d/%d real Apple AIRN blobs + u32 cap checks PASSED\n",
         argc - 1, argc - 1);
#else
  printf("airn_mesa_build_test (Mesa 25.0 ABI): %d/%d real Apple AIRN blobs + u32 cap checks PASSED\n",
         argc - 1, argc - 1);
#endif
  return 0;
}
