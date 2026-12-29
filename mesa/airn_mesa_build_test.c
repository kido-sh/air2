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
  nir_shader_compiler_options nopt = {0};

  for (int i = 1; i < argc; ++i) {
    size_t len = 0;
    uint8_t *buf = read_all(argv[i], &len);
    if (!buf || len < AIRN_HEADER_BYTES || (len & 3u) != 0u) {
      fprintf(stderr, "FAIL: unable to read %s\n", argv[i]);
      free(buf);
      return 1;
    }
    uint32_t ls_base = 0;
    memcpy(&ls_base, buf + 44u, 4u);
    if (ls_base == 0u) {
      /* Exercise workgroup specialization override even when compiled with static default profile. */
      ls_base = 65536u;
      memcpy(buf + 44u, &ls_base, 4u);
    }
    struct nir_spirv_specialization specs[4];
    memset(specs, 0, sizeof(specs));
    specs[0].id = ls_base + 0u; specs[0].value.u32 = 32; specs[0].defined_on_module = false;
    specs[1].id = ls_base + 1u; specs[1].value.u32 = 2;  specs[1].defined_on_module = false;
    specs[2].id = ls_base + 2u; specs[2].value.u32 = 1;  specs[2].defined_on_module = false;
    specs[3].id = ls_base + 3u; specs[3].value.u32 = 4096u; specs[3].defined_on_module = false;

    nir_shader *s = airn_to_nir((const uint32_t *)buf, len / 4u, specs, 4u, MESA_SHADER_COMPUTE,
                                NULL, &sopt, &nopt);
    if (!s) {
      fprintf(stderr, "FAIL: airn_to_nir returned NULL for %s\n", argv[i]);
      free(buf);
      return 1;
    }
    if (s->if_depth != 0 || s->loop_depth != 0 || s->op_count == 0) {
      fprintf(stderr, "FAIL: unbalanced CFG or empty NIR for %s (if=%d loop=%d ops=%zu)\n",
              argv[i], s->if_depth, s->loop_depth, s->op_count);
      ralloc_free(s);
      free(buf);
      return 1;
    }
    if (s->info.workgroup_size[0] != 32u || s->info.workgroup_size[1] != 2u ||
        s->info.workgroup_size[2] != 1u) {
      fprintf(stderr, "FAIL: spec workgroup_size override missed for %s (%u,%u,%u)\n", argv[i],
              s->info.workgroup_size[0], s->info.workgroup_size[1], s->info.workgroup_size[2]);
      ralloc_free(s);
      free(buf);
      return 1;
    }
    /* Non-matching entry point name must be rejected cleanly. */
    nir_shader *bad = airn_to_nir((const uint32_t *)buf, len / 4u, specs, 3u, MESA_SHADER_COMPUTE,
                                  "nonexistent_entry", &sopt, &nopt);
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

  printf("airn_mesa_build_test: %d/%d real Apple AIRN blobs lowered via AIRN_MESA_BUILD PASSED\n",
         argc - 1, argc - 1);
  return 0;
}
