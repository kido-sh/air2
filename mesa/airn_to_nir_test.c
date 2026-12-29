/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Host ASan+UBSan verification and malformed-input fuzz harness for mesa/airn_to_nir.c.
 */
#include "airn_format.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint8_t *read_file_all(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "airn_to_nir_test: failed to open %s\n", path);
    return NULL;
  }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  assert(sz > 0);
  uint8_t *buf = (uint8_t *)malloc((size_t)sz);
  assert(buf != NULL);
  size_t rd = fread(buf, 1, (size_t)sz, f);
  fclose(f);
  assert(rd == (size_t)sz);
  *out_len = (size_t)sz;
  return buf;
}

static size_t count_ops(const airn_mock_nir_shader_t *s, airn_mock_nir_op_kind_t k) {
  size_t n = 0;
  for (size_t i = 0; i < s->num_ops; ++i) {
    if (s->ops[i].kind == k) {
      n++;
    }
  }
  return n;
}

static void resign_crc(uint8_t *blob, size_t len) {
  assert(len >= AIRN_HEADER_BYTES);
  uint32_t crc = airn_crc32_ieee(blob + AIRN_HEADER_BYTES, len - AIRN_HEADER_BYTES);
  write_le32(blob + 20u, crc);
}

static void verify_real_airn_file(const char *path,
                                  const char *expected_name,
                                  bool expect_barrier,
                                  bool expect_loop,
                                  bool expect_math) {
  size_t len = 0;
  uint8_t *blob = read_file_all(path, &len);
  assert(blob != NULL);

  airn_mock_nir_shader_t shader;
  char err[256] = {0};
  airn_status_t st = airn_decode_to_mock_nir(blob, len, &shader, err, sizeof(err));
  if (st != AIRN_OK) {
    fprintf(stderr, "airn_to_nir_test: %s failed: st=%d err=%s\n", path, (int)st, err);
    abort();
  }
  assert(strcmp(shader.entry_point, expected_name) == 0);
  assert(shader.stage == AIRN_STAGE_COMPUTE);
  assert(count_ops(&shader, MOCK_NIR_LOAD_PUSH_CONST) == 1u);
  assert(count_ops(&shader, MOCK_NIR_LOAD_ROOT_BUF) >= 1u);
  assert(count_ops(&shader, MOCK_NIR_BOUNDS_CHECK) >= 1u);
  assert(count_ops(&shader, MOCK_NIR_STORE_GLOBAL) >= 1u);
  if (expect_barrier) {
    assert(count_ops(&shader, MOCK_NIR_BARRIER) >= 1u);
  }
  if (expect_loop) {
    assert(count_ops(&shader, MOCK_NIR_LOOP_PUSH) >= 1u);
    assert(count_ops(&shader, MOCK_NIR_LOOP_PUSH) == count_ops(&shader, MOCK_NIR_LOOP_POP));
  }
  if (expect_math) {
    assert(count_ops(&shader, MOCK_NIR_MATH) >= 1u);
  }
  assert(count_ops(&shader, MOCK_NIR_IF_PUSH) == count_ops(&shader, MOCK_NIR_IF_POP));

  airn_mock_nir_free(&shader);
  free(blob);
}

static uint32_t xorshift32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

static void run_mutated_fuzz_suite(const uint8_t *seed, size_t seed_len) {
  assert(seed_len >= AIRN_HEADER_BYTES + 16u);
  char err[256];
  airn_mock_nir_shader_t sh;

  /* 1. Null / empty / misaligned / truncated inputs */
  assert(airn_decode_to_mock_nir(NULL, 0, &sh, err, sizeof(err)) != AIRN_OK);
  assert(airn_decode_to_mock_nir(seed, 0, &sh, err, sizeof(err)) != AIRN_OK);
  assert(airn_decode_to_mock_nir(seed, 63, &sh, err, sizeof(err)) != AIRN_OK);
  assert(airn_decode_to_mock_nir(seed, 65, &sh, err, sizeof(err)) != AIRN_OK);
  assert(airn_decode_to_mock_nir(seed, seed_len - 4u, &sh, err, sizeof(err)) != AIRN_OK);

  /* 2. Oversized trailing bytes */
  uint8_t *over = (uint8_t *)malloc(seed_len + 4u);
  assert(over != NULL);
  memcpy(over, seed, seed_len);
  write_le32(over + seed_len, 0u);
  assert(airn_decode_to_mock_nir(over, seed_len + 4u, &sh, err, sizeof(err)) != AIRN_OK);
  free(over);

  /* 3. Header field corruption (bad magic, bad spv version, bad airn version, bad CRC, huge counts) */
  uint8_t *mut = (uint8_t *)malloc(seed_len);
  assert(mut != NULL);
  const size_t hdr_offsets[] = {0, 4, 8, 16, 20, 24, 28, 32, 48, 52, 56, 60};
  for (size_t i = 0; i < sizeof(hdr_offsets) / sizeof(hdr_offsets[0]); ++i) {
    memcpy(mut, seed, seed_len);
    write_le32(mut + hdr_offsets[i], 0xDEADBEEFu);
    assert(airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err)) != AIRN_OK);
  }

  /* 4. 600 deterministic mutations (both raw CRC-fail and re-signed structural fuzz) */
  uint32_t rng = 0x12345678u;
  size_t payload_len = seed_len - AIRN_HEADER_BYTES;
  for (int iter = 0; iter < 600; ++iter) {
    memcpy(mut, seed, seed_len);
    int mode = iter % 6;
    if (mode == 0) {
      /* Single bit flip without CRC resign -> must fail CRC */
      size_t pos = AIRN_HEADER_BYTES + (xorshift32(&rng) % payload_len);
      mut[pos] ^= (uint8_t)(1u << (xorshift32(&rng) & 7u));
      assert(airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err)) == AIRN_ERR_CRC);
    } else if (mode == 1) {
      /* Single word clobber + CRC resign -> exercise SSA/type/bounds/CFG verifiers */
      size_t off = AIRN_HEADER_BYTES + ((xorshift32(&rng) % (payload_len / 4u)) * 4u);
      write_le32(mut + off, xorshift32(&rng));
      resign_crc(mut, seed_len);
      airn_status_t st = airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err));
      if (st == AIRN_OK) {
        airn_mock_nir_free(&sh);
      }
    } else if (mode == 2) {
      /* Multi-byte extreme values (0xFFFFFFFF, 0x80000000, 0x00000000) + CRC resign */
      static const uint32_t extremes[4] = {0u, 1u, 0x7FFFFFFFu, 0xFFFFFFFFu};
      for (int k = 0; k < 3; ++k) {
        size_t off = AIRN_HEADER_BYTES + ((xorshift32(&rng) % (payload_len / 4u)) * 4u);
        write_le32(mut + off, extremes[xorshift32(&rng) & 3u]);
      }
      resign_crc(mut, seed_len);
      airn_status_t st = airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err));
      if (st == AIRN_OK) {
        airn_mock_nir_free(&sh);
      }
    } else if (mode == 3) {
      /* Truncated + updated payload_bytes + CRC resign */
      size_t cut_words = 1u + (xorshift32(&rng) % ((payload_len / 4u) > 1u ? (payload_len / 4u) - 1u : 1u));
      size_t new_len = AIRN_HEADER_BYTES + cut_words * 4u;
      write_le32(mut + 16u, (uint32_t)(cut_words * 4u));
      resign_crc(mut, new_len);
      assert(airn_decode_to_mock_nir(mut, new_len, &sh, err, sizeof(err)) != AIRN_OK);
    } else if (mode == 4) {
      /* Corrupt table counts in header + CRC resign */
      size_t hdr_slot = 48u + (xorshift32(&rng) % 4u) * 4u;
      write_le32(mut + hdr_slot, 0xFFFF0000u | (xorshift32(&rng) & 0xFFFFu));
      resign_crc(mut, seed_len);
      assert(airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err)) != AIRN_OK);
    } else {
      /* Completely random bytes with valid header magic/version/len/CRC */
      for (size_t b = AIRN_HEADER_BYTES; b < seed_len; ++b) {
        mut[b] = (uint8_t)(xorshift32(&rng) & 0xFFu);
      }
      resign_crc(mut, seed_len);
      assert(airn_decode_to_mock_nir(mut, seed_len, &sh, err, sizeof(err)) != AIRN_OK);
    }
  }
  free(mut);
}

static size_t push_u32(uint8_t *buf, size_t pos, uint32_t v) {
  write_le32(buf + pos, v);
  return pos + 4u;
}

/* Build a minimal, CRC-signed AIRN v1 blob with one local or private-const global
 * of caller-supplied byte_size to exercise u32 word-count rounding overflow guards. */
static size_t build_sized_object_blob(uint8_t *buf,
                                      size_t cap,
                                      bool use_private_const_global,
                                      uint32_t byte_size) {
  assert(cap >= 512u);
  memset(buf, 0, cap);
  size_t p = AIRN_HEADER_BYTES;

  /* 1. Entry metadata: name "k" (len=1, padded to 4B) + 8 metadata words */
  p = push_u32(buf, p, 1u);
  buf[p++] = 'k';
  buf[p++] = 0u;
  buf[p++] = 0u;
  buf[p++] = 0u;
  p = push_u32(buf, p, 0u); /* binding_mask */
  p = push_u32(buf, p, 0u); /* readonly_mask */
  p = push_u32(buf, p, 0u); /* num_bindings */
  p = push_u32(buf, p, 0u); /* num_tg_slots */
  p = push_u32(buf, p, 0u); /* num_func_consts */
  p = push_u32(buf, p, 0u); /* tg_total_default */
  p = push_u32(buf, p, 0u); /* pointer_model */
  p = push_u32(buf, p, 0u); /* reserved */

  /* 2. Type table: type 0 = void, type 1 = u32, 0 struct fields */
  buf[p++] = AIRN_TY_VOID; buf[p++] = 0u; buf[p++] = 0u; buf[p++] = 0u;
  p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u);
  buf[p++] = AIRN_TY_UINT; buf[p++] = 32u; buf[p++] = 1u; buf[p++] = 0u;
  p = push_u32(buf, p, 0u); p = push_u32(buf, p, 0u); p = push_u32(buf, p, 4u);
  p = push_u32(buf, p, 0u); /* num_struct_fields */

  /* 4. Optional PrivateConst global */
  if (use_private_const_global) {
    p = push_u32(buf, p, 0u);                       /* root_id */
    p = push_u32(buf, p, AIRN_SPACE_PRIVATE_CONST); /* space */
    p = push_u32(buf, p, 1u);                       /* type_id (u32) */
    p = push_u32(buf, p, byte_size);                /* byte_size */
    p = push_u32(buf, p, 4u);                       /* align */
    p = push_u32(buf, p, 0u);                       /* flags */
    p = push_u32(buf, p, 0u);                       /* init_const_id */
    p = push_u32(buf, p, 0u);                       /* reserved */
  }

  /* 5. Single entry function "k" with 0 params, optional 1 local, 1 return inst */
  p = push_u32(buf, p, 1u);
  buf[p++] = 'k';
  buf[p++] = 0u;
  buf[p++] = 0u;
  buf[p++] = 0u;
  p = push_u32(buf, p, 1u);                               /* fflags: entry */
  p = push_u32(buf, p, 0u);                               /* ret_type: void */
  p = push_u32(buf, p, 0u);                               /* num_params */
  p = push_u32(buf, p, 0u);                               /* num_ssa_defs */
  p = push_u32(buf, p, use_private_const_global ? 0u : 1u); /* num_locals */
  p = push_u32(buf, p, 1u);                               /* num_insts */
  p = push_u32(buf, p, 0u);                               /* num_phis */

  if (!use_private_const_global) {
    p = push_u32(buf, p, 0u);        /* lid = 0 */
    p = push_u32(buf, p, 1u);        /* ety = u32 */
    p = push_u32(buf, p, 1u);        /* cnt = 1 */
    p = push_u32(buf, p, byte_size); /* bsz */
  }

  /* Inst 0: AIRN_OP_RETURN */
  p = push_u32(buf, p, AIRN_OP_RETURN);
  p = push_u32(buf, p, AIRN_NO_SSA);
  p = push_u32(buf, p, 0u);
  p = push_u32(buf, p, 0u);

  /* Header */
  size_t h = 0u;
  h = push_u32(buf, h, AIRN_MAGIC);
  h = push_u32(buf, h, AIRN_SPV_COMPAT_VERSION);
  h = push_u32(buf, h, AIRN_VERSION);
  h = push_u32(buf, h, 0u); /* flags */
  h = push_u32(buf, h, (uint32_t)(p - AIRN_HEADER_BYTES));
  h = push_u32(buf, h, 0u); /* crc placeholder */
  h = push_u32(buf, h, AIRN_ROOT_BLOCK_VERSION);
  h = push_u32(buf, h, AIRN_STAGE_COMPUTE);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 1u);
  h = push_u32(buf, h, 0u); /* local_size_spec_id_base */
  h = push_u32(buf, h, 2u); /* num_types */
  h = push_u32(buf, h, 0u); /* num_consts */
  h = push_u32(buf, h, use_private_const_global ? 1u : 0u); /* num_globals */
  h = push_u32(buf, h, 1u); /* num_funcs */
  assert(h == AIRN_HEADER_BYTES);

  resign_crc(buf, p);
  return p;
}

static void verify_u32_word_rounding_cap_rejection(void) {
  uint8_t blob[512];
  char err[256];
  airn_mock_nir_shader_t sh;

  static const uint32_t valid_sizes[] = {0u, 1u, 4u, AIRN_MAX_CONST_DATA_BYTES};
  static const uint32_t invalid_sizes[] = {
      AIRN_MAX_CONST_DATA_BYTES + 1u,
      0xFFFFFFFDu,
      0xFFFFFFFEu,
      0xFFFFFFFFu,
  };

  for (int is_global = 0; is_global <= 1; ++is_global) {
    for (size_t i = 0; i < sizeof(valid_sizes) / sizeof(valid_sizes[0]); ++i) {
      size_t len = build_sized_object_blob(blob, sizeof(blob), is_global != 0, valid_sizes[i]);
      airn_status_t st = airn_decode_to_mock_nir(blob, len, &sh, err, sizeof(err));
      assert(st == AIRN_OK);
      airn_mock_nir_free(&sh);
    }
    for (size_t i = 0; i < sizeof(invalid_sizes) / sizeof(invalid_sizes[0]); ++i) {
      size_t len = build_sized_object_blob(blob, sizeof(blob), is_global != 0, invalid_sizes[i]);
      airn_status_t st = airn_decode_to_mock_nir(blob, len, &sh, err, sizeof(err));
      assert(st == AIRN_ERR_BOUNDS);
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr,
            "usage: %s vec_add.airn saxpy_fc.airn matmul_tiled.airn mandelbrot.airn "
            "math_intrinsics.airn half_scale_add.airn\n",
            argv[0]);
    return 2;
  }

  verify_real_airn_file(argv[1], "vec_add", false, false, false);
  verify_real_airn_file(argv[2], "saxpy_fc", false, false, false);
  verify_real_airn_file(argv[3], "matmul_tiled", true, true, false);
  verify_real_airn_file(argv[4], "mandelbrot", false, true, false);
  verify_real_airn_file(argv[5], "math_intrinsics", false, false, true);
  verify_real_airn_file(argv[6], "half_scale_add", false, false, false);

  size_t seed_len = 0;
  uint8_t *seed = read_file_all(argv[3], &seed_len);
  assert(seed != NULL);
  run_mutated_fuzz_suite(seed, seed_len);
  free(seed);

  verify_u32_word_rounding_cap_rejection();

  printf("airn_to_nir_test: 6/6 real Apple AIRN blobs + 600 mutated fuzz cases + u32 cap checks PASSED\n");
  return 0;
}
