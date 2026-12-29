/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Standalone bounds-checked AIRN v1 binary decoder and nir_builder translator.
 * Compiles either inside upstream Mesa (-DAIRN_MESA_BUILD) or standalone against
 * the built-in mock nir_builder shim for ASan+UBSan verification and fuzzing.
 */
#include "airn_format.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AIRN_MESA_BUILD
#include "airn_nir_emit.h"
#endif

typedef struct airn_cursor {
  const uint8_t *data;
  size_t len;
  size_t pos;
} airn_cursor_t;

typedef struct airn_cfg_frame {
  uint8_t kind; /* 0 = IF, 1 = LOOP, 2 = SWITCH */
  bool seen_alt;
  uint32_t switch_if_depth;
} airn_cfg_frame_t;

typedef struct airn_binding_meta {
  uint32_t root_id, slot, flags, elem_kind;
} airn_binding_meta_t;

typedef struct airn_tg_meta {
  uint32_t root_id, slot, elem_size, elem_align, alloc_bytes, flags;
} airn_tg_meta_t;

typedef struct airn_global_meta {
  uint32_t root_id, space, type_id, byte_size, align, flags, init_const_id;
} airn_global_meta_t;

#ifndef AIRN_MESA_BUILD
typedef struct airn_mesa_const_view {
  uint32_t type_id, kind;
  uint64_t val_lo, val_hi;
  const uint8_t *data_ptr;
  size_t data_len;
} airn_mesa_const_view_t;
#endif

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
  if (!buf || cap == 0u) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, cap, fmt, ap);
  va_end(ap);
}

static bool is_pow2_u32(uint32_t v) { return v != 0u && (v & (v - 1u)) == 0u; }

static bool airn_bytes_to_words_checked(uint32_t byte_len,
                                        uint32_t max_bytes,
                                        uint32_t *out_words) {
  if (byte_len > max_bytes) return false;
  uint32_t eff = byte_len > 0u ? byte_len : 4u;
  if (eff > max_bytes) return false;
  uint32_t words = (eff / 4u) + ((eff % 4u) != 0u ? 1u : 0u);
  if (words == 0u || words > (max_bytes / 4u)) return false;
  if (out_words) *out_words = words;
  return true;
}

static bool validate_type_shape(const airn_type_desc_t *td) {
  switch (td->kind) {
  case AIRN_TY_VOID:
  case AIRN_TY_OPAQUE:
    return td->bit_size == 0u && td->vec_len == 0u && td->byte_size == 0u;
  case AIRN_TY_ARRAY:
  case AIRN_TY_STRUCT:
    return td->bit_size == 0u && td->vec_len == 0u;
  case AIRN_TY_BOOL:
    return td->bit_size == 1u && td->vec_len == 1u && td->byte_size == 1u;
  case AIRN_TY_UINT:
  case AIRN_TY_SINT:
    return (td->bit_size == 8u || td->bit_size == 16u || td->bit_size == 32u ||
            td->bit_size == 64u) &&
           td->vec_len == 1u && td->byte_size == (uint32_t)(td->bit_size / 8u);
  case AIRN_TY_FLOAT:
    return (td->bit_size == 16u || td->bit_size == 32u || td->bit_size == 64u) &&
           td->vec_len == 1u && td->byte_size == (uint32_t)(td->bit_size / 8u);
  case AIRN_TY_VEC: {
    uint32_t eb = td->bit_size >= 8u ? (uint32_t)(td->bit_size / 8u) : 1u;
    uint32_t al = (td->vec_len == 3u) ? 4u : (uint32_t)td->vec_len;
    return (td->bit_size == 1u || td->bit_size == 8u || td->bit_size == 16u ||
            td->bit_size == 32u || td->bit_size == 64u) &&
           (td->vec_len == 2u || td->vec_len == 3u || td->vec_len == 4u || td->vec_len == 8u ||
            td->vec_len == 16u) &&
           td->byte_size == eb * al;
  }
  case AIRN_TY_PTR:
    return td->bit_size == 64u && td->vec_len == 1u && td->byte_size == 8u;
  case AIRN_TY_MATRIX8X8:
    return (td->bit_size == 16u || td->bit_size == 32u) && td->vec_len == 64u &&
           td->byte_size == 64u * (uint32_t)(td->bit_size / 8u);
  default:
    return false;
  }
}

uint32_t airn_crc32_ieee(const uint8_t *data, size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= (uint32_t)data[i];
    for (int b = 0; b < 8; ++b) {
      uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

static bool cur_read_bytes(airn_cursor_t *c, void *dst, size_t n) {
  if (n > c->len - c->pos) return false;
  if (dst && n > 0u) memcpy(dst, c->data + c->pos, n);
  c->pos += n;
  return true;
}

static bool cur_read_u32(airn_cursor_t *c, uint32_t *out) {
  uint8_t b[4];
  if (!cur_read_bytes(c, b, 4)) return false;
  *out = ((uint32_t)b[0]) | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
         ((uint32_t)b[3] << 24);
  return true;
}

static bool cur_read_u64(airn_cursor_t *c, uint64_t *out) {
  uint32_t lo = 0, hi = 0;
  if (!cur_read_u32(c, &lo) || !cur_read_u32(c, &hi)) return false;
  *out = (uint64_t)lo | ((uint64_t)hi << 32);
  return true;
}

static bool cur_skip_pad4(airn_cursor_t *c) {
  size_t rem = c->pos & 3u;
  return rem == 0u ? true : cur_read_bytes(c, NULL, 4u - rem);
}

static bool cur_read_padded_name(airn_cursor_t *c, char out[AIRN_MAX_NAME_LEN + 1]) {
  uint32_t len = 0;
  if (!cur_read_u32(c, &len) || len == 0u || len > AIRN_MAX_NAME_LEN) return false;
  if (!cur_read_bytes(c, out, len)) return false;
  out[len] = '\0';
  for (uint32_t i = 0; i < len; ++i) {
    if (out[i] == '\0') return false;
  }
  return cur_skip_pad4(c);
}

#ifndef AIRN_MESA_BUILD
static bool mock_emit(airn_mock_nir_shader_t *s,
                      airn_mock_nir_op_kind_t kind,
                      uint32_t subop,
                      uint32_t result_ssa,
                      uint32_t align_mul,
                      uint32_t align_off,
                      uint32_t access_mask,
                      uint32_t byte_width) {
  if (s->num_ops == s->ops_cap) {
    size_t next_cap = (s->ops_cap == 0u) ? 64u : s->ops_cap * 2u;
    if (next_cap > (size_t)AIRN_MAX_INSTS * 4u) return false;
    airn_mock_nir_op_t *nptr =
        (airn_mock_nir_op_t *)realloc(s->ops, next_cap * sizeof(airn_mock_nir_op_t));
    if (!nptr) return false;
    s->ops = nptr;
    s->ops_cap = next_cap;
  }
  airn_mock_nir_op_t *op = &s->ops[s->num_ops++];
  op->kind = kind;
  op->subop = subop;
  op->result_ssa = result_ssa;
  op->align_mul = align_mul;
  op->align_off = align_off;
  op->access_mask = access_mask;
  op->byte_width = byte_width;
  return true;
}

void airn_mock_nir_free(airn_mock_nir_shader_t *shader) {
  if (!shader) return;
  free(shader->ops);
  memset(shader, 0, sizeof(*shader));
}
#endif

static bool check_ssa_dom(uint32_t ssa,
                          const uint8_t *defined,
                          const uint32_t *ssa_scope,
                          uint32_t num_ssa_defs,
                          const uint32_t *active_scopes,
                          uint32_t cfg_depth) {
  if (ssa >= num_ssa_defs || defined[ssa] == 0u) return false;
  uint32_t ds = ssa_scope[ssa];
  for (uint32_t i = 0; i <= cfg_depth; ++i) {
    if (active_scopes[i] == ds) return true;
  }
  return false;
}

static bool is_bool_or_int_type(const airn_type_desc_t *td) {
  return td->kind == AIRN_TY_BOOL || td->kind == AIRN_TY_UINT || td->kind == AIRN_TY_SINT;
}

static airn_status_t parse_and_validate_header(airn_cursor_t *cur,
                                               const uint8_t *blob,
                                               size_t blob_len,
                                               airn_header_t *hdr,
                                               char *err_buf,
                                               size_t err_cap) {
  if (!blob || blob_len < AIRN_HEADER_BYTES || blob_len > AIRN_MAX_BLOB_BYTES ||
      (blob_len & 3u) != 0u) {
    set_err(err_buf, err_cap, "AIRN invalid blob length %zu", blob_len);
    return AIRN_ERR_HEADER;
  }
  if (!cur_read_u32(cur, &hdr->magic) || !cur_read_u32(cur, &hdr->spv_compat_version) ||
      !cur_read_u32(cur, &hdr->airn_version) || !cur_read_u32(cur, &hdr->flags) ||
      !cur_read_u32(cur, &hdr->payload_bytes) || !cur_read_u32(cur, &hdr->payload_crc32) ||
      !cur_read_u32(cur, &hdr->root_block_version) || !cur_read_u32(cur, &hdr->stage) ||
      !cur_read_u32(cur, &hdr->workgroup_size[0]) ||
      !cur_read_u32(cur, &hdr->workgroup_size[1]) ||
      !cur_read_u32(cur, &hdr->workgroup_size[2]) ||
      !cur_read_u32(cur, &hdr->local_size_spec_id_base) ||
      !cur_read_u32(cur, &hdr->num_types) || !cur_read_u32(cur, &hdr->num_consts) ||
      !cur_read_u32(cur, &hdr->num_globals) || !cur_read_u32(cur, &hdr->num_funcs)) {
    set_err(err_buf, err_cap, "AIRN truncated header");
    return AIRN_ERR_HEADER;
  }
  if (hdr->magic != AIRN_MAGIC || hdr->spv_compat_version != AIRN_SPV_COMPAT_VERSION ||
      hdr->airn_version != AIRN_VERSION || hdr->root_block_version != AIRN_ROOT_BLOCK_VERSION ||
      (hdr->flags & ~AIRN_FLAGS_ALL) != 0u || hdr->stage > AIRN_STAGE_COMPUTE) {
    set_err(err_buf, err_cap, "AIRN invalid header magic/version/flags/stage");
    return AIRN_ERR_HEADER;
  }
  if (hdr->stage == AIRN_STAGE_COMPUTE) {
    uint64_t wg01 = (uint64_t)hdr->workgroup_size[0] * (uint64_t)hdr->workgroup_size[1];
    if (hdr->workgroup_size[0] == 0u || hdr->workgroup_size[1] == 0u ||
        hdr->workgroup_size[2] == 0u || hdr->workgroup_size[0] > AIRN_MAX_WORKGROUP_DIM ||
        hdr->workgroup_size[1] > AIRN_MAX_WORKGROUP_DIM ||
        hdr->workgroup_size[2] > AIRN_MAX_WORKGROUP_DIM || wg01 > AIRN_MAX_WORKGROUP_DIM ||
        wg01 * (uint64_t)hdr->workgroup_size[2] > AIRN_MAX_WORKGROUP_DIM) {
      set_err(err_buf, err_cap, "AIRN compute workgroup size out of range");
      return AIRN_ERR_HEADER;
    }
  }
  if ((size_t)hdr->payload_bytes != blob_len - AIRN_HEADER_BYTES) {
    set_err(err_buf, err_cap, "AIRN payload_bytes mismatch");
    return AIRN_ERR_BOUNDS;
  }
  if (airn_crc32_ieee(blob + AIRN_HEADER_BYTES, hdr->payload_bytes) != hdr->payload_crc32) {
    set_err(err_buf, err_cap, "AIRN CRC-32 mismatch");
    return AIRN_ERR_CRC;
  }
  if (hdr->num_types == 0u || hdr->num_types > AIRN_MAX_TYPES ||
      hdr->num_consts > AIRN_MAX_CONSTS || hdr->num_globals > AIRN_MAX_GLOBALS ||
      hdr->num_funcs == 0u || hdr->num_funcs > AIRN_MAX_FUNCS) {
    set_err(err_buf, err_cap, "AIRN table counts exceed hard caps");
    return AIRN_ERR_BOUNDS;
  }
  return AIRN_OK;
}

static airn_status_t decode_airn_internal(const uint8_t *blob,
                                          size_t blob_len,
#ifdef AIRN_MESA_BUILD
                                          const struct nir_spirv_specialization *spec,
                                          unsigned num_spec,
                                          const char *req_entry_name,
                                          const struct spirv_to_nir_options *options,
                                          const nir_shader_compiler_options *nir_options,
                                          nir_shader **out_nir,
#else
                                          airn_mock_nir_shader_t *out,
#endif
                                          char *err_buf,
                                          size_t err_cap) {
  airn_status_t st = AIRN_OK;
  airn_type_desc_t *types = NULL;
  uint32_t *struct_fields = NULL;
  airn_mesa_const_view_t *consts = NULL;
  airn_global_meta_t *globals = NULL;
  airn_binding_meta_t *bindings = NULL;
  airn_tg_meta_t *tg_slots = NULL;
  uint8_t *ssa_defined = NULL;
  uint32_t *ssa_scope = NULL;
  uint32_t *ssa_type = NULL;
  uint32_t *phi_type = NULL;
  uint32_t *extra = NULL;
#ifdef AIRN_MESA_BUILD
  nir_shader *nir = NULL;
  nir_def **ssa_defs = NULL;
  airn_mesa_ptr_t *ssa_ptrs = NULL;
  int64_t *ssa_const_i64 = NULL;
  uint32_t *ssa_const_id = NULL;
  uint8_t *ssa_has_const = NULL;
  nir_variable **phi_vars = NULL;
  airn_mesa_phi_ptr_t *phi_ptrs = NULL;
  nir_variable **local_vars = NULL;
  uint32_t *local_byte_len = NULL;
  nir_variable **global_const_vars = NULL;
  uint32_t *global_shared_off = NULL;
  uint32_t *global_byte_len = NULL;
#endif

  airn_cursor_t cur = {blob, blob_len, 0u};
  airn_header_t hdr;
  memset(&hdr, 0, sizeof(hdr));
  st = parse_and_validate_header(&cur, blob, blob_len, &hdr, err_buf, err_cap);
  if (st != AIRN_OK) return st;

  /* 1. Entry metadata */
  char entry_name[AIRN_MAX_NAME_LEN + 1];
  uint32_t binding_mask = 0, readonly_mask = 0, num_bindings = 0, num_tg_slots = 0;
  uint32_t num_func_consts = 0, tg_total_default = 0, pointer_model = 0, reserved = 0;
  if (!cur_read_padded_name(&cur, entry_name) || !cur_read_u32(&cur, &binding_mask) ||
      !cur_read_u32(&cur, &readonly_mask) || !cur_read_u32(&cur, &num_bindings) ||
      !cur_read_u32(&cur, &num_tg_slots) || !cur_read_u32(&cur, &num_func_consts) ||
      !cur_read_u32(&cur, &tg_total_default) || !cur_read_u32(&cur, &pointer_model) ||
      !cur_read_u32(&cur, &reserved)) {
    set_err(err_buf, err_cap, "AIRN truncated entry metadata");
    return AIRN_ERR_BOUNDS;
  }
  if (num_bindings > AIRN_MAX_BINDINGS || num_tg_slots > AIRN_MAX_TG_SLOTS ||
      num_func_consts > AIRN_MAX_FUNC_CONSTS || pointer_model > 2u ||
      tg_total_default > AIRN_MAX_BLOB_BYTES) {
    set_err(err_buf, err_cap, "AIRN metadata exceeds caps");
    return AIRN_ERR_BOUNDS;
  }
#ifdef AIRN_MESA_BUILD
  if (req_entry_name && req_entry_name[0] != '\0' && strcmp(req_entry_name, entry_name) != 0) {
    set_err(err_buf, err_cap, "AIRN entry point mismatch");
    return AIRN_ERR_INVALID_ARG;
  }
  if (hdr.num_funcs != 1u) {
    set_err(err_buf, err_cap, "AIRN multi-function modules are unsupported in Mesa lowering");
    return AIRN_ERR_BOUNDS;
  }
#endif

  extra = (uint32_t *)calloc(AIRN_MAX_EXTRA_WORDS, sizeof(uint32_t));
  if (!extra) { st = AIRN_ERR_OOM; goto cleanup; }

  if (num_bindings > 0u) {
    bindings = (airn_binding_meta_t *)calloc(num_bindings, sizeof(airn_binding_meta_t));
    if (!bindings) { st = AIRN_ERR_OOM; goto cleanup; }
    for (uint32_t i = 0; i < num_bindings; ++i) {
      if (!cur_read_u32(&cur, &bindings[i].root_id) || !cur_read_u32(&cur, &bindings[i].slot) ||
          !cur_read_u32(&cur, &bindings[i].flags) || !cur_read_u32(&cur, &bindings[i].elem_kind) ||
          bindings[i].slot >= AIRN_MAX_BINDINGS) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
    }
  }
  if (num_tg_slots > 0u) {
    tg_slots = (airn_tg_meta_t *)calloc(num_tg_slots, sizeof(airn_tg_meta_t));
    if (!tg_slots) { st = AIRN_ERR_OOM; goto cleanup; }
    for (uint32_t i = 0; i < num_tg_slots; ++i) {
      if (!cur_read_u32(&cur, &tg_slots[i].root_id) || !cur_read_u32(&cur, &tg_slots[i].slot) ||
          !cur_read_u32(&cur, &tg_slots[i].elem_size) ||
          !cur_read_u32(&cur, &tg_slots[i].elem_align) ||
          !cur_read_u32(&cur, &tg_slots[i].alloc_bytes) ||
          !cur_read_u32(&cur, &tg_slots[i].flags) || tg_slots[i].slot >= AIRN_MAX_TG_SLOTS ||
          !is_pow2_u32(tg_slots[i].elem_align)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
    }
  }
  for (uint32_t i = 0; i < num_func_consts; ++i) {
    uint32_t fc = 0;
    if (!cur_read_u32(&cur, &fc)) { st = AIRN_ERR_BOUNDS; goto cleanup; }
  }

  /* 2. Type table */
  types = (airn_type_desc_t *)calloc(hdr.num_types, sizeof(airn_type_desc_t));
  if (!types) { st = AIRN_ERR_OOM; goto cleanup; }
  for (uint32_t i = 0; i < hdr.num_types; ++i) {
    uint8_t kbuf[4];
    if (!cur_read_bytes(&cur, kbuf, 4) || !cur_read_u32(&cur, &types[i].elem_type) ||
        !cur_read_u32(&cur, &types[i].count) || !cur_read_u32(&cur, &types[i].byte_size)) {
      st = AIRN_ERR_BOUNDS; goto cleanup;
    }
    types[i].kind = kbuf[0];
    types[i].bit_size = kbuf[1];
    types[i].vec_len = kbuf[2];
    types[i].sub_kind = kbuf[3];
    if (!validate_type_shape(&types[i]) ||
        ((types[i].kind == AIRN_TY_VEC || types[i].kind == AIRN_TY_ARRAY) &&
         types[i].elem_type >= i)) {
      set_err(err_buf, err_cap, "AIRN invalid type descriptor at %u", i);
      st = AIRN_ERR_TYPE; goto cleanup;
    }
  }
  uint32_t num_struct_fields = 0;
  if (!cur_read_u32(&cur, &num_struct_fields) || num_struct_fields > AIRN_MAX_STRUCT_FIELDS) {
    st = AIRN_ERR_BOUNDS; goto cleanup;
  }
  if (num_struct_fields > 0u) {
    struct_fields = (uint32_t *)calloc(num_struct_fields, sizeof(uint32_t));
    if (!struct_fields) { st = AIRN_ERR_OOM; goto cleanup; }
    for (uint32_t i = 0; i < num_struct_fields; ++i) {
      if (!cur_read_u32(&cur, &struct_fields[i]) || struct_fields[i] >= hdr.num_types) {
        st = AIRN_ERR_TYPE; goto cleanup;
      }
    }
  }
  for (uint32_t i = 0; i < hdr.num_types; ++i) {
    if (types[i].kind == AIRN_TY_STRUCT &&
        (types[i].elem_type > num_struct_fields ||
         types[i].count > num_struct_fields - types[i].elem_type)) {
      st = AIRN_ERR_TYPE; goto cleanup;
    }
  }

  /* 3. Constant table */
  if (hdr.num_consts > 0u) {
    consts = (airn_mesa_const_view_t *)calloc(hdr.num_consts, sizeof(airn_mesa_const_view_t));
    if (!consts) { st = AIRN_ERR_OOM; goto cleanup; }
    for (uint32_t i = 0; i < hdr.num_consts; ++i) {
      if (!cur_read_u32(&cur, &consts[i].type_id) || !cur_read_u32(&cur, &consts[i].kind) ||
          !cur_read_u64(&cur, &consts[i].val_lo) || !cur_read_u64(&cur, &consts[i].val_hi)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      if (consts[i].type_id >= hdr.num_types || consts[i].kind > AIRN_CONST_GLOBAL_ADDR) {
        st = AIRN_ERR_TYPE; goto cleanup;
      }
      if (consts[i].kind == AIRN_CONST_DATA_BYTES) {
        if (consts[i].val_hi > AIRN_MAX_CONST_DATA_BYTES ||
            (size_t)consts[i].val_hi > cur.len - cur.pos) {
          st = AIRN_ERR_BOUNDS; goto cleanup;
        }
        consts[i].data_ptr = cur.data + cur.pos;
        consts[i].data_len = (size_t)consts[i].val_hi;
        cur.pos += consts[i].data_len;
        if (!cur_skip_pad4(&cur)) { st = AIRN_ERR_BOUNDS; goto cleanup; }
      }
    }
  }

  /* 4. Globals (static shared memory layout placed strictly after dynamic TG budget).
   * Honor MESA_SPEC_ID_TG_BUCKET (local_size_spec_id_base + 3, in 4-byte words) before
   * placing static shared globals so dynamic TG and static shared memory never overlap. */
  uint32_t dyn_tg_budget_bytes = tg_total_default;
#ifdef AIRN_MESA_BUILD
  if (num_tg_slots > 0u && hdr.local_size_spec_id_base != 0u && spec != NULL) {
    uint64_t tg_val = 0;
    if (airn_lookup_spec_u64_raw(spec, num_spec, hdr.local_size_spec_id_base + 3u, &tg_val)) {
      uint32_t tg_words = (uint32_t)tg_val;
      if (tg_words == 0u || (uint64_t)tg_words * 4u > AIRN_MAX_BLOB_BYTES) {
        set_err(err_buf, err_cap, "AIRN specialized dynamic TG bucket out of range");
        st = AIRN_ERR_BOUNDS;
        goto cleanup;
      }
      dyn_tg_budget_bytes = tg_words * 4u;
    }
  }
#endif
  uint64_t static_shared_bytes = dyn_tg_budget_bytes;
  if (hdr.num_globals > 0u) {
    globals = (airn_global_meta_t *)calloc(hdr.num_globals, sizeof(airn_global_meta_t));
    if (!globals) { st = AIRN_ERR_OOM; goto cleanup; }
#ifdef AIRN_MESA_BUILD
    global_const_vars = (nir_variable **)calloc(hdr.num_globals, sizeof(nir_variable *));
    global_shared_off = (uint32_t *)calloc(hdr.num_globals, sizeof(uint32_t));
    global_byte_len = (uint32_t *)calloc(hdr.num_globals, sizeof(uint32_t));
    if (!global_const_vars || !global_shared_off || !global_byte_len) { st = AIRN_ERR_OOM; goto cleanup; }
#endif
    for (uint32_t i = 0; i < hdr.num_globals; ++i) {
      uint32_t gres = 0;
      if (!cur_read_u32(&cur, &globals[i].root_id) || !cur_read_u32(&cur, &globals[i].space) ||
          !cur_read_u32(&cur, &globals[i].type_id) || !cur_read_u32(&cur, &globals[i].byte_size) ||
          !cur_read_u32(&cur, &globals[i].align) || !cur_read_u32(&cur, &globals[i].flags) ||
          !cur_read_u32(&cur, &globals[i].init_const_id) || !cur_read_u32(&cur, &gres)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      if (globals[i].type_id >= hdr.num_types || !is_pow2_u32(globals[i].align)) {
        st = AIRN_ERR_TYPE; goto cleanup;
      }
      if ((globals[i].flags & 2u) != 0u && globals[i].init_const_id >= hdr.num_consts) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      if (globals[i].space == AIRN_SPACE_WORKGROUP) {
        uint64_t al = globals[i].align < 4u ? 4u : globals[i].align;
        uint64_t rem = static_shared_bytes % al;
        if (rem != 0u) static_shared_bytes += al - rem;
        uint64_t gsz = globals[i].byte_size > 0u ? globals[i].byte_size : 4u;
        if (gsz > AIRN_MAX_BLOB_BYTES || static_shared_bytes + gsz > AIRN_MAX_BLOB_BYTES) {
          st = AIRN_ERR_BOUNDS; goto cleanup;
        }
#ifdef AIRN_MESA_BUILD
        global_shared_off[i] = (uint32_t)static_shared_bytes;
        global_byte_len[i] = (uint32_t)gsz;
#endif
        static_shared_bytes += gsz;
      } else {
        if (globals[i].space == AIRN_SPACE_PRIVATE_CONST &&
            !airn_bytes_to_words_checked(globals[i].byte_size, AIRN_MAX_CONST_DATA_BYTES, NULL)) {
          set_err(err_buf, err_cap, "AIRN private constant byte_size %u exceeds cap",
                  globals[i].byte_size);
          st = AIRN_ERR_BOUNDS;
          goto cleanup;
        }
#ifdef AIRN_MESA_BUILD
        global_byte_len[i] = globals[i].byte_size > 0u ? globals[i].byte_size : 4u;
#endif
      }
    }
  }

#ifndef AIRN_MESA_BUILD
  memcpy(out->entry_point, entry_name, sizeof(out->entry_point));
  out->stage = hdr.stage;
  out->workgroup_size[0] = hdr.workgroup_size[0];
  out->workgroup_size[1] = hdr.workgroup_size[1];
  out->workgroup_size[2] = hdr.workgroup_size[2];
  out->local_size_spec_id_base = hdr.local_size_spec_id_base;
  out->binding_mask = binding_mask;
  out->readonly_mask = readonly_mask;
  out->num_bindings = num_bindings;
  out->num_tg_slots = num_tg_slots;
#else
  nir_builder nb =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_options, "%s", entry_name);
  (void)nir_options;
  (void)options;
  nir = nb.shader;
  nir->num_uniforms = AIRN_ROOT_PUSH_CONST_BYTES;
  nir->info.internal = false;
#ifdef AIRN_MESA_26_SPEC
  if (options) {
    nir->info.float_controls_execution_mode = options->float_controls_execution_mode;
    if ((hdr.flags & AIRN_FLAG_HAS_SUBGROUPS) != 0u && options->group_non_uniform_subgroup_size) {
      nir->info.api_subgroup_size = options->group_non_uniform_subgroup_size;
      nir->info.max_subgroup_size = options->group_non_uniform_subgroup_size;
    }
  }
#endif
  nir->info.workgroup_size[0] = hdr.workgroup_size[0];
  nir->info.workgroup_size[1] = hdr.workgroup_size[1];
  nir->info.workgroup_size[2] = hdr.workgroup_size[2];
  if (hdr.local_size_spec_id_base != 0u) {
    for (unsigned axis = 0; axis < 3u; ++axis) {
      uint64_t sv = 0;
      if (airn_lookup_spec_u64_raw(spec, num_spec, hdr.local_size_spec_id_base + axis, &sv)) {
        uint32_t dim = (uint32_t)sv;
        if (dim > 0u && dim <= AIRN_MAX_WORKGROUP_DIM) {
          nir->info.workgroup_size[axis] = dim;
        }
      }
    }
  }
  nir->info.workgroup_size_variable = false;
  nir->info.shared_size = (uint32_t)static_shared_bytes;

  /* Materialize initialized PrivateConst tables as word-indexed function-temp arrays. */
  for (uint32_t gi = 0; gi < hdr.num_globals; ++gi) {
    if (globals[gi].space == AIRN_SPACE_PRIVATE_CONST) {
      uint32_t gsz = global_byte_len[gi];
      uint32_t words = 0u;
      if (!airn_bytes_to_words_checked(gsz, AIRN_MAX_CONST_DATA_BYTES, &words)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      global_const_vars[gi] = nir_local_variable_create(
          nb.impl, glsl_array_type(glsl_uint_type(), words, 4u), "airn_pconst");
      nir_deref_instr *bd = nir_build_deref_var(&nb, global_const_vars[gi]);
      const uint8_t *src = NULL;
      size_t src_len = 0u;
      if ((globals[gi].flags & 2u) != 0u && globals[gi].init_const_id < hdr.num_consts &&
          consts[globals[gi].init_const_id].kind == AIRN_CONST_DATA_BYTES) {
        src = consts[globals[gi].init_const_id].data_ptr;
        src_len = consts[globals[gi].init_const_id].data_len;
      }
      for (uint32_t w = 0; w < words; ++w) {
        uint32_t word = 0u;
        if (src) {
          for (uint32_t k = 0; k < 4u && (size_t)(w * 4u + k) < src_len; ++k) {
            word |= ((uint32_t)src[w * 4u + k]) << (k * 8u);
          }
        }
        nir_store_deref(&nb, nir_build_deref_array_imm(&nb, bd, (int64_t)w),
                        nir_imm_int(&nb, word), 1u);
      }
    }
  }

  airn_mesa_ctx_t mc;
  memset(&mc, 0, sizeof(mc));
  mc.b = &nb;
  mc.types = types;
  mc.num_types = hdr.num_types;
  mc.struct_fields = struct_fields;
  mc.num_struct_fields = num_struct_fields;
  mc.consts = consts;
  mc.num_consts = hdr.num_consts;
  mc.spec = spec;
  mc.num_spec = num_spec;
  mc.global_const_vars = global_const_vars;
  mc.global_shared_off = global_shared_off;
  mc.global_byte_len = global_byte_len;
  mc.num_globals = hdr.num_globals;
  mc.pc_root_va = nir_pack_64_2x32(
      &nb, nir_load_push_constant(&nb, 2, 32, nir_imm_int(&nb, 0), .base = 0, .range = 16));
  mc.pc_num_bufs = nir_load_push_constant(&nb, 1, 32, nir_imm_int(&nb, 8), .base = 0, .range = 16);
  mc.pc_flags = nir_load_push_constant(&nb, 1, 32, nir_imm_int(&nb, 12), .base = 0, .range = 16);
  mc.dyn_tg_total_bytes =
      airn_mesa_load_dyn_tg_total(&nb, mc.pc_root_va, mc.pc_flags, dyn_tg_budget_bytes);
  mc.static_shared_bytes = nir_imm_int64(&nb, static_shared_bytes);
#endif

  /* 5. Functions */
  bool has_entry = false;
  for (uint32_t fi = 0; fi < hdr.num_funcs; ++fi) {
    char fname[AIRN_MAX_NAME_LEN + 1];
    uint32_t fflags = 0, ret_type = 0, num_params = 0, num_ssa_defs = 0;
    uint32_t num_locals = 0, num_insts = 0, num_phis = 0;
    if (!cur_read_padded_name(&cur, fname) || !cur_read_u32(&cur, &fflags) ||
        !cur_read_u32(&cur, &ret_type) || !cur_read_u32(&cur, &num_params) ||
        !cur_read_u32(&cur, &num_ssa_defs) || !cur_read_u32(&cur, &num_locals) ||
        !cur_read_u32(&cur, &num_insts) || !cur_read_u32(&cur, &num_phis)) {
      st = AIRN_ERR_BOUNDS; goto cleanup;
    }
    if ((fflags & 1u) != 0u) has_entry = true;
    if (ret_type >= hdr.num_types || num_params > AIRN_MAX_PARAMS ||
        num_ssa_defs > AIRN_MAX_SSA_DEFS || num_locals > AIRN_MAX_LOCALS ||
        num_insts > AIRN_MAX_INSTS || num_phis > AIRN_MAX_PHIS) {
      st = AIRN_ERR_BOUNDS; goto cleanup;
    }

    free(ssa_defined); free(ssa_scope); free(ssa_type); free(phi_type);
    size_t ssa_alloc = num_ssa_defs > 0u ? (size_t)num_ssa_defs : 1u;
    size_t phi_alloc = num_phis > 0u ? (size_t)num_phis : 1u;
    ssa_defined = (uint8_t *)calloc(ssa_alloc, 1u);
    ssa_scope = (uint32_t *)calloc(ssa_alloc, sizeof(uint32_t));
    ssa_type = (uint32_t *)calloc(ssa_alloc, sizeof(uint32_t));
    phi_type = (uint32_t *)calloc(phi_alloc, sizeof(uint32_t));
    if (!ssa_defined || !ssa_scope || !ssa_type || !phi_type) { st = AIRN_ERR_OOM; goto cleanup; }
#ifdef AIRN_MESA_BUILD
    free(ssa_defs); free(ssa_ptrs); free(ssa_const_i64); free(ssa_const_id);
    free(ssa_has_const); free(phi_vars); free(phi_ptrs); free(local_vars); free(local_byte_len);
    size_t loc_alloc = num_locals > 0u ? (size_t)num_locals : 1u;
    ssa_defs = (nir_def **)calloc(ssa_alloc, sizeof(nir_def *));
    ssa_ptrs = (airn_mesa_ptr_t *)calloc(ssa_alloc, sizeof(airn_mesa_ptr_t));
    ssa_const_i64 = (int64_t *)calloc(ssa_alloc, sizeof(int64_t));
    ssa_const_id = (uint32_t *)calloc(ssa_alloc, sizeof(uint32_t));
    ssa_has_const = (uint8_t *)calloc(ssa_alloc, 1u);
    phi_vars = (nir_variable **)calloc(phi_alloc, sizeof(nir_variable *));
    phi_ptrs = (airn_mesa_phi_ptr_t *)calloc(phi_alloc, sizeof(airn_mesa_phi_ptr_t));
    local_vars = (nir_variable **)calloc(loc_alloc, sizeof(nir_variable *));
    local_byte_len = (uint32_t *)calloc(loc_alloc, sizeof(uint32_t));
    if (!ssa_defs || !ssa_ptrs || !ssa_const_i64 || !ssa_const_id || !ssa_has_const ||
        !phi_vars || !phi_ptrs || !local_vars || !local_byte_len) {
      st = AIRN_ERR_OOM; goto cleanup;
    }
    mc.ssa_defs = ssa_defs; mc.ssa_ptrs = ssa_ptrs;
    mc.ssa_const_i64 = ssa_const_i64; mc.ssa_const_id = ssa_const_id;
    mc.ssa_has_const = ssa_has_const; mc.phi_vars = phi_vars; mc.phi_ptrs = phi_ptrs;
    mc.local_vars = local_vars; mc.local_byte_len = local_byte_len;
    mc.num_ssa_defs = num_ssa_defs; mc.num_phis = num_phis; mc.num_locals = num_locals;
#else
    if (!mock_emit(out, MOCK_NIR_LOAD_PUSH_CONST, 0, AIRN_NO_SSA, 8, 0, 0,
                   AIRN_ROOT_PUSH_CONST_BYTES)) {
      st = AIRN_ERR_OOM; goto cleanup;
    }
#endif

    uint32_t tg_fb_cursor = 0u;
    for (uint32_t pi = 0; pi < num_params; ++pi) {
      uint32_t ssa = 0, pty = 0, pkind = 0, arg0 = 0, arg1 = 0;
      if (!cur_read_u32(&cur, &ssa) || !cur_read_u32(&cur, &pty) ||
          !cur_read_u32(&cur, &pkind) || !cur_read_u32(&cur, &arg0) ||
          !cur_read_u32(&cur, &arg1)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      if (ssa >= num_ssa_defs || pty >= hdr.num_types || pkind > AIRN_PARAM_DISABLED_FC ||
          ssa_defined[ssa] != 0u) {
        st = AIRN_ERR_SSA; goto cleanup;
      }
      ssa_defined[ssa] = 1u; ssa_scope[ssa] = 0u; ssa_type[ssa] = pty;

#ifndef AIRN_MESA_BUILD
      if (pkind == AIRN_PARAM_BINDING) {
        if (arg1 >= AIRN_MAX_BINDINGS ||
            !mock_emit(out, MOCK_NIR_LOAD_ROOT_BUF, arg1, ssa, 8, 0, AIRN_ROOT_BUF_ACCESS_READ,
                       AIRN_ROOT_BLOCK_BUF_STRIDE)) { st = AIRN_ERR_BOUNDS; goto cleanup; }
      } else if (pkind == AIRN_PARAM_TG_SLOT) {
        if (arg1 >= AIRN_MAX_TG_SLOTS ||
            !mock_emit(out, MOCK_NIR_LOAD_ROOT_TG, arg1, ssa, 4, 0, 0, 8)) { st = AIRN_ERR_BOUNDS; goto cleanup; }
      } else if (pkind == AIRN_PARAM_BUILTIN) {
        if (!mock_emit(out, MOCK_NIR_BUILTIN, arg0, ssa, 4, 0, 0, types[pty].byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
      }
#else
      if (pkind == AIRN_PARAM_BINDING) {
        if (arg1 >= AIRN_MAX_BINDINGS) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        airn_mesa_load_root_buf(&mc, ssa, arg1);
      } else if (pkind == AIRN_PARAM_TG_SLOT) {
        if (arg1 >= AIRN_MAX_TG_SLOTS) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        uint32_t fb_len = 0u;
        for (uint32_t ti = 0; ti < num_tg_slots; ++ti) {
          if (tg_slots[ti].slot == arg1) { fb_len = tg_slots[ti].alloc_bytes; break; }
        }
        airn_mesa_load_root_tg(&mc, ssa, arg1, tg_fb_cursor, fb_len);
        tg_fb_cursor += fb_len;
      } else if (pkind == AIRN_PARAM_BUILTIN) {
        ssa_defs[ssa] = airn_mesa_emit_builtin(&mc, arg0, &types[pty]);
        if (!ssa_defs[ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
      } else if (pkind == AIRN_PARAM_DISABLED_FC) {
        ssa_ptrs[ssa] = airn_mesa_null_ptr(&nb, AIRN_SPACE_NULL);
      } else {
        ssa_defs[ssa] = nir_imm_zero(&nb, airn_nir_comps(&types[pty]), airn_nir_bits(&types[pty]));
      }
#endif
    }
    (void)tg_fb_cursor;

    for (uint32_t li = 0; li < num_locals; ++li) {
      uint32_t lid = 0, ety = 0, cnt = 0, bsz = 0;
      if (!cur_read_u32(&cur, &lid) || !cur_read_u32(&cur, &ety) ||
          !cur_read_u32(&cur, &cnt) || !cur_read_u32(&cur, &bsz) || lid != li ||
          ety >= hdr.num_types) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      uint32_t words = 0u;
      if (!airn_bytes_to_words_checked(bsz, AIRN_MAX_CONST_DATA_BYTES, &words)) {
        set_err(err_buf, err_cap, "AIRN local variable byte_size %u exceeds cap", bsz);
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
#ifdef AIRN_MESA_BUILD
      uint32_t eff_bsz = bsz > 0u ? bsz : 4u;
      local_byte_len[li] = eff_bsz;
      local_vars[li] = nir_local_variable_create(
          nb.impl, glsl_array_type(glsl_uint_type(), words, 4u), "airn_local");
#endif
    }
    for (uint32_t phi = 0; phi < num_phis; ++phi) {
      uint32_t pid = 0, pty = 0;
      if (!cur_read_u32(&cur, &pid) || !cur_read_u32(&cur, &pty) || pid != phi ||
          pty >= hdr.num_types) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      phi_type[phi] = pty;
#ifdef AIRN_MESA_BUILD
      airn_mesa_phi_init(&mc, phi, &types[pty]);
#endif
    }

    airn_cfg_frame_t cfg_stack[AIRN_MAX_CFG_DEPTH];
    uint32_t active_scopes[AIRN_MAX_CFG_DEPTH + 1u];
    active_scopes[0] = 0u;
    uint32_t next_scope_id = 1u;
    uint32_t cfg_depth = 0u;
#ifdef AIRN_MESA_BUILD
    nir_def *switch_cond_stack[AIRN_MAX_CFG_DEPTH];
    memset(switch_cond_stack, 0, sizeof(switch_cond_stack));
#endif

    for (uint32_t ii = 0; ii < num_insts; ++ii) {
      uint32_t op_sub = 0, result_ssa = 0, type_id = 0, num_extra = 0;
      if (!cur_read_u32(&cur, &op_sub) || !cur_read_u32(&cur, &result_ssa) ||
          !cur_read_u32(&cur, &type_id) || !cur_read_u32(&cur, &num_extra)) {
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      uint16_t opcode = (uint16_t)(op_sub & 0xFFFFu);
      uint16_t subop = (uint16_t)(op_sub >> 16);
      if (opcode == 0u || opcode > AIRN_OP_MAX || type_id >= hdr.num_types ||
          num_extra > AIRN_MAX_EXTRA_WORDS) {
        set_err(err_buf, err_cap, "AIRN bad instruction header op=%u extra=%u", opcode, num_extra);
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }
      for (uint32_t ei = 0; ei < num_extra; ++ei) {
        if (!cur_read_u32(&cur, &extra[ei])) { st = AIRN_ERR_BOUNDS; goto cleanup; }
      }

      const airn_type_desc_t *res_td = &types[type_id];
#ifdef AIRN_MESA_BUILD
      if (airn_type_is_bf16(&mc, res_td)) {
        set_err(err_buf, err_cap, "BF16 is unsupported in AIRN Mesa lowering");
        st = AIRN_ERR_TYPE; goto cleanup;
      }
#endif
      switch (opcode) {
      case AIRN_OP_CONST:
        if (num_extra != 1u || extra[0] >= hdr.num_consts) { st = AIRN_ERR_BOUNDS; goto cleanup; }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_LOAD_CONST, extra[0], result_ssa, 0, 0, 0, res_td->byte_size)) {
          st = AIRN_ERR_OOM; goto cleanup;
        }
#else
        if (result_ssa < num_ssa_defs) {
          ssa_defs[result_ssa] = airn_mesa_emit_const(&mc, extra[0], res_td, result_ssa);
        }
#endif
        break;
      case AIRN_OP_ALLOCA:
        if (num_extra != 1u || extra[0] >= num_locals) { st = AIRN_ERR_BOUNDS; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        if (result_ssa < num_ssa_defs) {
          ssa_ptrs[result_ssa].space = AIRN_SPACE_LOCAL;
          ssa_ptrs[result_ssa].obj_id = nir_imm_int(&nb, extra[0]);
          ssa_ptrs[result_ssa].base_va = nir_imm_int64(&nb, 0);
          ssa_ptrs[result_ssa].byte_len = nir_imm_int64(&nb, local_byte_len[extra[0]]);
          ssa_ptrs[result_ssa].access = nir_imm_int(&nb, 3);
          ssa_ptrs[result_ssa].offset = nir_imm_int64(&nb, 0);
          ssa_ptrs[result_ssa].budget = nir_imm_int64(&nb, 0);
          ssa_ptrs[result_ssa].valid = true;
        }
#endif
        break;
      case AIRN_OP_GLOBAL_ADDR:
        if (num_extra != 1u || extra[0] >= hdr.num_globals) { st = AIRN_ERR_BOUNDS; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        if (result_ssa < num_ssa_defs) {
          uint32_t gi = extra[0];
          ssa_ptrs[result_ssa].space = globals[gi].space;
          ssa_ptrs[result_ssa].base_va = nir_imm_int64(&nb, global_shared_off[gi]);
          ssa_ptrs[result_ssa].byte_len = nir_imm_int64(&nb, global_byte_len[gi]);
          ssa_ptrs[result_ssa].access = nir_imm_int(&nb, AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE);
          ssa_ptrs[result_ssa].offset = nir_imm_int64(&nb, 0);
          ssa_ptrs[result_ssa].obj_id = nir_imm_int(&nb, gi);
          ssa_ptrs[result_ssa].budget = (globals[gi].space == AIRN_SPACE_WORKGROUP)
                                            ? mc.static_shared_bytes
                                            : nir_imm_int64(&nb, 0);
          ssa_ptrs[result_ssa].valid = true;
        }
#endif
        break;
      case AIRN_OP_BINOP:
      case AIRN_OP_CMP:
      case AIRN_OP_EXTRACT_ELEM:
        if (num_extra != 2u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, opcode == AIRN_OP_CMP ? MOCK_NIR_CMP : MOCK_NIR_ALU, subop, result_ssa,
                       0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          nir_def *l = ssa_defs[extra[0]], *r = ssa_defs[extra[1]];
          if (!l || !r) { st = AIRN_ERR_SSA; goto cleanup; }
          if (opcode == AIRN_OP_BINOP) ssa_defs[result_ssa] = airn_mesa_emit_binop(&nb, subop, l, r);
          else if (opcode == AIRN_OP_CMP) ssa_defs[result_ssa] = airn_mesa_emit_cmp(&nb, subop, l, r);
          else ssa_defs[result_ssa] = nir_vector_extract(&nb, l, r);
          if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
        }
#endif
        break;
      case AIRN_OP_UNOP:
      case AIRN_OP_CAST:
      case AIRN_OP_FREEZE:
        if (num_extra != 1u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, opcode == AIRN_OP_CAST ? MOCK_NIR_CAST : MOCK_NIR_ALU, subop,
                       result_ssa, 0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          if (res_td->kind == AIRN_TY_PTR && ssa_ptrs[extra[0]].valid) {
            ssa_ptrs[result_ssa] = ssa_ptrs[extra[0]];
          } else {
            nir_def *op0 = ssa_defs[extra[0]];
            if (!op0) { st = AIRN_ERR_SSA; goto cleanup; }
            if (opcode == AIRN_OP_UNOP) ssa_defs[result_ssa] = nir_fneg(&nb, op0);
            else if (opcode == AIRN_OP_CAST) ssa_defs[result_ssa] = airn_mesa_emit_cast(&nb, subop, res_td, op0);
            else ssa_defs[result_ssa] = op0;
            if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
          }
        }
#endif
        break;
      case AIRN_OP_SELECT:
      case AIRN_OP_INSERT_ELEM:
      case AIRN_OP_SHUFFLE_VEC:
        if (num_extra != 3u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[2], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, opcode == AIRN_OP_SELECT ? MOCK_NIR_SELECT : MOCK_NIR_ALU, subop,
                       result_ssa, 0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          if (opcode == AIRN_OP_SELECT && res_td->kind == AIRN_TY_PTR) {
            nir_def *cond = ssa_defs[extra[0]];
            if (!cond) { st = AIRN_ERR_SSA; goto cleanup; }
            airn_mesa_ptr_t pt = ssa_ptrs[extra[1]].valid ? ssa_ptrs[extra[1]] : airn_mesa_null_ptr(&nb, AIRN_SPACE_NULL);
            airn_mesa_ptr_t pf = ssa_ptrs[extra[2]].valid ? ssa_ptrs[extra[2]] : airn_mesa_null_ptr(&nb, AIRN_SPACE_NULL);
            uint32_t eff_sp = (pt.space != AIRN_SPACE_NULL) ? pt.space : pf.space;
            if (pt.space != AIRN_SPACE_NULL && pf.space != AIRN_SPACE_NULL && pt.space != pf.space) {
              st = AIRN_ERR_TYPE; goto cleanup;
            }
            ssa_ptrs[result_ssa].base_va = nir_bcsel(&nb, cond, pt.base_va, pf.base_va);
            ssa_ptrs[result_ssa].byte_len = nir_bcsel(&nb, cond, pt.byte_len, pf.byte_len);
            ssa_ptrs[result_ssa].access = nir_bcsel(&nb, cond, pt.access, pf.access);
            ssa_ptrs[result_ssa].offset = nir_bcsel(&nb, cond, pt.offset, pf.offset);
            ssa_ptrs[result_ssa].obj_id = nir_bcsel(&nb, cond, pt.obj_id, pf.obj_id);
            ssa_ptrs[result_ssa].budget = nir_bcsel(&nb, cond,
                pt.budget ? pt.budget : nir_imm_int64(&nb, 0),
                pf.budget ? pf.budget : nir_imm_int64(&nb, 0));
            ssa_ptrs[result_ssa].space = eff_sp;
            ssa_ptrs[result_ssa].valid = true;
          } else if (opcode == AIRN_OP_SHUFFLE_VEC) {
            ssa_defs[result_ssa] = airn_mesa_emit_shuffle_vec(&mc, extra[0], extra[1], extra[2], res_td);
            if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
          } else {
            nir_def *a = ssa_defs[extra[0]], *bv = ssa_defs[extra[1]], *cv = ssa_defs[extra[2]];
            if (!a || !bv || !cv) { st = AIRN_ERR_SSA; goto cleanup; }
            ssa_defs[result_ssa] = (opcode == AIRN_OP_SELECT) ? nir_bcsel(&nb, a, bv, cv)
                                                              : nir_vector_insert(&nb, a, bv, cv);
          }
        }
#endif
        break;
      case AIRN_OP_LOAD: {
        if (num_extra != 7u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        uint32_t space = extra[1], align_mul = extra[4], align_off = extra[5];
        if (space > AIRN_SPACE_NULL || types[ssa_type[extra[0]]].kind != AIRN_TY_PTR ||
            !is_pow2_u32(align_mul) || align_off >= align_mul) {
          st = AIRN_ERR_TYPE; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        airn_mock_nir_op_kind_t lk = (space == AIRN_SPACE_WORKGROUP) ? MOCK_NIR_LOAD_SHARED
            : (space == AIRN_SPACE_LOCAL) ? MOCK_NIR_LOAD_LOCAL : MOCK_NIR_LOAD_GLOBAL;
        if (lk != MOCK_NIR_LOAD_LOCAL &&
            !mock_emit(out, MOCK_NIR_BOUNDS_CHECK, space, AIRN_NO_SSA, align_mul, align_off,
                       AIRN_ROOT_BUF_ACCESS_READ, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
        if (!mock_emit(out, lk, subop, result_ssa, align_mul, align_off, AIRN_ROOT_BUF_ACCESS_READ,
                       res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          ssa_defs[result_ssa] = airn_mesa_guarded_load(
              &mc, &ssa_ptrs[extra[0]], res_td, align_mul, align_off, subop != 0u);
          if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
        }
#endif
        break;
      }
      case AIRN_OP_STORE:
      case AIRN_OP_ATOMIC_RMW: {
        if (num_extra != 8u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        uint32_t space = extra[2], align_mul = extra[5], align_off = extra[6];
        if (space > AIRN_SPACE_NULL || types[ssa_type[extra[0]]].kind != AIRN_TY_PTR ||
            !is_pow2_u32(align_mul) || align_off >= align_mul) {
          st = AIRN_ERR_TYPE; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        uint32_t val_bytes = types[ssa_type[extra[1]]].byte_size;
        uint32_t req = (opcode == AIRN_OP_ATOMIC_RMW)
                           ? (AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE)
                           : AIRN_ROOT_BUF_ACCESS_WRITE;
        airn_mock_nir_op_kind_t sk = MOCK_NIR_STORE_LOCAL;
        if (space == AIRN_SPACE_DEVICE || space == AIRN_SPACE_CONSTANT) {
          sk = (opcode == AIRN_OP_ATOMIC_RMW) ? MOCK_NIR_GLOBAL_ATOMIC : MOCK_NIR_STORE_GLOBAL;
        } else if (space == AIRN_SPACE_WORKGROUP) {
          sk = (opcode == AIRN_OP_ATOMIC_RMW) ? MOCK_NIR_SHARED_ATOMIC : MOCK_NIR_STORE_SHARED;
        }
        if (sk != MOCK_NIR_STORE_LOCAL &&
            !mock_emit(out, MOCK_NIR_BOUNDS_CHECK, space, AIRN_NO_SSA, align_mul, align_off, req,
                       val_bytes)) { st = AIRN_ERR_OOM; goto cleanup; }
        if (!mock_emit(out, sk, subop, result_ssa, align_mul, align_off, req, val_bytes)) {
          st = AIRN_ERR_OOM; goto cleanup;
        }
#else
        if (opcode == AIRN_OP_STORE) {
          if (!airn_mesa_guarded_store(&mc, &ssa_ptrs[extra[0]], ssa_defs[extra[1]],
                                       align_mul, align_off, subop != 0u)) {
            st = AIRN_ERR_TYPE; goto cleanup;
          }
        } else if (result_ssa < num_ssa_defs) {
          ssa_defs[result_ssa] = airn_mesa_guarded_atomic(&mc, &ssa_ptrs[extra[0]], res_td, subop,
                                                          ssa_defs[extra[1]]);
        }
#endif
        break;
      }
      case AIRN_OP_ATOMIC_CAS:
        if (num_extra != 8u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[2], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        if (types[ssa_type[extra[0]]].kind != AIRN_TY_PTR ||
            types[ssa_type[extra[1]]].kind != AIRN_TY_PTR || !is_pow2_u32(extra[6]) ||
            extra[7] >= extra[6]) {
          st = AIRN_ERR_TYPE; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_BOUNDS_CHECK, extra[3], AIRN_NO_SSA, extra[6], extra[7],
                       AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE, 4) ||
            !mock_emit(out, extra[3] == AIRN_SPACE_WORKGROUP ? MOCK_NIR_SHARED_ATOMIC : MOCK_NIR_GLOBAL_ATOMIC,
                       100u, result_ssa, extra[6], extra[7],
                       AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE, 4)) {
          st = AIRN_ERR_OOM; goto cleanup;
        }
#else
        if (result_ssa < num_ssa_defs) {
          ssa_defs[result_ssa] =
              airn_mesa_guarded_cas(&mc, &ssa_ptrs[extra[0]], &ssa_ptrs[extra[1]], ssa_defs[extra[2]]);
        }
#endif
        break;
      case AIRN_OP_GEP:
        if (num_extra < 3u || extra[1] >= hdr.num_types ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        if (types[ssa_type[extra[0]]].kind != AIRN_TY_PTR) { st = AIRN_ERR_TYPE; goto cleanup; }
        for (uint32_t gi = 3u; gi < num_extra; ++gi) {
          if (!check_ssa_dom(extra[gi], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
            st = AIRN_ERR_SSA; goto cleanup;
          }
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_ALU, 0, result_ssa, 0, 0, 0, 8)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          airn_mesa_emit_gep(&mc, result_ssa, extra[0], extra[1], extra[2], &extra[3], num_extra - 3u);
        }
#endif
        break;
      case AIRN_OP_EXTRACT_VAL:
        if (num_extra < 2u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifdef AIRN_MESA_BUILD
        if (result_ssa < num_ssa_defs) {
          nir_def *agg = ssa_defs[extra[0]];
          if (num_extra == 2u && agg && extra[1] < agg->num_components) {
            ssa_defs[result_ssa] = nir_channel(&nb, agg, extra[1]);
          } else {
            st = AIRN_ERR_TYPE; goto cleanup;
          }
        }
#endif
        break;
      case AIRN_OP_INSERT_VAL:
        if (num_extra < 3u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifdef AIRN_MESA_BUILD
        if (result_ssa < num_ssa_defs) {
          nir_def *agg = ssa_defs[extra[0]], *el = ssa_defs[extra[1]];
          if (num_extra == 3u && agg && el && extra[2] < agg->num_components) {
            ssa_defs[result_ssa] = nir_vector_insert(&nb, agg, el, nir_imm_int(&nb, extra[2]));
          } else {
            st = AIRN_ERR_TYPE; goto cleanup;
          }
        }
#endif
        break;
      case AIRN_OP_MATH:
        if (num_extra == 0u || num_extra > 3u) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        for (uint32_t mi = 0u; mi < num_extra; ++mi) {
          if (!check_ssa_dom(extra[mi], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
            st = AIRN_ERR_SSA; goto cleanup;
          }
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_MATH, subop, result_ssa, 0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          nir_def *margs[3] = {NULL, NULL, NULL};
          for (uint32_t mi = 0u; mi < num_extra; ++mi) {
            margs[mi] = ssa_defs[extra[mi]];
            if (!margs[mi]) { st = AIRN_ERR_SSA; goto cleanup; }
          }
          ssa_defs[result_ssa] = airn_mesa_emit_math(&nb, subop, num_extra, margs);
          if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
        }
#endif
        break;
      case AIRN_OP_BARRIER:
        if (num_extra != 2u || extra[0] > 1u) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        if (extra[0] == 1u &&
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_BARRIER, subop, AIRN_NO_SSA, 0, 0, extra[1], 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_barrier(&nb, .execution_scope = subop == 0u ? SCOPE_WORKGROUP : SCOPE_SUBGROUP,
                    .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                    .memory_modes = nir_var_mem_shared | nir_var_mem_global);
#endif
        break;
      case AIRN_OP_SUBGROUP:
        if (num_extra < 2u || extra[0] > 1u) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        for (uint32_t si = 1u; si < num_extra; ++si) {
          if (!check_ssa_dom(extra[si], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
            st = AIRN_ERR_SSA; goto cleanup;
          }
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_SUBGROUP, subop, result_ssa, 0, 0, extra[0], res_td->byte_size)) {
          st = AIRN_ERR_OOM; goto cleanup;
        }
#else
        if (result_ssa < num_ssa_defs) {
          ssa_defs[result_ssa] =
              airn_mesa_emit_subgroup(&mc, subop, extra[0], res_td, &extra[1], num_extra - 1u);
          if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
        }
#endif
        break;
      case AIRN_OP_READ_BUILTIN:
      case AIRN_OP_READ_FUNC_CONST:
        if (num_extra != 1u) { st = AIRN_ERR_BOUNDS; goto cleanup; }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, opcode == AIRN_OP_READ_BUILTIN ? MOCK_NIR_BUILTIN : MOCK_NIR_FUNC_CONST,
                       extra[0], result_ssa, 0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) {
          if (opcode == AIRN_OP_READ_BUILTIN) {
            ssa_defs[result_ssa] = airn_mesa_emit_builtin(&mc, extra[0], res_td);
            if (!ssa_defs[result_ssa]) { st = AIRN_ERR_TYPE; goto cleanup; }
          } else {
            if (airn_nir_comps(res_td) != 1u) { st = AIRN_ERR_TYPE; goto cleanup; }
            uint64_t val = 0;
            (void)airn_lookup_spec_u64(&mc, extra[0], &val);
            unsigned bs = airn_nir_bits(res_td);
            ssa_defs[result_ssa] = (bs == 1u) ? nir_imm_bool(&nb, val != 0u) : nir_imm_intN_t(&nb, val, bs);
          }
        }
#endif
        break;
      case AIRN_OP_MEMCOPY:
        if (num_extra != 4u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        if (types[ssa_type[extra[0]]].kind != AIRN_TY_PTR ||
            types[ssa_type[extra[1]]].kind != AIRN_TY_PTR) { st = AIRN_ERR_TYPE; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        airn_mesa_emit_memcopy(&mc, extra[0], extra[1], extra[2], extra[3] != 0u);
#endif
        break;
      case AIRN_OP_MEMSET:
        if (num_extra != 3u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        if (types[ssa_type[extra[0]]].kind != AIRN_TY_PTR) { st = AIRN_ERR_TYPE; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        airn_mesa_emit_memset(&mc, extra[0], ssa_defs[extra[1]], extra[2]);
#endif
        break;
      case AIRN_OP_PHI_READ:
        if (num_extra != 1u || extra[0] >= num_phis) { st = AIRN_ERR_BOUNDS; goto cleanup; }
        if (phi_type[extra[0]] != type_id) { st = AIRN_ERR_TYPE; goto cleanup; }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_PHI_READ, extra[0], result_ssa, 0, 0, 0, res_td->byte_size)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        if (result_ssa < num_ssa_defs) airn_mesa_phi_read(&mc, extra[0], result_ssa);
#endif
        break;
      case AIRN_OP_PHI_WRITE:
        if (num_extra != 2u || extra[0] >= num_phis ||
            !check_ssa_dom(extra[1], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth)) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
        if (ssa_type[extra[1]] != phi_type[extra[0]]) { st = AIRN_ERR_TYPE; goto cleanup; }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_PHI_WRITE, extra[0], AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        airn_mesa_phi_write(&mc, extra[0], extra[1]);
#endif
        break;
      case AIRN_OP_IF_BEGIN:
        if (num_extra != 1u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !is_bool_or_int_type(&types[ssa_type[extra[0]]])) {
          st = AIRN_ERR_TYPE; goto cleanup;
        }
        if (cfg_depth >= AIRN_MAX_CFG_DEPTH) { st = AIRN_ERR_CFG; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        if (!ssa_defs[extra[0]]) { st = AIRN_ERR_SSA; goto cleanup; }
        {
          nir_def *c = ssa_defs[extra[0]];
          nir_push_if(&nb, c->bit_size == 1u ? c : nir_ine_imm(&nb, c, 0));
        }
#else
        if (!mock_emit(out, MOCK_NIR_IF_PUSH, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#endif
        cfg_stack[cfg_depth].kind = 0u; cfg_stack[cfg_depth].seen_alt = false;
        cfg_stack[cfg_depth].switch_if_depth = 0u;
        cfg_depth++; active_scopes[cfg_depth] = next_scope_id++;
        break;
      case AIRN_OP_ELSE:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 0u ||
            cfg_stack[cfg_depth - 1u].seen_alt) { st = AIRN_ERR_CFG; goto cleanup; }
        cfg_stack[cfg_depth - 1u].seen_alt = true;
        active_scopes[cfg_depth] = next_scope_id++;
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_IF_ELSE, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_push_else(&nb, NULL);
#endif
        break;
      case AIRN_OP_IF_END:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 0u) { st = AIRN_ERR_CFG; goto cleanup; }
        cfg_depth--;
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_IF_POP, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_pop_if(&nb, NULL);
#endif
        break;
      case AIRN_OP_LOOP_BEGIN:
        if (cfg_depth >= AIRN_MAX_CFG_DEPTH) { st = AIRN_ERR_CFG; goto cleanup; }
        cfg_stack[cfg_depth].kind = 1u; cfg_stack[cfg_depth].seen_alt = false;
        cfg_stack[cfg_depth].switch_if_depth = 0u;
        cfg_depth++; active_scopes[cfg_depth] = next_scope_id++;
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_LOOP_PUSH, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        airn_mesa_push_loop(&nb);
#endif
        break;
      case AIRN_OP_LOOP_END:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 1u) { st = AIRN_ERR_CFG; goto cleanup; }
        cfg_depth--;
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_LOOP_POP, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_pop_loop(&nb, NULL);
#endif
        break;
      case AIRN_OP_SWITCH_BEGIN:
        if (num_extra != 1u ||
            !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth) ||
            !is_bool_or_int_type(&types[ssa_type[extra[0]]]) || cfg_depth >= AIRN_MAX_CFG_DEPTH) {
          st = AIRN_ERR_CFG; goto cleanup;
        }
#ifdef AIRN_MESA_BUILD
        if (!ssa_defs[extra[0]]) { st = AIRN_ERR_SSA; goto cleanup; }
        switch_cond_stack[cfg_depth] = ssa_defs[extra[0]];
#endif
        cfg_stack[cfg_depth].kind = 2u; cfg_stack[cfg_depth].seen_alt = false;
        cfg_stack[cfg_depth].switch_if_depth = 0u;
        cfg_depth++; active_scopes[cfg_depth] = next_scope_id++;
        break;
      case AIRN_OP_SWITCH_CASE:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 2u || num_extra == 0u ||
            (num_extra & 1u) != 0u) { st = AIRN_ERR_CFG; goto cleanup; }
        active_scopes[cfg_depth] = next_scope_id++;
#ifdef AIRN_MESA_BUILD
        {
          if (cfg_stack[cfg_depth - 1u].switch_if_depth > 0u) nir_push_else(&nb, NULL);
          nir_def *sel = switch_cond_stack[cfg_depth - 1u];
          nir_def *match = nir_imm_false(&nb);
          for (uint32_t ci = 0; ci < num_extra; ci += 2u) {
            uint64_t cv = (uint64_t)extra[ci] | ((uint64_t)extra[ci + 1u] << 32);
            match = nir_ior(&nb, match, nir_ieq(&nb, sel, nir_imm_intN_t(&nb, cv, sel->bit_size)));
          }
          nir_push_if(&nb, match);
          cfg_stack[cfg_depth - 1u].switch_if_depth++;
        }
#endif
        break;
      case AIRN_OP_SWITCH_DEFAULT:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 2u ||
            cfg_stack[cfg_depth - 1u].seen_alt) { st = AIRN_ERR_CFG; goto cleanup; }
        cfg_stack[cfg_depth - 1u].seen_alt = true;
        active_scopes[cfg_depth] = next_scope_id++;
#ifdef AIRN_MESA_BUILD
        if (cfg_stack[cfg_depth - 1u].switch_if_depth > 0u) nir_push_else(&nb, NULL);
#endif
        break;
      case AIRN_OP_SWITCH_END:
        if (cfg_depth == 0u || cfg_stack[cfg_depth - 1u].kind != 2u) { st = AIRN_ERR_CFG; goto cleanup; }
#ifdef AIRN_MESA_BUILD
        while (cfg_stack[cfg_depth - 1u].switch_if_depth > 0u) {
          nir_pop_if(&nb, NULL);
          cfg_stack[cfg_depth - 1u].switch_if_depth--;
        }
#endif
        cfg_depth--;
        break;
      case AIRN_OP_BREAK:
      case AIRN_OP_CONTINUE: {
        bool in_loop = false;
        for (uint32_t d = 0u; d < cfg_depth; ++d) {
          if (cfg_stack[d].kind == 1u) { in_loop = true; break; }
        }
        if (!in_loop) { st = AIRN_ERR_CFG; goto cleanup; }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, opcode == AIRN_OP_BREAK ? MOCK_NIR_BREAK : MOCK_NIR_CONTINUE, 0,
                       AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_jump(&nb, opcode == AIRN_OP_BREAK ? nir_jump_break : nir_jump_continue);
#endif
        break;
      }
      case AIRN_OP_FENCE:
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_FENCE, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_barrier(&nb, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
                    .memory_semantics = NIR_MEMORY_ACQ_REL,
                    .memory_modes = nir_var_mem_global | nir_var_mem_shared);
#endif
        break;
      case AIRN_OP_RETURN:
        if (num_extra > 1u ||
            (num_extra == 1u &&
             !check_ssa_dom(extra[0], ssa_defined, ssa_scope, num_ssa_defs, active_scopes, cfg_depth))) {
          st = AIRN_ERR_SSA; goto cleanup;
        }
#ifndef AIRN_MESA_BUILD
        if (!mock_emit(out, MOCK_NIR_RETURN, 0, AIRN_NO_SSA, 0, 0, 0, 0)) { st = AIRN_ERR_OOM; goto cleanup; }
#else
        nir_jump(&nb, nir_jump_return);
#endif
        break;
      case AIRN_OP_UNREACHABLE:
        break;
      default:
        st = AIRN_ERR_BOUNDS; goto cleanup;
      }

      if (result_ssa != AIRN_NO_SSA) {
        if (result_ssa >= num_ssa_defs || ssa_defined[result_ssa] != 0u) {
          set_err(err_buf, err_cap, "AIRN duplicate/OOB SSA def %u", result_ssa);
          st = AIRN_ERR_SSA; goto cleanup;
        }
        ssa_defined[result_ssa] = 1u;
        ssa_scope[result_ssa] = active_scopes[cfg_depth];
        ssa_type[result_ssa] = type_id;
      }
    }

    if (cfg_depth != 0u) {
      set_err(err_buf, err_cap, "AIRN unclosed CFG depth %u", cfg_depth);
      st = AIRN_ERR_CFG; goto cleanup;
    }
  }

  if (!has_entry || cur.pos != cur.len) {
    set_err(err_buf, err_cap, "AIRN missing entry or trailing bytes (%zu != %zu)", cur.pos, cur.len);
    st = AIRN_ERR_BOUNDS; goto cleanup;
  }

#ifdef AIRN_MESA_BUILD
#ifdef AIRN_MESA_26_SPEC
  nir_lower_continue_constructs(nir);
  nir_opt_dce(nir);
#endif
  *out_nir = nir;
  nir = NULL;
#endif

cleanup:
  free(types); free(struct_fields); free(consts); free(globals); free(bindings);
  free(tg_slots); free(ssa_defined); free(ssa_scope); free(ssa_type); free(phi_type); free(extra);
#ifdef AIRN_MESA_BUILD
  free(ssa_defs); free(ssa_ptrs); free(ssa_const_i64); free(ssa_const_id); free(ssa_has_const);
  free(phi_vars); free(phi_ptrs); free(local_vars); free(local_byte_len);
  free(global_const_vars); free(global_shared_off); free(global_byte_len);
  if (nir) ralloc_free(nir);
#else
  if (st != AIRN_OK) airn_mock_nir_free(out);
#endif
  return st;
}

#ifdef AIRN_MESA_BUILD
#if defined(AIRN_MESA_26_SPEC)
nir_shader *airn_to_nir(const uint32_t *words,
                        size_t word_count,
                        const struct nir_spirv_specialization *spec,
                        airn_mesa_stage_t stage,
                        const char *entry_point_name,
                        const struct spirv_to_nir_options *options,
                        const nir_shader_compiler_options *nir_options) {
  if (!words || word_count < (AIRN_HEADER_BYTES / 4u) ||
      word_count > (AIRN_MAX_BLOB_BYTES / 4u) || stage != MESA_SHADER_COMPUTE) {
    return NULL;
  }
  nir_shader *nir = NULL;
  char err[256] = {0};
  airn_status_t st = decode_airn_internal((const uint8_t *)words, word_count * 4u, spec, 0u,
                                          entry_point_name, options, nir_options, &nir, err,
                                          sizeof(err));
  return st == AIRN_OK ? nir : NULL;
}
#else
nir_shader *airn_to_nir(const uint32_t *words,
                        size_t word_count,
                        const struct nir_spirv_specialization *spec,
                        unsigned num_spec,
                        airn_mesa_stage_t stage,
                        const char *entry_point_name,
                        const struct spirv_to_nir_options *options,
                        const nir_shader_compiler_options *nir_options) {
  if (!words || word_count < (AIRN_HEADER_BYTES / 4u) ||
      word_count > (AIRN_MAX_BLOB_BYTES / 4u) || stage != MESA_SHADER_COMPUTE) {
    return NULL;
  }
  nir_shader *nir = NULL;
  char err[256] = {0};
  airn_status_t st = decode_airn_internal((const uint8_t *)words, word_count * 4u, spec, num_spec,
                                          entry_point_name, options, nir_options, &nir, err,
                                          sizeof(err));
  return st == AIRN_OK ? nir : NULL;
}
#endif
#else
airn_status_t airn_decode_to_mock_nir(const uint8_t *blob,
                                      size_t blob_len,
                                      airn_mock_nir_shader_t *out,
                                      char *err_buf,
                                      size_t err_cap) {
  if (!out) {
    set_err(err_buf, err_cap, "out shader pointer is null");
    return AIRN_ERR_INVALID_ARG;
  }
  /* Zero output immediately so cleanup never frees uninitialized stack pointers. */
  memset(out, 0, sizeof(*out));
  return decode_airn_internal(blob, blob_len, out, err_buf, err_cap);
}
#endif
