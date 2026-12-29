/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Complete Mesa nir_builder lowering helpers for AIRN v1 instructions.
 * Included exclusively by mesa/airn_to_nir.c when AIRN_MESA_BUILD is defined.
 */
#ifndef AIRN_NIR_EMIT_H
#define AIRN_NIR_EMIT_H

#include "airn_format.h"

#include <string.h>

#ifndef AIRN_TEST_STUB_NIR
#include "compiler/nir/nir_builder.h"
#ifdef AIRN_MESA_26_SPEC
#include "compiler/nir/nir_control_flow.h"
#endif
#endif

#ifdef AIRN_MESA_26_SPEC
#define AIRN_NIR_LOAD_GLOBAL(b, comps, bs, addr, ...) \
  nir_load_global((b), (comps), (bs), (addr), __VA_ARGS__)
#define AIRN_NIR_STORE_GLOBAL(b, val, addr, ...) \
  nir_store_global((b), (val), (addr), __VA_ARGS__)
#else
#define AIRN_NIR_LOAD_GLOBAL(b, comps, bs, addr, ...) \
  nir_build_load_global((b), (comps), (bs), (addr), __VA_ARGS__)
#define AIRN_NIR_STORE_GLOBAL(b, val, addr, ...) \
  nir_build_store_global((b), (val), (addr), __VA_ARGS__)
#endif

static inline void airn_mesa_push_loop(nir_builder *b) {
#ifdef AIRN_MESA_26_SPEC
  nir_loop *lp = nir_push_loop(b);
  nir_loop_add_continue_construct(lp);
#else
  (void)nir_push_loop(b);
#endif
}

typedef struct airn_mesa_ptr {
  nir_def *base_va;   /* u64 for device/shared/static_wg; 0 for local/null */
  nir_def *byte_len;  /* u64 slot/object byte length */
  nir_def *access;    /* u32 access flags */
  nir_def *offset;    /* u64 byte offset (prevents 32-bit GEP wraparound) */
  nir_def *obj_id;    /* u32 local_id or global_idx for local/private_const */
  nir_def *budget;    /* u64 runtime shared budget for workgroup pointers */
  uint32_t space;
  bool valid;
} airn_mesa_ptr_t;

typedef struct airn_mesa_phi_ptr {
  nir_variable *base_va;
  nir_variable *byte_len;
  nir_variable *access;
  nir_variable *offset;
  nir_variable *obj_id;
  nir_variable *budget;
  uint32_t space;
  bool is_ptr;
} airn_mesa_phi_ptr_t;

typedef struct airn_mesa_const_view {
  uint32_t type_id;
  uint32_t kind;
  uint64_t val_lo;
  uint64_t val_hi;
  const uint8_t *data_ptr;
  size_t data_len;
} airn_mesa_const_view_t;

typedef struct airn_mesa_ctx {
  nir_builder *b;
  const airn_type_desc_t *types;
  uint32_t num_types;
  const uint32_t *struct_fields;
  uint32_t num_struct_fields;
  const airn_mesa_const_view_t *consts;
  uint32_t num_consts;
  const struct nir_spirv_specialization *spec;
  unsigned num_spec;
  nir_def *pc_root_va;
  nir_def *pc_num_bufs;
  nir_def *pc_flags;
  nir_def *dyn_tg_total_bytes;   /* u64 runtime dynamic TG budget (excludes static globals) */
  nir_def *static_shared_bytes;  /* u64 total shared size including static globals */
  nir_def **ssa_defs;
  airn_mesa_ptr_t *ssa_ptrs;
  int64_t *ssa_const_i64;
  uint32_t *ssa_const_id;
  uint8_t *ssa_has_const;
  nir_variable **phi_vars;
  airn_mesa_phi_ptr_t *phi_ptrs;
  nir_variable **local_vars;
  uint32_t *local_byte_len;
  nir_variable **global_const_vars;
  uint32_t *global_shared_off;
  uint32_t *global_byte_len;
  uint32_t num_ssa_defs;
  uint32_t num_phis;
  uint32_t num_locals;
  uint32_t num_globals;
} airn_mesa_ctx_t;

static unsigned airn_nir_comps(const airn_type_desc_t *td) {
  if (td->kind == AIRN_TY_VEC && td->vec_len >= 2u && td->vec_len <= 16u) {
    return td->vec_len;
  }
  return 1u;
}

static unsigned airn_nir_bits(const airn_type_desc_t *td) {
  if (td->bit_size == 1u || td->bit_size == 8u || td->bit_size == 16u || td->bit_size == 32u ||
      td->bit_size == 64u) {
    return td->bit_size;
  }
  return 32u;
}

static bool airn_type_is_bf16(const airn_mesa_ctx_t *mc, const airn_type_desc_t *td) {
  if (td->kind == AIRN_TY_FLOAT && td->sub_kind == 1u) {
    return true;
  }
  if (td->kind == AIRN_TY_VEC && td->elem_type < mc->num_types) {
    const airn_type_desc_t *et = &mc->types[td->elem_type];
    return et->kind == AIRN_TY_FLOAT && et->sub_kind == 1u;
  }
  return false;
}

static const struct glsl_type *airn_mesa_glsl_type(const airn_type_desc_t *td) {
  unsigned comps = airn_nir_comps(td);
  unsigned bs = airn_nir_bits(td);
  enum glsl_base_type base = GLSL_TYPE_UINT;
  if (bs == 1u) base = GLSL_TYPE_BOOL;
  else if (bs == 8u) base = GLSL_TYPE_UINT8;
  else if (bs == 16u) base = GLSL_TYPE_UINT16;
  else if (bs == 64u) base = GLSL_TYPE_UINT64;
  return glsl_vector_type(base, comps);
}

static uint32_t airn_type_align(const airn_type_desc_t *types,
                                uint32_t num_types,
                                const uint32_t *sfields,
                                uint32_t num_sfields,
                                uint32_t tid,
                                uint32_t depth) {
  if (tid >= num_types || depth > 16u) return 4u;
  const airn_type_desc_t *td = &types[tid];
  switch (td->kind) {
  case AIRN_TY_BOOL: return 1u;
  case AIRN_TY_UINT:
  case AIRN_TY_SINT:
  case AIRN_TY_FLOAT: return td->byte_size > 0u ? td->byte_size : 4u;
  case AIRN_TY_PTR: return 8u;
  case AIRN_TY_VEC: {
    uint32_t eb = td->bit_size >= 8u ? (uint32_t)(td->bit_size / 8u) : 1u;
    uint32_t lane = (td->vec_len == 3u) ? 4u : td->vec_len;
    uint32_t al = eb * (lane > 0u ? lane : 1u);
    /* Match air2_lower::lir_type_layout cap at 16 bytes. */
    if (al > 16u) al = 16u;
    return al > 0u ? al : 1u;
  }
  case AIRN_TY_ARRAY:
    return airn_type_align(types, num_types, sfields, num_sfields, td->elem_type, depth + 1u);
  case AIRN_TY_STRUCT: {
    if (td->sub_kind != 0u) return 1u;
    uint32_t ma = 1u;
    for (uint32_t i = 0; i < td->count && td->elem_type + i < num_sfields; ++i) {
      uint32_t fa = airn_type_align(types, num_types, sfields, num_sfields,
                                    sfields[td->elem_type + i], depth + 1u);
      if (fa > ma) ma = fa;
    }
    return ma;
  }
  default: return 4u;
  }
}

static bool airn_lookup_spec_u64_raw(const struct nir_spirv_specialization *spec,
                                     unsigned num_spec,
                                     uint32_t spec_id,
                                     uint64_t *out) {
#ifdef AIRN_MESA_26_SPEC
  (void)num_spec;
  if (!spec || !spec->entries) return false;
  for (uint32_t i = 0; i < spec->num_entries; ++i) {
    if (spec->entries[i].id == spec_id && spec->entries[i].data) {
      uint64_t val = 0;
      uint32_t sz = spec->entries[i].size;
      if (sz > sizeof(val)) sz = sizeof(val);
      memcpy(&val, spec->entries[i].data, sz);
      *out = val;
      return true;
    }
  }
  return false;
#else
  if (!spec) return false;
  for (unsigned i = 0; i < num_spec; ++i) {
    if (spec[i].id == spec_id) {
      *out = spec[i].value.u64;
      return true;
    }
  }
  return false;
#endif
}

/* Match Vulkan vk_spec_info_to_nir_spirv: defined_on_module is an output flag, NOT an input filter. */
static bool airn_lookup_spec_u64(const airn_mesa_ctx_t *mc, uint32_t spec_id, uint64_t *out) {
  return airn_lookup_spec_u64_raw(mc->spec, mc->num_spec, spec_id, out);
}

static airn_mesa_ptr_t airn_mesa_null_ptr(nir_builder *b, uint32_t space) {
  airn_mesa_ptr_t p;
  p.base_va = nir_imm_int64(b, 0);
  p.byte_len = nir_imm_int64(b, 0);
  p.access = nir_imm_int(b, 0);
  p.offset = nir_imm_int64(b, 0);
  p.obj_id = nir_imm_int(b, UINT32_MAX);
  p.budget = nir_imm_int64(b, 0);
  p.space = space;
  p.valid = true;
  return p;
}

static nir_def *airn_mesa_emit_const(airn_mesa_ctx_t *mc,
                                     uint32_t cid,
                                     const airn_type_desc_t *td,
                                     uint32_t res_ssa) {
  nir_builder *b = mc->b;
  mc->ssa_const_id[res_ssa] = cid + 1u;
  if (td->kind == AIRN_TY_PTR) {
    mc->ssa_ptrs[res_ssa] = airn_mesa_null_ptr(b, AIRN_SPACE_NULL);
    return nir_imm_int64(b, 0);
  }
  unsigned comps = airn_nir_comps(td);
  unsigned bs = airn_nir_bits(td);
  const airn_mesa_const_view_t *c = &mc->consts[cid];
  if (c->kind == AIRN_CONST_SCALAR && comps == 1u) {
    mc->ssa_const_i64[res_ssa] = (int64_t)c->val_lo;
    mc->ssa_has_const[res_ssa] = 1u;
    return (bs == 1u) ? nir_imm_bool(b, c->val_lo != 0u) : nir_imm_intN_t(b, c->val_lo, bs);
  }
  if (c->kind == AIRN_CONST_DATA_BYTES && c->data_ptr && comps >= 2u && comps <= 16u) {
    uint32_t eb = (bs >= 8u) ? (bs / 8u) : 1u;
    nir_def *lanes[16];
    for (unsigned i = 0; i < comps; ++i) {
      uint64_t v = 0;
      size_t off = (size_t)i * (size_t)eb;
      if (off + eb <= c->data_len) {
        for (uint32_t k = 0; k < eb; ++k) v |= ((uint64_t)c->data_ptr[off + k]) << (k * 8u);
      }
      lanes[i] = (bs == 1u) ? nir_imm_bool(b, v != 0u) : nir_imm_intN_t(b, v, bs);
    }
    return nir_vec(b, lanes, comps);
  }
  if (c->kind == AIRN_CONST_ZERO && comps == 1u) {
    mc->ssa_const_i64[res_ssa] = 0;
    mc->ssa_has_const[res_ssa] = 1u;
  }
  return nir_imm_zero(b, comps, bs);
}

/* Overflow-safe 64-bit buffer bounds check using nir_uge (swapped args). */
static nir_def *airn_mesa_buf_bounds_check(nir_builder *b,
                                           const airn_mesa_ptr_t *p,
                                           uint32_t width,
                                           uint32_t req_access) {
  nir_def *c_w = nir_imm_int64(b, (uint64_t)width);
  nir_def *ok_len = nir_uge(b, p->byte_len, c_w);
  nir_def *max_off = nir_isub(b, p->byte_len, c_w);
  nir_def *ok_off = nir_uge(b, max_off, p->offset);
  nir_def *ok_acc = nir_ieq_imm(b, nir_iand_imm(b, p->access, req_access), req_access);
  nir_def *ok_va = nir_ine_imm(b, p->base_va, 0);
  return nir_iand(b, nir_iand(b, ok_len, ok_off), nir_iand(b, ok_acc, ok_va));
}

/* Overflow-safe 64-bit shared bounds check (prevents 32-bit wraparound before narrowing). */
static nir_def *airn_mesa_shared_bounds_check(nir_builder *b,
                                              const airn_mesa_ptr_t *p,
                                              nir_def *budget64,
                                              uint32_t width,
                                              nir_def **out_abs_off32) {
  nir_def *c_w = nir_imm_int64(b, (uint64_t)width);
  nir_def *ok_len = nir_uge(b, p->byte_len, c_w);
  nir_def *max_off = nir_isub(b, p->byte_len, c_w);
  nir_def *ok_off = nir_uge(b, max_off, p->offset);
  nir_def *ok_base = nir_uge(b, budget64, p->base_va);
  nir_def *rem0 = nir_isub(b, budget64, p->base_va);
  nir_def *ok_tot_len = nir_uge(b, rem0, c_w);
  nir_def *rem1 = nir_isub(b, rem0, c_w);
  nir_def *ok_tot_off = nir_uge(b, rem1, p->offset);

  nir_def *abs64 = nir_iadd(b, p->base_va, p->offset);
  *out_abs_off32 = nir_u2u32(b, abs64);
  return nir_iand(b, nir_iand(b, ok_len, ok_off),
                  nir_iand(b, nir_iand(b, ok_base, ok_tot_len), ok_tot_off));
}

static void airn_mesa_load_root_buf(airn_mesa_ctx_t *mc, uint32_t ssa, uint32_t slot) {
  nir_builder *b = mc->b;
  nir_def *z64 = nir_imm_int64(b, 0);
  nir_def *z32 = nir_imm_int(b, 0);
  nir_def *ok = nir_iand(b, nir_ult(b, nir_imm_int(b, slot), mc->pc_num_bufs),
                         nir_ine_imm(b, mc->pc_root_va, 0));
  nir_def *b_va = NULL, *b_len = NULL, *b_acc = NULL;
  nir_push_if(b, ok);
  {
    uint64_t off = (uint64_t)slot * AIRN_ROOT_BLOCK_BUF_STRIDE;
    b_va = AIRN_NIR_LOAD_GLOBAL(b, 1, 64, nir_iadd_imm(b, mc->pc_root_va, off), .align_mul = 8);
    b_len = AIRN_NIR_LOAD_GLOBAL(b, 1, 64, nir_iadd_imm(b, mc->pc_root_va, off + 8u), .align_mul = 8);
    b_acc = AIRN_NIR_LOAD_GLOBAL(b, 1, 32, nir_iadd_imm(b, mc->pc_root_va, off + 16u), .align_mul = 4);
  }
  nir_pop_if(b, NULL);
  mc->ssa_ptrs[ssa].base_va = nir_if_phi(b, b_va, z64);
  mc->ssa_ptrs[ssa].byte_len = nir_if_phi(b, b_len, z64);
  mc->ssa_ptrs[ssa].access = nir_if_phi(b, b_acc, z32);
  mc->ssa_ptrs[ssa].offset = z64;
  mc->ssa_ptrs[ssa].obj_id = nir_imm_int(b, slot);
  mc->ssa_ptrs[ssa].budget = z64;
  mc->ssa_ptrs[ssa].space = AIRN_SPACE_DEVICE;
  mc->ssa_ptrs[ssa].valid = true;
}

static void airn_mesa_load_root_tg(airn_mesa_ctx_t *mc,
                                   uint32_t ssa,
                                   uint32_t slot,
                                   uint32_t fb_base,
                                   uint32_t fb_len) {
  nir_builder *b = mc->b;
  nir_def *def_base = nir_imm_int64(b, fb_base);
  nir_def *def_len = nir_imm_int64(b, fb_len);
  nir_def *has_tg = nir_ine_imm(b, nir_iand_imm(b, mc->pc_flags, AIRN_ROOT_PUSH_FLAG_HAS_TG), 0);
  nir_def *ok = nir_iand(b, has_tg, nir_ine_imm(b, mc->pc_root_va, 0));
  nir_def *t_base = NULL, *t_len = NULL;
  nir_push_if(b, ok);
  {
    uint64_t off_b = (uint64_t)AIRN_ROOT_BLOCK_TG_BASE_OFF + (uint64_t)slot * 4u;
    uint64_t off_l = (uint64_t)AIRN_ROOT_BLOCK_TG_LEN_OFF + (uint64_t)slot * 4u;
    t_base = nir_u2uN(b, AIRN_NIR_LOAD_GLOBAL(b, 1, 32, nir_iadd_imm(b, mc->pc_root_va, off_b), .align_mul = 4), 64);
    t_len = nir_u2uN(b, AIRN_NIR_LOAD_GLOBAL(b, 1, 32, nir_iadd_imm(b, mc->pc_root_va, off_l), .align_mul = 4), 64);
  }
  nir_pop_if(b, NULL);
  mc->ssa_ptrs[ssa].base_va = nir_if_phi(b, t_base, def_base);
  mc->ssa_ptrs[ssa].byte_len = nir_if_phi(b, t_len, def_len);
  mc->ssa_ptrs[ssa].access = nir_imm_int(b, AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE);
  mc->ssa_ptrs[ssa].offset = nir_imm_int64(b, 0);
  mc->ssa_ptrs[ssa].obj_id = nir_imm_int(b, slot);
  mc->ssa_ptrs[ssa].budget = mc->dyn_tg_total_bytes;
  mc->ssa_ptrs[ssa].space = AIRN_SPACE_WORKGROUP;
  mc->ssa_ptrs[ssa].valid = true;
}

static nir_def *airn_mesa_load_dyn_tg_total(nir_builder *b,
                                            nir_def *pc_root_va,
                                            nir_def *pc_flags,
                                            uint32_t budget_bytes) {
  nir_def *cap64 = nir_imm_int64(b, budget_bytes);
  nir_def *has_tg = nir_ine_imm(b, nir_iand_imm(b, pc_flags, AIRN_ROOT_PUSH_FLAG_HAS_TG), 0);
  nir_def *ok = nir_iand(b, has_tg, nir_ine_imm(b, pc_root_va, 0));
  nir_def *ld64 = NULL;
  nir_push_if(b, ok);
  {
    nir_def *ld32 = AIRN_NIR_LOAD_GLOBAL(
        b, 1, 32, nir_iadd_imm(b, pc_root_va, AIRN_ROOT_BLOCK_TG_TOTAL_OFF), .align_mul = 4);
    ld64 = nir_umin(b, nir_u2uN(b, ld32, 64), cap64);
  }
  nir_pop_if(b, NULL);
  return nir_if_phi(b, ld64, cap64);
}

static nir_def *airn_mesa_emit_builtin(airn_mesa_ctx_t *mc,
                                       uint32_t bi_code,
                                       const airn_type_desc_t *td) {
  nir_builder *b = mc->b;
  nir_def *raw = NULL;
  switch (bi_code) {
  case AIRN_BI_GLOBAL_INVOCATION_ID: raw = nir_load_global_invocation_id(b, 32); break;
  case AIRN_BI_LOCAL_INVOCATION_ID: raw = nir_load_local_invocation_id(b); break;
  case AIRN_BI_WORKGROUP_ID: raw = nir_load_workgroup_id(b); break;
  case AIRN_BI_WORKGROUP_SIZE: raw = nir_load_workgroup_size(b); break;
  case AIRN_BI_NUM_WORKGROUPS: raw = nir_load_num_workgroups(b); break;
  case AIRN_BI_GRID_SIZE: {
    nir_def *z3 = nir_imm_zero(b, 3, 32);
    nir_def *ok = nir_ine_imm(b, mc->pc_root_va, 0);
    nir_def *ld = NULL;
    nir_push_if(b, ok);
    {
      ld = AIRN_NIR_LOAD_GLOBAL(
          b, 3, 32, nir_iadd_imm(b, mc->pc_root_va, AIRN_ROOT_BLOCK_GRID_SIZE_OFF), .align_mul = 4);
    }
    nir_pop_if(b, NULL);
    raw = nir_if_phi(b, ld, z3);
    break;
  }
  case AIRN_BI_LOCAL_INVOCATION_INDEX: raw = nir_load_local_invocation_index(b); break;
  case AIRN_BI_SUBGROUP_LOCAL_INVOCATION_ID: raw = nir_load_subgroup_invocation(b); break;
  case AIRN_BI_SUBGROUP_SIZE: raw = nir_load_subgroup_size(b); break;
  case AIRN_BI_SUBGROUP_ID: raw = nir_load_subgroup_id(b); break;
  case AIRN_BI_NUM_SUBGROUPS: raw = nir_load_num_subgroups(b); break;
  default: return NULL;
  }
  unsigned want_c = airn_nir_comps(td);
  unsigned want_b = airn_nir_bits(td);
  if (raw->num_components > want_c) raw = nir_trim_vector(b, raw, want_c);
  if (raw->bit_size != want_b) raw = nir_u2uN(b, raw, want_b);
  return raw;
}

static nir_def *airn_mesa_emit_binop(nir_builder *b, uint16_t subop, nir_def *l, nir_def *r) {
  switch (subop) {
  case 0: return nir_iadd(b, l, r);
  case 1: return nir_isub(b, l, r);
  case 2: return nir_imul(b, l, r);
  case 3: return nir_udiv(b, l, r);
  case 4: return nir_idiv(b, l, r);
  case 5: return nir_umod(b, l, r);
  case 6: return nir_irem(b, l, r);
  case 7: return nir_ishl(b, l, r->bit_size == 32u ? r : nir_u2u32(b, r));
  case 8: return nir_ushr(b, l, r->bit_size == 32u ? r : nir_u2u32(b, r));
  case 9: return nir_ishr(b, l, r->bit_size == 32u ? r : nir_u2u32(b, r));
  case 10: return nir_iand(b, l, r);
  case 11: return nir_ior(b, l, r);
  case 12: return nir_ixor(b, l, r);
  case 13: return nir_fadd(b, l, r);
  case 14: return nir_fsub(b, l, r);
  case 15: return nir_fmul(b, l, r);
  case 16: return nir_fdiv(b, l, r);
  case 17: return nir_frem(b, l, r);
  default: return NULL;
  }
}

static nir_def *airn_mesa_emit_cmp(nir_builder *b, uint16_t pred, nir_def *l, nir_def *r) {
  switch (pred) {
  case 0: return nir_ieq(b, l, r);
  case 1: return nir_ine(b, l, r);
  case 2: return nir_ult(b, r, l);
  case 3: return nir_uge(b, l, r);
  case 4: return nir_ult(b, l, r);
  case 5: return nir_uge(b, r, l);
  case 6: return nir_ilt(b, r, l);
  case 7: return nir_ige(b, l, r);
  case 8: return nir_ilt(b, l, r);
  case 9: return nir_ige(b, r, l);
  case 10: return nir_imm_false(b);
  case 11: return nir_feq(b, l, r);
  case 12: return nir_flt(b, r, l);
  case 13: return nir_fge(b, l, r);
  case 14: return nir_flt(b, l, r);
  case 15: return nir_fge(b, r, l);
  case 16: return nir_iand(b, nir_fneu(b, l, r), nir_iand(b, nir_feq(b, l, l), nir_feq(b, r, r)));
  case 17: return nir_iand(b, nir_feq(b, l, l), nir_feq(b, r, r));
  case 18: return nir_ior(b, nir_fneu(b, l, l), nir_fneu(b, r, r));
  case 19: return nir_ior(b, nir_feq(b, l, r), nir_ior(b, nir_fneu(b, l, l), nir_fneu(b, r, r)));
  case 20: return nir_inot(b, nir_fge(b, r, l));
  case 21: return nir_inot(b, nir_flt(b, l, r));
  case 22: return nir_inot(b, nir_fge(b, l, r));
  case 23: return nir_inot(b, nir_flt(b, r, l));
  case 24: return nir_fneu(b, l, r);
  case 25: return nir_imm_true(b);
  default: return NULL;
  }
}

static nir_def *airn_mesa_emit_cast(nir_builder *b,
                                    uint16_t subop,
                                    const airn_type_desc_t *dst_td,
                                    nir_def *src) {
  unsigned db = airn_nir_bits(dst_td);
  unsigned dc = airn_nir_comps(dst_td);
  if (subop == 9u) { /* BitCast */
    if (src->num_components * src->bit_size != dc * db) return NULL;
    if (src->num_components == dc && src->bit_size == db) return src;
    return nir_bitcast_vector(b, src, db);
  }
  if (db == 1u && src->bit_size > 1u) {
    return (subop == 0u) ? nir_ine_imm(b, nir_iand_imm(b, src, 1), 0) : nir_ine_imm(b, src, 0);
  }
  if (src->bit_size == 1u && db > 1u) {
    switch (subop) {
    case 1: return nir_b2iN(b, src, db);
    case 2: return nir_ineg(b, nir_b2iN(b, src, db));
    case 5: return nir_b2fN(b, src, db);
    case 6: return nir_fneg(b, nir_b2fN(b, src, db));
    default: return nir_b2iN(b, src, db);
    }
  }
  switch (subop) {
  case 0:
  case 1: return nir_u2uN(b, src, db);
  case 2: return nir_i2iN(b, src, db);
  case 3: return nir_f2uN(b, src, db);
  case 4: return nir_f2iN(b, src, db);
  case 5: return nir_u2fN(b, src, db);
  case 6: return nir_i2fN(b, src, db);
  case 7:
  case 8: return nir_f2fN(b, src, db);
  case 10:
  case 11:
  case 12: return src;
  default: return NULL;
  }
}

static nir_def *airn_mesa_emit_pow(nir_builder *b, nir_def *x, nir_def *y) {
  unsigned bs = x->bit_size;
  nir_def *c0 = nir_imm_floatN_t(b, 0.0, bs);
  nir_def *c1 = nir_imm_floatN_t(b, 1.0, bs);
  nir_def *abs_x = nir_fabs(b, x);
  nir_def *raw = nir_fpow(b, abs_x, y);
  nir_def *y_zero = nir_feq(b, y, c0);
  nir_def *zero_pos = nir_iand(b, nir_feq(b, abs_x, c0), nir_flt(b, c0, y));
  nir_def *mag = nir_bcsel(b, y_zero, c1, nir_bcsel(b, zero_pos, c0, raw));
  nir_def *is_neg_x = nir_flt(b, x, c0);
  nir_def *even_y = nir_fmul_imm(b, nir_ffloor(b, nir_fmul_imm(b, y, 0.5)), 2.0);
  nir_def *is_odd = nir_fneu(b, y, even_y);
  return nir_bcsel(b, nir_iand(b, is_neg_x, is_odd), nir_fneg(b, mag), mag);
}

static nir_def *airn_mesa_emit_clz(nir_builder *b, nir_def *x) {
  unsigned bs = x->bit_size;
  if (bs == 32u) return nir_uclz(b, x);
  if (bs < 32u) {
    nir_def *c = nir_uclz(b, nir_u2u32(b, x));
    nir_def *adj = nir_isub(b, c, nir_imm_int(b, 32u - bs));
    return nir_u2uN(b, adj, bs);
  }
  nir_def *lo = nir_u2u32(b, x);
  nir_def *hi = nir_u2u32(b, nir_ushr_imm(b, x, 32));
  nir_def *r32 = nir_bcsel(b, nir_ieq_imm(b, hi, 0), nir_iadd_imm(b, nir_uclz(b, lo), 32), nir_uclz(b, hi));
  return nir_u2uN(b, r32, 64);
}

static nir_def *airn_mesa_emit_popcount(nir_builder *b, nir_def *x) {
  unsigned bs = x->bit_size;
  if (bs == 32u) return nir_bit_count(b, x);
  if (bs < 32u) return nir_u2uN(b, nir_bit_count(b, nir_u2u32(b, x)), bs);
  nir_def *lo = nir_bit_count(b, nir_u2u32(b, x));
  nir_def *hi = nir_bit_count(b, nir_u2u32(b, nir_ushr_imm(b, x, 32)));
  return nir_u2uN(b, nir_iadd(b, lo, hi), 64);
}

static nir_def *airn_mesa_emit_bitreverse(nir_builder *b, nir_def *x) {
  unsigned bs = x->bit_size;
  if (bs == 32u) return nir_bitfield_reverse(b, x);
  if (bs < 32u) {
    nir_def *r = nir_ushr_imm(b, nir_bitfield_reverse(b, nir_u2u32(b, x)), 32u - bs);
    return nir_u2uN(b, r, bs);
  }
  nir_def *rlo = nir_bitfield_reverse(b, nir_u2u32(b, x));
  nir_def *rhi = nir_bitfield_reverse(b, nir_u2u32(b, nir_ushr_imm(b, x, 32)));
  return nir_ior(b, nir_u2uN(b, rhi, 64), nir_ishl_imm(b, nir_u2uN(b, rlo, 64), 32));
}

static nir_def *airn_mesa_emit_math(nir_builder *b, uint16_t subop, uint32_t argc, nir_def **args) {
  nir_def *a0 = args[0];
  nir_def *a1 = argc > 1u ? args[1] : a0;
  nir_def *a2 = argc > 2u ? args[2] : a0;
  unsigned bs = a0->bit_size;
  switch (subop) {
  case 0: return nir_fabs(b, a0);
  case 1: return nir_iabs(b, a0);
  case 2: return nir_fsign(b, a0);
  case 3: return nir_isign(b, a0);
  case 4: return nir_ffloor(b, a0);
  case 5: return nir_fceil(b, a0);
  case 6: return nir_ftrunc(b, a0);
  case 7: {
    nir_def *t = nir_ftrunc(b, a0);
    nir_def *up = nir_fge(b, nir_fabs(b, nir_fsub(b, a0, t)), nir_imm_floatN_t(b, 0.5, bs));
    return nir_bcsel(b, up, nir_fadd(b, t, nir_fsign(b, a0)), t);
  }
  case 8: return nir_fround_even(b, a0);
  case 9: return nir_ffract(b, a0);
  case 10: return nir_fsqrt(b, a0);
  case 11: return nir_frsq(b, a0);
  case 12: return nir_fsin(b, a0);
  case 13: return nir_fcos(b, a0);
  case 14: return nir_fdiv(b, nir_fsin(b, a0), nir_fcos(b, a0));
  case 25: return nir_fexp2(b, nir_fmul_imm(b, a0, 1.4426950408889634));
  case 26: return nir_fexp2(b, a0);
  case 27: return nir_fmul_imm(b, nir_flog2(b, a0), 0.6931471805599453);
  case 28: return nir_flog2(b, a0);
  case 29: return airn_mesa_emit_pow(b, a0, a1);
  case 30:
#ifdef AIRN_MESA_26_SPEC
    return nir_ffma_weak(b, a0, a1, a2);
#else
    return nir_ffma(b, a0, a1, a2);
#endif
  case 31: return nir_fmin(b, a0, a1);
  case 32: return nir_fmax(b, a0, a1);
  case 33: return nir_imin(b, a0, a1);
  case 34: return nir_imax(b, a0, a1);
  case 35: return nir_umin(b, a0, a1);
  case 36: return nir_umax(b, a0, a1);
  case 37: return nir_fclamp(b, a0, a1, a2);
  case 38: return nir_imin(b, nir_imax(b, a0, a1), a2);
  case 39: return nir_umin(b, nir_umax(b, a0, a1), a2);
  case 40: return nir_flrp(b, a0, a1, a2);
  case 41: return nir_bcsel(b, nir_flt(b, a1, a0), nir_imm_floatN_t(b, 0.0, bs), nir_imm_floatN_t(b, 1.0, bs));
  case 42: {
    nir_def *t = nir_fsat(b, nir_fdiv(b, nir_fsub(b, a2, a0), nir_fsub(b, a1, a0)));
    return nir_fmul(b, nir_fmul(b, t, t), nir_fsub(b, nir_imm_floatN_t(b, 3.0, bs), nir_fmul_imm(b, t, 2.0)));
  }
  case 43: return nir_fsat(b, a0);
  case 44: return nir_fneu(b, a0, a0);
  case 45: {
    nir_def *inf_v = (bs == 16u) ? nir_imm_intN_t(b, 0x7C00u, 16)
                   : (bs == 64u) ? nir_imm_int64(b, 0x7FF0000000000000ULL)
                                 : nir_imm_int(b, 0x7F800000u);
    return nir_ieq(b, nir_fabs(b, a0), inf_v);
  }
  case 46: {
    nir_def *inf_v = (bs == 16u) ? nir_imm_intN_t(b, 0x7C00u, 16)
                   : (bs == 64u) ? nir_imm_int64(b, 0x7FF0000000000000ULL)
                                 : nir_imm_int(b, 0x7F800000u);
    return nir_iand(b, nir_feq(b, a0, a0), nir_ine(b, nir_fabs(b, a0), inf_v));
  }
  case 47: {
    uint64_t sm = (bs == 16u) ? 0x8000u : (bs == 64u) ? 0x8000000000000000ULL : 0x80000000u;
    uint64_t mm = (bs == 16u) ? 0x7FFFu : (bs == 64u) ? 0x7FFFFFFFFFFFFFFFULL : 0x7FFFFFFFu;
    return nir_ior(b, nir_iand(b, a0, nir_imm_intN_t(b, mm, bs)),
                   nir_iand(b, a1, nir_imm_intN_t(b, sm, bs)));
  }
  case 48: return airn_mesa_emit_clz(b, a0);
  case 49: {
    nir_def *lsb = nir_find_lsb(b, a0);
    nir_def *lsb_n = (bs == 32u) ? lsb : nir_u2uN(b, lsb, bs);
    return nir_bcsel(b, nir_ieq_imm(b, a0, 0), nir_imm_intN_t(b, bs, bs), lsb_n);
  }
  case 50: return airn_mesa_emit_popcount(b, a0);
  case 51: return airn_mesa_emit_bitreverse(b, a0);
  case 52: return nir_fdot(b, a0, a1);
  case 53: return nir_fsqrt(b, nir_fdot(b, a0, a0));
  case 54: return nir_fmul(b, a0, nir_frsq(b, nir_fdot(b, a0, a0)));
  case 55: { nir_def *d = nir_fsub(b, a0, a1); return nir_fsqrt(b, nir_fdot(b, d, d)); }
  case 57: return nir_fsub(b, a0, nir_fmul(b, nir_fmul_imm(b, a1, 2.0), nir_fdot(b, a1, a0)));
  case 59: return nir_fsin(b, nir_fmul_imm(b, a0, 3.1415926535897932));
  case 60: return nir_fcos(b, nir_fmul_imm(b, a0, 3.1415926535897932));
  case 61: { nir_def *p = nir_fmul_imm(b, a0, 3.1415926535897932); return nir_fdiv(b, nir_fsin(b, p), nir_fcos(b, p)); }
  case 66: return nir_iadd(b, nir_imul(b, a0, a1), a2);
  case 67: return nir_imul(b, a0, a1);
  case 68: return nir_imul_high(b, a0, a1);
  case 69: return nir_umul_high(b, a0, a1);
  default: return NULL; /* Fail closed on unhandled math opcodes */
  }
}

static nir_atomic_op airn_mesa_atomic_op(uint16_t subop) {
  switch (subop) {
  case 0: return nir_atomic_op_xchg;
  case 1:
  case 2: return nir_atomic_op_iadd;
  case 3: return nir_atomic_op_iand;
  case 4: return nir_atomic_op_ior;
  case 5: return nir_atomic_op_ixor;
  case 6: return nir_atomic_op_imax;
  case 7: return nir_atomic_op_imin;
  case 8: return nir_atomic_op_umax;
  default: return nir_atomic_op_umin;
  }
}

static nir_def *airn_mesa_load_word_scalar(nir_builder *b,
                                           nir_deref_instr *base_d,
                                           nir_def *byte_off,
                                           unsigned bs) {
  nir_def *widx = nir_u2u32(b, nir_ushr_imm(b, byte_off, 2));
  nir_def *w0 = nir_load_deref(b, nir_build_deref_array(b, base_d, widx));
  if (bs == 32u) return w0;
  if (bs < 32u) {
    nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, byte_off), 3), 8);
    nir_def *s = nir_ushr(b, w0, sh);
    return (bs == 1u) ? nir_ine_imm(b, nir_iand_imm(b, s, 1), 0) : nir_u2uN(b, s, bs);
  }
  nir_def *w1 = nir_load_deref(b, nir_build_deref_array(b, base_d, nir_iadd_imm(b, widx, 1)));
  return nir_ior(b, nir_u2uN(b, w0, 64), nir_ishl_imm(b, nir_u2uN(b, w1, 64), 32));
}

static void airn_mesa_store_word_scalar(nir_builder *b,
                                        nir_deref_instr *base_d,
                                        nir_def *byte_off,
                                        nir_def *sval,
                                        unsigned bs) {
  nir_def *widx = nir_u2u32(b, nir_ushr_imm(b, byte_off, 2));
  if (bs == 32u) {
    nir_store_deref(b, nir_build_deref_array(b, base_d, widx), sval, 1u);
  } else if (bs < 32u) {
    nir_deref_instr *wd = nir_build_deref_array(b, base_d, widx);
    nir_def *old = nir_load_deref(b, wd);
    nir_def *sh = nir_imul_imm(b, nir_iand_imm(b, nir_u2u32(b, byte_off), 3), 8);
    uint32_t lmask = (bs == 16u) ? 0xFFFFu : 0xFFu;
    nir_def *mask = nir_ishl(b, nir_imm_int(b, lmask), sh);
    nir_def *v32 = (bs == 1u) ? nir_b2iN(b, sval, 32) : nir_u2u32(b, sval);
    nir_def *ins = nir_ishl(b, nir_iand_imm(b, v32, lmask), sh);
    nir_store_deref(b, wd, nir_ior(b, nir_iand(b, old, nir_inot(b, mask)), ins), 1u);
  } else {
    nir_store_deref(b, nir_build_deref_array(b, base_d, widx), nir_u2u32(b, sval), 1u);
    nir_store_deref(b, nir_build_deref_array(b, base_d, nir_iadd_imm(b, widx, 1)),
                    nir_u2u32(b, nir_ushr_imm(b, sval, 32)), 1u);
  }
}

static nir_def *airn_mesa_load_word_var_array(nir_builder *b,
                                              nir_variable **vars,
                                              const uint32_t *lens,
                                              uint32_t count,
                                              const airn_mesa_ptr_t *p,
                                              unsigned comps,
                                              unsigned bs) {
  nir_def *zero = nir_imm_zero(b, comps, bs);
  nir_variable *res_var = nir_local_variable_create(b->impl,
      glsl_vector_type(bs == 64u ? GLSL_TYPE_UINT64 : bs == 16u ? GLSL_TYPE_UINT16 : bs == 8u ? GLSL_TYPE_UINT8 : bs == 1u ? GLSL_TYPE_BOOL : GLSL_TYPE_UINT, comps),
      "airn_arr_ld");
  nir_store_var(b, res_var, zero, (1u << comps) - 1u);
  uint32_t eb = bs >= 8u ? (bs / 8u) : 1u;
  uint32_t width = comps * eb;
  for (uint32_t i = 0; i < count; ++i) {
    if (!vars[i] || lens[i] > AIRN_MAX_CONST_DATA_BYTES || lens[i] < width) continue;
    nir_def *is_i = nir_ieq_imm(b, p->obj_id, i);
    nir_def *in_b = nir_uge(b, nir_imm_int64(b, (uint64_t)(lens[i] - width)), p->offset);
    nir_push_if(b, nir_iand(b, is_i, in_b));
    {
      nir_deref_instr *base_d = nir_build_deref_var(b, vars[i]);
      nir_def *val = NULL;
      if (comps == 1u) {
        val = airn_mesa_load_word_scalar(b, base_d, p->offset, bs);
      } else {
        nir_def *lanes[16];
        for (unsigned c = 0; c < comps; ++c) {
          nir_def *lane_off = (c == 0u) ? p->offset : nir_iadd_imm(b, p->offset, (uint64_t)c * eb);
          lanes[c] = airn_mesa_load_word_scalar(b, base_d, lane_off, bs);
        }
        val = nir_vec(b, lanes, comps);
      }
      nir_store_var(b, res_var, val, (1u << comps) - 1u);
    }
    nir_pop_if(b, NULL);
  }
  return nir_load_var(b, res_var);
}

static void airn_mesa_store_word_var_array(nir_builder *b,
                                           nir_variable **vars,
                                           const uint32_t *lens,
                                           uint32_t count,
                                           const airn_mesa_ptr_t *p,
                                           nir_def *val) {
  unsigned comps = val->num_components;
  unsigned bs = val->bit_size;
  uint32_t eb = bs >= 8u ? (bs / 8u) : 1u;
  uint32_t width = comps * eb;
  for (uint32_t i = 0; i < count; ++i) {
    if (!vars[i] || lens[i] > AIRN_MAX_CONST_DATA_BYTES || lens[i] < width) continue;
    nir_def *is_i = nir_ieq_imm(b, p->obj_id, i);
    nir_def *in_b = nir_uge(b, nir_imm_int64(b, (uint64_t)(lens[i] - width)), p->offset);
    nir_push_if(b, nir_iand(b, is_i, in_b));
    {
      nir_deref_instr *base_d = nir_build_deref_var(b, vars[i]);
      if (comps == 1u) {
        airn_mesa_store_word_scalar(b, base_d, p->offset, val, bs);
      } else {
        for (unsigned c = 0; c < comps; ++c) {
          nir_def *ch = nir_channel(b, val, c);
          nir_def *lane_off = (c == 0u) ? p->offset : nir_iadd_imm(b, p->offset, (uint64_t)c * eb);
          airn_mesa_store_word_scalar(b, base_d, lane_off, ch, bs);
        }
      }
    }
    nir_pop_if(b, NULL);
  }
}

static nir_def *airn_mesa_guarded_load(airn_mesa_ctx_t *mc,
                                       const airn_mesa_ptr_t *p,
                                       const airn_type_desc_t *td,
                                       uint32_t align_mul,
                                       uint32_t align_off,
                                       bool atomic) {
  nir_builder *b = mc->b;
  (void)align_mul;
  (void)align_off;
  unsigned comps = airn_nir_comps(td);
  unsigned bs = airn_nir_bits(td);
  /* Derive width strictly from comps * elem_bytes (tight 12B for vec3). */
  uint32_t eb = bs >= 8u ? (bs / 8u) : 1u;
  uint32_t width = comps * eb;
  nir_def *zero = nir_imm_zero(b, comps, bs);
  if (!p->valid) return zero;

  if (atomic) {
    if (comps != 1u || (bs != 32u && bs != 64u)) return NULL;
    if (p->space == AIRN_SPACE_DEVICE || p->space == AIRN_SPACE_CONSTANT) {
      if (bs == 32u) {
        /* 32-bit aligned coherent load + acquire fence is single-copy atomic and
         * permits READ-only device/constant buffers without write-side atomic RMW. */
        nir_def *in_b = airn_mesa_buf_bounds_check(b, p, width, AIRN_ROOT_BUF_ACCESS_READ);
        nir_def *ld = NULL;
        nir_push_if(b, in_b);
        {
          nir_def *addr = nir_iadd(b, p->base_va, p->offset);
          ld = AIRN_NIR_LOAD_GLOBAL(b, 1, 32, addr, .align_mul = 4,
                                    .access = ACCESS_COHERENT | ACCESS_VOLATILE);
          nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
                      .memory_semantics = NIR_MEMORY_ACQUIRE, .memory_modes = nir_var_mem_global);
        }
        nir_pop_if(b, NULL);
        return nir_if_phi(b, ld, zero);
      }
      /* 64-bit atomic load uses a true indivisible 64-bit atomic op requiring RW access
       * so backends never tear across two 32-bit loads. */
      nir_def *in_b = airn_mesa_buf_bounds_check(
          b, p, width, AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE);
      nir_def *ld = NULL;
      nir_push_if(b, in_b);
      {
        nir_def *addr = nir_iadd(b, p->base_va, p->offset);
        ld = nir_global_atomic(b, 64, addr, nir_imm_int64(b, 0),
                               .atomic_op = nir_atomic_op_iadd);
      }
      nir_pop_if(b, NULL);
      return nir_if_phi(b, ld, zero);
    }
    if (p->space == AIRN_SPACE_WORKGROUP && bs == 32u) {
      nir_def *abs32 = NULL;
      nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
      nir_def *in_b = airn_mesa_shared_bounds_check(b, p, budget, width, &abs32);
      nir_def *ld = NULL;
      nir_push_if(b, in_b);
      {
        ld = nir_load_shared(b, 1, 32, abs32, .align_mul = 4);
        nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_WORKGROUP,
                    .memory_semantics = NIR_MEMORY_ACQUIRE, .memory_modes = nir_var_mem_shared);
      }
      nir_pop_if(b, NULL);
      return nir_if_phi(b, ld, zero);
    }
    return NULL;
  }

  if (p->space == AIRN_SPACE_DEVICE || p->space == AIRN_SPACE_CONSTANT ||
      p->space == AIRN_SPACE_IMMEDIATE) {
    nir_def *in_bounds = airn_mesa_buf_bounds_check(b, p, width, AIRN_ROOT_BUF_ACCESS_READ);
    nir_def *loaded = NULL;
    nir_push_if(b, in_bounds);
    {
      nir_def *addr = nir_iadd(b, p->base_va, p->offset);
      loaded = AIRN_NIR_LOAD_GLOBAL(b, comps, bs, addr, .align_mul = align_mul,
                                    .align_offset = align_off);
    }
    nir_pop_if(b, NULL);
    return nir_if_phi(b, loaded, zero);
  }
  if (p->space == AIRN_SPACE_WORKGROUP) {
    nir_def *abs_off = NULL;
    nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
    nir_def *in_bounds = airn_mesa_shared_bounds_check(b, p, budget, width, &abs_off);
    nir_def *loaded = NULL;
    nir_push_if(b, in_bounds);
    loaded = nir_load_shared(b, comps, bs, abs_off, .align_mul = align_mul,
                             .align_offset = align_off);
    nir_pop_if(b, NULL);
    return nir_if_phi(b, loaded, zero);
  }
  if (p->space == AIRN_SPACE_LOCAL) {
    return airn_mesa_load_word_var_array(b, mc->local_vars, mc->local_byte_len, mc->num_locals, p,
                                         comps, bs);
  }
  if (p->space == AIRN_SPACE_PRIVATE_CONST) {
    return airn_mesa_load_word_var_array(b, mc->global_const_vars, mc->global_byte_len,
                                         mc->num_globals, p, comps, bs);
  }
  return zero;
}

static bool airn_mesa_guarded_store(airn_mesa_ctx_t *mc,
                                    const airn_mesa_ptr_t *p,
                                    nir_def *val,
                                    uint32_t align_mul,
                                    uint32_t align_off,
                                    bool atomic) {
  nir_builder *b = mc->b;
  (void)align_mul;
  (void)align_off;
  if (!p->valid || !val) return true;
  unsigned comps = val->num_components;
  unsigned bs = val->bit_size;
  uint32_t eb = bs >= 8u ? (bs / 8u) : 1u;
  uint32_t width = comps * eb;

  if (atomic) {
    if (comps != 1u || (bs != 32u && bs != 64u)) return false;
    if (p->space == AIRN_SPACE_DEVICE || p->space == AIRN_SPACE_CONSTANT) {
      nir_def *in_b = airn_mesa_buf_bounds_check(b, p, width, AIRN_ROOT_BUF_ACCESS_WRITE);
      nir_push_if(b, in_b);
      (void)nir_global_atomic(b, bs, nir_iadd(b, p->base_va, p->offset), val,
                              .atomic_op = nir_atomic_op_xchg);
      nir_pop_if(b, NULL);
      return true;
    }
    if (p->space == AIRN_SPACE_WORKGROUP && bs == 32u) {
      nir_def *abs32 = NULL;
      nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
      nir_def *in_b = airn_mesa_shared_bounds_check(b, p, budget, width, &abs32);
      nir_push_if(b, in_b);
      (void)nir_shared_atomic(b, 32, abs32, val, .atomic_op = nir_atomic_op_xchg);
      nir_pop_if(b, NULL);
      return true;
    }
    return false;
  }

  if (p->space == AIRN_SPACE_DEVICE || p->space == AIRN_SPACE_CONSTANT) {
    nir_def *in_bounds = airn_mesa_buf_bounds_check(b, p, width, AIRN_ROOT_BUF_ACCESS_WRITE);
    nir_push_if(b, in_bounds);
    AIRN_NIR_STORE_GLOBAL(b, val, nir_iadd(b, p->base_va, p->offset), .align_mul = align_mul,
                          .align_offset = align_off);
    nir_pop_if(b, NULL);
  } else if (p->space == AIRN_SPACE_WORKGROUP) {
    nir_def *abs_off = NULL;
    nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
    nir_def *in_bounds = airn_mesa_shared_bounds_check(b, p, budget, width, &abs_off);
    nir_push_if(b, in_bounds);
    nir_store_shared(b, val, abs_off, .align_mul = align_mul, .align_offset = align_off);
    nir_pop_if(b, NULL);
  } else if (p->space == AIRN_SPACE_LOCAL) {
    airn_mesa_store_word_var_array(b, mc->local_vars, mc->local_byte_len, mc->num_locals, p, val);
  }
  return true;
}

static nir_def *airn_mesa_float_atomic_cas(nir_builder *b,
                                           bool is_shared,
                                           nir_def *addr,
                                           uint16_t subop,
                                           nir_def *val) {
  nir_variable *cur_v = nir_local_variable_create(b->impl, glsl_uint_type(), "airn_fat_cur");
  nir_def *init = is_shared
      ? nir_shared_atomic(b, 32, addr, nir_imm_int(b, 0), .atomic_op = nir_atomic_op_iadd)
      : nir_global_atomic(b, 32, addr, nir_imm_int(b, 0), .atomic_op = nir_atomic_op_iadd);
  nir_store_var(b, cur_v, init, 1u);
  airn_mesa_push_loop(b);
  {
    nir_def *old = nir_load_var(b, cur_v);
    nir_def *nxt = NULL;
    if (subop == 1u) nxt = nir_fadd(b, old, val);
    else if (subop == 2u) nxt = nir_fsub(b, old, val);
    else if (subop == 7u || subop == 9u) nxt = nir_fmin(b, old, val);
    else if (subop == 6u || subop == 8u) nxt = nir_fmax(b, old, val);
    else nxt = val;
    nir_def *prev = is_shared
        ? nir_shared_atomic_swap(b, 32, addr, old, nxt, .atomic_op = nir_atomic_op_cmpxchg)
        : nir_global_atomic_swap(b, 32, addr, old, nxt, .atomic_op = nir_atomic_op_cmpxchg);
    nir_store_var(b, cur_v, prev, 1u);
    nir_push_if(b, nir_ieq(b, prev, old));
    nir_jump(b, nir_jump_break);
    nir_pop_if(b, NULL);
  }
  nir_pop_loop(b, NULL);
  return nir_load_var(b, cur_v);
}

static nir_def *airn_mesa_guarded_atomic(airn_mesa_ctx_t *mc,
                                         const airn_mesa_ptr_t *p,
                                         const airn_type_desc_t *res_td,
                                         uint16_t subop,
                                         nir_def *val) {
  nir_builder *b = mc->b;
  unsigned bs = val ? val->bit_size : 32u;
  uint32_t width = bs >= 8u ? (bs / 8u) : 4u;
  nir_def *zero = nir_imm_intN_t(b, 0, bs);
  if (!p->valid || !val) return zero;
  bool is_fp = (res_td->kind == AIRN_TY_FLOAT);
  nir_def *eff_val = (!is_fp && subop == 2u) ? nir_ineg(b, val) : val;
  nir_atomic_op aop = airn_mesa_atomic_op(subop);
  (void)aop;
  uint32_t req = AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE;
  if (p->space == AIRN_SPACE_DEVICE) {
    nir_def *in_bounds = airn_mesa_buf_bounds_check(b, p, width, req);
    nir_def *old = NULL;
    nir_push_if(b, in_bounds);
    {
      nir_def *addr = nir_iadd(b, p->base_va, p->offset);
      old = (is_fp && subop != 0u)
                ? airn_mesa_float_atomic_cas(b, false, addr, subop, val)
                : nir_global_atomic(b, bs, addr, eff_val, .atomic_op = aop);
    }
    nir_pop_if(b, NULL);
    return nir_if_phi(b, old, zero);
  }
  if (p->space == AIRN_SPACE_WORKGROUP) {
    nir_def *abs_off = NULL;
    nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
    nir_def *in_bounds = airn_mesa_shared_bounds_check(b, p, budget, width, &abs_off);
    nir_def *old = NULL;
    nir_push_if(b, in_bounds);
    old = (is_fp && subop != 0u)
              ? airn_mesa_float_atomic_cas(b, true, abs_off, subop, val)
              : nir_shared_atomic(b, bs, abs_off, eff_val, .atomic_op = aop);
    nir_pop_if(b, NULL);
    return nir_if_phi(b, old, zero);
  }
  return zero;
}

static nir_def *airn_mesa_guarded_cas(airn_mesa_ctx_t *mc,
                                      const airn_mesa_ptr_t *p,
                                      const airn_mesa_ptr_t *exp_p,
                                      nir_def *desired) {
  nir_builder *b = mc->b;
  /* Apple AIR cmpxchg returns i32: 0 on exchange success, 1 on failure/OOB. */
  nir_def *fail_rc = nir_imm_int(b, 1);
  if (!p->valid || !exp_p->valid || !desired) return fail_rc;
  unsigned bs = desired->bit_size;
  uint32_t width = bs >= 8u ? (bs / 8u) : 4u;
  airn_type_desc_t elem_td;
  memset(&elem_td, 0, sizeof(elem_td));
  elem_td.kind = AIRN_TY_UINT;
  elem_td.bit_size = (uint8_t)bs;
  elem_td.vec_len = 1u;
  elem_td.byte_size = width;
  nir_def *expected = airn_mesa_guarded_load(mc, exp_p, &elem_td, width, 0u, false);
  uint32_t req = AIRN_ROOT_BUF_ACCESS_READ | AIRN_ROOT_BUF_ACCESS_WRITE;
  if (p->space == AIRN_SPACE_DEVICE) {
    nir_def *in_bounds = airn_mesa_buf_bounds_check(b, p, width, req);
    nir_def *rc = NULL;
    nir_push_if(b, in_bounds);
    {
      nir_def *addr = nir_iadd(b, p->base_va, p->offset);
      nir_def *old =
          nir_global_atomic_swap(b, bs, addr, expected, desired, .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *ok = nir_ieq(b, old, expected);
      nir_push_if(b, nir_inot(b, ok));
      (void)airn_mesa_guarded_store(mc, exp_p, old, width, 0u, false);
      nir_pop_if(b, NULL);
      rc = nir_bcsel(b, ok, nir_imm_int(b, 0), nir_imm_int(b, 1));
    }
    nir_pop_if(b, NULL);
    return nir_if_phi(b, rc, fail_rc);
  }
  if (p->space == AIRN_SPACE_WORKGROUP) {
    nir_def *abs_off = NULL;
    nir_def *budget = p->budget ? p->budget : mc->dyn_tg_total_bytes;
    nir_def *in_bounds = airn_mesa_shared_bounds_check(b, p, budget, width, &abs_off);
    nir_def *rc = NULL;
    nir_push_if(b, in_bounds);
    {
      nir_def *old = nir_shared_atomic_swap(b, bs, abs_off, expected, desired,
                                            .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *ok = nir_ieq(b, old, expected);
      nir_push_if(b, nir_inot(b, ok));
      (void)airn_mesa_guarded_store(mc, exp_p, old, width, 0u, false);
      nir_pop_if(b, NULL);
      rc = nir_bcsel(b, ok, nir_imm_int(b, 0), nir_imm_int(b, 1));
    }
    nir_pop_if(b, NULL);
    return nir_if_phi(b, rc, fail_rc);
  }
  return fail_rc;
}

static nir_op airn_mesa_reduce_op(uint16_t subop, bool is_float) {
  switch (subop) {
  case 9: case 20: case 21: return is_float ? nir_op_fadd : nir_op_iadd;
  case 10: case 22: case 23: return is_float ? nir_op_fmul : nir_op_imul;
  case 11: return nir_op_imin;
  case 12: return nir_op_umin;
  case 13: return nir_op_fmin;
  case 14: return nir_op_imax;
  case 15: return nir_op_umax;
  case 16: return nir_op_fmax;
  case 17: return nir_op_iand;
  case 18: return nir_op_ior;
  default: return nir_op_ixor;
  }
}

static nir_def *airn_mesa_quad_combine(nir_builder *b, uint16_t subop, bool is_f, nir_def *x, nir_def *y) {
  switch (subop) {
  case 1: return nir_iand(b, x, y);
  case 2: return nir_ior(b, x, y);
  case 9: return is_f ? nir_fadd(b, x, y) : nir_iadd(b, x, y);
  case 10: return is_f ? nir_fmul(b, x, y) : nir_imul(b, x, y);
  case 11: return nir_imin(b, x, y);
  case 12: return nir_umin(b, x, y);
  case 13: return nir_fmin(b, x, y);
  case 14: return nir_imax(b, x, y);
  case 15: return nir_umax(b, x, y);
  case 16: return nir_fmax(b, x, y);
  case 17: return nir_iand(b, x, y);
  case 18: return nir_ior(b, x, y);
  default: return nir_ixor(b, x, y);
  }
}

static nir_def *airn_mesa_emit_subgroup(airn_mesa_ctx_t *mc,
                                        uint16_t subop,
                                        uint32_t scope,
                                        const airn_type_desc_t *res_td,
                                        const uint32_t *arg_ssas,
                                        uint32_t argc) {
  nir_builder *b = mc->b;
  if (argc == 0u || !mc->ssa_defs[arg_ssas[0]]) return NULL;
  nir_def *a0 = mc->ssa_defs[arg_ssas[0]];
  nir_def *a1 = (argc > 1u && mc->ssa_defs[arg_ssas[1]]) ? mc->ssa_defs[arg_ssas[1]] : nir_imm_int(b, 0);
  if (a1->bit_size != 32u) a1 = nir_u2u32(b, a1);
  bool is_float = (res_td->kind == AIRN_TY_FLOAT) ||
                  (res_td->kind == AIRN_TY_VEC && res_td->elem_type < mc->num_types &&
                   mc->types[res_td->elem_type].kind == AIRN_TY_FLOAT);

  if (scope == 1u) {
    /* Exact 4-lane quad cluster ops; fail closed on unsupported quad subops. */
    if (subop == 3u) return nir_quad_broadcast(b, a0, nir_iand_imm(b, a1, 3));
    if (subop == 4u) return nir_quad_broadcast(b, a0, nir_imm_int(b, 0));
    if (subop == 5u) {
      nir_def *base_lane = nir_iand_imm(b, nir_load_subgroup_invocation(b), ~3u);
      return nir_shuffle(b, a0, nir_ior(b, base_lane, nir_iand_imm(b, a1, 3)));
    }
    if (subop == 8u) {
      if (argc > 1u && mc->ssa_has_const[arg_ssas[1]]) {
        int64_t m = mc->ssa_const_i64[arg_ssas[1]] & 3;
        if (m == 1) return nir_quad_swap_horizontal(b, a0);
        if (m == 2) return nir_quad_swap_vertical(b, a0);
        if (m == 3) return nir_quad_swap_diagonal(b, a0);
        return a0;
      }
      return nir_shuffle_xor(b, a0, nir_iand_imm(b, a1, 3));
    }
    if (subop == 1u || subop == 2u || (subop >= 9u && subop <= 19u)) {
      nir_def *h = nir_quad_swap_horizontal(b, a0);
      nir_def *s1 = airn_mesa_quad_combine(b, subop, is_float, a0, h);
      nir_def *v = nir_quad_swap_vertical(b, s1);
      return airn_mesa_quad_combine(b, subop, is_float, s1, v);
    }
    return NULL;
  }

  switch (subop) {
  case 0: return nir_ballot(b, airn_nir_comps(res_td), airn_nir_bits(res_td), a0);
  case 1: return nir_vote_all(b, 1, a0);
  case 2: return nir_vote_any(b, 1, a0);
  case 3: return nir_read_invocation(b, a0, a1);
  case 4: return nir_read_first_invocation(b, a0);
  case 5: return nir_shuffle(b, a0, a1);
  case 6: return nir_shuffle_up(b, a0, a1);
  case 7: return nir_shuffle_down(b, a0, a1);
  case 8: return nir_shuffle_xor(b, a0, a1);
  case 9: case 10: case 11: case 12: case 13: case 14:
  case 15: case 16: case 17: case 18: case 19: {
    nir_op rop = airn_mesa_reduce_op(subop, is_float);
    (void)rop;
    return nir_reduce(b, a0, .reduction_op = rop);
  }
  case 20: case 22: {
    nir_op rop = airn_mesa_reduce_op(subop, is_float);
    (void)rop;
    return nir_inclusive_scan(b, a0, .reduction_op = rop);
  }
  case 21: case 23: {
    nir_op rop = airn_mesa_reduce_op(subop, is_float);
    (void)rop;
    return nir_exclusive_scan(b, a0, .reduction_op = rop);
  }
  default: return NULL;
  }
}

static nir_def *airn_mesa_emit_shuffle_vec(airn_mesa_ctx_t *mc,
                                           uint32_t v1_ssa,
                                           uint32_t v2_ssa,
                                           uint32_t mask_ssa,
                                           const airn_type_desc_t *res_td) {
  nir_builder *b = mc->b;
  nir_def *v1 = mc->ssa_defs[v1_ssa];
  nir_def *v2 = mc->ssa_defs[v2_ssa];
  if (!v1 || !v2 || mc->ssa_const_id[mask_ssa] == 0u) return NULL;
  uint32_t cid = mc->ssa_const_id[mask_ssa] - 1u;
  if (cid >= mc->num_consts) return NULL;
  const airn_mesa_const_view_t *mc_v = &mc->consts[cid];
  unsigned out_c = airn_nir_comps(res_td);
  if (out_c < 2u || out_c > 16u) return NULL;
  unsigned n1 = v1->num_components;
  unsigned n2 = v2->num_components;
  nir_def *lanes[16];
  for (unsigned i = 0; i < out_c; ++i) {
    uint32_t idx = 0u;
    if (mc_v->kind == AIRN_CONST_DATA_BYTES && mc_v->data_ptr && (size_t)(i + 1u) * 4u <= mc_v->data_len) {
      const uint8_t *p = mc_v->data_ptr + (size_t)i * 4u;
      idx = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    } else if (mc_v->kind == AIRN_CONST_ZERO) {
      idx = 0u;
    } else {
      return NULL;
    }
    if (idx < n1) lanes[i] = nir_channel(b, v1, idx);
    else if (idx - n1 < n2) lanes[i] = nir_channel(b, v2, idx - n1);
    else lanes[i] = nir_imm_zero(b, 1, v1->bit_size);
  }
  return nir_vec(b, lanes, out_c);
}

static void airn_mesa_emit_gep(airn_mesa_ctx_t *mc,
                               uint32_t res_ssa,
                               uint32_t base_ssa,
                               uint32_t src_elem_tid,
                               uint32_t elem_size,
                               const uint32_t *idx_ssas,
                               uint32_t num_indices) {
  nir_builder *b = mc->b;
  airn_mesa_ptr_t bp = mc->ssa_ptrs[base_ssa];
  if (!bp.valid) {
    mc->ssa_ptrs[res_ssa] = bp;
    return;
  }
  nir_def *delta = nir_imm_int64(b, 0);
  if (num_indices > 0u && mc->ssa_defs[idx_ssas[0]]) {
    nir_def *idx0 = mc->ssa_defs[idx_ssas[0]];
    nir_def *idx64 = (idx0->bit_size == 64u) ? idx0 : nir_i2i64(b, idx0);
    delta = nir_imul_imm(b, idx64, (uint64_t)elem_size);
  }
  uint32_t cur_tid = src_elem_tid;
  for (uint32_t k = 1u; k < num_indices && cur_tid < mc->num_types; ++k) {
    const airn_type_desc_t *ct = &mc->types[cur_tid];
    if (ct->kind == AIRN_TY_ARRAY || ct->kind == AIRN_TY_VEC) {
      if (ct->elem_type >= mc->num_types) break;
      uint32_t es = mc->types[ct->elem_type].byte_size;
      if (es == 0u) es = 1u;
      nir_def *idxk = mc->ssa_defs[idx_ssas[k]];
      if (idxk) {
        nir_def *i64 = (idxk->bit_size == 64u) ? idxk : nir_i2i64(b, idxk);
        delta = nir_iadd(b, delta, nir_imul_imm(b, i64, (uint64_t)es));
      }
      cur_tid = ct->elem_type;
    } else if (ct->kind == AIRN_TY_STRUCT && mc->ssa_has_const[idx_ssas[k]]) {
      int64_t fi64 = mc->ssa_const_i64[idx_ssas[k]];
      if (fi64 < 0 || (uint64_t)fi64 >= ct->count) break;
      uint32_t target_f = (uint32_t)fi64;
      uint32_t foff = 0u;
      bool packed = ct->sub_kind != 0u;
      for (uint32_t fi = 0; fi <= target_f && ct->elem_type + fi < mc->num_struct_fields; ++fi) {
        uint32_t ftid = mc->struct_fields[ct->elem_type + fi];
        uint32_t fa = packed ? 1u
                             : airn_type_align(mc->types, mc->num_types, mc->struct_fields,
                                               mc->num_struct_fields, ftid, 0u);
        if (fa > 1u) {
          uint32_t rem = foff % fa;
          if (rem != 0u) foff += fa - rem;
        }
        if (fi == target_f) { cur_tid = ftid; break; }
        foff += mc->types[ftid].byte_size;
      }
      if (foff > 0u) delta = nir_iadd_imm(b, delta, (uint64_t)foff);
    } else {
      break;
    }
  }
  /* Always keep offset 64-bit so large GEPs never wrap around into valid slot bounds. */
  bp.offset = nir_iadd(b, bp.offset, delta);
  mc->ssa_ptrs[res_ssa] = bp;
}

static void airn_mesa_emit_memcopy(airn_mesa_ctx_t *mc,
                                   uint32_t dst_ssa,
                                   uint32_t src_ssa,
                                   uint32_t byte_len,
                                   bool is_memmove) {
  nir_builder *b = mc->b;
  airn_mesa_ptr_t dp = mc->ssa_ptrs[dst_ssa];
  airn_mesa_ptr_t sp = mc->ssa_ptrs[src_ssa];
  if (!dp.valid || !sp.valid || byte_len == 0u) return;
  airn_type_desc_t u8_td;
  memset(&u8_td, 0, sizeof(u8_td));
  u8_td.kind = AIRN_TY_UINT;
  u8_td.bit_size = 8u;
  u8_td.vec_len = 1u;
  u8_td.byte_size = 1u;
  nir_def *back = nir_imm_false(b);
  if (is_memmove) {
    nir_def *d_addr = nir_iadd(b, dp.base_va, dp.offset);
    nir_def *s_addr = nir_iadd(b, sp.base_va, sp.offset);
    back = nir_ult(b, s_addr, d_addr);
  }
  nir_variable *iv = nir_local_variable_create(b->impl, glsl_uint_type(), "airn_mc_i");
  nir_store_var(b, iv, nir_imm_int(b, 0), 1u);
  airn_mesa_push_loop(b);
  {
    nir_def *cur = nir_load_var(b, iv);
    nir_push_if(b, nir_uge(b, cur, nir_imm_int(b, byte_len)));
    nir_jump(b, nir_jump_break);
    nir_pop_if(b, NULL);
    nir_def *idx = nir_bcsel(b, back, nir_isub(b, nir_imm_int(b, byte_len - 1u), cur), cur);
    nir_def *idx64 = nir_u2uN(b, idx, 64);
    airn_mesa_ptr_t s_it = sp;
    airn_mesa_ptr_t d_it = dp;
    s_it.offset = nir_iadd(b, sp.offset, idx64);
    d_it.offset = nir_iadd(b, dp.offset, idx64);
    nir_def *bv = airn_mesa_guarded_load(mc, &s_it, &u8_td, 1u, 0u, false);
    (void)airn_mesa_guarded_store(mc, &d_it, bv, 1u, 0u, false);
    nir_store_var(b, iv, nir_iadd_imm(b, cur, 1u), 1u);
  }
  nir_pop_loop(b, NULL);
}

static void airn_mesa_emit_memset(airn_mesa_ctx_t *mc,
                                  uint32_t dst_ssa,
                                  nir_def *byte_val,
                                  uint32_t byte_len) {
  nir_builder *b = mc->b;
  airn_mesa_ptr_t dp = mc->ssa_ptrs[dst_ssa];
  if (!dp.valid || !byte_val || byte_len == 0u) return;
  nir_def *b8 = (byte_val->bit_size == 8u) ? byte_val : nir_u2uN(b, byte_val, 8);
  nir_variable *iv = nir_local_variable_create(b->impl, glsl_uint_type(), "airn_ms_i");
  nir_store_var(b, iv, nir_imm_int(b, 0), 1u);
  airn_mesa_push_loop(b);
  {
    nir_def *cur = nir_load_var(b, iv);
    nir_push_if(b, nir_uge(b, cur, nir_imm_int(b, byte_len)));
    nir_jump(b, nir_jump_break);
    nir_pop_if(b, NULL);
    airn_mesa_ptr_t d_it = dp;
    d_it.offset = nir_iadd(b, dp.offset, nir_u2uN(b, cur, 64));
    (void)airn_mesa_guarded_store(mc, &d_it, b8, 1u, 0u, false);
    nir_store_var(b, iv, nir_iadd_imm(b, cur, 1u), 1u);
  }
  nir_pop_loop(b, NULL);
}

static void airn_mesa_phi_init(airn_mesa_ctx_t *mc, uint32_t phi, const airn_type_desc_t *ptd) {
  nir_builder *b = mc->b;
  if (ptd->kind == AIRN_TY_PTR) {
    mc->phi_ptrs[phi].is_ptr = true;
    mc->phi_ptrs[phi].space = AIRN_SPACE_DEVICE;
    mc->phi_ptrs[phi].base_va = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "airn_phi_va");
    mc->phi_ptrs[phi].byte_len = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "airn_phi_len");
    mc->phi_ptrs[phi].access = nir_local_variable_create(b->impl, glsl_uint_type(), "airn_phi_acc");
    mc->phi_ptrs[phi].offset = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "airn_phi_off");
    mc->phi_ptrs[phi].obj_id = nir_local_variable_create(b->impl, glsl_uint_type(), "airn_phi_obj");
    mc->phi_ptrs[phi].budget = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "airn_phi_bud");
    nir_store_var(b, mc->phi_ptrs[phi].base_va, nir_imm_int64(b, 0), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].byte_len, nir_imm_int64(b, 0), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].access, nir_imm_int(b, 0), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].offset, nir_imm_int64(b, 0), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].obj_id, nir_imm_int(b, UINT32_MAX), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].budget, nir_imm_int64(b, 0), 1u);
  } else {
    mc->phi_vars[phi] = nir_local_variable_create(b->impl, airn_mesa_glsl_type(ptd), "airn_phi");
  }
}

static void airn_mesa_phi_write(airn_mesa_ctx_t *mc, uint32_t phi, uint32_t src_ssa) {
  nir_builder *b = mc->b;
  if (mc->phi_ptrs[phi].is_ptr) {
    airn_mesa_ptr_t p = mc->ssa_ptrs[src_ssa].valid ? mc->ssa_ptrs[src_ssa]
                                                    : airn_mesa_null_ptr(b, mc->phi_ptrs[phi].space);
    if (p.space != AIRN_SPACE_NULL) {
      mc->phi_ptrs[phi].space = p.space;
    }
    nir_store_var(b, mc->phi_ptrs[phi].base_va, p.base_va, 1u);
    nir_store_var(b, mc->phi_ptrs[phi].byte_len, p.byte_len, 1u);
    nir_store_var(b, mc->phi_ptrs[phi].access, p.access, 1u);
    nir_store_var(b, mc->phi_ptrs[phi].offset, p.offset, 1u);
    nir_store_var(b, mc->phi_ptrs[phi].obj_id, p.obj_id ? p.obj_id : nir_imm_int(b, UINT32_MAX), 1u);
    nir_store_var(b, mc->phi_ptrs[phi].budget, p.budget ? p.budget : nir_imm_int64(b, 0), 1u);
  } else if (mc->phi_vars[phi] && mc->ssa_defs[src_ssa]) {
    nir_def *v = mc->ssa_defs[src_ssa];
    nir_store_var(b, mc->phi_vars[phi], v, (1u << v->num_components) - 1u);
  }
}

static void airn_mesa_phi_read(airn_mesa_ctx_t *mc, uint32_t phi, uint32_t res_ssa) {
  nir_builder *b = mc->b;
  if (mc->phi_ptrs[phi].is_ptr) {
    airn_mesa_ptr_t *dst = &mc->ssa_ptrs[res_ssa];
    dst->base_va = nir_load_var(b, mc->phi_ptrs[phi].base_va);
    dst->byte_len = nir_load_var(b, mc->phi_ptrs[phi].byte_len);
    dst->access = nir_load_var(b, mc->phi_ptrs[phi].access);
    dst->offset = nir_load_var(b, mc->phi_ptrs[phi].offset);
    dst->obj_id = nir_load_var(b, mc->phi_ptrs[phi].obj_id);
    dst->budget = nir_load_var(b, mc->phi_ptrs[phi].budget);
    dst->space = mc->phi_ptrs[phi].space;
    dst->valid = true;
  } else if (mc->phi_vars[phi]) {
    mc->ssa_defs[res_ssa] = nir_load_var(b, mc->phi_vars[phi]);
  }
}

#endif /* AIRN_NIR_EMIT_H */
