/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Minimal Mesa nir_builder API stub header with bit-size/component validation
 * for host ASan+UBSan verification of the AIRN_MESA_BUILD path in mesa/airn_to_nir.c.
 */
#ifndef TEST_MESA_NIR_STUB_H
#define TEST_MESA_NIR_STUB_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef AIRN_USE_MESA_SHADER_STAGE
typedef enum {
  MESA_SHADER_VERTEX = 0,
  MESA_SHADER_FRAGMENT = 4,
  MESA_SHADER_COMPUTE = 5,
} mesa_shader_stage;
#else
typedef enum {
  MESA_SHADER_VERTEX = 0,
  MESA_SHADER_FRAGMENT = 4,
  MESA_SHADER_COMPUTE = 5,
} gl_shader_stage;
#endif

typedef enum {
  SCOPE_NONE = 0,
  SCOPE_DEVICE = 1,
  SCOPE_WORKGROUP = 2,
  SCOPE_SUBGROUP = 3,
} mesa_scope;

typedef enum {
  NIR_MEMORY_ACQUIRE = 1 << 0,
  NIR_MEMORY_RELEASE = 1 << 1,
  NIR_MEMORY_ACQ_REL = 1 << 2,
} nir_memory_semantics;

enum gl_access_qualifier {
  ACCESS_COHERENT = 1 << 0,
  ACCESS_VOLATILE = 1 << 1,
};

typedef enum {
  nir_var_mem_shared = 1 << 0,
  nir_var_mem_global = 1 << 1,
} nir_variable_mode;

typedef enum {
  nir_jump_return = 0,
  nir_jump_break = 1,
  nir_jump_continue = 2,
} nir_jump_type;

typedef enum {
  nir_atomic_op_iadd = 0,
  nir_atomic_op_imin,
  nir_atomic_op_umin,
  nir_atomic_op_imax,
  nir_atomic_op_umax,
  nir_atomic_op_iand,
  nir_atomic_op_ior,
  nir_atomic_op_ixor,
  nir_atomic_op_xchg,
  nir_atomic_op_cmpxchg,
} nir_atomic_op;

typedef enum {
  nir_op_iadd = 0,
  nir_op_fadd,
  nir_op_imul,
  nir_op_fmul,
  nir_op_imin,
  nir_op_umin,
  nir_op_fmin,
  nir_op_imax,
  nir_op_umax,
  nir_op_fmax,
  nir_op_iand,
  nir_op_ior,
  nir_op_ixor,
} nir_op;

enum glsl_base_type {
  GLSL_TYPE_UINT = 0,
  GLSL_TYPE_INT,
  GLSL_TYPE_FLOAT,
  GLSL_TYPE_FLOAT16,
  GLSL_TYPE_DOUBLE,
  GLSL_TYPE_UINT8,
  GLSL_TYPE_INT8,
  GLSL_TYPE_UINT16,
  GLSL_TYPE_INT16,
  GLSL_TYPE_UINT64,
  GLSL_TYPE_INT64,
  GLSL_TYPE_BOOL,
};

struct glsl_type {
  unsigned comps;
  unsigned bits;
  unsigned array_len;
};

#ifdef AIRN_MESA_26_SPEC
struct nir_spirv_specialization_entry {
  uint32_t id;
  uint32_t size;
  const uint8_t *data;
  bool defined_on_module;
};

struct nir_spirv_specialization {
  uint32_t num_entries;
  struct nir_spirv_specialization_entry *entries;
};
#else
struct nir_spirv_specialization {
  uint32_t id;
  union {
    uint32_t u32;
    uint64_t u64;
  } value;
  bool defined_on_module;
};
#endif

struct spirv_to_nir_options {
#ifdef AIRN_MESA_26_SPEC
  uint32_t float_controls_execution_mode;
  uint32_t group_non_uniform_subgroup_size;
#else
  int dummy;
#endif
};

typedef struct nir_shader_compiler_options {
  int dummy;
} nir_shader_compiler_options;

typedef struct nir_def {
  unsigned num_components;
  unsigned bit_size;
} nir_def;

typedef struct nir_variable {
  unsigned comps;
  unsigned bits;
  unsigned array_len;
} nir_variable;

typedef struct nir_deref_instr {
  unsigned comps;
  unsigned bits;
} nir_deref_instr;

typedef struct nir_shader_info {
  bool internal;
  uint32_t workgroup_size[3];
  bool workgroup_size_variable;
  uint32_t shared_size;
#ifdef AIRN_MESA_26_SPEC
  uint32_t float_controls_execution_mode;
  uint32_t api_subgroup_size;
  uint32_t max_subgroup_size;
#endif
} nir_shader_info;

typedef struct nir_function_impl {
  int dummy;
} nir_function_impl;

struct nir_shader;

typedef struct nir_loop {
  struct nir_shader *shader;
  bool has_continue_construct;
} nir_loop;

typedef struct nir_shader {
  nir_shader_info info;
  uint32_t num_uniforms;
  nir_function_impl impl;
  nir_def **allocs;
  size_t num_allocs;
  size_t allocs_cap;
  nir_variable **vars;
  size_t num_vars;
  size_t vars_cap;
  nir_deref_instr **derefs;
  size_t num_derefs;
  size_t derefs_cap;
  int if_depth;
  int loop_depth;
  size_t loop_count;
  size_t continue_construct_count;
  bool lowered_continue_constructs;
  bool ran_opt_dce;
  nir_loop scratch_loop;
  size_t op_count;
} nir_shader;

typedef struct nir_builder {
  nir_shader *shader;
  nir_function_impl *impl;
} nir_builder;

static inline void ralloc_free(void *ptr) {
  nir_shader *s = (nir_shader *)ptr;
  if (!s) return;
  for (size_t i = 0; i < s->num_allocs; ++i) free(s->allocs[i]);
  free(s->allocs);
  for (size_t i = 0; i < s->num_vars; ++i) free(s->vars[i]);
  free(s->vars);
  for (size_t i = 0; i < s->num_derefs; ++i) free(s->derefs[i]);
  free(s->derefs);
  free(s);
}

static inline nir_def *stub_new_def(nir_builder *b, unsigned comps, unsigned bits) {
  nir_shader *s = b->shader;
  s->op_count++;
  if (s->num_allocs == s->allocs_cap) {
    size_t nc = s->allocs_cap ? s->allocs_cap * 2u : 64u;
    s->allocs = (nir_def **)realloc(s->allocs, nc * sizeof(nir_def *));
    s->allocs_cap = nc;
  }
  nir_def *d = (nir_def *)calloc(1, sizeof(nir_def));
  d->num_components = comps ? comps : 1u;
  d->bit_size = bits ? bits : 32u;
  s->allocs[s->num_allocs++] = d;
  return d;
}

static inline nir_deref_instr *stub_new_deref(nir_builder *b, unsigned comps, unsigned bits) {
  nir_shader *s = b->shader;
  s->op_count++;
  if (s->num_derefs == s->derefs_cap) {
    size_t nc = s->derefs_cap ? s->derefs_cap * 2u : 32u;
    s->derefs = (nir_deref_instr **)realloc(s->derefs, nc * sizeof(nir_deref_instr *));
    s->derefs_cap = nc;
  }
  nir_deref_instr *d = (nir_deref_instr *)calloc(1, sizeof(nir_deref_instr));
  d->comps = comps ? comps : 1u;
  d->bits = bits ? bits : 32u;
  s->derefs[s->num_derefs++] = d;
  return d;
}

#ifdef AIRN_USE_MESA_SHADER_STAGE
static inline nir_builder stub_init_shader(mesa_shader_stage st)
#else
static inline nir_builder stub_init_shader(gl_shader_stage st)
#endif
{
  (void)st;
  nir_shader *s = (nir_shader *)calloc(1, sizeof(nir_shader));
  s->info.internal = true;
  nir_builder b;
  b.shader = s;
  b.impl = &s->impl;
  return b;
}

#define nir_builder_init_simple_shader(st, opts, fmt, ...) stub_init_shader(st)

static inline const struct glsl_type *glsl_vector_type(enum glsl_base_type base, unsigned comps) {
  static struct glsl_type tab[12][17];
  unsigned bits = 32u;
  switch (base) {
  case GLSL_TYPE_BOOL: bits = 1u; break;
  case GLSL_TYPE_UINT8:
  case GLSL_TYPE_INT8: bits = 8u; break;
  case GLSL_TYPE_UINT16:
  case GLSL_TYPE_INT16:
  case GLSL_TYPE_FLOAT16: bits = 16u; break;
  case GLSL_TYPE_UINT64:
  case GLSL_TYPE_INT64:
  case GLSL_TYPE_DOUBLE: bits = 64u; break;
  default: bits = 32u; break;
  }
  unsigned c = (comps >= 1u && comps <= 16u) ? comps : 1u;
  unsigned bi = (unsigned)base < 12u ? (unsigned)base : 0u;
  tab[bi][c].comps = c;
  tab[bi][c].bits = bits;
  tab[bi][c].array_len = 0u;
  return &tab[bi][c];
}

static inline const struct glsl_type *glsl_uint_type(void) {
  return glsl_vector_type(GLSL_TYPE_UINT, 1u);
}
static inline const struct glsl_type *glsl_uint64_t_type(void) {
  return glsl_vector_type(GLSL_TYPE_UINT64, 1u);
}
static inline const struct glsl_type *glsl_array_type(const struct glsl_type *elem,
                                                      unsigned length,
                                                      unsigned stride) {
  (void)stride;
  assert(length > 0u && length <= AIRN_MAX_CONST_DATA_BYTES / 4u);
  static struct glsl_type arr_ty;
  arr_ty.comps = elem ? elem->comps : 1u;
  arr_ty.bits = elem ? elem->bits : 32u;
  arr_ty.array_len = length;
  return &arr_ty;
}

static inline nir_variable *nir_local_variable_create(nir_function_impl *impl,
                                                      const struct glsl_type *ty,
                                                      const char *name) {
  (void)name;
  nir_shader *s = (nir_shader *)((char *)impl - offsetof(nir_shader, impl));
  if (s->num_vars == s->vars_cap) {
    size_t nc = s->vars_cap ? s->vars_cap * 2u : 16u;
    s->vars = (nir_variable **)realloc(s->vars, nc * sizeof(nir_variable *));
    s->vars_cap = nc;
  }
  nir_variable *v = (nir_variable *)calloc(1, sizeof(nir_variable));
  v->comps = ty ? ty->comps : 1u;
  v->bits = ty ? ty->bits : 32u;
  v->array_len = ty ? ty->array_len : 0u;
  s->vars[s->num_vars++] = v;
  return v;
}

static inline nir_deref_instr *nir_build_deref_var(nir_builder *b, nir_variable *var) {
  return stub_new_deref(b, var->comps, var->bits);
}
static inline nir_deref_instr *nir_build_deref_array(nir_builder *b,
                                                     nir_deref_instr *parent,
                                                     nir_def *idx) {
  (void)idx;
  return stub_new_deref(b, parent->comps, parent->bits);
}
static inline nir_deref_instr *nir_build_deref_array_imm(nir_builder *b,
                                                         nir_deref_instr *parent,
                                                         int64_t idx) {
  (void)idx;
  return stub_new_deref(b, parent->comps, parent->bits);
}
static inline nir_def *nir_load_deref(nir_builder *b, nir_deref_instr *d) {
  return stub_new_def(b, d->comps, d->bits);
}
static inline void nir_store_deref(nir_builder *b, nir_deref_instr *d, nir_def *val, unsigned mask) {
  (void)d; (void)val; (void)mask; b->shader->op_count++;
}

static inline nir_def *nir_imm_int(nir_builder *b, uint32_t v) { (void)v; return stub_new_def(b, 1, 32); }
static inline nir_def *nir_imm_int64(nir_builder *b, uint64_t v) { (void)v; return stub_new_def(b, 1, 64); }
static inline nir_def *nir_imm_intN_t(nir_builder *b, uint64_t v, unsigned bs) { (void)v; return stub_new_def(b, 1, bs); }
static inline nir_def *nir_imm_floatN_t(nir_builder *b, double v, unsigned bs) { (void)v; return stub_new_def(b, 1, bs); }
static inline nir_def *nir_imm_bool(nir_builder *b, bool v) { (void)v; return stub_new_def(b, 1, 1); }
static inline nir_def *nir_imm_zero(nir_builder *b, unsigned c, unsigned bs) { return stub_new_def(b, c, bs); }
static inline nir_def *nir_imm_false(nir_builder *b) { return stub_new_def(b, 1, 1); }
static inline nir_def *nir_imm_true(nir_builder *b) { return stub_new_def(b, 1, 1); }
static inline nir_def *nir_vec(nir_builder *b, nir_def **src, unsigned comps) {
  unsigned bs = (comps > 0u && src && src[0]) ? src[0]->bit_size : 32u;
  return stub_new_def(b, comps, bs);
}
static inline nir_def *nir_channel(nir_builder *b, nir_def *v, unsigned c) {
  assert(c < v->num_components);
  return stub_new_def(b, 1, v->bit_size);
}
static inline nir_def *nir_bitcast_vector(nir_builder *b, nir_def *src, unsigned dest_bit_size) {
  unsigned total = src->num_components * src->bit_size;
  assert(dest_bit_size > 0u && total % dest_bit_size == 0u);
  return stub_new_def(b, total / dest_bit_size, dest_bit_size);
}

static inline nir_def *nir_load_global_invocation_id(nir_builder *b, unsigned bs) { return stub_new_def(b, 3, bs); }
static inline nir_def *nir_load_local_invocation_id(nir_builder *b) { return stub_new_def(b, 3, 32); }
static inline nir_def *nir_load_workgroup_id(nir_builder *b) { return stub_new_def(b, 3, 32); }
static inline nir_def *nir_load_workgroup_size(nir_builder *b) { return stub_new_def(b, 3, 32); }
static inline nir_def *nir_load_num_workgroups(nir_builder *b) { return stub_new_def(b, 3, 32); }
static inline nir_def *nir_load_local_invocation_index(nir_builder *b) { return stub_new_def(b, 1, 32); }
static inline nir_def *nir_load_subgroup_invocation(nir_builder *b) { return stub_new_def(b, 1, 32); }
static inline nir_def *nir_load_subgroup_size(nir_builder *b) { return stub_new_def(b, 1, 32); }
static inline nir_def *nir_load_subgroup_id(nir_builder *b) { return stub_new_def(b, 1, 32); }
static inline nir_def *nir_load_num_subgroups(nir_builder *b) { return stub_new_def(b, 1, 32); }
static inline nir_def *nir_trim_vector(nir_builder *b, nir_def *d, unsigned c) { return stub_new_def(b, c, d->bit_size); }

static inline nir_def *nir_load_var(nir_builder *b, nir_variable *v) {
  return stub_new_def(b, v ? v->comps : 1u, v ? v->bits : 32u);
}
static inline void nir_store_var(nir_builder *b, nir_variable *v, nir_def *d, unsigned mask) {
  (void)v; (void)d; (void)mask; b->shader->op_count++;
}

static inline void nir_push_if(nir_builder *b, nir_def *cond) { assert(cond->bit_size == 1u); b->shader->if_depth++; b->shader->op_count++; }
static inline void nir_push_else(nir_builder *b, void *nif) { (void)nif; b->shader->op_count++; }
static inline void nir_pop_if(nir_builder *b, void *nif) { (void)nif; b->shader->if_depth--; b->shader->op_count++; }
static inline nir_def *nir_if_phi(nir_builder *b, nir_def *t, nir_def *f) {
  if (t && f) {
    assert(t->bit_size == f->bit_size && t->num_components == f->num_components);
  }
  nir_def *ref = t ? t : f;
  return stub_new_def(b, ref ? ref->num_components : 1u, ref ? ref->bit_size : 32u);
}
static inline nir_loop *nir_push_loop(nir_builder *b) {
  b->shader->loop_depth++;
  b->shader->loop_count++;
  b->shader->op_count++;
  b->shader->scratch_loop.shader = b->shader;
  b->shader->scratch_loop.has_continue_construct = false;
  return &b->shader->scratch_loop;
}
static inline void nir_pop_loop(nir_builder *b, void *nl) { (void)nl; b->shader->loop_depth--; b->shader->op_count++; }
static inline void nir_jump(nir_builder *b, nir_jump_type jt) { (void)jt; b->shader->op_count++; }
#ifdef AIRN_MESA_26_SPEC
static inline void nir_loop_add_continue_construct(nir_loop *loop) {
  assert(loop != NULL && loop->shader != NULL);
  loop->has_continue_construct = true;
  loop->shader->continue_construct_count++;
}
static inline bool nir_lower_continue_constructs(nir_shader *s) {
  assert(s != NULL);
  s->lowered_continue_constructs = true;
  return true;
}
static inline bool nir_opt_dce(nir_shader *s) {
  assert(s != NULL);
  s->ran_opt_dce = true;
  return false;
}
#endif

#define STUB_BIN_SAME(fn) \
  static inline nir_def *fn(nir_builder *b, nir_def *x, nir_def *y) { assert(x->bit_size == y->bit_size); return stub_new_def(b, x->num_components, x->bit_size); }
#define STUB_BIN_SHIFT(fn) \
  static inline nir_def *fn(nir_builder *b, nir_def *x, nir_def *y) { assert(y->bit_size == 32u); return stub_new_def(b, x->num_components, x->bit_size); }
#define STUB_BIN_BOOL(fn) \
  static inline nir_def *fn(nir_builder *b, nir_def *x, nir_def *y) { assert(x->bit_size == y->bit_size); return stub_new_def(b, x->num_components, 1); }
#define STUB_UN_SAME(fn) \
  static inline nir_def *fn(nir_builder *b, nir_def *x) { return stub_new_def(b, x->num_components, x->bit_size); }

STUB_BIN_SAME(nir_iadd)
STUB_BIN_SAME(nir_isub)
STUB_BIN_SAME(nir_imul)
STUB_BIN_SAME(nir_imul_high)
STUB_BIN_SAME(nir_umul_high)
STUB_BIN_SAME(nir_udiv)
STUB_BIN_SAME(nir_idiv)
STUB_BIN_SAME(nir_umod)
STUB_BIN_SAME(nir_irem)
STUB_BIN_SHIFT(nir_ishl)
STUB_BIN_SHIFT(nir_ushr)
STUB_BIN_SHIFT(nir_ishr)
STUB_BIN_SAME(nir_iand)
STUB_BIN_SAME(nir_ior)
STUB_BIN_SAME(nir_ixor)
STUB_BIN_SAME(nir_fadd)
STUB_BIN_SAME(nir_fsub)
STUB_BIN_SAME(nir_fmul)
STUB_BIN_SAME(nir_fdiv)
STUB_BIN_SAME(nir_frem)
STUB_BIN_SAME(nir_fpow)
STUB_BIN_SAME(nir_fmin)
STUB_BIN_SAME(nir_fmax)
STUB_BIN_SAME(nir_imin)
STUB_BIN_SAME(nir_imax)
STUB_BIN_SAME(nir_umin)
STUB_BIN_SAME(nir_umax)
STUB_BIN_BOOL(nir_ieq)
STUB_BIN_BOOL(nir_ine)
STUB_BIN_BOOL(nir_ult)
STUB_BIN_BOOL(nir_uge)
STUB_BIN_BOOL(nir_ilt)
STUB_BIN_BOOL(nir_ige)
STUB_BIN_BOOL(nir_feq)
STUB_BIN_BOOL(nir_flt)
STUB_BIN_BOOL(nir_fge)
STUB_BIN_BOOL(nir_fneu)
STUB_UN_SAME(nir_fneg)
STUB_UN_SAME(nir_ineg)
STUB_UN_SAME(nir_inot)
STUB_UN_SAME(nir_fabs)
STUB_UN_SAME(nir_iabs)
STUB_UN_SAME(nir_fsign)
STUB_UN_SAME(nir_isign)
STUB_UN_SAME(nir_ffloor)
STUB_UN_SAME(nir_fceil)
STUB_UN_SAME(nir_ftrunc)
STUB_UN_SAME(nir_fround_even)
STUB_UN_SAME(nir_ffract)
STUB_UN_SAME(nir_fsqrt)
STUB_UN_SAME(nir_frsq)
STUB_UN_SAME(nir_fsin)
STUB_UN_SAME(nir_fcos)
STUB_UN_SAME(nir_fexp2)
STUB_UN_SAME(nir_flog2)
STUB_UN_SAME(nir_fsat)
static inline nir_def *nir_uclz(nir_builder *b, nir_def *x) { assert(x->bit_size == 32u); return stub_new_def(b, x->num_components, 32); }
static inline nir_def *nir_bit_count(nir_builder *b, nir_def *x) { assert(x->bit_size == 32u); return stub_new_def(b, x->num_components, 32); }
static inline nir_def *nir_bitfield_reverse(nir_builder *b, nir_def *x) { assert(x->bit_size == 32u); return stub_new_def(b, x->num_components, 32); }

static inline nir_def *nir_fdot(nir_builder *b, nir_def *x, nir_def *y) {
  assert(x->bit_size == y->bit_size);
  return stub_new_def(b, 1, x->bit_size);
}
static inline nir_def *nir_find_lsb(nir_builder *b, nir_def *x) { return stub_new_def(b, x->num_components, 32); }
static inline nir_def *nir_iadd_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_imul_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_iand_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_ior_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_ushr_imm(nir_builder *b, nir_def *x, unsigned imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_ishl_imm(nir_builder *b, nir_def *x, unsigned imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
static inline nir_def *nir_ieq_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, 1); }
static inline nir_def *nir_ine_imm(nir_builder *b, nir_def *x, uint64_t imm) { (void)imm; return stub_new_def(b, x->num_components, 1); }
static inline nir_def *nir_fmul_imm(nir_builder *b, nir_def *x, double imm) { (void)imm; return stub_new_def(b, x->num_components, x->bit_size); }
#ifdef AIRN_MESA_26_SPEC
static inline nir_def *nir_ffma_weak(nir_builder *b, nir_def *a, nir_def *x, nir_def *y) { (void)x; (void)y; return stub_new_def(b, a->num_components, a->bit_size); }
#else
static inline nir_def *nir_ffma(nir_builder *b, nir_def *a, nir_def *x, nir_def *y) { (void)x; (void)y; return stub_new_def(b, a->num_components, a->bit_size); }
#endif
static inline nir_def *nir_fclamp(nir_builder *b, nir_def *a, nir_def *x, nir_def *y) { (void)x; (void)y; return stub_new_def(b, a->num_components, a->bit_size); }
static inline nir_def *nir_flrp(nir_builder *b, nir_def *a, nir_def *x, nir_def *y) { (void)x; (void)y; return stub_new_def(b, a->num_components, a->bit_size); }
static inline nir_def *nir_bcsel(nir_builder *b, nir_def *c, nir_def *t, nir_def *f) {
  assert(c->bit_size == 1u && t->bit_size == f->bit_size);
  return stub_new_def(b, t->num_components, t->bit_size);
}
static inline nir_def *nir_vector_extract(nir_builder *b, nir_def *v, nir_def *i) { (void)i; return stub_new_def(b, 1, v->bit_size); }
static inline nir_def *nir_vector_insert(nir_builder *b, nir_def *v, nir_def *e, nir_def *i) { (void)e; (void)i; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_u2u32(nir_builder *b, nir_def *x) { assert(x->bit_size != 1u); return stub_new_def(b, x->num_components, 32); }
static inline nir_def *nir_i2i64(nir_builder *b, nir_def *x) { assert(x->bit_size != 1u); return stub_new_def(b, x->num_components, 64); }
static inline nir_def *nir_u2uN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size != 1u && bs != 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_i2iN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size != 1u && bs != 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_b2iN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size == 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_b2fN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size == 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_f2uN(nir_builder *b, nir_def *x, unsigned bs) { return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_f2iN(nir_builder *b, nir_def *x, unsigned bs) { return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_u2fN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size != 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_i2fN(nir_builder *b, nir_def *x, unsigned bs) { assert(x->bit_size != 1u); return stub_new_def(b, x->num_components, bs); }
static inline nir_def *nir_f2fN(nir_builder *b, nir_def *x, unsigned bs) { return stub_new_def(b, x->num_components, bs); }

static inline nir_def *nir_ballot(nir_builder *b, unsigned c, unsigned bs, nir_def *v) { (void)v; return stub_new_def(b, c, bs); }
static inline nir_def *nir_vote_all(nir_builder *b, unsigned c, nir_def *v) { (void)v; return stub_new_def(b, c, 1); }
static inline nir_def *nir_vote_any(nir_builder *b, unsigned c, nir_def *v) { (void)v; return stub_new_def(b, c, 1); }
static inline nir_def *nir_read_invocation(nir_builder *b, nir_def *v, nir_def *idx) { (void)idx; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_read_first_invocation(nir_builder *b, nir_def *v) { return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_shuffle(nir_builder *b, nir_def *v, nir_def *idx) { (void)idx; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_shuffle_up(nir_builder *b, nir_def *v, nir_def *d) { (void)d; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_shuffle_down(nir_builder *b, nir_def *v, nir_def *d) { (void)d; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_shuffle_xor(nir_builder *b, nir_def *v, nir_def *m) { (void)m; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_quad_broadcast(nir_builder *b, nir_def *v, nir_def *l) { (void)l; return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_quad_swap_horizontal(nir_builder *b, nir_def *v) { return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_quad_swap_vertical(nir_builder *b, nir_def *v) { return stub_new_def(b, v->num_components, v->bit_size); }
static inline nir_def *nir_quad_swap_diagonal(nir_builder *b, nir_def *v) { return stub_new_def(b, v->num_components, v->bit_size); }

#define nir_reduce(b, v, ...) stub_new_def((b), (v)->num_components, (v)->bit_size)
#define nir_inclusive_scan(b, v, ...) stub_new_def((b), (v)->num_components, (v)->bit_size)
#define nir_exclusive_scan(b, v, ...) stub_new_def((b), (v)->num_components, (v)->bit_size)
static inline nir_def *nir_pack_64_2x32(nir_builder *b, nir_def *v) {
  assert(v->num_components == 2u && v->bit_size == 32u);
  return stub_new_def(b, 1, 64);
}
#define nir_load_push_constant(b, comps, bs, off, ...) ((void)(off), stub_new_def((b), (comps), (bs)))
#ifdef AIRN_MESA_26_SPEC
#define nir_load_global(b, comps, bs, addr, ...) ((void)(addr), stub_new_def((b), (comps), (bs)))
#define nir_store_global(b, val, addr, ...) do { (void)(val); (void)(addr); (b)->shader->op_count++; } while (0)
#else
#define nir_build_load_global(b, comps, bs, addr, ...) ((void)(addr), stub_new_def((b), (comps), (bs)))
#define nir_build_store_global(b, val, addr, ...) do { (void)(val); (void)(addr); (b)->shader->op_count++; } while (0)
#endif
#define nir_load_shared(b, comps, bs, off, ...) ((void)(off), stub_new_def((b), (comps), (bs)))
#define nir_store_shared(b, val, off, ...) do { (void)(val); (void)(off); (b)->shader->op_count++; } while (0)
#define nir_global_atomic(b, bs, addr, val, ...) ((void)(addr), (void)(val), stub_new_def((b), 1, (bs)))
#define nir_shared_atomic(b, bs, off, val, ...) ((void)(off), (void)(val), stub_new_def((b), 1, (bs)))
#define nir_global_atomic_swap(b, bs, addr, cmp, val, ...) ((void)(addr), (void)(cmp), (void)(val), stub_new_def((b), 1, (bs)))
#define nir_shared_atomic_swap(b, bs, off, cmp, val, ...) ((void)(off), (void)(cmp), (void)(val), stub_new_def((b), 1, (bs)))
#define nir_barrier(b, ...) do { (b)->shader->op_count++; } while (0)

#endif /* TEST_MESA_NIR_STUB_H */
