/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: MIT
 *
 * Versioned binary AIRN v1 wire format and Root Block ABI contract.
 * Byte-for-byte mirror of crates/air2-nir/src/format.rs.
 */
#ifndef AIRN_FORMAT_H
#define AIRN_FORMAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Wire header identification */
#define AIRN_MAGIC              0x4E524941u /* "AIRN" little-endian */
#define AIRN_SPV_COMPAT_VERSION 0x00010500u /* SPIR-V 1.5 version word for VkShaderModule passthrough */
#define AIRN_VERSION            1u
#define AIRN_ROOT_BLOCK_VERSION 1u
#define AIRN_HEADER_BYTES       64u
#define AIRN_NO_SSA             0xFFFFFFFFu

/* Locked Root Block & Push Constant layout */
#define AIRN_ROOT_PUSH_CONST_BYTES     16u
#define AIRN_ROOT_PUSH_FLAG_HAS_TG     (1u << 0)
#define AIRN_ROOT_BLOCK_MAX_BUFFERS    32u
#define AIRN_ROOT_BLOCK_BUF_STRIDE     32u
#define AIRN_ROOT_BUF_ACCESS_READ      (1u << 0)
#define AIRN_ROOT_BUF_ACCESS_WRITE     (1u << 1)
#define AIRN_ROOT_BLOCK_TG_BASE_OFF    1024u
#define AIRN_ROOT_BLOCK_TG_LEN_OFF     1152u
#define AIRN_ROOT_BLOCK_GRID_SIZE_OFF  1280u
#define AIRN_ROOT_BLOCK_TG_TOTAL_OFF   1292u
#define AIRN_ROOT_BLOCK_BYTES          1296u
#define AIRN_ROOT_BLOCK_ALIGNED_BYTES  1344u

/* Hard validation & allocation caps (untrusted blob safety) */
#define AIRN_MAX_BLOB_BYTES       (16u * 1024u * 1024u)
#define AIRN_MAX_NAME_LEN         256u
#define AIRN_MAX_BINDINGS         32u
#define AIRN_MAX_TG_SLOTS         32u
#define AIRN_MAX_FUNC_CONSTS      256u
#define AIRN_MAX_TYPES            4096u
#define AIRN_MAX_STRUCT_FIELDS    16384u
#define AIRN_MAX_CONSTS           16384u
#define AIRN_MAX_CONST_DATA_BYTES 65536u
#define AIRN_MAX_GLOBALS          256u
#define AIRN_MAX_FUNCS            128u
#define AIRN_MAX_PARAMS           256u
#define AIRN_MAX_SSA_DEFS         131072u
#define AIRN_MAX_LOCALS           1024u
#define AIRN_MAX_PHIS             32768u
#define AIRN_MAX_INSTS            262144u
#define AIRN_MAX_EXTRA_WORDS      512u
#define AIRN_MAX_CFG_DEPTH        64u
#define AIRN_MAX_WORKGROUP_DIM    65535u

/* Header flags */
#define AIRN_FLAG_HAS_INT64         (1u << 0)
#define AIRN_FLAG_HAS_FLOAT16       (1u << 1)
#define AIRN_FLAG_HAS_STORAGE_16BIT (1u << 2)
#define AIRN_FLAG_HAS_STORAGE_8BIT  (1u << 3)
#define AIRN_FLAG_HAS_SUBGROUPS     (1u << 4)
#define AIRN_FLAG_HAS_DYN_TG        (1u << 5)
#define AIRN_FLAGS_ALL              (0x3Fu)

/* Stage codes */
#define AIRN_STAGE_VERTEX   0u
#define AIRN_STAGE_FRAGMENT 1u
#define AIRN_STAGE_COMPUTE  2u

/* Type kinds */
#define AIRN_TY_VOID      0u
#define AIRN_TY_BOOL      1u
#define AIRN_TY_UINT      2u
#define AIRN_TY_SINT      3u
#define AIRN_TY_FLOAT     4u
#define AIRN_TY_VEC       5u
#define AIRN_TY_ARRAY     6u
#define AIRN_TY_STRUCT    7u
#define AIRN_TY_PTR       8u
#define AIRN_TY_MATRIX8X8 9u
#define AIRN_TY_OPAQUE    10u

/* Constant kinds */
#define AIRN_CONST_SCALAR      0u
#define AIRN_CONST_ZERO        1u
#define AIRN_CONST_UNDEF       2u
#define AIRN_CONST_DATA_BYTES  3u
#define AIRN_CONST_GLOBAL_ADDR 4u

/* Pointer spaces */
#define AIRN_SPACE_DEVICE        0u
#define AIRN_SPACE_CONSTANT      1u
#define AIRN_SPACE_IMMEDIATE     2u
#define AIRN_SPACE_WORKGROUP     3u
#define AIRN_SPACE_PRIVATE_CONST 4u
#define AIRN_SPACE_LOCAL         5u
#define AIRN_SPACE_FUNC_CONST    6u
#define AIRN_SPACE_NULL          7u

/* Pointer root kinds */
#define AIRN_ROOT_ARG        0u
#define AIRN_ROOT_GLOBAL     1u
#define AIRN_ROOT_LOCAL      2u
#define AIRN_ROOT_SELECT     3u
#define AIRN_ROOT_FLAT       4u
#define AIRN_ROOT_FUNC_CONST 5u
#define AIRN_ROOT_NULL       6u

/* Parameter kinds */
#define AIRN_PARAM_PLAIN       0u
#define AIRN_PARAM_BUILTIN     1u
#define AIRN_PARAM_BINDING     2u
#define AIRN_PARAM_TG_SLOT     3u
#define AIRN_PARAM_DISABLED_FC 4u

/* Builtin codes */
#define AIRN_BI_GLOBAL_INVOCATION_ID         0u
#define AIRN_BI_LOCAL_INVOCATION_ID          1u
#define AIRN_BI_WORKGROUP_ID                 2u
#define AIRN_BI_WORKGROUP_SIZE               3u
#define AIRN_BI_NUM_WORKGROUPS               4u
#define AIRN_BI_GRID_SIZE                    5u
#define AIRN_BI_LOCAL_INVOCATION_INDEX       6u
#define AIRN_BI_SUBGROUP_LOCAL_INVOCATION_ID 7u
#define AIRN_BI_SUBGROUP_SIZE                8u
#define AIRN_BI_SUBGROUP_ID                  9u
#define AIRN_BI_NUM_SUBGROUPS                10u

/* Instruction opcodes */
#define AIRN_OP_CONST           1u
#define AIRN_OP_ALLOCA          2u
#define AIRN_OP_BINOP           3u
#define AIRN_OP_UNOP            4u
#define AIRN_OP_CAST            5u
#define AIRN_OP_CMP             6u
#define AIRN_OP_SELECT          7u
#define AIRN_OP_LOAD            8u
#define AIRN_OP_STORE           9u
#define AIRN_OP_ATOMIC_RMW      10u
#define AIRN_OP_ATOMIC_CAS      11u
#define AIRN_OP_FENCE           12u
#define AIRN_OP_GEP             13u
#define AIRN_OP_EXTRACT_ELEM    14u
#define AIRN_OP_INSERT_ELEM     15u
#define AIRN_OP_SHUFFLE_VEC     16u
#define AIRN_OP_EXTRACT_VAL     17u
#define AIRN_OP_INSERT_VAL      18u
#define AIRN_OP_FREEZE          19u
#define AIRN_OP_MATH            20u
#define AIRN_OP_BARRIER         21u
#define AIRN_OP_SUBGROUP        22u
#define AIRN_OP_READ_BUILTIN    23u
#define AIRN_OP_READ_FUNC_CONST 24u
#define AIRN_OP_MEMCOPY         25u
#define AIRN_OP_MEMSET          26u
#define AIRN_OP_PHI_READ        27u
#define AIRN_OP_PHI_WRITE       28u
#define AIRN_OP_GLOBAL_ADDR     29u
#define AIRN_OP_IF_BEGIN        30u
#define AIRN_OP_ELSE            31u
#define AIRN_OP_IF_END          32u
#define AIRN_OP_LOOP_BEGIN      33u
#define AIRN_OP_LOOP_END        34u
#define AIRN_OP_SWITCH_BEGIN    35u
#define AIRN_OP_SWITCH_CASE     36u
#define AIRN_OP_SWITCH_DEFAULT  37u
#define AIRN_OP_SWITCH_END      38u
#define AIRN_OP_BREAK           39u
#define AIRN_OP_CONTINUE        40u
#define AIRN_OP_RETURN          41u
#define AIRN_OP_UNREACHABLE     42u
#define AIRN_OP_MAX             42u

typedef struct airn_header {
  uint32_t magic;
  uint32_t spv_compat_version;
  uint32_t airn_version;
  uint32_t flags;
  uint32_t payload_bytes;
  uint32_t payload_crc32;
  uint32_t root_block_version;
  uint32_t stage;
  uint32_t workgroup_size[3];
  uint32_t local_size_spec_id_base;
  uint32_t num_types;
  uint32_t num_consts;
  uint32_t num_globals;
  uint32_t num_funcs;
} airn_header_t;

typedef struct airn_type_desc {
  uint8_t kind;
  uint8_t bit_size;
  uint8_t vec_len;
  uint8_t sub_kind;
  uint32_t elem_type;
  uint32_t count;
  uint32_t byte_size;
} airn_type_desc_t;

typedef enum airn_status {
  AIRN_OK = 0,
  AIRN_ERR_INVALID_ARG = 1,
  AIRN_ERR_HEADER = 2,
  AIRN_ERR_CRC = 3,
  AIRN_ERR_BOUNDS = 4,
  AIRN_ERR_SSA = 5,
  AIRN_ERR_TYPE = 6,
  AIRN_ERR_CFG = 7,
  AIRN_ERR_OOM = 8
} airn_status_t;

/* Compute standard IEEE 802.3 CRC-32. */
uint32_t airn_crc32_ieee(const uint8_t *data, size_t len);

#ifdef AIRN_MESA_BUILD
#ifdef AIRN_TEST_STUB_NIR
#include "test_mesa_nir_stub.h"
#else
#include "compiler/nir/nir.h"
#include "compiler/spirv/nir_spirv.h"
#endif

/* Mesa 25.3+ renamed gl_shader_stage to mesa_shader_stage; accept both. */
#if defined(AIRN_USE_MESA_SHADER_STAGE)
typedef mesa_shader_stage airn_mesa_stage_t;
#else
typedef gl_shader_stage airn_mesa_stage_t;
#endif

#if defined(AIRN_MESA_26_SPEC)
nir_shader *airn_to_nir(const uint32_t *words,
                        size_t word_count,
                        const struct nir_spirv_specialization *spec,
                        airn_mesa_stage_t stage,
                        const char *entry_point_name,
                        const struct spirv_to_nir_options *options,
                        const nir_shader_compiler_options *nir_options);
#else
nir_shader *airn_to_nir(const uint32_t *words,
                        size_t word_count,
                        const struct nir_spirv_specialization *spec,
                        unsigned num_spec,
                        airn_mesa_stage_t stage,
                        const char *entry_point_name,
                        const struct spirv_to_nir_options *options,
                        const nir_shader_compiler_options *nir_options);
#endif
#else
/* Host standalone mock NIR builder output for ASan+UBSan verification & fuzzing. */
typedef enum airn_mock_nir_op_kind {
  MOCK_NIR_LOAD_PUSH_CONST = 1,
  MOCK_NIR_LOAD_ROOT_BUF = 2,
  MOCK_NIR_LOAD_ROOT_TG = 3,
  MOCK_NIR_BOUNDS_CHECK = 4,
  MOCK_NIR_LOAD_GLOBAL = 5,
  MOCK_NIR_STORE_GLOBAL = 6,
  MOCK_NIR_GLOBAL_ATOMIC = 7,
  MOCK_NIR_LOAD_SHARED = 8,
  MOCK_NIR_STORE_SHARED = 9,
  MOCK_NIR_SHARED_ATOMIC = 10,
  MOCK_NIR_LOAD_LOCAL = 11,
  MOCK_NIR_STORE_LOCAL = 12,
  MOCK_NIR_LOAD_CONST = 13,
  MOCK_NIR_ALU = 14,
  MOCK_NIR_MATH = 15,
  MOCK_NIR_CAST = 16,
  MOCK_NIR_CMP = 17,
  MOCK_NIR_SELECT = 18,
  MOCK_NIR_BARRIER = 19,
  MOCK_NIR_SUBGROUP = 20,
  MOCK_NIR_BUILTIN = 21,
  MOCK_NIR_FUNC_CONST = 22,
  MOCK_NIR_IF_PUSH = 23,
  MOCK_NIR_IF_ELSE = 24,
  MOCK_NIR_IF_POP = 25,
  MOCK_NIR_LOOP_PUSH = 26,
  MOCK_NIR_LOOP_POP = 27,
  MOCK_NIR_BREAK = 28,
  MOCK_NIR_CONTINUE = 29,
  MOCK_NIR_PHI_READ = 30,
  MOCK_NIR_PHI_WRITE = 31,
  MOCK_NIR_FENCE = 32,
  MOCK_NIR_RETURN = 33
} airn_mock_nir_op_kind_t;

typedef struct airn_mock_nir_op {
  airn_mock_nir_op_kind_t kind;
  uint32_t subop;
  uint32_t result_ssa;
  uint32_t align_mul;
  uint32_t align_off;
  uint32_t access_mask;
  uint32_t byte_width;
} airn_mock_nir_op_t;

typedef struct airn_mock_nir_shader {
  char entry_point[AIRN_MAX_NAME_LEN + 1];
  uint32_t stage;
  uint32_t workgroup_size[3];
  uint32_t local_size_spec_id_base;
  uint32_t binding_mask;
  uint32_t readonly_mask;
  uint32_t num_bindings;
  uint32_t num_tg_slots;
  airn_mock_nir_op_t *ops;
  size_t num_ops;
  size_t ops_cap;
} airn_mock_nir_shader_t;

airn_status_t airn_decode_to_mock_nir(const uint8_t *blob,
                                      size_t blob_len,
                                      airn_mock_nir_shader_t *out,
                                      char *err_buf,
                                      size_t err_cap);

void airn_mock_nir_free(airn_mock_nir_shader_t *shader);
#endif

#ifdef __cplusplus
}
#endif

#endif /* AIRN_FORMAT_H */
