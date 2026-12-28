// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Versioned binary `AIRN` v1 wire format constants, opcodes, caps, and IEEE CRC-32.
//!
//! Must remain byte-for-byte identical to `mesa/airn_format.h`.

pub use air2_core::{AIRN_MAGIC, AIRN_SPV_COMPAT_VERSION};

pub const AIRN_VERSION: u32 = 1;
pub const AIRN_ROOT_BLOCK_VERSION: u32 = 1;
pub const AIRN_HEADER_BYTES: usize = 64;
pub const AIRN_NO_SSA: u32 = 0xFFFF_FFFF;

// Hard validation caps (matching mesa/airn_format.h)
pub const AIRN_MAX_BLOB_BYTES: usize = 16 * 1024 * 1024;
pub const AIRN_MAX_NAME_LEN: usize = 256;
pub const AIRN_MAX_BINDINGS: u32 = 32;
pub const AIRN_MAX_TG_SLOTS: u32 = 32;
pub const AIRN_MAX_FUNC_CONSTS: u32 = 256;
pub const AIRN_MAX_TYPES: u32 = 4096;
pub const AIRN_MAX_STRUCT_FIELDS: u32 = 16384;
pub const AIRN_MAX_CONSTS: u32 = 16384;
pub const AIRN_MAX_CONST_DATA_BYTES: usize = 65536;
pub const AIRN_MAX_GLOBALS: u32 = 256;
pub const AIRN_MAX_FUNCS: u32 = 128;
pub const AIRN_MAX_PARAMS: u32 = 256;
pub const AIRN_MAX_SSA_DEFS: u32 = 131_072;
pub const AIRN_MAX_LOCALS: u32 = 1024;
pub const AIRN_MAX_PHIS: u32 = 32_768;
pub const AIRN_MAX_INSTS: u32 = 262_144;
pub const AIRN_MAX_EXTRA_WORDS: u32 = 512;
pub const AIRN_MAX_CFG_DEPTH: usize = 64;
pub const AIRN_MAX_WORKGROUP_DIM: u32 = 65535;

// Header flags
pub const AIRN_FLAG_HAS_INT64: u32 = 1 << 0;
pub const AIRN_FLAG_HAS_FLOAT16: u32 = 1 << 1;
pub const AIRN_FLAG_HAS_STORAGE_16BIT: u32 = 1 << 2;
pub const AIRN_FLAG_HAS_STORAGE_8BIT: u32 = 1 << 3;
pub const AIRN_FLAG_HAS_SUBGROUPS: u32 = 1 << 4;
pub const AIRN_FLAG_HAS_DYN_TG: u32 = 1 << 5;
pub const AIRN_FLAGS_ALL: u32 = AIRN_FLAG_HAS_INT64
    | AIRN_FLAG_HAS_FLOAT16
    | AIRN_FLAG_HAS_STORAGE_16BIT
    | AIRN_FLAG_HAS_STORAGE_8BIT
    | AIRN_FLAG_HAS_SUBGROUPS
    | AIRN_FLAG_HAS_DYN_TG;

// Stage codes
pub const AIRN_STAGE_VERTEX: u32 = 0;
pub const AIRN_STAGE_FRAGMENT: u32 = 1;
pub const AIRN_STAGE_COMPUTE: u32 = 2;

// Type kinds
pub const AIRN_TY_VOID: u8 = 0;
pub const AIRN_TY_BOOL: u8 = 1;
pub const AIRN_TY_UINT: u8 = 2;
pub const AIRN_TY_SINT: u8 = 3;
pub const AIRN_TY_FLOAT: u8 = 4;
pub const AIRN_TY_VEC: u8 = 5;
pub const AIRN_TY_ARRAY: u8 = 6;
pub const AIRN_TY_STRUCT: u8 = 7;
pub const AIRN_TY_PTR: u8 = 8;
pub const AIRN_TY_MATRIX8X8: u8 = 9;
pub const AIRN_TY_OPAQUE: u8 = 10;

// Constant kinds
pub const AIRN_CONST_SCALAR: u32 = 0;
pub const AIRN_CONST_ZERO: u32 = 1;
pub const AIRN_CONST_UNDEF: u32 = 2;
pub const AIRN_CONST_DATA_BYTES: u32 = 3;
pub const AIRN_CONST_GLOBAL_ADDR: u32 = 4;

// Pointer spaces
pub const AIRN_SPACE_DEVICE: u32 = 0;
pub const AIRN_SPACE_CONSTANT: u32 = 1;
pub const AIRN_SPACE_IMMEDIATE: u32 = 2;
pub const AIRN_SPACE_WORKGROUP: u32 = 3;
pub const AIRN_SPACE_PRIVATE_CONST: u32 = 4;
pub const AIRN_SPACE_LOCAL: u32 = 5;
pub const AIRN_SPACE_FUNC_CONST: u32 = 6;
pub const AIRN_SPACE_NULL: u32 = 7;

// Pointer root kinds
pub const AIRN_ROOT_ARG: u32 = 0;
pub const AIRN_ROOT_GLOBAL: u32 = 1;
pub const AIRN_ROOT_LOCAL: u32 = 2;
pub const AIRN_ROOT_SELECT: u32 = 3;
pub const AIRN_ROOT_FLAT: u32 = 4;
pub const AIRN_ROOT_FUNC_CONST: u32 = 5;
pub const AIRN_ROOT_NULL: u32 = 6;

// Param kinds
pub const AIRN_PARAM_PLAIN: u32 = 0;
pub const AIRN_PARAM_BUILTIN: u32 = 1;
pub const AIRN_PARAM_BINDING: u32 = 2;
pub const AIRN_PARAM_TG_SLOT: u32 = 3;
pub const AIRN_PARAM_DISABLED_FC: u32 = 4;

// Builtin codes
pub const AIRN_BI_GLOBAL_INVOCATION_ID: u32 = 0;
pub const AIRN_BI_LOCAL_INVOCATION_ID: u32 = 1;
pub const AIRN_BI_WORKGROUP_ID: u32 = 2;
pub const AIRN_BI_WORKGROUP_SIZE: u32 = 3;
pub const AIRN_BI_NUM_WORKGROUPS: u32 = 4;
pub const AIRN_BI_GRID_SIZE: u32 = 5;
pub const AIRN_BI_LOCAL_INVOCATION_INDEX: u32 = 6;
pub const AIRN_BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 7;
pub const AIRN_BI_SUBGROUP_SIZE: u32 = 8;
pub const AIRN_BI_SUBGROUP_ID: u32 = 9;
pub const AIRN_BI_NUM_SUBGROUPS: u32 = 10;

// Instruction opcodes
pub const AIRN_OP_CONST: u16 = 1;
pub const AIRN_OP_ALLOCA: u16 = 2;
pub const AIRN_OP_BINOP: u16 = 3;
pub const AIRN_OP_UNOP: u16 = 4;
pub const AIRN_OP_CAST: u16 = 5;
pub const AIRN_OP_CMP: u16 = 6;
pub const AIRN_OP_SELECT: u16 = 7;
pub const AIRN_OP_LOAD: u16 = 8;
pub const AIRN_OP_STORE: u16 = 9;
pub const AIRN_OP_ATOMIC_RMW: u16 = 10;
pub const AIRN_OP_ATOMIC_CAS: u16 = 11;
pub const AIRN_OP_FENCE: u16 = 12;
pub const AIRN_OP_GEP: u16 = 13;
pub const AIRN_OP_EXTRACT_ELEM: u16 = 14;
pub const AIRN_OP_INSERT_ELEM: u16 = 15;
pub const AIRN_OP_SHUFFLE_VEC: u16 = 16;
pub const AIRN_OP_EXTRACT_VAL: u16 = 17;
pub const AIRN_OP_INSERT_VAL: u16 = 18;
pub const AIRN_OP_FREEZE: u16 = 19;
pub const AIRN_OP_MATH: u16 = 20;
pub const AIRN_OP_BARRIER: u16 = 21;
pub const AIRN_OP_SUBGROUP: u16 = 22;
pub const AIRN_OP_READ_BUILTIN: u16 = 23;
pub const AIRN_OP_READ_FUNC_CONST: u16 = 24;
pub const AIRN_OP_MEMCOPY: u16 = 25;
pub const AIRN_OP_MEMSET: u16 = 26;
pub const AIRN_OP_PHI_READ: u16 = 27;
pub const AIRN_OP_PHI_WRITE: u16 = 28;
pub const AIRN_OP_GLOBAL_ADDR: u16 = 29;
pub const AIRN_OP_IF_BEGIN: u16 = 30;
pub const AIRN_OP_ELSE: u16 = 31;
pub const AIRN_OP_IF_END: u16 = 32;
pub const AIRN_OP_LOOP_BEGIN: u16 = 33;
pub const AIRN_OP_LOOP_END: u16 = 34;
pub const AIRN_OP_SWITCH_BEGIN: u16 = 35;
pub const AIRN_OP_SWITCH_CASE: u16 = 36;
pub const AIRN_OP_SWITCH_DEFAULT: u16 = 37;
pub const AIRN_OP_SWITCH_END: u16 = 38;
pub const AIRN_OP_BREAK: u16 = 39;
pub const AIRN_OP_CONTINUE: u16 = 40;
pub const AIRN_OP_RETURN: u16 = 41;
pub const AIRN_OP_UNREACHABLE: u16 = 42;
pub const AIRN_OP_MAX: u16 = 42;

/// Compute standard IEEE 802.3 CRC-32 (`0xEDB88320` reflected polynomial).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}
