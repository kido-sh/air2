// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust SPIR-V binary post-processor for compute `OpExecutionModeId LocalSizeId`.
//!
//! Naga 30 emits static `OpExecutionMode %ep LocalSize X Y Z`. Vulkan 1.3
//! (`VK_KHR_maintenance4`) and custom `SpecId 1000..1002` profiles require
//! runtime-specializable compute workgroup dimensions via:
//! - `OpExecutionModeId %ep LocalSizeId %sx %sy %sz`
//! - `OpDecorate %sx/%sy/%sz SpecId (base + 0/1/2)`
//! - `OpSpecConstant %u32 %sx/%sy/%sz 1`
//! - Optional `OpSpecConstantComposite %v3u %wg %sx %sy %sz` replacing any
//!   `BuiltIn WorkgroupSize` input variable loads emitted by Naga.

mod compute;
mod graphics;
mod passes;
#[cfg(test)]
mod tests;

pub use compute::{patch_local_size_id, strip_non_explicit_array_strides};
pub use graphics::{patch_graphics_spirv, GraphicsPatchInfo};
pub use passes::{
    patch_logical_not_equal, patch_storage_image_unknown_format,
    patch_storage_image_unknown_format_for_target, strip_unused_16bit_storage_caps,
};

use air2_core::error::AirError;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_HDR_WORDS: usize = 5;
const SPV_VER_1_4: u32 = 0x0001_0400;

const OP_NOP: u16 = 0;
const OP_SOURCE_CONT: u16 = 2;
const OP_SOURCE: u16 = 3;
const OP_SOURCE_EXT: u16 = 4;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_STRING: u16 = 7;
const OP_LINE: u16 = 8;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMP: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEM_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXEC_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VEC: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_PTR: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_CONSTANT_NULL: u16 = 46;
const OP_SPEC_CONST: u16 = 50;
const OP_SPEC_COMP: u16 = 51;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_MEM_DECORATE: u16 = 72;
const OP_DEC_GROUP: u16 = 73;
const OP_GRP_DECORATE: u16 = 74;
const OP_GRP_MEM_DEC: u16 = 75;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
const OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 94;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_UNREACHABLE: u16 = 255;
const OP_LIFETIME_START: u16 = 256;
const OP_LIFETIME_STOP: u16 = 257;
const OP_GROUP_IADD: u16 = 264;
const OP_GROUP_SMAX: u16 = 271;
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 309;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 310;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 311;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 312;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_NO_LINE: u16 = 317;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_MOD_PROCESSED: u16 = 330;
const OP_EXEC_MODE_ID: u16 = 331;
const OP_DECORATE_ID: u16 = 332;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_IADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_COOP_MAT_LOAD_KHR: u16 = 4457;
const OP_COOP_MAT_STORE_KHR: u16 = 4458;
const OP_COOP_MAT_MUL_ADD_KHR: u16 = 4459;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_DECORATE_STR: u16 = 5632;
const OP_MEM_DEC_STR: u16 = 5633;

const MEM_OP_ALIGNED: u32 = 0x0002;
const MEM_OP_MAKE_PTR_AVAIL: u32 = 0x0008;
const MEM_OP_MAKE_PTR_VIS: u32 = 0x0010;
const MEM_OP_KNOWN_MASK: u32 = 0x003F;

const CAP_INPUT_ATT: u32 = 40;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
const CAP_SHADER_LAYER: u32 = 69;
const CAP_WG_EXPLICIT_LAYOUT: u32 = 4428;
const CAP_STORAGE_BUF_16BIT: u32 = 4433;
const CAP_UNIFORM_STORAGE_BUF_16BIT: u32 = 4434;
const CAP_STORAGE_PUSH_CONST_16BIT: u32 = 4435;
const CAP_STORAGE_IO_16BIT: u32 = 4436;
const CAP_STENCIL_EXPORT_EXT: u32 = 5013;
const EXEC_LOCAL_SIZE: u32 = 17;
const EXEC_LOCAL_SIZE_ID: u32 = 38;
const EXEC_STENCIL_REF_REPLACING_EXT: u32 = 5027;
const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_NON_READABLE: u32 = 25;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_INPUT_ATT_INDEX: u32 = 43;
const BI_LAYER: u32 = 9;
const BI_WG_SIZE: u32 = 25;
const BI_FRAG_STENCIL_REF_EXT: u32 = 5014;
const DIM_SUBPASS_DATA: u32 = 6;
const SC_UNIFORM_CONST: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONST: u32 = 9;
const SC_STORAGE_BUF: u32 = 12;
const SC_SHADER_RECORD_BUF: u32 = 5343;
const SC_PHYS_STORAGE: u32 = 5349;

fn pack_hdr(word_count: usize, opcode: u16) -> u32 {
    ((word_count as u32) << 16) | u32::from(opcode)
}

fn is_pre_types_section(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_CAPABILITY
            | OP_EXTENSION
            | OP_EXT_INST_IMP
            | OP_MEM_MODEL
            | OP_ENTRY_POINT
            | OP_EXEC_MODE
            | OP_EXEC_MODE_ID
            | OP_STRING
            | OP_SOURCE_EXT
            | OP_SOURCE
            | OP_SOURCE_CONT
            | OP_NAME
            | OP_MEMBER_NAME
            | OP_MOD_PROCESSED
            | OP_DECORATE
            | OP_MEM_DECORATE
            | OP_DEC_GROUP
            | OP_GRP_DECORATE
            | OP_GRP_MEM_DEC
            | OP_DECORATE_ID
            | OP_DECORATE_STR
            | OP_MEM_DEC_STR
    )
}

fn entry_point_iface_start(inst: &[u32]) -> Result<usize, AirError> {
    if inst.len() < 4 {
        return Err(AirError::Backend("truncated OpEntryPoint in SPIR-V".to_string()));
    }
    let mut idx = 3usize;
    while idx < inst.len() {
        let w = inst[idx];
        idx += 1;
        if (w & 0xFF) == 0
            || ((w >> 8) & 0xFF) == 0
            || ((w >> 16) & 0xFF) == 0
            || ((w >> 24) & 0xFF) == 0
        {
            return Ok(idx);
        }
    }
    Err(AirError::Backend(
        "unterminated entry point name in OpEntryPoint".to_string(),
    ))
}


fn encode_spv_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let nwords = total.div_ceil(4);
    let mut words = vec![0u32; nwords];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

fn decode_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for shift in [0u32, 8, 16, 24] {
            let b = ((w >> shift) & 0xFF) as u8;
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

