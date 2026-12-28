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

use std::collections::{HashMap, HashSet};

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
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_PTR: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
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

struct SpvScan {
    has_local_size: bool,
    u32_ty_id: Option<u32>,
    v3u_ty_id: Option<u32>,
    wg_builtin_var: Option<u32>,
    non_explicit_arrays: HashSet<u32>,
}

fn collect_non_explicit_layout_types(
    words: &[u32],
) -> Result<(HashSet<u32>, HashSet<u32>), AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }
    let mut wg_explicit_layout = false;
    let mut fixed_arrays: Vec<u32> = Vec::new();
    let mut structs: Vec<u32> = Vec::new();
    let mut composite_children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut wg_ptr_pointees: Vec<u32> = Vec::new();
    let mut explicit_queue: Vec<u32> = Vec::new();

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_CAPABILITY if wc == 2 && inst[1] == CAP_WG_EXPLICIT_LAYOUT => {
                wg_explicit_layout = true;
            }
            OP_TYPE_ARRAY if wc == 4 => {
                fixed_arrays.push(inst[1]);
                composite_children.entry(inst[1]).or_default().push(inst[2]);
            }
            OP_TYPE_RUNTIME_ARRAY if wc == 3 => {
                composite_children.entry(inst[1]).or_default().push(inst[2]);
            }
            OP_TYPE_STRUCT if wc >= 2 => {
                structs.push(inst[1]);
                composite_children
                    .entry(inst[1])
                    .or_default()
                    .extend_from_slice(&inst[2..]);
            }
            OP_DECORATE if wc >= 3 && matches!(inst[2], DEC_BLOCK | DEC_BUFFER_BLOCK) => {
                explicit_queue.push(inst[1]);
            }
            OP_TYPE_PTR if wc == 4 => {
                if matches!(
                    inst[2],
                    SC_UNIFORM
                        | SC_PUSH_CONST
                        | SC_STORAGE_BUF
                        | SC_SHADER_RECORD_BUF
                        | SC_PHYS_STORAGE
                ) {
                    explicit_queue.push(inst[3]);
                    composite_children.entry(inst[1]).or_default().push(inst[3]);
                } else if inst[2] == SC_WORKGROUP {
                    wg_ptr_pointees.push(inst[3]);
                }
            }
            _ => {}
        }
        pos += wc;
    }

    if wg_explicit_layout {
        explicit_queue.extend(wg_ptr_pointees);
    }

    let mut explicit_types: HashSet<u32> = HashSet::new();
    while let Some(ty) = explicit_queue.pop() {
        if explicit_types.insert(ty) {
            if let Some(children) = composite_children.get(&ty) {
                explicit_queue.extend(children.iter().copied());
            }
        }
    }

    let non_explicit_arrays = fixed_arrays
        .into_iter()
        .filter(|id| !explicit_types.contains(id))
        .collect();
    let non_explicit_structs = structs
        .into_iter()
        .filter(|id| !explicit_types.contains(id))
        .collect();
    Ok((non_explicit_arrays, non_explicit_structs))
}

fn collect_non_explicit_array_types(words: &[u32]) -> Result<HashSet<u32>, AirError> {
    Ok(collect_non_explicit_layout_types(words)?.0)
}

/// Strip `OpDecorate %arr ArrayStride` from `OpTypeArray` types and
/// `OpMemberDecorate %st <idx> Offset <off>` from `OpTypeStruct` types not reachable
/// from explicit-layout storage classes (`Uniform`, `StorageBuffer`,
/// `PushConstant`, `PhysicalStorageBuffer`, `ShaderRecordBufferKHR`, or
/// `Block`/`BufferBlock`-decorated structs).
///
/// Naga emits `ArrayStride` and struct member `Offset` unconditionally, which violates
/// Vulkan standalone SPIR-V validation (`VUID-StandaloneSpirv-None-10684`) for
/// `Function`, `Private`, and non-explicit `Workgroup` types across compute
/// and graphics shaders.
pub fn strip_non_explicit_array_strides(words: &[u32]) -> Result<Vec<u32>, AirError> {
    let (strip_arrays, strip_structs) = collect_non_explicit_layout_types(words)?;
    if strip_arrays.is_empty() && strip_structs.is_empty() {
        return Ok(words.to_vec());
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);
    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;
        if op == OP_DECORATE
            && wc == 4
            && inst[2] == DEC_ARRAY_STRIDE
            && strip_arrays.contains(&inst[1])
        {
            continue;
        }
        if op == OP_MEM_DECORATE
            && wc == 5
            && inst[3] == DEC_OFFSET
            && strip_structs.contains(&inst[1])
        {
            continue;
        }
        out.extend_from_slice(inst);
    }
    Ok(out)
}

fn slice_contains_id(inst: &[u32], start: usize, end: usize, target_id: u32) -> bool {
    if start >= inst.len() {
        return false;
    }
    let hi = end.min(inst.len());
    start < hi && inst[start..hi].contains(&target_id)
}

fn slice_contains_id_from(inst: &[u32], start: usize, target_id: u32) -> bool {
    start < inst.len() && inst[start..].contains(&target_id)
}

/// Inspect one SPIR-V `Memory Operands` mask and its trailing operands, returning
/// `(references_target_id, words_consumed)`.
fn scan_one_memory_operand_set(words: &[u32], target_id: u32) -> (bool, usize) {
    if words.is_empty() {
        return (false, 0);
    }
    let mask = words[0];
    let mut idx = 1usize;
    if (mask & MEM_OP_ALIGNED) != 0 {
        // Aligned takes a literal byte alignment word, not an <id>.
        idx = idx.saturating_add(1).min(words.len());
    }
    if (mask & MEM_OP_MAKE_PTR_AVAIL) != 0 {
        if words.get(idx) == Some(&target_id) {
            return (true, words.len());
        }
        idx = idx.saturating_add(1).min(words.len());
    }
    if (mask & MEM_OP_MAKE_PTR_VIS) != 0 {
        if words.get(idx) == Some(&target_id) {
            return (true, words.len());
        }
        idx = idx.saturating_add(1).min(words.len());
    }
    if (mask & !MEM_OP_KNOWN_MASK) != 0 {
        // Unknown extension mask bits: fail closed across any remaining operand words.
        return (words[idx..].contains(&target_id), words.len());
    }
    (false, idx)
}

fn memory_operands_reference_id(mem_ops: &[u32], target_id: u32, allow_pair: bool) -> bool {
    let (hit, consumed) = scan_one_memory_operand_set(mem_ops, target_id);
    if hit || consumed >= mem_ops.len() {
        return hit;
    }
    if allow_pair {
        let rest = &mem_ops[consumed..];
        let (hit2, consumed2) = scan_one_memory_operand_set(rest, target_id);
        if hit2 || consumed2 >= rest.len() {
            return hit2;
        }
        return rest[consumed2..].contains(&target_id);
    }
    mem_ops[consumed..].contains(&target_id)
}

/// Return true if SPIR-V instruction `inst` references `target_id` in any actual `<id>`
/// operand position, skipping literal immediates, enum/mask words, and literal strings.
///
/// This scanner is used for function-body variable `<id>` liveness (specifically `OpVariable`
/// `BuiltIn WorkgroupSize`), which cannot appear as an `OpSwitch` branch target label or
/// `OpSource` `OpString` file operand, so skipping `OpSwitch` case pairs (`inst[3..]`) and
/// `OpSource` optional operands is sound for variable `<id>` scanning.
///
/// Unknown opcodes fail closed by scanning all operand words (`&inst[1..]`).
fn inst_references_id(inst: &[u32], target_id: u32) -> bool {
    if inst.len() <= 1 {
        return false;
    }
    let op = (inst[0] & 0xFFFF) as u16;
    match op {
        OP_NOP
        | OP_SOURCE_CONT
        | OP_SOURCE
        | OP_SOURCE_EXT
        | OP_EXTENSION
        | OP_MEM_MODEL
        | OP_CAPABILITY
        | OP_FUNCTION_END
        | OP_KILL
        | OP_RETURN
        | OP_UNREACHABLE
        | OP_NO_LINE
        | OP_MOD_PROCESSED
        | OP_TERMINATE_INVOCATION
        | OP_DEMOTE_TO_HELPER_INVOCATION => false,

        OP_NAME
        | OP_MEMBER_NAME
        | OP_STRING
        | OP_LINE
        | OP_EXT_INST_IMP
        | OP_EXEC_MODE
        | OP_TYPE_INT
        | OP_TYPE_FLOAT
        | OP_DECORATE
        | OP_MEM_DECORATE
        | OP_SELECTION_MERGE
        | OP_LIFETIME_START
        | OP_LIFETIME_STOP
        | OP_DECORATE_STR
        | OP_MEM_DEC_STR => slice_contains_id(inst, 1, 2, target_id),

        OP_EXEC_MODE_ID | OP_DECORATE_ID => {
            slice_contains_id(inst, 1, 2, target_id)
                || slice_contains_id_from(inst, 3, target_id)
        }

        OP_CONSTANT | OP_SPEC_CONST | OP_LOOP_MERGE | OP_SWITCH => {
            slice_contains_id(inst, 1, 3, target_id)
        }

        OP_FUNCTION | OP_VARIABLE => {
            slice_contains_id(inst, 1, 3, target_id)
                || slice_contains_id_from(inst, 4, target_id)
        }

        OP_ARRAY_LENGTH | OP_COMPOSITE_EXTRACT | OP_BRANCH_CONDITIONAL => {
            slice_contains_id(inst, 1, 4, target_id)
        }

        OP_EXT_INST
        | OP_IMAGE_WRITE
        | OP_GROUP_IADD..=OP_GROUP_SMAX
        | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | OP_GROUP_NON_UNIFORM_IADD..=OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
            slice_contains_id(inst, 1, 4, target_id)
                || slice_contains_id_from(inst, 5, target_id)
        }

        OP_VECTOR_SHUFFLE | OP_COMPOSITE_INSERT => slice_contains_id(inst, 1, 5, target_id),

        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ
        | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_FETCH
        | OP_IMAGE_SPARSE_READ => {
            slice_contains_id(inst, 1, 5, target_id)
                || slice_contains_id_from(inst, 6, target_id)
        }

        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER
        | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_GATHER
        | OP_IMAGE_SPARSE_DREF_GATHER => {
            slice_contains_id(inst, 1, 6, target_id)
                || slice_contains_id_from(inst, 7, target_id)
        }

        OP_COOP_MAT_MUL_ADD_KHR => slice_contains_id(inst, 1, 6, target_id),

        OP_LOAD => {
            slice_contains_id(inst, 1, 4, target_id)
                || memory_operands_reference_id(inst.get(4..).unwrap_or(&[]), target_id, false)
        }
        OP_STORE => {
            slice_contains_id(inst, 1, 3, target_id)
                || memory_operands_reference_id(inst.get(3..).unwrap_or(&[]), target_id, false)
        }
        OP_COPY_MEMORY => {
            slice_contains_id(inst, 1, 3, target_id)
                || memory_operands_reference_id(inst.get(3..).unwrap_or(&[]), target_id, true)
        }
        OP_COPY_MEMORY_SIZED => {
            slice_contains_id(inst, 1, 4, target_id)
                || memory_operands_reference_id(inst.get(4..).unwrap_or(&[]), target_id, true)
        }
        OP_COOP_MAT_LOAD_KHR => {
            slice_contains_id(inst, 1, 6, target_id)
                || memory_operands_reference_id(inst.get(6..).unwrap_or(&[]), target_id, false)
        }
        OP_COOP_MAT_STORE_KHR => {
            slice_contains_id(inst, 1, 5, target_id)
                || memory_operands_reference_id(inst.get(5..).unwrap_or(&[]), target_id, false)
        }

        _ => slice_contains_id_from(inst, 1, target_id),
    }
}

fn validate_and_scan(words: &[u32], spec_id_base: u32) -> Result<SpvScan, AirError> {
    let non_explicit_arrays = collect_non_explicit_array_types(words)?;
    let mut has_local_size = false;
    let mut u32_ty_id: Option<u32> = None;
    let mut vec3_candidates: Vec<(u32, u32)> = Vec::new();
    let mut wg_builtin_var: Option<u32> = None;

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        match op {
            OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                has_local_size = true;
            }
            OP_DECORATE if wc == 4 && inst[2] == DEC_SPEC_ID => {
                let sid = inst[3];
                if sid >= spec_id_base && sid <= spec_id_base + 2 {
                    return Err(AirError::InvalidInput(format!(
                        "existing SpecId {sid} collides with LocalSizeId range [{spec_id_base}..={}]",
                        spec_id_base + 2
                    )));
                }
            }
            OP_DECORATE if wc == 4 && inst[2] == DEC_BUILTIN && inst[3] == BI_WG_SIZE => {
                wg_builtin_var = Some(inst[1]);
            }
            OP_TYPE_INT if wc == 4 && inst[2] == 32 && inst[3] == 0 => {
                if u32_ty_id.is_none() {
                    u32_ty_id = Some(inst[1]);
                }
            }
            OP_TYPE_VEC if wc == 4 && inst[3] == 3 => {
                vec3_candidates.push((inst[1], inst[2]));
            }
            _ => {}
        }
        pos += wc;
    }

    let v3u_ty_id = u32_ty_id.and_then(|u32_id| {
        vec3_candidates
            .iter()
            .find(|&&(_, elem)| elem == u32_id)
            .map(|&(vid, _)| vid)
    });

    if let Some(wg_var) = wg_builtin_var {
        // Fail closed if `wg_var` is referenced in function bodies by anything other than OpLoad.
        let mut in_funcs = false;
        let mut p = SPV_HDR_WORDS;
        while p < words.len() {
            let hdr = words[p];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            let inst = &words[p..p + wc];
            if op == OP_FUNCTION {
                in_funcs = true;
            }
            let unsupported_ref = if op == OP_LOAD {
                slice_contains_id(inst, 1, 3, wg_var)
                    || memory_operands_reference_id(inst.get(4..).unwrap_or(&[]), wg_var, false)
            } else {
                inst_references_id(inst, wg_var)
            };
            if in_funcs && unsupported_ref {
                return Err(AirError::Backend(format!(
                    "unsupported instruction opcode {op} referencing BuiltIn WorkgroupSize variable %{wg_var}"
                )));
            }
            p += wc;
        }
    }

    Ok(SpvScan {
        has_local_size,
        u32_ty_id,
        v3u_ty_id,
        wg_builtin_var,
        non_explicit_arrays,
    })
}

/// Rewrite a SPIR-V compute module's static `OpExecutionMode LocalSize` into
/// SPIR-V 1.4+ `OpExecutionModeId LocalSizeId` specialized by `SpecId(base..=base+2)`.
///
/// Non-compute modules (no `OpExecutionMode LocalSize`) are returned unchanged.
pub fn patch_local_size_id(words: &[u32], spec_id_base: u32) -> Result<Vec<u32>, AirError> {
    if spec_id_base == 0 {
        return Ok(words.to_vec());
    }
    if spec_id_base > u32::MAX - 2 {
        return Err(AirError::InvalidInput(
            "local_size_spec_id_base overflows u32 range".to_string(),
        ));
    }

    let SpvScan {
        has_local_size,
        u32_ty_id: existing_u32_ty,
        v3u_ty_id: existing_v3u_ty,
        wg_builtin_var,
        non_explicit_arrays,
    } = validate_and_scan(words, spec_id_base)?;
    if !has_local_size {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> Result<u32, AirError> {
        let id = next_id;
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| AirError::Backend("SPIR-V ID space exhausted".to_string()))?;
        Ok(id)
    };

    let need_u32_ty = existing_u32_ty.is_none();
    let u32_ty = match existing_u32_ty {
        Some(id) => id,
        None => alloc_id()?,
    };
    let spec_lx = alloc_id()?;
    let spec_ly = alloc_id()?;
    let spec_lz = alloc_id()?;

    let (need_v3u_ty, v3u_ty, wg_v3_id) = if wg_builtin_var.is_some() {
        let need_v3 = existing_v3u_ty.is_none();
        let v3 = match existing_v3u_ty {
            Some(id) => id,
            None => alloc_id()?,
        };
        let comp = alloc_id()?;
        (need_v3, Some(v3), Some(comp))
    } else {
        (false, None, None)
    };

    let mut out = Vec::with_capacity(words.len() + 32);
    out.push(words[0]);
    out.push(words[1].max(SPV_VER_1_4));
    out.push(words[2]);
    out.push(next_id);
    out.push(words[4]);

    let mut emitted_spec_decs = false;
    let mut emitted_spec_consts = false;
    let mut in_funcs = false;

    let emit_spec_decs = |dst: &mut Vec<u32>| {
        for (sid, idx) in [(spec_lx, 0u32), (spec_ly, 1u32), (spec_lz, 2u32)] {
            dst.push(pack_hdr(4, OP_DECORATE));
            dst.push(sid);
            dst.push(DEC_SPEC_ID);
            dst.push(spec_id_base + idx);
        }
    };

    let emit_spec_consts = |dst: &mut Vec<u32>| {
        if need_u32_ty {
            dst.push(pack_hdr(4, OP_TYPE_INT));
            dst.push(u32_ty);
            dst.push(32);
            dst.push(0);
        }
        if need_v3u_ty {
            if let Some(v3) = v3u_ty {
                dst.push(pack_hdr(4, OP_TYPE_VEC));
                dst.push(v3);
                dst.push(u32_ty);
                dst.push(3);
            }
        }
        for sid in [spec_lx, spec_ly, spec_lz] {
            dst.push(pack_hdr(4, OP_SPEC_CONST));
            dst.push(u32_ty);
            dst.push(sid);
            dst.push(1);
        }
        if let (Some(v3), Some(wg_comp)) = (v3u_ty, wg_v3_id) {
            dst.push(pack_hdr(6, OP_SPEC_COMP));
            dst.push(v3);
            dst.push(wg_comp);
            dst.push(spec_lx);
            dst.push(spec_ly);
            dst.push(spec_lz);
        }
    };

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if !emitted_spec_decs && !is_pre_types_section(op) {
            emit_spec_decs(&mut out);
            emitted_spec_decs = true;
        }
        if !emitted_spec_consts && op == OP_FUNCTION {
            emit_spec_consts(&mut out);
            emitted_spec_consts = true;
            in_funcs = true;
        }

        match op {
            OP_ENTRY_POINT if wg_builtin_var.is_some() => {
                let wg_var = wg_builtin_var.expect("checked is_some");
                let iface_start = entry_point_iface_start(inst)?;
                let mut filtered = Vec::with_capacity(wc);
                filtered.extend_from_slice(&inst[..iface_start]);
                for &id in &inst[iface_start..] {
                    if id != wg_var {
                        filtered.push(id);
                    }
                }
                filtered[0] = pack_hdr(filtered.len(), OP_ENTRY_POINT);
                out.extend_from_slice(&filtered);
            }
            OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                out.push(pack_hdr(6, OP_EXEC_MODE_ID));
                out.push(inst[1]);
                out.push(EXEC_LOCAL_SIZE_ID);
                out.push(spec_lx);
                out.push(spec_ly);
                out.push(spec_lz);
            }
            OP_NAME if wg_builtin_var == Some(inst[1]) => {}
            OP_DECORATE if wc >= 3 && wg_builtin_var == Some(inst[1]) => {}
            // Vulkan 1.3 forbids ArrayStride on non-explicit arrays (Function, Private, Workgroup).
            OP_DECORATE
                if wc == 4
                    && inst[2] == DEC_ARRAY_STRIDE
                    && non_explicit_arrays.contains(&inst[1]) => {}
            OP_VARIABLE if !in_funcs && wc >= 4 && wg_builtin_var == Some(inst[2]) && inst[3] == SC_INPUT => {}
            OP_LOAD if in_funcs && wc >= 4 && wg_builtin_var == Some(inst[3]) => {
                let wg_comp = wg_v3_id.expect("wg_v3_id allocated when wg_builtin_var is Some");
                out.push(pack_hdr(4, OP_COPY_OBJECT));
                out.push(inst[1]);
                out.push(inst[2]);
                out.push(wg_comp);
            }
            _ => out.extend_from_slice(inst),
        }
    }

    if !emitted_spec_decs {
        emit_spec_decs(&mut out);
    }
    if !emitted_spec_consts {
        emit_spec_consts(&mut out);
    }

    Ok(out)
}

/// Graphics SPIR-V post-patching metadata describing compositor features lowered
/// via sentinel bindings/locations in `air2-naga`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphicsPatchInfo {
    pub fragment_bind_group: u32,
    pub color_input_mask: u32,
    pub uses_layer: bool,
    pub writes_stencil: bool,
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

/// Collected SPIR-V symbols needed to rewrite graphics compositor features.
struct GraphicsSpvTargets {
    existing_caps: HashSet<u32>,
    has_stencil_ext: bool,
    entry_point_id: Option<u32>,
    var_info: HashMap<u32, (u32, u32)>,
    layer_vars: HashSet<u32>,
    stencil_vars: HashSet<u32>,
    /// Map from global variable ID -> (input_attachment_index, original OpTypeImage ID).
    input_att_vars: HashMap<u32, (u32, u32)>,
    orig_img_tys_needed: Vec<u32>,
}

fn scan_graphics_spirv_targets(
    words: &[u32],
    info: &GraphicsPatchInfo,
) -> Result<GraphicsSpvTargets, AirError> {
    let mut existing_caps: HashSet<u32> = HashSet::new();
    let mut has_stencil_ext = false;
    let mut entry_point_id: Option<u32> = None;
    let mut image_sampled_ty: HashMap<u32, u32> = HashMap::new();
    let mut ptr_info: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut var_info: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_binding: HashMap<u32, u32> = HashMap::new();
    let mut layer_vars: HashSet<u32> = HashSet::new();
    let mut stencil_vars: HashSet<u32> = HashSet::new();

    let mut pos = SPV_HDR_WORDS;
    let mut in_funcs = false;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_CAPABILITY if wc == 2 => {
                existing_caps.insert(inst[1]);
            }
            OP_EXTENSION if wc >= 2 => {
                if decode_spv_string(&inst[1..]) == "SPV_EXT_shader_stencil_export" {
                    has_stencil_ext = true;
                }
            }
            OP_ENTRY_POINT if wc >= 4 => {
                if entry_point_id.is_none() {
                    entry_point_id = Some(inst[2]);
                }
            }
            OP_DECORATE if wc == 4 => match inst[2] {
                DEC_DESCRIPTOR_SET => {
                    var_set.insert(inst[1], inst[3]);
                }
                DEC_BINDING => {
                    var_binding.insert(inst[1], inst[3]);
                }
                DEC_LOCATION => {
                    if inst[3] == crate::graphics::SENTINEL_LOC_LAYER {
                        layer_vars.insert(inst[1]);
                    } else if inst[3] == crate::graphics::SENTINEL_LOC_STENCIL {
                        stencil_vars.insert(inst[1]);
                    }
                }
                _ => {}
            },
            OP_TYPE_IMAGE if wc >= 9 => {
                image_sampled_ty.insert(inst[1], inst[2]);
            }
            OP_TYPE_PTR if wc == 4 => {
                ptr_info.insert(inst[1], (inst[2], inst[3]));
            }
            OP_FUNCTION => {
                in_funcs = true;
            }
            OP_VARIABLE if !in_funcs && wc >= 4 => {
                var_info.insert(inst[2], (inst[1], inst[3]));
            }
            _ => {}
        }
        pos += wc;
    }

    // Identify fragment color input attachment variables (binding BASE..BASE+8 on fragment_bind_group).
    let mut input_att_vars: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut orig_img_tys_needed: Vec<u32> = Vec::new();
    let mut orig_img_tys_seen: HashSet<u32> = HashSet::new();
    if info.color_input_mask != 0 {
        let mut var_ids: Vec<u32> = var_info.keys().copied().collect();
        var_ids.sort_unstable();
        let att_range =
            crate::graphics::INPUT_ATT_BINDING_BASE..(crate::graphics::INPUT_ATT_BINDING_BASE + 8);
        for vid in var_ids {
            let (pty, sc) = var_info[&vid];
            if sc != SC_UNIFORM_CONST {
                continue;
            }
            if var_set.get(&vid).copied().unwrap_or(0) != info.fragment_bind_group {
                continue;
            }
            let Some(&b) = var_binding.get(&vid) else {
                continue;
            };
            if !att_range.contains(&b) {
                continue;
            }
            let att_idx = b - crate::graphics::INPUT_ATT_BINDING_BASE;
            if (info.color_input_mask & (1u32 << att_idx)) == 0 {
                continue;
            }
            let Some(&(psc, img_ty)) = ptr_info.get(&pty) else {
                continue;
            };
            if psc != SC_UNIFORM_CONST || !image_sampled_ty.contains_key(&img_ty) {
                continue;
            }
            input_att_vars.insert(vid, (att_idx, img_ty));
            if orig_img_tys_seen.insert(img_ty) {
                orig_img_tys_needed.push(img_ty);
            }
        }
    }

    Ok(GraphicsSpvTargets {
        existing_caps,
        has_stencil_ext,
        entry_point_id,
        var_info,
        layer_vars,
        stencil_vars,
        input_att_vars,
        orig_img_tys_needed,
    })
}

/// Patch Vulkan 1.3 graphics SPIR-V emitted by Naga for features without native
/// Naga 31 IR nodes:
/// - Fragment `[[color(n)]]` framebuffer fetch (`OpTypeImage SubpassData` +
///   `InputAttachmentIndex n` + `OpImageRead` + `Capability InputAttachment`).
/// - Layered rendering `[[render_target_array_index]]` (`BuiltIn Layer` +
///   `Capability ShaderLayer`).
/// - Fragment `[[stencil]]` export (`BuiltIn FragStencilRefEXT` +
///   `SPV_EXT_shader_stencil_export` + `Capability StencilExportEXT` +
///   `StencilRefReplacingEXT`).
pub fn patch_graphics_spirv(words: &[u32], info: &GraphicsPatchInfo) -> Result<Vec<u32>, AirError> {
    if info.color_input_mask == 0 && !info.uses_layer && !info.writes_stencil {
        return Ok(words.to_vec());
    }
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let targets = scan_graphics_spirv_targets(words, info)?;
    if targets.input_att_vars.is_empty()
        && targets.layer_vars.is_empty()
        && targets.stencil_vars.is_empty()
    {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> Result<u32, AirError> {
        let id = next_id;
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| AirError::Backend("SPIR-V ID space exhausted".to_string()))?;
        Ok(id)
    };

    // Allocate dedicated SubpassData OpTypeImage + OpTypePointer per distinct element image type.
    let mut subpass_types: HashMap<u32, (u32, u32)> = HashMap::new();
    for &orig_img_ty in &targets.orig_img_tys_needed {
        let sub_img = alloc_id()?;
        let sub_ptr = alloc_id()?;
        subpass_types.insert(orig_img_ty, (sub_img, sub_ptr));
    }

    let mut caps_to_add: Vec<u32> = Vec::new();
    if !targets.input_att_vars.is_empty() && !targets.existing_caps.contains(&CAP_INPUT_ATT) {
        caps_to_add.push(CAP_INPUT_ATT);
    }
    if !targets.layer_vars.is_empty() && !targets.existing_caps.contains(&CAP_SHADER_LAYER) {
        caps_to_add.push(CAP_SHADER_LAYER);
    }
    if !targets.stencil_vars.is_empty() && !targets.existing_caps.contains(&CAP_STENCIL_EXPORT_EXT)
    {
        caps_to_add.push(CAP_STENCIL_EXPORT_EXT);
    }
    let add_stencil_ext = !targets.stencil_vars.is_empty() && !targets.has_stencil_ext;
    let add_stencil_mode = !targets.stencil_vars.is_empty();

    let mut sorted_input_atts: Vec<(u32, u32)> = targets
        .input_att_vars
        .iter()
        .map(|(&vid, &(att_idx, _))| (vid, att_idx))
        .collect();
    sorted_input_atts.sort_unstable();

    let mut out = Vec::with_capacity(words.len() + 64);
    out.push(words[0]);
    out.push(words[1]);
    out.push(words[2]);
    out.push(next_id);
    out.push(words[4]);

    let mut emitted_caps = caps_to_add.is_empty();
    let mut emitted_exts = !add_stencil_ext;
    let mut seen_entry_point = false;
    let mut emitted_exec_modes = !add_stencil_mode;
    let mut emitted_input_decs = sorted_input_atts.is_empty();
    let mut subpass_loaded_ids: HashSet<u32> = HashSet::new();

    let mut in_funcs = false;
    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if !emitted_caps && op != OP_CAPABILITY {
            for &cap in &caps_to_add {
                out.push(pack_hdr(2, OP_CAPABILITY));
                out.push(cap);
            }
            emitted_caps = true;
        }
        if !emitted_exts && op != OP_CAPABILITY && op != OP_EXTENSION {
            let ext_words = encode_spv_string("SPV_EXT_shader_stencil_export");
            out.push(pack_hdr(1 + ext_words.len(), OP_EXTENSION));
            out.extend_from_slice(&ext_words);
            emitted_exts = true;
        }
        if !emitted_exec_modes
            && seen_entry_point
            && op != OP_ENTRY_POINT
            && op != OP_EXEC_MODE
            && op != OP_EXEC_MODE_ID
        {
            if let Some(ep) = targets.entry_point_id {
                out.push(pack_hdr(3, OP_EXEC_MODE));
                out.push(ep);
                out.push(EXEC_STENCIL_REF_REPLACING_EXT);
            }
            emitted_exec_modes = true;
        }
        if !emitted_input_decs && !is_pre_types_section(op) {
            for &(vid, att_idx) in &sorted_input_atts {
                out.push(pack_hdr(4, OP_DECORATE));
                out.push(vid);
                out.push(DEC_INPUT_ATT_INDEX);
                out.push(att_idx);
            }
            emitted_input_decs = true;
        }

        if op == OP_ENTRY_POINT {
            seen_entry_point = true;
        } else if op == OP_FUNCTION {
            in_funcs = true;
        }

        match op {
            OP_DECORATE if wc >= 3 && targets.layer_vars.contains(&inst[1]) => {
                if wc == 4
                    && inst[2] == DEC_LOCATION
                    && inst[3] == crate::graphics::SENTINEL_LOC_LAYER
                {
                    out.push(pack_hdr(4, OP_DECORATE));
                    out.push(inst[1]);
                    out.push(DEC_BUILTIN);
                    out.push(BI_LAYER);
                } else if inst[2] == DEC_FLAT
                    && targets.var_info.get(&inst[1]).map(|&(_, sc)| sc) != Some(SC_INPUT)
                {
                    // Strip Flat decoration from vertex Output BuiltIn Layer; keep Flat on fragment Input.
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_DECORATE
                if wc == 4
                    && targets.stencil_vars.contains(&inst[1])
                    && inst[2] == DEC_LOCATION
                    && inst[3] == crate::graphics::SENTINEL_LOC_STENCIL =>
            {
                out.push(pack_hdr(4, OP_DECORATE));
                out.push(inst[1]);
                out.push(DEC_BUILTIN);
                out.push(BI_FRAG_STENCIL_REF_EXT);
            }
            OP_TYPE_IMAGE if wc >= 9 => {
                out.extend_from_slice(inst);
                if let Some(&(sub_img, sub_ptr)) = subpass_types.get(&inst[1]) {
                    let sampled_ty = inst[2];
                    // OpTypeImage %sub_img %sampled_ty SubpassData 0 0 0 2 Unknown
                    out.push(pack_hdr(9, OP_TYPE_IMAGE));
                    out.push(sub_img);
                    out.push(sampled_ty);
                    out.push(DIM_SUBPASS_DATA);
                    out.push(0); // Depth = 0
                    out.push(0); // Arrayed = 0
                    out.push(0); // MS = 0
                    out.push(2); // Sampled = 2 (storage/input attachment)
                    out.push(0); // ImageFormat = Unknown
                    // OpTypePointer %sub_ptr UniformConstant %sub_img
                    out.push(pack_hdr(4, OP_TYPE_PTR));
                    out.push(sub_ptr);
                    out.push(SC_UNIFORM_CONST);
                    out.push(sub_img);
                }
            }
            OP_VARIABLE if !in_funcs && wc >= 4 => {
                if let Some(&(_, orig_img_ty)) = targets.input_att_vars.get(&inst[2]) {
                    let (_, sub_ptr) = subpass_types[&orig_img_ty];
                    out.push(inst[0]);
                    out.push(sub_ptr);
                    out.extend_from_slice(&inst[2..]);
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_LOAD if in_funcs && wc >= 4 => {
                if let Some(&(_, orig_img_ty)) = targets.input_att_vars.get(&inst[3]) {
                    let (sub_img, _) = subpass_types[&orig_img_ty];
                    subpass_loaded_ids.insert(inst[2]);
                    out.push(inst[0]);
                    out.push(sub_img);
                    out.extend_from_slice(&inst[2..]);
                } else {
                    out.extend_from_slice(inst);
                }
            }
            OP_IMAGE_FETCH if in_funcs && wc >= 5 && subpass_loaded_ids.contains(&inst[3]) => {
                // Rewrite OpImageFetch %res_ty %res %img %coord [Lod %0] -> OpImageRead %res_ty %res %img %coord
                out.push(pack_hdr(5, OP_IMAGE_READ));
                out.push(inst[1]);
                out.push(inst[2]);
                out.push(inst[3]);
                out.push(inst[4]);
            }
            _ => out.extend_from_slice(inst),
        }
    }

    if !emitted_input_decs {
        for &(vid, att_idx) in &sorted_input_atts {
            out.push(pack_hdr(4, OP_DECORATE));
            out.push(vid);
            out.push(DEC_INPUT_ATT_INDEX);
            out.push(att_idx);
        }
    }

    Ok(out)
}

/// Rewrite non-SubpassData storage images (`OpTypeImage ... Sampled=2`) to
/// `ImageFormat::Unknown` (`0`) and emit the corresponding
/// `StorageImageWriteWithoutFormat` / `StorageImageReadWithoutFormat` capabilities.
///
/// Apple AIR storage textures carry only an element scalar type (`float`, `half`,
/// `uint`, `int`) and no pixel format, so Naga emits a placeholder format such as
/// `Rgba32f`. Vulkan requires either an exact `VkImageView` format match or
/// `ImageFormat::Unknown` with the without-format capability when dispatching
/// against runtime pixel formats like `RGBA16Float` or `RGBA8Unorm`.
pub fn patch_storage_image_unknown_format(words: &[u32]) -> Result<Vec<u32>, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }

    let mut existing_caps: HashSet<u32> = HashSet::new();
    let mut non_writable: HashSet<u32> = HashSet::new();
    let mut non_readable: HashSet<u32> = HashSet::new();
    let mut storage_img_tys: HashSet<u32> = HashSet::new();
    let mut storage_arr_tys: HashSet<u32> = HashSet::new();
    let mut storage_ptr_tys: HashSet<u32> = HashSet::new();
    let mut storage_vars: HashSet<u32> = HashSet::new();
    let mut storage_ptrs: HashSet<u32> = HashSet::new();
    let mut storage_vals: HashSet<u32> = HashSet::new();
    let mut has_image_read = false;
    let mut has_image_write = false;

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend(
                "truncated SPIR-V instruction while scanning storage images".to_string(),
            ));
        }
        let inst = &words[pos..pos + wc];
        pos += wc;

        match op {
            OP_CAPABILITY if wc >= 2 => {
                existing_caps.insert(inst[1]);
            }
            OP_DECORATE if wc >= 3 => {
                if inst[2] == DEC_NON_WRITABLE {
                    non_writable.insert(inst[1]);
                } else if inst[2] == DEC_NON_READABLE {
                    non_readable.insert(inst[1]);
                }
            }
            OP_TYPE_IMAGE if wc >= 9 => {
                let dim = inst[3];
                let sampled = inst[7];
                let fmt = inst[8];
                if sampled == 2 && dim != DIM_SUBPASS_DATA && fmt != 0 {
                    storage_img_tys.insert(inst[1]);
                }
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if wc >= 3 => {
                if storage_img_tys.contains(&inst[2]) || storage_arr_tys.contains(&inst[2]) {
                    storage_arr_tys.insert(inst[1]);
                }
            }
            OP_TYPE_PTR if wc >= 4 => {
                if storage_img_tys.contains(&inst[3]) || storage_arr_tys.contains(&inst[3]) {
                    storage_ptr_tys.insert(inst[1]);
                }
            }
            OP_VARIABLE if wc >= 4 => {
                if storage_ptr_tys.contains(&inst[1]) {
                    storage_vars.insert(inst[2]);
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if wc >= 4 => {
                if storage_ptrs.contains(&inst[3]) || storage_ptr_tys.contains(&inst[1]) {
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_LOAD if wc >= 4 => {
                if storage_img_tys.contains(&inst[1]) || storage_ptrs.contains(&inst[3]) {
                    storage_vals.insert(inst[2]);
                }
            }
            OP_COPY_OBJECT if wc >= 4 => {
                if storage_vals.contains(&inst[3]) {
                    storage_vals.insert(inst[2]);
                }
                if storage_ptrs.contains(&inst[3]) {
                    storage_ptrs.insert(inst[2]);
                }
            }
            OP_IMAGE_READ if wc >= 5 => {
                if storage_vals.contains(&inst[3]) {
                    has_image_read = true;
                }
            }
            OP_IMAGE_WRITE if wc >= 4 => {
                if storage_vals.contains(&inst[1]) {
                    has_image_write = true;
                }
            }
            _ => {}
        }
    }

    if storage_img_tys.is_empty() {
        return Ok(words.to_vec());
    }

    let mut need_read = has_image_read;
    let mut need_write = has_image_write;
    for &vid in &storage_vars {
        if !non_readable.contains(&vid) {
            need_read = true;
        }
        if !non_writable.contains(&vid) {
            need_write = true;
        }
    }
    if !need_read && !need_write {
        need_write = true;
    }

    let mut caps_to_add = Vec::new();
    if need_read && !existing_caps.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT) {
        caps_to_add.push(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
    }
    if need_write && !existing_caps.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT) {
        caps_to_add.push(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    }

    let mut out = Vec::with_capacity(words.len() + caps_to_add.len() * 2);
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);
    let mut emitted_caps = caps_to_add.is_empty();

    pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if !emitted_caps && op != OP_CAPABILITY {
            for &cap in &caps_to_add {
                out.push(pack_hdr(2, OP_CAPABILITY));
                out.push(cap);
            }
            emitted_caps = true;
        }

        if op == OP_TYPE_IMAGE && wc >= 9 && storage_img_tys.contains(&inst[1]) {
            out.extend_from_slice(&inst[..8]);
            out.push(0); // ImageFormat = Unknown
            out.extend_from_slice(&inst[9..]);
        } else {
            out.extend_from_slice(inst);
        }
    }

    if !emitted_caps {
        for &cap in &caps_to_add {
            out.push(pack_hdr(2, OP_CAPABILITY));
            out.push(cap);
        }
    }

    Ok(out)
}

/// Rewrite any residual `OpLogicalNotEqual` instructions into `OpLogicalNot`,
/// `OpCopyObject`, or `OpLogicalNot` + `OpSelect` to avoid driver miscompilation
/// of `OpLogicalNotEqual` on Mali Vulkan drivers.
pub fn patch_logical_not_equal(words: &[u32]) -> Result<Vec<u32>, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }
    let mut const_bools: HashMap<u32, bool> = HashMap::new();
    let mut has_lne = false;

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_CONSTANT_TRUE if wc == 3 => {
                const_bools.insert(inst[2], true);
            }
            OP_CONSTANT_FALSE if wc == 3 => {
                const_bools.insert(inst[2], false);
            }
            OP_LOGICAL_NOT_EQUAL if wc == 5 => {
                has_lne = true;
            }
            _ => {}
        }
        pos += wc;
    }

    if !has_lne {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> Result<u32, AirError> {
        let id = next_id;
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| AirError::Backend("SPIR-V ID space exhausted".to_string()))?;
        Ok(id)
    };

    let mut out = Vec::with_capacity(words.len() + 16);
    out.extend_from_slice(&words[..SPV_HDR_WORDS]);

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if op == OP_LOGICAL_NOT_EQUAL && wc == 5 {
            let ty = inst[1];
            let res = inst[2];
            let a = inst[3];
            let b = inst[4];
            match (const_bools.get(&a).copied(), const_bools.get(&b).copied()) {
                (Some(true), _) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, res, b]);
                }
                (_, Some(true)) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, res, a]);
                }
                (Some(false), _) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_COPY_OBJECT), ty, res, b]);
                }
                (_, Some(false)) => {
                    out.extend_from_slice(&[pack_hdr(4, OP_COPY_OBJECT), ty, res, a]);
                }
                _ => {
                    let not_a = alloc_id()?;
                    out.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), ty, not_a, a]);
                    out.extend_from_slice(&[pack_hdr(6, OP_SELECT), ty, res, b, not_a, a]);
                }
            }
        } else {
            out.extend_from_slice(inst);
        }
    }
    out[3] = next_id;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compile_metallib_shader_to_spirv, compile_metallib_shader_to_wgsl, CompileOptions,
        NagaSpirvBackend,
    };
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, MdId, TypeId, ValueId,
    };
    use air2_core::{
        Backend, ShaderStageKind, SubgroupMatrixTier, TargetCaps, TargetProfile, G18_LOCAL_SIZE_ID,
        INPUT_METALLIB, LOCAL_SIZE_ID_BASE,
    };
    use std::collections::BTreeMap;

    const REAL_KERNELS: &[u8] = include_bytes!("../tests/fixtures/real_apple_kernels.metallib");
    const REAL_GFX: &[u8] = include_bytes!("../tests/fixtures/real_graphics_shaders.metallib");

    struct DecodedSpv {
        version: u32,
        bound: u32,
        has_static_local_size: bool,
        local_size_id_args: Option<[u32; 3]>,
        spec_id_for_target: HashMap<u32, u32>,
        spec_const_val: HashMap<u32, u32>,
        spec_comp_members: HashMap<u32, Vec<u32>>,
        has_builtin_wg_size: bool,
        has_copy_object_from_spec_comp: bool,
    }

    fn decode_spirv(words: &[u32]) -> DecodedSpv {
        assert!(words.len() >= SPV_HDR_WORDS);
        assert_eq!(words[0], SPV_MAGIC);
        let mut info = DecodedSpv {
            version: words[1],
            bound: words[3],
            has_static_local_size: false,
            local_size_id_args: None,
            spec_id_for_target: HashMap::new(),
            spec_const_val: HashMap::new(),
            spec_comp_members: HashMap::new(),
            has_builtin_wg_size: false,
            has_copy_object_from_spec_comp: false,
        };
        let mut pos = SPV_HDR_WORDS;
        while pos < words.len() {
            let hdr = words[pos];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(wc > 0 && pos + wc <= words.len(), "corrupt instruction at {pos}");
            let inst = &words[pos..pos + wc];
            match op {
                OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                    info.has_static_local_size = true;
                }
                OP_EXEC_MODE_ID if wc == 6 && inst[2] == EXEC_LOCAL_SIZE_ID => {
                    info.local_size_id_args = Some([inst[3], inst[4], inst[5]]);
                }
                OP_DECORATE if wc == 4 && inst[2] == DEC_SPEC_ID => {
                    info.spec_id_for_target.insert(inst[1], inst[3]);
                }
                OP_DECORATE if wc == 4 && inst[2] == DEC_BUILTIN && inst[3] == BI_WG_SIZE => {
                    info.has_builtin_wg_size = true;
                }
                OP_SPEC_CONST if wc == 4 => {
                    assert!(inst[2] < info.bound, "SpecConstant ID exceeds header bound");
                    info.spec_const_val.insert(inst[2], inst[3]);
                }
                OP_SPEC_COMP if wc >= 4 => {
                    assert!(inst[2] < info.bound, "SpecConstantComposite ID exceeds header bound");
                    info.spec_comp_members.insert(inst[2], inst[3..].to_vec());
                }
                OP_COPY_OBJECT if wc == 4 => {
                    if info.spec_comp_members.contains_key(&inst[3]) {
                        info.has_copy_object_from_spec_comp = true;
                    }
                }
                _ => {}
            }
            pos += wc;
        }
        info
    }

    fn maybe_run_spirv_val(words: &[u32], label: &str) {
        let Ok(status) = std::process::Command::new("spirv-val")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
        else {
            return;
        };
        if !status.success() {
            return;
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!(
            "air2_naga_spv_{}_{}.spv",
            std::process::id(),
            label
        ));
        std::fs::write(&path, &bytes).expect("write temp spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {label}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn real_metallib_compute_kernels_emit_local_size_id_for_g18_and_vulkan13() {
        let kernels = [
            "matmul_tiled",
            "mandelbrot",
            "vec_add",
            "saxpy_fc",
            "math_intrinsics",
            "half_scale_add",
        ];

        for (profile, expected_base) in [
            (TargetProfile::HikariG18, G18_LOCAL_SIZE_ID),
            (TargetProfile::VulkanGeneric, LOCAL_SIZE_ID_BASE),
        ] {
            let caps = TargetCaps::from_profile(profile);
            let backend = NagaSpirvBackend::default();
            for &name in &kernels {
                let out = backend
                    .compile_air(REAL_KERNELS, INPUT_METALLIB, name, &caps)
                    .unwrap_or_else(|e| panic!("failed {name} on {}: {e}", profile.as_str()));
                assert_eq!(out.workgroup_size, [0, 0, 0], "{name} must report runtime sizing");
                assert_eq!(out.bytes.len() % 4, 0);
                let words: Vec<u32> = out
                    .bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let info = decode_spirv(&words);
                assert!(info.version >= SPV_VER_1_4);
                assert!(
                    !info.has_static_local_size,
                    "{name} still has static OpExecutionMode LocalSize"
                );
                let [sx, sy, sz] = info
                    .local_size_id_args
                    .unwrap_or_else(|| panic!("{name} missing OpExecutionModeId LocalSizeId"));
                assert_eq!(info.spec_id_for_target.get(&sx), Some(&expected_base));
                assert_eq!(info.spec_id_for_target.get(&sy), Some(&(expected_base + 1)));
                assert_eq!(info.spec_id_for_target.get(&sz), Some(&(expected_base + 2)));
                assert_eq!(info.spec_const_val.get(&sx), Some(&1));
                assert_eq!(info.spec_const_val.get(&sy), Some(&1));
                assert_eq!(info.spec_const_val.get(&sz), Some(&1));
                assert!(!info.has_builtin_wg_size);
                maybe_run_spirv_val(&words, &format!("{name}_{}", profile.as_str()));
            }
        }
    }

    #[test]
    fn static_local_size_and_graphics_and_wgsl_stay_clean() {
        // local_size_spec_id_base == 0 keeps static OpExecutionMode LocalSize.
        let static_opts = CompileOptions::default();
        let spv_static = compile_metallib_shader_to_spirv(
            REAL_KERNELS,
            "matmul_tiled",
            Some(ShaderStageKind::Compute),
            &static_opts,
        )
        .expect("static spirv");
        let info = decode_spirv(&spv_static.words);
        assert!(info.has_static_local_size);
        assert!(info.local_size_id_args.is_none());
        assert_eq!(spv_static.workgroup_size, [64, 1, 1]);

        // Graphics shaders are untouched even when local_size_spec_id_base is non-zero.
        let g18_opts = CompileOptions {
            local_size_spec_id_base: G18_LOCAL_SIZE_ID,
            ..Default::default()
        };
        let vs = compile_metallib_shader_to_spirv(
            REAL_GFX,
            "cube_vertex",
            Some(ShaderStageKind::Vertex),
            &g18_opts,
        )
        .expect("cube_vertex spirv");
        let vs_info = decode_spirv(&vs.words);
        assert!(vs_info.local_size_id_args.is_none());
        assert!(vs_info.spec_id_for_target.is_empty());

        // WGSL ignores local_size_spec_id_base and stays valid with static @workgroup_size.
        let wgsl = compile_metallib_shader_to_wgsl(
            REAL_KERNELS,
            "matmul_tiled",
            Some(ShaderStageKind::Compute),
            &g18_opts,
        )
        .expect("wgsl with spec_id_base ignored");
        assert!(wgsl.wgsl.contains("@workgroup_size(64, 1, 1)"));
    }

    #[test]
    fn dynamic_workgroup_size_and_grid_size_builtins_rewrite_to_spec_composite() {
        // Synthetic AIR kernel reading both [[threads_per_threadgroup]] and [[threads_per_grid]].
        let ty_void: TypeId = 0;
        let ty_i32: TypeId = 1;
        let ty_v3i32: TypeId = 2;
        let ty_ptr_dev: TypeId = 3;
        let ty_fn: TypeId = 4;
        let types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Vector {
                elem: ty_i32,
                len: 3,
            },
            AirType::Pointer {
                pointee: Some(ty_i32),
                addr_space: 1,
            },
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_dev, ty_v3i32, ty_v3i32, ty_i32],
                vararg: false,
            },
        ];

        // Module values: 0=fn, 1=const0, 2=const1, 3=const2, 4=const3
        let module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(2)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(3)),
            },
        ];
        let mv_len = module_values.len();
        let c_0: ValueId = 1;
        let c_1: ValueId = 2;
        let c_2: ValueId = 3;
        let c_3: ValueId = 4;

        // Args: mv_len + 0..3 -> out, wg, grid, gid
        let v_out: ValueId = mv_len;
        let v_wg: ValueId = mv_len + 1;
        let v_grid: ValueId = mv_len + 2;
        let v_gid: ValueId = mv_len + 3;

        let mut local_values: Vec<AirValue> = vec![
            AirValue {
                ty: ty_ptr_dev,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_v3i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_v3i32,
                kind: AirValueKind::Arg(2),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(3),
            },
        ];
        let mut push_local = |ty: TypeId, kind: AirValueKind| -> ValueId {
            let id = mv_len + local_values.len();
            local_values.push(AirValue { ty, kind });
            id
        };
        let v_wgx = push_local(ty_i32, AirValueKind::Inst);
        let v_grx = push_local(ty_i32, AirValueKind::Inst);
        let v_sum = push_local(ty_i32, AirValueKind::Inst);
        let v_gep = push_local(ty_ptr_dev, AirValueKind::Inst);

        let functions = vec![AirFunction {
            name: "wg_grid_probe".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev, ty_v3i32, ty_v3i32, ty_i32],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::ExtractElement {
                        result: v_wgx,
                        ty: ty_i32,
                        vec: v_wg,
                        index: c_0,
                    },
                    AirInst::ExtractElement {
                        result: v_grx,
                        ty: ty_i32,
                        vec: v_grid,
                        index: c_0,
                    },
                    AirInst::BinOp {
                        result: v_sum,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_wgx,
                        rhs: v_grx,
                    },
                    AirInst::Gep {
                        result: v_gep,
                        ty: ty_ptr_dev,
                        source_elem_ty: Some(ty_i32),
                        base: v_out,
                        indices: vec![v_gid],
                    },
                    AirInst::Store {
                        ptr: v_gep,
                        val: v_sum,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        }];

        let mut metadata: Vec<AirMd> = Vec::new();
        let mut add_md = |m: AirMd| -> MdId {
            let id = metadata.len();
            metadata.push(m);
            id
        };
        let md_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let md_empty = add_md(AirMd::Node(vec![]));
        let md_0 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_0,
        });
        let md_1 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_1,
        });
        let md_2 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_2,
        });
        let md_3 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_3,
        });
        let s_buf = add_md(AirMd::String("air.buffer".to_string()));
        let s_loc = add_md(AirMd::String("air.location_index".to_string()));
        let s_rw = add_md(AirMd::String("air.read_write".to_string()));
        let s_as = add_md(AirMd::String("air.address_space".to_string()));
        let s_wg = add_md(AirMd::String("air.threads_per_threadgroup".to_string()));
        let s_grid = add_md(AirMd::String("air.threads_per_grid".to_string()));
        let s_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));

        let a0 = add_md(AirMd::Node(vec![
            Some(md_0),
            Some(s_buf),
            Some(s_loc),
            Some(md_0),
            Some(md_1),
            Some(s_rw),
            Some(s_as),
            Some(md_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(md_1), Some(s_wg)]));
        let a2 = add_md(AirMd::Node(vec![Some(md_2), Some(s_grid)]));
        let a3 = add_md(AirMd::Node(vec![Some(md_3), Some(s_gid)]));
        let md_args = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
        let md_kern = add_md(AirMd::Node(vec![Some(md_fn), Some(md_empty), Some(md_args)]));
        let mut named_metadata = BTreeMap::new();
        named_metadata.insert("air.kernel".to_string(), vec![md_kern]);

        let air = AirModule {
            types,
            globals: Vec::new(),
            functions,
            module_values,
            metadata,
            named_metadata,
            sections: Vec::new(),
            target_triple: "air64-apple-macosx14.0.0".to_string(),
            data_layout: String::new(),
        };

        let opts = CompileOptions {
            local_size_spec_id_base: G18_LOCAL_SIZE_ID,
            ..Default::default()
        };
        let lowered = crate::lower_shader(&air, "wg_grid_probe", Some(ShaderStageKind::Compute), &opts)
            .expect("lower synthetic wg_grid_probe");
        let words = crate::to_spirv_with_local_size_id(&lowered, G18_LOCAL_SIZE_ID)
            .expect("emit LocalSizeId SPIR-V");
        let info = decode_spirv(&words);
        let [sx, sy, sz] = info.local_size_id_args.expect("LocalSizeId present");
        assert_eq!(info.spec_id_for_target.get(&sx), Some(&1000));
        assert_eq!(info.spec_id_for_target.get(&sy), Some(&1001));
        assert_eq!(info.spec_id_for_target.get(&sz), Some(&1002));
        assert!(!info.has_builtin_wg_size, "BuiltIn WorkgroupSize variable must be removed");
        assert!(
            info.spec_comp_members.values().any(|m| m.as_slice() == [sx, sy, sz]),
            "missing OpSpecConstantComposite(%sx, %sy, %sz)"
        );
        assert!(
            info.has_copy_object_from_spec_comp,
            "loads of BuiltIn WorkgroupSize must be rewritten to OpCopyObject from SpecConstantComposite"
        );
        maybe_run_spirv_val(&words, "wg_grid_probe_g18");
    }

    #[test]
    fn local_size_id_mma_uses_subgroup_shuffle_without_workgroup_scratchpad() {
        // Synthetic AIR kernel calling air.simdgroup_matrix_8x8_{load,multiply_accumulate,store}.
        // Types:
        // 0: void, 1: i1, 2: i32, 3: i64, 4: f32
        // 5: ptr addrspace(1) f32, 6: <64 x f32>, 7: <2 x i64>
        // 8: fn void(ptr1, ptr1, ptr1)
        // 9: fn <64 x f32>(ptr1, i64, <2 x i64>, i1)
        // 10: fn <64 x f32>(<64 x f32>, <64 x f32>, <64 x f32>)
        // 11: fn void(<64 x f32>, ptr1, i64, <2 x i64>, i1)
        let types = vec![
            AirType::Void,
            AirType::Int(1),
            AirType::Int(32),
            AirType::Int(64),
            AirType::Float,
            AirType::Pointer {
                pointee: Some(4),
                addr_space: 1,
            },
            AirType::Vector { elem: 4, len: 64 },
            AirType::Vector { elem: 3, len: 2 },
            AirType::Function {
                ret: 0,
                params: vec![5, 5, 5],
                vararg: false,
            },
            AirType::Function {
                ret: 6,
                params: vec![5, 3, 7, 1],
                vararg: false,
            },
            AirType::Function {
                ret: 6,
                params: vec![6, 6, 6],
                vararg: false,
            },
            AirType::Function {
                ret: 0,
                params: vec![6, 5, 3, 7, 1],
                vararg: false,
            },
        ];

        // Module values: 0..3 = funcs, 4 = i1 0, 5 = i32 0, 6 = i32 1, 7 = i32 2,
        // 8 = i64 8 (stride), 9 = <2 x i64> zero (origin).
        let module_values = vec![
            AirValue { ty: 8, kind: AirValueKind::Function(0) },
            AirValue { ty: 9, kind: AirValueKind::Function(1) },
            AirValue { ty: 10, kind: AirValueKind::Function(2) },
            AirValue { ty: 11, kind: AirValueKind::Function(3) },
            AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: 2, kind: AirValueKind::Const(AirConst::Int(2)) },
            AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(8)) },
            AirValue { ty: 7, kind: AirValueKind::Const(AirConst::Null) },
        ];
        let mv_len = module_values.len();
        let v_a = mv_len;
        let v_b = mv_len + 1;
        let v_c = mv_len + 2;
        let mut local_values = vec![
            AirValue { ty: 5, kind: AirValueKind::Arg(0) },
            AirValue { ty: 5, kind: AirValueKind::Arg(1) },
            AirValue { ty: 5, kind: AirValueKind::Arg(2) },
        ];
        let mut push_local = |ty: TypeId| -> ValueId {
            let id = mv_len + local_values.len();
            local_values.push(AirValue { ty, kind: AirValueKind::Inst });
            id
        };
        let ma = push_local(6);
        let mb = push_local(6);
        let mc = push_local(6);
        let md = push_local(6);

        let functions = vec![
            AirFunction {
                name: "mma_local_size_id".to_string(),
                value_id: 0,
                func_ty: 8,
                ret_ty: 0,
                param_tys: vec![5, 5, 5],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(ma),
                            ty: 6,
                            callee: 1,
                            args: vec![v_a, 8, 9, 4],
                        },
                        AirInst::Call {
                            result: Some(mb),
                            ty: 6,
                            callee: 1,
                            args: vec![v_b, 8, 9, 4],
                        },
                        AirInst::Call {
                            result: Some(mc),
                            ty: 6,
                            callee: 1,
                            args: vec![v_c, 8, 9, 4],
                        },
                        AirInst::Call {
                            result: Some(md),
                            ty: 6,
                            callee: 2,
                            args: vec![ma, mb, mc],
                        },
                        AirInst::Call {
                            result: None,
                            ty: 0,
                            callee: 3,
                            args: vec![md, v_c, 8, 9, 4],
                        },
                        AirInst::Ret { val: None },
                    ],
                }],
                local_values,
                arg_value_base: mv_len,
                strtab_range: None,
            },
            AirFunction {
                name: "air.simdgroup_matrix_8x8_load.v64f32.p1f32".to_string(),
                value_id: 1,
                func_ty: 9,
                ret_ty: 6,
                param_tys: vec![5, 3, 7, 1],
                is_proto: true,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: mv_len,
                strtab_range: None,
            },
            AirFunction {
                name: "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"
                    .to_string(),
                value_id: 2,
                func_ty: 10,
                ret_ty: 6,
                param_tys: vec![6, 6, 6],
                is_proto: true,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: mv_len,
                strtab_range: None,
            },
            AirFunction {
                name: "air.simdgroup_matrix_8x8_store.v64f32.p1f32".to_string(),
                value_id: 3,
                func_ty: 11,
                ret_ty: 0,
                param_tys: vec![6, 5, 3, 7, 1],
                is_proto: true,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: mv_len,
                strtab_range: None,
            },
        ];

        let mut metadata = Vec::new();
        let mut add_md = |m: AirMd| -> MdId {
            let id = metadata.len();
            metadata.push(m);
            id
        };
        let md_fn = add_md(AirMd::Value { ty: 8, val: 0 });
        let md_empty = add_md(AirMd::Node(vec![]));
        let md_0 = add_md(AirMd::Value { ty: 2, val: 5 });
        let md_1 = add_md(AirMd::Value { ty: 2, val: 6 });
        let md_2 = add_md(AirMd::Value { ty: 2, val: 7 });
        let s_buf = add_md(AirMd::String("air.buffer".to_string()));
        let s_loc = add_md(AirMd::String("air.location_index".to_string()));
        let s_ro = add_md(AirMd::String("air.read".to_string()));
        let s_rw = add_md(AirMd::String("air.read_write".to_string()));
        let s_as = add_md(AirMd::String("air.address_space".to_string()));
        let a0 = add_md(AirMd::Node(vec![
            Some(md_0), Some(s_buf), Some(s_loc), Some(md_0), Some(md_1), Some(s_ro), Some(s_as), Some(md_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![
            Some(md_1), Some(s_buf), Some(s_loc), Some(md_1), Some(md_1), Some(s_ro), Some(s_as), Some(md_1),
        ]));
        let a2 = add_md(AirMd::Node(vec![
            Some(md_2), Some(s_buf), Some(s_loc), Some(md_2), Some(md_1), Some(s_rw), Some(s_as), Some(md_1),
        ]));
        let md_args = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
        let md_kern = add_md(AirMd::Node(vec![Some(md_fn), Some(md_empty), Some(md_args)]));
        let mut named_metadata = BTreeMap::new();
        named_metadata.insert("air.kernel".to_string(), vec![md_kern]);

        let air = AirModule {
            types,
            globals: Vec::new(),
            functions,
            module_values,
            metadata,
            named_metadata,
            sections: Vec::new(),
            target_triple: "air64-apple-macosx14.0.0".to_string(),
            data_layout: String::new(),
        };

        // Static workgroup size (local_size_spec_id_base == 0) keeps fast workgroup scratchpad.
        let static_lowered = crate::lower_shader(
            &air,
            "mma_local_size_id",
            Some(ShaderStageKind::Compute),
            &CompileOptions {
                workgroup_size: [64, 1, 1],
                matrix_tier: SubgroupMatrixTier::Auto,
                ..Default::default()
            },
        )
        .expect("static MMA lowering");
        assert!(
            static_lowered
                .module
                .global_variables
                .iter()
                .any(|(_, gv)| gv.name.as_deref() == Some("_air2_mma_scratch")),
            "static LocalSize MMA should keep fast _air2_mma_scratch"
        );

        // Runtime LocalSizeId (both SpecId 65536 and 1000 bases) must NOT emit fixed-size
        // _air2_mma_scratch workgroup memory; it must route to OpGroupNonUniformShuffle.
        const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
        for base in [LOCAL_SIZE_ID_BASE, G18_LOCAL_SIZE_ID] {
            for tier in [SubgroupMatrixTier::Auto, SubgroupMatrixTier::Subgroups] {
                let opts = CompileOptions {
                    workgroup_size: [64, 1, 1],
                    matrix_tier: tier,
                    local_size_spec_id_base: base,
                    allow_non_wgsl_builtins: true,
                    ..Default::default()
                };
                let lowered = crate::lower_shader(
                    &air,
                    "mma_local_size_id",
                    Some(ShaderStageKind::Compute),
                    &opts,
                )
                .expect("LocalSizeId MMA lowering");
                assert!(lowered.uses_subgroups);
                assert!(
                    !lowered
                        .module
                        .global_variables
                        .iter()
                        .any(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup),
                    "LocalSizeId MMA must not emit fixed-size WorkGroup scratchpad"
                );
                let words = crate::to_spirv_with_local_size_id(&lowered, base)
                    .expect("emit LocalSizeId MMA SPIR-V");
                let info = decode_spirv(&words);
                let [sx, sy, sz] = info.local_size_id_args.expect("LocalSizeId present");
                assert_eq!(info.spec_id_for_target.get(&sx), Some(&base));
                assert_eq!(info.spec_id_for_target.get(&sy), Some(&(base + 1)));
                assert_eq!(info.spec_id_for_target.get(&sz), Some(&(base + 2)));

                let mut has_shuffle = false;
                let mut has_wg_var = false;
                let mut pos = SPV_HDR_WORDS;
                while pos < words.len() {
                    let hdr = words[pos];
                    let wc = (hdr >> 16) as usize;
                    let op = (hdr & 0xFFFF) as u16;
                    let inst = &words[pos..pos + wc];
                    if op == OP_GROUP_NON_UNIFORM_SHUFFLE {
                        has_shuffle = true;
                    }
                    if op == OP_VARIABLE && wc >= 4 && inst[3] == SC_WORKGROUP {
                        has_wg_var = true;
                    }
                    pos += wc;
                }
                assert!(has_shuffle, "LocalSizeId MMA must emit OpGroupNonUniformShuffle");
                assert!(!has_wg_var, "LocalSizeId MMA must not declare Workgroup variables");
                maybe_run_spirv_val(&words, &format!("mma_local_size_id_{base}"));
            }
        }
    }

    #[test]
    fn strip_non_explicit_array_strides_cleans_function_private_and_workgroup_arrays() {
        const SC_PRIVATE: u32 = 6;
        const SC_FUNCTION: u32 = 7;

        let array_stride_targets = |words: &[u32]| -> HashSet<u32> {
            let mut targets = HashSet::new();
            let mut pos = SPV_HDR_WORDS;
            while pos < words.len() {
                let hdr = words[pos];
                let wc = (hdr >> 16) as usize;
                let op = (hdr & 0xFFFF) as u16;
                let inst = &words[pos..pos + wc];
                if op == OP_DECORATE && wc == 4 && inst[2] == DEC_ARRAY_STRIDE {
                    targets.insert(inst[1]);
                }
                pos += wc;
            }
            targets
        };

        // 1. Direct SPIR-V module containing:
        //    - Function array (%10) -> ArrayStride MUST be stripped
        //    - Private array (%11) -> ArrayStride MUST be stripped
        //    - Workgroup array (%12) -> ArrayStride MUST be stripped (no explicit WG cap)
        //    - Nested Uniform Block array (%13 inner, %14 outer) -> ArrayStride MUST be kept
        let build_spv = |with_wg_explicit_cap: bool| -> Vec<u32> {
            let mut w = vec![SPV_MAGIC, 0x0001_0500, 0, 32, 0];
            if with_wg_explicit_cap {
                w.extend_from_slice(&[pack_hdr(2, OP_CAPABILITY), CAP_WG_EXPLICIT_LAYOUT]);
            }
            // Decorations: Block on %20; ArrayStride on %10, %11, %12, %13, %14.
            w.extend_from_slice(&[pack_hdr(3, OP_DECORATE), 20, DEC_BLOCK]);
            for (arr_id, stride) in [(10, 8), (11, 4), (12, 4), (13, 16), (14, 32)] {
                w.extend_from_slice(&[pack_hdr(4, OP_DECORATE), arr_id, DEC_ARRAY_STRIDE, stride]);
            }
            // Types: %1=u32, %2=const3, %10..%14=arrays, %20=struct(%14), pointers.
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_INT), 1, 32, 0]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_ARRAY), 10, 1, 2]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_ARRAY), 11, 1, 2]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_ARRAY), 12, 1, 2]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_ARRAY), 13, 1, 2]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_ARRAY), 14, 13, 2]);
            w.extend_from_slice(&[pack_hdr(3, OP_TYPE_STRUCT), 20, 14]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 21, SC_FUNCTION, 10]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 22, SC_PRIVATE, 11]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 23, SC_WORKGROUP, 12]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 24, SC_UNIFORM, 20]);
            w
        };

        let raw = build_spv(false);
        assert_eq!(array_stride_targets(&raw), HashSet::from([10, 11, 12, 13, 14]));
        let stripped = strip_non_explicit_array_strides(&raw).expect("strip strides");
        assert_eq!(
            array_stride_targets(&stripped),
            HashSet::from([13, 14]),
            "Function/Private/Workgroup ArrayStride must be stripped while nested Uniform arrays stay intact"
        );

        let raw_wg_cap = build_spv(true);
        let stripped_wg_cap =
            strip_non_explicit_array_strides(&raw_wg_cap).expect("strip strides w/ WG cap");
        assert_eq!(
            array_stride_targets(&stripped_wg_cap),
            HashSet::from([12, 13, 14]),
            "WorkgroupMemoryExplicitLayoutKHR must preserve Workgroup ArrayStride"
        );

        // 2. End-to-end Naga vertex shader (like bg_vs with Function array + Uniform array):
        //    verify to_spirv() strips Function/Private ArrayStride while keeping Uniform ArrayStride
        //    and round-tripping cleanly through naga::front::spv.
        let mut module = naga::Module::default();
        let ty_f32 = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::F32),
            },
            naga::Span::UNDEFINED,
        );
        let ty_u32 = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            naga::Span::UNDEFINED,
        );
        let ty_v2f = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Vector {
                    size: naga::VectorSize::Bi,
                    scalar: naga::Scalar::F32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ty_v4f = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Vector {
                    size: naga::VectorSize::Quad,
                    scalar: naga::Scalar::F32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ty_fn_arr = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Array {
                    base: ty_v2f,
                    size: naga::ArraySize::Constant(std::num::NonZeroU32::new(3).unwrap()),
                    stride: 8,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ty_priv_arr = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Array {
                    base: ty_f32,
                    size: naga::ArraySize::Constant(std::num::NonZeroU32::new(4).unwrap()),
                    stride: 4,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ty_ubo_arr = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Array {
                    base: ty_v4f,
                    size: naga::ArraySize::Constant(std::num::NonZeroU32::new(2).unwrap()),
                    stride: 16,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ty_ubo_struct = module.types.insert(
            naga::Type {
                name: Some("Ubo".to_string()),
                inner: naga::TypeInner::Struct {
                    members: vec![naga::StructMember {
                        name: Some("c".to_string()),
                        ty: ty_ubo_arr,
                        binding: None,
                        offset: 0,
                    }],
                    span: 32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let gv_priv = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("priv_lut".to_string()),
                space: naga::AddressSpace::Private,
                binding: None,
                ty: ty_priv_arr,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        let gv_ubo = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("ubo".to_string()),
                space: naga::AddressSpace::Uniform,
                binding: Some(naga::ResourceBinding { group: 0, binding: 0 }),
                ty: ty_ubo_struct,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );

        let mut func = naga::Function {
            name: Some("bg_vs_arrays".to_string()),
            arguments: vec![naga::FunctionArgument {
                name: Some("vid".to_string()),
                ty: ty_u32,
                binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::VertexIndex)),
            }],
            result: Some(naga::FunctionResult {
                ty: ty_v4f,
                binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::Position { invariant: false })),
            }),
            ..Default::default()
        };
        let lv_pts = func.local_variables.append(
            naga::LocalVariable {
                name: Some("pts".to_string()),
                ty: ty_fn_arr,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let e_vid = func
            .expressions
            .append(naga::Expression::FunctionArgument(0), naga::Span::UNDEFINED);
        let e_pts_ptr = func
            .expressions
            .append(naga::Expression::LocalVariable(lv_pts), naga::Span::UNDEFINED);
        let e_priv_ptr = func
            .expressions
            .append(naga::Expression::GlobalVariable(gv_priv), naga::Span::UNDEFINED);
        let e_ubo_ptr = func
            .expressions
            .append(naga::Expression::GlobalVariable(gv_ubo), naga::Span::UNDEFINED);
        let e_pt_elem_ptr = func.expressions.append(
            naga::Expression::Access { base: e_pts_ptr, index: e_vid },
            naga::Span::UNDEFINED,
        );
        let e_pt = func
            .expressions
            .append(naga::Expression::Load { pointer: e_pt_elem_ptr }, naga::Span::UNDEFINED);
        let e_priv_elem_ptr = func.expressions.append(
            naga::Expression::Access { base: e_priv_ptr, index: e_vid },
            naga::Span::UNDEFINED,
        );
        let e_z = func
            .expressions
            .append(naga::Expression::Load { pointer: e_priv_elem_ptr }, naga::Span::UNDEFINED);
        let e_ubo_field = func.expressions.append(
            naga::Expression::AccessIndex { base: e_ubo_ptr, index: 0 },
            naga::Span::UNDEFINED,
        );
        let e_ubo_elem = func.expressions.append(
            naga::Expression::AccessIndex { base: e_ubo_field, index: 0 },
            naga::Span::UNDEFINED,
        );
        let e_ubo_v4 = func
            .expressions
            .append(naga::Expression::Load { pointer: e_ubo_elem }, naga::Span::UNDEFINED);
        let e_w = func.expressions.append(
            naga::Expression::AccessIndex { base: e_ubo_v4, index: 3 },
            naga::Span::UNDEFINED,
        );
        let e_x = func.expressions.append(
            naga::Expression::AccessIndex { base: e_pt, index: 0 },
            naga::Span::UNDEFINED,
        );
        let e_y = func.expressions.append(
            naga::Expression::AccessIndex { base: e_pt, index: 1 },
            naga::Span::UNDEFINED,
        );
        let e_out = func.expressions.append(
            naga::Expression::Compose {
                ty: ty_v4f,
                components: vec![e_x, e_y, e_z, e_w],
            },
            naga::Span::UNDEFINED,
        );
        func.body.push(
            naga::Statement::Emit(func.expressions.range_from(4)),
            naga::Span::UNDEFINED,
        );
        func.body.push(
            naga::Statement::Return { value: Some(e_out) },
            naga::Span::UNDEFINED,
        );
        module.entry_points.push(naga::EntryPoint {
            name: "bg_vs_arrays".to_string(),
            stage: naga::ShaderStage::Vertex,
            early_depth_test: None,
            workgroup_size: [0, 0, 0],
            workgroup_size_overrides: None,
            function: func,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });

        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = validator.validate(&module).expect("validate vertex module");
        let lowered = crate::LoweredKernel {
            module,
            module_info: info,
            entry_point: "bg_vs_arrays".to_string(),
            stage: ShaderStageKind::Vertex,
            workgroup_size: [0, 0, 0],
            bindings: Vec::new(),
            immediate_buffer: None,
            graphics: crate::GraphicsReflection::default(),
            function_constants: Vec::new(),
            uses_subgroups: false,
            uses_subgroup_matrix: false,
            uses_ray_query: false,
            matrix_tier: SubgroupMatrixTier::Auto,
        };

        let spv_words = crate::to_spirv(&lowered).expect("to_spirv for vertex arrays");
        // Exactly one ArrayStride remains (for the Uniform buffer array); Function & Private stripped.
        assert_eq!(
            array_stride_targets(&spv_words).len(),
            1,
            "expected only Uniform array to retain ArrayStride after to_spirv()"
        );
        assert!(
            collect_non_explicit_array_types(&spv_words)
                .expect("scan patched spv")
                .is_disjoint(&array_stride_targets(&spv_words)),
            "no non-explicit array may retain ArrayStride"
        );
        maybe_run_spirv_val(&spv_words, "bg_vs_arrays_vertex");

        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut bytes = Vec::with_capacity(spv_words.len() * 4);
            for &word in &spv_words {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            let parsed = naga::front::spv::parse_u8_slice(
                &bytes,
                &naga::front::spv::Options {
                    adjust_coordinate_space: false,
                    strict_capabilities: false,
                    block_ctx_dump_prefix: None,
                },
            )
            .expect("naga::front::spv round-trip parse");
            let mut rt_val = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            rt_val
                .validate(&parsed)
                .expect("naga::front::spv round-trip validate");
        }
    }

    #[test]
    fn strip_non_explicit_struct_offsets_preserves_block_structs() {
        let hdr = |op: u16, wc: u32| (wc << 16) | (op as u32);
        let mut raw = vec![SPV_MAGIC, 0x0001_0500, 0, 32, 0];
        // OpDecorate %20 Block
        raw.extend_from_slice(&[hdr(OP_DECORATE, 3), 20, DEC_BLOCK]);
        // OpMemberDecorate %20 0 Offset 0 (explicit Block struct -> keep)
        raw.extend_from_slice(&[hdr(OP_MEM_DECORATE, 5), 20, 0, DEC_OFFSET, 0]);
        // OpMemberDecorate %10 0 Offset 0 (Function struct -> strip)
        raw.extend_from_slice(&[hdr(OP_MEM_DECORATE, 5), 10, 0, DEC_OFFSET, 0]);
        // OpTypeInt %1 32 0
        raw.extend_from_slice(&[hdr(OP_TYPE_INT, 4), 1, 32, 0]);
        // OpTypeStruct %10 %1
        raw.extend_from_slice(&[hdr(OP_TYPE_STRUCT, 3), 10, 1]);
        // OpTypeStruct %20 %1
        raw.extend_from_slice(&[hdr(OP_TYPE_STRUCT, 3), 20, 1]);
        // OpTypePointer %11 Function %10 (storage class 7 = Function)
        raw.extend_from_slice(&[hdr(OP_TYPE_PTR, 4), 11, 7, 10]);
        // OpTypePointer %21 Uniform %20
        raw.extend_from_slice(&[hdr(OP_TYPE_PTR, 4), 21, SC_UNIFORM, 20]);

        let stripped = strip_non_explicit_array_strides(&raw).expect("strip non-explicit offsets");
        let mut offset_structs = Vec::new();
        let mut pos = SPV_HDR_WORDS;
        while pos < stripped.len() {
            let wc = (stripped[pos] >> 16) as usize;
            let op = (stripped[pos] & 0xFFFF) as u16;
            if op == OP_MEM_DECORATE && wc == 5 && stripped[pos + 3] == DEC_OFFSET {
                offset_structs.push(stripped[pos + 1]);
            }
            pos += wc;
        }
        assert_eq!(
            offset_structs,
            vec![20],
            "Function struct Offset must be stripped while Block struct Offset is preserved"
        );
    }

    type SpvImageTypeInfo = (u32, u32, u32, u32);

    fn collect_spv_caps_and_image_formats(words: &[u32]) -> (Vec<u32>, Vec<SpvImageTypeInfo>) {
        let mut caps = Vec::new();
        let mut imgs = Vec::new();
        let mut pos = SPV_HDR_WORDS;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            let inst = &words[pos..pos + wc];
            if op == OP_CAPABILITY && wc >= 2 {
                caps.push(inst[1]);
            } else if op == OP_TYPE_IMAGE && wc >= 9 {
                imgs.push((inst[1], inst[3], inst[7], inst[8]));
            }
            pos += wc;
        }
        (caps, imgs)
    }

    #[test]
    fn patch_storage_image_unknown_format_handles_write_read_and_rw() {
        let hdr = |op: u16, wc: u32| (wc << 16) | (op as u32);
        let build_spv = |dec_non_readable: bool, dec_non_writable: bool| {
            let mut raw = vec![SPV_MAGIC, 0x0001_0500, 0, 32, 0];
            // OpCapability Shader (1)
            raw.extend_from_slice(&[hdr(OP_CAPABILITY, 2), 1]);
            // OpMemoryModel Logical GLSL450
            raw.extend_from_slice(&[hdr(OP_MEM_MODEL, 3), 0, 1]);
            if dec_non_readable {
                raw.extend_from_slice(&[hdr(OP_DECORATE, 3), 12, DEC_NON_READABLE]);
            }
            if dec_non_writable {
                raw.extend_from_slice(&[hdr(OP_DECORATE, 3), 12, DEC_NON_WRITABLE]);
            }
            // OpTypeFloat %1 32
            raw.extend_from_slice(&[hdr(22, 3), 1, 32]);
            // OpTypeImage %10 %1 2D(1) 0 0 0 Sampled=2 Rgba32f(1) -> should become Unknown(0)
            raw.extend_from_slice(&[hdr(OP_TYPE_IMAGE, 9), 10, 1, 1, 0, 0, 0, 2, 1]);
            // OpTypeImage %13 %1 2D(1) 0 0 0 Sampled=1 Unknown(0) -> sampled image, untouched
            raw.extend_from_slice(&[hdr(OP_TYPE_IMAGE, 9), 13, 1, 1, 0, 0, 0, 1, 0]);
            // OpTypeImage %14 %1 SubpassData(6) 0 0 0 Sampled=2 Unknown(0) -> untouched
            raw.extend_from_slice(&[hdr(OP_TYPE_IMAGE, 9), 14, 1, DIM_SUBPASS_DATA, 0, 0, 0, 2, 0]);
            // OpTypePointer %11 UniformConstant %10
            raw.extend_from_slice(&[hdr(OP_TYPE_PTR, 4), 11, SC_UNIFORM_CONST, 10]);
            // OpVariable %11 %12 UniformConstant
            raw.extend_from_slice(&[hdr(OP_VARIABLE, 4), 11, 12, SC_UNIFORM_CONST]);
            raw
        };

        // Write-only (NonReadable): adds StorageImageWriteWithoutFormat(56) only.
        let wo = patch_storage_image_unknown_format(&build_spv(true, false)).expect("patch wo");
        let (caps_wo, imgs_wo) = collect_spv_caps_and_image_formats(&wo);
        assert!(caps_wo.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT));
        assert!(!caps_wo.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT));
        assert_eq!(imgs_wo[0], (10, 1, 2, 0));
        assert_eq!(imgs_wo[1], (13, 1, 1, 0));
        assert_eq!(imgs_wo[2], (14, DIM_SUBPASS_DATA, 2, 0));

        // Read-only (NonWritable): adds StorageImageReadWithoutFormat(55) only.
        let ro = patch_storage_image_unknown_format(&build_spv(false, true)).expect("patch ro");
        let (caps_ro, imgs_ro) = collect_spv_caps_and_image_formats(&ro);
        assert!(caps_ro.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT));
        assert!(!caps_ro.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT));
        assert_eq!(imgs_ro[0], (10, 1, 2, 0));

        // Read-write (neither decoration): adds both 55 and 56.
        let rw = patch_storage_image_unknown_format(&build_spv(false, false)).expect("patch rw");
        let (caps_rw, imgs_rw) = collect_spv_caps_and_image_formats(&rw);
        assert!(caps_rw.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT));
        assert!(caps_rw.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT));
        assert_eq!(imgs_rw[0], (10, 1, 2, 0));
    }

    #[test]
    fn to_spirv_emits_unknown_format_for_write_storage_texture_while_wgsl_keeps_rgba32float() {
        let mut module = naga::Module::default();
        let img_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    arrayed: false,
                    class: naga::ImageClass::Storage {
                        format: naga::StorageFormat::Rgba32Float,
                        access: naga::StorageAccess::STORE,
                    },
                },
            },
            naga::Span::UNDEFINED,
        );
        let gv = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("out_tex".to_string()),
                space: naga::AddressSpace::Handle,
                binding: Some(naga::ResourceBinding {
                    group: 0,
                    binding: 32,
                }),
                ty: img_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );

        let mut func = naga::Function {
            name: Some("write_tex".to_string()),
            ..Default::default()
        };
        let img_expr = func
            .expressions
            .append(naga::Expression::GlobalVariable(gv), naga::Span::UNDEFINED);
        let c0 = func
            .expressions
            .append(naga::Expression::Literal(naga::Literal::I32(0)), naga::Span::UNDEFINED);
        let f1 = func
            .expressions
            .append(naga::Expression::Literal(naga::Literal::F32(1.0)), naga::Span::UNDEFINED);
        let vec2i_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Vector {
                    size: naga::VectorSize::Bi,
                    scalar: naga::Scalar::I32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let coord = func.expressions.append(
            naga::Expression::Compose {
                ty: vec2i_ty,
                components: vec![c0, c0],
            },
            naga::Span::UNDEFINED,
        );
        let vec4f_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Vector {
                    size: naga::VectorSize::Quad,
                    scalar: naga::Scalar::F32,
                },
            },
            naga::Span::UNDEFINED,
        );
        let val = func.expressions.append(
            naga::Expression::Compose {
                ty: vec4f_ty,
                components: vec![f1, f1, f1, f1],
            },
            naga::Span::UNDEFINED,
        );
        func.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(coord, val)),
            naga::Span::UNDEFINED,
        );
        func.body.push(
            naga::Statement::ImageStore {
                image: img_expr,
                coordinate: coord,
                array_index: None,
                value: val,
            },
            naga::Span::UNDEFINED,
        );

        module.entry_points.push(naga::EntryPoint {
            name: "write_tex".to_string(),
            stage: naga::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: func,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });

        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = validator.validate(&module).expect("validate compute module");
        let lowered = crate::LoweredKernel {
            module,
            module_info: info,
            entry_point: "write_tex".to_string(),
            stage: ShaderStageKind::Compute,
            workgroup_size: [1, 1, 1],
            bindings: Vec::new(),
            immediate_buffer: None,
            graphics: crate::GraphicsReflection::default(),
            function_constants: Vec::new(),
            uses_subgroups: false,
            uses_subgroup_matrix: false,
            uses_ray_query: false,
            matrix_tier: SubgroupMatrixTier::Auto,
        };

        let wgsl = crate::to_wgsl(&lowered).expect("to_wgsl");
        assert!(
            wgsl.contains("texture_storage_2d<rgba32float,write>"),
            "WGSL must keep explicit rgba32float format for WebGPU:\n{wgsl}"
        );

        let spv_words = crate::to_spirv(&lowered).expect("to_spirv");
        let (caps, imgs) = collect_spv_caps_and_image_formats(&spv_words);
        assert!(
            caps.contains(&CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT),
            "SPIR-V must declare StorageImageWriteWithoutFormat (56), got caps={caps:?}"
        );
        assert!(
            !caps.contains(&CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT),
            "write-only storage image must not require StorageImageReadWithoutFormat (55)"
        );
        assert!(
            imgs.iter().all(|&(_, dim, sampled, fmt)| !(sampled == 2 && dim != DIM_SUBPASS_DATA && fmt != 0)),
            "all non-SubpassData storage images must use ImageFormat::Unknown (0), got {imgs:?}"
        );
        maybe_run_spirv_val(&spv_words, "storage_image_write_without_format");
    }

    #[test]
    fn patch_local_size_id_ignores_literal_operands_matching_workgroup_size_var_id() {
        // Assign %43 to BuiltIn WorkgroupSize so its numeric ID collides with
        // GLSL.std.450 FClamp (43) in OpExtInst and literal operands in other ops.
        const WG_VAR_ID: u32 = 43;
        const GLSL_FCLAMP: u32 = 43;
        const OP_TYPE_VOID: u16 = 19;
        const OP_TYPE_FN: u16 = 33;
        const OP_LABEL: u16 = 248;
        const OP_BRANCH: u16 = 249;

        let build_compute_spv = |extra_body_insts: &[&[u32]]| -> Vec<u32> {
            let mut w = vec![SPV_MAGIC, 0x0001_0300, 0, 128, 0];
            w.extend_from_slice(&[pack_hdr(2, OP_CAPABILITY), 1]);
            // OpExtInstImport %10 "GLSL.std.450"
            let glsl_name = encode_spv_string("GLSL.std.450");
            w.push(pack_hdr(2 + glsl_name.len(), OP_EXT_INST_IMP));
            w.push(10);
            w.extend_from_slice(&glsl_name);
            w.extend_from_slice(&[pack_hdr(3, OP_MEM_MODEL), 0, 1]);
            // OpEntryPoint GLCompute(5) %20 "main" %43
            let ep_name = encode_spv_string("main");
            w.push(pack_hdr(3 + ep_name.len() + 1, OP_ENTRY_POINT));
            w.push(5);
            w.push(20);
            w.extend_from_slice(&ep_name);
            w.push(WG_VAR_ID);
            // OpExecutionMode %20 LocalSize 8 8 1
            w.extend_from_slice(&[pack_hdr(6, OP_EXEC_MODE), 20, EXEC_LOCAL_SIZE, 8, 8, 1]);
            // OpDecorate %43 BuiltIn WorkgroupSize
            w.extend_from_slice(&[pack_hdr(4, OP_DECORATE), WG_VAR_ID, DEC_BUILTIN, BI_WG_SIZE]);
            // Types: %1=void, %2=fn()->void, %3=u32, %4=v3u, %5=ptr<Input,v3u>, %6=f32, %7=ptr<Function,u32>
            w.extend_from_slice(&[pack_hdr(2, OP_TYPE_VOID), 1]);
            w.extend_from_slice(&[pack_hdr(3, OP_TYPE_FN), 2, 1]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_INT), 3, 32, 0]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_VEC), 4, 3, 3]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 5, SC_INPUT, 4]);
            w.extend_from_slice(&[pack_hdr(3, OP_TYPE_FLOAT), 6, 32]);
            w.extend_from_slice(&[pack_hdr(4, OP_TYPE_PTR), 7, 7, 3]);
            // Constants: %30 = f32 0.0, %31 = u32 0
            w.extend_from_slice(&[pack_hdr(4, OP_CONSTANT), 6, 30, 0]);
            w.extend_from_slice(&[pack_hdr(4, OP_CONSTANT), 3, 31, 0]);
            // OpVariable %5 %43 Input
            w.extend_from_slice(&[pack_hdr(4, OP_VARIABLE), 5, WG_VAR_ID, SC_INPUT]);
            // Function %20
            w.extend_from_slice(&[pack_hdr(5, OP_FUNCTION), 1, 20, 0, 2]);
            w.extend_from_slice(&[pack_hdr(2, OP_LABEL), 21]);
            // Local scratch %22 for store/copy tests
            w.extend_from_slice(&[pack_hdr(4, OP_VARIABLE), 7, 22, 7]);
            // Valid OpLoad of BuiltIn WorkgroupSize %43 -> %23
            w.extend_from_slice(&[pack_hdr(4, OP_LOAD), 4, 23, WG_VAR_ID]);
            for inst in extra_body_insts {
                w.extend_from_slice(inst);
            }
            w.extend_from_slice(&[pack_hdr(1, OP_RETURN)]);
            w.extend_from_slice(&[pack_hdr(1, OP_FUNCTION_END)]);
            w
        };

        // 1. OpExtInst GLSL.std.450 FClamp(43) plus literal immediates == 43 in
        //    CompositeExtract, CompositeInsert, VectorShuffle, Switch, Store(Aligned),
        //    CopyMemory, LoopMerge, and SelectionMerge must all succeed.
        let ext_fclamp = [
            pack_hdr(8, OP_EXT_INST),
            6,
            50,
            10,
            GLSL_FCLAMP,
            30,
            30,
            30,
        ];
        let comp_extract = [pack_hdr(5, OP_COMPOSITE_EXTRACT), 3, 51, 23, WG_VAR_ID];
        let comp_insert = [pack_hdr(6, OP_COMPOSITE_INSERT), 4, 52, 31, 23, WG_VAR_ID];
        let vec_shuffle = [
            pack_hdr(8, OP_VECTOR_SHUFFLE),
            4,
            53,
            23,
            23,
            WG_VAR_ID,
            1,
            2,
        ];
        let store_aligned = [
            pack_hdr(5, OP_STORE),
            22,
            31,
            MEM_OP_ALIGNED,
            WG_VAR_ID,
        ];
        let copy_mem = [
            pack_hdr(5, OP_COPY_MEMORY),
            22,
            22,
            MEM_OP_ALIGNED,
            WG_VAR_ID,
        ];
        let sel_merge = [pack_hdr(3, OP_SELECTION_MERGE), 24, WG_VAR_ID];
        let switch_inst = [pack_hdr(5, OP_SWITCH), 31, 24, WG_VAR_ID, 24];
        let merge_lbl = [pack_hdr(2, OP_LABEL), 24];
        let loop_merge = [pack_hdr(4, OP_LOOP_MERGE), 25, 25, WG_VAR_ID];
        let br_exit = [pack_hdr(2, OP_BRANCH), 25];
        let exit_lbl = [pack_hdr(2, OP_LABEL), 25];

        let ok_spv = build_compute_spv(&[
            &ext_fclamp,
            &comp_extract,
            &comp_insert,
            &vec_shuffle,
            &store_aligned,
            &copy_mem,
            &sel_merge,
            &switch_inst,
            &merge_lbl,
            &loop_merge,
            &br_exit,
            &exit_lbl,
        ]);
        let patched = patch_local_size_id(&ok_spv, 1000)
            .expect("literal operands numerically equal to BuiltIn WorkgroupSize ID must not fail");

        let mut saw_ext_fclamp = false;
        let mut saw_copy_wg = false;
        let mut saw_old_wg_var = false;
        let mut pos = SPV_HDR_WORDS;
        while pos < patched.len() {
            let wc = (patched[pos] >> 16) as usize;
            let op = (patched[pos] & 0xFFFF) as u16;
            let inst = &patched[pos..pos + wc];
            if op == OP_EXT_INST && inst.get(4) == Some(&GLSL_FCLAMP) {
                saw_ext_fclamp = true;
            }
            if op == OP_COPY_OBJECT && inst.get(2) == Some(&23) {
                saw_copy_wg = true;
            }
            if op == OP_VARIABLE && inst.get(2) == Some(&WG_VAR_ID) {
                saw_old_wg_var = true;
            }
            pos += wc;
        }
        assert!(saw_ext_fclamp, "OpExtInst FClamp must be preserved");
        assert!(saw_copy_wg, "OpLoad of WorkgroupSize must be rewritten to OpCopyObject");
        assert!(!saw_old_wg_var, "original BuiltIn WorkgroupSize OpVariable must be removed");

        // 2. Genuinely unsupported <id> references to %43 must still fail closed.
        let bad_access_chain = [pack_hdr(5, OP_ACCESS_CHAIN), 7, 60, WG_VAR_ID, 31];
        let err_ac = patch_local_size_id(&build_compute_spv(&[&bad_access_chain]), 1000)
            .expect_err("OpAccessChain referencing WorkgroupSize variable must fail closed");
        assert!(
            err_ac.to_string().contains("opcode 65"),
            "expected opcode 65 error, got: {err_ac}"
        );

        let bad_ext_arg = [
            pack_hdr(8, OP_EXT_INST),
            6,
            61,
            10,
            GLSL_FCLAMP,
            WG_VAR_ID,
            30,
            30,
        ];
        let err_ext = patch_local_size_id(&build_compute_spv(&[&bad_ext_arg]), 1000)
            .expect_err("OpExtInst passing WorkgroupSize variable as <id> arg must fail closed");
        assert!(
            err_ext.to_string().contains("opcode 12"),
            "expected opcode 12 error, got: {err_ext}"
        );

        let bad_store_ptr = [pack_hdr(3, OP_STORE), WG_VAR_ID, 23];
        let err_st = patch_local_size_id(&build_compute_spv(&[&bad_store_ptr]), 1000)
            .expect_err("OpStore targeting WorkgroupSize variable must fail closed");
        assert!(
            err_st.to_string().contains("opcode 62"),
            "expected opcode 62 error, got: {err_st}"
        );

        let bad_copy_obj = [pack_hdr(4, OP_COPY_OBJECT), 5, 62, WG_VAR_ID];
        let err_co = patch_local_size_id(&build_compute_spv(&[&bad_copy_obj]), 1000)
            .expect_err("OpCopyObject referencing WorkgroupSize variable must fail closed");
        assert!(
            err_co.to_string().contains("opcode 83"),
            "expected opcode 83 error, got: {err_co}"
        );

        // 3. Group and GroupNonUniform opcode literal vs <id> operand positions:
        //    - OpGroupIAdd (264), OpGroupSMax (271), OpGroupNonUniformBallotBitCount (342),
        //      and OpGroupNonUniformIAdd (349) take a literal GroupOperation at word 4.
        //    - OpGroupNonUniformBallotFindMSB (344) takes a Value <id> at word 4 (no GroupOperation).
        const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
        let grp_iadd_lit = [pack_hdr(6, OP_GROUP_IADD), 3, 70, 31, WG_VAR_ID, 31];
        let grp_smax_lit = [pack_hdr(6, OP_GROUP_SMAX), 3, 71, 31, WG_VAR_ID, 31];
        let gnu_ballot_cnt_lit = [
            pack_hdr(6, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            3,
            72,
            31,
            WG_VAR_ID,
            31,
        ];
        let gnu_iadd_lit = [
            pack_hdr(6, OP_GROUP_NON_UNIFORM_IADD),
            3,
            73,
            31,
            WG_VAR_ID,
            31,
        ];
        patch_local_size_id(
            &build_compute_spv(&[
                &grp_iadd_lit,
                &grp_smax_lit,
                &gnu_ballot_cnt_lit,
                &gnu_iadd_lit,
            ]),
            1000,
        )
        .expect("Group/GroupNonUniform literal GroupOperation word equal to WorkgroupSize ID must succeed");

        let bad_gnu_iadd_val = [
            pack_hdr(6, OP_GROUP_NON_UNIFORM_IADD),
            3,
            74,
            31,
            0,
            WG_VAR_ID,
        ];
        let err_gnu_iadd = patch_local_size_id(&build_compute_spv(&[&bad_gnu_iadd_val]), 1000)
            .expect_err("OpGroupNonUniformIAdd Value <id> referencing WorkgroupSize must fail closed");
        assert!(
            err_gnu_iadd.to_string().contains("opcode 349"),
            "expected opcode 349 error, got: {err_gnu_iadd}"
        );

        let bad_gnu_ballot_cnt_val = [
            pack_hdr(6, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT),
            3,
            75,
            31,
            0,
            WG_VAR_ID,
        ];
        let err_gnu_bc =
            patch_local_size_id(&build_compute_spv(&[&bad_gnu_ballot_cnt_val]), 1000).expect_err(
                "OpGroupNonUniformBallotBitCount Value <id> referencing WorkgroupSize must fail closed",
            );
        assert!(
            err_gnu_bc.to_string().contains("opcode 342"),
            "expected opcode 342 error, got: {err_gnu_bc}"
        );

        let bad_find_msb_val = [
            pack_hdr(5, OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB),
            3,
            76,
            31,
            WG_VAR_ID,
        ];
        let err_find_msb = patch_local_size_id(&build_compute_spv(&[&bad_find_msb_val]), 1000)
            .expect_err("OpGroupNonUniformBallotFindMSB Value <id> at word 4 must fail closed");
        assert!(
            err_find_msb.to_string().contains("opcode 344"),
            "expected opcode 344 error, got: {err_find_msb}"
        );
    }

    #[test]
    fn patch_logical_not_equal_rewrites_const_and_dynamic_operands() {
        const OP_TYPE_VOID: u16 = 19;
        const OP_TYPE_BOOL: u16 = 20;
        const OP_TYPE_FN: u16 = 33;
        const OP_LABEL: u16 = 248;

        let mut w = vec![SPV_MAGIC, 0x0001_0500, 0, 40, 0];
        w.extend_from_slice(&[pack_hdr(2, OP_CAPABILITY), 1]);
        w.extend_from_slice(&[pack_hdr(3, OP_MEM_MODEL), 0, 1]);
        let ep_name = encode_spv_string("main");
        w.push(pack_hdr(3 + ep_name.len(), OP_ENTRY_POINT));
        w.push(5); // GLCompute
        w.push(10);
        w.extend_from_slice(&ep_name);
        w.extend_from_slice(&[pack_hdr(6, OP_EXEC_MODE), 10, EXEC_LOCAL_SIZE, 1, 1, 1]);
        // Types: %1=void, %2=bool, %3=fn()->void
        w.extend_from_slice(&[pack_hdr(2, OP_TYPE_VOID), 1]);
        w.extend_from_slice(&[pack_hdr(2, OP_TYPE_BOOL), 2]);
        w.extend_from_slice(&[pack_hdr(3, OP_TYPE_FN), 3, 1]);
        // Constants: %4=true, %5=false
        w.extend_from_slice(&[pack_hdr(3, OP_CONSTANT_TRUE), 2, 4]);
        w.extend_from_slice(&[pack_hdr(3, OP_CONSTANT_FALSE), 2, 5]);
        // Function %10
        w.extend_from_slice(&[pack_hdr(5, OP_FUNCTION), 1, 10, 0, 3]);
        w.extend_from_slice(&[pack_hdr(2, OP_LABEL), 11]);
        // %20 = OpLogicalNot %2 %4 (runtime-like SSA bool)
        w.extend_from_slice(&[pack_hdr(4, OP_LOGICAL_NOT), 2, 20, 4]);
        // %21 = OpLogicalNotEqual %2 %20 %4 (x != true -> OpLogicalNot)
        w.extend_from_slice(&[pack_hdr(5, OP_LOGICAL_NOT_EQUAL), 2, 21, 20, 4]);
        // %22 = OpLogicalNotEqual %2 %20 %5 (x != false -> OpCopyObject)
        w.extend_from_slice(&[pack_hdr(5, OP_LOGICAL_NOT_EQUAL), 2, 22, 20, 5]);
        // %23 = OpLogicalNotEqual %2 %21 %22 (dynamic -> OpLogicalNot + OpSelect)
        w.extend_from_slice(&[pack_hdr(5, OP_LOGICAL_NOT_EQUAL), 2, 23, 21, 22]);
        w.extend_from_slice(&[pack_hdr(1, OP_RETURN)]);
        w.extend_from_slice(&[pack_hdr(1, OP_FUNCTION_END)]);

        let patched = patch_logical_not_equal(&w).expect("patch_logical_not_equal");
        let mut saw_lne = false;
        let mut saw_select = false;
        let mut saw_copy = false;
        let mut pos = SPV_HDR_WORDS;
        while pos < patched.len() {
            let wc = (patched[pos] >> 16) as usize;
            let op = (patched[pos] & 0xFFFF) as u16;
            if op == OP_LOGICAL_NOT_EQUAL {
                saw_lne = true;
            } else if op == OP_SELECT {
                saw_select = true;
            } else if op == OP_COPY_OBJECT {
                saw_copy = true;
            }
            pos += wc;
        }
        assert!(!saw_lne, "zero OpLogicalNotEqual may remain after patching");
        assert!(saw_select, "dynamic OpLogicalNotEqual must rewrite via OpSelect");
        assert!(saw_copy, "OpLogicalNotEqual with false must rewrite via OpCopyObject");
        assert_eq!(patched[3], 41, "SPIR-V ID bound must advance for allocated temp");

        // Validate patched SPIR-V via naga::front::spv + naga::valid::Validator.
        let mut bytes = Vec::with_capacity(patched.len() * 4);
        for &word in &patched {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let parsed = naga::front::spv::parse_u8_slice(
            &bytes,
            &naga::front::spv::Options {
                adjust_coordinate_space: false,
                strict_capabilities: false,
                block_ctx_dump_prefix: None,
            },
        )
        .expect("patched SPIR-V must parse cleanly");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .expect("patched SPIR-V must validate cleanly");
        maybe_run_spirv_val(&patched, "patch_logical_not_equal");
    }
}

