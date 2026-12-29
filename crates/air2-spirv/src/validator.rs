// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Built-in SPIR-V 1.5 Vulkan 1.3 structural validator and optional `spirv-val` runner.

use std::collections::{HashMap, HashSet};

use crate::spv::{
    ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, BI_WORKGROUP_SIZE, CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES,
    DEC_BUILTIN, MEM_ACCESS_ALIGNED, MEM_MODEL_GLSL450, MEM_SEM_ACQUIRE, MEM_SEM_ACQUIRE_RELEASE,
    MEM_SEM_RELEASE, OP_ARRAY_LENGTH, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_LOAD, OP_ATOMIC_STORE,
    OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_CAPABILITY, OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT, OP_CONSTANT,
    OP_CONSTANT_COMPOSITE, OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE,
    OP_CONTROL_BARRIER, OP_CONVERT_U_TO_PTR, OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE,
    OP_EXECUTION_MODE_ID, OP_EXTENSION, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION,
    OP_FUNCTION_END, OP_FUNCTION_PARAMETER, OP_GROUP_NON_UNIFORM_BITWISE_AND,
    OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    OP_GROUP_NON_UNIFORM_F_ADD, OP_GROUP_NON_UNIFORM_F_MAX, OP_GROUP_NON_UNIFORM_F_MIN,
    OP_GROUP_NON_UNIFORM_F_MUL, OP_GROUP_NON_UNIFORM_I_ADD, OP_GROUP_NON_UNIFORM_I_MUL,
    OP_GROUP_NON_UNIFORM_S_MAX, OP_GROUP_NON_UNIFORM_S_MIN, OP_GROUP_NON_UNIFORM_U_MAX,
    OP_GROUP_NON_UNIFORM_U_MIN, OP_IMAGE_WRITE, OP_KILL, OP_LABEL, OP_LOAD, OP_LOOP_MERGE,
    OP_MEMORY_BARRIER, OP_MEMORY_MODEL, OP_MEMBER_DECORATE, OP_MEMBER_NAME, OP_NAME,
    OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, OP_RAY_QUERY_INITIALIZE_KHR,
    OP_RAY_QUERY_TERMINATE_KHR, OP_RETURN,
    OP_RETURN_VALUE, OP_SELECTION_MERGE, OP_SPEC_CONSTANT, OP_SPEC_CONSTANT_COMPOSITE,
    OP_SPEC_CONSTANT_FALSE, OP_SPEC_CONSTANT_TRUE, OP_STORE, OP_SWITCH,
    OP_TYPE_ACCELERATION_STRUCTURE_KHR, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_IMAGE, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RAY_QUERY_KHR, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER,
    OP_TYPE_STRUCT, OP_TYPE_VECTOR,
    OP_TYPE_VOID, OP_UNREACHABLE, OP_VARIABLE, OP_VECTOR_SHUFFLE, SC_FUNCTION, SC_INPUT,
    SC_PHYSICAL_STORAGE_BUFFER, SPV_MAGIC, SPV_VERSION_1_5,
};

/// Pre-allocation structural caps to prevent malicious CFG DoS / OOM in SPIR-V validation.
const MAX_VAL_BLOCKS: usize = 65_536;
const MAX_VAL_EDGES: usize = 262_144;
const MAX_VAL_USES: usize = 2_097_152;

fn decode_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn section_rank(op: u16) -> u8 {
    match op {
        OP_CAPABILITY => 1,
        OP_EXTENSION => 2,
        OP_EXT_INST_IMPORT => 3,
        OP_MEMORY_MODEL => 4,
        OP_ENTRY_POINT => 5,
        OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => 6,
        OP_NAME | OP_MEMBER_NAME => 7,
        OP_DECORATE | OP_MEMBER_DECORATE => 8,
        OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
        | OP_TYPE_IMAGE | OP_TYPE_SAMPLER | OP_TYPE_SAMPLED_IMAGE | OP_TYPE_ARRAY
        | OP_TYPE_RUNTIME_ARRAY | OP_TYPE_STRUCT | OP_TYPE_POINTER | OP_TYPE_FUNCTION
        | OP_TYPE_ACCELERATION_STRUCTURE_KHR | OP_TYPE_RAY_QUERY_KHR
        | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT | OP_CONSTANT_COMPOSITE
        | OP_CONSTANT_NULL
        | OP_SPEC_CONSTANT_TRUE
        | OP_SPEC_CONSTANT_FALSE
        | OP_SPEC_CONSTANT
        | OP_SPEC_CONSTANT_COMPOSITE => 9,
        OP_VARIABLE => 9,
        OP_FUNCTION => 10,
        _ => 10,
    }
}

fn is_terminator(op: u16) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
    )
}

/// Strictly validate SPIR-V 1.5 Vulkan 1.3 structural, SSA, layout, and PhysicalStorageBuffer rules.
pub fn validate_spirv_bda(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("SPIR-V binary shorter than 5-word header".to_string());
    }
    if words[0] != SPV_MAGIC {
        return Err(format!("invalid SPIR-V magic 0x{:08x}", words[0]));
    }
    if words[1] != SPV_VERSION_1_5 {
        return Err(format!("expected SPIR-V 1.5 (0x00010500), got 0x{:08x}", words[1]));
    }
    let bound = words[3];
    if bound < 2 {
        return Err(format!("invalid SPIR-V ID bound {bound}"));
    }
    if words[4] != 0 {
        return Err(format!("non-zero SPIR-V schema word {}", words[4]));
    }

    let mut has_phys_cap = false;
    let mut has_phys_ext = false;
    let mut has_phys_mm = false;
    let mut entry_iface: HashSet<u32> = HashSet::new();
    let mut global_vars: HashSet<u32> = HashSet::new();
    let mut input_vars: HashSet<u32> = HashSet::new();
    let mut wg_size_decorated: HashSet<u32> = HashSet::new();
    let mut const_u32_vals: HashMap<u32, u32> = HashMap::new();
    let mut defined_ids: HashSet<u32> = HashSet::new();
    let mut int_type_bits: HashMap<u32, u32> = HashMap::new();
    let mut val_bit_width: HashMap<u32, u32> = HashMap::new();
    let mut ptr_sc: HashMap<u32, u32> = HashMap::new();
    let mut val_is_phys_ptr: HashSet<u32> = HashSet::new();

    let mut max_rank = 0u8;
    let mut in_func = false;
    let mut in_block = false;
    let mut is_entry_block = false;
    let mut seen_non_var_in_entry = false;
    let mut block_terminated = false;
    let mut fn_blocks: Vec<SpvCfgBlock> = Vec::new();
    let mut fn_params: HashSet<u32> = HashSet::new();
    let mut global_ids: HashSet<u32> = HashSet::new();

    let mut i = 5usize;
    while i < words.len() {
        let hdr = words[i];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("truncated SPIR-V instruction at word {i} (wc={wc})"));
        }
        let ops = &words[i + 1..i + wc];

        if !in_func {
            let r = section_rank(op);
            if r < max_rank {
                return Err(format!(
                    "SPIR-V section out of order at word {i}: op {op} (rank {r}) after rank {max_rank}"
                ));
            }
            max_rank = r;
        }

        match op {
            OP_CAPABILITY => {
                if ops.first() == Some(&CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES) {
                    has_phys_cap = true;
                }
            }
            OP_EXTENSION => {
                if decode_spv_string(ops) == "SPV_KHR_physical_storage_buffer" {
                    has_phys_ext = true;
                }
            }
            OP_EXT_INST_IMPORT => {
                let id = ops[0];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate ExtInstImport ID {id}"));
                }
            }
            OP_MEMORY_MODEL => {
                if ops.len() != 2 {
                    return Err("OpMemoryModel requires 2 operands".to_string());
                }
                if ops[0] == ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64 && ops[1] == MEM_MODEL_GLSL450 {
                    has_phys_mm = true;
                }
            }
            OP_ENTRY_POINT => {
                if ops.len() < 3 {
                    return Err("OpEntryPoint too short".to_string());
                }
                // Skip exec_model, entry_func, and NUL-terminated name words.
                let mut k = 2;
                while k < ops.len() {
                    let w = ops[k];
                    k += 1;
                    if (w & 0xFF) == 0
                        || ((w >> 8) & 0xFF) == 0
                        || ((w >> 16) & 0xFF) == 0
                        || ((w >> 24) & 0xFF) == 0
                    {
                        break;
                    }
                }
                for &vid in &ops[k..] {
                    entry_iface.insert(vid);
                }
            }
            OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR
            | OP_TYPE_IMAGE | OP_TYPE_SAMPLER | OP_TYPE_SAMPLED_IMAGE | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY | OP_TYPE_STRUCT | OP_TYPE_FUNCTION
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR | OP_TYPE_RAY_QUERY_KHR => {
                let id = ops[0];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate type ID {id}"));
                }
                if op == OP_TYPE_INT && ops.len() >= 2 {
                    int_type_bits.insert(id, ops[1]);
                }
            }
            OP_TYPE_POINTER => {
                if ops.len() != 3 {
                    return Err("OpTypePointer requires 3 operands".to_string());
                }
                let id = ops[0];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate pointer type ID {id}"));
                }
                ptr_sc.insert(id, ops[1]);
            }
            OP_DECORATE => {
                if ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == BI_WORKGROUP_SIZE {
                    wg_size_decorated.insert(ops[0]);
                }
            }
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL | OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_COMPOSITE => {
                if ops.len() < 2 {
                    return Err(format!("constant op {op} too short"));
                }
                let id = ops[1];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate constant ID {id}"));
                }
                if op == OP_CONSTANT && ops.len() == 3 {
                    const_u32_vals.insert(id, ops[2]);
                }
            }
            OP_VARIABLE => {
                if ops.len() < 3 {
                    return Err("OpVariable too short".to_string());
                }
                let id = ops[1];
                let sc = ops[2];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate variable ID {id}"));
                }
                if in_func {
                    if sc != SC_FUNCTION {
                        return Err(format!("non-Function OpVariable (sc={sc}) inside function"));
                    }
                    if !is_entry_block || seen_non_var_in_entry {
                        return Err(format!(
                            "Function OpVariable %{id} must appear at start of entry block"
                        ));
                    }
                } else {
                    if sc == SC_FUNCTION {
                        return Err("Function-scoped OpVariable at module scope".to_string());
                    }
                    if sc == SC_INPUT {
                        input_vars.insert(id);
                    }
                    global_vars.insert(id);
                }
                if in_func {
                    if let Some(cur_bb) = fn_blocks.last_mut() {
                        cur_bb.insts.push((Some(id), Vec::new()));
                    }
                }
            }
            OP_FUNCTION => {
                if in_func {
                    return Err("nested OpFunction".to_string());
                }
                let id = ops[1];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate function ID {id}"));
                }
                in_func = true;
                in_block = false;
                is_entry_block = true;
                seen_non_var_in_entry = false;
                block_terminated = false;
                fn_blocks.clear();
                fn_params.clear();
                global_ids = defined_ids.clone();
            }
            OP_FUNCTION_PARAMETER => {
                let id = ops[1];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate param ID {id}"));
                }
                fn_params.insert(id);
            }
            OP_LABEL => {
                if !in_func {
                    return Err("OpLabel outside function".to_string());
                }
                if in_block && !block_terminated {
                    return Err(format!("unterminated basic block before OpLabel at word {i}"));
                }
                let id = ops[0];
                if id == 0 || id >= bound || !defined_ids.insert(id) {
                    return Err(format!("invalid/duplicate label ID {id}"));
                }
                if in_block {
                    is_entry_block = false;
                }
                if fn_blocks.len() >= MAX_VAL_BLOCKS {
                    return Err(format!(
                        "SPIR-V function exceeds maximum {MAX_VAL_BLOCKS} basic blocks"
                    ));
                }
                in_block = true;
                block_terminated = false;
                fn_blocks.push(SpvCfgBlock {
                    label: id,
                    insts: Vec::new(),
                    succ_labels: Vec::new(),
                });
            }
            OP_FUNCTION_END => {
                if !in_func {
                    return Err("OpFunctionEnd outside function".to_string());
                }
                if in_block && !block_terminated {
                    return Err("unterminated final basic block before OpFunctionEnd".to_string());
                }
                verify_function_dominance(&fn_blocks, &global_ids, &fn_params)?;
                in_func = false;
                in_block = false;
            }
            _ if in_func => {
                if !in_block {
                    return Err(format!("instruction op {op} inside function before OpLabel"));
                }
                if block_terminated {
                    return Err(format!(
                        "instruction op {op} at word {i} emitted after block terminator"
                    ));
                }
                if is_entry_block {
                    seen_non_var_in_entry = true;
                }
                if op == OP_CONVERT_U_TO_PTR {
                    if ops.len() < 3 {
                        return Err("OpConvertUToPtr too short".to_string());
                    }
                    let res_ty = ops[0];
                    let res_id = ops[1];
                    if res_id == 0 || res_id >= bound || !defined_ids.insert(res_id) {
                        return Err(format!("invalid/duplicate ConvertUToPtr ID {res_id}"));
                    }
                    if ptr_sc.get(&res_ty) == Some(&SC_PHYSICAL_STORAGE_BUFFER) {
                        val_is_phys_ptr.insert(res_id);
                    }
                } else if op == OP_LOAD {
                    if ops.len() < 3 {
                        return Err("OpLoad too short".to_string());
                    }
                    let res_id = ops[1];
                    let ptr_id = ops[2];
                    if res_id == 0 || res_id >= bound || !defined_ids.insert(res_id) {
                        return Err(format!("invalid/duplicate Load ID {res_id}"));
                    }
                    if val_is_phys_ptr.contains(&ptr_id)
                        && (ops.len() < 5 || (ops[3] & MEM_ACCESS_ALIGNED) == 0 || ops[4] == 0)
                    {
                        return Err(format!(
                            "PhysicalStorageBuffer OpLoad %{res_id} missing Aligned operand"
                        ));
                    }
                } else if op == OP_STORE {
                    if ops.len() < 2 {
                        return Err("OpStore too short".to_string());
                    }
                    let ptr_id = ops[0];
                    if val_is_phys_ptr.contains(&ptr_id)
                        && (ops.len() < 4 || (ops[2] & MEM_ACCESS_ALIGNED) == 0 || ops[3] == 0)
                    {
                        return Err(format!(
                            "PhysicalStorageBuffer OpStore to %{ptr_id} missing Aligned operand"
                        ));
                    }
                } else if op == OP_ATOMIC_LOAD && ops.len() >= 5 {
                    if let Some(&sem) = const_u32_vals.get(&ops[4]) {
                        if (sem & (MEM_SEM_RELEASE | MEM_SEM_ACQUIRE_RELEASE)) != 0 {
                            return Err(format!(
                                "OpAtomicLoad has illegal Release/AcquireRelease semantics 0x{sem:x}"
                            ));
                        }
                    }
                } else if op == OP_ATOMIC_STORE && ops.len() >= 4 {
                    if let Some(&sem) = const_u32_vals.get(&ops[2]) {
                        if (sem & (MEM_SEM_ACQUIRE | MEM_SEM_ACQUIRE_RELEASE)) != 0 {
                            return Err(format!(
                                "OpAtomicStore has illegal Acquire/AcquireRelease semantics 0x{sem:x}"
                            ));
                        }
                    }
                } else if op == OP_ATOMIC_COMPARE_EXCHANGE && ops.len() >= 8 {
                    if let Some(&sem_neq) = const_u32_vals.get(&ops[5]) {
                        if (sem_neq & (MEM_SEM_RELEASE | MEM_SEM_ACQUIRE_RELEASE)) != 0 {
                            return Err(format!(
                                "OpAtomicCompareExchange Unequal has illegal Release/AcquireRelease semantics 0x{sem_neq:x}"
                            ));
                        }
                    }
                }
                if is_terminator(op) {
                    block_terminated = true;
                }
                if ops.len() >= 2
                    && !matches!(
                        op,
                        OP_STORE
                            | OP_ATOMIC_STORE
                            | OP_IMAGE_WRITE
                            | OP_RAY_QUERY_INITIALIZE_KHR
                            | OP_RAY_QUERY_TERMINATE_KHR
                            | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
                            | OP_BRANCH_CONDITIONAL
                            | OP_SWITCH
                            | OP_CONTROL_BARRIER
                            | OP_MEMORY_BARRIER
                            | OP_SELECTION_MERGE
                            | OP_LOOP_MERGE
                    )
                {
                    if let Some(&bits) = int_type_bits.get(&ops[0]) {
                        val_bit_width.insert(ops[1], bits);
                    }
                }
                if let Some(cur_bb) = fn_blocks.last_mut() {
                    record_block_inst(cur_bb, op, ops, &val_bit_width);
                }
            }
            _ => {}
        }
        i += wc;
    }

    if in_func {
        return Err("unclosed OpFunction at EOF".to_string());
    }
    if !has_phys_cap {
        return Err("missing OpCapability PhysicalStorageBufferAddresses".to_string());
    }
    if !has_phys_ext {
        return Err("missing OpExtension SPV_KHR_physical_storage_buffer".to_string());
    }
    if !has_phys_mm {
        return Err("missing OpMemoryModel PhysicalStorageBuffer64 GLSL450".to_string());
    }
    for gv in &global_vars {
        if !entry_iface.contains(gv) {
            return Err(format!(
                "global OpVariable %{gv} missing from SPIR-V 1.5 OpEntryPoint interface list"
            ));
        }
        if input_vars.contains(gv) && wg_size_decorated.contains(gv) {
            return Err(format!(
                "BuiltIn WorkgroupSize must decorate a constant, not Input OpVariable %{gv}"
            ));
        }
    }
    Ok(())
}

struct SpvCfgBlock {
    label: u32,
    insts: Vec<(Option<u32>, Vec<u32>)>,
    succ_labels: Vec<u32>,
}

fn is_group_non_uniform_reduce_op(op: u16) -> bool {
    matches!(
        op,
        OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_F_ADD
            | OP_GROUP_NON_UNIFORM_I_MUL
            | OP_GROUP_NON_UNIFORM_F_MUL
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_F_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR
    )
}

fn record_block_inst(
    bb: &mut SpvCfgBlock,
    op: u16,
    ops: &[u32],
    val_bit_width: &HashMap<u32, u32>,
) {
    match op {
        OP_BRANCH => {
            if let Some(&t) = ops.first() {
                bb.succ_labels.push(t);
            }
        }
        OP_BRANCH_CONDITIONAL => {
            if ops.len() >= 3 {
                bb.insts.push((None, vec![ops[0]]));
                bb.succ_labels.push(ops[1]);
                bb.succ_labels.push(ops[2]);
            }
        }
        OP_SWITCH => {
            if ops.len() >= 2 {
                bb.insts.push((None, vec![ops[0]]));
                bb.succ_labels.push(ops[1]);
                let lit_words = if val_bit_width.get(&ops[0]).copied().unwrap_or(32) > 32 {
                    2usize
                } else {
                    1usize
                };
                let stride = lit_words + 1;
                let mut idx = 2usize;
                while idx + lit_words < ops.len() {
                    bb.succ_labels.push(ops[idx + lit_words]);
                    idx += stride;
                }
            }
        }
        OP_RETURN | OP_UNREACHABLE | OP_KILL | OP_SELECTION_MERGE | OP_LOOP_MERGE => {}
        OP_IMAGE_WRITE => {
            if ops.len() >= 3 {
                bb.insts.push((None, vec![ops[0], ops[1], ops[2]]));
            }
        }
        OP_RETURN_VALUE => {
            if let Some(&v) = ops.first() {
                bb.insts.push((None, vec![v]));
            }
        }
        OP_STORE => {
            if ops.len() >= 2 {
                bb.insts.push((None, vec![ops[0], ops[1]]));
            }
        }
        OP_ATOMIC_STORE => {
            if ops.len() >= 4 {
                bb.insts.push((None, ops[..4].to_vec()));
            }
        }
        OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER
        | OP_RAY_QUERY_INITIALIZE_KHR
        | OP_RAY_QUERY_TERMINATE_KHR
        | OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR => {
            bb.insts.push((None, ops.to_vec()));
        }
        OP_LOAD => {
            if ops.len() >= 3 {
                bb.insts.push((Some(ops[1]), vec![ops[2]]));
            }
        }
        OP_EXT_INST => {
            if ops.len() >= 4 {
                bb.insts.push((Some(ops[1]), ops[4..].to_vec()));
            }
        }
        OP_COMPOSITE_EXTRACT | OP_ARRAY_LENGTH => {
            if ops.len() >= 3 {
                bb.insts.push((Some(ops[1]), vec![ops[2]]));
            }
        }
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => {
            if ops.len() >= 4 {
                bb.insts.push((Some(ops[1]), vec![ops[2], ops[3]]));
            }
        }
        _ if is_group_non_uniform_reduce_op(op) => {
            if ops.len() >= 5 {
                let mut u = vec![ops[2]];
                u.extend_from_slice(&ops[4..]);
                bb.insts.push((Some(ops[1]), u));
            }
        }
        _ => {
            if ops.len() >= 2 {
                bb.insts.push((Some(ops[1]), ops[2..].to_vec()));
            }
        }
    }
}

fn verify_function_dominance(
    blocks: &[SpvCfgBlock],
    global_ids: &HashSet<u32>,
    fn_params: &HashSet<u32>,
) -> Result<(), String> {
    if blocks.is_empty() {
        return Ok(());
    }
    let n = blocks.len();
    if n > MAX_VAL_BLOCKS {
        return Err(format!(
            "SPIR-V function exceeds maximum {MAX_VAL_BLOCKS} basic blocks"
        ));
    }

    // Enforce edge and SSA-use caps before allocating CFG tables.
    let mut total_edges = 0usize;
    let mut total_uses = 0usize;
    for b in blocks {
        total_edges = total_edges.saturating_add(b.succ_labels.len());
        if total_edges > MAX_VAL_EDGES {
            return Err(format!(
                "SPIR-V function exceeds maximum {MAX_VAL_EDGES} CFG edges"
            ));
        }
        for (_, uses) in &b.insts {
            total_uses = total_uses.saturating_add(uses.len());
            if total_uses > MAX_VAL_USES {
                return Err(format!(
                    "SPIR-V function exceeds maximum {MAX_VAL_USES} SSA uses"
                ));
            }
        }
    }

    let label_to_idx: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, b) in blocks.iter().enumerate() {
        for &sl in &b.succ_labels {
            if let Some(&si) = label_to_idx.get(&sl) {
                if !succs[bi].contains(&si) {
                    succs[bi].push(si);
                    preds[si].push(bi);
                }
            }
        }
    }

    // Iterative DFS from entry block 0 to compute reverse postorder (RPO) without recursion.
    const UNDEF: usize = usize::MAX;
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut dfs_stack: Vec<(usize, usize)> = vec![(0usize, 0usize)];
    visited[0] = true;
    while let Some((u, next_ei)) = dfs_stack.last_mut() {
        let u_idx = *u;
        if *next_ei < succs[u_idx].len() {
            let v = succs[u_idx][*next_ei];
            *next_ei += 1;
            if !visited[v] {
                visited[v] = true;
                dfs_stack.push((v, 0));
            }
        } else {
            postorder.push(u_idx);
            dfs_stack.pop();
        }
    }

    let mut rpo = postorder;
    rpo.reverse();
    let mut rpo_num = vec![UNDEF; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_num[b] = pos;
    }

    // Cooper-Harvey-Kennedy iterative immediate-dominator tree in O(N) memory.
    let mut idom = vec![UNDEF; n];
    idom[0] = 0;

    let intersect = |mut b1: usize, mut b2: usize, idom: &[usize], rpo_num: &[usize]| -> usize {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = idom[b1];
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = idom[b2];
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom = UNDEF;
            for &p in &preds[b] {
                if rpo_num[p] == UNDEF || idom[p] == UNDEF {
                    continue;
                }
                if new_idom == UNDEF {
                    new_idom = p;
                } else {
                    new_idom = intersect(p, new_idom, &idom, &rpo_num);
                }
            }
            if new_idom != UNDEF && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    // Build dominator tree and compute iterative Euler tour [tin, tout] for O(1) dominance queries.
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in rpo.iter().skip(1) {
        let parent = idom[b];
        if parent != UNDEF && parent != b {
            dom_children[parent].push(b);
        }
    }
    let mut tin = vec![0usize; n];
    let mut tout = vec![0usize; n];
    let mut timer = 0usize;
    let mut tour_stack: Vec<(usize, usize)> = vec![(0usize, 0usize)];
    tin[0] = timer;
    timer += 1;
    while let Some((u, ci)) = tour_stack.last_mut() {
        let u_idx = *u;
        if *ci < dom_children[u_idx].len() {
            let child = dom_children[u_idx][*ci];
            *ci += 1;
            tin[child] = timer;
            timer += 1;
            tour_stack.push((child, 0));
        } else {
            tout[u_idx] = timer;
            timer += 1;
            tour_stack.pop();
        }
    }

    let mut def_pos: HashMap<u32, (usize, usize)> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, (def, _)) in b.insts.iter().enumerate() {
            if let Some(id) = *def {
                def_pos.insert(id, (bi, ii));
            }
        }
    }

    for (bi, b) in blocks.iter().enumerate() {
        if rpo_num[bi] == UNDEF {
            continue;
        }
        for (ii, (_, uses)) in b.insts.iter().enumerate() {
            for &u in uses {
                if global_ids.contains(&u) || fn_params.contains(&u) {
                    continue;
                }
                if let Some(&(db, di)) = def_pos.get(&u) {
                    let ok = if db == bi {
                        di < ii
                    } else {
                        rpo_num[db] != UNDEF && tin[db] <= tin[bi] && tout[bi] <= tout[db]
                    };
                    if !ok {
                        return Err(format!(
                            "SPIR-V SSA dominance violation: ID %{u} defined in block {db} does not dominate use in block {bi}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Run external `spirv-val --target-env vulkan1.3` when installed on PATH.
/// Returns `Ok(Some(()))` if `spirv-val` passed, `Ok(None)` if not installed, `Err` on validation failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn try_run_spirv_val(words: &[u32]) -> Result<Option<()>, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("failed to invoke spirv-val: {e}")),
    };

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&bytes)
            .map_err(|e| format!("failed to pipe SPIR-V to spirv-val: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on spirv-val: {e}"))?;
    if output.status.success() {
        Ok(Some(()))
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("spirv-val failed: {stderr}"))
    }
}
