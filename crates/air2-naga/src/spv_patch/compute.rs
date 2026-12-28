// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use air2_core::error::AirError;

use super::*;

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

pub(super) fn collect_non_explicit_array_types(words: &[u32]) -> Result<HashSet<u32>, AirError> {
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
