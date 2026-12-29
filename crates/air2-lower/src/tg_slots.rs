// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Dynamic Metal `[[threadgroup(slot)]]` reflection, element layout inference,
//! and workgroup memory budget validation shared across shader backends.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirFunction, AirInst, AirModule, AirType, AirValueKind, CastOp, FuncConstMeta, KernelArgMeta,
    TypeId, ValueId,
};
use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::{parse_air_entry, ShaderArgKind, ShaderEntryMeta, ShaderStageKind};
use air2_core::metallib::{MetallibArchive, METALLIB_FN_COMPUTE};
use air2_core::refusal::{Air2Refusal, RefusalReason};
use air2_core::unwrap_bitcode_slice;

use crate::air_util::{
    build_val_def_inst, callee_name, collect_referenced_module_values,
    is_fc_predicate_statically_false, MAX_TG_SLOTS,
};
use crate::align::compute_ptr_align4;
use crate::inline::prepare_program;
use crate::lir::{AirLowerOptions, LirTgSlot, PointerModel};
use crate::prescan::{prescan_memory_usage, MemoryUsagePrescan};

/// Resolve the 4-byte-aligned per-slot dynamic threadgroup allocation in bytes.
///
/// Guarantees a non-zero multiple of 4 that never exceeds `options.effective_max_workgroup_memory()`,
/// matching the exact size of the emitted `array<u32, N>` workgroup backing.
pub fn resolved_dyn_tg_alloc_bytes_for(
    options: &AirLowerOptions,
    shader_name: &str,
) -> Result<u32, AirError> {
    let max_wg_bytes = options.effective_max_workgroup_memory();
    if max_wg_bytes < 4 {
        return Err(Air2Refusal::new(
            RefusalReason::WorkgroupLimitExceeded,
            shader_name,
            format!(
                "max_workgroup_memory {max_wg_bytes} is too small for dynamic threadgroup allocation"
            ),
        )
        .with_capability("maxComputeSharedMemorySize")
        .into_error());
    }
    let max_aligned = max_wg_bytes & !3;
    let requested = options.dynamic_threadgroup_bytes.clamp(4, max_aligned);
    Ok(requested.div_ceil(4).saturating_mul(4).min(max_aligned))
}

/// Resolve the 4-byte-aligned per-slot dynamic threadgroup allocation in bytes.
///
/// Guarantees a non-zero multiple of 4 that never exceeds `options.effective_max_workgroup_memory()`,
/// matching the exact size of the emitted `array<u32, N>` workgroup backing.
pub fn resolved_dyn_tg_alloc_bytes(options: &AirLowerOptions) -> Result<u32, AirError> {
    resolved_dyn_tg_alloc_bytes_for(options, "")
}

fn infer_opaque_access_layout_inner(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
    arg_val_id: ValueId,
    visited_helpers: &mut BTreeSet<(usize, usize)>,
) -> Option<(u32, u32)> {
    let mut derived = BTreeSet::new();
    derived.insert(arg_val_id);
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } if derived.contains(base) => {
                        changed |= derived.insert(*result);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } if derived.contains(operand) => {
                        changed |= derived.insert(*result);
                    }
                    AirInst::Freeze { result, val, .. } if derived.contains(val) => {
                        changed |= derived.insert(*result);
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } if derived.contains(true_val) || derived.contains(false_val) => {
                        changed |= derived.insert(*result);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } if incoming.iter().any(|(v, _)| derived.contains(v)) => {
                        changed |= derived.insert(*result);
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut best: Option<(u32, u32)> = None;
    let update_best = |best: &mut Option<(u32, u32)>, sz: u32, align: u32| {
        if sz == 0 {
            return;
        }
        let cand = (sz, align.max(1));
        *best = Some(match *best {
            Some(prev) if prev.0 > cand.0 => prev,
            Some(prev) if prev.0 == cand.0 => (prev.0, prev.1.max(cand.1)),
            _ => cand,
        });
    };
    let consider_ty = |best: &mut Option<(u32, u32)>, ty: TypeId| {
        if let Ok((sz, align)) = air.type_layout(ty, 0) {
            update_best(best, sz, align);
        }
    };

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Gep {
                    base,
                    source_elem_ty: Some(sty),
                    ..
                } if derived.contains(base) => consider_ty(&mut best, *sty),
                AirInst::Load { ptr, ty, .. } | AirInst::AtomicLoad { ptr, ty, .. }
                    if derived.contains(ptr) =>
                {
                    consider_ty(&mut best, *ty)
                }
                AirInst::Store { ptr, val, .. } | AirInst::AtomicStore { ptr, val, .. }
                    if derived.contains(ptr) =>
                {
                    if let Ok(v) = air.resolve_value(func, *val) {
                        consider_ty(&mut best, v.ty);
                    }
                }
                AirInst::AtomicRmw { ptr, ty, .. } if derived.contains(ptr) => {
                    consider_ty(&mut best, *ty)
                }
                AirInst::Call {
                    ty, callee, args, ..
                } => {
                    if let Some(cname) = callee_name(air, func, *callee) {
                        if cname.starts_with("air.atomic.")
                            && args.first().is_some_and(|p| derived.contains(p))
                        {
                            if cname.contains(".store.") {
                                if let Some(&v_id) = args.get(1) {
                                    if let Ok(v) = air.resolve_value(func, v_id) {
                                        consider_ty(&mut best, v.ty);
                                    }
                                }
                            } else if cname.contains(".cmpxchg.") {
                                if let Some(&v_id) = args.get(2) {
                                    if let Ok(v) = air.resolve_value(func, v_id) {
                                        consider_ty(&mut best, v.ty);
                                    }
                                }
                            } else {
                                consider_ty(&mut best, *ty);
                            }
                        } else if cname.starts_with("air.simdgroup_matrix_8x8_load")
                            && args.first().is_some_and(|p| derived.contains(p))
                        {
                            if let Ok(AirType::Vector { elem, .. }) = air.get_type(*ty) {
                                consider_ty(&mut best, *elem);
                            }
                        } else if cname.starts_with("air.simdgroup_matrix_8x8_store")
                            && args.get(1).is_some_and(|p| derived.contains(p))
                        {
                            if let Some(&v_id) = args.first() {
                                if let Ok(v) = air.resolve_value(func, v_id) {
                                    if let Ok(AirType::Vector { elem, .. }) = air.get_type(v.ty) {
                                        consider_ty(&mut best, *elem);
                                    }
                                }
                            }
                        }
                    }
                    if let Ok(cv) = air.resolve_value(func, *callee) {
                        if let AirValueKind::Function(fi) = cv.kind {
                            if let Some(hf) = helpers.get(&fi) {
                                for (pi, &a_id) in args.iter().enumerate() {
                                    if derived.contains(&a_id)
                                        && pi < hf.param_tys.len()
                                        && visited_helpers.insert((fi, pi))
                                    {
                                        if let Some((sz, al)) = infer_opaque_access_layout_inner(
                                            air,
                                            hf,
                                            helpers,
                                            hf.arg_value_base + pi,
                                            visited_helpers,
                                        ) {
                                            update_best(&mut best, sz, al);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    best
}

/// Infer element byte size and alignment for a dynamic `[[threadgroup(slot)]]` pointer parameter.
///
/// Priority order:
/// 1. Explicit Apple AIR `"air.arg_type_size"` / `"air.arg_type_align_size"` metadata.
/// 2. Typed pointer pointee layout (`AirType::Pointer { pointee: Some(..) }`).
/// 3. Opaque-pointer derived access walk across GEPs, loads, stores, atomics,
///    `air.atomic.*`, `air.simdgroup_matrix_8x8_*`, `select`/`phi`, and outlined helpers.
/// 4. Fallback `(meta.buffer_size.unwrap_or(0), 1)`.
pub fn infer_tg_slot_elem_layout(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
    param_idx: usize,
    arg_val_id: ValueId,
    meta: &KernelArgMeta,
) -> (u32, u32) {
    let (inferred_size, inferred_align) = if let Some(sz) = meta.arg_type_size.filter(|&s| s > 0) {
        (sz, meta.arg_type_align.unwrap_or(1).max(1))
    } else if let Some(&param_ty) = func.param_tys.get(param_idx) {
        if let Ok(AirType::Pointer {
            pointee: Some(pty), ..
        }) = air.get_type(param_ty)
        {
            if let Ok((sz, align)) = air.type_layout(*pty, 0) {
                if sz > 0 {
                    (sz, align.max(1))
                } else {
                    let mut visited = BTreeSet::new();
                    infer_opaque_access_layout_inner(air, func, helpers, arg_val_id, &mut visited)
                        .unwrap_or((meta.buffer_size.unwrap_or(0), 1))
                }
            } else {
                let mut visited = BTreeSet::new();
                infer_opaque_access_layout_inner(air, func, helpers, arg_val_id, &mut visited)
                    .unwrap_or((meta.buffer_size.unwrap_or(0), 1))
            }
        } else {
            let mut visited = BTreeSet::new();
            infer_opaque_access_layout_inner(air, func, helpers, arg_val_id, &mut visited)
                .unwrap_or((meta.buffer_size.unwrap_or(0), 1))
        }
    } else {
        let mut visited = BTreeSet::new();
        infer_opaque_access_layout_inner(air, func, helpers, arg_val_id, &mut visited)
            .unwrap_or((meta.buffer_size.unwrap_or(0), 1))
    };
    let final_align = meta.arg_type_align.unwrap_or(inferred_align).max(1);
    (inferred_size, final_align)
}

/// Discover canonical dynamic Metal `[[threadgroup(slot)]]` pointer parameters in declaration
/// order from a prepared AIR function, its outlined helpers, and its pre-scanned memory usage.
///
/// Validates parameter address-space agreement, slot range (`< MAX_TG_SLOTS`), duplicate active
/// slots, and cumulative static + dynamic workgroup memory against
/// `options.effective_max_workgroup_memory()`.
pub fn inspect_dynamic_tg_slots(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
    entry_meta: &ShaderEntryMeta,
    fc_map: &BTreeMap<ValueId, FuncConstMeta>,
    options: &AirLowerOptions,
    mem_usage: &MemoryUsagePrescan,
) -> Result<Vec<LirTgSlot>, AirError> {
    let max_wg_bytes = options.effective_max_workgroup_memory();
    let mut total_wg_bytes: u32 = 0;
    let referenced = collect_referenced_module_values(air, func, helpers);
    for gv in &air.globals {
        if gv.addr_space == 3
            && referenced.contains(&gv.value_id)
            && !fc_map.contains_key(&gv.value_id)
        {
            let (sz, _) = air.type_layout(gv.value_ty, 0)?;
            let emitted_bytes = sz
                .div_ceil(4)
                .max(1)
                .checked_mul(4)
                .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
            total_wg_bytes = total_wg_bytes
                .checked_add(emitted_bytes)
                .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        }
    }
    if total_wg_bytes > max_wg_bytes {
        return Err(Air2Refusal::new(
            RefusalReason::WorkgroupLimitExceeded,
            &func.name,
            format!("total workgroup memory {total_wg_bytes} exceeds {max_wg_bytes} bytes"),
        )
        .with_capability("maxComputeSharedMemorySize")
        .into_error());
    }

    let mut seen_slots = BTreeSet::new();
    let mut slots = Vec::new();
    for (i, arg_kind) in entry_meta.args.iter().enumerate() {
        let ShaderArgKind::Buffer(meta) = arg_kind else {
            continue;
        };
        if let Some(&pty) = func.param_tys.get(i) {
            if let Ok(AirType::Pointer { addr_space, .. }) = air.get_type(pty) {
                if (meta.addr_space == 3) != (*addr_space == 3) {
                    return Err(AirError::Lower(format!(
                        "buffer parameter {} address space metadata ({}) disagrees with pointer addrspace({})",
                        i, meta.addr_space, addr_space
                    )));
                }
            } else if meta.addr_space == 3 {
                return Err(AirError::Lower(format!(
                    "dynamic threadgroup parameter {} is not a pointer type",
                    i
                )));
            }
        }
        if meta.addr_space != 3 {
            continue;
        }
        let arg_val_id = func.arg_value_base + i;
        if let Some(pred_gv) = meta.fc_predicate_global {
            if is_fc_predicate_statically_false(
                fc_map,
                &options.function_constants,
                options.emit_overrides_for_unspecified,
                pred_gv,
            ) {
                continue;
            }
        }
        if !mem_usage.accessed.contains(&arg_val_id) {
            continue;
        }
        if (meta.slot as usize) >= MAX_TG_SLOTS {
            return Err(AirError::Lower(format!(
                "dynamic threadgroup slot {} exceeds maximum {}",
                meta.slot,
                MAX_TG_SLOTS - 1
            )));
        }
        if !seen_slots.insert(meta.slot) {
            return Err(AirError::Lower(format!(
                "duplicate dynamic threadgroup slot {}",
                meta.slot
            )));
        }
        let alloc_bytes = resolved_dyn_tg_alloc_bytes_for(options, &func.name)?;
        total_wg_bytes = total_wg_bytes
            .checked_add(alloc_bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        if total_wg_bytes > max_wg_bytes {
            return Err(Air2Refusal::new(
                RefusalReason::WorkgroupLimitExceeded,
                &func.name,
                format!("total workgroup memory {total_wg_bytes} exceeds {max_wg_bytes} bytes"),
            )
            .with_capability("maxComputeSharedMemorySize")
            .into_error());
        }
        let (elem_size, elem_align) =
            infer_tg_slot_elem_layout(air, func, helpers, i, arg_val_id, meta);
        let atomic =
            mem_usage.atomic.contains(&arg_val_id) || mem_usage.has_unknown_atomic_provenance;
        slots.push(LirTgSlot {
            slot: meta.slot,
            elem_size,
            elem_align,
            alloc_bytes,
            atomic,
        });
    }
    Ok(slots)
}

/// Discover dynamic Metal `[[threadgroup(slot)]]` parameters directly from a parsed [`AirModule`].
pub fn inspect_air_dynamic_tg_slots(
    air: &AirModule,
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &AirLowerOptions,
) -> Result<Vec<LirTgSlot>, AirError> {
    let entry_meta = parse_air_entry(air, shader_name, stage_hint)?;
    let raw_func = &air.functions[entry_meta.fn_idx];
    if raw_func.is_proto || raw_func.blocks.is_empty() {
        return Err(AirError::Lower(format!(
            "{} shader '{shader_name}' has no body",
            entry_meta.stage.as_str()
        )));
    }
    let prepared = prepare_program(air, entry_meta.fn_idx)?;
    let fc_map = air.parse_function_constants()?;
    let val_def_inst = build_val_def_inst(&prepared.entry);
    let empty_hints = HashMap::new();
    let (ptr_align4, ptr_misaligned4) =
        compute_ptr_align4(air, &prepared.entry, &val_def_inst, false, &empty_hints);
    let mem_usage = prescan_memory_usage(
        air,
        &prepared.entry,
        &prepared.helpers,
        &ptr_align4,
        &ptr_misaligned4,
    );
    inspect_dynamic_tg_slots(
        air,
        &prepared.entry,
        &prepared.helpers,
        &entry_meta,
        &fc_map,
        options,
        &mem_usage,
    )
}

/// Discover dynamic Metal `[[threadgroup(slot)]]` parameters directly from raw `.metallib`
/// or Apple AIR bitcode bytes without running any backend code generator.
pub fn inspect_input_dynamic_tg_slots(
    input: &[u8],
    is_metallib: bool,
    shader_name: &str,
    caps: &TargetCaps,
) -> Result<Vec<LirTgSlot>, AirError> {
    caps.validate()?;
    let opts = AirLowerOptions::from_caps(caps, PointerModel::Bindful);
    if !is_metallib {
        let raw = unwrap_bitcode_slice(input)?;
        let air = air2_core::bitcode::parse_bitcode(raw)?;
        return inspect_air_dynamic_tg_slots(&air, shader_name, None, &opts);
    }
    let archive = MetallibArchive::parse(input)?;
    let found = archive
        .functions
        .iter()
        .copied()
        .find(|f| f.name == shader_name && f.fn_type == METALLIB_FN_COMPUTE)
        .or_else(|| archive.find_function(shader_name))
        .ok_or_else(|| {
            AirError::Metallib(format!("shader '{shader_name}' not found in metallib"))
        })?;
    let hint = ShaderStageKind::from_fn_type(found.fn_type);
    let raw = unwrap_bitcode_slice(found.bitcode)?;
    let mut air = air2_core::bitcode::parse_bitcode(raw)?;
    air2_core::link::link_visible_functions(&mut air, &archive)?;
    inspect_air_dynamic_tg_slots(&air, shader_name, hint, &opts)
}
