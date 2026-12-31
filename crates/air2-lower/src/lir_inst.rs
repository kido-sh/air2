// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Instruction, pointer-provenance, and structured-CFG lowering into canonical LIR.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirValueKind, BlockId, CastOp, TypeId,
    UnOp, ValueId,
};
use air2_core::cfg::{CfgInfo, StructuredNode};
use air2_core::error::AirError;
use air2_core::refusal::{is_tile_or_imageblock_intrinsic, Air2Refusal, RefusalReason};
use air2_core::graphics_ir::ShaderStageKind;

use crate::air_util::{callee_name, const_u32, sanitize_ident, MAX_RECURSION_DEPTH};
use crate::align::try_const_gep_byte_offset;
use crate::lir::{
    LirAtomicOrder, LirAtomicSem, LirBarrierFlags, LirBarrierScope, LirBlock, LirConst, LirFunc,
    LirInst, LirParam, LirParamKind, LirPtr, LirType, LirUnOp, LirValId, LocalId, PointerModel,
    PtrAccess, PtrRoot, PtrSpace,
};

fn decode_llvm_atomic_sem(ordering: u8) -> LirAtomicSem {
    let order = match ordering {
        0..=2 => LirAtomicOrder::Relaxed,
        3 => LirAtomicOrder::Acquire,
        4 => LirAtomicOrder::Release,
        _ => LirAtomicOrder::AcqRel,
    };
    LirAtomicSem {
        order,
        mem_flags: 0,
    }
}
use crate::lir_lower::{LirLowerState, PtrMetaMap, TrackedPtrMeta};
use crate::lir_ray::{try_lower_ray_call, try_lower_ray_extract, RayLowerState};
use crate::lir_types::{map_binop, map_cast, map_cmp, parse_subgroup_op};

fn propagate_func_ptr_meta(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    seed: &PtrMetaMap,
) -> Result<(PtrMetaMap, HashMap<ValueId, LocalId>, u32, u32), AirError> {
    let mut meta = seed.clone();
    let mut agg_meta: HashMap<(ValueId, Vec<u32>), TrackedPtrMeta> = HashMap::new();
    let mut poisoned: BTreeSet<ValueId> = BTreeSet::new();
    let mut trackable_ptr_defs: BTreeSet<ValueId> = BTreeSet::new();
    let mut alloca_locals = HashMap::new();
    let mut next_local = 0u32;
    let mut ray_query_count = 0u32;
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Alloca { result, .. } => {
                    let lid = LocalId(next_local);
                    next_local += 1;
                    alloca_locals.insert(*result, lid);
                    trackable_ptr_defs.insert(*result);
                    meta.insert(
                        *result,
                        TrackedPtrMeta {
                            space: PtrSpace::Local,
                            root: PtrRoot::Local(lid),
                            access: PtrAccess::ReadWrite,
                            const_offset: Some(0),
                        },
                    );
                }
                AirInst::Gep { result, .. } => {
                    trackable_ptr_defs.insert(*result);
                }
                AirInst::Cast {
                    result,
                    op: CastOp::BitCast | CastOp::AddrSpaceCast,
                    ..
                } => {
                    trackable_ptr_defs.insert(*result);
                }
                AirInst::Freeze { result, ty, .. }
                | AirInst::Select { result, ty, .. }
                | AirInst::Phi { result, ty, .. }
                | AirInst::ExtractValue { result, ty, .. }
                    if matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                {
                    trackable_ptr_defs.insert(*result);
                }
                AirInst::Call {
                    result: Some(res),
                    callee,
                    ..
                } if callee_name(state.air, func, *callee).is_some_and(|n| {
                    n.starts_with("air.allocate_intersection_query")
                }) =>
                {
                    let lid = LocalId(next_local);
                    next_local += 1;
                    ray_query_count += 1;
                    trackable_ptr_defs.insert(*res);
                    meta.insert(
                        *res,
                        TrackedPtrMeta {
                            space: PtrSpace::RayQuery,
                            root: PtrRoot::Local(lid),
                            access: PtrAccess::ReadWrite,
                            const_offset: Some(0),
                        },
                    );
                }
                AirInst::Call {
                    result: Some(res),
                    callee,
                    ..
                } if callee_name(state.air, func, *callee).is_some_and(|n| {
                    n == "air.get_read_sampler"
                        || n.starts_with("air.get_read_sampler.")
                        || n.starts_with("air.get_null_texture_")
                        || n.starts_with("air.get_null_depth_")
                        || n == "air.get_null_intersection_function_table"
                }) =>
                {
                    trackable_ptr_defs.insert(*res);
                    meta.insert(
                        *res,
                        TrackedPtrMeta {
                            space: PtrSpace::Null,
                            root: PtrRoot::Null,
                            access: PtrAccess::ReadOnly,
                            const_offset: Some(0),
                        },
                    );
                }
                _ => {
                    if let Some(res) = inst.result_id() {
                        if state
                            .air
                            .resolve_value(func, res)
                            .ok()
                            .is_some_and(|v| {
                                matches!(state.air.get_type(v.ty), Ok(AirType::Pointer { .. }))
                            })
                        {
                            poisoned.insert(res);
                        }
                    }
                }
            }
        }
    }

    let mut converged = false;
    for _ in 0..64 {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::InsertValue {
                        result,
                        agg,
                        elem,
                        indices,
                        ..
                    } => {
                        let inherited: Vec<(Vec<u32>, TrackedPtrMeta)> = agg_meta
                            .iter()
                            .filter_map(|((vid, path), &m)| {
                                (*vid == *agg && !path.starts_with(indices.as_slice()))
                                    .then_some((path.clone(), m))
                            })
                            .collect();
                        for (p, m) in inherited {
                            if agg_meta.insert((*result, p), m) != Some(m) {
                                changed = true;
                            }
                        }
                        if let Some(m) = resolve_ptr_val_meta(state, func, *elem, &meta) {
                            if agg_meta.insert((*result, indices.clone()), m) != Some(m) {
                                changed = true;
                            }
                        }
                        let sub_elems: Vec<(Vec<u32>, TrackedPtrMeta)> = agg_meta
                            .iter()
                            .filter_map(|((vid, path), &m)| {
                                if *vid == *elem {
                                    let mut full = indices.clone();
                                    full.extend_from_slice(path);
                                    Some((full, m))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        for (p, m) in sub_elems {
                            if agg_meta.insert((*result, p), m) != Some(m) {
                                changed = true;
                            }
                        }
                        continue;
                    }
                    AirInst::ExtractValue {
                        result,
                        agg,
                        indices,
                        ty,
                    } if !matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let sub: Vec<(Vec<u32>, TrackedPtrMeta)> = agg_meta
                            .iter()
                            .filter_map(|((vid, path), &m)| {
                                if *vid == *agg && path.starts_with(indices.as_slice()) {
                                    Some((path[indices.len()..].to_vec(), m))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        for (p, m) in sub {
                            if agg_meta.insert((*result, p), m) != Some(m) {
                                changed = true;
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
                let Some(res) = inst.result_id() else {
                    continue;
                };
                if poisoned.contains(&res) {
                    continue;
                }
                let next: Option<Result<TrackedPtrMeta, ()>> = match inst {
                    AirInst::ExtractValue {
                        agg, indices, ty, ..
                    } if matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        agg_meta.get(&(*agg, indices.clone())).copied().map(Ok)
                    }
                    AirInst::Gep {
                        base,
                        source_elem_ty,
                        indices,
                        ..
                    } => {
                        if poisoned.contains(base) {
                            Some(Err(()))
                        } else if let Some(mut m) = resolve_ptr_val_meta(state, func, *base, &meta) {
                            m.const_offset = m.const_offset.and_then(|base_off| {
                                let delta = try_const_gep_byte_offset(
                                    state.air,
                                    func,
                                    *base,
                                    *source_elem_ty,
                                    indices,
                                )?;
                                base_off.checked_add(delta)
                            });
                            Some(Ok(m))
                        } else {
                            None
                        }
                    }
                    AirInst::Cast {
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        if poisoned.contains(operand) {
                            Some(Err(()))
                        } else {
                            meta.get(operand).copied().map(Ok)
                        }
                    }
                    AirInst::Freeze { ty, val, .. }
                        if matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        if poisoned.contains(val) {
                            Some(Err(()))
                        } else {
                            meta.get(val).copied().map(Ok)
                        }
                    }
                    AirInst::Select {
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let t_untrack = poisoned.contains(true_val)
                            || (!meta.contains_key(true_val) && !trackable_ptr_defs.contains(true_val));
                        let f_untrack = poisoned.contains(false_val)
                            || (!meta.contains_key(false_val) && !trackable_ptr_defs.contains(false_val));
                        if t_untrack || f_untrack {
                            Some(Err(()))
                        } else {
                            match (meta.get(true_val).copied(), meta.get(false_val).copied()) {
                                (Some(a), Some(b)) => match state.merge_tracked_ptrs(a, b) {
                                    Some(m) => Some(Ok(m)),
                                    None => Some(Err(())),
                                },
                                _ => None,
                            }
                        }
                    }
                    AirInst::Phi { ty, incoming, .. }
                        if matches!(state.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        if incoming.is_empty() {
                            Some(Err(()))
                        } else {
                            let mut acc: Option<TrackedPtrMeta> = None;
                            let mut has_unvisited_trackable = false;
                            let mut is_poison = false;
                            for &(v, _) in incoming {
                                if v == res {
                                    continue;
                                }
                                if poisoned.contains(&v) {
                                    is_poison = true;
                                    break;
                                }
                                if let Some(m) = meta.get(&v).copied() {
                                    acc = Some(match acc {
                                        None => m,
                                        Some(prev) => match state.merge_tracked_ptrs(prev, m) {
                                            Some(merged) => merged,
                                            None => {
                                                is_poison = true;
                                                break;
                                            }
                                        },
                                    });
                                } else if trackable_ptr_defs.contains(&v) {
                                    has_unvisited_trackable = true;
                                } else {
                                    is_poison = true;
                                    break;
                                }
                            }
                            if is_poison {
                                Some(Err(()))
                            } else if let Some(mut m) = acc {
                                if has_unvisited_trackable {
                                    m.const_offset = None;
                                }
                                Some(Ok(m))
                            } else {
                                None
                            }
                        }
                    }
                    _ => None,
                };
                match next {
                    Some(Ok(m)) => {
                        if meta.get(&res).copied() != Some(m) {
                            meta.insert(res, m);
                            changed = true;
                        }
                    }
                    Some(Err(())) => {
                        meta.remove(&res);
                        if poisoned.insert(res) {
                            changed = true;
                        }
                    }
                    None => {}
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(AirError::Unsupported(
            "pointer provenance fixpoint did not converge in canonical LIR".to_string(),
        ));
    }
    Ok((meta, alloca_locals, next_local, ray_query_count))
}

fn resolve_ptr_val_meta(
    state: &LirLowerState<'_>,
    func: &AirFunction,
    val_id: ValueId,
    ptr_meta: &PtrMetaMap,
) -> Option<TrackedPtrMeta> {
    if let Some(&m) = ptr_meta.get(&val_id) {
        return Some(m);
    }
    let v = state.air.resolve_value(func, val_id).ok()?;
    if let AirValueKind::Const(c) = &v.kind {
        return resolve_const_ptr_meta(state, func, c, ptr_meta, 0);
    }
    None
}

fn resolve_const_ptr_meta(
    state: &LirLowerState<'_>,
    func: &AirFunction,
    c: &AirConst,
    ptr_meta: &PtrMetaMap,
    depth: u32,
) -> Option<TrackedPtrMeta> {
    if depth > MAX_RECURSION_DEPTH {
        return None;
    }
    match c {
        AirConst::Null => Some(TrackedPtrMeta {
            space: PtrSpace::Null,
            root: PtrRoot::Null,
            access: PtrAccess::ReadOnly,
            const_offset: Some(0),
        }),
        AirConst::ConstCast {
            op: CastOp::BitCast | CastOp::AddrSpaceCast,
            val,
        } => {
            if let Some(&m) = ptr_meta.get(val) {
                return Some(m);
            }
            let v = state.air.resolve_value(func, *val).ok()?;
            if let AirValueKind::Const(inner) = &v.kind {
                resolve_const_ptr_meta(state, func, inner, ptr_meta, depth + 1)
            } else {
                None
            }
        }
        AirConst::ConstGep {
            source_elem_ty,
            base,
            indices,
        } => {
            let mut m = if let Some(&bm) = ptr_meta.get(base) {
                bm
            } else {
                let v = state.air.resolve_value(func, *base).ok()?;
                if let AirValueKind::Const(inner) = &v.kind {
                    resolve_const_ptr_meta(state, func, inner, ptr_meta, depth + 1)?
                } else {
                    return None;
                }
            };
            let delta = try_const_gep_byte_offset(state.air, func, *base, *source_elem_ty, indices)?;
            m.const_offset = m.const_offset.and_then(|o| o.checked_add(delta));
            Some(m)
        }
        _ => None,
    }
}

pub(crate) fn build_lir_ptr(
    state: &LirLowerState<'_>,
    func: &AirFunction,
    ptr: ValueId,
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    writable: bool,
) -> Result<LirPtr, AirError> {
    let align_mul = if ptr_align4.contains(&ptr) { 4 } else { 1 };
    if let Some(&tracked) = ptr_meta.get(&ptr) {
        return Ok(LirPtr {
            val: LirValId(ptr as u32),
            space: tracked.space,
            root: tracked.root,
            const_offset: tracked.const_offset,
            align_mul,
            align_off: 0,
            access: tracked.access,
        });
    }
    if let Ok(v) = state.air.resolve_value(func, ptr) {
        if let AirValueKind::Const(c) = &v.kind {
            if let Some(resolved) = resolve_const_ptr_meta(state, func, c, ptr_meta, 0) {
                return Ok(LirPtr {
                    val: LirValId(ptr as u32),
                    space: resolved.space,
                    root: resolved.root,
                    const_offset: resolved.const_offset,
                    align_mul: if resolved.const_offset.is_some_and(|o| (o & 3) == 0) {
                        align_mul.max(4)
                    } else {
                        align_mul
                    },
                    align_off: 0,
                    access: resolved.access,
                });
            }
        }
    }
    if state.pointer_model == PointerModel::Bindful {
        return Err(AirError::Unsupported(format!(
            "unresolved pointer provenance for value %{ptr} in Bindful pointer model"
        )));
    }
    let space = state
        .air
        .resolve_value(func, ptr)
        .ok()
        .and_then(|v| match state.air.get_type(v.ty).ok()? {
            AirType::Pointer { addr_space, .. } => Some(match *addr_space {
                1 => PtrSpace::Device,
                2 => PtrSpace::Constant,
                3 => PtrSpace::Workgroup,
                _ => PtrSpace::Local,
            }),
            _ => None,
        })
        .ok_or_else(|| {
            AirError::Unsupported(format!(
                "pointer value %{ptr} has unresolved address space in canonical LIR"
            ))
        })?;
    if !matches!(space, PtrSpace::Device | PtrSpace::Constant) {
        return Err(AirError::Unsupported(format!(
            "unresolved non-global pointer %{ptr} in space {space:?}"
        )));
    }
    let access = if writable {
        PtrAccess::ReadWrite
    } else {
        PtrAccess::ReadOnly
    };
    Ok(LirPtr {
        val: LirValId(ptr as u32),
        space,
        root: PtrRoot::Flat,
        const_offset: None,
        align_mul,
        align_off: 0,
        access,
    })
}

fn resolve_gep_source_elem_ty(
    air: &AirModule,
    func: &AirFunction,
    base: ValueId,
    source_elem_ty: Option<TypeId>,
) -> Result<TypeId, AirError> {
    if let Some(sty) = source_elem_ty {
        return Ok(sty);
    }
    if let Ok(v) = air.resolve_value(func, base) {
        if let Ok(AirType::Pointer {
            pointee: Some(pty), ..
        }) = air.get_type(v.ty)
        {
            return Ok(*pty);
        }
    }
    Err(AirError::Unsupported(
        "opaque GEP missing source_elem_ty in canonical LIR".to_string(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_block_insts(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    bi: BlockId,
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    alloca_locals: &HashMap<ValueId, LocalId>,
    fn_index_map: &HashMap<usize, usize>,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    ray: &mut RayLowerState,
    next_synth_block: &mut BlockId,
) -> Result<LirBlock, AirError> {
    let mut insts = Vec::new();
    for inst in &func.blocks[bi].insts {
        let lowered = match inst {
            AirInst::Alloca {
                result,
                alloc_ty,
                count,
                ..
            } => {
                state.record_operand_const(func, *count, fn_consts)?;
                let count_id = LirValId(*count as u32);
                let cnt_u64 = match fn_consts.get(&count_id) {
                    Some((_, LirConst::Int { value, .. })) => *value,
                    Some((_, LirConst::Null)) => 0,
                    _ => {
                        return Err(AirError::Unsupported(
                            "dynamic-size alloca is unsupported".to_string(),
                        ));
                    }
                };
                if cnt_u64 > u64::from(u32::MAX) {
                    return Err(AirError::Unsupported(
                        "alloca element count exceeds u32".to_string(),
                    ));
                }
                LirInst::Alloca {
                    result: LirValId(*result as u32),
                    local: alloca_locals.get(result).copied().unwrap_or(LocalId(0)),
                    elem_ty: state.lower_type(*alloc_ty)?,
                    count: count_id,
                }
            }
            AirInst::BinOp {
                result,
                ty,
                op,
                lhs,
                rhs,
            } => {
                state.record_operand_const(func, *lhs, fn_consts)?;
                state.record_operand_const(func, *rhs, fn_consts)?;
                LirInst::BinOp {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    op: map_binop(*op),
                    lhs: LirValId(*lhs as u32),
                    rhs: LirValId(*rhs as u32),
                }
            }
            AirInst::UnOp {
                result,
                ty,
                op,
                operand,
            } => {
                state.record_operand_const(func, *operand, fn_consts)?;
                let lop = match op {
                    UnOp::FNeg => LirUnOp::FNeg,
                };
                LirInst::UnOp {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    op: lop,
                    operand: LirValId(*operand as u32),
                }
            }
            AirInst::Cast {
                result,
                ty,
                op,
                operand,
            } => {
                state.record_operand_const(func, *operand, fn_consts)?;
                LirInst::Cast {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    op: map_cast(*op),
                    operand: LirValId(*operand as u32),
                }
            }
            AirInst::Cmp {
                result,
                pred,
                lhs,
                rhs,
                ..
            } => {
                state.record_operand_const(func, *lhs, fn_consts)?;
                state.record_operand_const(func, *rhs, fn_consts)?;
                LirInst::Cmp {
                    result: LirValId(*result as u32),
                    pred: map_cmp(*pred),
                    lhs: LirValId(*lhs as u32),
                    rhs: LirValId(*rhs as u32),
                }
            }
            AirInst::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                state.record_operand_const(func, *cond, fn_consts)?;
                state.record_operand_const(func, *true_val, fn_consts)?;
                state.record_operand_const(func, *false_val, fn_consts)?;
                LirInst::Select {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    cond: LirValId(*cond as u32),
                    true_val: LirValId(*true_val as u32),
                    false_val: LirValId(*false_val as u32),
                }
            }
            AirInst::Load {
                result,
                ty,
                ptr,
                align,
            } => {
                let lptr = build_lir_ptr(state, func, *ptr, ptr_align4, ptr_meta, false)?;
                let lty = state.lower_type(*ty)?;
                if let (PtrSpace::FuncConst, PtrRoot::FuncConst(spec_id)) = (lptr.space, lptr.root)
                {
                    LirInst::ReadFuncConst {
                        result: LirValId(*result as u32),
                        ty: lty,
                        spec_id,
                    }
                } else {
                    LirInst::Load {
                        result: LirValId(*result as u32),
                        ty: lty,
                        ptr: lptr,
                        align: *align,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    }
                }
            }
            AirInst::AtomicLoad {
                result,
                ty,
                ptr,
                align,
                ordering,
            } => {
                if !state.has_int64 && matches!(state.air.get_type(*ty)?, AirType::Int(64)) {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingInt64,
                        &func.name,
                        "64-bit atomic load requires shaderInt64 / VK_KHR_shader_atomic_int64",
                    )
                    .with_capability("VK_KHR_shader_atomic_int64")
                    .into_error());
                }
                LirInst::Load {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    ptr: build_lir_ptr(state, func, *ptr, ptr_align4, ptr_meta, false)?,
                    align: *align,
                    atomic: true,
                    atomic_sem: decode_llvm_atomic_sem(*ordering),
                }
            }
            AirInst::Store { ptr, val, align } => {
                state.record_operand_const(func, *val, fn_consts)?;
                LirInst::Store {
                    ptr: build_lir_ptr(state, func, *ptr, ptr_align4, ptr_meta, true)?,
                    val: LirValId(*val as u32),
                    align: *align,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                }
            }
            AirInst::AtomicStore {
                ptr,
                val,
                align,
                ordering,
            } => {
                let val_ty = state.air.resolve_value(func, *val)?.ty;
                if !state.has_int64 && matches!(state.air.get_type(val_ty)?, AirType::Int(64)) {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingInt64,
                        &func.name,
                        "64-bit atomic store requires shaderInt64 / VK_KHR_shader_atomic_int64",
                    )
                    .with_capability("VK_KHR_shader_atomic_int64")
                    .into_error());
                }
                state.record_operand_const(func, *val, fn_consts)?;
                LirInst::Store {
                    ptr: build_lir_ptr(state, func, *ptr, ptr_align4, ptr_meta, true)?,
                    val: LirValId(*val as u32),
                    align: *align,
                    atomic: true,
                    atomic_sem: decode_llvm_atomic_sem(*ordering),
                }
            }
            AirInst::AtomicRmw {
                result,
                ty,
                op,
                ptr,
                val,
                ordering,
            } => {
                if !state.has_int64 && matches!(state.air.get_type(*ty)?, AirType::Int(64)) {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingInt64,
                        &func.name,
                        "64-bit atomic RMW requires shaderInt64 / VK_KHR_shader_atomic_int64",
                    )
                    .with_capability("VK_KHR_shader_atomic_int64")
                    .into_error());
                }
                state.record_operand_const(func, *val, fn_consts)?;
                LirInst::AtomicRmw {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    op: *op,
                    ptr: build_lir_ptr(state, func, *ptr, ptr_align4, ptr_meta, true)?,
                    val: LirValId(*val as u32),
                    sem: decode_llvm_atomic_sem(*ordering),
                }
            }
            AirInst::Fence => LirInst::Fence,
            AirInst::Gep {
                result,
                base,
                source_elem_ty,
                indices,
                ..
            } => {
                for &idx in indices {
                    state.record_operand_const(func, idx, fn_consts)?;
                }
                let sty = resolve_gep_source_elem_ty(state.air, func, *base, *source_elem_ty)?;
                let (source_elem_size, _) = state.air.type_layout(sty, 0)?;
                LirInst::Gep {
                    result: LirValId(*result as u32),
                    base: build_lir_ptr(state, func, *base, ptr_align4, ptr_meta, false)?,
                    source_elem_ty: state.lower_type(sty)?,
                    source_elem_size,
                    indices: indices.iter().map(|&i| LirValId(i as u32)).collect(),
                }
            }
            AirInst::ExtractElement {
                result,
                ty,
                vec,
                index,
            } => {
                state.record_operand_const(func, *vec, fn_consts)?;
                state.record_operand_const(func, *index, fn_consts)?;
                LirInst::ExtractElement {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    vec: LirValId(*vec as u32),
                    index: LirValId(*index as u32),
                }
            }
            AirInst::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                state.record_operand_const(func, *vec, fn_consts)?;
                state.record_operand_const(func, *elem, fn_consts)?;
                state.record_operand_const(func, *index, fn_consts)?;
                LirInst::InsertElement {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    vec: LirValId(*vec as u32),
                    elem: LirValId(*elem as u32),
                    index: LirValId(*index as u32),
                }
            }
            AirInst::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                state.record_operand_const(func, *v1, fn_consts)?;
                state.record_operand_const(func, *v2, fn_consts)?;
                state.record_operand_const(func, *mask, fn_consts)?;
                LirInst::ShuffleVector {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    v1: LirValId(*v1 as u32),
                    v2: LirValId(*v2 as u32),
                    mask: LirValId(*mask as u32),
                }
            }
            AirInst::ExtractValue {
                result,
                ty,
                agg,
                indices,
            } => {
                if try_lower_ray_extract(state, ray, *result, *ty, *agg, indices, &mut insts)? {
                    continue;
                }
                state.record_operand_const(func, *agg, fn_consts)?;
                LirInst::ExtractValue {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    agg: LirValId(*agg as u32),
                    indices: indices.clone(),
                }
            }
            AirInst::InsertValue {
                result,
                ty,
                agg,
                elem,
                indices,
            } => {
                state.record_operand_const(func, *agg, fn_consts)?;
                state.record_operand_const(func, *elem, fn_consts)?;
                LirInst::InsertValue {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    agg: LirValId(*agg as u32),
                    elem: LirValId(*elem as u32),
                    indices: indices.clone(),
                }
            }
            AirInst::Freeze { result, ty, val } => {
                state.record_operand_const(func, *val, fn_consts)?;
                LirInst::Freeze {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    val: LirValId(*val as u32),
                }
            }
            AirInst::Phi {
                result,
                ty,
                incoming,
            } => {
                for &(v, _) in incoming {
                    state.record_operand_const(func, v, fn_consts)?;
                }
                LirInst::Phi {
                    result: LirValId(*result as u32),
                    ty: state.lower_type(*ty)?,
                    incoming: incoming
                        .iter()
                        .map(|&(v, b)| (LirValId(v as u32), b))
                        .collect(),
                }
            }
            AirInst::Call {
                result,
                ty,
                callee,
                args,
            } => {
                let Some(cname) = callee_name(state.air, func, *callee) else {
                    return Err(AirError::Unsupported(
                        "indirect call is unsupported in canonical LIR".to_string(),
                    ));
                };
                if cname.starts_with("llvm.lifetime.")
                    || cname.starts_with("llvm.dbg.")
                    || cname.starts_with("llvm.invariant.")
                    || cname == "llvm.assume"
                {
                    LirInst::Nop
                } else if cname == "air.wg.barrier"
                    || cname.starts_with("air.wg.barrier.")
                    || cname.starts_with("air.simdgroup.barrier")
                {
                    let scope = if cname.starts_with("air.simdgroup.barrier") {
                        LirBarrierScope::Subgroup
                    } else {
                        LirBarrierScope::Workgroup
                    };
                    let flags = if let Some(&flag_arg) = args.first() {
                        if let Some(c) = const_u32(state.air, func, flag_arg) {
                            LirBarrierFlags::Const(c)
                        } else {
                            state.record_operand_const(func, flag_arg, fn_consts)?;
                            LirBarrierFlags::Dynamic(LirValId(flag_arg as u32))
                        }
                    } else {
                        LirBarrierFlags::Const(0)
                    };
                    LirInst::Barrier { scope, flags }
                } else if try_lower_ray_call(
                    state,
                    func,
                    ray,
                    cname,
                    *result,
                    *ty,
                    args,
                    ptr_align4,
                    ptr_meta,
                    fn_consts,
                    next_synth_block,
                    &mut insts,
                )? {
                    continue;
                } else if let Some(mat_inst) = crate::lir_matrix::try_lower_matrix_call(
                    state,
                    func,
                    cname,
                    *result,
                    *ty,
                    args,
                    ptr_align4,
                    ptr_meta,
                    fn_consts,
                )? {
                    mat_inst
                } else if is_tile_or_imageblock_intrinsic(cname) {
                    return Err(Air2Refusal::new(
                        RefusalReason::UnsupportedTileImageblock,
                        &func.name,
                        format!("tile/imageblock intrinsic '{cname}' has no Vulkan/WebGPU lowering"),
                    )
                    .into_error());
                } else if let Some(gfx_inst) = crate::lir_graphics::try_lower_graphics_call(
                    state,
                    func,
                    cname,
                    *result,
                    *ty,
                    args,
                    ptr_align4,
                    ptr_meta,
                    fn_consts,
                )? {
                    gfx_inst
                } else if cname.starts_with("air.simd_") || cname.starts_with("air.quad_") {
                    let lty = state.lower_type(*ty)?;
                    let (scope, kind) = parse_subgroup_op(cname, &lty)?;
                    for &a in args {
                        state.record_operand_const(func, a, fn_consts)?;
                    }
                    LirInst::SubgroupOp {
                        result: result.map(|r| LirValId(r as u32)),
                        ty: lty,
                        scope,
                        kind,
                        args: args.iter().map(|&a| LirValId(a as u32)).collect(),
                    }
                } else if let Some(intrinsic_inst) = crate::lir_intrinsics::try_lower_intrinsic_call(
                    state,
                    func,
                    cname,
                    *result,
                    *ty,
                    args,
                    ptr_align4,
                    ptr_meta,
                    fn_consts,
                )? {
                    intrinsic_inst
                } else if let Ok(v) = state.air.resolve_value(func, *callee) {
                    if let AirValueKind::Function(fi) = v.kind {
                        if let Some(&lir_fi) = fn_index_map.get(&fi) {
                            for &a in args {
                                state.record_operand_const(func, a, fn_consts)?;
                            }
                            LirInst::Call {
                                result: result.map(|r| LirValId(r as u32)),
                                ty: state.lower_type(*ty)?,
                                callee_idx: lir_fi,
                                args: args.iter().map(|&a| LirValId(a as u32)).collect(),
                            }
                        } else {
                            return Err(AirError::Unsupported(format!(
                                "unlowered intrinsic or external call '{cname}' in canonical LIR"
                            )));
                        }
                    } else {
                        return Err(AirError::Unsupported(
                            "non-function call target in canonical LIR".to_string(),
                        ));
                    }
                } else {
                    return Err(AirError::Unsupported(
                        "unresolved call target in canonical LIR".to_string(),
                    ));
                }
            }
            // All terminators (`Ret`, `Br`, `CondBr`, `Switch`, `Unreachable`) are emitted
            // strictly once by `lower_structured_nodes` from the structured CFG tree.
            AirInst::Ret { .. }
            | AirInst::Br { .. }
            | AirInst::CondBr { .. }
            | AirInst::Switch { .. }
            | AirInst::Unreachable => LirInst::Nop,
        };
        if !matches!(lowered, LirInst::Nop) {
            insts.push(lowered);
        }
    }
    Ok(LirBlock { id: bi, insts })
}

#[allow(clippy::too_many_arguments)]
fn lower_structured_nodes(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    nodes: &[StructuredNode],
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    alloca_locals: &HashMap<ValueId, LocalId>,
    fn_index_map: &HashMap<usize, usize>,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    ray: &mut RayLowerState,
    next_synth_block: &mut BlockId,
    out: &mut Vec<LirBlock>,
) -> Result<(), AirError> {
    let alloc_synth = |nb: &mut BlockId| -> BlockId {
        let id = *nb;
        *nb += 1;
        id
    };
    let mut prev_block_unreachable = false;

    for node in nodes {
        match node {
            StructuredNode::BasicBlock(bi) => {
                prev_block_unreachable =
                    matches!(func.blocks[*bi].insts.last(), Some(AirInst::Unreachable));
                out.push(lower_block_insts(
                    state,
                    func,
                    *bi,
                    ptr_align4,
                    ptr_meta,
                    alloca_locals,
                    fn_index_map,
                    fn_consts,
                    ray,
                    next_synth_block,
                )?);
            }
            StructuredNode::If {
                cond_val,
                then_body,
                else_body,
            } => {
                prev_block_unreachable = false;
                state.record_operand_const(func, *cond_val, fn_consts)?;
                let mut then_blocks = Vec::new();
                let mut else_blocks = Vec::new();
                lower_structured_nodes(
                    state,
                    func,
                    then_body,
                    ptr_align4,
                    ptr_meta,
                    alloca_locals,
                    fn_index_map,
                    fn_consts,
                    ray,
                    next_synth_block,
                    &mut then_blocks,
                )?;
                lower_structured_nodes(
                    state,
                    func,
                    else_body,
                    ptr_align4,
                    ptr_meta,
                    alloca_locals,
                    fn_index_map,
                    fn_consts,
                    ray,
                    next_synth_block,
                    &mut else_blocks,
                )?;
                let sid = alloc_synth(next_synth_block);
                out.push(LirBlock {
                    id: sid,
                    insts: vec![LirInst::If {
                        cond: LirValId(*cond_val as u32),
                        then_blocks,
                        else_blocks,
                    }],
                });
            }
            StructuredNode::Switch {
                cond_val,
                cases,
                default_body,
            } => {
                prev_block_unreachable = false;
                state.record_operand_const(func, *cond_val, fn_consts)?;
                let mut lir_cases = Vec::with_capacity(cases.len());
                for (case_val, body) in cases {
                    let mut cblocks = Vec::new();
                    lower_structured_nodes(
                        state,
                        func,
                        body,
                        ptr_align4,
                        ptr_meta,
                        alloca_locals,
                        fn_index_map,
                        fn_consts,
                        ray,
                        next_synth_block,
                        &mut cblocks,
                    )?;
                    lir_cases.push((case_val.clone(), cblocks));
                }
                let mut default_blocks = Vec::new();
                lower_structured_nodes(
                    state,
                    func,
                    default_body,
                    ptr_align4,
                    ptr_meta,
                    alloca_locals,
                    fn_index_map,
                    fn_consts,
                    ray,
                    next_synth_block,
                    &mut default_blocks,
                )?;
                let sid = alloc_synth(next_synth_block);
                out.push(LirBlock {
                    id: sid,
                    insts: vec![LirInst::Switch {
                        cond: LirValId(*cond_val as u32),
                        cases: lir_cases,
                        default_blocks,
                    }],
                });
            }
            StructuredNode::Loop { header, body } => {
                prev_block_unreachable = false;
                let mut loop_blocks = Vec::new();
                lower_structured_nodes(
                    state,
                    func,
                    body,
                    ptr_align4,
                    ptr_meta,
                    alloca_locals,
                    fn_index_map,
                    fn_consts,
                    ray,
                    next_synth_block,
                    &mut loop_blocks,
                )?;
                let sid = alloc_synth(next_synth_block);
                out.push(LirBlock {
                    id: sid,
                    insts: vec![LirInst::Loop {
                        header: *header,
                        body: loop_blocks,
                    }],
                });
            }
            StructuredNode::Break => {
                prev_block_unreachable = false;
                let sid = alloc_synth(next_synth_block);
                out.push(LirBlock {
                    id: sid,
                    insts: vec![LirInst::Break],
                });
            }
            StructuredNode::Continue => {
                prev_block_unreachable = false;
                let sid = alloc_synth(next_synth_block);
                out.push(LirBlock {
                    id: sid,
                    insts: vec![LirInst::Continue],
                });
            }
            StructuredNode::Return(val) => {
                let sid = alloc_synth(next_synth_block);
                if prev_block_unreachable && val.is_none() {
                    prev_block_unreachable = false;
                    out.push(LirBlock {
                        id: sid,
                        insts: vec![LirInst::Unreachable],
                    });
                } else {
                    prev_block_unreachable = false;
                    if let Some(v) = val {
                        state.record_operand_const(func, *v, fn_consts)?;
                    }
                    out.push(LirBlock {
                        id: sid,
                        insts: vec![LirInst::Return {
                            val: val.map(|v| LirValId(v as u32)),
                        }],
                    });
                }
            }
            StructuredNode::StateMachine { .. } => {
                return Err(AirError::Unsupported(
                    "irreducible CFG StateMachine is not yet lowered by canonical LIR".to_string(),
                ));
            }
            StructuredNode::PhiEdge { from, to } => {
                prev_block_unreachable = false;
                let mut copies = Vec::new();
                if let Some(target_bb) = func.blocks.get(*to) {
                    for inst in &target_bb.insts {
                        let AirInst::Phi {
                            result, incoming, ..
                        } = inst
                        else {
                            break;
                        };
                        if let Some(&(src_v, _)) = incoming.iter().find(|&&(_, pred)| pred == *from)
                        {
                            state.record_operand_const(func, src_v, fn_consts)?;
                            copies.push(LirInst::PhiCopy {
                                dst: LirValId(*result as u32),
                                src: LirValId(src_v as u32),
                            });
                        }
                    }
                }
                if !copies.is_empty() {
                    let sid = alloc_synth(next_synth_block);
                    out.push(LirBlock {
                        id: sid,
                        insts: copies,
                    });
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lir_func(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    stage: Option<ShaderStageKind>,
    is_entry: bool,
    workgroup_size: [u32; 3],
    param_kinds: &[LirParamKind],
    ptr_align4: &BTreeSet<ValueId>,
    seed_ptr_meta: &PtrMetaMap,
    fn_index_map: &HashMap<usize, usize>,
    has_ray_query: bool,
) -> Result<LirFunc, AirError> {
    let (ptr_meta, alloca_locals, next_local, ray_query_count) =
        propagate_func_ptr_meta(state, func, seed_ptr_meta)?;
    let synth_val_base = (func.arg_value_base + func.local_values.len())
        .max(state.air.module_values.len()) as u32
        + 1024;
    let mut ray = RayLowerState::new(
        &func.name,
        has_ray_query,
        next_local,
        ray_query_count,
        synth_val_base,
    )?;
    let cfg = CfgInfo::analyze(func)?;
    let tree = cfg.structurize(func);
    let mut blocks = Vec::new();
    let mut fn_consts = BTreeMap::new();
    let mut next_synth_block = func.blocks.len();
    lower_structured_nodes(
        state,
        func,
        &tree,
        ptr_align4,
        &ptr_meta,
        &alloca_locals,
        fn_index_map,
        &mut fn_consts,
        &mut ray,
        &mut next_synth_block,
        &mut blocks,
    )?;

    let mut params = Vec::with_capacity(func.param_tys.len());
    for (i, &pty) in func.param_tys.iter().enumerate() {
        params.push(LirParam {
            value: LirValId((func.arg_value_base + i) as u32),
            ty: state.lower_type(pty)?,
            kind: param_kinds.get(i).cloned().unwrap_or(LirParamKind::Plain),
        });
    }

    Ok(LirFunc {
        name: sanitize_ident(&func.name),
        stage,
        is_entry,
        params,
        ret_ty: state.lower_type(func.ret_ty)?,
        consts: fn_consts,
        blocks,
        workgroup_size,
    })
}
