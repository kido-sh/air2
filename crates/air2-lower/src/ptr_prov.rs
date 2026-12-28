// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend-agnostic fixed-point pointer base, constant byte offset, and alloca slot
//! provenance propagation across structured AIR functions.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirValueKind, CastOp, ValueId,
};
use air2_core::error::AirError;

use crate::air_util::{const_u32, is_undef_or_poison};
use crate::align::try_const_gep_delta;
use crate::alloca_slots::{
    agg_path_byte_offset, collect_agg_ptr_field_offsets, mark_alloca_dyn_ptr_access,
    merge_alloca_slot_base, merge_alloca_slot_off, record_clobbered_range, record_ptr_slot_write,
    slot_overlaps_clobbered, slot_overlaps_other_ptr_write, PtrBaseOps, PtrMergeOps,
};
use crate::lir::ConstOffset;

/// Mutable pointer-provenance tables updated in place by [`propagate_ptr_provenance`].
pub struct PtrProvenanceState<'a, B: PtrBaseOps> {
    pub ptr_bases: &'a mut HashMap<ValueId, B>,
    pub alloca_stored_ptr_base: &'a mut HashMap<(B::Local, Option<u32>), B>,
    pub alloca_stored_ptr_off: &'a mut HashMap<(B::Local, u32), ConstOffset>,
    pub alloca_clobbered_locals: &'a mut BTreeSet<B::Local>,
    pub alloca_dyn_ptr_accesses: &'a mut BTreeSet<B::Local>,
    pub agg_ptr_bases: &'a mut HashMap<(ValueId, Vec<u32>), B>,
}

fn static_ptr_base<B: PtrBaseOps>(
    air: &AirModule,
    func: &AirFunction,
    ptr_bases: &HashMap<ValueId, B>,
    vid: ValueId,
) -> Option<B> {
    if let Some(&b) = ptr_bases.get(&vid) {
        return Some(b);
    }
    if let Ok(v) = air.resolve_value(func, vid) {
        if matches!(v.kind, AirValueKind::Const(AirConst::Null)) {
            return Some(B::null_base());
        }
    }
    None
}

fn static_const_off(
    air: &AirModule,
    func: &AirFunction,
    const_gep_off: &HashMap<ValueId, ConstOffset>,
    vid: ValueId,
) -> Option<ConstOffset> {
    if let Some(&co) = const_gep_off.get(&vid) {
        return Some(co);
    }
    if let Ok(v) = air.resolve_value(func, vid) {
        if matches!(v.kind, AirValueKind::Const(AirConst::Null)) {
            return Some(ConstOffset::Const(0));
        }
    }
    None
}

fn merge_const_off(
    map: &mut HashMap<ValueId, ConstOffset>,
    vid: ValueId,
    val: ConstOffset,
    changed: &mut bool,
) {
    let prev = map.get(&vid).copied();
    let next = match prev {
        Some(p) => p.merge(val),
        None => val,
    };
    if prev != Some(next) {
        map.insert(vid, next);
        *changed = true;
    }
}

fn merge_ptr_base_into<B: PtrBaseOps, M: PtrMergeOps<B>>(
    ptr_bases: &mut HashMap<ValueId, B>,
    merger: &mut M,
    vid: ValueId,
    base: B,
    changed: &mut bool,
) -> Result<(), AirError> {
    let prev = ptr_bases.get(&vid).copied();
    let next = match prev {
        Some(p) => merger.merge_bases(p, base)?,
        None => base,
    };
    if prev != Some(next) {
        ptr_bases.insert(vid, next);
        *changed = true;
    }
    Ok(())
}

fn merge_agg_ptr_base_into<B: PtrBaseOps, M: PtrMergeOps<B>>(
    agg_ptr_bases: &mut HashMap<(ValueId, Vec<u32>), B>,
    merger: &mut M,
    vid: ValueId,
    path: Vec<u32>,
    base: B,
    changed: &mut bool,
) -> Result<(), AirError> {
    let key = (vid, path);
    let prev = agg_ptr_bases.get(&key).copied();
    let next = match prev {
        Some(p) => merger.merge_bases(p, base)?,
        None => base,
    };
    if prev != Some(next) {
        agg_ptr_bases.insert(key, next);
        *changed = true;
    }
    Ok(())
}

fn clobber_multi_locals<B: PtrBaseOps, M: PtrMergeOps<B>>(
    alloca_clobbered_locals: &mut BTreeSet<B::Local>,
    merger: &M,
    multi_id: u32,
    changed: &mut bool,
) where
    B::Local: Ord,
{
    for local in merger.multi_set_locals(multi_id) {
        if alloca_clobbered_locals.insert(local) {
            *changed = true;
        }
    }
}

/// Propagate pointer bases and constant byte offsets to a fixed point through module/local
/// `ConstGep`/`ConstCast`, `Gep`, `BitCast`, `AddrSpaceCast`, `Freeze`, `InsertValue`/
/// `ExtractValue`, `Select`, `Phi`, and `Store`/`Load`/`AtomicRmw`/`Call` on local allocas.
///
/// Returns the converged constant byte offset map (`ValueId -> ConstOffset`).
pub fn propagate_ptr_provenance<B, M>(
    air: &AirModule,
    func: &AirFunction,
    phi_count: usize,
    initial_offsets: HashMap<ValueId, ConstOffset>,
    state: &mut PtrProvenanceState<'_, B>,
    merger: &mut M,
) -> Result<HashMap<ValueId, ConstOffset>, AirError>
where
    B: PtrBaseOps,
    B::Local: Ord,
    M: PtrMergeOps<B>,
{
    let mut const_gep_off = initial_offsets;
    let mut alloca_clobbered_ranges: HashMap<B::Local, BTreeSet<(u32, u32)>> = HashMap::new();
    let mut alloca_ptr_write_offs: HashMap<B::Local, BTreeSet<u32>> = HashMap::new();

    let max_prop_iters = (func.blocks.len() * 4 + phi_count * 2).clamp(32, 1024);
    let mut converged = false;

    for _ in 0..max_prop_iters {
        let mut changed = false;

        // Propagate through module-level and function-local ConstGep / ConstCast.
        let mod_len = air.module_values.len();
        for (vid, v) in air.module_values.iter().enumerate().chain(
            func.local_values
                .iter()
                .enumerate()
                .map(|(i, v)| (mod_len + i, v)),
        ) {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep {
                    source_elem_ty,
                    base,
                    indices,
                }) => {
                    if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *base) {
                        merge_ptr_base_into(state.ptr_bases, merger, vid, b, &mut changed)?;
                    }
                    if let Some(base_off) = static_const_off(air, func, &const_gep_off, *base) {
                        let next_off = match base_off {
                            ConstOffset::Const(c) => {
                                if let Some(delta) =
                                    try_const_gep_delta(air, func, *base, *source_elem_ty, indices)
                                {
                                    ConstOffset::Const(c.wrapping_add(delta))
                                } else {
                                    ConstOffset::Dynamic
                                }
                            }
                            ConstOffset::Dynamic => ConstOffset::Dynamic,
                        };
                        merge_const_off(&mut const_gep_off, vid, next_off, &mut changed);
                    }
                }
                AirValueKind::Const(AirConst::ConstCast { op, val }) => {
                    if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *val) {
                        merge_ptr_base_into(state.ptr_bases, merger, vid, b, &mut changed)?;
                    }
                    if matches!(op, CastOp::BitCast | CastOp::AddrSpaceCast) {
                        if let Some(off) = static_const_off(air, func, &const_gep_off, *val) {
                            merge_const_off(&mut const_gep_off, vid, off, &mut changed);
                        }
                    } else if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                        merge_const_off(&mut const_gep_off, vid, ConstOffset::Dynamic, &mut changed);
                    }
                }
                _ => {}
            }
        }

        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep {
                        result,
                        source_elem_ty,
                        base,
                        indices,
                        ..
                    } => {
                        if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *base) {
                            merge_ptr_base_into(state.ptr_bases, merger, *result, b, &mut changed)?;
                        }
                        if let Some(base_off) = static_const_off(air, func, &const_gep_off, *base) {
                            let next_off = match base_off {
                                ConstOffset::Const(c) => {
                                    if let Some(delta) = try_const_gep_delta(
                                        air,
                                        func,
                                        *base,
                                        *source_elem_ty,
                                        indices,
                                    ) {
                                        ConstOffset::Const(c.wrapping_add(delta))
                                    } else {
                                        ConstOffset::Dynamic
                                    }
                                }
                                ConstOffset::Dynamic => ConstOffset::Dynamic,
                            };
                            merge_const_off(&mut const_gep_off, *result, next_off, &mut changed);
                        }
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *operand) {
                            merge_ptr_base_into(state.ptr_bases, merger, *result, b, &mut changed)?;
                        }
                        if let Some(off) = static_const_off(air, func, &const_gep_off, *operand) {
                            merge_const_off(&mut const_gep_off, *result, off, &mut changed);
                        }
                    }
                    AirInst::Cast { result, ty, .. }
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        merge_const_off(
                            &mut const_gep_off,
                            *result,
                            ConstOffset::Dynamic,
                            &mut changed,
                        );
                    }
                    AirInst::Freeze { result, ty, val } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *val) {
                                merge_ptr_base_into(
                                    state.ptr_bases,
                                    merger,
                                    *result,
                                    b,
                                    &mut changed,
                                )?;
                            }
                            if let Some(off) = static_const_off(air, func, &const_gep_off, *val) {
                                merge_const_off(&mut const_gep_off, *result, off, &mut changed);
                            }
                        } else {
                            let sub_entries: Vec<(Vec<u32>, B)> = state
                                .agg_ptr_bases
                                .iter()
                                .filter(|((v, _), _)| *v == *val)
                                .map(|((_, p), &b)| (p.clone(), b))
                                .collect();
                            for (p, b) in sub_entries {
                                merge_agg_ptr_base_into(
                                    state.agg_ptr_bases,
                                    merger,
                                    *result,
                                    p,
                                    b,
                                    &mut changed,
                                )?;
                            }
                        }
                    }
                    AirInst::InsertValue {
                        result,
                        agg,
                        elem,
                        indices,
                        ..
                    } => {
                        let inherited: Vec<(Vec<u32>, B)> = state
                            .agg_ptr_bases
                            .iter()
                            .filter(|((v, p), _)| *v == *agg && !p.starts_with(indices))
                            .map(|((_, p), &b)| (p.clone(), b))
                            .collect();
                        for (p, b) in inherited {
                            if state.agg_ptr_bases.insert((*result, p), b) != Some(b) {
                                changed = true;
                            }
                        }
                        if let Some(b) = static_ptr_base(air, func, state.ptr_bases, *elem) {
                            if state.agg_ptr_bases.insert((*result, indices.clone()), b) != Some(b)
                            {
                                changed = true;
                            }
                        }
                        let sub_entries: Vec<(Vec<u32>, B)> = state
                            .agg_ptr_bases
                            .iter()
                            .filter(|((v, _), _)| *v == *elem)
                            .map(|((_, sub), &b)| {
                                let mut full = indices.clone();
                                full.extend_from_slice(sub);
                                (full, b)
                            })
                            .collect();
                        for (p, b) in sub_entries {
                            if state.agg_ptr_bases.insert((*result, p), b) != Some(b) {
                                changed = true;
                            }
                        }
                    }
                    AirInst::ExtractValue {
                        result,
                        ty,
                        agg,
                        indices,
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            if let Some(&b) = state.agg_ptr_bases.get(&(*agg, indices.clone())) {
                                merge_ptr_base_into(
                                    state.ptr_bases,
                                    merger,
                                    *result,
                                    b,
                                    &mut changed,
                                )?;
                            }
                            merge_const_off(
                                &mut const_gep_off,
                                *result,
                                ConstOffset::Dynamic,
                                &mut changed,
                            );
                        } else {
                            let sub_entries: Vec<(Vec<u32>, B)> = state
                                .agg_ptr_bases
                                .iter()
                                .filter(|((v, p), _)| *v == *agg && p.starts_with(indices))
                                .map(|((_, p), &b)| (p[indices.len()..].to_vec(), b))
                                .collect();
                            for (sub, b) in sub_entries {
                                merge_agg_ptr_base_into(
                                    state.agg_ptr_bases,
                                    merger,
                                    *result,
                                    sub,
                                    b,
                                    &mut changed,
                                )?;
                            }
                        }
                    }
                    AirInst::ExtractElement { result, ty, .. }
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        merge_const_off(
                            &mut const_gep_off,
                            *result,
                            ConstOffset::Dynamic,
                            &mut changed,
                        );
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let bt = static_ptr_base(air, func, state.ptr_bases, *true_val);
                        let bf = static_ptr_base(air, func, state.ptr_bases, *false_val);
                        let merged = match (bt, bf) {
                            (Some(a), Some(b)) => Some(merger.merge_bases(a, b)?),
                            (Some(a), None) | (None, Some(a)) => Some(a),
                            (None, None) => None,
                        };
                        if let Some(m) = merged {
                            merge_ptr_base_into(state.ptr_bases, merger, *result, m, &mut changed)?;
                        }
                        let ot = if is_undef_or_poison(air, func, *true_val) {
                            None
                        } else {
                            static_const_off(air, func, &const_gep_off, *true_val)
                        };
                        let of = if is_undef_or_poison(air, func, *false_val) {
                            None
                        } else {
                            static_const_off(air, func, &const_gep_off, *false_val)
                        };
                        let merged_off = match (ot, of) {
                            (Some(a), Some(b)) => Some(a.merge(b)),
                            (Some(a), None) | (None, Some(a)) => Some(a),
                            (None, None) => None,
                        };
                        if let Some(mo) = merged_off {
                            merge_const_off(&mut const_gep_off, *result, mo, &mut changed);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let entries: Vec<(Vec<u32>, B)> = [*true_val, *false_val]
                            .into_iter()
                            .flat_map(|src_v| {
                                state
                                    .agg_ptr_bases
                                    .iter()
                                    .filter(move |((v, _), _)| *v == src_v)
                                    .map(|((_, p), &b)| (p.clone(), b))
                            })
                            .collect();
                        for (p, b) in entries {
                            merge_agg_ptr_base_into(
                                state.agg_ptr_bases,
                                merger,
                                *result,
                                p,
                                b,
                                &mut changed,
                            )?;
                        }
                    }
                    AirInst::Store { ptr, val, .. } => {
                        let val_air = air.resolve_value(func, *val).ok();
                        let val_is_ptr = val_air.as_ref().is_some_and(|v| {
                            matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. }))
                        });
                        if let Some(pbase) = state.ptr_bases.get(ptr).copied() {
                            if let Some(local) = pbase.as_local() {
                                match static_const_off(air, func, &const_gep_off, *ptr) {
                                    Some(ConstOffset::Const(slot_off))
                                        if u32::try_from(slot_off).is_ok() =>
                                    {
                                        let slot_off = slot_off as u32;
                                        if val_is_ptr {
                                            record_ptr_slot_write(
                                                &mut alloca_ptr_write_offs,
                                                state.alloca_stored_ptr_off,
                                                local,
                                                slot_off,
                                                &mut changed,
                                            );
                                            if let Some(stored_base) =
                                                static_ptr_base(air, func, state.ptr_bases, *val)
                                            {
                                                let key = if state
                                                    .alloca_dyn_ptr_accesses
                                                    .contains(&local)
                                                {
                                                    (local, None)
                                                } else {
                                                    (local, Some(slot_off))
                                                };
                                                merge_alloca_slot_base(
                                                    state.alloca_stored_ptr_base,
                                                    merger,
                                                    key,
                                                    stored_base,
                                                    &mut changed,
                                                )?;
                                            }
                                            if !is_undef_or_poison(air, func, *val) {
                                                if let Some(co) =
                                                    static_const_off(air, func, &const_gep_off, *val)
                                                {
                                                    let eff = if slot_overlaps_clobbered(
                                                        &alloca_clobbered_ranges,
                                                        local,
                                                        slot_off,
                                                    ) || slot_overlaps_other_ptr_write(
                                                        &alloca_ptr_write_offs,
                                                        local,
                                                        slot_off,
                                                    ) {
                                                        ConstOffset::Dynamic
                                                    } else {
                                                        co
                                                    };
                                                    merge_alloca_slot_off(
                                                        state.alloca_stored_ptr_off,
                                                        local,
                                                        slot_off,
                                                        eff,
                                                        &mut changed,
                                                    );
                                                }
                                            }
                                        } else if let Some(val_air) = val_air {
                                            let val_ty = val_air.ty;
                                            match air.type_layout(val_ty, 0) {
                                                Ok((sz, _)) => {
                                                    record_clobbered_range(
                                                        &mut alloca_clobbered_ranges,
                                                        state.alloca_stored_ptr_off,
                                                        local,
                                                        slot_off,
                                                        sz,
                                                        &mut changed,
                                                    );
                                                }
                                                Err(_) => {
                                                    if state.alloca_clobbered_locals.insert(local) {
                                                        changed = true;
                                                    }
                                                }
                                            }
                                            let mut agg_entries: Vec<(Vec<u32>, B)> = state
                                                .agg_ptr_bases
                                                .iter()
                                                .filter(|((vid, _), _)| *vid == *val)
                                                .map(|((_, p), &b)| (p.clone(), b))
                                                .collect();
                                            agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
                                            for (path, stored_base) in agg_entries {
                                                if state.alloca_dyn_ptr_accesses.contains(&local) {
                                                    merge_alloca_slot_base(
                                                        state.alloca_stored_ptr_base,
                                                        merger,
                                                        (local, None),
                                                        stored_base,
                                                        &mut changed,
                                                    )?;
                                                } else if let Some(field_off) =
                                                    agg_path_byte_offset(air, val_ty, &path)
                                                {
                                                    let key = (
                                                        local,
                                                        Some(slot_off.wrapping_add(field_off)),
                                                    );
                                                    merge_alloca_slot_base(
                                                        state.alloca_stored_ptr_base,
                                                        merger,
                                                        key,
                                                        stored_base,
                                                        &mut changed,
                                                    )?;
                                                }
                                            }
                                        }
                                    }
                                    Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
                                        if state.alloca_clobbered_locals.insert(local) {
                                            changed = true;
                                        }
                                        if val_is_ptr {
                                            if mark_alloca_dyn_ptr_access(
                                                state.alloca_dyn_ptr_accesses,
                                                state.alloca_stored_ptr_base,
                                                merger,
                                                local,
                                            )? {
                                                changed = true;
                                            }
                                            if let Some(stored_base) =
                                                static_ptr_base(air, func, state.ptr_bases, *val)
                                            {
                                                merge_alloca_slot_base(
                                                    state.alloca_stored_ptr_base,
                                                    merger,
                                                    (local, None),
                                                    stored_base,
                                                    &mut changed,
                                                )?;
                                            }
                                        } else if val_air.is_some() {
                                            let mut agg_entries: Vec<(Vec<u32>, B)> = state
                                                .agg_ptr_bases
                                                .iter()
                                                .filter(|((vid, _), _)| *vid == *val)
                                                .map(|((_, p), &b)| (p.clone(), b))
                                                .collect();
                                            agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
                                            if !agg_entries.is_empty() {
                                                if mark_alloca_dyn_ptr_access(
                                                    state.alloca_dyn_ptr_accesses,
                                                    state.alloca_stored_ptr_base,
                                                    merger,
                                                    local,
                                                )? {
                                                    changed = true;
                                                }
                                                for (_, stored_base) in agg_entries {
                                                    merge_alloca_slot_base(
                                                        state.alloca_stored_ptr_base,
                                                        merger,
                                                        (local, None),
                                                        stored_base,
                                                        &mut changed,
                                                    )?;
                                                }
                                            }
                                        }
                                    }
                                    None => {}
                                }
                            } else if let Some(id) = pbase.as_multi() {
                                clobber_multi_locals(
                                    state.alloca_clobbered_locals,
                                    merger,
                                    id,
                                    &mut changed,
                                );
                            }
                        }
                    }
                    AirInst::AtomicStore { ptr, val, .. } => {
                        if let Some(pbase) = state.ptr_bases.get(ptr).copied() {
                            if let Some(local) = pbase.as_local() {
                                let vty = air.resolve_value(func, *val).ok().map(|v| v.ty);
                                match (static_const_off(air, func, &const_gep_off, *ptr), vty) {
                                    (Some(ConstOffset::Const(slot_off)), Some(ty))
                                        if u32::try_from(slot_off).is_ok() =>
                                    {
                                        if let Ok((sz, _)) = air.type_layout(ty, 0) {
                                            record_clobbered_range(
                                                &mut alloca_clobbered_ranges,
                                                state.alloca_stored_ptr_off,
                                                local,
                                                slot_off as u32,
                                                sz,
                                                &mut changed,
                                            );
                                        } else {
                                            state.alloca_clobbered_locals.insert(local);
                                        }
                                    }
                                    _ => {
                                        state.alloca_clobbered_locals.insert(local);
                                    }
                                }
                            }
                        }
                    }
                    AirInst::AtomicRmw { ptr, ty, .. } => {
                        if let Some(pbase) = state.ptr_bases.get(ptr).copied() {
                            if let Some(local) = pbase.as_local() {
                                match static_const_off(air, func, &const_gep_off, *ptr) {
                                    Some(ConstOffset::Const(slot_off))
                                        if u32::try_from(slot_off).is_ok() =>
                                    {
                                        let slot_off = slot_off as u32;
                                        match air.type_layout(*ty, 0) {
                                            Ok((sz, _)) => {
                                                record_clobbered_range(
                                                    &mut alloca_clobbered_ranges,
                                                    state.alloca_stored_ptr_off,
                                                    local,
                                                    slot_off,
                                                    sz,
                                                    &mut changed,
                                                );
                                            }
                                            Err(_) => {
                                                if state.alloca_clobbered_locals.insert(local) {
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                    Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
                                        if state.alloca_clobbered_locals.insert(local) {
                                            changed = true;
                                        }
                                    }
                                    None => {}
                                }
                            } else if let Some(id) = pbase.as_multi() {
                                clobber_multi_locals(
                                    state.alloca_clobbered_locals,
                                    merger,
                                    id,
                                    &mut changed,
                                );
                            }
                        }
                    }
                    AirInst::Call {
                        result,
                        ty,
                        callee,
                        args,
                    } => {
                        let cname = air.resolve_value(func, *callee).ok().and_then(|v| match v.kind
                        {
                            AirValueKind::Function(fi) => Some(air.functions[fi].name.as_str()),
                            _ => None,
                        });
                        if let Some(res) = result {
                            if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                if cname.is_some_and(|n| {
                                    n.starts_with("air.get_null_texture_")
                                        || n.starts_with("air.get_null_depth_")
                                        || n == "air.get_read_sampler"
                                        || n.starts_with("air.get_read_sampler.")
                                }) {
                                    merge_ptr_base_into(
                                        state.ptr_bases,
                                        merger,
                                        *res,
                                        B::null_base(),
                                        &mut changed,
                                    )?;
                                    merge_const_off(
                                        &mut const_gep_off,
                                        *res,
                                        ConstOffset::Const(0),
                                        &mut changed,
                                    );
                                } else {
                                    merge_const_off(
                                        &mut const_gep_off,
                                        *res,
                                        ConstOffset::Dynamic,
                                        &mut changed,
                                    );
                                }
                            }
                        }
                        let is_noop_intrinsic = cname.is_some_and(|n| {
                            n.starts_with("llvm.lifetime.")
                                || n.starts_with("llvm.dbg.")
                                || n.starts_with("llvm.invariant.")
                                || n == "llvm.assume"
                        });
                        if is_noop_intrinsic {
                            // Metadata/lifetime markers do not write to memory.
                        } else if cname.is_some_and(|n| {
                            n.starts_with("llvm.memset.")
                                || n.starts_with("llvm.memcpy.")
                                || n.starts_with("llvm.memmove.")
                        }) && args.len() >= 3
                        {
                            let dst = args[0];
                            if let Some(pbase) = state.ptr_bases.get(&dst).copied() {
                                if let Some(local) = pbase.as_local() {
                                    match (
                                        static_const_off(air, func, &const_gep_off, dst),
                                        const_u32(air, func, args[2]),
                                    ) {
                                        (Some(ConstOffset::Const(dst_off)), Some(len))
                                            if u32::try_from(dst_off).is_ok() =>
                                        {
                                            record_clobbered_range(
                                                &mut alloca_clobbered_ranges,
                                                state.alloca_stored_ptr_off,
                                                local,
                                                dst_off as u32,
                                                len,
                                                &mut changed,
                                            );
                                        }
                                        (Some(ConstOffset::Dynamic), _)
                                        | (Some(ConstOffset::Const(_)), _) => {
                                            if state.alloca_clobbered_locals.insert(local) {
                                                changed = true;
                                            }
                                        }
                                        (None, _) => {}
                                    }
                                } else if let Some(id) = pbase.as_multi() {
                                    clobber_multi_locals(
                                        state.alloca_clobbered_locals,
                                        merger,
                                        id,
                                        &mut changed,
                                    );
                                }
                            }
                        } else {
                            for &arg in args {
                                if let Some(pbase) = state.ptr_bases.get(&arg).copied() {
                                    if let Some(local) = pbase.as_local() {
                                        if state.alloca_clobbered_locals.insert(local) {
                                            changed = true;
                                        }
                                    } else if let Some(id) = pbase.as_multi() {
                                        clobber_multi_locals(
                                            state.alloca_clobbered_locals,
                                            merger,
                                            id,
                                            &mut changed,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Load {
                        result, ty, ptr, ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        if let Some(local) = state.ptr_bases.get(ptr).and_then(|b| b.as_local()) {
                            match static_const_off(air, func, &const_gep_off, *ptr) {
                                Some(ConstOffset::Const(slot_off))
                                    if u32::try_from(slot_off).is_ok() =>
                                {
                                    let slot_off = slot_off as u32;
                                    let is_dyn = state.alloca_dyn_ptr_accesses.contains(&local);
                                    let lookup_off = if is_dyn { None } else { Some(slot_off) };
                                    if let Some(&b) =
                                        state.alloca_stored_ptr_base.get(&(local, lookup_off))
                                    {
                                        merge_ptr_base_into(
                                            state.ptr_bases,
                                            merger,
                                            *result,
                                            b,
                                            &mut changed,
                                        )?;
                                    }
                                    if is_dyn
                                        || state.alloca_clobbered_locals.contains(&local)
                                        || slot_overlaps_clobbered(
                                            &alloca_clobbered_ranges,
                                            local,
                                            slot_off,
                                        )
                                        || slot_overlaps_other_ptr_write(
                                            &alloca_ptr_write_offs,
                                            local,
                                            slot_off,
                                        )
                                    {
                                        merge_const_off(
                                            &mut const_gep_off,
                                            *result,
                                            ConstOffset::Dynamic,
                                            &mut changed,
                                        );
                                    } else if let Some(&co) =
                                        state.alloca_stored_ptr_off.get(&(local, slot_off))
                                    {
                                        merge_const_off(
                                            &mut const_gep_off,
                                            *result,
                                            co,
                                            &mut changed,
                                        );
                                    }
                                }
                                Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
                                    if mark_alloca_dyn_ptr_access(
                                        state.alloca_dyn_ptr_accesses,
                                        state.alloca_stored_ptr_base,
                                        merger,
                                        local,
                                    )? {
                                        changed = true;
                                    }
                                    if let Some(&b) =
                                        state.alloca_stored_ptr_base.get(&(local, None))
                                    {
                                        merge_ptr_base_into(
                                            state.ptr_bases,
                                            merger,
                                            *result,
                                            b,
                                            &mut changed,
                                        )?;
                                    }
                                    merge_const_off(
                                        &mut const_gep_off,
                                        *result,
                                        ConstOffset::Dynamic,
                                        &mut changed,
                                    );
                                }
                                None => {}
                            }
                        } else if state.ptr_bases.contains_key(ptr) {
                            merge_const_off(
                                &mut const_gep_off,
                                *result,
                                ConstOffset::Dynamic,
                                &mut changed,
                            );
                        }
                    }
                    AirInst::Load {
                        result, ty, ptr, ..
                    } if matches!(
                        air.get_type(*ty),
                        Ok(AirType::Struct { .. } | AirType::Array { .. })
                    ) =>
                    {
                        if let Some(local) = state.ptr_bases.get(ptr).and_then(|b| b.as_local()) {
                            let mut ptr_fields = Vec::new();
                            if !collect_agg_ptr_field_offsets(
                                air,
                                *ty,
                                &mut Vec::new(),
                                0,
                                0,
                                &mut ptr_fields,
                            ) {
                                return Err(AirError::Unsupported(
                                    "pointer-bearing aggregate field offset collection exceeded bounds"
                                        .to_string(),
                                ));
                            }
                            if !ptr_fields.is_empty() {
                                match static_const_off(air, func, &const_gep_off, *ptr) {
                                    Some(ConstOffset::Const(base_off))
                                        if u32::try_from(base_off).is_ok() =>
                                    {
                                        let base_off = base_off as u32;
                                        let is_dyn = state.alloca_dyn_ptr_accesses.contains(&local);
                                        for (path, field_off) in ptr_fields {
                                            let key = if is_dyn {
                                                (local, None)
                                            } else {
                                                (local, Some(base_off.wrapping_add(field_off)))
                                            };
                                            if let Some(&b) = state.alloca_stored_ptr_base.get(&key)
                                            {
                                                merge_agg_ptr_base_into(
                                                    state.agg_ptr_bases,
                                                    merger,
                                                    *result,
                                                    path,
                                                    b,
                                                    &mut changed,
                                                )?;
                                            }
                                        }
                                    }
                                    Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
                                        if mark_alloca_dyn_ptr_access(
                                            state.alloca_dyn_ptr_accesses,
                                            state.alloca_stored_ptr_base,
                                            merger,
                                            local,
                                        )? {
                                            changed = true;
                                        }
                                        for (path, _) in ptr_fields {
                                            if let Some(&b) =
                                                state.alloca_stored_ptr_base.get(&(local, None))
                                            {
                                                merge_agg_ptr_base_into(
                                                    state.agg_ptr_bases,
                                                    merger,
                                                    *result,
                                                    path,
                                                    b,
                                                    &mut changed,
                                                )?;
                                            }
                                        }
                                    }
                                    None => {}
                                }
                            }
                        }
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let mut merged = state.ptr_bases.get(result).copied();
                        let mut merged_off = const_gep_off.get(result).copied();
                        for &(v, _) in incoming {
                            if let Some(b) = static_ptr_base(air, func, state.ptr_bases, v) {
                                merged = Some(match merged {
                                    Some(prev) => merger.merge_bases(prev, b)?,
                                    None => b,
                                });
                            }
                            if !is_undef_or_poison(air, func, v) {
                                if let Some(o) = static_const_off(air, func, &const_gep_off, v) {
                                    merged_off = Some(match merged_off {
                                        Some(prev) => prev.merge(o),
                                        None => o,
                                    });
                                }
                            }
                        }
                        if let Some(m) = merged {
                            if state.ptr_bases.get(result).copied() != Some(m) {
                                state.ptr_bases.insert(*result, m);
                                changed = true;
                            }
                        }
                        if let Some(mo) = merged_off {
                            merge_const_off(&mut const_gep_off, *result, mo, &mut changed);
                        }
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let mut paths: BTreeMap<Vec<u32>, Option<B>> = BTreeMap::new();
                        for &(v, _) in incoming {
                            for ((vid, p), &b) in state.agg_ptr_bases.iter() {
                                if *vid != v || b.is_null() {
                                    continue;
                                }
                                if b.as_multi().is_some() {
                                    return Err(AirError::Lower(
                                        "aggregate PHI with multi-origin pointer field is unsupported"
                                            .to_string(),
                                    ));
                                }
                                match paths.get(p).copied().flatten() {
                                    Some(prev) if prev != b => {
                                        return Err(AirError::Lower(
                                            "aggregate PHI merges pointers from different buffers/spaces"
                                                .to_string(),
                                        ));
                                    }
                                    None => {
                                        paths.insert(p.clone(), Some(b));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        for (p, maybe_b) in paths {
                            if let Some(b) = maybe_b {
                                if state.agg_ptr_bases.insert((*result, p), b) != Some(b) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if !changed {
            // Any pointer still at lattice bottom when dereferenced on a tracked local alloca
            // (for example loaded from an uninitialized slot) conservatively becomes Dynamic.
            for bb in &func.blocks {
                for inst in &bb.insts {
                    let deref_ptr = match inst {
                        AirInst::Load { ptr, .. }
                        | AirInst::AtomicLoad { ptr, .. }
                        | AirInst::Store { ptr, .. }
                        | AirInst::AtomicStore { ptr, .. }
                        | AirInst::AtomicRmw { ptr, .. } => Some(*ptr),
                        AirInst::Call { callee, args, .. } => {
                            let is_memop = air
                                .resolve_value(func, *callee)
                                .ok()
                                .and_then(|v| match v.kind {
                                    AirValueKind::Function(fi) => {
                                        Some(air.functions[fi].name.as_str())
                                    }
                                    _ => None,
                                })
                                .is_some_and(|n| {
                                    n.starts_with("llvm.memset.")
                                        || n.starts_with("llvm.memcpy.")
                                        || n.starts_with("llvm.memmove.")
                                });
                            if is_memop {
                                args.first().copied()
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(p) = deref_ptr {
                        if state.ptr_bases.get(&p).and_then(|b| b.as_local()).is_some()
                            && static_const_off(air, func, &const_gep_off, p).is_none()
                        {
                            const_gep_off.insert(p, ConstOffset::Dynamic);
                            changed = true;
                        }
                    }
                    if let AirInst::Store { ptr, val, .. } = inst {
                        if state.ptr_bases.get(ptr).and_then(|b| b.as_local()).is_some()
                            && !is_undef_or_poison(air, func, *val)
                            && air.resolve_value(func, *val).ok().is_some_and(|v| {
                                matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. }))
                            })
                            && static_const_off(air, func, &const_gep_off, *val).is_none()
                        {
                            const_gep_off.insert(*val, ConstOffset::Dynamic);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
    }

    if !converged {
        return Err(AirError::Lower(
            "pointer provenance propagation failed to converge across CFG cycle".to_string(),
        ));
    }

    Ok(const_gep_off)
}
