// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Monotone pointer alignment (mod 2/4/8/16) and constant GEP offset proofs.

use std::collections::{BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirValueKind, BinOp, BlockId, CastOp,
    TypeId, ValueId,
};

use crate::air_util::{callee_name, const_i64, const_u32};
use crate::prescan::{type_contains_pointer_cached, TypeContainsPtrCache};

/// Alignment hint for pointer parameters passed to outlined helper functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamAlignHint {
    /// Constant incoming byte offset `c`.
    Const(i64),
    /// Runtime offset proven to be a multiple of 4 bytes.
    WordAligned,
    /// Dynamic offset with unknown modulo alignment.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrAlignMod {
    /// Byte offset modulo `modulus` is statically known (`Exact(0)` == aligned).
    Exact(u8),
    /// Dynamic offset with unknown modulo alignment (not statically known misaligned).
    Unknown,
    /// At least one static path has a provably non-zero modulo constant offset.
    Misaligned,
}

/// Returns true when integer value `val_id` is statically proven to be a multiple of
/// `req` (`2`, `4`, `8`, or `16`). Bounded acyclic recursion over constant/bit/arithmetic expressions.
pub fn val_known_multiple_of(
    air: &AirModule,
    func: &AirFunction,
    val_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    val_id: ValueId,
    req: u32,
    depth: u32,
) -> bool {
    if req <= 1 {
        return true;
    }
    if let Some(c) = const_i64(air, func, val_id) {
        return ((c as u64) & u64::from(req - 1)) == 0;
    }
    if depth >= 8 {
        return false;
    }
    let Some(&(bi, ii)) = val_def_inst.get(&val_id) else {
        return false;
    };
    match &func.blocks[bi].insts[ii] {
        AirInst::Cast {
            op: CastOp::ZExt | CastOp::SExt,
            operand,
            ..
        } => val_known_multiple_of(air, func, val_def_inst, *operand, req, depth + 1),
        AirInst::Cast {
            op: CastOp::Trunc,
            ty,
            operand,
            ..
        } => {
            matches!(air.get_type(*ty), Ok(AirType::Int(bits)) if *bits >= req.trailing_zeros())
                && val_known_multiple_of(air, func, val_def_inst, *operand, req, depth + 1)
        }
        AirInst::Freeze { val, .. } => {
            val_known_multiple_of(air, func, val_def_inst, *val, req, depth + 1)
        }
        AirInst::BinOp {
            op: BinOp::Shl,
            lhs,
            rhs,
            ..
        } => {
            if let Some(s) = const_u32(air, func, *rhs) {
                if s >= req.trailing_zeros() {
                    true
                } else if s == 1 && req == 4 {
                    val_known_multiple_of(air, func, val_def_inst, *lhs, 2, depth + 1)
                } else {
                    false
                }
            } else {
                false
            }
        }
        AirInst::BinOp {
            op: BinOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            val_known_multiple_of(air, func, val_def_inst, *lhs, req, depth + 1)
                || val_known_multiple_of(air, func, val_def_inst, *rhs, req, depth + 1)
                || (req == 4
                    && val_known_multiple_of(air, func, val_def_inst, *lhs, 2, depth + 1)
                    && val_known_multiple_of(air, func, val_def_inst, *rhs, 2, depth + 1))
        }
        AirInst::BinOp {
            op: BinOp::Add | BinOp::Sub | BinOp::Or,
            lhs,
            rhs,
            ..
        } => {
            val_known_multiple_of(air, func, val_def_inst, *lhs, req, depth + 1)
                && val_known_multiple_of(air, func, val_def_inst, *rhs, req, depth + 1)
        }
        AirInst::BinOp {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } => {
            const_i64(air, func, *lhs).is_some_and(|m| ((m as u64) & u64::from(req - 1)) == 0)
                || const_i64(air, func, *rhs)
                    .is_some_and(|m| ((m as u64) & u64::from(req - 1)) == 0)
                || val_known_multiple_of(air, func, val_def_inst, *lhs, req, depth + 1)
                || val_known_multiple_of(air, func, val_def_inst, *rhs, req, depth + 1)
        }
        AirInst::Select {
            true_val,
            false_val,
            ..
        } => {
            val_known_multiple_of(air, func, val_def_inst, *true_val, req, depth + 1)
                && val_known_multiple_of(air, func, val_def_inst, *false_val, req, depth + 1)
        }
        _ => false,
    }
}

/// Returns `Some(delta_mod_m)` when every dynamic GEP step is statically proven to be a
/// multiple of `modulus` bytes (where `modulus` is a power of two <= 16), so the GEP shifts
/// alignment modulo `modulus` by `delta_mod_m` (`0..modulus`).
/// Returns `None` if any dynamic step has unknown modulo-`modulus` alignment.
pub fn gep_step_align_rem(
    air: &AirModule,
    func: &AirFunction,
    val_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    base_id: ValueId,
    source_elem_ty: Option<TypeId>,
    indices: &[ValueId],
    modulus: u32,
) -> Option<u8> {
    debug_assert!(modulus.is_power_of_two() && modulus <= 16);
    let mut probe_ty = match source_elem_ty {
        Some(t) => t,
        None => {
            let bv = air.resolve_value(func, base_id).ok()?;
            match air.get_type(bv.ty) {
                Ok(AirType::Pointer {
                    pointee: Some(pt), ..
                }) => *pt,
                _ => return None,
            }
        }
    };
    let dyn_step_mod_zero = |stride: u32, idx_val: ValueId| -> bool {
        let g = if stride == 0 {
            modulus
        } else {
            (1u32 << stride.trailing_zeros()).min(modulus)
        };
        let req = modulus / g;
        req <= 1 || val_known_multiple_of(air, func, val_def_inst, idx_val, req, 0)
    };
    let mut acc_const: i64 = 0;
    for (step, &idx_val) in indices.iter().enumerate() {
        if step == 0 {
            let (stride, _) = air.type_layout(probe_ty, 0).ok()?;
            if let Some(cidx) = const_i64(air, func, idx_val) {
                acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
            } else if !dyn_step_mod_zero(stride, idx_val) {
                return None;
            }
        } else {
            match air.get_type(probe_ty) {
                Ok(AirType::Struct { .. }) => {
                    let field_idx = const_u32(air, func, idx_val)?;
                    let (foff, fty) = air.struct_field_offset(probe_ty, field_idx).ok()?;
                    acc_const = acc_const.wrapping_add(foff as i64);
                    probe_ty = fty;
                }
                Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                    let elem = *elem;
                    let (stride, _) = air.type_layout(elem, 0).ok()?;
                    if let Some(cidx) = const_i64(air, func, idx_val) {
                        acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                    } else if !dyn_step_mod_zero(stride, idx_val) {
                        return None;
                    }
                    probe_ty = elem;
                }
                _ => return None,
            }
        }
    }
    Some((acc_const & i64::from(modulus - 1)) as u8)
}

/// Returns true when a memory access through `ptr` with LLVM alignment `align` is guaranteed
/// to be 4-byte aligned (either statically proven by `ptr_align4`, or explicitly annotated
/// `align >= 4` without any statically known non-multiple-of-4 constant offset).
pub fn is_ptr_word_aligned(
    ptr_align4: &BTreeSet<ValueId>,
    ptr_misaligned4: &BTreeSet<ValueId>,
    ptr: ValueId,
    align: u32,
) -> bool {
    ptr_align4.contains(&ptr) || (align >= 4 && !ptr_misaligned4.contains(&ptr))
}

/// Evaluate the exact constant byte offset delta of a GEP when every index is a
/// compile-time integer constant (overflow-checked). Returns `None` if any index
/// is dynamic, overflows `i64`, or layout fails.
pub fn try_const_gep_byte_offset(
    air: &AirModule,
    func: &AirFunction,
    base: ValueId,
    source_elem_ty: Option<TypeId>,
    indices: &[ValueId],
) -> Option<i64> {
    let mut probe_ty = match source_elem_ty {
        Some(ty) => ty,
        None => {
            let bv = air.resolve_value(func, base).ok()?;
            match air.get_type(bv.ty) {
                Ok(AirType::Pointer {
                    pointee: Some(pt), ..
                }) => *pt,
                _ => return None,
            }
        }
    };
    let mut acc_const: i64 = 0;
    for (step, &idx_val) in indices.iter().enumerate() {
        if step == 0 {
            let (stride, _) = air.type_layout(probe_ty, 0).ok()?;
            let cidx = const_i64(air, func, idx_val)?;
            let delta = cidx.checked_mul(stride as i64)?;
            acc_const = acc_const.checked_add(delta)?;
        } else {
            match air.get_type(probe_ty) {
                Ok(AirType::Struct { .. }) => {
                    let field_idx = const_u32(air, func, idx_val)?;
                    let (foff, fty) = air.struct_field_offset(probe_ty, field_idx).ok()?;
                    acc_const = acc_const.checked_add(foff as i64)?;
                    probe_ty = fty;
                }
                Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                    let elem = *elem;
                    let (stride, _) = air.type_layout(elem, 0).ok()?;
                    let cidx = const_i64(air, func, idx_val)?;
                    let delta = cidx.checked_mul(stride as i64)?;
                    acc_const = acc_const.checked_add(delta)?;
                    probe_ty = elem;
                }
                _ => return None,
            }
        }
    }
    Some(acc_const)
}

/// Evaluate the constant byte offset delta of a GEP using wrapping arithmetic
/// (matching LLVM GEP offset propagation for constant-offset pointer tracking).
pub fn try_const_gep_delta(
    air: &AirModule,
    func: &AirFunction,
    base_id: ValueId,
    source_elem_ty: Option<TypeId>,
    indices: &[ValueId],
) -> Option<i64> {
    if indices.is_empty() {
        return Some(0);
    }
    let mut cur_ty = match source_elem_ty {
        Some(t) => t,
        None => {
            let bv = air.resolve_value(func, base_id).ok()?;
            match air.get_type(bv.ty).ok()? {
                AirType::Pointer {
                    pointee: Some(pt), ..
                } => *pt,
                _ => return None,
            }
        }
    };
    let mut acc: i64 = 0;
    for (step, &idx_val) in indices.iter().enumerate() {
        if step == 0 {
            let (stride, _) = air.type_layout(cur_ty, 0).ok()?;
            let cidx = const_i64(air, func, idx_val)?;
            acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
        } else {
            match air.get_type(cur_ty).ok()? {
                AirType::Struct { .. } => {
                    let field_idx = const_u32(air, func, idx_val)?;
                    let (foff, fty) = air.struct_field_offset(cur_ty, field_idx).ok()?;
                    acc = acc.wrapping_add(foff as i64);
                    cur_ty = fty;
                }
                AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                    let elem = *elem;
                    let (stride, _) = air.type_layout(elem, 0).ok()?;
                    let cidx = const_i64(air, func, idx_val)?;
                    acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
                    cur_ty = elem;
                }
                _ => return None,
            }
        }
    }
    Some(acc)
}

/// Monotone fixed-point dataflow analysis proving pointer alignment modulo 4.
pub fn compute_ptr_align4(
    air: &AirModule,
    func: &AirFunction,
    val_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    is_helper_fn: bool,
    param_hints: &HashMap<ValueId, ParamAlignHint>,
) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
    compute_ptr_align_mod(air, func, val_def_inst, is_helper_fn, param_hints, 4)
}

/// Monotone fixed-point dataflow analysis proving pointer alignment modulo `modulus`
/// (`modulus` power of two in `2..=16`). Returns `(aligned, misaligned)`.
pub fn compute_ptr_align_mod(
    air: &AirModule,
    func: &AirFunction,
    val_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    is_helper_fn: bool,
    param_hints: &HashMap<ValueId, ParamAlignHint>,
    modulus: u32,
) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
    debug_assert!(modulus.is_power_of_two() && (2..=16).contains(&modulus));
    let mod_mask = (modulus - 1) as u8;
    let join = |a: Option<PtrAlignMod>, b: Option<PtrAlignMod>| -> Option<PtrAlignMod> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(PtrAlignMod::Exact(x)), Some(PtrAlignMod::Exact(y))) if x == y => {
                Some(PtrAlignMod::Exact(x))
            }
            (Some(PtrAlignMod::Misaligned), _) | (_, Some(PtrAlignMod::Misaligned)) => {
                Some(PtrAlignMod::Misaligned)
            }
            (Some(PtrAlignMod::Exact(r)), _) | (_, Some(PtrAlignMod::Exact(r))) if r != 0 => {
                Some(PtrAlignMod::Misaligned)
            }
            _ => Some(PtrAlignMod::Unknown),
        }
    };
    let apply_gep = |base_st: Option<PtrAlignMod>, step_rem: Option<u8>| -> Option<PtrAlignMod> {
        match (base_st, step_rem) {
            (Some(PtrAlignMod::Exact(b)), Some(d)) => Some(PtrAlignMod::Exact((b + d) & mod_mask)),
            (Some(PtrAlignMod::Misaligned), _) => Some(PtrAlignMod::Misaligned),
            (Some(PtrAlignMod::Unknown), _) => Some(PtrAlignMod::Unknown),
            (Some(PtrAlignMod::Exact(_)), None) => Some(PtrAlignMod::Unknown),
            (None, Some(_)) => None,
            (None, None) => Some(PtrAlignMod::Unknown),
        }
    };

    let mut state: HashMap<ValueId, Option<PtrAlignMod>> = HashMap::new();
    let mut agg_align: HashMap<ValueId, Option<PtrAlignMod>> = HashMap::new();
    let mut alloca_ids: BTreeSet<ValueId> = BTreeSet::new();
    let mut ptr_parents: HashMap<ValueId, Vec<ValueId>> = HashMap::new();

    for (i, &pty) in func.param_tys.iter().enumerate() {
        if matches!(air.get_type(pty), Ok(AirType::Pointer { .. })) {
            let vid = func.arg_value_base + i;
            let init_st = if is_helper_fn {
                match param_hints.get(&vid).copied() {
                    Some(ParamAlignHint::Const(c)) => {
                        PtrAlignMod::Exact((c & i64::from(mod_mask)) as u8)
                    }
                    Some(ParamAlignHint::WordAligned) if modulus <= 4 => PtrAlignMod::Exact(0),
                    Some(ParamAlignHint::WordAligned) | Some(ParamAlignHint::Unknown) | None => {
                        PtrAlignMod::Unknown
                    }
                }
            } else {
                PtrAlignMod::Exact(0)
            };
            state.insert(vid, Some(init_st));
        }
    }
    for gv in &air.globals {
        state.insert(gv.value_id, Some(PtrAlignMod::Exact(0)));
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Alloca { result, .. } => {
                    alloca_ids.insert(*result);
                    state.insert(*result, Some(PtrAlignMod::Exact(0)));
                }
                AirInst::Gep { result, base, .. } => {
                    ptr_parents.entry(*result).or_default().push(*base);
                }
                AirInst::Cast {
                    result,
                    op: CastOp::BitCast | CastOp::AddrSpaceCast,
                    operand,
                    ..
                } => {
                    ptr_parents.entry(*result).or_default().push(*operand);
                }
                AirInst::Freeze { result, ty, val }
                    if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                {
                    ptr_parents.entry(*result).or_default().push(*val);
                }
                AirInst::Select {
                    result,
                    ty,
                    true_val,
                    false_val,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                    let e = ptr_parents.entry(*result).or_default();
                    e.push(*true_val);
                    e.push(*false_val);
                }
                AirInst::Phi {
                    result,
                    ty,
                    incoming,
                } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                    let e = ptr_parents.entry(*result).or_default();
                    for &(v, _) in incoming {
                        e.push(v);
                    }
                }
                AirInst::Cast {
                    result,
                    op: CastOp::IntToPtr,
                    ..
                } => {
                    state.insert(*result, Some(PtrAlignMod::Unknown));
                }
                AirInst::Call {
                    result: Some(res),
                    ty,
                    ..
                } => {
                    if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                        state.insert(*res, Some(PtrAlignMod::Unknown));
                    }
                }
                _ => {}
            }
        }
    }
    let mod_len = air.module_values.len();
    for (vid, v) in air.module_values.iter().enumerate().chain(
        func.local_values
            .iter()
            .enumerate()
            .map(|(i, v)| (mod_len + i, v)),
    ) {
        match &v.kind {
            AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                ptr_parents.entry(vid).or_default().push(*base);
            }
            AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                ptr_parents.entry(vid).or_default().push(*val);
            }
            _ => {}
        }
    }

    // Collect all reachable alloca roots plus whether any non-alloca root is reachable.
    let find_alloca_roots = |start: ValueId| -> (Vec<ValueId>, bool) {
        let mut roots = Vec::new();
        let mut has_non_alloca = false;
        let mut seen = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if alloca_ids.contains(&cur) {
                roots.push(cur);
                continue;
            }
            if let Some(ps) = ptr_parents.get(&cur) {
                if !ps.is_empty() {
                    for &p in ps {
                        stack.push(p);
                    }
                    continue;
                }
            }
            has_non_alloca = true;
        }
        (roots, has_non_alloca)
    };

    let mut alloca_stored_align: HashMap<ValueId, Option<PtrAlignMod>> = HashMap::new();
    let mut ptr_cache = TypeContainsPtrCache::default();
    let phi_count: usize = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i, AirInst::Phi { .. }))
        .count();
    let max_iters = (func.blocks.len() * 4 + phi_count * 2).clamp(32, 1024);
    let mut converged = false;

    for _ in 0..max_iters {
        let mut changed = false;

        // Constant GEPs and casts (module and function local).
        for (vid, v) in air.module_values.iter().enumerate().chain(
            func.local_values
                .iter()
                .enumerate()
                .map(|(i, v)| (mod_len + i, v)),
        ) {
            let next = match &v.kind {
                AirValueKind::Const(AirConst::ConstGep {
                    source_elem_ty,
                    base,
                    indices,
                }) => apply_gep(
                    state.get(base).copied().flatten(),
                    gep_step_align_rem(
                        air,
                        func,
                        val_def_inst,
                        *base,
                        *source_elem_ty,
                        indices,
                        modulus,
                    ),
                ),
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    state.get(val).copied().flatten()
                }
                _ => continue,
            };
            let cur = state.get(&vid).copied().flatten();
            let merged = join(cur, next);
            if merged != cur {
                state.insert(vid, merged);
                changed = true;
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
                        let next = apply_gep(
                            state.get(base).copied().flatten(),
                            gep_step_align_rem(
                                air,
                                func,
                                val_def_inst,
                                *base,
                                *source_elem_ty,
                                indices,
                                modulus,
                            ),
                        );
                        let cur = state.get(result).copied().flatten();
                        let merged = join(cur, next);
                        if merged != cur {
                            state.insert(*result, merged);
                            changed = true;
                        }
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        let next = state.get(operand).copied().flatten();
                        let cur = state.get(result).copied().flatten();
                        let merged = join(cur, next);
                        if merged != cur {
                            state.insert(*result, merged);
                            changed = true;
                        }
                    }
                    AirInst::Freeze { result, ty, val } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            let next = state.get(val).copied().flatten();
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        } else if type_contains_pointer_cached(air, *ty, 0, &mut ptr_cache) {
                            let next = agg_align.get(val).copied().flatten();
                            let cur = agg_align.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                agg_align.insert(*result, merged);
                                changed = true;
                            }
                        }
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            let next = join(
                                state.get(true_val).copied().flatten(),
                                state.get(false_val).copied().flatten(),
                            );
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        } else if type_contains_pointer_cached(air, *ty, 0, &mut ptr_cache) {
                            let next = join(
                                agg_align.get(true_val).copied().flatten(),
                                agg_align.get(false_val).copied().flatten(),
                            );
                            let cur = agg_align.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                agg_align.insert(*result, merged);
                                changed = true;
                            }
                        }
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            let mut acc = None;
                            for &(v, _) in incoming {
                                acc = join(acc, state.get(&v).copied().flatten());
                            }
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, acc);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        } else if type_contains_pointer_cached(air, *ty, 0, &mut ptr_cache) {
                            let mut acc = None;
                            for &(v, _) in incoming {
                                acc = join(acc, agg_align.get(&v).copied().flatten());
                            }
                            let cur = agg_align.get(result).copied().flatten();
                            let merged = join(cur, acc);
                            if merged != cur {
                                agg_align.insert(*result, merged);
                                changed = true;
                            }
                        }
                    }
                    AirInst::InsertValue {
                        result, agg, elem, ..
                    } => {
                        let mut next = agg_align.get(agg).copied().flatten();
                        if let Ok(ev) = air.resolve_value(func, *elem) {
                            if matches!(air.get_type(ev.ty), Ok(AirType::Pointer { .. })) {
                                next = join(next, state.get(elem).copied().flatten());
                            } else if type_contains_pointer_cached(air, ev.ty, 0, &mut ptr_cache) {
                                next = join(next, agg_align.get(elem).copied().flatten());
                            }
                        }
                        let cur = agg_align.get(result).copied().flatten();
                        let merged = join(cur, next);
                        if merged != cur {
                            agg_align.insert(*result, merged);
                            changed = true;
                        }
                    }
                    AirInst::ExtractValue {
                        result, ty, agg, ..
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            let next = agg_align
                                .get(agg)
                                .copied()
                                .flatten()
                                .or(Some(PtrAlignMod::Unknown));
                            let cur = state.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                state.insert(*result, merged);
                                changed = true;
                            }
                        } else if type_contains_pointer_cached(air, *ty, 0, &mut ptr_cache) {
                            let next = agg_align
                                .get(agg)
                                .copied()
                                .flatten()
                                .or(Some(PtrAlignMod::Unknown));
                            let cur = agg_align.get(result).copied().flatten();
                            let merged = join(cur, next);
                            if merged != cur {
                                agg_align.insert(*result, merged);
                                changed = true;
                            }
                        }
                    }
                    AirInst::Store { ptr, val, .. } => {
                        if let Ok(v) = air.resolve_value(func, *val) {
                            let stored_st =
                                if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                    Some(state.get(val).copied().flatten())
                                } else if type_contains_pointer_cached(air, v.ty, 0, &mut ptr_cache)
                                {
                                    Some(
                                        agg_align
                                            .get(val)
                                            .copied()
                                            .flatten()
                                            .or(Some(PtrAlignMod::Unknown)),
                                    )
                                } else {
                                    None
                                };
                            if let Some(next) = stored_st {
                                let (roots, _) = find_alloca_roots(*ptr);
                                for root in roots {
                                    let cur = alloca_stored_align.get(&root).copied().flatten();
                                    let merged = join(cur, next);
                                    if merged != cur {
                                        alloca_stored_align.insert(root, merged);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Load {
                        result, ty, ptr, ..
                    } => {
                        let is_ptr = matches!(air.get_type(*ty), Ok(AirType::Pointer { .. }));
                        if is_ptr || type_contains_pointer_cached(air, *ty, 0, &mut ptr_cache) {
                            let (roots, has_non_alloca) = find_alloca_roots(*ptr);
                            let mut next = if has_non_alloca || roots.is_empty() {
                                Some(PtrAlignMod::Unknown)
                            } else {
                                None
                            };
                            for root in roots {
                                next = join(next, alloca_stored_align.get(&root).copied().flatten());
                            }
                            if is_ptr {
                                let cur = state.get(result).copied().flatten();
                                let merged = join(cur, next);
                                if merged != cur {
                                    state.insert(*result, merged);
                                    changed = true;
                                }
                            } else {
                                let cur = agg_align.get(result).copied().flatten();
                                let merged = join(cur, next);
                                if merged != cur {
                                    agg_align.insert(*result, merged);
                                    changed = true;
                                }
                            }
                        }
                    }
                    AirInst::Call { callee, args, .. } => {
                        if let Some(cname) = callee_name(air, func, *callee) {
                            if (cname.starts_with("llvm.memcpy.")
                                || cname.starts_with("llvm.memmove."))
                                && args.len() >= 2
                            {
                                let (dst_roots, _) = find_alloca_roots(args[0]);
                                if !dst_roots.is_empty() {
                                    let (src_roots, src_non_alloca) = find_alloca_roots(args[1]);
                                    let mut src_st = if src_non_alloca || src_roots.is_empty() {
                                        Some(PtrAlignMod::Unknown)
                                    } else {
                                        None
                                    };
                                    for sr in src_roots {
                                        src_st = join(
                                            src_st,
                                            alloca_stored_align.get(&sr).copied().flatten(),
                                        );
                                    }
                                    if src_st.is_some() {
                                        for dr in dst_roots {
                                            let cur =
                                                alloca_stored_align.get(&dr).copied().flatten();
                                            let merged = join(cur, src_st);
                                            if merged != cur {
                                                alloca_stored_align.insert(dr, merged);
                                                changed = true;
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
        if !changed {
            converged = true;
            break;
        }
    }

    let mut aligned = BTreeSet::new();
    let mut misaligned = BTreeSet::new();
    for (vid, st) in state {
        match st {
            Some(PtrAlignMod::Exact(0)) if converged => {
                aligned.insert(vid);
            }
            Some(PtrAlignMod::Exact(r)) if r != 0 => {
                misaligned.insert(vid);
            }
            Some(PtrAlignMod::Misaligned) => {
                misaligned.insert(vid);
            }
            _ => {}
        }
    }
    (aligned, misaligned)
}
