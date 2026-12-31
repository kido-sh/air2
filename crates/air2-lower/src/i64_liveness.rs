// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! 64-bit integer high-word liveness and provably-zero upper-word analysis.

use std::collections::{BTreeMap, BTreeSet};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind, BinOp, CastOp,
    ValueId,
};

use crate::air_util::{callee_name, const_u64};

/// Result of 64-bit integer high-word liveness analysis for a single function.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct I64LivenessResult {
    /// `AirType::Int(64)` SSA values that may carry non-zero bits in `[32..63]`.
    pub needs_hi: BTreeSet<ValueId>,
    /// `AirType::Int(64)` SSA values whose upper 32 bits are provably zero (`[0, 2^32 - 1]`).
    pub zero_hi_vals: BTreeSet<ValueId>,
}

/// Returns true if an `AirType::Int(64)` value is provably in `[0, 2^32 - 1]`
/// (upper 32 bits are statically guaranteed to be zero).
pub fn is_i64_provably_zero_hi(
    air: &AirModule,
    func: &AirFunction,
    zero_hi_vals: &BTreeSet<ValueId>,
    vid: ValueId,
) -> bool {
    if let Ok(v) = air.resolve_value(func, vid) {
        if matches!(air.get_type(v.ty), Ok(AirType::Int(64))) {
            match v.kind {
                AirValueKind::Const(AirConst::Null) => return true,
                AirValueKind::Const(AirConst::Int(n)) => return (n >> 32) == 0,
                _ => {}
            }
        }
    }
    zero_hi_vals.contains(&vid)
}

fn const_has_i64_hi(air: &AirModule, func: &AirFunction, vid: ValueId) -> bool {
    let Ok(v) = air.resolve_value(func, vid) else {
        return false;
    };
    if !matches!(air.get_type(v.ty), Ok(AirType::Int(64))) {
        return false;
    }
    matches!(v.kind, AirValueKind::Const(AirConst::Int(n)) if (n >> 32) != 0)
}

/// Compute which `AirType::Int(64)` SSA values in `func` need upper-32-bit tracking
/// and which have provably-zero upper 32 bits when lowering 64-bit integers as split `u32` pairs.
pub fn compute_i64_needs_hi<F>(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
    arg_i64_hi_ids: impl IntoIterator<Item = ValueId>,
    is_local_ptr: F,
    baseline: bool,
) -> I64LivenessResult
where
    F: Fn(ValueId) -> bool,
{
    let mut i64_needs_hi: BTreeSet<ValueId> = BTreeSet::new();
    let mut i64_zero_hi_vals: BTreeSet<ValueId> = BTreeSet::new();

    let is_signed_i64_math_intrinsic = |cname: &str| -> bool {
        let stem = cname
            .strip_prefix("air.fast_")
            .or_else(|| cname.strip_prefix("air."))
            .or_else(|| cname.strip_prefix("llvm."))
            .unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        (base == "abs" && (stem.starts_with("abs.s.") || cname.starts_with("llvm.abs.")))
            || stem.starts_with("sign.s.")
            || base == "smin"
            || base == "smax"
            || stem.starts_with("min.s.")
            || stem.starts_with("max.s.")
            || stem.starts_with("clamp.s.")
    };
    let is_unsigned_i64_math_intrinsic = |cname: &str| -> bool {
        let stem = cname
            .strip_prefix("air.fast_")
            .or_else(|| cname.strip_prefix("air."))
            .or_else(|| cname.strip_prefix("llvm."))
            .unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        base == "umin"
            || base == "umax"
            || stem.starts_with("min.u.")
            || stem.starts_with("max.u.")
            || stem.starts_with("clamp.u.")
    };
    let is_signed_i64_convert = |cname: &str| -> bool {
        if !cname.starts_with("air.convert.") {
            return false;
        }
        let parts: Vec<&str> = cname.split('.').collect();
        parts.len() >= 6 && matches!((parts[2], parts[4]), ("s", "f") | ("s", "s") | ("u", "s"))
    };
    let is_zero_hi_i64_convert = |cname: &str| -> bool {
        if !cname.starts_with("air.convert.") {
            return false;
        }
        let parts: Vec<&str> = cname.split('.').collect();
        parts.len() >= 6 && matches!((parts[2], parts[4]), ("u", "f") | ("u", "u"))
    };

    let is_outlined_helper = |callee: ValueId| -> bool {
        matches!(
            air.resolve_value(func, callee).ok().map(|v| &v.kind),
            Some(AirValueKind::Function(ci)) if helpers.contains_key(ci)
        )
    };

    // Track `i64` values consumed by operations that inspect upper 32 bits.
    let mut i64_hi_consumers: BTreeSet<ValueId> = BTreeSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::BinOp {
                    ty,
                    op: BinOp::LShr | BinOp::AShr | BinOp::Shl,
                    lhs,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                    i64_hi_consumers.insert(*lhs);
                }
                AirInst::Store { val, .. } | AirInst::AtomicStore { val, .. } => {
                    if air
                        .resolve_value(func, *val)
                        .ok()
                        .is_some_and(|v| matches!(air.get_type(v.ty), Ok(AirType::Int(64))))
                    {
                        i64_hi_consumers.insert(*val);
                    }
                }
                AirInst::Cast {
                    op: CastOp::BitCast,
                    operand,
                    ..
                } => {
                    if air
                        .resolve_value(func, *operand)
                        .ok()
                        .is_some_and(|v| matches!(air.get_type(v.ty), Ok(AirType::Int(64))))
                    {
                        i64_hi_consumers.insert(*operand);
                    }
                }
                AirInst::Cmp { lhs, rhs, .. } => {
                    if air
                        .resolve_value(func, *lhs)
                        .ok()
                        .is_some_and(|v| matches!(air.get_type(v.ty), Ok(AirType::Int(64))))
                    {
                        i64_hi_consumers.insert(*lhs);
                        i64_hi_consumers.insert(*rhs);
                    }
                }
                AirInst::Switch { cond, .. } => {
                    if air
                        .resolve_value(func, *cond)
                        .ok()
                        .is_some_and(|v| matches!(air.get_type(v.ty), Ok(AirType::Int(64))))
                    {
                        i64_hi_consumers.insert(*cond);
                    }
                }
                AirInst::Call { callee, args, .. } => {
                    if let Some(cname) = callee_name(air, func, *callee) {
                        let is_intrinsic = !is_outlined_helper(*callee)
                            && (cname.starts_with("air.") || cname.starts_with("llvm."));
                        let is_bit_op = is_intrinsic
                            && (cname.contains("ctpop")
                                || cname.contains("popcount")
                                || cname.contains("cttz")
                                || cname.contains("ctz")
                                || cname.contains("ctlz")
                                || cname.contains("clz")
                                || cname.contains("bitreverse")
                                || cname.contains("reverse_bits"));
                        if is_bit_op && !args.is_empty() {
                            i64_hi_consumers.insert(args[0]);
                        } else if !is_intrinsic {
                            for &a in args {
                                if air.resolve_value(func, a).ok().is_some_and(|v| {
                                    matches!(air.get_type(v.ty), Ok(AirType::Int(64)))
                                }) {
                                    i64_hi_consumers.insert(a);
                                }
                            }
                        }
                    }
                }
                AirInst::Ret { val: Some(v) } => {
                    if air
                        .resolve_value(func, *v)
                        .ok()
                        .is_some_and(|val| matches!(air.get_type(val.ty), Ok(AirType::Int(64))))
                    {
                        i64_hi_consumers.insert(*v);
                    }
                }
                _ => {}
            }
        }
    }

    // Propagate `i64_hi_consumers` backward in reverse instruction order to a
    // full fixed point so chains of arbitrary length retain upper 32-bit spill
    // variables across basic blocks whenever their high bits are observed.
    loop {
        let mut changed = false;
        for bb in func.blocks.iter().rev() {
            for inst in bb.insts.iter().rev() {
                match inst {
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        for &(v, _) in incoming {
                            changed |= i64_hi_consumers.insert(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        changed |= i64_hi_consumers.insert(*true_val);
                        changed |= i64_hi_consumers.insert(*false_val);
                    }
                    AirInst::Freeze { result, ty, val }
                        if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                            && i64_hi_consumers.contains(result) =>
                    {
                        changed |= i64_hi_consumers.insert(*val);
                    }
                    AirInst::BinOp {
                        result,
                        ty,
                        op,
                        lhs,
                        rhs,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        match op {
                            BinOp::Add
                            | BinOp::Sub
                            | BinOp::Mul
                            | BinOp::And
                            | BinOp::Or
                            | BinOp::Xor
                            | BinOp::SDiv
                            | BinOp::SRem
                            | BinOp::UDiv
                            | BinOp::URem => {
                                changed |= i64_hi_consumers.insert(*lhs);
                                changed |= i64_hi_consumers.insert(*rhs);
                            }
                            BinOp::LShr | BinOp::AShr | BinOp::Shl => {
                                changed |= i64_hi_consumers.insert(*lhs);
                            }
                            _ => {}
                        }
                    }
                    AirInst::Call {
                        result: Some(result),
                        ty,
                        callee,
                        args,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        if let Some(cname) = callee_name(air, func, *callee) {
                            if is_signed_i64_math_intrinsic(cname)
                                || is_unsigned_i64_math_intrinsic(cname)
                                || cname.starts_with("air.convert.")
                                || cname.starts_with("air.simd_")
                                || cname.starts_with("air.quad_")
                            {
                                for &a in args {
                                    if air.resolve_value(func, a).ok().is_some_and(|v| {
                                        matches!(air.get_type(v.ty), Ok(AirType::Int(64)))
                                    }) {
                                        changed |= i64_hi_consumers.insert(a);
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
            break;
        }
    }

    // Seed direct producers of potentially non-zero upper 32 bits.
    for vid in arg_i64_hi_ids {
        i64_needs_hi.insert(vid);
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Call {
                    result: Some(res),
                    ty,
                    callee,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                    let is_helper = matches!(
                        air.resolve_value(func, *callee),
                        Ok(AirValue {
                            kind: AirValueKind::Function(ci),
                            ..
                        }) if helpers.contains_key(ci)
                    );
                    if is_helper {
                        i64_needs_hi.insert(*res);
                    } else if let Some(cname) = callee_name(air, func, *callee) {
                        let is_ballot = !baseline
                            && (cname == "air.simd_ballot"
                                || cname.starts_with("air.simd_ballot."));
                        let is_bitrev =
                            cname.contains("bitreverse") || cname.contains("reverse_bits");
                        let is_signed_prod =
                            is_signed_i64_convert(cname) || is_signed_i64_math_intrinsic(cname);
                        if is_ballot
                            || is_bitrev
                            || (is_signed_prod && i64_hi_consumers.contains(res))
                        {
                            i64_needs_hi.insert(*res);
                        }
                    }
                }
                AirInst::Cast {
                    result,
                    ty,
                    op: CastOp::BitCast,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                    i64_needs_hi.insert(*result);
                }
                AirInst::Cast {
                    result,
                    ty,
                    op: CastOp::SExt | CastOp::FpToSi,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                    && i64_hi_consumers.contains(result) =>
                {
                    i64_needs_hi.insert(*result);
                }
                AirInst::Load {
                    result, ty, ptr, ..
                }
                | AirInst::AtomicLoad {
                    result, ty, ptr, ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                    if is_local_ptr(*ptr) || i64_hi_consumers.contains(result) {
                        i64_needs_hi.insert(*result);
                    }
                }
                AirInst::BinOp {
                    result,
                    ty,
                    op: BinOp::Shl,
                    rhs,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                    if const_u64(air, func, *rhs) != Some(0) {
                        i64_needs_hi.insert(*result);
                    }
                }
                AirInst::BinOp {
                    result,
                    ty,
                    op: BinOp::Mul | BinOp::Add | BinOp::Sub | BinOp::SDiv | BinOp::SRem,
                    ..
                } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                    && i64_hi_consumers.contains(result) =>
                {
                    i64_needs_hi.insert(*result);
                }
                _ => {}
            }
        }
    }

    // Fixed-point forward propagation through i64 PHIs, Selects, Freezes, BinOps, and Calls.
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && !i64_needs_hi.contains(result) =>
                    {
                        if incoming.iter().any(|&(v, _)| {
                            i64_needs_hi.contains(&v) || const_has_i64_hi(air, func, v)
                        }) {
                            i64_needs_hi.insert(*result);
                            changed = true;
                        }
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && !i64_needs_hi.contains(result) =>
                    {
                        if i64_needs_hi.contains(true_val)
                            || const_has_i64_hi(air, func, *true_val)
                            || i64_needs_hi.contains(false_val)
                            || const_has_i64_hi(air, func, *false_val)
                        {
                            i64_needs_hi.insert(*result);
                            changed = true;
                        }
                    }
                    AirInst::Freeze { result, ty, val }
                        if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                            && !i64_needs_hi.contains(result) =>
                    {
                        if i64_needs_hi.contains(val) || const_has_i64_hi(air, func, *val) {
                            i64_needs_hi.insert(*result);
                            changed = true;
                        }
                    }
                    AirInst::BinOp {
                        result,
                        ty,
                        op,
                        lhs,
                        rhs,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && !i64_needs_hi.contains(result) =>
                    {
                        let l_hi = i64_needs_hi.contains(lhs) || const_has_i64_hi(air, func, *lhs);
                        let r_hi = i64_needs_hi.contains(rhs) || const_has_i64_hi(air, func, *rhs);
                        let produces_hi = match op {
                            BinOp::And => l_hi && r_hi,
                            BinOp::Or | BinOp::Xor => l_hi || r_hi,
                            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                                l_hi || r_hi || i64_hi_consumers.contains(result)
                            }
                            BinOp::SDiv | BinOp::SRem => i64_hi_consumers.contains(result),
                            BinOp::LShr => {
                                l_hi && !matches!(const_u64(air, func, *rhs), Some(c) if c >= 32)
                            }
                            BinOp::AShr => l_hi,
                            BinOp::Shl => const_u64(air, func, *rhs) != Some(0) || l_hi,
                            _ => false,
                        };
                        if produces_hi {
                            i64_needs_hi.insert(*result);
                            changed = true;
                        }
                    }
                    AirInst::Call {
                        result: Some(result),
                        ty,
                        callee,
                        args,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && !i64_needs_hi.contains(result) =>
                    {
                        if let Some(cname) = callee_name(air, func, *callee) {
                            if is_signed_i64_math_intrinsic(cname)
                                || is_unsigned_i64_math_intrinsic(cname)
                                || cname.starts_with("air.convert.")
                                || cname.starts_with("air.simd_")
                                || cname.starts_with("air.quad_")
                            {
                                let any_arg_hi = args.iter().any(|&a| {
                                    i64_needs_hi.contains(&a) || const_has_i64_hi(air, func, a)
                                });
                                if any_arg_hi {
                                    i64_needs_hi.insert(*result);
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
            break;
        }
    }

    // Compute `i64_zero_hi_vals`: SSA values whose upper 32 bits are provably
    // zero ([0, 2^32 - 1]), used so signed 64-bit comparisons only rewrite to
    // unsigned 32-bit comparisons when both operands are genuinely non-negative.
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Cast {
                        result,
                        ty,
                        op: CastOp::ZExt | CastOp::FpToUi,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                        changed |= i64_zero_hi_vals.insert(*result);
                    }
                    AirInst::BinOp {
                        result,
                        ty,
                        op,
                        lhs,
                        rhs,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                        let is_zero = match op {
                            BinOp::UDiv | BinOp::URem => true,
                            BinOp::LShr => {
                                const_u64(air, func, *rhs).is_some_and(|c| c >= 32)
                                    || is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *lhs)
                            }
                            BinOp::AShr => {
                                is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *lhs)
                            }
                            BinOp::And => {
                                is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *lhs)
                                    || is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *rhs)
                            }
                            BinOp::Or | BinOp::Xor => {
                                is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *lhs)
                                    && is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *rhs)
                            }
                            _ => false,
                        };
                        if is_zero {
                            changed |= i64_zero_hi_vals.insert(*result);
                        }
                    }
                    AirInst::Freeze { result, ty, val }
                        if matches!(air.get_type(*ty), Ok(AirType::Int(64))) =>
                    {
                        if is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *val) {
                            changed |= i64_zero_hi_vals.insert(*result);
                        }
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                        if is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *true_val)
                            && is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, *false_val)
                        {
                            changed |= i64_zero_hi_vals.insert(*result);
                        }
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64)))
                        && !incoming.is_empty() =>
                    {
                        if incoming
                            .iter()
                            .all(|&(v, _)| is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, v))
                        {
                            changed |= i64_zero_hi_vals.insert(*result);
                        }
                    }
                    AirInst::Call {
                        result: Some(result),
                        ty,
                        callee,
                        args,
                    } if matches!(air.get_type(*ty), Ok(AirType::Int(64))) => {
                        if let Some(cname) = callee_name(air, func, *callee) {
                            let is_intrinsic = !is_outlined_helper(*callee)
                                && (cname.starts_with("air.") || cname.starts_with("llvm."));
                            let is_bit_count = is_intrinsic
                                && (cname.contains("ctpop")
                                    || cname.contains("popcount")
                                    || cname.contains("cttz")
                                    || cname.contains("ctz")
                                    || cname.contains("ctlz")
                                    || cname.contains("clz"));
                            let is_u_conv = is_intrinsic
                                && is_zero_hi_i64_convert(cname)
                                && args.first().is_none_or(|&a| {
                                    air.resolve_value(func, a).ok().is_none_or(|v| {
                                        !matches!(air.get_type(v.ty), Ok(AirType::Int(64)))
                                            || is_i64_provably_zero_hi(
                                                air,
                                                func,
                                                &i64_zero_hi_vals,
                                                a,
                                            )
                                    })
                                });
                            let is_u_math = is_intrinsic
                                && is_unsigned_i64_math_intrinsic(cname)
                                && !args.is_empty()
                                && args.iter().all(|&a| {
                                    is_i64_provably_zero_hi(air, func, &i64_zero_hi_vals, a)
                                });
                            if is_bit_count || is_u_conv || is_u_math {
                                changed |= i64_zero_hi_vals.insert(*result);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    I64LivenessResult {
        needs_hi: i64_needs_hi,
        zero_hi_vals: i64_zero_hi_vals,
    }
}
