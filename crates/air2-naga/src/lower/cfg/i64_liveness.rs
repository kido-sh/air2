// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! 64-bit integer high-word liveness and provably-zero upper-word analysis.

use std::collections::BTreeSet;

use air2_core::air_ir::{AirConst, AirInst, AirType, AirValue, AirValueKind, BinOp, CastOp, ValueId};
use air2_core::caps::SubgroupMatrixTier;

use crate::lower::{LowerCtx, PtrBase};

impl<'a> LowerCtx<'a> {
    fn const_has_i64_hi(&self, vid: ValueId) -> bool {
        let Ok(v) = self.air.resolve_value(self.func, vid) else {
            return false;
        };
        if !matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))) {
            return false;
        }
        matches!(v.kind, AirValueKind::Const(AirConst::Int(n)) if (n >> 32) != 0)
    }

    pub(super) fn compute_i64_needs_hi(&mut self) {
        self.i64_needs_hi.clear();
        self.i64_zero_hi_vals.clear();
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;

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
            parts.len() >= 6
                && matches!((parts[2], parts[4]), ("s", "f") | ("s", "s") | ("u", "s"))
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
                self.air.resolve_value(self.func, callee).ok().map(|v| &v.kind),
                Some(AirValueKind::Function(ci)) if self.helpers.contains_key(ci)
            )
        };

        // Track `i64` values consumed by operations that inspect upper 32 bits.
        let mut i64_hi_consumers: BTreeSet<ValueId> = BTreeSet::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::BinOp {
                        ty,
                        op: BinOp::LShr | BinOp::AShr | BinOp::Shl,
                        lhs,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        i64_hi_consumers.insert(*lhs);
                    }
                    AirInst::Store { val, .. } => {
                        if self
                            .air
                            .resolve_value(self.func, *val)
                            .ok()
                            .is_some_and(|v| matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))))
                        {
                            i64_hi_consumers.insert(*val);
                        }
                    }
                    AirInst::Cast {
                        op: CastOp::BitCast,
                        operand,
                        ..
                    } => {
                        if self
                            .air
                            .resolve_value(self.func, *operand)
                            .ok()
                            .is_some_and(|v| matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))))
                        {
                            i64_hi_consumers.insert(*operand);
                        }
                    }
                    AirInst::Cmp { lhs, rhs, .. } => {
                        if self
                            .air
                            .resolve_value(self.func, *lhs)
                            .ok()
                            .is_some_and(|v| matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))))
                        {
                            i64_hi_consumers.insert(*lhs);
                            i64_hi_consumers.insert(*rhs);
                        }
                    }
                    AirInst::Call { callee, args, .. } => {
                        if let Some(cname) = self.callee_name(*callee) {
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
                                    if self
                                        .air
                                        .resolve_value(self.func, a)
                                        .ok()
                                        .is_some_and(|v| {
                                            matches!(self.air.get_type(v.ty), Ok(AirType::Int(64)))
                                        })
                                    {
                                        i64_hi_consumers.insert(a);
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Ret { val: Some(v) } => {
                        if self
                            .air
                            .resolve_value(self.func, *v)
                            .ok()
                            .is_some_and(|val| {
                                matches!(self.air.get_type(val.ty), Ok(AirType::Int(64)))
                            })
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
            for bb in self.func.blocks.iter().rev() {
                for inst in bb.insts.iter().rev() {
                    match inst {
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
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
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && i64_hi_consumers.contains(result) =>
                        {
                            changed |= i64_hi_consumers.insert(*true_val);
                            changed |= i64_hi_consumers.insert(*false_val);
                        }
                        AirInst::Freeze { result, ty, val }
                            if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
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
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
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
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && i64_hi_consumers.contains(result) =>
                        {
                            if let Some(cname) = self.callee_name(*callee) {
                                if is_signed_i64_math_intrinsic(cname)
                                    || is_unsigned_i64_math_intrinsic(cname)
                                    || cname.starts_with("air.convert.")
                                    || cname.starts_with("air.simd_")
                                    || cname.starts_with("air.quad_")
                                {
                                    for &a in args {
                                        if self
                                            .air
                                            .resolve_value(self.func, a)
                                            .ok()
                                            .is_some_and(|v| {
                                                matches!(
                                                    self.air.get_type(v.ty),
                                                    Ok(AirType::Int(64))
                                                )
                                            })
                                        {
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
        for &vid in self.arg_i64_hi.keys() {
            self.i64_needs_hi.insert(vid);
        }
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Call {
                        result: Some(res),
                        ty,
                        callee,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        let is_outlined_helper = matches!(
                            self.air.resolve_value(self.func, *callee),
                            Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) if self.helpers.contains_key(ci)
                        );
                        if is_outlined_helper {
                            self.i64_needs_hi.insert(*res);
                        } else if let Some(cname) = self.callee_name(*callee) {
                            let is_ballot = !baseline
                                && (cname == "air.simd_ballot"
                                    || cname.starts_with("air.simd_ballot."));
                            let is_bitrev =
                                cname.contains("bitreverse") || cname.contains("reverse_bits");
                            let is_signed_prod = is_signed_i64_convert(cname)
                                || is_signed_i64_math_intrinsic(cname);
                            if is_ballot
                                || is_bitrev
                                || (is_signed_prod && i64_hi_consumers.contains(res))
                            {
                                self.i64_needs_hi.insert(*res);
                            }
                        }
                    }
                    AirInst::Cast {
                        result,
                        ty,
                        op: CastOp::BitCast,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        self.i64_needs_hi.insert(*result);
                    }
                    AirInst::Cast {
                        result,
                        ty,
                        op: CastOp::SExt | CastOp::FpToSi,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        self.i64_needs_hi.insert(*result);
                    }
                    AirInst::Load {
                        result, ty, ptr, ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        let is_local =
                            matches!(self.ptr_bases.get(ptr), Some(PtrBase::Local { .. }));
                        if is_local || i64_hi_consumers.contains(result) {
                            self.i64_needs_hi.insert(*result);
                        }
                    }
                    AirInst::BinOp {
                        result,
                        ty,
                        op: BinOp::Shl,
                        rhs,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        if self.const_u64(*rhs) != Some(0) {
                            self.i64_needs_hi.insert(*result);
                        }
                    }
                    AirInst::BinOp {
                        result,
                        ty,
                        op: BinOp::Mul | BinOp::Add | BinOp::Sub | BinOp::SDiv | BinOp::SRem,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                        && i64_hi_consumers.contains(result) =>
                    {
                        self.i64_needs_hi.insert(*result);
                    }
                    _ => {}
                }
            }
        }

        // Fixed-point forward propagation through i64 PHIs, Selects, Freezes, BinOps, and Calls.
        loop {
            let mut changed = false;
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    match inst {
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && !self.i64_needs_hi.contains(result) =>
                        {
                            if incoming.iter().any(|&(v, _)| {
                                self.i64_needs_hi.contains(&v) || self.const_has_i64_hi(v)
                            }) {
                                self.i64_needs_hi.insert(*result);
                                changed = true;
                            }
                        }
                        AirInst::Select {
                            result,
                            ty,
                            true_val,
                            false_val,
                            ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && !self.i64_needs_hi.contains(result) =>
                        {
                            if self.i64_needs_hi.contains(true_val)
                                || self.const_has_i64_hi(*true_val)
                                || self.i64_needs_hi.contains(false_val)
                                || self.const_has_i64_hi(*false_val)
                            {
                                self.i64_needs_hi.insert(*result);
                                changed = true;
                            }
                        }
                        AirInst::Freeze { result, ty, val }
                            if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                                && !self.i64_needs_hi.contains(result) =>
                        {
                            if self.i64_needs_hi.contains(val) || self.const_has_i64_hi(*val) {
                                self.i64_needs_hi.insert(*result);
                                changed = true;
                            }
                        }
                        AirInst::BinOp {
                            result,
                            ty,
                            op,
                            lhs,
                            rhs,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && !self.i64_needs_hi.contains(result) =>
                        {
                            let l_hi = self.i64_needs_hi.contains(lhs) || self.const_has_i64_hi(*lhs);
                            let r_hi = self.i64_needs_hi.contains(rhs) || self.const_has_i64_hi(*rhs);
                            let produces_hi = match op {
                                BinOp::And => l_hi && r_hi,
                                BinOp::Or | BinOp::Xor => l_hi || r_hi,
                                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                                    l_hi || r_hi || i64_hi_consumers.contains(result)
                                }
                                BinOp::SDiv | BinOp::SRem => i64_hi_consumers.contains(result),
                                BinOp::LShr => {
                                    l_hi && !matches!(self.const_u64(*rhs), Some(c) if c >= 32)
                                }
                                BinOp::AShr => l_hi,
                                BinOp::Shl => self.const_u64(*rhs) != Some(0) || l_hi,
                                _ => false,
                            };
                            if produces_hi {
                                self.i64_needs_hi.insert(*result);
                                changed = true;
                            }
                        }
                        AirInst::Call {
                            result: Some(result),
                            ty,
                            callee,
                            args,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && !self.i64_needs_hi.contains(result) =>
                        {
                            if let Some(cname) = self.callee_name(*callee) {
                                if is_signed_i64_math_intrinsic(cname)
                                    || is_unsigned_i64_math_intrinsic(cname)
                                    || cname.starts_with("air.convert.")
                                    || cname.starts_with("air.simd_")
                                    || cname.starts_with("air.quad_")
                                {
                                    let any_arg_hi = args.iter().any(|&a| {
                                        self.i64_needs_hi.contains(&a) || self.const_has_i64_hi(a)
                                    });
                                    if any_arg_hi {
                                        self.i64_needs_hi.insert(*result);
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
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    match inst {
                        AirInst::Cast {
                            result,
                            ty,
                            op: CastOp::ZExt | CastOp::FpToUi,
                            ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                            changed |= self.i64_zero_hi_vals.insert(*result);
                        }
                        AirInst::BinOp {
                            result,
                            ty,
                            op,
                            lhs,
                            rhs,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                            let is_zero = match op {
                                BinOp::UDiv | BinOp::URem => true,
                                BinOp::LShr => {
                                    self.const_u64(*rhs).is_some_and(|c| c >= 32)
                                        || self.is_i64_provably_zero_hi(*lhs)
                                }
                                BinOp::AShr => self.is_i64_provably_zero_hi(*lhs),
                                BinOp::And => {
                                    self.is_i64_provably_zero_hi(*lhs)
                                        || self.is_i64_provably_zero_hi(*rhs)
                                }
                                BinOp::Or | BinOp::Xor => {
                                    self.is_i64_provably_zero_hi(*lhs)
                                        && self.is_i64_provably_zero_hi(*rhs)
                                }
                                _ => false,
                            };
                            if is_zero {
                                changed |= self.i64_zero_hi_vals.insert(*result);
                            }
                        }
                        AirInst::Freeze { result, ty, val }
                            if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) =>
                        {
                            if self.is_i64_provably_zero_hi(*val) {
                                changed |= self.i64_zero_hi_vals.insert(*result);
                            }
                        }
                        AirInst::Select {
                            result,
                            ty,
                            true_val,
                            false_val,
                            ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                            if self.is_i64_provably_zero_hi(*true_val)
                                && self.is_i64_provably_zero_hi(*false_val)
                            {
                                changed |= self.i64_zero_hi_vals.insert(*result);
                            }
                        }
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64)))
                            && !incoming.is_empty() =>
                        {
                            if incoming
                                .iter()
                                .all(|&(v, _)| self.is_i64_provably_zero_hi(v))
                            {
                                changed |= self.i64_zero_hi_vals.insert(*result);
                            }
                        }
                        AirInst::Call {
                            result: Some(result),
                            ty,
                            callee,
                            args,
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                            if let Some(cname) = self.callee_name(*callee) {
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
                                        self.air
                                            .resolve_value(self.func, a)
                                            .ok()
                                            .is_none_or(|v| {
                                                !matches!(
                                                    self.air.get_type(v.ty),
                                                    Ok(AirType::Int(64))
                                                ) || self.is_i64_provably_zero_hi(a)
                                            })
                                    });
                                let is_u_math = is_intrinsic
                                    && is_unsigned_i64_math_intrinsic(cname)
                                    && !args.is_empty()
                                    && args.iter().all(|&a| self.is_i64_provably_zero_hi(a));
                                if is_bit_count || is_u_conv || is_u_math {
                                    changed |= self.i64_zero_hi_vals.insert(*result);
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
    }
}
