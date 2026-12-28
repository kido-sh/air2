// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Atomics, GEP address arithmetic, pointer provenance evaluation, and word/subword load/store lowering.

use air2_core::air_ir::{AirConst, AirType, AirValueKind, AtomicRmwOp, TypeId, ValueId};
use air2_core::error::AirError;

use super::{
    ByteOffset, LowerCtx, PtrBase, PtrInfo, MAX_MULTI_PTR_BASES, MAX_NAGA_EXPRS,
    MAX_RECURSION_DEPTH, MAX_UNROLLED_AGG_ELEMS, U16_MASK, U8_MASK,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn is_multi_ptr_eligible(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage { .. }
                | PtrBase::Workgroup { .. }
                | PtrBase::PrivateConst { .. }
                | PtrBase::Local { .. }
                | PtrBase::LocalArg { .. }
                | PtrBase::DisabledFc
                | PtrBase::Null
        )
    }

    pub(super) fn is_nullable_resource_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Texture { .. }
                | PtrBase::Sampler { .. }
                | PtrBase::AccelStruct { .. }
                | PtrBase::RayQuery { .. }
        )
    }

    pub(super) fn verify_single_origin_spill_base(
        &self,
        actual: PtrBase,
        expected: PtrBase,
        src_val: ValueId,
    ) -> Result<(), AirError> {
        if actual == expected || self.is_undef_or_poison(src_val) {
            return Ok(());
        }
        if matches!(actual, PtrBase::Null | PtrBase::DisabledFc)
            && Self::is_nullable_resource_base(expected)
        {
            return Ok(());
        }
        Err(AirError::Lower(format!(
            "internal error: single-origin pointer spill base mismatch ({actual:?} into {expected:?})"
        )))
    }

    /// Return the static `u32` word count for fixed-size array bases (`Local`, `LocalArg`,
    /// `Workgroup`, `PrivateConst`), or `None` for runtime-sized storage / non-array bases.
    pub(super) fn fixed_word_len(&self, base: PtrBase) -> Option<u32> {
        let ty_handle = match base {
            PtrBase::Local { local } => self.naga_fn.local_variables[local].ty,
            PtrBase::LocalArg { num_words, .. } => return Some(num_words),
            PtrBase::Workgroup { global, .. } | PtrBase::PrivateConst { global } => {
                self.module.global_variables[global].ty
            }
            _ => return None,
        };
        match self.module.types[ty_handle].inner {
            naga::TypeInner::Array {
                size: naga::ArraySize::Constant(n),
                ..
            } => Some(n.get()),
            _ => None,
        }
    }

    pub(super) fn is_const_word_oob(&self, base: PtrBase, offset: ByteOffset) -> bool {
        match (self.fixed_word_len(base), offset) {
            (Some(num_words), ByteOffset::Const(c)) => (c >> 2) >= num_words,
            _ => false,
        }
    }

    pub(super) fn is_const_span_oob(&self, base: PtrBase, offset: ByteOffset, byte_len: u32) -> bool {
        if byte_len == 0 {
            return false;
        }
        match (self.fixed_word_len(base), offset) {
            (Some(num_words), ByteOffset::Const(c)) => {
                let Some(end_byte) = c.checked_add(byte_len - 1) else {
                    return true;
                };
                (end_byte >> 2) >= num_words
            }
            _ => false,
        }
    }

    pub(super) fn is_writable_ptr_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage {
                read_only: false,
                ..
            } | PtrBase::Workgroup { .. }
                | PtrBase::Local { .. }
                | PtrBase::LocalArg { .. }
        )
    }

    pub(super) fn is_atomic_writable_ptr_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage {
                atomic: true,
                read_only: false,
                ..
            } | PtrBase::Workgroup { atomic: true, .. }
        )
    }

    fn ptr_base_sort_key(base: PtrBase) -> (u8, usize, u32, u8) {
        match base {
            PtrBase::Storage {
                global,
                atomic,
                read_only,
            } => (
                0,
                global.index(),
                0,
                (u8::from(atomic) << 1) | u8::from(read_only),
            ),
            PtrBase::Workgroup { global, atomic } => (1, global.index(), 0, u8::from(atomic)),
            PtrBase::PrivateConst { global } => (2, global.index(), 0, 0),
            PtrBase::Local { local } => (3, local.index(), 0, 0),
            PtrBase::LocalArg {
                arg_expr,
                num_words,
            } => (4, arg_expr.index(), num_words, 0),
            PtrBase::FuncConst(spec_id) => (5, 0, spec_id, 0),
            PtrBase::DisabledFc => (6, 0, 0, 0),
            PtrBase::Null => (7, 0, 0, 0),
            PtrBase::Immediate { global, num_words } => (8, global.index(), num_words, 0),
            PtrBase::Texture { global, .. } => (9, global.index(), 0, 0),
            PtrBase::Sampler { global, comparison } => {
                (10, global.index(), 0, u8::from(comparison))
            }
            PtrBase::AccelStruct {
                global,
                is_instance,
            } => (11, global.index(), 0, u8::from(is_instance)),
            PtrBase::RayQuery {
                local,
                flip_front_face,
            } => (12, local.index(), 0, u8::from(flip_front_face)),
            PtrBase::Multi(id) => (13, 0, id, 0),
        }
    }

    pub(super) fn expand_ptr_base(&self, base: PtrBase) -> Vec<PtrBase> {
        match base {
            PtrBase::Multi(id) => self.multi_ptr_sets[id as usize].clone(),
            single => vec![single],
        }
    }

    pub(super) fn merge_ptr_bases(&mut self, a: PtrBase, b: PtrBase) -> Result<PtrBase, AirError> {
        if a == b {
            return Ok(a);
        }
        let mut combined = self.expand_ptr_base(a);
        combined.extend(self.expand_ptr_base(b));
        combined.sort_by_key(|&base| Self::ptr_base_sort_key(base));
        combined.dedup();
        if combined.len() == 1 {
            return Ok(combined[0]);
        }
        let mut non_null_concrete = combined
            .iter()
            .copied()
            .filter(|&cand| !matches!(cand, PtrBase::Null | PtrBase::DisabledFc));
        if let (Some(only), None) = (non_null_concrete.next(), non_null_concrete.next()) {
            if Self::is_nullable_resource_base(only) {
                return Ok(only);
            }
        }
        for &cand in &combined {
            if !Self::is_multi_ptr_eligible(cand) {
                return Err(AirError::Lower(format!(
                    "cannot select or merge non-addressable pointer origin {cand:?}"
                )));
            }
        }
        if combined.len() > MAX_MULTI_PTR_BASES {
            return Err(AirError::Lower(format!(
                "multi-origin pointer merges {} distinct buffers/spaces, exceeding limit of {MAX_MULTI_PTR_BASES}",
                combined.len()
            )));
        }
        if let Some(&id) = self.multi_ptr_intern.get(&combined) {
            return Ok(PtrBase::Multi(id));
        }
        let id = u32::try_from(self.multi_ptr_sets.len())
            .map_err(|_| AirError::Lower("multi-origin pointer table overflow".to_string()))?;
        self.multi_ptr_sets.push(combined.clone());
        self.multi_ptr_intern.insert(combined, id);
        Ok(PtrBase::Multi(id))
    }

    pub(super) fn is_undef_or_poison(&self, vid: ValueId) -> bool {
        self.air
            .resolve_value(self.func, vid)
            .ok()
            .is_some_and(|v| matches!(v.kind, AirValueKind::Const(AirConst::Undef | AirConst::Poison)))
    }

    pub(super) fn static_ptr_base(&self, vid: ValueId) -> Option<PtrBase> {
        if let Some(&b) = self.ptr_bases.get(&vid) {
            return Some(b);
        }
        if let Ok(v) = self.air.resolve_value(self.func, vid) {
            if matches!(v.kind, AirValueKind::Const(AirConst::Null)) {
                return Some(PtrBase::Null);
            }
        }
        None
    }

    pub(super) fn offset_is_word_aligned(offset: ByteOffset) -> bool {
        matches!(offset, ByteOffset::Const(v) if (v & 3) == 0)
            || matches!(offset, ByteOffset::WordDynamic(_))
    }

    pub(super) fn remap_ptr_tag_to_base(
        &mut self,
        pinfo: PtrInfo,
        dst_base: PtrBase,
        src_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let PtrBase::Multi(dst_id) = dst_base else {
            return Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))));
        };
        if pinfo.base == dst_base {
            return pinfo.tag.ok_or_else(|| {
                AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
            });
        }
        let dst_arms = self.multi_ptr_sets[dst_id as usize].clone();
        match pinfo.base {
            PtrBase::Multi(src_id) => {
                let src_tag = pinfo.tag.ok_or_else(|| {
                    AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
                })?;
                let src_arms = self.multi_ptr_sets[src_id as usize].clone();
                let mut mapping = Vec::with_capacity(src_arms.len());
                for sb in &src_arms {
                    let Some(di) = dst_arms.iter().position(|db| db == sb) else {
                        return Err(AirError::Lower(format!(
                            "internal error: multi-origin arm {sb:?} missing from merged pointer set"
                        )));
                    };
                    mapping.push(di as u32);
                }
                if mapping.iter().enumerate().all(|(i, &di)| di == i as u32) {
                    return Ok(src_tag);
                }
                let shift = mapping[0];
                if mapping
                    .iter()
                    .enumerate()
                    .all(|(i, &di)| di == shift.wrapping_add(i as u32))
                {
                    let lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
                    return Ok(self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: src_tag,
                            right: lit,
                        },
                    ));
                }
                let mut acc = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    *mapping.last().expect("multi-origin set has >= 2 arms"),
                )));
                for (si, &di) in mapping.iter().enumerate().rev().skip(1) {
                    let k = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        si as u32,
                    )));
                    let eq = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Equal,
                            left: src_tag,
                            right: k,
                        },
                    );
                    let mapped = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(di)));
                    acc = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: eq,
                            accept: mapped,
                            reject: acc,
                        },
                    );
                }
                Ok(acc)
            }
            single => {
                if let Some(di) = dst_arms.iter().position(|&db| db == single) {
                    Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(di as u32))))
                } else if self.is_undef_or_poison(src_val) {
                    Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
                } else {
                    Err(AirError::Lower(format!(
                        "internal error: pointer origin {single:?} missing from merged pointer set"
                    )))
                }
            }
        }
    }

    fn emit_multi_ptr_branch<F>(
        &mut self,
        arms: &[PtrBase],
        tag: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
        mut build_arm: F,
    ) -> Result<(), AirError>
    where
        F: FnMut(&mut Self, PtrBase) -> Result<naga::Block, AirError>,
    {
        if arms.len() == 2 {
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let is_arm0 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: tag,
                    right: c0,
                },
            );
            let accept = build_arm(self, arms[0])?;
            let reject = build_arm(self, arms[1])?;
            out.push(
                naga::Statement::If {
                    condition: is_arm0,
                    accept,
                    reject,
                },
                naga::Span::UNDEFINED,
            );
        } else {
            let mut cases = Vec::with_capacity(arms.len());
            for (idx, &arm_base) in arms.iter().enumerate() {
                let body = build_arm(self, arm_base)?;
                let value = if idx + 1 == arms.len() {
                    naga::SwitchValue::Default
                } else {
                    naga::SwitchValue::U32(idx as u32)
                };
                cases.push(naga::SwitchCase {
                    value,
                    body,
                    fall_through: false,
                });
            }
            out.push(
                naga::Statement::Switch {
                    selector: tag,
                    cases,
                },
                naga::Span::UNDEFINED,
            );
        }
        Ok(())
    }

    pub(super) fn emit_multi_ptr_load_dispatch<F>(
        &mut self,
        multi_id: u32,
        tag: Option<naga::Handle<naga::Expression>>,
        res_ty: naga::Handle<naga::Type>,
        out: &mut naga::Block,
        mut emit_arm: F,
    ) -> Result<naga::Handle<naga::Expression>, AirError>
    where
        F: FnMut(&mut Self, PtrBase, &mut naga::Block) -> Result<naga::Handle<naga::Expression>, AirError>,
    {
        let tag = tag.ok_or_else(|| {
            AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
        })?;
        let arms = self.multi_ptr_sets[multi_id as usize].clone();
        let tmp_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_mptr_val".to_string()),
                ty: res_ty,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let tmp_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp_var));

        self.emit_multi_ptr_branch(&arms, tag, out, |this, arm_base| {
            let mut blk = naga::Block::new();
            let val = match arm_base {
                PtrBase::Null | PtrBase::DisabledFc => {
                    this.add_pre_emit(naga::Expression::ZeroValue(res_ty))
                }
                concrete => emit_arm(this, concrete, &mut blk)?,
            };
            blk.push(
                naga::Statement::Store {
                    pointer: tmp_ptr,
                    value: val,
                },
                naga::Span::UNDEFINED,
            );
            Ok(blk)
        })?;
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: tmp_ptr }))
    }

    pub(super) fn emit_multi_ptr_store_dispatch<F>(
        &mut self,
        multi_id: u32,
        tag: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
        mut emit_arm: F,
    ) -> Result<(), AirError>
    where
        F: FnMut(&mut Self, PtrBase, &mut naga::Block) -> Result<(), AirError>,
    {
        let tag = tag.ok_or_else(|| {
            AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
        })?;
        let arms = self.multi_ptr_sets[multi_id as usize].clone();
        let has_writable_or_disabled = arms
            .iter()
            .any(|&b| Self::is_writable_ptr_base(b) || b == PtrBase::DisabledFc);
        let has_non_writable_concrete = arms
            .iter()
            .any(|&b| !Self::is_writable_ptr_base(b) && !matches!(b, PtrBase::Null | PtrBase::DisabledFc));
        if !has_writable_or_disabled || has_non_writable_concrete {
            return Err(AirError::Lower(
                "store into read-only or null multi-origin pointer".to_string(),
            ));
        }

        self.emit_multi_ptr_branch(&arms, tag, out, |this, arm_base| {
            let mut blk = naga::Block::new();
            if Self::is_writable_ptr_base(arm_base) {
                emit_arm(this, arm_base, &mut blk)?;
            }
            Ok(blk)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_multi_ptr_atomic_dispatch<F>(
        &mut self,
        multi_id: u32,
        tag: Option<naga::Handle<naga::Expression>>,
        offset: ByteOffset,
        res_ty: naga::Handle<naga::Type>,
        fallback_val: naga::Handle<naga::Expression>,
        err_ctx: &str,
        out: &mut naga::Block,
        mut emit_arm: F,
    ) -> Result<naga::Handle<naga::Expression>, AirError>
    where
        F: FnMut(&mut Self, PtrBase, &mut naga::Block) -> Result<naga::Handle<naga::Expression>, AirError>,
    {
        let tag = tag.ok_or_else(|| {
            AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
        })?;
        let arms = self.multi_ptr_sets[multi_id as usize].clone();
        let has_atomic = arms.iter().any(|&b| Self::is_atomic_writable_ptr_base(b));
        let has_non_atomic_concrete = arms.iter().any(|&b| {
            !Self::is_atomic_writable_ptr_base(b)
                && !matches!(b, PtrBase::Null | PtrBase::DisabledFc)
        });
        if !has_atomic || has_non_atomic_concrete {
            return Err(AirError::Lower(format!(
                "{err_ctx} on non-atomic multi-origin pointer"
            )));
        }
        let tmp_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_mptr_val".to_string()),
                ty: res_ty,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let tmp_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp_var));

        self.emit_multi_ptr_branch(&arms, tag, out, |this, arm_base| {
            let mut blk = naga::Block::new();
            let val = if matches!(arm_base, PtrBase::Null | PtrBase::DisabledFc)
                || this.is_const_word_oob(arm_base, offset)
            {
                fallback_val
            } else {
                emit_arm(this, arm_base, &mut blk)?
            };
            blk.push(
                naga::Statement::Store {
                    pointer: tmp_ptr,
                    value: val,
                },
                naga::Span::UNDEFINED,
            );
            Ok(blk)
        })?;
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: tmp_ptr }))
    }

    pub(super) fn emit_atomic_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_u32,
                zero,
                "atomic RMW",
                out,
                |this, arm, blk| this.emit_atomic_rmw(PtrInfo::single(arm, off), op, val, blk),
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        let afun = match op {
            AtomicRmwOp::Add => naga::AtomicFunction::Add,
            AtomicRmwOp::Sub => naga::AtomicFunction::Subtract,
            AtomicRmwOp::And => naga::AtomicFunction::And,
            AtomicRmwOp::Or => naga::AtomicFunction::InclusiveOr,
            AtomicRmwOp::Xor => naga::AtomicFunction::ExclusiveOr,
            AtomicRmwOp::Min | AtomicRmwOp::UMin => naga::AtomicFunction::Min,
            AtomicRmwOp::Max | AtomicRmwOp::UMax => naga::AtomicFunction::Max,
            AtomicRmwOp::Xchg => naga::AtomicFunction::Exchange { compare: None },
        };
        let res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: self.ty_u32,
            comparison: false,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: afun,
                value: val,
                result: Some(res),
            },
            naga::Span::UNDEFINED,
        );
        Ok(res)
    }

    /// Race-free `atomicCompareExchangeWeak` CAS loop for FP32 atomic RMW (`add`/`sub`/`min`/`max`/`xchg`).
    pub(super) fn emit_atomic_fp32_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_f32,
                zero_f,
                "atomic FP32 RMW",
                out,
                |this, arm, blk| {
                    this.emit_atomic_fp32_rmw(PtrInfo::single(arm, off), op, val, blk)
                },
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        if matches!(op, AtomicRmwOp::Xchg) {
            let bits = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
            let old_bits = self.add_pre_emit(naga::Expression::AtomicResult {
                ty: self.ty_u32,
                comparison: false,
            });
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::Exchange { compare: None },
                    value: bits,
                    result: Some(old_bits),
                },
                naga::Span::UNDEFINED,
            );
            return Ok(self.bitcast_kind(old_bits, naga::ScalarKind::Float, out));
        }

        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_fatom_old".to_string()),
                ty: self.ty_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));

        let mut loop_body = naga::Block::new();
        let old_bits = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_f = self.bitcast_kind(old_bits, naga::ScalarKind::Float, &mut loop_body);
        let new_f = match op {
            AtomicRmwOp::Add => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Sub => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Min | AtomicRmwOp::UMin => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            AtomicRmwOp::Max | AtomicRmwOp::UMax => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            _ => {
                return Err(AirError::Lower(format!(
                    "unsupported float atomic RMW op {op:?}"
                )));
            }
        };
        let new_bits = self.bitcast_kind(new_f, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_bits),
                },
                value: new_bits,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let exchanged = self.emit_expr(
            &mut loop_body,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_f,
            },
            naga::Span::UNDEFINED,
        );
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: exchanged,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
    }

    /// Lower `air.atomic.{global,local}.cmpxchg.{weak,strong}.i32(dst, expected_ptr, desired, ...)`.
    /// Updates `*expected_ptr` with the previous value and returns `1u` on exchange or `0u` otherwise.
    pub(super) fn emit_atomic_cmpxchg(
        &mut self,
        dst_pinfo: PtrInfo,
        exp_pinfo: PtrInfo,
        desired: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = dst_pinfo.base {
            let off = dst_pinfo.offset;
            // Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero (1) on failure.
            let fail_u32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                dst_pinfo.tag,
                off,
                self.ty_u32,
                fail_u32,
                "atomic cmpxchg",
                out,
                |this, arm, blk| {
                    this.emit_atomic_cmpxchg(PtrInfo::single(arm, off), exp_pinfo, desired, blk)
                },
            );
        }
        let word_ptr = self.word_ptr_expr(dst_pinfo.base, dst_pinfo.offset, out)?;
        let expected = self.load_u32_word(exp_pinfo, out)?;
        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(expected),
                },
                value: desired,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let old_val = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 0,
            },
        );
        let exchanged = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        self.store_u32_word(exp_pinfo, old_val, out)?;
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        // Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero on failure.
        Ok(self.emit_expr(
            out,
            naga::Expression::Select {
                condition: exchanged,
                accept: c0,
                reject: c1,
            },
        ))
    }

    /// Race-free signed `i32` atomic min/max over `atomic<u32>` storage using CAS.
    pub(super) fn emit_atomic_i32_minmax(
        &mut self,
        pinfo: PtrInfo,
        is_max: bool,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_u32,
                zero,
                "atomic signed min/max",
                out,
                |this, arm, blk| {
                    this.emit_atomic_i32_minmax(PtrInfo::single(arm, off), is_max, val, blk)
                },
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_iatom_old".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));
        let val_s = self.bitcast_kind(val, naga::ScalarKind::Sint, out);

        let mut loop_body = naga::Block::new();
        let old_u = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_s = self.bitcast_kind(old_u, naga::ScalarKind::Sint, &mut loop_body);
        let next_s = self.emit_expr(
            &mut loop_body,
            naga::Expression::Math {
                fun: if is_max {
                    naga::MathFunction::Max
                } else {
                    naga::MathFunction::Min
                },
                arg: old_s,
                arg1: Some(val_s),
                arg2: None,
                arg3: None,
            },
        );
        let next_u = self.bitcast_kind(next_s, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_u),
                },
                value: next_u,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let exchanged = self.emit_expr(
            &mut loop_body,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_u,
            },
            naga::Span::UNDEFINED,
        );
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: exchanged,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
    }

    // -----------------------------------------------------------------------
    // Pointer GEP & Memory Load/Store helpers
    // -----------------------------------------------------------------------

    pub(super) fn try_const_gep_delta(
        &self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
    ) -> Option<u32> {
        if indices.is_empty() {
            return Some(0);
        }
        let mut cur_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let bv = self.air.resolve_value(self.func, base_id).ok()?;
                match self.air.get_type(bv.ty).ok()? {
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
                let (stride, _) = self.air.type_layout(cur_ty, 0).ok()?;
                let cidx = self.const_i64(idx_val)?;
                acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
            } else {
                match self.air.get_type(cur_ty).ok()? {
                    AirType::Struct { .. } => {
                        let field_idx = self.const_u32(idx_val)?;
                        let (foff, fty) = self.air.struct_field_offset(cur_ty, field_idx).ok()?;
                        acc = acc.wrapping_add(foff as i64);
                        cur_ty = fty;
                    }
                    AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                        let elem = *elem;
                        let (stride, _) = self.air.type_layout(elem, 0).ok()?;
                        let cidx = self.const_i64(idx_val)?;
                        acc = acc.wrapping_add(cidx.wrapping_mul(stride as i64));
                        cur_ty = elem;
                    }
                    _ => return None,
                }
            }
        }
        Some(acc as u32)
    }

    pub(super) fn compute_gep(
        &mut self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<PtrInfo, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "GEP recursion depth limit exceeded".to_string(),
            ));
        }
        let base_ptr = self.eval_ptr_inner(base_id, out, depth + 1)?;
        if indices.is_empty() {
            return Ok(base_ptr);
        }

        let mut cur_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let bv = self.air.resolve_value(self.func, base_id)?;
                match self.air.get_type(bv.ty)? {
                    AirType::Pointer {
                        pointee: Some(pt), ..
                    } => *pt,
                    _ => {
                        return Err(AirError::Lower(
                            "opaque pointer GEP missing source element type".to_string(),
                        ));
                    }
                }
            }
        };

        let mut acc_const: i64 = 0;
        let mut acc_dyn: Option<naga::Handle<naga::Expression>> = None;
        let mut all_word_aligned = match base_ptr.offset {
            ByteOffset::Const(c) => (c & 3) == 0,
            ByteOffset::WordDynamic(_) => true,
            ByteOffset::Dynamic(_) => false,
        };
        if all_word_aligned {
            let mut probe_ty = cur_ty;
            for (step, &idx_val) in indices.iter().enumerate() {
                if step == 0 {
                    let (stride, _) = self.air.type_layout(probe_ty, 0)?;
                    if self.const_i64(idx_val).is_none() && (stride & 3) != 0 {
                        all_word_aligned = false;
                        break;
                    }
                    if let Some(cidx) = self.const_i64(idx_val) {
                        if (cidx.wrapping_mul(stride as i64) & 3) != 0 {
                            all_word_aligned = false;
                            break;
                        }
                    }
                } else {
                    match self.air.get_type(probe_ty)? {
                        AirType::Struct { .. } => {
                            let Some(field_idx) = self.const_u32(idx_val) else {
                                all_word_aligned = false;
                                break;
                            };
                            let (foff, fty) = self.air.struct_field_offset(probe_ty, field_idx)?;
                            if (foff & 3) != 0 {
                                all_word_aligned = false;
                                break;
                            }
                            probe_ty = fty;
                        }
                        AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                            let elem = *elem;
                            let (stride, _) = self.air.type_layout(elem, 0)?;
                            if self.const_i64(idx_val).is_none() && (stride & 3) != 0 {
                                all_word_aligned = false;
                                break;
                            }
                            if let Some(cidx) = self.const_i64(idx_val) {
                                if (cidx.wrapping_mul(stride as i64) & 3) != 0 {
                                    all_word_aligned = false;
                                    break;
                                }
                            }
                            probe_ty = elem;
                        }
                        _ => {
                            all_word_aligned = false;
                            break;
                        }
                    }
                }
            }
        }

        let scale_step = |this: &mut Self,
                          idx_u32: naga::Handle<naga::Expression>,
                          factor: u32,
                          out: &mut naga::Block|
         -> naga::Handle<naga::Expression> {
            if factor == 1 {
                idx_u32
            } else if factor.is_power_of_two() {
                let sh = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    factor.trailing_zeros(),
                )));
                this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: idx_u32,
                        right: sh,
                    },
                )
            } else {
                let s_lit = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(factor)));
                this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: idx_u32,
                        right: s_lit,
                    },
                )
            }
        };

        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let (stride, _) = self.air.type_layout(cur_ty, 0)?;
                if let Some(cidx) = self.const_i64(idx_val) {
                    acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                } else if stride != 0 {
                    let idx_u32 = self.eval_value(idx_val, out)?;
                    let factor = if all_word_aligned { stride >> 2 } else { stride };
                    let term = scale_step(self, idx_u32, factor, out);
                    acc_dyn = Some(match acc_dyn {
                        None => term,
                        Some(prev) => self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: prev,
                                right: term,
                            },
                        ),
                    });
                }
            } else {
                match self.air.get_type(cur_ty)?.clone() {
                    AirType::Struct { .. } => {
                        let field_idx = self.const_u32(idx_val).ok_or_else(|| {
                            AirError::Lower("struct GEP index must be constant".to_string())
                        })?;
                        let (foff, fty) = self.air.struct_field_offset(cur_ty, field_idx)?;
                        acc_const = acc_const.wrapping_add(foff as i64);
                        cur_ty = fty;
                    }
                    AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                        let (stride, _) = self.air.type_layout(elem, 0)?;
                        if let Some(cidx) = self.const_i64(idx_val) {
                            acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                        } else if stride != 0 {
                            let idx_u32 = self.eval_value(idx_val, out)?;
                            let factor = if all_word_aligned { stride >> 2 } else { stride };
                            let term = scale_step(self, idx_u32, factor, out);
                            acc_dyn = Some(match acc_dyn {
                                None => term,
                                Some(prev) => self.emit_expr(
                                    out,
                                    naga::Expression::Binary {
                                        op: naga::BinaryOperator::Add,
                                        left: prev,
                                        right: term,
                                    },
                                ),
                            });
                        }
                        cur_ty = elem;
                    }
                    other => {
                        return Err(AirError::Lower(format!(
                            "GEP indexing into non-aggregate type {other:?}"
                        )));
                    }
                }
            }
        }

        let delta = if all_word_aligned {
            match (acc_dyn, acc_const as u32) {
                (None, c) => ByteOffset::Const(c),
                (Some(w), 0) => ByteOffset::WordDynamic(w),
                (Some(w), c) => {
                    let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: w,
                            right: cw,
                        },
                    );
                    ByteOffset::WordDynamic(sum)
                }
            }
        } else {
            match (acc_dyn, acc_const as u32) {
                (None, c) => ByteOffset::Const(c),
                (Some(d), 0) => ByteOffset::Dynamic(d),
                (Some(d), c) => {
                    let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: d,
                            right: cl,
                        },
                    );
                    ByteOffset::Dynamic(sum)
                }
            }
        };
        Ok(self.add_byte_offset(base_ptr, delta, out))
    }

    pub(super) fn add_byte_offset(
        &mut self,
        base: PtrInfo,
        delta: ByteOffset,
        out: &mut naga::Block,
    ) -> PtrInfo {
        let new_off = match (base.offset, delta) {
            (ByteOffset::Const(a), ByteOffset::Const(b)) => ByteOffset::Const(a.wrapping_add(b)),
            (ByteOffset::Const(0), ByteOffset::WordDynamic(w))
            | (ByteOffset::WordDynamic(w), ByteOffset::Const(0)) => ByteOffset::WordDynamic(w),
            (ByteOffset::Const(c), ByteOffset::WordDynamic(w))
            | (ByteOffset::WordDynamic(w), ByteOffset::Const(c))
                if (c & 3) == 0 =>
            {
                let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: w,
                        right: cw,
                    },
                );
                ByteOffset::WordDynamic(sum)
            }
            (ByteOffset::WordDynamic(a), ByteOffset::WordDynamic(b)) => {
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a,
                        right: b,
                    },
                );
                ByteOffset::WordDynamic(sum)
            }
            (ByteOffset::Const(0), ByteOffset::Dynamic(d))
            | (ByteOffset::Dynamic(d), ByteOffset::Const(0)) => ByteOffset::Dynamic(d),
            (ByteOffset::Const(c), ByteOffset::Dynamic(d))
            | (ByteOffset::Dynamic(d), ByteOffset::Const(c)) => {
                let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: d,
                        right: cl,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
            (ByteOffset::Dynamic(a), ByteOffset::Dynamic(b)) => {
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a,
                        right: b,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
            (a, b) => {
                let ab = self.offset_to_u32_expr(a, out);
                let bb = self.offset_to_u32_expr(b, out);
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: ab,
                        right: bb,
                    },
                );
                ByteOffset::Dynamic(sum)
            }
        };
        base.with_offset(new_off)
    }

    pub(crate) fn eval_ptr(&mut self, val_id: ValueId, out: &mut naga::Block) -> Result<PtrInfo, AirError> {
        self.eval_ptr_inner(val_id, out, 0)
    }

    pub(super) fn eval_ptr_inner(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<PtrInfo, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "pointer evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        // Check lexical pointer scopes first.
        for scope in self.ptr_scope_stack.iter().rev() {
            if let Some(&p) = scope.get(&val_id) {
                return Ok(p);
            }
        }
        if let Some(&p) = self.ptr_info.get(&val_id) {
            return Ok(p);
        }
        if let Some(&ppv) = self.ptr_phi_vars.get(&val_id) {
            let offset = if let Some(c) = ppv.const_offset {
                ByteOffset::Const(c)
            } else {
                let lptr = self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
                let off = self.emit_expr(out, naga::Expression::Load { pointer: lptr });
                if ppv.word_aligned {
                    ByteOffset::WordDynamic(off)
                } else {
                    ByteOffset::Dynamic(off)
                }
            };
            let tag = ppv.tag_var.map(|tv| {
                let tptr = self.add_pre_emit(naga::Expression::LocalVariable(tv));
                self.emit_expr(out, naga::Expression::Load { pointer: tptr })
            });
            return Ok(PtrInfo {
                base: ppv.base,
                offset,
                tag,
            });
        }
        // Check constant GEP / constant BitCast / null pointer in module or function-local constants.
        if let Ok(air_val) = self.air.resolve_value(self.func, val_id) {
            match air_val.kind.clone() {
                AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => {
                    return Ok(PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)));
                }
                AirValueKind::Const(AirConst::ConstGep {
                    source_elem_ty,
                    base,
                    indices,
                }) => {
                    return self.compute_gep(base, source_elem_ty, &indices, out, depth + 1);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    return self.eval_ptr_inner(val, out, depth + 1);
                }
                _ => {}
            }
        }
        Err(AirError::Lower(format!(
            "cannot resolve pointer provenance for value {val_id}"
        )))
    }

    pub(super) fn emit_mem_load(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate load recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        // Multi-origin tagged pointer dispatch: branch once over the full load type so only
        // the selected backing buffer is ever accessed at runtime.
        if let PtrBase::Multi(id) = pinfo.base {
            let (res_ty, byte_len) = if self.is_simdgroup_mat_type(ty_id) {
                (self.ty_vec2_f32, 8u32)
            } else {
                let (sz, _) = self.air.type_layout(ty_id, 0)?;
                (self.lower_value_type(ty_id)?, sz)
            };
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, res_ty, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, byte_len) {
                    Ok(this.add_pre_emit(naga::Expression::ZeroValue(res_ty)))
                } else {
                    this.emit_mem_load(PtrInfo::single(arm, off), ty_id, blk, depth + 1)
                }
            });
        }
        // Function constant load!
        if let PtrBase::FuncConst(spec_id) = pinfo.base {
            return self.eval_func_const(spec_id, ty_id, out);
        }
        // Speculatively hoisted load from a buffer disabled by a false function_constant predicate.
        if pinfo.base == PtrBase::DisabledFc {
            let nty = self.lower_value_type(ty_id)?;
            return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
        }

        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let b = self.load_u8(pinfo, out)?;
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let masked = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: b,
                        right: one,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: masked,
                        right: zero,
                    },
                ))
            }
            AirType::Int(bits) if bits <= 8 => self.load_u8(pinfo, out),
            AirType::Int(bits) if bits <= 16 => self.load_u16(pinfo, out),
            AirType::Int(bits) if bits <= 64 => self.load_u32_word(pinfo, out),
            AirType::Float | AirType::Double => {
                let w = self.load_u32_word(pinfo, out)?;
                Ok(self.bitcast_kind(w, naga::ScalarKind::Float, out))
            }
            AirType::BFloat => {
                let u16_val = self.load_u16(pinfo, out)?;
                Ok(self.bf16_u16_to_f32_expr(u16_val, out))
            }
            AirType::Half => {
                if let ByteOffset::Const(off) = pinfo.offset {
                    if off % 2 != 0 {
                        let u16_val = self.load_u16(pinfo, out)?;
                        let unpacked = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Unpack2x16float,
                                arg: u16_val,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        return Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        ));
                    }
                }
                let aligned_off = match pinfo.offset {
                    ByteOffset::Const(off) => ByteOffset::Const(off & !3),
                    ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
                    ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
                };
                let w = self.load_u32_word(pinfo.with_offset(aligned_off), out)?;
                let unpacked = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: w,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                match pinfo.offset {
                    ByteOffset::Const(off) => {
                        let lane = (off >> 1) & 1;
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: lane,
                            },
                        ))
                    }
                    ByteOffset::WordDynamic(_) => Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: unpacked,
                            index: 0,
                        },
                    )),
                    ByteOffset::Dynamic(d) => {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        let bit = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: d,
                                right: c2,
                            },
                        );
                        let is_hi = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: bit,
                                right: c0,
                            },
                        );
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 1,
                            },
                        );
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_hi,
                                accept: hi,
                                reject: lo,
                            },
                        ))
                    }
                }
            }
            AirType::Vector { elem, len } => {
                if self.is_simdgroup_mat_type(ty_id) {
                    // Per-lane `vec2<f32>` storage for local simdgroup_matrix allocas (e.g. gated_delta).
                    let w0 = self.load_u32_word(pinfo, out)?;
                    let f0 = self.bitcast_kind(w0, naga::ScalarKind::Float, out);
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    let w1 = self.load_u32_word(p1, out)?;
                    let f1 = self.bitcast_kind(w1, naga::ScalarKind::Float, out);
                    return Ok(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: self.ty_vec2_f32,
                            components: vec![f0, f1],
                        },
                    ));
                }
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector load length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Fast path for `<2 x half>` at 4-byte aligned offset.
                if len == 2 && matches!(self.air.get_type(elem)?, AirType::Half) {
                    if let ByteOffset::Const(off) = pinfo.offset {
                        if off % 4 == 0 {
                            let w = self.load_u32_word(pinfo, out)?;
                            return Ok(self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Unpack2x16float,
                                    arg: w,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            ));
                        }
                    }
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let nty = self.lower_value_type(ty_id)?;
                if len == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                // Hoist a single `byte_off >> 2u` before loading consecutive 4-byte lanes
                // so vec4 loads emit `buf[w], buf[w+1], buf[w+2], buf[w+3]` instead of 4 shifts.
                let base_pinfo = if es == 4 {
                    if let ByteOffset::Dynamic(d) = pinfo.offset {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let w = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: d,
                                right: c2,
                            },
                        );
                        pinfo.with_offset(ByteOffset::WordDynamic(w))
                    } else {
                        pinfo
                    }
                } else {
                    pinfo
                };
                let mut comps = Vec::with_capacity(len as usize);
                for i in 0..len {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(byte_off), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array load length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array load length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if len32 == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let mut comps = Vec::with_capacity(len32 as usize);
                for i in 0..len32 {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(byte_off), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct load field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if fields.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                let mut comps = Vec::with_capacity(fields.len());
                for (foff, fty) in offsets {
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(foff), out);
                    comps.push(self.emit_mem_load(fp, fty, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Pointer { .. } => self.load_u32_word(pinfo, out),
            other => Err(AirError::Lower(format!(
                "unsupported load type {other:?}"
            ))),
        }
    }

    pub(super) fn emit_mem_store(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<(), AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate store recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        if let PtrBase::Multi(id) = pinfo.base {
            let byte_len = if self.is_simdgroup_mat_type(ty_id) {
                8u32
            } else {
                self.air.type_layout(ty_id, 0)?.0
            };
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, byte_len) {
                    Ok(())
                } else {
                    this.emit_mem_store(PtrInfo::single(arm, off), ty_id, val, blk, depth + 1)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let cond = self.coerce_to_bool_scalar(val, out);
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let b = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: cond,
                        accept: one,
                        reject: zero,
                    },
                );
                self.store_u8(pinfo, b, out)
            }
            AirType::Int(bits) if bits <= 8 => self.store_u8(pinfo, val, out),
            AirType::Int(bits) if bits <= 16 => self.store_u16(pinfo, val, out),
            AirType::Int(bits) if bits <= 32 => self.store_u32_word(pinfo, val, out),
            AirType::Int(bits) if bits <= 64 => {
                self.store_u32_word(pinfo, val, out)?;
                let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.store_u32_word(hi_p, z, out)
            }
            AirType::Float | AirType::Double => {
                let w = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
                self.store_u32_word(pinfo, w, out)
            }
            AirType::BFloat => {
                let bf16_bits = self.f32_to_bf16_u16_expr(val, out);
                self.store_u16(pinfo, bf16_bits, out)
            }
            AirType::Half => {
                let v2 = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: self.ty_vec2_f32,
                        components: vec![val, val],
                    },
                );
                let packed = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Pack2x16float,
                        arg: v2,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                self.store_u16(pinfo, packed, out)
            }
            AirType::Vector { elem, len } => {
                if self.is_simdgroup_mat_type(ty_id) {
                    let f0 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 0 },
                    );
                    let f1 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 1 },
                    );
                    let w0 = self.bitcast_kind(f0, naga::ScalarKind::Uint, out);
                    let w1 = self.bitcast_kind(f1, naga::ScalarKind::Uint, out);
                    self.store_u32_word(pinfo, w0, out)?;
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    return self.store_u32_word(p1, w1, out);
                }
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector store length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Fast path for `<2 x half>` at 4-byte aligned offset.
                if len == 2 && matches!(self.air.get_type(elem)?, AirType::Half) {
                    if let ByteOffset::Const(off) = pinfo.offset {
                        if off % 4 == 0 {
                            let packed = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Pack2x16float,
                                    arg: val,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            return self.store_u32_word(pinfo, packed, out);
                        }
                    }
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let base_pinfo = if es == 4 {
                    if let ByteOffset::Dynamic(d) = pinfo.offset {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let w = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: d,
                                right: c2,
                            },
                        );
                        pinfo.with_offset(ByteOffset::WordDynamic(w))
                    } else {
                        pinfo
                    }
                } else {
                    pinfo
                };
                for i in 0..len {
                    let lane = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(byte_off), out);
                    self.emit_mem_store(ep, elem, lane, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array store length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array store length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                if len32 == 0 {
                    return Ok(());
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                for i in 0..len32 {
                    let item = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(byte_off), out);
                    self.emit_mem_store(ep, elem, item, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct store field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                if fields.is_empty() {
                    return Ok(());
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                for (i, (foff, fty)) in offsets.into_iter().enumerate() {
                    let fv = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i as u32,
                        },
                    );
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(foff), out);
                    self.emit_mem_store(fp, fty, fv, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Pointer { .. } => self.store_u32_word(pinfo, val, out),
            other => Err(AirError::Lower(format!(
                "unsupported store type {other:?}"
            ))),
        }
    }

    pub(super) fn word_ptr_expr(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Immediate { global, num_words } = base {
            let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
            return match offset {
                ByteOffset::Const(c) => {
                    let word_idx = c >> 2;
                    if word_idx >= num_words {
                        return Err(AirError::Lower(format!(
                            "immediate buffer word index {word_idx} out of bounds ({num_words} words)"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: word_idx,
                        },
                    ))
                }
                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => Err(AirError::Lower(
                    "dynamic indexing into immediate buffer is unsupported".to_string(),
                )),
            };
        }
        let base_expr = match base {
            PtrBase::Storage { global, .. }
            | PtrBase::Workgroup { global, .. }
            | PtrBase::PrivateConst { global } => {
                self.add_pre_emit(naga::Expression::GlobalVariable(global))
            }
            PtrBase::Local { local } => self.add_pre_emit(naga::Expression::LocalVariable(local)),
            PtrBase::LocalArg { arg_expr, .. } => arg_expr,
            PtrBase::Immediate { .. }
            | PtrBase::Texture { .. }
            | PtrBase::Sampler { .. }
            | PtrBase::AccelStruct { .. }
            | PtrBase::RayQuery { .. }
            | PtrBase::FuncConst(_)
            | PtrBase::DisabledFc
            | PtrBase::Null
            | PtrBase::Multi(_) => {
                return Err(AirError::Lower(
                    "invalid memory access through null/non-buffer pointer".to_string(),
                ));
            }
        };
        match offset {
            ByteOffset::Const(c) => Ok(self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: base_expr,
                    index: c >> 2,
                },
            )),
            ByteOffset::WordDynamic(widx) => Ok(self.emit_expr(
                out,
                naga::Expression::Access {
                    base: base_expr,
                    index: widx,
                },
            )),
            ByteOffset::Dynamic(d) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                let widx = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: d,
                        right: c2,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: base_expr,
                        index: widx,
                    },
                ))
            }
        }
    }

    pub(super) fn load_u32_word_aligned(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, self.ty_u32, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
                } else {
                    this.load_u32_word_aligned(PtrInfo::single(arm, off), blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))));
        }
        let ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }))
    }

    pub(super) fn load_u32_word(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, self.ty_u32, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, 4) {
                    Ok(this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
                } else {
                    this.load_u32_word(PtrInfo::single(arm, off), blk)
                }
            });
        }
        if let ByteOffset::Const(c) = pinfo.offset {
            let rem = c & 3;
            if rem != 0 {
                let aligned = c & !3;
                let next_word = aligned
                    .checked_add(4)
                    .ok_or_else(|| AirError::Lower("unaligned u32 load offset overflow".to_string()))?;
                let w0 = self.load_u32_word_aligned(pinfo.with_offset(ByteOffset::Const(aligned)), out)?;
                let w1 = self.load_u32_word_aligned(pinfo.with_offset(ByteOffset::Const(next_word)), out)?;
                let shr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(rem * 8)));
                let shl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    (4 - rem) * 8,
                )));
                let lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: w0,
                        right: shr,
                    },
                );
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: w1,
                        right: shl,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo,
                        right: hi,
                    },
                ));
            }
        }
        self.load_u32_word_aligned(pinfo, out)
    }

    pub(super) fn store_u32_word_aligned(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(())
                } else {
                    this.store_u32_word_aligned(PtrInfo::single(arm, off), val, blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        if matches!(
            pinfo.base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        let ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        out.push(
            naga::Statement::Store {
                pointer: ptr,
                value: val,
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    pub(super) fn store_u32_word(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, 4) {
                    Ok(())
                } else {
                    this.store_u32_word(PtrInfo::single(arm, off), val, blk)
                }
            });
        }
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 3) != 0 {
                for bi in 0..4u32 {
                    let byte_off = c.checked_add(bi).ok_or_else(|| {
                        AirError::Lower("unaligned u32 store offset overflow".to_string())
                    })?;
                    let b = if bi == 0 {
                        val
                    } else {
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            bi * 8,
                        )));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: val,
                                right: sh,
                            },
                        )
                    };
                    self.store_u8(pinfo.with_offset(ByteOffset::Const(byte_off)), b, out)?;
                }
                return Ok(());
            }
        }
        self.store_u32_word_aligned(pinfo, val, out)
    }

    pub(super) fn is_atomic_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage { atomic: true, .. } | PtrBase::Workgroup { atomic: true, .. }
        )
    }

    pub(super) fn store_subword_masked(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        raw_mask: u32,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(())
                } else {
                    this.store_subword_masked(PtrInfo::single(arm, off), val, raw_mask, sub_mask, blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        if matches!(
            pinfo.base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        let shift = self.byte_shift_expr(pinfo.offset, sub_mask, out);
        let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(raw_mask)));
        let smask = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: mask_lit,
                right: shift,
            },
        );
        let inv_mask = self.emit_expr(
            out,
            naga::Expression::Unary {
                op: naga::UnaryOperator::BitwiseNot,
                expr: smask,
            },
        );
        let masked_val = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: val,
                right: mask_lit,
            },
        );
        let placed = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: masked_val,
                right: shift,
            },
        );

        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        if Self::is_atomic_base(pinfo.base) {
            // Wait-free atomic bitfield update (`atomicAnd` + `atomicOr`) for sub-word stores
            // into Storage/Workgroup memory. Disjoint sub-word lanes within the same 32-bit word
            // touch non-overlapping bit masks, so clearing the target lane and ORing the new bits
            // commutes across concurrent threads without a CAS spinloop (and avoids Safari/WebKit
            // macOS 27.2's broken `atomicCompareExchangeWeak` MSL codegen).
            let word_ptr = self.word_ptr_expr(pinfo.base, aligned_off, out)?;
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::And,
                    value: inv_mask,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::InclusiveOr,
                    value: placed,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
            Ok(())
        } else {
            let aligned_p = pinfo.with_offset(aligned_off);
            let old = self.load_u32_word_aligned(aligned_p, out)?;
            let cleared = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: old,
                    right: inv_mask,
                },
            );
            let merged = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: cleared,
                    right: placed,
                },
            );
            self.store_u32_word_aligned(aligned_p, merged, out)
        }
    }

    pub(super) fn load_u8(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.with_offset(aligned_off), out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 3, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U8_MASK)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    pub(super) fn store_u8(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.store_subword_masked(pinfo, val, U8_MASK, 3, out)
    }

    pub(super) fn load_u16(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 load offset overflow".to_string())
                })?;
                let b0 = self.load_u8(pinfo, out)?;
                let b1 = self.load_u8(pinfo.with_offset(ByteOffset::Const(c1)), out)?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: b1,
                        right: c8,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: b0,
                        right: hi,
                    },
                ));
            }
        }
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.with_offset(aligned_off), out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 2, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    pub(super) fn store_u16(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 store offset overflow".to_string())
                })?;
                self.store_u8(pinfo, val, out)?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: val,
                        right: c8,
                    },
                );
                return self.store_u8(pinfo.with_offset(ByteOffset::Const(c1)), hi, out);
            }
        }
        self.store_subword_masked(pinfo, val, U16_MASK, 2, out)
    }

    pub(super) fn byte_shift_expr(
        &mut self,
        offset: ByteOffset,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => self.add_pre_emit(naga::Expression::Literal(
                naga::Literal::U32((c & sub_mask) << 3),
            )),
            ByteOffset::WordDynamic(_) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
            ByteOffset::Dynamic(d) => {
                let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sub_mask)));
                let rem = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: d,
                        right: m,
                    },
                );
                let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: rem,
                        right: c3,
                    },
                )
            }
        }
    }

}
