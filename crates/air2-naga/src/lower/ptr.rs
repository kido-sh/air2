// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pointer provenance, multi-origin tagged dispatch, GEP lowering, and pointer instruction helpers.

use air2_core::air_ir::{AirConst, AirType, AirValueKind, CastOp, CmpPred, TypeId, ValueId};
use air2_core::error::AirError;

use super::{
    ByteOffset, ConstOffset, LowerCtx, PtrBase, PtrInfo, MAX_MULTI_PTR_BASES, MAX_RECURSION_DEPTH,
};

impl<'a> LowerCtx<'a> {
    // -----------------------------------------------------------------------
    // Pointer base classification & provenance merging
    // -----------------------------------------------------------------------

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
            (Some(num_words), ByteOffset::Const(c)) => c < 0 || ((c >> 2) as u64) >= (num_words as u64),
            _ => false,
        }
    }

    pub(super) fn is_const_span_oob(
        &self,
        base: PtrBase,
        offset: ByteOffset,
        byte_len: u32,
    ) -> bool {
        if byte_len == 0 {
            return false;
        }
        match (self.fixed_word_len(base), offset) {
            (Some(num_words), ByteOffset::Const(c)) => {
                if c < 0 {
                    return true;
                }
                let Some(end_byte) = (c as u64).checked_add((byte_len - 1) as u64) else {
                    return true;
                };
                (end_byte >> 2) >= (num_words as u64)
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
                elem,
            } => (
                0,
                global.index(),
                elem as u32,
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
            .is_some_and(|v| {
                matches!(v.kind, AirValueKind::Const(AirConst::Undef | AirConst::Poison))
            })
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

    // -----------------------------------------------------------------------
    // Multi-origin tagged pointer dispatch
    // -----------------------------------------------------------------------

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
                    let lit =
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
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
                    let mapped =
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(di)));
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
        F: FnMut(
            &mut Self,
            PtrBase,
            &mut naga::Block,
        ) -> Result<naga::Handle<naga::Expression>, AirError>,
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
        let has_non_writable_concrete = arms.iter().any(|&b| {
            !Self::is_writable_ptr_base(b) && !matches!(b, PtrBase::Null | PtrBase::DisabledFc)
        });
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
    pub(super) fn emit_multi_ptr_atomic_dispatch<F>(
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
        F: FnMut(
            &mut Self,
            PtrBase,
            &mut naga::Block,
        ) -> Result<naga::Handle<naga::Expression>, AirError>,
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

    // -----------------------------------------------------------------------
    // GEP address arithmetic & pointer evaluation
    // -----------------------------------------------------------------------

    pub(super) fn try_const_gep_delta(
        &self,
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
        Some(acc)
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
                let s_lit =
                    this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(factor)));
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
                    let idx_u32 = self.eval_u32_index(idx_val, out)?;
                    let factor = if all_word_aligned {
                        stride >> 2
                    } else {
                        stride
                    };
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
                            let idx_u32 = self.eval_u32_index(idx_val, out)?;
                            let factor = if all_word_aligned {
                                stride >> 2
                            } else {
                                stride
                            };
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
            match (acc_dyn, acc_const) {
                (None, c) => ByteOffset::Const(c),
                (Some(w), 0) => ByteOffset::WordDynamic(w),
                (Some(w), c) => {
                    let words = c >> 2;
                    let (op, mag) = if words < 0 {
                        (naga::BinaryOperator::Subtract, words.unsigned_abs() as u32)
                    } else {
                        (naga::BinaryOperator::Add, words as u32)
                    };
                    let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mag)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op,
                            left: w,
                            right: cw,
                        },
                    );
                    ByteOffset::WordDynamic(sum)
                }
            }
        } else {
            match (acc_dyn, acc_const) {
                (None, c) => ByteOffset::Const(c),
                (Some(d), 0) => ByteOffset::Dynamic(d),
                (Some(d), c) => {
                    let (op, mag) = if c < 0 {
                        (naga::BinaryOperator::Subtract, c.unsigned_abs() as u32)
                    } else {
                        (naga::BinaryOperator::Add, c as u32)
                    };
                    let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mag)));
                    let sum = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op,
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
                let words = c >> 2;
                let (op, mag) = if words < 0 {
                    (naga::BinaryOperator::Subtract, words.unsigned_abs() as u32)
                } else {
                    (naga::BinaryOperator::Add, words as u32)
                };
                let cw = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mag)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op,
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
                let (op, mag) = if c < 0 {
                    (naga::BinaryOperator::Subtract, c.unsigned_abs() as u32)
                } else {
                    (naga::BinaryOperator::Add, c as u32)
                };
                let cl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mag)));
                let sum = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op,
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

    pub(super) fn offset_to_u32_expr(
        &mut self,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c as u32)))
            }
            ByteOffset::WordDynamic(w) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: w,
                        right: c2,
                    },
                )
            }
            ByteOffset::Dynamic(h) => h,
        }
    }

    pub(super) fn offset_to_word_u32_expr(
        &mut self,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => self.add_pre_emit(naga::Expression::Literal(
                naga::Literal::U32((c >> 2) as u32),
            )),
            ByteOffset::WordDynamic(w) => w,
            ByteOffset::Dynamic(h) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: h,
                        right: c2,
                    },
                )
            }
        }
    }

    pub(crate) fn bind_ptr(
        &mut self,
        vid: ValueId,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let Some(top) = self.ptr_scope_stack.last_mut() {
            top.insert(vid, pinfo);
        }
        if let Some(&ppv) = self.ptr_phi_vars.get(&vid) {
            let off = if ppv.word_aligned {
                self.offset_to_word_u32_expr(pinfo.offset, out)
            } else {
                self.offset_to_u32_expr(pinfo.offset, out)
            };
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: off,
                },
                naga::Span::UNDEFINED,
            );
            if let Some(tv) = ppv.tag_var {
                let tag_expr = self.remap_ptr_tag_to_base(pinfo, ppv.base, vid, out)?;
                let tag_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tv));
                out.push(
                    naga::Statement::Store {
                        pointer: tag_ptr,
                        value: tag_expr,
                    },
                    naga::Span::UNDEFINED,
                );
            } else {
                self.verify_single_origin_spill_base(pinfo.base, ppv.base, vid)?;
            }
        }
        Ok(())
    }

    pub(crate) fn eval_ptr(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<PtrInfo, AirError> {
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
            return Ok(self.load_ptr_phi_var(ppv, out));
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

    // -----------------------------------------------------------------------
    // Pointer instruction lowering helpers (Phi, Load, Store, Select, Cast, Cmp)
    // -----------------------------------------------------------------------

    fn load_ptr_phi_var(
        &mut self,
        ppv: super::PtrPhiVar,
        out: &mut naga::Block,
    ) -> PtrInfo {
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
        PtrInfo {
            base: ppv.base,
            offset,
            tag,
        }
    }

    pub(super) fn emit_ptr_phi(&mut self, result: ValueId, out: &mut naga::Block) {
        if let Some(&ppv) = self.ptr_phi_vars.get(&result) {
            let info = self.load_ptr_phi_var(ppv, out);
            if let Some(top) = self.ptr_scope_stack.last_mut() {
                top.insert(result, info);
            }
        }
    }

    pub(super) fn emit_ptr_load(
        &mut self,
        result: ValueId,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if matches!(pinfo.base, PtrBase::Multi(_)) {
            return Err(AirError::Lower(
                "loading a pointer value through a multi-origin pointer is unsupported".to_string(),
            ));
        }
        let slot_off = match pinfo.offset {
            ByteOffset::Const(c) => u32::try_from(c).ok(),
            ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
        };
        let loaded_base = match pinfo.base {
            PtrBase::Local { local } => {
                let lookup_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                    None
                } else {
                    slot_off
                };
                self.alloca_stored_ptr_base
                    .get(&(local, lookup_off))
                    .copied()
                    .or_else(|| self.ptr_bases.get(&result).copied())
                    .unwrap_or(PtrBase::Null)
            }
            _ => self.ptr_bases.get(&result).copied().unwrap_or(PtrBase::Null),
        };
        let const_slot_off = match (pinfo.base, slot_off) {
            (PtrBase::Local { local }, Some(so))
                if !self.alloca_dyn_ptr_accesses.contains(&local)
                    && !self.alloca_clobbered_locals.contains(&local) =>
            {
                match self.alloca_stored_ptr_off.get(&(local, so)) {
                    Some(&ConstOffset::Const(c)) => Some(c),
                    _ => None,
                }
            }
            _ => None,
        };
        let loaded_offset = if let Some(c) = const_slot_off {
            ByteOffset::Const(c)
        } else {
            let off = self.load_u32_word(pinfo, out)?;
            if self.ptr_align4.contains(&result) {
                let w = self.offset_to_word_u32_expr(ByteOffset::Dynamic(off), out);
                ByteOffset::WordDynamic(w)
            } else {
                ByteOffset::Dynamic(off)
            }
        };
        let loaded_ptr = if let PtrBase::Multi(id) = loaded_base {
            let tag_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
            let tag = self.load_u32_word(tag_p, out)?;
            PtrInfo::multi(id, loaded_offset, tag)
        } else {
            PtrInfo::single(loaded_base, loaded_offset)
        };
        self.bind_ptr(result, loaded_ptr, out)
    }

    pub(super) fn emit_agg_ptr_load_tags(
        &mut self,
        result: ValueId,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        ptr_fields: Vec<(Vec<u32>, u32)>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Local { local } = pinfo.base {
            let is_dyn = self.alloca_dyn_ptr_accesses.contains(&local);
            let base_off = match pinfo.offset {
                ByteOffset::Const(c) => u32::try_from(c).ok(),
                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
            };
            for (path, field_off) in ptr_fields {
                let key = if is_dyn {
                    (local, None)
                } else if let Some(c) = base_off {
                    (local, Some(c.wrapping_add(field_off)))
                } else {
                    (local, None)
                };
                if let Some(&PtrBase::Multi(id)) = self.alloca_stored_ptr_base.get(&key) {
                    let mut cur = val;
                    for &idx in &path {
                        cur = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: cur,
                                index: idx,
                            },
                        );
                    }
                    let tag_p = self.add_byte_offset(
                        pinfo,
                        ByteOffset::Const(i64::from(field_off) + 4),
                        out,
                    );
                    let tag = self.load_u32_word(tag_p, out)?;
                    if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
                        top.insert(
                            (result, path),
                            PtrInfo::multi(id, ByteOffset::Dynamic(cur), tag),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_ptr_store(
        &mut self,
        pinfo: PtrInfo,
        val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if matches!(pinfo.base, PtrBase::Multi(_)) {
            return Err(AirError::Lower(
                "storing a pointer value through a multi-origin pointer is unsupported".to_string(),
            ));
        }
        let stored_ptr = self.eval_ptr(val, out)?;
        let slot_base = if let PtrBase::Local { local } = pinfo.base {
            let slot_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                None
            } else {
                match pinfo.offset {
                    ByteOffset::Const(c) => match u32::try_from(c) {
                        Ok(so) => Some(so),
                        Err(_) => {
                            self.mark_alloca_dyn_ptr_access(local)?;
                            None
                        }
                    },
                    ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => {
                        self.mark_alloca_dyn_ptr_access(local)?;
                        None
                    }
                }
            };
            let key = (local, slot_off);
            let existing = self.alloca_stored_ptr_base.get(&key).copied();
            let merged = if self.is_undef_or_poison(val) {
                existing.unwrap_or(PtrBase::Null)
            } else if let Some(prev) = existing {
                self.merge_ptr_bases(prev, stored_ptr.base)?
            } else {
                stored_ptr.base
            };
            self.alloca_stored_ptr_base.insert(key, merged);
            Some(merged)
        } else if matches!(stored_ptr.base, PtrBase::Multi(_)) {
            return Err(AirError::Lower(
                "storing multi-origin pointer into non-local memory is unsupported".to_string(),
            ));
        } else {
            None
        };
        let off = self.offset_to_u32_expr(stored_ptr.offset, out);
        self.store_u32_word(pinfo, off, out)?;
        if let Some(sb @ PtrBase::Multi(_)) = slot_base {
            let tag = self.remap_ptr_tag_to_base(stored_ptr, sb, val, out)?;
            let tag_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
            self.store_u32_word(tag_p, tag, out)?;
        }
        Ok(())
    }

    pub(super) fn check_agg_ptr_store(
        &self,
        pinfo: PtrInfo,
        val: ValueId,
        ptr_fields: &[(Vec<u32>, u32)],
    ) -> Result<(), AirError> {
        if matches!(pinfo.base, PtrBase::Multi(_)) {
            return Err(AirError::Lower(
                "storing a pointer-bearing aggregate through a multi-origin pointer is unsupported"
                    .to_string(),
            ));
        }
        if !matches!(pinfo.base, PtrBase::Local { .. }) {
            for (path, _) in ptr_fields {
                let is_multi = self
                    .lookup_agg_ptr(val, path)
                    .is_some_and(|fp| matches!(fp.base, PtrBase::Multi(_)))
                    || self
                        .agg_ptr_bases
                        .get(&(val, path.clone()))
                        .is_some_and(|b| matches!(b, PtrBase::Multi(_)));
                if is_multi {
                    return Err(AirError::Lower(
                        "storing aggregate containing multi-origin pointer into non-local memory is unsupported"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_agg_ptr_store_tags(
        &mut self,
        pinfo: PtrInfo,
        val: ValueId,
        ptr_fields: Vec<(Vec<u32>, u32)>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Local { local } = pinfo.base {
            let base_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                None
            } else {
                match pinfo.offset {
                    ByteOffset::Const(c) => match u32::try_from(c) {
                        Ok(so) => Some(so),
                        Err(_) => {
                            self.mark_alloca_dyn_ptr_access(local)?;
                            None
                        }
                    },
                    ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => {
                        self.mark_alloca_dyn_ptr_access(local)?;
                        None
                    }
                }
            };
            for (path, field_off) in ptr_fields {
                let key = match base_off {
                    Some(c) => (local, Some(c.wrapping_add(field_off))),
                    None => (local, None),
                };
                let Some(sb @ PtrBase::Multi(_)) =
                    self.alloca_stored_ptr_base.get(&key).copied()
                else {
                    continue;
                };
                let tag = if let Some(fp) = self.lookup_agg_ptr(val, &path) {
                    self.remap_ptr_tag_to_base(fp, sb, val, out)?
                } else if let Some(&fb) = self.agg_ptr_bases.get(&(val, path.clone())) {
                    if matches!(fb, PtrBase::Multi(_)) {
                        return Err(AirError::Lower(
                            "storing aggregate containing multi-origin pointer without runtime tag is unsupported"
                                .to_string(),
                        ));
                    }
                    self.remap_ptr_tag_to_base(
                        PtrInfo::single(fb, ByteOffset::Const(0)),
                        sb,
                        val,
                        out,
                    )?
                } else if self.is_undef_or_poison(val) {
                    continue;
                } else {
                    self.remap_ptr_tag_to_base(
                        PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)),
                        sb,
                        val,
                        out,
                    )?
                };
                let tag_p = self.add_byte_offset(
                    pinfo,
                    ByteOffset::Const(i64::from(field_off) + 4),
                    out,
                );
                self.store_u32_word(tag_p, tag, out)?;
            }
        }
        Ok(())
    }

    pub(super) fn emit_ptr_select(
        &mut self,
        result: ValueId,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if self.is_undef_or_poison(true_val) && !self.is_undef_or_poison(false_val) {
            let pf = self.eval_ptr(false_val, out)?;
            self.bind_ptr(result, pf, out)?;
        } else if self.is_undef_or_poison(false_val) && !self.is_undef_or_poison(true_val) {
            let pt = self.eval_ptr(true_val, out)?;
            self.bind_ptr(result, pt, out)?;
        } else {
            let pt = self.eval_ptr(true_val, out)?;
            let pf = self.eval_ptr(false_val, out)?;
            let c = self.eval_bool(cond, out)?;
            let new_offset = match (pt.offset, pf.offset) {
                (ByteOffset::Const(a), ByteOffset::Const(b)) if a == b => ByteOffset::Const(a),
                _ => {
                    let both_w = self.ptr_align4.contains(&result)
                        || (Self::offset_is_word_aligned(pt.offset)
                            && Self::offset_is_word_aligned(pf.offset));
                    let (ot, of) = if both_w {
                        (
                            self.offset_to_word_u32_expr(pt.offset, out),
                            self.offset_to_word_u32_expr(pf.offset, out),
                        )
                    } else {
                        (
                            self.offset_to_u32_expr(pt.offset, out),
                            self.offset_to_u32_expr(pf.offset, out),
                        )
                    };
                    let sel_off = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: c,
                            accept: ot,
                            reject: of,
                        },
                    );
                    if both_w {
                        ByteOffset::WordDynamic(sel_off)
                    } else {
                        ByteOffset::Dynamic(sel_off)
                    }
                }
            };
            if pt.base == pf.base && !matches!(pt.base, PtrBase::Multi(_)) {
                self.bind_ptr(result, PtrInfo::single(pt.base, new_offset), out)?;
            } else {
                let merged_base = self.merge_ptr_bases(pt.base, pf.base)?;
                let pinfo = if let PtrBase::Multi(id) = merged_base {
                    let t_tag = self.remap_ptr_tag_to_base(pt, merged_base, true_val, out)?;
                    let f_tag = self.remap_ptr_tag_to_base(pf, merged_base, false_val, out)?;
                    let sel_tag = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: c,
                            accept: t_tag,
                            reject: f_tag,
                        },
                    );
                    PtrInfo::multi(id, new_offset, sel_tag)
                } else {
                    PtrInfo::single(merged_base, new_offset)
                };
                self.bind_ptr(result, pinfo, out)?;
            }
        }
        Ok(())
    }

    pub(super) fn emit_ptr_extract_value(
        &mut self,
        result: ValueId,
        agg: ValueId,
        indices: &[u32],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let pinfo = if let Some(p) = self.lookup_agg_ptr(agg, indices) {
            p
        } else {
            let base = self
                .agg_ptr_bases
                .get(&(agg, indices.to_vec()))
                .copied()
                .or_else(|| self.ptr_bases.get(&result).copied())
                .unwrap_or(PtrBase::Null);
            let offset = if matches!(
                base,
                PtrBase::Texture { .. }
                    | PtrBase::Sampler { .. }
                    | PtrBase::Null
                    | PtrBase::DisabledFc
                    | PtrBase::FuncConst(_)
            ) {
                ByteOffset::Const(0)
            } else {
                let mut cur = self.eval_value(agg, out)?;
                for &idx in indices {
                    cur = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: cur,
                            index: idx,
                        },
                    );
                }
                if self.ptr_align4.contains(&result) {
                    ByteOffset::WordDynamic(
                        self.offset_to_word_u32_expr(ByteOffset::Dynamic(cur), out),
                    )
                } else {
                    ByteOffset::Dynamic(cur)
                }
            };
            if matches!(base, PtrBase::Multi(_)) {
                return Err(AirError::Lower(
                    "multi-origin pointer in cross-block aggregate is unsupported".to_string(),
                ));
            }
            PtrInfo::single(base, offset)
        };
        self.bind_ptr(result, pinfo, out)
    }

    pub(super) fn try_emit_ptr_cast(
        &mut self,
        result: ValueId,
        dst_ty: TypeId,
        op: CastOp,
        operand: ValueId,
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        match op {
            CastOp::AddrSpaceCast => {
                let p = self.eval_ptr(operand, out)?;
                self.bind_ptr(result, p, out)?;
                Ok(true)
            }
            CastOp::BitCast if matches!(self.air.get_type(dst_ty)?, AirType::Pointer { .. }) => {
                let p = self.eval_ptr(operand, out)?;
                self.bind_ptr(result, p, out)?;
                Ok(true)
            }
            CastOp::PtrToInt => {
                let p = self.eval_ptr(operand, out)?;
                let off = self.offset_to_u32_expr(p.offset, out);
                let val = if matches!(self.air.get_type(dst_ty)?, AirType::Int(1)) {
                    let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: off,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else if self.use_native_i64()
                    && matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: off,
                            target: naga::Scalar::U64,
                        },
                    )
                } else {
                    off
                };
                self.bind_val(result, val, out);
                Ok(true)
            }
            CastOp::IntToPtr => {
                let off = self.eval_u32_index(operand, out)?;
                self.bind_ptr(
                    result,
                    PtrInfo::single(PtrBase::Null, ByteOffset::Dynamic(off)),
                    out,
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn lookup_agg_ptr(&self, agg: ValueId, indices: &[u32]) -> Option<PtrInfo> {
        for scope in self.agg_ptr_scope_stack.iter().rev() {
            if let Some(&p) = scope.get(&(agg, indices.to_vec())) {
                return Some(p);
            }
        }
        None
    }

    fn collect_agg_ptrs_in_scope(&self, agg: ValueId) -> Vec<(Vec<u32>, PtrInfo)> {
        let mut merged: std::collections::BTreeMap<Vec<u32>, PtrInfo> =
            std::collections::BTreeMap::new();
        for scope in &self.agg_ptr_scope_stack {
            for ((vid, path), &pinfo) in scope {
                if *vid == agg {
                    merged.insert(path.clone(), pinfo);
                }
            }
        }
        merged.into_iter().collect()
    }

    pub(super) fn propagate_agg_ptr_on_insert(
        &mut self,
        agg: ValueId,
        elem: ValueId,
        indices: &[u32],
        result: ValueId,
        inserted_ptr: Option<PtrInfo>,
    ) {
        let inherited = self.collect_agg_ptrs_in_scope(agg);
        let elem_subs = self.collect_agg_ptrs_in_scope(elem);
        if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
            for (path, pinfo) in inherited {
                if !path.starts_with(indices) {
                    top.insert((result, path), pinfo);
                }
            }
            if let Some(pinfo) = inserted_ptr {
                top.insert((result, indices.to_vec()), pinfo);
            }
            for (sub, pinfo) in elem_subs {
                let mut full = indices.to_vec();
                full.extend_from_slice(&sub);
                top.insert((result, full), pinfo);
            }
        }
    }

    pub(super) fn propagate_agg_ptr_on_extract(
        &mut self,
        agg: ValueId,
        indices: &[u32],
        result: ValueId,
    ) {
        let inherited = self.collect_agg_ptrs_in_scope(agg);
        if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
            for (path, pinfo) in inherited {
                if path.starts_with(indices) {
                    top.insert((result, path[indices.len()..].to_vec()), pinfo);
                }
            }
        }
    }

    pub(super) fn emit_ptr_cmp(
        &mut self,
        pred: CmpPred,
        pl: PtrInfo,
        pr: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let map_ordered_op = |p: CmpPred| -> Result<naga::BinaryOperator, AirError> {
            match p {
                CmpPred::IEq => Ok(naga::BinaryOperator::Equal),
                CmpPred::INe => Ok(naga::BinaryOperator::NotEqual),
                CmpPred::IUgt | CmpPred::ISgt => Ok(naga::BinaryOperator::Greater),
                CmpPred::IUge | CmpPred::ISge => Ok(naga::BinaryOperator::GreaterEqual),
                CmpPred::IUlt | CmpPred::ISlt => Ok(naga::BinaryOperator::Less),
                CmpPred::IUle | CmpPred::ISle => Ok(naga::BinaryOperator::LessEqual),
                _ => Err(AirError::Lower(
                    "invalid pointer comparison predicate".to_string(),
                )),
            }
        };

        if !matches!(pl.base, PtrBase::Multi(_)) && !matches!(pr.base, PtrBase::Multi(_)) {
            if pl.base != pr.base {
                return match pred {
                    CmpPred::IEq => Ok(self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(false),
                    ))),
                    CmpPred::INe => Ok(self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(true),
                    ))),
                    _ => Err(AirError::Lower(
                        "ordered pointer comparison across different buffers is unsupported"
                            .to_string(),
                    )),
                };
            }
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let nop = map_ordered_op(pred)?;
            return Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: nop,
                    left: ol,
                    right: or,
                },
            ));
        }

        let l_bases = self.expand_ptr_base(pl.base);
        let r_bases = self.expand_ptr_base(pr.base);
        let mut overlap: Vec<(usize, usize, PtrBase)> = Vec::new();
        for (li, &lb) in l_bases.iter().enumerate() {
            if let Some(ri) = r_bases.iter().position(|&rb| rb == lb) {
                overlap.push((li, ri, lb));
            }
        }
        if overlap.is_empty() {
            return match pred {
                CmpPred::IEq => Ok(self.add_pre_emit(naga::Expression::Literal(
                    naga::Literal::Bool(false),
                ))),
                CmpPred::INe => Ok(self.add_pre_emit(naga::Expression::Literal(
                    naga::Literal::Bool(true),
                ))),
                _ => Err(AirError::Lower(
                    "ordered pointer comparison across different buffers is unsupported"
                        .to_string(),
                )),
            };
        }

        if !matches!(pred, CmpPred::IEq | CmpPred::INe) {
            if !overlap.iter().any(|&(_, _, b)| b != PtrBase::Null) {
                return Err(AirError::Lower(
                    "ordered pointer comparison across different buffers is unsupported"
                        .to_string(),
                ));
            }
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let nop = map_ordered_op(pred)?;
            return Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: nop,
                    left: ol,
                    right: or,
                },
            ));
        }

        let eq = if pl.base == pr.base {
            let lt = pl.tag.ok_or_else(|| {
                AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
            })?;
            let rt = pr.tag.ok_or_else(|| {
                AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
            })?;
            let same_tag = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: lt,
                    right: rt,
                },
            );
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let off_eq = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: ol,
                    right: or,
                },
            );
            let off_match = if let Some(ni) = l_bases.iter().position(|&b| b == PtrBase::Null) {
                let nlit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    ni as u32,
                )));
                let is_null = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: lt,
                        right: nlit,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::LogicalOr,
                        left: is_null,
                        right: off_eq,
                    },
                )
            } else {
                off_eq
            };
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: same_tag,
                    right: off_match,
                },
            )
        } else {
            let need_off_eq = overlap.iter().any(|&(_, _, b)| b != PtrBase::Null);
            let off_eq = if need_off_eq {
                let ol = self.offset_to_u32_expr(pl.offset, out);
                let or = self.offset_to_u32_expr(pr.offset, out);
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: ol,
                        right: or,
                    },
                ))
            } else {
                None
            };
            let mut acc: Option<naga::Handle<naga::Expression>> = None;
            let emit_arm_tag_eq = |this: &mut Self,
                                   p: PtrInfo,
                                   arm_idx: usize,
                                   out: &mut naga::Block|
             -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
                if !matches!(p.base, PtrBase::Multi(_)) {
                    return Ok(None);
                }
                let tag = p.tag.ok_or_else(|| {
                    AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
                })?;
                let lit = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    arm_idx as u32,
                )));
                Ok(Some(this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: tag,
                        right: lit,
                    },
                )))
            };
            for (li, ri, b) in overlap {
                let lc = emit_arm_tag_eq(self, pl, li, out)?;
                let rc = emit_arm_tag_eq(self, pr, ri, out)?;
                let mut pair = match (lc, rc) {
                    (Some(a), Some(c)) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: a,
                            right: c,
                        },
                    ),
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(true),
                    )),
                };
                if b != PtrBase::Null {
                    let oe = off_eq.expect("computed for non-Null overlap");
                    pair = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: pair,
                            right: oe,
                        },
                    );
                }
                acc = Some(match acc {
                    Some(prev) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalOr,
                            left: prev,
                            right: pair,
                        },
                    ),
                    None => pair,
                });
            }
            acc.unwrap_or_else(|| {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)))
            })
        };

        if pred == CmpPred::INe {
            Ok(self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: eq,
                },
            ))
        } else {
            Ok(eq)
        }
    }
}
