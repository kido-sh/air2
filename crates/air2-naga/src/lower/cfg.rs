// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Structured CFG lowering, SSA/alloca prescan, predication, state machines, and PHI edges.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{
    AirBuiltin, AirConst, AirInst, AirType, AirValueKind, BinOp, BlockId, CastOp, TypeId, ValueId,
};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderArgKind;

use super::{
    add_type, for_each_inst_operand, ByteOffset, ConstOffset, LowerCtx, PtrBase, PtrInfo,
    PtrPhiVar, MAX_ALLOCA_BYTES, MAX_NAGA_EXPRS, MAX_RECURSION_DEPTH, MAX_TOTAL_ALLOCA_BYTES,
};

impl<'a> LowerCtx<'a> {
    /// Pre-scan PHIs, cross-block SSA values, and `alloca` instructions so every
    /// `LocalVariable` is registered in `naga_fn.local_variables` before codegen.
    pub(super) fn prescan_ssa_and_allocas(&mut self, tree: &[StructuredNode]) -> Result<(), AirError> {
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut def_ty: HashMap<ValueId, TypeId> = HashMap::new();

        for (bi, bb) in self.func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                if let Some(res) = inst.result_id() {
                    def_block.insert(res, bi);
                    if let Ok(v) = self.air.resolve_value(self.func, res) {
                        def_ty.insert(res, v.ty);
                    }
                }
                match inst {
                    AirInst::Alloca {
                        result,
                        alloc_ty,
                        count,
                        ..
                    } => {
                        let cnt = self.const_u32(*count).ok_or_else(|| {
                            AirError::Lower("dynamic-size alloca is unsupported".to_string())
                        })?;
                        let cnt = cnt.max(1);
                        let (elem_sz, _) = self.air.type_layout(*alloc_ty, 0)?;
                        let bytes = elem_sz
                            .checked_mul(cnt)
                            .ok_or_else(|| AirError::Lower("alloca size overflow".to_string()))?;
                        if bytes > MAX_ALLOCA_BYTES {
                            return Err(AirError::Lower(format!(
                                "alloca size {bytes} exceeds {MAX_ALLOCA_BYTES} bytes"
                            )));
                        }
                        self.total_alloca_bytes = self
                            .total_alloca_bytes
                            .checked_add(bytes)
                            .ok_or_else(|| AirError::Lower("total alloca overflow".to_string()))?;
                        if self.total_alloca_bytes > MAX_TOTAL_ALLOCA_BYTES {
                            return Err(AirError::Lower(
                                "total alloca stack size exceeds 64 KiB".to_string(),
                            ));
                        }
                        let words = bytes.div_ceil(4).max(1);
                        let arr_ty = add_type(
                            &mut self.module,
                            naga::TypeInner::Array {
                                base: self.ty_u32,
                                size: naga::ArraySize::Constant(
                                    NonZeroU32::new(words).expect("non-zero"),
                                ),
                                stride: 4,
                            },
                            None,
                        );
                        let lv = self.naga_fn.local_variables.append(
                            naga::LocalVariable {
                                name: Some(format!("alloca_{result}")),
                                ty: arr_ty,
                                init: None,
                            },
                            naga::Span::UNDEFINED,
                        );
                        let base = PtrBase::Local { local: lv };
                        self.ptr_bases.insert(*result, base);
                        self.ptr_info.insert(
                            *result,
                            PtrInfo::single(base, ByteOffset::Const(0)),
                        );
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } => {
                        self.block_phis
                            .entry(bi)
                            .or_default()
                            .push((*result, *ty, incoming.clone()));
                        self.cross_block_vals.insert(*result);
                    }
                    _ => {}
                }
            }
        }

        // Propagate pointer bases and constant byte offsets through module ConstGep/ConstCast,
        // GEP, BitCast, AddrSpaceCast, Pointer PHIs, Select, and Store+Load through local allocas.
        let mut const_gep_off: HashMap<ValueId, ConstOffset> = HashMap::new();
        let mut alloca_clobbered_ranges: HashMap<
            naga::Handle<naga::LocalVariable>,
            BTreeSet<(u32, u32)>,
        > = HashMap::new();
        let mut alloca_ptr_write_offs: HashMap<
            naga::Handle<naga::LocalVariable>,
            BTreeSet<u32>,
        > = HashMap::new();
        for (&vid, pinfo) in &self.ptr_info {
            if let ByteOffset::Const(c) = pinfo.offset {
                const_gep_off.insert(vid, ConstOffset::Const(c));
            } else {
                const_gep_off.insert(vid, ConstOffset::Dynamic);
            }
        }
        let phi_count: usize = self.block_phis.values().map(Vec::len).sum();
        let max_prop_iters = (self.func.blocks.len() * 4 + phi_count * 2).clamp(32, 1024);
        let mut converged = false;
        for _ in 0..max_prop_iters {
            let mut changed = false;
            // Propagate through module-level and function-local ConstGep / ConstCast.
            let mod_len = self.air.module_values.len();
            for (idx, v) in self
                .air
                .module_values
                .iter()
                .enumerate()
                .chain(self.func.local_values.iter().enumerate().map(|(i, v)| (mod_len + i, v)))
            {
                let vid = idx;
                match &v.kind {
                    AirValueKind::Const(AirConst::ConstGep {
                        source_elem_ty,
                        base,
                        indices,
                    }) => {
                        if let Some(b) = self.static_ptr_base(*base) {
                            self.merge_ptr_base_into(vid, b, &mut changed)?;
                        }
                        if let Some(base_off) = self.static_const_off(&const_gep_off, *base) {
                            let next_off = match base_off {
                                ConstOffset::Const(c) => {
                                    if let Some(delta) =
                                        self.try_const_gep_delta(*base, *source_elem_ty, indices)
                                    {
                                        ConstOffset::Const(c.wrapping_add(delta))
                                    } else {
                                        ConstOffset::Dynamic
                                    }
                                }
                                ConstOffset::Dynamic => ConstOffset::Dynamic,
                            };
                            Self::merge_const_off(&mut const_gep_off, vid, next_off, &mut changed);
                        }
                    }
                    AirValueKind::Const(AirConst::ConstCast { op, val }) => {
                        if let Some(b) = self.static_ptr_base(*val) {
                            self.merge_ptr_base_into(vid, b, &mut changed)?;
                        }
                        if matches!(op, CastOp::BitCast | CastOp::AddrSpaceCast) {
                            if let Some(off) = self.static_const_off(&const_gep_off, *val) {
                                Self::merge_const_off(&mut const_gep_off, vid, off, &mut changed);
                            }
                        } else if matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                            Self::merge_const_off(
                                &mut const_gep_off,
                                vid,
                                ConstOffset::Dynamic,
                                &mut changed,
                            );
                        }
                    }
                    _ => {}
                }
            }
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    match inst {
                        AirInst::Gep {
                            result,
                            source_elem_ty,
                            base,
                            indices,
                            ..
                        } => {
                            if let Some(b) = self.static_ptr_base(*base) {
                                self.merge_ptr_base_into(*result, b, &mut changed)?;
                            }
                            if let Some(base_off) = self.static_const_off(&const_gep_off, *base) {
                                let next_off = match base_off {
                                    ConstOffset::Const(c) => {
                                        if let Some(delta) = self.try_const_gep_delta(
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
                                Self::merge_const_off(
                                    &mut const_gep_off,
                                    *result,
                                    next_off,
                                    &mut changed,
                                );
                            }
                        }
                        AirInst::Cast {
                            result,
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            if let Some(b) = self.static_ptr_base(*operand) {
                                self.merge_ptr_base_into(*result, b, &mut changed)?;
                            }
                            if let Some(off) = self.static_const_off(&const_gep_off, *operand) {
                                Self::merge_const_off(
                                    &mut const_gep_off,
                                    *result,
                                    off,
                                    &mut changed,
                                );
                            }
                        }
                        AirInst::Cast { result, ty, .. }
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                        {
                            Self::merge_const_off(
                                &mut const_gep_off,
                                *result,
                                ConstOffset::Dynamic,
                                &mut changed,
                            );
                        }
                        AirInst::Freeze { result, ty, val } => {
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                if let Some(b) = self.static_ptr_base(*val) {
                                    self.merge_ptr_base_into(*result, b, &mut changed)?;
                                }
                                if let Some(off) = self.static_const_off(&const_gep_off, *val) {
                                    Self::merge_const_off(
                                        &mut const_gep_off,
                                        *result,
                                        off,
                                        &mut changed,
                                    );
                                }
                            } else {
                                let sub_entries: Vec<(Vec<u32>, PtrBase)> = self
                                    .agg_ptr_bases
                                    .iter()
                                    .filter(|((v, _), _)| *v == *val)
                                    .map(|((_, p), &b)| (p.clone(), b))
                                    .collect();
                                for (p, b) in sub_entries {
                                    self.merge_agg_ptr_base_into(*result, p, b, &mut changed)?;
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
                            let inherited: Vec<(Vec<u32>, PtrBase)> = self
                                .agg_ptr_bases
                                .iter()
                                .filter(|((v, p), _)| *v == *agg && !p.starts_with(indices))
                                .map(|((_, p), &b)| (p.clone(), b))
                                .collect();
                            for (p, b) in inherited {
                                if self.agg_ptr_bases.insert((*result, p), b) != Some(b) {
                                    changed = true;
                                }
                            }
                            if let Some(b) = self.static_ptr_base(*elem) {
                                if self
                                    .agg_ptr_bases
                                    .insert((*result, indices.clone()), b)
                                    != Some(b)
                                {
                                    changed = true;
                                }
                            }
                            let sub_entries: Vec<(Vec<u32>, PtrBase)> = self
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
                                if self.agg_ptr_bases.insert((*result, p), b) != Some(b) {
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
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                if let Some(&b) =
                                    self.agg_ptr_bases.get(&(*agg, indices.clone()))
                                {
                                    self.merge_ptr_base_into(*result, b, &mut changed)?;
                                }
                                Self::merge_const_off(
                                    &mut const_gep_off,
                                    *result,
                                    ConstOffset::Dynamic,
                                    &mut changed,
                                );
                            } else {
                                let sub_entries: Vec<(Vec<u32>, PtrBase)> = self
                                    .agg_ptr_bases
                                    .iter()
                                    .filter(|((v, p), _)| *v == *agg && p.starts_with(indices))
                                    .map(|((_, p), &b)| (p[indices.len()..].to_vec(), b))
                                    .collect();
                                for (sub, b) in sub_entries {
                                    self.merge_agg_ptr_base_into(*result, sub, b, &mut changed)?;
                                }
                            }
                        }
                        AirInst::ExtractElement { result, ty, .. }
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                        {
                            Self::merge_const_off(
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
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let bt = self.static_ptr_base(*true_val);
                            let bf = self.static_ptr_base(*false_val);
                            let merged = match (bt, bf) {
                                (Some(a), Some(b)) => Some(self.merge_ptr_bases(a, b)?),
                                (Some(a), None) | (None, Some(a)) => Some(a),
                                (None, None) => None,
                            };
                            if let Some(m) = merged {
                                self.merge_ptr_base_into(*result, m, &mut changed)?;
                            }
                            let ot = if self.is_undef_or_poison(*true_val) {
                                None
                            } else {
                                self.static_const_off(&const_gep_off, *true_val)
                            };
                            let of = if self.is_undef_or_poison(*false_val) {
                                None
                            } else {
                                self.static_const_off(&const_gep_off, *false_val)
                            };
                            let merged_off = match (ot, of) {
                                (Some(a), Some(b)) => Some(a.merge(b)),
                                (Some(a), None) | (None, Some(a)) => Some(a),
                                (None, None) => None,
                            };
                            if let Some(mo) = merged_off {
                                Self::merge_const_off(
                                    &mut const_gep_off,
                                    *result,
                                    mo,
                                    &mut changed,
                                );
                            }
                        }
                        AirInst::Select {
                            result,
                            true_val,
                            false_val,
                            ..
                        } => {
                            let entries: Vec<(Vec<u32>, PtrBase)> = [*true_val, *false_val]
                                .into_iter()
                                .flat_map(|src_v| {
                                    self.agg_ptr_bases
                                        .iter()
                                        .filter(move |((v, _), _)| *v == src_v)
                                        .map(|((_, p), &b)| (p.clone(), b))
                                })
                                .collect();
                            for (p, b) in entries {
                                self.merge_agg_ptr_base_into(*result, p, b, &mut changed)?;
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            let val_air = self.air.resolve_value(self.func, *val).ok();
                            let val_is_ptr = val_air.as_ref().is_some_and(|v| {
                                matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. }))
                            });
                            match self.ptr_bases.get(ptr).copied() {
                                Some(PtrBase::Local { local }) => {
                                    match self.static_const_off(&const_gep_off, *ptr) {
                                        Some(ConstOffset::Const(slot_off)) => {
                                            if val_is_ptr {
                                                self.record_ptr_slot_write(
                                                    &mut alloca_ptr_write_offs,
                                                    local,
                                                    slot_off,
                                                    &mut changed,
                                                );
                                                if let Some(stored_base) =
                                                    self.static_ptr_base(*val)
                                                {
                                                    let key = if self
                                                        .alloca_dyn_ptr_accesses
                                                        .contains(&local)
                                                    {
                                                        (local, None)
                                                    } else {
                                                        (local, Some(slot_off))
                                                    };
                                                    self.merge_alloca_slot_base(
                                                        key,
                                                        stored_base,
                                                        &mut changed,
                                                    )?;
                                                }
                                                if !self.is_undef_or_poison(*val) {
                                                    if let Some(co) = self
                                                        .static_const_off(&const_gep_off, *val)
                                                    {
                                                        let eff = if Self::slot_overlaps_clobbered(
                                                            &alloca_clobbered_ranges,
                                                            local,
                                                            slot_off,
                                                        ) || Self::slot_overlaps_other_ptr_write(
                                                            &alloca_ptr_write_offs,
                                                            local,
                                                            slot_off,
                                                        ) {
                                                            ConstOffset::Dynamic
                                                        } else {
                                                            co
                                                        };
                                                        self.merge_alloca_slot_off(
                                                            local,
                                                            slot_off,
                                                            eff,
                                                            &mut changed,
                                                        );
                                                    }
                                                }
                                            } else if let Some(val_air) = val_air {
                                                let val_ty = val_air.ty;
                                                match self.air.type_layout(val_ty, 0) {
                                                    Ok((sz, _)) => {
                                                        self.record_clobbered_range(
                                                            &mut alloca_clobbered_ranges,
                                                            local,
                                                            slot_off,
                                                            sz,
                                                            &mut changed,
                                                        );
                                                    }
                                                    Err(_) => {
                                                        if self
                                                            .alloca_clobbered_locals
                                                            .insert(local)
                                                        {
                                                            changed = true;
                                                        }
                                                    }
                                                }
                                                let mut agg_entries: Vec<(Vec<u32>, PtrBase)> =
                                                    self.agg_ptr_bases
                                                        .iter()
                                                        .filter(|((vid, _), _)| *vid == *val)
                                                        .map(|((_, p), &b)| (p.clone(), b))
                                                        .collect();
                                                agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
                                                for (path, stored_base) in agg_entries {
                                                    if self
                                                        .alloca_dyn_ptr_accesses
                                                        .contains(&local)
                                                    {
                                                        self.merge_alloca_slot_base(
                                                            (local, None),
                                                            stored_base,
                                                            &mut changed,
                                                        )?;
                                                    } else if let Some(field_off) =
                                                        self.agg_path_byte_offset(val_ty, &path)
                                                    {
                                                        let key = (
                                                            local,
                                                            Some(slot_off.wrapping_add(field_off)),
                                                        );
                                                        self.merge_alloca_slot_base(
                                                            key,
                                                            stored_base,
                                                            &mut changed,
                                                        )?;
                                                    }
                                                }
                                            }
                                        }
                                        Some(ConstOffset::Dynamic) => {
                                            if self.alloca_clobbered_locals.insert(local) {
                                                changed = true;
                                            }
                                            if val_is_ptr {
                                                if self.mark_alloca_dyn_ptr_access(local)? {
                                                    changed = true;
                                                }
                                                if let Some(stored_base) =
                                                    self.static_ptr_base(*val)
                                                {
                                                    self.merge_alloca_slot_base(
                                                        (local, None),
                                                        stored_base,
                                                        &mut changed,
                                                    )?;
                                                }
                                            } else if val_air.is_some() {
                                                let mut agg_entries: Vec<(Vec<u32>, PtrBase)> =
                                                    self.agg_ptr_bases
                                                        .iter()
                                                        .filter(|((vid, _), _)| *vid == *val)
                                                        .map(|((_, p), &b)| (p.clone(), b))
                                                        .collect();
                                                agg_entries.sort_by(|a, b| a.0.cmp(&b.0));
                                                if !agg_entries.is_empty() {
                                                    if self.mark_alloca_dyn_ptr_access(local)? {
                                                        changed = true;
                                                    }
                                                    for (_, stored_base) in agg_entries {
                                                        self.merge_alloca_slot_base(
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
                                }
                                Some(PtrBase::Multi(id)) => {
                                    self.clobber_multi_locals(id, &mut changed);
                                }
                                _ => {}
                            }
                        }
                        AirInst::AtomicRmw { ptr, ty, .. } => match self.ptr_bases.get(ptr).copied()
                        {
                            Some(PtrBase::Local { local }) => {
                                match self.static_const_off(&const_gep_off, *ptr) {
                                    Some(ConstOffset::Const(slot_off)) => {
                                        match self.air.type_layout(*ty, 0) {
                                            Ok((sz, _)) => {
                                                self.record_clobbered_range(
                                                    &mut alloca_clobbered_ranges,
                                                    local,
                                                    slot_off,
                                                    sz,
                                                    &mut changed,
                                                );
                                            }
                                            Err(_) => {
                                                if self.alloca_clobbered_locals.insert(local) {
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                    Some(ConstOffset::Dynamic) => {
                                        if self.alloca_clobbered_locals.insert(local) {
                                            changed = true;
                                        }
                                    }
                                    None => {}
                                }
                            }
                            Some(PtrBase::Multi(id)) => {
                                self.clobber_multi_locals(id, &mut changed);
                            }
                            _ => {}
                        },
                        AirInst::Call {
                            result,
                            ty,
                            callee,
                            args,
                        } => {
                            let callee_name = self
                                .air
                                .resolve_value(self.func, *callee)
                                .ok()
                                .and_then(|v| match v.kind {
                                    AirValueKind::Function(fi) => {
                                        Some(self.air.functions[fi].name.as_str())
                                    }
                                    _ => None,
                                });
                            if let Some(res) = result {
                                if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                    if callee_name.is_some_and(|n| {
                                        n.starts_with("air.get_null_texture_")
                                            || n.starts_with("air.get_null_depth_")
                                            || n == "air.get_read_sampler"
                                            || n.starts_with("air.get_read_sampler.")
                                    }) {
                                        self.merge_ptr_base_into(*res, PtrBase::Null, &mut changed)?;
                                        Self::merge_const_off(
                                            &mut const_gep_off,
                                            *res,
                                            ConstOffset::Const(0),
                                            &mut changed,
                                        );
                                    } else {
                                        Self::merge_const_off(
                                            &mut const_gep_off,
                                            *res,
                                            ConstOffset::Dynamic,
                                            &mut changed,
                                        );
                                    }
                                }
                            }
                            let is_noop_intrinsic = callee_name.is_some_and(|n| {
                                n.starts_with("llvm.lifetime.")
                                    || n.starts_with("llvm.dbg.")
                                    || n.starts_with("llvm.invariant.")
                                    || n == "llvm.assume"
                            });
                            if is_noop_intrinsic {
                                // Metadata/lifetime markers do not write to memory.
                            } else if callee_name.is_some_and(|n| {
                                n.starts_with("llvm.memset.")
                                    || n.starts_with("llvm.memcpy.")
                                    || n.starts_with("llvm.memmove.")
                            }) && args.len() >= 3
                            {
                                let dst = args[0];
                                match self.ptr_bases.get(&dst).copied() {
                                    Some(PtrBase::Local { local }) => {
                                        match (
                                            self.static_const_off(&const_gep_off, dst),
                                            self.const_u32(args[2]),
                                        ) {
                                            (Some(ConstOffset::Const(dst_off)), Some(len)) => {
                                                self.record_clobbered_range(
                                                    &mut alloca_clobbered_ranges,
                                                    local,
                                                    dst_off,
                                                    len,
                                                    &mut changed,
                                                );
                                            }
                                            (Some(ConstOffset::Dynamic), _)
                                            | (Some(ConstOffset::Const(_)), None) => {
                                                if self.alloca_clobbered_locals.insert(local) {
                                                    changed = true;
                                                }
                                            }
                                            (None, _) => {}
                                        }
                                    }
                                    Some(PtrBase::Multi(id)) => {
                                        self.clobber_multi_locals(id, &mut changed);
                                    }
                                    _ => {}
                                }
                            } else {
                                // Any other call receiving a local pointer conservatively clobbers
                                // that local's stored constant offsets.
                                for &arg in args {
                                    match self.ptr_bases.get(&arg).copied() {
                                        Some(PtrBase::Local { local }) => {
                                            if self.alloca_clobbered_locals.insert(local) {
                                                changed = true;
                                            }
                                        }
                                        Some(PtrBase::Multi(id)) => {
                                            self.clobber_multi_locals(id, &mut changed);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        AirInst::Load {
                            result, ty, ptr, ..
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            if let Some(&PtrBase::Local { local }) = self.ptr_bases.get(ptr) {
                                match self.static_const_off(&const_gep_off, *ptr) {
                                    Some(ConstOffset::Const(slot_off)) => {
                                        let is_dyn = self.alloca_dyn_ptr_accesses.contains(&local);
                                        let lookup_off = if is_dyn { None } else { Some(slot_off) };
                                        if let Some(&b) =
                                            self.alloca_stored_ptr_base.get(&(local, lookup_off))
                                        {
                                            self.merge_ptr_base_into(*result, b, &mut changed)?;
                                        }
                                        if is_dyn
                                            || self.alloca_clobbered_locals.contains(&local)
                                            || Self::slot_overlaps_clobbered(
                                                &alloca_clobbered_ranges,
                                                local,
                                                slot_off,
                                            )
                                            || Self::slot_overlaps_other_ptr_write(
                                                &alloca_ptr_write_offs,
                                                local,
                                                slot_off,
                                            )
                                        {
                                            Self::merge_const_off(
                                                &mut const_gep_off,
                                                *result,
                                                ConstOffset::Dynamic,
                                                &mut changed,
                                            );
                                        } else if let Some(&co) =
                                            self.alloca_stored_ptr_off.get(&(local, slot_off))
                                        {
                                            Self::merge_const_off(
                                                &mut const_gep_off,
                                                *result,
                                                co,
                                                &mut changed,
                                            );
                                        }
                                    }
                                    Some(ConstOffset::Dynamic) => {
                                        if self.mark_alloca_dyn_ptr_access(local)? {
                                            changed = true;
                                        }
                                        if let Some(&b) =
                                            self.alloca_stored_ptr_base.get(&(local, None))
                                        {
                                            self.merge_ptr_base_into(*result, b, &mut changed)?;
                                        }
                                        Self::merge_const_off(
                                            &mut const_gep_off,
                                            *result,
                                            ConstOffset::Dynamic,
                                            &mut changed,
                                        );
                                    }
                                    None => {}
                                }
                            } else if self.ptr_bases.contains_key(ptr) {
                                Self::merge_const_off(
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
                            self.air.get_type(*ty),
                            Ok(AirType::Struct { .. } | AirType::Array { .. })
                        ) =>
                        {
                            if let Some(&PtrBase::Local { local }) = self.ptr_bases.get(ptr) {
                                let mut ptr_fields = Vec::new();
                                self.collect_agg_ptr_field_offsets(
                                    *ty,
                                    &mut Vec::new(),
                                    0,
                                    0,
                                    &mut ptr_fields,
                                );
                                if !ptr_fields.is_empty() {
                                    match self.static_const_off(&const_gep_off, *ptr) {
                                        Some(ConstOffset::Const(base_off)) => {
                                            let is_dyn =
                                                self.alloca_dyn_ptr_accesses.contains(&local);
                                            for (path, field_off) in ptr_fields {
                                                let key = if is_dyn {
                                                    (local, None)
                                                } else {
                                                    (local, Some(base_off.wrapping_add(field_off)))
                                                };
                                                if let Some(&b) =
                                                    self.alloca_stored_ptr_base.get(&key)
                                                {
                                                    self.merge_agg_ptr_base_into(
                                                        *result,
                                                        path,
                                                        b,
                                                        &mut changed,
                                                    )?;
                                                }
                                            }
                                        }
                                        Some(ConstOffset::Dynamic) => {
                                            if self.mark_alloca_dyn_ptr_access(local)? {
                                                changed = true;
                                            }
                                            for (path, _) in ptr_fields {
                                                if let Some(&b) =
                                                    self.alloca_stored_ptr_base.get(&(local, None))
                                                {
                                                    self.merge_agg_ptr_base_into(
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
                        } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let mut merged = self.ptr_bases.get(result).copied();
                            let mut merged_off = const_gep_off.get(result).copied();
                            for &(v, _) in incoming {
                                if let Some(b) = self.static_ptr_base(v) {
                                    merged = Some(match merged {
                                        Some(prev) => self.merge_ptr_bases(prev, b)?,
                                        None => b,
                                    });
                                }
                                if !self.is_undef_or_poison(v) {
                                    if let Some(o) = self.static_const_off(&const_gep_off, v) {
                                        merged_off = Some(match merged_off {
                                            Some(prev) => prev.merge(o),
                                            None => o,
                                        });
                                    }
                                }
                            }
                            if let Some(m) = merged {
                                if self.ptr_bases.get(result).copied() != Some(m) {
                                    self.ptr_bases.insert(*result, m);
                                    changed = true;
                                }
                            }
                            if let Some(mo) = merged_off {
                                Self::merge_const_off(
                                    &mut const_gep_off,
                                    *result,
                                    mo,
                                    &mut changed,
                                );
                            }
                        }
                        AirInst::Phi {
                            result, incoming, ..
                        } => {
                            let mut paths: BTreeMap<Vec<u32>, Option<PtrBase>> = BTreeMap::new();
                            for &(v, _) in incoming {
                                for ((vid, p), &b) in &self.agg_ptr_bases {
                                    if *vid != v || b == PtrBase::Null {
                                        continue;
                                    }
                                    if matches!(b, PtrBase::Multi(_)) {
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
                                    if self.agg_ptr_bases.insert((*result, p), b) != Some(b) {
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
                for bb in &self.func.blocks {
                    for inst in &bb.insts {
                        let deref_ptr = match inst {
                            AirInst::Load { ptr, .. }
                            | AirInst::Store { ptr, .. }
                            | AirInst::AtomicRmw { ptr, .. } => Some(*ptr),
                            AirInst::Call { callee, args, .. } => {
                                let is_memop = self
                                    .air
                                    .resolve_value(self.func, *callee)
                                    .ok()
                                    .and_then(|v| match v.kind {
                                        AirValueKind::Function(fi) => {
                                            Some(self.air.functions[fi].name.as_str())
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
                            if matches!(self.ptr_bases.get(&p), Some(PtrBase::Local { .. }))
                                && self.static_const_off(&const_gep_off, p).is_none()
                            {
                                const_gep_off.insert(p, ConstOffset::Dynamic);
                                changed = true;
                            }
                        }
                        if let AirInst::Store { ptr, val, .. } = inst {
                            if matches!(self.ptr_bases.get(ptr), Some(PtrBase::Local { .. }))
                                && !self.is_undef_or_poison(*val)
                                && self
                                    .air
                                    .resolve_value(self.func, *val)
                                    .ok()
                                    .is_some_and(|v| {
                                        matches!(
                                            self.air.get_type(v.ty),
                                            Ok(AirType::Pointer { .. })
                                        )
                                    })
                                && self.static_const_off(&const_gep_off, *val).is_none()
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

        // Identify values that escape their lexical StructuredNode scope (or cross StateMachine
        // blocks) so we only allocate LocalVariable spill slots where actually read across scopes.
        let mut scope_defs: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new()];
        self.collect_needed_spills(tree, &def_block, &mut scope_defs);

        // Identify `AirType::Int(64)` values that may hold non-zero bits in `[32..63]` so only
        // those values allocate companion high-word spill slots or dual-word loads.
        self.compute_i64_needs_hi();

        // Allocate `LocalVariable` slots for PHIs and cross-block non-pointer values.
        let mut all_phis: BTreeSet<ValueId> = BTreeSet::new();
        let phi_items: Vec<(ValueId, TypeId)> = self
            .block_phis
            .values()
            .flat_map(|v| v.iter().map(|&(res, ty, _)| (res, ty)))
            .collect();
        for (res, ty) in phi_items {
            all_phis.insert(res);
            if matches!(self.air.get_type(ty), Ok(AirType::Pointer { .. })) {
                let base = self.ptr_bases.get(&res).copied().unwrap_or(PtrBase::Null);
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("ptr_phi_{res}")),
                        ty: self.ty_u32,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                let tag_var = if matches!(base, PtrBase::Multi(_)) {
                    Some(self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("ptr_phi_{res}_tag")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    ))
                } else {
                    None
                };
                let const_offset = match const_gep_off.get(&res).copied() {
                    Some(ConstOffset::Const(c)) => Some(c),
                    _ => None,
                };
                self.ptr_phi_vars.insert(
                    res,
                    PtrPhiVar {
                        base,
                        offset_var: lv,
                        tag_var,
                        word_aligned: self.ptr_align4.contains(&res),
                        const_offset,
                    },
                );
            } else {
                let nty = self.lower_value_type(ty)?;
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("phi_{res}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.spill_vars.insert(res, lv);
                if matches!(self.air.get_type(ty), Ok(AirType::Int(64)))
                    && self.i64_needs_hi.contains(&res)
                {
                    let hi_lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("phi_{res}_hi")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.i64_hi_spill_vars.insert(res, hi_lv);
                }
            }
        }

        let cross_vids: Vec<ValueId> = self.cross_block_vals.iter().copied().collect();
        for vid in cross_vids {
            if all_phis.contains(&vid)
                || self.spill_vars.contains_key(&vid)
                || self.is_ray_intersect_def(vid)
            {
                continue;
            }
            let Some(&ty_id) = def_ty.get(&vid) else {
                continue;
            };
            if matches!(
                self.air.get_type(ty_id),
                Ok(AirType::Void | AirType::Label | AirType::Metadata | AirType::Opaque)
            ) {
                continue;
            }
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&base) = self.ptr_bases.get(&vid) {
                    let lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("ptr_v_{vid}")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let tag_var = if matches!(base, PtrBase::Multi(_)) {
                        Some(self.naga_fn.local_variables.append(
                            naga::LocalVariable {
                                name: Some(format!("ptr_v_{vid}_tag")),
                                ty: self.ty_u32,
                                init: None,
                            },
                            naga::Span::UNDEFINED,
                        ))
                    } else {
                        None
                    };
                    let const_offset = match const_gep_off.get(&vid).copied() {
                        Some(ConstOffset::Const(c)) => Some(c),
                        _ => None,
                    };
                    self.ptr_phi_vars.insert(
                        vid,
                        PtrPhiVar {
                            base,
                            offset_var: lv,
                            tag_var,
                            word_aligned: self.ptr_align4.contains(&vid),
                            const_offset,
                        },
                    );
                }
                continue;
            }
            let nty = self.lower_value_type(ty_id)?;
            let lv = self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("v_{vid}")),
                    ty: nty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            self.spill_vars.insert(vid, lv);
            if matches!(self.air.get_type(ty_id), Ok(AirType::Int(64)))
                && self.i64_needs_hi.contains(&vid)
            {
                let hi_lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("v_{vid}_hi")),
                        ty: self.ty_u32,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.i64_hi_spill_vars.insert(vid, hi_lv);
            }
        }

        Ok(())
    }

    fn merge_ptr_base_into(
        &mut self,
        vid: ValueId,
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let prev = self.ptr_bases.get(&vid).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.ptr_bases.insert(vid, next);
            *changed = true;
        }
        Ok(())
    }

    fn merge_agg_ptr_base_into(
        &mut self,
        vid: ValueId,
        path: Vec<u32>,
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let key = (vid, path);
        let prev = self.agg_ptr_bases.get(&key).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.agg_ptr_bases.insert(key, next);
            *changed = true;
        }
        Ok(())
    }

    fn static_const_off(
        &self,
        const_gep_off: &HashMap<ValueId, ConstOffset>,
        vid: ValueId,
    ) -> Option<ConstOffset> {
        if let Some(&co) = const_gep_off.get(&vid) {
            return Some(co);
        }
        if let Ok(v) = self.air.resolve_value(self.func, vid) {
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

    fn ranges_overlap(a_start: u32, a_len: u32, b_start: u32, b_len: u32) -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let a_end = (a_start as u64).saturating_add(a_len as u64);
        let b_end = (b_start as u64).saturating_add(b_len as u64);
        (a_start as u64) < b_end && (b_start as u64) < a_end
    }

    fn slot_overlaps_clobbered(
        clobbered: &HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<(u32, u32)>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
    ) -> bool {
        clobbered.get(&local).is_some_and(|ranges| {
            ranges
                .iter()
                .any(|&(w_off, w_len)| Self::ranges_overlap(slot_off, 8, w_off, w_len))
        })
    }

    fn slot_overlaps_other_ptr_write(
        ptr_writes: &HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<u32>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
    ) -> bool {
        ptr_writes.get(&local).is_some_and(|offs| {
            offs.iter()
                .any(|&other| other != slot_off && Self::ranges_overlap(slot_off, 8, other, 8))
        })
    }

    fn record_ptr_slot_write(
        &mut self,
        ptr_writes: &mut HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<u32>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
        changed: &mut bool,
    ) {
        if ptr_writes.entry(local).or_default().insert(slot_off) {
            *changed = true;
        }
        let affected: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, s_off)| {
                if loc == local && s_off != slot_off && Self::ranges_overlap(s_off, 8, slot_off, 8)
                {
                    Some(s_off)
                } else {
                    None
                }
            })
            .collect();
        for s_off in affected {
            if self
                .alloca_stored_ptr_off
                .insert((local, s_off), ConstOffset::Dynamic)
                != Some(ConstOffset::Dynamic)
            {
                *changed = true;
            }
        }
    }

    fn record_clobbered_range(
        &mut self,
        clobbered: &mut HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<(u32, u32)>>,
        local: naga::Handle<naga::LocalVariable>,
        w_off: u32,
        w_len: u32,
        changed: &mut bool,
    ) {
        if w_len == 0 {
            return;
        }
        clobbered.entry(local).or_default().insert((w_off, w_len));
        let affected: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, s_off)| {
                if loc == local && Self::ranges_overlap(s_off, 8, w_off, w_len) {
                    Some(s_off)
                } else {
                    None
                }
            })
            .collect();
        for s_off in affected {
            if self
                .alloca_stored_ptr_off
                .insert((local, s_off), ConstOffset::Dynamic)
                != Some(ConstOffset::Dynamic)
            {
                *changed = true;
            }
        }
    }

    fn merge_alloca_slot_off(
        &mut self,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
        co: ConstOffset,
        changed: &mut bool,
    ) {
        let overlapping: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, other)| {
                if loc == local && other != slot_off && Self::ranges_overlap(other, 8, slot_off, 8)
                {
                    Some(other)
                } else {
                    None
                }
            })
            .collect();
        let mut next_co = co;
        if !overlapping.is_empty() {
            next_co = ConstOffset::Dynamic;
            for other in overlapping {
                if self
                    .alloca_stored_ptr_off
                    .insert((local, other), ConstOffset::Dynamic)
                    != Some(ConstOffset::Dynamic)
                {
                    *changed = true;
                }
            }
        }
        let key = (local, slot_off);
        let prev = self.alloca_stored_ptr_off.get(&key).copied();
        let next = match prev {
            Some(p) => p.merge(next_co),
            None => next_co,
        };
        if prev != Some(next) {
            self.alloca_stored_ptr_off.insert(key, next);
            *changed = true;
        }
    }

    fn clobber_multi_locals(&mut self, multi_id: u32, changed: &mut bool) {
        let locals: Vec<_> = self.multi_ptr_sets[multi_id as usize]
            .iter()
            .filter_map(|b| match *b {
                PtrBase::Local { local } => Some(local),
                _ => None,
            })
            .collect();
        for local in locals {
            if self.alloca_clobbered_locals.insert(local) {
                *changed = true;
            }
        }
    }

    fn merge_alloca_slot_base(
        &mut self,
        key: (naga::Handle<naga::LocalVariable>, Option<u32>),
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let prev = self.alloca_stored_ptr_base.get(&key).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.alloca_stored_ptr_base.insert(key, next);
            *changed = true;
        }
        Ok(())
    }

    /// Mark an alloca as having dynamic-offset pointer accesses (loads or stores), folding
    /// all previously recorded constant-offset pointer bases on `local` into `(local, None)`.
    pub(super) fn mark_alloca_dyn_ptr_access(
        &mut self,
        local: naga::Handle<naga::LocalVariable>,
    ) -> Result<bool, AirError> {
        if !self.alloca_dyn_ptr_accesses.insert(local) {
            return Ok(false);
        }
        let mut const_slots: Vec<(u32, PtrBase)> = self
            .alloca_stored_ptr_base
            .iter()
            .filter_map(|(&(loc, off), &b)| {
                if loc == local {
                    off.map(|o| (o, b))
                } else {
                    None
                }
            })
            .collect();
        const_slots.sort_by_key(|&(o, _)| o);
        let mut dummy = false;
        for (_, b) in const_slots {
            self.merge_alloca_slot_base((local, None), b, &mut dummy)?;
        }
        Ok(true)
    }

    fn const_has_i64_hi(&self, vid: ValueId) -> bool {
        let Ok(v) = self.air.resolve_value(self.func, vid) else {
            return false;
        };
        if !matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))) {
            return false;
        }
        matches!(v.kind, AirValueKind::Const(AirConst::Int(n)) if (n >> 32) != 0)
    }

    fn compute_i64_needs_hi(&mut self) {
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
                            let is_bit_op = cname.contains("ctpop")
                                || cname.contains("popcount")
                                || cname.contains("cttz")
                                || cname.contains("ctz")
                                || cname.contains("ctlz")
                                || cname.contains("clz")
                                || cname.contains("bitreverse")
                                || cname.contains("reverse_bits");
                            if is_bit_op && !args.is_empty() {
                                i64_hi_consumers.insert(args[0]);
                            } else if !cname.starts_with("air.") && !cname.starts_with("llvm.") {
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
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Call {
                        result: Some(res),
                        ty,
                        callee,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) => {
                        if let Some(cname) = self.callee_name(*callee) {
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
                                let is_bit_count = cname.contains("ctpop")
                                    || cname.contains("popcount")
                                    || cname.contains("cttz")
                                    || cname.contains("ctz")
                                    || cname.contains("ctlz")
                                    || cname.contains("clz");
                                let is_u_conv = is_zero_hi_i64_convert(cname)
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
                                let is_u_math = is_unsigned_i64_math_intrinsic(cname)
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

    pub(super) fn is_emulated_subgroup_inst(&self, inst: &AirInst) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        if let AirInst::Call { callee, .. } = inst {
            if let Some(cname) = self.callee_name(*callee) {
                return cname.starts_with("air.simd_") || cname.starts_with("air.quad_");
            }
        }
        false
    }

    pub(super) fn block_contains_emulated_subgroup(&self, bi: BlockId) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        self.func.blocks[bi]
            .insts
            .iter()
            .any(|inst| self.is_emulated_subgroup_inst(inst))
    }

    pub(super) fn node_contains_emulated_subgroup(&self, node: &StructuredNode) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        match node {
            StructuredNode::BasicBlock(bi) => self.block_contains_emulated_subgroup(*bi),
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                self.nodes_contain_emulated_subgroup(then_body)
                    || self.nodes_contain_emulated_subgroup(else_body)
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases
                    .iter()
                    .any(|(_, b)| self.nodes_contain_emulated_subgroup(b))
                    || self.nodes_contain_emulated_subgroup(default_body)
            }
            StructuredNode::Loop { body, .. } => self.nodes_contain_emulated_subgroup(body),
            StructuredNode::StateMachine { blocks, .. } => blocks
                .iter()
                .any(|&bi| self.block_contains_emulated_subgroup(bi)),
            StructuredNode::PhiEdge { .. }
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return(_) => false,
        }
    }

    pub(super) fn nodes_contain_emulated_subgroup(&self, nodes: &[StructuredNode]) -> bool {
        self.has_emulated_subgroups
            && nodes.iter().any(|n| self.node_contains_emulated_subgroup(n))
    }

    pub(super) fn node_contains_outer_jump(node: &StructuredNode, inside_nested_loop: bool) -> bool {
        match node {
            StructuredNode::Return(_) => true,
            StructuredNode::Break | StructuredNode::Continue => !inside_nested_loop,
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                then_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                    || else_body
                        .iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases.iter().any(|(_, b)| {
                    b.iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                }) || default_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Loop { body, .. } => body
                .iter()
                .any(|n| Self::node_contains_outer_jump(n, true)),
            StructuredNode::BasicBlock(_)
            | StructuredNode::PhiEdge { .. }
            | StructuredNode::StateMachine { .. } => false,
        }
    }

    pub(super) fn collect_loop_headers(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
        for node in nodes {
            match node {
                StructuredNode::Loop { header, body } => {
                    out.insert(*header);
                    Self::collect_loop_headers(body, out);
                }
                StructuredNode::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    Self::collect_loop_headers(then_body, out);
                    Self::collect_loop_headers(else_body, out);
                }
                StructuredNode::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for (_, b) in cases {
                        Self::collect_loop_headers(b, out);
                    }
                    Self::collect_loop_headers(default_body, out);
                }
                _ => {}
            }
        }
    }

    pub(super) fn collect_node_blocks(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(bi) => {
                    out.insert(*bi);
                }
                StructuredNode::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    Self::collect_node_blocks(then_body, out);
                    Self::collect_node_blocks(else_body, out);
                }
                StructuredNode::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for (_, b) in cases {
                        Self::collect_node_blocks(b, out);
                    }
                    Self::collect_node_blocks(default_body, out);
                }
                StructuredNode::Loop { header, body } => {
                    out.insert(*header);
                    Self::collect_node_blocks(body, out);
                }
                StructuredNode::StateMachine { blocks, .. } => {
                    for &bi in blocks {
                        out.insert(bi);
                    }
                }
                StructuredNode::PhiEdge { .. }
                | StructuredNode::Break
                | StructuredNode::Continue
                | StructuredNode::Return(_) => {}
            }
        }
    }

    /// Conservative AIR-level workgroup uniformity check matching W3C WGSL Section 14.3:
    /// constants, function constants, workgroup-uniform builtins, read-only non-atomic storage
    /// loads at uniform addresses, and pure operations on uniform operands are uniform.
    pub(super) fn is_air_value_workgroup_uniform(&self, vid: ValueId, depth: u32) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return false;
        }
        let Ok(val) = self.air.resolve_value(self.func, vid) else {
            return false;
        };
        match val.kind {
            AirValueKind::Const(_) | AirValueKind::Global(_) | AirValueKind::Function(_) => true,
            AirValueKind::Arg(arg_idx) => {
                if self.is_helper_fn {
                    return false;
                }
                match self.entry_meta.args.get(arg_idx) {
                Some(ShaderArgKind::Builtin(
                    AirBuiltin::WorkgroupId
                    | AirBuiltin::NumWorkgroups
                    | AirBuiltin::WorkgroupSize
                    | AirBuiltin::GridSize
                    | AirBuiltin::SubgroupSize
                    | AirBuiltin::NumSubgroups
                    | AirBuiltin::QuadgroupSize
                    | AirBuiltin::NumQuadgroups
                    | AirBuiltin::BaseVertex
                    | AirBuiltin::BaseInstance,
                ))
                | Some(
                    ShaderArgKind::Buffer(_)
                    | ShaderArgKind::Texture(_)
                    | ShaderArgKind::Sampler(_)
                    | ShaderArgKind::AccelerationStructure(_)
                    | ShaderArgKind::Unused,
                )
                | None => true,
                Some(
                    ShaderArgKind::VertexInput(_)
                    | ShaderArgKind::FragmentInput(_)
                    | ShaderArgKind::RenderTargetInput { .. }
                    | ShaderArgKind::Builtin(
                        AirBuiltin::LocalInvocationId
                        | AirBuiltin::LocalInvocationIndex
                        | AirBuiltin::GlobalInvocationId
                        | AirBuiltin::SubgroupLocalInvocationId
                        | AirBuiltin::SubgroupId
                        | AirBuiltin::QuadgroupLocalInvocationId
                        | AirBuiltin::QuadgroupId
                        | AirBuiltin::VertexId
                        | AirBuiltin::InstanceId
                        | AirBuiltin::Position
                        | AirBuiltin::FrontFacing
                        | AirBuiltin::SampleId
                        | AirBuiltin::PointCoord
                        | AirBuiltin::RenderTargetArrayIndex,
                    ),
                ) => false,
                }
            }
            AirValueKind::Inst => {
                let Some(&(bi, ii)) = self.val_def_inst.get(&vid) else {
                    return false;
                };
                match &self.func.blocks[bi].insts[ii] {
                    AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => {
                        self.is_air_value_workgroup_uniform(*lhs, depth + 1)
                            && self.is_air_value_workgroup_uniform(*rhs, depth + 1)
                    }
                    AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => {
                        self.is_air_value_workgroup_uniform(*operand, depth + 1)
                    }
                    AirInst::Freeze { val, .. } => {
                        self.is_air_value_workgroup_uniform(*val, depth + 1)
                    }
                    AirInst::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        self.is_air_value_workgroup_uniform(*cond, depth + 1)
                            && self.is_air_value_workgroup_uniform(*true_val, depth + 1)
                            && self.is_air_value_workgroup_uniform(*false_val, depth + 1)
                    }
                    AirInst::ExtractElement { vec, index, .. } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::InsertElement {
                        vec, elem, index, ..
                    } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::ShuffleVector { v1, v2, .. } => {
                        self.is_air_value_workgroup_uniform(*v1, depth + 1)
                            && self.is_air_value_workgroup_uniform(*v2, depth + 1)
                    }
                    AirInst::ExtractValue { agg, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                    }
                    AirInst::InsertValue { agg, elem, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                    }
                    AirInst::Gep { base, indices, .. } => {
                        self.is_air_value_workgroup_uniform(*base, depth + 1)
                            && indices
                                .iter()
                                .all(|&idx| self.is_air_value_workgroup_uniform(idx, depth + 1))
                    }
                    AirInst::Load { ptr, .. } => match self.ptr_bases.get(ptr).copied() {
                        Some(PtrBase::Storage {
                            read_only: true,
                            atomic: false,
                            ..
                        })
                        | Some(PtrBase::Immediate { .. })
                        | Some(PtrBase::PrivateConst { .. }) => {
                            self.is_air_value_workgroup_uniform(*ptr, depth + 1)
                        }
                        _ => false,
                    },
                    AirInst::Call { callee, args, .. } => {
                        let Some(cname) = self.callee_name(*callee) else {
                            return false;
                        };
                        if cname == "air.get_simdgroup_size"
                            || cname.starts_with("air.get_simdgroup_size.")
                        {
                            return true;
                        }
                        if cname.starts_with("air.simd_")
                            || cname.starts_with("air.quad_")
                            || cname.starts_with("air.atomic.")
                            || cname.starts_with("air.simdgroup_matrix_")
                        {
                            return false;
                        }
                        args.iter()
                            .all(|&a| self.is_air_value_workgroup_uniform(a, depth + 1))
                    }
                    _ => false,
                }
            }
            AirValueKind::ForwardRef => false,
        }
    }

    pub(super) fn is_plain_pred_chunk_node(
        &self,
        node: &StructuredNode,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
    ) -> bool {
        if self.node_contains_emulated_subgroup(node)
            || Self::node_contains_outer_jump(node, false)
        {
            return false;
        }
        match node {
            StructuredNode::PhiEdge { to, .. } => !branch_blocks.contains(to),
            StructuredNode::BasicBlock(_) => !in_pred_loop,
            StructuredNode::If { .. }
            | StructuredNode::Switch { .. }
            | StructuredNode::Loop { .. }
            | StructuredNode::StateMachine { .. } => true,
            StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(_) => false,
        }
    }

    pub(super) fn collect_needed_spills(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
    ) {
        self.collect_needed_spills_inner(nodes, def_block, scopes, None, false);
    }

    pub(super) fn collect_needed_spills_inner(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
        pred_branch_blocks: Option<&BTreeSet<BlockId>>,
        in_pred_loop: bool,
    ) {
        let is_in_scope = |v: ValueId, scopes: &[BTreeSet<ValueId>]| -> bool {
            scopes.iter().rev().any(|s| s.contains(&v))
        };
        let mut idx = 0usize;
        while idx < nodes.len() {
            if let Some(bset) = pred_branch_blocks {
                if self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop) {
                    let start = idx;
                    idx += 1;
                    while idx < nodes.len()
                        && self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop)
                    {
                        idx += 1;
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        &nodes[start..idx],
                        def_block,
                        scopes,
                        None,
                        false,
                    );
                    scopes.pop();
                    continue;
                }
            }
            let node = &nodes[idx];
            idx += 1;
            match node {
                StructuredNode::BasicBlock(bi) => {
                    for inst in &self.func.blocks[*bi].insts {
                        if let AirInst::Phi { result, .. } = inst {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(*result);
                            }
                            continue;
                        }
                        for_each_inst_operand(inst, &mut |v| {
                            if def_block.contains_key(&v) && !is_in_scope(v, scopes) {
                                self.cross_block_vals.insert(v);
                            }
                        });
                        if let Some(res) = inst.result_id() {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(res);
                            }
                        }
                    }
                }
                StructuredNode::PhiEdge { from, to } => {
                    if let Some(phis) = self.block_phis.get(to) {
                        for (_, _, incoming) in phis {
                            for &(v, inc_from) in incoming {
                                if inc_from == *from
                                    && def_block.contains_key(&v)
                                    && !is_in_scope(v, scopes)
                                {
                                    self.cross_block_vals.insert(v);
                                }
                            }
                        }
                    }
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    let has_sub = self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body);
                    let pred_this_if =
                        has_sub && !self.is_air_value_workgroup_uniform(*cond_val, 0);
                    if pred_this_if {
                        for branch in [then_body, else_body] {
                            if branch.is_empty() {
                                continue;
                            }
                            scopes.push(BTreeSet::new());
                            if self.nodes_contain_emulated_subgroup(branch) {
                                let mut sub_bset = BTreeSet::new();
                                Self::collect_node_blocks(branch, &mut sub_bset);
                                self.collect_needed_spills_inner(
                                    branch,
                                    def_block,
                                    scopes,
                                    Some(&sub_bset),
                                    in_pred_loop,
                                );
                            } else {
                                self.collect_needed_spills_inner(
                                    branch, def_block, scopes, None, false,
                                );
                            }
                            scopes.pop();
                        }
                    } else {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            then_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            else_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    for (_, body) in cases {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        default_body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        in_pred_loop,
                    );
                    scopes.pop();
                }
                StructuredNode::Loop { body, .. } => {
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        pred_branch_blocks.is_some(),
                    );
                    scopes.pop();
                }
                StructuredNode::StateMachine { blocks, .. } => {
                    // Inside a state machine each block executes in an isolated switch arm, so
                    // any cross-block value used inside the state machine or on any outgoing
                    // PHI edge (including edges to exit blocks outside `blocks`) must be spilled.
                    let mut sm_succs: Vec<(BlockId, BlockId)> = Vec::new();
                    for &bi in blocks {
                        for inst in &self.func.blocks[bi].insts {
                            if let AirInst::Phi { incoming, .. } = inst {
                                for &(v, _) in incoming {
                                    if def_block.contains_key(&v) {
                                        self.cross_block_vals.insert(v);
                                    }
                                }
                            } else {
                                for_each_inst_operand(inst, &mut |v| {
                                    if let Some(&db) = def_block.get(&v) {
                                        if db != bi {
                                            self.cross_block_vals.insert(v);
                                        }
                                    }
                                });
                            }
                        }
                        match self.func.blocks[bi].insts.last() {
                            Some(AirInst::Br { dest }) => sm_succs.push((bi, *dest)),
                            Some(AirInst::CondBr {
                                true_dest,
                                false_dest,
                                ..
                            }) => {
                                sm_succs.push((bi, *true_dest));
                                sm_succs.push((bi, *false_dest));
                            }
                            Some(AirInst::Switch {
                                default_dest,
                                cases,
                                ..
                            }) => {
                                sm_succs.push((bi, *default_dest));
                                for &(_, dst) in cases {
                                    sm_succs.push((bi, dst));
                                }
                            }
                            _ => {}
                        }
                    }
                    for (from_bb, to_bb) in sm_succs {
                        if let Some(phis) = self.block_phis.get(&to_bb) {
                            for (_, _, incoming) in phis {
                                for &(v, inc_from) in incoming {
                                    if inc_from == from_bb {
                                        if let Some(&db) = def_block.get(&v) {
                                            if db != from_bb {
                                                self.cross_block_vals.insert(v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                StructuredNode::Return(Some(v)) => {
                    if def_block.contains_key(v) && !is_in_scope(*v, scopes) {
                        self.cross_block_vals.insert(*v);
                    }
                }
                StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(None) => {}
            }
        }
    }

    pub(super) fn emit_predicated_if(
        &mut self,
        cond: naga::Handle<naga::Expression>,
        then_body: &[StructuredNode],
        else_body: &[StructuredNode],
        outer_pred: Option<naga::Handle<naga::Expression>>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.const_spill_vals.clear();
        let cond = self.coerce_to_bool_scalar(cond, out);
        let then_pred = if let Some(outer) = outer_pred {
            if then_body.is_empty() {
                None
            } else {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: cond,
                    },
                ))
            }
        } else if then_body.is_empty() {
            None
        } else {
            Some(cond)
        };
        let else_pred = if else_body.is_empty() {
            None
        } else {
            let not_c = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: cond,
                },
            );
            if let Some(outer) = outer_pred {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: not_c,
                    },
                ))
            } else {
                Some(not_c)
            }
        };

        for (branch, branch_pred) in [(then_body, then_pred), (else_body, else_pred)] {
            let Some(pred) = branch_pred else {
                continue;
            };
            if self.nodes_contain_emulated_subgroup(branch) {
                let mut bset = BTreeSet::new();
                Self::collect_node_blocks(branch, &mut bset);
                let prev_pred = self.active_pred;
                self.active_pred = Some(pred);
                self.push_scope();
                self.emit_nodes_predicated(branch, pred, &bset, in_pred_loop, out)?;
                self.pop_scope();
                self.active_pred = prev_pred;
            } else {
                let mut accept = naga::Block::new();
                self.push_scope();
                self.emit_nodes(branch, &mut accept)?;
                self.pop_scope();
                if !accept.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        self.const_spill_vals.clear();
        Ok(())
    }

    pub(super) fn emit_nodes_predicated(
        &mut self,
        nodes: &[StructuredNode],
        pred: naga::Handle<naga::Expression>,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let mut idx = 0usize;
        while idx < nodes.len() {
            if self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop) {
                let start = idx;
                idx += 1;
                while idx < nodes.len()
                    && self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop)
                {
                    idx += 1;
                }
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_nodes(&nodes[start..idx], &mut guarded)?;
                self.pop_scope();
                if !guarded.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept: guarded,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                continue;
            }
            let node = &nodes[idx];
            idx += 1;
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block_predicated(*bi, pred, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
                    // Internal branch PHIs (such as loop induction counters) execute
                    // unconditionally so all lanes remain workgroup-uniform through barriers.
                    self.emit_phi_edge(*from, *to, out)?;
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    let cond = self.eval_bool(*cond_val, out)?;
                    if let Some(const_b) = self.try_eval_const_bool_expr(cond) {
                        let chosen = if const_b { then_body } else { else_body };
                        self.emit_nodes_predicated(chosen, pred, branch_blocks, in_pred_loop, out)?;
                    } else if (self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(
                            cond,
                            then_body,
                            else_body,
                            Some(pred),
                            in_pred_loop,
                            out,
                        )?;
                    } else {
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            then_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut accept,
                        )?;
                        self.pop_scope();

                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            else_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut reject,
                        )?;
                        self.pop_scope();

                        out.push(
                            naga::Statement::If {
                                condition: cond,
                                accept,
                                reject,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    let cond_ty = self.air.resolve_value(self.func, *cond_val)?.ty;
                    let raw_sel = self.eval_value(*cond_val, out)?;
                    let selector = self.normalize_switch_selector(raw_sel, cond_ty, out)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    if let Some(const_sel) = self.try_eval_const_u32_expr(selector) {
                        let mut matched: Option<&[StructuredNode]> = None;
                        for (vals, body_nodes) in cases {
                            if vals.iter().any(|&v| ((v as u32) & case_mask) == const_sel) {
                                matched = Some(body_nodes.as_slice());
                                break;
                            }
                        }
                        let chosen = matched.unwrap_or(default_body.as_slice());
                        self.emit_nodes_predicated(
                            chosen,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            out,
                        )?;
                        continue;
                    }
                    let mut seen_u32: BTreeSet<u32> = BTreeSet::new();
                    let mut naga_cases = Vec::new();
                    for (vals, body_nodes) in cases {
                        let dedup_vals: Vec<u32> = vals
                            .iter()
                            .map(|&v| (v as u32) & case_mask)
                            .filter(|v| seen_u32.insert(*v))
                            .collect();
                        if dedup_vals.is_empty() {
                            continue;
                        }
                        for &v in &dedup_vals[..dedup_vals.len() - 1] {
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut cblk = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            body_nodes,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut cblk,
                        )?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes_predicated(
                        default_body,
                        pred,
                        branch_blocks,
                        in_pred_loop,
                        &mut dblk,
                    )?;
                    self.pop_scope();
                    naga_cases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: dblk,
                        fall_through: false,
                    });
                    out.push(
                        naga::Statement::Switch {
                            selector,
                            cases: naga_cases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Loop { header: _, body } => {
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes_predicated(body, pred, branch_blocks, true, &mut loop_body)?;
                    self.pop_scope();
                    out.push(
                        naga::Statement::Loop {
                            body: loop_body,
                            continuing: naga::Block::new(),
                            break_if: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Break => {
                    out.push(naga::Statement::Break, naga::Span::UNDEFINED);
                }
                StructuredNode::Continue => {
                    out.push(naga::Statement::Continue, naga::Span::UNDEFINED);
                }
                StructuredNode::Return(ret_val) => {
                    self.emit_stage_return(*ret_val, out)?;
                }
                StructuredNode::StateMachine { entry, blocks } => {
                    self.emit_state_machine(*entry, blocks, out)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_basic_block_predicated(
        &mut self,
        bi: BlockId,
        pred: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let insts = self.func.blocks[bi].insts.clone();
        for inst in &insts {
            if inst.is_terminator() {
                break;
            }
            if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
                return Err(AirError::Lower(
                    "emitted Naga expression budget exceeded".to_string(),
                ));
            }
            let is_void_side_effect = match inst {
                AirInst::Store { .. } => true,
                AirInst::Call {
                    callee,
                    result: None,
                    ..
                } => self.callee_name(*callee).is_some_and(|c| {
                    c.starts_with("llvm.memcpy.")
                        || c.starts_with("llvm.memmove.")
                        || c.starts_with("llvm.memset.")
                        || c.starts_with("air.atomic.")
                }),
                _ => false,
            };
            if is_void_side_effect {
                let mut guarded = naga::Block::new();
                self.emit_inst(inst, &mut guarded)?;
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                continue;
            }
            let valued_atomic = match inst {
                AirInst::AtomicRmw { result, ty, .. } => Some((*result, *ty)),
                AirInst::Call {
                    callee,
                    result: Some(res),
                    ty,
                    ..
                } if self
                    .callee_name(*callee)
                    .is_some_and(|c| c.starts_with("air.atomic.")) =>
                {
                    Some((*res, *ty))
                }
                _ => None,
            };
            if let Some((res_id, ty_id)) = valued_atomic {
                let nty = self.lower_value_type(ty_id)?;
                let tmp = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("_pred_atom_{res_id}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                let tmp_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp));
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_inst(inst, &mut guarded)?;
                let val_expr = self.eval_value(res_id, &mut guarded)?;
                guarded.push(
                    naga::Statement::Store {
                        pointer: tmp_ptr,
                        value: val_expr,
                    },
                    naga::Span::UNDEFINED,
                );
                self.pop_scope();
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                let loaded = self.emit_expr(out, naga::Expression::Load { pointer: tmp_ptr });
                self.bind_val(res_id, loaded, out);
                continue;
            }
            self.emit_inst(inst, out)?;
        }
        Ok(())
    }

    pub(super) fn emit_nodes(
        &mut self,
        nodes: &[StructuredNode],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block(*bi, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
                    self.emit_phi_edge(*from, *to, out)?;
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    let cond = self.eval_bool(*cond_val, out)?;
                    if let Some(const_b) = self.try_eval_const_bool_expr(cond) {
                        let chosen = if const_b { then_body } else { else_body };
                        self.emit_nodes(chosen, out)?;
                    } else if self.has_emulated_subgroups
                        && (self.nodes_contain_emulated_subgroup(then_body)
                            || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(cond, then_body, else_body, None, false, out)?;
                    } else {
                        let saved_consts = self.const_spill_vals.clone();
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(then_body, &mut accept)?;
                        self.pop_scope();
                        let then_consts = self.const_spill_vals.clone();

                        self.const_spill_vals = saved_consts;
                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(else_body, &mut reject)?;
                        self.pop_scope();
                        let else_consts = std::mem::take(&mut self.const_spill_vals);
                        for (lv, lit) in then_consts {
                            if else_consts.get(&lv) == Some(&lit) {
                                self.const_spill_vals.insert(lv, lit);
                            }
                        }

                        out.push(
                            naga::Statement::If {
                                condition: cond,
                                accept,
                                reject,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    let cond_ty = self.air.resolve_value(self.func, *cond_val)?.ty;
                    let raw_sel = self.eval_value(*cond_val, out)?;
                    let selector = self.normalize_switch_selector(raw_sel, cond_ty, out)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    if let Some(const_sel) = self.try_eval_const_u32_expr(selector) {
                        let mut matched: Option<&[StructuredNode]> = None;
                        for (vals, body_nodes) in cases {
                            if vals.iter().any(|&v| ((v as u32) & case_mask) == const_sel) {
                                matched = Some(body_nodes.as_slice());
                                break;
                            }
                        }
                        let chosen = matched.unwrap_or(default_body.as_slice());
                        self.emit_nodes(chosen, out)?;
                        continue;
                    }
                    self.const_spill_vals.clear();
                    let mut seen_u32: BTreeSet<u32> = BTreeSet::new();
                    let mut naga_cases = Vec::new();
                    for (vals, body_nodes) in cases {
                        let dedup_vals: Vec<u32> = vals
                            .iter()
                            .map(|&v| (v as u32) & case_mask)
                            .filter(|v| seen_u32.insert(*v))
                            .collect();
                        if dedup_vals.is_empty() {
                            continue;
                        }
                        for &v in &dedup_vals[..dedup_vals.len() - 1] {
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut cblk = naga::Block::new();
                        self.const_spill_vals.clear();
                        self.push_scope();
                        self.emit_nodes(body_nodes, &mut cblk)?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.const_spill_vals.clear();
                    self.push_scope();
                    self.emit_nodes(default_body, &mut dblk)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
                    naga_cases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: dblk,
                        fall_through: false,
                    });
                    out.push(
                        naga::Statement::Switch {
                            selector,
                            cases: naga_cases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Loop { header: _, body } => {
                    self.const_spill_vals.clear();
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes(body, &mut loop_body)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
                    out.push(
                        naga::Statement::Loop {
                            body: loop_body,
                            continuing: naga::Block::new(),
                            break_if: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Break => {
                    out.push(naga::Statement::Break, naga::Span::UNDEFINED);
                }
                StructuredNode::Continue => {
                    out.push(naga::Statement::Continue, naga::Span::UNDEFINED);
                }
                StructuredNode::Return(ret_val) => {
                    self.emit_stage_return(*ret_val, out)?;
                }
                StructuredNode::StateMachine { entry, blocks } => {
                    self.emit_state_machine(*entry, blocks, out)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_state_machine(
        &mut self,
        entry: BlockId,
        blocks: &[BlockId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.const_spill_vals.clear();
        let prev_sm = self.in_state_machine;
        self.in_state_machine = true;

        let pc_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_pc".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let done_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_done".to_string()),
                ty: self.ty_bool,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let sm_ret_ty = self
            .stage_return_plan
            .as_ref()
            .map(|plan| plan.ret_ty)
            .or_else(|| self.helper_ret_naga_ty.map(|(_, ty)| ty));
        let ret_var = sm_ret_ty.map(|ty| {
            self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some("_air_ret".to_string()),
                    ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            )
        });

        let pc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(pc_var));
        let done_ptr = self.add_pre_emit(naga::Expression::LocalVariable(done_var));
        let ret_ptr = ret_var.map(|rv| self.add_pre_emit(naga::Expression::LocalVariable(rv)));
        let init_pc = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            entry as u32,
        )));
        let init_done = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)));
        out.push(
            naga::Statement::Store {
                pointer: pc_ptr,
                value: init_pc,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: init_done,
            },
            naga::Span::UNDEFINED,
        );

        let mut loop_body = naga::Block::new();
        let cur_pc = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: pc_ptr });

        let mut cases = Vec::with_capacity(blocks.len() + 1);
        for &bi in blocks {
            let mut cblk = naga::Block::new();
            // Fresh isolated scope per state-machine block (keeps only arg_values visible!).
            let saved_scopes = std::mem::take(&mut self.scope_stack);
            let saved_i64_hi_scopes = std::mem::take(&mut self.i64_hi_scope_stack);
            let saved_ptr_scopes = std::mem::take(&mut self.ptr_scope_stack);
            let saved_agg_ptr_scopes = std::mem::take(&mut self.agg_ptr_scope_stack);
            self.scope_stack = vec![self.arg_values.clone()];
            self.i64_hi_scope_stack = vec![HashMap::new()];
            self.ptr_scope_stack = vec![HashMap::new()];
            self.agg_ptr_scope_stack = vec![HashMap::new()];

            self.emit_basic_block(bi, &mut cblk)?;

            // Emit state transition from block terminator.
            match self.func.blocks[bi].insts.last() {
                Some(AirInst::Br { dest }) => {
                    self.emit_phi_edge(bi, *dest, &mut cblk)?;
                    let next = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *dest as u32,
                    )));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: next,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::CondBr {
                    cond,
                    true_dest,
                    false_dest,
                }) => {
                    let c = self.eval_bool(*cond, &mut cblk)?;
                    let mut tb = naga::Block::new();
                    self.emit_phi_edge(bi, *true_dest, &mut tb)?;
                    let tv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *true_dest as u32,
                    )));
                    tb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: tv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let mut fb = naga::Block::new();
                    self.emit_phi_edge(bi, *false_dest, &mut fb)?;
                    let fv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *false_dest as u32,
                    )));
                    fb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: fv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    cblk.push(
                        naga::Statement::If {
                            condition: c,
                            accept: tb,
                            reject: fb,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::Switch {
                    cond,
                    default_dest,
                    cases: sw_cases,
                }) => {
                    let cond_ty = self.air.resolve_value(self.func, *cond)?.ty;
                    let raw_sel = self.eval_value(*cond, &mut cblk)?;
                    let sel = self.normalize_switch_selector(raw_sel, cond_ty, &mut cblk)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    let mut target_vals: BTreeMap<BlockId, Vec<u32>> = BTreeMap::new();
                    let mut seen = BTreeSet::new();
                    for &(val, dst) in sw_cases {
                        let masked = (val as u32) & case_mask;
                        if seen.insert(masked) {
                            target_vals.entry(dst).or_default().push(masked);
                        }
                    }
                    let mut ncases = Vec::new();
                    for (dst, vals) in target_vals {
                        if dst == *default_dest || vals.is_empty() {
                            continue;
                        }
                        for &v in &vals[..vals.len() - 1] {
                            ncases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut arm = naga::Block::new();
                        self.emit_phi_edge(bi, dst, &mut arm)?;
                        let nv = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32(dst as u32),
                        ));
                        arm.push(
                            naga::Statement::Store {
                                pointer: pc_ptr,
                                value: nv,
                            },
                            naga::Span::UNDEFINED,
                        );
                        ncases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(vals[vals.len() - 1]),
                            body: arm,
                            fall_through: false,
                        });
                    }
                    let mut darm = naga::Block::new();
                    self.emit_phi_edge(bi, *default_dest, &mut darm)?;
                    let dv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *default_dest as u32,
                    )));
                    darm.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: dv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    ncases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: darm,
                        fall_through: false,
                    });
                    cblk.push(
                        naga::Statement::Switch {
                            selector: sel,
                            cases: ncases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::Ret { val }) => {
                    if let Some(rp) = ret_ptr {
                        if let Some(plan) = self.stage_return_plan.clone() {
                            let packed = self.pack_stage_return_value(&plan, *val, &mut cblk)?;
                            cblk.push(
                                naga::Statement::Store {
                                    pointer: rp,
                                    value: packed,
                                },
                                naga::Span::UNDEFINED,
                            );
                        } else if let Some((ret_air_ty, ret_naga_ty)) = self.helper_ret_naga_ty {
                            let packed = self.eval_helper_return_value(
                                ret_air_ty,
                                ret_naga_ty,
                                *val,
                                &mut cblk,
                            )?;
                            cblk.push(
                                naga::Statement::Store {
                                    pointer: rp,
                                    value: packed,
                                },
                                naga::Span::UNDEFINED,
                            );
                        }
                    }
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                _ => {
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }

            self.scope_stack = saved_scopes;
            self.i64_hi_scope_stack = saved_i64_hi_scopes;
            self.ptr_scope_stack = saved_ptr_scopes;
            self.agg_ptr_scope_stack = saved_agg_ptr_scopes;

            cases.push(naga::SwitchCase {
                value: naga::SwitchValue::U32(bi as u32),
                body: cblk,
                fall_through: false,
            });
        }
        let mut def_blk = naga::Block::new();
        let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
        def_blk.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: t,
            },
            naga::Span::UNDEFINED,
        );
        cases.push(naga::SwitchCase {
            value: naga::SwitchValue::Default,
            body: def_blk,
            fall_through: false,
        });

        loop_body.push(
            naga::Statement::Switch {
                selector: cur_pc,
                cases,
            },
            naga::Span::UNDEFINED,
        );
        let is_done = self.emit_expr(
            &mut loop_body,
            naga::Expression::Load { pointer: done_ptr },
        );
        let mut brk_blk = naga::Block::new();
        brk_blk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: is_done,
                accept: brk_blk,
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
        if let Some(rp) = ret_ptr {
            let rv = self.emit_expr(out, naga::Expression::Load { pointer: rp });
            out.push(
                naga::Statement::Return { value: Some(rv) },
                naga::Span::UNDEFINED,
            );
        }
        self.in_state_machine = prev_sm;
        Ok(())
    }

    pub(super) fn emit_phi_edge(
        &mut self,
        from: BlockId,
        to: BlockId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let Some(phis) = self.block_phis.get(&to).cloned() else {
            return Ok(());
        };
        // Evaluate all incoming RHS values FIRST (parallel PHI copy semantics!).
        enum PendingPhi {
            Value(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
            Ptr(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
        }
        let mut pending = Vec::new();
        for (res_id, ty_id, incoming) in phis {
            let Some(&(src_val, _)) = incoming.iter().find(|&&(_, b)| b == from) else {
                continue;
            };
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&ppv) = self.ptr_phi_vars.get(&res_id) {
                    let pinfo = self.eval_ptr(src_val, out)?;
                    let off_expr = if ppv.word_aligned {
                        self.offset_to_word_u32_expr(pinfo.offset, out)
                    } else {
                        self.offset_to_u32_expr(pinfo.offset, out)
                    };
                    pending.push(PendingPhi::Ptr(ppv.offset_var, off_expr));
                    if let Some(tv) = ppv.tag_var {
                        let tag_expr = self.remap_ptr_tag_to_base(pinfo, ppv.base, src_val, out)?;
                        pending.push(PendingPhi::Ptr(tv, tag_expr));
                    } else {
                        self.verify_single_origin_spill_base(pinfo.base, ppv.base, src_val)?;
                    }
                }
            } else if let Some(&lv) = self.spill_vars.get(&res_id) {
                let rhs = self.eval_value(src_val, out)?;
                pending.push(PendingPhi::Value(lv, rhs));
                if let Some(&hi_lv) = self.i64_hi_spill_vars.get(&res_id) {
                    let rhs_hi = self.eval_i64_hi_or_zero(src_val, out)?;
                    pending.push(PendingPhi::Ptr(hi_lv, rhs_hi));
                }
            }
        }
        for p in pending {
            match p {
                PendingPhi::Value(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                    if !self.in_state_machine && self.active_pred.is_none() {
                        if let Some(lit) = self.try_extract_scalar_const_lit(rhs) {
                            self.const_spill_vals.insert(lv, lit);
                        } else {
                            self.const_spill_vals.remove(&lv);
                        }
                    } else {
                        self.const_spill_vals.remove(&lv);
                    }
                }
                PendingPhi::Ptr(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        Ok(())
    }

    fn agg_path_byte_offset(&self, mut ty_id: TypeId, path: &[u32]) -> Option<u32> {
        let mut off = 0u32;
        for &idx in path {
            match self.air.get_type(ty_id).ok()? {
                AirType::Struct { .. } => {
                    let (foff, fty) = self.air.struct_field_offset(ty_id, idx).ok()?;
                    off = off.checked_add(foff)?;
                    ty_id = fty;
                }
                AirType::Array { elem, len } => {
                    if (idx as u64) >= *len {
                        return None;
                    }
                    let elem = *elem;
                    let (es, _) = self.air.type_layout(elem, 0).ok()?;
                    off = off.checked_add(idx.checked_mul(es)?)?;
                    ty_id = elem;
                }
                _ => return None,
            }
        }
        Some(off)
    }

    pub(super) fn collect_agg_ptr_field_offsets(
        &self,
        ty_id: TypeId,
        prefix: &mut Vec<u32>,
        base_off: u32,
        depth: u32,
        out: &mut Vec<(Vec<u32>, u32)>,
    ) {
        if depth > MAX_RECURSION_DEPTH || out.len() >= 64 {
            return;
        }
        match self.air.get_type(ty_id) {
            Ok(AirType::Pointer { .. }) => {
                out.push((prefix.clone(), base_off));
            }
            Ok(AirType::Struct { fields, .. }) => {
                let n = fields.len();
                for i in 0..n {
                    if let Ok((foff, fty)) = self.air.struct_field_offset(ty_id, i as u32) {
                        if let Some(next_off) = base_off.checked_add(foff) {
                            prefix.push(i as u32);
                            self.collect_agg_ptr_field_offsets(
                                fty,
                                prefix,
                                next_off,
                                depth + 1,
                                out,
                            );
                            prefix.pop();
                        }
                    }
                }
            }
            Ok(AirType::Array { elem, len }) if *len <= 16 => {
                let elem = *elem;
                let len = *len as u32;
                if let Ok((es, _)) = self.air.type_layout(elem, 0) {
                    for i in 0..len {
                        if let Some(delta) = i.checked_mul(es) {
                            if let Some(next_off) = base_off.checked_add(delta) {
                                prefix.push(i);
                                self.collect_agg_ptr_field_offsets(
                                    elem,
                                    prefix,
                                    next_off,
                                    depth + 1,
                                    out,
                                );
                                prefix.pop();
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn emit_basic_block(&mut self, bi: BlockId, out: &mut naga::Block) -> Result<(), AirError> {
        self.cur_block = bi;
        let insts = self.func.blocks[bi].insts.clone();
        for inst in &insts {
            if inst.is_terminator() {
                break;
            }
            if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
                return Err(AirError::Lower(
                    "emitted Naga expression budget exceeded".to_string(),
                ));
            }
            self.emit_inst(inst, out)?;
        }
        Ok(())
    }

}
