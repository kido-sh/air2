// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! SSA/PHI/alloca prescan and fixed-point pointer/alloca provenance propagation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{
    AirConst, AirInst, AirType, AirValueKind, BlockId, CastOp, TypeId, ValueId,
};
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;

use crate::lower::{
    add_type, ByteOffset, ConstOffset, LowerCtx, PtrBase, PtrInfo, PtrPhiVar, MAX_ALLOCA_BYTES,
    MAX_TOTAL_ALLOCA_BYTES,
};

impl<'a> LowerCtx<'a> {
    /// Pre-scan PHIs, cross-block SSA values, and `alloca` instructions so every
    /// `LocalVariable` is registered in `naga_fn.local_variables` before codegen.
    pub(in crate::lower) fn prescan_ssa_and_allocas(&mut self, tree: &[StructuredNode]) -> Result<(), AirError> {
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
                                        Some(ConstOffset::Const(slot_off))
                                            if u32::try_from(slot_off).is_ok() =>
                                        {
                                            let slot_off = slot_off as u32;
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
                                        Some(ConstOffset::Dynamic)
                                        | Some(ConstOffset::Const(_)) => {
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
                                    Some(ConstOffset::Const(slot_off))
                                        if u32::try_from(slot_off).is_ok() =>
                                    {
                                        let slot_off = slot_off as u32;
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
                                    Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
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
                                            (Some(ConstOffset::Const(dst_off)), Some(len))
                                                if u32::try_from(dst_off).is_ok() =>
                                            {
                                                self.record_clobbered_range(
                                                    &mut alloca_clobbered_ranges,
                                                    local,
                                                    dst_off as u32,
                                                    len,
                                                    &mut changed,
                                                );
                                            }
                                            (Some(ConstOffset::Dynamic), _)
                                            | (Some(ConstOffset::Const(_)), _) => {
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
                                    Some(ConstOffset::Const(slot_off))
                                        if u32::try_from(slot_off).is_ok() =>
                                    {
                                        let slot_off = slot_off as u32;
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
                                    Some(ConstOffset::Dynamic) | Some(ConstOffset::Const(_)) => {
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
                                        Some(ConstOffset::Const(base_off))
                                            if u32::try_from(base_off).is_ok() =>
                                        {
                                            let base_off = base_off as u32;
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
                                        Some(ConstOffset::Dynamic)
                                        | Some(ConstOffset::Const(_)) => {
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
        // those values allocate companion high-word spill slots or dual-word loads when
        // emulating 64-bit integers with split `u32` halves.
        if !self.use_native_i64() {
            self.compute_i64_needs_hi();
        }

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
}
