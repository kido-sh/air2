// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pre-lowering pointer alignment, memory usage, immediate buffer, builtin, and global setup.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{
    AirBuiltin, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind, BinOp,
    CastOp, FunctionConstantValue, KernelArgMeta, TypeId, ValueId,
};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::error::AirError;
use air2_core::graphics_ir::{ShaderArgKind, ShaderStageKind};

use super::{
    add_type, for_each_inst_operand, BufferBindingInfo, ByteOffset, ImmediateBufferInfo, LowerCtx,
    PtrBase, PtrInfo, MAX_ALLOCA_BYTES, MAX_IMMEDIATE_BYTES, MAX_RECURSION_DEPTH,
    MAX_TOTAL_CONST_GLOBAL_WORDS, MAX_UNROLLED_AGG_ELEMS,
};

/// Result of pre-scanning root pointer accesses, writes, atomics, and write provenance.
pub(crate) struct MemoryUsagePrescan {
    pub(crate) accessed: BTreeSet<ValueId>,
    pub(crate) written: BTreeSet<ValueId>,
    pub(crate) atomic: BTreeSet<ValueId>,
    /// True when any write had unresolved pointer provenance or pointer propagation did not
    /// converge, so unwritten `device` buffers must remain conservatively writable.
    pub(crate) has_unknown_write_provenance: bool,
    /// True when any sub-word or atomic write had unresolved provenance (or propagation was
    /// incomplete), requiring conservative atomic backing on writable storage/workgroup buffers.
    pub(crate) has_unknown_atomic_provenance: bool,
}

const MAX_AGG_PTR_PATHS: usize = 64;
const MAX_AGG_PTR_ARRAY_LEN: u64 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrAlign4 {
    /// Byte offset modulo 4 is statically known (`Exact(0)` == provably 4-byte aligned).
    Exact(u8),
    /// Dynamic offset with unknown modulo 4 (not statically known misaligned).
    Unknown,
    /// At least one static path has a provably non-zero modulo 4 constant offset.
    Misaligned,
}

impl<'a> LowerCtx<'a> {
    /// Returns true when integer value `val_id` is statically proven to be a multiple of
    /// `req` (`2` or `4`). Bounded acyclic recursion over constant/bit/arithmetic expressions.
    fn val_known_multiple_of(&self, val_id: ValueId, req: u32, depth: u32) -> bool {
        if req <= 1 {
            return true;
        }
        if let Some(c) = self.const_i64(val_id) {
            return ((c as u64) & u64::from(req - 1)) == 0;
        }
        if depth >= 8 {
            return false;
        }
        let Some(&(bi, ii)) = self.val_def_inst.get(&val_id) else {
            return false;
        };
        match &self.func.blocks[bi].insts[ii] {
            AirInst::Cast {
                op: CastOp::ZExt | CastOp::SExt,
                operand,
                ..
            } => self.val_known_multiple_of(*operand, req, depth + 1),
            AirInst::Cast {
                op: CastOp::Trunc,
                ty,
                operand,
                ..
            } => {
                matches!(self.air.get_type(*ty), Ok(AirType::Int(bits)) if *bits >= req.trailing_zeros())
                    && self.val_known_multiple_of(*operand, req, depth + 1)
            }
            AirInst::Freeze { val, .. } => self.val_known_multiple_of(*val, req, depth + 1),
            AirInst::BinOp {
                op: BinOp::Shl,
                lhs,
                rhs,
                ..
            } => {
                if let Some(s) = self.const_u32(*rhs) {
                    if s >= req.trailing_zeros() {
                        true
                    } else if s == 1 && req == 4 {
                        self.val_known_multiple_of(*lhs, 2, depth + 1)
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
                self.val_known_multiple_of(*lhs, req, depth + 1)
                    || self.val_known_multiple_of(*rhs, req, depth + 1)
                    || (req == 4
                        && self.val_known_multiple_of(*lhs, 2, depth + 1)
                        && self.val_known_multiple_of(*rhs, 2, depth + 1))
            }
            AirInst::BinOp {
                op: BinOp::Add | BinOp::Sub | BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                self.val_known_multiple_of(*lhs, req, depth + 1)
                    && self.val_known_multiple_of(*rhs, req, depth + 1)
            }
            AirInst::BinOp {
                op: BinOp::And,
                lhs,
                rhs,
                ..
            } => {
                self.const_i64(*lhs)
                    .is_some_and(|m| ((m as u64) & u64::from(req - 1)) == 0)
                    || self
                        .const_i64(*rhs)
                        .is_some_and(|m| ((m as u64) & u64::from(req - 1)) == 0)
                    || self.val_known_multiple_of(*lhs, req, depth + 1)
                    || self.val_known_multiple_of(*rhs, req, depth + 1)
            }
            AirInst::Select {
                true_val,
                false_val,
                ..
            } => {
                self.val_known_multiple_of(*true_val, req, depth + 1)
                    && self.val_known_multiple_of(*false_val, req, depth + 1)
            }
            _ => false,
        }
    }

    /// Returns `Some(delta_mod_m)` when every dynamic GEP step is statically proven to be a
    /// multiple of `modulus` bytes (where `modulus` is a power of two <= 16), so the GEP shifts
    /// alignment modulo `modulus` by `delta_mod_m` (`0..modulus`).
    /// Returns `None` if any dynamic step has unknown modulo-`modulus` alignment.
    fn gep_step_align_rem(
        &self,
        base_id: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
        modulus: u32,
    ) -> Option<u8> {
        debug_assert!(modulus.is_power_of_two() && modulus <= 16);
        let mut probe_ty = match source_elem_ty {
            Some(t) => t,
            None => {
                let bv = self.air.resolve_value(self.func, base_id).ok()?;
                match self.air.get_type(bv.ty) {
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
            req <= 1 || self.val_known_multiple_of(idx_val, req, 0)
        };
        let mut acc_const: i64 = 0;
        for (step, &idx_val) in indices.iter().enumerate() {
            if step == 0 {
                let (stride, _) = self.air.type_layout(probe_ty, 0).ok()?;
                if let Some(cidx) = self.const_i64(idx_val) {
                    acc_const = acc_const.wrapping_add(cidx.wrapping_mul(stride as i64));
                } else if !dyn_step_mod_zero(stride, idx_val) {
                    return None;
                }
            } else {
                match self.air.get_type(probe_ty) {
                    Ok(AirType::Struct { .. }) => {
                        let field_idx = self.const_u32(idx_val)?;
                        let (foff, fty) = self.air.struct_field_offset(probe_ty, field_idx).ok()?;
                        acc_const = acc_const.wrapping_add(foff as i64);
                        probe_ty = fty;
                    }
                    Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                        let elem = *elem;
                        let (stride, _) = self.air.type_layout(elem, 0).ok()?;
                        if let Some(cidx) = self.const_i64(idx_val) {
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
    pub(super) fn is_ptr_word_aligned(&self, ptr: ValueId, align: u32) -> bool {
        self.ptr_align4.contains(&ptr) || (align >= 4 && !self.ptr_misaligned4.contains(&ptr))
    }

    /// Evaluate the exact constant byte offset delta of a GEP when every index is a
    /// compile-time integer constant. Returns `None` if any index is dynamic or layout fails.
    pub(super) fn try_const_gep_byte_offset(
        &self,
        base: ValueId,
        source_elem_ty: Option<TypeId>,
        indices: &[ValueId],
    ) -> Option<i64> {
        let mut probe_ty = match source_elem_ty {
            Some(ty) => ty,
            None => {
                let bv = self.air.resolve_value(self.func, base).ok()?;
                match self.air.get_type(bv.ty) {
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
                let (stride, _) = self.air.type_layout(probe_ty, 0).ok()?;
                let cidx = self.const_i64(idx_val)?;
                let delta = cidx.checked_mul(stride as i64)?;
                acc_const = acc_const.checked_add(delta)?;
            } else {
                match self.air.get_type(probe_ty) {
                    Ok(AirType::Struct { .. }) => {
                        let field_idx = self.const_u32(idx_val)?;
                        let (foff, fty) = self.air.struct_field_offset(probe_ty, field_idx).ok()?;
                        acc_const = acc_const.checked_add(foff as i64)?;
                        probe_ty = fty;
                    }
                    Ok(AirType::Array { elem, .. } | AirType::Vector { elem, .. }) => {
                        let elem = *elem;
                        let (stride, _) = self.air.type_layout(elem, 0).ok()?;
                        let cidx = self.const_i64(idx_val)?;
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

    /// Identify read-only Metal `constant` (`addr_space == 2`) buffer parameters eligible for
    /// opt-in `AddressSpace::Immediate` promotion (`<= min(max_immediate_bytes, 256)` bytes,
    /// statically known in-bounds constant byte offsets, and no pointer escape).
    pub(super) fn analyze_immediate_candidates(
        &self,
        mem_usage: &MemoryUsagePrescan,
    ) -> HashMap<ValueId, u32> {
        let accessed_roots = &mem_usage.accessed;
        let written_roots = &mem_usage.written;
        let atomic_roots = &mem_usage.atomic;
        if self.options.max_immediate_bytes == 0 {
            return HashMap::new();
        }
        let max_bytes = self.options.max_immediate_bytes.min(MAX_IMMEDIATE_BYTES);
        let mut candidates: HashMap<ValueId, u32> = HashMap::new();

        for (i, arg_kind) in self.entry_meta.args.iter().enumerate() {
            let ShaderArgKind::Buffer(meta) = arg_kind else {
                continue;
            };
            let arg_val_id = self.func.arg_value_base + i;
            if meta.addr_space != 2
                || !accessed_roots.contains(&arg_val_id)
                || written_roots.contains(&arg_val_id)
                || atomic_roots.contains(&arg_val_id)
                || meta.is_writable
            {
                continue;
            }
            if let Some(pred_gv) = meta.fc_predicate_global {
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            let raw_bytes = meta.buffer_size.filter(|&s| s > 0).or_else(|| {
                let param_ty = *self.func.param_tys.get(i)?;
                match self.air.get_type(param_ty) {
                    Ok(AirType::Pointer {
                        pointee: Some(pty), ..
                    }) => self
                        .air
                        .type_layout(*pty, 0)
                        .ok()
                        .map(|(sz, _)| sz)
                        .filter(|&s| s > 0),
                    _ => None,
                }
            });
            let Some(raw_bytes) = raw_bytes else {
                continue;
            };
            let Some(aligned_bytes) = raw_bytes.checked_add(3).map(|s| (s / 4) * 4) else {
                continue;
            };
            if aligned_bytes == 0 || aligned_bytes > max_bytes {
                continue;
            }
            candidates.insert(arg_val_id, aligned_bytes);
        }

        if candidates.is_empty() {
            return candidates;
        }

        let mut ptr_const_off: HashMap<ValueId, (ValueId, u32)> = candidates
            .keys()
            .map(|&root| (root, (root, 0u32)))
            .collect();
        let mut disqualified: BTreeSet<ValueId> = BTreeSet::new();

        for _pass in 0..16 {
            let mut changed = false;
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
                            if let Some(&(root, base_off)) = ptr_const_off.get(base) {
                                if disqualified.contains(&root) {
                                    continue;
                                }
                                let limit = candidates[&root];
                                let valid_off = self
                                    .try_const_gep_byte_offset(*base, *source_elem_ty, indices)
                                    .and_then(|d| u32::try_from(d).ok())
                                    .and_then(|d| base_off.checked_add(d))
                                    .filter(|&off| off <= limit);
                                if let Some(new_off) = valid_off {
                                    if ptr_const_off.insert(*result, (root, new_off))
                                        != Some((root, new_off))
                                    {
                                        changed = true;
                                    }
                                } else {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Cast {
                            result,
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            if let Some(&(root, off)) = ptr_const_off.get(operand) {
                                if !disqualified.contains(&root)
                                    && ptr_const_off.insert(*result, (root, off))
                                        != Some((root, off))
                                {
                                    changed = true;
                                }
                            }
                        }
                        AirInst::Cast { operand, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(operand) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Load { ty, ptr, .. } => {
                            if let Some(&(root, off)) = ptr_const_off.get(ptr) {
                                if disqualified.contains(&root) {
                                    continue;
                                }
                                let limit = candidates[&root];
                                let in_bounds = self
                                    .air
                                    .type_layout(*ty, 0)
                                    .ok()
                                    .and_then(|(sz, _)| off.checked_add(sz.max(1)))
                                    .and_then(|end| end.checked_add(3))
                                    .map(|end| (end / 4) * 4 <= limit)
                                    .unwrap_or(false);
                                if !in_bounds {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::AtomicRmw { ptr, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Phi { incoming, .. } => {
                            for &(v, _) in incoming {
                                if let Some(&(root, _)) = ptr_const_off.get(&v) {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Select {
                            true_val,
                            false_val,
                            ..
                        } => {
                            if let Some(&(root, _)) = ptr_const_off.get(true_val) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(false_val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Call { args, .. } => {
                            for &a in args {
                                if let Some(&(root, _)) = ptr_const_off.get(&a) {
                                    disqualified.insert(root);
                                }
                            }
                        }
                        AirInst::Cmp { lhs, rhs, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(lhs) {
                                disqualified.insert(root);
                            }
                            if let Some(&(root, _)) = ptr_const_off.get(rhs) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Ret { val: Some(v) } => {
                            if let Some(&(root, _)) = ptr_const_off.get(v) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::Freeze { val, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(val) {
                                disqualified.insert(root);
                            }
                        }
                        AirInst::InsertValue { elem, .. } | AirInst::InsertElement { elem, .. } => {
                            if let Some(&(root, _)) = ptr_const_off.get(elem) {
                                disqualified.insert(root);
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

        for root in disqualified {
            candidates.remove(&root);
        }
        candidates
    }

    /// Monotone fixed-point dataflow analysis proving pointer alignment modulo 4.
    pub(super) fn compute_ptr_align4(&self) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
        self.compute_ptr_align_mod(4)
    }

    /// Monotone fixed-point dataflow analysis proving pointer alignment modulo `modulus`
    /// (`modulus` power of two in `2..=16`). Returns `(aligned, misaligned)`.
    pub(super) fn compute_ptr_align_mod(
        &self,
        modulus: u32,
    ) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
        debug_assert!(modulus.is_power_of_two() && (2..=16).contains(&modulus));
        let mod_mask = (modulus - 1) as u8;
        let join = |a: Option<PtrAlign4>, b: Option<PtrAlign4>| -> Option<PtrAlign4> {
            match (a, b) {
                (None, x) | (x, None) => x,
                (Some(PtrAlign4::Exact(x)), Some(PtrAlign4::Exact(y))) if x == y => {
                    Some(PtrAlign4::Exact(x))
                }
                (Some(PtrAlign4::Misaligned), _) | (_, Some(PtrAlign4::Misaligned)) => {
                    Some(PtrAlign4::Misaligned)
                }
                (Some(PtrAlign4::Exact(r)), _) | (_, Some(PtrAlign4::Exact(r))) if r != 0 => {
                    Some(PtrAlign4::Misaligned)
                }
                _ => Some(PtrAlign4::Unknown),
            }
        };
        let apply_gep = |base_st: Option<PtrAlign4>, step_rem: Option<u8>| -> Option<PtrAlign4> {
            match (base_st, step_rem) {
                (Some(PtrAlign4::Exact(b)), Some(d)) => Some(PtrAlign4::Exact((b + d) & mod_mask)),
                (Some(PtrAlign4::Misaligned), _) => Some(PtrAlign4::Misaligned),
                (Some(PtrAlign4::Unknown), _) => Some(PtrAlign4::Unknown),
                (Some(PtrAlign4::Exact(_)), None) => Some(PtrAlign4::Unknown),
                (None, Some(_)) => None,
                (None, None) => Some(PtrAlign4::Unknown),
            }
        };

        let mut state: HashMap<ValueId, Option<PtrAlign4>> = HashMap::new();
        let mut agg_align: HashMap<ValueId, Option<PtrAlign4>> = HashMap::new();
        let mut alloca_ids: BTreeSet<ValueId> = BTreeSet::new();
        let mut ptr_parents: HashMap<ValueId, Vec<ValueId>> = HashMap::new();

        for (i, &pty) in self.func.param_tys.iter().enumerate() {
            if matches!(self.air.get_type(pty), Ok(AirType::Pointer { .. })) {
                let vid = self.func.arg_value_base + i;
                let init_st = if self.is_helper_fn {
                    match self.ptr_info.get(&vid).map(|p| p.offset) {
                        Some(ByteOffset::Const(c)) => {
                            PtrAlign4::Exact((c & i64::from(mod_mask)) as u8)
                        }
                        Some(ByteOffset::WordDynamic(_)) if modulus <= 4 => PtrAlign4::Exact(0),
                        Some(ByteOffset::WordDynamic(_)) | Some(ByteOffset::Dynamic(_)) | None => {
                            PtrAlign4::Unknown
                        }
                    }
                } else {
                    PtrAlign4::Exact(0)
                };
                state.insert(vid, Some(init_st));
            }
        }
        for gv in &self.air.globals {
            state.insert(gv.value_id, Some(PtrAlign4::Exact(0)));
        }
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Alloca { result, .. } => {
                        alloca_ids.insert(*result);
                        state.insert(*result, Some(PtrAlign4::Exact(0)));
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
                        if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        ptr_parents.entry(*result).or_default().push(*val);
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let e = ptr_parents.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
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
                        state.insert(*result, Some(PtrAlign4::Unknown));
                    }
                    AirInst::Call {
                        result: Some(res),
                        ty,
                        ..
                    } => {
                        if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            state.insert(*res, Some(PtrAlign4::Unknown));
                        }
                    }
                    _ => {}
                }
            }
        }
        let mod_len = self.air.module_values.len();
        for (vid, v) in self
            .air
            .module_values
            .iter()
            .enumerate()
            .chain(
                self.func
                    .local_values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (mod_len + i, v)),
            )
        {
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

        let mut alloca_stored_align: HashMap<ValueId, Option<PtrAlign4>> = HashMap::new();
        let phi_count: usize = self
            .func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, AirInst::Phi { .. }))
            .count();
        let max_iters = (self.func.blocks.len() * 4 + phi_count * 2).clamp(32, 1024);
        let mut converged = false;

        for _ in 0..max_iters {
            let mut changed = false;

            // Constant GEPs and casts (module and function local).
            for (vid, v) in self
                .air
                .module_values
                .iter()
                .enumerate()
                .chain(
                    self.func
                        .local_values
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (mod_len + i, v)),
                )
            {
                let next = match &v.kind {
                    AirValueKind::Const(AirConst::ConstGep {
                        source_elem_ty,
                        base,
                        indices,
                    }) => apply_gep(
                        state.get(base).copied().flatten(),
                        self.gep_step_align_rem(*base, *source_elem_ty, indices, modulus),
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
                            let next = apply_gep(
                                state.get(base).copied().flatten(),
                                self.gep_step_align_rem(*base, *source_elem_ty, indices, modulus),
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
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                let next = state.get(val).copied().flatten();
                                let cur = state.get(result).copied().flatten();
                                let merged = join(cur, next);
                                if merged != cur {
                                    state.insert(*result, merged);
                                    changed = true;
                                }
                            } else if Self::type_contains_pointer(self.air, *ty, 0) {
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
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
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
                            } else if Self::type_contains_pointer(self.air, *ty, 0) {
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
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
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
                            } else if Self::type_contains_pointer(self.air, *ty, 0) {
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
                            result,
                            agg,
                            elem,
                            ..
                        } => {
                            let mut next = agg_align.get(agg).copied().flatten();
                            if let Ok(ev) = self.air.resolve_value(self.func, *elem) {
                                if matches!(self.air.get_type(ev.ty), Ok(AirType::Pointer { .. })) {
                                    next = join(next, state.get(elem).copied().flatten());
                                } else if Self::type_contains_pointer(self.air, ev.ty, 0) {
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
                            if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                let next = agg_align
                                    .get(agg)
                                    .copied()
                                    .flatten()
                                    .or(Some(PtrAlign4::Unknown));
                                let cur = state.get(result).copied().flatten();
                                let merged = join(cur, next);
                                if merged != cur {
                                    state.insert(*result, merged);
                                    changed = true;
                                }
                            } else if Self::type_contains_pointer(self.air, *ty, 0) {
                                let next = agg_align
                                    .get(agg)
                                    .copied()
                                    .flatten()
                                    .or(Some(PtrAlign4::Unknown));
                                let cur = agg_align.get(result).copied().flatten();
                                let merged = join(cur, next);
                                if merged != cur {
                                    agg_align.insert(*result, merged);
                                    changed = true;
                                }
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Ok(v) = self.air.resolve_value(self.func, *val) {
                                let stored_st = if matches!(
                                    self.air.get_type(v.ty),
                                    Ok(AirType::Pointer { .. })
                                ) {
                                    Some(state.get(val).copied().flatten())
                                } else if Self::type_contains_pointer(self.air, v.ty, 0) {
                                    Some(
                                        agg_align
                                            .get(val)
                                            .copied()
                                            .flatten()
                                            .or(Some(PtrAlign4::Unknown)),
                                    )
                                } else {
                                    None
                                };
                                if let Some(next) = stored_st {
                                    let (roots, _) = find_alloca_roots(*ptr);
                                    for root in roots {
                                        let cur =
                                            alloca_stored_align.get(&root).copied().flatten();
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
                            let is_ptr =
                                matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. }));
                            if is_ptr || Self::type_contains_pointer(self.air, *ty, 0) {
                                let (roots, has_non_alloca) = find_alloca_roots(*ptr);
                                let mut next = if has_non_alloca || roots.is_empty() {
                                    Some(PtrAlign4::Unknown)
                                } else {
                                    None
                                };
                                for root in roots {
                                    next = join(
                                        next,
                                        alloca_stored_align.get(&root).copied().flatten(),
                                    );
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
                            if let Some(cname) = self.callee_name(*callee) {
                                if (cname.starts_with("llvm.memcpy.")
                                    || cname.starts_with("llvm.memmove."))
                                    && args.len() >= 2
                                {
                                    let (dst_roots, _) = find_alloca_roots(args[0]);
                                    if !dst_roots.is_empty() {
                                        let (src_roots, src_non_alloca) =
                                            find_alloca_roots(args[1]);
                                        let mut src_st = if src_non_alloca || src_roots.is_empty() {
                                            Some(PtrAlign4::Unknown)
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
                                                let cur = alloca_stored_align
                                                    .get(&dr)
                                                    .copied()
                                                    .flatten();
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

        let mut align4 = BTreeSet::new();
        let mut misaligned4 = BTreeSet::new();
        for (vid, st) in state {
            match st {
                Some(PtrAlign4::Exact(0)) if converged => {
                    align4.insert(vid);
                }
                Some(PtrAlign4::Exact(r)) if r != 0 => {
                    misaligned4.insert(vid);
                }
                Some(PtrAlign4::Misaligned) => {
                    misaligned4.insert(vid);
                }
                _ => {}
            }
        }
        (align4, misaligned4)
    }

    /// Pre-scan which root pointer ValueIds (args / globals) receive accesses, stores, or atomics,
    /// and whether every write's destination pointer provenance resolves to known roots.
    pub(super) fn prescan_memory_usage(&self) -> MemoryUsagePrescan {
        // Build simple pointer provenance parent map (GEP / BitCast / AddrSpaceCast / PHI).
        let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut known_roots: BTreeSet<ValueId> = BTreeSet::new();
        for i in 0..self.func.param_tys.len() {
            known_roots.insert(self.func.arg_value_base + i);
        }
        for gv in &self.air.globals {
            known_roots.insert(gv.value_id);
        }
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Alloca { result, .. } => {
                        known_roots.insert(*result);
                    }
                    AirInst::Gep { result, base, .. } => {
                        parent.entry(*result).or_default().push(*base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        parent.entry(*result).or_default().push(*operand);
                    }
                    AirInst::Freeze { result, val, .. } => {
                        parent.entry(*result).or_default().push(*val);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        for &(v, _) in incoming {
                            e.push(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    _ => {}
                }
            }
        }
        // Also walk both module-level and function-local constant GEPs/casts.
        for (vid, v) in self.air.module_values.iter().enumerate() {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }
        let mod_val_count = self.air.module_values.len();
        for (li, v) in self.func.local_values.iter().enumerate() {
            let vid = mod_val_count + li;
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }

        // Track pointer provenance through pointer-bearing aggregates (`InsertValue`/`ExtractValue`,
        // `Phi`, `Select`, aggregate `Load`/`Store`) and pointer stores/loads/copies through allocas.
        let propagation_complete =
            Self::propagate_agg_and_alloca_ptr_parents(self.air, self.func, &mut parent);

        let find_roots = |start: ValueId| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(ps) = parent.get(&v) {
                    for &p in ps {
                        stack.push(p);
                    }
                } else {
                    roots.push(v);
                }
            }
            roots
        };

        let is_known_or_null_root = |r: ValueId| -> bool {
            known_roots.contains(&r)
                || matches!(
                    self.air.resolve_value(self.func, r),
                    Ok(AirValue {
                        kind: AirValueKind::Const(
                            AirConst::Null | AirConst::Undef | AirConst::Poison
                        ),
                        ..
                    })
                )
        };

        let mut usage = MemoryUsagePrescan {
            accessed: BTreeSet::new(),
            written: BTreeSet::new(),
            atomic: BTreeSet::new(),
            has_unknown_write_provenance: !propagation_complete,
            has_unknown_atomic_provenance: false,
        };
        let record_write =
            |usage: &mut MemoryUsagePrescan, dst_ptr: ValueId, is_atomic_write: bool| {
                let roots = find_roots(dst_ptr);
                let has_unknown =
                    roots.is_empty() || roots.iter().any(|&r| !is_known_or_null_root(r));
                if has_unknown {
                    usage.has_unknown_write_provenance = true;
                }
                if is_atomic_write && (has_unknown || !propagation_complete) {
                    usage.has_unknown_atomic_provenance = true;
                }
                for r in roots {
                    usage.accessed.insert(r);
                    usage.written.insert(r);
                    if is_atomic_write {
                        usage.atomic.insert(r);
                    }
                }
            };

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Load { ptr, .. } => {
                        for r in find_roots(*ptr) {
                            usage.accessed.insert(r);
                        }
                    }
                    AirInst::Store { ptr, val, align } => {
                        let aligned4 = self.is_ptr_word_aligned(*ptr, *align);
                        let subword = self.ptr_misaligned4.contains(ptr)
                            || self
                                .air
                                .resolve_value(self.func, *val)
                                .ok()
                                .map(|v| self.type_has_subword_stores(v.ty, aligned4, 0))
                                .unwrap_or(false);
                        record_write(&mut usage, *ptr, subword);
                    }
                    AirInst::AtomicRmw { ptr, .. } => {
                        record_write(&mut usage, *ptr, true);
                    }
                    AirInst::Call { callee, args, .. } => {
                        for &a in args {
                            for r in find_roots(a) {
                                usage.accessed.insert(r);
                            }
                        }
                        match self.air.resolve_value(self.func, *callee) {
                            Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) if self.helpers.contains_key(ci) => {
                                // Outlined helpers are verified read-only on `addr_space 1..=3`
                                // pointer params by `helper_pointer_params_are_safe` in `inline.rs`.
                            }
                            Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) if !self.air.functions[*ci].is_proto
                                && !self.air.functions[*ci].blocks.is_empty() =>
                            {
                                usage.has_unknown_write_provenance = true;
                                usage.has_unknown_atomic_provenance = true;
                            }
                            _ => {
                                if let Some(cname) = self.callee_name(*callee) {
                                    if cname.starts_with("air.atomic.") && !args.is_empty() {
                                        record_write(&mut usage, args[0], true);
                                        if cname.contains(".cmpxchg.") && args.len() >= 2 {
                                            record_write(&mut usage, args[1], false);
                                        }
                                    } else if (cname.starts_with("llvm.memset")
                                        || cname.starts_with("llvm.memcpy")
                                        || cname.starts_with("llvm.memmove"))
                                        && !args.is_empty()
                                    {
                                        // Only mark destination root atomic when sub-word byte writes can
                                        // actually occur (unaligned destination or non-4B-multiple length).
                                        // Aligned full-word copies/fills write complete 32-bit words and
                                        // never need atomic read-modify-write masking.
                                        let aligned_word_memop = self.ptr_align4.contains(&args[0])
                                            && args
                                                .get(2)
                                                .and_then(|&l| self.const_u32(l))
                                                .is_some_and(|len| (len & 3) == 0);
                                        record_write(&mut usage, args[0], !aligned_word_memop);
                                    } else if cname.starts_with("air.simdgroup_matrix_8x8_store")
                                        && args.len() >= 2
                                    {
                                        let subword = self
                                            .air
                                            .resolve_value(self.func, args[0])
                                            .ok()
                                            .and_then(|v| self.simdgroup_mat_elem_type(v.ty).ok())
                                            .map(|(elem_ty, _)| {
                                                self.type_has_subword_stores(elem_ty, false, 0)
                                            })
                                            .unwrap_or(false);
                                        record_write(&mut usage, args[1], subword);
                                    }
                                } else {
                                    usage.has_unknown_write_provenance = true;
                                    usage.has_unknown_atomic_provenance = true;
                                }
                            }
                        }
                    }
                    AirInst::Cast {
                        op: CastOp::PtrToInt,
                        operand,
                        ..
                    } => {
                        for r in find_roots(*operand) {
                            usage.accessed.insert(r);
                        }
                    }
                    _ => {}
                }
            }
        }
        usage
    }

    /// Returns true if `ty_id` is a pointer or recursively contains any pointer field/element.
    fn type_contains_pointer(air: &AirModule, ty_id: TypeId, depth: u32) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return true;
        }
        match air.get_type(ty_id) {
            Ok(AirType::Pointer { .. }) => true,
            Ok(AirType::Struct { fields, .. }) => fields
                .iter()
                .any(|&fty| Self::type_contains_pointer(air, fty, depth + 1)),
            Ok(AirType::Array { elem, len }) => {
                *len > 0 && Self::type_contains_pointer(air, *elem, depth + 1)
            }
            Ok(AirType::Vector { elem, len }) => {
                *len > 0 && Self::type_contains_pointer(air, *elem, depth + 1)
            }
            _ => false,
        }
    }

    /// Enumerate every `InsertValue`/`ExtractValue` index path to pointer leaves inside `ty_id`.
    /// Returns `false` if traversal hit recursion/size limits (caller treats provenance incomplete).
    fn collect_agg_ptr_paths(
        air: &AirModule,
        ty_id: TypeId,
        prefix: &mut Vec<u32>,
        depth: u32,
        out: &mut Vec<Vec<u32>>,
    ) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return false;
        }
        match air.get_type(ty_id) {
            Ok(AirType::Pointer { .. }) => {
                if out.len() >= MAX_AGG_PTR_PATHS {
                    return false;
                }
                out.push(prefix.clone());
                true
            }
            Ok(AirType::Struct { fields, .. }) => {
                for (i, &fty) in fields.iter().enumerate() {
                    prefix.push(i as u32);
                    let ok = Self::collect_agg_ptr_paths(air, fty, prefix, depth + 1, out);
                    prefix.pop();
                    if !ok {
                        return false;
                    }
                }
                true
            }
            Ok(AirType::Array { elem, len }) => {
                if *len == 0 || !Self::type_contains_pointer(air, *elem, depth + 1) {
                    return true;
                }
                if *len > MAX_AGG_PTR_ARRAY_LEN {
                    return false;
                }
                for i in 0..(*len as u32) {
                    prefix.push(i);
                    let ok = Self::collect_agg_ptr_paths(air, *elem, prefix, depth + 1, out);
                    prefix.pop();
                    if !ok {
                        return false;
                    }
                }
                true
            }
            Ok(AirType::Vector { elem, len }) => {
                *len == 0 || !Self::type_contains_pointer(air, *elem, depth + 1)
            }
            _ => true,
        }
    }

    /// Propagate pointer provenance through pointer-bearing aggregates (`InsertValue`/`ExtractValue`,
    /// aggregate `Phi`/`Select`), pointer/aggregate stores & loads, and alloca-to-alloca copies.
    /// Returns `true` if fixed-point propagation converged completely within bounds.
    pub(crate) fn propagate_agg_and_alloca_ptr_parents(
        air: &AirModule,
        func: &AirFunction,
        parent: &mut HashMap<ValueId, Vec<ValueId>>,
    ) -> bool {
        let mut agg_fields: HashMap<(ValueId, Vec<u32>), Vec<ValueId>> = HashMap::new();
        let mut alloca_parents: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut complete = true;

        let walk_to_roots = |start: ValueId, parent: &HashMap<ValueId, Vec<ValueId>>| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(cur) = stack.pop() {
                if !seen.insert(cur) {
                    continue;
                }
                if let Some(ps) = parent.get(&cur) {
                    if !ps.is_empty() {
                        for &p in ps {
                            stack.push(p);
                        }
                        continue;
                    }
                }
                roots.push(cur);
            }
            roots
        };

        let merge_vec = |dst: &mut Vec<ValueId>, src: &[ValueId]| -> bool {
            let mut c = false;
            for &v in src {
                if !dst.contains(&v) {
                    dst.push(v);
                    c = true;
                }
            }
            c
        };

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
                            let inherited: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                                .iter()
                                .filter(|((v, p), _)| *v == *agg && !p.starts_with(indices))
                                .map(|((_, p), vals)| (p.clone(), vals.clone()))
                                .collect();
                            for (p, vals) in inherited {
                                let e = agg_fields.entry((*result, p)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                            if let Ok(ev) = air.resolve_value(func, *elem) {
                                if matches!(air.get_type(ev.ty), Ok(AirType::Pointer { .. })) {
                                    let e =
                                        agg_fields.entry((*result, indices.clone())).or_default();
                                    changed |= merge_vec(e, &[*elem]);
                                }
                            }
                            let sub_entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                                .iter()
                                .filter(|((v, _), _)| *v == *elem)
                                .map(|((_, sub), vals)| {
                                    let mut full = indices.clone();
                                    full.extend_from_slice(sub);
                                    (full, vals.clone())
                                })
                                .collect();
                            for (p, vals) in sub_entries {
                                let e = agg_fields.entry((*result, p)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                        }
                        AirInst::ExtractValue {
                            result,
                            ty,
                            agg,
                            indices,
                        } => {
                            if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                if let Some(vals) = agg_fields.get(&(*agg, indices.clone())) {
                                    let e = parent.entry(*result).or_default();
                                    changed |= merge_vec(e, vals);
                                }
                            } else {
                                let sub_entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                                    .iter()
                                    .filter(|((v, p), _)| *v == *agg && p.starts_with(indices))
                                    .map(|((_, p), vals)| (p[indices.len()..].to_vec(), vals.clone()))
                                    .collect();
                                for (sub, vals) in sub_entries {
                                    let e = agg_fields.entry((*result, sub)).or_default();
                                    changed |= merge_vec(e, &vals);
                                }
                            }
                        }
                        AirInst::Phi {
                            result,
                            ty,
                            incoming,
                        } if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let incoming_entries: Vec<(Vec<u32>, Vec<ValueId>)> = incoming
                                .iter()
                                .flat_map(|&(inc_v, _)| {
                                    agg_fields
                                        .iter()
                                        .filter(move |((v, _), _)| *v == inc_v)
                                        .map(|((_, p), vals)| (p.clone(), vals.clone()))
                                })
                                .collect();
                            for (p, vals) in incoming_entries {
                                let e = agg_fields.entry((*result, p)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                        }
                        AirInst::Select {
                            result,
                            ty,
                            true_val,
                            false_val,
                            ..
                        } if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                            let entries: Vec<(Vec<u32>, Vec<ValueId>)> = [*true_val, *false_val]
                                .into_iter()
                                .flat_map(|src_v| {
                                    agg_fields
                                        .iter()
                                        .filter(move |((v, _), _)| *v == src_v)
                                        .map(|((_, p), vals)| (p.clone(), vals.clone()))
                                })
                                .collect();
                            for (p, vals) in entries {
                                let e = agg_fields.entry((*result, p)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                        }
                        AirInst::Freeze { result, ty, val }
                            if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                        {
                            let entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                                .iter()
                                .filter(|((v, _), _)| *v == *val)
                                .map(|((_, p), vals)| (p.clone(), vals.clone()))
                                .collect();
                            for (p, vals) in entries {
                                let e = agg_fields.entry((*result, p)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                        }
                        AirInst::Store { ptr, val, .. } => {
                            if let Ok(v) = air.resolve_value(func, *val) {
                                if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                    for root in walk_to_roots(*ptr, parent) {
                                        let e = alloca_parents.entry(root).or_default();
                                        changed |= merge_vec(e, &[*val]);
                                    }
                                } else {
                                    let stored_ptrs: Vec<ValueId> = agg_fields
                                        .iter()
                                        .filter(|((vid, _), _)| *vid == *val)
                                        .flat_map(|(_, vals)| vals.iter().copied())
                                        .collect();
                                    if !stored_ptrs.is_empty() {
                                        for root in walk_to_roots(*ptr, parent) {
                                            let e = alloca_parents.entry(root).or_default();
                                            changed |= merge_vec(e, &stored_ptrs);
                                        }
                                    }
                                }
                            }
                        }
                        AirInst::Load {
                            result, ty, ptr, ..
                        } => {
                            if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                                for root in walk_to_roots(*ptr, parent) {
                                    if let Some(vals) = alloca_parents.get(&root) {
                                        let e = parent.entry(*result).or_default();
                                        changed |= merge_vec(e, vals);
                                    }
                                }
                            } else if Self::type_contains_pointer(air, *ty, 0) {
                                let mut paths = Vec::new();
                                if !Self::collect_agg_ptr_paths(
                                    air,
                                    *ty,
                                    &mut Vec::new(),
                                    0,
                                    &mut paths,
                                ) {
                                    complete = false;
                                }
                                if !paths.is_empty() {
                                    for root in walk_to_roots(*ptr, parent) {
                                        if let Some(vals) = alloca_parents.get(&root) {
                                            for path in &paths {
                                                let e = agg_fields
                                                    .entry((*result, path.clone()))
                                                    .or_default();
                                                changed |= merge_vec(e, vals);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        AirInst::Call { callee, args, .. } if args.len() >= 2 => {
                            if let Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) = air.resolve_value(func, *callee)
                            {
                                let cname = air.functions[*ci].name.as_str();
                                if cname.starts_with("llvm.memcpy.")
                                    || cname.starts_with("llvm.memmove.")
                                {
                                    let mut src_vals = Vec::new();
                                    for src_root in walk_to_roots(args[1], parent) {
                                        if let Some(vals) = alloca_parents.get(&src_root) {
                                            merge_vec(&mut src_vals, vals);
                                        }
                                    }
                                    if !src_vals.is_empty() {
                                        for dst_root in walk_to_roots(args[0], parent) {
                                            let e = alloca_parents.entry(dst_root).or_default();
                                            changed |= merge_vec(e, &src_vals);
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
                return complete;
            }
        }
        false
    }

    /// Classify entry storage buffers eligible for coalesced aligned `vec4<u32>` / `vec2<u32>`
    /// or native `f16` storage views instead of generic byte-addressable `array<u32>`.
    ///
    /// A storage buffer is promoted ONLY when write/atomic provenance is closed, the buffer never
    /// participates in multi-origin pointer merges (`PtrBase::Multi`), allocas/aggregates, atomics,
    /// `PtrToInt`, `llvm.mem*`, `simdgroup_matrix`, or helper calls, and EVERY load and store
    /// targeting it has a matching homogeneous type and alignment.
    pub(super) fn analyze_storage_elem_kinds(
        &self,
        mem_usage: &MemoryUsagePrescan,
    ) -> HashMap<ValueId, super::StorageElemKind> {
        use super::StorageElemKind;
        if self.is_helper_fn
            || mem_usage.has_unknown_write_provenance
            || mem_usage.has_unknown_atomic_provenance
        {
            return HashMap::new();
        }

        #[derive(Clone, Copy)]
        struct CandidateState {
            has_access: bool,
            can_vec4: bool,
            can_vec2: bool,
            can_f16: bool,
            disqualified: bool,
        }

        let allow_f16_storage = self.use_native_f16() && self.options.has_storage_16bit;
        let mut candidates: HashMap<ValueId, CandidateState> = HashMap::new();
        for (i, arg_kind) in self.entry_meta.args.iter().enumerate() {
            let ShaderArgKind::Buffer(meta) = arg_kind else {
                continue;
            };
            let arg_val_id = self.func.arg_value_base + i;
            if meta.addr_space == 3
                || !mem_usage.accessed.contains(&arg_val_id)
                || self.immediate_candidates.contains_key(&arg_val_id)
            {
                continue;
            }
            if let Some(pred_gv) = meta.fc_predicate_global {
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            candidates.insert(
                arg_val_id,
                CandidateState {
                    has_access: false,
                    can_vec4: true,
                    can_vec2: true,
                    can_f16: allow_f16_storage,
                    disqualified: false,
                },
            );
        }
        if candidates.is_empty() {
            return HashMap::new();
        }

        // Build direct pointer provenance graph (without alloca/aggregate merges; any pointer
        // escaping into an alloca, aggregate, or multi-root merge disqualifies its root).
        let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } => {
                        parent.entry(*result).or_default().push(*base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        parent.entry(*result).or_default().push(*operand);
                    }
                    AirInst::Freeze { result, val, .. } => {
                        parent.entry(*result).or_default().push(*val);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        for &(v, _) in incoming {
                            e.push(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    _ => {}
                }
            }
        }
        let mod_val_count = self.air.module_values.len();
        for (vid, v) in self
            .air
            .module_values
            .iter()
            .enumerate()
            .chain(
                self.func
                    .local_values
                    .iter()
                    .enumerate()
                    .map(|(li, v)| (mod_val_count + li, v)),
            )
        {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }

        let find_roots = |start: ValueId| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(ps) = parent.get(&v) {
                    for &p in ps {
                        stack.push(p);
                    }
                } else {
                    roots.push(v);
                }
            }
            roots
        };

        let (align16, misaligned16) = self.compute_ptr_align_mod(16);
        let (align8, misaligned8) = self.compute_ptr_align_mod(8);
        let (align2, misaligned2) = if allow_f16_storage {
            self.compute_ptr_align_mod(2)
        } else {
            (BTreeSet::new(), BTreeSet::new())
        };

        let disqualify_roots = |cands: &mut HashMap<ValueId, CandidateState>, vid: ValueId| {
            for r in find_roots(vid) {
                if let Some(st) = cands.get_mut(&r) {
                    st.disqualified = true;
                }
            }
        };

        let check_access = |cands: &mut HashMap<ValueId, CandidateState>,
                                ptr: ValueId,
                                ty_id: TypeId,
                                align: u32| {
            let roots = find_roots(ptr);
            if roots.len() != 1 {
                for r in roots {
                    if let Some(st) = cands.get_mut(&r) {
                        st.disqualified = true;
                    }
                }
                return;
            }
            let Some(st) = cands.get_mut(&roots[0]) else {
                return;
            };
            if st.disqualified {
                return;
            }
            st.has_access = true;
            let ty = match self.air.get_type(ty_id) {
                Ok(t) => t,
                Err(_) => {
                    st.disqualified = true;
                    return;
                }
            };
            let is_a16 = align16.contains(&ptr) || (align >= 16 && !misaligned16.contains(&ptr));
            let is_a8 = align8.contains(&ptr) || (align >= 8 && !misaligned8.contains(&ptr));
            let is_a2 = align2.contains(&ptr) || (align >= 2 && !misaligned2.contains(&ptr));

            let ok_vec4 = is_a16
                && matches!(
                    ty,
                    AirType::Vector { elem, len: 4 }
                        if matches!(self.air.get_type(*elem), Ok(AirType::Float | AirType::Int(32)))
                );
            let ok_vec2 = is_a8
                && match ty {
                    AirType::Vector { elem, len: 2 } => {
                        matches!(self.air.get_type(*elem), Ok(AirType::Float | AirType::Int(32)))
                    }
                    AirType::Vector { elem, len: 4 } => {
                        matches!(self.air.get_type(*elem), Ok(AirType::Half))
                    }
                    _ => false,
                };
            let ok_f16 = allow_f16_storage
                && is_a2
                && match ty {
                    AirType::Half => true,
                    AirType::Vector { elem, len } => {
                        matches!(*len, 2..=4 | 8)
                            && matches!(self.air.get_type(*elem), Ok(AirType::Half))
                    }
                    _ => false,
                };

            st.can_vec4 &= ok_vec4;
            st.can_vec2 &= ok_vec2;
            st.can_f16 &= ok_f16;
            if !st.can_vec4 && !st.can_vec2 && !st.can_f16 {
                st.disqualified = true;
            }
        };

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Load { ty, ptr, align, .. } => {
                        check_access(&mut candidates, *ptr, *ty, *align);
                    }
                    AirInst::Store { ptr, val, align } => {
                        if let Ok(v) = self.air.resolve_value(self.func, *val) {
                            if matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                disqualify_roots(&mut candidates, *val);
                            }
                            check_access(&mut candidates, *ptr, v.ty, *align);
                        } else {
                            disqualify_roots(&mut candidates, *ptr);
                        }
                    }
                    AirInst::AtomicRmw { ptr, .. } => {
                        disqualify_roots(&mut candidates, *ptr);
                    }
                    AirInst::Call { args, .. } => {
                        for &a in args {
                            disqualify_roots(&mut candidates, a);
                        }
                    }
                    AirInst::Cast {
                        op: CastOp::PtrToInt,
                        operand,
                        ..
                    } => {
                        disqualify_roots(&mut candidates, *operand);
                    }
                    AirInst::InsertValue { elem, .. } => {
                        disqualify_roots(&mut candidates, *elem);
                    }
                    AirInst::Phi { incoming, .. } => {
                        let mut distinct = BTreeSet::new();
                        for &(v, _) in incoming {
                            for r in find_roots(v) {
                                distinct.insert(r);
                            }
                        }
                        if distinct.len() > 1 {
                            for r in distinct {
                                if let Some(st) = candidates.get_mut(&r) {
                                    st.disqualified = true;
                                }
                            }
                        }
                    }
                    AirInst::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        let mut distinct = BTreeSet::new();
                        for r in find_roots(*true_val).into_iter().chain(find_roots(*false_val)) {
                            distinct.insert(r);
                        }
                        if distinct.len() > 1 {
                            for r in distinct {
                                if let Some(st) = candidates.get_mut(&r) {
                                    st.disqualified = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut result = HashMap::new();
        for (root, st) in candidates {
            if st.disqualified || !st.has_access {
                continue;
            }
            if st.can_vec4 {
                result.insert(root, StorageElemKind::Vec4U32);
            } else if st.can_vec2 {
                result.insert(root, StorageElemKind::Vec2U32);
            } else if st.can_f16 {
                result.insert(root, StorageElemKind::F16);
            }
        }
        result
    }

    /// Returns true when `<len x elem>` is a sub-word vector whose total byte size is a non-zero
    /// multiple of 4 bytes and is lowered via coalesced 32-bit word packing/unpacking when
    /// 4-byte aligned (`<4k x i8>`, `<2k x i16>`, `<2k x half>`, `<2k x bfloat>`).
    pub(super) fn is_coalesced_subword_vector(&self, elem: TypeId, len: u32) -> bool {
        if len == 0 || (len as usize) > MAX_UNROLLED_AGG_ELEMS {
            return false;
        }
        match self.air.get_type(elem) {
            Ok(AirType::Int(8)) => (len & 3) == 0,
            Ok(AirType::Int(16) | AirType::Half | AirType::BFloat) => (len & 1) == 0,
            _ => false,
        }
    }

    pub(super) fn type_has_subword_stores(
        &self,
        ty_id: TypeId,
        ptr_aligned4: bool,
        depth: u32,
    ) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return true;
        }
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(bits)) => *bits <= 16,
            Ok(AirType::Half | AirType::BFloat) => true,
            Ok(AirType::Vector { elem, len }) => {
                // Full-word sub-word vectors (`<4 x i8>`, `<8 x i8>`, `<2 x i16>`, `<4 x i16>`,
                // `<2 x half>`, `<4 x half>`, `<2 x bfloat>`, `<4 x bfloat>`) at 4-byte alignment
                // lower to complete 32-bit word stores without sub-word read-modify-write masking.
                if ptr_aligned4 && self.is_coalesced_subword_vector(*elem, *len) {
                    false
                } else {
                    self.type_has_subword_stores(*elem, false, depth + 1)
                }
            }
            Ok(AirType::Array { elem, len }) => {
                if *len == 0 {
                    false
                } else {
                    let elem_aligned4 = ptr_aligned4
                        && self
                            .air
                            .type_layout(*elem, 0)
                            .is_ok_and(|(es, _)| (es & 3) == 0);
                    self.type_has_subword_stores(*elem, elem_aligned4, depth + 1)
                }
            }
            Ok(AirType::Struct { packed, .. }) => {
                if *packed {
                    true
                } else if let Ok(offsets) = self.air.struct_field_offsets(ty_id) {
                    offsets.into_iter().any(|(foff, fty)| {
                        self.type_has_subword_stores(
                            fty,
                            ptr_aligned4 && (foff & 3) == 0,
                            depth + 1,
                        )
                    })
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    pub(crate) fn is_fc_predicate_statically_false(&self, pred_gv: ValueId) -> bool {
        let Some(fc) = self.fc_map.get(&pred_gv) else {
            return false;
        };
        if let Some(&fcv) = self.options.function_constants.get(&fc.spec_id) {
            match fcv {
                FunctionConstantValue::Bool(b) => !b,
                FunctionConstantValue::U32(u) => u == 0,
                FunctionConstantValue::I32(i) => i == 0,
                FunctionConstantValue::F32(f) => f == 0.0,
                FunctionConstantValue::U64(u) => u == 0,
                FunctionConstantValue::I64(i) => i == 0,
            }
        } else {
            !self.options.emit_overrides_for_unspecified
        }
    }

    pub(crate) fn setup_single_buffer_arg(
        &mut self,
        arg_val_id: ValueId,
        meta: &KernelArgMeta,
        bind_group: u32,
        mem_usage: &MemoryUsagePrescan,
        used_slots: &mut BTreeSet<u32>,
        dyn_wg_counter: &mut u32,
    ) -> Result<(), AirError> {
        let accessed_roots = &mem_usage.accessed;
        let written_roots = &mem_usage.written;
        let atomic_roots = &mem_usage.atomic;
        if let Some(pred_gv) = meta.fc_predicate_global {
            if let Some(fc) = self.fc_map.get(&pred_gv) {
                self.used_fc_ids.insert(fc.spec_id);
            }
            if self.is_fc_predicate_statically_false(pred_gv) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
        }
        if meta.addr_space == 3 {
            // Dynamic threadgroup shared memory pointer parameter.
            if !accessed_roots.contains(&arg_val_id) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
            self.has_user_workgroup_mem = true;
            let max_wg_bytes = self.options.effective_max_workgroup_memory();
            let bytes = self.options.dynamic_threadgroup_bytes.clamp(4, max_wg_bytes);
            self.total_workgroup_bytes = self
                .total_workgroup_bytes
                .checked_add(bytes)
                .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
            if self.total_workgroup_bytes > max_wg_bytes {
                return Err(AirError::Lower(format!(
                    "total workgroup memory {} exceeds {max_wg_bytes} bytes",
                    self.total_workgroup_bytes
                )));
            }
            let words = bytes.div_ceil(4).max(1);
            let is_atomic =
                atomic_roots.contains(&arg_val_id) || mem_usage.has_unknown_atomic_provenance;
            let elem_ty = if is_atomic {
                add_type(
                    &mut self.module,
                    naga::TypeInner::Atomic(naga::Scalar::U32),
                    None,
                )
            } else {
                self.ty_u32
            };
            let arr_ty = add_type(
                &mut self.module,
                naga::TypeInner::Array {
                    base: elem_ty,
                    size: naga::ArraySize::Constant(
                        NonZeroU32::new(words).expect("non-zero"),
                    ),
                    stride: 4,
                },
                None,
            );
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("tg_dyn_{}", *dyn_wg_counter)),
                    space: naga::AddressSpace::WorkGroup,
                    binding: None,
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            *dyn_wg_counter += 1;
            let base = PtrBase::Workgroup {
                global: gv,
                atomic: is_atomic,
            };
            self.ptr_bases.insert(arg_val_id, base);
            self.ptr_info.insert(
                arg_val_id,
                PtrInfo::single(base, ByteOffset::Const(0)),
            );
        } else {
            // Storage buffer (addrspace 1 = device, addrspace 2 = constant).
            if !used_slots.insert(meta.slot) {
                return Err(AirError::Lower(format!(
                    "duplicate buffer binding slot {}",
                    meta.slot
                )));
            }
            // Omit unreferenced Metal buffer arguments so shaders with dead scalar or
            // optional buffer parameters stay within WebGPU maxStorageBuffersPerShaderStage.
            if !accessed_roots.contains(&arg_val_id) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
            // Opt-in promotion of a small read-only `constant` (`addr_space == 2`) buffer
            // into Naga `AddressSpace::Immediate` (max one immediate block per entry point).
            if self.immediate_buffer.is_none() {
                if let Some(&imm_bytes) = self.immediate_candidates.get(&arg_val_id) {
                    let num_words = imm_bytes / 4;
                    let members: Vec<naga::StructMember> = (0..num_words)
                        .map(|w| naga::StructMember {
                            name: Some(format!("w{w}")),
                            ty: self.ty_u32,
                            binding: None,
                            offset: w * 4,
                        })
                        .collect();
                    let imm_struct_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Struct {
                            members,
                            span: imm_bytes,
                        },
                        Some(format!("ImmediateBuf{}", meta.slot)),
                    );
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(format!("imm_buf_{}", meta.slot)),
                            space: naga::AddressSpace::Immediate,
                            binding: None,
                            ty: imm_struct_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.used_capabilities |= naga::valid::Capabilities::IMMEDIATES;
                    self.immediate_buffer = Some(ImmediateBufferInfo {
                        slot: meta.slot,
                        size_bytes: imm_bytes,
                    });
                    let base = PtrBase::Immediate {
                        global: gv,
                        num_words,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                    return Ok(());
                }
            }
            let elem_kind = self
                .storage_elem_kinds
                .get(&arg_val_id)
                .copied()
                .unwrap_or(super::StorageElemKind::U32);
            let is_atomic = elem_kind == super::StorageElemKind::U32
                && (atomic_roots.contains(&arg_val_id)
                    || (mem_usage.has_unknown_atomic_provenance
                        && meta.addr_space == 1
                        && meta.is_writable));
            let is_written = written_roots.contains(&arg_val_id);
            // Read-only storage buffers (`var<storage, read>` / SPIR-V `NonWritable`) are uniform
            // in WGSL, avoid unnecessary storage write barriers on Vulkan, and are required in
            // WebGPU vertex shaders. Infer `read_only` for unwritten non-atomic `device` buffers
            // whenever write provenance is closed across the shader.
            let read_only = self.entry_meta.stage == ShaderStageKind::Vertex
                || (!is_atomic
                    && !is_written
                    && (!mem_usage.has_unknown_write_provenance
                        || meta.addr_space == 2
                        || !meta.is_writable));
            let access = if read_only {
                naga::StorageAccess::LOAD
            } else {
                naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            };
            let arr_ty = match elem_kind {
                super::StorageElemKind::U32 => {
                    if is_atomic && !read_only {
                        self.ty_arr_atomic_u32_dyn
                    } else {
                        self.ty_arr_u32_dyn
                    }
                }
                super::StorageElemKind::Vec2U32 => self.ensure_ty_arr_vec2_u32_dyn(),
                super::StorageElemKind::Vec4U32 => self.ensure_ty_arr_vec4_u32_dyn(),
                super::StorageElemKind::F16 => self.ensure_ty_arr_f16_dyn(),
            };
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("buf_{}", meta.slot)),
                    space: naga::AddressSpace::Storage { access },
                    binding: Some(naga::ResourceBinding {
                        group: bind_group,
                        binding: meta.slot,
                    }),
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            self.binding_infos.push(BufferBindingInfo {
                group: bind_group,
                binding: meta.slot,
                read_only,
                atomic: is_atomic && !read_only,
            });
            let base = PtrBase::Storage {
                global: gv,
                atomic: is_atomic && !read_only,
                read_only,
                elem: elem_kind,
            };
            self.ptr_bases.insert(arg_val_id, base);
            self.ptr_info.insert(
                arg_val_id,
                PtrInfo::single(base, ByteOffset::Const(0)),
            );
        }
        Ok(())
    }

    pub(super) fn make_vec3_u32_const(&mut self, name: &str, v: [u32; 3]) -> naga::Handle<naga::Expression> {
        let gx = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[0])),
            naga::Span::UNDEFINED,
        );
        let gy = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[1])),
            naga::Span::UNDEFINED,
        );
        let gz = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[2])),
            naga::Span::UNDEFINED,
        );
        let gvec = self.module.global_expressions.append(
            naga::Expression::Compose {
                ty: self.ty_vec3_u32,
                components: vec![gx, gy, gz],
            },
            naga::Span::UNDEFINED,
        );
        let c = self.module.constants.append(
            naga::Constant {
                name: Some(name.to_string()),
                ty: self.ty_vec3_u32,
                init: gvec,
            },
            naga::Span::UNDEFINED,
        );
        self.add_pre_emit(naga::Expression::Constant(c))
    }

    pub(super) fn uses_virtual_simdgroup_builtins(&self) -> bool {
        self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline
            || self.use_fast_mma_scratchpad
    }

    pub(super) fn estimate_pre_mma_workgroup_bytes(&self) -> u32 {
        let mut total = 0u32;
        for arg_kind in &self.entry_meta.args {
            let ShaderArgKind::Buffer(meta) = arg_kind else {
                continue;
            };
            if meta.addr_space != 3 {
                continue;
            }
            if let Some(pred_gv) = meta.fc_predicate_global {
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            let max_wg_bytes = self.options.effective_max_workgroup_memory();
            let bytes = self.options.dynamic_threadgroup_bytes.clamp(4, max_wg_bytes);
            total = total.saturating_add(bytes);
        }
        let referenced = self.collect_referenced_module_values();
        for gv in &self.air.globals {
            if gv.addr_space != 3
                || !referenced.contains(&gv.value_id)
                || self.fc_map.contains_key(&gv.value_id)
            {
                continue;
            }
            if let Ok((sz, _)) = self.air.type_layout(gv.value_ty, 0) {
                total = total.saturating_add(sz);
            }
        }
        total
    }

    pub(super) fn compute_use_fast_mma_scratchpad(&self) -> bool {
        if !self.has_simdgroup_matrix || self.options.local_size_spec_id_base != 0 {
            return false;
        }
        match self.options.effective_matrix_tier() {
            SubgroupMatrixTier::Baseline => true,
            SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                let pre_wg_bytes = self.estimate_pre_mma_workgroup_bytes();
                let max_sgs = self.workgroup_max_simdgroups();
                let Some(dual_bytes) =
                    max_sgs.checked_mul(super::MMA_DUAL_VEC2S * super::MMA_VEC2_BYTES)
                else {
                    return false;
                };
                pre_wg_bytes.saturating_add(dual_bytes) <= super::WEBGPU_MIN_WG_MEM
            }
            SubgroupMatrixTier::SubgroupMatrix => false,
        }
    }

    pub(crate) fn get_or_add_builtin(
        &mut self,
        builtin: AirBuiltin,
        param_ty: TypeId,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let virtual_sg = self.uses_virtual_simdgroup_builtins();
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2]);
        let base_expr = match builtin {
            AirBuiltin::WorkgroupSize => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    // WGSL does not have `@builtin(workgroup_size)`; synthesize from compile options!
                    self.make_vec3_u32_const("workgroup_size_val", self.options.workgroup_size)
                }
            }
            AirBuiltin::GridSize => {
                if let Some(grid) = self.options.grid_size {
                    self.make_vec3_u32_const("grid_size_val", grid)
                } else {
                    // Synthesize `num_workgroups * workgroup_size` via `@builtin(num_workgroups)` later;
                    // store the `@builtin(num_workgroups)` handle here and scale at entry.
                    self.ensure_naga_builtin_arg(AirBuiltin::NumWorkgroups)?
                }
            }
            AirBuiltin::LocalInvocationId if self.flatten_workgroup_1d => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::GlobalInvocationId if self.flatten_workgroup_1d => {
                let _ = self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupId)?;
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupLocalInvocationId | AirBuiltin::QuadgroupId => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupSize => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(4)))
            }
            AirBuiltin::NumQuadgroups => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nq = wg_total.div_ceil(4).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nq)))
                }
            }
            AirBuiltin::SubgroupLocalInvocationId | AirBuiltin::SubgroupId if virtual_sg => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::SubgroupSize if virtual_sg => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)))
            }
            AirBuiltin::NumSubgroups if virtual_sg => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nsg = wg_total.div_ceil(32).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nsg)))
                }
            }
            other => self.ensure_naga_builtin_arg(other)?,
        };

        let _ = param_ty;
        Ok(base_expr)
    }

    pub(super) fn ensure_naga_builtin_arg(
        &mut self,
        builtin: AirBuiltin,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let Some(&h) = self.builtin_args.get(&builtin) {
            return Ok(h);
        }
        if let Some(expr) = self.ensure_graphics_builtin_arg(builtin)? {
            return Ok(expr);
        }
        let (nb, ty, name) = match builtin {
            AirBuiltin::GlobalInvocationId => (
                naga::BuiltIn::GlobalInvocationId,
                self.ty_vec3_u32,
                "global_id",
            ),
            AirBuiltin::LocalInvocationId => (
                naga::BuiltIn::LocalInvocationId,
                self.ty_vec3_u32,
                "local_id",
            ),
            AirBuiltin::WorkgroupId => (naga::BuiltIn::WorkGroupId, self.ty_vec3_u32, "group_id"),
            AirBuiltin::WorkgroupSize => (
                naga::BuiltIn::WorkGroupSize,
                self.ty_vec3_u32,
                "workgroup_size",
            ),
            AirBuiltin::NumWorkgroups => (
                naga::BuiltIn::NumWorkGroups,
                self.ty_vec3_u32,
                "num_groups",
            ),
            AirBuiltin::LocalInvocationIndex => (
                naga::BuiltIn::LocalInvocationIndex,
                self.ty_u32,
                "local_idx",
            ),
            AirBuiltin::SubgroupLocalInvocationId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (
                    naga::BuiltIn::SubgroupInvocationId,
                    self.ty_u32,
                    "sg_lane_id",
                )
            }
            AirBuiltin::SubgroupSize => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupSize, self.ty_u32, "sg_size")
            }
            AirBuiltin::SubgroupId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupId, self.ty_u32, "sg_id")
            }
            AirBuiltin::NumSubgroups => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::NumSubgroups, self.ty_u32, "num_sgs")
            }
            _ => {
                return Err(AirError::Lower("internal builtin dispatch error".to_string()));
            }
        };

        let arg_idx = self.naga_fn.arguments.len() as u32;
        self.naga_fn.arguments.push(naga::FunctionArgument {
            name: Some(name.to_string()),
            ty,
            binding: Some(naga::Binding::BuiltIn(nb)),
        });
        let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
        self.builtin_args.insert(builtin, expr);
        Ok(expr)
    }

    pub(super) fn setup_module_globals(
        &mut self,
        mem_usage: &MemoryUsagePrescan,
    ) -> Result<(), AirError> {
        // Collect global ValueIds actually referenced by the kernel function so we don't emit
        // unused threadgroup arrays from other kernels in the same .metallib!
        let referenced = self.collect_referenced_module_values();

        // Register function constant globals first.
        for (&gv_id, fc) in self.fc_map {
            if !referenced.contains(&gv_id) {
                continue;
            }
            self.used_fc_ids.insert(fc.spec_id);
            let base = PtrBase::FuncConst(fc.spec_id);
            self.ptr_bases.insert(gv_id, base);
            self.ptr_info.insert(
                gv_id,
                PtrInfo::single(base, ByteOffset::Const(0)),
            );

            // If caller requested WGSL `@id(N) override` for unspecified constants, declare it.
            if self.options.emit_overrides_for_unspecified
                && !self.options.function_constants.contains_key(&fc.spec_id)
                && !self.fc_overrides.contains_key(&fc.spec_id)
            {
                let (ov_ty, init_lit) = if fc.is_air_bool {
                    (self.ty_bool, naga::Literal::Bool(false))
                } else {
                    match self.air.get_type(fc.value_ty)? {
                        AirType::Int(1) => (self.ty_bool, naga::Literal::Bool(false)),
                        AirType::Float | AirType::Half | AirType::BFloat => {
                            (self.ty_f32, naga::Literal::F32(0.0))
                        }
                        _ => (self.ty_u32, naga::Literal::U32(0)),
                    }
                };
                let init_expr = self
                    .module
                    .global_expressions
                    .append(naga::Expression::Literal(init_lit), naga::Span::UNDEFINED);
                let ov = self.module.overrides.append(
                    naga::Override {
                        name: Some(format!("fc_{}", fc.spec_id)),
                        id: Some(fc.spec_id as u16),
                        ty: ov_ty,
                        init: Some(init_expr),
                    },
                    naga::Span::UNDEFINED,
                );
                self.fc_overrides.insert(fc.spec_id, ov);
            }
        }

        // Declare referenced threadgroup (`addr_space == 3`) and constant LUT globals.
        for (gi, gv) in self.air.globals.iter().enumerate() {
            if !referenced.contains(&gv.value_id) {
                continue;
            }
            if self.ptr_bases.contains_key(&gv.value_id) {
                continue;
            }
            if gv.addr_space == 3 {
                if mem_usage.accessed.contains(&gv.value_id) {
                    self.has_user_workgroup_mem = true;
                }
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                self.total_workgroup_bytes = self
                    .total_workgroup_bytes
                    .checked_add(sz)
                    .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
                let max_wg_bytes = self.options.effective_max_workgroup_memory();
                if self.total_workgroup_bytes > max_wg_bytes {
                    return Err(AirError::Lower(format!(
                        "threadgroup global '{}' pushes total workgroup memory past {max_wg_bytes} bytes",
                        gv.name
                    )));
                }
                let words = sz.div_ceil(4).max(1);
                let is_atomic = mem_usage.atomic.contains(&gv.value_id)
                    || mem_usage.has_unknown_atomic_provenance;
                let elem_ty = if is_atomic {
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Atomic(naga::Scalar::U32),
                        None,
                    )
                } else {
                    self.ty_u32
                };
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: elem_ty,
                        size: naga::ArraySize::Constant(
                            NonZeroU32::new(words).expect("non-zero"),
                        ),
                        stride: 4,
                    },
                    None,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("tg_{gi}")),
                        space: naga::AddressSpace::WorkGroup,
                        binding: None,
                        ty: arr_ty,
                        init: None,
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::Workgroup {
                    global: handle,
                    atomic: is_atomic,
                };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info.insert(
                    gv.value_id,
                    PtrInfo::single(base, ByteOffset::Const(0)),
                );
            } else if let Some(init_id) = gv.init_val {
                // Constant lookup table in module (serialize initializer to u32 words).
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                if sz > MAX_ALLOCA_BYTES {
                    return Err(AirError::Lower(format!(
                        "constant global '{}' size {sz} exceeds {MAX_ALLOCA_BYTES} bytes",
                        gv.name
                    )));
                }
                let word_count_est = sz.div_ceil(4).max(1) as usize;
                self.total_const_global_words = self
                    .total_const_global_words
                    .saturating_add(word_count_est);
                if self.total_const_global_words > MAX_TOTAL_CONST_GLOBAL_WORDS {
                    return Err(AirError::Lower(
                        "cumulative constant global word budget exceeded".to_string(),
                    ));
                }
                let mut bytes = vec![0u8; sz.max(4) as usize];
                self.serialize_const_bytes(init_id, gv.value_ty, &mut bytes, 0, 0)?;
                let words: Vec<u32> = bytes
                    .chunks(4)
                    .map(|c| {
                        let mut b = [0u8; 4];
                        b[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect();
                let word_count = words.len() as u32;
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: self.ty_u32,
                        size: naga::ArraySize::Constant(
                            NonZeroU32::new(word_count).expect("non-zero"),
                        ),
                        stride: 4,
                    },
                    None,
                );
                let mut comps = Vec::with_capacity(words.len());
                for w in words {
                    comps.push(self.module.global_expressions.append(
                        naga::Expression::Literal(naga::Literal::U32(w)),
                        naga::Span::UNDEFINED,
                    ));
                }
                let init_expr = self.module.global_expressions.append(
                    naga::Expression::Compose {
                        ty: arr_ty,
                        components: comps,
                    },
                    naga::Span::UNDEFINED,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("cg_{gi}")),
                        space: naga::AddressSpace::Private,
                        binding: None,
                        ty: arr_ty,
                        init: Some(init_expr),
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::PrivateConst { global: handle };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info.insert(
                    gv.value_id,
                    PtrInfo::single(base, ByteOffset::Const(0)),
                );
            }
        }
        Ok(())
    }

    pub(super) fn collect_referenced_module_values(&self) -> BTreeSet<ValueId> {
        let mut all_refs = BTreeSet::new();
        let collect_for = |func: &air2_core::air_ir::AirFunction, out: &mut BTreeSet<ValueId>| {
            let mut refs = BTreeSet::new();
            let mut work = Vec::new();
            let mut push_val = |v: ValueId| {
                if refs.insert(v) {
                    work.push(v);
                }
            };
            for bb in &func.blocks {
                for inst in &bb.insts {
                    for_each_inst_operand(inst, &mut push_val);
                }
            }
            while let Some(v) = work.pop() {
                let Ok(air_val) = self.air.resolve_value(func, v) else {
                    continue;
                };
                match &air_val.kind {
                    AirValueKind::Const(AirConst::Aggregate(items)) => {
                        for &x in items {
                            if refs.insert(x) {
                                work.push(x);
                            }
                        }
                    }
                    AirValueKind::Const(AirConst::ConstGep { base, indices, .. }) => {
                        if refs.insert(*base) {
                            work.push(*base);
                        }
                        for &idx in indices {
                            if refs.insert(idx) {
                                work.push(idx);
                            }
                        }
                    }
                    AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                        if refs.insert(*val) {
                            work.push(*val);
                        }
                    }
                    AirValueKind::Const(AirConst::ConstBinOp { lhs, rhs, .. }) => {
                        if refs.insert(*lhs) {
                            work.push(*lhs);
                        }
                        if refs.insert(*rhs) {
                            work.push(*rhs);
                        }
                    }
                    _ => {}
                }
            }
            for v in refs {
                if v < self.air.module_values.len() {
                    out.insert(v);
                }
            }
        };
        collect_for(self.func, &mut all_refs);
        for helper in self.helpers.values() {
            collect_for(helper, &mut all_refs);
        }
        all_refs
    }

    pub(super) fn serialize_const_bytes(
        &self,
        val_id: ValueId,
        ty_id: TypeId,
        buf: &mut [u8],
        offset: usize,
        depth: u32,
    ) -> Result<(), AirError> {
        if depth > 24 {
            return Err(AirError::Lower("constant initializer too deep".to_string()));
        }
        let val = self
            .air
            .module_values
            .get(val_id)
            .ok_or_else(|| AirError::Lower("constant init value out of range".to_string()))?;
        match &val.kind {
            AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => Ok(()),
            AirValueKind::Const(AirConst::Int(n)) => {
                let (sz, _) = self.air.type_layout(ty_id, 0)?;
                let raw = n.to_le_bytes();
                let copy_len = (sz as usize).min(8);
                if offset + copy_len <= buf.len() {
                    buf[offset..offset + copy_len].copy_from_slice(&raw[..copy_len]);
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Float16(bits) | AirConst::BFloat16(bits)) => {
                if offset + 2 <= buf.len() {
                    buf[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Float32(f)) => {
                if offset + 4 <= buf.len() {
                    buf[offset..offset + 4].copy_from_slice(&f.to_le_bytes());
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Float64(f)) => {
                let f32v = *f as f32;
                if offset + 4 <= buf.len() {
                    buf[offset..offset + 4].copy_from_slice(&f32v.to_le_bytes());
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Data(items)) => {
                let (elem_ty, max_len) = match self.air.get_type(ty_id)? {
                    AirType::Array { elem, len } => (*elem, *len as usize),
                    AirType::Vector { elem, len } => (*elem, *len as usize),
                    _ => return Ok(()),
                };
                let (es, _) = self.air.type_layout(elem_ty, 0)?;
                let es_u = es as usize;
                let is_double = matches!(self.air.get_type(elem_ty)?, AirType::Double);
                for (i, &w) in items.iter().take(max_len).enumerate() {
                    let Some(rel) = i.checked_mul(es_u) else {
                        return Err(AirError::Lower("const data offset overflow".to_string()));
                    };
                    let Some(pos) = offset.checked_add(rel) else {
                        return Err(AirError::Lower("const data offset overflow".to_string()));
                    };
                    if is_double {
                        let f32v = f64::from_bits(w) as f32;
                        if let Some(end) = pos.checked_add(4) {
                            if end <= buf.len() {
                                buf[pos..end].copy_from_slice(&f32v.to_le_bytes());
                            }
                        }
                    } else {
                        let raw = w.to_le_bytes();
                        let copy_len = es_u.min(8);
                        if let Some(end) = pos.checked_add(copy_len) {
                            if end <= buf.len() {
                                buf[pos..end].copy_from_slice(&raw[..copy_len]);
                            }
                        }
                    }
                }
                Ok(())
            }
            AirValueKind::Const(AirConst::Aggregate(items)) => match self.air.get_type(ty_id)? {
                AirType::Array { elem, len } => {
                    let (es, _) = self.air.type_layout(*elem, 0)?;
                    let es_u = es as usize;
                    for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                        let rel = i
                            .checked_mul(es_u)
                            .and_then(|r| offset.checked_add(r))
                            .ok_or_else(|| {
                                AirError::Lower("const aggregate offset overflow".to_string())
                            })?;
                        self.serialize_const_bytes(item_id, *elem, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                AirType::Vector { elem, len } => {
                    let (es, _) = self.air.type_layout(*elem, 0)?;
                    let es_u = es as usize;
                    for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                        let rel = i
                            .checked_mul(es_u)
                            .and_then(|r| offset.checked_add(r))
                            .ok_or_else(|| {
                                AirError::Lower("const aggregate offset overflow".to_string())
                            })?;
                        self.serialize_const_bytes(item_id, *elem, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                AirType::Struct { .. } => {
                    let foffs = self.air.struct_field_offsets(ty_id)?;
                    for (&item_id, &(foff, fty)) in items.iter().zip(foffs.iter()) {
                        let rel = offset.checked_add(foff as usize).ok_or_else(|| {
                            AirError::Lower("const struct offset overflow".to_string())
                        })?;
                        self.serialize_const_bytes(item_id, fty, buf, rel, depth + 1)?;
                    }
                    Ok(())
                }
                _ => Ok(()),
            },
            _ => Ok(()),
        }
    }

}
