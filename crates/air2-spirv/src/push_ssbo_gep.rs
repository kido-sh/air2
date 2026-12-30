// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! 32-bit saturating GEP and element-index lowering for Set 0 Push-Descriptor SSBOs.
//!
//! Keeps Push-SSBO index math in 32-bit integer arithmetic (`GLSL_UMIN` / `u32` shift)
//! whenever exact 64-bit signed/unsigned cancellation cannot occur across child GEPs.

use std::collections::{BTreeMap, HashSet};

use air2_core::error::AirError;
use air2_lower::{
    lir_type_layout, LirBlock, LirCastOp, LirConst, LirInst, LirType, LirValId, PushSsboKind,
};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, GLSL_UMIN, OP_ARRAY_LENGTH, OP_EXT_INST, OP_I_ADD, OP_I_MUL, OP_I_SUB,
    OP_LOGICAL_AND, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_S_CONVERT,
    OP_U_CONVERT, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL,
};

/// OOB sentinels whose `idx * stride` stays below 4 GiB and exceeds every valid Push-SSBO range
/// (`VkPhysicalDeviceLimits::maxStorageBufferRange <= UINT32_MAX`).
pub(crate) const OOB_SENTINEL_U32_IDX: u32 = 0x3FFF_FFFF;
pub(crate) const OOB_SENTINEL_16B_IDX: u32 = 0x7FFF_FFFF;
pub(crate) const OOB_SENTINEL_U8_IDX: u32 = 0xFFFF_FFFF;

pub(crate) fn push_ssbo_shift_and_sentinel(kind: PushSsboKind) -> (u64, u32) {
    match kind {
        PushSsboKind::F16 | PushSsboKind::U16 => (1u64, OOB_SENTINEL_16B_IDX),
        PushSsboKind::U8 => (0u64, OOB_SENTINEL_U8_IDX),
        PushSsboKind::U32 | PushSsboKind::ByteInU32 => (2u64, OOB_SENTINEL_U32_IDX),
    }
}

/// Offset representation carried by [`SpvPtrVal::PushSsbo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PushSsboOffset {
    /// Exact 64-bit byte offset (used when child GEPs or PHIs require exact wrap/cancellation).
    BytesU64(Id),
    /// Saturating 32-bit unsigned byte offset (`u32::MAX` denotes OOB/negative).
    SatBytesU32(Id),
    /// Saturating 32-bit element index already scaled by `kind`'s stride and clamped to `<= sentinel`.
    /// Never produced for [`PushSsboKind::ByteInU32`] so sub-word byte lanes remain exact.
    SatElemsU32(Id),
}

/// Pre-scan analysis of pointer values whose downstream uses require exact 64-bit byte offsets.
#[derive(Debug, Default)]
pub(crate) struct PushSsboGepUses {
    /// Values that flow into any child `Gep`, `PhiCopy`, `Call`, `MemCopy`, or `MemSet`.
    /// Signed dynamic GEPs must stay 64-bit for these so a later positive GEP can cancel `< 0`.
    pub(crate) used_in_any_child_gep: HashSet<LirValId>,
    /// Values that flow into a child `Gep` with negative/signed indices, `PhiCopy`, or `Call`.
    /// Unsigned dynamic GEPs must stay 64-bit for these so a later negative GEP can cancel `>= 4 GiB`.
    pub(crate) used_in_neg_child_gep: HashSet<LirValId>,
}

fn const_i64_in_map(consts: &BTreeMap<LirValId, (LirType, LirConst)>, vid: LirValId) -> Option<i64> {
    let (_, c) = consts.get(&vid)?;
    match c {
        LirConst::Int { bits, value } => match *bits {
            8 => Some((*value as i8) as i64),
            16 => Some((*value as i16) as i64),
            32 => Some((*value as i32) as i64),
            _ => Some(*value as i64),
        },
        LirConst::Null => Some(0),
        _ => None,
    }
}

fn collect_ext32_unsigned(blocks: &[LirBlock], zext32: &mut HashSet<LirValId>) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Cast {
                    result,
                    ty: LirType::Int { bits: 64, .. },
                    op: LirCastOp::ZExt,
                    ..
                } => {
                    zext32.insert(*result);
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    collect_ext32_unsigned(then_blocks, zext32);
                    collect_ext32_unsigned(else_blocks, zext32);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        collect_ext32_unsigned(cb, zext32);
                    }
                    collect_ext32_unsigned(default_blocks, zext32);
                }
                LirInst::Loop { body, .. } => {
                    collect_ext32_unsigned(body, zext32);
                }
                _ => {}
            }
        }
    }
}

fn scan_direct_gep_uses(
    blocks: &[LirBlock],
    consts: &BTreeMap<LirValId, (LirType, LirConst)>,
    zext32: &HashSet<LirValId>,
    uses: &mut PushSsboGepUses,
) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Gep { base, indices, .. } => {
                    uses.used_in_any_child_gep.insert(base.val);
                    let maybe_neg = indices.iter().any(|&idx| {
                        if let Some(ci) = const_i64_in_map(consts, idx) {
                            ci < 0
                        } else {
                            !zext32.contains(&idx)
                        }
                    });
                    if maybe_neg {
                        uses.used_in_neg_child_gep.insert(base.val);
                    }
                }
                LirInst::PhiCopy { src, .. } => {
                    uses.used_in_any_child_gep.insert(*src);
                    uses.used_in_neg_child_gep.insert(*src);
                }
                LirInst::Call { args, .. } | LirInst::VftCall { args, .. } => {
                    for &a in args {
                        uses.used_in_any_child_gep.insert(a);
                        uses.used_in_neg_child_gep.insert(a);
                    }
                }
                LirInst::MemCopy { dst, src, .. } => {
                    uses.used_in_any_child_gep.insert(dst.val);
                    uses.used_in_any_child_gep.insert(src.val);
                }
                LirInst::MemSet { dst, .. } => {
                    uses.used_in_any_child_gep.insert(dst.val);
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    scan_direct_gep_uses(then_blocks, consts, zext32, uses);
                    scan_direct_gep_uses(else_blocks, consts, zext32, uses);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        scan_direct_gep_uses(cb, consts, zext32, uses);
                    }
                    scan_direct_gep_uses(default_blocks, consts, zext32, uses);
                }
                LirInst::Loop { body, .. } => {
                    scan_direct_gep_uses(body, consts, zext32, uses);
                }
                _ => {}
            }
        }
    }
}

fn propagate_gep_uses_back(blocks: &[LirBlock], uses: &mut PushSsboGepUses, changed: &mut bool) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Cast {
                    result,
                    op: LirCastOp::BitCast | LirCastOp::AddrSpaceCast,
                    operand,
                    ..
                } => {
                    if uses.used_in_any_child_gep.contains(result)
                        && uses.used_in_any_child_gep.insert(*operand)
                    {
                        *changed = true;
                    }
                    if uses.used_in_neg_child_gep.contains(result)
                        && uses.used_in_neg_child_gep.insert(*operand)
                    {
                        *changed = true;
                    }
                }
                LirInst::Freeze {
                    result,
                    ty: LirType::Ptr { .. },
                    val,
                } => {
                    if uses.used_in_any_child_gep.contains(result)
                        && uses.used_in_any_child_gep.insert(*val)
                    {
                        *changed = true;
                    }
                    if uses.used_in_neg_child_gep.contains(result)
                        && uses.used_in_neg_child_gep.insert(*val)
                    {
                        *changed = true;
                    }
                }
                LirInst::Select {
                    result,
                    ty: LirType::Ptr { .. },
                    true_val,
                    false_val,
                    ..
                } => {
                    if uses.used_in_any_child_gep.contains(result) {
                        if uses.used_in_any_child_gep.insert(*true_val) {
                            *changed = true;
                        }
                        if uses.used_in_any_child_gep.insert(*false_val) {
                            *changed = true;
                        }
                    }
                    if uses.used_in_neg_child_gep.contains(result) {
                        if uses.used_in_neg_child_gep.insert(*true_val) {
                            *changed = true;
                        }
                        if uses.used_in_neg_child_gep.insert(*false_val) {
                            *changed = true;
                        }
                    }
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    propagate_gep_uses_back(then_blocks, uses, changed);
                    propagate_gep_uses_back(else_blocks, uses, changed);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        propagate_gep_uses_back(cb, uses, changed);
                    }
                    propagate_gep_uses_back(default_blocks, uses, changed);
                }
                LirInst::Loop { body, .. } => {
                    propagate_gep_uses_back(body, uses, changed);
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn collect_push_ssbo_gep_uses(
    blocks: &[LirBlock],
    consts: &BTreeMap<LirValId, (LirType, LirConst)>,
) -> PushSsboGepUses {
    let mut zext32 = HashSet::new();
    collect_ext32_unsigned(blocks, &mut zext32);
    let mut uses = PushSsboGepUses::default();
    scan_direct_gep_uses(blocks, consts, &zext32, &mut uses);
    for _ in 0..16 {
        let mut changed = false;
        propagate_gep_uses_back(blocks, &mut uses, &mut changed);
        if !changed {
            break;
        }
    }
    uses
}

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn push_ssbo_offset_to_u64(
        &mut self,
        offset: PushSsboOffset,
        kind: PushSsboKind,
    ) -> Id {
        let ty_u64 = self.b.ty_u64();
        let ty_bool = self.b.ty_bool();
        match offset {
            PushSsboOffset::BytesU64(id) => id,
            PushSsboOffset::SatBytesU32(off32) => {
                if let Some(c) = self.b.lookup_const_u32(off32) {
                    return self
                        .b
                        .const_u64(if c == u32::MAX { u64::MAX } else { u64::from(c) });
                }
                let ext = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, ext, off32]);
                let c_sat32 = self.b.const_u32(u32::MAX);
                let ok = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok, off32, c_sat32]);
                let c_oob64 = self.b.const_u64(u64::MAX);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, out, ok, ext, c_oob64]);
                out
            }
            PushSsboOffset::SatElemsU32(elem32) => {
                let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
                if let Some(e) = self.b.lookup_const_u32(elem32) {
                    return self.b.const_u64(if e >= sentinel {
                        u64::MAX
                    } else {
                        u64::from(e) << shift
                    });
                }
                let ext = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, ext, elem32]);
                let scaled = if shift == 0 {
                    ext
                } else {
                    let c_sh = self.b.const_u64(shift);
                    let s = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[ty_u64, s, ext, c_sh],
                    );
                    s
                };
                let c_sent = self.b.const_u32(sentinel);
                let ok = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN,
                    &[ty_bool, ok, elem32, c_sent],
                );
                let c_oob64 = self.b.const_u64(u64::MAX);
                let out = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u64, out, ok, scaled, c_oob64],
                );
                out
            }
        }
    }

    pub(crate) fn push_ssbo_offset_to_sat_bytes_u32(
        &mut self,
        offset: PushSsboOffset,
        kind: PushSsboKind,
    ) -> Id {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        match offset {
            PushSsboOffset::SatBytesU32(id) => id,
            PushSsboOffset::SatElemsU32(elem32) => {
                let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
                if let Some(e) = self.b.lookup_const_u32(elem32) {
                    return self.b.const_u32(if e >= sentinel {
                        u32::MAX
                    } else {
                        e << (shift as u32)
                    });
                }
                if shift == 0 {
                    return elem32;
                }
                let c_sh = self.b.const_u32(shift as u32);
                let scaled = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, scaled, elem32, c_sh],
                );
                let c_sent = self.b.const_u32(sentinel);
                let ok = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN,
                    &[ty_bool, ok, elem32, c_sent],
                );
                let c_sat = self.b.const_u32(u32::MAX);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, ok, scaled, c_sat]);
                out
            }
            PushSsboOffset::BytesU64(off64) => {
                if let Some(c) = self.b.lookup_const_u64(off64) {
                    return self.b.const_u32(c.min(u64::from(u32::MAX)) as u32);
                }
                let c_max = self.b.const_u64(u64::from(u32::MAX));
                let fits = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, fits, off64, c_max]);
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, off64]);
                let c_sat = self.b.const_u32(u32::MAX);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, fits, off32, c_sat]);
                out
            }
        }
    }

    pub(crate) fn push_ssbo_offset_low_u32(
        &mut self,
        offset: PushSsboOffset,
        kind: PushSsboKind,
    ) -> Id {
        match offset {
            PushSsboOffset::SatBytesU32(id) => id,
            PushSsboOffset::SatElemsU32(elem32) => {
                let (shift, _) = push_ssbo_shift_and_sentinel(kind);
                if shift == 0 {
                    elem32
                } else {
                    let ty_u32 = self.b.ty_u32();
                    let c_sh = self.b.const_u32(shift as u32);
                    let out = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[ty_u32, out, elem32, c_sh],
                    );
                    out
                }
            }
            PushSsboOffset::BytesU64(off64) => {
                let ty_u32 = self.b.ty_u32();
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, off64]);
                u
            }
        }
    }

    pub(crate) fn emit_push_ssbo_offset_select(
        &mut self,
        cond: Id,
        kind: PushSsboKind,
        ot: PushSsboOffset,
        of: PushSsboOffset,
    ) -> PushSsboOffset {
        let ty_u32 = self.b.ty_u32();
        let ty_u64 = self.b.ty_u64();
        match (ot, of) {
            (PushSsboOffset::SatElemsU32(a), PushSsboOffset::SatElemsU32(b)) => {
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, cond, a, b]);
                PushSsboOffset::SatElemsU32(out)
            }
            (PushSsboOffset::SatBytesU32(a), PushSsboOffset::SatBytesU32(b)) => {
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, cond, a, b]);
                PushSsboOffset::SatBytesU32(out)
            }
            (
                PushSsboOffset::SatElemsU32(_) | PushSsboOffset::SatBytesU32(_),
                PushSsboOffset::SatElemsU32(_) | PushSsboOffset::SatBytesU32(_),
            ) => {
                let a = self.push_ssbo_offset_to_sat_bytes_u32(ot, kind);
                let b = self.push_ssbo_offset_to_sat_bytes_u32(of, kind);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, cond, a, b]);
                PushSsboOffset::SatBytesU32(out)
            }
            _ => {
                let a = self.push_ssbo_offset_to_u64(ot, kind);
                let b = self.push_ssbo_offset_to_u64(of, kind);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, out, cond, a, b]);
                PushSsboOffset::BytesU64(out)
            }
        }
    }

    fn emit_umin_u32(&mut self, a: Id, b_const: u32) -> Id {
        if let Some(ca) = self.b.lookup_const_u32(a) {
            return self.b.const_u32(ca.min(b_const));
        }
        let ty_u32 = self.b.ty_u32();
        let cb = self.b.const_u32(b_const);
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[ty_u32, out, self.b.glsl_ext_id, GLSL_UMIN, a, cb],
        );
        out
    }

    fn emit_push_ssbo_sat_add_elems(&mut self, elem32: Id, delta: u32, sentinel: u32) -> Id {
        if delta == 0 {
            return elem32;
        }
        let Some(max_base) = sentinel.checked_sub(delta) else {
            return self.b.const_u32(sentinel);
        };
        if let Some(e) = self.b.lookup_const_u32(elem32) {
            return self
                .b
                .const_u32(if e <= max_base { e + delta } else { sentinel });
        }
        let clamped = self.emit_umin_u32(elem32, max_base);
        let ty_u32 = self.b.ty_u32();
        let c_d = self.b.const_u32(delta);
        let sum = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, clamped, c_d]);
        sum
    }

    /// 32-bit saturating GEP for [`SpvPtrVal::PushSsbo`].
    ///
    /// Emits single-instruction `GLSL_UMIN` element clamping when indexing at native element stride
    /// from zero base, or saturating 32-bit byte arithmetic when downstream uses cannot cancel
    /// overflow/negatives.
    pub(crate) fn try_emit_push_ssbo_gep(
        &mut self,
        result_vid: LirValId,
        ptr: &SpvPtrVal,
        source_elem_ty: &LirType,
        source_elem_size: u32,
        indices: &[LirValId],
    ) -> Result<Option<SpvPtrVal>, AirError> {
        let SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            kind,
            offset: base_offset,
        } = *ptr
        else {
            return Ok(None);
        };

        let mut const_acc: i64 = 0;
        let mut dyn_terms: Vec<(LirValId, bool, u32)> = Vec::new();
        let mut cur_ty = source_elem_ty.clone();

        for (pos, &idx_val) in indices.iter().enumerate() {
            if pos == 0 {
                let stride = source_elem_size;
                if stride == 0 {
                    continue;
                }
                if let Some(ci) = self.const_i64_val(idx_val) {
                    let Some(term) = ci.checked_mul(i64::from(stride)) else {
                        return Ok(None);
                    };
                    let Some(next) = const_acc.checked_add(term) else {
                        return Ok(None);
                    };
                    const_acc = next;
                    continue;
                }
                let Some((src_vid, is_signed)) = self.resolve_gep_idx_u32(idx_val) else {
                    return Ok(None);
                };
                dyn_terms.push((src_vid, is_signed, stride));
            } else {
                match cur_ty.clone() {
                    LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                        let (stride, _) = lir_type_layout(&elem);
                        if stride != 0 {
                            if let Some(ci) = self.const_i64_val(idx_val) {
                                let Some(term) = ci.checked_mul(i64::from(stride)) else {
                                    return Ok(None);
                                };
                                let Some(next) = const_acc.checked_add(term) else {
                                    return Ok(None);
                                };
                                const_acc = next;
                            } else {
                                let Some((src_vid, is_signed)) = self.resolve_gep_idx_u32(idx_val)
                                else {
                                    return Ok(None);
                                };
                                dyn_terms.push((src_vid, is_signed, stride));
                            }
                        }
                        cur_ty = elem.as_ref().clone();
                    }
                    LirType::Struct { fields, packed } => {
                        let fi = self.const_u32_val(idx_val).unwrap_or(0) as usize;
                        if let Some(target_fty) = fields.get(fi) {
                            let foff = self.cached_struct_field_offset(&fields, packed, fi);
                            let Some(next) = const_acc.checked_add(i64::from(foff)) else {
                                return Ok(None);
                            };
                            const_acc = next;
                            cur_ty = target_fty.clone();
                        }
                    }
                    _ => {}
                }
            }
        }

        if const_acc < 0 || const_acc > i64::from(u32::MAX) {
            return Ok(None);
        }

        let has_signed = dyn_terms.iter().any(|&(_, is_signed, _)| is_signed);
        if has_signed {
            if self
                .push_ssbo_gep_uses
                .used_in_any_child_gep
                .contains(&result_vid)
            {
                return Ok(None);
            }
        } else if self
            .push_ssbo_gep_uses
            .used_in_neg_child_gep
            .contains(&result_vid)
        {
            return Ok(None);
        }

        let base_is_zero = match base_offset {
            PushSsboOffset::BytesU64(id) => self.b.lookup_const_u64(id) == Some(0),
            PushSsboOffset::SatBytesU32(id) | PushSsboOffset::SatElemsU32(id) => {
                self.b.lookup_const_u32(id) == Some(0)
            }
        };

        // Signed dynamic indices can only stay 32-bit saturating when no positive offset can
        // cancel a negative index (base == 0, const_acc == 0, single dynamic term).
        if has_signed && !(base_is_zero && const_acc == 0 && dyn_terms.len() == 1) {
            return Ok(None);
        }

        let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
        let elem_stride = 1u32 << (shift as u32);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();

        // Fast path 1: pure positive constant offset on an existing SatElemsU32.
        if dyn_terms.is_empty() && kind != PushSsboKind::ByteInU32 {
            if let PushSsboOffset::SatElemsU32(base_e) = base_offset {
                let c_u32 = const_acc as u32;
                if c_u32.is_multiple_of(elem_stride) {
                    let next = self.emit_push_ssbo_sat_add_elems(base_e, c_u32 / elem_stride, sentinel);
                    return Ok(Some(SpvPtrVal::PushSsbo {
                        var_id,
                        read_only,
                        kind,
                        offset: PushSsboOffset::SatElemsU32(next),
                    }));
                }
            }
        }

        // Fast path 2: zero base, zero const offset, single 32-bit dynamic index at a multiple
        // of native element stride on U32/F16/U16/U8 Push-SSBOs -> SatElemsU32 (1 umin for k=1!).
        if base_is_zero
            && const_acc == 0
            && dyn_terms.len() == 1
            && kind != PushSsboKind::ByteInU32
        {
            let (src_vid, is_signed, stride) = dyn_terms[0];
            if stride.is_multiple_of(elem_stride) {
                let k = stride / elem_stride;
                let idx32 = self.eval_gep_idx_u32(src_vid, is_signed)?;
                let elem_idx = if k == 1 {
                    if kind == PushSsboKind::U8 {
                        if !is_signed {
                            idx32
                        } else {
                            let c_sign = self.b.const_u32(0x8000_0000);
                            let ok = self.b.alloc_id();
                            push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok, idx32, c_sign]);
                            let c_sent = self.b.const_u32(sentinel);
                            let out = self.b.alloc_id();
                            push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, ok, idx32, c_sent]);
                            out
                        }
                    } else {
                        // sentinel is 0x3FFF_FFFF (U32) or 0x7FFF_FFFF (F16/U16), both < 0x8000_0000,
                        // so umin(idx32, sentinel) clamps BOTH negative i32 and >= sentinel to sentinel.
                        self.emit_umin_u32(idx32, sentinel)
                    }
                } else {
                    let max_i = (sentinel - 1) / k;
                    let scaled = if k.is_power_of_two() {
                        let sh = self.b.const_u32(k.trailing_zeros());
                        let p = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_SHIFT_LEFT_LOGICAL,
                            &[ty_u32, p, idx32, sh],
                        );
                        p
                    } else {
                        let ck = self.b.const_u32(k);
                        let p = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_MUL, &[ty_u32, p, idx32, ck]);
                        p
                    };
                    let c_lim = self.b.const_u32(max_i + 1);
                    let ok = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok, idx32, c_lim]);
                    let c_sent = self.b.const_u32(sentinel);
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, ok, scaled, c_sent]);
                    out
                };
                return Ok(Some(SpvPtrVal::PushSsbo {
                    var_id,
                    read_only,
                    kind,
                    offset: PushSsboOffset::SatElemsU32(elem_idx),
                }));
            }
        }

        // General 32-bit saturating byte GEP (covers ByteInU32, multi-term unsigned, struct fields).
        let base_u32 = match base_offset {
            PushSsboOffset::SatBytesU32(id) => id,
            PushSsboOffset::SatElemsU32(_) => {
                self.push_ssbo_offset_to_sat_bytes_u32(base_offset, kind)
            }
            PushSsboOffset::BytesU64(id) => {
                if let Some(c) = self.b.lookup_const_u64(id) {
                    self.b.const_u32(c.min(u64::from(u32::MAX)) as u32)
                } else {
                    return Ok(None);
                }
            }
        };

        let c_sat = self.b.const_u32(u32::MAX);
        let mut acc = base_u32;
        for (src_vid, is_signed, stride) in dyn_terms {
            let idx32 = self.eval_gep_idx_u32(src_vid, is_signed)?;
            let max_idx = if is_signed {
                (u32::MAX / stride).min(i32::MAX as u32)
            } else {
                u32::MAX / stride
            };
            let scaled = if stride == 1 {
                idx32
            } else if stride.is_power_of_two() {
                let sh = self.b.const_u32(stride.trailing_zeros());
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, p, idx32, sh],
                );
                p
            } else {
                let cs = self.b.const_u32(stride);
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u32, p, idx32, cs]);
                p
            };
            let safe_term = if !is_signed && stride == 1 {
                scaled
            } else {
                let ok_mul = self.b.alloc_id();
                let c_lim = self.b.const_u32(max_idx + 1);
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN,
                    &[ty_bool, ok_mul, idx32, c_lim],
                );
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, ok_mul, scaled, c_sat]);
                out
            };
            acc = self.emit_sat_add_u32_u32(acc, safe_term);
        }
        if const_acc > 0 {
            let c_off = self.b.const_u32(const_acc as u32);
            acc = self.emit_sat_add_u32_u32(acc, c_off);
        }
        Ok(Some(SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            kind,
            offset: PushSsboOffset::SatBytesU32(acc),
        }))
    }

    fn eval_gep_idx_u32(&mut self, src_vid: LirValId, is_signed: bool) -> Result<Id, AirError> {
        let raw = self.eval_val(src_vid)?;
        let src_ty = self.type_of_val(src_vid);
        let ty_u32 = self.b.ty_u32();
        match src_ty {
            LirType::Int { bits: 32, .. } => Ok(raw),
            LirType::Int { bits: 8 | 16, .. } => {
                let cv = self.b.alloc_id();
                let op = if is_signed { OP_S_CONVERT } else { OP_U_CONVERT };
                push_inst(&mut self.body, op, &[ty_u32, cv, raw]);
                Ok(cv)
            }
            _ => Ok(self.b.const_u32(0)),
        }
    }

    /// Compute a branchless, wrap-safe element index (`u32`) into a Push-SSBO runtime array.
    pub(crate) fn emit_push_ssbo_elem_idx(
        &mut self,
        offset: PushSsboOffset,
        kind: PushSsboKind,
        extra_elems: u32,
    ) -> Id {
        let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
        let Some(max_base_idx) = sentinel.checked_sub(extra_elems).map(u64::from) else {
            return self.b.const_u32(sentinel);
        };
        let ty_u32 = self.b.ty_u32();
        match offset {
            PushSsboOffset::SatElemsU32(e) => {
                self.emit_push_ssbo_sat_add_elems(e, extra_elems, sentinel)
            }
            PushSsboOffset::SatBytesU32(off32) => {
                let base32 = if let Some(c) = self.b.lookup_const_u32(off32) {
                    self.b.const_u32(c >> (shift as u32))
                } else if shift == 0 {
                    off32
                } else {
                    let c_sh = self.b.const_u32(shift as u32);
                    let s = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u32, s, off32, c_sh],
                    );
                    s
                };
                self.emit_push_ssbo_sat_add_elems(base32, extra_elems, sentinel)
            }
            PushSsboOffset::BytesU64(offset_u64) => {
                if let Some(off) = self.b.lookup_const_u64(offset_u64) {
                    let base_idx = off >> shift;
                    if base_idx <= max_base_idx {
                        return self.b.const_u32((base_idx as u32) + extra_elems);
                    }
                    return self.b.const_u32(sentinel);
                }
                let ty_u64 = self.b.ty_u64();
                let ty_bool = self.b.ty_bool();
                let idx64 = if shift == 0 {
                    offset_u64
                } else {
                    let c_shift = self.b.const_u64(shift);
                    let shifted = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u64, shifted, offset_u64, c_shift],
                    );
                    shifted
                };
                let c_max = self.b.const_u64(max_base_idx);
                let fits = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN_EQUAL,
                    &[ty_bool, fits, idx64, c_max],
                );
                let base32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, base32, idx64]);
                let idx32 = if extra_elems == 0 {
                    base32
                } else {
                    let c_extra = self.b.const_u32(extra_elems);
                    let sum = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, base32, c_extra]);
                    sum
                };
                let c_oob = self.b.const_u32(sentinel);
                let safe_idx = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, safe_idx, fits, idx32, c_oob],
                );
                safe_idx
            }
        }
    }

    /// Compute `(fits_opt, safe_base_idx32)` once for a contiguous `count`-element Push-SSBO load.
    pub(crate) fn emit_push_ssbo_vec_load_base(
        &mut self,
        offset: PushSsboOffset,
        kind: PushSsboKind,
        count: u32,
    ) -> (Option<Id>, Id) {
        let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
        let Some(max_base_idx32) = sentinel.checked_sub(count.saturating_sub(1)) else {
            return (Some(self.b.const_bool(false)), self.b.const_u32(0));
        };
        let fallback_base = sentinel.saturating_sub(count);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        match offset {
            PushSsboOffset::SatElemsU32(_) | PushSsboOffset::SatBytesU32(_) => {
                let base32 = self.emit_push_ssbo_elem_idx(offset, kind, 0);
                if let Some(b) = self.b.lookup_const_u32(base32) {
                    if b <= max_base_idx32 {
                        return (None, self.b.const_u32(b));
                    }
                    return (
                        Some(self.b.const_bool(false)),
                        self.b.const_u32(fallback_base),
                    );
                }
                let c_max = self.b.const_u32(max_base_idx32);
                let fits = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN_EQUAL,
                    &[ty_bool, fits, base32, c_max],
                );
                let c_oob = self.b.const_u32(fallback_base);
                let safe_base = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, safe_base, fits, base32, c_oob],
                );
                (Some(fits), safe_base)
            }
            PushSsboOffset::BytesU64(offset_u64) => {
                let max_base_idx = u64::from(max_base_idx32);
                if let Some(off) = self.b.lookup_const_u64(offset_u64) {
                    let base_idx = off >> shift;
                    if base_idx <= max_base_idx {
                        return (None, self.b.const_u32(base_idx as u32));
                    }
                    return (
                        Some(self.b.const_bool(false)),
                        self.b.const_u32(fallback_base),
                    );
                }
                let ty_u64 = self.b.ty_u64();
                let idx64 = if shift == 0 {
                    offset_u64
                } else {
                    let c_shift = self.b.const_u64(shift);
                    let shifted = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u64, shifted, offset_u64, c_shift],
                    );
                    shifted
                };
                let c_max = self.b.const_u64(max_base_idx);
                let fits = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_U_LESS_THAN_EQUAL,
                    &[ty_bool, fits, idx64, c_max],
                );
                let idx32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, idx32, idx64]);
                let c_oob = self.b.const_u32(fallback_base);
                let safe_base = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, safe_base, fits, idx32, c_oob],
                );
                (Some(fits), safe_base)
            }
        }
    }

    /// Compute `(in_bounds, base_idx32)` for multi-element Push-SSBO stores (`elem_count >= 2`).
    pub(crate) fn emit_push_ssbo_span_check(
        &mut self,
        var_id: Id,
        kind: PushSsboKind,
        offset: PushSsboOffset,
        elem_count: u64,
    ) -> (Id, Id) {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        if matches!(
            offset,
            PushSsboOffset::SatElemsU32(_) | PushSsboOffset::SatBytesU32(_)
        ) && elem_count >= 2
            && elem_count <= u64::from(u32::MAX)
        {
            let base_idx32 = self.emit_push_ssbo_elem_idx(offset, kind, 0);
            let arr_len32 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_ARRAY_LENGTH,
                &[ty_u32, arr_len32, var_id, 0],
            );
            let c_cnt = self.b.const_u32(elem_count as u32);
            let ok_len = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_U_LESS_THAN_EQUAL,
                &[ty_bool, ok_len, c_cnt, arr_len32],
            );
            let max_idx = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_SUB, &[ty_u32, max_idx, arr_len32, c_cnt]);
            let ok_idx = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_U_LESS_THAN_EQUAL,
                &[ty_bool, ok_idx, base_idx32, max_idx],
            );
            let both = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_LOGICAL_AND,
                &[ty_bool, both, ok_len, ok_idx],
            );
            return (both, base_idx32);
        }

        let offset_u64 = self.push_ssbo_offset_to_u64(offset, kind);
        let ty_u64 = self.b.ty_u64();
        let (shift, _) = push_ssbo_shift_and_sentinel(kind);
        let (elem_idx64, base_idx32) = if let Some(off) = self.b.lookup_const_u64(offset_u64) {
            let e64 = off >> shift;
            (self.b.const_u64(e64), self.b.const_u32(e64 as u32))
        } else {
            let c_shift = self.b.const_u64(shift);
            let e64 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u64, e64, offset_u64, c_shift],
            );
            let e32 = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, e32, e64]);
            (e64, e32)
        };
        let arr_len32 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ARRAY_LENGTH,
            &[ty_u32, arr_len32, var_id, 0],
        );
        let arr_len64 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_CONVERT,
            &[ty_u64, arr_len64, arr_len32],
        );
        let c_cnt = self.b.const_u64(elem_count);
        let ok_len = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_len, c_cnt, arr_len64],
        );
        let max_idx = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_I_SUB,
            &[ty_u64, max_idx, arr_len64, c_cnt],
        );
        let ok_idx = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_idx, elem_idx64, max_idx],
        );
        let both = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, both, ok_len, ok_idx],
        );
        (both, base_idx32)
    }
}
