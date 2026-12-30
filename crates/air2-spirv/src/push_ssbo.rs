// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Set 0 Push-Descriptor SSBO fast-path emitter gated on `VK_EXT_robustness2`
//! (`robustBufferAccess2`). Eliminates per-access 64-bit BDA software bounds branches
//! for provably single-root, non-escaping buffers within `maxStorageBufferRange`.

use air2_core::air_ir::AtomicRmwOp;
use air2_core::error::AirError;
use air2_lower::{lir_type_layout, LirType, StorageElemKind};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, SpvBuilder, CAP_STORAGE_BUFFER_16BIT, DEC_BINDING, DEC_BLOCK,
    DEC_DESCRIPTOR_SET, DEC_NON_WRITABLE, DEC_OFFSET, MEM_SEM_ACQUIRE, MEM_SEM_ACQUIRE_RELEASE,
    MEM_SEM_RELEASE, MEM_SEM_UNIFORM_MEM, OP_ACCESS_CHAIN, OP_ARRAY_LENGTH,
    OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_LOAD, OP_ATOMIC_STORE, OP_BITCAST, OP_BITWISE_OR,
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_I_ADD,
    OP_I_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_SELECT, OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_U_CONVERT, OP_U_LESS_THAN_EQUAL,
    SCOPE_DEVICE, SC_STORAGE_BUFFER,
};

/// OOB sentinels whose `idx * stride` stays below 4 GiB and exceeds every valid Push-SSBO range
/// (`VkPhysicalDeviceLimits::maxStorageBufferRange <= UINT32_MAX`).
const OOB_SENTINEL_U32_IDX: u32 = 0x3FFF_FFFF;
const OOB_SENTINEL_F16_IDX: u32 = 0x7FFF_FFFF;

/// Declare a Set 0 `StorageBuffer` runtime-array variable for a `PUSH_SSBO` slot.
pub(crate) fn declare_push_ssbo_var(
    b: &mut SpvBuilder,
    set: u32,
    binding: u32,
    read_only: bool,
    elem_kind: StorageElemKind,
) -> Id {
    let (elem_ty, stride) = match elem_kind {
        StorageElemKind::F16 => {
            b.add_capability(CAP_STORAGE_BUFFER_16BIT);
            (b.ty_f16(), 2u32)
        }
        _ => (b.ty_u32(), 4u32),
    };
    let rta_ty = b.ty_runtime_array(elem_ty, stride);
    let st_ty = b.ty_struct_unique(&[rta_ty]);
    b.decorate(st_ty, DEC_BLOCK, &[]);
    b.member_decorate(st_ty, 0, DEC_OFFSET, &[0]);
    if read_only {
        b.member_decorate(st_ty, 0, DEC_NON_WRITABLE, &[]);
    }
    b.name(st_ty, &format!("PushSsboBlock_{binding}"));
    let ptr_ty = b.ty_ptr(SC_STORAGE_BUFFER, st_ty);
    let var_id = b.global_var(ptr_ty, SC_STORAGE_BUFFER, None);
    b.decorate(var_id, DEC_DESCRIPTOR_SET, &[set]);
    b.decorate(var_id, DEC_BINDING, &[binding]);
    b.name(var_id, &format!("push_ssbo_{binding}"));
    var_id
}

impl<'a> FuncEmitCtx<'a> {
    /// Compute a branchless, wrap-safe element index (`u32`) into a Push-SSBO runtime array.
    /// Rejects negative signed GEP offsets and >= 4 GiB byte offsets before 32-bit element
    /// indexing so `idx * stride` in Mesa NIR cannot wrap back to offset 0.
    fn emit_push_ssbo_elem_idx(
        &mut self,
        offset_u64: Id,
        elem_kind: StorageElemKind,
        extra_elems: u32,
    ) -> Id {
        let (shift, sentinel) = match elem_kind {
            StorageElemKind::F16 => (1u64, OOB_SENTINEL_F16_IDX),
            _ => (2u64, OOB_SENTINEL_U32_IDX),
        };
        let Some(max_base_idx) = sentinel.checked_sub(extra_elems).map(u64::from) else {
            return self.b.const_u32(sentinel);
        };
        if let Some(off) = self.b.lookup_const_u64(offset_u64) {
            let base_idx = off >> shift;
            if base_idx <= max_base_idx {
                return self.b.const_u32((base_idx as u32) + extra_elems);
            }
            return self.b.const_u32(sentinel);
        }
        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_shift = self.b.const_u64(shift);
        let idx64 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u64, idx64, offset_u64, c_shift],
        );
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

    /// Compute `(fits_opt, safe_base_idx32)` once for a contiguous `count`-element Push-SSBO load.
    /// Contiguous `safe_base + 0..count-1` access chains allow Mesa NIR to vectorize loads into
    /// wide 64-bit/128-bit global loads while staying safe under `robustBufferAccess2`.
    fn emit_push_ssbo_vec_load_base(
        &mut self,
        offset_u64: Id,
        elem_kind: StorageElemKind,
        count: u32,
    ) -> (Option<Id>, Id) {
        let (shift, sentinel) = match elem_kind {
            StorageElemKind::F16 => (1u64, OOB_SENTINEL_F16_IDX),
            _ => (2u64, OOB_SENTINEL_U32_IDX),
        };
        let Some(max_base_idx) = sentinel.checked_sub(count.saturating_sub(1)).map(u64::from)
        else {
            return (Some(self.b.const_bool(false)), self.b.const_u32(0));
        };
        let fallback_base = sentinel.saturating_sub(count);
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
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_shift = self.b.const_u64(shift);
        let idx64 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u64, idx64, offset_u64, c_shift],
        );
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

    fn emit_push_ssbo_ptr_indexed(
        &mut self,
        var_id: Id,
        elem_kind: StorageElemKind,
        base_idx32: Id,
        lane_off: u32,
    ) -> (Id, Id) {
        let elem_ty = match elem_kind {
            StorageElemKind::F16 => self.b.ty_f16(),
            _ => self.b.ty_u32(),
        };
        let ty_u32 = self.b.ty_u32();
        let ptr_ty = self.b.ty_ptr(SC_STORAGE_BUFFER, elem_ty);
        let c0 = self.b.const_u32(0);
        let idx = if lane_off == 0 {
            base_idx32
        } else if let Some(base) = self.b.lookup_const_u32(base_idx32) {
            self.b.const_u32(base.wrapping_add(lane_off))
        } else {
            let c_off = self.b.const_u32(lane_off);
            let s = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_ADD, &[ty_u32, s, base_idx32, c_off]);
            s
        };
        let ptr = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_ty, ptr, var_id, c0, idx],
        );
        (ptr, elem_ty)
    }

    fn emit_push_ssbo_ptr(
        &mut self,
        var_id: Id,
        elem_kind: StorageElemKind,
        offset_u64: Id,
        extra_elems: u32,
    ) -> (Id, Id) {
        let idx = self.emit_push_ssbo_elem_idx(offset_u64, elem_kind, extra_elems);
        self.emit_push_ssbo_ptr_indexed(var_id, elem_kind, idx, 0)
    }

    fn select_or_zero(&mut self, fits: Option<Id>, ty: Id, val: Id) -> Id {
        if let Some(cond) = fits {
            let zero = self.b.const_null(ty);
            let guarded = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECT, &[ty, guarded, cond, val, zero]);
            guarded
        } else {
            val
        }
    }

    /// Emit a hardware-bounds-checked load from a Set 0 Push-Descriptor SSBO.
    pub(crate) fn emit_push_ssbo_load(
        &mut self,
        var_id: Id,
        elem_kind: StorageElemKind,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
        atomic: bool,
    ) -> Result<Id, AirError> {
        if atomic {
            let (byte_size, _) = lir_type_layout(ty);
            if byte_size != 4 || elem_kind == StorageElemKind::F16 {
                return Err(AirError::Unsupported(format!(
                    "unsupported Push-SSBO atomic load width {byte_size}B"
                )));
            }
            let (ptr, ty_u32) = self.emit_push_ssbo_ptr(var_id, elem_kind, offset_u64, 0);
            let c_scope = self.b.const_u32(SCOPE_DEVICE);
            let c_sem = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
            let raw = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_ATOMIC_LOAD,
                &[ty_u32, raw, ptr, c_scope, c_sem],
            );
            return self.bitcast_from_u32(ty, spv_ty, raw);
        }

        match elem_kind {
            StorageElemKind::F16 => self.emit_push_ssbo_f16_load(var_id, offset_u64, ty, spv_ty),
            _ => self.emit_push_ssbo_u32_load(var_id, offset_u64, ty, spv_ty),
        }
    }

    fn emit_push_ssbo_f16_load(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::F16 => {
                let (ptr, ty_f16) =
                    self.emit_push_ssbo_ptr(var_id, StorageElemKind::F16, offset_u64, 0);
                let v = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_f16, v, ptr]);
                Ok(v)
            }
            LirType::Vec { elem, len } if matches!(elem.as_ref(), LirType::F16) => {
                let (fits_opt, safe_base) = self.emit_push_ssbo_vec_load_base(
                    offset_u64,
                    StorageElemKind::F16,
                    u32::from(*len),
                );
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..u32::from(*len) {
                    let (ptr, ty_f16) =
                        self.emit_push_ssbo_ptr_indexed(var_id, StorageElemKind::F16, safe_base, i);
                    let v = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_f16, v, ptr]);
                    lanes.push(v);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(self.select_or_zero(fits_opt, spv_ty, out))
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported F16 Push-SSBO load type {ty:?}"
            ))),
        }
    }

    fn emit_push_ssbo_u32_load(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::Int { bits: 32, .. } | LirType::F32 => {
                let (ptr, ty_u32) =
                    self.emit_push_ssbo_ptr(var_id, StorageElemKind::U32, offset_u64, 0);
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, ptr]);
                self.bitcast_from_u32(ty, spv_ty, w)
            }
            LirType::Int { bits: 64, .. } | LirType::F64 => {
                let (fits_opt, safe_base) =
                    self.emit_push_ssbo_vec_load_base(offset_u64, StorageElemKind::U32, 2);
                let (p0, ty_u32) =
                    self.emit_push_ssbo_ptr_indexed(var_id, StorageElemKind::U32, safe_base, 0);
                let (p1, _) =
                    self.emit_push_ssbo_ptr_indexed(var_id, StorageElemKind::U32, safe_base, 1);
                let lo = self.b.alloc_id();
                let hi = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, lo, p0]);
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, hi, p1]);
                let ty_u64 = self.b.ty_u64();
                let lo64 = self.b.alloc_id();
                let hi64 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, lo64, lo]);
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, hi64, hi]);
                let c32 = self.b.const_u64(32);
                let sh = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u64, sh, hi64, c32],
                );
                let combined = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u64, combined, lo64, sh]);
                let raw_val = if matches!(ty, LirType::F64) {
                    let f = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[spv_ty, f, combined]);
                    f
                } else {
                    combined
                };
                Ok(self.select_or_zero(fits_opt, spv_ty, raw_val))
            }
            LirType::Vec { elem, len } => {
                if matches!(elem.as_ref(), LirType::Int { bits: 32, .. } | LirType::F32) {
                    let (fits_opt, safe_base) = self.emit_push_ssbo_vec_load_base(
                        offset_u64,
                        StorageElemKind::U32,
                        u32::from(*len),
                    );
                    let elem_spv = self.lower_type(elem)?;
                    let mut lanes = Vec::with_capacity(*len as usize);
                    for i in 0..u32::from(*len) {
                        let (ptr, ty_u32) = self.emit_push_ssbo_ptr_indexed(
                            var_id,
                            StorageElemKind::U32,
                            safe_base,
                            i,
                        );
                        let w = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, ptr]);
                        lanes.push(self.bitcast_from_u32(elem, elem_spv, w)?);
                    }
                    let out = self.b.alloc_id();
                    let mut ops = vec![spv_ty, out];
                    ops.extend(lanes);
                    push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                    return Ok(self.select_or_zero(fits_opt, spv_ty, out));
                }
                let (es, _) = lir_type_layout(elem);
                let elem_spv = self.lower_type(elem)?;
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..u32::from(*len) {
                    let off_i = self.emit_add_u64_const(offset_u64, u64::from(i * es));
                    lanes.push(self.emit_push_ssbo_u32_load(var_id, off_i, elem, elem_spv)?);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            LirType::Array { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let elem_spv = self.lower_type(elem)?;
                let mut elems = Vec::with_capacity(*len as usize);
                for i in 0..*len {
                    let off_i = self.emit_add_u64_const(offset_u64, u64::from(i) * u64::from(es));
                    elems.push(self.emit_push_ssbo_u32_load(var_id, off_i, elem, elem_spv)?);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(elems);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            LirType::Struct { fields, packed } => {
                let mut fvals = Vec::with_capacity(fields.len());
                let mut off = 0u32;
                for fty in fields.iter() {
                    let (fsz, fal) = lir_type_layout(fty);
                    if !*packed && fal > 1 {
                        let rem = off % fal;
                        if rem != 0 {
                            off += fal - rem;
                        }
                    }
                    let fspv = self.lower_type(fty)?;
                    let off_i = self.emit_add_u64_const(offset_u64, u64::from(off));
                    fvals.push(self.emit_push_ssbo_u32_load(var_id, off_i, fty, fspv)?);
                    off += fsz;
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(fvals);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported U32 Push-SSBO load type {ty:?}"
            ))),
        }
    }

    /// Emit a hardware-bounds-checked store to a Set 0 Push-Descriptor SSBO.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_push_ssbo_store(
        &mut self,
        var_id: Id,
        read_only: bool,
        elem_kind: StorageElemKind,
        offset_u64: Id,
        ty: &LirType,
        val: Id,
        atomic: bool,
    ) -> Result<(), AirError> {
        if read_only {
            return Ok(());
        }
        if atomic {
            let (byte_size, _) = lir_type_layout(ty);
            if byte_size != 4 || elem_kind == StorageElemKind::F16 {
                return Err(AirError::Unsupported(format!(
                    "unsupported Push-SSBO atomic store width {byte_size}B"
                )));
            }
            let u32_val = self.bitcast_to_u32(ty, val)?;
            let (ptr, _) = self.emit_push_ssbo_ptr(var_id, elem_kind, offset_u64, 0);
            let c_scope = self.b.const_u32(SCOPE_DEVICE);
            let c_sem = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_UNIFORM_MEM);
            push_inst(
                &mut self.body,
                OP_ATOMIC_STORE,
                &[ptr, c_scope, c_sem, u32_val],
            );
            return Ok(());
        }

        // Guard multi-element stores (u64/f64/vectors/aggregates) upfront via OpArrayLength
        // so straddling stores never partially commit across the descriptor boundary.
        let (byte_size, _) = lir_type_layout(ty);
        let elem_stride: u32 = if elem_kind == StorageElemKind::F16 {
            2
        } else {
            4
        };
        let elem_count = byte_size.div_ceil(elem_stride);
        if elem_count > 1 {
            let (in_bounds, base_idx32) = self.emit_push_ssbo_span_check(
                var_id,
                elem_kind,
                offset_u64,
                u64::from(elem_count),
            );
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[in_bounds, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            match elem_kind {
                StorageElemKind::F16 => {
                    self.emit_push_ssbo_f16_store_indexed(var_id, base_idx32, 0, ty, val)?
                }
                _ => self.emit_push_ssbo_u32_store_indexed(var_id, base_idx32, 0, ty, val)?,
            }
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            return Ok(());
        }

        let idx32 = self.emit_push_ssbo_elem_idx(offset_u64, elem_kind, 0);
        match elem_kind {
            StorageElemKind::F16 => {
                self.emit_push_ssbo_f16_store_indexed(var_id, idx32, 0, ty, val)
            }
            _ => self.emit_push_ssbo_u32_store_indexed(var_id, idx32, 0, ty, val),
        }
    }

    fn emit_push_ssbo_span_check(
        &mut self,
        var_id: Id,
        elem_kind: StorageElemKind,
        offset_u64: Id,
        elem_count: u64,
    ) -> (Id, Id) {
        let ty_u32 = self.b.ty_u32();
        let ty_u64 = self.b.ty_u64();
        let ty_bool = self.b.ty_bool();
        let shift = if elem_kind == StorageElemKind::F16 {
            1u64
        } else {
            2u64
        };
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

    fn emit_push_ssbo_f16_store_indexed(
        &mut self,
        var_id: Id,
        base_idx32: Id,
        elem_off: u32,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        match ty {
            LirType::F16 => {
                let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    StorageElemKind::F16,
                    base_idx32,
                    elem_off,
                );
                push_inst(&mut self.body, OP_STORE, &[ptr, val]);
                Ok(())
            }
            LirType::Vec { elem, len } if matches!(elem.as_ref(), LirType::F16) => {
                let ty_f16 = self.b.ty_f16();
                for i in 0..u32::from(*len) {
                    let lane = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_f16, lane, val, i],
                    );
                    let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        StorageElemKind::F16,
                        base_idx32,
                        elem_off + i,
                    );
                    push_inst(&mut self.body, OP_STORE, &[ptr, lane]);
                }
                Ok(())
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported F16 Push-SSBO store type {ty:?}"
            ))),
        }
    }

    fn emit_push_ssbo_u32_store_indexed(
        &mut self,
        var_id: Id,
        base_idx32: Id,
        word_off: u32,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        match ty {
            LirType::Int { bits: 32, .. } | LirType::F32 => {
                let w = self.bitcast_to_u32(ty, val)?;
                let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    StorageElemKind::U32,
                    base_idx32,
                    word_off,
                );
                push_inst(&mut self.body, OP_STORE, &[ptr, w]);
                Ok(())
            }
            LirType::Int { bits: 64, .. } | LirType::F64 => {
                let ty_u64 = self.b.ty_u64();
                let ty_u32 = self.b.ty_u32();
                let bits64 = if matches!(ty, LirType::F64) {
                    let b64 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[ty_u64, b64, val]);
                    b64
                } else {
                    val
                };
                let lo = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, lo, bits64]);
                let c32 = self.b.const_u64(32);
                let hi64 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[ty_u64, hi64, bits64, c32],
                );
                let hi = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, hi, hi64]);
                let (p0, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    StorageElemKind::U32,
                    base_idx32,
                    word_off,
                );
                let (p1, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    StorageElemKind::U32,
                    base_idx32,
                    word_off + 1,
                );
                push_inst(&mut self.body, OP_STORE, &[p0, lo]);
                push_inst(&mut self.body, OP_STORE, &[p1, hi]);
                Ok(())
            }
            LirType::Vec { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let elem_spv = self.lower_type(elem)?;
                for i in 0..u32::from(*len) {
                    let e = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, e, val, i]);
                    self.emit_push_ssbo_u32_store_indexed(
                        var_id,
                        base_idx32,
                        word_off + (i * es) / 4,
                        elem,
                        e,
                    )?;
                }
                Ok(())
            }
            LirType::Array { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let elem_spv = self.lower_type(elem)?;
                for i in 0..*len {
                    let e = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, e, val, i]);
                    self.emit_push_ssbo_u32_store_indexed(
                        var_id,
                        base_idx32,
                        word_off + (i * es) / 4,
                        elem,
                        e,
                    )?;
                }
                Ok(())
            }
            LirType::Struct { fields, packed } => {
                let mut off = 0u32;
                for (i, fty) in fields.iter().enumerate() {
                    let (fsz, fal) = lir_type_layout(fty);
                    if !*packed && fal > 1 {
                        let rem = off % fal;
                        if rem != 0 {
                            off += fal - rem;
                        }
                    }
                    let fspv = self.lower_type(fty)?;
                    let e = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[fspv, e, val, i as u32],
                    );
                    self.emit_push_ssbo_u32_store_indexed(
                        var_id,
                        base_idx32,
                        word_off + off / 4,
                        fty,
                        e,
                    )?;
                    off += fsz;
                }
                Ok(())
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported U32 Push-SSBO store type {ty:?}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_push_ssbo_atomic_rmw(
        &mut self,
        var_id: Id,
        read_only: bool,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
        op: AtomicRmwOp,
        val: Id,
    ) -> Result<Id, AirError> {
        if read_only {
            return Ok(self.b.const_null(spv_ty));
        }
        let is_float = matches!(ty, LirType::F32);
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let (ptr, _) = self.emit_push_ssbo_ptr(var_id, StorageElemKind::U32, offset_u64, 0);
        let old = if is_float && op != AtomicRmwOp::Xchg {
            self.emit_float_atomic_cas_loop(ptr, op, val, SCOPE_DEVICE, MEM_SEM_UNIFORM_MEM)?
        } else {
            self.emit_spv_atomic_op(
                ptr,
                op,
                u32_val,
                SCOPE_DEVICE,
                MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM,
            )
        };
        self.bitcast_from_u32(ty, spv_ty, old)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_push_ssbo_atomic_cas(
        &mut self,
        var_id: Id,
        read_only: bool,
        offset_u64: Id,
        expected_ptr: &SpvPtrVal,
        ty: &LirType,
        desired: Id,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        if read_only {
            return Ok(self.b.const_u32(1));
        }
        let exp_val = self.emit_load(expected_ptr, ty, 4, 4, false)?;
        let exp_u32 = self.bitcast_to_u32(ty, exp_val)?;
        let des_u32 = self.bitcast_to_u32(ty, desired)?;
        let (ptr, _) = self.emit_push_ssbo_ptr(var_id, StorageElemKind::U32, offset_u64, 0);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem_eq = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM);
        let c_sem_neq = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
        let prev = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[
                ty_u32, prev, ptr, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32,
            ],
        );
        let spv_ty = self.lower_type(ty)?;
        let prev_typed = self.bitcast_from_u32(ty, spv_ty, prev)?;
        self.emit_store(expected_ptr, ty, prev_typed, 4, 4, false)?;
        let ty_bool = self.b.ty_bool();
        let eq = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, prev, exp_u32]);
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let rc = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, rc, eq, c0, c1]);
        Ok(rc)
    }

    fn emit_add_u64_const(&mut self, base: Id, delta: u64) -> Id {
        if delta == 0 {
            return base;
        }
        let c = self.b.const_u64(delta);
        self.emit_add_u64(base, c)
    }

    /// Identify pointer `Phi` nodes whose incoming values all derive from a single
    /// `SpvPtrVal::PushSsbo` root, so loop induction pointers stay on the Push-SSBO fast path.
    pub(crate) fn find_push_ssbo_phis(
        &self,
        blocks: &[air2_lower::LirBlock],
    ) -> std::collections::HashMap<air2_lower::LirValId, (Id, bool, StorageElemKind)> {
        use air2_lower::{LirCastOp, LirInst, LirValId};
        use std::collections::HashMap;

        type RootKey = (Id, bool, StorageElemKind);
        let mut origins: HashMap<LirValId, Option<RootKey>> = HashMap::new();
        for (&vid, p) in &self.ptr_map {
            if let SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                elem_kind,
                ..
            } = *p
            {
                origins.insert(vid, Some((var_id, read_only, elem_kind)));
            }
        }
        if origins.is_empty() {
            return HashMap::new();
        }

        fn set_orig(
            origins: &mut HashMap<LirValId, Option<RootKey>>,
            vid: LirValId,
            next: Option<RootKey>,
            changed: &mut bool,
        ) {
            match origins.get(&vid).copied() {
                None => {
                    origins.insert(vid, next);
                    *changed = true;
                }
                Some(prev) if prev == next => {}
                Some(_) => {
                    origins.insert(vid, None);
                    *changed = true;
                }
            }
        }

        fn walk_prop(
            blocks: &[air2_lower::LirBlock],
            origins: &mut HashMap<LirValId, Option<RootKey>>,
            changed: &mut bool,
        ) {
            for bb in blocks {
                for inst in &bb.insts {
                    match inst {
                        LirInst::Gep { result, base, .. } => {
                            if let Some(k) = origins.get(&base.val).copied().flatten() {
                                set_orig(origins, *result, Some(k), changed);
                            }
                        }
                        LirInst::Cast {
                            result,
                            op: LirCastOp::BitCast | LirCastOp::AddrSpaceCast,
                            operand,
                            ..
                        } => {
                            if let Some(k) = origins.get(operand).copied().flatten() {
                                set_orig(origins, *result, Some(k), changed);
                            }
                        }
                        LirInst::Freeze {
                            result,
                            ty: LirType::Ptr { .. },
                            val,
                            ..
                        } => {
                            if let Some(k) = origins.get(val).copied().flatten() {
                                set_orig(origins, *result, Some(k), changed);
                            }
                        }
                        LirInst::Select {
                            result,
                            ty: LirType::Ptr { .. },
                            true_val,
                            false_val,
                            ..
                        } => {
                            let kt = origins.get(true_val).copied().flatten();
                            let kf = origins.get(false_val).copied().flatten();
                            match (kt, kf) {
                                (Some(a), Some(b)) if a == b => {
                                    set_orig(origins, *result, Some(a), changed)
                                }
                                (Some(_), _) | (_, Some(_)) => {
                                    set_orig(origins, *result, None, changed)
                                }
                                _ => {}
                            }
                        }
                        LirInst::Phi {
                            result,
                            ty: LirType::Ptr { .. },
                            incoming,
                        } => {
                            let mut found: Option<RootKey> = None;
                            let mut mixed = false;
                            let mut any = false;
                            for &(v, _) in incoming {
                                if v == *result {
                                    continue;
                                }
                                match origins.get(&v).copied() {
                                    Some(Some(k)) => {
                                        any = true;
                                        if let Some(prev) = found {
                                            if prev != k {
                                                mixed = true;
                                            }
                                        } else {
                                            found = Some(k);
                                        }
                                    }
                                    Some(None) => mixed = true,
                                    None => {}
                                }
                            }
                            if any {
                                set_orig(
                                    origins,
                                    *result,
                                    if mixed { None } else { found },
                                    changed,
                                );
                            }
                        }
                        LirInst::If {
                            then_blocks,
                            else_blocks,
                            ..
                        } => {
                            walk_prop(then_blocks, origins, changed);
                            walk_prop(else_blocks, origins, changed);
                        }
                        LirInst::Switch {
                            cases,
                            default_blocks,
                            ..
                        } => {
                            for (_, cb) in cases {
                                walk_prop(cb, origins, changed);
                            }
                            walk_prop(default_blocks, origins, changed);
                        }
                        LirInst::Loop { body, .. } => {
                            walk_prop(body, origins, changed);
                        }
                        _ => {}
                    }
                }
            }
        }

        for _ in 0..32 {
            let mut changed = false;
            walk_prop(blocks, &mut origins, &mut changed);
            if !changed {
                break;
            }
        }

        // Collect only Phi nodes whose ALL non-self incoming arms match the same single RootKey.
        fn collect_phis(
            blocks: &[air2_lower::LirBlock],
            origins: &HashMap<LirValId, Option<RootKey>>,
            out: &mut HashMap<LirValId, RootKey>,
        ) {
            for bb in blocks {
                for inst in &bb.insts {
                    match inst {
                        LirInst::Phi {
                            result,
                            ty: LirType::Ptr { .. },
                            incoming,
                        } => {
                            if let Some(Some(k)) = origins.get(result).copied() {
                                let all_ok = incoming.iter().all(|&(v, _)| {
                                    v == *result || origins.get(&v).copied() == Some(Some(k))
                                });
                                if all_ok && incoming.iter().any(|&(v, _)| v != *result) {
                                    out.insert(*result, k);
                                }
                            }
                        }
                        LirInst::If {
                            then_blocks,
                            else_blocks,
                            ..
                        } => {
                            collect_phis(then_blocks, origins, out);
                            collect_phis(else_blocks, origins, out);
                        }
                        LirInst::Switch {
                            cases,
                            default_blocks,
                            ..
                        } => {
                            for (_, cb) in cases {
                                collect_phis(cb, origins, out);
                            }
                            collect_phis(default_blocks, origins, out);
                        }
                        LirInst::Loop { body, .. } => {
                            collect_phis(body, origins, out);
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut out = HashMap::new();
        collect_phis(blocks, &origins, &mut out);
        out
    }
}
