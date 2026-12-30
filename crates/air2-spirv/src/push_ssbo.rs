// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Set 0 Push-Descriptor SSBO fast-path emitter gated on `VK_EXT_robustness2`
//! (`robustBufferAccess2`). Eliminates per-access 64-bit BDA software bounds branches
//! for provably single-root, non-escaping buffers within `maxStorageBufferRange`.

use air2_core::air_ir::AtomicRmwOp;
use air2_core::error::AirError;
use air2_lower::{lir_type_layout, LirAtomicSem, LirType, PushSsboKind};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::mem_atomic::{atomic_cas_spirv_mem_semantics, atomic_spirv_mem_semantics};
use crate::spv::{
    push_inst, Id, SpvBuilder, CAP_STORAGE_BUFFER_16BIT, CAP_STORAGE_BUFFER_8BIT, DEC_BINDING,
    DEC_BLOCK, DEC_DESCRIPTOR_SET, DEC_NON_WRITABLE, DEC_OFFSET, OP_ACCESS_CHAIN, OP_ARRAY_LENGTH,
    OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_LOAD, OP_ATOMIC_STORE, OP_BITCAST, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_I_ADD, OP_I_EQUAL, OP_I_NOT_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_NOT,
    OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE,
    OP_U_CONVERT, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL, SCOPE_DEVICE, SC_STORAGE_BUFFER,
};

/// OOB sentinels whose `idx * stride` stays below 4 GiB and exceeds every valid Push-SSBO range
/// (`VkPhysicalDeviceLimits::maxStorageBufferRange <= UINT32_MAX`).
const OOB_SENTINEL_U32_IDX: u32 = 0x3FFF_FFFF;
const OOB_SENTINEL_16B_IDX: u32 = 0x7FFF_FFFF;
const OOB_SENTINEL_U8_IDX: u32 = 0xFFFF_FFFF;

fn push_ssbo_shift_and_sentinel(kind: PushSsboKind) -> (u64, u32) {
    match kind {
        PushSsboKind::F16 | PushSsboKind::U16 => (1u64, OOB_SENTINEL_16B_IDX),
        PushSsboKind::U8 => (0u64, OOB_SENTINEL_U8_IDX),
        PushSsboKind::U32 | PushSsboKind::ByteInU32 => (2u64, OOB_SENTINEL_U32_IDX),
    }
}

/// Declare a Set 0 `StorageBuffer` runtime-array variable for a `PUSH_SSBO` slot.
pub(crate) fn declare_push_ssbo_var(
    b: &mut SpvBuilder,
    set: u32,
    binding: u32,
    read_only: bool,
    kind: PushSsboKind,
) -> Id {
    let (elem_ty, stride) = match kind {
        PushSsboKind::F16 => {
            b.add_capability(CAP_STORAGE_BUFFER_16BIT);
            (b.ty_f16(), 2u32)
        }
        PushSsboKind::U16 => {
            b.add_capability(CAP_STORAGE_BUFFER_16BIT);
            (b.ty_u16(), 2u32)
        }
        PushSsboKind::U8 => {
            b.add_capability(CAP_STORAGE_BUFFER_8BIT);
            (b.ty_u8(), 1u32)
        }
        PushSsboKind::U32 | PushSsboKind::ByteInU32 => (b.ty_u32(), 4u32),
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
        kind: PushSsboKind,
        extra_elems: u32,
    ) -> Id {
        let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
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

    /// Compute `(fits_opt, safe_base_idx32)` once for a contiguous `count`-element Push-SSBO load.
    /// Contiguous `safe_base + 0..count-1` access chains allow Mesa NIR to vectorize loads into
    /// wide 64-bit/128-bit global loads while staying safe under `robustBufferAccess2`.
    fn emit_push_ssbo_vec_load_base(
        &mut self,
        offset_u64: Id,
        kind: PushSsboKind,
        count: u32,
    ) -> (Option<Id>, Id) {
        let (shift, sentinel) = push_ssbo_shift_and_sentinel(kind);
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

    fn emit_push_ssbo_ptr_indexed(
        &mut self,
        var_id: Id,
        kind: PushSsboKind,
        base_idx32: Id,
        lane_off: u32,
    ) -> (Id, Id) {
        let elem_ty = match kind {
            PushSsboKind::F16 => self.b.ty_f16(),
            PushSsboKind::U16 => self.b.ty_u16(),
            PushSsboKind::U8 => self.b.ty_u8(),
            PushSsboKind::U32 | PushSsboKind::ByteInU32 => self.b.ty_u32(),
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
        kind: PushSsboKind,
        offset_u64: Id,
        extra_elems: u32,
    ) -> (Id, Id) {
        let idx = self.emit_push_ssbo_elem_idx(offset_u64, kind, extra_elems);
        self.emit_push_ssbo_ptr_indexed(var_id, kind, idx, 0)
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_push_ssbo_load(
        &mut self,
        var_id: Id,
        kind: PushSsboKind,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
        atomic: bool,
        atomic_sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        if atomic {
            let (byte_size, _) = lir_type_layout(ty);
            if byte_size != 4 || kind != PushSsboKind::U32 {
                return Err(AirError::Unsupported(format!(
                    "unsupported Push-SSBO atomic load width {byte_size}B"
                )));
            }
            let (ptr, ty_u32) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
            let c_scope = self.b.const_u32(SCOPE_DEVICE);
            let c_sem = self
                .b
                .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, true, false));
            let raw = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_ATOMIC_LOAD,
                &[ty_u32, raw, ptr, c_scope, c_sem],
            );
            return self.bitcast_from_u32(ty, spv_ty, raw);
        }

        match kind {
            PushSsboKind::F16 => self.emit_push_ssbo_f16_load(var_id, offset_u64, ty, spv_ty),
            PushSsboKind::U16 => self.emit_push_ssbo_u16_load(var_id, offset_u64, ty, spv_ty),
            PushSsboKind::U8 => self.emit_push_ssbo_u8_load(var_id, offset_u64, ty),
            PushSsboKind::ByteInU32 => {
                self.emit_push_ssbo_byte_in_u32_load(var_id, offset_u64, ty, spv_ty)
            }
            PushSsboKind::U32 => self.emit_push_ssbo_u32_load(var_id, offset_u64, ty, spv_ty),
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
                    self.emit_push_ssbo_ptr(var_id, PushSsboKind::F16, offset_u64, 0);
                let v = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_f16, v, ptr]);
                Ok(v)
            }
            LirType::Vec { elem, len } if matches!(elem.as_ref(), LirType::F16) => {
                let (fits_opt, safe_base) = self.emit_push_ssbo_vec_load_base(
                    offset_u64,
                    PushSsboKind::F16,
                    u32::from(*len),
                );
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..u32::from(*len) {
                    let (ptr, ty_f16) =
                        self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::F16, safe_base, i);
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

    fn emit_push_ssbo_u16_load(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::Int { bits: 16, .. } => {
                let (ptr, ty_u16) =
                    self.emit_push_ssbo_ptr(var_id, PushSsboKind::U16, offset_u64, 0);
                let v = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u16, v, ptr]);
                Ok(v)
            }
            LirType::Vec { elem, len } if matches!(elem.as_ref(), LirType::Int { bits: 16, .. }) => {
                let (fits_opt, safe_base) = self.emit_push_ssbo_vec_load_base(
                    offset_u64,
                    PushSsboKind::U16,
                    u32::from(*len),
                );
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..u32::from(*len) {
                    let (ptr, ty_u16) =
                        self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::U16, safe_base, i);
                    let v = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_u16, v, ptr]);
                    lanes.push(v);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(self.select_or_zero(fits_opt, spv_ty, out))
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported U16 Push-SSBO load type {ty:?}"
            ))),
        }
    }

    fn emit_push_ssbo_u8_load(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
    ) -> Result<Id, AirError> {
        let (ptr, ty_u8) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U8, offset_u64, 0);
        let b = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u8, b, ptr]);
        match ty {
            LirType::Int { bits: 8, .. } => Ok(b),
            LirType::Bool => {
                let ty_bool = self.b.ty_bool();
                let z8 = self.b.const_null(ty_u8);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_NOT_EQUAL, &[ty_bool, out, b, z8]);
                Ok(out)
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported U8 Push-SSBO load type {ty:?}"
            ))),
        }
    }

    fn unpack_u32_to_v4i8(&mut self, word: Id, spv_ty: Id) -> Id {
        let ty_u32 = self.b.ty_u32();
        let c_ff = self.b.const_u32(0xFF);
        let mut lanes = [0u32; 4];
        for (i, slot) in lanes.iter_mut().enumerate() {
            let shifted = if i == 0 {
                word
            } else {
                let sh = self.b.const_u32((i as u32) * 8);
                let r = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[ty_u32, r, word, sh],
                );
                r
            };
            let masked = if i == 3 {
                shifted
            } else {
                let m = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m, shifted, c_ff]);
                m
            };
            *slot = if self.caps.has_int8 {
                let ty_u8 = self.b.ty_u8();
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, u, masked]);
                u
            } else {
                masked
            };
        }
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[spv_ty, out, lanes[0], lanes[1], lanes[2], lanes[3]],
        );
        out
    }

    fn pack_v4i8_to_u32(&mut self, val: Id, elem: &LirType) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let elem_spv = self.lower_type(elem)?;
        let c_ff = self.b.const_u32(0xFF);
        let mut packed = 0u32;
        for i in 0..4u32 {
            let lane = self.b.alloc_id();
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, lane, val, i]);
            let lane32 = if self.caps.has_int8 {
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, lane]);
                u
            } else {
                let m = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m, lane, c_ff]);
                m
            };
            if i == 0 {
                packed = lane32;
            } else {
                let sh = self.b.const_u32(i * 8);
                let shifted = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shifted, lane32, sh],
                );
                let next = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, next, packed, shifted]);
                packed = next;
            }
        }
        Ok(packed)
    }

    fn unpack_u32_to_2x16(&mut self, word: Id, elem: &LirType) -> Result<(Id, Id), AirError> {
        let ty_u32 = self.b.ty_u32();
        let c_ffff = self.b.const_u32(0xFFFF);
        let c16 = self.b.const_u32(16);
        let lo32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lo32, word, c_ffff]);
        let hi32 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, hi32, word, c16],
        );
        match elem {
            LirType::Int { bits: 16, .. } => {
                if self.caps.has_int16 {
                    let ty_u16 = self.b.ty_u16();
                    let l = self.b.alloc_id();
                    let h = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, l, lo32]);
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, h, hi32]);
                    Ok((l, h))
                } else {
                    Ok((lo32, hi32))
                }
            }
            LirType::F16 => {
                let l = self.unpack_f16_from_u32(lo32)?;
                let h = self.unpack_f16_from_u32(hi32)?;
                Ok((l, h))
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported 16-bit packed Push-SSBO element {elem:?}"
            ))),
        }
    }

    fn pack_2x16_to_u32(&mut self, l0: Id, l1: Id, elem: &LirType) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let c_ffff = self.b.const_u32(0xFFFF);
        let c16 = self.b.const_u32(16);
        let (b0, b1) = match elem {
            LirType::Int { bits: 16, .. } => {
                if self.caps.has_int16 {
                    let u0 = self.b.alloc_id();
                    let u1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u0, l0]);
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u1, l1]);
                    (u0, u1)
                } else {
                    let m0 = self.b.alloc_id();
                    let m1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m0, l0, c_ffff]);
                    push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m1, l1, c_ffff]);
                    (m0, m1)
                }
            }
            LirType::F16 => {
                let u0 = self.pack_f16_to_u32(l0)?;
                let u1 = self.pack_f16_to_u32(l1)?;
                (u0, u1)
            }
            _ => {
                return Err(AirError::Unsupported(format!(
                    "unsupported 16-bit packed Push-SSBO element {elem:?}"
                )));
            }
        };
        let hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi, b1, c16]);
        let packed = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, packed, b0, hi]);
        Ok(packed)
    }

    fn is_subword_byte_in_u32_type(ty: &LirType) -> bool {
        matches!(
            ty,
            LirType::Int { bits: 8 | 16, .. } | LirType::Bool | LirType::F16
        ) || matches!(
            ty,
            LirType::Vec { elem, len: 2 } if matches!(elem.as_ref(), LirType::Int { bits: 8, .. })
        )
    }

    fn emit_push_ssbo_byte_in_u32_load(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        if !Self::is_subword_byte_in_u32_type(ty) {
            return self.emit_push_ssbo_u32_load(var_id, offset_u64, ty, spv_ty);
        }
        let ty_u32 = self.b.ty_u32();
        let (ptr, _) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::ByteInU32, offset_u64, 0);
        let word = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, word, ptr]);
        match ty {
            LirType::Int { bits: 8, .. } | LirType::Bool => {
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset_u64]);
                let c3 = self.b.const_u32(3);
                let lane = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lane, off32, c3]);
                let shift = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift, lane, c3],
                );
                let shifted = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[ty_u32, shifted, word, shift],
                );
                let c_ff = self.b.const_u32(0xFF);
                let byte32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, byte32, shifted, c_ff]);
                if matches!(ty, LirType::Bool) {
                    let ty_bool = self.b.ty_bool();
                    let c0 = self.b.const_u32(0);
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_NOT_EQUAL, &[ty_bool, out, byte32, c0]);
                    Ok(out)
                } else if self.caps.has_int8 {
                    let ty_u8 = self.b.ty_u8();
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, out, byte32]);
                    Ok(out)
                } else {
                    Ok(byte32)
                }
            }
            LirType::Int { bits: 16, .. } | LirType::F16 => {
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset_u64]);
                let c2 = self.b.const_u32(2);
                let c3 = self.b.const_u32(3);
                let half_byte = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, half_byte, off32, c2]);
                let shift = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift, half_byte, c3],
                );
                let shifted = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[ty_u32, shifted, word, shift],
                );
                let c_ffff = self.b.const_u32(0xFFFF);
                let bits16 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u32, bits16, shifted, c_ffff],
                );
                if matches!(ty, LirType::F16) {
                    self.unpack_f16_from_u32(bits16)
                } else if self.caps.has_int16 {
                    let ty_u16 = self.b.ty_u16();
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, out, bits16]);
                    Ok(out)
                } else {
                    Ok(bits16)
                }
            }
            LirType::Vec { elem, len: 2 } if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) => {
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset_u64]);
                let c2 = self.b.const_u32(2);
                let c3 = self.b.const_u32(3);
                let c8 = self.b.const_u32(8);
                let c_ff = self.b.const_u32(0xFF);
                let half_byte = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, half_byte, off32, c2]);
                let shift = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift, half_byte, c3],
                );
                let shifted = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_RIGHT_LOGICAL,
                    &[ty_u32, shifted, word, shift],
                );
                let b0 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, b0, shifted, c_ff]);
                let s8 = self.b.alloc_id();
                push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, s8, shifted, c8]);
                let b1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, b1, s8, c_ff]);
                let (e0, e1) = if self.caps.has_int8 {
                    let ty_u8 = self.b.ty_u8();
                    let u0 = self.b.alloc_id();
                    let u1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, u0, b0]);
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, u1, b1]);
                    (u0, u1)
                } else {
                    (b0, b1)
                };
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &[spv_ty, out, e0, e1]);
                Ok(out)
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported ByteInU32 Push-SSBO load type {ty:?}"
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
                    self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, ptr]);
                self.bitcast_from_u32(ty, spv_ty, w)
            }
            LirType::Int { bits: 64, .. } | LirType::F64 => {
                let (fits_opt, safe_base) =
                    self.emit_push_ssbo_vec_load_base(offset_u64, PushSsboKind::U32, 2);
                let (p0, ty_u32) =
                    self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::U32, safe_base, 0);
                let (p1, _) =
                    self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::U32, safe_base, 1);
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
                if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 4 {
                    let (ptr, ty_u32) =
                        self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
                    let w = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, ptr]);
                    return Ok(self.unpack_u32_to_v4i8(w, spv_ty));
                }
                if matches!(elem.as_ref(), LirType::Int { bits: 16, .. } | LirType::F16)
                    && *len == 2
                {
                    let (ptr, ty_u32) =
                        self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
                    let w = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, ptr]);
                    let (l0, l1) = self.unpack_u32_to_2x16(w, elem)?;
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &[spv_ty, out, l0, l1]);
                    return Ok(out);
                }
                if matches!(elem.as_ref(), LirType::Int { bits: 16, .. } | LirType::F16)
                    && *len == 4
                {
                    let (fits_opt, safe_base) =
                        self.emit_push_ssbo_vec_load_base(offset_u64, PushSsboKind::U32, 2);
                    let (p0, ty_u32) =
                        self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::U32, safe_base, 0);
                    let (p1, _) =
                        self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::U32, safe_base, 1);
                    let w0 = self.b.alloc_id();
                    let w1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w0, p0]);
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w1, p1]);
                    let (l0, l1) = self.unpack_u32_to_2x16(w0, elem)?;
                    let (l2, l3) = self.unpack_u32_to_2x16(w1, elem)?;
                    let out = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[spv_ty, out, l0, l1, l2, l3],
                    );
                    return Ok(self.select_or_zero(fits_opt, spv_ty, out));
                }
                if matches!(elem.as_ref(), LirType::Int { bits: 32, .. } | LirType::F32) {
                    let (fits_opt, safe_base) = self.emit_push_ssbo_vec_load_base(
                        offset_u64,
                        PushSsboKind::U32,
                        u32::from(*len),
                    );
                    let elem_spv = self.lower_type(elem)?;
                    let mut lanes = Vec::with_capacity(*len as usize);
                    for i in 0..u32::from(*len) {
                        let (ptr, ty_u32) = self.emit_push_ssbo_ptr_indexed(
                            var_id,
                            PushSsboKind::U32,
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
        kind: PushSsboKind,
        offset_u64: Id,
        ty: &LirType,
        val: Id,
        atomic: bool,
        atomic_sem: LirAtomicSem,
    ) -> Result<(), AirError> {
        if read_only {
            return Ok(());
        }
        if atomic {
            let (byte_size, _) = lir_type_layout(ty);
            if byte_size != 4 || kind != PushSsboKind::U32 {
                return Err(AirError::Unsupported(format!(
                    "unsupported Push-SSBO atomic store width {byte_size}B"
                )));
            }
            let u32_val = self.bitcast_to_u32(ty, val)?;
            let (ptr, _) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
            let c_scope = self.b.const_u32(SCOPE_DEVICE);
            let c_sem = self
                .b
                .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, false, true));
            push_inst(
                &mut self.body,
                OP_ATOMIC_STORE,
                &[ptr, c_scope, c_sem, u32_val],
            );
            return Ok(());
        }

        if kind == PushSsboKind::U8 {
            return self.emit_push_ssbo_u8_store(var_id, offset_u64, ty, val);
        }
        if kind == PushSsboKind::ByteInU32 {
            return self.emit_push_ssbo_byte_in_u32_store(var_id, offset_u64, ty, val);
        }

        // Guard multi-element stores (u64/f64/vectors/aggregates) upfront via OpArrayLength
        // so straddling stores never partially commit across the descriptor boundary.
        let (byte_size, _) = lir_type_layout(ty);
        let elem_stride: u32 = match kind {
            PushSsboKind::F16 | PushSsboKind::U16 => 2,
            _ => 4,
        };
        let elem_count = byte_size.div_ceil(elem_stride);
        if elem_count > 1 {
            let (in_bounds, base_idx32) =
                self.emit_push_ssbo_span_check(var_id, kind, offset_u64, u64::from(elem_count));
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[in_bounds, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            match kind {
                PushSsboKind::F16 => {
                    self.emit_push_ssbo_f16_store_indexed(var_id, base_idx32, 0, ty, val)?
                }
                PushSsboKind::U16 => {
                    self.emit_push_ssbo_u16_store_indexed(var_id, base_idx32, 0, ty, val)?
                }
                _ => self.emit_push_ssbo_u32_store_indexed(var_id, base_idx32, 0, ty, val)?,
            }
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            return Ok(());
        }

        let idx32 = self.emit_push_ssbo_elem_idx(offset_u64, kind, 0);
        match kind {
            PushSsboKind::F16 => self.emit_push_ssbo_f16_store_indexed(var_id, idx32, 0, ty, val),
            PushSsboKind::U16 => self.emit_push_ssbo_u16_store_indexed(var_id, idx32, 0, ty, val),
            _ => self.emit_push_ssbo_u32_store_indexed(var_id, idx32, 0, ty, val),
        }
    }

    fn emit_push_ssbo_u8_store(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        let (ptr, ty_u8) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U8, offset_u64, 0);
        let b8 = match ty {
            LirType::Int { bits: 8, .. } => val,
            LirType::Bool => {
                let c1 = self.b.const_u32(1);
                let c0 = self.b.const_u32(0);
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[self.b.ty_u32(), u, val, c1, c0]);
                let b = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, b, u]);
                b
            }
            _ => {
                return Err(AirError::Unsupported(format!(
                    "unsupported U8 Push-SSBO store type {ty:?}"
                )));
            }
        };
        push_inst(&mut self.body, OP_STORE, &[ptr, b8]);
        Ok(())
    }

    fn emit_guarded_push_ssbo_rmw(
        &mut self,
        var_id: Id,
        word_idx: Id,
        ptr: Id,
        inv_mask: Id,
        ins: Id,
    ) {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let arr_len = self.b.alloc_id();
        push_inst(&mut self.body, OP_ARRAY_LENGTH, &[ty_u32, arr_len, var_id, 0]);
        let in_bounds = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN,
            &[ty_bool, in_bounds, word_idx, arr_len],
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
        self.emit_masked_word_rmw(ptr, inv_mask, ins, SCOPE_DEVICE);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
    }

    fn emit_push_ssbo_byte_in_u32_store(
        &mut self,
        var_id: Id,
        offset_u64: Id,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        if !Self::is_subword_byte_in_u32_type(ty) {
            return self.emit_push_ssbo_store(
                var_id,
                false,
                PushSsboKind::U32,
                offset_u64,
                ty,
                val,
                false,
                LirAtomicSem::RELAXED,
            );
        }
        let ty_u32 = self.b.ty_u32();
        let word_idx = self.emit_push_ssbo_elem_idx(offset_u64, PushSsboKind::ByteInU32, 0);
        let (ptr, _) =
            self.emit_push_ssbo_ptr_indexed(var_id, PushSsboKind::ByteInU32, word_idx, 0);
        match ty {
            LirType::Int { bits: 8, .. } | LirType::Bool => {
                let byte_u32 = if matches!(ty, LirType::Bool) {
                    let c1 = self.b.const_u32(1);
                    let c0 = self.b.const_u32(0);
                    let b = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_u32, b, val, c1, c0]);
                    b
                } else if self.caps.has_int8 {
                    let u = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
                    u
                } else {
                    let c_ff = self.b.const_u32(0xFF);
                    let m = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m, val, c_ff]);
                    m
                };
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset_u64]);
                let c3 = self.b.const_u32(3);
                let c_ff = self.b.const_u32(0xFF);
                let lane = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lane, off32, c3]);
                let shift = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift, lane, c3],
                );
                let mask = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, mask, c_ff, shift],
                );
                let ins = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, ins, byte_u32, shift],
                );
                let inv_mask = self.b.alloc_id();
                push_inst(&mut self.body, OP_NOT, &[ty_u32, inv_mask, mask]);
                if self.can_coalesce_subgroup_u8_stores() {
                    self.emit_quad_coalesced_u8_store(
                        word_idx,
                        None,
                        mask,
                        ins,
                        |this, cluster_val| {
                            push_inst(&mut this.body, OP_STORE, &[ptr, cluster_val]);
                        },
                        |this| {
                            this.emit_guarded_push_ssbo_rmw(var_id, word_idx, ptr, inv_mask, ins);
                        },
                    );
                } else {
                    self.emit_guarded_push_ssbo_rmw(var_id, word_idx, ptr, inv_mask, ins);
                }
                Ok(())
            }
            LirType::Int { bits: 16, .. }
            | LirType::F16
            | LirType::Vec { len: 2, .. } => {
                let c_ffff = self.b.const_u32(0xFFFF);
                let bits16 = match ty {
                    LirType::F16 => self.pack_f16_to_u32(val)?,
                    LirType::Int { bits: 16, .. } => {
                        if self.caps.has_int16 {
                            let u = self.b.alloc_id();
                            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
                            u
                        } else {
                            let m = self.b.alloc_id();
                            push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m, val, c_ffff]);
                            m
                        }
                    }
                    LirType::Vec { elem, len: 2 }
                        if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) =>
                    {
                        let elem_spv = self.lower_type(elem)?;
                        let c_ff = self.b.const_u32(0xFF);
                        let c8 = self.b.const_u32(8);
                        let e0 = self.b.alloc_id();
                        let e1 = self.b.alloc_id();
                        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, e0, val, 0]);
                        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, e1, val, 1]);
                        let (b0, b1) = if self.caps.has_int8 {
                            let u0 = self.b.alloc_id();
                            let u1 = self.b.alloc_id();
                            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u0, e0]);
                            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u1, e1]);
                            (u0, u1)
                        } else {
                            let m0 = self.b.alloc_id();
                            let m1 = self.b.alloc_id();
                            push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m0, e0, c_ff]);
                            push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m1, e1, c_ff]);
                            (m0, m1)
                        };
                        let hi = self.b.alloc_id();
                        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi, b1, c8]);
                        let p16 = self.b.alloc_id();
                        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, p16, b0, hi]);
                        p16
                    }
                    _ => {
                        return Err(AirError::Unsupported(format!(
                            "unsupported ByteInU32 Push-SSBO store type {ty:?}"
                        )));
                    }
                };
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset_u64]);
                let c2 = self.b.const_u32(2);
                let c3 = self.b.const_u32(3);
                let half_byte = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, half_byte, off32, c2]);
                let shift = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, shift, half_byte, c3],
                );
                let mask = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, mask, c_ffff, shift],
                );
                let ins = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, ins, bits16, shift],
                );
                let inv_mask = self.b.alloc_id();
                push_inst(&mut self.body, OP_NOT, &[ty_u32, inv_mask, mask]);
                self.emit_guarded_push_ssbo_rmw(var_id, word_idx, ptr, inv_mask, ins);
                Ok(())
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported ByteInU32 Push-SSBO store type {ty:?}"
            ))),
        }
    }

    fn emit_push_ssbo_span_check(
        &mut self,
        var_id: Id,
        kind: PushSsboKind,
        offset_u64: Id,
        elem_count: u64,
    ) -> (Id, Id) {
        let ty_u32 = self.b.ty_u32();
        let ty_u64 = self.b.ty_u64();
        let ty_bool = self.b.ty_bool();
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
                    PushSsboKind::F16,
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
                        PushSsboKind::F16,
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

    fn emit_push_ssbo_u16_store_indexed(
        &mut self,
        var_id: Id,
        base_idx32: Id,
        elem_off: u32,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        match ty {
            LirType::Int { bits: 16, .. } => {
                let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    PushSsboKind::U16,
                    base_idx32,
                    elem_off,
                );
                push_inst(&mut self.body, OP_STORE, &[ptr, val]);
                Ok(())
            }
            LirType::Vec { elem, len } if matches!(elem.as_ref(), LirType::Int { bits: 16, .. }) => {
                let ty_u16 = self.b.ty_u16();
                for i in 0..u32::from(*len) {
                    let lane = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u16, lane, val, i],
                    );
                    let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        PushSsboKind::U16,
                        base_idx32,
                        elem_off + i,
                    );
                    push_inst(&mut self.body, OP_STORE, &[ptr, lane]);
                }
                Ok(())
            }
            _ => Err(AirError::Unsupported(format!(
                "unsupported U16 Push-SSBO store type {ty:?}"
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
                    PushSsboKind::U32,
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
                    PushSsboKind::U32,
                    base_idx32,
                    word_off,
                );
                let (p1, _) = self.emit_push_ssbo_ptr_indexed(
                    var_id,
                    PushSsboKind::U32,
                    base_idx32,
                    word_off + 1,
                );
                push_inst(&mut self.body, OP_STORE, &[p0, lo]);
                push_inst(&mut self.body, OP_STORE, &[p1, hi]);
                Ok(())
            }
            LirType::Vec { elem, len } => {
                if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 4 {
                    let packed = self.pack_v4i8_to_u32(val, elem)?;
                    let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        PushSsboKind::U32,
                        base_idx32,
                        word_off,
                    );
                    push_inst(&mut self.body, OP_STORE, &[ptr, packed]);
                    return Ok(());
                }
                if matches!(elem.as_ref(), LirType::Int { bits: 16, .. } | LirType::F16)
                    && *len == 2
                {
                    let elem_spv = self.lower_type(elem)?;
                    let l0 = self.b.alloc_id();
                    let l1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l0, val, 0]);
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l1, val, 1]);
                    let packed = self.pack_2x16_to_u32(l0, l1, elem)?;
                    let (ptr, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        PushSsboKind::U32,
                        base_idx32,
                        word_off,
                    );
                    push_inst(&mut self.body, OP_STORE, &[ptr, packed]);
                    return Ok(());
                }
                if matches!(elem.as_ref(), LirType::Int { bits: 16, .. } | LirType::F16)
                    && *len == 4
                {
                    let elem_spv = self.lower_type(elem)?;
                    let l0 = self.b.alloc_id();
                    let l1 = self.b.alloc_id();
                    let l2 = self.b.alloc_id();
                    let l3 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l0, val, 0]);
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l1, val, 1]);
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l2, val, 2]);
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, l3, val, 3]);
                    let w0 = self.pack_2x16_to_u32(l0, l1, elem)?;
                    let w1 = self.pack_2x16_to_u32(l2, l3, elem)?;
                    let (p0, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        PushSsboKind::U32,
                        base_idx32,
                        word_off,
                    );
                    let (p1, _) = self.emit_push_ssbo_ptr_indexed(
                        var_id,
                        PushSsboKind::U32,
                        base_idx32,
                        word_off + 1,
                    );
                    push_inst(&mut self.body, OP_STORE, &[p0, w0]);
                    push_inst(&mut self.body, OP_STORE, &[p1, w1]);
                    return Ok(());
                }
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
        sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        if read_only {
            return Ok(self.b.const_null(spv_ty));
        }
        let is_float = matches!(ty, LirType::F32);
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let (ptr, _) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
        let spv_sem = atomic_spirv_mem_semantics(sem, false, true, true);
        let old = if is_float && op != AtomicRmwOp::Xchg {
            self.emit_float_atomic_cas_loop(ptr, op, val, SCOPE_DEVICE, sem)?
        } else {
            self.emit_spv_atomic_op(ptr, op, u32_val, SCOPE_DEVICE, spv_sem)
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
        succ_sem: LirAtomicSem,
        fail_sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        if read_only {
            return Ok(self.b.const_u32(1));
        }
        let exp_val = self.emit_load(expected_ptr, ty, 4, 4, false, LirAtomicSem::RELAXED)?;
        let exp_u32 = self.bitcast_to_u32(ty, exp_val)?;
        let des_u32 = self.bitcast_to_u32(ty, desired)?;
        let (ptr, _) = self.emit_push_ssbo_ptr(var_id, PushSsboKind::U32, offset_u64, 0);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let (eq_sem, neq_sem) = atomic_cas_spirv_mem_semantics(succ_sem, fail_sem, false);
        let c_sem_eq = self.b.const_u32(eq_sem);
        let c_sem_neq = self.b.const_u32(neq_sem);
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
        self.emit_store(
            expected_ptr,
            ty,
            prev_typed,
            4,
            4,
            false,
            LirAtomicSem::RELAXED,
        )?;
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
    ) -> std::collections::HashMap<air2_lower::LirValId, (Id, bool, PushSsboKind)> {
        use air2_lower::{LirCastOp, LirInst, LirValId};
        use std::collections::HashMap;

        type RootKey = (Id, bool, PushSsboKind);
        let mut origins: HashMap<LirValId, Option<RootKey>> = HashMap::new();
        for (&vid, p) in &self.ptr_map {
            if let SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                kind,
                ..
            } = *p
            {
                origins.insert(vid, Some((var_id, read_only, kind)));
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
