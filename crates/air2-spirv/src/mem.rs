// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounds-checked PhysicalStorageBuffer64, dynamic threadgroup, static workgroup,
//! private constant, and function-local memory lowering for `air2-spirv`.

use air2_core::error::AirError;
use air2_core::{ROOT_BUF_ACCESS_READ, ROOT_BUF_ACCESS_WRITE};
use air2_lower::{lir_type_layout, LirAtomicSem, LirType};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::mem_atomic::atomic_spirv_mem_semantics;
use crate::spv::{
    push_inst, Id, CAP_STORAGE_BUFFER_16BIT, CAP_STORAGE_BUFFER_8BIT, MEM_ACCESS_ALIGNED,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_F_CONVERT, OP_I_ADD,
    OP_I_EQUAL, OP_I_NOT_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_SELECT,
    OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_U_CONVERT,
    OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL, OP_VARIABLE, SCOPE_DEVICE, SCOPE_WORKGROUP, SC_FUNCTION,
    SC_PHYSICAL_STORAGE_BUFFER, SC_PRIVATE, SC_WORKGROUP,
};

enum WgVecAccess<'t> {
    AlwaysOob,
    Ready {
        wg_var: Id,
        in_bounds: Id,
        word_idx: Id,
        word_count: u32,
        elem_ty_opt: Option<&'t LirType>,
        can_branchless: bool,
    },
}

fn prev_pow2_u32(v: u32) -> u32 {
    if v <= 1 {
        1
    } else {
        1u32 << (31 - v.leading_zeros())
    }
}

impl<'a> FuncEmitCtx<'a> {
    /// Emit an overflow-safe bounds-checked load of `ty` from `ptr`.
    /// Out-of-bounds or unauthorized loads return zero without touching memory.
    pub(crate) fn emit_load(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        align: u32,
        align_mul: u32,
        atomic: bool,
        atomic_sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        let (byte_size, nat_align) = lir_type_layout(ty);
        if byte_size == 0 {
            return Ok(self.b.const_null(spv_ty));
        }

        // Proven alignment: never claim more than known `align`/`align_mul` or natural alignment.
        let proven_align = prev_pow2_u32(align.max(align_mul).max(1)).min(nat_align.max(1));

        if let SpvPtrVal::PushSsbo {
            var_id,
            kind,
            offset,
            ..
        } = *ptr
        {
            return self.emit_push_ssbo_load(var_id, kind, offset, ty, spv_ty, atomic, atomic_sem);
        }

        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_load(
                tag,
                offset,
                candidates_idx,
                ty,
                spv_ty,
                align,
                align_mul,
                atomic,
                atomic_sem,
            );
        }

        if atomic {
            if byte_size == 4 {
                if let SpvPtrVal::Buffer {
                    base_va,
                    byte_len,
                    access,
                    offset,
                } = *ptr
                {
                    return self.emit_buf_atomic_load_u32(
                        base_va, byte_len, access, offset, ty, spv_ty, atomic_sem,
                    );
                }
                if let Some(loaded) =
                    self.try_emit_wg_atomic_load_u32(ptr, ty, spv_ty, atomic_sem)?
                {
                    return Ok(loaded);
                }
            } else if byte_size == 8 && self.caps.has_int64 {
                if let SpvPtrVal::Buffer {
                    base_va,
                    byte_len,
                    access,
                    offset,
                } = *ptr
                {
                    return self.emit_buf_atomic_load_u64(
                        base_va, byte_len, access, offset, ty, spv_ty, atomic_sem,
                    );
                }
            }
            return Err(AirError::Unsupported(format!(
                "unsupported atomic load width {byte_size}B in direct SPIR-V BDA"
            )));
        }

        // Fast aligned scalar/vector path for PhysicalStorageBuffer64 buffers.
        if let SpvPtrVal::Buffer {
            base_va,
            byte_len,
            access,
            offset,
        } = *ptr
        {
            if self.can_direct_phys_access(ty, byte_size, proven_align) {
                return self.emit_buf_direct_load(
                    base_va,
                    byte_len,
                    access,
                    offset,
                    ty,
                    spv_ty,
                    byte_size,
                    proven_align,
                );
            }
            // Coalesce aligned vec4<i8>, vec2<i8>, and 12B vec3 BDA loads to packed word loads.
            if let Some(coalesced) = self.try_emit_buf_coalesced_vec_load(
                base_va,
                byte_len,
                access,
                offset,
                ty,
                spv_ty,
                proven_align,
            )? {
                return Ok(coalesced);
            }
        }

        // Coalesced single-bounds-check vector/64b load for Workgroup / DynTg memory.
        if let Some(wg_vec) = self.try_emit_wg_vec_load(ptr, ty, spv_ty, proven_align)? {
            return Ok(wg_vec);
        }

        // General byte/word-decomposed load supporting all types, sub-word, and unaligned accesses.
        self.emit_generic_load(ptr, ty, spv_ty, proven_align)
    }

    /// Emit an overflow-safe bounds-checked store of `val` (of type `ty`) to `ptr`.
    /// Out-of-bounds or read-only stores are suppressed and NEVER clamp.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_store(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        val: Id,
        align: u32,
        align_mul: u32,
        atomic: bool,
        atomic_sem: LirAtomicSem,
    ) -> Result<(), AirError> {
        let (byte_size, nat_align) = lir_type_layout(ty);
        if byte_size == 0 {
            return Ok(());
        }
        let proven_align = prev_pow2_u32(align.max(align_mul).max(1)).min(nat_align.max(1));

        if let SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            kind,
            offset,
        } = *ptr
        {
            return self.emit_push_ssbo_store(
                var_id, read_only, kind, offset, ty, val, atomic, atomic_sem,
            );
        }

        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_store(
                tag,
                offset,
                candidates_idx,
                ty,
                val,
                align,
                align_mul,
                atomic,
                atomic_sem,
            );
        }

        if atomic {
            if byte_size == 4 {
                if let SpvPtrVal::Buffer {
                    base_va,
                    byte_len,
                    access,
                    offset,
                } = *ptr
                {
                    return self.emit_buf_atomic_store_u32(
                        base_va, byte_len, access, offset, ty, val, atomic_sem,
                    );
                }
                if self.try_emit_wg_atomic_store_u32(ptr, ty, val, atomic_sem)? {
                    return Ok(());
                }
            } else if byte_size == 8 && self.caps.has_int64 {
                if let SpvPtrVal::Buffer {
                    base_va,
                    byte_len,
                    access,
                    offset,
                } = *ptr
                {
                    return self.emit_buf_atomic_store_u64(
                        base_va, byte_len, access, offset, ty, val, atomic_sem,
                    );
                }
            }
            return Err(AirError::Unsupported(format!(
                "unsupported atomic store width {byte_size}B in direct SPIR-V BDA"
            )));
        }

        if let SpvPtrVal::Buffer {
            base_va,
            byte_len,
            access,
            offset,
        } = *ptr
        {
            if self.can_direct_phys_access(ty, byte_size, proven_align) {
                return self.emit_buf_direct_store(
                    base_va,
                    byte_len,
                    access,
                    offset,
                    ty,
                    val,
                    byte_size,
                    proven_align,
                );
            }
            if self.try_emit_buf_coalesced_vec_store(
                base_va,
                byte_len,
                access,
                offset,
                ty,
                val,
                proven_align,
            )? {
                return Ok(());
            }
            // Single-byte stores already perform their exact bounds check inside
            // `emit_rmw_masked_u32_word`; only wrap multi-byte decomposed stores upfront
            // so straddling writes never partially commit.
            if byte_size > 1 {
                let in_bounds = self.emit_buf_bounds_check(
                    base_va,
                    byte_len,
                    access,
                    offset,
                    u64::from(byte_size),
                    ROOT_BUF_ACCESS_WRITE,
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
                self.emit_generic_store(ptr, ty, val, proven_align)?;
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                return Ok(());
            }
            return self.emit_generic_store(ptr, ty, val, proven_align);
        }

        if self.try_emit_wg_vec_store(ptr, ty, val, proven_align)? {
            return Ok(());
        }

        self.emit_generic_store(ptr, ty, val, proven_align)
    }

    /// Emit bounds-checked 32-bit atomic RMW (suppressed and returns 0 when OOB).
    fn can_direct_phys_access(&self, ty: &LirType, _byte_size: u32, align: u32) -> bool {
        match ty {
            LirType::Int { bits: 8, .. } => self.caps.has_storage_8bit && self.caps.has_int8,
            LirType::Int { bits: 16, .. } => {
                self.caps.has_storage_16bit && self.caps.has_int16 && align >= 2
            }
            LirType::F16 => self.caps.has_float16 && self.caps.has_storage_16bit && align >= 2,
            LirType::Int { bits: 32, .. } | LirType::F32 => align >= 4,
            // VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314 requires Aligned >= scalar size (8).
            LirType::Int { bits: 64, .. } | LirType::F64 => align >= 8,
            LirType::Vec { elem, len } if *len == 2 || *len == 4 => {
                let (es, _) = lir_type_layout(elem);
                let ok_elem = matches!(
                    elem.as_ref(),
                    LirType::Int { bits: 32, .. } | LirType::F32 | LirType::Int { bits: 64, .. }
                ) || (matches!(elem.as_ref(), LirType::F16)
                    && self.caps.has_float16
                    && self.caps.has_storage_16bit)
                    || (matches!(elem.as_ref(), LirType::Int { bits: 16, .. })
                        && self.caps.has_int16
                        && self.caps.has_storage_16bit);
                let req_align = es.min(8);
                ok_elem && es > 0 && align >= req_align
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_emit_buf_coalesced_vec_load(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
        align: u32,
    ) -> Result<Option<Id>, AirError> {
        let LirType::Vec { elem, len } = ty else {
            return Ok(None);
        };
        let ty_u32 = self.b.ty_u32();
        // 1. Coalesce 4B-aligned vec4<i8> to one 32-bit BDA load.
        if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 4 && align >= 4 {
            let u32_lir = LirType::Int {
                bits: 32,
                signed: false,
            };
            let packed = self
                .emit_buf_direct_load(base_va, byte_len, access, offset, &u32_lir, ty_u32, 4, 4)?;
            let c_ff = self.b.const_u32(0xFF);
            let elem_spv = self.lower_type(elem)?;
            let mut lanes = Vec::with_capacity(4);
            for i in 0..4u32 {
                let shifted = if i == 0 {
                    packed
                } else {
                    let sh = self.b.const_u32(i * 8);
                    let s = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u32, s, packed, sh],
                    );
                    s
                };
                let byte32 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u32, byte32, shifted, c_ff],
                );
                let lane = if self.caps.has_int8 {
                    let b8 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[elem_spv, b8, byte32]);
                    b8
                } else {
                    byte32
                };
                lanes.push(lane);
            }
            let out = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_CONSTRUCT,
                &[spv_ty, out, lanes[0], lanes[1], lanes[2], lanes[3]],
            );
            return Ok(Some(out));
        }
        // 2. Coalesce 2B-aligned vec2<i8> to one 16-bit BDA load when storageBuffer16BitAccess is present.
        if matches!(elem.as_ref(), LirType::Int { bits: 8, .. })
            && *len == 2
            && align >= 2
            && self.caps.has_storage_16bit
            && self.caps.has_int16
        {
            let u16_lir = LirType::Int {
                bits: 16,
                signed: false,
            };
            let ty_u16 = self.b.ty_u16();
            let packed16 = self
                .emit_buf_direct_load(base_va, byte_len, access, offset, &u16_lir, ty_u16, 2, 2)?;
            let packed = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, packed, packed16]);
            let c_ff = self.b.const_u32(0xFF);
            let c8 = self.b.const_u32(8);
            let elem_spv = self.lower_type(elem)?;
            let b0_32 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_BITWISE_AND,
                &[ty_u32, b0_32, packed, c_ff],
            );
            let b1_32 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u32, b1_32, packed, c8],
            );
            let (l0, l1) = if self.caps.has_int8 {
                let x0 = self.b.alloc_id();
                let x1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[elem_spv, x0, b0_32]);
                push_inst(&mut self.body, OP_U_CONVERT, &[elem_spv, x1, b1_32]);
                (x0, x1)
            } else {
                (b0_32, b1_32)
            };
            let out = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_CONSTRUCT,
                &[spv_ty, out, l0, l1],
            );
            return Ok(Some(out));
        }
        // 3. Single upfront 12B bounds check for aligned vec3<f32>/vec3<i32> BDA loads.
        if matches!(elem.as_ref(), LirType::F32 | LirType::Int { bits: 32, .. })
            && *len == 3
            && align >= 4
        {
            let elem_spv = self.lower_type(elem)?;
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
            let c_zero = self.b.const_null(spv_ty);
            let res_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
            push_inst(&mut self.body, OP_STORE, &[res_var, c_zero]);

            let in_bounds = self.emit_buf_bounds_check(
                base_va,
                byte_len,
                access,
                offset,
                12,
                ROOT_BUF_ACCESS_READ,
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
            let base_eff = self.emit_add_u64(base_va, offset);
            let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, elem_spv);
            let mut lanes = [0u32; 3];
            for (i, slot) in lanes.iter_mut().enumerate() {
                let va_i = if i == 0 {
                    base_eff
                } else {
                    let c = self.b.const_u64((i as u64) * 4);
                    self.emit_add_u64(base_eff, c)
                };
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, va_i]);
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_LOAD,
                    &[elem_spv, v, p, MEM_ACCESS_ALIGNED, 4],
                );
                *slot = v;
            }
            let vec_val = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_CONSTRUCT,
                &[spv_ty, vec_val, lanes[0], lanes[1], lanes[2]],
            );
            push_inst(&mut self.body, OP_STORE, &[res_var, vec_val]);
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
            return Ok(Some(out));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_emit_buf_coalesced_vec_store(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
        align: u32,
    ) -> Result<bool, AirError> {
        let LirType::Vec { elem, len } = ty else {
            return Ok(false);
        };
        let ty_u32 = self.b.ty_u32();
        // 1. Coalesce 4B-aligned vec4<i8> to a single 32-bit BDA store.
        if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 4 && align >= 4 {
            let elem_spv = self.lower_type(elem)?;
            let c_ff = self.b.const_u32(0xFF);
            let mut packed: Id = 0;
            for i in 0..4u32 {
                let lane = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[elem_spv, lane, val, i],
                );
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
                    push_inst(
                        &mut self.body,
                        OP_BITWISE_OR,
                        &[ty_u32, next, packed, shifted],
                    );
                    packed = next;
                }
            }
            let u32_lir = LirType::Int {
                bits: 32,
                signed: false,
            };
            self.emit_buf_direct_store(base_va, byte_len, access, offset, &u32_lir, packed, 4, 4)?;
            return Ok(true);
        }
        // 2. Coalesce 2B-aligned vec2<i8> to one 16-bit BDA store when storageBuffer16BitAccess is present.
        if matches!(elem.as_ref(), LirType::Int { bits: 8, .. })
            && *len == 2
            && align >= 2
            && self.caps.has_storage_16bit
            && self.caps.has_int16
        {
            let elem_spv = self.lower_type(elem)?;
            let c_ff = self.b.const_u32(0xFF);
            let c8 = self.b.const_u32(8);
            let e0 = self.b.alloc_id();
            let e1 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_EXTRACT,
                &[elem_spv, e0, val, 0],
            );
            push_inst(
                &mut self.body,
                OP_COMPOSITE_EXTRACT,
                &[elem_spv, e1, val, 1],
            );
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
            let packed32 = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, packed32, b0, hi]);
            let ty_u16 = self.b.ty_u16();
            let packed16 = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, packed16, packed32]);
            let u16_lir = LirType::Int {
                bits: 16,
                signed: false,
            };
            self.emit_buf_direct_store(
                base_va, byte_len, access, offset, &u16_lir, packed16, 2, 2,
            )?;
            return Ok(true);
        }
        // 3. Single upfront 12B bounds check for aligned vec3<f32>/vec3<i32> BDA stores.
        if matches!(elem.as_ref(), LirType::F32 | LirType::Int { bits: 32, .. })
            && *len == 3
            && align >= 4
        {
            let elem_spv = self.lower_type(elem)?;
            let in_bounds = self.emit_buf_bounds_check(
                base_va,
                byte_len,
                access,
                offset,
                12,
                ROOT_BUF_ACCESS_WRITE,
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
            let base_eff = self.emit_add_u64(base_va, offset);
            let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, elem_spv);
            for i in 0..3u32 {
                let lane = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[elem_spv, lane, val, i],
                );
                let va_i = if i == 0 {
                    base_eff
                } else {
                    let c = self.b.const_u64(u64::from(i) * 4);
                    self.emit_add_u64(base_eff, c)
                };
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, va_i]);
                push_inst(&mut self.body, OP_STORE, &[p, lane, MEM_ACCESS_ALIGNED, 4]);
            }
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            return Ok(true);
        }
        Ok(false)
    }

    /// Overflow-safe buffer bounds check:
    /// `width <= byte_len && offset <= byte_len - width && (access & req_access) != 0 && base_va != 0`.
    pub(crate) fn emit_buf_bounds_check(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        width: u64,
        req_access: u32,
    ) -> Id {
        let ty_bool = self.b.ty_bool();
        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let c_w = self.b.const_u64(width);
        let c0_u64 = self.b.const_u64(0);
        let c0_u32 = self.b.const_u32(0);
        let c_req = self.b.const_u32(req_access);

        let ok_len = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_len, c_w, byte_len],
        );
        let max_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u64, max_off, byte_len, c_w]);
        let ok_off = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_off, offset, max_off],
        );

        let acc_masked = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, acc_masked, access, c_req],
        );
        let ok_acc = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_I_EQUAL,
            &[ty_bool, ok_acc, acc_masked, c_req],
        );
        let ok_va = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_I_NOT_EQUAL,
            &[ty_bool, ok_va, base_va, c0_u64],
        );
        let _ = c0_u32;

        let ab = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, ab, ok_len, ok_off],
        );
        let cd = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, cd, ok_acc, ok_va],
        );
        let all = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, all, ab, cd]);
        all
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_buf_direct_load(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
        byte_size: u32,
        align: u32,
    ) -> Result<Id, AirError> {
        self.mark_storage_caps(ty);
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
        let c_zero = self.b.const_null(spv_ty);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c_zero]);

        let in_bounds = self.emit_buf_bounds_check(
            base_va,
            byte_len,
            access,
            offset,
            u64::from(byte_size),
            ROOT_BUF_ACCESS_READ,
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
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, spv_ty);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let loaded = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[spv_ty, loaded, p, MEM_ACCESS_ALIGNED, align.max(1)],
        );
        push_inst(&mut self.body, OP_STORE, &[res_var, loaded]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);

        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_buf_direct_store(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
        byte_size: u32,
        align: u32,
    ) -> Result<(), AirError> {
        self.mark_storage_caps(ty);
        let spv_ty = self.lower_type(ty)?;
        let in_bounds = self.emit_buf_bounds_check(
            base_va,
            byte_len,
            access,
            offset,
            u64::from(byte_size),
            ROOT_BUF_ACCESS_WRITE,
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
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, spv_ty);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        push_inst(
            &mut self.body,
            OP_STORE,
            &[p, val, MEM_ACCESS_ALIGNED, align.max(1)],
        );
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_buf_atomic_load_u32(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
        atomic_sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c0 = self.b.const_u32(0);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

        let in_bounds =
            self.emit_buf_bounds_check(base_va, byte_len, access, offset, 4, ROOT_BUF_ACCESS_READ);
        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, true, false));
        let loaded = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_ATOMIC_LOAD,
            &[ty_u32, loaded, p, c_scope, c_sem],
        );
        push_inst(&mut self.body, OP_STORE, &[res_var, loaded]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);

        let raw = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, raw, res_var]);
        self.bitcast_from_u32(ty, spv_ty, raw)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_buf_atomic_store_u32(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
        atomic_sem: LirAtomicSem,
    ) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let in_bounds =
            self.emit_buf_bounds_check(base_va, byte_len, access, offset, 4, ROOT_BUF_ACCESS_WRITE);
        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, false, true));
        push_inst(
            &mut self.body,
            crate::spv::OP_ATOMIC_STORE,
            &[p, c_scope, c_sem, u32_val],
        );
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(())
    }

    fn try_emit_wg_atomic_load_u32(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        spv_ty: Id,
        atomic_sem: LirAtomicSem,
    ) -> Result<Option<Id>, AirError> {
        let ty_u32 = self.b.ty_u32();
        let (wg_var, in_bounds, word_idx) = match *ptr {
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                let Some(v) = self.dyn_tg_var else {
                    return Ok(Some(self.b.const_null(spv_ty)));
                };
                let (ib, wi) = self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, 4);
                (v, ib, wi)
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset,
            } => {
                let (ib, wi) = self.emit_static_bounds_and_word(offset, 4, byte_size);
                (var_id, ib, wi)
            }
            _ => return Ok(None),
        };
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c0 = self.b.const_u32(0);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
        let p = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_wg, p, wg_var, word_idx],
        );
        let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, true, true, false));
        let loaded = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_ATOMIC_LOAD,
            &[ty_u32, loaded, p, c_scope, c_sem],
        );
        push_inst(&mut self.body, OP_STORE, &[res_var, loaded]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);

        let raw = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, raw, res_var]);
        Ok(Some(self.bitcast_from_u32(ty, spv_ty, raw)?))
    }

    fn try_emit_wg_atomic_store_u32(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        val: Id,
        atomic_sem: LirAtomicSem,
    ) -> Result<bool, AirError> {
        let ty_u32 = self.b.ty_u32();
        let (wg_var, in_bounds, word_idx) = match *ptr {
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                let Some(v) = self.dyn_tg_var else {
                    return Ok(true);
                };
                let (ib, wi) = self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, 4);
                (v, ib, wi)
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset,
            } => {
                let (ib, wi) = self.emit_static_bounds_and_word(offset, 4, byte_size);
                (var_id, ib, wi)
            }
            _ => return Ok(false),
        };
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
        let p = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_wg, p, wg_var, word_idx],
        );
        let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, true, false, true));
        push_inst(
            &mut self.body,
            crate::spv::OP_ATOMIC_STORE,
            &[p, c_scope, c_sem, u32_val],
        );
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(true)
    }

    fn prepare_wg_vec_access<'t>(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &'t LirType,
        align: u32,
    ) -> Option<WgVecAccess<'t>> {
        if align < 4 {
            return None;
        }
        let (word_count, elem_ty_opt) = match ty {
            LirType::Vec { elem, len }
                if matches!(elem.as_ref(), LirType::F32 | LirType::Int { bits: 32, .. })
                    && matches!(*len, 2..=4) =>
            {
                (u32::from(*len), Some(elem.as_ref()))
            }
            LirType::Int { bits: 64, .. } | LirType::F64 => (2u32, None),
            _ => return None,
        };
        let byte_size = word_count * 4;
        match *ptr {
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                if sz < byte_size {
                    return Some(WgVecAccess::AlwaysOob);
                }
                let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, byte_size, sz);
                Some(WgVecAccess::Ready {
                    wg_var: var_id,
                    in_bounds,
                    word_idx,
                    word_count,
                    elem_ty_opt,
                    can_branchless: true,
                })
            }
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                let Some(wg_var) = self.dyn_tg_var else {
                    return Some(WgVecAccess::AlwaysOob);
                };
                let (in_bounds, word_idx) =
                    self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, byte_size);
                Some(WgVecAccess::Ready {
                    wg_var,
                    in_bounds,
                    word_idx,
                    word_count,
                    elem_ty_opt,
                    can_branchless: false,
                })
            }
            _ => None,
        }
    }

    fn try_emit_wg_vec_load(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        spv_ty: Id,
        align: u32,
    ) -> Result<Option<Id>, AirError> {
        let (wg_var, in_bounds, word_idx, word_count, elem_ty_opt, can_branchless) =
            match self.prepare_wg_vec_access(ptr, ty, align) {
                None => return Ok(None),
                Some(WgVecAccess::AlwaysOob) => return Ok(Some(self.b.const_null(spv_ty))),
                Some(WgVecAccess::Ready {
                    wg_var,
                    in_bounds,
                    word_idx,
                    word_count,
                    elem_ty_opt,
                    can_branchless,
                }) => (
                    wg_var,
                    in_bounds,
                    word_idx,
                    word_count,
                    elem_ty_opt,
                    can_branchless,
                ),
            };
        let ty_u32 = self.b.ty_u32();
        let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
        let c0 = self.b.const_u32(0);

        let mut words = Vec::with_capacity(word_count as usize);
        if can_branchless {
            let safe_base = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SELECT,
                &[ty_u32, safe_base, in_bounds, word_idx, c0],
            );
            for i in 0..word_count {
                let idx = if i == 0 {
                    safe_base
                } else {
                    let ci = self.b.const_u32(i);
                    let s = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, s, safe_base, ci]);
                    s
                };
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, idx]);
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
                words.push(w);
            }
        } else {
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
            let mut vars = Vec::with_capacity(word_count as usize);
            for _ in 0..word_count {
                let v = self.b.alloc_id();
                push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, v, SC_FUNCTION]);
                push_inst(&mut self.body, OP_STORE, &[v, c0]);
                vars.push(v);
            }
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[in_bounds, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            for (i, &v) in vars.iter().enumerate() {
                let idx = if i == 0 {
                    word_idx
                } else {
                    let ci = self.b.const_u32(i as u32);
                    let s = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, s, word_idx, ci]);
                    s
                };
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, idx]);
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
                push_inst(&mut self.body, OP_STORE, &[v, w]);
            }
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            for v in vars {
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, v]);
                words.push(w);
            }
        }

        let built = if let Some(elem) = elem_ty_opt {
            let elem_spv = self.lower_type(elem)?;
            let mut lanes = Vec::with_capacity(words.len());
            for w in words {
                lanes.push(self.bitcast_from_u32(elem, elem_spv, w)?);
            }
            let out = self.b.alloc_id();
            let mut ops = vec![spv_ty, out];
            ops.extend(lanes);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            out
        } else {
            let ty_u64 = self.b.ty_u64();
            let lo64 = self.b.alloc_id();
            let hi64 = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, lo64, words[0]]);
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, hi64, words[1]]);
            let c32 = self.b.const_u64(32);
            let sh = self.b.alloc_id();
            push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh, hi64, c32]);
            let combined = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u64, combined, lo64, sh]);
            if matches!(ty, LirType::F64) {
                let f = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[spv_ty, f, combined]);
                f
            } else {
                combined
            }
        };

        if can_branchless {
            let zero = self.b.const_null(spv_ty);
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECT, &[spv_ty, out, in_bounds, built, zero]);
            Ok(Some(out))
        } else {
            Ok(Some(built))
        }
    }

    fn try_emit_wg_vec_store(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        val: Id,
        align: u32,
    ) -> Result<bool, AirError> {
        let (wg_var, in_bounds, word_idx, word_count, elem_ty_opt) =
            match self.prepare_wg_vec_access(ptr, ty, align) {
                None => return Ok(false),
                Some(WgVecAccess::AlwaysOob) => return Ok(true),
                Some(WgVecAccess::Ready {
                    wg_var,
                    in_bounds,
                    word_idx,
                    word_count,
                    elem_ty_opt,
                    ..
                }) => (wg_var, in_bounds, word_idx, word_count, elem_ty_opt),
            };
        let ty_u32 = self.b.ty_u32();

        let mut words = Vec::with_capacity(word_count as usize);
        if let Some(elem) = elem_ty_opt {
            let elem_spv = self.lower_type(elem)?;
            for i in 0..word_count {
                let lane = self.b.alloc_id();
                push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, lane, val, i]);
                words.push(self.bitcast_to_u32(elem, lane)?);
            }
        } else {
            let ty_u64 = self.b.ty_u64();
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
            words.push(lo);
            words.push(hi);
        }

        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
        for (i, w) in words.into_iter().enumerate() {
            let idx = if i == 0 {
                word_idx
            } else {
                let ci = self.b.const_u32(i as u32);
                let s = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[ty_u32, s, word_idx, ci]);
                s
            };
            let p = self.b.alloc_id();
            push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, idx]);
            push_inst(&mut self.body, OP_STORE, &[p, w]);
        }
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(true)
    }

    fn emit_generic_load(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        spv_ty: Id,
        align: u32,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::Bool => {
                let b = self.emit_load_u8_raw(ptr)?;
                let ty_bool = self.b.ty_bool();
                let c0 = self.b.const_u32(0);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_NOT_EQUAL, &[ty_bool, out, b, c0]);
                Ok(out)
            }
            LirType::Int { bits: 8, .. } => {
                let b = self.emit_load_u8_raw(ptr)?;
                if self.caps.has_int8 {
                    let ty_u8 = self.b.ty_u8();
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, out, b]);
                    Ok(out)
                } else {
                    Ok(b)
                }
            }
            LirType::Int { bits: 16, .. } => {
                let w = self.emit_load_u16_raw(ptr)?;
                if self.caps.has_int16 {
                    let ty_u16 = self.b.ty_u16();
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, out, w]);
                    Ok(out)
                } else {
                    Ok(w)
                }
            }
            LirType::F16 => {
                let bits16 = self.emit_load_u16_raw(ptr)?;
                self.unpack_f16_from_u32(bits16)
            }
            LirType::BF16 => {
                let bits16 = self.emit_load_u16_raw(ptr)?;
                let ty_u32 = self.b.ty_u32();
                let ty_f32 = self.b.ty_f32();
                let c16 = self.b.const_u32(16);
                let sh = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, sh, bits16, c16],
                );
                let f = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[ty_f32, f, sh]);
                Ok(f)
            }
            LirType::Int { bits: 32, .. } | LirType::F32 => {
                let w = self.emit_load_u32_word_any(ptr, align >= 4)?;
                self.bitcast_from_u32(ty, spv_ty, w)
            }
            LirType::Int { bits: 64, .. } | LirType::F64 => {
                let lo = self.emit_load_u32_word_any(ptr, align >= 4)?;
                let p_hi = self.offset_ptr_const(ptr, 4);
                let hi = self.emit_load_u32_word_any(&p_hi, align >= 4)?;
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
                if matches!(ty, LirType::F64) {
                    let f = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[spv_ty, f, combined]);
                    Ok(f)
                } else {
                    Ok(combined)
                }
            }
            LirType::Vec { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let mut elems = Vec::with_capacity(*len as usize);
                for i in 0..(*len as u32) {
                    let ep = self.offset_ptr_const(ptr, (i * es) as i64);
                    elems.push(self.emit_load(
                        &ep,
                        elem,
                        align.min(es),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
                    )?);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(elems);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            LirType::Array { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let mut elems = Vec::with_capacity(*len as usize);
                for i in 0..*len {
                    let ep = self.offset_ptr_const(ptr, (i * es) as i64);
                    elems.push(self.emit_load(
                        &ep,
                        elem,
                        align.min(es),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
                    )?);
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
                    let fp = self.offset_ptr_const(ptr, off as i64);
                    fvals.push(self.emit_load(
                        &fp,
                        fty,
                        align.min(fal),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
                    )?);
                    off += fsz;
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(fvals);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            _ => Ok(self.b.const_null(spv_ty)),
        }
    }

    fn emit_generic_store(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        val: Id,
        align: u32,
    ) -> Result<(), AirError> {
        match ty {
            LirType::Bool => {
                let ty_u32 = self.b.ty_u32();
                let c1 = self.b.const_u32(1);
                let c0 = self.b.const_u32(0);
                let b = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    crate::spv::OP_SELECT,
                    &[ty_u32, b, val, c1, c0],
                );
                self.emit_store_u8_raw(ptr, b, true)
            }
            LirType::Int { bits: 8, .. } => {
                let v32 = if self.caps.has_int8 {
                    let ty_u32 = self.b.ty_u32();
                    let u = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
                    u
                } else {
                    val
                };
                self.emit_store_u8_raw(ptr, v32, true)
            }
            LirType::Int { bits: 16, .. } => {
                let v32 = if self.caps.has_int16 {
                    let ty_u32 = self.b.ty_u32();
                    let u = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
                    u
                } else {
                    val
                };
                self.emit_store_u16_raw(ptr, v32)
            }
            LirType::F16 => {
                let bits16 = self.pack_f16_to_u32(val)?;
                self.emit_store_u16_raw(ptr, bits16)
            }
            LirType::BF16 => {
                let hi = self.emit_bf16_round_to_u32(val);
                self.emit_store_u16_raw(ptr, hi)
            }
            LirType::Int { bits: 32, .. } | LirType::F32 => {
                let w = self.bitcast_to_u32(ty, val)?;
                self.emit_store_u32_word_any(ptr, w, align >= 4)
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
                self.emit_store_u32_word_any(ptr, lo, align >= 4)?;
                let p_hi = self.offset_ptr_const(ptr, 4);
                self.emit_store_u32_word_any(&p_hi, hi, align >= 4)
            }
            LirType::Vec { elem, len } => {
                let (es, _) = lir_type_layout(elem);
                let elem_spv = self.lower_type(elem)?;
                for i in 0..(*len as u32) {
                    let e = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[elem_spv, e, val, i]);
                    let ep = self.offset_ptr_const(ptr, (i * es) as i64);
                    self.emit_store(
                        &ep,
                        elem,
                        e,
                        align.min(es),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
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
                    let ep = self.offset_ptr_const(ptr, (i * es) as i64);
                    self.emit_store(
                        &ep,
                        elem,
                        e,
                        align.min(es),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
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
                    let fp = self.offset_ptr_const(ptr, off as i64);
                    self.emit_store(
                        &fp,
                        fty,
                        e,
                        align.min(fal),
                        1,
                        false,
                        LirAtomicSem::RELAXED,
                    )?;
                    off += fsz;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Load a single byte (zero-extended to `u32`) from any pointer space.
    /// Uses direct 1-byte BDA load when `has_storage_8bit && has_int8` so odd tail bytes are exact.
    fn emit_load_u8_raw(&mut self, ptr: &SpvPtrVal) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        if self.caps.has_storage_8bit && self.caps.has_int8 {
            if let SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } = *ptr
            {
                self.b.add_capability(CAP_STORAGE_BUFFER_8BIT);
                let ty_u8 = self.b.ty_u8();
                let u8_ty = LirType::Int {
                    bits: 8,
                    signed: false,
                };
                let b = self
                    .emit_buf_direct_load(base_va, byte_len, access, offset, &u8_ty, ty_u8, 1, 1)?;
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, out, b]);
                return Ok(out);
            }
        }
        let c3 = self.b.const_u32(3);
        let c_ff = self.b.const_u32(0xFF);
        let word = self.emit_load_aligned_word_at_byte_ptr(ptr, 1)?;
        let byte_off = self.ptr_byte_offset_u32(ptr);
        let lane = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, lane, byte_off, c3],
        );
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
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, out, shifted, c_ff],
        );
        Ok(out)
    }

    fn emit_load_u16_raw(&mut self, ptr: &SpvPtrVal) -> Result<Id, AirError> {
        let b0 = self.emit_load_u8_raw(ptr)?;
        let p1 = self.offset_ptr_const(ptr, 1);
        let b1 = self.emit_load_u8_raw(&p1)?;
        let ty_u32 = self.b.ty_u32();
        let c8 = self.b.const_u32(8);
        let hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi, b1, c8]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, out, b0, hi]);
        Ok(out)
    }

    fn emit_load_u32_word_any(&mut self, ptr: &SpvPtrVal, aligned4: bool) -> Result<Id, AirError> {
        if aligned4 {
            return self.emit_load_aligned_word_at_byte_ptr(ptr, 4);
        }
        let lo = self.emit_load_u16_raw(ptr)?;
        let p2 = self.offset_ptr_const(ptr, 2);
        let hi = self.emit_load_u16_raw(&p2)?;
        let ty_u32 = self.b.ty_u32();
        let c16 = self.b.const_u32(16);
        let hi_sh = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, hi_sh, hi, c16],
        );
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, out, lo, hi_sh]);
        Ok(out)
    }

    /// Store a single byte (`u32` low 8 bits) using direct 1B BDA store when `has_storage_8bit`,
    /// or 32-bit relaxed atomic AND/OR RMW fallback when `!has_storage_8bit` or on Workgroup memory.
    fn emit_store_u8_raw(
        &mut self,
        ptr: &SpvPtrVal,
        val_u32: Id,
        allow_coalesce: bool,
    ) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        if self.caps.has_storage_8bit && self.caps.has_int8 {
            if let SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } = *ptr
            {
                self.b.add_capability(CAP_STORAGE_BUFFER_8BIT);
                let ty_u8 = self.b.ty_u8();
                let u8_ty = LirType::Int {
                    bits: 8,
                    signed: false,
                };
                let b8 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, b8, val_u32]);
                return self
                    .emit_buf_direct_store(base_va, byte_len, access, offset, &u8_ty, b8, 1, 1);
            }
        }
        let c3 = self.b.const_u32(3);
        let c_ff = self.b.const_u32(0xFF);
        let byte_off = self.ptr_byte_offset_u32(ptr);
        let lane = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, lane, byte_off, c3],
        );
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
        let masked_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, masked_val, val_u32, c_ff],
        );
        let ins = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, ins, masked_val, shift],
        );
        self.emit_rmw_masked_u32_word(ptr, mask, ins, 1, allow_coalesce)
    }

    fn emit_store_u16_raw(&mut self, ptr: &SpvPtrVal, val_u32: Id) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        let c8 = self.b.const_u32(8);
        self.emit_store_u8_raw(ptr, val_u32, false)?;
        let hi = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, hi, val_u32, c8],
        );
        let p1 = self.offset_ptr_const(ptr, 1);
        self.emit_store_u8_raw(&p1, hi, false)
    }

    fn emit_store_u32_word_any(
        &mut self,
        ptr: &SpvPtrVal,
        val_u32: Id,
        aligned4: bool,
    ) -> Result<(), AirError> {
        if aligned4 {
            return self.emit_store_aligned_word_at_byte_ptr(ptr, val_u32);
        }
        let ty_u32 = self.b.ty_u32();
        let c16 = self.b.const_u32(16);
        self.emit_store_u16_raw(ptr, val_u32)?;
        let hi = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, hi, val_u32, c16],
        );
        let p2 = self.offset_ptr_const(ptr, 2);
        self.emit_store_u16_raw(&p2, hi)
    }

    fn emit_load_aligned_word_at_byte_ptr(
        &mut self,
        ptr: &SpvPtrVal,
        check_width: u32,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let c0 = self.b.const_u32(0);

        match *ptr {
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } => {
                let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
                let res_var = self.b.alloc_id();
                push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
                push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

                let ty_u64 = self.b.ty_u64();
                let c_mask = self.b.const_u64(!3u64);
                let aligned_off = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u64, aligned_off, offset, c_mask],
                );
                let in_bounds = self.emit_buf_bounds_check(
                    base_va,
                    byte_len,
                    access,
                    aligned_off,
                    4,
                    ROOT_BUF_ACCESS_READ,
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
                let eff_va = self.emit_add_u64(base_va, aligned_off);
                let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
                let w = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_LOAD,
                    &[ty_u32, w, p, MEM_ACCESS_ALIGNED, 4],
                );
                push_inst(&mut self.body, OP_STORE, &[res_var, w]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);

                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, out, res_var]);
                Ok(out)
            }
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                let Some(wg_var) = self.dyn_tg_var else {
                    return Ok(c0);
                };
                // Branchless word load: `dyn_tg_pool` always has >= 1 word so clamping OOB index
                // to 0 and zeroing via OpSelect avoids control-flow branches inside tight loops.
                let (in_bounds, word_idx) =
                    self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, check_width);
                let safe_idx = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, safe_idx, in_bounds, word_idx, c0],
                );
                let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg, p, wg_var, safe_idx],
                );
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, in_bounds, w, c0]);
                Ok(out)
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => Ok(self.emit_array_word_load_branchless(
                var_id,
                SC_WORKGROUP,
                sz,
                offset,
                check_width,
            )),
            SpvPtrVal::PrivateConst {
                var_id,
                byte_size: sz,
                offset,
            } => Ok(self.emit_array_word_load_branchless(
                var_id,
                SC_PRIVATE,
                sz,
                offset,
                check_width,
            )),
            SpvPtrVal::Local {
                var_id,
                byte_size: sz,
                offset,
            } => Ok(self.emit_array_word_load_branchless(
                var_id,
                SC_FUNCTION,
                sz,
                offset,
                check_width,
            )),
            SpvPtrVal::Tagged { .. }
            | SpvPtrVal::PushSsbo { .. }
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. }
            | SpvPtrVal::Null => Ok(c0),
        }
    }

    fn emit_store_aligned_word_at_byte_ptr(
        &mut self,
        ptr: &SpvPtrVal,
        val_u32: Id,
    ) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        match *ptr {
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } => {
                let ty_u64 = self.b.ty_u64();
                let c_mask = self.b.const_u64(!3u64);
                let aligned_off = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u64, aligned_off, offset, c_mask],
                );
                let in_bounds = self.emit_buf_bounds_check(
                    base_va,
                    byte_len,
                    access,
                    aligned_off,
                    4,
                    ROOT_BUF_ACCESS_WRITE,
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
                let eff_va = self.emit_add_u64(base_va, aligned_off);
                let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
                push_inst(
                    &mut self.body,
                    OP_STORE,
                    &[p, val_u32, MEM_ACCESS_ALIGNED, 4],
                );
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                if let Some(wg_var) = self.dyn_tg_var {
                    let (in_bounds, word_idx) =
                        self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, 4);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[in_bounds, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let ptr_wg = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
                    let p = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_wg, p, wg_var, word_idx],
                    );
                    push_inst(&mut self.body, OP_STORE, &[p, val_u32]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                self.emit_array_word_store(var_id, SC_WORKGROUP, sz, offset, val_u32);
            }
            SpvPtrVal::Local {
                var_id,
                byte_size: sz,
                offset,
            } => {
                self.emit_array_word_store(var_id, SC_FUNCTION, sz, offset, val_u32);
            }
            SpvPtrVal::PrivateConst { .. }
            | SpvPtrVal::Tagged { .. }
            | SpvPtrVal::PushSsbo { .. }
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. }
            | SpvPtrVal::Null => {}
        }
        Ok(())
    }

    /// Dynamic threadgroup bounds check using pre-clamped `tg_len`
    /// (`tg_base + tg_len <= min(dyn_tg_total_bytes, dyn_tg_total_words * 4)` established at entry).
    pub(crate) fn emit_dyn_tg_bounds_and_word(
        &mut self,
        tg_base: Id,
        tg_len: Id,
        offset: Id,
        width: u32,
    ) -> (Id, Id) {
        debug_assert!(width >= 1);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_w = self.b.const_u32(width);
        let c2 = self.b.const_u32(2);

        // width <= tg_len && offset <= tg_len - width
        let ok_len = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_len, c_w, tg_len],
        );
        let max_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u32, max_off, tg_len, c_w]);
        let ok_off = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN_EQUAL,
            &[ty_bool, ok_off, offset, max_off],
        );

        let abs_byte = if self.b.lookup_const_u32(offset) == Some(0) {
            tg_base
        } else {
            let s = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_ADD, &[ty_u32, s, tg_base, offset]);
            s
        };
        let word_idx = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, word_idx, abs_byte, c2],
        );

        let all = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, all, ok_len, ok_off],
        );
        (all, word_idx)
    }

    pub(crate) fn emit_static_bounds_and_word(
        &mut self,
        offset: Id,
        width: u32,
        byte_size: u32,
    ) -> (Id, Id) {
        debug_assert!(width >= 1);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        if let Some(off_c) = self.b.lookup_const_u32(offset) {
            let in_bounds = byte_size >= width && off_c <= byte_size - width;
            return (self.b.const_bool(in_bounds), self.b.const_u32(off_c >> 2));
        }
        let c2 = self.b.const_u32(2);
        let word_idx = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, word_idx, offset, c2],
        );
        if byte_size < width {
            return (self.b.const_bool(false), word_idx);
        }
        // `offset <= byte_size - width` already implies `(offset >> 2) < byte_size.div_ceil(4)`
        // for all `byte_size >= width >= 1`. Emit strict `offset < (byte_size - width + 1)`
        // so NIR upper-bound analysis folds boundary-tight indices.
        let excl_lim = byte_size - width + 1;
        let ok_off = self.b.alloc_id();
        let c_lim = self.b.const_u32(excl_lim);
        push_inst(
            &mut self.body,
            OP_U_LESS_THAN,
            &[ty_bool, ok_off, offset, c_lim],
        );
        (ok_off, word_idx)
    }

    fn emit_array_word_load_branchless(
        &mut self,
        var_id: Id,
        storage_class: u32,
        byte_size: u32,
        offset: Id,
        check_width: u32,
    ) -> Id {
        let ty_u32 = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        if let Some(off_c) = self.b.lookup_const_u32(offset) {
            if byte_size < check_width || off_c > byte_size - check_width {
                return c0;
            }
            let ptr_sc = self.b.ty_ptr(storage_class, ty_u32);
            let idx = self.b.const_u32(off_c >> 2);
            let p = self.b.alloc_id();
            push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_sc, p, var_id, idx]);
            let w = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
            return w;
        }
        let (in_bounds, word_idx) =
            self.emit_static_bounds_and_word(offset, check_width, byte_size);
        // Every static Workgroup / PrivateConst / Local array has >= 1 word so index 0 is valid.
        let safe_idx = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SELECT,
            &[ty_u32, safe_idx, in_bounds, word_idx, c0],
        );
        let ptr_sc = self.b.ty_ptr(storage_class, ty_u32);
        let p = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_sc, p, var_id, safe_idx],
        );
        let w = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, in_bounds, w, c0]);
        out
    }

    fn emit_array_word_store(
        &mut self,
        var_id: Id,
        storage_class: u32,
        byte_size: u32,
        offset: Id,
        val_u32: Id,
    ) {
        let ty_u32 = self.b.ty_u32();
        if let Some(off_c) = self.b.lookup_const_u32(offset) {
            if byte_size < 4 || off_c > byte_size - 4 {
                return;
            }
            let ptr_sc = self.b.ty_ptr(storage_class, ty_u32);
            let idx = self.b.const_u32(off_c >> 2);
            let p = self.b.alloc_id();
            push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_sc, p, var_id, idx]);
            push_inst(&mut self.body, OP_STORE, &[p, val_u32]);
            return;
        }
        let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, 4, byte_size);
        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_then, lbl_merge],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let ptr_sc = self.b.ty_ptr(storage_class, ty_u32);
        let p = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_sc, p, var_id, word_idx],
        );
        push_inst(&mut self.body, OP_STORE, &[p, val_u32]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
    }

    fn mark_storage_caps(&mut self, ty: &LirType) {
        match ty {
            LirType::Int { bits: 8, .. } => self.b.add_capability(CAP_STORAGE_BUFFER_8BIT),
            LirType::Int { bits: 16, .. } | LirType::F16 => {
                self.b.add_capability(CAP_STORAGE_BUFFER_16BIT)
            }
            LirType::Vec { elem, .. } => self.mark_storage_caps(elem),
            _ => {}
        }
    }

    fn ptr_byte_offset_u32(&mut self, ptr: &SpvPtrVal) -> Id {
        let ty_u32 = self.b.ty_u32();
        match *ptr {
            SpvPtrVal::PushSsbo { offset, kind, .. } => self.push_ssbo_offset_low_u32(offset, kind),
            SpvPtrVal::Buffer { offset, .. } => {
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, offset]);
                u
            }
            SpvPtrVal::DynTg {
                tg_base, offset, ..
            } => {
                let sum = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, tg_base, offset]);
                sum
            }
            SpvPtrVal::StaticWg { offset, .. }
            | SpvPtrVal::PrivateConst { offset, .. }
            | SpvPtrVal::Local { offset, .. }
            | SpvPtrVal::Tagged { offset, .. } => offset,
            SpvPtrVal::Null
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. } => self.b.const_u32(0),
        }
    }

    pub(crate) fn bitcast_to_u32(&mut self, ty: &LirType, val: Id) -> Result<Id, AirError> {
        match ty {
            LirType::Int { bits: 32, .. } => Ok(val),
            LirType::F32 => {
                let ty_u32 = self.b.ty_u32();
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[ty_u32, out, val]);
                Ok(out)
            }
            _ => Err(AirError::Unsupported(format!(
                "cannot bitcast {ty:?} to u32"
            ))),
        }
    }

    pub(crate) fn bitcast_from_u32(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        val: Id,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::Int { bits: 32, .. } => Ok(val),
            LirType::F32 => {
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[spv_ty, out, val]);
                Ok(out)
            }
            _ => Err(AirError::Unsupported(format!(
                "cannot bitcast u32 to {ty:?}"
            ))),
        }
    }

    pub(crate) fn unpack_f16_from_u32(&mut self, bits16_u32: Id) -> Result<Id, AirError> {
        if self.caps.has_float16 && self.caps.has_int16 {
            let ty_u16 = self.b.ty_u16();
            let ty_f16 = self.b.ty_f16();
            let u16v = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, u16v, bits16_u32]);
            let f16v = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[ty_f16, f16v, u16v]);
            return Ok(f16v);
        }
        // Use GLSL.std.450 UnpackHalf2x16 (opcode 62) -> extract x.
        let ty_f32 = self.b.ty_f32();
        let ty_v2 = self.b.ty_vec(ty_f32, 2);
        let pair = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_EXT_INST,
            &[ty_v2, pair, self.b.glsl_ext_id, 62, bits16_u32],
        );
        let f = self.b.alloc_id();
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_f32, f, pair, 0]);
        if self.caps.has_float16 {
            let ty_f16 = self.b.ty_f16();
            let h = self.b.alloc_id();
            push_inst(&mut self.body, OP_F_CONVERT, &[ty_f16, h, f]);
            Ok(h)
        } else {
            Ok(f)
        }
    }

    pub(crate) fn pack_f16_to_u32(&mut self, val: Id) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        if self.caps.has_float16 && self.caps.has_int16 {
            let ty_u16 = self.b.ty_u16();
            let u16v = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[ty_u16, u16v, val]);
            let u32v = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u32v, u16v]);
            return Ok(u32v);
        }
        let ty_f32 = self.b.ty_f32();
        let f32v = if self.caps.has_float16 {
            let f = self.b.alloc_id();
            push_inst(&mut self.body, OP_F_CONVERT, &[ty_f32, f, val]);
            f
        } else {
            val
        };
        let c0 = self.b.const_f32(0.0);
        let ty_v2 = self.b.ty_vec(ty_f32, 2);
        let pair = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2, pair, f32v, c0],
        );
        // GLSL.std.450 PackHalf2x16 = opcode 58
        let packed = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_EXT_INST,
            &[ty_u32, packed, self.b.glsl_ext_id, 58, pair],
        );
        let c_ffff = self.b.const_u32(0xFFFF);
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, out, packed, c_ffff],
        );
        Ok(out)
    }
}
