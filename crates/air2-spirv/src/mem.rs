// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounds-checked PhysicalStorageBuffer64, dynamic threadgroup, static workgroup,
//! private constant, and function-local memory lowering for `air2-spirv`.

use air2_core::error::AirError;
use air2_core::{ROOT_BUF_ACCESS_READ, ROOT_BUF_ACCESS_WRITE};
use air2_lower::{lir_type_layout, LirType};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, CAP_STORAGE_BUFFER_16BIT, CAP_STORAGE_BUFFER_8BIT, MEM_ACCESS_ALIGNED,
    MEM_SEM_ACQUIRE, MEM_SEM_RELEASE, MEM_SEM_UNIFORM_MEM, MEM_SEM_WORKGROUP_MEM, OP_ACCESS_CHAIN,
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_F_CONVERT, OP_I_ADD,
    OP_I_EQUAL, OP_I_NOT_EQUAL, OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_U_CONVERT, OP_U_LESS_THAN,
    OP_U_LESS_THAN_EQUAL, OP_VARIABLE, SCOPE_DEVICE, SCOPE_WORKGROUP, SC_FUNCTION,
    SC_PHYSICAL_STORAGE_BUFFER, SC_PRIVATE, SC_WORKGROUP,
};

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
            elem_kind,
            offset,
            ..
        } = *ptr
        {
            return self.emit_push_ssbo_load(var_id, elem_kind, offset, ty, spv_ty, atomic);
        }

        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_load(tag, offset, candidates_idx, ty, spv_ty, align, align_mul, atomic);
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
                        base_va, byte_len, access, offset, ty, spv_ty,
                    );
                }
                if let Some(loaded) = self.try_emit_wg_atomic_load_u32(ptr, ty, spv_ty)? {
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
                        base_va, byte_len, access, offset, ty, spv_ty,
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
                    base_va, byte_len, access, offset, ty, spv_ty, byte_size, proven_align,
                );
            }
        }

        // General byte/word-decomposed load supporting all types, sub-word, and unaligned accesses.
        self.emit_generic_load(ptr, ty, spv_ty, proven_align)
    }

    /// Emit an overflow-safe bounds-checked store of `val` (of type `ty`) to `ptr`.
    /// Out-of-bounds or read-only stores are suppressed and NEVER clamp.
    pub(crate) fn emit_store(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        val: Id,
        align: u32,
        align_mul: u32,
        atomic: bool,
    ) -> Result<(), AirError> {
        let (byte_size, nat_align) = lir_type_layout(ty);
        if byte_size == 0 {
            return Ok(());
        }
        let proven_align = prev_pow2_u32(align.max(align_mul).max(1)).min(nat_align.max(1));

        if let SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            elem_kind,
            offset,
        } = *ptr
        {
            return self.emit_push_ssbo_store(var_id, read_only, elem_kind, offset, ty, val, atomic);
        }

        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_store(tag, offset, candidates_idx, ty, val, align, align_mul, atomic);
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
                        base_va, byte_len, access, offset, ty, val,
                    );
                }
                if self.try_emit_wg_atomic_store_u32(ptr, ty, val)? {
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
                        base_va, byte_len, access, offset, ty, val,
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
                    base_va, byte_len, access, offset, ty, val, byte_size, proven_align,
                );
            }
            // Guard decomposed multi-word buffer store upfront so straddling stores never partially commit.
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
                    && self.caps.has_storage_16bit);
                let req_align = es.min(8);
                ok_elem && es > 0 && align >= req_align
            }
            _ => false,
        }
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
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_len, c_w, byte_len]);
        let max_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u64, max_off, byte_len, c_w]);
        let ok_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_off, offset, max_off]);

        let acc_masked = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, acc_masked, access, c_req]);
        let ok_acc = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, ok_acc, acc_masked, c_req]);
        let ok_va = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_NOT_EQUAL, &[ty_bool, ok_va, base_va, c0_u64]);
        let _ = c0_u32;

        let ab = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, ab, ok_len, ok_off]);
        let cd = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, cd, ok_acc, ok_va]);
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

    fn emit_buf_atomic_load_u32(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c0 = self.b.const_u32(0);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

        let in_bounds = self.emit_buf_bounds_check(
            base_va,
            byte_len,
            access,
            offset,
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
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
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

    fn emit_buf_atomic_store_u32(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let in_bounds = self.emit_buf_bounds_check(
            base_va,
            byte_len,
            access,
            offset,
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
        let eff_va = self.emit_add_u64(base_va, offset);
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u32);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_UNIFORM_MEM);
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
        push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, word_idx]);
        let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_WORKGROUP_MEM);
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
        push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, word_idx]);
        let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_WORKGROUP_MEM);
        push_inst(
            &mut self.body,
            crate::spv::OP_ATOMIC_STORE,
            &[p, c_scope, c_sem, u32_val],
        );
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
                push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, bits16, c16]);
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
                push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, sh, hi64, c32]);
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
                    elems.push(self.emit_load(&ep, elem, align.min(es), 1, false)?);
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
                    elems.push(self.emit_load(&ep, elem, align.min(es), 1, false)?);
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
                    fvals.push(self.emit_load(&fp, fty, align.min(fal), 1, false)?);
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
                push_inst(&mut self.body, crate::spv::OP_SELECT, &[ty_u32, b, val, c1, c0]);
                self.emit_store_u8_raw(ptr, b)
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
                self.emit_store_u8_raw(ptr, v32)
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
                push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u64, hi64, bits64, c32]);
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
                    self.emit_store(&ep, elem, e, align.min(es), 1, false)?;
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
                    self.emit_store(&ep, elem, e, align.min(es), 1, false)?;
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
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[fspv, e, val, i as u32]);
                    let fp = self.offset_ptr_const(ptr, off as i64);
                    self.emit_store(&fp, fty, e, align.min(fal), 1, false)?;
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
                let b = self.emit_buf_direct_load(
                    base_va, byte_len, access, offset, &u8_ty, ty_u8, 1, 1,
                )?;
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, out, b]);
                return Ok(out);
            }
        }
        let c3 = self.b.const_u32(3);
        let c8 = self.b.const_u32(8);
        let c_ff = self.b.const_u32(0xFF);
        let word = self.emit_load_aligned_word_at_byte_ptr(ptr, 1, !self.caps.has_storage_8bit)?;
        let byte_off = self.ptr_byte_offset_u32(ptr);
        let lane = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lane, byte_off, c3]);
        let shift = self.b.alloc_id();
        push_inst(&mut self.body, crate::spv::OP_I_MUL, &[ty_u32, shift, lane, c8]);
        let shifted = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, shift]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, out, shifted, c_ff]);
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
            return self.emit_load_aligned_word_at_byte_ptr(ptr, 4, false);
        }
        let lo = self.emit_load_u16_raw(ptr)?;
        let p2 = self.offset_ptr_const(ptr, 2);
        let hi = self.emit_load_u16_raw(&p2)?;
        let ty_u32 = self.b.ty_u32();
        let c16 = self.b.const_u32(16);
        let hi_sh = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_sh, hi, c16]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, out, lo, hi_sh]);
        Ok(out)
    }

    /// Store a single byte (`u32` low 8 bits) using direct 1B BDA store when `has_storage_8bit`,
    /// or 32-bit atomic CAS RMW fallback when `!has_storage_8bit` or on Workgroup memory.
    fn emit_store_u8_raw(&mut self, ptr: &SpvPtrVal, val_u32: Id) -> Result<(), AirError> {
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
                return self.emit_buf_direct_store(
                    base_va, byte_len, access, offset, &u8_ty, b8, 1, 1,
                );
            }
        }
        let c3 = self.b.const_u32(3);
        let c8 = self.b.const_u32(8);
        let c_ff = self.b.const_u32(0xFF);
        let byte_off = self.ptr_byte_offset_u32(ptr);
        let lane = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lane, byte_off, c3]);
        let shift = self.b.alloc_id();
        push_inst(&mut self.body, crate::spv::OP_I_MUL, &[ty_u32, shift, lane, c8]);
        let mask = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, mask, c_ff, shift]);
        let masked_val = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, masked_val, val_u32, c_ff]);
        let ins = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ins, masked_val, shift]);
        self.emit_rmw_masked_u32_word(ptr, mask, ins, 1)
    }

    fn emit_store_u16_raw(&mut self, ptr: &SpvPtrVal, val_u32: Id) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        let c8 = self.b.const_u32(8);
        self.emit_store_u8_raw(ptr, val_u32)?;
        let hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, hi, val_u32, c8]);
        let p1 = self.offset_ptr_const(ptr, 1);
        self.emit_store_u8_raw(&p1, hi)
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
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, hi, val_u32, c16]);
        let p2 = self.offset_ptr_const(ptr, 2);
        self.emit_store_u16_raw(&p2, hi)
    }

    fn emit_load_aligned_word_at_byte_ptr(
        &mut self,
        ptr: &SpvPtrVal,
        check_width: u32,
        atomic_subword_read: bool,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c0 = self.b.const_u32(0);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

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
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u64, aligned_off, offset, c_mask]);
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
                if atomic_subword_read {
                    let c_scope = self.b.const_u32(SCOPE_DEVICE);
                    let c_sem = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
                    push_inst(&mut self.body, crate::spv::OP_ATOMIC_LOAD, &[ty_u32, w, p, c_scope, c_sem]);
                } else {
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p, MEM_ACCESS_ALIGNED, 4]);
                }
                push_inst(&mut self.body, OP_STORE, &[res_var, w]);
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
                        self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, check_width);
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
                    push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, word_idx]);
                    let w = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
                    push_inst(&mut self.body, OP_STORE, &[res_var, w]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                self.emit_array_word_load(var_id, SC_WORKGROUP, sz, offset, check_width, res_var);
            }
            SpvPtrVal::PrivateConst {
                var_id,
                byte_size: sz,
                offset,
            } => {
                self.emit_array_word_load(var_id, SC_PRIVATE, sz, offset, check_width, res_var);
            }
            SpvPtrVal::Local {
                var_id,
                byte_size: sz,
                offset,
            } => {
                self.emit_array_word_load(var_id, SC_FUNCTION, sz, offset, check_width, res_var);
            }
            SpvPtrVal::Tagged { .. }
            | SpvPtrVal::PushSsbo { .. }
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. }
            | SpvPtrVal::Null => {}
        }

        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, out, res_var]);
        Ok(out)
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
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u64, aligned_off, offset, c_mask]);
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
                    push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_wg, p, wg_var, word_idx]);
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

    /// 32-bit atomic CAS masked RMW fallback for sub-word writes when `!has_storage_8bit` or on TG.
    pub(crate) fn emit_dyn_tg_bounds_and_word(
        &mut self,
        tg_base: Id,
        tg_len: Id,
        offset: Id,
        width: u32,
    ) -> (Id, Id) {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_w = self.b.const_u32(width);
        let c2 = self.b.const_u32(2);
        let total = self.dyn_tg_total_bytes.unwrap_or_else(|| self.b.const_u32(0));

        // width <= tg_len && offset <= tg_len - width
        let ok_len = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_len, c_w, tg_len]);
        let max_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u32, max_off, tg_len, c_w]);
        let ok_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_off, offset, max_off]);

        // tg_base <= total && offset <= total - tg_base && width <= total - tg_base - offset
        let ok_base = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_base, tg_base, total]);
        let rem0 = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u32, rem0, total, tg_base]);
        let ok_tot_len = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_tot_len, c_w, rem0]);
        let rem1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_SUB, &[ty_u32, rem1, rem0, c_w]);
        let ok_tot_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_tot_off, offset, rem1]);

        let abs_byte = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, abs_byte, tg_base, offset]);
        let word_idx = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, abs_byte, c2]);
        let total_words = self.dyn_tg_total_words.unwrap_or_else(|| self.b.const_u32(0));
        let ok_word = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok_word, word_idx, total_words]);

        let a = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, a, ok_len, ok_off]);
        let b1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, b1, ok_base, ok_tot_len]);
        let b2 = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, b2, ok_tot_off, ok_word]);
        let b = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, b, b1, b2]);
        let all = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, all, a, b]);
        (all, word_idx)
    }

    pub(crate) fn emit_static_bounds_and_word(&mut self, offset: Id, width: u32, byte_size: u32) -> (Id, Id) {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c2 = self.b.const_u32(2);
        let word_idx = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, offset, c2]);
        if byte_size < width {
            return (self.b.const_bool(false), word_idx);
        }
        let max_off = self.b.const_u32(byte_size - width);
        let ok_off = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN_EQUAL, &[ty_bool, ok_off, offset, max_off]);
        let words = byte_size.div_ceil(4).max(1);
        let c_words = self.b.const_u32(words);
        let ok_word = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok_word, word_idx, c_words]);
        let all = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, all, ok_off, ok_word]);
        (all, word_idx)
    }

    fn emit_array_word_load(
        &mut self,
        var_id: Id,
        storage_class: u32,
        byte_size: u32,
        offset: Id,
        check_width: u32,
        res_var: Id,
    ) {
        let ty_u32 = self.b.ty_u32();
        let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, check_width, byte_size);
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
        push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_sc, p, var_id, word_idx]);
        let w = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, w, p]);
        push_inst(&mut self.body, OP_STORE, &[res_var, w]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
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
        push_inst(&mut self.body, OP_ACCESS_CHAIN, &[ptr_sc, p, var_id, word_idx]);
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
            SpvPtrVal::PushSsbo { offset, .. } | SpvPtrVal::Buffer { offset, .. } => {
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
            | SpvPtrVal::AccelStruct { .. } => {
                self.b.const_u32(0)
            }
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

    pub(crate) fn bitcast_from_u32(&mut self, ty: &LirType, spv_ty: Id, val: Id) -> Result<Id, AirError> {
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

    fn unpack_f16_from_u32(&mut self, bits16_u32: Id) -> Result<Id, AirError> {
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

    fn pack_f16_to_u32(&mut self, val: Id) -> Result<Id, AirError> {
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
        push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &[ty_v2, pair, f32v, c0]);
        // GLSL.std.450 PackHalf2x16 = opcode 58
        let packed = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_EXT_INST,
            &[ty_u32, packed, self.b.glsl_ext_id, 58, pair],
        );
        let c_ffff = self.b.const_u32(0xFFFF);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, out, packed, c_ffff]);
        Ok(out)
    }
}
