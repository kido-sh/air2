// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounds-checked atomic RMW, CAS, masked sub-word CAS fallback, and memcopy/memset lowering.

use air2_core::air_ir::AtomicRmwOp;
use air2_core::error::AirError;
use air2_core::{ROOT_BUF_ACCESS_READ, ROOT_BUF_ACCESS_WRITE};
use air2_lower::{lir_type_layout, LirType, LirValId};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, CAP_INT64_ATOMICS, GLSL_FMAX, GLSL_FMIN, MEM_SEM_ACQUIRE,
    MEM_SEM_ACQUIRE_RELEASE, MEM_SEM_NONE, MEM_SEM_RELEASE, MEM_SEM_UNIFORM_MEM,
    MEM_SEM_WORKGROUP_MEM, OP_ACCESS_CHAIN, OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE,
    OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD, OP_ATOMIC_I_SUB, OP_ATOMIC_LOAD, OP_ATOMIC_OR,
    OP_ATOMIC_STORE, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN, OP_ATOMIC_U_MAX, OP_ATOMIC_U_MIN,
    OP_ATOMIC_XOR, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_CONVERT_U_TO_PTR, OP_EXT_INST, OP_F_ADD, OP_F_SUB, OP_I_EQUAL, OP_LABEL, OP_LOAD,
    OP_LOOP_MERGE, OP_NOT, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_STORE,
    OP_U_CONVERT, OP_VARIABLE, SCOPE_DEVICE, SCOPE_WORKGROUP, SC_FUNCTION,
    SC_PHYSICAL_STORAGE_BUFFER, SC_WORKGROUP,
};

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn emit_atomic_rmw(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        op: AtomicRmwOp,
        val: Id,
    ) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        let (byte_size, _) = lir_type_layout(ty);
        if byte_size != 4 {
            return Err(AirError::Unsupported(format!(
                "only 32-bit atomic RMW is supported in direct SPIR-V BDA (got {byte_size}B)"
            )));
        }
        if let SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            offset,
            ..
        } = *ptr
        {
            return self.emit_push_ssbo_atomic_rmw(var_id, read_only, offset, ty, spv_ty, op, val);
        }
        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_atomic_rmw(tag, offset, candidates_idx, ty, spv_ty, op, val);
        }
        let is_float = matches!(ty, LirType::F32);
        let u32_val = self.bitcast_to_u32(ty, val)?;
        let ty_u32 = self.b.ty_u32();
        let ptr_fn_u32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c0 = self.b.const_u32(0);
        let res_var = self.b.alloc_id();
        push_inst(
            &mut self.vars,
            OP_VARIABLE,
            &[ptr_fn_u32, res_var, SC_FUNCTION],
        );
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

        match *ptr {
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } => {
                let in_bounds = self.emit_buf_bounds_check(
                    base_va,
                    byte_len,
                    access,
                    offset,
                    4,
                    ROOT_BUF_ACCESS_READ | ROOT_BUF_ACCESS_WRITE,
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
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(p, op, val, SCOPE_DEVICE, MEM_SEM_UNIFORM_MEM)?
                } else {
                    self.emit_spv_atomic_op(
                        p,
                        op,
                        u32_val,
                        SCOPE_DEVICE,
                        MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM,
                    )
                };
                push_inst(&mut self.body, OP_STORE, &[res_var, old]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => {
                let Some(wg_var) = self.dyn_tg_var else {
                    return Ok(self.b.const_null(spv_ty));
                };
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
                let ptr_wg_u32 = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_u32, p, wg_var, word_idx],
                );
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(
                        p,
                        op,
                        val,
                        SCOPE_WORKGROUP,
                        MEM_SEM_WORKGROUP_MEM,
                    )?
                } else {
                    self.emit_spv_atomic_op(
                        p,
                        op,
                        u32_val,
                        SCOPE_WORKGROUP,
                        MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM,
                    )
                };
                push_inst(&mut self.body, OP_STORE, &[res_var, old]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, 4, sz);
                let lbl_then = self.b.alloc_id();
                let lbl_merge = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                push_inst(
                    &mut self.body,
                    OP_BRANCH_CONDITIONAL,
                    &[in_bounds, lbl_then, lbl_merge],
                );
                push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                let ptr_wg_u32 = self.b.ty_ptr(SC_WORKGROUP, ty_u32);
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_wg_u32, p, var_id, word_idx],
                );
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(
                        p,
                        op,
                        val,
                        SCOPE_WORKGROUP,
                        MEM_SEM_WORKGROUP_MEM,
                    )?
                } else {
                    self.emit_spv_atomic_op(
                        p,
                        op,
                        u32_val,
                        SCOPE_WORKGROUP,
                        MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM,
                    )
                };
                push_inst(&mut self.body, OP_STORE, &[res_var, old]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            SpvPtrVal::Local { .. }
            | SpvPtrVal::PrivateConst { .. }
            | SpvPtrVal::Tagged { .. }
            | SpvPtrVal::PushSsbo { .. }
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. }
            | SpvPtrVal::Null => {
                return Ok(self.b.const_null(spv_ty));
            }
        }

        let loaded = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, loaded, res_var]);
        self.bitcast_from_u32(ty, spv_ty, loaded)
    }

    /// Emit bounds-checked 32-bit atomic compare-exchange updating `*expected_ptr` on mismatch.
    pub(crate) fn emit_atomic_cas(
        &mut self,
        ptr: &SpvPtrVal,
        expected_ptr: &SpvPtrVal,
        ty: &LirType,
        desired: Id,
    ) -> Result<Id, AirError> {
        let (byte_size, _) = lir_type_layout(ty);
        if byte_size != 4 {
            return Err(AirError::Unsupported(format!(
                "only 32-bit atomic CAS is supported in direct SPIR-V BDA (got {byte_size}B)"
            )));
        }
        if let SpvPtrVal::PushSsbo {
            var_id,
            read_only,
            offset,
            ..
        } = *ptr
        {
            return self.emit_push_ssbo_atomic_cas(
                var_id,
                read_only,
                offset,
                expected_ptr,
                ty,
                desired,
            );
        }
        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self.emit_tagged_atomic_cas(
                tag,
                offset,
                candidates_idx,
                expected_ptr,
                ty,
                desired,
            );
        }
        let exp_val = self.emit_load(expected_ptr, ty, 4, 4, false)?;
        let exp_u32 = self.bitcast_to_u32(ty, exp_val)?;
        let des_u32 = self.bitcast_to_u32(ty, desired)?;

        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let ptr_fn_bool = self.b.ty_ptr(SC_FUNCTION, ty_bool);
        let ptr_fn_u32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c_false = self.b.const_bool(false);

        let v_ok = self.b.alloc_id();
        let v_old = self.b.alloc_id();
        push_inst(
            &mut self.vars,
            OP_VARIABLE,
            &[ptr_fn_bool, v_ok, SC_FUNCTION],
        );
        push_inst(
            &mut self.vars,
            OP_VARIABLE,
            &[ptr_fn_u32, v_old, SC_FUNCTION],
        );
        push_inst(&mut self.body, OP_STORE, &[v_ok, c_false]);
        push_inst(&mut self.body, OP_STORE, &[v_old, exp_u32]);

        match *ptr {
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } => {
                let in_bounds = self.emit_buf_bounds_check(
                    base_va,
                    byte_len,
                    access,
                    offset,
                    4,
                    ROOT_BUF_ACCESS_READ | ROOT_BUF_ACCESS_WRITE,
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
                let c_sem_eq = self
                    .b
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM);
                let c_sem_neq = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
                let prev = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[
                        ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32,
                    ],
                );
                let eq = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, prev, exp_u32]);
                push_inst(&mut self.body, OP_STORE, &[v_ok, eq]);
                push_inst(&mut self.body, OP_STORE, &[v_old, prev]);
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
                    let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
                    let c_sem_eq = self
                        .b
                        .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM);
                    let c_sem_neq = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_WORKGROUP_MEM);
                    let prev = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[
                            ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32,
                        ],
                    );
                    let eq = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, prev, exp_u32]);
                    push_inst(&mut self.body, OP_STORE, &[v_ok, eq]);
                    push_inst(&mut self.body, OP_STORE, &[v_old, prev]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, 4, sz);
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
                    &[ptr_wg, p, var_id, word_idx],
                );
                let c_scope = self.b.const_u32(SCOPE_WORKGROUP);
                let c_sem_eq = self
                    .b
                    .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEM);
                let c_sem_neq = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_WORKGROUP_MEM);
                let prev = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[
                        ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32,
                    ],
                );
                let eq = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, prev, exp_u32]);
                push_inst(&mut self.body, OP_STORE, &[v_ok, eq]);
                push_inst(&mut self.body, OP_STORE, &[v_old, prev]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            _ => {}
        }

        let new_exp_u32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, new_exp_u32, v_old]);
        let spv_ty = self.lower_type(ty)?;
        let new_exp = self.bitcast_from_u32(ty, spv_ty, new_exp_u32)?;
        self.emit_store(expected_ptr, ty, new_exp, 4, 4, false)?;
        let ok = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_bool, ok, v_ok]);
        // Apple AIR atomic cmpxchg returns i32: 0 on exchange success, 1 on failure/OOB.
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let rc = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, rc, ok, c0, c1]);
        Ok(rc)
    }

    pub(crate) fn emit_memcopy(
        &mut self,
        dst: &SpvPtrVal,
        src: &SpvPtrVal,
        len: u32,
        is_memmove: bool,
        dst_align4: bool,
        src_align4: bool,
    ) -> Result<(), AirError> {
        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        let u8_ty = LirType::Int {
            bits: 8,
            signed: false,
        };
        let dst_wa = if dst_align4 { 4 } else { 1 };
        let src_wa = if src_align4 { 4 } else { 1 };
        let words = len / 4;
        if is_memmove {
            let mut word_buf = Vec::with_capacity(words as usize);
            for wi in 0..words {
                let sp = self.offset_ptr_const(src, (wi * 4) as i64);
                word_buf.push(self.emit_load(&sp, &u32_ty, src_wa, src_wa, false)?);
            }
            let mut tail_buf = Vec::new();
            for bi in (words * 4)..len {
                let sp = self.offset_ptr_const(src, bi as i64);
                tail_buf.push(self.emit_load(&sp, &u8_ty, 1, 1, false)?);
            }
            for (wi, w) in word_buf.into_iter().enumerate() {
                let dp = self.offset_ptr_const(dst, (wi as i64) * 4);
                self.emit_store(&dp, &u32_ty, w, dst_wa, dst_wa, false)?;
            }
            for (ti, b) in tail_buf.into_iter().enumerate() {
                let dp = self.offset_ptr_const(dst, (words * 4) as i64 + ti as i64);
                self.emit_store(&dp, &u8_ty, b, 1, 1, false)?;
            }
        } else {
            for wi in 0..words {
                let off = (wi * 4) as i64;
                let sp = self.offset_ptr_const(src, off);
                let dp = self.offset_ptr_const(dst, off);
                let w = self.emit_load(&sp, &u32_ty, src_wa, src_wa, false)?;
                self.emit_store(&dp, &u32_ty, w, dst_wa, dst_wa, false)?;
            }
            for bi in (words * 4)..len {
                let off = bi as i64;
                let sp = self.offset_ptr_const(src, off);
                let dp = self.offset_ptr_const(dst, off);
                let b = self.emit_load(&sp, &u8_ty, 1, 1, false)?;
                self.emit_store(&dp, &u8_ty, b, 1, 1, false)?;
            }
        }
        Ok(())
    }

    pub(crate) fn emit_memset(
        &mut self,
        dst: &SpvPtrVal,
        byte_val_id: LirValId,
        len: u32,
        dst_align4: bool,
    ) -> Result<(), AirError> {
        let bv = self.eval_val(byte_val_id)?;
        let ty_u32 = self.b.ty_u32();
        let bv_u32 = self.coerce_int_to_u32(bv, byte_val_id)?;
        let c_ff = self.b.const_u32(0xFF);
        let b8 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, b8, bv_u32, c_ff]);
        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        let u8_ty = LirType::Int {
            bits: 8,
            signed: false,
        };
        let dst_wa = if dst_align4 { 4 } else { 1 };
        let words = len / 4;
        if words > 0 {
            let c8 = self.b.const_u32(8);
            let c16 = self.b.const_u32(16);
            let s8 = self.b.alloc_id();
            push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, s8, b8, c8]);
            let b16 = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, b16, b8, s8]);
            let s16 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SHIFT_LEFT_LOGICAL,
                &[ty_u32, s16, b16, c16],
            );
            let w32 = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, w32, b16, s16]);
            for wi in 0..words {
                let dp = self.offset_ptr_const(dst, (wi * 4) as i64);
                self.emit_store(&dp, &u32_ty, w32, dst_wa, dst_wa, false)?;
            }
        }
        for bi in (words * 4)..len {
            let dp = self.offset_ptr_const(dst, bi as i64);
            let b_val = if self.caps.has_int8 {
                let ty_u8 = self.b.ty_u8();
                let narrowed = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u8, narrowed, b8]);
                narrowed
            } else {
                b8
            };
            self.emit_store(&dp, &u8_ty, b_val, 1, 1, false)?;
        }
        Ok(())
    }

    /// Perform a relaxed masked sub-word read-modify-write via `OpAtomicOr` followed by
    /// `OpAtomicAnd(inv_mask | ins)` so adjacent bytes are untouched and idempotent writes
    /// never expose a transient zero state (concurrent racing writes to the same byte may
    /// still interleave bits, which is UB in Metal anyway).
    fn emit_masked_word_rmw(&mut self, p: Id, inv_mask: Id, ins: Id, scope: u32) {
        let ty_u32 = self.b.ty_u32();
        let keep = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, keep, inv_mask, ins],
        );
        self.emit_spv_atomic_op(p, AtomicRmwOp::Or, ins, scope, MEM_SEM_NONE);
        self.emit_spv_atomic_op(p, AtomicRmwOp::And, keep, scope, MEM_SEM_NONE);
    }

    pub(crate) fn emit_rmw_masked_u32_word(
        &mut self,
        ptr: &SpvPtrVal,
        mask: Id,
        ins: Id,
        width: u32,
    ) -> Result<(), AirError> {
        let ty_u32 = self.b.ty_u32();
        let inv_mask = self.b.alloc_id();
        push_inst(&mut self.body, OP_NOT, &[ty_u32, inv_mask, mask]);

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
                    ROOT_BUF_ACCESS_READ | ROOT_BUF_ACCESS_WRITE,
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
                self.emit_masked_word_rmw(p, inv_mask, ins, SCOPE_DEVICE);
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
                        self.emit_dyn_tg_bounds_and_word(tg_base, tg_len, offset, width);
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
                    self.emit_masked_word_rmw(p, inv_mask, ins, SCOPE_WORKGROUP);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            SpvPtrVal::StaticWg {
                var_id,
                byte_size: sz,
                offset,
            } => {
                let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, width, sz);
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
                    &[ptr_wg, p, var_id, word_idx],
                );
                self.emit_masked_word_rmw(p, inv_mask, ins, SCOPE_WORKGROUP);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
            }
            SpvPtrVal::Local {
                var_id,
                byte_size: sz,
                offset,
            } => {
                let (in_bounds, word_idx) = self.emit_static_bounds_and_word(offset, width, sz);
                let lbl_then = self.b.alloc_id();
                let lbl_merge = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                push_inst(
                    &mut self.body,
                    OP_BRANCH_CONDITIONAL,
                    &[in_bounds, lbl_then, lbl_merge],
                );
                push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_fn, p, var_id, word_idx],
                );
                let old = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_u32, old, p]);
                let cleared = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u32, cleared, old, inv_mask],
                );
                let next = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, next, cleared, ins]);
                push_inst(&mut self.body, OP_STORE, &[p, next]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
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

    pub(crate) fn emit_buf_atomic_load_u64(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_INT64_ATOMICS);
        let ty_u64 = self.b.ty_u64();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u64);
        let c0 = self.b.const_u64(0);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);

        let in_bounds =
            self.emit_buf_bounds_check(base_va, byte_len, access, offset, 8, ROOT_BUF_ACCESS_READ);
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
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u64);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM);
        let w = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ATOMIC_LOAD,
            &[ty_u64, w, p, c_scope, c_sem],
        );
        push_inst(&mut self.body, OP_STORE, &[res_var, w]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);

        let out_u64 = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u64, out_u64, res_var]);
        if matches!(ty, LirType::F64) {
            let f = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[spv_ty, f, out_u64]);
            Ok(f)
        } else {
            Ok(out_u64)
        }
    }

    pub(crate) fn emit_buf_atomic_store_u64(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
    ) -> Result<(), AirError> {
        self.b.add_capability(CAP_INT64_ATOMICS);
        let ty_u64 = self.b.ty_u64();
        let val_u64 = if matches!(ty, LirType::F64) {
            let u = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[ty_u64, u, val]);
            u
        } else {
            val
        };
        let in_bounds =
            self.emit_buf_bounds_check(base_va, byte_len, access, offset, 8, ROOT_BUF_ACCESS_WRITE);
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
        let ptr_phys = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u64);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_CONVERT_U_TO_PTR, &[ptr_phys, p, eff_va]);
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_UNIFORM_MEM);
        push_inst(
            &mut self.body,
            OP_ATOMIC_STORE,
            &[p, c_scope, c_sem, val_u64],
        );
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(())
    }

    pub(crate) fn emit_float_atomic_cas_loop(
        &mut self,
        ptr_u32: Id,
        op: AtomicRmwOp,
        val_f32: Id,
        scope: u32,
        mem_mask: u32,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let ty_bool = self.b.ty_bool();
        let ptr_fn_u32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let c_scope = self.b.const_u32(scope);
        let c_sem_eq = self.b.const_u32(MEM_SEM_ACQUIRE_RELEASE | mem_mask);
        let c_sem_acq = self.b.const_u32(MEM_SEM_ACQUIRE | mem_mask);

        let cur_var = self.b.alloc_id();
        push_inst(
            &mut self.vars,
            OP_VARIABLE,
            &[ptr_fn_u32, cur_var, SC_FUNCTION],
        );
        let init_old = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ATOMIC_LOAD,
            &[ty_u32, init_old, ptr_u32, c_scope, c_sem_acq],
        );
        push_inst(&mut self.body, OP_STORE, &[cur_var, init_old]);

        let lbl_hdr = self.b.alloc_id();
        let lbl_body = self.b.alloc_id();
        let lbl_cont = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_BRANCH, &[lbl_hdr]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_hdr]);
        push_inst(&mut self.body, OP_LOOP_MERGE, &[lbl_merge, lbl_cont, 0]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_body]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_body]);
        let old_u32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, old_u32, cur_var]);
        let old_f32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[ty_f32, old_f32, old_u32]);
        let next_f32 = self.b.alloc_id();
        match op {
            AtomicRmwOp::Add => push_inst(
                &mut self.body,
                OP_F_ADD,
                &[ty_f32, next_f32, old_f32, val_f32],
            ),
            AtomicRmwOp::Sub => push_inst(
                &mut self.body,
                OP_F_SUB,
                &[ty_f32, next_f32, old_f32, val_f32],
            ),
            AtomicRmwOp::Min | AtomicRmwOp::UMin => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[
                    ty_f32,
                    next_f32,
                    self.b.glsl_ext_id,
                    GLSL_FMIN,
                    old_f32,
                    val_f32,
                ],
            ),
            AtomicRmwOp::Max | AtomicRmwOp::UMax => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[
                    ty_f32,
                    next_f32,
                    self.b.glsl_ext_id,
                    GLSL_FMAX,
                    old_f32,
                    val_f32,
                ],
            ),
            _ => {
                return Err(AirError::Unsupported(format!(
                    "unsupported float atomic op {op:?} in direct SPIR-V BDA"
                )));
            }
        }
        let des_u32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[ty_u32, des_u32, next_f32]);
        let prev = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[
                ty_u32, prev, ptr_u32, c_scope, c_sem_eq, c_sem_acq, des_u32, old_u32,
            ],
        );
        push_inst(&mut self.body, OP_STORE, &[cur_var, prev]);
        let done = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, done, prev, old_u32]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[done, lbl_merge, lbl_cont],
        );

        push_inst(&mut self.body, OP_LABEL, &[lbl_cont]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_hdr]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        let ret = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, ret, cur_var]);
        Ok(ret)
    }

    pub(crate) fn with_ptr_offset(&mut self, cand: SpvPtrVal, offset: Id) -> SpvPtrVal {
        match cand {
            SpvPtrVal::StaticWg {
                var_id, byte_size, ..
            } => SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset,
            },
            SpvPtrVal::PrivateConst {
                var_id, byte_size, ..
            } => SpvPtrVal::PrivateConst {
                var_id,
                byte_size,
                offset,
            },
            SpvPtrVal::Local {
                var_id, byte_size, ..
            } => SpvPtrVal::Local {
                var_id,
                byte_size,
                offset,
            },
            SpvPtrVal::DynTg {
                tg_base, tg_len, ..
            } => SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            },
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                ..
            } => {
                let ty_u64 = self.b.ty_u64();
                let off64 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    crate::spv::OP_U_CONVERT,
                    &[ty_u64, off64, offset],
                );
                SpvPtrVal::Buffer {
                    base_va,
                    byte_len,
                    access,
                    offset: off64,
                }
            }
            SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                elem_kind,
                ..
            } => {
                let ty_u64 = self.b.ty_u64();
                let off64 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    crate::spv::OP_U_CONVERT,
                    &[ty_u64, off64, offset],
                );
                SpvPtrVal::PushSsbo {
                    var_id,
                    read_only,
                    elem_kind,
                    offset: off64,
                }
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_tagged_load(
        &mut self,
        tag: Id,
        offset: Id,
        candidates_idx: u32,
        ty: &LirType,
        spv_ty: Id,
        align: u32,
        align_mul: u32,
        atomic: bool,
    ) -> Result<Id, AirError> {
        let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        let c0 = self.b.const_null(spv_ty);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
        let ty_bool = self.b.ty_bool();
        for (idx, cand) in cands.into_iter().enumerate() {
            let c_idx = self.b.const_u32(idx as u32);
            let is_arm = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[is_arm, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            let arm_ptr = self.with_ptr_offset(cand, offset);
            let v = self.emit_load(&arm_ptr, ty, align, align_mul, atomic)?;
            push_inst(&mut self.body, OP_STORE, &[res_var, v]);
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        }
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_tagged_store(
        &mut self,
        tag: Id,
        offset: Id,
        candidates_idx: u32,
        ty: &LirType,
        val: Id,
        align: u32,
        align_mul: u32,
        atomic: bool,
    ) -> Result<(), AirError> {
        let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
        let ty_bool = self.b.ty_bool();
        for (idx, cand) in cands.into_iter().enumerate() {
            let c_idx = self.b.const_u32(idx as u32);
            let is_arm = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[is_arm, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            let arm_ptr = self.with_ptr_offset(cand, offset);
            self.emit_store(&arm_ptr, ty, val, align, align_mul, atomic)?;
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tagged_atomic_rmw(
        &mut self,
        tag: Id,
        offset: Id,
        candidates_idx: u32,
        ty: &LirType,
        spv_ty: Id,
        op: AtomicRmwOp,
        val: Id,
    ) -> Result<Id, AirError> {
        let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        let c0 = self.b.const_null(spv_ty);
        push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
        let ty_bool = self.b.ty_bool();
        for (idx, cand) in cands.into_iter().enumerate() {
            let c_idx = self.b.const_u32(idx as u32);
            let is_arm = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[is_arm, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            let arm_ptr = self.with_ptr_offset(cand, offset);
            let v = self.emit_atomic_rmw(&arm_ptr, ty, op, val)?;
            push_inst(&mut self.body, OP_STORE, &[res_var, v]);
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        }
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
        Ok(out)
    }

    fn emit_tagged_atomic_cas(
        &mut self,
        tag: Id,
        offset: Id,
        candidates_idx: u32,
        expected_ptr: &SpvPtrVal,
        ty: &LirType,
        desired: Id,
    ) -> Result<Id, AirError> {
        let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
        let ty_u32 = self.b.ty_u32();
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let res_var = self.b.alloc_id();
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        let c1 = self.b.const_u32(1);
        push_inst(&mut self.body, OP_STORE, &[res_var, c1]);
        let ty_bool = self.b.ty_bool();
        for (idx, cand) in cands.into_iter().enumerate() {
            let c_idx = self.b.const_u32(idx as u32);
            let is_arm = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
            let lbl_then = self.b.alloc_id();
            let lbl_merge = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[is_arm, lbl_then, lbl_merge],
            );
            push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
            let arm_ptr = self.with_ptr_offset(cand, offset);
            let v = self.emit_atomic_cas(&arm_ptr, expected_ptr, ty, desired)?;
            push_inst(&mut self.body, OP_STORE, &[res_var, v]);
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        }
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_u32, out, res_var]);
        Ok(out)
    }

    pub(crate) fn emit_spv_atomic_op(
        &mut self,
        ptr: Id,
        op: AtomicRmwOp,
        val_u32: Id,
        scope: u32,
        sem: u32,
    ) -> Id {
        let ty_u32 = self.b.ty_u32();
        let c_scope = self.b.const_u32(scope);
        let c_sem = self.b.const_u32(sem);
        let opcode = match op {
            AtomicRmwOp::Xchg => OP_ATOMIC_EXCHANGE,
            AtomicRmwOp::Add => OP_ATOMIC_I_ADD,
            AtomicRmwOp::Sub => OP_ATOMIC_I_SUB,
            AtomicRmwOp::And => OP_ATOMIC_AND,
            AtomicRmwOp::Or => OP_ATOMIC_OR,
            AtomicRmwOp::Xor => OP_ATOMIC_XOR,
            AtomicRmwOp::Min => OP_ATOMIC_S_MIN,
            AtomicRmwOp::Max => OP_ATOMIC_S_MAX,
            AtomicRmwOp::UMin => OP_ATOMIC_U_MIN,
            AtomicRmwOp::UMax => OP_ATOMIC_U_MAX,
        };
        let old = self.b.alloc_id();
        push_inst(
            &mut self.body,
            opcode,
            &[ty_u32, old, ptr, c_scope, c_sem, val_u32],
        );
        old
    }
}
