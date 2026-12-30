// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounds-checked atomic RMW, CAS, masked sub-word CAS fallback, and memcopy/memset lowering.

use air2_core::air_ir::AtomicRmwOp;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_core::{ROOT_BUF_ACCESS_READ, ROOT_BUF_ACCESS_WRITE};
use air2_lower::{lir_type_layout, LirAtomicOrder, LirAtomicSem, LirType, LirValId};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_BALLOT,
    CAP_GROUP_NON_UNIFORM_SHUFFLE, CAP_INT64_ATOMICS, GLSL_FMAX, GLSL_FMIN, MEM_ACCESS_ALIGNED,
    MEM_SEM_ACQUIRE, MEM_SEM_ACQUIRE_RELEASE, MEM_SEM_IMAGE_MEM, MEM_SEM_NONE, MEM_SEM_RELEASE,
    MEM_SEM_UNIFORM_MEM, MEM_SEM_WORKGROUP_MEM, OP_ACCESS_CHAIN, OP_ATOMIC_AND,
    OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE, OP_ATOMIC_I_ADD, OP_ATOMIC_I_SUB,
    OP_ATOMIC_LOAD, OP_ATOMIC_OR, OP_ATOMIC_STORE, OP_ATOMIC_S_MAX, OP_ATOMIC_S_MIN,
    OP_ATOMIC_U_MAX, OP_ATOMIC_U_MIN, OP_ATOMIC_XOR, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR,
    OP_EXT_INST, OP_F_ADD, OP_F_SUB, OP_GROUP_NON_UNIFORM_BALLOT,
    OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, OP_I_EQUAL, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOOP_MERGE,
    OP_NOT, OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE,
    OP_U_CONVERT, OP_U_GREATER_THAN_EQUAL, OP_VARIABLE, SCOPE_DEVICE, SCOPE_SUBGROUP,
    SCOPE_WORKGROUP, SC_FUNCTION, SC_PHYSICAL_STORAGE_BUFFER, SC_WORKGROUP,
};

/// Map canonical [`LirAtomicSem`] to a valid SPIR-V `MemorySemantics` bitmask for an atomic op.
pub(crate) fn atomic_spirv_mem_semantics(
    sem: LirAtomicSem,
    is_wg: bool,
    allow_acq: bool,
    allow_rel: bool,
) -> u32 {
    let want_acq = allow_acq && matches!(sem.order, LirAtomicOrder::Acquire | LirAtomicOrder::AcqRel);
    let want_rel = allow_rel && matches!(sem.order, LirAtomicOrder::Release | LirAtomicOrder::AcqRel);
    let order_bits = match (want_acq, want_rel) {
        (true, true) => MEM_SEM_ACQUIRE_RELEASE,
        (true, false) => MEM_SEM_ACQUIRE,
        (false, true) => MEM_SEM_RELEASE,
        (false, false) => return MEM_SEM_NONE,
    };
    let mut mem_bits = if is_wg {
        MEM_SEM_WORKGROUP_MEM
    } else {
        MEM_SEM_UNIFORM_MEM
    };
    if (sem.mem_flags & 1) != 0 {
        mem_bits |= MEM_SEM_UNIFORM_MEM;
    }
    if (sem.mem_flags & 2) != 0 {
        mem_bits |= MEM_SEM_WORKGROUP_MEM;
    }
    if (sem.mem_flags & 4) != 0 {
        mem_bits |= MEM_SEM_IMAGE_MEM;
    }
    order_bits | mem_bits
}

/// Compute a legal `(equal, unequal)` SPIR-V `MemorySemantics` pair for `OpAtomicCompareExchange`
/// where `unequal` never specifies Release/AcquireRelease and `equal` is promoted when needed so
/// `fail_sem` Acquire ordering is preserved while keeping `equal >= unequal` per SPIR-V spec.
pub(crate) fn atomic_cas_spirv_mem_semantics(
    succ_sem: LirAtomicSem,
    fail_sem: LirAtomicSem,
    is_wg: bool,
) -> (u32, u32) {
    let mut eq_sem = atomic_spirv_mem_semantics(succ_sem, is_wg, true, true);
    let neq_sem = atomic_spirv_mem_semantics(fail_sem, is_wg, true, false);
    if neq_sem == MEM_SEM_NONE {
        return (eq_sem, MEM_SEM_NONE);
    }
    let neq_mem_bits = neq_sem & (MEM_SEM_UNIFORM_MEM | MEM_SEM_WORKGROUP_MEM | MEM_SEM_IMAGE_MEM);
    let eq_order = eq_sem & (MEM_SEM_ACQUIRE | MEM_SEM_RELEASE | MEM_SEM_ACQUIRE_RELEASE);
    let promoted_order = match eq_order {
        MEM_SEM_NONE => MEM_SEM_ACQUIRE,
        MEM_SEM_RELEASE => MEM_SEM_ACQUIRE_RELEASE,
        other => other,
    };
    let eq_mem_bits =
        (eq_sem & (MEM_SEM_UNIFORM_MEM | MEM_SEM_WORKGROUP_MEM | MEM_SEM_IMAGE_MEM)) | neq_mem_bits;
    eq_sem = promoted_order | eq_mem_bits;
    (eq_sem, neq_sem)
}

/// Key identifying the 32-bit destination word for 4-lane subgroup quad-coalesced byte stores.
#[derive(Debug, Clone, Copy)]
pub(crate) enum QuadCoalesceKey {
    /// 30-bit Push-SSBO word index (`<= 0x3FFF_FFFF`, bit 31 always clear).
    WordIdx30(Id),
    /// 64-bit physical device address split into `(lo32, hi32)`.
    Addr64(Id, Id),
}

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn emit_atomic_rmw(
        &mut self,
        ptr: &SpvPtrVal,
        ty: &LirType,
        op: AtomicRmwOp,
        val: Id,
        sem: LirAtomicSem,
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
            return self
                .emit_push_ssbo_atomic_rmw(var_id, read_only, offset, ty, spv_ty, op, val, sem);
        }
        if let SpvPtrVal::Tagged {
            tag,
            offset,
            candidates_idx,
        } = *ptr
        {
            return self
                .emit_tagged_atomic_rmw(tag, offset, candidates_idx, ty, spv_ty, op, val, sem);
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
                let spv_sem = atomic_spirv_mem_semantics(sem, false, true, true);
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(p, op, val, SCOPE_DEVICE, sem)?
                } else {
                    self.emit_spv_atomic_op(p, op, u32_val, SCOPE_DEVICE, spv_sem)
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
                let spv_sem = atomic_spirv_mem_semantics(sem, true, true, true);
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(p, op, val, SCOPE_WORKGROUP, sem)?
                } else {
                    self.emit_spv_atomic_op(p, op, u32_val, SCOPE_WORKGROUP, spv_sem)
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
                let spv_sem = atomic_spirv_mem_semantics(sem, true, true, true);
                let old = if is_float && op != AtomicRmwOp::Xchg {
                    self.emit_float_atomic_cas_loop(p, op, val, SCOPE_WORKGROUP, sem)?
                } else {
                    self.emit_spv_atomic_op(p, op, u32_val, SCOPE_WORKGROUP, spv_sem)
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
        succ_sem: LirAtomicSem,
        fail_sem: LirAtomicSem,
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
                succ_sem,
                fail_sem,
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
                succ_sem,
                fail_sem,
            );
        }
        let exp_val = self.emit_load(expected_ptr, ty, 4, 4, false, LirAtomicSem::RELAXED)?;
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
                let (eq_sem, neq_sem) = atomic_cas_spirv_mem_semantics(succ_sem, fail_sem, false);
                let c_sem_eq = self.b.const_u32(eq_sem);
                let c_sem_neq = self.b.const_u32(neq_sem);
                let prev = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32],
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
                    let (eq_sem, neq_sem) = atomic_cas_spirv_mem_semantics(succ_sem, fail_sem, true);
                    let c_sem_eq = self.b.const_u32(eq_sem);
                    let c_sem_neq = self.b.const_u32(neq_sem);
                    let prev = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32],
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
                let (eq_sem, neq_sem) = atomic_cas_spirv_mem_semantics(succ_sem, fail_sem, true);
                let c_sem_eq = self.b.const_u32(eq_sem);
                let c_sem_neq = self.b.const_u32(neq_sem);
                let prev = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    &[ty_u32, prev, p, c_scope, c_sem_eq, c_sem_neq, des_u32, exp_u32],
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
        self.emit_store(expected_ptr, ty, new_exp, 4, 4, false, LirAtomicSem::RELAXED)?;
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
                word_buf.push(self.emit_load(
                    &sp,
                    &u32_ty,
                    src_wa,
                    src_wa,
                    false,
                    LirAtomicSem::RELAXED,
                )?);
            }
            let mut tail_buf = Vec::new();
            for bi in (words * 4)..len {
                let sp = self.offset_ptr_const(src, bi as i64);
                tail_buf.push(self.emit_load(&sp, &u8_ty, 1, 1, false, LirAtomicSem::RELAXED)?);
            }
            for (wi, w) in word_buf.into_iter().enumerate() {
                let dp = self.offset_ptr_const(dst, (wi as i64) * 4);
                self.emit_store(&dp, &u32_ty, w, dst_wa, dst_wa, false, LirAtomicSem::RELAXED)?;
            }
            for (ti, b) in tail_buf.into_iter().enumerate() {
                let dp = self.offset_ptr_const(dst, (words * 4) as i64 + ti as i64);
                self.emit_store(&dp, &u8_ty, b, 1, 1, false, LirAtomicSem::RELAXED)?;
            }
        } else {
            for wi in 0..words {
                let off = (wi * 4) as i64;
                let sp = self.offset_ptr_const(src, off);
                let dp = self.offset_ptr_const(dst, off);
                let w = self.emit_load(&sp, &u32_ty, src_wa, src_wa, false, LirAtomicSem::RELAXED)?;
                self.emit_store(&dp, &u32_ty, w, dst_wa, dst_wa, false, LirAtomicSem::RELAXED)?;
            }
            for bi in (words * 4)..len {
                let off = bi as i64;
                let sp = self.offset_ptr_const(src, off);
                let dp = self.offset_ptr_const(dst, off);
                let b = self.emit_load(&sp, &u8_ty, 1, 1, false, LirAtomicSem::RELAXED)?;
                self.emit_store(&dp, &u8_ty, b, 1, 1, false, LirAtomicSem::RELAXED)?;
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
                self.emit_store(&dp, &u32_ty, w32, dst_wa, dst_wa, false, LirAtomicSem::RELAXED)?;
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
            self.emit_store(&dp, &u8_ty, b_val, 1, 1, false, LirAtomicSem::RELAXED)?;
        }
        Ok(())
    }

    /// Returns true when 1-byte sub-word stores can safely coalesce across 4-lane subgroup quads
    /// into a single plain 32-bit `OpStore` on GPUs lacking native `storageBuffer8BitAccess`.
    pub(crate) fn can_coalesce_subgroup_u8_stores(&self) -> bool {
        let sg = self.caps.subgroup_size;
        let req_ops = air2_core::SUBGROUP_BASIC
            | air2_core::SUBGROUP_BALLOT
            | air2_core::SUBGROUP_SHUFFLE;
        !self.caps.has_storage_8bit
            && self.stage == ShaderStageKind::Compute
            && !self
                .options
                .quirk_flags
                .contains(air2_core::GpuQuirkFlags::DISABLE_SUBGROUPS)
            && sg >= 32
            && sg.is_power_of_two()
            && (self.caps.subgroup_ops & req_ops) == req_ops
    }

    fn emit_shfl_xor_u32(&mut self, val: Id, mask_val: u32) -> Id {
        let ty_u32 = self.b.ty_u32();
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);
        let c_mask = self.b.const_u32(mask_val);
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
            &[ty_u32, out, c_sg, val, c_mask],
        );
        out
    }

    /// Attempt 4-lane subgroup coalescing for a 1-byte store (`mask` has exactly 8 bits set)
    /// using a hardware `OpGroupNonUniformBallot` + 2-step `OpGroupNonUniformShuffleXor` quad
    /// butterfly (`xor 1`, `xor 2`). Returns `(can_coalesce, is_leader, cluster_val)`.
    /// `quad_active && cluster_mask == 0xFFFF_FFFF && key_diff == 0` holds if and only if all 4
    /// lanes in the 4-lane quad are active and write a bijection onto bytes 0..3 of the same word.
    pub(crate) fn emit_subgroup_coalesce_u8_word(
        &mut self,
        key: QuadCoalesceKey,
        mask: Id,
        ins: Id,
    ) -> (Id, Id, Id) {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let ty_v4u32 = self.b.ty_vec(ty_u32, 4);
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);
        let c0 = self.b.const_u32(0);
        let c3 = self.b.const_u32(3);
        let c15 = self.b.const_u32(15);
        let c28 = self.b.const_u32(28);
        let c_all = self.b.const_u32(0xFFFF_FFFF);
        let c_true = self.b.const_bool(true);

        let sg_lid = self.emit_raw_subgroup_local_id();
        let bal = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_GROUP_NON_UNIFORM_BALLOT,
            &[ty_v4u32, bal, c_sg, c_true],
        );
        let w0 = self.b.alloc_id();
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, w0, bal, 0]);
        let bal_word = if self.caps.subgroup_size <= 32 {
            w0
        } else if self.caps.subgroup_size <= 64 {
            let w1 = self.b.alloc_id();
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, w1, bal, 1]);
            let c32 = self.b.const_u32(32);
            let hi = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_U_GREATER_THAN_EQUAL,
                &[ty_bool, hi, sg_lid, c32],
            );
            let sel = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECT, &[ty_u32, sel, hi, w1, w0]);
            sel
        } else {
            let w1 = self.b.alloc_id();
            let w2 = self.b.alloc_id();
            let w3 = self.b.alloc_id();
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, w1, bal, 1]);
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, w2, bal, 2]);
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, w3, bal, 3]);
            let c5 = self.b.const_u32(5);
            let word_i = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u32, word_i, sg_lid, c5],
            );
            let c1 = self.b.const_u32(1);
            let c2 = self.b.const_u32(2);
            let eq1 = self.b.alloc_id();
            let eq2 = self.b.alloc_id();
            let eq3 = self.b.alloc_id();
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq1, word_i, c1]);
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq2, word_i, c2]);
            push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq3, word_i, c3]);
            let s01 = self.b.alloc_id();
            let s012 = self.b.alloc_id();
            let s_all = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECT, &[ty_u32, s01, eq1, w1, w0]);
            push_inst(&mut self.body, OP_SELECT, &[ty_u32, s012, eq2, w2, s01]);
            push_inst(&mut self.body, OP_SELECT, &[ty_u32, s_all, eq3, w3, s012]);
            s_all
        };
        let q_shift = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, q_shift, sg_lid, c28]);
        let nib = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, nib, bal_word, q_shift],
        );
        let nib4 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, nib4, nib, c15]);
        let quad_active = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, quad_active, nib4, c15]);

        let m_x1 = self.emit_shfl_xor_u32(mask, 1);
        let m1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, m1, mask, m_x1]);
        let m_x2 = self.emit_shfl_xor_u32(m1, 2);
        let cluster_mask = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, cluster_mask, m1, m_x2]);

        let v_x1 = self.emit_shfl_xor_u32(ins, 1);
        let v1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, v1, ins, v_x1]);
        let v_x2 = self.emit_shfl_xor_u32(v1, 2);
        let cluster_val = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, cluster_val, v1, v_x2]);

        let same_key = match key {
            QuadCoalesceKey::WordIdx30(key_lo) => {
                // For 30-bit Push-SSBO word indices (bit 31 always 0), encode pair equality
                // in bit 31 so all-4 quad equality completes in 2 shuffles instead of 3.
                let lo_x1 = self.emit_shfl_xor_u32(key_lo, 1);
                let pair_eq = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, pair_eq, key_lo, lo_x1]);
                let c_msb = self.b.const_u32(0x8000_0000);
                let bad_key = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, bad_key, key_lo, c_msb]);
                let tagged = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, tagged, pair_eq, key_lo, bad_key],
                );
                let tag_x2 = self.emit_shfl_xor_u32(tagged, 2);
                let cross_eq = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, cross_eq, tagged, tag_x2]);
                let both = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_LOGICAL_AND,
                    &[ty_bool, both, pair_eq, cross_eq],
                );
                both
            }
            QuadCoalesceKey::Addr64(key_lo, kh) => {
                let lo_x1 = self.emit_shfl_xor_u32(key_lo, 1);
                let lo_d1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_XOR, &[ty_u32, lo_d1, key_lo, lo_x1]);
                let lo_x2 = self.emit_shfl_xor_u32(key_lo, 2);
                let lo_d2 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_XOR, &[ty_u32, lo_d2, key_lo, lo_x2]);
                let d_lo = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, d_lo, lo_d1, lo_d2]);

                let hi_x1 = self.emit_shfl_xor_u32(kh, 1);
                let hi_d1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_XOR, &[ty_u32, hi_d1, kh, hi_x1]);
                let hi_x2 = self.emit_shfl_xor_u32(kh, 2);
                let hi_d2 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_XOR, &[ty_u32, hi_d2, kh, hi_x2]);
                let d_hi = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, d_hi, hi_d1, hi_d2]);
                let d0 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, d0, d_lo, d_hi]);

                let d0_x2 = self.emit_shfl_xor_u32(d0, 2);
                let d_all = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, d_all, d0, d0_x2]);
                let eq = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, d_all, c0]);
                eq
            }
        };

        let full_mask = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_I_EQUAL,
            &[ty_bool, full_mask, cluster_mask, c_all],
        );
        let ok1 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, ok1, quad_active, same_key],
        );
        let can_coalesce = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOGICAL_AND,
            &[ty_bool, can_coalesce, ok1, full_mask],
        );

        let lane_in_cluster = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, lane_in_cluster, sg_lid, c3],
        );
        let is_leader = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_I_EQUAL,
            &[ty_bool, is_leader, lane_in_cluster, c0],
        );
        (can_coalesce, is_leader, cluster_val)
    }

    /// Emit the structured branch scaffolding for 4-lane subgroup quad-coalesced 1-byte stores.
    pub(crate) fn emit_quad_coalesced_u8_store(
        &mut self,
        key: QuadCoalesceKey,
        mask: Id,
        ins: Id,
        emit_leader_store: impl FnOnce(&mut Self, Id),
        emit_slow_rmw: impl FnOnce(&mut Self),
    ) {
        let (can_coalesce, is_leader, cluster_val) =
            self.emit_subgroup_coalesce_u8_word(key, mask, ins);
        let lbl_fast = self.b.alloc_id();
        let lbl_lead = self.b.alloc_id();
        let lbl_lead_end = self.b.alloc_id();
        let lbl_slow = self.b.alloc_id();
        let lbl_done = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_done, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[can_coalesce, lbl_fast, lbl_slow],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_fast]);
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_lead_end, 0]);
        push_inst(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[is_leader, lbl_lead, lbl_lead_end],
        );
        push_inst(&mut self.body, OP_LABEL, &[lbl_lead]);
        emit_leader_store(self, cluster_val);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_lead_end]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_lead_end]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_done]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_slow]);
        emit_slow_rmw(self);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_done]);
        push_inst(&mut self.body, OP_LABEL, &[lbl_done]);
    }

    /// Perform a relaxed masked sub-word read-modify-write via `OpAtomicOr` followed by
    /// `OpAtomicAnd(inv_mask | ins)` so adjacent bytes are untouched and idempotent writes
    /// never expose a transient zero state (concurrent racing writes to the same byte may
    /// still interleave bits, which is UB in Metal anyway).
    pub(crate) fn emit_masked_word_rmw(&mut self, p: Id, inv_mask: Id, ins: Id, scope: u32) {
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
        allow_coalesce: bool,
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
                if allow_coalesce && width == 1 && self.can_coalesce_subgroup_u8_stores() {
                    let va_lo = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, va_lo, eff_va]);
                    let c32 = self.b.const_u64(32);
                    let eff_hi64 = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u64, eff_hi64, eff_va, c32],
                    );
                    let va_hi = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, va_hi, eff_hi64]);
                    self.emit_quad_coalesced_u8_store(
                        QuadCoalesceKey::Addr64(va_lo, va_hi),
                        mask,
                        ins,
                        |this, cluster_val| {
                            push_inst(
                                &mut this.body,
                                OP_STORE,
                                &[p, cluster_val, MEM_ACCESS_ALIGNED, 4],
                            );
                        },
                        |this| {
                            this.emit_masked_word_rmw(p, inv_mask, ins, SCOPE_DEVICE);
                        },
                    );
                } else {
                    self.emit_masked_word_rmw(p, inv_mask, ins, SCOPE_DEVICE);
                }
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_buf_atomic_load_u64(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        spv_ty: Id,
        atomic_sem: LirAtomicSem,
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
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, true, false));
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_buf_atomic_store_u64(
        &mut self,
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
        ty: &LirType,
        val: Id,
        atomic_sem: LirAtomicSem,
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
        let c_sem = self
            .b
            .const_u32(atomic_spirv_mem_semantics(atomic_sem, false, false, true));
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
        sem: LirAtomicSem,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let ty_bool = self.b.ty_bool();
        let ptr_fn_u32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let is_wg = scope == SCOPE_WORKGROUP;
        let c_scope = self.b.const_u32(scope);
        let (eq_sem, neq_sem) = atomic_cas_spirv_mem_semantics(sem, LirAtomicSem::RELAXED, is_wg);
        let c_sem_eq = self.b.const_u32(eq_sem);
        let c_sem_neq = self.b.const_u32(neq_sem);
        let c_sem_relaxed = self.b.const_u32(MEM_SEM_NONE);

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
            &[ty_u32, init_old, ptr_u32, c_scope, c_sem_relaxed],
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
                ty_u32, prev, ptr_u32, c_scope, c_sem_eq, c_sem_neq, des_u32, old_u32,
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
                kind,
                ..
            } => SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                kind,
                offset: crate::push_ssbo_gep::PushSsboOffset::SatBytesU32(offset),
            },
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
        atomic_sem: LirAtomicSem,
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
            let v = self.emit_load(&arm_ptr, ty, align, align_mul, atomic, atomic_sem)?;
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
        atomic_sem: LirAtomicSem,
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
            self.emit_store(&arm_ptr, ty, val, align, align_mul, atomic, atomic_sem)?;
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
        sem: LirAtomicSem,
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
            let v = self.emit_atomic_rmw(&arm_ptr, ty, op, val, sem)?;
            push_inst(&mut self.body, OP_STORE, &[res_var, v]);
            push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
            push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        }
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tagged_atomic_cas(
        &mut self,
        tag: Id,
        offset: Id,
        candidates_idx: u32,
        expected_ptr: &SpvPtrVal,
        ty: &LirType,
        desired: Id,
        succ_sem: LirAtomicSem,
        fail_sem: LirAtomicSem,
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
            let v = self.emit_atomic_cas(&arm_ptr, expected_ptr, ty, desired, succ_sem, fail_sem)?;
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
