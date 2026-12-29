// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Root Block v2 Guest-VA sorted binary-search table lookup and dominating-scope CSE.
//!
//! Each immutable 32-byte table entry (8-byte aligned) has layout:
//! `{ uint64_t guest_base; uint64_t device_base; uint64_t byte_len; uint32_t access; uint32_t zero; }`
//!
//! Resolved pointers yield `SpvPtrVal::Buffer { base_va, byte_len, access, offset }`, where
//! misses return `{0, 0, 0, 0}` so downstream bounds checks synthesize zero on OOB loads and
//! completely suppress OOB stores and atomics.

use air2_core::error::AirError;
use air2_core::GUEST_VA_ENTRY_STRIDE;
use air2_lower::{LirBlock, LirCastOp, LirFunc, LirInst, LirType, PtrRoot, PtrSpace};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, MEM_ACCESS_ALIGNED, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_U_TO_PTR, OP_FUNCTION,
    OP_FUNCTION_CALL, OP_FUNCTION_END, OP_FUNCTION_PARAMETER, OP_I_ADD, OP_I_NOT_EQUAL, OP_I_SUB,
    OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOOP_MERGE, OP_RETURN_VALUE, OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE, OP_U_CONVERT, OP_U_GREATER_THAN,
    OP_U_GREATER_THAN_EQUAL, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL, OP_VARIABLE, SC_FUNCTION,
    SC_PHYSICAL_STORAGE_BUFFER,
};

const MAX_BINARY_SEARCH_ITERS: u32 = 32;

/// Return true when `func` contains any instruction that may resolve a Guest-VA pointer.
pub(crate) fn func_uses_guest_va(func: &LirFunc) -> bool {
    blocks_use_guest_va(&func.blocks)
}

fn blocks_use_guest_va(blocks: &[LirBlock]) -> bool {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Load { ty, ptr, .. } => {
                    if ptr.root == PtrRoot::Flat
                        || matches!(
                            ty,
                            LirType::Ptr {
                                space: PtrSpace::Device | PtrSpace::Constant
                            }
                        )
                    {
                        return true;
                    }
                }
                LirInst::Store { ptr, .. } | LirInst::AtomicRmw { ptr, .. } => {
                    if ptr.root == PtrRoot::Flat {
                        return true;
                    }
                }
                LirInst::AtomicCas {
                    ptr, expected_ptr, ..
                } => {
                    if ptr.root == PtrRoot::Flat || expected_ptr.root == PtrRoot::Flat {
                        return true;
                    }
                }
                LirInst::MemCopy { dst, src, .. } => {
                    if dst.root == PtrRoot::Flat || src.root == PtrRoot::Flat {
                        return true;
                    }
                }
                LirInst::MemSet { dst, .. } => {
                    if dst.root == PtrRoot::Flat {
                        return true;
                    }
                }
                LirInst::Gep { base, .. } => {
                    if base.root == PtrRoot::Flat {
                        return true;
                    }
                }
                LirInst::Cast {
                    ty:
                        LirType::Ptr {
                            space: PtrSpace::Device | PtrSpace::Constant,
                        },
                    op: LirCastOp::IntToPtr,
                    ..
                } => return true,
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    if blocks_use_guest_va(then_blocks) || blocks_use_guest_va(else_blocks) {
                        return true;
                    }
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    if cases.iter().any(|(_, cb)| blocks_use_guest_va(cb))
                        || blocks_use_guest_va(default_blocks)
                    {
                        return true;
                    }
                }
                LirInst::Loop { body, .. } => {
                    if blocks_use_guest_va(body) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

impl<'a> FuncEmitCtx<'a> {
    /// Resolve `guest_va_u64` via the Root Block v2 stage Guest-VA binary-search table,
    /// reusing any prior lookup of the same SSA ID from a dominating scope.
    pub(crate) fn resolve_guest_va_cached(&mut self, guest_va_u64: Id) -> Result<SpvPtrVal, AirError> {
        if let Some(&(def_scope, ptr)) = self.guest_va_cache.get(&guest_va_u64) {
            if self.scope_stack.contains(&def_scope) {
                return Ok(ptr);
            }
        }
        let dir = self.loaded_va_dir.ok_or_else(|| {
            AirError::Lower("Guest-VA directory was not preloaded for function".to_string())
        })?;
        let (fn_id, ret_st_ty) = self.ensure_guest_va_resolver_fn();
        let res = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_FUNCTION_CALL,
            &[ret_st_ty, res, fn_id, guest_va_u64, dir.table_base, dir.count],
        );

        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let base_va = self.b.alloc_id();
        let byte_len = self.b.alloc_id();
        let access = self.b.alloc_id();
        let offset = self.b.alloc_id();
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u64, base_va, res, 0]);
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u64, byte_len, res, 1]);
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, access, res, 2]);
        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u64, offset, res, 3]);

        let ptr = SpvPtrVal::Buffer {
            base_va,
            byte_len,
            access,
            offset,
        };
        let cur_scope = *self.scope_stack.last().unwrap_or(&0);
        self.guest_va_cache.insert(guest_va_u64, (cur_scope, ptr));
        Ok(ptr)
    }

    pub(crate) fn emit_int_to_ptr_cast(
        &mut self,
        result: air2_lower::LirValId,
        ty: &LirType,
        operand: air2_lower::LirValId,
    ) -> Result<(), AirError> {
        let src_ty = self.type_of_val(operand);
        let raw = self.eval_val(operand)?;
        let va_u64 = self.emit_cast(
            &LirType::Int {
                bits: 64,
                signed: false,
            },
            &src_ty,
            LirCastOp::ZExt,
            raw,
        )?;
        self.val_map.insert(result, va_u64);
        match ty {
            LirType::Ptr {
                space: PtrSpace::Device | PtrSpace::Constant,
            } => {
                let bp = self.resolve_guest_va_cached(va_u64)?;
                self.ptr_map.insert(result, bp);
                Ok(())
            }
            _ => Err(AirError::Unsupported(
                "inttoptr into non-device/constant address space is unsupported".to_string(),
            )),
        }
    }

    pub(crate) fn emit_ptr_to_int_cast(
        &mut self,
        result: air2_lower::LirValId,
        ty: &LirType,
        operand: air2_lower::LirValId,
    ) -> Result<(), AirError> {
        if self.val_map.contains_key(&operand) || self.escaped_val_vars.contains_key(&operand) {
            let raw = self.eval_val(operand)?;
            let v = self.emit_cast(
                ty,
                &LirType::Int {
                    bits: 64,
                    signed: false,
                },
                LirCastOp::Trunc,
                raw,
            )?;
            self.val_map.insert(result, v);
            return Ok(());
        }
        if matches!(self.ptr_map.get(&operand), Some(SpvPtrVal::Null))
            || matches!(
                self.func.consts.get(&operand),
                Some((_, air2_lower::LirConst::Null))
            )
        {
            let spv_ty = self.lower_type(ty)?;
            self.val_map.insert(result, self.b.const_null(spv_ty));
            return Ok(());
        }
        Err(AirError::Unsupported(
            "ptrtoint on host-managed buffer/local pointer is unsupported".to_string(),
        ))
    }

    /// Emit the shared module-level bounded binary-search helper:
    /// `air2_resolve_guest_va(guest_va: u64, table_base: u64, count: u32) -> {u64, u64, u32, u64}`.
    fn ensure_guest_va_resolver_fn(&mut self) -> (Id, Id) {
        if let Some(cached) = self.va_resolver_fn {
            return cached;
        }
        debug_assert_eq!(GUEST_VA_ENTRY_STRIDE, 32);

        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let ty_uvec2 = self.b.ty_vec(ty_u32, 2);
        let ty_uvec4 = self.b.ty_vec(ty_u32, 4);
        let ptr_fn_u32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
        let ptr_phys_u64 = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_u64);
        let ptr_phys_uvec4 = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty_uvec4);

        let ret_st_ty = self.b.ty_struct(&[ty_u64, ty_u64, ty_u32, ty_u64]);
        let ptr_fn_ret = self.b.ty_ptr(SC_FUNCTION, ret_st_ty);
        let fn_ty = self.b.ty_func(ret_st_ty, &[ty_u64, ty_u64, ty_u32]);
        let fn_id = self.b.alloc_id();
        self.b.name(fn_id, "air2_resolve_guest_va");

        let p_guest_va = self.b.alloc_id();
        let p_table_base = self.b.alloc_id();
        let p_count = self.b.alloc_id();

        let c0_u64 = self.b.const_u64(0);
        let c5_u64 = self.b.const_u64(5);
        let c16_u64 = self.b.const_u64(16);
        let c0_u32 = self.b.const_u32(0);
        let c1_u32 = self.b.const_u32(1);
        let c_max_iters = self.b.const_u32(MAX_BINARY_SEARCH_ITERS);
        let c_null_ret = self.b.const_null(ret_st_ty);

        let entry_lbl = self.b.alloc_id();
        let v_res = self.b.alloc_id();
        let v_lo = self.b.alloc_id();
        let v_hi = self.b.alloc_id();
        let v_iter = self.b.alloc_id();

        let mut f = Vec::with_capacity(256);
        push_inst(&mut f, OP_FUNCTION, &[ret_st_ty, fn_id, 0, fn_ty]);
        push_inst(&mut f, OP_FUNCTION_PARAMETER, &[ty_u64, p_guest_va]);
        push_inst(&mut f, OP_FUNCTION_PARAMETER, &[ty_u64, p_table_base]);
        push_inst(&mut f, OP_FUNCTION_PARAMETER, &[ty_u32, p_count]);
        push_inst(&mut f, OP_LABEL, &[entry_lbl]);

        // Entry-block Function variables.
        push_inst(&mut f, OP_VARIABLE, &[ptr_fn_ret, v_res, SC_FUNCTION]);
        push_inst(&mut f, OP_VARIABLE, &[ptr_fn_u32, v_lo, SC_FUNCTION]);
        push_inst(&mut f, OP_VARIABLE, &[ptr_fn_u32, v_hi, SC_FUNCTION]);
        push_inst(&mut f, OP_VARIABLE, &[ptr_fn_u32, v_iter, SC_FUNCTION]);

        push_inst(&mut f, OP_STORE, &[v_res, c_null_ret]);

        // Guard: table_base != 0 && count != 0 && guest_va != 0
        let ok_tb = self.b.alloc_id();
        let ok_cnt = self.b.alloc_id();
        let ok_va = self.b.alloc_id();
        let ok_01 = self.b.alloc_id();
        let ok_all = self.b.alloc_id();
        push_inst(&mut f, OP_I_NOT_EQUAL, &[ty_bool, ok_tb, p_table_base, c0_u64]);
        push_inst(&mut f, OP_I_NOT_EQUAL, &[ty_bool, ok_cnt, p_count, c0_u32]);
        push_inst(&mut f, OP_I_NOT_EQUAL, &[ty_bool, ok_va, p_guest_va, c0_u64]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, ok_01, ok_tb, ok_cnt]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, ok_all, ok_01, ok_va]);

        let lbl_search = self.b.alloc_id();
        let lbl_done = self.b.alloc_id();
        push_inst(&mut f, OP_SELECTION_MERGE, &[lbl_done, 0]);
        push_inst(&mut f, OP_BRANCH_CONDITIONAL, &[ok_all, lbl_search, lbl_done]);

        push_inst(&mut f, OP_LABEL, &[lbl_search]);
        push_inst(&mut f, OP_STORE, &[v_lo, c0_u32]);
        push_inst(&mut f, OP_STORE, &[v_hi, p_count]);
        push_inst(&mut f, OP_STORE, &[v_iter, c0_u32]);

        // Upper-bound binary search: find first index with guest_base > guest_va.
        let lbl_hdr = self.b.alloc_id();
        let lbl_body = self.b.alloc_id();
        let lbl_cont = self.b.alloc_id();
        let lbl_after_loop = self.b.alloc_id();

        push_inst(&mut f, OP_BRANCH, &[lbl_hdr]);
        push_inst(&mut f, OP_LABEL, &[lbl_hdr]);

        let cur_lo = self.b.alloc_id();
        let cur_hi = self.b.alloc_id();
        let cur_iter = self.b.alloc_id();
        push_inst(&mut f, OP_LOAD, &[ty_u32, cur_lo, v_lo]);
        push_inst(&mut f, OP_LOAD, &[ty_u32, cur_hi, v_hi]);
        push_inst(&mut f, OP_LOAD, &[ty_u32, cur_iter, v_iter]);

        let cond_range = self.b.alloc_id();
        let cond_iter = self.b.alloc_id();
        let cond_loop = self.b.alloc_id();
        push_inst(&mut f, OP_U_LESS_THAN, &[ty_bool, cond_range, cur_lo, cur_hi]);
        push_inst(&mut f, OP_U_LESS_THAN, &[ty_bool, cond_iter, cur_iter, c_max_iters]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, cond_loop, cond_range, cond_iter]);
        push_inst(&mut f, OP_LOOP_MERGE, &[lbl_after_loop, lbl_cont, 0]);
        push_inst(&mut f, OP_BRANCH_CONDITIONAL, &[cond_loop, lbl_body, lbl_after_loop]);

        push_inst(&mut f, OP_LABEL, &[lbl_body]);
        let diff = self.b.alloc_id();
        let half = self.b.alloc_id();
        let mid = self.b.alloc_id();
        push_inst(&mut f, OP_I_SUB, &[ty_u32, diff, cur_hi, cur_lo]);
        push_inst(&mut f, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, half, diff, c1_u32]);
        push_inst(&mut f, OP_I_ADD, &[ty_u32, mid, cur_lo, half]);

        let mid_u64 = self.b.alloc_id();
        let mid_off = self.b.alloc_id();
        let mid_addr = self.b.alloc_id();
        let mid_ptr = self.b.alloc_id();
        let mid_gbase = self.b.alloc_id();
        push_inst(&mut f, OP_U_CONVERT, &[ty_u64, mid_u64, mid]);
        push_inst(&mut f, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, mid_off, mid_u64, c5_u64]);
        push_inst(&mut f, OP_I_ADD, &[ty_u64, mid_addr, p_table_base, mid_off]);
        push_inst(&mut f, OP_CONVERT_U_TO_PTR, &[ptr_phys_u64, mid_ptr, mid_addr]);
        push_inst(&mut f, OP_LOAD, &[ty_u64, mid_gbase, mid_ptr, MEM_ACCESS_ALIGNED, 8]);

        let go_right = self.b.alloc_id();
        push_inst(&mut f, OP_U_LESS_THAN_EQUAL, &[ty_bool, go_right, mid_gbase, p_guest_va]);
        let lbl_right = self.b.alloc_id();
        let lbl_left = self.b.alloc_id();
        let lbl_step_merge = self.b.alloc_id();
        push_inst(&mut f, OP_SELECTION_MERGE, &[lbl_step_merge, 0]);
        push_inst(&mut f, OP_BRANCH_CONDITIONAL, &[go_right, lbl_right, lbl_left]);

        push_inst(&mut f, OP_LABEL, &[lbl_right]);
        let mid_p1 = self.b.alloc_id();
        push_inst(&mut f, OP_I_ADD, &[ty_u32, mid_p1, mid, c1_u32]);
        push_inst(&mut f, OP_STORE, &[v_lo, mid_p1]);
        push_inst(&mut f, OP_BRANCH, &[lbl_step_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_left]);
        push_inst(&mut f, OP_STORE, &[v_hi, mid]);
        push_inst(&mut f, OP_BRANCH, &[lbl_step_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_step_merge]);
        push_inst(&mut f, OP_BRANCH, &[lbl_cont]);

        push_inst(&mut f, OP_LABEL, &[lbl_cont]);
        let next_iter = self.b.alloc_id();
        push_inst(&mut f, OP_I_ADD, &[ty_u32, next_iter, cur_iter, c1_u32]);
        push_inst(&mut f, OP_STORE, &[v_iter, next_iter]);
        push_inst(&mut f, OP_BRANCH, &[lbl_hdr]);

        // Predecessor check at index `lo - 1` when `lo > 0`.
        push_inst(&mut f, OP_LABEL, &[lbl_after_loop]);
        let final_lo = self.b.alloc_id();
        push_inst(&mut f, OP_LOAD, &[ty_u32, final_lo, v_lo]);
        let has_pred = self.b.alloc_id();
        push_inst(&mut f, OP_U_GREATER_THAN, &[ty_bool, has_pred, final_lo, c0_u32]);

        let lbl_pred = self.b.alloc_id();
        let lbl_pred_merge = self.b.alloc_id();
        push_inst(&mut f, OP_SELECTION_MERGE, &[lbl_pred_merge, 0]);
        push_inst(&mut f, OP_BRANCH_CONDITIONAL, &[has_pred, lbl_pred, lbl_pred_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_pred]);
        let pred_idx = self.b.alloc_id();
        let pred_u64 = self.b.alloc_id();
        let pred_off = self.b.alloc_id();
        let pred_addr0 = self.b.alloc_id();
        let pred_addr1 = self.b.alloc_id();
        push_inst(&mut f, OP_I_SUB, &[ty_u32, pred_idx, final_lo, c1_u32]);
        push_inst(&mut f, OP_U_CONVERT, &[ty_u64, pred_u64, pred_idx]);
        push_inst(&mut f, OP_SHIFT_LEFT_LOGICAL, &[ty_u64, pred_off, pred_u64, c5_u64]);
        push_inst(&mut f, OP_I_ADD, &[ty_u64, pred_addr0, p_table_base, pred_off]);
        push_inst(&mut f, OP_I_ADD, &[ty_u64, pred_addr1, pred_addr0, c16_u64]);

        // Load 32B entry via two 8B-aligned 128-bit uvec4 loads.
        let p_v0 = self.b.alloc_id();
        let v0 = self.b.alloc_id();
        push_inst(&mut f, OP_CONVERT_U_TO_PTR, &[ptr_phys_uvec4, p_v0, pred_addr0]);
        push_inst(&mut f, OP_LOAD, &[ty_uvec4, v0, p_v0, MEM_ACCESS_ALIGNED, 8]);
        let p_v1 = self.b.alloc_id();
        let v1 = self.b.alloc_id();
        push_inst(&mut f, OP_CONVERT_U_TO_PTR, &[ptr_phys_uvec4, p_v1, pred_addr1]);
        push_inst(&mut f, OP_LOAD, &[ty_uvec4, v1, p_v1, MEM_ACCESS_ALIGNED, 8]);

        let (gbase, dbase) = unpack_uvec4_pair(self.b, &mut f, ty_u32, ty_uvec2, ty_u64, v0);
        let (blen, access) = unpack_uvec4_u64_u32(self.b, &mut f, ty_u32, ty_uvec2, ty_u64, v1);

        let ge_base = self.b.alloc_id();
        let nz_dbase = self.b.alloc_id();
        let nz_len = self.b.alloc_id();
        let off = self.b.alloc_id();
        let le_len = self.b.alloc_id();
        let h0 = self.b.alloc_id();
        let h1 = self.b.alloc_id();
        let is_hit = self.b.alloc_id();
        push_inst(&mut f, OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge_base, p_guest_va, gbase]);
        push_inst(&mut f, OP_I_NOT_EQUAL, &[ty_bool, nz_dbase, dbase, c0_u64]);
        push_inst(&mut f, OP_I_NOT_EQUAL, &[ty_bool, nz_len, blen, c0_u64]);
        push_inst(&mut f, OP_I_SUB, &[ty_u64, off, p_guest_va, gbase]);
        push_inst(&mut f, OP_U_LESS_THAN_EQUAL, &[ty_bool, le_len, off, blen]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, h0, ge_base, nz_dbase]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, h1, nz_len, le_len]);
        push_inst(&mut f, OP_LOGICAL_AND, &[ty_bool, is_hit, h0, h1]);

        let lbl_hit = self.b.alloc_id();
        let lbl_hit_merge = self.b.alloc_id();
        push_inst(&mut f, OP_SELECTION_MERGE, &[lbl_hit_merge, 0]);
        push_inst(&mut f, OP_BRANCH_CONDITIONAL, &[is_hit, lbl_hit, lbl_hit_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_hit]);
        let hit_val = self.b.alloc_id();
        push_inst(&mut f, OP_COMPOSITE_CONSTRUCT, &[ret_st_ty, hit_val, dbase, blen, access, off]);
        push_inst(&mut f, OP_STORE, &[v_res, hit_val]);
        push_inst(&mut f, OP_BRANCH, &[lbl_hit_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_hit_merge]);
        push_inst(&mut f, OP_BRANCH, &[lbl_pred_merge]);

        push_inst(&mut f, OP_LABEL, &[lbl_pred_merge]);
        push_inst(&mut f, OP_BRANCH, &[lbl_done]);

        push_inst(&mut f, OP_LABEL, &[lbl_done]);
        let out_val = self.b.alloc_id();
        push_inst(&mut f, OP_LOAD, &[ret_st_ty, out_val, v_res]);
        push_inst(&mut f, OP_RETURN_VALUE, &[out_val]);
        push_inst(&mut f, OP_FUNCTION_END, &[]);

        self.b.append_function_words(&f);
        self.va_resolver_fn = Some((fn_id, ret_st_ty));
        (fn_id, ret_st_ty)
    }
}

fn unpack_uvec4_pair(
    b: &mut crate::spv::SpvBuilder,
    out: &mut Vec<u32>,
    ty_u32: Id,
    ty_uvec2: Id,
    ty_u64: Id,
    v4: Id,
) -> (Id, Id) {
    let x = b.alloc_id();
    let y = b.alloc_id();
    let z = b.alloc_id();
    let w = b.alloc_id();
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, x, v4, 0]);
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, y, v4, 1]);
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, z, v4, 2]);
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, w, v4, 3]);
    let xy = b.alloc_id();
    let zw = b.alloc_id();
    push_inst(out, OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, xy, x, y]);
    push_inst(out, OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, zw, z, w]);
    let first = b.alloc_id();
    let second = b.alloc_id();
    push_inst(out, OP_BITCAST, &[ty_u64, first, xy]);
    push_inst(out, OP_BITCAST, &[ty_u64, second, zw]);
    (first, second)
}

fn unpack_uvec4_u64_u32(
    b: &mut crate::spv::SpvBuilder,
    out: &mut Vec<u32>,
    ty_u32: Id,
    ty_uvec2: Id,
    ty_u64: Id,
    v4: Id,
) -> (Id, Id) {
    let x = b.alloc_id();
    let y = b.alloc_id();
    let z = b.alloc_id();
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, x, v4, 0]);
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, y, v4, 1]);
    push_inst(out, OP_COMPOSITE_EXTRACT, &[ty_u32, z, v4, 2]);
    let xy = b.alloc_id();
    push_inst(out, OP_COMPOSITE_CONSTRUCT, &[ty_uvec2, xy, x, y]);
    let first = b.alloc_id();
    push_inst(out, OP_BITCAST, &[ty_u64, first, xy]);
    (first, z)
}
