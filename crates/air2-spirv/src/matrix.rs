// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! 8x8 Apple `simdgroup_matrix` lowering in `air2-spirv` using exact 32-lane Morton layout
//! and register-tiled `OpGroupNonUniformShuffle` + `Fma` (zero shared-memory overhead).

use air2_core::error::AirError;
use air2_lower::{LirMatrixElem, LirMatrixLayout, LirPtr, LirType, LirValId};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, CAP_GROUP_NON_UNIFORM_SHUFFLE, GLSL_FMA, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_F_CONVERT,
    OP_GROUP_NON_UNIFORM_SHUFFLE, OP_I_ADD, OP_I_MUL, OP_SELECT, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_LOGICAL, OP_U_CONVERT, SCOPE_SUBGROUP,
};

/// Precomputed Morton column-pair bits (4 pairs -> 8 k-steps) and row bits for k = 0..8.
const K_COL_PAIR_BITS: [u32; 4] = [0, 1, 8, 9];
const K_ROW_BITS: [u32; 8] = [0, 2, 4, 6, 16, 18, 20, 22];

fn is_coalesced_matrix_pair(elem: LirMatrixElem, layout: LirMatrixLayout) -> bool {
    matches!(
        layout,
        LirMatrixLayout::Metal3 {
            transpose: None,
            ..
        }
    ) && matches!(elem, LirMatrixElem::F32 | LirMatrixElem::F16)
}

impl<'a> FuncEmitCtx<'a> {
    /// Emit `LirInst::MatrixFill`: splat scalar into per-lane `vec2<f32>`.
    pub(crate) fn emit_matrix_fill(&mut self, scalar: LirValId) -> Result<Id, AirError> {
        let sty = self.type_of_val(scalar);
        let raw = self.eval_val(scalar)?;
        let f = self.adapt_scalar_to_f32(&sty, raw)?;
        let ty_f32 = self.b.ty_f32();
        let ty_v2 = self.b.ty_vec(ty_f32, 2);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &[ty_v2, out, f, f]);
        Ok(out)
    }

    /// Emit `LirInst::MatrixLoad`: cooperative 8x8 load into per-lane `vec2<f32>` Morton layout.
    pub(crate) fn emit_matrix_load(
        &mut self,
        elem: LirMatrixElem,
        ptr: &LirPtr,
        layout: LirMatrixLayout,
    ) -> Result<Id, AirError> {
        let base_ptr = self.resolve_lir_ptr(ptr)?;
        let (_, _, row, col0) = self.emit_sg32_morton_coords()?;
        let (elem_ty, elem_bytes) = matrix_elem_lir_type(elem);
        let p0 = self.emit_matrix_elem_ptr(&base_ptr, elem_bytes, row, col0, layout)?;

        // Fast coalesced pair load for non-transposed row-major Metal3 layouts: col0 is always even
        // (0, 2, 4, 6) and col1 = col0 + 1 is strictly adjacent in memory.
        if is_coalesced_matrix_pair(elem, layout) {
            let vec2_ty = LirType::Vec {
                elem: std::sync::Arc::new(elem_ty),
                len: 2,
            };
            let pair = self.emit_load(
                &p0,
                &vec2_ty,
                elem_bytes,
                elem_bytes,
                false,
                air2_lower::LirAtomicSem::RELAXED,
            )?;
            if elem == LirMatrixElem::F32 {
                return Ok(pair);
            }
            if self.caps.has_float16 {
                let ty_f32 = self.b.ty_f32();
                let ty_v2 = self.b.ty_vec(ty_f32, 2);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_CONVERT, &[ty_v2, out, pair]);
                return Ok(out);
            }
            return Ok(pair);
        }

        let ty_u32 = self.b.ty_u32();
        let c1 = self.b.const_u32(1);
        let col1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, col1, col0, c1]);
        let p1 = self.emit_matrix_elem_ptr(&base_ptr, elem_bytes, row, col1, layout)?;

        let r0 = self.emit_load(
            &p0,
            &elem_ty,
            elem_bytes,
            elem_bytes,
            false,
            air2_lower::LirAtomicSem::RELAXED,
        )?;
        let r1 = self.emit_load(
            &p1,
            &elem_ty,
            elem_bytes,
            elem_bytes,
            false,
            air2_lower::LirAtomicSem::RELAXED,
        )?;
        let v0 = self.adapt_scalar_to_f32(&elem_ty, r0)?;
        let v1 = self.adapt_scalar_to_f32(&elem_ty, r1)?;

        let ty_f32 = self.b.ty_f32();
        let ty_v2 = self.b.ty_vec(ty_f32, 2);
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v2, out, v0, v1],
        );
        Ok(out)
    }

    /// Emit `LirInst::MatrixStore`: cooperative 8x8 store from per-lane `vec2<f32>` Morton layout.
    pub(crate) fn emit_matrix_store(
        &mut self,
        mat: LirValId,
        elem: LirMatrixElem,
        ptr: &LirPtr,
        layout: LirMatrixLayout,
    ) -> Result<(), AirError> {
        let mat_val = self.eval_val(mat)?;
        let base_ptr = self.resolve_lir_ptr(ptr)?;
        let (_, _, row, col0) = self.emit_sg32_morton_coords()?;
        let (elem_ty, elem_bytes) = matrix_elem_lir_type(elem);
        let p0 = self.emit_matrix_elem_ptr(&base_ptr, elem_bytes, row, col0, layout)?;

        if is_coalesced_matrix_pair(elem, layout) {
            let vec2_ty = LirType::Vec {
                elem: std::sync::Arc::new(elem_ty),
                len: 2,
            };
            let store_val = if elem == LirMatrixElem::F16 && self.caps.has_float16 {
                let ty_f16 = self.b.ty_f16();
                let ty_v2_f16 = self.b.ty_vec(ty_f16, 2);
                let conv = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_CONVERT, &[ty_v2_f16, conv, mat_val]);
                conv
            } else {
                mat_val
            };
            return self.emit_store(
                &p0,
                &vec2_ty,
                store_val,
                elem_bytes,
                elem_bytes,
                false,
                air2_lower::LirAtomicSem::RELAXED,
            );
        }

        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let c1 = self.b.const_u32(1);
        let col1 = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, col1, col0, c1]);

        let m0 = self.b.alloc_id();
        let m1 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_f32, m0, mat_val, 0],
        );
        push_inst(
            &mut self.body,
            OP_COMPOSITE_EXTRACT,
            &[ty_f32, m1, mat_val, 1],
        );

        let s0 = self.adapt_f32_to_matrix_elem(elem, m0);
        let s1 = self.adapt_f32_to_matrix_elem(elem, m1);

        let p1 = self.emit_matrix_elem_ptr(&base_ptr, elem_bytes, row, col1, layout)?;
        self.emit_store(
            &p0,
            &elem_ty,
            s0,
            elem_bytes,
            elem_bytes,
            false,
            air2_lower::LirAtomicSem::RELAXED,
        )?;
        self.emit_store(
            &p1,
            &elem_ty,
            s1,
            elem_bytes,
            elem_bytes,
            false,
            air2_lower::LirAtomicSem::RELAXED,
        )?;
        Ok(())
    }

    /// Emit `LirInst::MatrixMad`: zero-shared-memory 8x8 MMA using 12 `vec2<f32>` subgroup shuffles.
    pub(crate) fn emit_matrix_mad(
        &mut self,
        a: LirValId,
        b: LirValId,
        c: Option<LirValId>,
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
        let a_mat = self.eval_val(a)?;
        let b_mat = self.eval_val(b)?;

        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let ty_v2 = self.b.ty_vec(ty_f32, 2);
        let c_scope = self.b.const_u32(SCOPE_SUBGROUP);

        let (sg_base, lane, _, _) = self.emit_sg32_morton_coords()?;
        let c22 = self.b.const_u32(22);
        let c9 = self.b.const_u32(9);

        let row_bits = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, row_bits, lane, c22],
        );
        let row_base = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, row_base, sg_base, row_bits],
        );

        let col_bits = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, col_bits, lane, c9],
        );
        let col_base = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, col_base, sg_base, col_bits],
        );

        let mut acc = match c {
            Some(cid) => self.eval_val(cid)?,
            None => self.b.const_null(ty_v2),
        };

        for (p, &col_pair_bits) in K_COL_PAIR_BITS.iter().enumerate() {
            let a_lane = if col_pair_bits == 0 {
                row_base
            } else {
                let kb = self.b.const_u32(col_pair_bits);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, res, row_base, kb]);
                res
            };
            let a_pair = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_GROUP_NON_UNIFORM_SHUFFLE,
                &[ty_v2, a_pair, c_scope, a_mat, a_lane],
            );

            for sub in 0..2u32 {
                let k = p * 2 + sub as usize;
                let b_lane = if K_ROW_BITS[k] == 0 {
                    col_base
                } else {
                    let kb = self.b.const_u32(K_ROW_BITS[k]);
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, res, col_base, kb]);
                    res
                };
                let bk = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[ty_v2, bk, c_scope, b_mat, b_lane],
                );
                let ak = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_f32, ak, a_pair, sub],
                );
                let ak_vec = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v2, ak_vec, ak, ak],
                );
                let next_acc = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[
                        ty_v2,
                        next_acc,
                        self.b.glsl_ext_id,
                        GLSL_FMA,
                        ak_vec,
                        bk,
                        acc,
                    ],
                );
                acc = next_acc;
            }
        }

        Ok(acc)
    }

    pub(crate) fn emit_matrix_inst(&mut self, inst: &air2_lower::LirInst) -> Result<(), AirError> {
        if self.caps.subgroup_size < 32
            || (self.caps.subgroup_ops & air2_core::SUBGROUP_SHUFFLE) == 0
        {
            return Err(AirError::Unsupported(format!(
                "simdgroup_matrix_8x8 requires subgroup_size >= 32 and SUBGROUP_SHUFFLE (got subgroup_size={})",
                self.caps.subgroup_size
            )));
        }
        match inst {
            air2_lower::LirInst::MatrixFill { result, ty, scalar } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_matrix_fill(*scalar)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            air2_lower::LirInst::MatrixLoad {
                result,
                ty,
                elem,
                ptr,
                layout,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_matrix_load(*elem, ptr, *layout)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            air2_lower::LirInst::MatrixStore {
                mat,
                elem,
                ptr,
                layout,
            } => self.emit_matrix_store(*mat, *elem, ptr, *layout),
            air2_lower::LirInst::MatrixMad {
                result,
                ty,
                a,
                b,
                c,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_matrix_mad(*a, *b, *c)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Compute `(sg_base, lane32, row, col0)` for Apple Silicon's 32-lane 8x8 Morton layout.
    fn emit_sg32_morton_coords(&mut self) -> Result<(Id, Id, Id, Id), AirError> {
        let (_, sg_base, lane) = self.emit_sg32_lane_parts();
        let ty_u32 = self.b.ty_u32();
        let c16 = self.b.const_u32(16);
        let c8 = self.b.const_u32(8);
        let c6 = self.b.const_u32(6);
        let c2 = self.b.const_u32(2);
        let c1 = self.b.const_u32(1);

        // row = ((lane & 16u) >> 2u) | ((lane & 6u) >> 1u)
        let r_hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, r_hi, lane, c16]);
        let r_hi_s = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, r_hi_s, r_hi, c2],
        );
        let r_lo = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, r_lo, lane, c6]);
        let r_lo_s = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, r_lo_s, r_lo, c1],
        );
        let row = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, row, r_hi_s, r_lo_s],
        );

        // col0 = ((lane & 8u) >> 1u) | ((lane & 1u) << 1u)
        let c_hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, c_hi, lane, c8]);
        let c_hi_s = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, c_hi_s, c_hi, c1],
        );
        let c_lo = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, c_lo, lane, c1]);
        let c_lo_s = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, c_lo_s, c_lo, c1],
        );
        let col0 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, col0, c_hi_s, c_lo_s],
        );

        Ok((sg_base, lane, row, col0))
    }

    fn eval_vec2_u64_pair(&mut self, vid: LirValId) -> Result<(Id, Id), AirError> {
        let vty = self.type_of_val(vid);
        let elem_ty = match &vty {
            LirType::Vec { elem, .. } => elem.as_ref().clone(),
            _ => LirType::Int {
                bits: 64,
                signed: false,
            },
        };
        let elem_spv = self.lower_type(&elem_ty)?;
        let vec = self.eval_val(vid)?;
        let x_raw = self.b.alloc_id();
        let y_raw = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_EXTRACT,
            &[elem_spv, x_raw, vec, 0],
        );
        push_inst(
            &mut self.body,
            OP_COMPOSITE_EXTRACT,
            &[elem_spv, y_raw, vec, 1],
        );
        let u64_lir = LirType::Int {
            bits: 64,
            signed: false,
        };
        let x = self.emit_cast(&u64_lir, &elem_ty, air2_lower::LirCastOp::ZExt, x_raw)?;
        let y = self.emit_cast(&u64_lir, &elem_ty, air2_lower::LirCastOp::ZExt, y_raw)?;
        Ok((x, y))
    }

    fn emit_matrix_elem_ptr(
        &mut self,
        base_ptr: &SpvPtrVal,
        elem_bytes: u32,
        row_u32: Id,
        col_u32: Id,
        layout: LirMatrixLayout,
    ) -> Result<SpvPtrVal, AirError> {
        let ty_u64 = self.b.ty_u64();
        let row = self.b.alloc_id();
        let col = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, row, row_u32]);
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, col, col_u32]);

        let elem_off = match layout {
            LirMatrixLayout::Metal4 { strides, origin } => {
                let (cs, rs) = self.eval_vec2_u64_pair(strides)?;
                let (ox, oy) = self.eval_vec2_u64_pair(origin)?;
                let r = self.emit_add_u64(row, oy);
                let c = self.emit_add_u64(col, ox);
                let ro = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u64, ro, r, rs]);
                let co = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u64, co, c, cs]);
                self.emit_add_u64(ro, co)
            }
            LirMatrixLayout::Metal3 {
                stride,
                origin,
                transpose,
            } => {
                let s_ty = self.type_of_val(stride);
                let s_raw = self.eval_val(stride)?;
                let stride64 = self.emit_cast(
                    &LirType::Int {
                        bits: 64,
                        signed: false,
                    },
                    &s_ty,
                    air2_lower::LirCastOp::ZExt,
                    s_raw,
                )?;
                let (mut eff_r, mut eff_c) = if let Some(t_vid) = transpose {
                    let t_cond = self.eval_val(t_vid)?;
                    let er = self.b.alloc_id();
                    let ec = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_u64, er, t_cond, col, row]);
                    push_inst(&mut self.body, OP_SELECT, &[ty_u64, ec, t_cond, row, col]);
                    (er, ec)
                } else {
                    (row, col)
                };
                if let Some(o_vid) = origin {
                    let (ox, oy) = self.eval_vec2_u64_pair(o_vid)?;
                    eff_r = self.emit_add_u64(eff_r, oy);
                    eff_c = self.emit_add_u64(eff_c, ox);
                }
                let ro = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u64, ro, eff_r, stride64]);
                self.emit_add_u64(ro, eff_c)
            }
        };

        let sh = self.b.const_u64(if elem_bytes == 2 { 1 } else { 2 });
        let byte_delta = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u64, byte_delta, elem_off, sh],
        );
        Ok(self.offset_ptr_dynamic(base_ptr, byte_delta))
    }

    fn adapt_scalar_to_f32(&mut self, ty: &LirType, val: Id) -> Result<Id, AirError> {
        match ty {
            LirType::F32 | LirType::BF16 => Ok(val),
            LirType::F16 if self.caps.has_float16 => {
                let ty_f32 = self.b.ty_f32();
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_CONVERT, &[ty_f32, out, val]);
                Ok(out)
            }
            LirType::F16 => Ok(val),
            _ => self.emit_cast(&LirType::F32, ty, air2_lower::LirCastOp::SiToFp, val),
        }
    }

    fn adapt_f32_to_matrix_elem(&mut self, elem: LirMatrixElem, val: Id) -> Id {
        match elem {
            LirMatrixElem::F16 if self.caps.has_float16 => {
                let ty_f16 = self.b.ty_f16();
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_CONVERT, &[ty_f16, out, val]);
                out
            }
            _ => val,
        }
    }
}

fn matrix_elem_lir_type(elem: LirMatrixElem) -> (LirType, u32) {
    match elem {
        LirMatrixElem::F16 => (LirType::F16, 2),
        LirMatrixElem::BF16 => (LirType::BF16, 2),
        LirMatrixElem::F32 => (LirType::F32, 4),
    }
}
