// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Extended math, pack/unpack, 3-operand min/max/median, saturating conversion,
//! and relational reduction lowering for `air2-spirv`.

use air2_core::error::AirError;
use air2_lower::{lir_type_layout, LirCastOp, LirConst, LirMathOp, LirType, LirValId};

use crate::emit::FuncEmitCtx;
use crate::spv::{
    push_inst, Id, GLSL_FCLAMP, GLSL_FMAX, GLSL_FMIN, GLSL_LDEXP, GLSL_LOG2, GLSL_PACK_HALF_2X16,
    GLSL_PACK_SNORM_2X16, GLSL_PACK_SNORM_4X8, GLSL_PACK_UNORM_2X16, GLSL_PACK_UNORM_4X8,
    GLSL_POW, GLSL_SCLAMP, GLSL_SMAX, GLSL_SMIN, GLSL_TRUNC, GLSL_UCLAMP, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF_2X16, GLSL_UNPACK_SNORM_2X16, GLSL_UNPACK_SNORM_4X8, GLSL_UNPACK_UNORM_2X16,
    GLSL_UNPACK_UNORM_4X8, OP_ALL, OP_ANY, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U,
    OP_EXT_INST, OP_F_ADD, OP_F_CONVERT, OP_F_DIV, OP_F_MUL, OP_F_ORD_LESS_THAN_EQUAL, OP_F_SUB,
    OP_I_SUB, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_S_CONVERT,
    OP_U_CONVERT,
};

fn scalar_bits(ty: &LirType) -> Option<u8> {
    match ty {
        LirType::Bool => Some(1),
        LirType::Int { bits, .. } => Some(*bits),
        LirType::Vec { elem, .. } => scalar_bits(elem),
        _ => None,
    }
}

fn is_fp_ty(ty: &LirType) -> bool {
    match ty {
        LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => true,
        LirType::Vec { elem, .. } => is_fp_ty(elem),
        _ => false,
    }
}

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn splat_f32_for_type(&mut self, ty: &LirType, val: f32) -> (Id, Id) {
        let ty_f32 = self.b.ty_f32();
        let c = self.b.const_f32(val);
        match ty {
            LirType::Vec { len, .. } if (2..=4).contains(len) => {
                let vty = self.b.ty_vec(ty_f32, u32::from(*len));
                let elems = vec![c; usize::from(*len)];
                (vty, self.b.const_composite(vty, &elems))
            }
            _ => (ty_f32, c),
        }
    }

    pub(crate) fn ensure_f32_val(&mut self, val: Id, val_ty: &LirType) -> Result<(Id, Id), AirError> {
        let ty_f32 = self.b.ty_f32();
        match val_ty {
            LirType::F32 | LirType::BF16 => Ok((val, ty_f32)),
            LirType::F16 => {
                if self.caps.has_float16 {
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_CONVERT, &[ty_f32, res, val]);
                    Ok((res, ty_f32))
                } else {
                    Ok((val, ty_f32))
                }
            }
            LirType::F64 => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_CONVERT, &[ty_f32, res, val]);
                Ok((res, ty_f32))
            }
            LirType::Vec { elem, len } if (2..=4).contains(len) => {
                let v_f32 = self.b.ty_vec(ty_f32, u32::from(*len));
                if matches!(elem.as_ref(), LirType::F32 | LirType::BF16)
                    || (matches!(elem.as_ref(), LirType::F16) && !self.caps.has_float16)
                {
                    Ok((val, v_f32))
                } else {
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_CONVERT, &[v_f32, res, val]);
                    Ok((res, v_f32))
                }
            }
            _ => Ok((val, self.lower_type(val_ty)?)),
        }
    }

    pub(crate) fn adapt_f32_to_lir_float(
        &mut self,
        f32_val: Id,
        dst_ty: &LirType,
    ) -> Result<Id, AirError> {
        let dst_spv = self.lower_type(dst_ty)?;
        let need_conv = match dst_ty {
            LirType::F16 => self.caps.has_float16,
            LirType::F64 => true,
            LirType::Vec { elem, len } if (2..=4).contains(len) => {
                (matches!(elem.as_ref(), LirType::F16) && self.caps.has_float16)
                    || matches!(elem.as_ref(), LirType::F64)
            }
            _ => false,
        };
        if need_conv {
            let res = self.b.alloc_id();
            push_inst(&mut self.body, OP_F_CONVERT, &[dst_spv, res, f32_val]);
            Ok(res)
        } else {
            Ok(f32_val)
        }
    }

    /// Lower extended math, WindowServer pack/unpack, 3-operand min/max/median,
    /// relational `any`/`all`, `fmod`, `log10`, `ldexp`, and funnel shifts.
    pub(crate) fn emit_math_op_ext(
        &mut self,
        ty: &LirType,
        op: LirMathOp,
        args: &[LirValId],
    ) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        let glsl = self.b.glsl_ext_id;

        match op {
            LirMathOp::FMin3
            | LirMathOp::SMin3
            | LirMathOp::UMin3
            | LirMathOp::FMax3
            | LirMathOp::SMax3
            | LirMathOp::UMax3 => {
                let a = self.eval_val(args[0])?;
                let b = self.eval_val(args[1])?;
                let c = self.eval_val(args[2])?;
                let glsl_op = match op {
                    LirMathOp::FMin3 => GLSL_FMIN,
                    LirMathOp::SMin3 => GLSL_SMIN,
                    LirMathOp::UMin3 => GLSL_UMIN,
                    LirMathOp::FMax3 => GLSL_FMAX,
                    LirMathOp::SMax3 => GLSL_SMAX,
                    LirMathOp::UMax3 => GLSL_UMAX,
                    _ => unreachable!(),
                };
                let t = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, t, glsl, glsl_op, a, b]);
                let out = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, out, glsl, glsl_op, t, c],
                );
                Ok(out)
            }
            LirMathOp::FMedian3 | LirMathOp::SMedian3 | LirMathOp::UMedian3 => {
                let a = self.eval_val(args[0])?;
                let b = self.eval_val(args[1])?;
                let c = self.eval_val(args[2])?;
                let (min_op, max_op) = match op {
                    LirMathOp::FMedian3 => (GLSL_FMIN, GLSL_FMAX),
                    LirMathOp::SMedian3 => (GLSL_SMIN, GLSL_SMAX),
                    LirMathOp::UMedian3 => (GLSL_UMIN, GLSL_UMAX),
                    _ => unreachable!(),
                };
                let lo = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, lo, glsl, min_op, a, b]);
                let hi = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, hi, glsl, max_op, a, b]);
                let hi_c = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, hi_c, glsl, min_op, hi, c],
                );
                let out = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, out, glsl, max_op, lo, hi_c],
                );
                Ok(out)
            }
            LirMathOp::PackUnorm4x8
            | LirMathOp::PackSnorm4x8
            | LirMathOp::PackUnorm2x16
            | LirMathOp::PackSnorm2x16
            | LirMathOp::PackHalf2x16 => {
                let a_ty = self.type_of_val(args[0]);
                let a = self.eval_val(args[0])?;
                if op == LirMathOp::PackHalf2x16
                    && self.caps.has_float16
                    && matches!(&a_ty, LirType::Vec { elem, len: 2 } if matches!(elem.as_ref(), LirType::F16))
                {
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[spv_ty, res, a]);
                    return Ok(res);
                }
                let (a_f32, _) = self.ensure_f32_val(a, &a_ty)?;
                let gop = match op {
                    LirMathOp::PackUnorm4x8 => GLSL_PACK_UNORM_4X8,
                    LirMathOp::PackSnorm4x8 => GLSL_PACK_SNORM_4X8,
                    LirMathOp::PackUnorm2x16 => GLSL_PACK_UNORM_2X16,
                    LirMathOp::PackSnorm2x16 => GLSL_PACK_SNORM_2X16,
                    LirMathOp::PackHalf2x16 => GLSL_PACK_HALF_2X16,
                    _ => unreachable!(),
                };
                let ty_u32 = self.b.ty_u32();
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[ty_u32, res, glsl, gop, a_f32]);
                if spv_ty != ty_u32 {
                    let conv = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[spv_ty, conv, res]);
                    Ok(conv)
                } else {
                    Ok(res)
                }
            }
            LirMathOp::PackUnormRgb565 => {
                let a_ty = self.type_of_val(args[0]);
                let a = self.eval_val(args[0])?;
                let (a_f32, _) = self.ensure_f32_val(a, &a_ty)?;
                let ty_f32 = self.b.ty_f32();
                let ty_u32 = self.b.ty_u32();
                let c0 = self.b.const_f32(0.0);
                let c1 = self.b.const_f32(1.0);
                let c31 = self.b.const_f32(31.0);
                let c63 = self.b.const_f32(63.0);
                let chalf = self.b.const_f32(0.5);
                let s5 = self.b.const_u32(5);
                let s11 = self.b.const_u32(11);
                let mut lanes = [0u32; 3];
                for (i, slot) in lanes.iter_mut().enumerate() {
                    let ch = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_f32, ch, a_f32, i as u32],
                    );
                    let clamped = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, clamped, glsl, GLSL_FCLAMP, ch, c0, c1],
                    );
                    let scale = if i == 1 { c63 } else { c31 };
                    let scaled = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, scaled, clamped, scale]);
                    let rounded = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_ADD, &[ty_f32, rounded, scaled, chalf]);
                    let u = self.b.alloc_id();
                    push_inst(&mut self.body, OP_CONVERT_F_TO_U, &[ty_u32, u, rounded]);
                    *slot = u;
                }
                let g_sh = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, g_sh, lanes[1], s5],
                );
                let b_sh = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, b_sh, lanes[2], s11],
                );
                let rg = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, rg, lanes[0], g_sh]);
                let rgb = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, rgb, rg, b_sh]);
                if spv_ty != ty_u32 {
                    let conv = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[spv_ty, conv, rgb]);
                    Ok(conv)
                } else {
                    Ok(rgb)
                }
            }
            LirMathOp::UnpackUnorm4x8
            | LirMathOp::UnpackSnorm4x8
            | LirMathOp::UnpackUnorm2x16
            | LirMathOp::UnpackSnorm2x16
            | LirMathOp::UnpackHalf2x16 => {
                let a = self.eval_val(args[0])?;
                let a_ty = self.type_of_val(args[0]);
                let ty_u32 = self.b.ty_u32();
                let a_u32 = if self.lower_type(&a_ty)? != ty_u32 {
                    let c = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, c, a]);
                    c
                } else {
                    a
                };
                if op == LirMathOp::UnpackHalf2x16
                    && self.caps.has_float16
                    && matches!(ty, LirType::Vec { elem, len: 2 } if matches!(elem.as_ref(), LirType::F16))
                {
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[spv_ty, res, a_u32]);
                    return Ok(res);
                }
                let ty_f32 = self.b.ty_f32();
                let (gop, n_lanes) = match op {
                    LirMathOp::UnpackUnorm4x8 => (GLSL_UNPACK_UNORM_4X8, 4),
                    LirMathOp::UnpackSnorm4x8 => (GLSL_UNPACK_SNORM_4X8, 4),
                    LirMathOp::UnpackUnorm2x16 => (GLSL_UNPACK_UNORM_2X16, 2),
                    LirMathOp::UnpackSnorm2x16 => (GLSL_UNPACK_SNORM_2X16, 2),
                    LirMathOp::UnpackHalf2x16 => (GLSL_UNPACK_HALF_2X16, 2),
                    _ => unreachable!(),
                };
                let v_f32_ty = self.b.ty_vec(ty_f32, n_lanes);
                let unpacked = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[v_f32_ty, unpacked, glsl, gop, a_u32],
                );
                self.adapt_f32_to_lir_float(unpacked, ty)
            }
            LirMathOp::UnpackUnorm4x8Srgb => {
                let a = self.eval_val(args[0])?;
                let ty_f32 = self.b.ty_f32();
                let ty_v4f = self.b.ty_vec(ty_f32, 4);
                let ty_bool = self.b.ty_bool();
                let u = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[ty_v4f, u, glsl, GLSL_UNPACK_UNORM_4X8, a],
                );
                let c_thresh = self.b.const_f32(0.04045);
                let c_inv1292 = self.b.const_f32(1.0 / 12.92);
                let c_a = self.b.const_f32(0.055);
                let c_inv1055 = self.b.const_f32(1.0 / 1.055);
                let c_gamma = self.b.const_f32(2.4);
                let mut comps = [0u32; 4];
                for idx in 0..3u32 {
                    let ch = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_f32, ch, u, idx]);
                    let lin = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, lin, ch, c_inv1292]);
                    let plus = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_ADD, &[ty_f32, plus, ch, c_a]);
                    let scaled = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, scaled, plus, c_inv1055]);
                    let powv = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, powv, glsl, GLSL_POW, scaled, c_gamma],
                    );
                    let cond = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_F_ORD_LESS_THAN_EQUAL,
                        &[ty_bool, cond, ch, c_thresh],
                    );
                    let sel = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_f32, sel, cond, lin, powv]);
                    comps[idx as usize] = sel;
                }
                let alpha = self.b.alloc_id();
                push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_f32, alpha, u, 3]);
                comps[3] = alpha;
                let vec4_f32 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[ty_v4f, vec4_f32, comps[0], comps[1], comps[2], comps[3]],
                );
                self.adapt_f32_to_lir_float(vec4_f32, ty)
            }
            LirMathOp::Any | LirMathOp::All => {
                let a = self.eval_val(args[0])?;
                let a_ty = self.type_of_val(args[0]);
                if matches!(a_ty, LirType::Vec { .. }) {
                    let opcode = if op == LirMathOp::Any { OP_ANY } else { OP_ALL };
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, opcode, &[spv_ty, res, a]);
                    Ok(res)
                } else {
                    Ok(a)
                }
            }
            LirMathOp::FMod => {
                let x = self.eval_val(args[0])?;
                let y = self.eval_val(args[1])?;
                let q = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_DIV, &[spv_ty, q, x, y]);
                let t = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, t, glsl, GLSL_TRUNC, q]);
                let prod = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, prod, t, y]);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_SUB, &[spv_ty, res, x, prod]);
                Ok(res)
            }
            LirMathOp::Log10 => {
                let x = self.eval_val(args[0])?;
                let l2 = self.b.alloc_id();
                push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, l2, glsl, GLSL_LOG2, x]);
                let (_, c_scale_f32) = self.splat_f32_for_type(ty, std::f32::consts::LOG10_2);
                let c_scale = self.adapt_f32_to_lir_float(c_scale_f32, ty)?;
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, res, l2, c_scale]);
                Ok(res)
            }
            LirMathOp::Ldexp => {
                let x = self.eval_val(args[0])?;
                let e = self.eval_val(args[1])?;
                let e_ty = self.type_of_val(args[1]);
                let ty_i32 = self.b.ty_i32();
                let exp_spv_ty = match &e_ty {
                    LirType::Vec { len, .. } if (2..=4).contains(len) => {
                        self.b.ty_vec(ty_i32, u32::from(*len))
                    }
                    _ => ty_i32,
                };
                let e_i32 = if self.lower_type(&e_ty)? != exp_spv_ty {
                    let c = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[exp_spv_ty, c, e]);
                    c
                } else {
                    e
                };
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, res, glsl, GLSL_LDEXP, x, e_i32],
                );
                Ok(res)
            }
            LirMathOp::Fshl | LirMathOp::Fshr => {
                let a = self.eval_val(args[0])?;
                let b = self.eval_val(args[1])?;
                let s = self.eval_val(args[2])?;
                let bits = u32::from(scalar_bits(ty).unwrap_or(32));
                let mask_val = bits.saturating_sub(1);
                let c_mask = self.splat_int_const(ty, spv_ty, u64::from(mask_val));
                let c_bits = self.splat_int_const(ty, spv_ty, u64::from(bits));
                let sh = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[spv_ty, sh, s, c_mask]);
                let inv = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_SUB, &[spv_ty, inv, c_bits, sh]);
                let inv_m = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[spv_ty, inv_m, inv, c_mask]);
                let (p1, p2) = if op == LirMathOp::Fshl {
                    let l = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[spv_ty, l, a, sh]);
                    let r = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[spv_ty, r, b, inv_m],
                    );
                    (l, r)
                } else {
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[spv_ty, r, b, sh]);
                    let l = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[spv_ty, l, a, inv_m],
                    );
                    (l, r)
                };
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[spv_ty, res, p1, p2]);
                Ok(res)
            }
            _ => Err(AirError::Unsupported(format!(
                "math op {op:?} is unsupported in direct SPIR-V BDA"
            ))),
        }
    }

    fn splat_int_const(&mut self, ty: &LirType, spv_ty: Id, val: u64) -> Id {
        let bits = scalar_bits(ty).unwrap_or(32);
        let sc = match bits {
            8 if self.caps.has_int8 => {
                let t = self.b.ty_u8();
                self.b.const_scalar32(t, val as u32 & 0xFF)
            }
            16 if self.caps.has_int16 => {
                let t = self.b.ty_u16();
                self.b.const_scalar32(t, val as u32 & 0xFFFF)
            }
            64 => self.b.const_u64(val),
            _ => self.b.const_u32(val as u32),
        };
        if let LirType::Vec { len, .. } = ty {
            if (2..=4).contains(len) {
                let elems = vec![sc; usize::from(*len)];
                return self.b.const_composite(spv_ty, &elems);
            }
        }
        sc
    }

    /// Lower `air.convert.<dk>.<dt>.<sk>.<st>.sat` by clamping into the destination
    /// integer range before converting.
    pub(crate) fn emit_saturating_cast(
        &mut self,
        dst_ty: &LirType,
        src_ty: &LirType,
        src_signed: bool,
        dst_signed: bool,
        operand: Id,
    ) -> Result<Id, AirError> {
        let dst_spv = self.lower_type(dst_ty)?;
        let glsl = self.b.glsl_ext_id;

        // Float -> Float: saturating cast behaves as standard float convert.
        if is_fp_ty(dst_ty) && is_fp_ty(src_ty) {
            return self.emit_cast(dst_ty, src_ty, LirCastOp::FpTrunc, operand);
        }
        // Int -> Float: saturating cast behaves as standard int-to-float.
        if is_fp_ty(dst_ty) {
            let op = if src_signed {
                LirCastOp::SiToFp
            } else {
                LirCastOp::UiToFp
            };
            return self.emit_cast(dst_ty, src_ty, op, operand);
        }

        let dst_bits = scalar_bits(dst_ty).unwrap_or(32);
        if is_fp_ty(src_ty) {
            let (f_val, f_spv) = self.ensure_f32_val(operand, src_ty)?;
            let (lo_f, hi_f) = match (dst_signed, dst_bits) {
                (true, 8) => (-128.0f32, 127.0f32),
                (false, 8) => (0.0f32, 255.0f32),
                (true, 16) => (-32768.0f32, 32767.0f32),
                (false, 16) => (0.0f32, 65535.0f32),
                (true, _) => (-2147483648.0f32, 2147483520.0f32),
                (false, _) => (0.0f32, 4294967040.0f32),
            };
            let (_, c_lo) = self.splat_f32_for_type(src_ty, lo_f);
            let (_, c_hi) = self.splat_f32_for_type(src_ty, hi_f);
            let clamped = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[f_spv, clamped, glsl, GLSL_FCLAMP, f_val, c_lo, c_hi],
            );
            let conv_op = if dst_signed {
                OP_CONVERT_F_TO_S
            } else {
                OP_CONVERT_F_TO_U
            };
            let out = self.b.alloc_id();
            push_inst(&mut self.body, conv_op, &[dst_spv, out, clamped]);
            return Ok(out);
        }

        // Integer -> Integer saturating conversion: clamp in source width, then convert.
        let src_bits = scalar_bits(src_ty).unwrap_or(32);
        let src_spv = self.lower_type(src_ty)?;
        let (lo_u, hi_u): (u64, u64) = match (dst_signed, dst_bits) {
            (true, 8) => ((-128i64) as u64, 127u64),
            (false, 8) => (0u64, 255u64),
            (true, 16) => ((-32768i64) as u64, 32767u64),
            (false, 16) => (0u64, 65535u64),
            (true, 32) => ((i32::MIN as i64) as u64, i32::MAX as u64),
            (false, 32) => (0u64, u64::from(u32::MAX)),
            (true, _) => (i64::MIN as u64, i64::MAX as u64),
            (false, _) => (0u64, u64::MAX),
        };
        let clamped = if src_bits > dst_bits || (src_signed != dst_signed) {
            let clamp_op = if src_signed { GLSL_SCLAMP } else { GLSL_UCLAMP };
            let eff_lo = if !src_signed && dst_signed { 0u64 } else { lo_u };
            let c_lo = self.splat_int_const(src_ty, src_spv, eff_lo);
            let c_hi = self.splat_int_const(src_ty, src_spv, hi_u);
            let res = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[src_spv, res, glsl, clamp_op, operand, c_lo, c_hi],
            );
            res
        } else {
            operand
        };
        if dst_spv == src_spv {
            if !self.caps.has_int8 && dst_bits == 8 {
                let m = self.splat_int_const(dst_ty, dst_spv, 0xFF);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[dst_spv, res, clamped, m]);
                return Ok(res);
            }
            if !self.caps.has_int16 && dst_bits == 16 {
                let m = self.splat_int_const(dst_ty, dst_spv, 0xFFFF);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[dst_spv, res, clamped, m]);
                return Ok(res);
            }
            return Ok(clamped);
        }
        let conv_op = if src_signed {
            OP_S_CONVERT
        } else {
            OP_U_CONVERT
        };
        let out = self.b.alloc_id();
        push_inst(&mut self.body, conv_op, &[dst_spv, out, clamped]);
        Ok(out)
    }
}

pub(crate) fn serialize_lir_const_words(
    ty: &LirType,
    init: Option<&LirConst>,
    num_words: usize,
) -> Vec<u32> {
    let mut bytes = vec![0u8; num_words * 4];
    if let Some(c) = init {
        write_const_bytes(ty, c, &mut bytes, 0);
    }
    let mut words = Vec::with_capacity(num_words);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    words
}

fn write_const_bytes(ty: &LirType, c: &LirConst, out: &mut [u8], off: usize) {
    match c {
        LirConst::Bool(v) => {
            if off < out.len() {
                out[off] = u8::from(*v);
            }
        }
        LirConst::Int { bits, value } => {
            let n = usize::from(*bits).div_ceil(8).min(8);
            let le = value.to_le_bytes();
            for i in 0..n {
                if off + i < out.len() {
                    out[off + i] = le[i];
                }
            }
        }
        LirConst::F16(bits) | LirConst::BF16(bits) => {
            let le = bits.to_le_bytes();
            for i in 0..2 {
                if off + i < out.len() {
                    out[off + i] = le[i];
                }
            }
        }
        LirConst::F32(f) => {
            let le = f.to_le_bytes();
            for i in 0..4 {
                if off + i < out.len() {
                    out[off + i] = le[i];
                }
            }
        }
        LirConst::F64(f) => {
            let le = f.to_le_bytes();
            for i in 0..8 {
                if off + i < out.len() {
                    out[off + i] = le[i];
                }
            }
        }
        LirConst::Aggregate(elems) => match ty {
            LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                let (es, _) = lir_type_layout(elem);
                for (i, e) in elems.iter().enumerate() {
                    write_const_bytes(elem, e, out, off + i * (es as usize));
                }
            }
            LirType::Struct { fields, packed } => {
                let mut rel = 0usize;
                for (f, e) in fields.iter().zip(elems.iter()) {
                    let (fs, fa) = lir_type_layout(f);
                    if !*packed && fa > 1 {
                        let rem = rel % (fa as usize);
                        if rem != 0 {
                            rel += (fa as usize) - rem;
                        }
                    }
                    write_const_bytes(f, e, out, off + rel);
                    rel += fs as usize;
                }
            }
            _ => {}
        },
        LirConst::Data(words) => match ty {
            LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                let (es, _) = lir_type_layout(elem);
                for (i, &w) in words.iter().enumerate() {
                    let le = w.to_le_bytes();
                    for (b, &byte) in le.iter().enumerate().take((es as usize).min(8)) {
                        let idx = off + i * (es as usize) + b;
                        if idx < out.len() {
                            out[idx] = byte;
                        }
                    }
                }
            }
            _ => {}
        },
        LirConst::Null | LirConst::Undef | LirConst::GlobalAddr { .. } => {}
    }
}

pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}
