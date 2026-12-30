// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! ALU, cast, comparison, math, barrier, and subgroup lowering for `air2-spirv`.

use air2_core::error::AirError;
use air2_lower::{
    f32_to_f16_bits, LirBarrierFlags, LirBarrierScope, LirBinOp, LirCastOp, LirCmpPred, LirMathOp,
    LirSubgroupKind, LirSubgroupScope, LirType, LirValId,
};

use crate::emit::FuncEmitCtx;
use crate::spv::{
    push_inst, Id, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC,
    CAP_GROUP_NON_UNIFORM_BALLOT, CAP_GROUP_NON_UNIFORM_CLUSTERED, CAP_GROUP_NON_UNIFORM_QUAD,
    CAP_GROUP_NON_UNIFORM_SHUFFLE, CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
    CAP_GROUP_NON_UNIFORM_VOTE, GLSL_ACOS, GLSL_ACOSH, GLSL_ASIN, GLSL_ASINH, GLSL_ATAN,
    GLSL_ATAN2, GLSL_ATANH, GLSL_CEIL, GLSL_COS, GLSL_COSH, GLSL_CROSS, GLSL_DISTANCE, GLSL_EXP,
    GLSL_EXP2, GLSL_FABS, GLSL_FCLAMP, GLSL_FIND_ILSB, GLSL_FIND_UMSB, GLSL_FLOOR, GLSL_FMA,
    GLSL_FMAX, GLSL_FMIN, GLSL_FMIX, GLSL_FRACT, GLSL_FSIGN, GLSL_INVERSE_SQRT, GLSL_LENGTH,
    GLSL_LOG, GLSL_LOG2, GLSL_NORMALIZE, GLSL_POW, GLSL_REFLECT, GLSL_REFRACT, GLSL_ROUND_EVEN,
    GLSL_SABS, GLSL_SCLAMP, GLSL_SIN, GLSL_SINH, GLSL_SMAX, GLSL_SMIN, GLSL_SMOOTHSTEP, GLSL_SQRT,
    GLSL_SSIGN, GLSL_STEP, GLSL_TAN, GLSL_TANH, GLSL_TRUNC, GLSL_UCLAMP, GLSL_UMAX, GLSL_UMIN,
    GROUP_OP_CLUSTERED_REDUCE, GROUP_OP_EXCLUSIVE_SCAN, GROUP_OP_INCLUSIVE_SCAN, GROUP_OP_REDUCE,
    MEM_SEM_ACQUIRE_RELEASE, MEM_SEM_IMAGE_MEM, MEM_SEM_NONE, MEM_SEM_UNIFORM_MEM,
    MEM_SEM_WORKGROUP_MEM, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BIT_COUNT,
    OP_BIT_REVERSE, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONTROL_BARRIER,
    OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_DOT,
    OP_EXT_INST, OP_F_ADD, OP_F_CONVERT, OP_F_DIV, OP_F_MUL, OP_F_NEGATE, OP_F_ORD_EQUAL,
    OP_F_ORD_GREATER_THAN, OP_F_ORD_GREATER_THAN_EQUAL, OP_F_ORD_LESS_THAN,
    OP_F_ORD_LESS_THAN_EQUAL, OP_F_ORD_NOT_EQUAL, OP_F_REM, OP_F_SUB, OP_F_UNORD_EQUAL,
    OP_F_UNORD_GREATER_THAN, OP_F_UNORD_GREATER_THAN_EQUAL, OP_F_UNORD_LESS_THAN,
    OP_F_UNORD_LESS_THAN_EQUAL, OP_F_UNORD_NOT_EQUAL, OP_GROUP_NON_UNIFORM_ALL,
    OP_GROUP_NON_UNIFORM_ANY, OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_BITWISE_AND,
    OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    OP_GROUP_NON_UNIFORM_BROADCAST, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
    OP_GROUP_NON_UNIFORM_F_ADD, OP_GROUP_NON_UNIFORM_F_MAX, OP_GROUP_NON_UNIFORM_F_MIN,
    OP_GROUP_NON_UNIFORM_F_MUL, OP_GROUP_NON_UNIFORM_I_ADD, OP_GROUP_NON_UNIFORM_I_MUL,
    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, OP_GROUP_NON_UNIFORM_QUAD_SWAP,
    OP_GROUP_NON_UNIFORM_SHUFFLE, OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
    OP_GROUP_NON_UNIFORM_SHUFFLE_UP, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, OP_GROUP_NON_UNIFORM_S_MAX,
    OP_GROUP_NON_UNIFORM_S_MIN, OP_GROUP_NON_UNIFORM_U_MAX, OP_GROUP_NON_UNIFORM_U_MIN, OP_IS_INF,
    OP_IS_NAN, OP_I_ADD, OP_I_EQUAL, OP_I_MUL, OP_I_NOT_EQUAL, OP_I_SUB, OP_LOGICAL_AND,
    OP_LOGICAL_EQUAL, OP_LOGICAL_NOT, OP_LOGICAL_NOT_EQUAL, OP_LOGICAL_OR, OP_MEMORY_BARRIER,
    OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL,
    OP_S_CONVERT, OP_S_DIV, OP_S_GREATER_THAN, OP_S_GREATER_THAN_EQUAL, OP_S_LESS_THAN,
    OP_S_LESS_THAN_EQUAL, OP_S_MUL_EXTENDED, OP_S_REM, OP_U_CONVERT, OP_U_DIV, OP_U_GREATER_THAN,
    OP_U_GREATER_THAN_EQUAL, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL, OP_U_MOD, OP_U_MUL_EXTENDED,
    OP_VECTOR_EXTRACT_DYNAMIC, SCOPE_DEVICE, SCOPE_SUBGROUP, SCOPE_WORKGROUP,
};

fn is_bool_ty(ty: &LirType) -> bool {
    match ty {
        LirType::Bool => true,
        LirType::Vec { elem, .. } => is_bool_ty(elem),
        _ => false,
    }
}

fn is_float_ty(ty: &LirType) -> bool {
    match ty {
        LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => true,
        LirType::Vec { elem, .. } => is_float_ty(elem),
        _ => false,
    }
}

fn scalar_int_bits(ty: &LirType) -> Option<u8> {
    match ty {
        LirType::Bool => Some(1),
        LirType::Int { bits, .. } => Some(*bits),
        LirType::Vec { elem, .. } => scalar_int_bits(elem),
        _ => None,
    }
}

impl<'a> FuncEmitCtx<'a> {
    fn is_emulated_narrow_int(&self, ty: &LirType) -> Option<u8> {
        match scalar_int_bits(ty) {
            Some(8) if !self.caps.has_int8 => Some(8),
            Some(16) if !self.caps.has_int16 => Some(16),
            Some(b) if b > 1 && b < 32 && b != 8 && b != 16 => Some(b),
            _ => None,
        }
    }

    fn mask_emulated_narrow(&mut self, ty: &LirType, spv_ty: Id, val: Id, bits: u8) -> Id {
        let mask_u32 = (1u32 << bits) - 1;
        let mask_c = self.splat_const_u32_like(ty, mask_u32);
        let res = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[spv_ty, res, val, mask_c]);
        res
    }

    fn sext_emulated_narrow(&mut self, ty: &LirType, spv_ty: Id, val: Id, bits: u8) -> Id {
        let sh_c = self.splat_const_u32_like(ty, 32u32 - u32::from(bits));
        let shl = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[spv_ty, shl, val, sh_c],
        );
        let res = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_ARITHMETIC,
            &[spv_ty, res, shl, sh_c],
        );
        res
    }

    fn splat_const_u32_like(&mut self, ty: &LirType, val: u32) -> Id {
        let c = self.b.const_u32(val);
        if let LirType::Vec { len, .. } = ty {
            if (2..=4).contains(len) {
                let ty_u32 = self.b.ty_u32();
                let vty = self.b.ty_vec(ty_u32, u32::from(*len));
                let lanes = vec![c; usize::from(*len)];
                return self.b.const_composite(vty, &lanes);
            }
        }
        c
    }

    pub(crate) fn emit_binop(
        &mut self,
        ty: &LirType,
        op: LirBinOp,
        lhs: Id,
        rhs: Id,
    ) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        // Wide vectors (> 4 lanes) are represented as OpTypeArray: scalarize element-wise.
        if let LirType::Vec { elem, len } = ty {
            if *len > 4 {
                let elem_spv = self.lower_type(elem)?;
                let mut lanes = Vec::with_capacity(usize::from(*len));
                for idx in 0..u32::from(*len) {
                    let li = self.b.alloc_id();
                    let ri = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        crate::spv::OP_COMPOSITE_EXTRACT,
                        &[elem_spv, li, lhs, idx],
                    );
                    push_inst(
                        &mut self.body,
                        crate::spv::OP_COMPOSITE_EXTRACT,
                        &[elem_spv, ri, rhs, idx],
                    );
                    lanes.push(self.emit_binop(elem, op, li, ri)?);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(lanes);
                push_inst(&mut self.body, crate::spv::OP_COMPOSITE_CONSTRUCT, &ops);
                return Ok(out);
            }
        }
        if is_bool_ty(ty) {
            let opcode = match op {
                LirBinOp::And => OP_LOGICAL_AND,
                LirBinOp::Or => OP_LOGICAL_OR,
                LirBinOp::Xor | LirBinOp::Sub | LirBinOp::Add => OP_LOGICAL_NOT_EQUAL,
                _ => OP_LOGICAL_AND,
            };
            let res = self.b.alloc_id();
            push_inst(&mut self.body, opcode, &[spv_ty, res, lhs, rhs]);
            return Ok(res);
        }
        let narrow = self.is_emulated_narrow_int(ty);
        let (eff_l, eff_r) = if let Some(nb) = narrow {
            match op {
                LirBinOp::SDiv | LirBinOp::SRem => (
                    self.sext_emulated_narrow(ty, spv_ty, lhs, nb),
                    self.sext_emulated_narrow(ty, spv_ty, rhs, nb),
                ),
                LirBinOp::AShr => (
                    self.sext_emulated_narrow(ty, spv_ty, lhs, nb),
                    self.mask_emulated_narrow(ty, spv_ty, rhs, nb),
                ),
                LirBinOp::UDiv | LirBinOp::URem | LirBinOp::LShr => (
                    self.mask_emulated_narrow(ty, spv_ty, lhs, nb),
                    self.mask_emulated_narrow(ty, spv_ty, rhs, nb),
                ),
                _ => (lhs, rhs),
            }
        } else {
            (lhs, rhs)
        };
        let opcode = match op {
            LirBinOp::Add => OP_I_ADD,
            LirBinOp::Sub => OP_I_SUB,
            LirBinOp::Mul => OP_I_MUL,
            LirBinOp::UDiv => OP_U_DIV,
            LirBinOp::SDiv => OP_S_DIV,
            LirBinOp::URem => OP_U_MOD,
            LirBinOp::SRem => OP_S_REM,
            LirBinOp::Shl => OP_SHIFT_LEFT_LOGICAL,
            LirBinOp::LShr => OP_SHIFT_RIGHT_LOGICAL,
            LirBinOp::AShr => OP_SHIFT_RIGHT_ARITHMETIC,
            LirBinOp::And => OP_BITWISE_AND,
            LirBinOp::Or => OP_BITWISE_OR,
            LirBinOp::Xor => OP_BITWISE_XOR,
            LirBinOp::FAdd => OP_F_ADD,
            LirBinOp::FSub => OP_F_SUB,
            LirBinOp::FMul => OP_F_MUL,
            LirBinOp::FDiv => OP_F_DIV,
            LirBinOp::FRem => OP_F_REM,
        };
        let res = self.b.alloc_id();
        push_inst(&mut self.body, opcode, &[spv_ty, res, eff_l, eff_r]);
        if let Some(nb) = narrow {
            Ok(self.mask_emulated_narrow(ty, spv_ty, res, nb))
        } else {
            Ok(res)
        }
    }

    pub(crate) fn emit_fneg(&mut self, ty: &LirType, operand: Id) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        if let LirType::Vec { elem, len } = ty {
            if *len > 4 {
                let elem_spv = self.lower_type(elem)?;
                let mut lanes = Vec::with_capacity(usize::from(*len));
                for idx in 0..u32::from(*len) {
                    let oi = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        crate::spv::OP_COMPOSITE_EXTRACT,
                        &[elem_spv, oi, operand, idx],
                    );
                    lanes.push(self.emit_fneg(elem, oi)?);
                }
                let out = self.b.alloc_id();
                let mut ops = vec![spv_ty, out];
                ops.extend(lanes);
                push_inst(&mut self.body, crate::spv::OP_COMPOSITE_CONSTRUCT, &ops);
                return Ok(out);
            }
        }
        let res = self.b.alloc_id();
        push_inst(&mut self.body, OP_F_NEGATE, &[spv_ty, res, operand]);
        Ok(res)
    }

    pub(crate) fn emit_cast(
        &mut self,
        dst_ty: &LirType,
        src_ty: &LirType,
        op: LirCastOp,
        operand: Id,
    ) -> Result<Id, AirError> {
        let dst_spv = self.lower_type(dst_ty)?;
        let src_spv = self.lower_type(src_ty)?;
        if dst_spv == src_spv
            && matches!(
                op,
                LirCastOp::BitCast
                    | LirCastOp::AddrSpaceCast
                    | LirCastOp::Trunc
                    | LirCastOp::ZExt
                    | LirCastOp::SExt
                    | LirCastOp::FpExt
                    | LirCastOp::FpTrunc
            )
        {
            // When narrow integers (i8/i16) are emulated in u32 (!has_int8 / !has_int16),
            // Trunc/ZExt/SExt must still mask or sign-extend explicitly.
            if matches!(op, LirCastOp::Trunc | LirCastOp::ZExt) {
                let eff_bits = if op == LirCastOp::Trunc {
                    scalar_int_bits(dst_ty)
                } else {
                    scalar_int_bits(src_ty)
                };
                if let Some(b @ (8 | 16)) = eff_bits {
                    let mask = self.splat_const_scalar(dst_ty, dst_spv, (1u64 << b) - 1)?;
                    let res = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_BITWISE_AND,
                        &[dst_spv, res, operand, mask],
                    );
                    return Ok(res);
                }
            } else if op == LirCastOp::SExt {
                if let Some(b @ (8 | 16)) = scalar_int_bits(src_ty) {
                    let sh = self.splat_const_scalar(dst_ty, dst_spv, u64::from(32 - b))?;
                    let left = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_LEFT_LOGICAL,
                        &[dst_spv, left, operand, sh],
                    );
                    let res = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_ARITHMETIC,
                        &[dst_spv, res, left, sh],
                    );
                    return Ok(res);
                }
            }
            return Ok(operand);
        }

        // Bool <-> Int conversions: LLVM `trunc iN to i1` extracts bit 0 (`(x & 1) != 0`).
        if is_bool_ty(dst_ty) && !is_bool_ty(src_ty) {
            let zero = self.b.const_null(src_spv);
            let res = self.b.alloc_id();
            if is_float_ty(src_ty) {
                push_inst(
                    &mut self.body,
                    OP_F_ORD_NOT_EQUAL,
                    &[dst_spv, res, operand, zero],
                );
            } else if op == LirCastOp::Trunc {
                let one = self.splat_const_scalar(src_ty, src_spv, 1)?;
                let bit0 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[src_spv, bit0, operand, one],
                );
                push_inst(&mut self.body, OP_I_NOT_EQUAL, &[dst_spv, res, bit0, zero]);
            } else {
                push_inst(
                    &mut self.body,
                    OP_I_NOT_EQUAL,
                    &[dst_spv, res, operand, zero],
                );
            }
            return Ok(res);
        }
        if is_bool_ty(src_ty) && !is_bool_ty(dst_ty) {
            let one = self.splat_const_scalar(
                dst_ty,
                dst_spv,
                if op == LirCastOp::SExt { u64::MAX } else { 1 },
            )?;
            let zero = self.b.const_null(dst_spv);
            let res = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SELECT,
                &[dst_spv, res, operand, one, zero],
            );
            return Ok(res);
        }

        if op == LirCastOp::BitCast {
            if let Some(v) = self.emit_bf16_bitcast(src_ty, dst_ty, operand)? {
                return Ok(v);
            }
        }
        let opcode = match op {
            LirCastOp::Trunc | LirCastOp::ZExt => OP_U_CONVERT,
            LirCastOp::SExt => OP_S_CONVERT,
            LirCastOp::FpToUi => OP_CONVERT_F_TO_U,
            LirCastOp::FpToSi => OP_CONVERT_F_TO_S,
            LirCastOp::UiToFp => OP_CONVERT_U_TO_F,
            LirCastOp::SiToFp => OP_CONVERT_S_TO_F,
            LirCastOp::FpTrunc | LirCastOp::FpExt => OP_F_CONVERT,
            LirCastOp::BitCast => OP_BITCAST,
            LirCastOp::PtrToInt | LirCastOp::IntToPtr | LirCastOp::AddrSpaceCast => {
                return Ok(operand);
            }
        };
        let res = self.b.alloc_id();
        push_inst(&mut self.body, opcode, &[dst_spv, res, operand]);
        Ok(res)
    }

    pub(crate) fn emit_cmp(
        &mut self,
        lhs_ty: &LirType,
        pred: LirCmpPred,
        lhs: Id,
        rhs: Id,
    ) -> Result<Id, AirError> {
        let bool_ty = match lhs_ty {
            LirType::Vec { len, .. } => {
                let tb = self.b.ty_bool();
                self.b.ty_vec(tb, *len as u32)
            }
            _ => self.b.ty_bool(),
        };
        match pred {
            LirCmpPred::FFalse => return Ok(self.splat_const_bool(bool_ty, lhs_ty, false)),
            LirCmpPred::FTrue => return Ok(self.splat_const_bool(bool_ty, lhs_ty, true)),
            LirCmpPred::FOrd => {
                let n0 = self.b.alloc_id();
                let n1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_IS_NAN, &[bool_ty, n0, lhs]);
                push_inst(&mut self.body, OP_IS_NAN, &[bool_ty, n1, rhs]);
                let any = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_OR, &[bool_ty, any, n0, n1]);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_NOT, &[bool_ty, res, any]);
                return Ok(res);
            }
            LirCmpPred::FUno => {
                let n0 = self.b.alloc_id();
                let n1 = self.b.alloc_id();
                push_inst(&mut self.body, OP_IS_NAN, &[bool_ty, n0, lhs]);
                push_inst(&mut self.body, OP_IS_NAN, &[bool_ty, n1, rhs]);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_OR, &[bool_ty, res, n0, n1]);
                return Ok(res);
            }
            _ => {}
        }

        if is_bool_ty(lhs_ty) {
            let emit_not = |this: &mut Self, v: Id| -> Id {
                let r = this.b.alloc_id();
                push_inst(&mut this.body, OP_LOGICAL_NOT, &[bool_ty, r, v]);
                r
            };
            let res = match pred {
                LirCmpPred::IEq => {
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_EQUAL, &[bool_ty, r, lhs, rhs]);
                    r
                }
                LirCmpPred::INe => {
                    let r = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_LOGICAL_NOT_EQUAL,
                        &[bool_ty, r, lhs, rhs],
                    );
                    r
                }
                // Unsigned i1: true=1 > false=0; Signed i1: true=-1 < false=0.
                LirCmpPred::IUgt | LirCmpPred::ISlt => {
                    let nr = emit_not(self, rhs);
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_AND, &[bool_ty, r, lhs, nr]);
                    r
                }
                LirCmpPred::IUge | LirCmpPred::ISle => {
                    let nr = emit_not(self, rhs);
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_OR, &[bool_ty, r, lhs, nr]);
                    r
                }
                LirCmpPred::IUlt | LirCmpPred::ISgt => {
                    let nl = emit_not(self, lhs);
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_AND, &[bool_ty, r, nl, rhs]);
                    r
                }
                LirCmpPred::IUle | LirCmpPred::ISge => {
                    let nl = emit_not(self, lhs);
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_OR, &[bool_ty, r, nl, rhs]);
                    r
                }
                _ => {
                    let r = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_LOGICAL_NOT_EQUAL,
                        &[bool_ty, r, lhs, rhs],
                    );
                    r
                }
            };
            return Ok(res);
        }

        let (eff_l, eff_r) = if let Some(nb) = self.is_emulated_narrow_int(lhs_ty) {
            let lhs_spv = self.lower_type(lhs_ty)?;
            match pred {
                LirCmpPred::ISgt | LirCmpPred::ISge | LirCmpPred::ISlt | LirCmpPred::ISle => (
                    self.sext_emulated_narrow(lhs_ty, lhs_spv, lhs, nb),
                    self.sext_emulated_narrow(lhs_ty, lhs_spv, rhs, nb),
                ),
                _ => (
                    self.mask_emulated_narrow(lhs_ty, lhs_spv, lhs, nb),
                    self.mask_emulated_narrow(lhs_ty, lhs_spv, rhs, nb),
                ),
            }
        } else {
            (lhs, rhs)
        };

        let opcode = match pred {
            LirCmpPred::IEq => OP_I_EQUAL,
            LirCmpPred::INe => OP_I_NOT_EQUAL,
            LirCmpPred::IUgt => OP_U_GREATER_THAN,
            LirCmpPred::IUge => OP_U_GREATER_THAN_EQUAL,
            LirCmpPred::IUlt => OP_U_LESS_THAN,
            LirCmpPred::IUle => OP_U_LESS_THAN_EQUAL,
            LirCmpPred::ISgt => OP_S_GREATER_THAN,
            LirCmpPred::ISge => OP_S_GREATER_THAN_EQUAL,
            LirCmpPred::ISlt => OP_S_LESS_THAN,
            LirCmpPred::ISle => OP_S_LESS_THAN_EQUAL,
            LirCmpPred::FOeq => OP_F_ORD_EQUAL,
            LirCmpPred::FOgt => OP_F_ORD_GREATER_THAN,
            LirCmpPred::FOge => OP_F_ORD_GREATER_THAN_EQUAL,
            LirCmpPred::FOlt => OP_F_ORD_LESS_THAN,
            LirCmpPred::FOle => OP_F_ORD_LESS_THAN_EQUAL,
            LirCmpPred::FOne => OP_F_ORD_NOT_EQUAL,
            LirCmpPred::FUeq => OP_F_UNORD_EQUAL,
            LirCmpPred::FUgt => OP_F_UNORD_GREATER_THAN,
            LirCmpPred::FUge => OP_F_UNORD_GREATER_THAN_EQUAL,
            LirCmpPred::FUlt => OP_F_UNORD_LESS_THAN,
            LirCmpPred::FUle => OP_F_UNORD_LESS_THAN_EQUAL,
            LirCmpPred::FUne => OP_F_UNORD_NOT_EQUAL,
            LirCmpPred::FFalse | LirCmpPred::FTrue | LirCmpPred::FOrd | LirCmpPred::FUno => {
                unreachable!()
            }
        };
        let res = self.b.alloc_id();
        push_inst(&mut self.body, opcode, &[bool_ty, res, eff_l, eff_r]);
        Ok(res)
    }

    pub(crate) fn emit_math_op(
        &mut self,
        ty: &LirType,
        op: LirMathOp,
        arg_ids: &[LirValId],
    ) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        let mut args = Vec::with_capacity(arg_ids.len());
        for &aid in arg_ids {
            args.push(self.eval_val(aid)?);
        }

        let glsl_op = match op {
            LirMathOp::FAbs => Some(GLSL_FABS),
            LirMathOp::SAbs => Some(GLSL_SABS),
            LirMathOp::FSign => Some(GLSL_FSIGN),
            LirMathOp::SSign => Some(GLSL_SSIGN),
            LirMathOp::Floor => Some(GLSL_FLOOR),
            LirMathOp::Ceil => Some(GLSL_CEIL),
            LirMathOp::Trunc => Some(GLSL_TRUNC),
            LirMathOp::RoundEven => Some(GLSL_ROUND_EVEN),
            LirMathOp::Fract => Some(GLSL_FRACT),
            LirMathOp::Sqrt => Some(GLSL_SQRT),
            LirMathOp::Rsqrt => Some(GLSL_INVERSE_SQRT),
            LirMathOp::Sin => Some(GLSL_SIN),
            LirMathOp::Cos => Some(GLSL_COS),
            LirMathOp::Tan => Some(GLSL_TAN),
            LirMathOp::Asin => Some(GLSL_ASIN),
            LirMathOp::Acos => Some(GLSL_ACOS),
            LirMathOp::Atan => Some(GLSL_ATAN),
            LirMathOp::Atan2 => Some(GLSL_ATAN2),
            LirMathOp::Sinh => Some(GLSL_SINH),
            LirMathOp::Cosh => Some(GLSL_COSH),
            LirMathOp::Tanh => Some(GLSL_TANH),
            LirMathOp::Asinh => Some(GLSL_ASINH),
            LirMathOp::Acosh => Some(GLSL_ACOSH),
            LirMathOp::Atanh => Some(GLSL_ATANH),
            LirMathOp::Exp => Some(GLSL_EXP),
            LirMathOp::Exp2 => Some(GLSL_EXP2),
            LirMathOp::Log => Some(GLSL_LOG),
            LirMathOp::Log2 => Some(GLSL_LOG2),
            LirMathOp::Fma => Some(GLSL_FMA),
            LirMathOp::FMin => Some(GLSL_FMIN),
            LirMathOp::FMax => Some(GLSL_FMAX),
            LirMathOp::SMin => Some(GLSL_SMIN),
            LirMathOp::SMax => Some(GLSL_SMAX),
            LirMathOp::UMin => Some(GLSL_UMIN),
            LirMathOp::UMax => Some(GLSL_UMAX),
            LirMathOp::FClamp => Some(GLSL_FCLAMP),
            LirMathOp::SClamp => Some(GLSL_SCLAMP),
            LirMathOp::UClamp => Some(GLSL_UCLAMP),
            LirMathOp::Mix => Some(GLSL_FMIX),
            LirMathOp::Step => Some(GLSL_STEP),
            LirMathOp::SmoothStep => Some(GLSL_SMOOTHSTEP),
            LirMathOp::Length => Some(GLSL_LENGTH),
            LirMathOp::Normalize => Some(GLSL_NORMALIZE),
            LirMathOp::Distance => Some(GLSL_DISTANCE),
            LirMathOp::Cross => Some(GLSL_CROSS),
            LirMathOp::Reflect => Some(GLSL_REFLECT),
            LirMathOp::Refract => Some(GLSL_REFRACT),
            _ => None,
        };
        if let Some(ext_op) = glsl_op {
            let res = self.b.alloc_id();
            let mut ops = vec![spv_ty, res, self.b.glsl_ext_id, ext_op];
            ops.extend_from_slice(&args);
            push_inst(&mut self.body, OP_EXT_INST, &ops);
            return Ok(res);
        }

        match op {
            LirMathOp::Round => self.emit_round_half_away(ty, spv_ty, args[0]),
            LirMathOp::Pow => {
                // Metal pow(x, y) supports negative bases with integer exponents and 0^0 = 1,
                // whereas GLSL.std.450 Pow is undefined for x < 0.
                let x = args[0];
                let y = args[1];
                let bool_ty = self.bool_ty_like(ty);
                let c0 = self.splat_const_float(ty, spv_ty, 0.0)?;
                let c1 = self.splat_const_float(ty, spv_ty, 1.0)?;
                let chalf = self.splat_const_float(ty, spv_ty, 0.5)?;
                let c2 = self.splat_const_float(ty, spv_ty, 2.0)?;
                let abs_x = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, abs_x, self.b.glsl_ext_id, GLSL_FABS, x],
                );
                let raw_pow = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, raw_pow, self.b.glsl_ext_id, GLSL_POW, abs_x, y],
                );
                let y_is_zero = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_ORD_EQUAL, &[bool_ty, y_is_zero, y, c0]);
                let x_is_zero = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_F_ORD_EQUAL,
                    &[bool_ty, x_is_zero, abs_x, c0],
                );
                let y_gt_zero = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_F_ORD_GREATER_THAN,
                    &[bool_ty, y_gt_zero, y, c0],
                );
                let zero_pos = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_LOGICAL_AND,
                    &[bool_ty, zero_pos, x_is_zero, y_gt_zero],
                );
                let mag0 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[spv_ty, mag0, zero_pos, c0, raw_pow],
                );
                let mag = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[spv_ty, mag, y_is_zero, c1, mag0],
                );
                let is_neg_x = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_F_ORD_LESS_THAN,
                    &[bool_ty, is_neg_x, x, c0],
                );
                let y_half = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, y_half, y, chalf]);
                let floor_h = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, floor_h, self.b.glsl_ext_id, GLSL_FLOOR, y_half],
                );
                let even_y = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, even_y, floor_h, c2]);
                let is_odd = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_F_ORD_NOT_EQUAL,
                    &[bool_ty, is_odd, y, even_y],
                );
                let neg_res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_LOGICAL_AND,
                    &[bool_ty, neg_res, is_neg_x, is_odd],
                );
                let neg_mag = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_NEGATE, &[spv_ty, neg_mag, mag]);
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[spv_ty, res, neg_res, neg_mag, mag],
                );
                Ok(res)
            }
            LirMathOp::Dot => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_DOT, &[spv_ty, res, args[0], args[1]]);
                Ok(res)
            }
            LirMathOp::Saturate => {
                let c0 = self.splat_const_float(ty, spv_ty, 0.0)?;
                let c1 = self.splat_const_float(ty, spv_ty, 1.0)?;
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[
                        spv_ty,
                        res,
                        self.b.glsl_ext_id,
                        GLSL_FCLAMP,
                        args[0],
                        c0,
                        c1,
                    ],
                );
                Ok(res)
            }
            LirMathOp::IsNan => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_IS_NAN, &[spv_ty, res, args[0]]);
                Ok(res)
            }
            LirMathOp::IsInf => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_IS_INF, &[spv_ty, res, args[0]]);
                Ok(res)
            }
            LirMathOp::IsFinite => {
                let n = self.b.alloc_id();
                let inf = self.b.alloc_id();
                push_inst(&mut self.body, OP_IS_NAN, &[spv_ty, n, args[0]]);
                push_inst(&mut self.body, OP_IS_INF, &[spv_ty, inf, args[0]]);
                let bad = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_OR, &[spv_ty, bad, n, inf]);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_NOT, &[spv_ty, res, bad]);
                Ok(res)
            }
            LirMathOp::Copysign => {
                // Bit-exact IEEE-754 copysign preserving -0.0 and negative NaNs.
                let (int_ty, sign_bits): (Id, u64) = match ty {
                    LirType::F16 if self.caps.has_float16 && self.caps.has_int16 => {
                        (self.b.ty_u16(), 0x8000)
                    }
                    LirType::F64 => (self.b.ty_u64(), 0x8000_0000_0000_0000),
                    _ => (self.b.ty_u32(), 0x8000_0000),
                };
                if matches!(
                    ty,
                    LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64
                ) && (int_ty != self.b.ty_u32() || spv_ty == self.b.ty_f32())
                {
                    let (smask, mmask) = if int_ty == self.b.ty_u64() {
                        (self.b.const_u64(sign_bits), self.b.const_u64(!sign_bits))
                    } else if int_ty == self.b.ty_u16() {
                        (
                            self.b.const_scalar32(int_ty, (sign_bits & 0xFFFF) as u32),
                            self.b
                                .const_scalar32(int_ty, ((!sign_bits) & 0xFFFF) as u32),
                        )
                    } else {
                        (
                            self.b.const_scalar32(int_ty, sign_bits as u32),
                            self.b.const_scalar32(int_ty, (!sign_bits) as u32),
                        )
                    };
                    let ix = self.b.alloc_id();
                    let iy = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[int_ty, ix, args[0]]);
                    push_inst(&mut self.body, OP_BITCAST, &[int_ty, iy, args[1]]);
                    let mag = self.b.alloc_id();
                    let sgn = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_AND, &[int_ty, mag, ix, mmask]);
                    push_inst(&mut self.body, OP_BITWISE_AND, &[int_ty, sgn, iy, smask]);
                    let comb = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_OR, &[int_ty, comb, mag, sgn]);
                    let res = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITCAST, &[spv_ty, res, comb]);
                    return Ok(res);
                }
                let abs_x = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, abs_x, self.b.glsl_ext_id, GLSL_FABS, args[0]],
                );
                let neg_x = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_NEGATE, &[spv_ty, neg_x, abs_x]);
                let c0 = self.splat_const_float(ty, spv_ty, 0.0)?;
                let bool_ty = self.bool_ty_like(ty);
                let is_neg = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_F_ORD_LESS_THAN,
                    &[bool_ty, is_neg, args[1], c0],
                );
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[spv_ty, res, is_neg, neg_x, abs_x],
                );
                Ok(res)
            }
            LirMathOp::PopCount | LirMathOp::BitReverse | LirMathOp::Clz | LirMathOp::Ctz => {
                self.emit_bit_math_op(ty, spv_ty, op, args[0])
            }
            LirMathOp::SinPi | LirMathOp::CosPi | LirMathOp::TanPi => {
                let pi = self.splat_const_float(ty, spv_ty, std::f32::consts::PI)?;
                let scaled = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, scaled, args[0], pi]);
                let ext = match op {
                    LirMathOp::SinPi => GLSL_SIN,
                    LirMathOp::CosPi => GLSL_COS,
                    _ => GLSL_TAN,
                };
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, res, self.b.glsl_ext_id, ext, scaled],
                );
                Ok(res)
            }
            LirMathOp::AsinPi | LirMathOp::AcosPi | LirMathOp::AtanPi | LirMathOp::Atan2Pi => {
                let inv_pi = self.splat_const_float(ty, spv_ty, std::f32::consts::FRAC_1_PI)?;
                let raw = self.b.alloc_id();
                match op {
                    LirMathOp::AsinPi => push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[spv_ty, raw, self.b.glsl_ext_id, GLSL_ASIN, args[0]],
                    ),
                    LirMathOp::AcosPi => push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[spv_ty, raw, self.b.glsl_ext_id, GLSL_ACOS, args[0]],
                    ),
                    LirMathOp::AtanPi => push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[spv_ty, raw, self.b.glsl_ext_id, GLSL_ATAN, args[0]],
                    ),
                    _ => push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[
                            spv_ty,
                            raw,
                            self.b.glsl_ext_id,
                            GLSL_ATAN2,
                            args[0],
                            args[1],
                        ],
                    ),
                }
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[spv_ty, res, raw, inv_pi]);
                Ok(res)
            }
            LirMathOp::Mul24 => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[spv_ty, res, args[0], args[1]]);
                Ok(res)
            }
            LirMathOp::Mad24 => {
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[spv_ty, p, args[0], args[1]]);
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[spv_ty, res, p, args[2]]);
                Ok(res)
            }
            LirMathOp::MulHiS | LirMathOp::MulHiU => {
                let pair_ty = self.b.ty_struct_unique(&[spv_ty, spv_ty]);
                let ext = self.b.alloc_id();
                let opcode = if op == LirMathOp::MulHiS {
                    OP_S_MUL_EXTENDED
                } else {
                    OP_U_MUL_EXTENDED
                };
                push_inst(&mut self.body, opcode, &[pair_ty, ext, args[0], args[1]]);
                let hi = self.b.alloc_id();
                push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[spv_ty, hi, ext, 1]);
                Ok(hi)
            }
            _ => self.emit_math_op_ext(ty, op, arg_ids),
        }
    }

    pub(crate) fn emit_barrier(&mut self, scope: LirBarrierScope, flags: LirBarrierFlags) {
        let exec_scope = match scope {
            LirBarrierScope::Workgroup => SCOPE_WORKGROUP,
            LirBarrierScope::Subgroup => SCOPE_SUBGROUP,
        };
        let mut mem_sem = MEM_SEM_NONE;
        let mem_scope = match flags {
            LirBarrierFlags::Const(0) => exec_scope,
            LirBarrierFlags::Const(f) => {
                let has_wg_mem = self.dyn_tg_var.is_some()
                    || self
                        .global_ptrs
                        .values()
                        .any(|p| matches!(p, crate::emit::SpvPtrVal::StaticWg { .. }));
                mem_sem |= MEM_SEM_ACQUIRE_RELEASE;
                let need_device = (f & 1) != 0 || ((f & 2) != 0 && !has_wg_mem);
                if need_device {
                    mem_sem |= MEM_SEM_UNIFORM_MEM;
                }
                if (f & 2) != 0 {
                    mem_sem |= MEM_SEM_WORKGROUP_MEM;
                }
                if (f & 4) != 0 {
                    mem_sem |= MEM_SEM_IMAGE_MEM;
                }
                if need_device {
                    SCOPE_DEVICE
                } else {
                    exec_scope
                }
            }
            LirBarrierFlags::Dynamic(_) => {
                mem_sem = MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM | MEM_SEM_WORKGROUP_MEM;
                SCOPE_DEVICE
            }
        };
        let c_exec = self.b.const_u32(exec_scope);
        let c_mem = self.b.const_u32(mem_scope);
        let c_sem = self.b.const_u32(mem_sem);
        push_inst(&mut self.body, OP_CONTROL_BARRIER, &[c_exec, c_mem, c_sem]);
    }

    pub(crate) fn emit_fence(&mut self) {
        let c_scope = self.b.const_u32(SCOPE_DEVICE);
        let c_sem = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM | MEM_SEM_WORKGROUP_MEM);
        push_inst(&mut self.body, OP_MEMORY_BARRIER, &[c_scope, c_sem]);
    }

    pub(crate) fn emit_subgroup_op(
        &mut self,
        ty: &LirType,
        scope: LirSubgroupScope,
        kind: LirSubgroupKind,
        arg_ids: &[LirValId],
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let spv_ty = self.lower_type(ty)?;
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);
        let mut args = Vec::with_capacity(arg_ids.len());
        for &aid in arg_ids {
            args.push(self.eval_val(aid)?);
        }

        if scope == LirSubgroupScope::Quad {
            return self.emit_quad_op(ty, spv_ty, kind, arg_ids, &args);
        }

        if self.needs_sg32_partition() {
            return self.emit_sg32_partitioned_op(ty, spv_ty, kind, arg_ids, &args);
        }

        let res = self.b.alloc_id();
        match kind {
            LirSubgroupKind::Ballot => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let ty_u32 = self.b.ty_u32();
                let ty_uv4 = self.b.ty_vec(ty_u32, 4);
                let raw = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[ty_uv4, raw, c_sg, args[0]],
                );
                let lo = self.b.alloc_id();
                push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, lo, raw, 0]);
                if matches!(ty, LirType::Int { bits: 64, .. }) {
                    let hi = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, hi, raw, 1]);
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
                    push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u64, res, lo64, sh]);
                    return Ok(res);
                }
                return Ok(lo);
            }
            LirSubgroupKind::All => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_ALL,
                    &[spv_ty, res, c_sg, args[0]],
                );
            }
            LirSubgroupKind::Any => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_ANY,
                    &[spv_ty, res, c_sg, args[0]],
                );
            }
            LirSubgroupKind::Broadcast => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_BROADCAST,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
            }
            LirSubgroupKind::BroadcastFirst => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    &[spv_ty, res, c_sg, args[0]],
                );
            }
            LirSubgroupKind::Shuffle => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
            }
            LirSubgroupKind::ShuffleXor => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
            }
            LirSubgroupKind::ShuffleUp => {
                self.b
                    .add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_UP,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
            }
            LirSubgroupKind::ShuffleDown => {
                self.b
                    .add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
            }
            LirSubgroupKind::ReduceAdd
            | LirSubgroupKind::ReduceMul
            | LirSubgroupKind::ReduceSMin
            | LirSubgroupKind::ReduceUMin
            | LirSubgroupKind::ReduceFMin
            | LirSubgroupKind::ReduceSMax
            | LirSubgroupKind::ReduceUMax
            | LirSubgroupKind::ReduceFMax
            | LirSubgroupKind::ReduceAnd
            | LirSubgroupKind::ReduceOr
            | LirSubgroupKind::ReduceXor
            | LirSubgroupKind::PrefixInclusiveAdd
            | LirSubgroupKind::PrefixExclusiveAdd
            | LirSubgroupKind::PrefixInclusiveMul
            | LirSubgroupKind::PrefixExclusiveMul => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let gop =
                    match kind {
                        LirSubgroupKind::PrefixInclusiveAdd
                        | LirSubgroupKind::PrefixInclusiveMul => GROUP_OP_INCLUSIVE_SCAN,
                        LirSubgroupKind::PrefixExclusiveAdd
                        | LirSubgroupKind::PrefixExclusiveMul => GROUP_OP_EXCLUSIVE_SCAN,
                        _ => GROUP_OP_REDUCE,
                    };
                let op = self.subgroup_arith_opcode(ty, kind);
                push_inst(&mut self.body, op, &[spv_ty, res, c_sg, gop, args[0]]);
            }
        }
        Ok(res)
    }

    /// Partition Apple 32-lane SIMDgroup operations onto a wider hardware subgroup (64/128 lanes).
    fn emit_sg32_partitioned_op(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        kind: LirSubgroupKind,
        arg_ids: &[LirValId],
        args: &[Id],
    ) -> Result<Id, AirError> {
        let need_ops = match kind {
            LirSubgroupKind::Ballot | LirSubgroupKind::Any | LirSubgroupKind::All => {
                air2_core::SUBGROUP_BALLOT
            }
            LirSubgroupKind::Broadcast
            | LirSubgroupKind::Shuffle
            | LirSubgroupKind::ShuffleXor
            | LirSubgroupKind::ShuffleUp
            | LirSubgroupKind::ShuffleDown => air2_core::SUBGROUP_SHUFFLE,
            LirSubgroupKind::BroadcastFirst => {
                air2_core::SUBGROUP_BALLOT | air2_core::SUBGROUP_SHUFFLE
            }
            LirSubgroupKind::PrefixInclusiveAdd
            | LirSubgroupKind::PrefixExclusiveAdd
            | LirSubgroupKind::PrefixInclusiveMul
            | LirSubgroupKind::PrefixExclusiveMul => air2_core::SUBGROUP_ARITHMETIC,
            LirSubgroupKind::ReduceAdd
            | LirSubgroupKind::ReduceMul
            | LirSubgroupKind::ReduceSMin
            | LirSubgroupKind::ReduceUMin
            | LirSubgroupKind::ReduceFMin
            | LirSubgroupKind::ReduceSMax
            | LirSubgroupKind::ReduceUMax
            | LirSubgroupKind::ReduceFMax
            | LirSubgroupKind::ReduceAnd
            | LirSubgroupKind::ReduceOr
            | LirSubgroupKind::ReduceXor => {
                if (self.caps.subgroup_ops & air2_core::SUBGROUP_CLUSTERED) != 0 {
                    air2_core::SUBGROUP_CLUSTERED
                } else {
                    air2_core::SUBGROUP_ARITHMETIC
                }
            }
        };
        if (self.caps.subgroup_ops & need_ops) != need_ops {
            return Err(AirError::Unsupported(format!(
                "32-lane partitioned subgroup op {kind:?} on {}-lane GPU requires subgroup_ops mask 0x{need_ops:x} (got 0x{:x})",
                self.caps.subgroup_size, self.caps.subgroup_ops
            )));
        }

        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);

        let emit_part_idx = |this: &mut Self, raw_id: Id| -> Id {
            let c5 = this.b.const_u32(5);
            let pid = this.b.alloc_id();
            push_inst(
                &mut this.body,
                OP_SHIFT_RIGHT_LOGICAL,
                &[ty_u32, pid, raw_id, c5],
            );
            pid
        };

        let emit_part_ballot = |this: &mut Self, part_idx: Id, pred: Id| -> Id {
            this.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
            let ty_uv4 = this.b.ty_vec(ty_u32, 4);
            let raw = this.b.alloc_id();
            push_inst(
                &mut this.body,
                OP_GROUP_NON_UNIFORM_BALLOT,
                &[ty_uv4, raw, c_sg, pred],
            );
            let word = this.b.alloc_id();
            push_inst(
                &mut this.body,
                OP_VECTOR_EXTRACT_DYNAMIC,
                &[ty_u32, word, raw, part_idx],
            );
            word
        };

        let coerce_arg1_u32 = |this: &mut Self| -> Result<Id, AirError> {
            let aid = arg_ids[1];
            let aty = this.type_of_val(aid);
            let aspv = this.lower_type(&aty)?;
            if aspv == ty_u32 {
                Ok(args[1])
            } else {
                let u = this.b.alloc_id();
                push_inst(&mut this.body, OP_U_CONVERT, &[ty_u32, u, args[1]]);
                Ok(u)
            }
        };

        match kind {
            LirSubgroupKind::Ballot => {
                let raw_id = self.emit_raw_subgroup_local_id();
                let part_idx = emit_part_idx(self, raw_id);
                let word = emit_part_ballot(self, part_idx, args[0]);
                if matches!(ty, LirType::Int { bits: 64, .. }) {
                    let ty_u64 = self.b.ty_u64();
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, out, word]);
                    Ok(out)
                } else {
                    Ok(word)
                }
            }
            LirSubgroupKind::Any => {
                let raw_id = self.emit_raw_subgroup_local_id();
                let part_idx = emit_part_idx(self, raw_id);
                let word = emit_part_ballot(self, part_idx, args[0]);
                let c0 = self.b.const_u32(0);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_NOT_EQUAL, &[ty_bool, out, word, c0]);
                Ok(out)
            }
            LirSubgroupKind::All => {
                let raw_id = self.emit_raw_subgroup_local_id();
                let part_idx = emit_part_idx(self, raw_id);
                let c_true = self.b.const_bool(true);
                let active = emit_part_ballot(self, part_idx, c_true);
                let pred_w = emit_part_ballot(self, part_idx, args[0]);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, out, pred_w, active]);
                Ok(out)
            }
            LirSubgroupKind::Broadcast | LirSubgroupKind::Shuffle => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let (_, sg_base, _) = self.emit_sg32_lane_parts();
                let c31 = self.b.const_u32(31);
                let idx_u32 = coerce_arg1_u32(self)?;
                let idx31 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u32, idx31, idx_u32, c31],
                );
                let target = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_OR,
                    &[ty_u32, target, sg_base, idx31],
                );
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[spv_ty, res, c_sg, args[0], target],
                );
                Ok(res)
            }
            LirSubgroupKind::BroadcastFirst => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let (raw_id, sg_base, _) = self.emit_sg32_lane_parts();
                let part_idx = emit_part_idx(self, raw_id);
                let c_true = self.b.const_bool(true);
                let active = emit_part_ballot(self, part_idx, c_true);
                let first32 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[ty_u32, first32, self.b.glsl_ext_id, GLSL_FIND_ILSB, active],
                );
                let target = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_OR,
                    &[ty_u32, target, sg_base, first32],
                );
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[spv_ty, res, c_sg, args[0], target],
                );
                Ok(res)
            }
            LirSubgroupKind::ShuffleXor => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let c31 = self.b.const_u32(31);
                let mask_u32 = coerce_arg1_u32(self)?;
                let m31 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_BITWISE_AND,
                    &[ty_u32, m31, mask_u32, c31],
                );
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
                    &[spv_ty, res, c_sg, args[0], m31],
                );
                Ok(res)
            }
            LirSubgroupKind::ShuffleUp | LirSubgroupKind::ShuffleDown => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let (raw_id, sg_base, lane32) = self.emit_sg32_lane_parts();
                let delta = coerce_arg1_u32(self)?;
                let target = if kind == LirSubgroupKind::ShuffleUp {
                    let ok = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_U_GREATER_THAN_EQUAL,
                        &[ty_bool, ok, lane32, delta],
                    );
                    let sub = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_SUB, &[ty_u32, sub, lane32, delta]);
                    let cand = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, cand, sg_base, sub]);
                    let sel = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_u32, sel, ok, cand, raw_id]);
                    sel
                } else {
                    let c32 = self.b.const_u32(32);
                    let sum = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, lane32, delta]);
                    let ok_sum = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok_sum, sum, c32]);
                    let ok_d = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_LESS_THAN, &[ty_bool, ok_d, delta, c32]);
                    let ok = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOGICAL_AND, &[ty_bool, ok, ok_sum, ok_d]);
                    let cand = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, cand, sg_base, sum]);
                    let sel = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_u32, sel, ok, cand, raw_id]);
                    sel
                };
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[spv_ty, res, c_sg, args[0], target],
                );
                Ok(res)
            }
            LirSubgroupKind::ReduceAdd
            | LirSubgroupKind::ReduceMul
            | LirSubgroupKind::ReduceSMin
            | LirSubgroupKind::ReduceUMin
            | LirSubgroupKind::ReduceFMin
            | LirSubgroupKind::ReduceSMax
            | LirSubgroupKind::ReduceUMax
            | LirSubgroupKind::ReduceFMax
            | LirSubgroupKind::ReduceAnd
            | LirSubgroupKind::ReduceOr
            | LirSubgroupKind::ReduceXor => {
                let op = self.subgroup_arith_opcode(ty, kind);
                if (self.caps.subgroup_ops & air2_core::SUBGROUP_CLUSTERED) != 0 {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM_CLUSTERED);
                    let c32 = self.b.const_u32(32);
                    let res = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        op,
                        &[spv_ty, res, c_sg, GROUP_OP_CLUSTERED_REDUCE, args[0], c32],
                    );
                    Ok(res)
                } else {
                    let raw_id = self.emit_raw_subgroup_local_id();
                    let part_idx = emit_part_idx(self, raw_id);
                    self.emit_sg32_partitioned_group_op(
                        ty,
                        spv_ty,
                        part_idx,
                        op,
                        GROUP_OP_REDUCE,
                        args[0],
                    )
                }
            }
            LirSubgroupKind::PrefixInclusiveAdd
            | LirSubgroupKind::PrefixExclusiveAdd
            | LirSubgroupKind::PrefixInclusiveMul
            | LirSubgroupKind::PrefixExclusiveMul => {
                let gop = match kind {
                    LirSubgroupKind::PrefixInclusiveAdd | LirSubgroupKind::PrefixInclusiveMul => {
                        GROUP_OP_INCLUSIVE_SCAN
                    }
                    _ => GROUP_OP_EXCLUSIVE_SCAN,
                };
                let op = self.subgroup_arith_opcode(ty, kind);
                let raw_id = self.emit_raw_subgroup_local_id();
                let part_idx = emit_part_idx(self, raw_id);
                self.emit_sg32_partitioned_group_op(ty, spv_ty, part_idx, op, gop, args[0])
            }
        }
    }

    fn subgroup_arith_opcode(&self, ty: &LirType, kind: LirSubgroupKind) -> u16 {
        match kind {
            LirSubgroupKind::ReduceAdd
            | LirSubgroupKind::PrefixInclusiveAdd
            | LirSubgroupKind::PrefixExclusiveAdd => {
                if is_float_ty(ty) {
                    OP_GROUP_NON_UNIFORM_F_ADD
                } else {
                    OP_GROUP_NON_UNIFORM_I_ADD
                }
            }
            LirSubgroupKind::ReduceMul
            | LirSubgroupKind::PrefixInclusiveMul
            | LirSubgroupKind::PrefixExclusiveMul => {
                if is_float_ty(ty) {
                    OP_GROUP_NON_UNIFORM_F_MUL
                } else {
                    OP_GROUP_NON_UNIFORM_I_MUL
                }
            }
            LirSubgroupKind::ReduceSMin => OP_GROUP_NON_UNIFORM_S_MIN,
            LirSubgroupKind::ReduceUMin => OP_GROUP_NON_UNIFORM_U_MIN,
            LirSubgroupKind::ReduceFMin => OP_GROUP_NON_UNIFORM_F_MIN,
            LirSubgroupKind::ReduceSMax => OP_GROUP_NON_UNIFORM_S_MAX,
            LirSubgroupKind::ReduceUMax => OP_GROUP_NON_UNIFORM_U_MAX,
            LirSubgroupKind::ReduceFMax => OP_GROUP_NON_UNIFORM_F_MAX,
            LirSubgroupKind::ReduceAnd => OP_GROUP_NON_UNIFORM_BITWISE_AND,
            LirSubgroupKind::ReduceOr => OP_GROUP_NON_UNIFORM_BITWISE_OR,
            LirSubgroupKind::ReduceXor => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
            _ => unreachable!(),
        }
    }

    fn subgroup_arith_identity(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        opcode: u16,
        group_op: u32,
    ) -> Result<Id, AirError> {
        if let LirType::Vec { elem, len } = ty {
            let e_spv = self.lower_type(elem)?;
            let sc = self.subgroup_arith_identity(elem, e_spv, opcode, group_op)?;
            let elems = vec![sc; usize::from(*len)];
            return Ok(self.b.const_composite(spv_ty, &elems));
        }
        let int_const =
            |this: &mut Self, ty: &LirType, v64: u64, v32: u32, v16: u16, v8: u8| match ty {
                LirType::Int { bits: 64, .. } => this.b.const_u64(v64),
                LirType::Int { bits: 16, .. } if this.caps.has_int16 => {
                    let t = this.b.ty_u16();
                    this.b.const_scalar32(t, u32::from(v16))
                }
                LirType::Int { bits: 8, .. } if this.caps.has_int8 => {
                    let t = this.b.ty_u8();
                    this.b.const_scalar32(t, u32::from(v8))
                }
                _ => this.b.const_u32(v32),
            };
        match opcode {
            OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR => Ok(self.b.const_null(spv_ty)),
            OP_GROUP_NON_UNIFORM_F_ADD => {
                let z = if group_op == GROUP_OP_EXCLUSIVE_SCAN {
                    0.0f32
                } else {
                    -0.0f32
                };
                self.splat_const_float(ty, spv_ty, z)
            }
            OP_GROUP_NON_UNIFORM_I_MUL => self.splat_const_scalar(ty, spv_ty, 1),
            OP_GROUP_NON_UNIFORM_F_MUL => self.splat_const_float(ty, spv_ty, 1.0),
            OP_GROUP_NON_UNIFORM_F_MIN => match ty {
                LirType::F16 if self.caps.has_float16 => Ok(self.b.const_f16(0x7C00)),
                _ => self.splat_const_float(ty, spv_ty, f32::INFINITY),
            },
            OP_GROUP_NON_UNIFORM_F_MAX => match ty {
                LirType::F16 if self.caps.has_float16 => Ok(self.b.const_f16(0xFC00)),
                _ => self.splat_const_float(ty, spv_ty, f32::NEG_INFINITY),
            },
            OP_GROUP_NON_UNIFORM_U_MIN | OP_GROUP_NON_UNIFORM_BITWISE_AND => {
                Ok(int_const(self, ty, u64::MAX, u32::MAX, u16::MAX, u8::MAX))
            }
            OP_GROUP_NON_UNIFORM_S_MIN => Ok(int_const(
                self,
                ty,
                i64::MAX as u64,
                i32::MAX as u32,
                i16::MAX as u16,
                i8::MAX as u8,
            )),
            OP_GROUP_NON_UNIFORM_S_MAX => Ok(int_const(
                self,
                ty,
                i64::MIN as u64,
                i32::MIN as u32,
                i16::MIN as u16,
                i8::MIN as u8,
            )),
            _ => Ok(self.b.const_null(spv_ty)),
        }
    }

    /// Execute a non-uniform subgroup arithmetic op isolated to each 32-lane partition
    /// (`0 .. subgroup_size / 32`) branchlessly using per-partition identity masking so
    /// control-flow structure (`OpPhi` predecessors and single-block `OpLoopMerge`) stays intact.
    fn emit_sg32_partitioned_group_op(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        part_idx: Id,
        opcode: u16,
        group_op: u32,
        val: Id,
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
        let ty_bool = self.b.ty_bool();
        let sel_bool_ty = self.bool_ty_like(ty);
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);
        let identity = self.subgroup_arith_identity(ty, spv_ty, opcode, group_op)?;

        let num_parts = (self.caps.subgroup_size / 32).max(2);
        let mut out = self.b.const_null(spv_ty);
        for part in 0..num_parts {
            let c_part = self.b.const_u32(part);
            let is_part = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_I_EQUAL,
                &[ty_bool, is_part, part_idx, c_part],
            );
            let cond = match ty {
                LirType::Vec { len, .. } => {
                    let v = self.b.alloc_id();
                    let mut ops = vec![sel_bool_ty, v];
                    ops.extend(std::iter::repeat_n(is_part, usize::from(*len)));
                    push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                    v
                }
                _ => is_part,
            };
            let masked = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SELECT,
                &[spv_ty, masked, cond, val, identity],
            );
            let part_res = self.b.alloc_id();
            push_inst(
                &mut self.body,
                opcode,
                &[spv_ty, part_res, c_sg, group_op, masked],
            );
            out = if part == 0 {
                part_res
            } else {
                let next = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[spv_ty, next, cond, part_res, out],
                );
                next
            };
        }
        Ok(out)
    }

    fn emit_bit_math_op(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        op: LirMathOp,
        x: Id,
    ) -> Result<Id, AirError> {
        let bits = scalar_int_bits(ty).unwrap_or(32);
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        if matches!(ty, LirType::Vec { .. }) && bits != 32 {
            return Err(AirError::Unsupported(format!(
                "non-32-bit vector bit op {op:?} on {ty:?} is unsupported"
            )));
        }

        // Helper emitting 32-bit scalar/vector bit ops (all valid in Vulkan 1.3 SPIR-V).
        let emit_32 = |this: &mut Self, v32: Id, t32: Id, b_ty: Id| -> Id {
            match op {
                LirMathOp::PopCount => {
                    let r = this.b.alloc_id();
                    push_inst(&mut this.body, OP_BIT_COUNT, &[t32, r, v32]);
                    r
                }
                LirMathOp::BitReverse => {
                    let r = this.b.alloc_id();
                    push_inst(&mut this.body, OP_BIT_REVERSE, &[t32, r, v32]);
                    r
                }
                LirMathOp::Clz => {
                    let msb = this.b.alloc_id();
                    push_inst(
                        &mut this.body,
                        OP_EXT_INST,
                        &[t32, msb, this.b.glsl_ext_id, GLSL_FIND_UMSB, v32],
                    );
                    let c31 = this.b.const_u32(31);
                    let c32 = this.b.const_u32(32);
                    let c0 = this.b.const_null(t32);
                    let is_z = this.b.alloc_id();
                    push_inst(&mut this.body, OP_I_EQUAL, &[b_ty, is_z, v32, c0]);
                    let diff = this.b.alloc_id();
                    push_inst(&mut this.body, OP_I_SUB, &[t32, diff, c31, msb]);
                    let r = this.b.alloc_id();
                    push_inst(&mut this.body, OP_SELECT, &[t32, r, is_z, c32, diff]);
                    r
                }
                _ => {
                    let lsb = this.b.alloc_id();
                    push_inst(
                        &mut this.body,
                        OP_EXT_INST,
                        &[t32, lsb, this.b.glsl_ext_id, GLSL_FIND_ILSB, v32],
                    );
                    let c32 = this.b.const_u32(32);
                    let c0 = this.b.const_null(t32);
                    let is_z = this.b.alloc_id();
                    push_inst(&mut this.body, OP_I_EQUAL, &[b_ty, is_z, v32, c0]);
                    let r = this.b.alloc_id();
                    push_inst(&mut this.body, OP_SELECT, &[t32, r, is_z, c32, lsb]);
                    r
                }
            }
        };

        if bits == 32 {
            let b_ty = self.bool_ty_like(ty);
            if matches!(ty, LirType::Vec { .. }) && matches!(op, LirMathOp::Clz | LirMathOp::Ctz) {
                let c31 = self.splat_const_scalar(ty, spv_ty, 31)?;
                let c32 = self.splat_const_scalar(ty, spv_ty, 32)?;
                let c0 = self.b.const_null(spv_ty);
                let ext = if op == LirMathOp::Clz {
                    GLSL_FIND_UMSB
                } else {
                    GLSL_FIND_ILSB
                };
                let f = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[spv_ty, f, self.b.glsl_ext_id, ext, x],
                );
                let is_z = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[b_ty, is_z, x, c0]);
                let val = if op == LirMathOp::Clz {
                    let d = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_SUB, &[spv_ty, d, c31, f]);
                    d
                } else {
                    f
                };
                let r = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[spv_ty, r, is_z, c32, val]);
                return Ok(r);
            }
            return Ok(emit_32(self, x, spv_ty, b_ty));
        }

        if bits < 32 {
            // Widen narrow scalar to u32, perform 32-bit op, adjust, narrow back.
            let v32 = if spv_ty == ty_u32 {
                let m = self.b.const_u32((1u32 << bits) - 1);
                let masked = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, masked, x, m]);
                masked
            } else {
                let w = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, w, x]);
                w
            };
            let raw = emit_32(self, v32, ty_u32, ty_bool);
            let adj = match op {
                LirMathOp::PopCount => raw,
                LirMathOp::BitReverse => {
                    let c_sh = self.b.const_u32(32 - u32::from(bits));
                    let s = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u32, s, raw, c_sh],
                    );
                    s
                }
                LirMathOp::Clz => {
                    let c_pad = self.b.const_u32(32 - u32::from(bits));
                    let d = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_SUB, &[ty_u32, d, raw, c_pad]);
                    d
                }
                _ => {
                    let c_b = self.b.const_u32(u32::from(bits));
                    let m = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_u32, m, self.b.glsl_ext_id, GLSL_UMIN, raw, c_b],
                    );
                    m
                }
            };
            if spv_ty == ty_u32 {
                return Ok(adj);
            }
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[spv_ty, out, adj]);
            return Ok(out);
        }

        // 64-bit scalar: decompose into (lo32, hi32) so every SPIR-V bit op stays 32-bit valid.
        let ty_u64 = self.b.ty_u64();
        let c32_64 = self.b.const_u64(32);
        let lo = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, lo, x]);
        let hi64 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u64, hi64, x, c32_64],
        );
        let hi = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, hi, hi64]);
        let r_lo = emit_32(self, lo, ty_u32, ty_bool);
        let r_hi = emit_32(self, hi, ty_u32, ty_bool);
        let c0 = self.b.const_u32(0);
        let c32 = self.b.const_u32(32);
        match op {
            LirMathOp::PopCount => {
                let sum = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, r_lo, r_hi]);
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, out, sum]);
                Ok(out)
            }
            LirMathOp::BitReverse => {
                let lo_w = self.b.alloc_id();
                let hi_w = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, lo_w, r_lo]);
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, hi_w, r_hi]);
                let sh = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u64, sh, lo_w, c32_64],
                );
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u64, out, sh, hi_w]);
                Ok(out)
            }
            LirMathOp::Clz => {
                let hi_z = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, hi_z, hi, c0]);
                let lo_plus = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[ty_u32, lo_plus, r_lo, c32]);
                let sel = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, sel, hi_z, lo_plus, r_hi],
                );
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, out, sel]);
                Ok(out)
            }
            _ => {
                let lo_z = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, lo_z, lo, c0]);
                let hi_plus = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_ADD, &[ty_u32, hi_plus, r_hi, c32]);
                let sel = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, sel, lo_z, hi_plus, r_lo],
                );
                let out = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, out, sel]);
                Ok(out)
            }
        }
    }

    fn emit_quad_op(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        kind: LirSubgroupKind,
        arg_ids: &[LirValId],
        args: &[Id],
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_QUAD);
        let c_sg = self.b.const_u32(SCOPE_SUBGROUP);
        let ty_u32 = self.b.ty_u32();
        match kind {
            LirSubgroupKind::Broadcast => {
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[spv_ty, res, c_sg, args[0], args[1]],
                );
                Ok(res)
            }
            LirSubgroupKind::BroadcastFirst => {
                let c0 = self.b.const_u32(0);
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[spv_ty, res, c_sg, args[0], c0],
                );
                Ok(res)
            }
            LirSubgroupKind::ShuffleXor => {
                if let Some(m) = arg_ids.get(1).and_then(|&id| self.const_u32_val(id)) {
                    let dir = match m & 3 {
                        0 => return Ok(args[0]),
                        1 => 0u32, // Horizontal
                        2 => 1u32, // Vertical
                        _ => 2u32, // Diagonal
                    };
                    let c_dir = self.b.const_u32(dir);
                    let res = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[spv_ty, res, c_sg, args[0], c_dir],
                    );
                    return Ok(res);
                }
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let mask_u32 = if let Some(&aid) = arg_ids.get(1) {
                    let aty = self.type_of_val(aid);
                    let aspv = self.lower_type(&aty)?;
                    if aspv != ty_u32 {
                        let w = self.b.alloc_id();
                        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, w, args[1]]);
                        w
                    } else {
                        args[1]
                    }
                } else {
                    args[1]
                };
                let c3 = self.b.const_u32(3);
                let m3 = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, m3, mask_u32, c3]);
                let res = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
                    &[spv_ty, res, c_sg, args[0], m3],
                );
                Ok(res)
            }
            LirSubgroupKind::ReduceAdd
            | LirSubgroupKind::ReduceMul
            | LirSubgroupKind::ReduceFMin
            | LirSubgroupKind::ReduceFMax
            | LirSubgroupKind::ReduceSMin
            | LirSubgroupKind::ReduceSMax
            | LirSubgroupKind::ReduceUMin
            | LirSubgroupKind::ReduceUMax
            | LirSubgroupKind::ReduceAnd
            | LirSubgroupKind::ReduceOr
            | LirSubgroupKind::ReduceXor => {
                // Exact 2-step 4-lane quad butterfly using QuadSwap Horizontal (0) + Vertical (1).
                let c_h = self.b.const_u32(0);
                let c_v = self.b.const_u32(1);
                let s1 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[spv_ty, s1, c_sg, args[0], c_h],
                );
                let p1 = self.emit_quad_combine(ty, spv_ty, kind, args[0], s1)?;
                let s2 = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[spv_ty, s2, c_sg, p1, c_v],
                );
                self.emit_quad_combine(ty, spv_ty, kind, p1, s2)
            }
            _ => Err(AirError::Unsupported(format!(
                "quadgroup op {kind:?} is unsupported in direct SPIR-V BDA"
            ))),
        }
    }

    fn emit_quad_combine(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        kind: LirSubgroupKind,
        a: Id,
        b_val: Id,
    ) -> Result<Id, AirError> {
        let res = self.b.alloc_id();
        match kind {
            LirSubgroupKind::ReduceAdd => {
                let op = if is_float_ty(ty) { OP_F_ADD } else { OP_I_ADD };
                push_inst(&mut self.body, op, &[spv_ty, res, a, b_val]);
            }
            LirSubgroupKind::ReduceMul => {
                let op = if is_float_ty(ty) { OP_F_MUL } else { OP_I_MUL };
                push_inst(&mut self.body, op, &[spv_ty, res, a, b_val]);
            }
            LirSubgroupKind::ReduceFMin => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_FMIN, a, b_val],
            ),
            LirSubgroupKind::ReduceFMax => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_FMAX, a, b_val],
            ),
            LirSubgroupKind::ReduceSMin => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_SMIN, a, b_val],
            ),
            LirSubgroupKind::ReduceSMax => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_SMAX, a, b_val],
            ),
            LirSubgroupKind::ReduceUMin => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_UMIN, a, b_val],
            ),
            LirSubgroupKind::ReduceUMax => push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[spv_ty, res, self.b.glsl_ext_id, GLSL_UMAX, a, b_val],
            ),
            LirSubgroupKind::ReduceAnd => {
                push_inst(&mut self.body, OP_BITWISE_AND, &[spv_ty, res, a, b_val]);
            }
            LirSubgroupKind::ReduceOr => {
                push_inst(&mut self.body, OP_BITWISE_OR, &[spv_ty, res, a, b_val]);
            }
            LirSubgroupKind::ReduceXor => {
                push_inst(&mut self.body, OP_BITWISE_XOR, &[spv_ty, res, a, b_val]);
            }
            _ => unreachable!(),
        }
        Ok(res)
    }

    pub(crate) fn bool_ty_like(&mut self, ty: &LirType) -> Id {
        let tb = self.b.ty_bool();
        match ty {
            LirType::Vec { len, .. } => self.b.ty_vec(tb, *len as u32),
            _ => tb,
        }
    }

    fn splat_const_bool(&mut self, bool_ty: Id, ty: &LirType, v: bool) -> Id {
        let sc = self.b.const_bool(v);
        match ty {
            LirType::Vec { len, .. } => {
                let elems = vec![sc; *len as usize];
                self.b.const_composite(bool_ty, &elems)
            }
            _ => sc,
        }
    }

    pub(crate) fn splat_const_float(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        val: f32,
    ) -> Result<Id, AirError> {
        match ty {
            LirType::F32 | LirType::BF16 => Ok(self.b.const_f32(val)),
            LirType::F16 => {
                if self.caps.has_float16 {
                    let bits = f32_to_f16_bits(val);
                    Ok(self.b.const_f16(bits))
                } else {
                    Ok(self.b.const_f32(val))
                }
            }
            LirType::F64 => {
                let t = self.b.ty_float(64);
                Ok(self.b.const_scalar64(t, (val as f64).to_bits()))
            }
            LirType::Vec { elem, len } => {
                let e_spv = self.lower_type(elem)?;
                let sc = self.splat_const_float(elem, e_spv, val)?;
                let elems = vec![sc; *len as usize];
                Ok(self.b.const_composite(spv_ty, &elems))
            }
            _ => Ok(self.b.const_null(spv_ty)),
        }
    }

    fn splat_const_scalar(&mut self, ty: &LirType, spv_ty: Id, val: u64) -> Result<Id, AirError> {
        match ty {
            LirType::Int { bits: 64, .. } => Ok(self.b.const_u64(val)),
            LirType::Int { bits: 32, .. } => Ok(self.b.const_u32(val as u32)),
            LirType::Int { bits: 16, .. } => {
                if self.caps.has_int16 {
                    let t = self.b.ty_u16();
                    Ok(self.b.const_scalar32(t, (val as u16) as u32))
                } else {
                    Ok(self.b.const_u32((val as u16) as u32))
                }
            }
            LirType::Int { bits: 8, .. } => {
                if self.caps.has_int8 {
                    let t = self.b.ty_u8();
                    Ok(self.b.const_scalar32(t, (val as u8) as u32))
                } else {
                    Ok(self.b.const_u32((val as u8) as u32))
                }
            }
            LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => {
                self.splat_const_float(ty, spv_ty, if val == 0 { 0.0 } else { 1.0 })
            }
            LirType::Vec { elem, len } => {
                let e_spv = self.lower_type(elem)?;
                let sc = self.splat_const_scalar(elem, e_spv, val)?;
                let elems = vec![sc; *len as usize];
                Ok(self.b.const_composite(spv_ty, &elems))
            }
            _ => Ok(self.b.const_null(spv_ty)),
        }
    }
}
