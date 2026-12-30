// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Lowering of Apple AIR and LLVM math, conversion, atomic, and memory intrinsics
//! into backend-agnostic canonical LIR instructions.

use std::collections::{BTreeMap, BTreeSet};

use air2_core::air_ir::{
    AirBuiltin, AirFunction, AirType, AtomicRmwOp, ValueId,
};
use air2_core::error::AirError;
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air_util::{const_u32, MAX_MEMOP_UNROLL_BYTES};
use crate::lir::{
    LirAtomicOrder, LirAtomicSem, LirCastOp, LirCmpPred, LirConst, LirInst, LirMathOp, LirType,
    LirValId,
};

fn decode_metal_atomic_sem(
    state: &LirLowerState<'_>,
    func: &AirFunction,
    order_arg: Option<ValueId>,
    flags_arg: Option<ValueId>,
) -> LirAtomicSem {
    let order = match order_arg {
        None => LirAtomicOrder::Relaxed,
        Some(vid) => match const_u32(state.air, func, vid) {
            Some(0) => LirAtomicOrder::Relaxed,
            Some(2) => LirAtomicOrder::Acquire,
            Some(3) => LirAtomicOrder::Release,
            _ => LirAtomicOrder::AcqRel,
        },
    };
    let mem_flags = match flags_arg {
        None => 0,
        Some(vid) => match const_u32(state.air, func, vid) {
            Some(f) => (f as u8) & 0x7,
            None => 0x7,
        },
    };
    LirAtomicSem { order, mem_flags }
}
use crate::lir_inst::build_lir_ptr;
use crate::lir_lower::{LirLowerState, PtrMetaMap};

fn is_float_lir_ty(ty: &LirType) -> bool {
    match ty {
        LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => true,
        LirType::Vec { elem, .. } => is_float_lir_ty(elem),
        _ => false,
    }
}

fn is_bool_lir_ty(ty: &LirType) -> bool {
    match ty {
        LirType::Bool => true,
        LirType::Vec { elem, .. } => is_bool_lir_ty(elem),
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

fn alloc_synthetic_val_id(fn_consts: &BTreeMap<LirValId, (LirType, LirConst)>) -> LirValId {
    let mut id = 0x7FFE_0000u32;
    while fn_consts.contains_key(&LirValId(id)) {
        id = id.wrapping_add(1);
    }
    LirValId(id)
}

fn alloc_zero_const(
    src_ty: &LirType,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> LirValId {
    let mut id = 0x7FFF_0000u32;
    while fn_consts.contains_key(&LirValId(id)) {
        id = id.wrapping_add(1);
    }
    let zero_val = match src_ty {
        LirType::Bool => LirConst::Bool(false),
        LirType::Int { bits, .. } => LirConst::Int {
            bits: *bits,
            value: 0,
        },
        LirType::F16 => LirConst::F16(0),
        LirType::BF16 => LirConst::BF16(0),
        LirType::F32 => LirConst::F32(0.0),
        LirType::F64 => LirConst::F64(0.0),
        _ => LirConst::Null,
    };
    fn_consts.insert(LirValId(id), (src_ty.clone(), zero_val));
    LirValId(id)
}

/// Attempt to lower a non-user-function AIR/LLVM call into canonical LIR.
/// Returns `Ok(Some(inst))` if recognized, `Ok(None)` if not a known intrinsic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_intrinsic_call(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    cname: &str,
    result: Option<ValueId>,
    ret_ty: usize,
    args: &[ValueId],
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<Option<LirInst>, AirError> {
    if cname == "air.assume" {
        return Ok(Some(LirInst::Nop));
    }
    if cname.starts_with("llvm.expect.") {
        if let (Some(r), Some(&a0)) = (result, args.first()) {
            state.record_operand_const(func, a0, fn_consts)?;
            return Ok(Some(LirInst::Freeze {
                result: LirValId(r as u32),
                ty: state.lower_type(ret_ty)?,
                val: LirValId(a0 as u32),
            }));
        }
        return Ok(Some(LirInst::Nop));
    }
    if cname == "air.is_uniform" || cname.starts_with("air.is_uniform.") {
        if let Some(r) = result {
            let lty = state.lower_type(ret_ty)?;
            let value = match &lty {
                LirType::Bool => LirConst::Bool(true),
                LirType::Int { bits, .. } => LirConst::Int {
                    bits: *bits,
                    value: 1,
                },
                _ => LirConst::Bool(true),
            };
            return Ok(Some(LirInst::Const {
                result: LirValId(r as u32),
                ty: lty,
                value,
            }));
        }
        return Ok(Some(LirInst::Nop));
    }
    if cname == "air.get_simdgroup_size" || cname.starts_with("air.get_simdgroup_size.") {
        if let Some(r) = result {
            return Ok(Some(LirInst::ReadBuiltin {
                result: LirValId(r as u32),
                ty: state.lower_type(ret_ty)?,
                builtin: AirBuiltin::SubgroupSize,
            }));
        }
        return Ok(Some(LirInst::Nop));
    }
    if cname.starts_with("air.normalize_function_constant_predicate") {
        if let (Some(r), Some(&a0)) = (result, args.first()) {
            state.record_operand_const(func, a0, fn_consts)?;
            let lty = state.lower_type(ret_ty)?;
            let src_air_ty = state.air.resolve_value(func, a0)?.ty;
            let src_ty = state.lower_type(src_air_ty)?;
            if lty == src_ty {
                return Ok(Some(LirInst::Freeze {
                    result: LirValId(r as u32),
                    ty: lty,
                    val: LirValId(a0 as u32),
                }));
            }
            if is_bool_lir_ty(&lty) {
                let zero_id = alloc_zero_const(&src_ty, fn_consts);
                let pred = if is_float_lir_ty(&src_ty) {
                    LirCmpPred::FOne
                } else {
                    LirCmpPred::INe
                };
                return Ok(Some(LirInst::Cmp {
                    result: LirValId(r as u32),
                    pred,
                    lhs: LirValId(a0 as u32),
                    rhs: zero_id,
                }));
            }
            return Ok(Some(LirInst::Cast {
                result: LirValId(r as u32),
                ty: lty,
                op: LirCastOp::ZExt,
                operand: LirValId(a0 as u32),
            }));
        }
        return Ok(Some(LirInst::Nop));
    }

    // Memory copy / move / set intrinsics.
    if cname.starts_with("llvm.memset.") && args.len() >= 3 {
        let len = const_u32(state.air, func, args[2]).ok_or_else(|| {
            AirError::Unsupported("dynamic-length llvm.memset is unsupported in canonical LIR".to_string())
        })?;
        if len > MAX_MEMOP_UNROLL_BYTES {
            return Err(AirError::Unsupported(format!(
                "llvm.memset length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
            )));
        }
        state.record_operand_const(func, args[1], fn_consts)?;
        let dst = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
        return Ok(Some(LirInst::MemSet {
            dst,
            byte_val: LirValId(args[1] as u32),
            len,
        }));
    }
    if (cname.starts_with("llvm.memcpy.") || cname.starts_with("llvm.memmove.")) && args.len() >= 3 {
        let len = const_u32(state.air, func, args[2]).ok_or_else(|| {
            AirError::Unsupported(
                "dynamic-length llvm.memcpy/memmove is unsupported in canonical LIR".to_string(),
            )
        })?;
        if len > MAX_MEMOP_UNROLL_BYTES {
            return Err(AirError::Unsupported(format!(
                "llvm.memcpy/memmove length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
            )));
        }
        let dst = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
        let src = build_lir_ptr(state, func, args[1], ptr_align4, ptr_meta, false)?;
        return Ok(Some(LirInst::MemCopy {
            dst,
            src,
            len,
            is_memmove: cname.starts_with("llvm.memmove."),
        }));
    }

    if cname.starts_with("air.atomic.fence") {
        return Ok(Some(LirInst::Fence));
    }

    // Apple AIR atomic intrinsics: `air.atomic.global.<op>.*` / `air.atomic.local.<op>.*`.
    if cname.starts_with("air.atomic.") && !args.is_empty() {
        let op_part = cname.split('.').nth(3).unwrap_or("");
        if op_part == "fence" {
            return Ok(Some(LirInst::Fence));
        }
        let is_i64_atomic = cname.ends_with(".i64")
            || matches!(state.air.get_type(ret_ty), Ok(AirType::Int(64)))
            || if op_part == "cmpxchg" {
                args.get(2)
                    .and_then(|&a| state.air.resolve_value(func, a).ok())
                    .is_some_and(|v| matches!(state.air.get_type(v.ty), Ok(AirType::Int(64))))
            } else {
                args.get(1)
                    .and_then(|&a| state.air.resolve_value(func, a).ok())
                    .is_some_and(|v| matches!(state.air.get_type(v.ty), Ok(AirType::Int(64))))
            };
        if is_i64_atomic && !state.has_int64 {
            return Err(Air2Refusal::new(
                RefusalReason::MissingInt64,
                &func.name,
                format!(
                    "64-bit atomic intrinsic '{cname}' requires shaderInt64 / VK_KHR_shader_atomic_int64"
                ),
            )
            .with_capability("VK_KHR_shader_atomic_int64")
            .into_error());
        }
        if op_part == "load" {
            let Some(r) = result else {
                return Ok(Some(LirInst::Nop));
            };
            let lty = state.lower_type(ret_ty)?;
            let ptr = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, false)?;
            let atomic_sem =
                decode_metal_atomic_sem(state, func, args.get(1).copied(), args.get(3).copied());
            return Ok(Some(LirInst::Load {
                result: LirValId(r as u32),
                ty: lty,
                ptr,
                align: 4,
                atomic: true,
                atomic_sem,
            }));
        }
        if op_part == "store" && args.len() >= 2 {
            state.record_operand_const(func, args[1], fn_consts)?;
            let ptr = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
            let atomic_sem =
                decode_metal_atomic_sem(state, func, args.get(2).copied(), args.get(4).copied());
            return Ok(Some(LirInst::Store {
                ptr,
                val: LirValId(args[1] as u32),
                align: 4,
                atomic: true,
                atomic_sem,
            }));
        }
        if op_part == "cmpxchg" && args.len() >= 3 {
            let res_vid = match result {
                Some(r) => LirValId(r as u32),
                None => alloc_synthetic_val_id(fn_consts),
            };
            state.record_operand_const(func, args[2], fn_consts)?;
            let ptr = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
            let expected_ptr = build_lir_ptr(state, func, args[1], ptr_align4, ptr_meta, true)?;
            let desired_air_ty = state.air.resolve_value(func, args[2])?.ty;
            let desired_ty = state.lower_type(desired_air_ty)?;
            let flags_arg = args.get(6).copied();
            let succ_sem = decode_metal_atomic_sem(state, func, args.get(3).copied(), flags_arg);
            let fail_sem = decode_metal_atomic_sem(state, func, args.get(4).copied(), flags_arg);
            return Ok(Some(LirInst::AtomicCas {
                result: res_vid,
                ty: desired_ty,
                ptr,
                expected_ptr,
                desired: LirValId(args[2] as u32),
                succ_sem,
                fail_sem,
            }));
        }
        if args.len() >= 2 {
            let is_signed = cname.contains(".s.");
            let rmw_op = match op_part {
                "add" => AtomicRmwOp::Add,
                "sub" => AtomicRmwOp::Sub,
                "and" => AtomicRmwOp::And,
                "or" => AtomicRmwOp::Or,
                "xor" => AtomicRmwOp::Xor,
                "xchg" => AtomicRmwOp::Xchg,
                "min" => {
                    if is_signed {
                        AtomicRmwOp::Min
                    } else {
                        AtomicRmwOp::UMin
                    }
                }
                "max" => {
                    if is_signed {
                        AtomicRmwOp::Max
                    } else {
                        AtomicRmwOp::UMax
                    }
                }
                _ => {
                    return Err(AirError::Unsupported(format!(
                        "unsupported atomic intrinsic '{cname}' in canonical LIR"
                    )));
                }
            };
            state.record_operand_const(func, args[1], fn_consts)?;
            let ptr = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
            let val_air_ty = state.air.resolve_value(func, args[1])?.ty;
            let val_ty = state.lower_type(val_air_ty)?;
            let (res_vid, lty) = match result {
                Some(r) => (LirValId(r as u32), state.lower_type(ret_ty)?),
                None => (alloc_synthetic_val_id(fn_consts), val_ty),
            };
            let sem =
                decode_metal_atomic_sem(state, func, args.get(2).copied(), args.get(4).copied());
            return Ok(Some(LirInst::AtomicRmw {
                result: res_vid,
                ty: lty,
                op: rmw_op,
                ptr,
                val: LirValId(args[1] as u32),
                sem,
            }));
        }
    }

    // Apple AIR explicit convert intrinsics: `air.convert.<dk>.<dt>.<sk>.<st>[.sat][.rt*]`.
    if cname.starts_with("air.convert.") && !args.is_empty() {
        let Some(r) = result else {
            return Ok(Some(LirInst::Nop));
        };
        let parts: Vec<&str> = cname.split('.').collect();
        if parts.len() >= 6 {
            let is_sat = parts.contains(&"sat");
            let dst_k = parts[2];
            let src_k = parts[4];
            state.record_operand_const(func, args[0], fn_consts)?;
            let dst_ty = state.lower_type(ret_ty)?;
            let src_air_ty = state.air.resolve_value(func, args[0])?.ty;
            let src_ty = state.lower_type(src_air_ty)?;
            if dst_ty == src_ty {
                return Ok(Some(LirInst::Freeze {
                    result: LirValId(r as u32),
                    ty: dst_ty,
                    val: LirValId(args[0] as u32),
                }));
            }
            if is_sat {
                return Ok(Some(LirInst::SaturatingCast {
                    result: LirValId(r as u32),
                    ty: dst_ty,
                    src_signed: src_k == "s",
                    dst_signed: dst_k == "s",
                    operand: LirValId(args[0] as u32),
                }));
            }
            // Bool target from float/int uses explicit != 0 comparison (NOT bit-0 truncation).
            if is_bool_lir_ty(&dst_ty) && !is_bool_lir_ty(&src_ty) {
                let zero_id = alloc_zero_const(&src_ty, fn_consts);
                let pred = if is_float_lir_ty(&src_ty) {
                    LirCmpPred::FOne
                } else {
                    LirCmpPred::INe
                };
                return Ok(Some(LirInst::Cmp {
                    result: LirValId(r as u32),
                    pred,
                    lhs: LirValId(args[0] as u32),
                    rhs: zero_id,
                }));
            }
            let cast_op = match (dst_k, src_k) {
                ("f", "u") => LirCastOp::UiToFp,
                ("f", "s") => LirCastOp::SiToFp,
                ("f", "f") => {
                    let s_bits = float_bits(&src_ty);
                    let d_bits = float_bits(&dst_ty);
                    if d_bits < s_bits {
                        LirCastOp::FpTrunc
                    } else {
                        LirCastOp::FpExt
                    }
                }
                ("u", "f") => LirCastOp::FpToUi,
                ("s", "f") => LirCastOp::FpToSi,
                ("s", "s") | ("u", "s") => {
                    let sb = scalar_int_bits(&src_ty).unwrap_or(32);
                    let db = scalar_int_bits(&dst_ty).unwrap_or(32);
                    if db < sb {
                        LirCastOp::Trunc
                    } else if db > sb {
                        LirCastOp::SExt
                    } else {
                        LirCastOp::BitCast
                    }
                }
                _ => {
                    let sb = scalar_int_bits(&src_ty).unwrap_or(32);
                    let db = scalar_int_bits(&dst_ty).unwrap_or(32);
                    if db < sb {
                        LirCastOp::Trunc
                    } else if db > sb {
                        LirCastOp::ZExt
                    } else {
                        LirCastOp::BitCast
                    }
                }
            };
            return Ok(Some(LirInst::Cast {
                result: LirValId(r as u32),
                ty: dst_ty,
                op: cast_op,
                operand: LirValId(args[0] as u32),
            }));
        }
    }

    // Standard math and bit-manipulation intrinsics (`air.fast_*`, `air.*`, `llvm.*`).
    if let Some((op, arg_count)) = parse_math_intrinsic(cname, state.air, ret_ty)? {
        let Some(r) = result else {
            return Ok(Some(LirInst::Nop));
        };
        if args.len() < arg_count {
            return Err(AirError::Lower(format!(
                "intrinsic '{cname}' expected at least {arg_count} args, got {}",
                args.len()
            )));
        }
        let mut lir_args = Vec::with_capacity(arg_count);
        for &a in &args[..arg_count] {
            state.record_operand_const(func, a, fn_consts)?;
            lir_args.push(LirValId(a as u32));
        }
        return Ok(Some(LirInst::MathOp {
            result: LirValId(r as u32),
            ty: state.lower_type(ret_ty)?,
            op,
            args: lir_args,
        }));
    }

    Ok(None)
}

fn float_bits(ty: &LirType) -> u8 {
    match ty {
        LirType::F16 | LirType::BF16 => 16,
        LirType::F32 => 32,
        LirType::F64 => 64,
        LirType::Vec { elem, .. } => float_bits(elem),
        _ => 32,
    }
}

fn parse_math_intrinsic(
    cname: &str,
    air: &air2_core::air_ir::AirModule,
    ret_ty: usize,
) -> Result<Option<(LirMathOp, usize)>, AirError> {
    let stem = if let Some(s) = cname.strip_prefix("air.fast_") {
        s
    } else if let Some(s) = cname.strip_prefix("air.precise_") {
        s
    } else if let Some(s) = cname.strip_prefix("air.") {
        s
    } else if let Some(s) = cname.strip_prefix("llvm.") {
        s
    } else {
        return Ok(None);
    };
    let base = stem.split('.').next().unwrap_or("");
    let is_fp = match air.get_type(ret_ty) {
        Ok(AirType::Half | AirType::BFloat | AirType::Float | AirType::Double) => true,
        Ok(AirType::Vector { elem, .. }) => matches!(
            air.get_type(*elem),
            Ok(AirType::Half | AirType::BFloat | AirType::Float | AirType::Double)
        ),
        _ => false,
    };
    let is_signed = stem.contains(".s.") || cname.starts_with("llvm.abs.");

    if base == "pack" || base == "unpack" {
        let kind = stem.split('.').nth(1).unwrap_or("");
        let op = match (base, kind) {
            ("pack", "unorm4x8") => Some(LirMathOp::PackUnorm4x8),
            ("pack", "snorm4x8") => Some(LirMathOp::PackSnorm4x8),
            ("pack", "unorm2x16") => Some(LirMathOp::PackUnorm2x16),
            ("pack", "snorm2x16") => Some(LirMathOp::PackSnorm2x16),
            ("pack", "float2x16" | "half2x16") => Some(LirMathOp::PackHalf2x16),
            ("pack", "unorm") if stem.split('.').nth(2) == Some("rgb565") => {
                Some(LirMathOp::PackUnormRgb565)
            }
            ("unpack", "unorm4x8") => Some(LirMathOp::UnpackUnorm4x8),
            ("unpack", "unorm4x8_srgb") => Some(LirMathOp::UnpackUnorm4x8Srgb),
            ("unpack", "snorm4x8") => Some(LirMathOp::UnpackSnorm4x8),
            ("unpack", "unorm2x16") => Some(LirMathOp::UnpackUnorm2x16),
            ("unpack", "snorm2x16") => Some(LirMathOp::UnpackSnorm2x16),
            ("unpack", "float2x16" | "half2x16") => Some(LirMathOp::UnpackHalf2x16),
            _ => None,
        };
        return Ok(op.map(|o| (o, 1)));
    }

    let mapped = match base {
        "fabs" => Some((LirMathOp::FAbs, 1)),
        "abs" => {
            if is_fp {
                Some((LirMathOp::FAbs, 1))
            } else {
                Some((LirMathOp::SAbs, 1))
            }
        }
        "sign" => {
            if is_fp {
                Some((LirMathOp::FSign, 1))
            } else {
                Some((LirMathOp::SSign, 1))
            }
        }
        "floor" => Some((LirMathOp::Floor, 1)),
        "ceil" => Some((LirMathOp::Ceil, 1)),
        "trunc" => Some((LirMathOp::Trunc, 1)),
        "round" => Some((LirMathOp::Round, 1)),
        "rint" | "roundeven" | "nearbyint" => Some((LirMathOp::RoundEven, 1)),
        "fract" => Some((LirMathOp::Fract, 1)),
        "sqrt" => Some((LirMathOp::Sqrt, 1)),
        "rsqrt" => Some((LirMathOp::Rsqrt, 1)),
        "sin" => Some((LirMathOp::Sin, 1)),
        "cos" => Some((LirMathOp::Cos, 1)),
        "tan" => Some((LirMathOp::Tan, 1)),
        "asin" => Some((LirMathOp::Asin, 1)),
        "acos" => Some((LirMathOp::Acos, 1)),
        "atan" => Some((LirMathOp::Atan, 1)),
        "atan2" => Some((LirMathOp::Atan2, 2)),
        "sinh" => Some((LirMathOp::Sinh, 1)),
        "cosh" => Some((LirMathOp::Cosh, 1)),
        "tanh" => Some((LirMathOp::Tanh, 1)),
        "asinh" => Some((LirMathOp::Asinh, 1)),
        "acosh" => Some((LirMathOp::Acosh, 1)),
        "atanh" => Some((LirMathOp::Atanh, 1)),
        "exp" => Some((LirMathOp::Exp, 1)),
        "exp2" => Some((LirMathOp::Exp2, 1)),
        "log" => Some((LirMathOp::Log, 1)),
        "log2" => Some((LirMathOp::Log2, 1)),
        "log10" => Some((LirMathOp::Log10, 1)),
        "ldexp" => Some((LirMathOp::Ldexp, 2)),
        "fmod" => Some((LirMathOp::FMod, 2)),
        "pow" | "powr" => Some((LirMathOp::Pow, 2)),
        "fma" | "fmuladd" => Some((LirMathOp::Fma, 3)),
        "fmin" | "minnum" | "minimum" => Some((LirMathOp::FMin, 2)),
        "fmax" | "maxnum" | "maximum" => Some((LirMathOp::FMax, 2)),
        "smin" => Some((LirMathOp::SMin, 2)),
        "smax" => Some((LirMathOp::SMax, 2)),
        "umin" => Some((LirMathOp::UMin, 2)),
        "umax" => Some((LirMathOp::UMax, 2)),
        "min" => {
            if is_fp {
                Some((LirMathOp::FMin, 2))
            } else if is_signed {
                Some((LirMathOp::SMin, 2))
            } else {
                Some((LirMathOp::UMin, 2))
            }
        }
        "max" => {
            if is_fp {
                Some((LirMathOp::FMax, 2))
            } else if is_signed {
                Some((LirMathOp::SMax, 2))
            } else {
                Some((LirMathOp::UMax, 2))
            }
        }
        "fmin3" => Some((LirMathOp::FMin3, 3)),
        "fmax3" => Some((LirMathOp::FMax3, 3)),
        "fmedian3" => Some((LirMathOp::FMedian3, 3)),
        "min3" => {
            if is_fp {
                Some((LirMathOp::FMin3, 3))
            } else if is_signed {
                Some((LirMathOp::SMin3, 3))
            } else {
                Some((LirMathOp::UMin3, 3))
            }
        }
        "max3" => {
            if is_fp {
                Some((LirMathOp::FMax3, 3))
            } else if is_signed {
                Some((LirMathOp::SMax3, 3))
            } else {
                Some((LirMathOp::UMax3, 3))
            }
        }
        "median3" => {
            if is_fp {
                Some((LirMathOp::FMedian3, 3))
            } else if is_signed {
                Some((LirMathOp::SMedian3, 3))
            } else {
                Some((LirMathOp::UMedian3, 3))
            }
        }
        "fclamp" => Some((LirMathOp::FClamp, 3)),
        "clamp" => {
            if is_fp {
                Some((LirMathOp::FClamp, 3))
            } else if is_signed {
                Some((LirMathOp::SClamp, 3))
            } else {
                Some((LirMathOp::UClamp, 3))
            }
        }
        "mix" => Some((LirMathOp::Mix, 3)),
        "step" => Some((LirMathOp::Step, 2)),
        "smoothstep" => Some((LirMathOp::SmoothStep, 3)),
        "saturate" => Some((LirMathOp::Saturate, 1)),
        "any" => Some((LirMathOp::Any, 1)),
        "all" => Some((LirMathOp::All, 1)),
        "isnan" | "is_nan" => Some((LirMathOp::IsNan, 1)),
        "isinf" | "is_inf" => Some((LirMathOp::IsInf, 1)),
        "isfinite" | "is_finite" => Some((LirMathOp::IsFinite, 1)),
        "copysign" => Some((LirMathOp::Copysign, 2)),
        "fshl" => Some((LirMathOp::Fshl, 3)),
        "fshr" => Some((LirMathOp::Fshr, 3)),
        "clz" | "ctlz" => Some((LirMathOp::Clz, 1)),
        "ctz" | "cttz" => Some((LirMathOp::Ctz, 1)),
        "popcount" | "ctpop" => Some((LirMathOp::PopCount, 1)),
        "reverse_bits" | "bitreverse" => Some((LirMathOp::BitReverse, 1)),
        "dot" => Some((LirMathOp::Dot, 2)),
        "length" => Some((LirMathOp::Length, 1)),
        "normalize" => Some((LirMathOp::Normalize, 1)),
        "distance" => Some((LirMathOp::Distance, 2)),
        "cross" => Some((LirMathOp::Cross, 2)),
        "reflect" => Some((LirMathOp::Reflect, 2)),
        "refract" => Some((LirMathOp::Refract, 3)),
        "sinpi" => Some((LirMathOp::SinPi, 1)),
        "cospi" => Some((LirMathOp::CosPi, 1)),
        "tanpi" => Some((LirMathOp::TanPi, 1)),
        "asinpi" => Some((LirMathOp::AsinPi, 1)),
        "acospi" => Some((LirMathOp::AcosPi, 1)),
        "atanpi" => Some((LirMathOp::AtanPi, 1)),
        "atan2pi" => Some((LirMathOp::Atan2Pi, 2)),
        "mad24" => Some((LirMathOp::Mad24, 3)),
        "mul24" => Some((LirMathOp::Mul24, 2)),
        "mul_hi" => {
            if is_signed {
                Some((LirMathOp::MulHiS, 2))
            } else {
                Some((LirMathOp::MulHiU, 2))
            }
        }
        _ => None,
    };
    Ok(mapped)
}
