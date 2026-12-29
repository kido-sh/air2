// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Constant serialization, type layout, and canonical opcode mapping tables for `air2-nir`.

use std::collections::HashMap;

use air2_core::air_ir::{AirBuiltin, AtomicRmwOp};
use air2_core::error::AirError;
use air2_lower::{
    lir_type_layout, LirBinOp, LirCastOp, LirCmpPred, LirConst, LirMathOp, LirSubgroupKind,
    LirType, PtrAccess, PtrRoot, PtrSpace,
};

use crate::encode::{ConstEntry, TypePool};
use crate::format::{
    AIRN_BI_GLOBAL_INVOCATION_ID, AIRN_BI_GRID_SIZE, AIRN_BI_LOCAL_INVOCATION_ID,
    AIRN_BI_LOCAL_INVOCATION_INDEX, AIRN_BI_NUM_SUBGROUPS, AIRN_BI_NUM_WORKGROUPS,
    AIRN_BI_SUBGROUP_ID, AIRN_BI_SUBGROUP_LOCAL_INVOCATION_ID, AIRN_BI_SUBGROUP_SIZE,
    AIRN_BI_WORKGROUP_ID, AIRN_BI_WORKGROUP_SIZE, AIRN_CONST_DATA_BYTES, AIRN_CONST_GLOBAL_ADDR,
    AIRN_CONST_SCALAR, AIRN_CONST_UNDEF, AIRN_CONST_ZERO, AIRN_ROOT_ARG, AIRN_ROOT_FLAT,
    AIRN_ROOT_FUNC_CONST, AIRN_ROOT_GLOBAL, AIRN_ROOT_LOCAL, AIRN_ROOT_NULL, AIRN_ROOT_SELECT,
    AIRN_SPACE_CONSTANT, AIRN_SPACE_DEVICE, AIRN_SPACE_FUNC_CONST, AIRN_SPACE_IMMEDIATE,
    AIRN_SPACE_LOCAL, AIRN_SPACE_NULL, AIRN_SPACE_PRIVATE_CONST, AIRN_SPACE_WORKGROUP,
};

pub(crate) fn add_const(types: &mut TypePool, consts: &mut Vec<ConstEntry>, ty: &LirType, c: &LirConst) -> u32 {
    let type_id = types.intern(ty);
    let entry = match c {
        LirConst::Null => ConstEntry {
            type_id,
            kind: AIRN_CONST_ZERO,
            val_lo: 0,
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::Undef => ConstEntry {
            type_id,
            kind: AIRN_CONST_UNDEF,
            val_lo: 0,
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::Bool(v) => ConstEntry {
            type_id,
            kind: AIRN_CONST_SCALAR,
            val_lo: u64::from(*v),
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::Int { value, .. } => ConstEntry {
            type_id,
            kind: AIRN_CONST_SCALAR,
            val_lo: *value,
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::F16(bits) | LirConst::BF16(bits) => ConstEntry {
            type_id,
            kind: AIRN_CONST_SCALAR,
            val_lo: u64::from(*bits),
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::F32(f) => ConstEntry {
            type_id,
            kind: AIRN_CONST_SCALAR,
            val_lo: u64::from(f.to_bits()),
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::F64(f) => ConstEntry {
            type_id,
            kind: AIRN_CONST_SCALAR,
            val_lo: f.to_bits(),
            val_hi_or_len: 0,
            data: Vec::new(),
        },
        LirConst::GlobalAddr { root, byte_offset } => ConstEntry {
            type_id,
            kind: AIRN_CONST_GLOBAL_ADDR,
            val_lo: u64::from(root.0),
            val_hi_or_len: *byte_offset as u64,
            data: Vec::new(),
        },
        LirConst::Aggregate(_) | LirConst::Data(_) => {
            let (sz, _) = lir_type_layout(ty);
            let mut bytes = vec![0u8; (sz as usize).max(4)];
            serialize_const_into(ty, c, &mut bytes, 0);
            let len = bytes.len() as u64;
            ConstEntry {
                type_id,
                kind: AIRN_CONST_DATA_BYTES,
                val_lo: 0,
                val_hi_or_len: len,
                data: bytes,
            }
        }
    };
    let id = consts.len() as u32;
    consts.push(entry);
    id
}

fn serialize_const_into(ty: &LirType, c: &LirConst, out: &mut [u8], off: usize) {
    match c {
        LirConst::Bool(v) => {
            if off < out.len() {
                out[off] = u8::from(*v);
            }
        }
        LirConst::Int { bits, value } => {
            let n = usize::from(*bits).div_ceil(8).min(8);
            let le = value.to_le_bytes();
            for (i, &b) in le.iter().enumerate().take(n) {
                if off + i < out.len() {
                    out[off + i] = b;
                }
            }
        }
        LirConst::F16(bits) | LirConst::BF16(bits) => {
            for (i, &b) in bits.to_le_bytes().iter().enumerate() {
                if off + i < out.len() {
                    out[off + i] = b;
                }
            }
        }
        LirConst::F32(f) => {
            for (i, &b) in f.to_le_bytes().iter().enumerate() {
                if off + i < out.len() {
                    out[off + i] = b;
                }
            }
        }
        LirConst::F64(f) => {
            for (i, &b) in f.to_le_bytes().iter().enumerate() {
                if off + i < out.len() {
                    out[off + i] = b;
                }
            }
        }
        LirConst::Aggregate(elems) => match ty {
            LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                let (es, _) = lir_type_layout(elem);
                for (i, e) in elems.iter().enumerate() {
                    serialize_const_into(elem, e, out, off + i * (es as usize));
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
                    serialize_const_into(f, e, out, off + rel);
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

pub(crate) fn encode_space(space: PtrSpace) -> u32 {
    match space {
        PtrSpace::Device => AIRN_SPACE_DEVICE,
        PtrSpace::Constant => AIRN_SPACE_CONSTANT,
        PtrSpace::Immediate => AIRN_SPACE_IMMEDIATE,
        PtrSpace::Workgroup => AIRN_SPACE_WORKGROUP,
        PtrSpace::PrivateConst => AIRN_SPACE_PRIVATE_CONST,
        PtrSpace::Local => AIRN_SPACE_LOCAL,
        PtrSpace::FuncConst => AIRN_SPACE_FUNC_CONST,
        _ => AIRN_SPACE_NULL,
    }
}

pub(crate) fn encode_root(root: PtrRoot, local_id_map: &HashMap<u32, u32>) -> (u32, u32) {
    match root {
        PtrRoot::Arg(r) => (AIRN_ROOT_ARG, r.0),
        PtrRoot::Global(r) => (AIRN_ROOT_GLOBAL, r.0),
        PtrRoot::Local(l) => (AIRN_ROOT_LOCAL, local_id_map.get(&l.0).copied().unwrap_or(l.0)),
        PtrRoot::Select(s) => (AIRN_ROOT_SELECT, s),
        PtrRoot::Flat => (AIRN_ROOT_FLAT, 0),
        PtrRoot::FuncConst(fc) => (AIRN_ROOT_FUNC_CONST, fc),
        _ => (AIRN_ROOT_NULL, 0),
    }
}

pub(crate) fn encode_access(a: PtrAccess) -> u32 {
    match a {
        PtrAccess::ReadOnly => 1,
        PtrAccess::ReadWrite => 3,
        PtrAccess::Atomic => 7,
    }
}

pub(crate) fn encode_builtin(bi: AirBuiltin) -> Result<u32, AirError> {
    match bi {
        AirBuiltin::GlobalInvocationId => Ok(AIRN_BI_GLOBAL_INVOCATION_ID),
        AirBuiltin::LocalInvocationId => Ok(AIRN_BI_LOCAL_INVOCATION_ID),
        AirBuiltin::WorkgroupId => Ok(AIRN_BI_WORKGROUP_ID),
        AirBuiltin::WorkgroupSize => Ok(AIRN_BI_WORKGROUP_SIZE),
        AirBuiltin::NumWorkgroups => Ok(AIRN_BI_NUM_WORKGROUPS),
        AirBuiltin::GridSize => Ok(AIRN_BI_GRID_SIZE),
        AirBuiltin::LocalInvocationIndex => Ok(AIRN_BI_LOCAL_INVOCATION_INDEX),
        AirBuiltin::SubgroupLocalInvocationId => Ok(AIRN_BI_SUBGROUP_LOCAL_INVOCATION_ID),
        AirBuiltin::SubgroupSize => Ok(AIRN_BI_SUBGROUP_SIZE),
        AirBuiltin::SubgroupId => Ok(AIRN_BI_SUBGROUP_ID),
        AirBuiltin::NumSubgroups => Ok(AIRN_BI_NUM_SUBGROUPS),
        other => Err(AirError::Unsupported(format!(
            "builtin {other:?} is unsupported in AIRN v1 compute"
        ))),
    }
}

pub(crate) fn encode_binop(op: LirBinOp) -> u16 {
    match op {
        LirBinOp::Add => 0,
        LirBinOp::Sub => 1,
        LirBinOp::Mul => 2,
        LirBinOp::UDiv => 3,
        LirBinOp::SDiv => 4,
        LirBinOp::URem => 5,
        LirBinOp::SRem => 6,
        LirBinOp::Shl => 7,
        LirBinOp::LShr => 8,
        LirBinOp::AShr => 9,
        LirBinOp::And => 10,
        LirBinOp::Or => 11,
        LirBinOp::Xor => 12,
        LirBinOp::FAdd => 13,
        LirBinOp::FSub => 14,
        LirBinOp::FMul => 15,
        LirBinOp::FDiv => 16,
        LirBinOp::FRem => 17,
    }
}

pub(crate) fn encode_cast(op: LirCastOp) -> u16 {
    match op {
        LirCastOp::Trunc => 0,
        LirCastOp::ZExt => 1,
        LirCastOp::SExt => 2,
        LirCastOp::FpToUi => 3,
        LirCastOp::FpToSi => 4,
        LirCastOp::UiToFp => 5,
        LirCastOp::SiToFp => 6,
        LirCastOp::FpTrunc => 7,
        LirCastOp::FpExt => 8,
        LirCastOp::BitCast => 9,
        LirCastOp::PtrToInt => 10,
        LirCastOp::IntToPtr => 11,
        LirCastOp::AddrSpaceCast => 12,
    }
}

pub(crate) fn encode_cmp(pred: LirCmpPred) -> u16 {
    match pred {
        LirCmpPred::IEq => 0,
        LirCmpPred::INe => 1,
        LirCmpPred::IUgt => 2,
        LirCmpPred::IUge => 3,
        LirCmpPred::IUlt => 4,
        LirCmpPred::IUle => 5,
        LirCmpPred::ISgt => 6,
        LirCmpPred::ISge => 7,
        LirCmpPred::ISlt => 8,
        LirCmpPred::ISle => 9,
        LirCmpPred::FFalse => 10,
        LirCmpPred::FOeq => 11,
        LirCmpPred::FOgt => 12,
        LirCmpPred::FOge => 13,
        LirCmpPred::FOlt => 14,
        LirCmpPred::FOle => 15,
        LirCmpPred::FOne => 16,
        LirCmpPred::FOrd => 17,
        LirCmpPred::FUno => 18,
        LirCmpPred::FUeq => 19,
        LirCmpPred::FUgt => 20,
        LirCmpPred::FUge => 21,
        LirCmpPred::FUlt => 22,
        LirCmpPred::FUle => 23,
        LirCmpPred::FUne => 24,
        LirCmpPred::FTrue => 25,
    }
}

pub(crate) fn encode_atomic_rmw(op: AtomicRmwOp) -> u16 {
    match op {
        AtomicRmwOp::Xchg => 0,
        AtomicRmwOp::Add => 1,
        AtomicRmwOp::Sub => 2,
        AtomicRmwOp::And => 3,
        AtomicRmwOp::Or => 4,
        AtomicRmwOp::Xor => 5,
        AtomicRmwOp::Max => 6,
        AtomicRmwOp::Min => 7,
        AtomicRmwOp::UMax => 8,
        AtomicRmwOp::UMin => 9,
    }
}

pub(crate) fn encode_subgroup(k: LirSubgroupKind) -> u16 {
    match k {
        LirSubgroupKind::Ballot => 0,
        LirSubgroupKind::All => 1,
        LirSubgroupKind::Any => 2,
        LirSubgroupKind::Broadcast => 3,
        LirSubgroupKind::BroadcastFirst => 4,
        LirSubgroupKind::Shuffle => 5,
        LirSubgroupKind::ShuffleUp => 6,
        LirSubgroupKind::ShuffleDown => 7,
        LirSubgroupKind::ShuffleXor => 8,
        LirSubgroupKind::ReduceAdd => 9,
        LirSubgroupKind::ReduceMul => 10,
        LirSubgroupKind::ReduceSMin => 11,
        LirSubgroupKind::ReduceUMin => 12,
        LirSubgroupKind::ReduceFMin => 13,
        LirSubgroupKind::ReduceSMax => 14,
        LirSubgroupKind::ReduceUMax => 15,
        LirSubgroupKind::ReduceFMax => 16,
        LirSubgroupKind::ReduceAnd => 17,
        LirSubgroupKind::ReduceOr => 18,
        LirSubgroupKind::ReduceXor => 19,
        LirSubgroupKind::PrefixInclusiveAdd => 20,
        LirSubgroupKind::PrefixExclusiveAdd => 21,
        LirSubgroupKind::PrefixInclusiveMul => 22,
        LirSubgroupKind::PrefixExclusiveMul => 23,
    }
}

pub(crate) fn encode_math(op: LirMathOp) -> Result<u16, AirError> {
    let code = match op {
        LirMathOp::FAbs => 0,
        LirMathOp::SAbs => 1,
        LirMathOp::FSign => 2,
        LirMathOp::SSign => 3,
        LirMathOp::Floor => 4,
        LirMathOp::Ceil => 5,
        LirMathOp::Trunc => 6,
        LirMathOp::Round => 7,
        LirMathOp::RoundEven => 8,
        LirMathOp::Fract => 9,
        LirMathOp::Sqrt => 10,
        LirMathOp::Rsqrt => 11,
        LirMathOp::Sin => 12,
        LirMathOp::Cos => 13,
        LirMathOp::Tan => 14,
        LirMathOp::Asin => 15,
        LirMathOp::Acos => 16,
        LirMathOp::Atan => 17,
        LirMathOp::Atan2 => 18,
        LirMathOp::Sinh => 19,
        LirMathOp::Cosh => 20,
        LirMathOp::Tanh => 21,
        LirMathOp::Asinh => 22,
        LirMathOp::Acosh => 23,
        LirMathOp::Atanh => 24,
        LirMathOp::Exp => 25,
        LirMathOp::Exp2 => 26,
        LirMathOp::Log => 27,
        LirMathOp::Log2 => 28,
        LirMathOp::Pow => 29,
        LirMathOp::Fma => 30,
        LirMathOp::FMin => 31,
        LirMathOp::FMax => 32,
        LirMathOp::SMin => 33,
        LirMathOp::SMax => 34,
        LirMathOp::UMin => 35,
        LirMathOp::UMax => 36,
        LirMathOp::FClamp => 37,
        LirMathOp::SClamp => 38,
        LirMathOp::UClamp => 39,
        LirMathOp::Mix => 40,
        LirMathOp::Step => 41,
        LirMathOp::SmoothStep => 42,
        LirMathOp::Saturate => 43,
        LirMathOp::IsNan => 44,
        LirMathOp::IsInf => 45,
        LirMathOp::IsFinite => 46,
        LirMathOp::Copysign => 47,
        LirMathOp::Clz => 48,
        LirMathOp::Ctz => 49,
        LirMathOp::PopCount => 50,
        LirMathOp::BitReverse => 51,
        LirMathOp::Dot => 52,
        LirMathOp::Length => 53,
        LirMathOp::Normalize => 54,
        LirMathOp::Distance => 55,
        LirMathOp::Cross => 56,
        LirMathOp::Reflect => 57,
        LirMathOp::Refract => 58,
        LirMathOp::SinPi => 59,
        LirMathOp::CosPi => 60,
        LirMathOp::TanPi => 61,
        LirMathOp::AsinPi => 62,
        LirMathOp::AcosPi => 63,
        LirMathOp::AtanPi => 64,
        LirMathOp::Atan2Pi => 65,
        LirMathOp::Mad24 => 66,
        LirMathOp::Mul24 => 67,
        LirMathOp::MulHiS => 68,
        LirMathOp::MulHiU => 69,
        other => {
            return Err(AirError::Unsupported(format!(
                "math op {other:?} is unsupported in AIRN v1 compute"
            )));
        }
    };
    Ok(code)
}

pub(crate) fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn pad_to_4(out: &mut Vec<u8>) {
    while (out.len() & 3) != 0 {
        out.push(0);
    }
}

pub(crate) fn write_padded_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    write_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
    pad_to_4(out);
}
