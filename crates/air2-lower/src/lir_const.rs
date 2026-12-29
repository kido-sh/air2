// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Canonical LIR type layout calculation and IEEE-754 float/function-constant conversion helpers.

use std::collections::HashMap;
use std::sync::Arc;

use air2_core::air_ir::FunctionConstantValue;

use crate::lir::{LirConst, LirMatrixElem, LirType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LayoutCacheKey {
    Vec(usize, u8),
    Array(usize, u32),
    Struct(usize, usize, bool),
}

fn lir_type_layout_cached(
    ty: &LirType,
    cache: &mut HashMap<LayoutCacheKey, (u32, u32)>,
) -> (u32, u32) {
    match ty {
        LirType::Void | LirType::Opaque => (0, 1),
        LirType::Bool => (1, 1),
        LirType::Int { bits, .. } => {
            let bytes = u32::from(*bits).div_ceil(8).max(1);
            let align = bytes.checked_next_power_of_two().unwrap_or(8).min(8);
            let alloc_sz = if bytes <= 8 {
                bytes.checked_next_power_of_two().unwrap_or(8)
            } else {
                bytes
            };
            (alloc_sz, align)
        }
        LirType::F16 | LirType::BF16 => (2, 2),
        LirType::F32 => (4, 4),
        LirType::F64 | LirType::Ptr { .. } => (8, 8),
        LirType::Vec { elem, len } => {
            let key = LayoutCacheKey::Vec(Arc::as_ptr(elem) as usize, *len);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let (es, _) = lir_type_layout_cached(elem, cache);
            let n = u32::from(*len);
            let alloc_n = if n == 3 { 4 } else { n };
            let sz = es.saturating_mul(alloc_n);
            let align = sz.checked_next_power_of_two().unwrap_or(16).clamp(1, 16);
            let res = (sz, align);
            cache.insert(key, res);
            res
        }
        LirType::Array { elem, len } => {
            let key = LayoutCacheKey::Array(Arc::as_ptr(elem) as usize, *len);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let (es, ea) = lir_type_layout_cached(elem, cache);
            let res = (es.saturating_mul(*len), ea);
            cache.insert(key, res);
            res
        }
        LirType::Struct { fields, packed } => {
            let key = LayoutCacheKey::Struct(fields.as_ptr() as usize, fields.len(), *packed);
            if let Some(&res) = cache.get(&key) {
                return res;
            }
            let mut off = 0u32;
            let mut max_al = 1u32;
            for f in fields.iter() {
                let (fs, fa) = lir_type_layout_cached(f, cache);
                let eff_al = if *packed { 1 } else { fa };
                max_al = max_al.max(eff_al);
                if eff_al > 1 {
                    let rem = off % eff_al;
                    if rem != 0 {
                        off = off.saturating_add(eff_al - rem);
                    }
                }
                off = off.saturating_add(fs);
            }
            if max_al > 1 {
                let rem = off % max_al;
                if rem != 0 {
                    off = off.saturating_add(max_al - rem);
                }
            }
            let res = (off, max_al);
            cache.insert(key, res);
            res
        }
        LirType::Matrix8x8 { elem } => {
            let es = match elem {
                LirMatrixElem::F32 => 4,
                _ => 2,
            };
            (64 * es, 16)
        }
    }
}

/// Compute canonical `(byte_size, align)` of a [`LirType`] matching `AirModule::type_layout`.
pub fn lir_type_layout(ty: &LirType) -> (u32, u32) {
    match ty {
        LirType::Void | LirType::Opaque => (0, 1),
        LirType::Bool => (1, 1),
        LirType::Int { bits, .. } => {
            let bytes = u32::from(*bits).div_ceil(8).max(1);
            let align = bytes.checked_next_power_of_two().unwrap_or(8).min(8);
            let alloc_sz = if bytes <= 8 {
                bytes.checked_next_power_of_two().unwrap_or(8)
            } else {
                bytes
            };
            (alloc_sz, align)
        }
        LirType::F16 | LirType::BF16 => (2, 2),
        LirType::F32 => (4, 4),
        LirType::F64 | LirType::Ptr { .. } => (8, 8),
        LirType::Vec { elem, len }
            if !matches!(
                elem.as_ref(),
                LirType::Vec { .. } | LirType::Array { .. } | LirType::Struct { .. }
            ) =>
        {
            let (es, _) = lir_type_layout(elem);
            let n = u32::from(*len);
            let alloc_n = if n == 3 { 4 } else { n };
            let sz = es.saturating_mul(alloc_n);
            let align = sz.checked_next_power_of_two().unwrap_or(16).clamp(1, 16);
            (sz, align)
        }
        LirType::Matrix8x8 { elem } => {
            let es = match elem {
                LirMatrixElem::F32 => 4,
                _ => 2,
            };
            (64 * es, 16)
        }
        _ => {
            let mut cache = HashMap::new();
            lir_type_layout_cached(ty, &mut cache)
        }
    }
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `f16` bit pattern.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 13) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + (half - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let round_bit = 0x1000u32;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + (round_bit - 1) + lsb;
    if (rounded & 0x0080_0000) != 0 {
        let next_exp = new_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bf16` bit pattern.
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact IEEE-754 round-to-nearest-even conversion from integer `(mag, neg)` to `f16` bits.
fn u64_to_f16_bits(mag: u64, neg: bool) -> u16 {
    let sign = if neg { 0x8000u16 } else { 0u16 };
    if mag == 0 {
        return sign;
    }
    let exp = 63 - mag.leading_zeros();
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp <= 10 {
        let mant = ((mag << (10 - exp)) & 0x3FF) as u16;
        return sign | (((15 + exp) as u16) << 10) | mant;
    }
    let shift = exp - 10;
    let kept = mag >> shift;
    let rem = mag & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (kept & 1) != 0);
    let sig = kept + u64::from(round_up);
    if sig == 0x800 {
        if exp + 1 > 15 {
            sign | 0x7C00
        } else {
            sign | (((15 + exp + 1) as u16) << 10)
        }
    } else {
        sign | (((15 + exp) as u16) << 10) | ((sig & 0x3FF) as u16)
    }
}

/// Exact IEEE-754 round-to-nearest-even conversion from integer `(mag, neg)` to `bf16` bits.
fn u64_to_bf16_bits(mag: u64, neg: bool) -> u16 {
    let sign = if neg { 0x8000u16 } else { 0u16 };
    if mag == 0 {
        return sign;
    }
    let exp = 63 - mag.leading_zeros();
    if exp <= 7 {
        let mant = ((mag << (7 - exp)) & 0x7F) as u16;
        return sign | (((127 + exp) as u16) << 7) | mant;
    }
    let shift = exp - 7;
    let kept = mag >> shift;
    let rem = mag & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = rem > half || (rem == half && (kept & 1) != 0);
    let sig = kept + u64::from(round_up);
    if sig == 0x100 {
        sign | (((127 + exp + 1) as u16) << 7)
    } else {
        sign | (((127 + exp) as u16) << 7) | ((sig & 0x7F) as u16)
    }
}

/// Convert a specialized [`FunctionConstantValue`] into a typed [`LirConst`] matching `ty`.
pub fn func_const_to_lir_const(bound: &FunctionConstantValue, ty: &LirType) -> LirConst {
    match (bound, ty) {
        (FunctionConstantValue::Bool(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: u64::from(*v),
        },
        (FunctionConstantValue::Bool(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::Bool(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::Bool(v), LirType::F32) => LirConst::F32(if *v { 1.0 } else { 0.0 }),
        (FunctionConstantValue::Bool(v), LirType::F64) => LirConst::F64(if *v { 1.0 } else { 0.0 }),
        (FunctionConstantValue::Bool(v), _) => LirConst::Bool(*v),

        (FunctionConstantValue::F32(v), LirType::F16) => LirConst::F16(f32_to_f16_bits(*v)),
        (FunctionConstantValue::F32(v), LirType::BF16) => LirConst::BF16(f32_to_bf16_bits(*v)),
        (FunctionConstantValue::F32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::F32(v), LirType::Bool) => LirConst::Bool(*v != 0.0),
        (FunctionConstantValue::F32(v), LirType::Int { bits, signed }) => LirConst::Int {
            bits: *bits,
            value: if *signed {
                (*v as i64) as u64
            } else {
                *v as u64
            },
        },
        (FunctionConstantValue::F32(v), _) => LirConst::F32(*v),

        (FunctionConstantValue::I32(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::I32(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(v.unsigned_abs()), *v < 0))
        }
        (FunctionConstantValue::I32(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(v.unsigned_abs()), *v < 0))
        }
        (FunctionConstantValue::I32(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::I32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::I32(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v as i64 as u64,
        },
        (FunctionConstantValue::I32(v), _) => LirConst::Int {
            bits: 32,
            value: *v as u32 as u64,
        },

        (FunctionConstantValue::U32(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::U32(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::U32(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(u64::from(*v), false))
        }
        (FunctionConstantValue::U32(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::U32(v), LirType::F64) => LirConst::F64(f64::from(*v)),
        (FunctionConstantValue::U32(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: u64::from(*v),
        },
        (FunctionConstantValue::U32(v), _) => LirConst::Int {
            bits: 32,
            value: u64::from(*v),
        },

        (FunctionConstantValue::I64(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::I64(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(v.unsigned_abs(), *v < 0))
        }
        (FunctionConstantValue::I64(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(v.unsigned_abs(), *v < 0))
        }
        (FunctionConstantValue::I64(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::I64(v), LirType::F64) => LirConst::F64(*v as f64),
        (FunctionConstantValue::I64(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v as u64,
        },
        (FunctionConstantValue::I64(v), _) => LirConst::Int {
            bits: 64,
            value: *v as u64,
        },

        (FunctionConstantValue::U64(v), LirType::Bool) => LirConst::Bool(*v != 0),
        (FunctionConstantValue::U64(v), LirType::F16) => {
            LirConst::F16(u64_to_f16_bits(*v, false))
        }
        (FunctionConstantValue::U64(v), LirType::BF16) => {
            LirConst::BF16(u64_to_bf16_bits(*v, false))
        }
        (FunctionConstantValue::U64(v), LirType::F32) => LirConst::F32(*v as f32),
        (FunctionConstantValue::U64(v), LirType::F64) => LirConst::F64(*v as f64),
        (FunctionConstantValue::U64(v), LirType::Int { bits, .. }) => LirConst::Int {
            bits: *bits,
            value: *v,
        },
        (FunctionConstantValue::U64(v), _) => LirConst::Int { bits: 64, value: *v },
    }
}
