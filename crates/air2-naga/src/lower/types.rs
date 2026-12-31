// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! AIR value/constant evaluation, type lowering, scalar coercion, expression emission, and scope utilities.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{
    AirConst, AirType, AirValueKind, CastOp, CmpPred, FunctionConstantValue, TypeId, ValueId,
};
use air2_core::error::AirError;

use super::{
    ByteOffset, LowerCtx, PtrInfo, BF16_QNAN_BITS, BF16_ROUND_BIAS, F16_EXP_MASK, F16_EXP_MAX,
    F16_FRAC_MASK, F16_IMP_BIT, F16_SUBNORM_BIAS, F16_TO_F32_EXP, F16_TO_F32_FRAC, F32_ABS_MASK,
    F32_EXP_ALL1, F32_EXP_BIAS, F32_EXP_MASK, F32_EXP_SHIFT, MAX_ARRAY_LEN, MAX_NAGA_EXPRS,
    MAX_RECURSION_DEPTH, MAX_UNROLLED_AGG_ELEMS,
};

#[derive(Clone, Copy)]
pub(super) enum SwitchSelector64 {
    Native(naga::Handle<naga::Expression>),
    Split {
        lo: naga::Handle<naga::Expression>,
        hi: naga::Handle<naga::Expression>,
    },
}

impl<'a> LowerCtx<'a> {
    // -----------------------------------------------------------------------
    // Value & Constant evaluation
    // -----------------------------------------------------------------------

    pub(super) fn eval_func_const(
        &mut self,
        spec_id: u32,
        load_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_bool_load = matches!(self.air.get_type(load_ty)?, AirType::Int(1));
        let is_half_load =
            self.use_native_f16() && matches!(self.air.get_type(load_ty)?, AirType::Half);
        let is_i64_load =
            self.use_native_i64() && matches!(self.air.get_type(load_ty)?, AirType::Int(64));
        let is_float_load = matches!(
            self.air.get_type(load_ty)?,
            AirType::Float | AirType::Half | AirType::Double | AirType::BFloat
        );

        // If a concrete specialization value was supplied, emit a literal directly!
        if let Some(&fcv) = self.options.function_constants.get(&spec_id) {
            let expr = match fcv {
                FunctionConstantValue::Bool(b) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(b)))
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u64::from(
                            b,
                        ))))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::from(
                            b,
                        ))))
                    }
                }
                FunctionConstantValue::U32(u) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(u != 0)))
                    } else if is_half_load {
                        self.emit_f16_lit(f32::from_bits(u), out)
                    } else if is_float_load {
                        self.emit_f32_lit(f32::from_bits(u), out)
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u64::from(
                            u,
                        ))))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u)))
                    }
                }
                FunctionConstantValue::I32(i) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(i != 0)))
                    } else if is_half_load {
                        self.emit_f16_lit(i as f32, out)
                    } else if is_float_load {
                        self.emit_f32_lit(i as f32, out)
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(
                            i as i64 as u64,
                        )))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(i as u32)))
                    }
                }
                FunctionConstantValue::F32(f) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(f != 0.0)))
                    } else if is_half_load {
                        self.emit_f16_lit(f, out)
                    } else if is_float_load {
                        self.emit_f32_lit(f, out)
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u64::from(
                            f.to_bits(),
                        ))))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            f.to_bits(),
                        )))
                    }
                }
                FunctionConstantValue::U64(u) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(u != 0)))
                    } else if is_half_load {
                        self.emit_f16_lit(u as f32, out)
                    } else if is_float_load {
                        self.emit_f32_lit(u as f32, out)
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u)))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u as u32)))
                    }
                }
                FunctionConstantValue::I64(i) => {
                    if is_bool_load {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(i != 0)))
                    } else if is_half_load {
                        self.emit_f16_lit(i as f32, out)
                    } else if is_float_load {
                        self.emit_f32_lit(i as f32, out)
                    } else if is_i64_load {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(i as u64)))
                    } else {
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(i as u32)))
                    }
                }
            };
            return Ok(expr);
        }

        // If WGSL override was declared for this function constant:
        if let Some(&ov) = self.fc_overrides.get(&spec_id) {
            let ov_expr = self.add_pre_emit(naga::Expression::Override(ov));
            let ov_ty = self.module.overrides[ov].ty;
            let ov_is_bool = ov_ty == self.ty_bool;
            let ov_is_f32 = ov_ty == self.ty_f32;
            if ov_is_bool && !is_bool_load && !is_float_load {
                let (one, zero) = if is_i64_load {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    (
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(1))),
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(0))),
                    )
                } else {
                    (
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1))),
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))),
                    )
                };
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: ov_expr,
                        accept: one,
                        reject: zero,
                    },
                ));
            }
            if !ov_is_bool && is_bool_load {
                let zero = if ov_is_f32 {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                };
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: ov_expr,
                        right: zero,
                    },
                ));
            }
            if is_half_load && ov_is_f32 {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: ov_expr,
                        target: naga::Scalar::F16,
                    },
                ));
            }
            if is_i64_load && !ov_is_bool && !ov_is_f32 {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: ov_expr,
                        target: naga::Scalar::U64,
                    },
                ));
            }
            return Ok(ov_expr);
        }

        // Default zero value for unspecified function constant.
        let nty = self.lower_value_type(load_ty)?;
        Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)))
    }

    pub(super) fn eval_func_const_i64_hi(&mut self, spec_id: u32) -> naga::Handle<naga::Expression> {
        let hi_bits = match self.options.function_constants.get(&spec_id) {
            Some(&FunctionConstantValue::U64(u)) => (u >> 32) as u32,
            Some(&FunctionConstantValue::I64(i)) => ((i as u64) >> 32) as u32,
            Some(&FunctionConstantValue::I32(i)) => {
                if i < 0 {
                    u32::MAX
                } else {
                    0
                }
            }
            _ => 0,
        };
        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(hi_bits)))
    }

    pub(super) fn naga_type_scalar_shape(
        &self,
        ty: naga::Handle<naga::Type>,
    ) -> Option<(Option<naga::VectorSize>, naga::Scalar)> {
        match self.module.types[ty].inner {
            naga::TypeInner::Scalar(s) => Some((None, s)),
            naga::TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
            _ => None,
        }
    }

    pub(super) fn ptr_pointee_naga_type(
        &self,
        ptr: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<naga::Handle<naga::Type>> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[ptr] {
            naga::Expression::LocalVariable(lv) => Some(self.naga_fn.local_variables[lv].ty),
            naga::Expression::GlobalVariable(gv) => Some(self.module.global_variables[gv].ty),
            naga::Expression::Access { base, .. } => {
                let bty = self.ptr_pointee_naga_type(base, depth + 1)?;
                match self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(elem),
                    _ => None,
                }
            }
            naga::Expression::AccessIndex { base, index } => {
                let bty = self.ptr_pointee_naga_type(base, depth + 1)?;
                match &self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(*elem),
                    naga::TypeInner::Struct { members, .. } => {
                        members.get(index as usize).map(|m| m.ty)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn expr_naga_type(
        &self,
        h: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<naga::Handle<naga::Type>> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[h] {
            naga::Expression::ZeroValue(ty)
            | naga::Expression::Compose { ty, .. }
            | naga::Expression::Bitcast { ty, .. }
            | naga::Expression::SubgroupOperationResult { ty }
            | naga::Expression::AtomicResult { ty, .. } => Some(ty),
            naga::Expression::Constant(c) => Some(self.module.constants[c].ty),
            naga::Expression::Override(o) => Some(self.module.overrides[o].ty),
            naga::Expression::FunctionArgument(idx) => {
                self.naga_fn.arguments.get(idx as usize).map(|a| a.ty)
            }
            naga::Expression::CallResult(fn_h) => {
                self.module.functions[fn_h].result.as_ref().map(|r| r.ty)
            }
            naga::Expression::Load { pointer } => self.ptr_pointee_naga_type(pointer, depth + 1),
            naga::Expression::Select { accept, .. } => self.expr_naga_type(accept, depth + 1),
            naga::Expression::Access { base, .. } => {
                let bty = self.expr_naga_type(base, depth + 1)?;
                match self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(elem),
                    _ => None,
                }
            }
            naga::Expression::AccessIndex { base, index } => {
                let bty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[bty].inner {
                    naga::TypeInner::Array { base: elem, .. } => Some(*elem),
                    naga::TypeInner::Struct { members, .. } => {
                        members.get(index as usize).map(|m| m.ty)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(crate) fn expr_scalar_shape(
        &self,
        h: naga::Handle<naga::Expression>,
        depth: u32,
    ) -> Option<(Option<naga::VectorSize>, naga::Scalar)> {
        if depth > 32 {
            return None;
        }
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(lit) => match lit {
                naga::Literal::Bool(_) => Some((None, naga::Scalar::BOOL)),
                naga::Literal::U32(_) => Some((None, naga::Scalar::U32)),
                naga::Literal::I32(_) => Some((None, naga::Scalar::I32)),
                naga::Literal::F32(_) => Some((None, naga::Scalar::F32)),
                naga::Literal::F64(_) => Some((None, naga::Scalar::F64)),
                naga::Literal::F16(_) => Some((None, naga::Scalar::F16)),
                naga::Literal::I64(_) => Some((None, naga::Scalar::I64)),
                naga::Literal::U64(_) => Some((None, naga::Scalar::U64)),
                naga::Literal::I16(_) => Some((
                    None,
                    naga::Scalar {
                        kind: naga::ScalarKind::Sint,
                        width: 2,
                    },
                )),
                naga::Literal::U16(_) => Some((
                    None,
                    naga::Scalar {
                        kind: naga::ScalarKind::Uint,
                        width: 2,
                    },
                )),
                naga::Literal::AbstractInt(_) | naga::Literal::AbstractFloat(_) => None,
            },
            naga::Expression::ZeroValue(ty)
            | naga::Expression::Compose { ty, .. }
            | naga::Expression::SubgroupOperationResult { ty }
            | naga::Expression::AtomicResult { ty, .. } => self.naga_type_scalar_shape(ty),
            naga::Expression::Constant(c) => {
                self.naga_type_scalar_shape(self.module.constants[c].ty)
            }
            naga::Expression::Override(o) => {
                self.naga_type_scalar_shape(self.module.overrides[o].ty)
            }
            naga::Expression::FunctionArgument(idx) => {
                let arg = self.naga_fn.arguments.get(idx as usize)?;
                self.naga_type_scalar_shape(arg.ty)
            }
            naga::Expression::CallResult(fn_h) => {
                let res = self.module.functions[fn_h].result.as_ref()?;
                self.naga_type_scalar_shape(res.ty)
            }
            naga::Expression::Splat { size, value } => {
                let (_, scalar) = self.expr_scalar_shape(value, depth + 1)?;
                Some((Some(size), scalar))
            }
            naga::Expression::Swizzle { size, vector, .. } => {
                let (_, scalar) = self.expr_scalar_shape(vector, depth + 1)?;
                Some((Some(size), scalar))
            }
            naga::Expression::Binary { op, left, .. } => {
                let (vsize, scalar) = self.expr_scalar_shape(left, depth + 1)?;
                match op {
                    naga::BinaryOperator::Equal
                    | naga::BinaryOperator::NotEqual
                    | naga::BinaryOperator::Less
                    | naga::BinaryOperator::LessEqual
                    | naga::BinaryOperator::Greater
                    | naga::BinaryOperator::GreaterEqual
                    | naga::BinaryOperator::LogicalAnd
                    | naga::BinaryOperator::LogicalOr => Some((vsize, naga::Scalar::BOOL)),
                    _ => Some((vsize, scalar)),
                }
            }
            naga::Expression::Unary { op, expr } => {
                let (vsize, scalar) = self.expr_scalar_shape(expr, depth + 1)?;
                match op {
                    naga::UnaryOperator::LogicalNot => Some((vsize, naga::Scalar::BOOL)),
                    _ => Some((vsize, scalar)),
                }
            }
            naga::Expression::Relational { fun, argument } => match fun {
                naga::RelationalFunction::All | naga::RelationalFunction::Any => {
                    Some((None, naga::Scalar::BOOL))
                }
                naga::RelationalFunction::IsNan | naga::RelationalFunction::IsInf => {
                    let (vsize, _) = self.expr_scalar_shape(argument, depth + 1)?;
                    Some((vsize, naga::Scalar::BOOL))
                }
            },
            naga::Expression::Select { accept, .. } => self.expr_scalar_shape(accept, depth + 1),
            naga::Expression::As { expr, target } => {
                let (vsize, _) = self.expr_scalar_shape(expr, depth + 1)?;
                Some((vsize, target))
            }
            naga::Expression::Bitcast { ty, .. } => self.naga_type_scalar_shape(ty),
            naga::Expression::ImageSample {
                image, depth_ref, ..
            } => {
                if depth_ref.is_some() {
                    return Some((None, naga::Scalar::F32));
                }
                let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                match self.module.types[ty].inner {
                    naga::TypeInner::Image { class, .. } => match class {
                        naga::ImageClass::Depth { .. } => Some((None, naga::Scalar::F32)),
                        naga::ImageClass::Sampled { kind, .. } => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar { kind, width: 4 }))
                        }
                        naga::ImageClass::Storage { format, .. } => {
                            Some((Some(naga::VectorSize::Quad), format.into()))
                        }
                        naga::ImageClass::External => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                        }
                    },
                    _ => None,
                }
            }
            naga::Expression::ImageLoad { image, .. } => {
                let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                match self.module.types[ty].inner {
                    naga::TypeInner::Image { class, .. } => match class {
                        naga::ImageClass::Depth { .. } => Some((None, naga::Scalar::F32)),
                        naga::ImageClass::Sampled { kind, .. } => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar { kind, width: 4 }))
                        }
                        naga::ImageClass::Storage { format, .. } => {
                            Some((Some(naga::VectorSize::Quad), format.into()))
                        }
                        naga::ImageClass::External => {
                            Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                        }
                    },
                    _ => None,
                }
            }
            naga::Expression::Load { pointer } => {
                let ty = self.ptr_pointee_naga_type(pointer, depth + 1)?;
                self.naga_type_scalar_shape(ty)
            }
            naga::Expression::AccessIndex { base, index } => {
                if let Some((Some(_), scalar)) = self.expr_scalar_shape(base, depth + 1) {
                    return Some((None, scalar));
                }
                let ty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[ty].inner {
                    naga::TypeInner::Vector { scalar, .. } => Some((None, *scalar)),
                    naga::TypeInner::Array { base: elem, .. } => {
                        self.naga_type_scalar_shape(*elem)
                    }
                    naga::TypeInner::Struct { members, .. } => {
                        let m = members.get(index as usize)?;
                        self.naga_type_scalar_shape(m.ty)
                    }
                    _ => None,
                }
            }
            naga::Expression::Access { base, .. } => {
                if let Some((Some(_), scalar)) = self.expr_scalar_shape(base, depth + 1) {
                    return Some((None, scalar));
                }
                let ty = self.expr_naga_type(base, depth + 1)?;
                match &self.module.types[ty].inner {
                    naga::TypeInner::Vector { scalar, .. } => Some((None, *scalar)),
                    naga::TypeInner::Array { base: elem, .. } => {
                        self.naga_type_scalar_shape(*elem)
                    }
                    _ => None,
                }
            }
            naga::Expression::Derivative { expr, .. } => self.expr_scalar_shape(expr, depth + 1),
            naga::Expression::ImageQuery { image, query } => match query {
                naga::ImageQuery::NumLevels
                | naga::ImageQuery::NumLayers
                | naga::ImageQuery::NumSamples => Some((None, naga::Scalar::U32)),
                naga::ImageQuery::Size { .. } => {
                    let ty = self.ptr_pointee_naga_type(image, depth + 1)?;
                    match self.module.types[ty].inner {
                        naga::TypeInner::Image { dim, .. } => match dim {
                            naga::ImageDimension::D1 => Some((None, naga::Scalar::U32)),
                            naga::ImageDimension::D2 | naga::ImageDimension::Cube => {
                                Some((Some(naga::VectorSize::Bi), naga::Scalar::U32))
                            }
                            naga::ImageDimension::D3 => {
                                Some((Some(naga::VectorSize::Tri), naga::Scalar::U32))
                            }
                        },
                        _ => None,
                    }
                }
            },
            naga::Expression::SubgroupBallotResult => {
                Some((Some(naga::VectorSize::Quad), naga::Scalar::U32))
            }
            naga::Expression::Math { fun, arg, .. } => match fun {
                naga::MathFunction::Dot => {
                    let (_, scalar) = self.expr_scalar_shape(arg, depth + 1)?;
                    Some((None, scalar))
                }
                naga::MathFunction::Pack4x8snorm
                | naga::MathFunction::Pack4x8unorm
                | naga::MathFunction::Pack2x16snorm
                | naga::MathFunction::Pack2x16unorm
                | naga::MathFunction::Pack2x16float
                | naga::MathFunction::Pack4xI8
                | naga::MathFunction::Pack4xU8 => Some((None, naga::Scalar::U32)),
                naga::MathFunction::Unpack4x8snorm | naga::MathFunction::Unpack4x8unorm => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::F32))
                }
                naga::MathFunction::Unpack2x16snorm
                | naga::MathFunction::Unpack2x16unorm
                | naga::MathFunction::Unpack2x16float => {
                    Some((Some(naga::VectorSize::Bi), naga::Scalar::F32))
                }
                naga::MathFunction::Unpack4xI8 => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::I32))
                }
                naga::MathFunction::Unpack4xU8 => {
                    Some((Some(naga::VectorSize::Quad), naga::Scalar::U32))
                }
                _ => self.expr_scalar_shape(arg, depth + 1),
            },
            _ => None,
        }
    }

    /// Coerce a Naga scalar or vector expression to `bool` / `vecN<bool>` if not already boolean.
    pub(crate) fn coerce_to_bool_like(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let Some((vsize, scalar)) = self.expr_scalar_shape(expr, 0) else {
            return expr;
        };
        if scalar.kind == naga::ScalarKind::Bool {
            return expr;
        }
        let zero_lit = match (scalar.kind, scalar.width) {
            (naga::ScalarKind::Uint, 8) => naga::Literal::U64(0),
            (naga::ScalarKind::Sint, 8) => naga::Literal::I64(0),
            (naga::ScalarKind::Uint, _) => naga::Literal::U32(0),
            (naga::ScalarKind::Sint, _) => naga::Literal::I32(0),
            (naga::ScalarKind::Float, 2) => naga::Literal::F16(half::f16::ZERO),
            (naga::ScalarKind::Float, _) => naga::Literal::F32(0.0),
            _ => return expr,
        };
        let z_scalar = self.add_pre_emit(naga::Expression::Literal(zero_lit));
        let zero = if let Some(size) = vsize {
            self.emit_expr(
                out,
                naga::Expression::Splat {
                    size,
                    value: z_scalar,
                },
            )
        } else {
            z_scalar
        };
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::NotEqual,
                left: expr,
                right: zero,
            },
        )
    }

    /// Coerce a Naga expression to scalar `bool` (suitable for `Statement::If` / `BreakIf`).
    pub(super) fn coerce_to_bool_scalar(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let b = self.coerce_to_bool_like(expr, out);
        if let Some((Some(_), _)) = self.expr_scalar_shape(b, 0) {
            self.emit_expr(
                out,
                naga::Expression::Relational {
                    fun: naga::RelationalFunction::Any,
                    argument: b,
                },
            )
        } else {
            b
        }
    }

    pub(crate) fn eval_bool(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let v = self.eval_value(val_id, out)?;
        if let Some((vsize, scalar)) = self.expr_scalar_shape(v, 0) {
            if vsize.is_none() && scalar.kind == naga::ScalarKind::Bool {
                return Ok(v);
            }
            return Ok(self.coerce_to_bool_scalar(v, out));
        }
        let ty = self.air.resolve_value(self.func, val_id)?.ty;
        if matches!(self.air.get_type(ty)?, AirType::Int(1)) {
            Ok(v)
        } else {
            let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: v,
                    right: z,
                },
            ))
        }
    }

    pub(crate) fn eval_value(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.eval_value_inner(val_id, out, 0)
    }

    pub(super) fn eval_value_inner(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "constant evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        // 1. Check lexical scopes (preserves uniformity for entry-loaded read-only values!).
        for scope in self.scope_stack.iter().rev() {
            if let Some(&h) = scope.get(&val_id) {
                return Ok(h);
            }
        }
        // 2. Check spill variable (for PHIs or cross-block values outside enclosing lexical scope).
        if let Some(&lv) = self.spill_vars.get(&val_id) {
            if !self.in_state_machine && self.active_pred.is_none() {
                if let Some(&lit) = self.const_spill_vals.get(&lv) {
                    return Ok(self.add_pre_emit(naga::Expression::Literal(lit)));
                }
            }
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
            return Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }));
        }
        // 3. Evaluate module or function constant.
        let air_val = self.air.resolve_value(self.func, val_id)?.clone();
        match air_val.kind {
            AirValueKind::Const(c) => self.eval_const_inner(&c, air_val.ty, out, depth + 1),
            _ => Err(AirError::Lower(format!(
                "SSA value {val_id} used before definition or out of scope"
            ))),
        }
    }

    pub(super) fn splat_const_scalar(
        &mut self,
        vec_ty_id: TypeId,
        scalar: naga::Handle<naga::Expression>,
        len: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let Ok(vs) = to_vec_size(len) {
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: scalar,
                },
            ))
        } else {
            let nty = self.lower_value_type(vec_ty_id)?;
            let comps = vec![scalar; len as usize];
            Ok(self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: nty,
                    components: comps,
                },
            ))
        }
    }

    pub(super) fn eval_const_inner(
        &mut self,
        c: &AirConst,
        ty_id: TypeId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "constant evaluation recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        match c {
            AirConst::Null | AirConst::Undef | AirConst::Poison => {
                let nty = self.lower_value_type(ty_id)?;
                Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)))
            }
            AirConst::Int(n) => {
                let (scalar_ty, vec_len) = match self.air.get_type(ty_id)? {
                    AirType::Vector { elem, len } => (*elem, Some(*len)),
                    _ => (ty_id, None),
                };
                let scalar = match self.air.get_type(scalar_ty)? {
                    AirType::Int(1) => self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool((*n & 1) != 0),
                    )),
                    AirType::Int(64) if self.use_native_i64() => {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(*n)))
                    }
                    AirType::Int(bits) if *bits > 1 && *bits < 32 => {
                        let mask = (1u64 << *bits) - 1;
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            (*n & mask) as u32,
                        )))
                    }
                    _ => self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *n as u32,
                    ))),
                };
                if let Some(len) = vec_len {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float16(bits) => {
                let scalar = if self.use_native_f16() {
                    self.emit_f16_bits_lit(*bits, out)
                } else {
                    let f = f16_bits_to_f32(*bits);
                    self.emit_f32_lit(f, out)
                };
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::BFloat16(bits) => {
                let f = f32::from_bits((*bits as u32) << 16);
                let scalar = self.emit_f32_lit(f, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float32(f) => {
                let scalar = self.emit_f32_lit(*f, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Float64(f) => {
                let scalar = self.emit_f32_lit(*f as f32, out);
                if let AirType::Vector { len, .. } = self.air.get_type(ty_id)?.clone() {
                    self.splat_const_scalar(ty_id, scalar, len, out)
                } else {
                    Ok(scalar)
                }
            }
            AirConst::Data(items) => {
                let (elem_ty, raw_count) = match self.air.get_type(ty_id)? {
                    AirType::Vector { elem, len } => (*elem, *len as usize),
                    AirType::Array { elem, len } => {
                        let count = usize::try_from(*len).map_err(|_| {
                            AirError::Lower("constant array length overflow".to_string())
                        })?;
                        (*elem, count)
                    }
                    _ => {
                        let nty = self.lower_value_type(ty_id)?;
                        return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                    }
                };
                let count = if self.is_simdgroup_mat_type(ty_id) {
                    2
                } else {
                    raw_count
                };
                if count > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "constant aggregate element count {count} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if count == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let elem_air = self.air.get_type(elem_ty)?.clone();
                let mut comps = Vec::with_capacity(count);
                for i in 0..count {
                    let raw = items.get(i).copied().unwrap_or(0);
                    let e = match elem_air {
                        AirType::Float => self.emit_f32_lit(f32::from_bits(raw as u32), out),
                        AirType::Half if self.use_native_f16() => {
                            self.emit_f16_bits_lit(raw as u16, out)
                        }
                        AirType::Half => self.emit_f32_lit(f16_bits_to_f32(raw as u16), out),
                        AirType::BFloat => self.emit_f32_lit(f32::from_bits((raw as u32) << 16), out),
                        AirType::Double => self.emit_f32_lit(f64::from_bits(raw) as f32, out),
                        AirType::Int(1) => self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::Bool((raw & 1) != 0),
                        )),
                        AirType::Int(64) if self.use_native_i64() => {
                            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(raw)))
                        }
                        AirType::Int(bits) if bits > 1 && bits < 32 => {
                            let mask = (1u64 << bits) - 1;
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                                (raw & mask) as u32,
                            )))
                        }
                        _ => self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            raw as u32,
                        ))),
                    };
                    comps.push(e);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirConst::Aggregate(items) => {
                let eff_items = if self.is_simdgroup_mat_type(ty_id) {
                    &items[..items.len().min(2)]
                } else {
                    items.as_slice()
                };
                if eff_items.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "constant aggregate item count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        eff_items.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if eff_items.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let mut comps = Vec::with_capacity(eff_items.len());
                for &item_id in eff_items {
                    comps.push(self.eval_value_inner(item_id, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirConst::ConstBinOp { op, lhs, rhs } => {
                let l = self.eval_value_inner(*lhs, out, depth + 1)?;
                let r = self.eval_value_inner(*rhs, out, depth + 1)?;
                self.emit_binop(*op, ty_id, l, r, out)
            }
            AirConst::ConstCast { op, val } => {
                let src_ty = self.air.resolve_value(self.func, *val)?.ty;
                let src = self.eval_value_inner(*val, out, depth + 1)?;
                match op {
                    CastOp::BitCast => self.emit_value_bitcast(src, src_ty, ty_id, out),
                    CastOp::Trunc => {
                        let src_is_native_i64 =
                            self.use_native_i64() && self.int_elem_bits(src_ty) == Some(64);
                        if self.int_elem_bits(ty_id) == Some(1) {
                            let one = self.splat_int_like(src_ty, 1, out)?;
                            let zero = self.splat_int_like(src_ty, 0, out)?;
                            let masked = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: src,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: masked,
                                    right: zero,
                                },
                            ))
                        } else if src_is_native_i64 && self.int_elem_bits(ty_id) != Some(64) {
                            let u32_v = self.emit_expr(
                                out,
                                naga::Expression::As {
                                    expr: src,
                                    target: naga::Scalar::U32,
                                },
                            );
                            self.mask_narrow_uint(u32_v, ty_id, out)
                        } else {
                            self.mask_narrow_uint(src, ty_id, out)
                        }
                    }
                    CastOp::ZExt => {
                        let dst_is_native_i64 =
                            self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64);
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let one = self.splat_int_like(ty_id, 1, out)?;
                            let zero = self.splat_int_like(ty_id, 0, out)?;
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
                                    accept: one,
                                    reject: zero,
                                },
                            ))
                        } else {
                            let m = self.mask_narrow_uint(src, src_ty, out)?;
                            if dst_is_native_i64 && self.int_elem_bits(src_ty) != Some(64) {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                Ok(self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: m,
                                        target: naga::Scalar::U64,
                                    },
                                ))
                            } else {
                                Ok(m)
                            }
                        }
                    }
                    CastOp::SExt => {
                        let dst_is_native_i64 =
                            self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64);
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let neg1 = self.splat_int_like(ty_id, u64::MAX, out)?;
                            let zero = self.splat_int_like(ty_id, 0, out)?;
                            let v = self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
                                    accept: neg1,
                                    reject: zero,
                                },
                            );
                            self.mask_narrow_uint(v, ty_id, out)
                        } else {
                            let s = self.as_signed(src, src_ty, out)?;
                            if dst_is_native_i64 && self.int_elem_bits(src_ty) != Some(64) {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                let s64 = self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: s,
                                        target: naga::Scalar::I64,
                                    },
                                );
                                Ok(self.bitcast_kind(s64, naga::ScalarKind::Uint, out))
                            } else {
                                let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                                self.mask_narrow_uint(u, ty_id, out)
                            }
                        }
                    }
                    CastOp::FpToUi => {
                        let dst_is_native_i64 =
                            self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64);
                        let target = if dst_is_native_i64 {
                            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                            naga::Scalar::U64
                        } else {
                            naga::Scalar::U32
                        };
                        let u = self.emit_expr(out, naga::Expression::As { expr: src, target });
                        if self.int_elem_bits(ty_id) == Some(1) {
                            let one = self.splat_u32_like(ty_id, 1, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            let bit = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: u,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: bit,
                                    right: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(u, ty_id, out)
                        }
                    }
                    CastOp::FpToSi => {
                        let dst_is_native_i64 =
                            self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64);
                        let target = if dst_is_native_i64 {
                            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                            naga::Scalar::I64
                        } else {
                            naga::Scalar::I32
                        };
                        let s = self.emit_expr(out, naga::Expression::As { expr: src, target });
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        if self.int_elem_bits(ty_id) == Some(1) {
                            let one = self.splat_u32_like(ty_id, 1, out)?;
                            let zero = self.splat_u32_like(ty_id, 0, out)?;
                            let bit = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::And,
                                    left: u,
                                    right: one,
                                },
                            );
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::NotEqual,
                                    left: bit,
                                    right: zero,
                                },
                            ))
                        } else {
                            self.mask_narrow_uint(u, ty_id, out)
                        }
                    }
                    CastOp::UiToFp => {
                        let target = self.float_scalar_for_air_ty(ty_id);
                        let u = if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let one = self.splat_u32_like(src_ty, 1, out)?;
                            let zero = self.splat_u32_like(src_ty, 0, out)?;
                            self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
                                    accept: one,
                                    reject: zero,
                                },
                            )
                        } else {
                            self.mask_narrow_uint(src, src_ty, out)?
                        };
                        Ok(self.emit_expr(out, naga::Expression::As { expr: u, target }))
                    }
                    CastOp::SiToFp => {
                        let target = self.float_scalar_for_air_ty(ty_id);
                        if self.int_elem_bits(src_ty) == Some(1) {
                            let cond = self.coerce_to_bool_like(src, out);
                            let neg1 = self.splat_float_like(ty_id, -1.0, out)?;
                            let zero = self.splat_float_like(ty_id, 0.0, out)?;
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: cond,
                                    accept: neg1,
                                    reject: zero,
                                },
                            ))
                        } else {
                            let s = self.as_signed(src, src_ty, out)?;
                            Ok(self.emit_expr(out, naga::Expression::As { expr: s, target }))
                        }
                    }
                    CastOp::FpExt | CastOp::FpTrunc => {
                        let src_s = self.float_scalar_for_air_ty(src_ty);
                        let dst_s = self.float_scalar_for_air_ty(ty_id);
                        if src_s != dst_s {
                            Ok(self.emit_expr(
                                out,
                                naga::Expression::As {
                                    expr: src,
                                    target: dst_s,
                                },
                            ))
                        } else {
                            Ok(src)
                        }
                    }
                    CastOp::PtrToInt | CastOp::IntToPtr | CastOp::AddrSpaceCast => Ok(src),
                }
            }
            AirConst::ConstGep { .. } => Err(AirError::Lower(
                "pointer constant GEP used where value expected".to_string(),
            )),
        }
    }

    /// Emit an `f32` literal safely: WebGPU WGSL forbids both non-finite `f32` literals AND
    /// const-evaluated `bitcast<f32>(0xff800000u)` in Dawn/Tint, so non-finite values are
    /// materialized through a runtime function-scope local variable before `bitcast<f32>`.
    pub(super) fn emit_f32_lit(&mut self, f: f32, out: &mut naga::Block) -> naga::Handle<naga::Expression> {
        if f.is_finite() {
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(f)))
        } else {
            let tmp_var = match self.nonfinite_tmp_var {
                Some(lv) => lv,
                None => {
                    let lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some("_air_nf_bits".to_string()),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.nonfinite_tmp_var = Some(lv);
                    lv
                }
            };
            let bits = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                f.to_bits(),
            )));
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp_var));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: bits,
                },
                naga::Span::UNDEFINED,
            );
            let runtime_bits = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
            self.bitcast_kind(runtime_bits, naga::ScalarKind::Float, out)
        }
    }

    /// Emit a native `f16` literal from an IEEE-754 binary16 bit pattern.
    /// Non-finite values are converted from runtime `f32` bits so validator checks stay satisfied.
    pub(super) fn emit_f16_bits_lit(
        &mut self,
        bits: u16,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
        let h = half::f16::from_bits(bits);
        if h.is_finite() {
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F16(h)))
        } else {
            let f32_e = self.emit_f32_lit(f16_bits_to_f32(bits), out);
            self.emit_expr(
                out,
                naga::Expression::As {
                    expr: f32_e,
                    target: naga::Scalar::F16,
                },
            )
        }
    }

    pub(super) fn emit_f16_lit(
        &mut self,
        f: f32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        self.emit_f16_bits_lit(half::f16::from_f32(f).to_bits(), out)
    }

    pub(crate) fn is_half_scalar_or_vec(&self, ty_id: TypeId) -> bool {
        match self.air.get_type(ty_id) {
            Ok(AirType::Half) => true,
            Ok(AirType::Vector { elem, len }) => {
                !(self.has_simdgroup_matrix && *len == 64)
                    && matches!(self.air.get_type(*elem), Ok(AirType::Half))
            }
            _ => false,
        }
    }

    pub(super) fn float_scalar_for_air_ty(&mut self, ty_id: TypeId) -> naga::Scalar {
        if self.use_native_f16() && self.is_half_scalar_or_vec(ty_id) {
            self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
            naga::Scalar::F16
        } else {
            naga::Scalar::F32
        }
    }

    pub(super) fn splat_float_like(
        &mut self,
        ty_id: TypeId,
        val: f32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = if self.use_native_f16() && self.is_half_scalar_or_vec(ty_id) {
            self.emit_f16_lit(val, out)
        } else {
            self.emit_f32_lit(val, out)
        };
        if let AirType::Vector { len, .. } = self.air.get_type(ty_id)? {
            let vs = to_vec_size(*len)?;
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: lit,
                },
            ))
        } else {
            Ok(lit)
        }
    }

    pub(super) fn splat_int_like(
        &mut self,
        ty_id: TypeId,
        val: u64,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = if self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64) {
            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(val)))
        } else {
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(val as u32)))
        };
        if let AirType::Vector { len, .. } = self.air.get_type(ty_id)? {
            let vs = to_vec_size(*len)?;
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: lit,
                },
            ))
        } else {
            Ok(lit)
        }
    }

    /// Evaluate an integer index operand as a `u32` expression, narrowing native `u64`
    /// indices to `u32` for buffer offsets, vector indices, and switch selectors.
    pub(crate) fn eval_u32_index(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let raw = self.eval_value(val_id, out)?;
        Ok(self.narrow_expr_to_u32(raw, out))
    }

    pub(crate) fn narrow_expr_to_u32(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match self.expr_scalar_shape(expr, 0) {
            Some((None, s)) if s.kind == naga::ScalarKind::Uint && s.width == 8 => self.emit_expr(
                out,
                naga::Expression::As {
                    expr,
                    target: naga::Scalar::U32,
                },
            ),
            Some((None, s)) if s.kind == naga::ScalarKind::Sint && s.width == 8 => {
                let u64_e = self.bitcast_kind(expr, naga::ScalarKind::Uint, out);
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: u64_e,
                        target: naga::Scalar::U32,
                    },
                )
            }
            _ => expr,
        }
    }

    /// Widen a native `f16` / `vecN<f16>` expression to `f32` / `vecN<f32>` if needed.
    pub(crate) fn ensure_f32_expr(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if matches!(
            self.expr_scalar_shape(expr, 0),
            Some((_, naga::Scalar::F16))
        ) {
            self.emit_expr(
                out,
                naga::Expression::As {
                    expr,
                    target: naga::Scalar::F32,
                },
            )
        } else {
            expr
        }
    }

    /// Narrow an `f32` / `vecN<f32>` expression to `f16` / `vecN<f16>` if `ty_id` is native `Half`.
    pub(crate) fn adapt_f32_to_air_float(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if self.use_native_f16()
            && self.is_half_scalar_or_vec(ty_id)
            && matches!(self.expr_scalar_shape(expr, 0), Some((_, naga::Scalar::F32)))
        {
            self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
            self.emit_expr(
                out,
                naga::Expression::As {
                    expr,
                    target: naga::Scalar::F16,
                },
            )
        } else {
            expr
        }
    }

    // -----------------------------------------------------------------------
    // Type & signedness helpers
    // -----------------------------------------------------------------------

    pub(super) fn switch_case_mask(&self, cond_ty: TypeId) -> u32 {
        match self.int_elem_bits(cond_ty) {
            Some(bits) if bits > 0 && bits < 32 => (1u32 << bits) - 1,
            _ => u32::MAX,
        }
    }

    pub(super) fn normalize_switch_selector(
        &mut self,
        raw: naga::Handle<naga::Expression>,
        cond_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if matches!(self.air.get_type(cond_ty)?, AirType::Int(1)) {
            let cond = self.coerce_to_bool_scalar(raw, out);
            let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            Ok(self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: cond,
                    accept: one,
                    reject: zero,
                },
            ))
        } else if matches!(self.air.get_type(cond_ty)?, AirType::Int(64)) {
            Err(AirError::Lower(
                "64-bit switch selector must use full-width 64-bit lowering".to_string(),
            ))
        } else {
            self.mask_narrow_uint(raw, cond_ty, out)
        }
    }

    pub(super) fn eval_switch_selector_i64(
        &mut self,
        cond_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<SwitchSelector64, AirError> {
        if self.use_native_i64() {
            let raw = self.eval_value(cond_val, out)?;
            let sel = if matches!(self.expr_scalar_shape(raw, 0), Some((None, naga::Scalar::I64))) {
                self.bitcast_kind(raw, naga::ScalarKind::Uint, out)
            } else {
                raw
            };
            Ok(SwitchSelector64::Native(sel))
        } else {
            let raw_lo = self.eval_value(cond_val, out)?;
            let lo = if matches!(
                self.expr_scalar_shape(raw_lo, 0),
                Some((None, naga::Scalar::I32))
            ) {
                self.bitcast_kind(raw_lo, naga::ScalarKind::Uint, out)
            } else {
                raw_lo
            };
            let hi = match self.eval_i64_hi_opt(cond_val, out)? {
                Some(h) => {
                    if matches!(self.expr_scalar_shape(h, 0), Some((None, naga::Scalar::I32))) {
                        self.bitcast_kind(h, naga::ScalarKind::Uint, out)
                    } else {
                        h
                    }
                }
                None if self.is_i64_provably_zero_hi(cond_val) => {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                }
                None => {
                    let ls = self.bitcast_kind(lo, naga::ScalarKind::Sint, out);
                    self.emit_i32_sign_word(ls, out)
                }
            };
            Ok(SwitchSelector64::Split { lo, hi })
        }
    }

    pub(super) fn try_eval_const_switch_selector_i64(&self, sel: SwitchSelector64) -> Option<u64> {
        match sel {
            SwitchSelector64::Native(h) => self.try_eval_const_u64_expr(h),
            SwitchSelector64::Split { lo, hi } => {
                let clo = self.try_eval_const_u32_expr(lo)?;
                let chi = self.try_eval_const_u32_expr(hi)?;
                Some((u64::from(chi) << 32) | u64::from(clo))
            }
        }
    }

    pub(super) fn emit_switch_eq_i64(
        &mut self,
        sel: SwitchSelector64,
        val: u64,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match sel {
            SwitchSelector64::Native(u64_expr) => {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                let lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(val)));
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: u64_expr,
                        right: lit,
                    },
                ))
            }
            SwitchSelector64::Split { lo, hi } => {
                let lit_lo = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    val as u32,
                )));
                let lit_hi = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    (val >> 32) as u32,
                )));
                self.emit_i64_cmp(CmpPred::IEq, lo, hi, lit_lo, lit_hi, out)
            }
        }
    }

    pub(super) fn emit_i64_switch_arm_selector(
        &mut self,
        sel: SwitchSelector64,
        arm_vals: &[Vec<u64>],
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let mut arm_id = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            arm_vals.len() as u32,
        )));
        for (idx, vals) in arm_vals.iter().enumerate().rev() {
            if vals.is_empty() {
                continue;
            }
            let mut cond = self.emit_switch_eq_i64(sel, vals[0], out)?;
            for &v in &vals[1..] {
                let eq = self.emit_switch_eq_i64(sel, v, out)?;
                cond = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::LogicalOr,
                        left: cond,
                        right: eq,
                    },
                );
            }
            let idx_lit =
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(idx as u32)));
            arm_id = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: cond,
                    accept: idx_lit,
                    reject: arm_id,
                },
            );
        }
        Ok(arm_id)
    }

    pub(super) fn signed_naga_type_like(
        &mut self,
        ty_id: TypeId,
    ) -> Result<naga::Handle<naga::Type>, AirError> {
        let scalar = if self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64) {
            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
            naga::Scalar::I64
        } else {
            naga::Scalar::I32
        };
        match self.air.get_type(ty_id)? {
            AirType::Vector { len, .. } => {
                let vs = to_vec_size(*len)?;
                Ok(add_type(
                    &mut self.module,
                    naga::TypeInner::Vector { size: vs, scalar },
                    None,
                ))
            }
            _ => Ok(add_type(
                &mut self.module,
                naga::TypeInner::Scalar(scalar),
                None,
            )),
        }
    }

    pub(crate) fn lower_value_type(&mut self, ty_id: TypeId) -> Result<naga::Handle<naga::Type>, AirError> {
        let mut visiting = BTreeSet::new();
        self.lower_value_type_inner(ty_id, 0, &mut visiting)
    }

    pub(super) fn lower_value_type_inner(
        &mut self,
        ty_id: TypeId,
        depth: u32,
        visiting: &mut BTreeSet<TypeId>,
    ) -> Result<naga::Handle<naga::Type>, AirError> {
        if let Some(&h) = self.type_cache.get(&ty_id) {
            return Ok(h);
        }
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "type lowering recursion depth limit exceeded".to_string(),
            ));
        }
        if !visiting.insert(ty_id) {
            return Err(AirError::Lower(format!(
                "cyclic type definition at type id {ty_id}"
            )));
        }
        let res = (|| -> Result<naga::Handle<naga::Type>, AirError> {
            let h = match self.air.get_type(ty_id)?.clone() {
                AirType::Int(1) => self.ty_bool,
                AirType::Int(64) if self.use_native_i64() => self.ensure_ty_u64(),
                AirType::Int(_) => self.ty_u32,
                AirType::Half if self.use_native_f16() => self.ensure_ty_f16(),
                AirType::Half | AirType::Float | AirType::Double | AirType::BFloat => self.ty_f32,
                AirType::Vector { elem, len } => {
                    if self.has_simdgroup_matrix
                        && len == 64
                        && matches!(
                            self.air.get_type(elem),
                            Ok(AirType::Float | AirType::Half | AirType::BFloat)
                        )
                    {
                        return Ok(self.ty_vec2_f32);
                    }
                    if len > 64 {
                        return Err(AirError::Lower(format!(
                            "vector length {len} exceeds maximum 64"
                        )));
                    }
                    let scalar = self.lower_scalar(elem)?;
                    if scalar == naga::Scalar::U64 {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    } else if scalar == naga::Scalar::F16 {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_FLOAT16;
                    }
                    if let Ok(vs) = to_vec_size(len) {
                        add_type(
                            &mut self.module,
                            naga::TypeInner::Vector { size: vs, scalar },
                            None,
                        )
                    } else {
                        // Wide vector (> 4 lanes): lower as fixed-size array.
                        let base = self.lower_value_type_inner(elem, depth + 1, visiting)?;
                        let stride = u32::from(scalar.width).max(4);
                        add_type(
                            &mut self.module,
                            naga::TypeInner::Array {
                                base,
                                size: naga::ArraySize::Constant(
                                    NonZeroU32::new(len.max(1)).expect("non-zero"),
                                ),
                                stride,
                            },
                            None,
                        )
                    }
                }
                AirType::Array { elem, len } => {
                    let base = self.lower_value_type_inner(elem, depth + 1, visiting)?;
                    let len32 = u32::try_from(len)
                        .map_err(|_| AirError::Lower("array length exceeds u32".to_string()))?;
                    if len32 > MAX_ARRAY_LEN {
                        return Err(AirError::Lower(format!(
                            "array length {len32} exceeds maximum {MAX_ARRAY_LEN}"
                        )));
                    }
                    let (esz, ealign) = self.naga_type_size_align(base);
                    let stride = esz
                        .checked_next_multiple_of(ealign.max(1))
                        .ok_or_else(|| AirError::Lower("naga array stride overflow".to_string()))?
                        .max(4);
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(len32.max(1)).expect("non-zero"),
                            ),
                            stride,
                        },
                        None,
                    )
                }
                AirType::Struct { fields, .. } => {
                    if fields.len() > 256 {
                        return Err(AirError::Lower(format!(
                            "struct field count {} exceeds maximum 256",
                            fields.len()
                        )));
                    }
                    let mut members = Vec::with_capacity(fields.len());
                    let mut offset = 0u32;
                    let mut max_align = 1u32;
                    for (i, &fty) in fields.iter().enumerate() {
                        let mty = self.lower_value_type_inner(fty, depth + 1, visiting)?;
                        let (msz, malign) = self.naga_type_size_align(mty);
                        let malign = malign.max(1);
                        max_align = max_align.max(malign);
                        offset = offset.checked_next_multiple_of(malign).ok_or_else(|| {
                            AirError::Lower("naga struct member offset overflow".to_string())
                        })?;
                        members.push(naga::StructMember {
                            name: Some(format!("f{i}")),
                            ty: mty,
                            binding: None,
                            offset,
                        });
                        offset = offset.checked_add(msz).ok_or_else(|| {
                            AirError::Lower("naga struct span overflow".to_string())
                        })?;
                    }
                    if members.is_empty() {
                        // Naga structs must have at least one member.
                        members.push(naga::StructMember {
                            name: Some("_pad".to_string()),
                            ty: self.ty_u32,
                            binding: None,
                            offset: 0,
                        });
                        offset = 4;
                        max_align = 4;
                    }
                    let span = offset
                        .checked_next_multiple_of(max_align)
                        .ok_or_else(|| AirError::Lower("naga struct span overflow".to_string()))?;
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Struct { members, span },
                        None,
                    )
                }
                AirType::Pointer { .. } => self.ty_u32,
                other => {
                    return Err(AirError::Lower(format!(
                        "cannot lower AIR type {other:?} to Naga value type"
                    )));
                }
            };
            self.type_cache.insert(ty_id, h);
            Ok(h)
        })();
        visiting.remove(&ty_id);
        res
    }

    pub(super) fn lower_scalar(&self, ty_id: TypeId) -> Result<naga::Scalar, AirError> {
        match self.air.get_type(ty_id)? {
            AirType::Int(1) => Ok(naga::Scalar::BOOL),
            AirType::Int(64) if self.use_native_i64() => Ok(naga::Scalar::U64),
            AirType::Int(_) => Ok(naga::Scalar::U32),
            AirType::Half if self.use_native_f16() => Ok(naga::Scalar::F16),
            AirType::Half | AirType::Float | AirType::Double | AirType::BFloat => {
                Ok(naga::Scalar::F32)
            }
            other => Err(AirError::Lower(format!(
                "expected scalar type, got {other:?}"
            ))),
        }
    }

    pub(crate) fn naga_type_size_align(&mut self, ty: naga::Handle<naga::Type>) -> (u32, u32) {
        if let Some(&cached) = self.naga_size_cache.get(&ty) {
            return cached;
        }
        let res = match self.module.types[ty].inner.clone() {
            naga::TypeInner::Scalar(s) => {
                let w = u32::from(s.width).max(1);
                (w, w)
            }
            naga::TypeInner::Vector { size, scalar } => {
                let w = u32::from(scalar.width).max(1);
                let n = u32::from(size);
                let align = (if n == 3 { 4 } else { n }) * w;
                (n * w, align)
            }
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(n),
                stride,
            } => {
                let (_, ba) = self.naga_type_size_align(base);
                (n.get().saturating_mul(stride), ba)
            }
            naga::TypeInner::Struct { span, members } => {
                let mut ma = 1u32;
                for m in &members {
                    ma = ma.max(self.naga_type_size_align(m.ty).1);
                }
                (span, ma)
            }
            _ => (4, 4),
        };
        self.naga_size_cache.insert(ty, res);
        res
    }

    pub(super) fn int_elem_bits(&self, ty_id: TypeId) -> Option<u32> {
        match self.air.get_type(ty_id).ok()? {
            AirType::Int(b) => Some(*b),
            AirType::Vector { elem, .. } => match self.air.get_type(*elem).ok()? {
                AirType::Int(b) => Some(*b),
                _ => None,
            },
            _ => None,
        }
    }

    /// Convert a low-16-bit IEEE bfloat16 pattern in a `u32` into an `f32` expression.
    pub(super) fn bf16_u16_to_f32_expr(
        &mut self,
        u16_val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: u16_val,
                right: c16,
            },
        );
        self.bitcast_kind(shifted, naga::ScalarKind::Float, out)
    }

    /// Convert an `f32` expression into a round-to-nearest-even IEEE bfloat16 pattern in `u32` (`0..=0xFFFF`).
    pub(super) fn f32_to_bf16_u16_expr(
        &mut self,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let bits = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let c_7fff =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(BF16_ROUND_BIAS)));
        let c_abs_mask =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(F32_ABS_MASK)));
        let c_inf =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(F32_EXP_MASK)));
        let c_qnan =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(BF16_QNAN_BITS)));
        let hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: bits,
                right: c16,
            },
        );
        let lsb = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: hi,
                right: c1,
            },
        );
        let bias = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_7fff,
                right: lsb,
            },
        );
        let rounded_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: bits,
                right: bias,
            },
        );
        let rounded = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: rounded_bits,
                right: c16,
            },
        );
        let abs_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: bits,
                right: c_abs_mask,
            },
        );
        let is_nan = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Greater,
                left: abs_bits,
                right: c_inf,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Select {
                condition: is_nan,
                accept: c_qnan,
                reject: rounded,
            },
        )
    }

    pub(crate) fn splat_u32_like(
        &mut self,
        ty_id: TypeId,
        val: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(val)));
        if let AirType::Vector { len, .. } = self.air.get_type(ty_id)? {
            let vs = to_vec_size(*len)?;
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: lit,
                },
            ))
        } else {
            Ok(lit)
        }
    }

    pub(crate) fn splat_bool_like(
        &mut self,
        ty_id: TypeId,
        val: bool,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(val)));
        if let AirType::Vector { len, .. } = self.air.get_type(ty_id)? {
            let vs = to_vec_size(*len)?;
            Ok(self.emit_expr(
                out,
                naga::Expression::Splat {
                    size: vs,
                    value: lit,
                },
            ))
        } else {
            Ok(lit)
        }
    }

    pub(super) fn mask_narrow_uint(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let Some(bits) = self.int_elem_bits(ty_id) else {
            return Ok(expr);
        };
        if bits == 0 || bits == 1 || bits >= 32 {
            return Ok(expr);
        }
        let mask_val = (1u32 << bits) - 1;
        let mask = self.splat_u32_like(ty_id, mask_val, out)?;
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: expr,
                right: mask,
            },
        ))
    }

    pub(super) fn mask_u32_bits(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        bits: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            (1u32 << bits) - 1,
        )));
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: expr,
                right: mask,
            },
        )
    }

    /// Reinterpret canonical `u32` / `vecN<u32>` as signed `i32` / `vecN<i32>`,
    /// sign-extending narrow integer widths (`i8`/`i16`).
    pub(super) fn as_signed(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let bits = self.int_elem_bits(ty_id).unwrap_or(32);
        if bits > 1 && bits < 32 {
            let sh = self.splat_u32_like(ty_id, 32 - bits, out)?;
            let shl = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: expr,
                    right: sh,
                },
            );
            let s = self.bitcast_kind(shl, naga::ScalarKind::Sint, out);
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftRight,
                    left: s,
                    right: sh,
                },
            ))
        } else {
            Ok(self.bitcast_kind(expr, naga::ScalarKind::Sint, out))
        }
    }

    pub(crate) fn bitcast_kind(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        kind: naga::ScalarKind,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let (vsize, width) = match self.expr_scalar_shape(expr, 0) {
            Some((vs, s)) => (vs, s.width),
            None => (None, 4),
        };
        let scalar = naga::Scalar { kind, width };
        let inner = match vsize {
            Some(size) => naga::TypeInner::Vector { size, scalar },
            None => naga::TypeInner::Scalar(scalar),
        };
        let ty = add_type(&mut self.module, inner, None);
        self.emit_expr(out, naga::Expression::Bitcast { expr, ty })
    }

    pub(super) fn load_u32_packed_bytes(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let mut acc = self.load_u8(pinfo, out)?;
        for bi in 1..4u32 {
            let bp = self.add_byte_offset(pinfo, ByteOffset::Const(i64::from(bi)), out);
            let b = self.load_u8(bp, out)?;
            let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(bi * 8)));
            let shifted = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: b,
                    right: sh,
                },
            );
            acc = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: acc,
                    right: shifted,
                },
            );
        }
        Ok(acc)
    }

    pub(crate) fn const_u32(&self, val_id: ValueId) -> Option<u32> {
        air2_lower::const_u32(self.air, self.func, val_id)
    }

    pub(super) fn const_u64(&self, val_id: ValueId) -> Option<u64> {
        air2_lower::const_u64(self.air, self.func, val_id)
    }

    pub(super) fn const_i64(&self, val_id: ValueId) -> Option<i64> {
        air2_lower::const_i64(self.air, self.func, val_id)
    }

    pub(super) fn extract_const_int_vec(
        &self,
        val_id: ValueId,
        expected_len: usize,
    ) -> Result<Vec<Option<u32>>, AirError> {
        let v = self.air.resolve_value(self.func, val_id)?;
        match &v.kind {
            AirValueKind::Const(AirConst::Null) => Ok(vec![Some(0); expected_len]),
            AirValueKind::Const(AirConst::Undef | AirConst::Poison) => Ok(vec![None; expected_len]),
            AirValueKind::Const(AirConst::Data(items)) => {
                Ok(items.iter().map(|&x| Some(x as u32)).collect())
            }
            AirValueKind::Const(AirConst::Aggregate(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for &it in items {
                    let iv = self.air.resolve_value(self.func, it)?;
                    match iv.kind {
                        AirValueKind::Const(AirConst::Int(n)) => out.push(Some(n as u32)),
                        AirValueKind::Const(AirConst::Null) => out.push(Some(0)),
                        _ => out.push(None),
                    }
                }
                Ok(out)
            }
            _ => Err(AirError::Lower(
                "shufflevector mask must be a constant vector".to_string(),
            )),
        }
    }

    pub(crate) fn callee_name(&self, val_id: ValueId) -> Option<&str> {
        air2_lower::callee_name(self.air, self.func, val_id)
    }

    // -----------------------------------------------------------------------
    // Expression arena & lexical scope management
    // -----------------------------------------------------------------------

    pub(crate) fn add_pre_emit(&mut self, expr: naga::Expression) -> naga::Handle<naga::Expression> {
        self.naga_fn
            .expressions
            .append(expr, naga::Span::UNDEFINED)
    }

    pub(super) fn try_eval_const_u32_expr(&self, h: naga::Handle<naga::Expression>) -> Option<u32> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::U32(v)) => Some(v),
            naga::Expression::Literal(naga::Literal::I32(v)) => Some(v as u32),
            naga::Expression::ZeroValue(ty)
                if matches!(
                    self.module.types[ty].inner,
                    naga::TypeInner::Scalar(naga::Scalar::U32 | naga::Scalar::I32)
                ) =>
            {
                Some(0)
            }
            _ => None,
        }
    }

    pub(super) fn try_eval_const_u64_expr(&self, h: naga::Handle<naga::Expression>) -> Option<u64> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::U64(v)) => Some(v),
            naga::Expression::Literal(naga::Literal::I64(v)) => Some(v as u64),
            naga::Expression::ZeroValue(ty)
                if matches!(
                    self.module.types[ty].inner,
                    naga::TypeInner::Scalar(naga::Scalar::U64 | naga::Scalar::I64)
                ) =>
            {
                Some(0)
            }
            _ => None,
        }
    }

    pub(super) fn try_extract_scalar_const_lit(&self, h: naga::Handle<naga::Expression>) -> Option<naga::Literal> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(lit @ (naga::Literal::U32(_) | naga::Literal::Bool(_))) => {
                Some(lit)
            }
            naga::Expression::ZeroValue(ty) if ty == self.ty_u32 => Some(naga::Literal::U32(0)),
            naga::Expression::ZeroValue(ty) if ty == self.ty_bool => {
                Some(naga::Literal::Bool(false))
            }
            _ => None,
        }
    }

    pub(super) fn try_eval_const_bool_expr(&self, h: naga::Handle<naga::Expression>) -> Option<bool> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::Bool(b)) => Some(b),
            naga::Expression::ZeroValue(ty) if ty == self.ty_bool => Some(false),
            _ => None,
        }
    }

    pub(super) fn try_eval_const_bool_or_splat(
        &self,
        h: naga::Handle<naga::Expression>,
    ) -> Option<bool> {
        match self.naga_fn.expressions[h] {
            naga::Expression::Literal(naga::Literal::Bool(b)) => Some(b),
            naga::Expression::ZeroValue(ty)
                if matches!(
                    self.module.types[ty].inner,
                    naga::TypeInner::Scalar(naga::Scalar::BOOL)
                        | naga::TypeInner::Vector {
                            scalar: naga::Scalar::BOOL,
                            ..
                        }
                ) =>
            {
                Some(false)
            }
            naga::Expression::Splat { value, .. } => self.try_eval_const_bool_expr(value),
            _ => None,
        }
    }

    pub(crate) fn emit_expr(
        &mut self,
        out: &mut naga::Block,
        expr: naga::Expression,
    ) -> naga::Handle<naga::Expression> {
        // Lightweight constant folding on scalar literals (eliminates specialized function
        // constant comparisons, redundant `4u & 31u` shift masks, and constant selects).
        match expr {
            naga::Expression::Binary { op, left, right } => {
                if let (Some(a), Some(b)) = (
                    self.try_eval_const_u32_expr(left),
                    self.try_eval_const_u32_expr(right),
                ) {
                    let is_u32_pair = matches!(
                        (&self.naga_fn.expressions[left], &self.naga_fn.expressions[right]),
                        (
                            naga::Expression::Literal(naga::Literal::U32(_))
                                | naga::Expression::ZeroValue(_),
                            naga::Expression::Literal(naga::Literal::U32(_))
                                | naga::Expression::ZeroValue(_)
                        )
                    );
                    let is_strict_u32_pair = matches!(
                        (&self.naga_fn.expressions[left], &self.naga_fn.expressions[right]),
                        (
                            naga::Expression::Literal(naga::Literal::U32(_)),
                            naga::Expression::Literal(naga::Literal::U32(_))
                        )
                    ) || (matches!(
                        self.naga_fn.expressions[left],
                        naga::Expression::Literal(naga::Literal::U32(_))
                    ) && matches!(
                        self.naga_fn.expressions[right],
                        naga::Expression::ZeroValue(ty) if ty == self.ty_u32
                    )) || (matches!(
                        self.naga_fn.expressions[left],
                        naga::Expression::ZeroValue(ty) if ty == self.ty_u32
                    ) && matches!(
                        self.naga_fn.expressions[right],
                        naga::Expression::Literal(naga::Literal::U32(_))
                    ));
                    if is_u32_pair {
                        match op {
                            naga::BinaryOperator::And => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a & b),
                                ));
                            }
                            naga::BinaryOperator::InclusiveOr => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a | b),
                                ));
                            }
                            naga::BinaryOperator::ExclusiveOr => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a ^ b),
                                ));
                            }
                            naga::BinaryOperator::Add => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_add(b)),
                                ));
                            }
                            naga::BinaryOperator::Subtract => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_sub(b)),
                                ));
                            }
                            naga::BinaryOperator::Multiply => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_mul(b)),
                                ));
                            }
                            naga::BinaryOperator::ShiftLeft => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_shl(b & 31)),
                                ));
                            }
                            naga::BinaryOperator::ShiftRight => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(a.wrapping_shr(b & 31)),
                                ));
                            }
                            naga::BinaryOperator::Equal => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a == b),
                                ));
                            }
                            naga::BinaryOperator::NotEqual => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a != b),
                                ));
                            }
                            naga::BinaryOperator::Less if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a < b),
                                ));
                            }
                            naga::BinaryOperator::LessEqual if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a <= b),
                                ));
                            }
                            naga::BinaryOperator::Greater if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a > b),
                                ));
                            }
                            naga::BinaryOperator::GreaterEqual if is_strict_u32_pair => {
                                return self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::Bool(a >= b),
                                ));
                            }
                            _ => {}
                        }
                    }
                } else if let (Some(a), Some(b)) = (
                    self.try_eval_const_bool_expr(left),
                    self.try_eval_const_bool_expr(right),
                ) {
                    match op {
                        naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a && b),
                            ));
                        }
                        naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a || b),
                            ));
                        }
                        naga::BinaryOperator::Equal => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a == b),
                            ));
                        }
                        naga::BinaryOperator::NotEqual => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(a != b),
                            ));
                        }
                        _ => {}
                    }
                } else {
                    // Single-sided boolean absorption (dead-code eliminates combined FC guards!).
                    let lb = self.try_eval_const_bool_expr(left);
                    let rb = self.try_eval_const_bool_expr(right);
                    match (op, lb, rb) {
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            Some(false),
                            _,
                        )
                        | (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            _,
                            Some(false),
                        ) => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(false),
                            ));
                        }
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            Some(true),
                            _,
                        ) => return right,
                        (
                            naga::BinaryOperator::LogicalAnd | naga::BinaryOperator::And,
                            _,
                            Some(true),
                        ) => return left,
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            Some(true),
                            _,
                        )
                        | (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            _,
                            Some(true),
                        ) => {
                            return self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::Bool(true),
                            ));
                        }
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            Some(false),
                            _,
                        ) => return right,
                        (
                            naga::BinaryOperator::LogicalOr | naga::BinaryOperator::InclusiveOr,
                            _,
                            Some(false),
                        ) => return left,
                        (naga::BinaryOperator::NotEqual, Some(false), _)
                        | (naga::BinaryOperator::Equal, Some(true), _) => return right,
                        (naga::BinaryOperator::NotEqual, _, Some(false))
                        | (naga::BinaryOperator::Equal, _, Some(true)) => return left,
                        (naga::BinaryOperator::NotEqual, Some(true), _)
                        | (naga::BinaryOperator::Equal, Some(false), _) => {
                            return self.emit_expr(
                                out,
                                naga::Expression::Unary {
                                    op: naga::UnaryOperator::LogicalNot,
                                    expr: right,
                                },
                            );
                        }
                        (naga::BinaryOperator::NotEqual, _, Some(true))
                        | (naga::BinaryOperator::Equal, _, Some(false)) => {
                            return self.emit_expr(
                                out,
                                naga::Expression::Unary {
                                    op: naga::UnaryOperator::LogicalNot,
                                    expr: left,
                                },
                            );
                        }
                        _ => {}
                    }
                }
            }
            naga::Expression::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr: inner,
            } => {
                if let Some(b) = self.try_eval_const_bool_expr(inner) {
                    return self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(!b)));
                }
                if let naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: orig,
                } = self.naga_fn.expressions[inner]
                {
                    return orig;
                }
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if let Some(b) = self.try_eval_const_bool_expr(condition) {
                    return if b { accept } else { reject };
                }
                if let (Some(a), Some(r)) = (
                    self.try_eval_const_bool_expr(accept),
                    self.try_eval_const_bool_expr(reject),
                ) {
                    if a == r {
                        return self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(a)));
                    }
                }
            }
            _ => {}
        }

        let start = self.naga_fn.expressions.len();
        let h = self
            .naga_fn
            .expressions
            .append(expr, naga::Span::UNDEFINED);
        let range = self.naga_fn.expressions.range_from(start);
        out.push(naga::Statement::Emit(range), naga::Span::UNDEFINED);
        h
    }

    pub(crate) fn bind_val(
        &mut self,
        vid: ValueId,
        expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) {
        self.bind_val_i64(vid, expr, None, out);
    }

    pub(super) fn push_scope(&mut self) {
        self.scope_stack.push(HashMap::new());
        self.i64_hi_scope_stack.push(HashMap::new());
        self.ptr_scope_stack.push(HashMap::new());
        self.agg_ptr_scope_stack.push(HashMap::new());
    }

    pub(super) fn pop_scope(&mut self) {
        self.scope_stack.pop();
        self.i64_hi_scope_stack.pop();
        self.ptr_scope_stack.pop();
        self.agg_ptr_scope_stack.pop();
    }
}


pub(crate) fn add_type(
    module: &mut naga::Module,
    inner: naga::TypeInner,
    name: Option<String>,
) -> naga::Handle<naga::Type> {
    module
        .types
        .insert(naga::Type { name, inner }, naga::Span::UNDEFINED)
}

pub(crate) fn to_vec_size(len: u32) -> Result<naga::VectorSize, AirError> {
    match len {
        2 => Ok(naga::VectorSize::Bi),
        3 => Ok(naga::VectorSize::Tri),
        4 => Ok(naga::VectorSize::Quad),
        _ => Err(AirError::Lower(format!("unsupported vector length {len}"))),
    }
}

/// Convert IEEE-754 binary16 bit pattern to `f32`.
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & F16_EXP_MASK);
    let frac = u32::from(bits & F16_FRAC_MASK);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half -> normal f32.
            let mut m = frac;
            let mut e = F32_EXP_BIAS - F16_SUBNORM_BIAS;
            while (m & F16_IMP_BIT) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= u32::from(F16_FRAC_MASK);
            sign | ((e as u32) << F32_EXP_SHIFT) | (m << F16_TO_F32_FRAC)
        }
    } else if exp == F16_EXP_MAX {
        sign | (F32_EXP_ALL1 << F32_EXP_SHIFT) | (frac << F16_TO_F32_FRAC)
    } else {
        sign | ((exp + F16_TO_F32_EXP) << F32_EXP_SHIFT) | (frac << F16_TO_F32_FRAC)
    };
    f32::from_bits(f32_bits)
}
