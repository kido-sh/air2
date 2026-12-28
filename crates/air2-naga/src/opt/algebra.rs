// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use naga::{
    BinaryOperator, Expression, Function, Handle, Literal, MathFunction, Module, Scalar, Span,
    TypeInner, UnaryOperator, VectorSize,
};

use super::ir_util::*;
use super::ScalarShape;

// ---------------------------------------------------------------------------
// Pass 2: Exact bit-preserving algebraic, vector, bitcast, and literal folding
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn eval_const_bool(module: &Module, func: &Function, h: Handle<Expression>) -> Option<bool> {
    match func.expressions[h] {
        Expression::Literal(Literal::Bool(b)) => Some(b),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::BOOL) => {
            Some(false)
        }
        _ => None,
    }
}

#[inline]
pub(super) fn eval_const_u32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<u32> {
    match func.expressions[h] {
        Expression::Literal(Literal::U32(v)) => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::U32) => {
            Some(0)
        }
        _ => None,
    }
}

#[inline]
pub(super) fn eval_const_i32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<i32> {
    match func.expressions[h] {
        Expression::Literal(Literal::I32(v)) => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::I32) => {
            Some(0)
        }
        _ => None,
    }
}

#[inline]
pub(super) fn eval_const_finite_f32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<f32> {
    match func.expressions[h] {
        Expression::Literal(Literal::F32(v)) if v.is_finite() => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::F32) => {
            Some(0.0)
        }
        _ => None,
    }
}

pub(super) fn append_lit_with_shape(
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    repl: &mut Vec<Option<Handle<Expression>>>,
    expr: Expression,
    shape: ScalarShape,
) -> Handle<Expression> {
    let h = func.expressions.append(expr, Span::UNDEFINED);
    debug_assert_eq!(h.index(), shapes.len());
    shapes.push(shape);
    repl.push(None);
    h
}

pub(super) fn run_algebra(module: &Module, func: &mut Function, shapes: &mut Vec<ScalarShape>) -> bool {
    let mut any_changed = false;

    for iter in 0..2 {
        let orig_handles: Vec<Handle<Expression>> =
            func.expressions.iter().map(|(h, _)| h).collect();
        let mut repl: Vec<Option<Handle<Expression>>> = vec![None; orig_handles.len()];
        let mut any_repl = false;
        let mut in_place_changed = false;

        for h in orig_handles {
            match func.expressions[h] {
                Expression::Literal(_)
                | Expression::Constant(_)
                | Expression::Override(_)
                | Expression::ZeroValue(_)
                | Expression::FunctionArgument(_)
                | Expression::GlobalVariable(_)
                | Expression::LocalVariable(_)
                | Expression::CallResult(_)
                | Expression::AtomicResult { .. }
                | Expression::WorkGroupUniformLoadResult { .. }
                | Expression::SubgroupBallotResult
                | Expression::SubgroupOperationResult { .. }
                | Expression::RayQueryProceedResult => {}

                // 1. Round-trip and identity bitcast elimination.
                Expression::Bitcast {
                    expr: inner,
                    ty: dst_ty,
                } => {
                    let inner = resolve_repl_vec(&repl, inner);
                    if let Some(d_shape) = type_scalar_shape(module, dst_ty) {
                        if shape_of(shapes, inner) == Some(d_shape) {
                            repl[h.index()] = Some(inner);
                            any_repl = true;
                        } else if let Expression::Bitcast { expr: orig, .. } =
                            func.expressions[inner]
                        {
                            let orig = resolve_repl_vec(&repl, orig);
                            if shape_of(shapes, orig) == Some(d_shape) {
                                repl[h.index()] = Some(orig);
                                any_repl = true;
                            }
                        }
                    }
                }

                // 2. Vector/struct projection folding: Compose/Splat/ZeroValue -> element.
                Expression::AccessIndex { base, index } => {
                    let base = resolve_repl_vec(&repl, base);
                    match &func.expressions[base] {
                        Expression::Compose { components, .. } => {
                            if let Some(&elem) = components.get(index as usize) {
                                repl[h.index()] = Some(resolve_repl_vec(&repl, elem));
                                any_repl = true;
                            }
                        }
                        Expression::Splat { value, .. } => {
                            repl[h.index()] = Some(resolve_repl_vec(&repl, *value));
                            any_repl = true;
                        }
                        Expression::ZeroValue(ty) => {
                            if let TypeInner::Vector { scalar, .. } = module.types[*ty].inner {
                                if let Some(zero_expr) = make_zero_scalar_expr(module, scalar) {
                                    let zh = append_lit_with_shape(
                                        func,
                                        shapes,
                                        &mut repl,
                                        zero_expr,
                                        Some((None, scalar)),
                                    );
                                    repl[h.index()] = Some(zh);
                                    any_repl = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Uniform vector Compose([x, x, ...]) -> Splat { size, value: x }.
                Expression::Compose { ty, .. } => {
                    if let TypeInner::Vector { size, .. } = module.types[ty].inner {
                        let expected = match size {
                            VectorSize::Bi => 2,
                            VectorSize::Tri => 3,
                            VectorSize::Quad => 4,
                        };
                        let splat_val = if let Expression::Compose { ref components, .. } =
                            func.expressions[h]
                        {
                            if components.len() == expected {
                                let first = resolve_repl_vec(&repl, components[0]);
                                if components[1..]
                                    .iter()
                                    .all(|&c| resolve_repl_vec(&repl, c) == first)
                                    && matches!(shape_of(shapes, first), Some((None, _)))
                                {
                                    Some(first)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(val) = splat_val {
                            func.expressions[h] = Expression::Splat { size, value: val };
                            in_place_changed = true;
                        }
                    }
                }

                // 4. Unary folding.
                Expression::Unary { op, expr: inner } => {
                    let inner = resolve_repl_vec(&repl, inner);
                    match op {
                        UnaryOperator::LogicalNot => {
                            if let Some(b) = eval_const_bool(module, func, inner) {
                                let lh = append_lit_with_shape(
                                    func,
                                    shapes,
                                    &mut repl,
                                    Expression::Literal(Literal::Bool(!b)),
                                    Some((None, Scalar::BOOL)),
                                );
                                repl[h.index()] = Some(lh);
                                any_repl = true;
                            } else if let Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: orig,
                            } = func.expressions[inner]
                            {
                                repl[h.index()] = Some(resolve_repl_vec(&repl, orig));
                                any_repl = true;
                            }
                        }
                        UnaryOperator::Negate => {
                            if let Some(v) = eval_const_finite_f32(module, func, inner) {
                                let neg = -v;
                                if neg.is_finite() {
                                    let lh = append_lit_with_shape(
                                        func,
                                        shapes,
                                        &mut repl,
                                        Expression::Literal(Literal::F32(neg)),
                                        Some((None, Scalar::F32)),
                                    );
                                    repl[h.index()] = Some(lh);
                                    any_repl = true;
                                }
                            }
                        }
                        UnaryOperator::BitwiseNot => {
                            if let Some(v) = eval_const_u32(module, func, inner) {
                                let lh = append_lit_with_shape(
                                    func,
                                    shapes,
                                    &mut repl,
                                    Expression::Literal(Literal::U32(!v)),
                                    Some((None, Scalar::U32)),
                                );
                                repl[h.index()] = Some(lh);
                                any_repl = true;
                            }
                        }
                    }
                }

                // 5. Select simplification.
                Expression::Select {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = resolve_repl_vec(&repl, condition);
                    let acc = resolve_repl_vec(&repl, accept);
                    let rej = resolve_repl_vec(&repl, reject);
                    if acc == rej {
                        repl[h.index()] = Some(acc);
                        any_repl = true;
                    } else if let Some(b) = eval_const_bool(module, func, cond) {
                        repl[h.index()] = Some(if b { acc } else { rej });
                        any_repl = true;
                    } else if shape_of(shapes, cond) == Some((None, Scalar::BOOL)) {
                        if let (Some(a), Some(r)) = (
                            eval_const_bool(module, func, acc),
                            eval_const_bool(module, func, rej),
                        ) {
                            if a && !r {
                                repl[h.index()] = Some(cond);
                                any_repl = true;
                            } else if !a && r {
                                func.expressions[h] = Expression::Unary {
                                    op: UnaryOperator::LogicalNot,
                                    expr: cond,
                                };
                                in_place_changed = true;
                            }
                        }
                    }
                }

                // 6. Finite F32 unary Math folding (collapses constant-exponent `pow` guards).
                Expression::Math {
                    fun,
                    arg,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                } => {
                    let arg = resolve_repl_vec(&repl, arg);
                    if let Some(v) = eval_const_finite_f32(module, func, arg) {
                        let folded = match fun {
                            MathFunction::Abs => Some(v.abs()),
                            MathFunction::Floor => Some(v.floor()),
                            MathFunction::Ceil => Some(v.ceil()),
                            MathFunction::Trunc => Some(v.trunc()),
                            MathFunction::Fract => Some(v - v.floor()),
                            _ => None,
                        };
                        if let Some(res) = folded.filter(|x| x.is_finite()) {
                            let lh = append_lit_with_shape(
                                func,
                                shapes,
                                &mut repl,
                                Expression::Literal(Literal::F32(res)),
                                Some((None, Scalar::F32)),
                            );
                            repl[h.index()] = Some(lh);
                            any_repl = true;
                        }
                    }
                }

                // 7. Binary algebraic identities and exact literal folding.
                Expression::Binary { op, left, right } => {
                    let l = resolve_repl_vec(&repl, left);
                    let r = resolve_repl_vec(&repl, right);
                    if let Some(target) = simplify_binary(module, func, shapes, &mut repl, op, l, r)
                    {
                        repl[h.index()] = Some(target);
                        any_repl = true;
                    } else if matches!(op, BinaryOperator::NotEqual | BinaryOperator::Equal)
                        && shape_of(shapes, l) == Some((None, Scalar::BOOL))
                        && shape_of(shapes, r) == Some((None, Scalar::BOOL))
                    {
                        let invert_const = op == BinaryOperator::NotEqual;
                        if eval_const_bool(module, func, l) == Some(invert_const) {
                            func.expressions[h] = Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: r,
                            };
                            in_place_changed = true;
                        } else if eval_const_bool(module, func, r) == Some(invert_const) {
                            func.expressions[h] = Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: l,
                            };
                            in_place_changed = true;
                        }
                    }
                }

                _ => {}
            }
        }

        if !any_repl && !in_place_changed {
            break;
        }
        any_changed = true;
        if any_repl {
            apply_repl_and_trim_emits(func, &repl);
        }
        if iter == 0 && !in_place_changed {
            break;
        }
    }
    any_changed
}

fn simplify_binary(
    module: &Module,
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    repl: &mut Vec<Option<Handle<Expression>>>,
    op: BinaryOperator,
    l: Handle<Expression>,
    r: Handle<Expression>,
) -> Option<Handle<Expression>> {
    let ls = shape_of(shapes, l)?;
    let rs = shape_of(shapes, r)?;
    if ls != rs || ls.0.is_some() {
        return None;
    }

    match ls.1 {
        Scalar::U32 => {
            let l_u32 = eval_const_u32(module, func, l);
            let r_u32 = eval_const_u32(module, func, r);
            if let (Some(a), Some(b)) = (l_u32, r_u32) {
                let (e, s) = match op {
                    BinaryOperator::Add => (
                        Expression::Literal(Literal::U32(a.wrapping_add(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Subtract => (
                        Expression::Literal(Literal::U32(a.wrapping_sub(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Multiply => (
                        Expression::Literal(Literal::U32(a.wrapping_mul(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::And => (Expression::Literal(Literal::U32(a & b)), Scalar::U32),
                    BinaryOperator::InclusiveOr => {
                        (Expression::Literal(Literal::U32(a | b)), Scalar::U32)
                    }
                    BinaryOperator::ExclusiveOr => {
                        (Expression::Literal(Literal::U32(a ^ b)), Scalar::U32)
                    }
                    BinaryOperator::ShiftLeft => (
                        Expression::Literal(Literal::U32(a.wrapping_shl(b & 31))),
                        Scalar::U32,
                    ),
                    BinaryOperator::ShiftRight => (
                        Expression::Literal(Literal::U32(a.wrapping_shr(b & 31))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            match (op, l_u32, r_u32) {
                (BinaryOperator::Add, Some(0), _)
                | (BinaryOperator::InclusiveOr, Some(0), _)
                | (BinaryOperator::ExclusiveOr, Some(0), _)
                | (BinaryOperator::Multiply, Some(1), _)
                | (BinaryOperator::And, Some(u32::MAX), _) => return Some(r),
                (BinaryOperator::Add, _, Some(0))
                | (BinaryOperator::Subtract, _, Some(0))
                | (BinaryOperator::InclusiveOr, _, Some(0))
                | (BinaryOperator::ExclusiveOr, _, Some(0))
                | (BinaryOperator::Multiply, _, Some(1))
                | (BinaryOperator::And, _, Some(u32::MAX))
                | (BinaryOperator::ShiftLeft, _, Some(0))
                | (BinaryOperator::ShiftRight, _, Some(0)) => return Some(l),
                (BinaryOperator::Multiply, Some(0), _)
                | (BinaryOperator::Multiply, _, Some(0))
                | (BinaryOperator::And, Some(0), _)
                | (BinaryOperator::And, _, Some(0)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::U32(0)),
                        Some((None, Scalar::U32)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And | BinaryOperator::InclusiveOr => return Some(l),
                    BinaryOperator::ExclusiveOr | BinaryOperator::Subtract => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::U32(0)),
                            Some((None, Scalar::U32)),
                        ));
                    }
                    _ => {}
                }
            }
            None
        }
        Scalar::I32 => {
            let l_i32 = eval_const_i32(module, func, l);
            let r_i32 = eval_const_i32(module, func, r);
            if let (Some(a), Some(b)) = (l_i32, r_i32) {
                let (e, s) = match op {
                    BinaryOperator::Add => (
                        Expression::Literal(Literal::I32(a.wrapping_add(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Subtract => (
                        Expression::Literal(Literal::I32(a.wrapping_sub(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Multiply => (
                        Expression::Literal(Literal::I32(a.wrapping_mul(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            match (op, l_i32, r_i32) {
                (BinaryOperator::Add, Some(0), _) | (BinaryOperator::Multiply, Some(1), _) => {
                    return Some(r);
                }
                (BinaryOperator::Add, _, Some(0))
                | (BinaryOperator::Subtract, _, Some(0))
                | (BinaryOperator::Multiply, _, Some(1)) => return Some(l),
                (BinaryOperator::Multiply, Some(0), _) | (BinaryOperator::Multiply, _, Some(0)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::I32(0)),
                        Some((None, Scalar::I32)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And | BinaryOperator::InclusiveOr => return Some(l),
                    BinaryOperator::ExclusiveOr | BinaryOperator::Subtract => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::I32(0)),
                            Some((None, Scalar::I32)),
                        ));
                    }
                    _ => {}
                }
            }
            None
        }
        Scalar::BOOL => {
            let l_bool = eval_const_bool(module, func, l);
            let r_bool = eval_const_bool(module, func, r);
            if let (Some(a), Some(b)) = (l_bool, r_bool) {
                let v = match op {
                    BinaryOperator::LogicalAnd | BinaryOperator::And => a && b,
                    BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr => a || b,
                    BinaryOperator::Equal => a == b,
                    BinaryOperator::NotEqual => a != b,
                    _ => return None,
                };
                return Some(append_lit_with_shape(
                    func,
                    shapes,
                    repl,
                    Expression::Literal(Literal::Bool(v)),
                    Some((None, Scalar::BOOL)),
                ));
            }
            match (op, l_bool, r_bool) {
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(false), _)
                | (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(false)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::Bool(false)),
                        Some((None, Scalar::BOOL)),
                    ));
                }
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(false), _)
                | (BinaryOperator::NotEqual, Some(false), _)
                | (BinaryOperator::Equal, Some(true), _) => {
                    return Some(r);
                }
                (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(true))
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(false))
                | (BinaryOperator::NotEqual, _, Some(false))
                | (BinaryOperator::Equal, _, Some(true)) => {
                    return Some(l);
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(true)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::Bool(true)),
                        Some((None, Scalar::BOOL)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And
                    | BinaryOperator::InclusiveOr
                    | BinaryOperator::LogicalAnd
                    | BinaryOperator::LogicalOr => return Some(l),
                    _ => {}
                }
            }
            None
        }
        Scalar::F32 => {
            if let (Some(a), Some(b)) = (
                eval_const_finite_f32(module, func, l),
                eval_const_finite_f32(module, func, r),
            ) {
                let (e, s) = match op {
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Add if (a + b).is_finite() => {
                        (Expression::Literal(Literal::F32(a + b)), Scalar::F32)
                    }
                    BinaryOperator::Subtract if (a - b).is_finite() => {
                        (Expression::Literal(Literal::F32(a - b)), Scalar::F32)
                    }
                    BinaryOperator::Multiply if (a * b).is_finite() => {
                        (Expression::Literal(Literal::F32(a * b)), Scalar::F32)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            None
        }
        _ => None,
    }
}

