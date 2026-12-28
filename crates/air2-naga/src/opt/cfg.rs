// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Module, Scalar, Statement, SwitchCase,
    UnaryOperator,
};

use super::algebra::eval_const_bool;
use super::ir_util::*;
use super::{ScalarShape, MAX_OPT_DEPTH};

// ---------------------------------------------------------------------------
// Pass 3: Branch-edge condition propagation & CFG cleanup
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn record_bool_fact(
    module: &Module,
    func: &Function,
    shapes: &[ScalarShape],
    expr: Handle<Expression>,
    val: bool,
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    depth: u32,
) {
    if depth > 8 || facts.get(&expr) == Some(&val) {
        return;
    }
    let prev = facts.insert(expr, val);
    trail.push((expr, prev));
    match func.expressions[expr] {
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: inner,
        } => {
            record_bool_fact(module, func, shapes, inner, !val, facts, trail, depth + 1);
        }
        Expression::Binary { op, left, right } => {
            let bool_pair = shape_of(shapes, left) == Some((None, Scalar::BOOL))
                && shape_of(shapes, right) == Some((None, Scalar::BOOL));
            if bool_pair {
                match (op, val) {
                    (BinaryOperator::LogicalAnd | BinaryOperator::And, true) => {
                        record_bool_fact(module, func, shapes, left, true, facts, trail, depth + 1);
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            right,
                            true,
                            facts,
                            trail,
                            depth + 1,
                        );
                    }
                    (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, false) => {
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            left,
                            false,
                            facts,
                            trail,
                            depth + 1,
                        );
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            right,
                            false,
                            facts,
                            trail,
                            depth + 1,
                        );
                    }
                    _ => {}
                }
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            if shape_of(shapes, condition) == Some((None, Scalar::BOOL)) {
                if val && eval_const_bool(module, func, reject) == Some(false) {
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        condition,
                        true,
                        facts,
                        trail,
                        depth + 1,
                    );
                    record_bool_fact(module, func, shapes, accept, true, facts, trail, depth + 1);
                } else if !val && eval_const_bool(module, func, accept) == Some(true) {
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        condition,
                        false,
                        facts,
                        trail,
                        depth + 1,
                    );
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        reject,
                        false,
                        facts,
                        trail,
                        depth + 1,
                    );
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn rewind_facts(
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    mark: usize,
) {
    while trail.len() > mark {
        let (k, prev) = trail.pop().unwrap();
        match prev {
            Some(v) => {
                facts.insert(k, v);
            }
            None => {
                facts.remove(&k);
            }
        }
    }
}

fn eval_bool_with_facts(
    module: &Module,
    func: &Function,
    shapes: &[ScalarShape],
    h: Handle<Expression>,
    facts: &HashMap<Handle<Expression>, bool>,
    depth: u32,
) -> Option<bool> {
    if depth > 8 {
        return None;
    }
    if let Some(&b) = facts.get(&h) {
        return Some(b);
    }
    if let Some(b) = eval_const_bool(module, func, h) {
        return Some(b);
    }
    match func.expressions[h] {
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr,
        } => eval_bool_with_facts(module, func, shapes, expr, facts, depth + 1).map(|b| !b),
        Expression::Binary { op, left, right } => {
            if shape_of(shapes, left) != Some((None, Scalar::BOOL))
                || shape_of(shapes, right) != Some((None, Scalar::BOOL))
            {
                return None;
            }
            let lb = eval_bool_with_facts(module, func, shapes, left, facts, depth + 1);
            let rb = eval_bool_with_facts(module, func, shapes, right, facts, depth + 1);
            match (op, lb, rb) {
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(false), _)
                | (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(false)) => Some(false),
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(true), Some(true)) => {
                    Some(true)
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(true)) => {
                    Some(true)
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(false), Some(false)) => {
                    Some(false)
                }
                _ => None,
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            if shape_of(shapes, condition) != Some((None, Scalar::BOOL)) {
                return None;
            }
            let cb = eval_bool_with_facts(module, func, shapes, condition, facts, depth + 1)?;
            eval_bool_with_facts(
                module,
                func,
                shapes,
                if cb { accept } else { reject },
                facts,
                depth + 1,
            )
        }
        _ => None,
    }
}

pub(super) fn run_cfg(module: &Module, func: &mut Function, shapes: &mut Vec<ScalarShape>) -> bool {
    let mut body = std::mem::take(&mut func.body);
    let mut facts: HashMap<Handle<Expression>, bool> = HashMap::new();
    let mut trail: Vec<(Handle<Expression>, Option<bool>)> = Vec::new();
    let changed = cfg_simplify_block(module, func, shapes, &mut body, &mut facts, &mut trail, 0);
    func.body = body;
    changed
}

fn cfg_simplify_block(
    module: &Module,
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    block: &mut Block,
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    depth: u32,
) -> bool {
    if depth > MAX_OPT_DEPTH {
        return false;
    }
    let old = std::mem::take(block);
    let mut out = Block::new();
    let mut terminated = false;
    let mut changed = false;

    for (stmt, span) in old.span_into_iter() {
        if terminated {
            changed = true;
            break;
        }
        match stmt {
            Statement::Block(mut b) => {
                let _ = cfg_simplify_block(module, func, shapes, &mut b, facts, trail, depth + 1);
                if !b.is_empty() {
                    out.extend_block(b);
                }
                changed = true;
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                if let Some(known) = eval_bool_with_facts(module, func, shapes, condition, facts, 0)
                {
                    changed = true;
                    let mut chosen = if known { accept } else { reject };
                    cfg_simplify_block(module, func, shapes, &mut chosen, facts, trail, depth + 1);
                    for (s, sp) in chosen.span_into_iter() {
                        let is_term = matches!(
                            s,
                            Statement::Break
                                | Statement::Continue
                                | Statement::Return { .. }
                                | Statement::Kill
                        );
                        out.push(s, sp);
                        if is_term {
                            terminated = true;
                            break;
                        }
                    }
                    continue;
                }

                let mark = trail.len();
                record_bool_fact(module, func, shapes, condition, true, facts, trail, 0);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut accept,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);

                record_bool_fact(module, func, shapes, condition, false, facts, trail, 0);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut reject,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);

                if accept.is_empty() && reject.is_empty() {
                    changed = true;
                    continue;
                }
                if accept.is_empty() && !reject.is_empty() {
                    changed = true;
                    let inv_cond = match func.expressions[condition] {
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: inner,
                        } => inner,
                        _ => {
                            let start = func.expressions.len();
                            let nh = func.expressions.append(
                                Expression::Unary {
                                    op: UnaryOperator::LogicalNot,
                                    expr: condition,
                                },
                                span,
                            );
                            shapes.push(Some((None, Scalar::BOOL)));
                            out.push(Statement::Emit(func.expressions.range_from(start)), span);
                            nh
                        }
                    };
                    out.push(
                        Statement::If {
                            condition: inv_cond,
                            accept: reject,
                            reject: Block::new(),
                        },
                        span,
                    );
                    continue;
                }

                out.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                let mut new_cases: Vec<SwitchCase> = Vec::with_capacity(cases.len());
                for mut c in cases.drain(..) {
                    let mark = trail.len();
                    changed |= cfg_simplify_block(
                        module,
                        func,
                        shapes,
                        &mut c.body,
                        facts,
                        trail,
                        depth + 1,
                    );
                    rewind_facts(facts, trail, mark);
                    new_cases.push(c);
                }
                out.push(
                    Statement::Switch {
                        selector,
                        cases: new_cases,
                    },
                    span,
                );
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                let mark = trail.len();
                changed |=
                    cfg_simplify_block(module, func, shapes, &mut body, facts, trail, depth + 1);
                rewind_facts(facts, trail, mark);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut continuing,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => {
                let is_term = matches!(
                    other,
                    Statement::Break
                        | Statement::Continue
                        | Statement::Return { .. }
                        | Statement::Kill
                );
                out.push(other, span);
                if is_term {
                    terminated = true;
                }
            }
        }
    }
    *block = out;
    changed
}

