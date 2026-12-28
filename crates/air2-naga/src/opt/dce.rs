// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use naga::{Arena, Block, Expression, Function, Handle, Range, Statement};

use super::ir_util::*;

// ---------------------------------------------------------------------------
// Pass 4: Reachable pure expression DCE & order-preserving arena compaction
// ---------------------------------------------------------------------------

fn is_side_effect_or_nonlocal_load(exprs: &Arena<Expression>, expr: &Expression) -> bool {
    match expr {
        Expression::Derivative { .. }
        | Expression::ImageSample { .. }
        | Expression::ImageLoad { .. }
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::HitObjectQuery { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::CooperativeMultiplyAdd { .. } => true,
        Expression::Load { pointer } => {
            !matches!(exprs[*pointer], Expression::LocalVariable(_))
        }
        _ => false,
    }
}

pub(super) fn collect_root_live_exprs(
    exprs: &Arena<Expression>,
    block: &Block,
    roots: &mut Vec<Handle<Expression>>,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if is_side_effect_or_nonlocal_load(exprs, &exprs[h]) {
                        roots.push(h);
                    }
                }
            }
            Statement::Block(b) => collect_root_live_exprs(exprs, b, roots),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                roots.push(*condition);
                collect_root_live_exprs(exprs, accept, roots);
                collect_root_live_exprs(exprs, reject, roots);
            }
            Statement::Switch { selector, cases } => {
                roots.push(*selector);
                for c in cases {
                    collect_root_live_exprs(exprs, &c.body, roots);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                collect_root_live_exprs(exprs, body, roots);
                collect_root_live_exprs(exprs, continuing, roots);
                if let Some(b) = break_if {
                    roots.push(*b);
                }
            }
            other => {
                visit_stmt_direct_handles(other, &mut |h| roots.push(h));
            }
        }
    }
}

pub(super) fn toposort_and_compact_expressions(func: &mut Function, prune_dead: bool) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let keep: Vec<bool> = if prune_dead {
        let mut worklist = Vec::new();
        collect_root_live_exprs(&func.expressions, &func.body, &mut worklist);

        let mut live = vec![false; n];
        while let Some(h) = worklist.pop() {
            let idx = h.index();
            if idx >= n || live[idx] {
                continue;
            }
            live[idx] = true;
            visit_expr_handles(&func.expressions[h], &mut |op| {
                if op.index() < n && !live[op.index()] {
                    worklist.push(op);
                }
            });
        }
        live
    } else {
        vec![true; n]
    };

    let mut is_ordered = true;
    let mut only_pre_emit_unordered = true;
    let mut kept_count = 0usize;
    for (h, expr) in func.expressions.iter() {
        if !keep[h.index()] {
            continue;
        }
        kept_count += 1;
        visit_expr_handles(expr, &mut |op| {
            if op.index() >= h.index() {
                is_ordered = false;
                if !is_pre_emit_expr(&func.expressions[op]) {
                    only_pre_emit_unordered = false;
                }
            }
        });
    }

    if is_ordered && kept_count == n {
        return;
    }

    let old_exprs = std::mem::take(&mut func.expressions);
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut remap: Vec<Option<Handle<Expression>>> = vec![None; n];

    if is_ordered {
        // Order-preserving compaction: keeps every `_eN` handle index <= its original index.
        for (old_h, expr) in old_exprs.iter() {
            if keep[old_h.index()] {
                let new_h = new_exprs.append(expr.clone(), old_exprs.get_span(old_h));
                remap[old_h.index()] = Some(new_h);
            }
        }
    } else if only_pre_emit_unordered {
        // Order-preserving compaction for emitted expressions: lazily place out-of-order
        // pre-emit operands immediately before their first consumer, preserving exact
        // instruction schedule and Emit ordering.
        for (old_h, expr) in old_exprs.iter() {
            let idx = old_h.index();
            if !keep[idx] || remap[idx].is_some() {
                continue;
            }
            visit_expr_handles(expr, &mut |op| {
                let oidx = op.index();
                if oidx < n && keep[oidx] && remap[oidx].is_none() && is_pre_emit_expr(&old_exprs[op])
                {
                    let nh = new_exprs.append(old_exprs[op].clone(), old_exprs.get_span(op));
                    remap[oidx] = Some(nh);
                }
            });
            let new_h = new_exprs.append(expr.clone(), old_exprs.get_span(old_h));
            remap[idx] = Some(new_h);
        }
    } else {
        // General topological DFS post-order seeded by lexical Emit order.
        let mut state: Vec<u8> = vec![0; n];
        let mut lexical_order: Vec<Handle<Expression>> = Vec::with_capacity(n);
        collect_lexical_emit_order(&func.body, &mut lexical_order);
        for (old_h, _) in old_exprs.iter() {
            lexical_order.push(old_h);
        }

        let mut stack: Vec<(Handle<Expression>, bool)> = Vec::new();
        for root in lexical_order {
            let ridx = root.index();
            if ridx >= n || !keep[ridx] || state[ridx] != 0 {
                continue;
            }
            stack.push((root, false));
            while let Some((h, expanded)) = stack.pop() {
                let idx = h.index();
                if idx >= n || !keep[idx] {
                    continue;
                }
                if expanded {
                    if state[idx] != 2 {
                        let new_h = new_exprs.append(old_exprs[h].clone(), old_exprs.get_span(h));
                        remap[idx] = Some(new_h);
                        state[idx] = 2;
                    }
                    continue;
                }
                if state[idx] != 0 {
                    continue;
                }
                state[idx] = 1;
                stack.push((h, true));
                let mut deps = Vec::new();
                visit_expr_handles(&old_exprs[h], &mut |op| deps.push(op));
                for dep in deps.into_iter().rev() {
                    let didx = dep.index();
                    if didx < n && keep[didx] && state[didx] == 0 {
                        stack.push((dep, false));
                    }
                }
            }
        }
    }

    for (_, expr) in new_exprs.iter_mut() {
        map_expr_handles(expr, &mut |h| {
            if let Some(nh) = remap.get(h.index()).copied().flatten() {
                *h = nh;
            }
        });
    }

    let mut body = std::mem::take(&mut func.body);
    remap_block_after_compact(&mut body, &new_exprs, &remap);

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = remap.get(old_h.index()).copied().flatten() {
            func.named_expressions.insert(new_h, name);
        }
    }

    func.expressions = new_exprs;
    func.body = body;
}

fn collect_lexical_emit_order(block: &Block, out: &mut Vec<Handle<Expression>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    out.push(h);
                }
            }
            Statement::Block(b) => collect_lexical_emit_order(b, out),
            Statement::If { accept, reject, .. } => {
                collect_lexical_emit_order(accept, out);
                collect_lexical_emit_order(reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_lexical_emit_order(&c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_lexical_emit_order(body, out);
                collect_lexical_emit_order(continuing, out);
            }
            _ => {}
        }
    }
}

fn remap_block_after_compact(
    block: &mut Block,
    new_exprs: &Arena<Expression>,
    remap: &[Option<Handle<Expression>>],
) {
    let old = std::mem::take(block);
    let mut out = Block::new();
    for (mut stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut cur_start: Option<Handle<Expression>> = None;
                let mut cur_end: Option<Handle<Expression>> = None;
                for old_h in range {
                    let Some(nh) = remap.get(old_h.index()).copied().flatten() else {
                        continue;
                    };
                    if is_non_emitted_expr(&new_exprs[nh]) {
                        continue;
                    }
                    match (cur_start, cur_end) {
                        (Some(s), Some(e)) if nh.index() == e.index() + 1 => {
                            cur_start = Some(s);
                            cur_end = Some(nh);
                        }
                        (Some(s), Some(e)) => {
                            out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                            cur_start = Some(nh);
                            cur_end = Some(nh);
                        }
                        _ => {
                            cur_start = Some(nh);
                            cur_end = Some(nh);
                        }
                    }
                }
                if let (Some(s), Some(e)) = (cur_start, cur_end) {
                    out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                }
            }
            Statement::Block(mut b) => {
                remap_block_after_compact(&mut b, new_exprs, remap);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                mut condition,
                mut accept,
                mut reject,
            } => {
                if let Some(nh) = remap.get(condition.index()).copied().flatten() {
                    condition = nh;
                }
                remap_block_after_compact(&mut accept, new_exprs, remap);
                remap_block_after_compact(&mut reject, new_exprs, remap);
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
                mut selector,
                mut cases,
            } => {
                if let Some(nh) = remap.get(selector.index()).copied().flatten() {
                    selector = nh;
                }
                for c in &mut cases {
                    remap_block_after_compact(&mut c.body, new_exprs, remap);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                mut break_if,
            } => {
                remap_block_after_compact(&mut body, new_exprs, remap);
                remap_block_after_compact(&mut continuing, new_exprs, remap);
                if let Some(ref mut b) = break_if {
                    if let Some(nh) = remap.get(b.index()).copied().flatten() {
                        *b = nh;
                    }
                }
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            _ => {
                map_stmt_direct_handles(&mut stmt, &mut |h| {
                    if let Some(nh) = remap.get(h.index()).copied().flatten() {
                        *h = nh;
                    }
                });
                out.push(stmt, span);
            }
        }
    }
    *block = out;
}

