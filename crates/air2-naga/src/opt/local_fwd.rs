// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use naga::{Arena, Block, Expression, Function, Handle, Module, Statement};

use super::dce::collect_root_live_exprs;
use super::ir_util::*;
use super::MAX_OPT_DEPTH;

// ---------------------------------------------------------------------------
// Pass 1: Dominator-scoped scalar/vector local forwarding & dead local stores
// ---------------------------------------------------------------------------

fn find_eligible_locals(module: &Module, func: &Function) -> Vec<bool> {
    let num_locals = func.local_variables.len();
    if num_locals == 0 {
        return Vec::new();
    }
    let mut eligible = vec![false; num_locals];
    let mut any = false;
    for (h, lv) in func.local_variables.iter() {
        if is_scalar_or_vector_type(module, lv.ty) {
            eligible[h.index()] = true;
            any = true;
        }
    }
    if !any {
        return eligible;
    }

    let n_exprs = func.expressions.len();
    let mut expr_to_lv: Vec<Option<usize>> = vec![None; n_exprs];
    for (h, expr) in func.expressions.iter() {
        if let Expression::LocalVariable(lv) = *expr {
            expr_to_lv[h.index()] = Some(lv.index());
        }
    }
    for (_, expr) in func.expressions.iter() {
        if matches!(expr, Expression::Load { .. }) {
            continue;
        }
        visit_expr_handles(expr, &mut |op| {
            if let Some(lv_idx) = expr_to_lv.get(op.index()).copied().flatten() {
                eligible[lv_idx] = false;
            }
        });
    }
    disqualify_non_store_stmt_uses(&func.body, &expr_to_lv, &mut eligible);
    eligible
}

fn disqualify_non_store_stmt_uses(
    block: &Block,
    expr_to_lv: &[Option<usize>],
    eligible: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { value, .. } => {
                if let Some(lv_idx) = expr_to_lv.get(value.index()).copied().flatten() {
                    eligible[lv_idx] = false;
                }
            }
            Statement::Block(b) => disqualify_non_store_stmt_uses(b, expr_to_lv, eligible),
            Statement::If { accept, reject, .. } => {
                disqualify_non_store_stmt_uses(accept, expr_to_lv, eligible);
                disqualify_non_store_stmt_uses(reject, expr_to_lv, eligible);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    disqualify_non_store_stmt_uses(&c.body, expr_to_lv, eligible);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                disqualify_non_store_stmt_uses(body, expr_to_lv, eligible);
                disqualify_non_store_stmt_uses(continuing, expr_to_lv, eligible);
            }
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            other => {
                visit_stmt_direct_handles(other, &mut |h| {
                    if let Some(lv_idx) = expr_to_lv.get(h.index()).copied().flatten() {
                        eligible[lv_idx] = false;
                    }
                });
            }
        }
    }
}

fn collect_modified_locals(exprs: &Arena<Expression>, block: &Block, out: &mut [bool]) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } => {
                if let Expression::LocalVariable(lv) = exprs[*pointer] {
                    out[lv.index()] = true;
                }
            }
            Statement::Block(b) => collect_modified_locals(exprs, b, out),
            Statement::If { accept, reject, .. } => {
                collect_modified_locals(exprs, accept, out);
                collect_modified_locals(exprs, reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_modified_locals(exprs, &c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_modified_locals(exprs, body, out);
                collect_modified_locals(exprs, continuing, out);
            }
            _ => {}
        }
    }
}

pub(super) fn run_local_fwd(module: &Module, func: &mut Function, use_reachability_bfs: bool) -> bool {
    let eligible = find_eligible_locals(module, func);
    if !eligible.iter().any(|&b| b) {
        return false;
    }

    let num_locals = eligible.len();
    // Exclude `_air_nf_bits` from store-to-load forwarding: Dawn/Tint rejects
    // const-eval `bitcast<f32>(0xFF800000u)` / NaN literals.
    let mut fwd_eligible = eligible.clone();
    for (h, lv) in func.local_variables.iter() {
        if lv.name.as_deref() == Some("_air_nf_bits") {
            fwd_eligible[h.index()] = false;
        }
    }

    let n = func.expressions.len();
    let mut repl: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut any_repl = false;
    let mut env: Vec<Option<Handle<Expression>>> = vec![None; num_locals];
    let mut env_trail: Vec<(usize, Option<Handle<Expression>>)> = Vec::new();
    let mut modified_list: Vec<usize> = Vec::new();
    fwd_block(
        &func.expressions,
        &fwd_eligible,
        &func.body,
        &mut env,
        &mut env_trail,
        &mut modified_list,
        &mut repl,
        &mut any_repl,
        0,
    );

    let mut changed = false;
    if any_repl {
        changed = true;
        apply_repl_and_trim_emits(func, &repl);
    }

    // Dead local store elimination for eligible locals that have zero live reads anywhere.
    let mut read_locals = vec![false; num_locals];
    if use_reachability_bfs {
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
        for (h, expr) in func.expressions.iter() {
            if live[h.index()] {
                if let Expression::Load { pointer } = *expr {
                    if let Expression::LocalVariable(lv) = func.expressions[pointer] {
                        read_locals[lv.index()] = true;
                    }
                }
            }
        }
    } else {
        collect_emitted_local_reads(&func.expressions, &func.body, &mut read_locals);
    }

    let mut dead_locals = vec![false; num_locals];
    let mut any_dead = false;
    for i in 0..num_locals {
        if eligible[i] && !read_locals[i] {
            dead_locals[i] = true;
            any_dead = true;
        }
    }
    if any_dead {
        let mut body = std::mem::take(&mut func.body);
        if remove_dead_local_stores(&func.expressions, &mut body, &dead_locals) {
            changed = true;
        }
        func.body = body;
    }
    changed
}

fn collect_emitted_local_reads(
    exprs: &Arena<Expression>,
    block: &Block,
    read_locals: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Expression::Load { pointer } = exprs[h] {
                        if let Expression::LocalVariable(lv) = exprs[pointer] {
                            read_locals[lv.index()] = true;
                        }
                    }
                }
            }
            Statement::Block(b) => collect_emitted_local_reads(exprs, b, read_locals),
            Statement::If { accept, reject, .. } => {
                collect_emitted_local_reads(exprs, accept, read_locals);
                collect_emitted_local_reads(exprs, reject, read_locals);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emitted_local_reads(exprs, &c.body, read_locals);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_emitted_local_reads(exprs, body, read_locals);
                collect_emitted_local_reads(exprs, continuing, read_locals);
            }
            _ => {}
        }
    }
}

#[inline]
fn set_env(
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    idx: usize,
    val: Option<Handle<Expression>>,
) {
    let prev = env[idx];
    if prev != val {
        trail.push((idx, prev));
        env[idx] = val;
    }
}

#[inline]
fn rewind_env(
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    mark: usize,
) {
    while trail.len() > mark {
        let (idx, prev) = trail.pop().unwrap();
        env[idx] = prev;
    }
}

#[allow(clippy::too_many_arguments)]
fn fwd_block(
    exprs: &Arena<Expression>,
    eligible: &[bool],
    block: &Block,
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    modified_list: &mut Vec<usize>,
    repl: &mut [Option<Handle<Expression>>],
    any_repl: &mut bool,
    depth: u32,
) {
    if depth > MAX_OPT_DEPTH {
        for i in 0..env.len() {
            set_env(env, trail, i, None);
        }
        return;
    }
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Expression::Load { pointer } = exprs[h] {
                        if let Expression::LocalVariable(lv) = exprs[pointer] {
                            let idx = lv.index();
                            if eligible[idx] {
                                if let Some(known) = env[idx] {
                                    let resolved = resolve_repl_vec(repl, known);
                                    repl[h.index()] = Some(resolved);
                                    *any_repl = true;
                                } else {
                                    set_env(env, trail, idx, Some(h));
                                }
                            }
                        }
                    }
                }
            }
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = exprs[*pointer] {
                    let idx = lv.index();
                    modified_list.push(idx);
                    if eligible[idx] {
                        let resolved = resolve_repl_vec(repl, *value);
                        set_env(env, trail, idx, Some(resolved));
                    }
                }
            }
            Statement::Block(b) => {
                fwd_block(
                    exprs,
                    eligible,
                    b,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
            }
            Statement::If { accept, reject, .. } => {
                let mod_mark = modified_list.len();
                let env_mark = trail.len();
                fwd_block(
                    exprs,
                    eligible,
                    accept,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                fwd_block(
                    exprs,
                    eligible,
                    reject,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                for &idx in &modified_list[mod_mark..] {
                    set_env(env, trail, idx, None);
                }
            }
            Statement::Switch { cases, .. } => {
                let mod_mark = modified_list.len();
                let env_mark = trail.len();
                for case in cases {
                    fwd_block(
                        exprs,
                        eligible,
                        &case.body,
                        env,
                        trail,
                        modified_list,
                        repl,
                        any_repl,
                        depth + 1,
                    );
                    rewind_env(env, trail, env_mark);
                }
                for &idx in &modified_list[mod_mark..] {
                    set_env(env, trail, idx, None);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                let mut loop_mod = vec![false; eligible.len()];
                collect_modified_locals(exprs, body, &mut loop_mod);
                collect_modified_locals(exprs, continuing, &mut loop_mod);
                for (i, &m) in loop_mod.iter().enumerate() {
                    if m {
                        set_env(env, trail, i, None);
                        modified_list.push(i);
                    }
                }
                let env_mark = trail.len();
                let mod_mark = modified_list.len();
                fwd_block(
                    exprs,
                    eligible,
                    body,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                fwd_block(
                    exprs,
                    eligible,
                    continuing,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                modified_list.truncate(mod_mark);
            }
            _ => {}
        }
    }
}

fn remove_dead_local_stores(
    exprs: &Arena<Expression>,
    block: &mut Block,
    dead_locals: &[bool],
) -> bool {
    let old = std::mem::take(block);
    let mut out = Block::new();
    let mut removed = false;
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = exprs[pointer] {
                    if dead_locals[lv.index()] {
                        removed = true;
                        continue;
                    }
                }
                out.push(Statement::Store { pointer, value }, span);
            }
            Statement::Block(mut b) => {
                removed |= remove_dead_local_stores(exprs, &mut b, dead_locals);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                removed |= remove_dead_local_stores(exprs, &mut accept, dead_locals);
                removed |= remove_dead_local_stores(exprs, &mut reject, dead_locals);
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
                for c in &mut cases {
                    removed |= remove_dead_local_stores(exprs, &mut c.body, dead_locals);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                removed |= remove_dead_local_stores(exprs, &mut body, dead_locals);
                removed |= remove_dead_local_stores(exprs, &mut continuing, dead_locals);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    *block = out;
    removed
}

