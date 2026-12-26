// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Sequential chained helper call re-rolling into a single-call-site loop.
//!
//! When a shader calls the same large outlined Naga helper function repeatedly in
//! an accumulator chain (such as an unrolled loop over a `noinline` helper),
//! GPU SPIR-V compilers that aggressively inline every `OpFunctionCall` can hit
//! exponential compile times. This pass folds qualifying runs of `>= 3` chained
//! calls into a single `naga::Statement::Loop` with one `naga::Statement::Call`.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use super::add_type;

/// Minimum expression count in a helper function before re-rolling repeated sequential
/// chained calls into a single-call-site loop.
const REROLL_MIN_CALLEE_EXPRS: usize = 128;
const REROLL_MIN_CHAIN_LEN: usize = 3;

/// Re-roll runs of `>= 3` consecutive chained `Statement::Call`s to the same large helper
/// function into a single `Statement::Loop` with one `Statement::Call`.
pub(super) fn reroll_chained_helper_calls(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
) -> bool {
    if module.functions.is_empty() {
        return false;
    }
    let mut use_counts: HashMap<naga::Handle<naga::Expression>, usize> = HashMap::new();
    count_expr_uses_in_fn(func, &mut use_counts);

    let mut rewrites: HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>> =
        HashMap::new();
    let mut body = std::mem::take(&mut func.body);
    let changed = reroll_block(module, func, ty_u32, &use_counts, &mut rewrites, &mut body);
    func.body = body;
    if changed && !rewrites.is_empty() {
        rewrite_expr_handles_in_fn(func, &rewrites);
    }
    changed
}

fn reroll_block(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
    use_counts: &HashMap<naga::Handle<naga::Expression>, usize>,
    rewrites: &mut HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
    block: &mut naga::Block,
) -> bool {
    let mut changed = false;
    let old_stmts: Vec<naga::Statement> = std::mem::take(block).iter().cloned().collect();
    let mut new_stmts: Vec<naga::Statement> = Vec::with_capacity(old_stmts.len());

    let mut i = 0usize;
    while i < old_stmts.len() {
        if let Some((end_idx, mut replacement)) =
            try_reroll_run(module, func, ty_u32, use_counts, rewrites, &old_stmts, i)
        {
            new_stmts.append(&mut replacement);
            changed = true;
            i = end_idx;
            continue;
        }
        let mut stmt = old_stmts[i].clone();
        match &mut stmt {
            naga::Statement::Block(b) => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, b);
            }
            naga::Statement::If { accept, reject, .. } => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, accept);
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, reject);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    changed |=
                        reroll_block(module, func, ty_u32, use_counts, rewrites, &mut c.body);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, body);
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, continuing);
            }
            _ => {}
        }
        new_stmts.push(stmt);
        i += 1;
    }

    for s in new_stmts {
        block.push(s, naga::Span::UNDEFINED);
    }
    changed
}

fn expr_identically_invariant(
    exprs: &naga::Arena<naga::Expression>,
    a: naga::Handle<naga::Expression>,
    b: naga::Handle<naga::Expression>,
) -> bool {
    if a == b {
        return true;
    }
    match (&exprs[a], &exprs[b]) {
        (naga::Expression::LocalVariable(x), naga::Expression::LocalVariable(y)) => x == y,
        (naga::Expression::GlobalVariable(x), naga::Expression::GlobalVariable(y)) => x == y,
        (naga::Expression::FunctionArgument(x), naga::Expression::FunctionArgument(y)) => x == y,
        (naga::Expression::Literal(x), naga::Expression::Literal(y)) => x == y,
        (naga::Expression::Constant(x), naga::Expression::Constant(y)) => x == y,
        (naga::Expression::ZeroValue(x), naga::Expression::ZeroValue(y)) => x == y,
        _ => false,
    }
}

fn array_elem_stride_for_param(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<u32> {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(s)
            if matches!(
                s.kind,
                naga::ScalarKind::Uint | naga::ScalarKind::Sint | naga::ScalarKind::Float
            ) && s.width == 4 =>
        {
            Some(4)
        }
        naga::TypeInner::Vector { size, scalar }
            if matches!(
                scalar.kind,
                naga::ScalarKind::Uint | naga::ScalarKind::Sint | naga::ScalarKind::Float
            ) && scalar.width == 4 =>
        {
            Some(match size {
                naga::VectorSize::Bi => 8,
                naga::VectorSize::Tri | naga::VectorSize::Quad => 16,
            })
        }
        _ => None,
    }
}

fn expr_depends_on_any(
    exprs: &naga::Arena<naga::Expression>,
    root: naga::Handle<naga::Expression>,
    forbidden: &BTreeSet<naga::Handle<naga::Expression>>,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(h) = stack.pop() {
        if forbidden.contains(&h) {
            return true;
        }
        if !seen.insert(h) {
            continue;
        }
        for_each_child_expr(&exprs[h], &mut |c| stack.push(c));
    }
    false
}

fn try_reroll_run(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
    use_counts: &HashMap<naga::Handle<naga::Expression>, usize>,
    rewrites: &mut HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
    stmts: &[naga::Statement],
    start: usize,
) -> Option<(usize, Vec<naga::Statement>)> {
    let naga::Statement::Call {
        function: target_fn,
        arguments: first_args,
        result: Some(first_res),
    } = &stmts[start]
    else {
        return None;
    };
    let target_fn = *target_fn;
    let callee = &module.functions[target_fn];
    if callee.expressions.len() < REROLL_MIN_CALLEE_EXPRS {
        return None;
    }
    let ret_ty = callee.result.as_ref()?.ty;
    let num_args = first_args.len();
    if callee.arguments.len() != num_args {
        return None;
    }

    // Collect consecutive calls to `target_fn` (allowing interleaved `Statement::Emit`
    // ranges whose expressions do not depend on earlier call results in this run).
    struct ChainedCall {
        args: Vec<naga::Handle<naga::Expression>>,
        res: naga::Handle<naga::Expression>,
    }
    let mut calls: Vec<ChainedCall> = vec![ChainedCall {
        args: first_args.clone(),
        res: *first_res,
    }];
    let mut hoisted_emits: Vec<naga::Range<naga::Expression>> = Vec::new();
    let mut prev_results: BTreeSet<naga::Handle<naga::Expression>> = BTreeSet::new();
    prev_results.insert(*first_res);

    let mut cursor = start + 1;
    let mut last_call_end = start + 1;
    let mut pending_emits: Vec<naga::Range<naga::Expression>> = Vec::new();

    while cursor < stmts.len() {
        match &stmts[cursor] {
            naga::Statement::Emit(range) => {
                let mut ok = true;
                for h in range.clone() {
                    if expr_depends_on_any(&func.expressions, h, &prev_results) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                pending_emits.push(range.clone());
                cursor += 1;
            }
            naga::Statement::Call {
                function,
                arguments,
                result: Some(res),
            } if *function == target_fn && arguments.len() == num_args => {
                hoisted_emits.append(&mut pending_emits);
                calls.push(ChainedCall {
                    args: arguments.clone(),
                    res: *res,
                });
                prev_results.insert(*res);
                cursor += 1;
                last_call_end = cursor;
            }
            _ => break,
        }
    }

    if calls.len() < REROLL_MIN_CHAIN_LEN {
        return None;
    }

    // Identify the unique accumulator argument position where `calls[k].args[acc] == calls[k-1].res`.
    let mut acc_idx: Option<usize> = None;
    for j in 0..num_args {
        if (1..calls.len()).all(|k| calls[k].args[j] == calls[k - 1].res) {
            if acc_idx.is_some() {
                return None;
            }
            acc_idx = Some(j);
        }
    }
    let acc_idx = acc_idx?;
    if callee.arguments[acc_idx].ty != ret_ty {
        return None;
    }

    // Intermediate call results `0..N-1` must ONLY be consumed by the next call in the chain.
    for call in &calls[..calls.len() - 1] {
        if use_counts.get(&call.res).copied().unwrap_or(0) != 1 {
            return None;
        }
    }

    // Classify every non-accumulator argument position as invariant or varying-array.
    enum ArgPlan {
        Accumulator,
        Invariant(naga::Handle<naga::Expression>),
        Varying {
            elem_ty: naga::Handle<naga::Type>,
            stride: u32,
            values: Vec<naga::Handle<naga::Expression>>,
        },
    }
    let mut plans = Vec::with_capacity(num_args);
    let mut all_intermediate: BTreeSet<naga::Handle<naga::Expression>> = BTreeSet::new();
    for call in &calls[..calls.len() - 1] {
        all_intermediate.insert(call.res);
    }

    for j in 0..num_args {
        if j == acc_idx {
            plans.push(ArgPlan::Accumulator);
            continue;
        }
        let a0 = calls[0].args[j];
        if calls
            .iter()
            .skip(1)
            .all(|c| expr_identically_invariant(&func.expressions, a0, c.args[j]))
        {
            plans.push(ArgPlan::Invariant(a0));
            continue;
        }
        let param_ty = callee.arguments[j].ty;
        let stride = array_elem_stride_for_param(module, param_ty)?;
        let values: Vec<naga::Handle<naga::Expression>> = calls.iter().map(|c| c.args[j]).collect();
        if values
            .iter()
            .any(|&v| expr_depends_on_any(&func.expressions, v, &all_intermediate))
        {
            return None;
        }
        plans.push(ArgPlan::Varying {
            elem_ty: param_ty,
            stride,
            values,
        });
    }

    // Emit pre-loop setup, loop body, continuing block, and post-loop result load.
    let n_u32 = calls.len() as u32;
    let mut out_stmts: Vec<naga::Statement> = Vec::new();
    for r in hoisted_emits {
        out_stmts.push(naga::Statement::Emit(r));
    }

    let acc_lv = func.local_variables.append(
        naga::LocalVariable {
            name: Some(format!("_reroll_acc_{start}")),
            ty: ret_ty,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let acc_ptr = func
        .expressions
        .append(naga::Expression::LocalVariable(acc_lv), naga::Span::UNDEFINED);
    out_stmts.push(naga::Statement::Store {
        pointer: acc_ptr,
        value: calls[0].args[acc_idx],
    });

    let idx_lv = func.local_variables.append(
        naga::LocalVariable {
            name: Some(format!("_reroll_i_{start}")),
            ty: ty_u32,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let idx_ptr = func
        .expressions
        .append(naga::Expression::LocalVariable(idx_lv), naga::Span::UNDEFINED);
    let zero_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(0)),
        naga::Span::UNDEFINED,
    );
    let one_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(1)),
        naga::Span::UNDEFINED,
    );
    let trip_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(n_u32)),
        naga::Span::UNDEFINED,
    );
    out_stmts.push(naga::Statement::Store {
        pointer: idx_ptr,
        value: zero_u32,
    });

    // Build array locals for each varying argument slot.
    let mut varying_locals: HashMap<usize, naga::Handle<naga::Expression>> = HashMap::new();
    for (j, plan) in plans.iter().enumerate() {
        if let ArgPlan::Varying {
            elem_ty,
            stride,
            values,
        } = plan
        {
            let arr_ty = add_type(
                module,
                naga::TypeInner::Array {
                    base: *elem_ty,
                    size: naga::ArraySize::Constant(NonZeroU32::new(n_u32).expect("non-zero")),
                    stride: *stride,
                },
                None,
            );
            let arr_lv = func.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("_reroll_arg_{start}_{j}")),
                    ty: arr_ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            let arr_ptr = func.expressions.append(
                naga::Expression::LocalVariable(arr_lv),
                naga::Span::UNDEFINED,
            );
            let compose = func.expressions.append(
                naga::Expression::Compose {
                    ty: arr_ty,
                    components: values.clone(),
                },
                naga::Span::UNDEFINED,
            );
            out_stmts.push(naga::Statement::Emit(naga::Range::new_from_bounds(
                compose, compose,
            )));
            out_stmts.push(naga::Statement::Store {
                pointer: arr_ptr,
                value: compose,
            });
            varying_locals.insert(j, arr_ptr);
        }
    }

    // Build loop body: `if (_i >= N) { break; } _acc = fn(...);`
    let mut loop_body = naga::Block::new();
    let i_val = func
        .expressions
        .append(naga::Expression::Load { pointer: idx_ptr }, naga::Span::UNDEFINED);
    let done_cmp = func.expressions.append(
        naga::Expression::Binary {
            op: naga::BinaryOperator::GreaterEqual,
            left: i_val,
            right: trip_u32,
        },
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(i_val, done_cmp)),
        naga::Span::UNDEFINED,
    );
    let mut break_blk = naga::Block::new();
    break_blk.push(naga::Statement::Break, naga::Span::UNDEFINED);
    loop_body.push(
        naga::Statement::If {
            condition: done_cmp,
            accept: break_blk,
            reject: naga::Block::new(),
        },
        naga::Span::UNDEFINED,
    );

    let mut loop_call_args = Vec::with_capacity(num_args);
    let mut emit_first: Option<naga::Handle<naga::Expression>> = None;
    let mut emit_last: Option<naga::Handle<naga::Expression>> = None;
    let mut record_emit = |h: naga::Handle<naga::Expression>| {
        if emit_first.is_none() {
            emit_first = Some(h);
        }
        emit_last = Some(h);
    };

    for (j, plan) in plans.iter().enumerate() {
        match plan {
            ArgPlan::Accumulator => {
                let acc_val = func.expressions.append(
                    naga::Expression::Load { pointer: acc_ptr },
                    naga::Span::UNDEFINED,
                );
                record_emit(acc_val);
                loop_call_args.push(acc_val);
            }
            ArgPlan::Invariant(h) => {
                loop_call_args.push(*h);
            }
            ArgPlan::Varying { .. } => {
                let arr_ptr = varying_locals[&j];
                let elem_ptr = func.expressions.append(
                    naga::Expression::Access {
                        base: arr_ptr,
                        index: i_val,
                    },
                    naga::Span::UNDEFINED,
                );
                let elem_val = func.expressions.append(
                    naga::Expression::Load { pointer: elem_ptr },
                    naga::Span::UNDEFINED,
                );
                record_emit(elem_ptr);
                record_emit(elem_val);
                loop_call_args.push(elem_val);
            }
        }
    }
    if let (Some(lo), Some(hi)) = (emit_first, emit_last) {
        loop_body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(lo, hi)),
            naga::Span::UNDEFINED,
        );
    }

    let loop_call_res = func.expressions.append(
        naga::Expression::CallResult(target_fn),
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Call {
            function: target_fn,
            arguments: loop_call_args,
            result: Some(loop_call_res),
        },
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Store {
            pointer: acc_ptr,
            value: loop_call_res,
        },
        naga::Span::UNDEFINED,
    );

    // Continuing block: `_i = _i + 1u;`
    let mut continuing = naga::Block::new();
    let i_cur = func
        .expressions
        .append(naga::Expression::Load { pointer: idx_ptr }, naga::Span::UNDEFINED);
    let i_next = func.expressions.append(
        naga::Expression::Binary {
            op: naga::BinaryOperator::Add,
            left: i_cur,
            right: one_u32,
        },
        naga::Span::UNDEFINED,
    );
    continuing.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(i_cur, i_next)),
        naga::Span::UNDEFINED,
    );
    continuing.push(
        naga::Statement::Store {
            pointer: idx_ptr,
            value: i_next,
        },
        naga::Span::UNDEFINED,
    );

    out_stmts.push(naga::Statement::Loop {
        body: loop_body,
        continuing,
        break_if: None,
    });

    let final_acc = func
        .expressions
        .append(naga::Expression::Load { pointer: acc_ptr }, naga::Span::UNDEFINED);
    out_stmts.push(naga::Statement::Emit(naga::Range::new_from_bounds(
        final_acc, final_acc,
    )));
    let last_old_res = calls.last()?.res;
    rewrites.insert(last_old_res, final_acc);
    for call in &calls {
        func.expressions[call.res] = naga::Expression::ZeroValue(ret_ty);
    }

    Some((last_call_end, out_stmts))
}

fn for_each_child_expr(expr: &naga::Expression, f: &mut impl FnMut(naga::Handle<naga::Expression>)) {
    match expr {
        naga::Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
        }
        naga::Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        naga::Expression::AccessIndex { base, .. } => f(*base),
        naga::Expression::Splat { value, .. } => f(*value),
        naga::Expression::Swizzle { vector, .. } => f(*vector),
        naga::Expression::Load { pointer } => f(*pointer),
        naga::Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            f(*image);
            f(*sampler);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(o) = *offset {
                f(o);
            }
            match *level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
                _ => {}
            }
            if let Some(d) = *depth_ref {
                f(d);
            }
        }
        naga::Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(s) = *sample {
                f(s);
            }
            if let Some(l) = *level {
                f(l);
            }
        }
        naga::Expression::ImageQuery { image, query } => {
            f(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = *query {
                f(l);
            }
        }
        naga::Expression::Unary { expr: e, .. } => f(*e),
        naga::Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        naga::Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        naga::Expression::Derivative { expr: e, .. } => f(*e),
        naga::Expression::Relational { argument, .. } => f(*argument),
        naga::Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a) = *arg1 {
                f(a);
            }
            if let Some(a) = *arg2 {
                f(a);
            }
            if let Some(a) = *arg3 {
                f(a);
            }
        }
        naga::Expression::As { expr: e, .. } => f(*e),
        naga::Expression::ArrayLength(e) => f(*e),
        _ => {}
    }
}

fn count_expr_uses_in_fn(
    func: &naga::Function,
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
) {
    for (_, expr) in func.expressions.iter() {
        for_each_child_expr(expr, &mut |h| {
            *counts.entry(h).or_insert(0) += 1;
        });
    }
    count_expr_uses_in_block(&func.body, counts);
}

fn bump_count(
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
    h: naga::Handle<naga::Expression>,
) {
    *counts.entry(h).or_insert(0) += 1;
}

fn count_expr_uses_in_block(
    block: &naga::Block,
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(b) => count_expr_uses_in_block(b, counts),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                bump_count(counts, *condition);
                count_expr_uses_in_block(accept, counts);
                count_expr_uses_in_block(reject, counts);
            }
            naga::Statement::Switch { selector, cases } => {
                bump_count(counts, *selector);
                for c in cases {
                    count_expr_uses_in_block(&c.body, counts);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                count_expr_uses_in_block(body, counts);
                count_expr_uses_in_block(continuing, counts);
                if let Some(bi) = *break_if {
                    bump_count(counts, bi);
                }
            }
            naga::Statement::Return { value: Some(v) } => bump_count(counts, *v),
            naga::Statement::Store { pointer, value } => {
                bump_count(counts, *pointer);
                bump_count(counts, *value);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                bump_count(counts, *image);
                bump_count(counts, *coordinate);
                if let Some(a) = *array_index {
                    bump_count(counts, a);
                }
                bump_count(counts, *value);
            }
            naga::Statement::Atomic {
                pointer,
                value,
                result,
                ..
            } => {
                bump_count(counts, *pointer);
                bump_count(counts, *value);
                if let Some(r) = *result {
                    bump_count(counts, r);
                }
            }
            naga::Statement::Call { arguments, .. } => {
                for &a in arguments {
                    bump_count(counts, a);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_expr_handles_in_fn(
    func: &mut naga::Function,
    rewrites: &HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) {
    let map = |h: &mut naga::Handle<naga::Expression>| {
        if let Some(&new_h) = rewrites.get(h) {
            *h = new_h;
        }
    };
    for (_, expr) in func.expressions.iter_mut() {
        match expr {
            naga::Expression::Compose { components, .. } => {
                for c in components.iter_mut() {
                    map(c);
                }
            }
            naga::Expression::Access { base, index } => {
                map(base);
                map(index);
            }
            naga::Expression::AccessIndex { base, .. } => map(base),
            naga::Expression::Splat { value, .. } => map(value),
            naga::Expression::Swizzle { vector, .. } => map(vector),
            naga::Expression::Load { pointer } => map(pointer),
            naga::Expression::ImageSample {
                image,
                sampler,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                ..
            } => {
                map(image);
                map(sampler);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                if let Some(o) = offset {
                    map(o);
                }
                match level {
                    naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => map(e),
                    naga::SampleLevel::Gradient { x, y } => {
                        map(x);
                        map(y);
                    }
                    _ => {}
                }
                if let Some(d) = depth_ref {
                    map(d);
                }
            }
            naga::Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                map(image);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                if let Some(s) = sample {
                    map(s);
                }
                if let Some(l) = level {
                    map(l);
                }
            }
            naga::Expression::ImageQuery { image, query } => {
                map(image);
                if let naga::ImageQuery::Size { level: Some(l) } = query {
                    map(l);
                }
            }
            naga::Expression::Unary { expr: e, .. } => map(e),
            naga::Expression::Binary { left, right, .. } => {
                map(left);
                map(right);
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                map(condition);
                map(accept);
                map(reject);
            }
            naga::Expression::Derivative { expr: e, .. } => map(e),
            naga::Expression::Relational { argument, .. } => map(argument),
            naga::Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                map(arg);
                if let Some(a) = arg1 {
                    map(a);
                }
                if let Some(a) = arg2 {
                    map(a);
                }
                if let Some(a) = arg3 {
                    map(a);
                }
            }
            naga::Expression::As { expr: e, .. } => map(e),
            naga::Expression::ArrayLength(e) => map(e),
            _ => {}
        }
    }
    rewrite_expr_handles_in_block(&mut func.body, rewrites);
}

fn rewrite_expr_handles_in_block(
    block: &mut naga::Block,
    rewrites: &HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) {
    let map = |h: &mut naga::Handle<naga::Expression>| {
        if let Some(&new_h) = rewrites.get(h) {
            *h = new_h;
        }
    };
    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::Block(b) => rewrite_expr_handles_in_block(b, rewrites),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                map(condition);
                rewrite_expr_handles_in_block(accept, rewrites);
                rewrite_expr_handles_in_block(reject, rewrites);
            }
            naga::Statement::Switch { selector, cases } => {
                map(selector);
                for c in cases.iter_mut() {
                    rewrite_expr_handles_in_block(&mut c.body, rewrites);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                rewrite_expr_handles_in_block(body, rewrites);
                rewrite_expr_handles_in_block(continuing, rewrites);
                if let Some(bi) = break_if {
                    map(bi);
                }
            }
            naga::Statement::Return { value: Some(v) } => map(v),
            naga::Statement::Store { pointer, value } => {
                map(pointer);
                map(value);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                map(image);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                map(value);
            }
            naga::Statement::Atomic { pointer, value, .. } => {
                map(pointer);
                map(value);
            }
            naga::Statement::Call { arguments, .. } => {
                for a in arguments.iter_mut() {
                    map(a);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_calls_and_loops(block: &naga::Block) -> (usize, usize) {
        let mut calls = 0;
        let mut loops = 0;
        for stmt in block.iter() {
            match stmt {
                naga::Statement::Call { .. } => calls += 1,
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    loops += 1;
                    let (bc, bl) = count_calls_and_loops(body);
                    let (cc, cl) = count_calls_and_loops(continuing);
                    calls += bc + cc;
                    loops += bl + cl;
                }
                naga::Statement::Block(b) => {
                    let (c, l) = count_calls_and_loops(b);
                    calls += c;
                    loops += l;
                }
                naga::Statement::If { accept, reject, .. } => {
                    let (ac, al) = count_calls_and_loops(accept);
                    let (rc, rl) = count_calls_and_loops(reject);
                    calls += ac + rc;
                    loops += al + rl;
                }
                naga::Statement::Switch { cases, .. } => {
                    for case in cases {
                        let (cc, cl) = count_calls_and_loops(&case.body);
                        calls += cc;
                        loops += cl;
                    }
                }
                _ => {}
            }
        }
        (calls, loops)
    }

    fn build_helper_fn(
        ty_f32: naga::Handle<naga::Type>,
        extra_ty: Option<naga::Handle<naga::Type>>,
        num_ops: usize,
    ) -> naga::Function {
        let mut helper = naga::Function {
            name: Some("eval_filter".to_string()),
            result: Some(naga::FunctionResult {
                ty: ty_f32,
                binding: None,
            }),
            ..Default::default()
        };
        helper.arguments.push(naga::FunctionArgument {
            name: Some("acc".to_string()),
            ty: ty_f32,
            binding: None,
        });
        helper.arguments.push(naga::FunctionArgument {
            name: Some("inv".to_string()),
            ty: ty_f32,
            binding: None,
        });
        helper.arguments.push(naga::FunctionArgument {
            name: Some("weight".to_string()),
            ty: extra_ty.unwrap_or(ty_f32),
            binding: None,
        });

        let a_acc = helper
            .expressions
            .append(naga::Expression::FunctionArgument(0), naga::Span::UNDEFINED);
        let a_inv = helper
            .expressions
            .append(naga::Expression::FunctionArgument(1), naga::Span::UNDEFINED);
        let a_var = helper
            .expressions
            .append(naga::Expression::FunctionArgument(2), naga::Span::UNDEFINED);

        let tmp_lv = helper.local_variables.append(
            naga::LocalVariable {
                name: Some("tmp".to_string()),
                ty: ty_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let tmp_ptr = helper
            .expressions
            .append(naga::Expression::LocalVariable(tmp_lv), naga::Span::UNDEFINED);

        let rhs = if extra_ty.is_some() {
            let zero = helper.expressions.append(
                naga::Expression::Literal(naga::Literal::F32(0.0)),
                naga::Span::UNDEFINED,
            );
            let sel = helper.expressions.append(
                naga::Expression::Select {
                    condition: a_var,
                    accept: a_inv,
                    reject: zero,
                },
                naga::Span::UNDEFINED,
            );
            helper.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(sel, sel)),
                naga::Span::UNDEFINED,
            );
            sel
        } else {
            let mul = helper.expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: a_inv,
                    right: a_var,
                },
                naga::Span::UNDEFINED,
            );
            helper.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(mul, mul)),
                naga::Span::UNDEFINED,
            );
            mul
        };

        helper.body.push(
            naga::Statement::Store {
                pointer: tmp_ptr,
                value: a_acc,
            },
            naga::Span::UNDEFINED,
        );

        let pairs = num_ops.div_ceil(2);
        for _ in 0..pairs {
            let cur = helper.expressions.append(
                naga::Expression::Load { pointer: tmp_ptr },
                naga::Span::UNDEFINED,
            );
            let add = helper.expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: cur,
                    right: rhs,
                },
                naga::Span::UNDEFINED,
            );
            helper.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(cur, add)),
                naga::Span::UNDEFINED,
            );
            helper.body.push(
                naga::Statement::Store {
                    pointer: tmp_ptr,
                    value: add,
                },
                naga::Span::UNDEFINED,
            );
        }

        let res = helper.expressions.append(
            naga::Expression::Load { pointer: tmp_ptr },
            naga::Span::UNDEFINED,
        );
        helper.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(res, res)),
            naga::Span::UNDEFINED,
        );
        helper.body.push(
            naga::Statement::Return { value: Some(res) },
            naga::Span::UNDEFINED,
        );
        helper
    }

    fn build_caller_module(
        helper_ops: usize,
        num_calls: usize,
        chained: bool,
        duplicate_intermediate_use: bool,
        varying_bool: bool,
    ) -> (
        naga::Module,
        naga::Function,
        naga::Handle<naga::Type>,
    ) {
        let mut module = naga::Module::default();
        let ty_u32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::U32), None);
        let ty_f32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::F32), None);
        let ty_bool = add_type(
            &mut module,
            naga::TypeInner::Scalar(naga::Scalar::BOOL),
            None,
        );
        let ty_arr_f32 = add_type(
            &mut module,
            naga::TypeInner::Array {
                base: ty_f32,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
            None,
        );

        let out_global = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("out_buf".to_string()),
                space: naga::AddressSpace::Storage {
                    access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
                },
                binding: Some(naga::ResourceBinding {
                    group: 0,
                    binding: 0,
                }),
                ty: ty_arr_f32,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );

        let helper = build_helper_fn(ty_f32, varying_bool.then_some(ty_bool), helper_ops);
        let helper_handle = module.functions.append(helper, naga::Span::UNDEFINED);

        let mut caller = naga::Function {
            name: Some("main".to_string()),
            ..Default::default()
        };
        let buf_ptr = caller.expressions.append(
            naga::Expression::GlobalVariable(out_global),
            naga::Span::UNDEFINED,
        );
        let idx0 = caller.expressions.append(
            naga::Expression::Literal(naga::Literal::U32(0)),
            naga::Span::UNDEFINED,
        );
        let elem0_ptr = caller.expressions.append(
            naga::Expression::Access {
                base: buf_ptr,
                index: idx0,
            },
            naga::Span::UNDEFINED,
        );
        let init_val = caller.expressions.append(
            naga::Expression::Load { pointer: elem0_ptr },
            naga::Span::UNDEFINED,
        );
        caller.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(elem0_ptr, init_val)),
            naga::Span::UNDEFINED,
        );

        let inv_arg = caller.expressions.append(
            naga::Expression::Literal(naga::Literal::F32(0.5)),
            naga::Span::UNDEFINED,
        );

        let mut acc = init_val;
        let mut first_res = None;
        for k in 0..num_calls {
            let var_arg = if varying_bool {
                caller.expressions.append(
                    naga::Expression::Literal(naga::Literal::Bool(k % 2 == 0)),
                    naga::Span::UNDEFINED,
                )
            } else {
                caller.expressions.append(
                    naga::Expression::Literal(naga::Literal::F32((k + 1) as f32)),
                    naga::Span::UNDEFINED,
                )
            };
            let call_res = caller.expressions.append(
                naga::Expression::CallResult(helper_handle),
                naga::Span::UNDEFINED,
            );
            let acc_input = if chained { acc } else { init_val };
            caller.body.push(
                naga::Statement::Call {
                    function: helper_handle,
                    arguments: vec![acc_input, inv_arg, var_arg],
                    result: Some(call_res),
                },
                naga::Span::UNDEFINED,
            );
            if first_res.is_none() {
                first_res = Some(call_res);
            }
            acc = call_res;
        }

        let final_val = if duplicate_intermediate_use {
            let sum = caller.expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: acc,
                    right: first_res.expect("at least one call"),
                },
                naga::Span::UNDEFINED,
            );
            caller.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(sum, sum)),
                naga::Span::UNDEFINED,
            );
            sum
        } else {
            acc
        };

        caller.body.push(
            naga::Statement::Store {
                pointer: elem0_ptr,
                value: final_val,
            },
            naga::Span::UNDEFINED,
        );

        (module, caller, ty_u32)
    }

    fn validate_entry_module(mut module: naga::Module, caller: naga::Function) -> String {
        module.entry_points.push(naga::EntryPoint {
            name: "main".to_string(),
            stage: naga::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: caller,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let info = validator
            .validate(&module)
            .expect("rerolled Naga module must pass validation");
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emission must succeed")
    }

    #[test]
    fn rerolls_chained_calls_to_large_helper_into_single_loop_call() {
        let (mut module, mut caller, ty_u32) =
            build_caller_module(REROLL_MIN_CALLEE_EXPRS, 4, true, false, false);
        assert_eq!(count_calls_and_loops(&caller.body), (4, 0));

        let changed = reroll_chained_helper_calls(&mut module, &mut caller, ty_u32);
        assert!(changed, "expected 4 chained calls to large helper to reroll");
        assert_eq!(
            count_calls_and_loops(&caller.body),
            (1, 1),
            "expected a single Loop containing a single Call"
        );
        // Expect accumulator local, loop index local, and one varying-argument array local.
        assert_eq!(caller.local_variables.len(), 3);

        let wgsl = validate_entry_module(module, caller);
        assert!(wgsl.contains("loop {"), "expected WGSL loop:\n{wgsl}");
        assert!(
            wgsl.contains("_reroll_arg_"),
            "expected varying argument array in WGSL:\n{wgsl}"
        );
    }

    #[test]
    fn leaves_tiny_short_non_chained_and_incompatible_calls_untouched() {
        // 1. Tiny callee below REROLL_MIN_CALLEE_EXPRS.
        let (mut module, mut caller, ty_u32) = build_caller_module(8, 4, true, false, false);
        assert!(!reroll_chained_helper_calls(&mut module, &mut caller, ty_u32));
        assert_eq!(count_calls_and_loops(&caller.body), (4, 0));
        validate_entry_module(module, caller);

        // 2. Chain shorter than REROLL_MIN_CHAIN_LEN.
        let (mut module, mut caller, ty_u32) =
            build_caller_module(REROLL_MIN_CALLEE_EXPRS, 2, true, false, false);
        assert!(!reroll_chained_helper_calls(&mut module, &mut caller, ty_u32));
        assert_eq!(count_calls_and_loops(&caller.body), (2, 0));
        validate_entry_module(module, caller);

        // 3. Non-chained calls (all read initial value rather than previous result).
        let (mut module, mut caller, ty_u32) =
            build_caller_module(REROLL_MIN_CALLEE_EXPRS, 4, false, false, false);
        assert!(!reroll_chained_helper_calls(&mut module, &mut caller, ty_u32));
        assert_eq!(count_calls_and_loops(&caller.body), (4, 0));
        validate_entry_module(module, caller);

        // 4. Intermediate call result consumed more than once (leaving no >= 3 valid chain).
        let (mut module, mut caller, ty_u32) =
            build_caller_module(REROLL_MIN_CALLEE_EXPRS, 3, true, true, false);
        assert!(!reroll_chained_helper_calls(&mut module, &mut caller, ty_u32));
        assert_eq!(count_calls_and_loops(&caller.body), (3, 0));
        validate_entry_module(module, caller);

        // 5. Incompatible varying parameter type (bool cannot be stored in an array local).
        let (mut module, mut caller, ty_u32) =
            build_caller_module(REROLL_MIN_CALLEE_EXPRS, 4, true, false, true);
        assert!(!reroll_chained_helper_calls(&mut module, &mut caller, ty_u32));
        assert_eq!(count_calls_and_loops(&caller.body), (4, 0));
        validate_entry_module(module, caller);
    }
}
