// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! CFG analysis (dominators, post-dominators, natural loops) and structured
//! control-flow tree construction with a safe state-machine fallback for
//! irreducible or complex multi-exit CFGs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::air_ir::{AirBasicBlock, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind, BlockId, ValueId};
use crate::error::AirError;

const MAX_STRUCTURIZE_DEPTH: usize = 48;

#[derive(Debug, Clone)]
pub struct LoopInfo {
    pub header: BlockId,
    pub body: BTreeSet<BlockId>,
    pub latches: Vec<BlockId>,
    pub exits: BTreeSet<BlockId>,
}

#[derive(Debug, Clone)]
pub struct CfgInfo {
    pub num_blocks: usize,
    pub succs: Vec<Vec<BlockId>>,
    pub preds: Vec<Vec<BlockId>>,
    pub reachable: Vec<bool>,
    pub rpo: Vec<BlockId>,
    pub rpo_idx: Vec<usize>,
    pub idom: Vec<Option<BlockId>>,
    pub ipdom: Vec<Option<BlockId>>,
    pub loops: BTreeMap<BlockId, LoopInfo>,
}

#[derive(Debug, Clone)]
pub enum StructuredNode {
    BasicBlock(BlockId),
    PhiEdge {
        from: BlockId,
        to: BlockId,
    },
    If {
        cond_val: ValueId,
        then_body: Vec<StructuredNode>,
        else_body: Vec<StructuredNode>,
    },
    Switch {
        cond_val: ValueId,
        cases: Vec<(Vec<u64>, Vec<StructuredNode>)>,
        default_body: Vec<StructuredNode>,
    },
    Loop {
        header: BlockId,
        body: Vec<StructuredNode>,
    },
    Break,
    Continue,
    Return(Option<ValueId>),
    /// Universal fallback for irreducible CFGs or complex multi-exit loops.
    StateMachine {
        entry: BlockId,
        blocks: Vec<BlockId>,
    },
}

/// Simplify LLVM correlated loop-cleanup diamonds before CFG analysis.
///
/// Matches the common LLVM pattern:
/// ```text
///   D: br i1 %cond, label %C, label %B
///   B: ... ; br label %C          (sole pred of B is D)
///   C: %p = phi [v_d, %D], [v_b, %B] ; br i1 %cond, label %X, label %Y
/// ```
/// (and the symmetric case where `false_dest == C` and `true_dest == B`),
/// where `C` has only predecessors `{D, B}`, contains only `Phi` instructions
/// before its terminator, and `C`'s PHI results are only consumed by PHIs in
/// `X` and `Y` along incoming edges from `C`.
///
/// Threading `D -> X` (or `Y`) and `B -> Y` (or `X`) removes the redundant
/// branch test and intermediate PHI copies inside hot loops (such as
/// `while (iter < N) { if (escape) break; ... }`).
pub fn simplify_correlated_branches(func: &mut AirFunction) {
    let n = func.blocks.len();
    if n < 3 {
        return;
    }

    // Iterate to a small bounded fixpoint (handles nested correlated cleanups).
    for _pass in 0..8 {
        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for (bi, bb) in func.blocks.iter().enumerate() {
            if let Some(term) = bb.insts.last() {
                let mut add = |dst: BlockId| {
                    if dst < n && !preds[dst].contains(&bi) {
                        preds[dst].push(bi);
                    }
                };
                match term {
                    AirInst::Br { dest } => add(*dest),
                    AirInst::CondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        add(*true_dest);
                        add(*false_dest);
                    }
                    AirInst::Switch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        add(*default_dest);
                        for &(_, dst) in cases {
                            add(dst);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut changed = false;
        for c in 1..n {
            if preds[c].len() != 2 {
                continue;
            }
            let c_bb = &func.blocks[c];
            let Some(&AirInst::CondBr {
                cond: c_cond,
                true_dest: c_true,
                false_dest: c_false,
            }) = c_bb.insts.last()
            else {
                continue;
            };
            if c_true == c || c_false == c || c_true == c_false || c_true >= n || c_false >= n {
                continue;
            }
            // All non-terminator instructions in `c` must be `Phi`.
            if !c_bb.insts[..c_bb.insts.len() - 1]
                .iter()
                .all(|i| matches!(i, AirInst::Phi { .. }))
            {
                continue;
            }

            // Identify `(d, b, d_direct_is_true)` among the two predecessors of `c`.
            let p0 = preds[c][0];
            let p1 = preds[c][1];
            let check_pair = |d: BlockId, b: BlockId| -> Option<bool> {
                if d == c || b == c || d == b {
                    return None;
                }
                let Some(&AirInst::CondBr {
                    cond: d_cond,
                    true_dest: d_t,
                    false_dest: d_f,
                }) = func.blocks[d].insts.last()
                else {
                    return None;
                };
                if d_cond != c_cond || d_t == d_f {
                    return None;
                }
                if preds[b].len() != 1 || preds[b][0] != d {
                    return None;
                }
                if !matches!(func.blocks[b].insts.last(), Some(AirInst::Br { dest }) if *dest == c)
                {
                    return None;
                }
                if d_t == c && d_f == b {
                    Some(true)
                } else if d_f == c && d_t == b {
                    Some(false)
                } else {
                    None
                }
            };

            let Some((d, b, d_direct_is_true)) = check_pair(p0, p1)
                .map(|t| (p0, p1, t))
                .or_else(|| check_pair(p1, p0).map(|t| (p1, p0, t)))
            else {
                continue;
            };

            let d_target = if d_direct_is_true { c_true } else { c_false };
            let b_target = if d_direct_is_true { c_false } else { c_true };

            // Avoid creating duplicate predecessor edges into `d_target` or `b_target`.
            if preds[d_target].contains(&d) || preds[b_target].contains(&b) {
                continue;
            }

            // Collect `c`'s PHI mappings: phi_result -> (val_from_d, val_from_b).
            let mut c_phi_map: BTreeMap<ValueId, (ValueId, ValueId)> = BTreeMap::new();
            let mut phi_ok = true;
            for inst in &func.blocks[c].insts[..func.blocks[c].insts.len() - 1] {
                if let AirInst::Phi {
                    result, incoming, ..
                } = inst
                {
                    let mut vd = None;
                    let mut vb = None;
                    for &(v, from) in incoming {
                        if from == d {
                            vd = Some(v);
                        } else if from == b {
                            vb = Some(v);
                        }
                    }
                    match (vd, vb) {
                        (Some(x), Some(y)) => {
                            c_phi_map.insert(*result, (x, y));
                        }
                        _ => {
                            phi_ok = false;
                            break;
                        }
                    }
                }
            }
            if !phi_ok {
                continue;
            }

            // Ensure none of `c`'s PHI results are used outside PHIs in `d_target`/`b_target`
            // along incoming edge `c`.
            if !c_phi_map.is_empty() {
                let mut invalid_use = false;
                'check_uses: for (bi, bb) in func.blocks.iter().enumerate() {
                    if bi == c {
                        continue;
                    }
                    for inst in &bb.insts {
                        if let AirInst::Phi { incoming, .. } = inst {
                            for &(v, from) in incoming {
                                if c_phi_map.contains_key(&v)
                                    && !((bi == d_target || bi == b_target) && from == c)
                                {
                                    invalid_use = true;
                                    break 'check_uses;
                                }
                            }
                        } else if inst_uses_any(inst, &c_phi_map) {
                            invalid_use = true;
                            break 'check_uses;
                        }
                    }
                }
                if invalid_use {
                    continue;
                }
            }

            // Rewrite PHIs in `d_target` (edge `c` -> edge `d`) and `b_target` (edge `c` -> edge `b`).
            for inst in &mut func.blocks[d_target].insts {
                if let AirInst::Phi { incoming, .. } = inst {
                    for (v, from) in incoming.iter_mut() {
                        if *from == c {
                            *from = d;
                            if let Some(&(vd, _)) = c_phi_map.get(v) {
                                *v = vd;
                            }
                        }
                    }
                }
            }
            for inst in &mut func.blocks[b_target].insts {
                if let AirInst::Phi { incoming, .. } = inst {
                    for (v, from) in incoming.iter_mut() {
                        if *from == c {
                            *from = b;
                            if let Some(&(_, vb)) = c_phi_map.get(v) {
                                *v = vb;
                            }
                        }
                    }
                }
            }

            // Rewrite terminators of `d` and `b`.
            if let Some(AirInst::CondBr {
                true_dest,
                false_dest,
                ..
            }) = func.blocks[d].insts.last_mut()
            {
                if d_direct_is_true {
                    *true_dest = d_target;
                } else {
                    *false_dest = d_target;
                }
            }
            if let Some(AirInst::Br { dest }) = func.blocks[b].insts.last_mut() {
                *dest = b_target;
            }
            // Clear unreachable `c` so dead PHIs never confuse downstream passes.
            func.blocks[c].insts.clear();
            func.blocks[c].insts.push(AirInst::Unreachable);
            changed = true;
            break;
        }
        if !changed {
            break;
        }
    }
}

/// Normalize short-circuit `if (c1 || c2) { T } else { F }` diamonds by inserting a tiny
/// merge block `M` between `(A, B)` and `(T, F)` so `CfgInfo::structurize` emits `T` once
/// instead of duplicating `T` across both branches of `A`.
///
/// Matches:
/// ```text
///   A: ...; CondBr(c1, T, B)   (or CondBr(c1, B, T))
///   B: ...; CondBr(c2, T, F)   (or CondBr(c2, F, T))  [sole pred of B is A, no Phis in B]
/// ```
/// when `T` is non-trivial and no instruction defined in `B` is used directly outside `B`
/// (except through `Phi` edges from `B` in `T` or `F`).
pub fn merge_short_circuit_branches(air: &AirModule, func: &mut AirFunction) {
    let mod_val_len = air.module_values.len();
    for _pass in 0..16 {
        let n = func.blocks.len();
        if n < 4 {
            return;
        }
        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for (bi, bb) in func.blocks.iter().enumerate() {
            if let Some(term) = bb.insts.last() {
                let mut add = |dst: BlockId| {
                    if dst < n && !preds[dst].contains(&bi) {
                        preds[dst].push(bi);
                    }
                };
                match term {
                    AirInst::Br { dest } => add(*dest),
                    AirInst::CondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        add(*true_dest);
                        add(*false_dest);
                    }
                    AirInst::Switch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        add(*default_dest);
                        for &(_, dst) in cases {
                            add(dst);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut merged = false;
        for a in 0..n {
            let Some(&AirInst::CondBr {
                true_dest: at,
                false_dest: af,
                ..
            }) = func.blocks[a].insts.last()
            else {
                continue;
            };
            if at == af || at >= n || af >= n {
                continue;
            }
            let candidates = [(at, af, true), (af, at, false)];
            for (t, b, a_to_t_on_true) in candidates {
                if b == a || b == t || preds[b].len() != 1 || preds[b][0] != a {
                    continue;
                }
                if func.blocks[b]
                    .insts
                    .iter()
                    .any(|i| matches!(i, AirInst::Phi { .. }))
                {
                    continue;
                }
                let Some(&AirInst::CondBr {
                    cond: c2,
                    true_dest: bt,
                    false_dest: bf,
                }) = func.blocks[b].insts.last()
                else {
                    continue;
                };
                if bt == bf || bt >= n || bf >= n {
                    continue;
                }
                let (f, b_to_t_on_true) = if bt == t {
                    (bf, true)
                } else if bf == t {
                    (bt, false)
                } else {
                    continue;
                };
                if f == a || f == b || f == t {
                    continue;
                }
                // Only merge when `t` is non-trivial so tiny single-op branches stay direct.
                let t_nontrivial = func.blocks[t].insts.len() >= 8
                    || func.blocks[t]
                        .insts
                        .iter()
                        .any(|i| matches!(i, AirInst::Call { .. } | AirInst::CondBr { .. } | AirInst::Switch { .. }));
                if !t_nontrivial {
                    continue;
                }
                let Ok(c2_val) = air.resolve_value(func, c2) else {
                    continue;
                };
                let i1_ty = c2_val.ty;
                if !matches!(air.get_type(i1_ty), Ok(AirType::Int(1))) {
                    continue;
                }

                // Verify `t`'s PHIs have edges for both `a` and `b`, and `f`'s PHIs have no edge from `a`.
                let mut t_phis_ok = true;
                for inst in &func.blocks[t].insts {
                    if let AirInst::Phi { incoming, .. } = inst {
                        let has_a = incoming.iter().any(|&(_, p)| p == a);
                        let has_b = incoming.iter().any(|&(_, p)| p == b);
                        if !has_a || !has_b {
                            t_phis_ok = false;
                            break;
                        }
                    }
                }
                if !t_phis_ok {
                    continue;
                }
                let mut f_phis_ok = true;
                for inst in &func.blocks[f].insts {
                    if let AirInst::Phi { incoming, .. } = inst {
                        if incoming.iter().any(|&(_, p)| p == a) {
                            f_phis_ok = false;
                            break;
                        }
                    }
                }
                if !f_phis_ok {
                    continue;
                }

                // Ensure no instruction defined in `b` is used outside `b` (except in `t`/`f` PHIs from `b`).
                let mut b_defs: BTreeMap<ValueId, ()> = BTreeMap::new();
                for inst in &func.blocks[b].insts {
                    if let Some(res) = inst.result_id() {
                        b_defs.insert(res, ());
                    }
                }
                if !b_defs.is_empty() {
                    let mut escaped = false;
                    'escape_chk: for (bi, bb) in func.blocks.iter().enumerate() {
                        if bi == b {
                            continue;
                        }
                        for inst in &bb.insts {
                            if let AirInst::Phi { incoming, .. } = inst {
                                for &(v, from) in incoming {
                                    if b_defs.contains_key(&v)
                                        && !((bi == t || bi == f) && from == b)
                                    {
                                        escaped = true;
                                        break 'escape_chk;
                                    }
                                }
                            } else if inst_uses_any(inst, &b_defs) {
                                escaped = true;
                                break 'escape_chk;
                            }
                        }
                    }
                    if escaped {
                        continue;
                    }
                }

                // Perform the merge: allocate `const_take_t`, `cond_m`, and new block `m`.
                let m = func.blocks.len();
                let const_take_t = mod_val_len + func.local_values.len();
                func.local_values.push(AirValue {
                    ty: i1_ty,
                    kind: AirValueKind::Const(AirConst::Int(if b_to_t_on_true { 1 } else { 0 })),
                });
                let cond_m = mod_val_len + func.local_values.len();
                func.local_values.push(AirValue {
                    ty: i1_ty,
                    kind: AirValueKind::Inst,
                });

                let mut m_insts = Vec::new();
                m_insts.push(AirInst::Phi {
                    result: cond_m,
                    ty: i1_ty,
                    incoming: vec![(const_take_t, a), (c2, b)],
                });

                // Collapse `(a, b)` edges in `t`'s PHIs into a single edge from `m`.
                for inst in &mut func.blocks[t].insts {
                    if let AirInst::Phi { ty, incoming, .. } = inst {
                        let va = incoming.iter().find(|&&(_, p)| p == a).map(|&(v, _)| v);
                        let vb = incoming.iter().find(|&&(_, p)| p == b).map(|&(v, _)| v);
                        if let (Some(va), Some(vb)) = (va, vb) {
                            incoming.retain(|&(_, p)| p != a && p != b);
                            if va == vb {
                                incoming.push((va, m));
                            } else {
                                let phi_m = mod_val_len + func.local_values.len();
                                func.local_values.push(AirValue {
                                    ty: *ty,
                                    kind: AirValueKind::Inst,
                                });
                                m_insts.push(AirInst::Phi {
                                    result: phi_m,
                                    ty: *ty,
                                    incoming: vec![(va, a), (vb, b)],
                                });
                                incoming.push((phi_m, m));
                            }
                        }
                    }
                }
                // Redirect `f`'s PHIs from `b` to `m`.
                for inst in &mut func.blocks[f].insts {
                    if let AirInst::Phi { incoming, .. } = inst {
                        for (_, from) in incoming.iter_mut() {
                            if *from == b {
                                *from = m;
                            }
                        }
                    }
                }

                m_insts.push(AirInst::CondBr {
                    cond: cond_m,
                    true_dest: if b_to_t_on_true { t } else { f },
                    false_dest: if b_to_t_on_true { f } else { t },
                });
                func.blocks.push(AirBasicBlock { insts: m_insts });

                // Rewrite `a` and `b` terminators.
                if let Some(AirInst::CondBr {
                    true_dest,
                    false_dest,
                    ..
                }) = func.blocks[a].insts.last_mut()
                {
                    if a_to_t_on_true {
                        *true_dest = m;
                    } else {
                        *false_dest = m;
                    }
                }
                if let Some(term) = func.blocks[b].insts.last_mut() {
                    *term = AirInst::Br { dest: m };
                }

                merged = true;
                break;
            }
            if merged {
                break;
            }
        }
        if !merged {
            break;
        }
    }
}

fn inst_uses_any<V>(inst: &AirInst, set: &BTreeMap<ValueId, V>) -> bool {
    let has = |v: ValueId| set.contains_key(&v);
    match inst {
        AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => has(*lhs) || has(*rhs),
        AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => has(*operand),
        AirInst::Freeze { val, .. } => has(*val),
        AirInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } => has(*cond) || has(*true_val) || has(*false_val),
        AirInst::Load { ptr, .. } | AirInst::AtomicLoad { ptr, .. } => has(*ptr),
        AirInst::Store { val, ptr, .. } | AirInst::AtomicStore { val, ptr, .. } => {
            has(*val) || has(*ptr)
        }
        AirInst::AtomicRmw { ptr, val, .. } => has(*ptr) || has(*val),
        AirInst::Alloca { count, .. } => has(*count),
        AirInst::Gep { base, indices, .. } => has(*base) || indices.iter().copied().any(has),
        AirInst::ExtractElement { vec, index, .. } => has(*vec) || has(*index),
        AirInst::InsertElement {
            vec, elem, index, ..
        } => has(*vec) || has(*elem) || has(*index),
        AirInst::ShuffleVector { v1, v2, mask, .. } => has(*v1) || has(*v2) || has(*mask),
        AirInst::ExtractValue { agg, .. } => has(*agg),
        AirInst::InsertValue { agg, elem, .. } => has(*agg) || has(*elem),
        AirInst::Call { callee, args, .. } => has(*callee) || args.iter().copied().any(has),
        AirInst::Phi { incoming, .. } => incoming.iter().any(|&(v, _)| has(v)),
        AirInst::CondBr { cond, .. } | AirInst::Switch { cond, .. } => has(*cond),
        AirInst::Ret { val } => val.is_some_and(has),
        AirInst::Br { .. } | AirInst::Fence | AirInst::Unreachable => false,
    }
}

impl CfgInfo {
    pub fn analyze(func: &AirFunction) -> Result<Self, AirError> {
        let n = func.blocks.len();
        if n == 0 {
            return Err(AirError::Lower("function has no basic blocks".to_string()));
        }

        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];

        for (bi, bb) in func.blocks.iter().enumerate() {
            if let Some(term) = bb.insts.last() {
                let mut add_edge = |dst: BlockId| -> Result<(), AirError> {
                    if dst >= n {
                        return Err(AirError::Lower(format!(
                            "branch target block {dst} out of range ({n})"
                        )));
                    }
                    if !succs[bi].contains(&dst) {
                        succs[bi].push(dst);
                    }
                    if !preds[dst].contains(&bi) {
                        preds[dst].push(bi);
                    }
                    Ok(())
                };
                match term {
                    AirInst::Br { dest } => add_edge(*dest)?,
                    AirInst::CondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        add_edge(*true_dest)?;
                        add_edge(*false_dest)?;
                    }
                    AirInst::Switch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        add_edge(*default_dest)?;
                        for &(_, dst) in cases {
                            add_edge(dst)?;
                        }
                    }
                    AirInst::Ret { .. } | AirInst::Unreachable => {}
                    _ => {}
                }
            }
        }

        // Iterative DFS to compute reachability and RPO from block 0.
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(BlockId, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, next_idx)) = stack.last_mut() {
            let u_val = *u;
            if *next_idx < succs[u_val].len() {
                let v = succs[u_val][*next_idx];
                *next_idx += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(u_val);
                stack.pop();
            }
        }
        postorder.reverse();
        let rpo = postorder;
        let mut rpo_idx = vec![usize::MAX; n];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_idx[b] = idx;
        }
        let reachable = visited;

        // Filter preds to only reachable predecessors for dominator computation.
        let mut reach_preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &p in &preds[b] {
                if reachable[p] {
                    reach_preds[b].push(p);
                }
            }
        }

        let idom = compute_idom(n, 0, &rpo, &rpo_idx, &reach_preds);
        let ipdom = compute_ipdom(n, &rpo, &succs, &reach_preds, &reachable);

        // Identify natural loops via back-edges (u -> h where h dominates u).
        let mut loops: BTreeMap<BlockId, LoopInfo> = BTreeMap::new();
        for &u in &rpo {
            for &h in &succs[u] {
                if dominates_vec(&idom, h, u) {
                    let entry = loops.entry(h).or_insert_with(|| {
                        let mut body = BTreeSet::new();
                        body.insert(h);
                        LoopInfo {
                            header: h,
                            body,
                            latches: Vec::new(),
                            exits: BTreeSet::new(),
                        }
                    });
                    if !entry.latches.contains(&u) {
                        entry.latches.push(u);
                    }
                    let mut work = VecDeque::new();
                    if entry.body.insert(u) {
                        work.push_back(u);
                    }
                    while let Some(curr) = work.pop_front() {
                        if curr == h {
                            continue;
                        }
                        for &p in &reach_preds[curr] {
                            if entry.body.insert(p) {
                                work.push_back(p);
                            }
                        }
                    }
                }
            }
        }

        // Compute loop exits.
        for linfo in loops.values_mut() {
            for &b in &linfo.body {
                for &s in &succs[b] {
                    if !linfo.body.contains(&s) {
                        linfo.exits.insert(s);
                    }
                }
            }
        }

        Ok(Self {
            num_blocks: n,
            succs,
            preds: reach_preds,
            reachable,
            rpo,
            rpo_idx,
            idom,
            ipdom,
            loops,
        })
    }

    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        dominates_vec(&self.idom, a, b)
    }

    /// Structurize the function CFG into Naga-compatible structured statements,
    /// falling back to a state machine if the CFG is irreducible or exceeds
    /// structured nesting / duplication limits.
    pub fn structurize(&self, func: &AirFunction) -> Vec<StructuredNode> {
        // Check reducibility first: every DFS back-edge must target a dominator.
        if !self.is_reducible() {
            return vec![StructuredNode::StateMachine {
                entry: 0,
                blocks: self.rpo.clone(),
            }];
        }

        let budget = (self.rpo.len() * 4).max(256);
        let mut emitted_count = 0usize;
        match self.structurize_region(func, 0, None, None, false, 0, &mut emitted_count, budget) {
            Ok(nodes) => nodes,
            Err(()) => vec![StructuredNode::StateMachine {
                entry: 0,
                blocks: self.rpo.clone(),
            }],
        }
    }

    fn is_reducible(&self) -> bool {
        let n = self.num_blocks;
        // 0 = unvisited, 1 = on-stack, 2 = finished
        let mut color = vec![0u8; n];
        let mut stack: Vec<(BlockId, usize)> = vec![(0, 0)];
        color[0] = 1;
        while let Some((u, next_idx)) = stack.last_mut() {
            let u_val = *u;
            if *next_idx < self.succs[u_val].len() {
                let v = self.succs[u_val][*next_idx];
                *next_idx += 1;
                match color[v] {
                    0 => {
                        color[v] = 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        // Back-edge in DFS tree: reducible iff v dominates u_val.
                        if !self.dominates(v, u_val) {
                            return false;
                        }
                    }
                    _ => {}
                }
            } else {
                color[u_val] = 2;
                stack.pop();
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn structurize_region(
        &self,
        func: &AirFunction,
        start: BlockId,
        stop: Option<BlockId>,
        loop_ctx: Option<LoopCtx<'_>>,
        in_switch: bool,
        depth: usize,
        emitted_count: &mut usize,
        budget: usize,
    ) -> Result<Vec<StructuredNode>, ()> {
        if depth > MAX_STRUCTURIZE_DEPTH {
            return Err(());
        }
        let mut out = Vec::new();
        let mut cur = Some(start);
        let mut iter_guard = 0usize;
        let max_iters = self.num_blocks + 8;

        while let Some(b) = cur {
            if Some(b) == stop {
                break;
            }
            iter_guard += 1;
            if iter_guard > max_iters {
                return Err(());
            }
            *emitted_count += 1;
            if *emitted_count > budget {
                return Err(());
            }

            // Check if `b` is a natural loop header that we haven't entered yet.
            let entering_new_loop =
                self.loops.contains_key(&b) && loop_ctx.map(|c| c.header) != Some(b);
            if entering_new_loop {
                let linfo = &self.loops[&b];
                // Ensure the entire loop body stays inside any enclosing loop.
                if let Some(outer) = loop_ctx {
                    if !linfo.body.is_subset(outer.body) {
                        return Err(());
                    }
                }

                // Partition exits into trivial return blocks vs real continuation exits.
                let mut non_ret_exits: Vec<BlockId> = Vec::new();
                for &ex in &linfo.exits {
                    if !is_trivial_return_block(func, ex) {
                        non_ret_exits.push(ex);
                    }
                }
                let primary_exit = if linfo.exits.len() <= 1 {
                    linfo.exits.iter().next().copied()
                } else if non_ret_exits.len() == 1 {
                    Some(non_ret_exits[0])
                } else if non_ret_exits.is_empty() {
                    None
                } else {
                    match self.find_convergent_loop_exit(&non_ret_exits, &linfo.body, loop_ctx) {
                        Some(m) => Some(m),
                        None => return Err(()),
                    }
                };

                let inner_ctx = LoopCtx {
                    header: b,
                    exit: primary_exit,
                    body: &linfo.body,
                };
                // Entering a new inner loop resets `in_switch` because `break` now targets this loop.
                let body = self.structurize_region(
                    func,
                    b,
                    primary_exit,
                    Some(inner_ctx),
                    false,
                    depth + 1,
                    emitted_count,
                    budget,
                )?;
                out.push(StructuredNode::Loop { header: b, body });

                // Continue after the loop at `primary_exit` if it stays inside our outer region.
                if let Some(ex) = primary_exit {
                    if Some(ex) == stop {
                        break;
                    }
                    if let Some(outer) = loop_ctx {
                        if ex == outer.header {
                            out.push(StructuredNode::Continue);
                            break;
                        }
                        if Some(ex) == outer.exit {
                            if in_switch {
                                return Err(());
                            }
                            out.push(StructuredNode::Break);
                            break;
                        }
                        if !outer.body.contains(&ex) {
                            return Err(());
                        }
                    }
                    cur = Some(ex);
                } else {
                    // Infinite / return-only loop: nothing follows.
                    break;
                }
                continue;
            }

            // Emit basic block `b`.
            out.push(StructuredNode::BasicBlock(b));

            let term = match func.blocks[b].insts.last() {
                Some(t) => t,
                None => {
                    out.push(StructuredNode::Return(None));
                    break;
                }
            };

            match term {
                AirInst::Ret { val } => {
                    out.push(StructuredNode::Return(*val));
                    break;
                }
                AirInst::Unreachable => {
                    out.push(StructuredNode::Return(None));
                    break;
                }
                AirInst::Br { dest } => {
                    let dst = *dest;
                    out.push(StructuredNode::PhiEdge { from: b, to: dst });
                    if let Some(ctx) = loop_ctx {
                        if dst == ctx.header {
                            out.push(StructuredNode::Continue);
                            break;
                        }
                        if Some(dst) == ctx.exit {
                            if in_switch {
                                return Err(());
                            }
                            out.push(StructuredNode::Break);
                            break;
                        }
                        if !ctx.body.contains(&dst) {
                            if is_trivial_return_block(func, dst) {
                                out.push(StructuredNode::BasicBlock(dst));
                                out.push(StructuredNode::Return(block_ret_val(func, dst)));
                                break;
                            }
                            if !in_switch {
                                if let Some(ex) = ctx.exit {
                                    if self.is_acyclic_exit_tail(dst, ex, ctx.body) {
                                        let sub = self.structurize_region(
                                            func,
                                            dst,
                                            Some(ex),
                                            None,
                                            false,
                                            depth + 1,
                                            emitted_count,
                                            budget,
                                        )?;
                                        let terminates = nodes_end_with_jump(&sub);
                                        out.extend(sub);
                                        if !terminates {
                                            out.push(StructuredNode::Break);
                                        }
                                        break;
                                    }
                                }
                            }
                            return Err(());
                        }
                    }
                    if Some(dst) == stop {
                        break;
                    }
                    cur = Some(dst);
                }
                AirInst::CondBr {
                    cond,
                    true_dest,
                    false_dest,
                } => {
                    let merge = self.valid_merge(b, stop, loop_ctx);
                    let arm_stop = merge.or(stop);
                    let then_body = self.lower_branch_edge(
                        func,
                        b,
                        *true_dest,
                        arm_stop,
                        loop_ctx,
                        in_switch,
                        depth + 1,
                        emitted_count,
                        budget,
                    )?;
                    let else_body = self.lower_branch_edge(
                        func,
                        b,
                        *false_dest,
                        arm_stop,
                        loop_ctx,
                        in_switch,
                        depth + 1,
                        emitted_count,
                        budget,
                    )?;
                    out.push(StructuredNode::If {
                        cond_val: *cond,
                        then_body,
                        else_body,
                    });
                    if let Some(m) = merge {
                        cur = Some(m);
                    } else {
                        break;
                    }
                }
                AirInst::Switch {
                    cond,
                    default_dest,
                    cases,
                } => {
                    let merge = self.valid_merge(b, stop, loop_ctx);
                    let arm_stop = merge.or(stop);
                    // Group distinct case values by destination block.
                    let mut target_vals: BTreeMap<BlockId, Vec<u64>> = BTreeMap::new();
                    let mut seen_vals: BTreeSet<u64> = BTreeSet::new();
                    for &(val, dst) in cases {
                        if seen_vals.insert(val) {
                            target_vals.entry(dst).or_default().push(val);
                        }
                    }
                    let mut out_cases = Vec::new();
                    for (dst, vals) in target_vals {
                        if dst == *default_dest {
                            continue;
                        }
                        let body = self.lower_branch_edge(
                            func,
                            b,
                            dst,
                            arm_stop,
                            loop_ctx,
                            true,
                            depth + 1,
                            emitted_count,
                            budget,
                        )?;
                        out_cases.push((vals, body));
                    }
                    let default_body = self.lower_branch_edge(
                        func,
                        b,
                        *default_dest,
                        arm_stop,
                        loop_ctx,
                        true,
                        depth + 1,
                        emitted_count,
                        budget,
                    )?;
                    out.push(StructuredNode::Switch {
                        cond_val: *cond,
                        cases: out_cases,
                        default_body,
                    });
                    if let Some(m) = merge {
                        cur = Some(m);
                    } else {
                        break;
                    }
                }
                _ => {
                    out.push(StructuredNode::Return(None));
                    break;
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_branch_edge(
        &self,
        func: &AirFunction,
        from: BlockId,
        target: BlockId,
        arm_stop: Option<BlockId>,
        loop_ctx: Option<LoopCtx<'_>>,
        in_switch: bool,
        depth: usize,
        emitted_count: &mut usize,
        budget: usize,
    ) -> Result<Vec<StructuredNode>, ()> {
        let mut arm = vec![StructuredNode::PhiEdge { from, to: target }];
        if let Some(ctx) = loop_ctx {
            if target == ctx.header {
                arm.push(StructuredNode::Continue);
                return Ok(arm);
            }
            if Some(target) == ctx.exit {
                // Inside a `switch`, `break` would exit the switch instead of the loop!
                if in_switch {
                    return Err(());
                }
                arm.push(StructuredNode::Break);
                return Ok(arm);
            }
            if !ctx.body.contains(&target) {
                if is_trivial_return_block(func, target) {
                    arm.push(StructuredNode::BasicBlock(target));
                    arm.push(StructuredNode::Return(block_ret_val(func, target)));
                    return Ok(arm);
                }
                if !in_switch {
                    if let Some(ex) = ctx.exit {
                        if self.is_acyclic_exit_tail(target, ex, ctx.body) {
                            let sub = self.structurize_region(
                                func,
                                target,
                                Some(ex),
                                None,
                                false,
                                depth + 1,
                                emitted_count,
                                budget,
                            )?;
                            let terminates = nodes_end_with_jump(&sub);
                            arm.extend(sub);
                            if !terminates {
                                arm.push(StructuredNode::Break);
                            }
                            return Ok(arm);
                        }
                    }
                }
                return Err(());
            }
        }
        if Some(target) == arm_stop {
            return Ok(arm);
        }
        let sub = self.structurize_region(
            func,
            target,
            arm_stop,
            loop_ctx,
            in_switch,
            depth,
            emitted_count,
            budget,
        )?;
        arm.extend(sub);
        Ok(arm)
    }

    fn valid_merge(
        &self,
        branch_block: BlockId,
        stop: Option<BlockId>,
        loop_ctx: Option<LoopCtx<'_>>,
    ) -> Option<BlockId> {
        let m = self.ipdom[branch_block]?;
        if m == branch_block || Some(m) == stop {
            return None;
        }
        if let Some(ctx) = loop_ctx {
            if m == ctx.header || Some(m) == ctx.exit || !ctx.body.contains(&m) {
                return None;
            }
        }
        // Only merge at `m` if `m` is NOT past `stop` (when `stop` is set, verify
        // `m` is reachable from `branch_block` without traversing `stop`).
        if let Some(s) = stop {
            if !self.reachable_without(branch_block, m, s) {
                return None;
            }
        }
        Some(m)
    }

    fn find_convergent_loop_exit(
        &self,
        non_ret_exits: &[BlockId],
        loop_body: &BTreeSet<BlockId>,
        outer: Option<LoopCtx<'_>>,
    ) -> Option<BlockId> {
        // Candidate merge points: any exit itself, or the immediate post-dominator of any exit.
        let mut candidates: Vec<BlockId> = Vec::new();
        for &ex in non_ret_exits {
            if !candidates.contains(&ex) {
                candidates.push(ex);
            }
            if let Some(p) = self.ipdom[ex] {
                if !loop_body.contains(&p) && !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
        for cand in candidates {
            if let Some(o) = outer {
                if cand != o.header && Some(cand) != o.exit && !o.body.contains(&cand) {
                    continue;
                }
            }
            let all_ok = non_ret_exits
                .iter()
                .all(|&ex| ex == cand || self.is_acyclic_exit_tail(ex, cand, loop_body));
            if all_ok {
                return Some(cand);
            }
        }
        None
    }

    fn is_acyclic_exit_tail(
        &self,
        start: BlockId,
        target_exit: BlockId,
        loop_body: &BTreeSet<BlockId>,
    ) -> bool {
        if start == target_exit {
            return true;
        }
        let mut visited: BTreeSet<BlockId> = BTreeSet::new();
        let mut q = VecDeque::new();
        visited.insert(start);
        q.push_back(start);
        let mut reaches_target = false;
        while let Some(u) = q.pop_front() {
            if visited.len() > 10 {
                return false;
            }
            if loop_body.contains(&u) || self.loops.contains_key(&u) {
                return false;
            }
            for &s in &self.succs[u] {
                if s == target_exit {
                    reaches_target = true;
                    continue;
                }
                if loop_body.contains(&s) || self.loops.contains_key(&s) {
                    return false;
                }
                if visited.contains(&s) {
                    // Reject any cycle or complex reconvergence inside the exit tail.
                    return false;
                }
                visited.insert(s);
                q.push_back(s);
            }
        }
        reaches_target
    }

    fn reachable_without(&self, src: BlockId, target: BlockId, forbidden: BlockId) -> bool {
        if src == forbidden {
            return false;
        }
        let mut seen = vec![false; self.num_blocks];
        let mut q = VecDeque::new();
        seen[src] = true;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            for &v in &self.succs[u] {
                if v == target {
                    return true;
                }
                if v != forbidden && !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
struct LoopCtx<'a> {
    header: BlockId,
    exit: Option<BlockId>,
    body: &'a BTreeSet<BlockId>,
}

fn nodes_end_with_jump(nodes: &[StructuredNode]) -> bool {
    matches!(
        nodes.last(),
        Some(StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(_))
    )
}

fn block_ret_val(func: &AirFunction, b: BlockId) -> Option<ValueId> {
    match func.blocks[b].insts.last() {
        Some(AirInst::Ret { val }) => *val,
        _ => None,
    }
}

fn is_trivial_return_block(func: &AirFunction, b: BlockId) -> bool {
    let bb = &func.blocks[b];
    if bb.insts.is_empty() {
        return true;
    }
    if !matches!(
        bb.insts.last(),
        Some(AirInst::Ret { .. } | AirInst::Unreachable)
    ) {
        return false;
    }
    if bb.insts.len() > 8 {
        return false;
    }
    // Allow empty return blocks or simple cleanup blocks (e.g. single-arg llvm.lifetime.end).
    bb.insts[..bb.insts.len() - 1].iter().all(|inst| {
        matches!(inst, AirInst::Cast { .. })
            || matches!(inst, AirInst::Call { result: None, args, .. } if args.len() <= 1)
    })
}

fn dominates_vec(idom: &[Option<BlockId>], a: BlockId, mut b: BlockId) -> bool {
    if a == b {
        return true;
    }
    let mut steps = 0usize;
    while let Some(p) = idom[b] {
        if p == a {
            return true;
        }
        if p == b {
            break;
        }
        b = p;
        steps += 1;
        if steps > idom.len() {
            break;
        }
    }
    false
}

/// Cooper-Harvey-Kennedy iterative dominator algorithm.
fn compute_idom(
    n: usize,
    entry: BlockId,
    rpo: &[BlockId],
    rpo_idx: &[usize],
    preds: &[Vec<BlockId>],
) -> Vec<Option<BlockId>> {
    let mut idom: Vec<Option<BlockId>> = vec![None; n];
    idom[entry] = Some(entry);

    let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
        let mut guard = 0usize;
        while b1 != b2 {
            while rpo_idx[b1] > rpo_idx[b2] {
                b1 = idom[b1].unwrap_or(entry);
                guard += 1;
                if guard > n * 2 {
                    return entry;
                }
            }
            while rpo_idx[b2] > rpo_idx[b1] {
                b2 = idom[b2].unwrap_or(entry);
                guard += 1;
                if guard > n * 2 {
                    return entry;
                }
            }
        }
        b1
    };

    let mut changed = true;
    let mut passes = 0usize;
    while changed && passes < n + 4 {
        changed = false;
        passes += 1;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<BlockId> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = match new_idom {
                        None => Some(p),
                        Some(cur) => Some(intersect(p, cur, &idom)),
                    };
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

/// Post-dominator computation on the reverse CFG using a virtual exit node `n`.
fn compute_ipdom(
    n: usize,
    rpo: &[BlockId],
    succs: &[Vec<BlockId>],
    preds: &[Vec<BlockId>],
    reachable: &[bool],
) -> Vec<Option<BlockId>> {
    let vexit = n;
    let total = n + 1;
    let mut rev_succs = vec![Vec::new(); total];
    let mut rev_preds = vec![Vec::new(); total];

    for &b in rpo {
        if succs[b].is_empty() {
            rev_succs[vexit].push(b);
            rev_preds[b].push(vexit);
        } else {
            for &s in &succs[b] {
                if reachable[s] {
                    rev_succs[s].push(b);
                    rev_preds[b].push(s);
                }
            }
        }
    }

    // Iterative DFS on reverse graph from `vexit` to build reverse RPO.
    let mut vis = vec![false; total];
    let mut po = Vec::with_capacity(total);
    let mut stack = vec![(vexit, 0usize)];
    vis[vexit] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < rev_succs[u_val].len() {
            let v = rev_succs[u_val][*idx];
            *idx += 1;
            if !vis[v] {
                vis[v] = true;
                stack.push((v, 0));
            }
        } else {
            po.push(u_val);
            stack.pop();
        }
    }
    po.reverse();
    let mut rrpo_idx = vec![usize::MAX; total];
    for (i, &b) in po.iter().enumerate() {
        rrpo_idx[b] = i;
    }

    // Filter reverse predecessors to those reachable from `vexit`.
    let mut filt_rev_preds = vec![Vec::new(); total];
    for &b in &po {
        for &p in &rev_preds[b] {
            if vis[p] {
                filt_rev_preds[b].push(p);
            }
        }
    }
    let _ = preds; // unused after rev graph built

    let raw = compute_idom(total, vexit, &po, &rrpo_idx, &filt_rev_preds);
    let mut out = vec![None; n];
    for i in 0..n {
        if let Some(p) = raw[i] {
            if p < n {
                out[i] = Some(p);
            }
        }
    }
    out
}
