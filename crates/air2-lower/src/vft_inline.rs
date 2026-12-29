// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Closed-set bounded Visible Function Table (VFT) inline lowering and module LIR node budgets.
//!
//! Lowers closed-set dynamic function table calls (`LirInst::VftCall`) into structured
//! control flow (`LirInst::If` binary/chain dispatch for `<= 4` targets, bounds-checked
//! `LirInst::Switch` for `> 4` targets) with fully inlined target bodies, zero/no-op OOB
//! fallback, strict signature & cycle checks, and hard expansion caps:
//! - `MAX_VFT_EXPANSIONS = 512`
//! - `MAX_VFT_EXPANDED_INSTS = 131_072`
//! - `MAX_VFT_LIR_NODES = 262_144`

use std::collections::{BTreeMap, HashMap};

use air2_core::air_ir::BlockId;
use air2_core::error::AirError;
use air2_core::SHADER_FLAG_USES_VFT;

use crate::lir::{
    LirBlock, LirCmpPred, LirConst, LirFunc, LirInst, LirModule, LirPtr, LirType, LirValId,
    LocalId, PtrRoot,
};

pub const MAX_VFT_EXPANSIONS: usize = 512;
pub const MAX_VFT_EXPANDED_INSTS: usize = 131_072;
pub const MAX_VFT_LIR_NODES: usize = 262_144;

/// Maximum target count using inline binary/chain `If` dispatch before switching to `Switch`.
const VFT_IF_DISPATCH_MAX_TARGETS: usize = 4;

/// Count total structured LIR instruction nodes across all functions in `module`.
pub fn count_module_lir_nodes(module: &LirModule) -> usize {
    module
        .funcs
        .iter()
        .map(|f| count_blocks_nodes(&f.blocks))
        .sum()
}

/// Enforce the hard module-wide LIR node budget (`<= MAX_VFT_LIR_NODES`) fail-closed.
pub fn check_module_lir_node_budget(module: &LirModule) -> Result<usize, AirError> {
    let total = count_module_lir_nodes(module);
    if total > MAX_VFT_LIR_NODES {
        return Err(AirError::Unsupported(format!(
            "lowered LIR node count {total} exceeds hard cap {MAX_VFT_LIR_NODES}"
        )));
    }
    Ok(total)
}

fn count_blocks_nodes(blocks: &[LirBlock]) -> usize {
    let mut n = 0usize;
    for bb in blocks {
        for inst in &bb.insts {
            n = n.saturating_add(1);
            match inst {
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    n = n.saturating_add(count_blocks_nodes(then_blocks));
                    n = n.saturating_add(count_blocks_nodes(else_blocks));
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        n = n.saturating_add(count_blocks_nodes(cb));
                    }
                    n = n.saturating_add(count_blocks_nodes(default_blocks));
                }
                LirInst::Loop { body, .. } => {
                    n = n.saturating_add(count_blocks_nodes(body));
                }
                _ => {}
            }
        }
    }
    n
}

struct ExpandState {
    expansions: usize,
    expanded_insts: usize,
    next_val: u32,
    next_local: u32,
    next_block: BlockId,
}

impl ExpandState {
    fn from_func(func: &LirFunc) -> Self {
        let mut max_val = 0u32;
        let mut max_local = 0u32;
        let mut max_block = 0usize;
        for p in &func.params {
            max_val = max_val.max(p.value.0);
        }
        for &k in func.consts.keys() {
            max_val = max_val.max(k.0);
        }
        scan_max_ids(&func.blocks, &mut max_val, &mut max_local, &mut max_block);
        Self {
            expansions: 0,
            expanded_insts: 0,
            next_val: max_val.saturating_add(1),
            next_local: max_local.saturating_add(1),
            next_block: max_block.saturating_add(1),
        }
    }

    fn alloc_val(&mut self) -> LirValId {
        let id = LirValId(self.next_val);
        self.next_val = self.next_val.saturating_add(1);
        id
    }

    fn alloc_local(&mut self) -> LocalId {
        let id = LocalId(self.next_local);
        self.next_local = self.next_local.saturating_add(1);
        id
    }

    fn alloc_block(&mut self) -> BlockId {
        let id = self.next_block;
        self.next_block = self.next_block.saturating_add(1);
        id
    }
}

/// Expand all closed-set `LirInst::VftCall` instructions in `module` into bounded `If`/`Switch`
/// dispatch trees with fully inlined target bodies under strict caps. Returns `Ok(true)` if any
/// VFT call was expanded.
pub fn expand_closed_vft_dispatches(module: &mut LirModule) -> Result<bool, AirError> {
    if !module_has_vft_calls(module) {
        check_module_lir_node_budget(module)?;
        return Ok(false);
    }
    verify_lir_call_graph_acyclic(&module.funcs)?;

    let snapshot = module.funcs.clone();
    let mut expanded_any = false;
    let mut total_expansions = 0usize;
    let mut total_expanded_insts = 0usize;

    for func in &mut module.funcs {
        if !blocks_have_vft_calls(&func.blocks) {
            continue;
        }
        let mut st = ExpandState::from_func(func);
        st.expansions = total_expansions;
        st.expanded_insts = total_expanded_insts;

        // Iteratively expand until no VftCall remains (supports nested VFT calls up to hard caps).
        loop {
            let mut changed = false;
            let mut extra_consts = BTreeMap::new();
            let new_blocks = expand_blocks(
                &func.blocks,
                &snapshot,
                &mut st,
                &mut extra_consts,
                &mut changed,
            )?;
            func.blocks = new_blocks;
            func.consts.extend(extra_consts);
            if changed {
                expanded_any = true;
            } else {
                break;
            }
        }
        total_expansions = st.expansions;
        total_expanded_insts = st.expanded_insts;
    }

    if expanded_any {
        module.shader_flags |= SHADER_FLAG_USES_VFT;
    }
    check_module_lir_node_budget(module)?;
    Ok(expanded_any)
}

fn module_has_vft_calls(module: &LirModule) -> bool {
    module.funcs.iter().any(|f| blocks_have_vft_calls(&f.blocks))
}

fn blocks_have_vft_calls(blocks: &[LirBlock]) -> bool {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::VftCall { .. } => return true,
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    if blocks_have_vft_calls(then_blocks) || blocks_have_vft_calls(else_blocks) {
                        return true;
                    }
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    if cases.iter().any(|(_, cb)| blocks_have_vft_calls(cb))
                        || blocks_have_vft_calls(default_blocks)
                    {
                        return true;
                    }
                }
                LirInst::Loop { body, .. } => {
                    if blocks_have_vft_calls(body) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// 3-color DFS across direct `Call` and `VftCall` edges to fail closed on any cycle.
fn verify_lir_call_graph_acyclic(funcs: &[LirFunc]) -> Result<(), AirError> {
    let n = funcs.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (fi, f) in funcs.iter().enumerate() {
        collect_lir_callees(&f.blocks, &mut adj[fi]);
        for &ci in &adj[fi] {
            if ci >= n {
                return Err(AirError::Lower(format!(
                    "VFT/call target index {ci} out of bounds (funcs={n})"
                )));
            }
        }
    }
    let mut color = vec![0u8; n];
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, idx)) = stack.last_mut() {
            let u_val = *u;
            if *idx < adj[u_val].len() {
                let v = adj[u_val][*idx];
                *idx += 1;
                match color[v] {
                    0 => {
                        color[v] = 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        return Err(AirError::Unsupported(format!(
                            "recursive VFT/call cycle involving function '{}'",
                            funcs[v].name
                        )));
                    }
                    _ => {}
                }
            } else {
                color[u_val] = 2;
                stack.pop();
            }
        }
    }
    Ok(())
}

fn collect_lir_callees(blocks: &[LirBlock], out: &mut Vec<usize>) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Call { callee_idx, .. } => out.push(*callee_idx),
                LirInst::VftCall { target_funcs, .. } => out.extend_from_slice(target_funcs),
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    collect_lir_callees(then_blocks, out);
                    collect_lir_callees(else_blocks, out);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        collect_lir_callees(cb, out);
                    }
                    collect_lir_callees(default_blocks, out);
                }
                LirInst::Loop { body, .. } => collect_lir_callees(body, out),
                _ => {}
            }
        }
    }
}

fn expand_blocks(
    blocks: &[LirBlock],
    funcs: &[LirFunc],
    st: &mut ExpandState,
    extra_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    changed: &mut bool,
) -> Result<Vec<LirBlock>, AirError> {
    let mut out_blocks = Vec::with_capacity(blocks.len());
    for bb in blocks {
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for inst in &bb.insts {
            match inst {
                LirInst::VftCall {
                    result,
                    ty,
                    selector,
                    target_funcs,
                    args,
                } => {
                    let expanded = lower_one_vft_call(
                        *result,
                        ty,
                        *selector,
                        target_funcs,
                        args,
                        funcs,
                        st,
                        extra_consts,
                    )?;
                    new_insts.extend(expanded);
                    *changed = true;
                }
                LirInst::If {
                    cond,
                    then_blocks,
                    else_blocks,
                } => {
                    let tb = expand_blocks(then_blocks, funcs, st, extra_consts, changed)?;
                    let eb = expand_blocks(else_blocks, funcs, st, extra_consts, changed)?;
                    new_insts.push(LirInst::If {
                        cond: *cond,
                        then_blocks: tb,
                        else_blocks: eb,
                    });
                }
                LirInst::Switch {
                    cond,
                    cases,
                    default_blocks,
                } => {
                    let mut nc = Vec::with_capacity(cases.len());
                    for (vals, cb) in cases {
                        nc.push((vals.clone(), expand_blocks(cb, funcs, st, extra_consts, changed)?));
                    }
                    let db = expand_blocks(default_blocks, funcs, st, extra_consts, changed)?;
                    new_insts.push(LirInst::Switch {
                        cond: *cond,
                        cases: nc,
                        default_blocks: db,
                    });
                }
                LirInst::Loop { header, body } => {
                    let nb = expand_blocks(body, funcs, st, extra_consts, changed)?;
                    new_insts.push(LirInst::Loop {
                        header: *header,
                        body: nb,
                    });
                }
                other => new_insts.push(other.clone()),
            }
        }
        out_blocks.push(LirBlock {
            id: bb.id,
            insts: new_insts,
        });
    }
    Ok(out_blocks)
}

#[allow(clippy::too_many_arguments)]
fn lower_one_vft_call(
    result: Option<LirValId>,
    ret_ty: &LirType,
    selector: LirValId,
    target_funcs: &[usize],
    args: &[LirValId],
    funcs: &[LirFunc],
    st: &mut ExpandState,
    extra_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<Vec<LirInst>, AirError> {
    if target_funcs.is_empty() {
        return Err(AirError::Unsupported(
            "empty closed VFT target set is unsupported".to_string(),
        ));
    }

    // Validate every target signature and inline each arm under hard expansion caps.
    let mut arm_blocks: Vec<Vec<LirBlock>> = Vec::with_capacity(target_funcs.len());
    let mut phi_incoming: Vec<(LirValId, BlockId)> = Vec::new();
    let need_result = result.is_some() && !matches!(ret_ty, LirType::Void);

    for &t_idx in target_funcs {
        let callee = funcs.get(t_idx).ok_or_else(|| {
            AirError::Lower(format!("VFT target index {t_idx} out of bounds"))
        })?;
        if callee.is_entry {
            return Err(AirError::Unsupported(
                "VFT target cannot be a shader entry point".to_string(),
            ));
        }
        if callee.ret_ty != *ret_ty {
            return Err(AirError::Lower(format!(
                "VFT target '{}' return type {:?} does not match call type {:?}",
                callee.name, callee.ret_ty, ret_ty
            )));
        }
        if args.len() < callee.params.len() {
            return Err(AirError::Lower(format!(
                "VFT target '{}' expects {} args, call supplied {}",
                callee.name,
                callee.params.len(),
                args.len()
            )));
        }

        st.expansions = st.expansions.saturating_add(1);
        if st.expansions > MAX_VFT_EXPANSIONS {
            return Err(AirError::Unsupported(format!(
                "VFT inline expansion count exceeds hard cap {MAX_VFT_EXPANSIONS}"
            )));
        }
        let body_nodes = count_blocks_nodes(&callee.blocks);
        st.expanded_insts = st.expanded_insts.saturating_add(body_nodes);
        if st.expanded_insts > MAX_VFT_EXPANDED_INSTS {
            return Err(AirError::Unsupported(format!(
                "VFT expanded instruction count {} exceeds hard cap {MAX_VFT_EXPANDED_INSTS}",
                st.expanded_insts
            )));
        }

        let (inlined, ret_sources) = inline_callee_body(
            callee,
            args,
            if need_result { result } else { None },
            ret_ty,
            st,
            extra_consts,
        )?;
        phi_incoming.extend(ret_sources);
        arm_blocks.push(inlined);
    }

    // Build zero/no-op OOB fallback block.
    let oob_bid = st.alloc_block();
    let oob_blocks = if let Some(res_id) = result.filter(|_| need_result) {
        let zero_id = st.alloc_val();
        extra_consts.insert(zero_id, (ret_ty.clone(), LirConst::Null));
        phi_incoming.push((zero_id, oob_bid));
        vec![LirBlock {
            id: oob_bid,
            insts: vec![LirInst::PhiCopy {
                dst: res_id,
                src: zero_id,
            }],
        }]
    } else {
        vec![LirBlock {
            id: oob_bid,
            insts: Vec::new(),
        }]
    };

    let mut emitted = Vec::new();
    if arm_blocks.len() <= VFT_IF_DISPATCH_MAX_TARGETS {
        // Bounded binary/chain `If` dispatch for <= 4 targets.
        let mut else_branch = oob_blocks;
        for (idx, then_arm) in arm_blocks.into_iter().enumerate().rev() {
            let c_idx = st.alloc_val();
            extra_consts.insert(
                c_idx,
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    LirConst::Int {
                        bits: 32,
                        value: idx as u64,
                    },
                ),
            );
            let cmp_id = st.alloc_val();
            let wrap_bid = st.alloc_block();
            let cmp_inst = LirInst::Cmp {
                result: cmp_id,
                pred: LirCmpPred::IEq,
                lhs: selector,
                rhs: c_idx,
            };
            let if_inst = LirInst::If {
                cond: cmp_id,
                then_blocks: then_arm,
                else_blocks: else_branch,
            };
            if idx == 0 {
                emitted.push(cmp_inst);
                emitted.push(if_inst);
                else_branch = Vec::new();
            } else {
                else_branch = vec![LirBlock {
                    id: wrap_bid,
                    insts: vec![cmp_inst, if_inst],
                }];
            }
        }
    } else {
        // Bounds-checked `Switch` dispatch for > 4 targets.
        let cases: Vec<(Vec<u64>, Vec<LirBlock>)> = arm_blocks
            .into_iter()
            .enumerate()
            .map(|(idx, arm)| (vec![idx as u64], arm))
            .collect();
        emitted.push(LirInst::Switch {
            cond: selector,
            cases,
            default_blocks: oob_blocks,
        });
    }

    if let Some(res_id) = result.filter(|_| need_result) {
        emitted.push(LirInst::Phi {
            result: res_id,
            ty: ret_ty.clone(),
            incoming: phi_incoming,
        });
    }
    Ok(emitted)
}

type InlinedCalleeBody = (Vec<LirBlock>, Vec<(LirValId, BlockId)>);

fn inline_callee_body(
    callee: &LirFunc,
    args: &[LirValId],
    result_dst: Option<LirValId>,
    ret_ty: &LirType,
    st: &mut ExpandState,
    extra_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<InlinedCalleeBody, AirError> {
    let mut val_map: HashMap<LirValId, LirValId> = HashMap::new();
    let mut local_map: HashMap<LocalId, LocalId> = HashMap::new();
    let mut block_map: HashMap<BlockId, BlockId> = HashMap::new();

    for (pi, p) in callee.params.iter().enumerate() {
        val_map.insert(p.value, args[pi]);
    }
    for (&cid, (cty, cval)) in &callee.consts {
        let fresh = st.alloc_val();
        val_map.insert(cid, fresh);
        extra_consts.insert(fresh, (cty.clone(), cval.clone()));
    }
    preassign_ids(&callee.blocks, st, &mut val_map, &mut local_map, &mut block_map);

    let mut ret_sources = Vec::new();
    let blocks = remap_blocks(
        &callee.blocks,
        result_dst,
        ret_ty,
        &val_map,
        &local_map,
        &block_map,
        st,
        extra_consts,
        &mut ret_sources,
    );
    Ok((blocks, ret_sources))
}

fn preassign_ids(
    blocks: &[LirBlock],
    st: &mut ExpandState,
    val_map: &mut HashMap<LirValId, LirValId>,
    local_map: &mut HashMap<LocalId, LocalId>,
    block_map: &mut HashMap<BlockId, BlockId>,
) {
    for bb in blocks {
        block_map.entry(bb.id).or_insert_with(|| st.alloc_block());
        for inst in &bb.insts {
            if let Some(def) = inst_def_val(inst) {
                val_map.entry(def).or_insert_with(|| st.alloc_val());
            }
            if let LirInst::Alloca { local, .. }
            | LirInst::RayQueryInit { query: local, .. }
            | LirInst::RayQueryProceed { query: local, .. }
            | LirInst::RayQueryConfirm { query: local }
            | LirInst::RayQueryTerminate { query: local }
            | LirInst::RayQueryGet { query: local, .. } = inst
            {
                local_map.entry(*local).or_insert_with(|| st.alloc_local());
            }
            match inst {
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    preassign_ids(then_blocks, st, val_map, local_map, block_map);
                    preassign_ids(else_blocks, st, val_map, local_map, block_map);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        preassign_ids(cb, st, val_map, local_map, block_map);
                    }
                    preassign_ids(default_blocks, st, val_map, local_map, block_map);
                }
                LirInst::Loop { header, body } => {
                    block_map.entry(*header).or_insert_with(|| st.alloc_block());
                    preassign_ids(body, st, val_map, local_map, block_map);
                }
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn remap_blocks(
    blocks: &[LirBlock],
    result_dst: Option<LirValId>,
    ret_ty: &LirType,
    val_map: &HashMap<LirValId, LirValId>,
    local_map: &HashMap<LocalId, LocalId>,
    block_map: &HashMap<BlockId, BlockId>,
    st: &mut ExpandState,
    extra_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    ret_sources: &mut Vec<(LirValId, BlockId)>,
) -> Vec<LirBlock> {
    let mv = |v: LirValId| *val_map.get(&v).unwrap_or(&v);
    let ml = |l: LocalId| *local_map.get(&l).unwrap_or(&l);
    let mb = |b: BlockId| *block_map.get(&b).unwrap_or(&b);
    let mp = |p: &LirPtr| LirPtr {
        val: mv(p.val),
        root: match p.root {
            PtrRoot::Local(lid) => PtrRoot::Local(ml(lid)),
            other => other,
        },
        ..*p
    };

    let mut out = Vec::with_capacity(blocks.len());
    for bb in blocks {
        let new_bid = mb(bb.id);
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for inst in &bb.insts {
            match inst {
                LirInst::Return { val } => {
                    if let Some(dst) = result_dst {
                        let src = match val {
                            Some(v) => mv(*v),
                            None => {
                                let z = st.alloc_val();
                                extra_consts.insert(z, (ret_ty.clone(), LirConst::Null));
                                z
                            }
                        };
                        ret_sources.push((src, new_bid));
                        new_insts.push(LirInst::PhiCopy { dst, src });
                    }
                }
                LirInst::Const { result, ty, value } => new_insts.push(LirInst::Const {
                    result: mv(*result),
                    ty: ty.clone(),
                    value: value.clone(),
                }),
                LirInst::Alloca {
                    result,
                    local,
                    elem_ty,
                    count,
                } => new_insts.push(LirInst::Alloca {
                    result: mv(*result),
                    local: ml(*local),
                    elem_ty: elem_ty.clone(),
                    count: mv(*count),
                }),
                LirInst::BinOp {
                    result,
                    ty,
                    op,
                    lhs,
                    rhs,
                } => new_insts.push(LirInst::BinOp {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    lhs: mv(*lhs),
                    rhs: mv(*rhs),
                }),
                LirInst::UnOp {
                    result,
                    ty,
                    op,
                    operand,
                } => new_insts.push(LirInst::UnOp {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    operand: mv(*operand),
                }),
                LirInst::Cast {
                    result,
                    ty,
                    op,
                    operand,
                } => new_insts.push(LirInst::Cast {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    operand: mv(*operand),
                }),
                LirInst::SaturatingCast {
                    result,
                    ty,
                    src_signed,
                    dst_signed,
                    operand,
                } => new_insts.push(LirInst::SaturatingCast {
                    result: mv(*result),
                    ty: ty.clone(),
                    src_signed: *src_signed,
                    dst_signed: *dst_signed,
                    operand: mv(*operand),
                }),
                LirInst::Cmp {
                    result,
                    pred,
                    lhs,
                    rhs,
                } => new_insts.push(LirInst::Cmp {
                    result: mv(*result),
                    pred: *pred,
                    lhs: mv(*lhs),
                    rhs: mv(*rhs),
                }),
                LirInst::Select {
                    result,
                    ty,
                    cond,
                    true_val,
                    false_val,
                } => new_insts.push(LirInst::Select {
                    result: mv(*result),
                    ty: ty.clone(),
                    cond: mv(*cond),
                    true_val: mv(*true_val),
                    false_val: mv(*false_val),
                }),
                LirInst::Load {
                    result,
                    ty,
                    ptr,
                    align,
                    atomic,
                } => new_insts.push(LirInst::Load {
                    result: mv(*result),
                    ty: ty.clone(),
                    ptr: mp(ptr),
                    align: *align,
                    atomic: *atomic,
                }),
                LirInst::Store {
                    ptr,
                    val,
                    align,
                    atomic,
                } => new_insts.push(LirInst::Store {
                    ptr: mp(ptr),
                    val: mv(*val),
                    align: *align,
                    atomic: *atomic,
                }),
                LirInst::AtomicRmw {
                    result,
                    ty,
                    op,
                    ptr,
                    val,
                } => new_insts.push(LirInst::AtomicRmw {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    ptr: mp(ptr),
                    val: mv(*val),
                }),
                LirInst::AtomicCas {
                    result,
                    ty,
                    ptr,
                    expected_ptr,
                    desired,
                } => new_insts.push(LirInst::AtomicCas {
                    result: mv(*result),
                    ty: ty.clone(),
                    ptr: mp(ptr),
                    expected_ptr: mp(expected_ptr),
                    desired: mv(*desired),
                }),
                LirInst::MemCopy {
                    dst,
                    src,
                    len,
                    is_memmove,
                } => new_insts.push(LirInst::MemCopy {
                    dst: mp(dst),
                    src: mp(src),
                    len: *len,
                    is_memmove: *is_memmove,
                }),
                LirInst::MemSet { dst, byte_val, len } => new_insts.push(LirInst::MemSet {
                    dst: mp(dst),
                    byte_val: mv(*byte_val),
                    len: *len,
                }),
                LirInst::MathOp {
                    result,
                    ty,
                    op,
                    args,
                } => new_insts.push(LirInst::MathOp {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    args: args.iter().map(|&a| mv(a)).collect(),
                }),
                LirInst::ReadBuiltin {
                    result,
                    ty,
                    builtin,
                } => new_insts.push(LirInst::ReadBuiltin {
                    result: mv(*result),
                    ty: ty.clone(),
                    builtin: *builtin,
                }),
                LirInst::ReadFuncConst {
                    result,
                    ty,
                    spec_id,
                } => new_insts.push(LirInst::ReadFuncConst {
                    result: mv(*result),
                    ty: ty.clone(),
                    spec_id: *spec_id,
                }),
                LirInst::Gep {
                    result,
                    base,
                    source_elem_ty,
                    source_elem_size,
                    indices,
                } => new_insts.push(LirInst::Gep {
                    result: mv(*result),
                    base: mp(base),
                    source_elem_ty: source_elem_ty.clone(),
                    source_elem_size: *source_elem_size,
                    indices: indices.iter().map(|&i| mv(i)).collect(),
                }),
                LirInst::ExtractElement {
                    result,
                    ty,
                    vec,
                    index,
                } => new_insts.push(LirInst::ExtractElement {
                    result: mv(*result),
                    ty: ty.clone(),
                    vec: mv(*vec),
                    index: mv(*index),
                }),
                LirInst::InsertElement {
                    result,
                    ty,
                    vec,
                    elem,
                    index,
                } => new_insts.push(LirInst::InsertElement {
                    result: mv(*result),
                    ty: ty.clone(),
                    vec: mv(*vec),
                    elem: mv(*elem),
                    index: mv(*index),
                }),
                LirInst::ShuffleVector {
                    result,
                    ty,
                    v1,
                    v2,
                    mask,
                } => new_insts.push(LirInst::ShuffleVector {
                    result: mv(*result),
                    ty: ty.clone(),
                    v1: mv(*v1),
                    v2: mv(*v2),
                    mask: mv(*mask),
                }),
                LirInst::ExtractValue {
                    result,
                    ty,
                    agg,
                    indices,
                } => new_insts.push(LirInst::ExtractValue {
                    result: mv(*result),
                    ty: ty.clone(),
                    agg: mv(*agg),
                    indices: indices.clone(),
                }),
                LirInst::InsertValue {
                    result,
                    ty,
                    agg,
                    elem,
                    indices,
                } => new_insts.push(LirInst::InsertValue {
                    result: mv(*result),
                    ty: ty.clone(),
                    agg: mv(*agg),
                    elem: mv(*elem),
                    indices: indices.clone(),
                }),
                LirInst::Freeze { result, ty, val } => new_insts.push(LirInst::Freeze {
                    result: mv(*result),
                    ty: ty.clone(),
                    val: mv(*val),
                }),
                LirInst::Call {
                    result,
                    ty,
                    callee_idx,
                    args,
                } => new_insts.push(LirInst::Call {
                    result: result.map(mv),
                    ty: ty.clone(),
                    callee_idx: *callee_idx,
                    args: args.iter().map(|&a| mv(a)).collect(),
                }),
                LirInst::VftCall {
                    result,
                    ty,
                    selector,
                    target_funcs,
                    args,
                } => new_insts.push(LirInst::VftCall {
                    result: result.map(mv),
                    ty: ty.clone(),
                    selector: mv(*selector),
                    target_funcs: target_funcs.clone(),
                    args: args.iter().map(|&a| mv(a)).collect(),
                }),
                LirInst::RayQueryInit {
                    query,
                    accel,
                    flags,
                    cull_mask,
                    tmin,
                    tmax,
                    origin,
                    dir,
                    flip_front_face,
                } => new_insts.push(LirInst::RayQueryInit {
                    query: ml(*query),
                    accel: mp(accel),
                    flags: mv(*flags),
                    cull_mask: mv(*cull_mask),
                    tmin: mv(*tmin),
                    tmax: mv(*tmax),
                    origin: mv(*origin),
                    dir: mv(*dir),
                    flip_front_face: *flip_front_face,
                }),
                LirInst::RayQueryProceed { result, query } => new_insts.push(
                    LirInst::RayQueryProceed {
                        result: mv(*result),
                        query: ml(*query),
                    },
                ),
                LirInst::RayQueryConfirm { query } => new_insts.push(LirInst::RayQueryConfirm {
                    query: ml(*query),
                }),
                LirInst::RayQueryTerminate { query } => {
                    new_insts.push(LirInst::RayQueryTerminate { query: ml(*query) })
                }
                LirInst::RayQueryGet {
                    result,
                    ty,
                    query,
                    committed,
                    field,
                    flip_front_face,
                } => new_insts.push(LirInst::RayQueryGet {
                    result: mv(*result),
                    ty: ty.clone(),
                    query: ml(*query),
                    committed: *committed,
                    field: *field,
                    flip_front_face: *flip_front_face,
                }),
                LirInst::MatrixFill { result, ty, scalar } => new_insts.push(LirInst::MatrixFill {
                    result: mv(*result),
                    ty: ty.clone(),
                    scalar: mv(*scalar),
                }),
                LirInst::MatrixLoad {
                    result,
                    ty,
                    elem,
                    ptr,
                    layout,
                } => new_insts.push(LirInst::MatrixLoad {
                    result: mv(*result),
                    ty: ty.clone(),
                    elem: *elem,
                    ptr: mp(ptr),
                    layout: remap_matrix_layout(*layout, &mv),
                }),
                LirInst::MatrixStore {
                    mat,
                    elem,
                    ptr,
                    layout,
                } => new_insts.push(LirInst::MatrixStore {
                    mat: mv(*mat),
                    elem: *elem,
                    ptr: mp(ptr),
                    layout: remap_matrix_layout(*layout, &mv),
                }),
                LirInst::MatrixMad {
                    result,
                    ty,
                    a,
                    b,
                    c,
                } => new_insts.push(LirInst::MatrixMad {
                    result: mv(*result),
                    ty: ty.clone(),
                    a: mv(*a),
                    b: mv(*b),
                    c: c.map(mv),
                }),
                LirInst::Phi {
                    result,
                    ty,
                    incoming,
                } => new_insts.push(LirInst::Phi {
                    result: mv(*result),
                    ty: ty.clone(),
                    incoming: incoming.iter().map(|&(v, b)| (mv(v), mb(b))).collect(),
                }),
                LirInst::PhiCopy { dst, src } => new_insts.push(LirInst::PhiCopy {
                    dst: mv(*dst),
                    src: mv(*src),
                }),
                LirInst::If {
                    cond,
                    then_blocks,
                    else_blocks,
                } => new_insts.push(LirInst::If {
                    cond: mv(*cond),
                    then_blocks: remap_blocks(
                        then_blocks,
                        result_dst,
                        ret_ty,
                        val_map,
                        local_map,
                        block_map,
                        st,
                        extra_consts,
                        ret_sources,
                    ),
                    else_blocks: remap_blocks(
                        else_blocks,
                        result_dst,
                        ret_ty,
                        val_map,
                        local_map,
                        block_map,
                        st,
                        extra_consts,
                        ret_sources,
                    ),
                }),
                LirInst::Switch {
                    cond,
                    cases,
                    default_blocks,
                } => new_insts.push(LirInst::Switch {
                    cond: mv(*cond),
                    cases: cases
                        .iter()
                        .map(|(vals, cb)| {
                            (
                                vals.clone(),
                                remap_blocks(
                                    cb,
                                    result_dst,
                                    ret_ty,
                                    val_map,
                                    local_map,
                                    block_map,
                                    st,
                                    extra_consts,
                                    ret_sources,
                                ),
                            )
                        })
                        .collect(),
                    default_blocks: remap_blocks(
                        default_blocks,
                        result_dst,
                        ret_ty,
                        val_map,
                        local_map,
                        block_map,
                        st,
                        extra_consts,
                        ret_sources,
                    ),
                }),
                LirInst::Loop { header, body } => new_insts.push(LirInst::Loop {
                    header: mb(*header),
                    body: remap_blocks(
                        body,
                        result_dst,
                        ret_ty,
                        val_map,
                        local_map,
                        block_map,
                        st,
                        extra_consts,
                        ret_sources,
                    ),
                }),
                other => new_insts.push(other.clone()),
            }
        }
        out.push(LirBlock {
            id: new_bid,
            insts: new_insts,
        });
    }
    out
}

fn scan_max_ids(
    blocks: &[LirBlock],
    max_val: &mut u32,
    max_local: &mut u32,
    max_block: &mut BlockId,
) {
    for bb in blocks {
        *max_block = (*max_block).max(bb.id);
        for inst in &bb.insts {
            if let Some(v) = inst_def_val(inst) {
                *max_val = (*max_val).max(v.0);
            }
            if let LirInst::Alloca { local, .. } = inst {
                *max_local = (*max_local).max(local.0);
            }
            match inst {
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    scan_max_ids(then_blocks, max_val, max_local, max_block);
                    scan_max_ids(else_blocks, max_val, max_local, max_block);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        scan_max_ids(cb, max_val, max_local, max_block);
                    }
                    scan_max_ids(default_blocks, max_val, max_local, max_block);
                }
                LirInst::Loop { header, body } => {
                    *max_block = (*max_block).max(*header);
                    scan_max_ids(body, max_val, max_local, max_block);
                }
                _ => {}
            }
        }
    }
}

fn inst_def_val(inst: &LirInst) -> Option<LirValId> {
    match inst {
        LirInst::Const { result, .. }
        | LirInst::Alloca { result, .. }
        | LirInst::BinOp { result, .. }
        | LirInst::UnOp { result, .. }
        | LirInst::Cast { result, .. }
        | LirInst::SaturatingCast { result, .. }
        | LirInst::Cmp { result, .. }
        | LirInst::Select { result, .. }
        | LirInst::Load { result, .. }
        | LirInst::AtomicRmw { result, .. }
        | LirInst::AtomicCas { result, .. }
        | LirInst::MathOp { result, .. }
        | LirInst::ReadBuiltin { result, .. }
        | LirInst::ReadFuncConst { result, .. }
        | LirInst::Gep { result, .. }
        | LirInst::ExtractElement { result, .. }
        | LirInst::InsertElement { result, .. }
        | LirInst::ShuffleVector { result, .. }
        | LirInst::ExtractValue { result, .. }
        | LirInst::InsertValue { result, .. }
        | LirInst::Freeze { result, .. }
        | LirInst::Phi { result, .. }
        | LirInst::Derivative { result, .. }
        | LirInst::TexQuery { result, .. }
        | LirInst::RayQueryProceed { result, .. }
        | LirInst::RayQueryGet { result, .. }
        | LirInst::MatrixFill { result, .. }
        | LirInst::MatrixLoad { result, .. }
        | LirInst::MatrixMad { result, .. } => Some(*result),
        LirInst::SubgroupOp { result, .. }
        | LirInst::Call { result, .. }
        | LirInst::VftCall { result, .. }
        | LirInst::TexSample { result, .. }
        | LirInst::TexRead { result, .. } => *result,
        _ => None,
    }
}

fn remap_matrix_layout(
    layout: crate::lir_matrix::LirMatrixLayout,
    mv: &impl Fn(LirValId) -> LirValId,
) -> crate::lir_matrix::LirMatrixLayout {
    use crate::lir_matrix::LirMatrixLayout;
    match layout {
        LirMatrixLayout::Metal3 {
            stride,
            origin,
            transpose,
        } => LirMatrixLayout::Metal3 {
            stride: mv(stride),
            origin: origin.map(mv),
            transpose: transpose.map(mv),
        },
        LirMatrixLayout::Metal4 { strides, origin } => LirMatrixLayout::Metal4 {
            strides: mv(strides),
            origin: mv(origin),
        },
    }
}
