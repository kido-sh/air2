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

use crate::vft_remap::{preassign_ids, remap_blocks, scan_max_ids};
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

pub(crate) struct ExpandState {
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

    pub(crate) fn alloc_val(&mut self) -> LirValId {
        let id = LirValId(self.next_val);
        self.next_val = self.next_val.saturating_add(1);
        id
    }

    pub(crate) fn alloc_local(&mut self) -> LocalId {
        let id = LocalId(self.next_local);
        self.next_local = self.next_local.saturating_add(1);
        id
    }

    pub(crate) fn alloc_block(&mut self) -> BlockId {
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

    let needs_wrapper_loop = blocks_have_non_tail_return(&callee.blocks, false);
    let has_loop_return = needs_wrapper_loop && blocks_have_return_in_loop(&callee.blocks, false);
    let ret_flag = if has_loop_return {
        let flag_local = st.alloc_local();
        let flag_ptr_val = st.alloc_val();
        let c0 = st.alloc_val();
        let c1 = st.alloc_val();
        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        extra_consts.insert(
            c0,
            (
                u32_ty.clone(),
                LirConst::Int {
                    bits: 32,
                    value: 0,
                },
            ),
        );
        extra_consts.insert(
            c1,
            (
                u32_ty,
                LirConst::Int {
                    bits: 32,
                    value: 1,
                },
            ),
        );
        Some(RetFlagInfo {
            local: flag_local,
            ptr_val: flag_ptr_val,
            c0,
            c1,
        })
    } else {
        None
    };

    let mut ret_sources = Vec::new();
    let mut blocks = remap_blocks(
        &callee.blocks,
        result_dst,
        ret_ty,
        &val_map,
        &local_map,
        &block_map,
        st,
        extra_consts,
        &mut ret_sources,
        needs_wrapper_loop,
        false,
        ret_flag,
    );

    if needs_wrapper_loop {
        let tail_bid = st.alloc_block();
        blocks.push(LirBlock {
            id: tail_bid,
            insts: vec![LirInst::Break],
        });
        let hdr_bid = st.alloc_block();
        let wrap_bid = st.alloc_block();
        let mut wrap_insts = Vec::new();
        if let Some(rf) = ret_flag {
            let u32_ty = LirType::Int {
                bits: 32,
                signed: false,
            };
            wrap_insts.push(LirInst::Alloca {
                result: rf.ptr_val,
                local: rf.local,
                elem_ty: u32_ty,
                count: rf.c1,
            });
            wrap_insts.push(LirInst::Store {
                ptr: LirPtr {
                    val: rf.ptr_val,
                    space: crate::lir::PtrSpace::Local,
                    root: PtrRoot::Local(rf.local),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: crate::lir::PtrAccess::ReadWrite,
                },
                val: rf.c0,
                align: 4,
                atomic: false,
                atomic_sem: crate::lir::LirAtomicSem::RELAXED,
            });
        }
        wrap_insts.push(LirInst::Loop {
            header: hdr_bid,
            body: blocks,
        });
        blocks = vec![LirBlock {
            id: wrap_bid,
            insts: wrap_insts,
        }];
    }
    Ok((blocks, ret_sources))
}

#[derive(Clone, Copy)]
pub(crate) struct RetFlagInfo {
    pub(crate) local: LocalId,
    pub(crate) ptr_val: LirValId,
    pub(crate) c0: LirValId,
    pub(crate) c1: LirValId,
}

fn blocks_have_non_tail_return(blocks: &[LirBlock], has_following: bool) -> bool {
    for (bi, bb) in blocks.iter().enumerate() {
        let block_has_following = has_following || bi + 1 < blocks.len();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let inst_has_following = block_has_following || ii + 1 < bb.insts.len();
            match inst {
                LirInst::Return { .. } => {
                    if inst_has_following {
                        return true;
                    }
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    if blocks_have_non_tail_return(then_blocks, inst_has_following)
                        || blocks_have_non_tail_return(else_blocks, inst_has_following)
                    {
                        return true;
                    }
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    if cases
                        .iter()
                        .any(|(_, cb)| blocks_have_non_tail_return(cb, inst_has_following))
                        || blocks_have_non_tail_return(default_blocks, inst_has_following)
                    {
                        return true;
                    }
                }
                LirInst::Loop { body, .. } => {
                    if blocks_have_return_in_loop(body, true) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

pub(crate) fn blocks_have_return_in_loop(blocks: &[LirBlock], in_loop: bool) -> bool {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Return { .. } if in_loop => return true,
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    if blocks_have_return_in_loop(then_blocks, in_loop)
                        || blocks_have_return_in_loop(else_blocks, in_loop)
                    {
                        return true;
                    }
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    if cases
                        .iter()
                        .any(|(_, cb)| blocks_have_return_in_loop(cb, in_loop))
                        || blocks_have_return_in_loop(default_blocks, in_loop)
                    {
                        return true;
                    }
                }
                LirInst::Loop { body, .. } => {
                    if blocks_have_return_in_loop(body, true) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

