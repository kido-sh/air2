// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Emulated-subgroup CFG queries, workgroup uniformity, spill-scope analysis, and predication.

use std::collections::{BTreeSet, HashMap};

use air2_core::air_ir::{AirBuiltin, AirInst, AirType, AirValueKind, BlockId, ValueId};
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderArgKind;

use crate::lower::{
    for_each_inst_operand, LowerCtx, PtrBase, MAX_NAGA_EXPRS, MAX_RECURSION_DEPTH,
};

impl<'a> LowerCtx<'a> {
    pub(in crate::lower) fn is_emulated_subgroup_inst(&self, inst: &AirInst) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        if let AirInst::Call { callee, .. } = inst {
            if let Some(cname) = self.callee_name(*callee) {
                return cname.starts_with("air.simd_") || cname.starts_with("air.quad_");
            }
        }
        false
    }

    pub(in crate::lower) fn block_contains_emulated_subgroup(&self, bi: BlockId) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        self.func.blocks[bi]
            .insts
            .iter()
            .any(|inst| self.is_emulated_subgroup_inst(inst))
    }

    pub(in crate::lower) fn node_contains_emulated_subgroup(&self, node: &StructuredNode) -> bool {
        if !self.has_emulated_subgroups {
            return false;
        }
        match node {
            StructuredNode::BasicBlock(bi) => self.block_contains_emulated_subgroup(*bi),
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                self.nodes_contain_emulated_subgroup(then_body)
                    || self.nodes_contain_emulated_subgroup(else_body)
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases
                    .iter()
                    .any(|(_, b)| self.nodes_contain_emulated_subgroup(b))
                    || self.nodes_contain_emulated_subgroup(default_body)
            }
            StructuredNode::Loop { body, .. } => self.nodes_contain_emulated_subgroup(body),
            StructuredNode::StateMachine { blocks, .. } => blocks
                .iter()
                .any(|&bi| self.block_contains_emulated_subgroup(bi)),
            StructuredNode::PhiEdge { .. }
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return(_) => false,
        }
    }

    pub(in crate::lower) fn nodes_contain_emulated_subgroup(&self, nodes: &[StructuredNode]) -> bool {
        self.has_emulated_subgroups
            && nodes.iter().any(|n| self.node_contains_emulated_subgroup(n))
    }

    pub(in crate::lower) fn node_contains_outer_jump(node: &StructuredNode, inside_nested_loop: bool) -> bool {
        match node {
            StructuredNode::Return(_) => true,
            StructuredNode::Break | StructuredNode::Continue => !inside_nested_loop,
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                then_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                    || else_body
                        .iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                cases.iter().any(|(_, b)| {
                    b.iter()
                        .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
                }) || default_body
                    .iter()
                    .any(|n| Self::node_contains_outer_jump(n, inside_nested_loop))
            }
            StructuredNode::Loop { body, .. } => body
                .iter()
                .any(|n| Self::node_contains_outer_jump(n, true)),
            StructuredNode::BasicBlock(_)
            | StructuredNode::PhiEdge { .. }
            | StructuredNode::StateMachine { .. } => false,
        }
    }

    pub(in crate::lower) fn collect_loop_headers(
        nodes: &[StructuredNode],
        out: &mut BTreeSet<BlockId>,
    ) {
        air2_lower::collect_loop_headers(nodes, out);
    }

    pub(in crate::lower) fn collect_node_blocks(
        nodes: &[StructuredNode],
        out: &mut BTreeSet<BlockId>,
    ) {
        air2_lower::collect_node_blocks(nodes, out);
    }

    /// Conservative AIR-level workgroup uniformity check matching W3C WGSL Section 14.3:
    /// constants, function constants, workgroup-uniform builtins, read-only non-atomic storage
    /// loads at uniform addresses, and pure operations on uniform operands are uniform.
    pub(in crate::lower) fn is_air_value_workgroup_uniform(&self, vid: ValueId, depth: u32) -> bool {
        if depth > MAX_RECURSION_DEPTH {
            return false;
        }
        let Ok(val) = self.air.resolve_value(self.func, vid) else {
            return false;
        };
        match val.kind {
            AirValueKind::Const(_) | AirValueKind::Global(_) | AirValueKind::Function(_) => true,
            AirValueKind::Arg(arg_idx) => {
                if self.is_helper_fn {
                    return false;
                }
                match self.entry_meta.args.get(arg_idx) {
                Some(ShaderArgKind::Builtin(
                    AirBuiltin::WorkgroupId
                    | AirBuiltin::NumWorkgroups
                    | AirBuiltin::WorkgroupSize
                    | AirBuiltin::GridSize
                    | AirBuiltin::SubgroupSize
                    | AirBuiltin::NumSubgroups
                    | AirBuiltin::QuadgroupSize
                    | AirBuiltin::NumQuadgroups
                    | AirBuiltin::BaseVertex
                    | AirBuiltin::BaseInstance,
                ))
                | Some(
                    ShaderArgKind::Buffer(_)
                    | ShaderArgKind::Texture(_)
                    | ShaderArgKind::Sampler(_)
                    | ShaderArgKind::AccelerationStructure(_)
                    | ShaderArgKind::Unused,
                )
                | None => true,
                Some(
                    ShaderArgKind::VertexInput(_)
                    | ShaderArgKind::FragmentInput(_)
                    | ShaderArgKind::RenderTargetInput { .. }
                    | ShaderArgKind::Builtin(
                        AirBuiltin::LocalInvocationId
                        | AirBuiltin::LocalInvocationIndex
                        | AirBuiltin::GlobalInvocationId
                        | AirBuiltin::SubgroupLocalInvocationId
                        | AirBuiltin::SubgroupId
                        | AirBuiltin::QuadgroupLocalInvocationId
                        | AirBuiltin::QuadgroupId
                        | AirBuiltin::VertexId
                        | AirBuiltin::InstanceId
                        | AirBuiltin::Position
                        | AirBuiltin::FrontFacing
                        | AirBuiltin::SampleId
                        | AirBuiltin::PointCoord
                        | AirBuiltin::RenderTargetArrayIndex,
                    ),
                ) => false,
                }
            }
            AirValueKind::Inst => {
                let Some(&(bi, ii)) = self.val_def_inst.get(&vid) else {
                    return false;
                };
                match &self.func.blocks[bi].insts[ii] {
                    AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => {
                        self.is_air_value_workgroup_uniform(*lhs, depth + 1)
                            && self.is_air_value_workgroup_uniform(*rhs, depth + 1)
                    }
                    AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => {
                        self.is_air_value_workgroup_uniform(*operand, depth + 1)
                    }
                    AirInst::Freeze { val, .. } => {
                        self.is_air_value_workgroup_uniform(*val, depth + 1)
                    }
                    AirInst::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        self.is_air_value_workgroup_uniform(*cond, depth + 1)
                            && self.is_air_value_workgroup_uniform(*true_val, depth + 1)
                            && self.is_air_value_workgroup_uniform(*false_val, depth + 1)
                    }
                    AirInst::ExtractElement { vec, index, .. } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::InsertElement {
                        vec, elem, index, ..
                    } => {
                        self.is_air_value_workgroup_uniform(*vec, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                            && self.is_air_value_workgroup_uniform(*index, depth + 1)
                    }
                    AirInst::ShuffleVector { v1, v2, .. } => {
                        self.is_air_value_workgroup_uniform(*v1, depth + 1)
                            && self.is_air_value_workgroup_uniform(*v2, depth + 1)
                    }
                    AirInst::ExtractValue { agg, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                    }
                    AirInst::InsertValue { agg, elem, .. } => {
                        self.is_air_value_workgroup_uniform(*agg, depth + 1)
                            && self.is_air_value_workgroup_uniform(*elem, depth + 1)
                    }
                    AirInst::Gep { base, indices, .. } => {
                        self.is_air_value_workgroup_uniform(*base, depth + 1)
                            && indices
                                .iter()
                                .all(|&idx| self.is_air_value_workgroup_uniform(idx, depth + 1))
                    }
                    AirInst::Load { ptr, .. } | AirInst::AtomicLoad { ptr, .. } => match self.ptr_bases.get(ptr).copied() {
                        Some(PtrBase::Storage {
                            read_only: true,
                            atomic: false,
                            ..
                        })
                        | Some(PtrBase::Immediate { .. })
                        | Some(PtrBase::PrivateConst { .. }) => {
                            self.is_air_value_workgroup_uniform(*ptr, depth + 1)
                        }
                        _ => false,
                    },
                    AirInst::Call { callee, args, .. } => {
                        let Some(cname) = self.callee_name(*callee) else {
                            return false;
                        };
                        if cname == "air.get_simdgroup_size"
                            || cname.starts_with("air.get_simdgroup_size.")
                        {
                            return true;
                        }
                        if cname.starts_with("air.simd_")
                            || cname.starts_with("air.quad_")
                            || cname.starts_with("air.atomic.")
                            || cname.starts_with("air.simdgroup_matrix_")
                        {
                            return false;
                        }
                        args.iter()
                            .all(|&a| self.is_air_value_workgroup_uniform(a, depth + 1))
                    }
                    _ => false,
                }
            }
            AirValueKind::ForwardRef => false,
        }
    }

    pub(in crate::lower) fn is_plain_pred_chunk_node(
        &self,
        node: &StructuredNode,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
    ) -> bool {
        if self.node_contains_emulated_subgroup(node)
            || Self::node_contains_outer_jump(node, false)
        {
            return false;
        }
        match node {
            StructuredNode::PhiEdge { to, .. } => !branch_blocks.contains(to),
            StructuredNode::BasicBlock(_) => !in_pred_loop,
            StructuredNode::If { .. }
            | StructuredNode::Switch { .. }
            | StructuredNode::Loop { .. }
            | StructuredNode::StateMachine { .. } => true,
            StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(_) => false,
        }
    }

    pub(in crate::lower) fn collect_needed_spills(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
    ) {
        self.collect_needed_spills_inner(nodes, def_block, scopes, None, false);
    }

    pub(in crate::lower) fn collect_needed_spills_inner(
        &mut self,
        nodes: &[StructuredNode],
        def_block: &HashMap<ValueId, BlockId>,
        scopes: &mut Vec<BTreeSet<ValueId>>,
        pred_branch_blocks: Option<&BTreeSet<BlockId>>,
        in_pred_loop: bool,
    ) {
        let is_in_scope = |v: ValueId, scopes: &[BTreeSet<ValueId>]| -> bool {
            scopes.iter().rev().any(|s| s.contains(&v))
        };
        let mut idx = 0usize;
        while idx < nodes.len() {
            if let Some(bset) = pred_branch_blocks {
                if self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop) {
                    let start = idx;
                    idx += 1;
                    while idx < nodes.len()
                        && self.is_plain_pred_chunk_node(&nodes[idx], bset, in_pred_loop)
                    {
                        idx += 1;
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        &nodes[start..idx],
                        def_block,
                        scopes,
                        None,
                        false,
                    );
                    scopes.pop();
                    continue;
                }
            }
            let node = &nodes[idx];
            idx += 1;
            match node {
                StructuredNode::BasicBlock(bi) => {
                    for inst in &self.func.blocks[*bi].insts {
                        if let AirInst::Phi { result, .. } = inst {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(*result);
                            }
                            continue;
                        }
                        for_each_inst_operand(inst, &mut |v| {
                            if def_block.contains_key(&v) && !is_in_scope(v, scopes) {
                                self.cross_block_vals.insert(v);
                            }
                        });
                        if let Some(res) = inst.result_id() {
                            if let Some(top) = scopes.last_mut() {
                                top.insert(res);
                            }
                        }
                    }
                }
                StructuredNode::PhiEdge { from, to } => {
                    if let Some(phis) = self.block_phis.get(to) {
                        for (_, _, incoming) in phis {
                            for &(v, inc_from) in incoming {
                                if inc_from == *from
                                    && def_block.contains_key(&v)
                                    && !is_in_scope(v, scopes)
                                {
                                    self.cross_block_vals.insert(v);
                                }
                            }
                        }
                    }
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    let has_sub = self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body);
                    let pred_this_if =
                        has_sub && !self.is_air_value_workgroup_uniform(*cond_val, 0);
                    if pred_this_if {
                        for branch in [then_body, else_body] {
                            if branch.is_empty() {
                                continue;
                            }
                            scopes.push(BTreeSet::new());
                            if self.nodes_contain_emulated_subgroup(branch) {
                                let mut sub_bset = BTreeSet::new();
                                Self::collect_node_blocks(branch, &mut sub_bset);
                                self.collect_needed_spills_inner(
                                    branch,
                                    def_block,
                                    scopes,
                                    Some(&sub_bset),
                                    in_pred_loop,
                                );
                            } else {
                                self.collect_needed_spills_inner(
                                    branch, def_block, scopes, None, false,
                                );
                            }
                            scopes.pop();
                        }
                    } else {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            then_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            else_body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    if def_block.contains_key(cond_val) && !is_in_scope(*cond_val, scopes) {
                        self.cross_block_vals.insert(*cond_val);
                    }
                    for (_, body) in cases {
                        scopes.push(BTreeSet::new());
                        self.collect_needed_spills_inner(
                            body,
                            def_block,
                            scopes,
                            pred_branch_blocks,
                            in_pred_loop,
                        );
                        scopes.pop();
                    }
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        default_body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        in_pred_loop,
                    );
                    scopes.pop();
                }
                StructuredNode::Loop { body, .. } => {
                    scopes.push(BTreeSet::new());
                    self.collect_needed_spills_inner(
                        body,
                        def_block,
                        scopes,
                        pred_branch_blocks,
                        pred_branch_blocks.is_some(),
                    );
                    scopes.pop();
                }
                StructuredNode::StateMachine { blocks, .. } => {
                    // Inside a state machine each block executes in an isolated switch arm, so
                    // any cross-block value used inside the state machine or on any outgoing
                    // PHI edge (including edges to exit blocks outside `blocks`) must be spilled.
                    let mut sm_succs: Vec<(BlockId, BlockId)> = Vec::new();
                    for &bi in blocks {
                        for inst in &self.func.blocks[bi].insts {
                            if let AirInst::Phi { incoming, .. } = inst {
                                for &(v, _) in incoming {
                                    if def_block.contains_key(&v) {
                                        self.cross_block_vals.insert(v);
                                    }
                                }
                            } else {
                                for_each_inst_operand(inst, &mut |v| {
                                    if let Some(&db) = def_block.get(&v) {
                                        if db != bi {
                                            self.cross_block_vals.insert(v);
                                        }
                                    }
                                });
                            }
                        }
                        match self.func.blocks[bi].insts.last() {
                            Some(AirInst::Br { dest }) => sm_succs.push((bi, *dest)),
                            Some(AirInst::CondBr {
                                true_dest,
                                false_dest,
                                ..
                            }) => {
                                sm_succs.push((bi, *true_dest));
                                sm_succs.push((bi, *false_dest));
                            }
                            Some(AirInst::Switch {
                                default_dest,
                                cases,
                                ..
                            }) => {
                                sm_succs.push((bi, *default_dest));
                                for &(_, dst) in cases {
                                    sm_succs.push((bi, dst));
                                }
                            }
                            _ => {}
                        }
                    }
                    for (from_bb, to_bb) in sm_succs {
                        if let Some(phis) = self.block_phis.get(&to_bb) {
                            for (_, _, incoming) in phis {
                                for &(v, inc_from) in incoming {
                                    if inc_from == from_bb {
                                        if let Some(&db) = def_block.get(&v) {
                                            if db != from_bb {
                                                self.cross_block_vals.insert(v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                StructuredNode::Return(Some(v)) => {
                    if def_block.contains_key(v) && !is_in_scope(*v, scopes) {
                        self.cross_block_vals.insert(*v);
                    }
                }
                StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return(None) => {}
            }
        }
    }

    pub(in crate::lower) fn emit_predicated_if(
        &mut self,
        cond: naga::Handle<naga::Expression>,
        then_body: &[StructuredNode],
        else_body: &[StructuredNode],
        outer_pred: Option<naga::Handle<naga::Expression>>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.const_spill_vals.clear();
        let cond = self.coerce_to_bool_scalar(cond, out);
        let then_pred = if let Some(outer) = outer_pred {
            if then_body.is_empty() {
                None
            } else {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: cond,
                    },
                ))
            }
        } else if then_body.is_empty() {
            None
        } else {
            Some(cond)
        };
        let else_pred = if else_body.is_empty() {
            None
        } else {
            let not_c = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: cond,
                },
            );
            if let Some(outer) = outer_pred {
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: outer,
                        right: not_c,
                    },
                ))
            } else {
                Some(not_c)
            }
        };

        for (branch, branch_pred) in [(then_body, then_pred), (else_body, else_pred)] {
            let Some(pred) = branch_pred else {
                continue;
            };
            if self.nodes_contain_emulated_subgroup(branch) {
                let mut bset = BTreeSet::new();
                Self::collect_node_blocks(branch, &mut bset);
                let prev_pred = self.active_pred;
                self.active_pred = Some(pred);
                self.push_scope();
                self.emit_nodes_predicated(branch, pred, &bset, in_pred_loop, out)?;
                self.pop_scope();
                self.active_pred = prev_pred;
            } else {
                let mut accept = naga::Block::new();
                self.push_scope();
                self.emit_nodes(branch, &mut accept)?;
                self.pop_scope();
                if !accept.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        self.const_spill_vals.clear();
        Ok(())
    }

    pub(in crate::lower) fn emit_nodes_predicated(
        &mut self,
        nodes: &[StructuredNode],
        pred: naga::Handle<naga::Expression>,
        branch_blocks: &BTreeSet<BlockId>,
        in_pred_loop: bool,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let mut idx = 0usize;
        while idx < nodes.len() {
            if self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop) {
                let start = idx;
                idx += 1;
                while idx < nodes.len()
                    && self.is_plain_pred_chunk_node(&nodes[idx], branch_blocks, in_pred_loop)
                {
                    idx += 1;
                }
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_nodes(&nodes[start..idx], &mut guarded)?;
                self.pop_scope();
                if !guarded.is_empty() {
                    out.push(
                        naga::Statement::If {
                            condition: pred,
                            accept: guarded,
                            reject: naga::Block::new(),
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                continue;
            }
            let node = &nodes[idx];
            idx += 1;
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block_predicated(*bi, pred, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
                    // Internal branch PHIs (such as loop induction counters) execute
                    // unconditionally so all lanes remain workgroup-uniform through barriers.
                    self.emit_phi_edge(*from, *to, out)?;
                }
                StructuredNode::If {
                    cond_val,
                    then_body,
                    else_body,
                } => {
                    let cond = self.eval_bool(*cond_val, out)?;
                    if let Some(const_b) = self.try_eval_const_bool_expr(cond) {
                        let chosen = if const_b { then_body } else { else_body };
                        self.emit_nodes_predicated(chosen, pred, branch_blocks, in_pred_loop, out)?;
                    } else if (self.nodes_contain_emulated_subgroup(then_body)
                        || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(
                            cond,
                            then_body,
                            else_body,
                            Some(pred),
                            in_pred_loop,
                            out,
                        )?;
                    } else {
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            then_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut accept,
                        )?;
                        self.pop_scope();

                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            else_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut reject,
                        )?;
                        self.pop_scope();

                        out.push(
                            naga::Statement::If {
                                condition: cond,
                                accept,
                                reject,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                }
                StructuredNode::Switch {
                    cond_val,
                    cases,
                    default_body,
                } => {
                    let cond_ty = self.air.resolve_value(self.func, *cond_val)?.ty;
                    if matches!(self.air.get_type(cond_ty)?, AirType::Int(64)) {
                        let sel64 = self.eval_switch_selector_i64(*cond_val, out)?;
                        if let Some(const_sel) = self.try_eval_const_switch_selector_i64(sel64) {
                            let mut matched: Option<&[StructuredNode]> = None;
                            for (vals, body_nodes) in cases {
                                if vals.contains(&const_sel) {
                                    matched = Some(body_nodes.as_slice());
                                    break;
                                }
                            }
                            let chosen = matched.unwrap_or(default_body.as_slice());
                            self.emit_nodes_predicated(
                                chosen,
                                pred,
                                branch_blocks,
                                in_pred_loop,
                                out,
                            )?;
                            continue;
                        }
                        let mut seen_u64: BTreeSet<u64> = BTreeSet::new();
                        let mut arm_vals: Vec<Vec<u64>> = Vec::new();
                        let mut arm_bodies: Vec<&[StructuredNode]> = Vec::new();
                        for (vals, body_nodes) in cases {
                            let dedup_vals: Vec<u64> = vals
                                .iter()
                                .copied()
                                .filter(|v| seen_u64.insert(*v))
                                .collect();
                            if dedup_vals.is_empty() {
                                continue;
                            }
                            arm_vals.push(dedup_vals);
                            arm_bodies.push(body_nodes.as_slice());
                        }
                        if arm_vals.is_empty() {
                            self.push_scope();
                            self.emit_nodes_predicated(
                                default_body,
                                pred,
                                branch_blocks,
                                in_pred_loop,
                                out,
                            )?;
                            self.pop_scope();
                            continue;
                        }
                        let selector = self.emit_i64_switch_arm_selector(sel64, &arm_vals, out)?;
                        let mut naga_cases = Vec::with_capacity(arm_bodies.len() + 1);
                        for (idx, body_nodes) in arm_bodies.iter().enumerate() {
                            let mut cblk = naga::Block::new();
                            self.push_scope();
                            self.emit_nodes_predicated(
                                body_nodes,
                                pred,
                                branch_blocks,
                                in_pred_loop,
                                &mut cblk,
                            )?;
                            self.pop_scope();
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(idx as u32),
                                body: cblk,
                                fall_through: false,
                            });
                        }
                        let mut dblk = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            default_body,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut dblk,
                        )?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::Default,
                            body: dblk,
                            fall_through: false,
                        });
                        out.push(
                            naga::Statement::Switch {
                                selector,
                                cases: naga_cases,
                            },
                            naga::Span::UNDEFINED,
                        );
                        continue;
                    }
                    let raw_sel = self.eval_value(*cond_val, out)?;
                    let selector = self.normalize_switch_selector(raw_sel, cond_ty, out)?;
                    let case_mask = self.switch_case_mask(cond_ty);
                    if let Some(const_sel) = self.try_eval_const_u32_expr(selector) {
                        let mut matched: Option<&[StructuredNode]> = None;
                        for (vals, body_nodes) in cases {
                            if vals.iter().any(|&v| ((v as u32) & case_mask) == const_sel) {
                                matched = Some(body_nodes.as_slice());
                                break;
                            }
                        }
                        let chosen = matched.unwrap_or(default_body.as_slice());
                        self.emit_nodes_predicated(
                            chosen,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            out,
                        )?;
                        continue;
                    }
                    let mut seen_u32: BTreeSet<u32> = BTreeSet::new();
                    let mut naga_cases = Vec::new();
                    for (vals, body_nodes) in cases {
                        let dedup_vals: Vec<u32> = vals
                            .iter()
                            .map(|&v| (v as u32) & case_mask)
                            .filter(|v| seen_u32.insert(*v))
                            .collect();
                        if dedup_vals.is_empty() {
                            continue;
                        }
                        for &v in &dedup_vals[..dedup_vals.len() - 1] {
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(v),
                                body: naga::Block::new(),
                                fall_through: true,
                            });
                        }
                        let mut cblk = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes_predicated(
                            body_nodes,
                            pred,
                            branch_blocks,
                            in_pred_loop,
                            &mut cblk,
                        )?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes_predicated(
                        default_body,
                        pred,
                        branch_blocks,
                        in_pred_loop,
                        &mut dblk,
                    )?;
                    self.pop_scope();
                    naga_cases.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: dblk,
                        fall_through: false,
                    });
                    out.push(
                        naga::Statement::Switch {
                            selector,
                            cases: naga_cases,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Loop { header: _, body } => {
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes_predicated(body, pred, branch_blocks, true, &mut loop_body)?;
                    self.pop_scope();
                    out.push(
                        naga::Statement::Loop {
                            body: loop_body,
                            continuing: naga::Block::new(),
                            break_if: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                StructuredNode::Break => {
                    out.push(naga::Statement::Break, naga::Span::UNDEFINED);
                }
                StructuredNode::Continue => {
                    out.push(naga::Statement::Continue, naga::Span::UNDEFINED);
                }
                StructuredNode::Return(ret_val) => {
                    self.emit_stage_return(*ret_val, out)?;
                }
                StructuredNode::StateMachine { entry, blocks } => {
                    self.emit_state_machine(*entry, blocks, out)?;
                }
            }
        }
        Ok(())
    }

    pub(in crate::lower) fn emit_basic_block_predicated(
        &mut self,
        bi: BlockId,
        pred: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        debug_assert_eq!(self.active_pred, Some(pred));
        let insts = self.func.blocks[bi].insts.clone();
        for inst in &insts {
            if inst.is_terminator() {
                break;
            }
            if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
                return Err(AirError::Lower(
                    "emitted Naga expression budget exceeded".to_string(),
                ));
            }
            let is_void_side_effect = match inst {
                AirInst::Store { .. } | AirInst::AtomicStore { .. } => true,
                AirInst::Call {
                    callee,
                    result: None,
                    ..
                } => self.callee_name(*callee).is_some_and(|c| {
                    c.starts_with("llvm.memcpy.")
                        || c.starts_with("llvm.memmove.")
                        || c.starts_with("llvm.memset.")
                        || c.starts_with("air.atomic.")
                }),
                _ => false,
            };
            if is_void_side_effect {
                let mut guarded = naga::Block::new();
                self.emit_inst(inst, &mut guarded)?;
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                continue;
            }
            let valued_atomic = match inst {
                AirInst::AtomicRmw { result, ty, .. } | AirInst::AtomicLoad { result, ty, .. } => {
                    Some((*result, *ty))
                }
                AirInst::Call {
                    callee,
                    result: Some(res),
                    ty,
                    ..
                } if self
                    .callee_name(*callee)
                    .is_some_and(|c| c.starts_with("air.atomic.")) =>
                {
                    Some((*res, *ty))
                }
                _ => None,
            };
            if let Some((res_id, ty_id)) = valued_atomic {
                let nty = self.lower_value_type(ty_id)?;
                let tmp = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("_pred_atom_{res_id}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                let tmp_ptr = self.add_pre_emit(naga::Expression::LocalVariable(tmp));
                let mut guarded = naga::Block::new();
                self.push_scope();
                self.emit_inst(inst, &mut guarded)?;
                let val_expr = self.eval_value(res_id, &mut guarded)?;
                guarded.push(
                    naga::Statement::Store {
                        pointer: tmp_ptr,
                        value: val_expr,
                    },
                    naga::Span::UNDEFINED,
                );
                self.pop_scope();
                out.push(
                    naga::Statement::If {
                        condition: pred,
                        accept: guarded,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                let loaded = self.emit_expr(out, naga::Expression::Load { pointer: tmp_ptr });
                self.bind_val(res_id, loaded, out);
                continue;
            }
            self.emit_inst(inst, out)?;
        }
        Ok(())
    }
}
