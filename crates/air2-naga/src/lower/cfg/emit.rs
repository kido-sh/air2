// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Structured CFG emission, state-machine lowering, parallel PHI copies, and basic blocks.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{AirInst, AirType, BlockId};
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;

use crate::lower::{LowerCtx, MAX_NAGA_EXPRS};

impl<'a> LowerCtx<'a> {
    pub(in crate::lower) fn emit_nodes(
        &mut self,
        nodes: &[StructuredNode],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(bi) => {
                    self.emit_basic_block(*bi, out)?;
                }
                StructuredNode::PhiEdge { from, to } => {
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
                        self.emit_nodes(chosen, out)?;
                    } else if self.has_emulated_subgroups
                        && (self.nodes_contain_emulated_subgroup(then_body)
                            || self.nodes_contain_emulated_subgroup(else_body))
                        && !self.is_air_value_workgroup_uniform(*cond_val, 0)
                    {
                        self.emit_predicated_if(cond, then_body, else_body, None, false, out)?;
                    } else {
                        let saved_consts = self.const_spill_vals.clone();
                        let mut accept = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(then_body, &mut accept)?;
                        self.pop_scope();
                        let then_consts = self.const_spill_vals.clone();

                        self.const_spill_vals = saved_consts;
                        let mut reject = naga::Block::new();
                        self.push_scope();
                        self.emit_nodes(else_body, &mut reject)?;
                        self.pop_scope();
                        let else_consts = std::mem::take(&mut self.const_spill_vals);
                        for (lv, lit) in then_consts {
                            if else_consts.get(&lv) == Some(&lit) {
                                self.const_spill_vals.insert(lv, lit);
                            }
                        }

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
                            self.emit_nodes(chosen, out)?;
                            continue;
                        }
                        self.const_spill_vals.clear();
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
                            self.emit_nodes(default_body, out)?;
                            self.pop_scope();
                            self.const_spill_vals.clear();
                            continue;
                        }
                        let selector = self.emit_i64_switch_arm_selector(sel64, &arm_vals, out)?;
                        let mut naga_cases = Vec::with_capacity(arm_bodies.len() + 1);
                        for (idx, body_nodes) in arm_bodies.iter().enumerate() {
                            let mut cblk = naga::Block::new();
                            self.const_spill_vals.clear();
                            self.push_scope();
                            self.emit_nodes(body_nodes, &mut cblk)?;
                            self.pop_scope();
                            naga_cases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(idx as u32),
                                body: cblk,
                                fall_through: false,
                            });
                        }
                        let mut dblk = naga::Block::new();
                        self.const_spill_vals.clear();
                        self.push_scope();
                        self.emit_nodes(default_body, &mut dblk)?;
                        self.pop_scope();
                        self.const_spill_vals.clear();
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
                        self.emit_nodes(chosen, out)?;
                        continue;
                    }
                    self.const_spill_vals.clear();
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
                        self.const_spill_vals.clear();
                        self.push_scope();
                        self.emit_nodes(body_nodes, &mut cblk)?;
                        self.pop_scope();
                        naga_cases.push(naga::SwitchCase {
                            value: naga::SwitchValue::U32(dedup_vals[dedup_vals.len() - 1]),
                            body: cblk,
                            fall_through: false,
                        });
                    }
                    let mut dblk = naga::Block::new();
                    self.const_spill_vals.clear();
                    self.push_scope();
                    self.emit_nodes(default_body, &mut dblk)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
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
                    self.const_spill_vals.clear();
                    let mut loop_body = naga::Block::new();
                    self.push_scope();
                    self.emit_nodes(body, &mut loop_body)?;
                    self.pop_scope();
                    self.const_spill_vals.clear();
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

    pub(in crate::lower) fn emit_state_machine(
        &mut self,
        entry: BlockId,
        blocks: &[BlockId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.const_spill_vals.clear();
        let prev_sm = self.in_state_machine;
        self.in_state_machine = true;

        let pc_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_pc".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let done_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air_done".to_string()),
                ty: self.ty_bool,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let sm_ret_ty = self
            .stage_return_plan
            .as_ref()
            .map(|plan| plan.ret_ty)
            .or_else(|| self.helper_ret_naga_ty.map(|(_, ty)| ty));
        let ret_var = sm_ret_ty.map(|ty| {
            self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some("_air_ret".to_string()),
                    ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            )
        });

        let pc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(pc_var));
        let done_ptr = self.add_pre_emit(naga::Expression::LocalVariable(done_var));
        let ret_ptr = ret_var.map(|rv| self.add_pre_emit(naga::Expression::LocalVariable(rv)));
        let init_pc = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            entry as u32,
        )));
        let init_done = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)));
        out.push(
            naga::Statement::Store {
                pointer: pc_ptr,
                value: init_pc,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: init_done,
            },
            naga::Span::UNDEFINED,
        );

        let mut loop_body = naga::Block::new();
        let cur_pc = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: pc_ptr });

        let mut cases = Vec::with_capacity(blocks.len() + 1);
        for &bi in blocks {
            let mut cblk = naga::Block::new();
            // Fresh isolated scope per state-machine block (keeps only arg_values visible!).
            let saved_scopes = std::mem::take(&mut self.scope_stack);
            let saved_i64_hi_scopes = std::mem::take(&mut self.i64_hi_scope_stack);
            let saved_ptr_scopes = std::mem::take(&mut self.ptr_scope_stack);
            let saved_agg_ptr_scopes = std::mem::take(&mut self.agg_ptr_scope_stack);
            self.scope_stack = vec![self.arg_values.clone()];
            self.i64_hi_scope_stack = vec![self.arg_i64_hi.clone()];
            self.ptr_scope_stack = vec![HashMap::new()];
            self.agg_ptr_scope_stack = vec![HashMap::new()];

            self.emit_basic_block(bi, &mut cblk)?;

            // Emit state transition from block terminator.
            match self.func.blocks[bi].insts.last() {
                Some(AirInst::Br { dest }) => {
                    self.emit_phi_edge(bi, *dest, &mut cblk)?;
                    let next = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *dest as u32,
                    )));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: next,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::CondBr {
                    cond,
                    true_dest,
                    false_dest,
                }) => {
                    let c = self.eval_bool(*cond, &mut cblk)?;
                    let mut tb = naga::Block::new();
                    self.emit_phi_edge(bi, *true_dest, &mut tb)?;
                    let tv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *true_dest as u32,
                    )));
                    tb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: tv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let mut fb = naga::Block::new();
                    self.emit_phi_edge(bi, *false_dest, &mut fb)?;
                    let fv = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        *false_dest as u32,
                    )));
                    fb.push(
                        naga::Statement::Store {
                            pointer: pc_ptr,
                            value: fv,
                        },
                        naga::Span::UNDEFINED,
                    );
                    cblk.push(
                        naga::Statement::If {
                            condition: c,
                            accept: tb,
                            reject: fb,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                Some(AirInst::Switch {
                    cond,
                    default_dest,
                    cases: sw_cases,
                }) => {
                    let cond_ty = self.air.resolve_value(self.func, *cond)?.ty;
                    if matches!(self.air.get_type(cond_ty)?, AirType::Int(64)) {
                        let sel64 = self.eval_switch_selector_i64(*cond, &mut cblk)?;
                        let mut target_vals: BTreeMap<BlockId, Vec<u64>> = BTreeMap::new();
                        let mut seen = BTreeSet::new();
                        for &(val, dst) in sw_cases {
                            if seen.insert(val) && dst != *default_dest {
                                target_vals.entry(dst).or_default().push(val);
                            }
                        }
                        if target_vals.is_empty() {
                            self.emit_phi_edge(bi, *default_dest, &mut cblk)?;
                            let dv = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(*default_dest as u32),
                            ));
                            cblk.push(
                                naga::Statement::Store {
                                    pointer: pc_ptr,
                                    value: dv,
                                },
                                naga::Span::UNDEFINED,
                            );
                        } else {
                            let mut arm_dsts = Vec::with_capacity(target_vals.len());
                            let mut arm_vals = Vec::with_capacity(target_vals.len());
                            for (dst, vals) in target_vals {
                                if !vals.is_empty() {
                                    arm_dsts.push(dst);
                                    arm_vals.push(vals);
                                }
                            }
                            let sel =
                                self.emit_i64_switch_arm_selector(sel64, &arm_vals, &mut cblk)?;
                            let mut ncases = Vec::with_capacity(arm_dsts.len() + 1);
                            for (idx, dst) in arm_dsts.into_iter().enumerate() {
                                let mut arm = naga::Block::new();
                                self.emit_phi_edge(bi, dst, &mut arm)?;
                                let nv = self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(dst as u32),
                                ));
                                arm.push(
                                    naga::Statement::Store {
                                        pointer: pc_ptr,
                                        value: nv,
                                    },
                                    naga::Span::UNDEFINED,
                                );
                                ncases.push(naga::SwitchCase {
                                    value: naga::SwitchValue::U32(idx as u32),
                                    body: arm,
                                    fall_through: false,
                                });
                            }
                            let mut darm = naga::Block::new();
                            self.emit_phi_edge(bi, *default_dest, &mut darm)?;
                            let dv = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(*default_dest as u32),
                            ));
                            darm.push(
                                naga::Statement::Store {
                                    pointer: pc_ptr,
                                    value: dv,
                                },
                                naga::Span::UNDEFINED,
                            );
                            ncases.push(naga::SwitchCase {
                                value: naga::SwitchValue::Default,
                                body: darm,
                                fall_through: false,
                            });
                            cblk.push(
                                naga::Statement::Switch {
                                    selector: sel,
                                    cases: ncases,
                                },
                                naga::Span::UNDEFINED,
                            );
                        }
                    } else {
                        let raw_sel = self.eval_value(*cond, &mut cblk)?;
                        let sel = self.normalize_switch_selector(raw_sel, cond_ty, &mut cblk)?;
                        let case_mask = self.switch_case_mask(cond_ty);
                        let mut target_vals: BTreeMap<BlockId, Vec<u32>> = BTreeMap::new();
                        let mut seen = BTreeSet::new();
                        for &(val, dst) in sw_cases {
                            let masked = (val as u32) & case_mask;
                            if seen.insert(masked) {
                                target_vals.entry(dst).or_default().push(masked);
                            }
                        }
                        let mut ncases = Vec::new();
                        for (dst, vals) in target_vals {
                            if dst == *default_dest || vals.is_empty() {
                                continue;
                            }
                            for &v in &vals[..vals.len() - 1] {
                                ncases.push(naga::SwitchCase {
                                    value: naga::SwitchValue::U32(v),
                                    body: naga::Block::new(),
                                    fall_through: true,
                                });
                            }
                            let mut arm = naga::Block::new();
                            self.emit_phi_edge(bi, dst, &mut arm)?;
                            let nv = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(dst as u32),
                            ));
                            arm.push(
                                naga::Statement::Store {
                                    pointer: pc_ptr,
                                    value: nv,
                                },
                                naga::Span::UNDEFINED,
                            );
                            ncases.push(naga::SwitchCase {
                                value: naga::SwitchValue::U32(vals[vals.len() - 1]),
                                body: arm,
                                fall_through: false,
                            });
                        }
                        let mut darm = naga::Block::new();
                        self.emit_phi_edge(bi, *default_dest, &mut darm)?;
                        let dv = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32(*default_dest as u32),
                        ));
                        darm.push(
                            naga::Statement::Store {
                                pointer: pc_ptr,
                                value: dv,
                            },
                            naga::Span::UNDEFINED,
                        );
                        ncases.push(naga::SwitchCase {
                            value: naga::SwitchValue::Default,
                            body: darm,
                            fall_through: false,
                        });
                        cblk.push(
                            naga::Statement::Switch {
                                selector: sel,
                                cases: ncases,
                            },
                            naga::Span::UNDEFINED,
                        );
                    }
                }
                Some(AirInst::Ret { val }) => {
                    if let Some(rp) = ret_ptr {
                        if let Some(plan) = self.stage_return_plan.clone() {
                            let packed = self.pack_stage_return_value(&plan, *val, &mut cblk)?;
                            cblk.push(
                                naga::Statement::Store {
                                    pointer: rp,
                                    value: packed,
                                },
                                naga::Span::UNDEFINED,
                            );
                        } else if let Some((ret_air_ty, ret_naga_ty)) = self.helper_ret_naga_ty {
                            let packed = self.eval_helper_return_value(
                                ret_air_ty,
                                ret_naga_ty,
                                *val,
                                &mut cblk,
                            )?;
                            cblk.push(
                                naga::Statement::Store {
                                    pointer: rp,
                                    value: packed,
                                },
                                naga::Span::UNDEFINED,
                            );
                        }
                    }
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
                _ => {
                    let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
                    cblk.push(
                        naga::Statement::Store {
                            pointer: done_ptr,
                            value: t,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }

            self.scope_stack = saved_scopes;
            self.i64_hi_scope_stack = saved_i64_hi_scopes;
            self.ptr_scope_stack = saved_ptr_scopes;
            self.agg_ptr_scope_stack = saved_agg_ptr_scopes;

            cases.push(naga::SwitchCase {
                value: naga::SwitchValue::U32(bi as u32),
                body: cblk,
                fall_through: false,
            });
        }
        let mut def_blk = naga::Block::new();
        let t = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)));
        def_blk.push(
            naga::Statement::Store {
                pointer: done_ptr,
                value: t,
            },
            naga::Span::UNDEFINED,
        );
        cases.push(naga::SwitchCase {
            value: naga::SwitchValue::Default,
            body: def_blk,
            fall_through: false,
        });

        loop_body.push(
            naga::Statement::Switch {
                selector: cur_pc,
                cases,
            },
            naga::Span::UNDEFINED,
        );
        let is_done = self.emit_expr(
            &mut loop_body,
            naga::Expression::Load { pointer: done_ptr },
        );
        let mut brk_blk = naga::Block::new();
        brk_blk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: is_done,
                accept: brk_blk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );

        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        if let Some(rp) = ret_ptr {
            let rv = self.emit_expr(out, naga::Expression::Load { pointer: rp });
            out.push(
                naga::Statement::Return { value: Some(rv) },
                naga::Span::UNDEFINED,
            );
        }
        self.in_state_machine = prev_sm;
        Ok(())
    }

    pub(in crate::lower) fn emit_phi_edge(
        &mut self,
        from: BlockId,
        to: BlockId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let Some(phis) = self.block_phis.get(&to).cloned() else {
            return Ok(());
        };
        // Evaluate all incoming RHS values FIRST (parallel PHI copy semantics!).
        enum PendingPhi {
            Value(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
            Ptr(naga::Handle<naga::LocalVariable>, naga::Handle<naga::Expression>),
        }
        let mut pending = Vec::new();
        for (res_id, ty_id, incoming) in phis {
            let Some(&(src_val, _)) = incoming.iter().find(|&&(_, b)| b == from) else {
                continue;
            };
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&ppv) = self.ptr_phi_vars.get(&res_id) {
                    let pinfo = self.eval_ptr(src_val, out)?;
                    let off_expr = if ppv.word_aligned {
                        self.offset_to_word_u32_expr(pinfo.offset, out)
                    } else {
                        self.offset_to_u32_expr(pinfo.offset, out)
                    };
                    pending.push(PendingPhi::Ptr(ppv.offset_var, off_expr));
                    if let Some(tv) = ppv.tag_var {
                        let tag_expr = self.remap_ptr_tag_to_base(pinfo, ppv.base, src_val, out)?;
                        pending.push(PendingPhi::Ptr(tv, tag_expr));
                    } else {
                        self.verify_single_origin_spill_base(pinfo.base, ppv.base, src_val)?;
                    }
                }
            } else if let Some(&lv) = self.spill_vars.get(&res_id) {
                let rhs = self.eval_value(src_val, out)?;
                pending.push(PendingPhi::Value(lv, rhs));
                if let Some(&hi_lv) = self.i64_hi_spill_vars.get(&res_id) {
                    let rhs_hi = self.eval_i64_hi_or_zero(src_val, out)?;
                    pending.push(PendingPhi::Ptr(hi_lv, rhs_hi));
                }
            }
        }
        for p in pending {
            match p {
                PendingPhi::Value(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                    if !self.in_state_machine && self.active_pred.is_none() {
                        if let Some(lit) = self.try_extract_scalar_const_lit(rhs) {
                            self.const_spill_vals.insert(lv, lit);
                        } else {
                            self.const_spill_vals.remove(&lv);
                        }
                    } else {
                        self.const_spill_vals.remove(&lv);
                    }
                }
                PendingPhi::Ptr(lv, rhs) => {
                    let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: rhs,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
        }
        Ok(())
    }

    pub(in crate::lower) fn emit_basic_block(&mut self, bi: BlockId, out: &mut naga::Block) -> Result<(), AirError> {
        self.cur_block = bi;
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
            self.emit_inst(inst, out)?;
        }
        Ok(())
    }
}
