// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded helper function inlining and AIR instruction/constant remapping.

use std::collections::HashMap;

use air2_core::air_ir::{
    AirBasicBlock, AirFunction, AirInst, AirModule, AirValue, AirValueKind, BlockId, ValueId,
};
use air2_core::error::AirError;

use super::{PendingInlineCall, MAX_INLINED_INSTS, MAX_INLINE_CALLS};

/// Inline non-declaration helper functions called by the kernel (bounded and cycle-safe).
pub(super) fn inline_helpers(air: &AirModule, root: &AirFunction) -> Result<AirFunction, AirError> {
    let mut func = root.clone();
    let mut total_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
    let mut inlined_count_per_fn: HashMap<usize, usize> = HashMap::new();

    for _step in 0..MAX_INLINE_CALLS {
        let mut found_call: Option<PendingInlineCall> = None;
        'outer: for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let AirInst::Call {
                    result,
                    callee,
                    args,
                    ..
                } = inst
                {
                    if let Ok(AirValue {
                        kind: AirValueKind::Function(callee_idx),
                        ..
                    }) = air.resolve_value(&func, *callee)
                    {
                        let cf = &air.functions[*callee_idx];
                        if !cf.is_proto && !cf.blocks.is_empty() {
                            if cf.value_id == func.value_id {
                                return Err(AirError::Lower(
                                    "recursive call to compute kernel is unsupported".to_string(),
                                ));
                            }
                            let c_uses = inlined_count_per_fn.entry(*callee_idx).or_insert(0);
                            if *c_uses >= 16 {
                                return Err(AirError::Lower(format!(
                                    "recursive or excessive helper inlining for '{}'",
                                    cf.name
                                )));
                            }
                            *c_uses += 1;
                            found_call = Some((bi, ii, *callee_idx, *result, args.clone()));
                            break 'outer;
                        }
                    }
                }
            }
        }
        let Some((call_bi, call_ii, callee_idx, call_res, call_args)) = found_call else {
            break;
        };

        let callee = &air.functions[callee_idx];
        let callee_insts: usize = callee.blocks.iter().map(|b| b.insts.len()).sum();
        total_insts = total_insts.saturating_add(callee_insts);
        if total_insts > MAX_INLINED_INSTS {
            return Err(AirError::Lower(
                "inlined instruction budget exceeded".to_string(),
            ));
        }

        // Split caller block at `call_ii`.
        let tail_insts = func.blocks[call_bi].insts.split_off(call_ii + 1);
        func.blocks[call_bi].insts.pop(); // remove Call

        let cont_bi = func.blocks.len();
        let callee_block_base = cont_bi + 1;
        func.blocks.push(AirBasicBlock { insts: tail_insts });

        // Update any PHI nodes referencing `call_bi` to now reference `cont_bi`.
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let AirInst::Phi { incoming, .. } = inst {
                    for (_, pred_b) in incoming.iter_mut() {
                        if *pred_b == call_bi {
                            *pred_b = cont_bi;
                        }
                    }
                }
            }
        }

        // Map callee local ValueIds -> caller ValueIds.
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        for (ai, &arg_v) in call_args.iter().enumerate() {
            if ai < callee.param_tys.len() {
                val_map.insert(callee.arg_value_base + ai, arg_v);
            }
        }
        let local_base = air.module_values.len() + func.local_values.len();
        for (li, lv) in callee.local_values.iter().enumerate() {
            let old_id = air.module_values.len() + li;
            if val_map.contains_key(&old_id) {
                continue;
            }
            let new_id = local_base + (func.local_values.len() - (local_base - air.module_values.len()));
            func.local_values.push(lv.clone());
            val_map.insert(old_id, new_id);
        }

        let remap_val = |v: ValueId| -> ValueId { val_map.get(&v).copied().unwrap_or(v) };
        let remap_blk = |b: BlockId| -> BlockId { callee_block_base + b };

        let mut ret_incoming: Vec<(ValueId, BlockId)> = Vec::new();
        for (cbi, cbb) in callee.blocks.iter().enumerate() {
            let mut new_insts = Vec::with_capacity(cbb.insts.len());
            for inst in &cbb.insts {
                match inst {
                    AirInst::Ret { val } => {
                        if let Some(rv) = val {
                            ret_incoming.push((remap_val(*rv), callee_block_base + cbi));
                        }
                        new_insts.push(AirInst::Br { dest: cont_bi });
                    }
                    other => new_insts.push(remap_inst(other, &remap_val, &remap_blk)),
                }
            }
            func.blocks.push(AirBasicBlock { insts: new_insts });
        }

        // Jump from caller split block to callee entry block.
        func.blocks[call_bi].insts.push(AirInst::Br {
            dest: callee_block_base,
        });

        // Wire return value into `call_res` via PHI at start of `cont_bi`.
        if let Some(res_id) = call_res {
            if !ret_incoming.is_empty() {
                let res_ty = callee.ret_ty;
                func.blocks[cont_bi].insts.insert(
                    0,
                    AirInst::Phi {
                        result: res_id,
                        ty: res_ty,
                        incoming: ret_incoming,
                    },
                );
            }
        }
    }
    Ok(func)
}

fn remap_inst(
    inst: &AirInst,
    rv: &impl Fn(ValueId) -> ValueId,
    rb: &impl Fn(BlockId) -> BlockId,
) -> AirInst {
    match inst {
        AirInst::BinOp {
            result,
            ty,
            op,
            lhs,
            rhs,
        } => AirInst::BinOp {
            result: rv(*result),
            ty: *ty,
            op: *op,
            lhs: rv(*lhs),
            rhs: rv(*rhs),
        },
        AirInst::UnOp {
            result,
            ty,
            op,
            operand,
        } => AirInst::UnOp {
            result: rv(*result),
            ty: *ty,
            op: *op,
            operand: rv(*operand),
        },
        AirInst::Cast {
            result,
            ty,
            op,
            operand,
        } => AirInst::Cast {
            result: rv(*result),
            ty: *ty,
            op: *op,
            operand: rv(*operand),
        },
        AirInst::Cmp {
            result,
            ty,
            pred,
            lhs,
            rhs,
        } => AirInst::Cmp {
            result: rv(*result),
            ty: *ty,
            pred: *pred,
            lhs: rv(*lhs),
            rhs: rv(*rhs),
        },
        AirInst::Select {
            result,
            ty,
            cond,
            true_val,
            false_val,
        } => AirInst::Select {
            result: rv(*result),
            ty: *ty,
            cond: rv(*cond),
            true_val: rv(*true_val),
            false_val: rv(*false_val),
        },
        AirInst::Load {
            result,
            ty,
            ptr,
            align,
        } => AirInst::Load {
            result: rv(*result),
            ty: *ty,
            ptr: rv(*ptr),
            align: *align,
        },
        AirInst::Store { ptr, val, align } => AirInst::Store {
            ptr: rv(*ptr),
            val: rv(*val),
            align: *align,
        },
        AirInst::Gep {
            result,
            ty,
            source_elem_ty,
            base,
            indices,
        } => AirInst::Gep {
            result: rv(*result),
            ty: *ty,
            source_elem_ty: *source_elem_ty,
            base: rv(*base),
            indices: indices.iter().map(|&x| rv(x)).collect(),
        },
        AirInst::Alloca {
            result,
            ty,
            alloc_ty,
            count,
        } => AirInst::Alloca {
            result: rv(*result),
            ty: *ty,
            alloc_ty: *alloc_ty,
            count: rv(*count),
        },
        AirInst::Phi {
            result,
            ty,
            incoming,
        } => AirInst::Phi {
            result: rv(*result),
            ty: *ty,
            incoming: incoming.iter().map(|&(v, b)| (rv(v), rb(b))).collect(),
        },
        AirInst::Call {
            result,
            ty,
            callee,
            args,
        } => AirInst::Call {
            result: result.map(rv),
            ty: *ty,
            callee: rv(*callee),
            args: args.iter().map(|&x| rv(x)).collect(),
        },
        AirInst::ExtractElement {
            result,
            ty,
            vec,
            index,
        } => AirInst::ExtractElement {
            result: rv(*result),
            ty: *ty,
            vec: rv(*vec),
            index: rv(*index),
        },
        AirInst::InsertElement {
            result,
            ty,
            vec,
            elem,
            index,
        } => AirInst::InsertElement {
            result: rv(*result),
            ty: *ty,
            vec: rv(*vec),
            elem: rv(*elem),
            index: rv(*index),
        },
        AirInst::ShuffleVector {
            result,
            ty,
            v1,
            v2,
            mask,
        } => AirInst::ShuffleVector {
            result: rv(*result),
            ty: *ty,
            v1: rv(*v1),
            v2: rv(*v2),
            mask: rv(*mask),
        },
        AirInst::ExtractValue {
            result,
            ty,
            agg,
            indices,
        } => AirInst::ExtractValue {
            result: rv(*result),
            ty: *ty,
            agg: rv(*agg),
            indices: indices.clone(),
        },
        AirInst::InsertValue {
            result,
            ty,
            agg,
            elem,
            indices,
        } => AirInst::InsertValue {
            result: rv(*result),
            ty: *ty,
            agg: rv(*agg),
            elem: rv(*elem),
            indices: indices.clone(),
        },
        AirInst::Freeze { result, ty, val } => AirInst::Freeze {
            result: rv(*result),
            ty: *ty,
            val: rv(*val),
        },
        AirInst::AtomicRmw {
            result,
            ty,
            op,
            ptr,
            val,
        } => AirInst::AtomicRmw {
            result: rv(*result),
            ty: *ty,
            op: *op,
            ptr: rv(*ptr),
            val: rv(*val),
        },
        AirInst::Fence => AirInst::Fence,
        AirInst::Ret { val } => AirInst::Ret { val: val.map(rv) },
        AirInst::Br { dest } => AirInst::Br { dest: rb(*dest) },
        AirInst::CondBr {
            cond,
            true_dest,
            false_dest,
        } => AirInst::CondBr {
            cond: rv(*cond),
            true_dest: rb(*true_dest),
            false_dest: rb(*false_dest),
        },
        AirInst::Switch {
            cond,
            default_dest,
            cases,
        } => AirInst::Switch {
            cond: rv(*cond),
            default_dest: rb(*default_dest),
            cases: cases.iter().map(|&(c, d)| (c, rb(d))).collect(),
        },
        AirInst::Unreachable => AirInst::Unreachable,
    }
}

