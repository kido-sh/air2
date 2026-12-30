// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! SSA value, local, block, and return-exit remapping for closed-set VFT inline lowering.

use std::collections::{BTreeMap, HashMap};

use air2_core::air_ir::BlockId;

use crate::lir::{
    LirBlock, LirCmpPred, LirConst, LirInst, LirPtr, LirType, LirValId, LocalId, PtrRoot,
};
use crate::vft_inline::{blocks_have_return_in_loop, ExpandState, RetFlagInfo};

pub(crate) fn preassign_ids(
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
pub(crate) fn remap_blocks(
    blocks: &[LirBlock],
    result_dst: Option<LirValId>,
    ret_ty: &LirType,
    val_map: &HashMap<LirValId, LirValId>,
    local_map: &HashMap<LocalId, LocalId>,
    block_map: &HashMap<BlockId, BlockId>,
    st: &mut ExpandState,
    extra_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    ret_sources: &mut Vec<(LirValId, BlockId)>,
    break_on_return: bool,
    inside_inner_loop: bool,
    ret_flag: Option<RetFlagInfo>,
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
                    if inside_inner_loop {
                        if let Some(rf) = ret_flag {
                            new_insts.push(LirInst::Store {
                                ptr: LirPtr {
                                    val: rf.ptr_val,
                                    space: crate::lir::PtrSpace::Local,
                                    root: PtrRoot::Local(rf.local),
                                    const_offset: Some(0),
                                    align_mul: 4,
                                    align_off: 0,
                                    access: crate::lir::PtrAccess::ReadWrite,
                                },
                                val: rf.c1,
                                align: 4,
                                atomic: false,
                                atomic_sem: crate::lir::LirAtomicSem::RELAXED,
                            });
                        }
                    }
                    if break_on_return {
                        new_insts.push(LirInst::Break);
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
                    atomic_sem,
                } => new_insts.push(LirInst::Load {
                    result: mv(*result),
                    ty: ty.clone(),
                    ptr: mp(ptr),
                    align: *align,
                    atomic: *atomic,
                    atomic_sem: *atomic_sem,
                }),
                LirInst::Store {
                    ptr,
                    val,
                    align,
                    atomic,
                    atomic_sem,
                } => new_insts.push(LirInst::Store {
                    ptr: mp(ptr),
                    val: mv(*val),
                    align: *align,
                    atomic: *atomic,
                    atomic_sem: *atomic_sem,
                }),
                LirInst::AtomicRmw {
                    result,
                    ty,
                    op,
                    ptr,
                    val,
                    sem,
                } => new_insts.push(LirInst::AtomicRmw {
                    result: mv(*result),
                    ty: ty.clone(),
                    op: *op,
                    ptr: mp(ptr),
                    val: mv(*val),
                    sem: *sem,
                }),
                LirInst::AtomicCas {
                    result,
                    ty,
                    ptr,
                    expected_ptr,
                    desired,
                    succ_sem,
                    fail_sem,
                } => new_insts.push(LirInst::AtomicCas {
                    result: mv(*result),
                    ty: ty.clone(),
                    ptr: mp(ptr),
                    expected_ptr: mp(expected_ptr),
                    desired: mv(*desired),
                    succ_sem: *succ_sem,
                    fail_sem: *fail_sem,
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
                    flip_front_face: mv(*flip_front_face),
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
                } => new_insts.push(LirInst::RayQueryGet {
                    result: mv(*result),
                    ty: ty.clone(),
                    query: ml(*query),
                    committed: *committed,
                    field: *field,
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
                        break_on_return,
                        inside_inner_loop,
                        ret_flag,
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
                        break_on_return,
                        inside_inner_loop,
                        ret_flag,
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
                                    break_on_return,
                                    inside_inner_loop,
                                    ret_flag,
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
                        break_on_return,
                        inside_inner_loop,
                        ret_flag,
                    ),
                }),
                LirInst::Loop { header, body } => {
                    let loop_can_return = blocks_have_return_in_loop(body, true);
                    new_insts.push(LirInst::Loop {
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
                            break_on_return,
                            true,
                            ret_flag,
                        ),
                    });
                    if break_on_return && loop_can_return {
                        if let Some(rf) = ret_flag {
                            let loaded = st.alloc_val();
                            let is_ret = st.alloc_val();
                            let brk_bid = st.alloc_block();
                            new_insts.push(LirInst::Load {
                                result: loaded,
                                ty: LirType::Int {
                                    bits: 32,
                                    signed: false,
                                },
                                ptr: LirPtr {
                                    val: rf.ptr_val,
                                    space: crate::lir::PtrSpace::Local,
                                    root: PtrRoot::Local(rf.local),
                                    const_offset: Some(0),
                                    align_mul: 4,
                                    align_off: 0,
                                    access: crate::lir::PtrAccess::ReadWrite,
                                },
                                align: 4,
                                atomic: false,
                                atomic_sem: crate::lir::LirAtomicSem::RELAXED,
                            });
                            new_insts.push(LirInst::Cmp {
                                result: is_ret,
                                pred: LirCmpPred::INe,
                                lhs: loaded,
                                rhs: rf.c0,
                            });
                            new_insts.push(LirInst::If {
                                cond: is_ret,
                                then_blocks: vec![LirBlock {
                                    id: brk_bid,
                                    insts: vec![LirInst::Break],
                                }],
                                else_blocks: Vec::new(),
                            });
                        }
                    }
                }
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

pub(crate) fn scan_max_ids(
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
            if let LirInst::Alloca { local, .. }
            | LirInst::RayQueryInit { query: local, .. }
            | LirInst::RayQueryProceed { query: local, .. }
            | LirInst::RayQueryConfirm { query: local }
            | LirInst::RayQueryTerminate { query: local }
            | LirInst::RayQueryGet { query: local, .. } = inst
            {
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
