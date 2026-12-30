// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Full-use pointer provenance classifier for hybrid Set 0 Push-Descriptor SSBOs
//! (`VK_EXT_robustness2` `robustBufferAccess2`) and exact shader feature flag reflection.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::AirBuiltin;
use air2_core::graphics_ir::{ShaderStageKind, StageOutputKind};
use air2_core::{
    BDA_GFX_MAX_STAGE_SSBOS, ROOT_BLOCK_MAX_BUFFERS, SHADER_FLAG_USES_CLIP_DISTANCE,
    SHADER_FLAG_USES_FBFETCH, SHADER_FLAG_USES_GUEST_VA_TABLE, SHADER_FLAG_USES_RAY_QUERY,
    SHADER_FLAG_USES_SUBGROUPS, SHADER_FLAG_USES_VERTEX_STORES,
};

use crate::lir::{
    lir_type_layout, AirLowerOptions, LirBarrierScope, LirBlock, LirCastOp, LirInst, LirModule,
    LirParamKind, LirPtr, LirType, LirValId, PtrRoot, PtrSpace, PushSsboKind, RootId,
};

const CAND_U32: u8 = 1 << 0;
const CAND_F16: u8 = 1 << 1;
const CAND_U16: u8 = 1 << 2;
const CAND_U8: u8 = 1 << 3;
const CAND_BYTE_IN_U32: u8 = 1 << 4;

fn pick_push_ssbo_kind(mask: u8) -> Option<PushSsboKind> {
    if (mask & CAND_U32) != 0 {
        Some(PushSsboKind::U32)
    } else if (mask & CAND_F16) != 0 {
        Some(PushSsboKind::F16)
    } else if (mask & CAND_U16) != 0 {
        Some(PushSsboKind::U16)
    } else if (mask & CAND_U8) != 0 {
        Some(PushSsboKind::U8)
    } else if (mask & CAND_BYTE_IN_U32) != 0 {
        Some(PushSsboKind::ByteInU32)
    } else {
        None
    }
}

/// Classify each buffer binding's `PUSH_SSBO` eligibility and compute exact `push_ssbo_mask`,
/// `uses_subgroups`, and `shader_flags` across the entire lowered [`LirModule`].
pub fn classify_push_ssbo_and_flags(module: &mut LirModule, options: &AirLowerOptions) {
    let mut uses_subgroups = false;
    let mut uses_guest_va_table = false;
    let mut uses_fbfetch = false;
    let mut uses_clip_distance = false;
    let mut uses_vertex_stores = false;
    let mut uses_ray_query = false;

    for out in &module.stage_outputs {
        if matches!(out.kind, StageOutputKind::ClipDistance { .. }) {
            uses_clip_distance = true;
        }
    }
    for b in &module.bindings {
        if b.space == PtrSpace::AccelStruct {
            uses_ray_query = true;
        }
        if module.stage == ShaderStageKind::Vertex
            && matches!(b.space, PtrSpace::Device | PtrSpace::Constant | PtrSpace::Image)
            && !b.read_only
        {
            uses_vertex_stores = true;
        }
    }

    for func in &module.funcs {
        for p in &func.params {
            match &p.kind {
                LirParamKind::Builtin(b) if b.is_subgroup() => {
                    uses_subgroups = true;
                }
                LirParamKind::RenderTargetInput { .. } => {
                    uses_fbfetch = true;
                }
                _ => {}
            }
        }
        scan_blocks_flags(
            &func.blocks,
            module.stage,
            &mut uses_subgroups,
            &mut uses_guest_va_table,
            &mut uses_vertex_stores,
            &mut uses_ray_query,
        );
    }

    let mut shader_flags = module.shader_flags & air2_core::SHADER_FLAG_USES_VFT;
    if uses_subgroups {
        shader_flags |= SHADER_FLAG_USES_SUBGROUPS;
    }
    if uses_guest_va_table {
        shader_flags |= SHADER_FLAG_USES_GUEST_VA_TABLE;
    }
    if uses_ray_query {
        shader_flags |= SHADER_FLAG_USES_RAY_QUERY;
    }
    if uses_fbfetch {
        shader_flags |= SHADER_FLAG_USES_FBFETCH;
    }
    if uses_clip_distance {
        shader_flags |= SHADER_FLAG_USES_CLIP_DISTANCE;
    }
    if uses_vertex_stores {
        shader_flags |= SHADER_FLAG_USES_VERTEX_STORES;
    }

    module.uses_subgroups = uses_subgroups;
    module.shader_flags = shader_flags;

    // Reset all bindings conservatively first.
    for b in &mut module.bindings {
        b.push_ssbo_eligible = false;
        b.push_ssbo_kind = PushSsboKind::U32;
    }
    module.push_ssbo_mask = 0;

    // NEVER drop software bounds checks without hardware VK_EXT_robustness2 robustBufferAccess2.
    if !options.has_robust_buffer_access2 {
        return;
    }

    let max_push_slot = match module.stage {
        ShaderStageKind::Compute => ROOT_BLOCK_MAX_BUFFERS,
        ShaderStageKind::Vertex | ShaderStageKind::Fragment => BDA_GFX_MAX_STAGE_SSBOS,
    };

    let mut eligible_roots: BTreeMap<RootId, (u32, u8)> = BTreeMap::new();
    for b in &module.bindings {
        if !matches!(b.space, PtrSpace::Device | PtrSpace::Constant) {
            continue;
        }
        if b.immediate_bytes.is_some() || b.binding >= max_push_slot {
            continue;
        }
        let mut cand_mask = CAND_U32 | CAND_BYTE_IN_U32;
        if options.has_float16 && options.has_storage_16bit {
            cand_mask |= CAND_F16;
        }
        if options.has_int16 && options.has_storage_16bit {
            cand_mask |= CAND_U16;
        }
        if options.has_int8 && options.has_storage_8bit {
            cand_mask |= CAND_U8;
        }
        eligible_roots.insert(b.root, (b.binding, cand_mask));
    }

    if eligible_roots.is_empty() {
        return;
    }

    // Disqualify any root participating in cross-root select/phi sets.
    for set in &module.select_roots {
        for &r in set {
            eligible_roots.remove(&r);
        }
    }

    // If outlined non-inlined helpers exist, conservatively disqualify any root passed to calls.
    let Some(entry) = module.funcs.iter().find(|f| f.is_entry) else {
        return;
    };

    // Map every SSA value in entry to its single proven RootId (None = poisoned/multi/non-candidate).
    let mut val_root: HashMap<LirValId, Option<RootId>> = HashMap::new();
    for p in &entry.params {
        if let LirParamKind::Binding(r) = p.kind {
            if eligible_roots.contains_key(&r) {
                val_root.insert(p.value, Some(r));
            }
        }
    }

    let mut disqualified: BTreeSet<RootId> = BTreeSet::new();

    // Fixed-point provenance walk over structured blocks to identify every derived value
    // and disqualify any root that merges with a different root/null or fails access checks.
    for _ in 0..32 {
        let mut changed = false;
        propagate_entry_roots(&entry.blocks, &mut val_root, &mut disqualified, &mut changed);
        if !changed {
            break;
        }
    }
    audit_phi_and_select_roots(&entry.blocks, &val_root, &mut disqualified);

    // Collect value types across entry params, constants, and instructions for Store type checks.
    let mut val_types: HashMap<LirValId, LirType> = HashMap::new();
    for p in &entry.params {
        val_types.insert(p.value, p.ty.clone());
    }
    for (&vid, (ty, _)) in &entry.consts {
        val_types.insert(vid, ty.clone());
    }
    collect_val_types_in_blocks(&entry.blocks, &mut val_types);

    // Full-use audit: every use of every value derived from a candidate root MUST be a
    // permitted single-root pointer operation with safe hardware-checked width & alignment.
    audit_uses_in_blocks(
        &entry.blocks,
        &val_root,
        &val_types,
        &mut eligible_roots,
        &mut disqualified,
    );

    let mut mask = 0u32;
    for b in &mut module.bindings {
        if !disqualified.contains(&b.root) {
            if let Some(&(_, cand_mask)) = eligible_roots.get(&b.root) {
                if let Some(chosen) = pick_push_ssbo_kind(cand_mask) {
                    b.push_ssbo_eligible = true;
                    b.push_ssbo_kind = chosen;
                    if b.binding < 32 {
                        mask |= 1u32 << b.binding;
                    }
                }
            }
        }
    }
    module.push_ssbo_mask = mask;
}

fn scan_blocks_flags(
    blocks: &[LirBlock],
    stage: ShaderStageKind,
    uses_subgroups: &mut bool,
    uses_guest_va_table: &mut bool,
    uses_vertex_stores: &mut bool,
    uses_ray_query: &mut bool,
) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::SubgroupOp { .. } => {
                    *uses_subgroups = true;
                }
                LirInst::Barrier {
                    scope: LirBarrierScope::Subgroup,
                    ..
                } => {
                    *uses_subgroups = true;
                }
                LirInst::ReadBuiltin {
                    builtin:
                        AirBuiltin::SubgroupLocalInvocationId
                        | AirBuiltin::SubgroupSize
                        | AirBuiltin::SubgroupId
                        | AirBuiltin::NumSubgroups,
                    ..
                } => {
                    *uses_subgroups = true;
                }
                LirInst::Load { ty, ptr, .. } => {
                    if ptr.root == PtrRoot::Flat
                        || matches!(
                            ty,
                            LirType::Ptr {
                                space: PtrSpace::Device | PtrSpace::Constant
                            }
                        )
                    {
                        *uses_guest_va_table = true;
                    }
                }
                LirInst::Cast {
                    ty:
                        LirType::Ptr {
                            space: PtrSpace::Device | PtrSpace::Constant,
                        },
                    op: LirCastOp::IntToPtr,
                    ..
                } => {
                    *uses_guest_va_table = true;
                }
                LirInst::Gep { base, .. } => {
                    if base.root == PtrRoot::Flat {
                        *uses_guest_va_table = true;
                    }
                }
                LirInst::Store { ptr, .. } | LirInst::AtomicRmw { ptr, .. } => {
                    if ptr.root == PtrRoot::Flat {
                        *uses_guest_va_table = true;
                    }
                    if stage == ShaderStageKind::Vertex
                        && matches!(ptr.space, PtrSpace::Device | PtrSpace::Constant)
                    {
                        *uses_vertex_stores = true;
                    }
                }
                LirInst::TexWrite { .. } => {
                    if stage == ShaderStageKind::Vertex {
                        *uses_vertex_stores = true;
                    }
                }
                LirInst::RayQueryInit { .. }
                | LirInst::RayQueryProceed { .. }
                | LirInst::RayQueryConfirm { .. }
                | LirInst::RayQueryTerminate { .. }
                | LirInst::RayQueryGet { .. } => {
                    *uses_ray_query = true;
                }
                LirInst::MatrixFill { .. }
                | LirInst::MatrixLoad { .. }
                | LirInst::MatrixStore { .. }
                | LirInst::MatrixMad { .. } => {
                    *uses_subgroups = true;
                }
                LirInst::AtomicCas {
                    ptr, expected_ptr, ..
                } => {
                    if ptr.root == PtrRoot::Flat || expected_ptr.root == PtrRoot::Flat {
                        *uses_guest_va_table = true;
                    }
                    if stage == ShaderStageKind::Vertex
                        && matches!(ptr.space, PtrSpace::Device | PtrSpace::Constant)
                    {
                        *uses_vertex_stores = true;
                    }
                }
                LirInst::MemCopy { dst, src, .. } => {
                    if dst.root == PtrRoot::Flat || src.root == PtrRoot::Flat {
                        *uses_guest_va_table = true;
                    }
                    if stage == ShaderStageKind::Vertex
                        && matches!(dst.space, PtrSpace::Device | PtrSpace::Constant)
                    {
                        *uses_vertex_stores = true;
                    }
                }
                LirInst::MemSet { dst, .. } => {
                    if dst.root == PtrRoot::Flat {
                        *uses_guest_va_table = true;
                    }
                    if stage == ShaderStageKind::Vertex
                        && matches!(dst.space, PtrSpace::Device | PtrSpace::Constant)
                    {
                        *uses_vertex_stores = true;
                    }
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    scan_blocks_flags(
                        then_blocks,
                        stage,
                        uses_subgroups,
                        uses_guest_va_table,
                        uses_vertex_stores,
                        uses_ray_query,
                    );
                    scan_blocks_flags(
                        else_blocks,
                        stage,
                        uses_subgroups,
                        uses_guest_va_table,
                        uses_vertex_stores,
                        uses_ray_query,
                    );
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        scan_blocks_flags(
                            cb,
                            stage,
                            uses_subgroups,
                            uses_guest_va_table,
                            uses_vertex_stores,
                            uses_ray_query,
                        );
                    }
                    scan_blocks_flags(
                        default_blocks,
                        stage,
                        uses_subgroups,
                        uses_guest_va_table,
                        uses_vertex_stores,
                        uses_ray_query,
                    );
                }
                LirInst::Loop { body, .. } => {
                    scan_blocks_flags(
                        body,
                        stage,
                        uses_subgroups,
                        uses_guest_va_table,
                        uses_vertex_stores,
                        uses_ray_query,
                    );
                }
                _ => {}
            }
        }
    }
}

fn mark_root(
    val_root: &mut HashMap<LirValId, Option<RootId>>,
    vid: LirValId,
    next: Option<RootId>,
    disqualified: &mut BTreeSet<RootId>,
    changed: &mut bool,
) {
    match val_root.get(&vid).copied() {
        None => {
            val_root.insert(vid, next);
            *changed = true;
        }
        Some(prev) if prev == next => {}
        Some(prev) => {
            if let Some(r) = prev {
                disqualified.insert(r);
            }
            if let Some(r) = next {
                disqualified.insert(r);
            }
            val_root.insert(vid, None);
            *changed = true;
        }
    }
}

fn propagate_entry_roots(
    blocks: &[LirBlock],
    val_root: &mut HashMap<LirValId, Option<RootId>>,
    disqualified: &mut BTreeSet<RootId>,
    changed: &mut bool,
) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Gep { result, base, .. } => {
                    if let Some(r) = val_root.get(&base.val).copied().flatten() {
                        if base.root == PtrRoot::Arg(r) {
                            mark_root(val_root, *result, Some(r), disqualified, changed);
                        } else {
                            disqualified.insert(r);
                            mark_root(val_root, *result, None, disqualified, changed);
                        }
                    }
                }
                LirInst::Cast {
                    result,
                    op: LirCastOp::BitCast | LirCastOp::AddrSpaceCast,
                    operand,
                    ..
                } => {
                    if let Some(r) = val_root.get(operand).copied().flatten() {
                        mark_root(val_root, *result, Some(r), disqualified, changed);
                    }
                }
                LirInst::Freeze {
                    result,
                    ty: LirType::Ptr { .. },
                    val,
                    ..
                } => {
                    if let Some(r) = val_root.get(val).copied().flatten() {
                        mark_root(val_root, *result, Some(r), disqualified, changed);
                    }
                }
                LirInst::Select {
                    result,
                    ty: LirType::Ptr { .. },
                    true_val,
                    false_val,
                    ..
                } => {
                    match (
                        val_root.get(true_val).copied(),
                        val_root.get(false_val).copied(),
                    ) {
                        (Some(Some(a)), Some(Some(b))) if a == b => {
                            mark_root(val_root, *result, Some(a), disqualified, changed);
                        }
                        (Some(Some(a)), Some(Some(b))) => {
                            disqualified.insert(a);
                            disqualified.insert(b);
                            mark_root(val_root, *result, None, disqualified, changed);
                        }
                        (Some(Some(a)), Some(None)) | (Some(None), Some(Some(a))) => {
                            disqualified.insert(a);
                            mark_root(val_root, *result, None, disqualified, changed);
                        }
                        _ => {}
                    }
                }
                LirInst::Phi {
                    result,
                    ty: LirType::Ptr { .. },
                    incoming,
                } => {
                    let mut found: Option<RootId> = None;
                    let mut mixed = false;
                    let mut saw_any_candidate = false;
                    for &(v, _) in incoming {
                        if v == *result {
                            continue;
                        }
                        match val_root.get(&v).copied() {
                            Some(Some(r)) => {
                                saw_any_candidate = true;
                                if let Some(prev) = found {
                                    if prev != r {
                                        disqualified.insert(prev);
                                        disqualified.insert(r);
                                        mixed = true;
                                    }
                                } else {
                                    found = Some(r);
                                }
                            }
                            Some(None) => {
                                mixed = true;
                            }
                            None => {
                                // Unvisited backedge or non-candidate arm; verified post-convergence.
                            }
                        }
                    }
                    if saw_any_candidate {
                        if mixed {
                            if let Some(r) = found {
                                disqualified.insert(r);
                            }
                            mark_root(val_root, *result, None, disqualified, changed);
                        } else if let Some(r) = found {
                            mark_root(val_root, *result, Some(r), disqualified, changed);
                        }
                    }
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    propagate_entry_roots(then_blocks, val_root, disqualified, changed);
                    propagate_entry_roots(else_blocks, val_root, disqualified, changed);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        propagate_entry_roots(cb, val_root, disqualified, changed);
                    }
                    propagate_entry_roots(default_blocks, val_root, disqualified, changed);
                }
                LirInst::Loop { body, .. } => {
                    propagate_entry_roots(body, val_root, disqualified, changed);
                }
                _ => {}
            }
        }
    }
}

/// Post-convergence audit for optimistic pointer `Phi` and `Select` nodes: if any arm is a
/// candidate root while another arm remained unresolved (`None`, e.g. null or non-candidate)
/// or poisoned (`Some(None)`), disqualify every candidate root involved.
fn audit_phi_and_select_roots(
    blocks: &[LirBlock],
    val_root: &HashMap<LirValId, Option<RootId>>,
    disqualified: &mut BTreeSet<RootId>,
) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Select {
                    result,
                    ty: LirType::Ptr { .. },
                    true_val,
                    false_val,
                    ..
                } => {
                    let rt = val_root.get(true_val).copied().flatten();
                    let rf = val_root.get(false_val).copied().flatten();
                    let rr = val_root.get(result).copied().flatten();
                    if rt.is_some() || rf.is_some() || rr.is_some() {
                        let ok = matches!((rt, rf), (Some(a), Some(b)) if a == b);
                        if !ok {
                            if let Some(r) = rt {
                                disqualified.insert(r);
                            }
                            if let Some(r) = rf {
                                disqualified.insert(r);
                            }
                            if let Some(r) = rr {
                                disqualified.insert(r);
                            }
                        }
                    }
                }
                LirInst::Phi {
                    result,
                    ty: LirType::Ptr { .. },
                    incoming,
                } => {
                    let res_root = val_root.get(result).copied().flatten();
                    let mut any_root = res_root;
                    for &(v, _) in incoming {
                        if v == *result {
                            continue;
                        }
                        if let Some(r) = val_root.get(&v).copied().flatten() {
                            any_root.get_or_insert(r);
                        }
                    }
                    if let Some(expected) = any_root {
                        let has_non_self = incoming.iter().any(|&(v, _)| v != *result);
                        let all_match = has_non_self
                            && res_root == Some(expected)
                            && incoming.iter().all(|&(v, _)| {
                                v == *result || val_root.get(&v).copied() == Some(Some(expected))
                            });
                        if !all_match {
                            if let Some(r) = res_root {
                                disqualified.insert(r);
                            }
                            for &(v, _) in incoming {
                                if let Some(r) = val_root.get(&v).copied().flatten() {
                                    disqualified.insert(r);
                                }
                            }
                        }
                    }
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    audit_phi_and_select_roots(then_blocks, val_root, disqualified);
                    audit_phi_and_select_roots(else_blocks, val_root, disqualified);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        audit_phi_and_select_roots(cb, val_root, disqualified);
                    }
                    audit_phi_and_select_roots(default_blocks, val_root, disqualified);
                }
                LirInst::Loop { body, .. } => {
                    audit_phi_and_select_roots(body, val_root, disqualified);
                }
                _ => {}
            }
        }
    }
}

fn type_ok_for_u32_push_ssbo(ty: &LirType) -> bool {
    match ty {
        LirType::Int { bits: 32 | 64, .. } | LirType::F32 | LirType::F64 => true,
        LirType::Vec { elem, len } => {
            if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 4 {
                return true;
            }
            if matches!(elem.as_ref(), LirType::Int { bits: 16, .. } | LirType::F16)
                && (*len == 2 || *len == 4)
            {
                return true;
            }
            type_ok_for_u32_push_ssbo(elem)
        }
        LirType::Array { elem, .. } => {
            let (es, _) = lir_type_layout(elem);
            es > 0 && es.is_multiple_of(4) && type_ok_for_u32_push_ssbo(elem)
        }
        LirType::Struct { fields, packed } => {
            if *packed {
                return false;
            }
            let mut off = 0u32;
            for f in fields.iter() {
                if !type_ok_for_u32_push_ssbo(f) {
                    return false;
                }
                let (fsz, fal) = lir_type_layout(f);
                if fal < 4 || fsz == 0 || !fsz.is_multiple_of(4) {
                    return false;
                }
                if fal > 1 {
                    let rem = off % fal;
                    if rem != 0 {
                        off = off.saturating_add(fal - rem);
                    }
                }
                if !off.is_multiple_of(4) {
                    return false;
                }
                off = off.saturating_add(fsz);
            }
            true
        }
        _ => false,
    }
}

fn type_ok_for_f16_push_ssbo(ty: &LirType) -> bool {
    match ty {
        LirType::F16 => true,
        LirType::Vec { elem, len } => matches!(elem.as_ref(), LirType::F16) && matches!(*len, 2..=4),
        _ => false,
    }
}

fn type_ok_for_u16_push_ssbo(ty: &LirType) -> bool {
    match ty {
        LirType::Int { bits: 16, .. } => true,
        LirType::Vec { elem, len } => {
            matches!(elem.as_ref(), LirType::Int { bits: 16, .. }) && matches!(*len, 2..=4)
        }
        _ => false,
    }
}

fn type_ok_for_u8_push_ssbo(ty: &LirType) -> bool {
    matches!(ty, LirType::Int { bits: 8, .. } | LirType::Bool)
}

fn type_ok_for_byte_in_u32_push_ssbo(ty: &LirType, proven_2b: bool, proven_4b: bool) -> bool {
    match ty {
        LirType::Int { bits: 8, .. } | LirType::Bool => true,
        LirType::Int { bits: 16, .. } | LirType::F16 => proven_2b,
        LirType::Vec { elem, len }
            if matches!(elem.as_ref(), LirType::Int { bits: 8, .. }) && *len == 2 =>
        {
            proven_2b
        }
        _ => {
            let (byte_size, _) = lir_type_layout(ty);
            proven_4b
                && byte_size > 0
                && byte_size.is_multiple_of(4)
                && type_ok_for_u32_push_ssbo(ty)
        }
    }
}

fn check_gep_stride(ty: &LirType, stride: u32) -> bool {
    match ty {
        LirType::Struct { fields, packed } => {
            if *packed {
                return false;
            }
            let mut off = 0u32;
            for f in fields.iter() {
                let (fsz, fal) = lir_type_layout(f);
                if fal > 1 {
                    let rem = off % fal;
                    if rem != 0 {
                        off = off.saturating_add(fal - rem);
                    }
                }
                if !off.is_multiple_of(stride) {
                    return false;
                }
                off = off.saturating_add(fsz);
            }
            true
        }
        LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
            let (es, _) = lir_type_layout(elem);
            es > 0 && es.is_multiple_of(stride) && check_gep_stride(elem, stride)
        }
        _ => true,
    }
}

fn check_mem_access(
    ptr: &LirPtr,
    ty: &LirType,
    align: u32,
    is_atomic: bool,
    val_root: &HashMap<LirValId, Option<RootId>>,
    eligible_roots: &mut BTreeMap<RootId, (u32, u8)>,
    disqualified: &mut BTreeSet<RootId>,
) {
    let Some(r) = val_root.get(&ptr.val).copied().flatten() else {
        return;
    };
    let Some(&mut (_, ref mut cand_mask)) = eligible_roots.get_mut(&r) else {
        return;
    };
    if ptr.root != PtrRoot::Arg(r) {
        disqualified.insert(r);
        return;
    }
    let (byte_size, _) = lir_type_layout(ty);
    if byte_size == 0 {
        return;
    }
    let off_ok_2b = ptr.const_offset.is_none_or(|o| o >= 0 && (o & 1) == 0);
    let off_ok_4b = ptr.const_offset.is_none_or(|o| o >= 0 && (o & 3) == 0);
    let proven_2b = ((align.max(ptr.align_mul) >= 2 && (ptr.align_off & 1) == 0)
        || ptr.const_offset.is_some_and(|o| o >= 0 && (o & 1) == 0))
        && off_ok_2b;
    let proven_2b_strict = ((ptr.align_mul >= 2 && (ptr.align_off & 1) == 0)
        || ptr.const_offset.is_some_and(|o| o >= 0 && (o & 1) == 0))
        && off_ok_2b;
    let proven_4b = ((ptr.align_mul >= 4 && (ptr.align_off & 3) == 0)
        || ptr.const_offset.is_some_and(|o| o >= 0 && (o & 3) == 0))
        && off_ok_4b;

    if (*cand_mask & CAND_U32) != 0 {
        let atomic_ok = !is_atomic || byte_size == 4;
        if !proven_4b
            || !atomic_ok
            || !type_ok_for_u32_push_ssbo(ty)
            || !byte_size.is_multiple_of(4)
        {
            *cand_mask &= !CAND_U32;
        }
    }
    if (*cand_mask & CAND_F16) != 0 && (is_atomic || !type_ok_for_f16_push_ssbo(ty) || !proven_2b) {
        *cand_mask &= !CAND_F16;
    }
    if (*cand_mask & CAND_U16) != 0 && (is_atomic || !type_ok_for_u16_push_ssbo(ty) || !proven_2b) {
        *cand_mask &= !CAND_U16;
    }
    if (*cand_mask & CAND_U8) != 0 && (is_atomic || !type_ok_for_u8_push_ssbo(ty)) {
        *cand_mask &= !CAND_U8;
    }
    if (*cand_mask & CAND_BYTE_IN_U32) != 0
        && (is_atomic || !type_ok_for_byte_in_u32_push_ssbo(ty, proven_2b_strict, proven_4b))
    {
        *cand_mask &= !CAND_BYTE_IN_U32;
    }
    if *cand_mask == 0 {
        disqualified.insert(r);
    }
}

fn disqualify_if_derived(
    vid: LirValId,
    val_root: &HashMap<LirValId, Option<RootId>>,
    disqualified: &mut BTreeSet<RootId>,
) {
    if let Some(r) = val_root.get(&vid).copied().flatten() {
        disqualified.insert(r);
    }
}

fn collect_val_types_in_blocks(blocks: &[LirBlock], val_types: &mut HashMap<LirValId, LirType>) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Const { result, ty, .. }
                | LirInst::BinOp { result, ty, .. }
                | LirInst::UnOp { result, ty, .. }
                | LirInst::Cast { result, ty, .. }
                | LirInst::SaturatingCast { result, ty, .. }
                | LirInst::Select { result, ty, .. }
                | LirInst::Load { result, ty, .. }
                | LirInst::AtomicRmw { result, ty, .. }
                | LirInst::MathOp { result, ty, .. }
                | LirInst::ReadBuiltin { result, ty, .. }
                | LirInst::ReadFuncConst { result, ty, .. }
                | LirInst::Derivative { result, ty, .. }
                | LirInst::TexQuery { result, ty, .. }
                | LirInst::ExtractElement { result, ty, .. }
                | LirInst::InsertElement { result, ty, .. }
                | LirInst::ShuffleVector { result, ty, .. }
                | LirInst::ExtractValue { result, ty, .. }
                | LirInst::InsertValue { result, ty, .. }
                | LirInst::Freeze { result, ty, .. }
                | LirInst::Phi { result, ty, .. } => {
                    val_types.insert(*result, ty.clone());
                }
                LirInst::AtomicCas { result, .. } => {
                    val_types.insert(
                        *result,
                        LirType::Int {
                            bits: 32,
                            signed: false,
                        },
                    );
                }
                LirInst::Cmp { result, .. } | LirInst::RayQueryProceed { result, .. } => {
                    val_types.insert(*result, LirType::Bool);
                }
                LirInst::RayQueryGet { result, ty, .. }
                | LirInst::MatrixFill { result, ty, .. }
                | LirInst::MatrixLoad { result, ty, .. }
                | LirInst::MatrixMad { result, ty, .. } => {
                    val_types.insert(*result, ty.clone());
                }
                LirInst::SubgroupOp {
                    result: Some(r),
                    ty,
                    ..
                }
                | LirInst::TexSample {
                    result: Some(r),
                    ty,
                    ..
                }
                | LirInst::TexRead {
                    result: Some(r),
                    ty,
                    ..
                }
                | LirInst::Call {
                    result: Some(r),
                    ty,
                    ..
                }
                | LirInst::VftCall {
                    result: Some(r),
                    ty,
                    ..
                } => {
                    val_types.insert(*r, ty.clone());
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    collect_val_types_in_blocks(then_blocks, val_types);
                    collect_val_types_in_blocks(else_blocks, val_types);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        collect_val_types_in_blocks(cb, val_types);
                    }
                    collect_val_types_in_blocks(default_blocks, val_types);
                }
                LirInst::Loop { body, .. } => {
                    collect_val_types_in_blocks(body, val_types);
                }
                _ => {}
            }
        }
    }
}

fn audit_uses_in_blocks(
    blocks: &[LirBlock],
    val_root: &HashMap<LirValId, Option<RootId>>,
    val_types: &HashMap<LirValId, LirType>,
    eligible_roots: &mut BTreeMap<RootId, (u32, u8)>,
    disqualified: &mut BTreeSet<RootId>,
) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::Gep {
                    base,
                    source_elem_ty,
                    source_elem_size,
                    indices,
                    ..
                } => {
                    for &idx in indices {
                        disqualify_if_derived(idx, val_root, disqualified);
                    }
                    if let Some(r) = val_root.get(&base.val).copied().flatten() {
                        if let Some(&mut (_, ref mut cand_mask)) = eligible_roots.get_mut(&r) {
                            if *source_elem_size == 0 {
                                *cand_mask = 0;
                                disqualified.insert(r);
                            } else {
                                if (*cand_mask & CAND_U32) != 0
                                    && (!source_elem_size.is_multiple_of(4)
                                        || !check_gep_stride(source_elem_ty, 4))
                                {
                                    *cand_mask &= !CAND_U32;
                                }
                                if (*cand_mask & (CAND_F16 | CAND_U16)) != 0
                                    && (!source_elem_size.is_multiple_of(2)
                                        || !check_gep_stride(source_elem_ty, 2))
                                {
                                    *cand_mask &= !(CAND_F16 | CAND_U16);
                                }
                                if *cand_mask == 0 {
                                    disqualified.insert(r);
                                }
                            }
                        }
                    }
                }
                LirInst::Load {
                    ty,
                    ptr,
                    align,
                    atomic,
                    ..
                } => {
                    check_mem_access(
                        ptr,
                        ty,
                        *align,
                        *atomic,
                        val_root,
                        eligible_roots,
                        disqualified,
                    );
                }
                LirInst::Store {
                    ptr,
                    val,
                    align,
                    atomic,
                    ..
                } => {
                    // Pointer escape into memory disqualifies the stored pointer's root.
                    disqualify_if_derived(*val, val_root, disqualified);
                    if let Some(vty) = val_types.get(val) {
                        check_mem_access(
                            ptr,
                            vty,
                            *align,
                            *atomic,
                            val_root,
                            eligible_roots,
                            disqualified,
                        );
                    } else {
                        disqualify_if_derived(ptr.val, val_root, disqualified);
                    }
                }
                LirInst::PhiCopy { dst, src } => {
                    let sr = val_root.get(src).copied().flatten();
                    let dr = val_root.get(dst).copied().flatten();
                    if sr != dr {
                        if let Some(r) = sr {
                            disqualified.insert(r);
                        }
                        if let Some(r) = dr {
                            disqualified.insert(r);
                        }
                    }
                }
                LirInst::AtomicRmw { ty, ptr, val, .. } => {
                    disqualify_if_derived(*val, val_root, disqualified);
                    check_mem_access(
                        ptr,
                        ty,
                        4,
                        true,
                        val_root,
                        eligible_roots,
                        disqualified,
                    );
                }
                LirInst::AtomicCas {
                    ty,
                    ptr,
                    expected_ptr,
                    desired,
                    ..
                } => {
                    disqualify_if_derived(*desired, val_root, disqualified);
                    check_mem_access(
                        ptr,
                        ty,
                        4,
                        true,
                        val_root,
                        eligible_roots,
                        disqualified,
                    );
                    check_mem_access(
                        expected_ptr,
                        ty,
                        4,
                        false,
                        val_root,
                        eligible_roots,
                        disqualified,
                    );
                }
                LirInst::MemCopy { dst, src, .. } => {
                    disqualify_if_derived(dst.val, val_root, disqualified);
                    disqualify_if_derived(src.val, val_root, disqualified);
                }
                LirInst::MemSet { dst, byte_val, .. } => {
                    disqualify_if_derived(dst.val, val_root, disqualified);
                    disqualify_if_derived(*byte_val, val_root, disqualified);
                }
                LirInst::Cast {
                    op: LirCastOp::BitCast | LirCastOp::AddrSpaceCast,
                    ..
                } => {}
                LirInst::Cast { operand, .. }
                | LirInst::SaturatingCast { operand, .. }
                | LirInst::Derivative { val: operand, .. } => {
                    // PtrToInt or any non-bitcast/addrspacecast disqualifies the pointer root.
                    disqualify_if_derived(*operand, val_root, disqualified);
                }
                LirInst::TexSample {
                    coord,
                    array_index,
                    depth_ref,
                    lod,
                    ..
                } => {
                    disqualify_if_derived(*coord, val_root, disqualified);
                    if let Some(a) = array_index {
                        disqualify_if_derived(*a, val_root, disqualified);
                    }
                    if let Some(d) = depth_ref {
                        disqualify_if_derived(*d, val_root, disqualified);
                    }
                    match lod {
                        crate::lir_graphics::LirSampleLod::Explicit(v)
                        | crate::lir_graphics::LirSampleLod::Bias(v) => {
                            disqualify_if_derived(*v, val_root, disqualified);
                        }
                        crate::lir_graphics::LirSampleLod::Grad { ddx, ddy } => {
                            disqualify_if_derived(*ddx, val_root, disqualified);
                            disqualify_if_derived(*ddy, val_root, disqualified);
                        }
                        _ => {}
                    }
                }
                LirInst::TexRead {
                    coord,
                    array_index,
                    lod,
                    sample,
                    ..
                } => {
                    disqualify_if_derived(*coord, val_root, disqualified);
                    if let Some(a) = array_index {
                        disqualify_if_derived(*a, val_root, disqualified);
                    }
                    if let Some(l) = lod {
                        disqualify_if_derived(*l, val_root, disqualified);
                    }
                    if let Some(s) = sample {
                        disqualify_if_derived(*s, val_root, disqualified);
                    }
                }
                LirInst::TexWrite {
                    coord,
                    array_index,
                    val,
                    ..
                } => {
                    disqualify_if_derived(*coord, val_root, disqualified);
                    if let Some(a) = array_index {
                        disqualify_if_derived(*a, val_root, disqualified);
                    }
                    disqualify_if_derived(*val, val_root, disqualified);
                }
                LirInst::TexQuery { lod: Some(l), .. } => {
                    disqualify_if_derived(*l, val_root, disqualified);
                }
                LirInst::BinOp { lhs, rhs, .. } | LirInst::Cmp { lhs, rhs, .. } => {
                    disqualify_if_derived(*lhs, val_root, disqualified);
                    disqualify_if_derived(*rhs, val_root, disqualified);
                }
                LirInst::UnOp { operand, .. } => {
                    disqualify_if_derived(*operand, val_root, disqualified);
                }
                LirInst::Select {
                    ty,
                    cond,
                    true_val,
                    false_val,
                    ..
                } => {
                    disqualify_if_derived(*cond, val_root, disqualified);
                    if !matches!(ty, LirType::Ptr { .. }) {
                        disqualify_if_derived(*true_val, val_root, disqualified);
                        disqualify_if_derived(*false_val, val_root, disqualified);
                    }
                }
                LirInst::Freeze { ty, val, .. } => {
                    if !matches!(ty, LirType::Ptr { .. }) {
                        disqualify_if_derived(*val, val_root, disqualified);
                    }
                }
                LirInst::InsertValue { agg, elem, .. } => {
                    disqualify_if_derived(*agg, val_root, disqualified);
                    disqualify_if_derived(*elem, val_root, disqualified);
                }
                LirInst::ExtractValue { agg, .. } => {
                    disqualify_if_derived(*agg, val_root, disqualified);
                }
                LirInst::InsertElement {
                    vec, elem, index, ..
                } => {
                    disqualify_if_derived(*vec, val_root, disqualified);
                    disqualify_if_derived(*elem, val_root, disqualified);
                    disqualify_if_derived(*index, val_root, disqualified);
                }
                LirInst::ExtractElement { vec, index, .. } => {
                    disqualify_if_derived(*vec, val_root, disqualified);
                    disqualify_if_derived(*index, val_root, disqualified);
                }
                LirInst::ShuffleVector { v1, v2, mask, .. } => {
                    disqualify_if_derived(*v1, val_root, disqualified);
                    disqualify_if_derived(*v2, val_root, disqualified);
                    disqualify_if_derived(*mask, val_root, disqualified);
                }
                LirInst::MathOp { args, .. }
                | LirInst::SubgroupOp { args, .. }
                | LirInst::Call { args, .. } => {
                    for &a in args {
                        disqualify_if_derived(a, val_root, disqualified);
                    }
                }
                LirInst::VftCall { selector, args, .. } => {
                    disqualify_if_derived(*selector, val_root, disqualified);
                    for &a in args {
                        disqualify_if_derived(a, val_root, disqualified);
                    }
                }
                LirInst::RayQueryInit {
                    flags,
                    cull_mask,
                    tmin,
                    tmax,
                    origin,
                    dir,
                    flip_front_face,
                    ..
                } => {
                    for &v in &[*flags, *cull_mask, *tmin, *tmax, *origin, *dir, *flip_front_face] {
                        disqualify_if_derived(v, val_root, disqualified);
                    }
                }
                LirInst::MatrixFill { scalar, .. } => {
                    disqualify_if_derived(*scalar, val_root, disqualified);
                }
                LirInst::MatrixLoad { ptr, .. } | LirInst::MatrixStore { ptr, .. } => {
                    disqualify_if_derived(ptr.val, val_root, disqualified);
                }
                LirInst::MatrixMad { a, b, c, .. } => {
                    disqualify_if_derived(*a, val_root, disqualified);
                    disqualify_if_derived(*b, val_root, disqualified);
                    if let Some(cv) = c {
                        disqualify_if_derived(*cv, val_root, disqualified);
                    }
                }
                LirInst::Return { val: Some(v) } => {
                    disqualify_if_derived(*v, val_root, disqualified);
                }
                LirInst::If {
                    cond,
                    then_blocks,
                    else_blocks,
                } => {
                    disqualify_if_derived(*cond, val_root, disqualified);
                    audit_uses_in_blocks(
                        then_blocks,
                        val_root,
                        val_types,
                        eligible_roots,
                        disqualified,
                    );
                    audit_uses_in_blocks(
                        else_blocks,
                        val_root,
                        val_types,
                        eligible_roots,
                        disqualified,
                    );
                }
                LirInst::Switch {
                    cond,
                    cases,
                    default_blocks,
                } => {
                    disqualify_if_derived(*cond, val_root, disqualified);
                    for (_, cb) in cases {
                        audit_uses_in_blocks(cb, val_root, val_types, eligible_roots, disqualified);
                    }
                    audit_uses_in_blocks(
                        default_blocks,
                        val_root,
                        val_types,
                        eligible_roots,
                        disqualified,
                    );
                }
                LirInst::Loop { body, .. } => {
                    audit_uses_in_blocks(body, val_root, val_types, eligible_roots, disqualified);
                }
                _ => {}
            }
        }
    }
}
