// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Visible function (`!air.visible_function_references` / `*.MTL_VISIBLE_FN_REF`) linker.
//!
//! Resolves externally defined visible function declarations (`@foo.MTL_VISIBLE_FN_REF`)
//! against sibling functions stored inside the same `.metallib` container and merges
//! their types, constants, globals (including `constexpr sampler`s), and bodies into
//! the caller [`AirModule`] so downstream inlining and lowering can compile the full
//! shader without indirect function-pointer calls.

use std::collections::{HashMap, HashSet};

use crate::air_ir::{
    AirConst, AirFunction, AirGlobal, AirInst, AirMd, AirModule, AirType, AirValue, AirValueKind,
    MdId, ValueId,
};
use crate::bitcode::parse_bitcode;
use crate::error::AirError;
use crate::metallib::MetallibArchive;

const VISIBLE_FN_REF_SUFFIX: &str = ".MTL_VISIBLE_FN_REF";
const MAX_LINKED_VISIBLE_FNS: usize = 32;

/// Discover externally declared visible function references in `air`.
///
/// Returns `(decl_fn_idx, target_symbol_name)` pairs for every empty function
/// declaration referenced via `!air.visible_function_references` or named
/// `<target>.MTL_VISIBLE_FN_REF`.
pub fn parse_visible_function_refs(air: &AirModule) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if let Some(nodes) = air.named_metadata.get("air.visible_function_references") {
        for &nid in nodes {
            let Some(ops) = air.md_node(nid) else {
                continue;
            };
            if ops.len() < 3 {
                continue;
            }
            if ops[0].and_then(|id| air.md_str(id)) != Some("air.visible_function_reference") {
                continue;
            }
            let Some(fn_val_id) = ops[1].and_then(|id| air.md_value_id(id)) else {
                continue;
            };
            let Some(target_name) = ops[2].and_then(|id| air.md_str(id)) else {
                continue;
            };
            if let Some(AirValue {
                kind: AirValueKind::Function(fn_idx),
                ..
            }) = air.module_values.get(fn_val_id)
            {
                let f = &air.functions[*fn_idx];
                if f.blocks.is_empty() && seen.insert(*fn_idx) {
                    out.push((*fn_idx, target_name.to_string()));
                }
            }
        }
    }

    for (fn_idx, f) in air.functions.iter().enumerate() {
        if f.blocks.is_empty() && seen.insert(fn_idx) {
            if let Some(stem) = f.name.strip_suffix(VISIBLE_FN_REF_SUFFIX) {
                if !stem.is_empty() {
                    out.push((fn_idx, stem.to_string()));
                }
            }
        }
    }

    out
}

/// Resolve and merge any visible functions referenced by `module` from sibling
/// entries in `archive`. Returns the number of visible functions linked.
pub fn link_visible_functions(
    module: &mut AirModule,
    archive: &MetallibArchive<'_>,
) -> Result<usize, AirError> {
    let mut linked_count = 0usize;
    let mut attempted: HashSet<usize> = HashSet::new();

    loop {
        if linked_count >= MAX_LINKED_VISIBLE_FNS {
            break;
        }
        let refs = parse_visible_function_refs(module);
        let next = refs
            .into_iter()
            .find(|(decl_idx, _)| !attempted.contains(decl_idx));
        let Some((decl_idx, target_name)) = next else {
            break;
        };
        attempted.insert(decl_idx);

        let Some(mf) = archive.find_function(&target_name) else {
            continue;
        };

        let callee_mod = parse_bitcode(mf.bitcode)?;
        let Some(callee_entry_idx) = callee_mod
            .functions
            .iter()
            .position(|f| !f.blocks.is_empty() && f.name == target_name)
            .or_else(|| {
                callee_mod
                    .functions
                    .iter()
                    .position(|f| !f.blocks.is_empty())
            })
        else {
            continue;
        };

        // Stitched visible callees may omit unused trailing parameters declared on
        // the `*.MTL_VISIBLE_FN_REF` stub (for example softmax write callbacks that
        // ignore a trailing reduction count); reject only if the callee expects
        // more parameters than the caller declaration supplies.
        if !visible_callee_arity_compatible(
            module.functions[decl_idx].param_tys.len(),
            callee_mod.functions[callee_entry_idx].param_tys.len(),
        ) {
            continue;
        }

        merge_visible_module(module, decl_idx, &callee_mod, callee_entry_idx, linked_count)?;
        linked_count += 1;
    }

    Ok(linked_count)
}

#[inline]
fn visible_callee_arity_compatible(caller_decl_params: usize, callee_params: usize) -> bool {
    callee_params <= caller_decl_params
}

fn merge_visible_module(
    dst: &mut AirModule,
    decl_fn_idx: usize,
    src: &AirModule,
    src_entry_idx: usize,
    link_seq: usize,
) -> Result<(), AirError> {
    let ty_base = dst.types.len();
    let old_mod_vals = dst.module_values.len();
    let global_base = dst.globals.len();
    let src_mod_vals = src.module_values.len();

    // 1. Append all types from `src` with remapped inner TypeIds.
    dst.types.reserve(src.types.len());
    for ty in &src.types {
        dst.types.push(remap_type(ty, ty_base));
    }

    // 2. Plan function index mapping:
    //    - `src_entry_idx` replaces `dst.functions[decl_fn_idx]` in place.
    //    - Any other function in `src` (internal helpers or declarations) is appended
    //      or reused if it is an identical external declaration (e.g. `air.*` / `llvm.*`).
    let mut existing_decls: HashMap<String, usize> = HashMap::new();
    for (idx, f) in dst.functions.iter().enumerate() {
        if f.blocks.is_empty() {
            existing_decls.entry(f.name.clone()).or_insert(idx);
        }
    }

    let mut fn_idx_map: Vec<usize> = Vec::with_capacity(src.functions.len());
    let mut new_fn_slots: Vec<(usize, usize)> = Vec::new();
    let mut next_fn_idx = dst.functions.len();
    for (si, sf) in src.functions.iter().enumerate() {
        if si == src_entry_idx {
            fn_idx_map.push(decl_fn_idx);
        } else if sf.blocks.is_empty() {
            if let Some(&existing) = existing_decls.get(&sf.name) {
                fn_idx_map.push(existing);
            } else {
                fn_idx_map.push(next_fn_idx);
                new_fn_slots.push((si, next_fn_idx));
                next_fn_idx += 1;
            }
        } else {
            fn_idx_map.push(next_fn_idx);
            new_fn_slots.push((si, next_fn_idx));
            next_fn_idx += 1;
        }
    }

    // 3. Append `src.module_values` starting at `old_mod_vals`.
    //    Shift all existing local ValueIds in `dst.functions` by `+ src_mod_vals`
    //    so `resolve_value` (`local_idx = id - dst.module_values.len()`) stays exact.
    let new_mod_vals = old_mod_vals + src_mod_vals;
    for f in &mut dst.functions {
        shift_function_local_values(f, old_mod_vals, src_mod_vals);
    }

    dst.module_values.reserve(src_mod_vals);
    for mv in &src.module_values {
        let new_ty = mv.ty + ty_base;
        let new_kind = match &mv.kind {
            AirValueKind::Global(gi) => AirValueKind::Global(gi + global_base),
            AirValueKind::Function(fi) => AirValueKind::Function(fn_idx_map[*fi]),
            AirValueKind::Const(c) => AirValueKind::Const(remap_const(c, ty_base, old_mod_vals)),
            AirValueKind::Arg(ai) => AirValueKind::Arg(*ai),
            AirValueKind::Inst => AirValueKind::Inst,
            AirValueKind::ForwardRef => AirValueKind::ForwardRef,
        };
        dst.module_values.push(AirValue {
            ty: new_ty,
            kind: new_kind,
        });
    }

    // 4. Append globals from `src`, disambiguating colliding names (such as
    //    `__air_sampler_state`) while preserving prefixes used by metadata parsers.
    let existing_global_names: HashSet<String> =
        dst.globals.iter().map(|g| g.name.clone()).collect();
    dst.globals.reserve(src.globals.len());
    for g in &src.globals {
        let new_name = if existing_global_names.contains(&g.name)
            || g.name.starts_with("__air_sampler_state")
        {
            format!("{}.__vfn_{link_seq}", g.name)
        } else {
            g.name.clone()
        };
        dst.globals.push(AirGlobal {
            name: new_name,
            value_id: g.value_id + old_mod_vals,
            value_ty: g.value_ty + ty_base,
            ptr_ty: g.ptr_ty + ty_base,
            addr_space: g.addr_space,
            is_const: g.is_const,
            section: g.section.clone(),
            init_val: g.init_val.map(|v| v + old_mod_vals),
            strtab_range: None,
        });
    }

    // 5. Merge `!air.sampler_states` metadata entries so constexpr samplers inside
    //    linked visible functions are discovered and bound cleanly.
    if let Some(src_nodes) = src.named_metadata.get("air.sampler_states") {
        let mut added_nodes: Vec<MdId> = Vec::new();
        for &nid in src_nodes {
            let Some(ops) = src.md_node(nid) else {
                continue;
            };
            if ops.len() < 2 {
                continue;
            }
            if ops[0].and_then(|id| src.md_str(id)) != Some("air.sampler_state") {
                continue;
            }
            let Some(AirMd::Value { ty, val }) = ops[1].and_then(|id| src.metadata.get(id)) else {
                continue;
            };
            let tag_id = dst.metadata.len();
            dst.metadata
                .push(AirMd::String("air.sampler_state".to_string()));
            let val_md_id = dst.metadata.len();
            dst.metadata.push(AirMd::Value {
                ty: *ty + ty_base,
                val: *val + old_mod_vals,
            });
            let node_id = dst.metadata.len();
            dst.metadata
                .push(AirMd::Node(vec![Some(tag_id), Some(val_md_id)]));
            added_nodes.push(node_id);
        }
        if !added_nodes.is_empty() {
            dst.named_metadata
                .entry("air.sampler_states".to_string())
                .or_default()
                .extend(added_nodes);
        }
    }

    // 6. Remap and install the linked target function in-place at `decl_fn_idx`,
    //    keeping the caller's declaration name and `value_id` so all existing
    //    `AirInst::Call` sites resolve directly to the linked body.
    let map_src_val = |v: ValueId| -> ValueId {
        if v < src_mod_vals {
            old_mod_vals + v
        } else {
            new_mod_vals + (v - src_mod_vals)
        }
    };

    let decl_name = dst.functions[decl_fn_idx].name.clone();
    let decl_val_id = dst.functions[decl_fn_idx].value_id;
    let mut linked_entry = remap_function(
        &src.functions[src_entry_idx],
        ty_base,
        new_mod_vals,
        &map_src_val,
    );
    linked_entry.name = decl_name;
    linked_entry.value_id = decl_val_id;
    linked_entry.is_proto = false;
    dst.functions[decl_fn_idx] = linked_entry;

    // 7. Append any helper/declared functions from `src`.
    let existing_fn_names: HashSet<String> =
        dst.functions.iter().map(|f| f.name.clone()).collect();
    for (si, _dst_idx) in new_fn_slots {
        let mut rf = remap_function(&src.functions[si], ty_base, new_mod_vals, &map_src_val);
        if !rf.blocks.is_empty() && existing_fn_names.contains(&rf.name) {
            rf.name = format!("{}.__vfn_{link_seq}", rf.name);
        }
        dst.functions.push(rf);
    }

    Ok(())
}

fn remap_type(ty: &AirType, ty_base: usize) -> AirType {
    match ty {
        AirType::Pointer {
            pointee,
            addr_space,
        } => AirType::Pointer {
            pointee: pointee.map(|p| p + ty_base),
            addr_space: *addr_space,
        },
        AirType::Vector { elem, len } => AirType::Vector {
            elem: *elem + ty_base,
            len: *len,
        },
        AirType::Array { elem, len } => AirType::Array {
            elem: *elem + ty_base,
            len: *len,
        },
        AirType::Struct {
            name,
            packed,
            fields,
        } => AirType::Struct {
            name: name.clone(),
            packed: *packed,
            fields: fields.iter().map(|&f| f + ty_base).collect(),
        },
        AirType::Function {
            ret,
            params,
            vararg,
        } => AirType::Function {
            ret: *ret + ty_base,
            params: params.iter().map(|&p| p + ty_base).collect(),
            vararg: *vararg,
        },
        other => other.clone(),
    }
}

fn remap_const(c: &AirConst, ty_base: usize, val_base: usize) -> AirConst {
    match c {
        AirConst::Aggregate(elems) => {
            AirConst::Aggregate(elems.iter().map(|&v| v + val_base).collect())
        }
        AirConst::ConstGep {
            source_elem_ty,
            base,
            indices,
        } => AirConst::ConstGep {
            source_elem_ty: source_elem_ty.map(|t| t + ty_base),
            base: *base + val_base,
            indices: indices.iter().map(|&v| v + val_base).collect(),
        },
        AirConst::ConstCast { op, val } => AirConst::ConstCast {
            op: *op,
            val: *val + val_base,
        },
        AirConst::ConstBinOp { op, lhs, rhs } => AirConst::ConstBinOp {
            op: *op,
            lhs: *lhs + val_base,
            rhs: *rhs + val_base,
        },
        other => other.clone(),
    }
}

fn shift_function_local_values(func: &mut AirFunction, old_mod_vals: usize, delta: usize) {
    if delta == 0 {
        return;
    }
    let shift = |v: ValueId| -> ValueId {
        if v >= old_mod_vals {
            v + delta
        } else {
            v
        }
    };
    if func.arg_value_base >= old_mod_vals {
        func.arg_value_base += delta;
    }
    for lv in &mut func.local_values {
        if let AirValueKind::Const(c) = &mut lv.kind {
            shift_const_in_place(c, &shift);
        }
    }
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            remap_inst_in_place(inst, 0, &shift);
        }
    }
}

fn shift_const_in_place(c: &mut AirConst, map_val: &impl Fn(ValueId) -> ValueId) {
    match c {
        AirConst::Aggregate(elems) => {
            for v in elems {
                *v = map_val(*v);
            }
        }
        AirConst::ConstGep { base, indices, .. } => {
            *base = map_val(*base);
            for v in indices {
                *v = map_val(*v);
            }
        }
        AirConst::ConstCast { val, .. } => {
            *val = map_val(*val);
        }
        AirConst::ConstBinOp { lhs, rhs, .. } => {
            *lhs = map_val(*lhs);
            *rhs = map_val(*rhs);
        }
        _ => {}
    }
}

fn remap_function(
    sf: &AirFunction,
    ty_base: usize,
    new_mod_vals: usize,
    map_val: &impl Fn(ValueId) -> ValueId,
) -> AirFunction {
    let mut local_values = Vec::with_capacity(sf.local_values.len());
    for lv in &sf.local_values {
        let mut kind = lv.kind.clone();
        if let AirValueKind::Const(ref mut c) = kind {
            *c = remap_const_with(c, ty_base, map_val);
        }
        local_values.push(AirValue {
            ty: lv.ty + ty_base,
            kind,
        });
    }
    let mut blocks = sf.blocks.clone();
    for bb in &mut blocks {
        for inst in &mut bb.insts {
            remap_inst_in_place(inst, ty_base, map_val);
        }
    }
    AirFunction {
        name: sf.name.clone(),
        value_id: map_val(sf.value_id),
        func_ty: sf.func_ty + ty_base,
        ret_ty: sf.ret_ty + ty_base,
        param_tys: sf.param_tys.iter().map(|&t| t + ty_base).collect(),
        is_proto: sf.is_proto,
        section: sf.section.clone(),
        blocks,
        local_values,
        arg_value_base: new_mod_vals,
        strtab_range: None,
    }
}

fn remap_const_with(
    c: &AirConst,
    ty_base: usize,
    map_val: &impl Fn(ValueId) -> ValueId,
) -> AirConst {
    match c {
        AirConst::Aggregate(elems) => AirConst::Aggregate(elems.iter().map(|&v| map_val(v)).collect()),
        AirConst::ConstGep {
            source_elem_ty,
            base,
            indices,
        } => AirConst::ConstGep {
            source_elem_ty: source_elem_ty.map(|t| t + ty_base),
            base: map_val(*base),
            indices: indices.iter().map(|&v| map_val(v)).collect(),
        },
        AirConst::ConstCast { op, val } => AirConst::ConstCast {
            op: *op,
            val: map_val(*val),
        },
        AirConst::ConstBinOp { op, lhs, rhs } => AirConst::ConstBinOp {
            op: *op,
            lhs: map_val(*lhs),
            rhs: map_val(*rhs),
        },
        other => other.clone(),
    }
}

fn remap_inst_in_place(inst: &mut AirInst, ty_base: usize, map_val: &impl Fn(ValueId) -> ValueId) {
    match inst {
        AirInst::BinOp {
            result,
            ty,
            lhs,
            rhs,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *lhs = map_val(*lhs);
            *rhs = map_val(*rhs);
        }
        AirInst::UnOp {
            result,
            ty,
            operand,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *operand = map_val(*operand);
        }
        AirInst::Cast {
            result,
            ty,
            operand,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *operand = map_val(*operand);
        }
        AirInst::Cmp {
            result,
            ty,
            lhs,
            rhs,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *lhs = map_val(*lhs);
            *rhs = map_val(*rhs);
        }
        AirInst::Select {
            result,
            ty,
            cond,
            true_val,
            false_val,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *cond = map_val(*cond);
            *true_val = map_val(*true_val);
            *false_val = map_val(*false_val);
        }
        AirInst::Load {
            result, ty, ptr, ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *ptr = map_val(*ptr);
        }
        AirInst::Store { ptr, val, .. } => {
            *ptr = map_val(*ptr);
            *val = map_val(*val);
        }
        AirInst::Gep {
            result,
            ty,
            source_elem_ty,
            base,
            indices,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            if let Some(set) = source_elem_ty {
                *set += ty_base;
            }
            *base = map_val(*base);
            for idx in indices {
                *idx = map_val(*idx);
            }
        }
        AirInst::Alloca {
            result,
            ty,
            alloc_ty,
            count,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *alloc_ty += ty_base;
            *count = map_val(*count);
        }
        AirInst::Phi {
            result,
            ty,
            incoming,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            for (v, _) in incoming {
                *v = map_val(*v);
            }
        }
        AirInst::Call {
            result,
            ty,
            callee,
            args,
        } => {
            if let Some(r) = result {
                *r = map_val(*r);
            }
            *ty += ty_base;
            *callee = map_val(*callee);
            for a in args {
                *a = map_val(*a);
            }
        }
        AirInst::ExtractElement {
            result,
            ty,
            vec,
            index,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *vec = map_val(*vec);
            *index = map_val(*index);
        }
        AirInst::InsertElement {
            result,
            ty,
            vec,
            elem,
            index,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *vec = map_val(*vec);
            *elem = map_val(*elem);
            *index = map_val(*index);
        }
        AirInst::ShuffleVector {
            result,
            ty,
            v1,
            v2,
            mask,
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *v1 = map_val(*v1);
            *v2 = map_val(*v2);
            *mask = map_val(*mask);
        }
        AirInst::ExtractValue {
            result, ty, agg, ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *agg = map_val(*agg);
        }
        AirInst::InsertValue {
            result,
            ty,
            agg,
            elem,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *agg = map_val(*agg);
            *elem = map_val(*elem);
        }
        AirInst::Freeze { result, ty, val } => {
            *result = map_val(*result);
            *ty += ty_base;
            *val = map_val(*val);
        }
        AirInst::AtomicRmw {
            result,
            ty,
            ptr,
            val,
            ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *ptr = map_val(*ptr);
            *val = map_val(*val);
        }
        AirInst::Ret { val } => {
            if let Some(v) = val {
                *v = map_val(*v);
            }
        }
        AirInst::CondBr { cond, .. } => {
            *cond = map_val(*cond);
        }
        AirInst::Switch { cond, .. } => {
            *cond = map_val(*cond);
        }
        AirInst::Fence | AirInst::Br { .. } | AirInst::Unreachable => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::air_ir::{AirBasicBlock, BinOp};
    use std::collections::BTreeMap;

    #[test]
    fn merge_visible_module_links_body_and_disambiguates_sampler_globals() {
        // Caller module declares `custom_fn.MTL_VISIBLE_FN_REF` and already owns `__air_sampler_state`.
        let mut caller = AirModule {
            types: vec![
                AirType::Void,  // 0
                AirType::Float, // 1
                AirType::Int(64), // 2
                AirType::Array { elem: 2, len: 2 }, // 3
                AirType::Pointer { pointee: Some(3), addr_space: 2 }, // 4
                AirType::Function { ret: 1, params: vec![1], vararg: false }, // 5
            ],
            globals: vec![AirGlobal {
                name: "__air_sampler_state".to_string(),
                value_id: 2,
                value_ty: 3,
                ptr_ty: 4,
                addr_space: 2,
                is_const: true,
                section: String::new(),
                init_val: None,
                strtab_range: None,
            }],
            functions: vec![
                AirFunction {
                    name: "entry_frag".to_string(),
                    value_id: 0,
                    func_ty: 5,
                    ret_ty: 1,
                    param_tys: vec![1],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![
                            AirInst::Call {
                                result: Some(4),
                                ty: 1,
                                callee: 1,
                                args: vec![3],
                            },
                            AirInst::Ret { val: Some(4) },
                        ],
                    }],
                    local_values: vec![
                        AirValue { ty: 1, kind: AirValueKind::Arg(0) },
                        AirValue { ty: 1, kind: AirValueKind::Inst },
                    ],
                    arg_value_base: 3,
                    strtab_range: None,
                },
                AirFunction {
                    name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                    value_id: 1,
                    func_ty: 5,
                    ret_ty: 1,
                    param_tys: vec![1],
                    is_proto: true,
                    section: "air.externally_defined".to_string(),
                    blocks: Vec::new(),
                    local_values: Vec::new(),
                    arg_value_base: 3,
                    strtab_range: None,
                },
            ],
            module_values: vec![
                AirValue { ty: 5, kind: AirValueKind::Function(0) },
                AirValue { ty: 5, kind: AirValueKind::Function(1) },
                AirValue { ty: 4, kind: AirValueKind::Global(0) },
            ],
            metadata: vec![
                AirMd::String("air.visible_function_reference".to_string()),
                AirMd::Value { ty: 5, val: 1 },
                AirMd::String("custom_fn".to_string()),
                AirMd::Node(vec![Some(0), Some(1), Some(2)]),
            ],
            named_metadata: BTreeMap::from([(
                "air.visible_function_references".to_string(),
                vec![3],
            )]),
            sections: Vec::new(),
            target_triple: "air64-apple-macosx27.0.0".to_string(),
            data_layout: String::new(),
        };

        let refs = parse_visible_function_refs(&caller);
        assert_eq!(refs, vec![(1, "custom_fn".to_string())]);

        // Callee module defines `custom_fn(x) = x + 1.0` and also owns `__air_sampler_state`.
        let callee = AirModule {
            types: vec![
                AirType::Float, // 0
                AirType::Int(64), // 1
                AirType::Array { elem: 1, len: 2 }, // 2
                AirType::Pointer { pointee: Some(2), addr_space: 2 }, // 3
                AirType::Function { ret: 0, params: vec![0], vararg: false }, // 4
            ],
            globals: vec![AirGlobal {
                name: "__air_sampler_state".to_string(),
                value_id: 1,
                value_ty: 2,
                ptr_ty: 3,
                addr_space: 2,
                is_const: true,
                section: String::new(),
                init_val: None,
                strtab_range: None,
            }],
            functions: vec![AirFunction {
                name: "custom_fn".to_string(),
                value_id: 0,
                func_ty: 4,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::BinOp {
                            result: 4,
                            ty: 0,
                            op: BinOp::FAdd,
                            lhs: 3,
                            rhs: 2,
                        },
                        AirInst::Ret { val: Some(4) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                    AirValue { ty: 0, kind: AirValueKind::Inst },
                ],
                arg_value_base: 3,
                strtab_range: None,
            }],
            module_values: vec![
                AirValue { ty: 4, kind: AirValueKind::Function(0) },
                AirValue { ty: 3, kind: AirValueKind::Global(0) },
                AirValue { ty: 0, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
            ],
            metadata: vec![
                AirMd::String("air.sampler_state".to_string()),
                AirMd::Value { ty: 3, val: 1 },
                AirMd::Node(vec![Some(0), Some(1)]),
            ],
            named_metadata: BTreeMap::from([("air.sampler_states".to_string(), vec![2])]),
            sections: Vec::new(),
            target_triple: "air64-apple-macosx27.0.0".to_string(),
            data_layout: String::new(),
        };

        merge_visible_module(&mut caller, 1, &callee, 0, 0).expect("merge visible module");
        assert!(!caller.functions[1].is_proto);
        assert_eq!(caller.functions[1].blocks.len(), 1);
        assert_eq!(caller.functions[1].name, "custom_fn.MTL_VISIBLE_FN_REF");
        // Caller local values shifted cleanly by callee.module_values.len() (3).
        assert_eq!(caller.functions[0].arg_value_base, 6);
        assert_eq!(caller.functions[1].arg_value_base, 6);
        assert_eq!(caller.globals.len(), 2);
        assert_eq!(caller.globals[1].name, "__air_sampler_state.__vfn_0");
        assert_eq!(
            caller.named_metadata.get("air.sampler_states").map(Vec::len),
            Some(1)
        );
        // No unresolved visible function refs remain.
        assert!(parse_visible_function_refs(&caller).is_empty());
    }

    #[test]
    fn visible_callee_allows_omitted_trailing_parameters_and_rejects_extra() {
        assert!(visible_callee_arity_compatible(3, 3));
        assert!(visible_callee_arity_compatible(3, 2));
        assert!(visible_callee_arity_compatible(2, 0));
        assert!(!visible_callee_arity_compatible(2, 3));
    }
}
