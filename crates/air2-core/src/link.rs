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
    MdId, TypeId, ValueId,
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

struct ReachabilityState {
    visited_fns: HashSet<usize>,
    visited_mod_vals: HashSet<ValueId>,
    visited_local_vals: HashSet<ValueId>,
    fn_worklist: Vec<usize>,
    val_stack: Vec<(ValueId, bool)>,
}

impl ReachabilityState {
    fn visit_value_refs(&mut self, air: &AirModule, func: &AirFunction, seed_id: ValueId) {
        self.val_stack.push((seed_id, true));
        while let Some((val_id, allow_local)) = self.val_stack.pop() {
            let val = if val_id < air.module_values.len() {
                if !self.visited_mod_vals.insert(val_id) {
                    continue;
                }
                &air.module_values[val_id]
            } else if allow_local {
                if !self.visited_local_vals.insert(val_id) {
                    continue;
                }
                match air.resolve_value(func, val_id) {
                    Ok(v) => v,
                    Err(_) => continue,
                }
            } else {
                continue;
            };

            match &val.kind {
                AirValueKind::Function(fn_idx) => {
                    if self.visited_fns.insert(*fn_idx) {
                        self.fn_worklist.push(*fn_idx);
                    }
                }
                AirValueKind::Global(gi) => {
                    if let Some(init_val) = air.globals.get(*gi).and_then(|g| g.init_val) {
                        self.val_stack.push((init_val, false));
                    }
                }
                AirValueKind::Const(c) => {
                    let child_allow_local = allow_local && val_id >= air.module_values.len();
                    match c {
                        AirConst::Aggregate(elems) => {
                            for &e in elems {
                                self.val_stack.push((e, child_allow_local));
                            }
                        }
                        AirConst::ConstGep { base, indices, .. } => {
                            self.val_stack.push((*base, child_allow_local));
                            for &idx in indices {
                                self.val_stack.push((idx, child_allow_local));
                            }
                        }
                        AirConst::ConstCast { val, .. } => {
                            self.val_stack.push((*val, child_allow_local));
                        }
                        AirConst::ConstBinOp { lhs, rhs, .. } => {
                            self.val_stack.push((*lhs, child_allow_local));
                            self.val_stack.push((*rhs, child_allow_local));
                        }
                        AirConst::Null
                        | AirConst::Undef
                        | AirConst::Poison
                        | AirConst::Int(_)
                        | AirConst::Float16(_)
                        | AirConst::BFloat16(_)
                        | AirConst::Float32(_)
                        | AirConst::Float64(_)
                        | AirConst::Data(_) => {}
                    }
                }
                AirValueKind::Arg(_) | AirValueKind::Inst | AirValueKind::ForwardRef => {}
            }
        }
    }
}

fn collect_reachable_functions(air: &AirModule, entry_idx: usize) -> HashSet<usize> {
    let mut state = ReachabilityState {
        visited_fns: HashSet::new(),
        visited_mod_vals: HashSet::new(),
        visited_local_vals: HashSet::new(),
        fn_worklist: Vec::new(),
        val_stack: Vec::new(),
    };
    if entry_idx < air.functions.len() {
        state.visited_fns.insert(entry_idx);
        state.fn_worklist.push(entry_idx);
    }

    while let Some(fn_idx) = state.fn_worklist.pop() {
        let Some(func) = air.functions.get(fn_idx) else {
            continue;
        };
        state.visited_local_vals.clear();
        for bb in &func.blocks {
            for inst in &bb.insts {
                let mut visit = |vid: ValueId| state.visit_value_refs(air, func, vid);
                match inst {
                    AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => {
                        visit(*lhs);
                        visit(*rhs);
                    }
                    AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => {
                        visit(*operand);
                    }
                    AirInst::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        visit(*cond);
                        visit(*true_val);
                        visit(*false_val);
                    }
                    AirInst::Load { ptr, .. } | AirInst::AtomicLoad { ptr, .. } => {
                        visit(*ptr);
                    }
                    AirInst::Store { ptr, val, .. }
                    | AirInst::AtomicStore { ptr, val, .. }
                    | AirInst::AtomicRmw { ptr, val, .. } => {
                        visit(*ptr);
                        visit(*val);
                    }
                    AirInst::Gep { base, indices, .. } => {
                        visit(*base);
                        for &idx in indices {
                            visit(idx);
                        }
                    }
                    AirInst::Alloca { count, .. } => {
                        visit(*count);
                    }
                    AirInst::Phi { incoming, .. } => {
                        for &(v, _) in incoming {
                            visit(v);
                        }
                    }
                    AirInst::Call { callee, args, .. } => {
                        visit(*callee);
                        for &a in args {
                            visit(a);
                        }
                    }
                    AirInst::ExtractElement { vec, index, .. } => {
                        visit(*vec);
                        visit(*index);
                    }
                    AirInst::InsertElement {
                        vec, elem, index, ..
                    } => {
                        visit(*vec);
                        visit(*elem);
                        visit(*index);
                    }
                    AirInst::ShuffleVector { v1, v2, mask, .. } => {
                        visit(*v1);
                        visit(*v2);
                        visit(*mask);
                    }
                    AirInst::ExtractValue { agg, .. } => {
                        visit(*agg);
                    }
                    AirInst::InsertValue { agg, elem, .. } => {
                        visit(*agg);
                        visit(*elem);
                    }
                    AirInst::Freeze { val, .. } => {
                        visit(*val);
                    }
                    AirInst::Ret { val } => {
                        if let Some(v) = val {
                            visit(*v);
                        }
                    }
                    AirInst::CondBr { cond, .. } | AirInst::Switch { cond, .. } => {
                        visit(*cond);
                    }
                    AirInst::Fence | AirInst::Br { .. } | AirInst::Unreachable => {}
                }
            }
        }
    }

    state.visited_fns
}

/// Discover externally declared visible function references reachable from `entry_name`
/// (including transitive callees), falling back to module-wide discovery when `entry_name`
/// is `None`.
pub fn parse_visible_function_refs_for_entry(
    air: &AirModule,
    entry_name: Option<&str>,
) -> Vec<(usize, String)> {
    let all_refs = parse_visible_function_refs(air);
    if all_refs.is_empty() {
        return all_refs;
    }
    let Some(name) = entry_name else {
        return all_refs;
    };
    let Some(entry_idx) = air
        .functions
        .iter()
        .position(|f| !f.blocks.is_empty() && f.name == name)
        .or_else(|| air.functions.iter().position(|f| f.name == name))
    else {
        return Vec::new();
    };
    let reachable = collect_reachable_functions(air, entry_idx);
    all_refs
        .into_iter()
        .filter(|(fn_idx, _)| reachable.contains(fn_idx))
        .collect()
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
        // ignore a trailing reduction count), but their return type and every
        // retained prefix parameter type must structurally match the caller declaration.
        if !visible_callee_signature_compatible(module, decl_idx, &callee_mod, callee_entry_idx) {
            continue;
        }

        merge_visible_module(module, decl_idx, &callee_mod, callee_entry_idx, linked_count)?;
        linked_count += 1;
    }

    Ok(linked_count)
}

/// Check whether a visible callee signature is ABI-compatible with a caller declaration.
///
/// The callee may omit unused trailing parameters (`callee.param_tys.len() <= caller.param_tys.len()`),
/// but return types and every retained prefix parameter type (`0..callee.param_tys.len()`) must
/// match structurally across modules.
pub fn visible_callee_signature_compatible(
    caller_mod: &AirModule,
    decl_idx: usize,
    callee_mod: &AirModule,
    callee_idx: usize,
) -> bool {
    let Some(caller_fn) = caller_mod.functions.get(decl_idx) else {
        return false;
    };
    let Some(callee_fn) = callee_mod.functions.get(callee_idx) else {
        return false;
    };
    if callee_fn.param_tys.len() > caller_fn.param_tys.len() {
        return false;
    }
    if !air_types_compatible(caller_mod, caller_fn.ret_ty, callee_mod, callee_fn.ret_ty) {
        return false;
    }
    caller_fn
        .param_tys
        .iter()
        .zip(callee_fn.param_tys.iter())
        .all(|(&caller_ty, &callee_ty)| {
            air_types_compatible(caller_mod, caller_ty, callee_mod, callee_ty)
        })
}

/// Structurally compare two [`AirType`]s across (possibly distinct) [`AirModule`]s.
pub fn air_types_compatible(
    m1: &AirModule,
    t1: TypeId,
    m2: &AirModule,
    t2: TypeId,
) -> bool {
    let mut visited = HashSet::new();
    air_types_compatible_inner(m1, t1, m2, t2, 0, &mut visited)
}

fn strip_llvm_struct_numeric_suffix(name: &str) -> &str {
    if let Some((prefix, suffix)) = name.rsplit_once('.') {
        if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return prefix;
        }
    }
    name
}

fn air_types_compatible_inner(
    m1: &AirModule,
    t1: TypeId,
    m2: &AirModule,
    t2: TypeId,
    depth: usize,
    visited: &mut HashSet<(TypeId, TypeId)>,
) -> bool {
    const MAX_TYPE_CMP_DEPTH: usize = 64;
    if depth > MAX_TYPE_CMP_DEPTH {
        return false;
    }
    if !visited.insert((t1, t2)) {
        return true;
    }
    let (Some(a), Some(b)) = (m1.types.get(t1), m2.types.get(t2)) else {
        return false;
    };
    match (a, b) {
        (AirType::Void, AirType::Void)
        | (AirType::Half, AirType::Half)
        | (AirType::Float, AirType::Float)
        | (AirType::Double, AirType::Double)
        | (AirType::BFloat, AirType::BFloat)
        | (AirType::Label, AirType::Label)
        | (AirType::Metadata, AirType::Metadata)
        | (AirType::Opaque, AirType::Opaque) => true,
        (AirType::Int(w1), AirType::Int(w2)) => w1 == w2,
        (
            AirType::Vector { elem: e1, len: l1 },
            AirType::Vector { elem: e2, len: l2 },
        ) => l1 == l2 && air_types_compatible_inner(m1, *e1, m2, *e2, depth + 1, visited),
        (
            AirType::Array { elem: e1, len: l1 },
            AirType::Array { elem: e2, len: l2 },
        ) => l1 == l2 && air_types_compatible_inner(m1, *e1, m2, *e2, depth + 1, visited),
        (
            AirType::Pointer {
                pointee: p1,
                addr_space: a1,
            },
            AirType::Pointer {
                pointee: p2,
                addr_space: a2,
            },
        ) => {
            if a1 != a2 {
                return false;
            }
            match (p1, p2) {
                (Some(pt1), Some(pt2)) => {
                    if matches!(m1.types.get(*pt1), Some(AirType::Opaque))
                        || matches!(m2.types.get(*pt2), Some(AirType::Opaque))
                    {
                        return true;
                    }
                    air_types_compatible_inner(m1, *pt1, m2, *pt2, depth + 1, visited)
                }
                _ => true,
            }
        }
        (
            AirType::Struct {
                name: n1,
                packed: p1,
                fields: f1,
            },
            AirType::Struct {
                name: n2,
                packed: p2,
                fields: f2,
            },
        ) => {
            if p1 != p2 || f1.len() != f2.len() {
                return false;
            }
            if f1.is_empty() {
                if let (Some(s1), Some(s2)) = (n1.as_deref(), n2.as_deref()) {
                    return strip_llvm_struct_numeric_suffix(s1)
                        == strip_llvm_struct_numeric_suffix(s2);
                }
            }
            f1.iter().zip(f2.iter()).all(|(&ft1, &ft2)| {
                air_types_compatible_inner(m1, ft1, m2, ft2, depth + 1, visited)
            })
        }
        (
            AirType::Function {
                ret: r1,
                params: ps1,
                vararg: v1,
            },
            AirType::Function {
                ret: r2,
                params: ps2,
                vararg: v2,
            },
        ) => {
            v1 == v2
                && ps1.len() == ps2.len()
                && air_types_compatible_inner(m1, *r1, m2, *r2, depth + 1, visited)
                && ps1.iter().zip(ps2.iter()).all(|(&pt1, &pt2)| {
                    air_types_compatible_inner(m1, pt1, m2, pt2, depth + 1, visited)
                })
        }
        _ => false,
    }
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
        }
        | AirInst::AtomicLoad {
            result, ty, ptr, ..
        } => {
            *result = map_val(*result);
            *ty += ty_base;
            *ptr = map_val(*ptr);
        }
        AirInst::Store { ptr, val, .. } | AirInst::AtomicStore { ptr, val, .. } => {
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
    fn visible_callee_signature_checks_return_and_prefix_types() {
        fn make_sig_mod(types: Vec<AirType>, ret_ty: TypeId, param_tys: Vec<TypeId>) -> AirModule {
            let func_ty = types.len();
            let mut all_types = types;
            all_types.push(AirType::Function {
                ret: ret_ty,
                params: param_tys.clone(),
                vararg: false,
            });
            AirModule {
                types: all_types,
                globals: Vec::new(),
                functions: vec![AirFunction {
                    name: "fn_sig".to_string(),
                    value_id: 0,
                    func_ty,
                    ret_ty,
                    param_tys,
                    is_proto: false,
                    section: String::new(),
                    blocks: Vec::new(),
                    local_values: Vec::new(),
                    arg_value_base: 1,
                    strtab_range: None,
                }],
                module_values: vec![AirValue {
                    ty: func_ty,
                    kind: AirValueKind::Function(0),
                }],
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                sections: Vec::new(),
                target_triple: String::new(),
                data_layout: String::new(),
            }
        }

        // Caller decl: (float, ptr addrspace(1) float, i32) -> float
        let caller = make_sig_mod(
            vec![
                AirType::Float,                                      // 0
                AirType::Pointer { pointee: Some(0), addr_space: 1 }, // 1
                AirType::Int(32),                                    // 2
            ],
            0,
            vec![0, 1, 2],
        );

        // Valid: exact match (different TypeId ordering in callee module).
        let exact = make_sig_mod(
            vec![
                AirType::Int(32),                                    // 0
                AirType::Float,                                      // 1
                AirType::Pointer { pointee: Some(1), addr_space: 1 }, // 2
            ],
            1,
            vec![1, 2, 0],
        );
        assert!(visible_callee_signature_compatible(&caller, 0, &exact, 0));

        // Valid: omitted trailing parameter (e.g., stitched reduce callback omitting trailing i32).
        let omitted_trailing = make_sig_mod(
            vec![
                AirType::Float,                                   // 0
                AirType::Pointer { pointee: None, addr_space: 1 }, // 1 (opaque ptr, same addrspace)
            ],
            0,
            vec![0, 1],
        );
        assert!(visible_callee_signature_compatible(&caller, 0, &omitted_trailing, 0));

        // Rejected: callee expects more parameters than caller supplies.
        let extra_param = make_sig_mod(
            vec![
                AirType::Float,
                AirType::Pointer { pointee: None, addr_space: 1 },
                AirType::Int(32),
            ],
            0,
            vec![0, 1, 2, 2],
        );
        assert!(!visible_callee_signature_compatible(&caller, 0, &extra_param, 0));

        // Rejected: mismatched return type (half vs float).
        let bad_ret = make_sig_mod(
            vec![
                AirType::Half,
                AirType::Float,
                AirType::Pointer { pointee: None, addr_space: 1 },
            ],
            0,
            vec![1, 2],
        );
        assert!(!visible_callee_signature_compatible(&caller, 0, &bad_ret, 0));

        // Rejected: omitted middle parameter shifts i32 into slot 1 (expected ptr addrspace(1)).
        let omitted_middle = make_sig_mod(vec![AirType::Float, AirType::Int(32)], 0, vec![0, 1]);
        assert!(!visible_callee_signature_compatible(&caller, 0, &omitted_middle, 0));

        // Rejected: mismatched integer width (i64 vs i32).
        let bad_int_width = make_sig_mod(
            vec![
                AirType::Float,
                AirType::Pointer { pointee: None, addr_space: 1 },
                AirType::Int(64),
            ],
            0,
            vec![0, 1, 2],
        );
        assert!(!visible_callee_signature_compatible(&caller, 0, &bad_int_width, 0));

        // Rejected: mismatched pointer address space (addrspace 2 vs addrspace 1).
        let bad_addrspace = make_sig_mod(
            vec![
                AirType::Float,
                AirType::Pointer { pointee: None, addr_space: 2 },
            ],
            0,
            vec![0, 1],
        );
        assert!(!visible_callee_signature_compatible(&caller, 0, &bad_addrspace, 0));

        // Rejected: mismatched typed pointer pointee (i32* vs float*).
        let bad_pointee = make_sig_mod(
            vec![
                AirType::Float,
                AirType::Int(32),
                AirType::Pointer { pointee: Some(1), addr_space: 1 },
            ],
            0,
            vec![0, 2],
        );
        assert!(!visible_callee_signature_compatible(&caller, 0, &bad_pointee, 0));
    }

    #[test]
    fn visible_function_refs_scoped_to_entry_and_transitive_callees() {
        let m = AirModule {
            types: vec![
                AirType::Float,                                      // 0
                AirType::Function { ret: 0, params: vec![0], vararg: false }, // 1
            ],
            globals: Vec::new(),
            functions: vec![
                // 0: direct_caller -> calls custom_fn.MTL_VISIBLE_FN_REF (4)
                AirFunction {
                    name: "direct_caller".to_string(),
                    value_id: 0,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![
                            AirInst::Call {
                                result: Some(6),
                                ty: 0,
                                callee: 4,
                                args: vec![5],
                            },
                            AirInst::Ret { val: Some(6) },
                        ],
                    }],
                    local_values: vec![
                        AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                        AirValue { ty: 0, kind: AirValueKind::Inst },
                    ],
                    arg_value_base: 5,
                    strtab_range: None,
                },
                // 1: transitive_caller -> calls helper_calls_visible (2)
                AirFunction {
                    name: "transitive_caller".to_string(),
                    value_id: 1,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![
                            AirInst::Call {
                                result: Some(6),
                                ty: 0,
                                callee: 2,
                                args: vec![5],
                            },
                            AirInst::Ret { val: Some(6) },
                        ],
                    }],
                    local_values: vec![
                        AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                        AirValue { ty: 0, kind: AirValueKind::Inst },
                    ],
                    arg_value_base: 5,
                    strtab_range: None,
                },
                // 2: helper_calls_visible -> calls custom_fn.MTL_VISIBLE_FN_REF (4)
                AirFunction {
                    name: "helper_calls_visible".to_string(),
                    value_id: 2,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![
                            AirInst::Call {
                                result: Some(6),
                                ty: 0,
                                callee: 4,
                                args: vec![5],
                            },
                            AirInst::Ret { val: Some(6) },
                        ],
                    }],
                    local_values: vec![
                        AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                        AirValue { ty: 0, kind: AirValueKind::Inst },
                    ],
                    arg_value_base: 5,
                    strtab_range: None,
                },
                // 3: sibling_plain -> no visible function calls
                AirFunction {
                    name: "sibling_plain".to_string(),
                    value_id: 3,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![AirInst::Ret { val: Some(5) }],
                    }],
                    local_values: vec![AirValue { ty: 0, kind: AirValueKind::Arg(0) }],
                    arg_value_base: 5,
                    strtab_range: None,
                },
                // 4: custom_fn.MTL_VISIBLE_FN_REF
                AirFunction {
                    name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                    value_id: 4,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: true,
                    section: "air.externally_defined".to_string(),
                    blocks: Vec::new(),
                    local_values: Vec::new(),
                    arg_value_base: 5,
                    strtab_range: None,
                },
            ],
            module_values: vec![
                AirValue { ty: 1, kind: AirValueKind::Function(0) },
                AirValue { ty: 1, kind: AirValueKind::Function(1) },
                AirValue { ty: 1, kind: AirValueKind::Function(2) },
                AirValue { ty: 1, kind: AirValueKind::Function(3) },
                AirValue { ty: 1, kind: AirValueKind::Function(4) },
            ],
            metadata: vec![
                AirMd::String("air.visible_function_reference".to_string()),
                AirMd::Value { ty: 1, val: 4 },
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

        let expected = vec![(4, "custom_fn".to_string())];
        assert_eq!(parse_visible_function_refs_for_entry(&m, Some("direct_caller")), expected);
        assert_eq!(
            parse_visible_function_refs_for_entry(&m, Some("transitive_caller")),
            expected
        );
        assert!(parse_visible_function_refs_for_entry(&m, Some("sibling_plain")).is_empty());
        assert!(parse_visible_function_refs_for_entry(&m, Some("missing_kernel")).is_empty());
        assert_eq!(parse_visible_function_refs_for_entry(&m, None), expected);
    }

    #[test]
    fn parse_visible_function_refs_for_entry_visits_local_constants() {
        use crate::air_ir::{AirBasicBlock, CastOp};
        use std::collections::BTreeMap;

        let m = AirModule {
            types: vec![
                AirType::Int(32),
                AirType::Function {
                    ret: 0,
                    params: vec![0],
                    vararg: false,
                },
                AirType::Pointer {
                    pointee: Some(1),
                    addr_space: 0,
                },
            ],
            globals: Vec::new(),
            functions: vec![
                // 0: local_const_caller references custom_fn via function-local ConstCast (val 4)
                AirFunction {
                    name: "local_const_caller".to_string(),
                    value_id: 0,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![
                            AirInst::Call {
                                result: Some(5),
                                ty: 0,
                                callee: 4,
                                args: vec![3],
                            },
                            AirInst::Ret { val: Some(5) },
                        ],
                    }],
                    local_values: vec![
                        AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                        AirValue {
                            ty: 2,
                            kind: AirValueKind::Const(AirConst::ConstCast {
                                op: CastOp::BitCast,
                                val: 2,
                            }),
                        },
                        AirValue { ty: 0, kind: AirValueKind::Inst },
                    ],
                    arg_value_base: 3,
                    strtab_range: None,
                },
                // 1: plain_sibling
                AirFunction {
                    name: "plain_sibling".to_string(),
                    value_id: 1,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: false,
                    section: String::new(),
                    blocks: vec![AirBasicBlock {
                        insts: vec![AirInst::Ret { val: Some(3) }],
                    }],
                    local_values: vec![AirValue { ty: 0, kind: AirValueKind::Arg(0) }],
                    arg_value_base: 3,
                    strtab_range: None,
                },
                // 2: custom_fn.MTL_VISIBLE_FN_REF
                AirFunction {
                    name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                    value_id: 2,
                    func_ty: 1,
                    ret_ty: 0,
                    param_tys: vec![0],
                    is_proto: true,
                    section: "air.externally_defined".to_string(),
                    blocks: Vec::new(),
                    local_values: Vec::new(),
                    arg_value_base: 3,
                    strtab_range: None,
                },
            ],
            module_values: vec![
                AirValue { ty: 1, kind: AirValueKind::Function(0) },
                AirValue { ty: 1, kind: AirValueKind::Function(1) },
                AirValue { ty: 1, kind: AirValueKind::Function(2) },
            ],
            metadata: vec![
                AirMd::String("air.visible_function_reference".to_string()),
                AirMd::Value { ty: 1, val: 2 },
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

        let expected = vec![(2, "custom_fn".to_string())];
        assert_eq!(
            parse_visible_function_refs_for_entry(&m, Some("local_const_caller")),
            expected
        );
        assert!(parse_visible_function_refs_for_entry(&m, Some("plain_sibling")).is_empty());
    }

    #[test]
    fn air_types_compatible_allows_opaque_pointee_in_matching_addr_space() {
        let m_caller = AirModule {
            types: vec![
                AirType::Struct {
                    name: Some("struct.metal::texture2d_array.1230".to_string()),
                    packed: false,
                    fields: vec![],
                },
                AirType::Pointer {
                    pointee: Some(0),
                    addr_space: 8,
                },
                AirType::Struct {
                    name: Some("struct._MPSKernelInOut".to_string()),
                    packed: false,
                    fields: vec![1],
                },
                AirType::Pointer {
                    pointee: Some(2),
                    addr_space: 0,
                },
                AirType::Pointer {
                    pointee: Some(0),
                    addr_space: 1,
                },
            ],
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
        };
        let m_callee = AirModule {
            types: vec![
                AirType::Opaque,
                AirType::Pointer {
                    pointee: Some(0),
                    addr_space: 8,
                },
                AirType::Struct {
                    name: Some("struct._MPSKernelInOut".to_string()),
                    packed: false,
                    fields: vec![1],
                },
                AirType::Pointer {
                    pointee: Some(2),
                    addr_space: 0,
                },
            ],
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
        };

        assert!(air_types_compatible(&m_caller, 3, &m_callee, 3));
        assert!(air_types_compatible(&m_callee, 3, &m_caller, 3));
        // Different address spaces must still be rejected even with opaque pointee.
        assert!(!air_types_compatible(&m_caller, 4, &m_callee, 1));
    }
}
