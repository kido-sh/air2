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
    AirFunction, AirGlobal, AirMd, AirModule, AirType, AirValue, AirValueKind, MdId, TypeId,
    ValueId,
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
                    c.for_each_operand(|op| self.val_stack.push((op, child_allow_local)));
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
                inst.for_each_operand(|vid| state.visit_value_refs(air, func, vid));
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

/// Strictly resolve and merge EVERY reachable visible function reference from `archive`,
/// failing closed on missing targets, empty definitions, signature mismatches, cap overflow,
/// residual indirect calls, or reachable call-graph cycles.
pub fn link_visible_functions_strict(
    module: &mut AirModule,
    archive: &MetallibArchive<'_>,
    entry_name: Option<&str>,
) -> Result<Vec<String>, AirError> {
    let mut linked_names = Vec::new();
    let mut attempted: HashSet<usize> = HashSet::new();

    loop {
        let refs = parse_visible_function_refs_for_entry(module, entry_name);
        let next = refs
            .into_iter()
            .find(|(decl_idx, _)| !attempted.contains(decl_idx));
        let Some((decl_idx, target_name)) = next else {
            break;
        };
        if linked_names.len() >= MAX_LINKED_VISIBLE_FNS {
            return Err(AirError::Unsupported(format!(
                "visible function link count exceeds limit ({MAX_LINKED_VISIBLE_FNS}) at '{target_name}'"
            )));
        }
        attempted.insert(decl_idx);

        let mf = archive.find_function(&target_name).ok_or_else(|| {
            AirError::Lower(format!(
                "missing visible function target '{target_name}' in metallib archive"
            ))
        })?;
        let callee_mod = parse_bitcode(mf.bitcode)?;
        let callee_entry_idx = callee_mod
            .functions
            .iter()
            .position(|f| !f.blocks.is_empty() && f.name == target_name)
            .or_else(|| callee_mod.functions.iter().position(|f| !f.blocks.is_empty()))
            .ok_or_else(|| {
                AirError::Lower(format!(
                    "visible function target '{target_name}' has no function body"
                ))
            })?;

        if !visible_callee_signature_compatible(module, decl_idx, &callee_mod, callee_entry_idx) {
            return Err(AirError::Lower(format!(
                "visible function target '{target_name}' signature is incompatible with caller declaration"
            )));
        }

        merge_visible_module(module, decl_idx, &callee_mod, callee_entry_idx, linked_names.len())?;
        linked_names.push(target_name);
    }

    verify_closed_call_graph(module, entry_name)?;
    Ok(linked_names)
}

/// Verify that the call graph reachable from `entry_name` (or all defined functions if `None`)
/// is strictly closed: zero unresolved visible function references, zero residual indirect calls,
/// and zero reachable call-graph cycles.
pub fn verify_closed_call_graph(
    module: &AirModule,
    entry_name: Option<&str>,
) -> Result<(), AirError> {
    let roots: Vec<usize> = match entry_name {
        Some(name) => {
            let Some(idx) = module
                .functions
                .iter()
                .position(|f| !f.blocks.is_empty() && f.name == name)
                .or_else(|| module.functions.iter().position(|f| f.name == name))
            else {
                return Err(AirError::Lower(format!(
                    "entry function '{name}' not found for call-graph verification"
                )));
            };
            vec![idx]
        }
        None => module
            .functions
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (!f.blocks.is_empty()).then_some(i))
            .collect(),
    };

    let n = module.functions.len();
    let mut reachable = HashSet::new();
    for &r in &roots {
        reachable.extend(collect_reachable_functions(module, r));
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &fi in &reachable {
        let Some(f) = module.functions.get(fi) else {
            continue;
        };
        if f.blocks.is_empty() {
            if f.name.ends_with(VISIBLE_FN_REF_SUFFIX) {
                return Err(AirError::Lower(format!(
                    "unresolved visible function declaration '{}'",
                    f.name
                )));
            }
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let crate::air_ir::AirInst::Call { callee, .. } = inst {
                    match module.resolve_value(f, *callee) {
                        Ok(AirValue {
                            kind: AirValueKind::Function(ci),
                            ..
                        }) => {
                            let cf = &module.functions[*ci];
                            if cf.blocks.is_empty() && cf.name.ends_with(VISIBLE_FN_REF_SUFFIX) {
                                return Err(AirError::Lower(format!(
                                    "unresolved visible function call to '{}'",
                                    cf.name
                                )));
                            }
                            if !cf.blocks.is_empty() {
                                adj[fi].push(*ci);
                            }
                        }
                        _ => {
                            return Err(AirError::Unsupported(format!(
                                "unresolved indirect function call in '{}' (closed-set VFT required)",
                                f.name
                            )));
                        }
                    }
                }
            }
        }
    }

    // 3-color DFS over reachable defined functions to reject any call-graph cycle.
    let mut color = vec![0u8; n];
    for &start in &roots {
        if start >= n || color[start] != 0 {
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
                            "call-graph cycle detected involving '{}'",
                            module.functions[v].name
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
            AirValueKind::Const(c) => {
                let mut cloned = c.clone();
                cloned.remap_ids_in_place(|t| t + ty_base, |v| v + old_mod_vals);
                AirValueKind::Const(cloned)
            }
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
            c.remap_ids_in_place(|t| t, shift);
        }
    }
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.remap_ids_in_place(|t| t, shift, |b| b);
        }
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
            c.remap_ids_in_place(|t| t + ty_base, map_val);
        }
        local_values.push(AirValue {
            ty: lv.ty + ty_base,
            kind,
        });
    }
    let mut blocks = sf.blocks.clone();
    for bb in &mut blocks {
        for inst in &mut bb.insts {
            inst.remap_ids_in_place(|t| t + ty_base, map_val, |b| b);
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

#[cfg(test)]
#[path = "link_tests.rs"]
mod tests;
