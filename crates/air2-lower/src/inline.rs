// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Call-graph analysis, helper outlining policy, bounded helper inlining, and AIR remapping.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind,
    BlockId, CastOp, TypeId, ValueId,
};
use air2_core::error::AirError;
use air2_core::link::air_types_compatible;

use crate::air_util::{
    is_raytracing_intrinsic, MAX_INLINED_INSTS, MAX_INLINE_CALLS, MAX_RECURSION_DEPTH,
};

type PendingInlineCall = (usize, usize, usize, Option<ValueId>, Vec<ValueId>);

/// Minimum AIR instruction count before outlining a repeatedly-called helper function.
/// Tiny leaf helpers below this threshold are inlined directly for zero call overhead.
pub const HELPER_MIN_INSTS: usize = 24;

/// Prepared entry function and outlined helper functions ready for backend lowering.
pub struct PreparedProgram {
    pub entry: AirFunction,
    pub helpers: BTreeMap<usize, AirFunction>,
}

/// Analyze the module call graph, choose which repeated helpers should be preserved as
/// standalone functions, and selectively inline all other callees.
pub fn prepare_program(air: &AirModule, root_idx: usize) -> Result<PreparedProgram, AirError> {
    let root = air
        .functions
        .get(root_idx)
        .ok_or_else(|| AirError::Lower(format!("invalid root function index {root_idx}")))?;
    let preserved = select_outlined_helpers(air, root_idx)?;

    let mut entry = inline_helpers_excluding(air, root, &preserved)?;
    air2_core::cfg::simplify_correlated_branches(&mut entry);
    air2_core::cfg::merge_short_circuit_branches(air, &mut entry);

    let mut helpers = BTreeMap::new();
    for &fi in &preserved {
        let mut h = inline_helpers_excluding(air, &air.functions[fi], &preserved)?;
        air2_core::cfg::simplify_correlated_branches(&mut h);
        air2_core::cfg::merge_short_circuit_branches(air, &mut h);
        helpers.insert(fi, h);
    }

    Ok(PreparedProgram { entry, helpers })
}

/// Select defined helper function indices reachable from `root_idx` that should be preserved
/// as outlined functions rather than eagerly inlined into every call site.
fn select_outlined_helpers(air: &AirModule, root_idx: usize) -> Result<BTreeSet<usize>, AirError> {
    let n_fns = air.functions.len();
    let mut direct_callees: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); n_fns];
    for (fi, f) in air.functions.iter().enumerate() {
        if f.is_proto || f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let AirInst::Call { callee, .. } = inst {
                    if let Ok(AirValue {
                        kind: AirValueKind::Function(ci),
                        ..
                    }) = air.resolve_value(f, *callee)
                    {
                        let cf = &air.functions[*ci];
                        if !cf.is_proto && !cf.blocks.is_empty() {
                            *direct_callees[fi].entry(*ci).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }

    // 3-color DFS from `root_idx` to collect reachable functions, topological order, and cycles.
    // state: 0 = unvisited, 1 = visiting (on stack), 2 = finished.
    let mut state = vec![0u8; n_fns];
    let mut cyclic = BTreeSet::new();
    let mut postorder = Vec::new();
    let mut stack_path = Vec::new();
    dfs_call_graph(
        root_idx,
        &direct_callees,
        &mut state,
        &mut stack_path,
        &mut cyclic,
        &mut postorder,
    );

    if cyclic.contains(&root_idx) {
        return Err(AirError::Lower(
            "recursive call to shader entry point is unsupported".to_string(),
        ));
    }

    // Topological order from root (callers before callees).
    postorder.reverse();
    let reachable_topo = postorder;

    // Compute intrinsic and signature eligibility bottom-up so any helper that inlines
    // an unsupported leaf callee is also marked ineligible.
    let mut body_supported = vec![false; n_fns];
    let mut sig_eligible = vec![false; n_fns];
    let mut candidate = vec![false; n_fns];

    for &fi in reachable_topo.iter().rev() {
        if fi == root_idx || cyclic.contains(&fi) {
            continue;
        }
        let f = &air.functions[fi];
        let supported = helper_body_is_supported(air, f, &body_supported);
        body_supported[fi] = supported;
        if !supported {
            continue;
        }
        let sig_ok = helper_signature_is_supported(air, f) && helper_pointer_params_are_safe(air, f);
        sig_eligible[fi] = sig_ok;
        let insts: usize = f.blocks.iter().map(|b| b.insts.len()).sum();
        if sig_ok && insts >= HELPER_MIN_INSTS {
            candidate[fi] = true;
        }
    }

    // Verify caller pointer arguments match callee parameter address spaces:
    // - Buffer/resource params (addr_space 1..=3) must not receive local/stack pointers.
    // - Local/thread params (addr_space 0) must receive a single-origin local/stack pointer
    //   (not buffers, not multi-origin merges like `phi(alloca, null)` or `select(c, a1, a2)`,
    //   and not allocas that store pointer values).
    for &caller_idx in &reachable_topo {
        let caller = &air.functions[caller_idx];
        let local_origins = collect_local_ptr_origins(air, caller);
        let local_derived: BTreeSet<ValueId> = local_origins
            .iter()
            .filter_map(|(&vid, &orig)| {
                matches!(orig, LocalOrigin::Single(_) | LocalOrigin::MultiLocal).then_some(vid)
            })
            .collect();
        let ptr_storing_locals = collect_ptr_storing_local_ptrs(air, caller, &local_derived);
        for bb in &caller.blocks {
            for inst in &bb.insts {
                if let AirInst::Call { callee, args, .. } = inst {
                    if let Ok(AirValue {
                        kind: AirValueKind::Function(ci),
                        ..
                    }) = air.resolve_value(caller, *callee)
                    {
                        if !candidate[*ci] {
                            continue;
                        }
                        let cf = &air.functions[*ci];
                        for (ai, &pty) in cf.param_tys.iter().enumerate() {
                            if let Ok(AirType::Pointer { addr_space, .. }) = air.get_type(pty) {
                                let Some(&arg_v) = args.get(ai) else {
                                    candidate[*ci] = false;
                                    break;
                                };
                                if *addr_space == 0 {
                                    if !matches!(
                                        local_origins.get(&arg_v),
                                        Some(LocalOrigin::Single(_))
                                    ) || ptr_storing_locals.contains(&arg_v)
                                    {
                                        candidate[*ci] = false;
                                        break;
                                    }
                                } else {
                                    if local_derived.contains(&arg_v) {
                                        candidate[*ci] = false;
                                        break;
                                    }
                                    if let Ok(v) = air.resolve_value(caller, arg_v) {
                                        if matches!(
                                            air.get_type(v.ty),
                                            Ok(AirType::Pointer {
                                                addr_space: 0 | 5,
                                                ..
                                            })
                                        ) {
                                            candidate[*ci] = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Count effective call sites top-down in topological order.
    // A preserved helper is emitted once (multiplier = 1 for its own callees);
    // an inlined function multiplies its callees by its own effective call count.
    let mut eff_calls: HashMap<usize, usize> = HashMap::new();
    eff_calls.insert(root_idx, 1);
    let mut preserved = BTreeSet::new();

    for &fi in &reachable_topo {
        let mult = eff_calls.get(&fi).copied().unwrap_or(0);
        if mult == 0 {
            continue;
        }
        let is_preserved = fi != root_idx && candidate[fi] && mult >= 2;
        if is_preserved {
            preserved.insert(fi);
        }
        let child_mult = if is_preserved { 1 } else { mult };
        for (&callee_idx, &cnt) in &direct_callees[fi] {
            let entry = eff_calls.entry(callee_idx).or_insert(0);
            *entry = entry.saturating_add(child_mult.saturating_mul(cnt));
        }
    }

    Ok(preserved)
}

fn dfs_call_graph(
    u: usize,
    adj: &[BTreeMap<usize, usize>],
    state: &mut [u8],
    path: &mut Vec<usize>,
    cyclic: &mut BTreeSet<usize>,
    postorder: &mut Vec<usize>,
) {
    state[u] = 1;
    path.push(u);
    for &v in adj[u].keys() {
        match state[v] {
            0 => dfs_call_graph(v, adj, state, path, cyclic, postorder),
            1 => {
                if let Some(pos) = path.iter().position(|&x| x == v) {
                    for &c in &path[pos..] {
                        cyclic.insert(c);
                    }
                }
            }
            _ => {}
        }
    }
    path.pop();
    state[u] = 2;
    postorder.push(u);
}

fn is_unsupported_helper_pointee(air: &AirModule, pointee: Option<TypeId>) -> bool {
    let Some(pty) = pointee else {
        return false;
    };
    match air.get_type(pty) {
        Ok(AirType::Struct {
            name: Some(name), ..
        }) => {
            name.contains("acceleration_structure")
                || name.contains("intersection_query")
                || name.contains("intersector")
                || name.contains("simdgroup_matrix")
                || name.contains("visible_function_table")
                || name.contains("intersection_function_table")
        }
        _ => false,
    }
}

fn is_texture_or_sampler_pointee(air: &AirModule, pointee: Option<TypeId>) -> bool {
    let Some(pty) = pointee else {
        return false;
    };
    matches!(
        air.get_type(pty),
        Ok(AirType::Struct {
            name: Some(name), ..
        }) if name.contains("texture") || name.contains("sampler")
    )
}

fn is_helper_value_type(air: &AirModule, ty_id: TypeId, depth: u32) -> bool {
    if depth > MAX_RECURSION_DEPTH {
        return false;
    }
    match air.get_type(ty_id) {
        // Top-level scalar `i64` params/returns are lowered as `(lo, hi)` / `vec2<u32>`
        // across outlined helper calls; aggregate-nested `i64` fields stay inlined so
        // helper-boundary lowering does not need composite `(lo, hi)` ABI marshaling.
        Ok(AirType::Int(64)) => depth == 0,
        Ok(
            AirType::Int(_)
            | AirType::Half
            | AirType::Float
            | AirType::Double
            | AirType::BFloat,
        ) => true,
        Ok(AirType::Vector { elem, len }) => {
            *len >= 2 && *len <= 4 && is_helper_value_type(air, *elem, depth + 1)
        }
        Ok(AirType::Array { elem, len }) => {
            *len > 0 && *len <= 1024 && is_helper_value_type(air, *elem, depth + 1)
        }
        Ok(AirType::Struct { name, fields, .. }) => {
            if let Some(n) = name {
                if n.contains("simdgroup_matrix")
                    || n.contains("texture")
                    || n.contains("sampler")
                    || n.contains("acceleration_structure")
                    || n.contains("intersection_query")
                {
                    return false;
                }
            }
            !fields.is_empty()
                && fields
                    .iter()
                    .all(|&ft| is_helper_value_type(air, ft, depth + 1))
        }
        _ => false,
    }
}

fn is_helper_ptr_type(air: &AirModule, ty_id: TypeId) -> bool {
    match air.get_type(ty_id) {
        Ok(AirType::Pointer {
            pointee,
            addr_space: 1..=3,
        }) => !is_unsupported_helper_pointee(air, *pointee),
        Ok(AirType::Pointer {
            pointee,
            addr_space: 0,
        }) => {
            !is_unsupported_helper_pointee(air, *pointee)
                && !is_texture_or_sampler_pointee(air, *pointee)
        }
        _ => false,
    }
}

fn helper_signature_is_supported(air: &AirModule, f: &AirFunction) -> bool {
    let ret_ok = matches!(air.get_type(f.ret_ty), Ok(AirType::Void))
        || is_helper_value_type(air, f.ret_ty, 0);
    if !ret_ok {
        return false;
    }
    f.param_tys
        .iter()
        .all(|&pt| is_helper_value_type(air, pt, 0) || is_helper_ptr_type(air, pt))
}

fn is_readonly_texture_intrinsic(name: &str) -> bool {
    name.starts_with("air.sample_")
        || name.starts_with("air.gather_")
        || name.starts_with("air.read_")
        || name.starts_with("air.get_width_")
        || name.starts_with("air.get_height_")
        || name.starts_with("air.get_depth_")
        || name.starts_with("air.get_num_")
        || name.starts_with("air.get_array_size_")
        || name.starts_with("air.calculate_")
}

fn is_stage_or_sync_intrinsic(name: &str) -> bool {
    name == "air.wg.barrier"
        || name.starts_with("air.wg.barrier.")
        || name.starts_with("air.simdgroup.barrier")
        || name.starts_with("air.simdgroup_matrix_8x8_")
        || name.starts_with("air.simd_")
        || name.starts_with("air.quad_")
        || name == "air.get_simdgroup_size"
        || name.starts_with("air.get_simdgroup_size.")
        || name.starts_with("air.atomic.")
        || name.starts_with("air.write_")
        || (name.starts_with("air.get_") && !is_readonly_texture_intrinsic(name))
        || name.starts_with("air.discard_fragment")
        || name.starts_with("air.interpolate_")
        || is_raytracing_intrinsic(name)
}

fn helper_body_is_supported(
    air: &AirModule,
    f: &AirFunction,
    callee_body_supported: &[bool],
) -> bool {
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::AtomicLoad { .. }
                | AirInst::AtomicStore { .. }
                | AirInst::AtomicRmw { .. }
                | AirInst::Fence => return false,
                AirInst::Call { callee, .. } => {
                    let Ok(AirValue {
                        kind: AirValueKind::Function(ci),
                        ..
                    }) = air.resolve_value(f, *callee)
                    else {
                        return false;
                    };
                    let cf = &air.functions[*ci];
                    if !cf.is_proto && !cf.blocks.is_empty() {
                        if !callee_body_supported[*ci] {
                            return false;
                        }
                    } else if is_stage_or_sync_intrinsic(&cf.name) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Verify pointer parameter safety:
/// - `addr_space 1..=3` buffer/resource parameters must be strictly read-only (no stores,
///   no escaping into memory, no `PtrToInt`; texture/sampler handles may only flow into
///   read-only texture sampling/query intrinsics or other defined helpers).
/// - `addr_space 0` function-local pointer parameters may be loaded and stored with non-pointer
///   values, but must never load/store pointer-typed values, escape into memory, or `PtrToInt`.
fn helper_pointer_params_are_safe(air: &AirModule, f: &AirFunction) -> bool {
    let mut ro_derived: BTreeSet<ValueId> = BTreeSet::new();
    let mut local_derived: BTreeSet<ValueId> = BTreeSet::new();
    for (ai, &pty) in f.param_tys.iter().enumerate() {
        if let Ok(AirType::Pointer { addr_space, .. }) = air.get_type(pty) {
            let vid = f.arg_value_base + ai;
            if *addr_space == 0 {
                local_derived.insert(vid);
            } else {
                ro_derived.insert(vid);
            }
        }
    }
    if ro_derived.is_empty() && local_derived.is_empty() {
        return true;
    }

    let propagate = |derived: &mut BTreeSet<ValueId>| loop {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } => {
                        if derived.contains(base) && derived.insert(*result) {
                            changed = true;
                        }
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        if derived.contains(operand) && derived.insert(*result) {
                            changed = true;
                        }
                    }
                    AirInst::Freeze { result, val, .. } => {
                        if derived.contains(val) && derived.insert(*result) {
                            changed = true;
                        }
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        if incoming.iter().any(|(v, _)| derived.contains(v))
                            && derived.insert(*result)
                        {
                            changed = true;
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        if (derived.contains(true_val) || derived.contains(false_val))
                            && derived.insert(*result)
                        {
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    };
    propagate(&mut ro_derived);
    propagate(&mut local_derived);

    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Load { ty, ptr, .. } => {
                    if local_derived.contains(ptr)
                        && matches!(air.get_type(*ty), Ok(AirType::Pointer { .. }))
                    {
                        return false;
                    }
                }
                AirInst::Store { ptr, val, .. } => {
                    if ro_derived.contains(ptr)
                        || ro_derived.contains(val)
                        || local_derived.contains(val)
                    {
                        return false;
                    }
                    if local_derived.contains(ptr) {
                        if let Ok(v) = air.resolve_value(f, *val) {
                            if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                return false;
                            }
                        }
                    }
                }
                AirInst::InsertValue { elem, .. } => {
                    if ro_derived.contains(elem) || local_derived.contains(elem) {
                        return false;
                    }
                }
                AirInst::Cast {
                    op: CastOp::PtrToInt,
                    operand,
                    ..
                } => {
                    if ro_derived.contains(operand) || local_derived.contains(operand) {
                        return false;
                    }
                }
                AirInst::Call { callee, args, .. } => {
                    let touches_ro = args.iter().any(|a| ro_derived.contains(a));
                    let touches_local = args.iter().any(|a| local_derived.contains(a));
                    if !touches_ro && !touches_local {
                        continue;
                    }
                    let Ok(AirValue {
                        kind: AirValueKind::Function(ci),
                        ..
                    }) = air.resolve_value(f, *callee)
                    else {
                        return false;
                    };
                    let cf = &air.functions[*ci];
                    if cf.is_proto || cf.blocks.is_empty() {
                        if cf.name.starts_with("llvm.lifetime.")
                            || cf.name.starts_with("llvm.dbg.")
                            || cf.name.starts_with("llvm.invariant.")
                        {
                            continue;
                        }
                        if is_readonly_texture_intrinsic(&cf.name) && !touches_local {
                            continue;
                        }
                        if (cf.name.starts_with("llvm.memcpy.")
                            || cf.name.starts_with("llvm.memmove."))
                            && args.first().is_some_and(|a| !ro_derived.contains(a))
                        {
                            continue;
                        }
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Collect local pointer `ValueId`s whose backing alloca ever stores or loads a pointer-typed value.
fn collect_ptr_storing_local_ptrs(
    air: &AirModule,
    f: &AirFunction,
    local_derived: &BTreeSet<ValueId>,
) -> BTreeSet<ValueId> {
    let mut bad = BTreeSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Store { ptr, val, .. } if local_derived.contains(ptr) => {
                    if let Ok(v) = air.resolve_value(f, *val) {
                        if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                            bad.insert(*ptr);
                        }
                    }
                }
                AirInst::Load { ty, ptr, .. } if local_derived.contains(ptr) => {
                    if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                        bad.insert(*ptr);
                    }
                }
                _ => {}
            }
        }
    }
    if bad.is_empty() {
        return bad;
    }
    // Propagate badness back to parent allocas and forward to derived pointers.
    loop {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                let pair = match inst {
                    AirInst::Gep { result, base, .. } => Some((*result, *base)),
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => Some((*result, *operand)),
                    AirInst::Freeze { result, val, .. } => Some((*result, *val)),
                    _ => None,
                };
                if let Some((res, base)) = pair {
                    if bad.contains(&res) && bad.insert(base) {
                        changed = true;
                    }
                    if bad.contains(&base) && bad.insert(res) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    bad
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalOrigin {
    /// Known single local root (`Alloca` or `addr_space 0|5` function parameter).
    Single(ValueId),
    /// Non-local pointer origin (`null`, buffer/global parameter, load, call, etc.).
    NonLocal,
    /// Merges multiple distinct local roots or mixes a local root with a non-local/null origin.
    MultiLocal,
}

impl LocalOrigin {
    fn join(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(Self::Single(x)), Some(Self::Single(y))) if x == y => Some(Self::Single(x)),
            (Some(Self::NonLocal), Some(Self::NonLocal)) => Some(Self::NonLocal),
            (Some(Self::Single(_)), Some(Self::Single(_)))
            | (Some(Self::Single(_)), Some(Self::NonLocal))
            | (Some(Self::NonLocal), Some(Self::Single(_)))
            | (Some(Self::MultiLocal), _)
            | (_, Some(Self::MultiLocal)) => Some(Self::MultiLocal),
        }
    }
}

/// Classify pointer `ValueId`s in `f` by whether they derive from a single local `Alloca`/param,
/// purely non-local origins, or a multi-origin merge involving at least one local root.
fn collect_local_ptr_origins(air: &AirModule, f: &AirFunction) -> HashMap<ValueId, LocalOrigin> {
    let mut origins: HashMap<ValueId, LocalOrigin> = HashMap::new();
    let mut propagated_defs: BTreeSet<ValueId> = BTreeSet::new();
    for (ai, &pty) in f.param_tys.iter().enumerate() {
        let vid = f.arg_value_base + ai;
        if matches!(
            air.get_type(pty),
            Ok(AirType::Pointer {
                addr_space: 0 | 5,
                ..
            })
        ) {
            origins.insert(vid, LocalOrigin::Single(vid));
        }
    }
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Alloca { result, .. } => {
                    origins.insert(*result, LocalOrigin::Single(*result));
                }
                AirInst::Gep { result, .. }
                | AirInst::Cast {
                    result,
                    op: CastOp::BitCast | CastOp::AddrSpaceCast,
                    ..
                }
                | AirInst::Freeze { result, .. }
                | AirInst::Select { result, .. }
                | AirInst::Phi { result, .. } => {
                    propagated_defs.insert(*result);
                }
                _ => {}
            }
        }
    }
    if origins.is_empty() {
        return origins;
    }
    let resolve_op = |v: ValueId, origins: &HashMap<ValueId, LocalOrigin>| -> Option<LocalOrigin> {
        if let Ok(av) = air.resolve_value(f, v) {
            if matches!(
                av.kind,
                AirValueKind::Const(AirConst::Undef | AirConst::Poison)
            ) {
                return None;
            }
        }
        if let Some(&o) = origins.get(&v) {
            return Some(o);
        }
        if propagated_defs.contains(&v) {
            None
        } else {
            Some(LocalOrigin::NonLocal)
        }
    };
    loop {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                let (result, next) = match inst {
                    AirInst::Gep { result, base, .. } => (*result, resolve_op(*base, &origins)),
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => (*result, resolve_op(*operand, &origins)),
                    AirInst::Freeze { result, ty, val }
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        (*result, resolve_op(*val, &origins))
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let mut acc = origins.get(result).copied();
                        for &(v, _) in incoming {
                            acc = LocalOrigin::join(acc, resolve_op(v, &origins));
                        }
                        (*result, acc)
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let acc = LocalOrigin::join(
                            resolve_op(*true_val, &origins),
                            resolve_op(*false_val, &origins),
                        );
                        (*result, LocalOrigin::join(origins.get(result).copied(), acc))
                    }
                    _ => continue,
                };
                if let Some(o) = next {
                    if origins.get(&result).copied() != Some(o) {
                        origins.insert(result, o);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    origins
}

/// Inline non-declaration helper functions called by `root`, skipping any function in `preserved`
/// (which will be lowered as a standalone function and invoked via a call instruction).
pub fn inline_helpers_excluding(
    air: &AirModule,
    root: &AirFunction,
    preserved: &BTreeSet<usize>,
) -> Result<AirFunction, AirError> {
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
                        if preserved.contains(callee_idx) {
                            continue;
                        }
                        let cf = &air.functions[*callee_idx];
                        if !cf.is_proto && !cf.blocks.is_empty() {
                            if cf.value_id == func.value_id {
                                return Err(AirError::Lower(
                                    "recursive call to compute kernel is unsupported".to_string(),
                                ));
                            }
                            let c_uses = inlined_count_per_fn.entry(*callee_idx).or_insert(0);
                            if *c_uses >= 64 {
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
        if call_args.len() < callee.param_tys.len() {
            return Err(AirError::Lower(format!(
                "call to '{}' supplied {} arguments, but callee expects {}",
                callee.name,
                call_args.len(),
                callee.param_tys.len()
            )));
        }
        if let AirInst::Call { ty: call_ret_ty, .. } = func.blocks[call_bi].insts[call_ii] {
            if call_res.is_some() && !air_types_compatible(air, call_ret_ty, air, callee.ret_ty) {
                return Err(AirError::Lower(format!(
                    "call to '{}' has mismatched return type",
                    callee.name
                )));
            }
        }
        for (ai, &callee_param_ty) in callee.param_tys.iter().enumerate() {
            let arg_ty = air.resolve_value(&func, call_args[ai])?.ty;
            if !air_types_compatible(air, arg_ty, air, callee_param_ty) {
                return Err(AirError::Lower(format!(
                    "call to '{}' has mismatched type for parameter {ai}",
                    callee.name
                )));
            }
        }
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
        let local_start = func.local_values.len();
        let local_base = air.module_values.len() + local_start;
        for (li, lv) in callee.local_values.iter().enumerate() {
            let old_id = air.module_values.len() + li;
            if val_map.contains_key(&old_id) {
                continue;
            }
            let new_id = local_base + (func.local_values.len() - local_start);
            func.local_values.push(lv.clone());
            val_map.insert(old_id, new_id);
        }

        let remap_val = |v: ValueId| -> ValueId { val_map.get(&v).copied().unwrap_or(v) };
        for lv in &mut func.local_values[local_start..] {
            if let AirValueKind::Const(ref mut c) = lv.kind {
                remap_const(c, &remap_val);
            }
        }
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

fn remap_const(c: &mut AirConst, rv: &impl Fn(ValueId) -> ValueId) {
    match c {
        AirConst::Aggregate(items) => {
            for id in items.iter_mut() {
                *id = rv(*id);
            }
        }
        AirConst::ConstGep { base, indices, .. } => {
            *base = rv(*base);
            for id in indices.iter_mut() {
                *id = rv(*id);
            }
        }
        AirConst::ConstCast { val, .. } => {
            *val = rv(*val);
        }
        AirConst::ConstBinOp { lhs, rhs, .. } => {
            *lhs = rv(*lhs);
            *rhs = rv(*rhs);
        }
        _ => {}
    }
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
        AirInst::AtomicLoad {
            result,
            ty,
            ptr,
            align,
            ordering,
        } => AirInst::AtomicLoad {
            result: rv(*result),
            ty: *ty,
            ptr: rv(*ptr),
            align: *align,
            ordering: *ordering,
        },
        AirInst::Store { ptr, val, align } => AirInst::Store {
            ptr: rv(*ptr),
            val: rv(*val),
            align: *align,
        },
        AirInst::AtomicStore {
            ptr,
            val,
            align,
            ordering,
        } => AirInst::AtomicStore {
            ptr: rv(*ptr),
            val: rv(*val),
            align: *align,
            ordering: *ordering,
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
            indices: indices.iter().map(|&i| rv(i)).collect(),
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
            args: args.iter().map(|&a| rv(a)).collect(),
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
        AirInst::Freeze { result, ty, val } => AirInst::Freeze {
            result: rv(*result),
            ty: *ty,
            val: rv(*val),
        },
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
            cases: cases.iter().map(|&(k, b)| (k, rb(b))).collect(),
        },
        AirInst::Unreachable => AirInst::Unreachable,
    }
}
