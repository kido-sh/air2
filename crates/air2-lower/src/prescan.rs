// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pre-lowering memory usage, immediate buffer, and storage element kind analyses.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirTypeLayoutCache, AirValue, AirValueKind,
    BlockId, CastOp, FuncConstMeta, FunctionConstantValue, TypeId, ValueId,
};
use air2_core::graphics_ir::{ShaderArgKind, ShaderEntryMeta};

use crate::air_util::{
    callee_name, const_u32, is_fc_predicate_statically_false, simdgroup_mat_elem_type,
    MAX_IMMEDIATE_BYTES, MAX_RECURSION_DEPTH, MAX_TYPE_WALK_NODES, MAX_UNROLLED_AGG_ELEMS,
};
use crate::align::{
    compute_ptr_align_mod, is_ptr_word_aligned, try_const_gep_byte_offset, ParamAlignHint,
};
use crate::lir::StorageElemKind;

const MAX_AGG_PTR_PATHS: usize = 64;
const MAX_AGG_PTR_ARRAY_LEN: u64 = 64;

/// Result of pre-scanning root pointer accesses, writes, atomics, and write provenance.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MemoryUsagePrescan {
    pub accessed: BTreeSet<ValueId>,
    pub written: BTreeSet<ValueId>,
    pub atomic: BTreeSet<ValueId>,
    /// True when any write had unresolved pointer provenance or pointer propagation did not
    /// converge, so unwritten `device` buffers must remain conservatively writable.
    pub has_unknown_write_provenance: bool,
    /// True when any sub-word or atomic write had unresolved provenance (or propagation was
    /// incomplete), requiring conservative atomic backing on writable storage/workgroup buffers.
    pub has_unknown_atomic_provenance: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypePtrFact {
    /// Proven pointer-free with exact maximum nesting height.
    NoPtr(u32),
    /// Proven to contain an `AirType::Pointer` node.
    HasPtr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrWalkOutcome {
    NoPtr(u32),
    HasPtr,
    Truncated,
}

/// Reusable height-aware memoization cache bound to an immutable [`AirModule`] borrow.
///
/// Holding `&'a AirModule` guarantees the module's type table cannot be mutated while
/// cached pointer-reachability facts are live.
#[derive(Debug, Clone)]
pub struct TypeContainsPtrCache<'a> {
    air: &'a AirModule,
    facts: HashMap<TypeId, TypePtrFact>,
}

impl<'a> TypeContainsPtrCache<'a> {
    pub fn new(air: &'a AirModule) -> Self {
        Self {
            air,
            facts: HashMap::new(),
        }
    }

    /// Memoized check returning true if `ty_id` is a pointer or recursively contains any
    /// pointer field/element.
    pub fn type_contains_pointer(&mut self, ty_id: TypeId, depth: u32) -> bool {
        let mut visiting = Vec::new();
        let mut visited_steps = 0usize;
        !matches!(
            type_contains_pointer_walk(
                self.air,
                ty_id,
                depth,
                &mut self.facts,
                &mut visiting,
                &mut visited_steps,
            ),
            PtrWalkOutcome::NoPtr(_)
        )
    }
}

fn type_contains_pointer_walk(
    air: &AirModule,
    ty_id: TypeId,
    depth: u32,
    facts: &mut HashMap<TypeId, TypePtrFact>,
    visiting: &mut Vec<TypeId>,
    visited_steps: &mut usize,
) -> PtrWalkOutcome {
    if depth > MAX_RECURSION_DEPTH || *visited_steps >= MAX_TYPE_WALK_NODES {
        return PtrWalkOutcome::Truncated;
    }
    *visited_steps += 1;
    if let Some(&fact) = facts.get(&ty_id) {
        return match fact {
            TypePtrFact::HasPtr => PtrWalkOutcome::HasPtr,
            TypePtrFact::NoPtr(h) => {
                if depth.saturating_add(h) > MAX_RECURSION_DEPTH {
                    PtrWalkOutcome::Truncated
                } else {
                    PtrWalkOutcome::NoPtr(h)
                }
            }
        };
    }
    if visiting.contains(&ty_id) {
        return PtrWalkOutcome::Truncated;
    }
    visiting.push(ty_id);
    let outcome = match air.get_type(ty_id) {
        Ok(AirType::Pointer { .. }) => PtrWalkOutcome::HasPtr,
        Ok(AirType::Struct { fields, .. }) => {
            let mut max_h = 0u32;
            let mut res = PtrWalkOutcome::NoPtr(0);
            for &fty in fields {
                match type_contains_pointer_walk(
                    air,
                    fty,
                    depth + 1,
                    facts,
                    visiting,
                    visited_steps,
                ) {
                    PtrWalkOutcome::NoPtr(fh) => {
                        max_h = max_h.max(fh.saturating_add(1));
                    }
                    PtrWalkOutcome::HasPtr => {
                        res = PtrWalkOutcome::HasPtr;
                        break;
                    }
                    PtrWalkOutcome::Truncated => {
                        res = PtrWalkOutcome::Truncated;
                        break;
                    }
                }
            }
            match res {
                PtrWalkOutcome::NoPtr(_) => PtrWalkOutcome::NoPtr(max_h),
                other => other,
            }
        }
        Ok(AirType::Array { elem, len }) => {
            if *len == 0 {
                PtrWalkOutcome::NoPtr(0)
            } else {
                match type_contains_pointer_walk(
                    air,
                    *elem,
                    depth + 1,
                    facts,
                    visiting,
                    visited_steps,
                ) {
                    PtrWalkOutcome::NoPtr(eh) => PtrWalkOutcome::NoPtr(eh.saturating_add(1)),
                    other => other,
                }
            }
        }
        Ok(AirType::Vector { elem, len }) => {
            if *len == 0 {
                PtrWalkOutcome::NoPtr(0)
            } else {
                match type_contains_pointer_walk(
                    air,
                    *elem,
                    depth + 1,
                    facts,
                    visiting,
                    visited_steps,
                ) {
                    PtrWalkOutcome::NoPtr(eh) => PtrWalkOutcome::NoPtr(eh.saturating_add(1)),
                    other => other,
                }
            }
        }
        _ => PtrWalkOutcome::NoPtr(0),
    };
    visiting.pop();
    match outcome {
        PtrWalkOutcome::NoPtr(h) => {
            facts.insert(ty_id, TypePtrFact::NoPtr(h));
        }
        PtrWalkOutcome::HasPtr => {
            facts.insert(ty_id, TypePtrFact::HasPtr);
        }
        PtrWalkOutcome::Truncated => {}
    }
    outcome
}

/// Returns true if `ty_id` is a pointer or recursively contains any pointer field/element.
pub fn type_contains_pointer(air: &AirModule, ty_id: TypeId, depth: u32) -> bool {
    let mut cache = TypeContainsPtrCache::new(air);
    cache.type_contains_pointer(ty_id, depth)
}

#[allow(clippy::too_many_arguments)]
fn collect_agg_ptr_paths_cached(
    air: &AirModule,
    ty_id: TypeId,
    prefix: &mut Vec<u32>,
    depth: u32,
    out: &mut Vec<Vec<u32>>,
    ptr_cache: &mut TypeContainsPtrCache<'_>,
    visiting: &mut Vec<TypeId>,
) -> bool {
    if depth > MAX_RECURSION_DEPTH || visiting.contains(&ty_id) {
        return false;
    }
    if !ptr_cache.type_contains_pointer(ty_id, depth) {
        return true;
    }
    match air.get_type(ty_id) {
        Ok(AirType::Pointer { .. }) => {
            if out.len() >= MAX_AGG_PTR_PATHS {
                return false;
            }
            out.push(prefix.clone());
            true
        }
        Ok(AirType::Struct { fields, .. }) => {
            visiting.push(ty_id);
            let mut all_ok = true;
            for (i, &fty) in fields.iter().enumerate() {
                if !ptr_cache.type_contains_pointer(fty, depth + 1) {
                    continue;
                }
                prefix.push(i as u32);
                let ok = collect_agg_ptr_paths_cached(
                    air,
                    fty,
                    prefix,
                    depth + 1,
                    out,
                    ptr_cache,
                    visiting,
                );
                prefix.pop();
                if !ok {
                    all_ok = false;
                    break;
                }
            }
            visiting.pop();
            all_ok
        }
        Ok(AirType::Array { elem, len }) => {
            if *len == 0 || !ptr_cache.type_contains_pointer(*elem, depth + 1) {
                return true;
            }
            if *len > MAX_AGG_PTR_ARRAY_LEN {
                return false;
            }
            visiting.push(ty_id);
            let mut all_ok = true;
            for i in 0..(*len as u32) {
                prefix.push(i);
                let ok = collect_agg_ptr_paths_cached(
                    air,
                    *elem,
                    prefix,
                    depth + 1,
                    out,
                    ptr_cache,
                    visiting,
                );
                prefix.pop();
                if !ok {
                    all_ok = false;
                    break;
                }
            }
            visiting.pop();
            all_ok
        }
        Ok(AirType::Vector { elem, len }) => {
            *len == 0 || !ptr_cache.type_contains_pointer(*elem, depth + 1)
        }
        _ => true,
    }
}

/// Enumerate every `InsertValue`/`ExtractValue` index path to pointer leaves inside `ty_id`.
/// Returns `false` if traversal hit recursion/size limits (caller treats provenance incomplete).
pub fn collect_agg_ptr_paths(
    air: &AirModule,
    ty_id: TypeId,
    prefix: &mut Vec<u32>,
    depth: u32,
    out: &mut Vec<Vec<u32>>,
) -> bool {
    let mut ptr_cache = TypeContainsPtrCache::new(air);
    let mut visiting = Vec::new();
    collect_agg_ptr_paths_cached(air, ty_id, prefix, depth, out, &mut ptr_cache, &mut visiting)
}

/// Propagate pointer provenance through pointer-bearing aggregates (`InsertValue`/`ExtractValue`,
/// aggregate `Phi`/`Select`), pointer/aggregate stores & loads, and alloca-to-alloca copies.
/// Returns `true` if fixed-point propagation converged completely within bounds.
pub fn propagate_agg_and_alloca_ptr_parents(
    air: &AirModule,
    func: &AirFunction,
    parent: &mut HashMap<ValueId, Vec<ValueId>>,
) -> bool {
    let mut agg_fields: HashMap<(ValueId, Vec<u32>), Vec<ValueId>> = HashMap::new();
    let mut alloca_parents: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut ptr_cache = TypeContainsPtrCache::new(air);
    let mut complete = true;

    let walk_to_roots = |start: ValueId, parent: &HashMap<ValueId, Vec<ValueId>>| -> Vec<ValueId> {
        let mut roots = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if let Some(ps) = parent.get(&cur) {
                if !ps.is_empty() {
                    for &p in ps {
                        stack.push(p);
                    }
                    continue;
                }
            }
            roots.push(cur);
        }
        roots
    };

    let merge_vec = |dst: &mut Vec<ValueId>, src: &[ValueId]| -> bool {
        let mut c = false;
        for &v in src {
            if !dst.contains(&v) {
                dst.push(v);
                c = true;
            }
        }
        c
    };

    for _ in 0..64 {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::InsertValue {
                        result,
                        agg,
                        elem,
                        indices,
                        ..
                    } => {
                        let inherited: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                            .iter()
                            .filter(|((v, p), _)| *v == *agg && !p.starts_with(indices))
                            .map(|((_, p), vals)| (p.clone(), vals.clone()))
                            .collect();
                        for (p, vals) in inherited {
                            let e = agg_fields.entry((*result, p)).or_default();
                            changed |= merge_vec(e, &vals);
                        }
                        if let Ok(ev) = air.resolve_value(func, *elem) {
                            if matches!(air.get_type(ev.ty), Ok(AirType::Pointer { .. })) {
                                let e = agg_fields.entry((*result, indices.clone())).or_default();
                                changed |= merge_vec(e, &[*elem]);
                            }
                        }
                        let sub_entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                            .iter()
                            .filter(|((v, _), _)| *v == *elem)
                            .map(|((_, sub), vals)| {
                                let mut full = indices.clone();
                                full.extend_from_slice(sub);
                                (full, vals.clone())
                            })
                            .collect();
                        for (p, vals) in sub_entries {
                            let e = agg_fields.entry((*result, p)).or_default();
                            changed |= merge_vec(e, &vals);
                        }
                    }
                    AirInst::ExtractValue {
                        result,
                        ty,
                        agg,
                        indices,
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            if let Some(vals) = agg_fields.get(&(*agg, indices.clone())) {
                                let e = parent.entry(*result).or_default();
                                changed |= merge_vec(e, vals);
                            }
                        } else {
                            let sub_entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                                .iter()
                                .filter(|((v, p), _)| *v == *agg && p.starts_with(indices))
                                .map(|((_, p), vals)| (p[indices.len()..].to_vec(), vals.clone()))
                                .collect();
                            for (sub, vals) in sub_entries {
                                let e = agg_fields.entry((*result, sub)).or_default();
                                changed |= merge_vec(e, &vals);
                            }
                        }
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let incoming_entries: Vec<(Vec<u32>, Vec<ValueId>)> = incoming
                            .iter()
                            .flat_map(|&(inc_v, _)| {
                                agg_fields
                                    .iter()
                                    .filter(move |((v, _), _)| *v == inc_v)
                                    .map(|((_, p), vals)| (p.clone(), vals.clone()))
                            })
                            .collect();
                        for (p, vals) in incoming_entries {
                            let e = agg_fields.entry((*result, p)).or_default();
                            changed |= merge_vec(e, &vals);
                        }
                    }
                    AirInst::Select {
                        result,
                        ty,
                        true_val,
                        false_val,
                        ..
                    } if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) => {
                        let entries: Vec<(Vec<u32>, Vec<ValueId>)> = [*true_val, *false_val]
                            .into_iter()
                            .flat_map(|src_v| {
                                agg_fields
                                    .iter()
                                    .filter(move |((v, _), _)| *v == src_v)
                                    .map(|((_, p), vals)| (p.clone(), vals.clone()))
                            })
                            .collect();
                        for (p, vals) in entries {
                            let e = agg_fields.entry((*result, p)).or_default();
                            changed |= merge_vec(e, &vals);
                        }
                    }
                    AirInst::Freeze { result, ty, val }
                        if !matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) =>
                    {
                        let entries: Vec<(Vec<u32>, Vec<ValueId>)> = agg_fields
                            .iter()
                            .filter(|((v, _), _)| *v == *val)
                            .map(|((_, p), vals)| (p.clone(), vals.clone()))
                            .collect();
                        for (p, vals) in entries {
                            let e = agg_fields.entry((*result, p)).or_default();
                            changed |= merge_vec(e, &vals);
                        }
                    }
                    AirInst::Store { ptr, val, .. } => {
                        if let Ok(v) = air.resolve_value(func, *val) {
                            if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                                for root in walk_to_roots(*ptr, parent) {
                                    let e = alloca_parents.entry(root).or_default();
                                    changed |= merge_vec(e, &[*val]);
                                }
                            } else {
                                let stored_ptrs: Vec<ValueId> = agg_fields
                                    .iter()
                                    .filter(|((vid, _), _)| *vid == *val)
                                    .flat_map(|(_, vals)| vals.iter().copied())
                                    .collect();
                                if !stored_ptrs.is_empty() {
                                    for root in walk_to_roots(*ptr, parent) {
                                        let e = alloca_parents.entry(root).or_default();
                                        changed |= merge_vec(e, &stored_ptrs);
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Load {
                        result, ty, ptr, ..
                    } => {
                        if matches!(air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                            for root in walk_to_roots(*ptr, parent) {
                                if let Some(vals) = alloca_parents.get(&root) {
                                    let e = parent.entry(*result).or_default();
                                    changed |= merge_vec(e, vals);
                                }
                            }
                        } else if ptr_cache.type_contains_pointer(*ty, 0) {
                            let mut paths = Vec::new();
                            let mut visiting = Vec::new();
                            if !collect_agg_ptr_paths_cached(
                                air,
                                *ty,
                                &mut Vec::new(),
                                0,
                                &mut paths,
                                &mut ptr_cache,
                                &mut visiting,
                            ) {
                                complete = false;
                            }
                            if !paths.is_empty() {
                                for root in walk_to_roots(*ptr, parent) {
                                    if let Some(vals) = alloca_parents.get(&root) {
                                        for path in &paths {
                                            let e = agg_fields
                                                .entry((*result, path.clone()))
                                                .or_default();
                                            changed |= merge_vec(e, vals);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    AirInst::Call { callee, args, .. } if args.len() >= 2 => {
                        if let Ok(AirValue {
                            kind: AirValueKind::Function(ci),
                            ..
                        }) = air.resolve_value(func, *callee)
                        {
                            let cname = air.functions[*ci].name.as_str();
                            if cname.starts_with("llvm.memcpy.")
                                || cname.starts_with("llvm.memmove.")
                            {
                                let mut src_vals = Vec::new();
                                for src_root in walk_to_roots(args[1], parent) {
                                    if let Some(vals) = alloca_parents.get(&src_root) {
                                        merge_vec(&mut src_vals, vals);
                                    }
                                }
                                if !src_vals.is_empty() {
                                    for dst_root in walk_to_roots(args[0], parent) {
                                        let e = alloca_parents.entry(dst_root).or_default();
                                        changed |= merge_vec(e, &src_vals);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            return complete;
        }
    }
    false
}

/// Returns true when `<len x elem>` is a sub-word vector whose total byte size is a non-zero
/// multiple of 4 bytes and is lowered via coalesced 32-bit word packing/unpacking when
/// 4-byte aligned (`<4k x i8>`, `<2k x i16>`, `<2k x half>`, `<2k x bfloat>`).
pub fn is_coalesced_subword_vector(air: &AirModule, elem: TypeId, len: u32) -> bool {
    if len == 0 || (len as usize) > MAX_UNROLLED_AGG_ELEMS {
        return false;
    }
    match air.get_type(elem) {
        Ok(AirType::Int(8)) => (len & 3) == 0,
        Ok(AirType::Int(16) | AirType::Half | AirType::BFloat) => (len & 1) == 0,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeSubwordFact {
    NoSubword(u32),
    HasSubword,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubwordWalkOutcome {
    NoSubword(u32),
    HasSubword,
    Truncated,
}

#[derive(Debug)]
struct TypeSubwordCache<'a> {
    air: &'a AirModule,
    facts: HashMap<(TypeId, bool), TypeSubwordFact>,
    layouts: AirTypeLayoutCache<'a>,
}

impl<'a> TypeSubwordCache<'a> {
    fn new(air: &'a AirModule) -> Self {
        Self {
            air,
            facts: HashMap::new(),
            layouts: AirTypeLayoutCache::new(air),
        }
    }

    fn type_has_subword_stores(&mut self, ty_id: TypeId, ptr_aligned4: bool, depth: u32) -> bool {
        let mut visiting = Vec::new();
        let mut visited_steps = 0usize;
        !matches!(
            self.walk(ty_id, ptr_aligned4, depth, &mut visiting, &mut visited_steps),
            SubwordWalkOutcome::NoSubword(_)
        )
    }

    fn walk(
        &mut self,
        ty_id: TypeId,
        ptr_aligned4: bool,
        depth: u32,
        visiting: &mut Vec<TypeId>,
        visited_steps: &mut usize,
    ) -> SubwordWalkOutcome {
        if depth > MAX_RECURSION_DEPTH || *visited_steps >= MAX_TYPE_WALK_NODES {
            return SubwordWalkOutcome::Truncated;
        }
        *visited_steps += 1;
        if let Some(&fact) = self.facts.get(&(ty_id, ptr_aligned4)) {
            return match fact {
                TypeSubwordFact::HasSubword => SubwordWalkOutcome::HasSubword,
                TypeSubwordFact::NoSubword(h) => {
                    if depth.saturating_add(h) > MAX_RECURSION_DEPTH {
                        SubwordWalkOutcome::Truncated
                    } else {
                        SubwordWalkOutcome::NoSubword(h)
                    }
                }
            };
        }
        if visiting.contains(&ty_id) {
            return SubwordWalkOutcome::Truncated;
        }
        visiting.push(ty_id);
        let outcome = match self.air.get_type(ty_id) {
            Ok(AirType::Int(bits)) => {
                if *bits <= 16 {
                    SubwordWalkOutcome::HasSubword
                } else {
                    SubwordWalkOutcome::NoSubword(0)
                }
            }
            Ok(AirType::Half | AirType::BFloat) => SubwordWalkOutcome::HasSubword,
            Ok(AirType::Vector { elem, len }) => {
                if ptr_aligned4 && is_coalesced_subword_vector(self.air, *elem, *len) {
                    SubwordWalkOutcome::NoSubword(0)
                } else {
                    match self.walk(*elem, false, depth + 1, visiting, visited_steps) {
                        SubwordWalkOutcome::NoSubword(eh) => {
                            SubwordWalkOutcome::NoSubword(eh.saturating_add(1))
                        }
                        other => other,
                    }
                }
            }
            Ok(AirType::Array { elem, len }) => {
                if *len == 0 {
                    SubwordWalkOutcome::NoSubword(0)
                } else {
                    let elem = *elem;
                    let elem_layout = self.layouts.type_layout_budgeted(
                        elem,
                        0,
                        visited_steps,
                        MAX_TYPE_WALK_NODES,
                    );
                    if *visited_steps >= MAX_TYPE_WALK_NODES {
                        SubwordWalkOutcome::Truncated
                    } else {
                        let elem_aligned4 =
                            ptr_aligned4 && elem_layout.is_ok_and(|(es, _)| (es & 3) == 0);
                        match self.walk(elem, elem_aligned4, depth + 1, visiting, visited_steps) {
                            SubwordWalkOutcome::NoSubword(eh) => {
                                SubwordWalkOutcome::NoSubword(eh.saturating_add(1))
                            }
                            other => other,
                        }
                    }
                }
            }
            Ok(AirType::Struct { packed, .. }) => {
                if *packed {
                    SubwordWalkOutcome::HasSubword
                } else if let Ok(offsets) = self.layouts.struct_field_offsets_budgeted(
                    ty_id,
                    visited_steps,
                    MAX_TYPE_WALK_NODES,
                ) {
                    let mut max_h = 0u32;
                    let mut res = SubwordWalkOutcome::NoSubword(0);
                    for (foff, fty) in offsets {
                        match self.walk(
                            fty,
                            ptr_aligned4 && (foff & 3) == 0,
                            depth + 1,
                            visiting,
                            visited_steps,
                        ) {
                            SubwordWalkOutcome::NoSubword(fh) => {
                                max_h = max_h.max(fh.saturating_add(1));
                            }
                            SubwordWalkOutcome::HasSubword => {
                                res = SubwordWalkOutcome::HasSubword;
                                break;
                            }
                            SubwordWalkOutcome::Truncated => {
                                res = SubwordWalkOutcome::Truncated;
                                break;
                            }
                        }
                    }
                    match res {
                        SubwordWalkOutcome::NoSubword(_) => SubwordWalkOutcome::NoSubword(max_h),
                        other => other,
                    }
                } else {
                    SubwordWalkOutcome::Truncated
                }
            }
            _ => SubwordWalkOutcome::NoSubword(0),
        };
        visiting.pop();
        match outcome {
            SubwordWalkOutcome::NoSubword(h) => {
                self.facts
                    .insert((ty_id, ptr_aligned4), TypeSubwordFact::NoSubword(h));
            }
            SubwordWalkOutcome::HasSubword => {
                self.facts
                    .insert((ty_id, ptr_aligned4), TypeSubwordFact::HasSubword);
            }
            SubwordWalkOutcome::Truncated => {}
        }
        outcome
    }
}

/// Returns true when storing a value of type `ty_id` may require sub-word (< 32-bit)
/// read-modify-write masking at the given 4-byte alignment state.
pub fn type_has_subword_stores(
    air: &AirModule,
    ty_id: TypeId,
    ptr_aligned4: bool,
    depth: u32,
) -> bool {
    let mut cache = TypeSubwordCache::new(air);
    cache.type_has_subword_stores(ty_id, ptr_aligned4, depth)
}

/// Pre-scan which root pointer `ValueId`s (args / globals) receive accesses, stores, or atomics,
/// and whether every write's destination pointer provenance resolves to known roots.
pub fn prescan_memory_usage(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
    ptr_align4: &BTreeSet<ValueId>,
    ptr_misaligned4: &BTreeSet<ValueId>,
) -> MemoryUsagePrescan {
    let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut known_roots: BTreeSet<ValueId> = BTreeSet::new();
    for i in 0..func.param_tys.len() {
        known_roots.insert(func.arg_value_base + i);
    }
    for gv in &air.globals {
        known_roots.insert(gv.value_id);
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Alloca { result, .. } => {
                    known_roots.insert(*result);
                }
                AirInst::Gep { result, base, .. } => {
                    parent.entry(*result).or_default().push(*base);
                }
                AirInst::Cast {
                    result,
                    op: CastOp::BitCast | CastOp::AddrSpaceCast,
                    operand,
                    ..
                } => {
                    parent.entry(*result).or_default().push(*operand);
                }
                AirInst::Freeze { result, val, .. } => {
                    parent.entry(*result).or_default().push(*val);
                }
                AirInst::Phi {
                    result, incoming, ..
                } => {
                    let e = parent.entry(*result).or_default();
                    for &(v, _) in incoming {
                        e.push(v);
                    }
                }
                AirInst::Select {
                    result,
                    true_val,
                    false_val,
                    ..
                } => {
                    let e = parent.entry(*result).or_default();
                    e.push(*true_val);
                    e.push(*false_val);
                }
                _ => {}
            }
        }
    }
    for (vid, v) in air.module_values.iter().enumerate() {
        match &v.kind {
            AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                parent.entry(vid).or_default().push(*base);
            }
            AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                parent.entry(vid).or_default().push(*val);
            }
            _ => {}
        }
    }
    let mod_val_count = air.module_values.len();
    for (li, v) in func.local_values.iter().enumerate() {
        let vid = mod_val_count + li;
        match &v.kind {
            AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                parent.entry(vid).or_default().push(*base);
            }
            AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                parent.entry(vid).or_default().push(*val);
            }
            _ => {}
        }
    }

    let propagation_complete = propagate_agg_and_alloca_ptr_parents(air, func, &mut parent);

    let find_roots = |start: ValueId| -> Vec<ValueId> {
        let mut roots = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(ps) = parent.get(&v) {
                for &p in ps {
                    stack.push(p);
                }
            } else {
                roots.push(v);
            }
        }
        roots
    };

    let is_known_or_null_root = |r: ValueId| -> bool {
        known_roots.contains(&r)
            || matches!(
                air.resolve_value(func, r),
                Ok(AirValue {
                    kind: AirValueKind::Const(
                        AirConst::Null | AirConst::Undef | AirConst::Poison
                    ),
                    ..
                })
            )
    };

    let mut subword_cache = TypeSubwordCache::new(air);
    let mut usage = MemoryUsagePrescan {
        accessed: BTreeSet::new(),
        written: BTreeSet::new(),
        atomic: BTreeSet::new(),
        has_unknown_write_provenance: !propagation_complete,
        has_unknown_atomic_provenance: false,
    };
    let record_write = |usage: &mut MemoryUsagePrescan, dst_ptr: ValueId, is_atomic_write: bool| {
        let roots = find_roots(dst_ptr);
        let has_unknown = roots.is_empty() || roots.iter().any(|&r| !is_known_or_null_root(r));
        if has_unknown {
            usage.has_unknown_write_provenance = true;
        }
        if is_atomic_write && (has_unknown || !propagation_complete) {
            usage.has_unknown_atomic_provenance = true;
        }
        for r in roots {
            usage.accessed.insert(r);
            usage.written.insert(r);
            if is_atomic_write {
                usage.atomic.insert(r);
            }
        }
    };

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Load { ptr, .. } => {
                    for r in find_roots(*ptr) {
                        usage.accessed.insert(r);
                    }
                }
                AirInst::AtomicLoad { ptr, .. } => {
                    let roots = find_roots(*ptr);
                    if roots.is_empty() {
                        usage.has_unknown_atomic_provenance = true;
                    }
                    for r in roots {
                        usage.accessed.insert(r);
                        usage.atomic.insert(r);
                    }
                }
                AirInst::Store { ptr, val, align } => {
                    let aligned4 = is_ptr_word_aligned(ptr_align4, ptr_misaligned4, *ptr, *align);
                    let subword = ptr_misaligned4.contains(ptr)
                        || air
                            .resolve_value(func, *val)
                            .ok()
                            .map(|v| subword_cache.type_has_subword_stores(v.ty, aligned4, 0))
                            .unwrap_or(false);
                    record_write(&mut usage, *ptr, subword);
                }
                AirInst::AtomicStore { ptr, .. } | AirInst::AtomicRmw { ptr, .. } => {
                    record_write(&mut usage, *ptr, true);
                }
                AirInst::Call { callee, args, .. } => {
                    for &a in args {
                        for r in find_roots(a) {
                            usage.accessed.insert(r);
                        }
                    }
                    match air.resolve_value(func, *callee) {
                        Ok(AirValue {
                            kind: AirValueKind::Function(ci),
                            ..
                        }) if helpers.contains_key(ci) => {
                            // Outlined helpers are verified read-only on `addr_space 1..=3`
                            // pointer params by `helper_pointer_params_are_safe` in `inline.rs`.
                        }
                        Ok(AirValue {
                            kind: AirValueKind::Function(ci),
                            ..
                        }) if !air.functions[*ci].is_proto
                            && !air.functions[*ci].blocks.is_empty() =>
                        {
                            usage.has_unknown_write_provenance = true;
                            usage.has_unknown_atomic_provenance = true;
                        }
                        _ => {
                            if let Some(cname) = callee_name(air, func, *callee) {
                                if cname.starts_with("air.atomic.") && !args.is_empty() {
                                    record_write(&mut usage, args[0], true);
                                    if cname.contains(".cmpxchg.") && args.len() >= 2 {
                                        record_write(&mut usage, args[1], false);
                                    }
                                } else if (cname.starts_with("llvm.memset")
                                    || cname.starts_with("llvm.memcpy")
                                    || cname.starts_with("llvm.memmove"))
                                    && !args.is_empty()
                                {
                                    let aligned_word_memop = ptr_align4.contains(&args[0])
                                        && args
                                            .get(2)
                                            .and_then(|&l| const_u32(air, func, l))
                                            .is_some_and(|len| (len & 3) == 0);
                                    record_write(&mut usage, args[0], !aligned_word_memop);
                                } else if cname.starts_with("air.simdgroup_matrix_8x8_store")
                                    && args.len() >= 2
                                {
                                    let subword = air
                                        .resolve_value(func, args[0])
                                        .ok()
                                        .and_then(|v| simdgroup_mat_elem_type(air, v.ty).ok())
                                        .map(|(elem_ty, _)| {
                                            subword_cache.type_has_subword_stores(elem_ty, false, 0)
                                        })
                                        .unwrap_or(false);
                                    record_write(&mut usage, args[1], subword);
                                }
                            } else {
                                usage.has_unknown_write_provenance = true;
                                usage.has_unknown_atomic_provenance = true;
                            }
                        }
                    }
                }
                AirInst::Cast {
                    op: CastOp::PtrToInt,
                    operand,
                    ..
                } => {
                    for r in find_roots(*operand) {
                        usage.accessed.insert(r);
                    }
                }
                _ => {}
            }
        }
    }
    usage
}

/// Identify read-only Metal `constant` (`addr_space == 2`) buffer parameters eligible for
/// opt-in `AddressSpace::Immediate` / `PushConstant` promotion (`<= min(max_immediate_bytes, 256)`
/// bytes, statically known in-bounds constant byte offsets, and no pointer escape).
#[allow(clippy::too_many_arguments)]
pub fn analyze_immediate_candidates(
    air: &AirModule,
    func: &AirFunction,
    entry_meta: &ShaderEntryMeta,
    fc_map: &BTreeMap<ValueId, FuncConstMeta>,
    function_constants: &BTreeMap<u32, FunctionConstantValue>,
    emit_overrides_for_unspecified: bool,
    max_immediate_bytes: u32,
    mem_usage: &MemoryUsagePrescan,
) -> HashMap<ValueId, u32> {
    let accessed_roots = &mem_usage.accessed;
    let written_roots = &mem_usage.written;
    let atomic_roots = &mem_usage.atomic;
    if max_immediate_bytes == 0 {
        return HashMap::new();
    }
    let max_bytes = max_immediate_bytes.min(MAX_IMMEDIATE_BYTES);
    let mut candidates: HashMap<ValueId, u32> = HashMap::new();

    for (i, arg_kind) in entry_meta.args.iter().enumerate() {
        let ShaderArgKind::Buffer(meta) = arg_kind else {
            continue;
        };
        let arg_val_id = func.arg_value_base + i;
        if meta.addr_space != 2
            || !accessed_roots.contains(&arg_val_id)
            || written_roots.contains(&arg_val_id)
            || atomic_roots.contains(&arg_val_id)
            || meta.is_writable
        {
            continue;
        }
        if let Some(pred_gv) = meta.fc_predicate_global {
            if is_fc_predicate_statically_false(
                fc_map,
                function_constants,
                emit_overrides_for_unspecified,
                pred_gv,
            ) {
                continue;
            }
        }
        let raw_bytes = meta.buffer_size.filter(|&s| s > 0).or_else(|| {
            let param_ty = *func.param_tys.get(i)?;
            match air.get_type(param_ty) {
                Ok(AirType::Pointer {
                    pointee: Some(pty), ..
                }) => air.type_layout(*pty, 0).ok().map(|(sz, _)| sz).filter(|&s| s > 0),
                _ => None,
            }
        });
        let Some(raw_bytes) = raw_bytes else {
            continue;
        };
        let Some(aligned_bytes) = raw_bytes.checked_add(3).map(|s| (s / 4) * 4) else {
            continue;
        };
        if aligned_bytes == 0 || aligned_bytes > max_bytes {
            continue;
        }
        candidates.insert(arg_val_id, aligned_bytes);
    }

    if candidates.is_empty() {
        return candidates;
    }

    let mut ptr_const_off: HashMap<ValueId, (ValueId, u32)> = candidates
        .keys()
        .map(|&root| (root, (root, 0u32)))
        .collect();
    let mut disqualified: BTreeSet<ValueId> = BTreeSet::new();

    for _pass in 0..16 {
        let mut changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep {
                        result,
                        source_elem_ty,
                        base,
                        indices,
                        ..
                    } => {
                        if let Some(&(root, base_off)) = ptr_const_off.get(base) {
                            if disqualified.contains(&root) {
                                continue;
                            }
                            let limit = candidates[&root];
                            let valid_off = try_const_gep_byte_offset(
                                air,
                                func,
                                *base,
                                *source_elem_ty,
                                indices,
                            )
                            .and_then(|d| u32::try_from(d).ok())
                            .and_then(|d| base_off.checked_add(d))
                            .filter(|&off| off <= limit);
                            if let Some(new_off) = valid_off {
                                if ptr_const_off.insert(*result, (root, new_off))
                                    != Some((root, new_off))
                                {
                                    changed = true;
                                }
                            } else {
                                disqualified.insert(root);
                            }
                        }
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        if let Some(&(root, off)) = ptr_const_off.get(operand) {
                            if !disqualified.contains(&root)
                                && ptr_const_off.insert(*result, (root, off)) != Some((root, off))
                            {
                                changed = true;
                            }
                        }
                    }
                    AirInst::Cast { operand, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(operand) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::Load { ty, ptr, .. } => {
                        if let Some(&(root, off)) = ptr_const_off.get(ptr) {
                            if disqualified.contains(&root) {
                                continue;
                            }
                            let limit = candidates[&root];
                            let in_bounds = air
                                .type_layout(*ty, 0)
                                .ok()
                                .and_then(|(sz, _)| off.checked_add(sz.max(1)))
                                .and_then(|end| end.checked_add(3))
                                .map(|end| (end / 4) * 4 <= limit)
                                .unwrap_or(false);
                            if !in_bounds {
                                disqualified.insert(root);
                            }
                        }
                    }
                    AirInst::Store { ptr, val, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                            disqualified.insert(root);
                        }
                        if let Some(&(root, _)) = ptr_const_off.get(val) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::AtomicLoad { ptr, .. }
                    | AirInst::AtomicStore { ptr, .. }
                    | AirInst::AtomicRmw { ptr, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(ptr) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::Phi { incoming, .. } => {
                        for &(v, _) in incoming {
                            if let Some(&(root, _)) = ptr_const_off.get(&v) {
                                disqualified.insert(root);
                            }
                        }
                    }
                    AirInst::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        if let Some(&(root, _)) = ptr_const_off.get(true_val) {
                            disqualified.insert(root);
                        }
                        if let Some(&(root, _)) = ptr_const_off.get(false_val) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::Call { args, .. } => {
                        for &a in args {
                            if let Some(&(root, _)) = ptr_const_off.get(&a) {
                                disqualified.insert(root);
                            }
                        }
                    }
                    AirInst::Cmp { lhs, rhs, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(lhs) {
                            disqualified.insert(root);
                        }
                        if let Some(&(root, _)) = ptr_const_off.get(rhs) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::Ret { val: Some(v) } => {
                        if let Some(&(root, _)) = ptr_const_off.get(v) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::Freeze { val, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(val) {
                            disqualified.insert(root);
                        }
                    }
                    AirInst::InsertValue { elem, .. } | AirInst::InsertElement { elem, .. } => {
                        if let Some(&(root, _)) = ptr_const_off.get(elem) {
                            disqualified.insert(root);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    for root in disqualified {
        candidates.remove(&root);
    }
    candidates
}

/// Classify entry storage buffers eligible for coalesced aligned `vec4<u32>` / `vec2<u32>`
/// or native `f16` storage views instead of generic byte-addressable `array<u32>`.
#[allow(clippy::too_many_arguments)]
pub fn analyze_storage_elem_kinds(
    air: &AirModule,
    func: &AirFunction,
    val_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    entry_meta: &ShaderEntryMeta,
    fc_map: &BTreeMap<ValueId, FuncConstMeta>,
    function_constants: &BTreeMap<u32, FunctionConstantValue>,
    emit_overrides_for_unspecified: bool,
    allow_f16_storage: bool,
    is_helper_fn: bool,
    param_hints: &HashMap<ValueId, ParamAlignHint>,
    immediate_candidates: &HashMap<ValueId, u32>,
    mem_usage: &MemoryUsagePrescan,
) -> HashMap<ValueId, StorageElemKind> {
    if is_helper_fn
        || mem_usage.has_unknown_write_provenance
        || mem_usage.has_unknown_atomic_provenance
    {
        return HashMap::new();
    }

    #[derive(Clone, Copy)]
    struct CandidateState {
        has_access: bool,
        can_vec4: bool,
        can_vec2: bool,
        can_f16: bool,
        disqualified: bool,
    }

    let mut candidates: HashMap<ValueId, CandidateState> = HashMap::new();
    for (i, arg_kind) in entry_meta.args.iter().enumerate() {
        let ShaderArgKind::Buffer(meta) = arg_kind else {
            continue;
        };
        let arg_val_id = func.arg_value_base + i;
        if meta.addr_space == 3
            || !mem_usage.accessed.contains(&arg_val_id)
            || immediate_candidates.contains_key(&arg_val_id)
        {
            continue;
        }
        if let Some(pred_gv) = meta.fc_predicate_global {
            if is_fc_predicate_statically_false(
                fc_map,
                function_constants,
                emit_overrides_for_unspecified,
                pred_gv,
            ) {
                continue;
            }
        }
        candidates.insert(
            arg_val_id,
            CandidateState {
                has_access: false,
                can_vec4: true,
                can_vec2: true,
                can_f16: allow_f16_storage,
                disqualified: false,
            },
        );
    }
    if candidates.is_empty() {
        return HashMap::new();
    }

    let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Gep { result, base, .. } => {
                    parent.entry(*result).or_default().push(*base);
                }
                AirInst::Cast {
                    result,
                    op: CastOp::BitCast | CastOp::AddrSpaceCast,
                    operand,
                    ..
                } => {
                    parent.entry(*result).or_default().push(*operand);
                }
                AirInst::Freeze { result, val, .. } => {
                    parent.entry(*result).or_default().push(*val);
                }
                AirInst::Phi {
                    result, incoming, ..
                } => {
                    let e = parent.entry(*result).or_default();
                    for &(v, _) in incoming {
                        e.push(v);
                    }
                }
                AirInst::Select {
                    result,
                    true_val,
                    false_val,
                    ..
                } => {
                    let e = parent.entry(*result).or_default();
                    e.push(*true_val);
                    e.push(*false_val);
                }
                _ => {}
            }
        }
    }
    let mod_val_count = air.module_values.len();
    for (vid, v) in air.module_values.iter().enumerate().chain(
        func.local_values
            .iter()
            .enumerate()
            .map(|(li, v)| (mod_val_count + li, v)),
    ) {
        match &v.kind {
            AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                parent.entry(vid).or_default().push(*base);
            }
            AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                parent.entry(vid).or_default().push(*val);
            }
            _ => {}
        }
    }

    let find_roots = |start: ValueId| -> Vec<ValueId> {
        let mut roots = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(ps) = parent.get(&v) {
                for &p in ps {
                    stack.push(p);
                }
            } else {
                roots.push(v);
            }
        }
        roots
    };

    let (align16, _) =
        compute_ptr_align_mod(air, func, val_def_inst, is_helper_fn, param_hints, 16);
    let (align8, _) =
        compute_ptr_align_mod(air, func, val_def_inst, is_helper_fn, param_hints, 8);
    let (align2, _) = if allow_f16_storage {
        compute_ptr_align_mod(air, func, val_def_inst, is_helper_fn, param_hints, 2)
    } else {
        (BTreeSet::new(), BTreeSet::new())
    };

    let disqualify_roots = |cands: &mut HashMap<ValueId, CandidateState>, vid: ValueId| {
        for r in find_roots(vid) {
            if let Some(st) = cands.get_mut(&r) {
                st.disqualified = true;
            }
        }
    };

    let check_access =
        |cands: &mut HashMap<ValueId, CandidateState>, ptr: ValueId, ty_id: TypeId| {
            let roots = find_roots(ptr);
            if roots.len() != 1 {
                for r in roots {
                    if let Some(st) = cands.get_mut(&r) {
                        st.disqualified = true;
                    }
                }
                return;
            }
            let Some(st) = cands.get_mut(&roots[0]) else {
                return;
            };
            if st.disqualified {
                return;
            }
            st.has_access = true;
            let ty = match air.get_type(ty_id) {
                Ok(t) => t,
                Err(_) => {
                    st.disqualified = true;
                    return;
                }
            };
            let is_a16 = align16.contains(&ptr);
            let is_a8 = align8.contains(&ptr);
            let is_a2 = align2.contains(&ptr);

            let ok_vec4 = is_a16
                && matches!(
                    ty,
                    AirType::Vector { elem, len: 4 }
                        if matches!(air.get_type(*elem), Ok(AirType::Float | AirType::Int(32)))
                );
            let ok_vec2 = is_a8
                && match ty {
                    AirType::Vector { elem, len: 2 } => {
                        matches!(air.get_type(*elem), Ok(AirType::Float | AirType::Int(32)))
                    }
                    AirType::Vector { elem, len: 4 } => {
                        matches!(air.get_type(*elem), Ok(AirType::Half))
                    }
                    _ => false,
                };
            let ok_f16 = allow_f16_storage
                && is_a2
                && match ty {
                    AirType::Half => true,
                    AirType::Vector { elem, len } => {
                        matches!(*len, 2..=4 | 8)
                            && matches!(air.get_type(*elem), Ok(AirType::Half))
                    }
                    _ => false,
                };

            st.can_vec4 &= ok_vec4;
            st.can_vec2 &= ok_vec2;
            st.can_f16 &= ok_f16;
            if !st.can_vec4 && !st.can_vec2 && !st.can_f16 {
                st.disqualified = true;
            }
        };

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                AirInst::Load { ty, ptr, .. } => {
                    check_access(&mut candidates, *ptr, *ty);
                }
                AirInst::Store { ptr, val, .. } => {
                    if let Ok(v) = air.resolve_value(func, *val) {
                        if matches!(air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                            disqualify_roots(&mut candidates, *val);
                        }
                        check_access(&mut candidates, *ptr, v.ty);
                    } else {
                        disqualify_roots(&mut candidates, *ptr);
                    }
                }
                AirInst::AtomicLoad { ptr, .. }
                | AirInst::AtomicStore { ptr, .. }
                | AirInst::AtomicRmw { ptr, .. } => {
                    disqualify_roots(&mut candidates, *ptr);
                }
                AirInst::Call { args, .. } => {
                    for &a in args {
                        disqualify_roots(&mut candidates, a);
                    }
                }
                AirInst::Cast {
                    op: CastOp::PtrToInt,
                    operand,
                    ..
                } => {
                    disqualify_roots(&mut candidates, *operand);
                }
                AirInst::InsertValue { elem, .. } | AirInst::InsertElement { elem, .. } => {
                    disqualify_roots(&mut candidates, *elem);
                }
                AirInst::Phi { incoming, .. } => {
                    let mut distinct = BTreeSet::new();
                    for &(v, _) in incoming {
                        for r in find_roots(v) {
                            distinct.insert(r);
                        }
                    }
                    if distinct.len() > 1 {
                        for r in distinct {
                            if let Some(st) = candidates.get_mut(&r) {
                                st.disqualified = true;
                            }
                        }
                    }
                }
                AirInst::Select {
                    true_val,
                    false_val,
                    ..
                } => {
                    let mut distinct = BTreeSet::new();
                    for r in find_roots(*true_val)
                        .into_iter()
                        .chain(find_roots(*false_val))
                    {
                        distinct.insert(r);
                    }
                    if distinct.len() > 1 {
                        for r in distinct {
                            if let Some(st) = candidates.get_mut(&r) {
                                st.disqualified = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut result = HashMap::new();
    for (root, st) in candidates {
        if st.disqualified || !st.has_access {
            continue;
        }
        if st.can_vec4 {
            result.insert(root, StorageElemKind::Vec4U32);
        } else if st.can_vec2 {
            result.insert(root, StorageElemKind::Vec2U32);
        } else if st.can_f16 {
            result.insert(root, StorageElemKind::F16);
        }
    }
    result
}
