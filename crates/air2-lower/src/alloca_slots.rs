// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend-agnostic alloca pointer-slot tracking, overlapping byte-range clobbering,
//! and aggregate pointer field offset helpers.

use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;

use air2_core::air_ir::{AirModule, AirType, TypeId};
use air2_core::error::AirError;

use crate::air_util::MAX_RECURSION_DEPTH;
use crate::lir::{ConstOffset, LocalId, PtrBase};
use crate::prescan::{type_contains_pointer_cached, TypeContainsPtrCache};

/// Backend-agnostic interface over a pointer base type used by shared provenance analysis.
pub trait PtrBaseOps: Copy + Eq + Hash + std::fmt::Debug {
    /// Local stack allocation handle type (`LocalId` in `air2-lower`,
    /// `naga::Handle<naga::LocalVariable>` in `air2-naga`).
    type Local: Copy + Eq + Hash;

    /// Canonical null pointer base.
    fn null_base() -> Self;

    /// Returns `Some(local)` if this base represents a function-local stack `alloca`.
    fn as_local(self) -> Option<Self::Local>;

    /// Returns `Some(multi_id)` if this base represents an interned multi-origin pointer set.
    fn as_multi(self) -> Option<u32>;

    /// Returns true if this base is the canonical null pointer base.
    fn is_null(self) -> bool;
}

/// Callback interface allowing shared pointer provenance passes to merge multi-origin
/// pointer bases and query local allocations contained inside a `Multi(id)` set.
pub trait PtrMergeOps<B: PtrBaseOps> {
    fn merge_bases(&mut self, a: B, b: B) -> Result<B, AirError>;
    fn multi_set_locals(&self, multi_id: u32) -> Vec<B::Local>;
}

impl PtrBaseOps for PtrBase {
    type Local = LocalId;

    fn null_base() -> Self {
        PtrBase::Null
    }

    fn as_local(self) -> Option<LocalId> {
        match self {
            PtrBase::Local { local } => Some(local),
            _ => None,
        }
    }

    fn as_multi(self) -> Option<u32> {
        match self {
            PtrBase::Multi(id) => Some(id),
            _ => None,
        }
    }

    fn is_null(self) -> bool {
        self == PtrBase::Null
    }
}

/// Returns true when two half-open byte ranges `[a_start, a_start + a_len)` and
/// `[b_start, b_start + b_len)` intersect.
pub fn ranges_overlap(a_start: u32, a_len: u32, b_start: u32, b_len: u32) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = (a_start as u64).saturating_add(a_len as u64);
    let b_end = (b_start as u64).saturating_add(b_len as u64);
    (a_start as u64) < b_end && (b_start as u64) < a_end
}

/// Returns true when an 8-byte pointer slot at `slot_off` overlaps any recorded clobbered range.
pub fn slot_overlaps_clobbered<L: Copy + Eq + Hash>(
    clobbered: &HashMap<L, BTreeSet<(u32, u32)>>,
    local: L,
    slot_off: u32,
) -> bool {
    clobbered.get(&local).is_some_and(|ranges| {
        ranges
            .iter()
            .any(|&(w_off, w_len)| ranges_overlap(slot_off, 8, w_off, w_len))
    })
}

/// Returns true when an 8-byte pointer slot at `slot_off` overlaps another pointer store slot.
pub fn slot_overlaps_other_ptr_write<L: Copy + Eq + Hash>(
    ptr_writes: &HashMap<L, BTreeSet<u32>>,
    local: L,
    slot_off: u32,
) -> bool {
    ptr_writes.get(&local).is_some_and(|offs| {
        offs.iter()
            .any(|&other| other != slot_off && ranges_overlap(slot_off, 8, other, 8))
    })
}

/// Record a pointer store at `(local, slot_off)` and invalidate any overlapping slot offsets.
pub fn record_ptr_slot_write<L: Copy + Eq + Hash>(
    ptr_writes: &mut HashMap<L, BTreeSet<u32>>,
    alloca_stored_ptr_off: &mut HashMap<(L, u32), ConstOffset>,
    local: L,
    slot_off: u32,
    changed: &mut bool,
) {
    if ptr_writes.entry(local).or_default().insert(slot_off) {
        *changed = true;
    }
    let affected: Vec<u32> = alloca_stored_ptr_off
        .keys()
        .filter_map(|&(loc, s_off)| {
            if loc == local && s_off != slot_off && ranges_overlap(s_off, 8, slot_off, 8) {
                Some(s_off)
            } else {
                None
            }
        })
        .collect();
    for s_off in affected {
        if alloca_stored_ptr_off.insert((local, s_off), ConstOffset::Dynamic)
            != Some(ConstOffset::Dynamic)
        {
            *changed = true;
        }
    }
}

/// Record a non-pointer byte-range write into `local` and mark overlapping pointer slots dynamic.
pub fn record_clobbered_range<L: Copy + Eq + Hash>(
    clobbered: &mut HashMap<L, BTreeSet<(u32, u32)>>,
    alloca_stored_ptr_off: &mut HashMap<(L, u32), ConstOffset>,
    local: L,
    w_off: u32,
    w_len: u32,
    changed: &mut bool,
) {
    if w_len == 0 {
        return;
    }
    clobbered.entry(local).or_default().insert((w_off, w_len));
    let affected: Vec<u32> = alloca_stored_ptr_off
        .keys()
        .filter_map(|&(loc, s_off)| {
            if loc == local && ranges_overlap(s_off, 8, w_off, w_len) {
                Some(s_off)
            } else {
                None
            }
        })
        .collect();
    for s_off in affected {
        if alloca_stored_ptr_off.insert((local, s_off), ConstOffset::Dynamic)
            != Some(ConstOffset::Dynamic)
        {
            *changed = true;
        }
    }
}

/// Merge a constant offset lattice value into an alloca pointer slot, degrading overlapping slots.
pub fn merge_alloca_slot_off<L: Copy + Eq + Hash>(
    alloca_stored_ptr_off: &mut HashMap<(L, u32), ConstOffset>,
    local: L,
    slot_off: u32,
    co: ConstOffset,
    changed: &mut bool,
) {
    let overlapping: Vec<u32> = alloca_stored_ptr_off
        .keys()
        .filter_map(|&(loc, other)| {
            if loc == local && other != slot_off && ranges_overlap(other, 8, slot_off, 8) {
                Some(other)
            } else {
                None
            }
        })
        .collect();
    let mut next_co = co;
    if !overlapping.is_empty() {
        next_co = ConstOffset::Dynamic;
        for other in overlapping {
            if alloca_stored_ptr_off.insert((local, other), ConstOffset::Dynamic)
                != Some(ConstOffset::Dynamic)
            {
                *changed = true;
            }
        }
    }
    let key = (local, slot_off);
    let prev = alloca_stored_ptr_off.get(&key).copied();
    let next = match prev {
        Some(p) => p.merge(next_co),
        None => next_co,
    };
    if prev != Some(next) {
        alloca_stored_ptr_off.insert(key, next);
        *changed = true;
    }
}

/// Merge a pointer base into `(local, opt_slot_off)` using `merger`.
pub fn merge_alloca_slot_base<B: PtrBaseOps, M: PtrMergeOps<B>>(
    alloca_stored_ptr_base: &mut HashMap<(B::Local, Option<u32>), B>,
    merger: &mut M,
    key: (B::Local, Option<u32>),
    base: B,
    changed: &mut bool,
) -> Result<(), AirError> {
    let prev = alloca_stored_ptr_base.get(&key).copied();
    let next = match prev {
        Some(p) => merger.merge_bases(p, base)?,
        None => base,
    };
    if prev != Some(next) {
        alloca_stored_ptr_base.insert(key, next);
        *changed = true;
    }
    Ok(())
}

/// Mark an alloca as having dynamic-offset pointer accesses (loads or stores), folding
/// all previously recorded constant-offset pointer bases on `local` into `(local, None)`.
pub fn mark_alloca_dyn_ptr_access<B: PtrBaseOps, M: PtrMergeOps<B>>(
    alloca_dyn_ptr_accesses: &mut BTreeSet<B::Local>,
    alloca_stored_ptr_base: &mut HashMap<(B::Local, Option<u32>), B>,
    merger: &mut M,
    local: B::Local,
) -> Result<bool, AirError>
where
    B::Local: Ord,
{
    if !alloca_dyn_ptr_accesses.insert(local) {
        return Ok(false);
    }
    let mut const_slots: Vec<(u32, B)> = alloca_stored_ptr_base
        .iter()
        .filter_map(|(&(loc, off), &b)| {
            if loc == local {
                off.map(|o| (o, b))
            } else {
                None
            }
        })
        .collect();
    const_slots.sort_by_key(|&(o, _)| o);
    let mut dummy = false;
    for (_, b) in const_slots {
        merge_alloca_slot_base(
            alloca_stored_ptr_base,
            merger,
            (local, None),
            b,
            &mut dummy,
        )?;
    }
    Ok(true)
}

/// Compute the byte offset of a nested struct/array field path inside `ty_id`.
pub fn agg_path_byte_offset(air: &AirModule, mut ty_id: TypeId, path: &[u32]) -> Option<u32> {
    let mut off = 0u32;
    for &idx in path {
        match air.get_type(ty_id).ok()? {
            AirType::Struct { .. } => {
                let (foff, fty) = air.struct_field_offset(ty_id, idx).ok()?;
                off = off.checked_add(foff)?;
                ty_id = fty;
            }
            AirType::Array { elem, len } => {
                if (idx as u64) >= *len {
                    return None;
                }
                let elem = *elem;
                let (es, _) = air.type_layout(elem, 0).ok()?;
                off = off.checked_add(idx.checked_mul(es)?)?;
                ty_id = elem;
            }
            _ => return None,
        }
    }
    Some(off)
}

const MAX_AGG_PTR_OFFSET_STEPS: usize = 4096;

#[allow(clippy::too_many_arguments)]
fn collect_agg_ptr_field_offsets_inner(
    air: &AirModule,
    ty_id: TypeId,
    prefix: &mut Vec<u32>,
    base_off: u32,
    depth: u32,
    out: &mut Vec<(Vec<u32>, u32)>,
    ptr_cache: &mut TypeContainsPtrCache,
    visiting: &mut Vec<TypeId>,
    visited_steps: &mut usize,
) {
    if depth > MAX_RECURSION_DEPTH
        || out.len() >= 64
        || *visited_steps >= MAX_AGG_PTR_OFFSET_STEPS
        || visiting.contains(&ty_id)
    {
        return;
    }
    *visited_steps += 1;
    if !type_contains_pointer_cached(air, ty_id, 0, ptr_cache) {
        return;
    }
    match air.get_type(ty_id) {
        Ok(AirType::Pointer { .. }) => {
            out.push((prefix.clone(), base_off));
        }
        Ok(AirType::Struct { .. }) => {
            if let Ok(offsets) = air.struct_field_offsets(ty_id) {
                visiting.push(ty_id);
                for (i, (foff, fty)) in offsets.into_iter().enumerate() {
                    if out.len() >= 64 || *visited_steps >= MAX_AGG_PTR_OFFSET_STEPS {
                        break;
                    }
                    if !type_contains_pointer_cached(air, fty, 0, ptr_cache) {
                        continue;
                    }
                    if let Some(next_off) = base_off.checked_add(foff) {
                        prefix.push(i as u32);
                        collect_agg_ptr_field_offsets_inner(
                            air,
                            fty,
                            prefix,
                            next_off,
                            depth + 1,
                            out,
                            ptr_cache,
                            visiting,
                            visited_steps,
                        );
                        prefix.pop();
                    }
                }
                visiting.pop();
            }
        }
        Ok(AirType::Array { elem, len }) if *len <= 16 => {
            let elem = *elem;
            let len = *len as u32;
            if len == 0 || !type_contains_pointer_cached(air, elem, 0, ptr_cache) {
                return;
            }
            if let Ok((es, _)) = air.type_layout(elem, 0) {
                visiting.push(ty_id);
                for i in 0..len {
                    if out.len() >= 64 || *visited_steps >= MAX_AGG_PTR_OFFSET_STEPS {
                        break;
                    }
                    if let Some(delta) = i.checked_mul(es) {
                        if let Some(next_off) = base_off.checked_add(delta) {
                            prefix.push(i);
                            collect_agg_ptr_field_offsets_inner(
                                air,
                                elem,
                                prefix,
                                next_off,
                                depth + 1,
                                out,
                                ptr_cache,
                                visiting,
                                visited_steps,
                            );
                            prefix.pop();
                        }
                    }
                }
                visiting.pop();
            }
        }
        _ => {}
    }
}

/// Enumerate every pointer field path and byte offset inside aggregate type `ty_id`.
pub fn collect_agg_ptr_field_offsets(
    air: &AirModule,
    ty_id: TypeId,
    prefix: &mut Vec<u32>,
    base_off: u32,
    depth: u32,
    out: &mut Vec<(Vec<u32>, u32)>,
) {
    let mut ptr_cache = TypeContainsPtrCache::default();
    let mut visiting = Vec::new();
    let mut visited_steps = 0usize;
    collect_agg_ptr_field_offsets_inner(
        air,
        ty_id,
        prefix,
        base_off,
        depth,
        out,
        &mut ptr_cache,
        &mut visiting,
        &mut visited_steps,
    );
}
