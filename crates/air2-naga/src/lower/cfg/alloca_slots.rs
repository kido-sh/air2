// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Alloca pointer-slot tracking, overlapping byte-range clobbering, and aggregate pointer offsets.

use std::collections::{BTreeSet, HashMap};

use air2_core::air_ir::{AirConst, AirType, AirValueKind, TypeId, ValueId};
use air2_core::error::AirError;

use crate::lower::{ConstOffset, LowerCtx, PtrBase, MAX_RECURSION_DEPTH};

impl<'a> LowerCtx<'a> {
    pub(super) fn merge_ptr_base_into(
        &mut self,
        vid: ValueId,
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let prev = self.ptr_bases.get(&vid).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.ptr_bases.insert(vid, next);
            *changed = true;
        }
        Ok(())
    }

    pub(super) fn merge_agg_ptr_base_into(
        &mut self,
        vid: ValueId,
        path: Vec<u32>,
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let key = (vid, path);
        let prev = self.agg_ptr_bases.get(&key).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.agg_ptr_bases.insert(key, next);
            *changed = true;
        }
        Ok(())
    }

    pub(super) fn static_const_off(
        &self,
        const_gep_off: &HashMap<ValueId, ConstOffset>,
        vid: ValueId,
    ) -> Option<ConstOffset> {
        if let Some(&co) = const_gep_off.get(&vid) {
            return Some(co);
        }
        if let Ok(v) = self.air.resolve_value(self.func, vid) {
            if matches!(v.kind, AirValueKind::Const(AirConst::Null)) {
                return Some(ConstOffset::Const(0));
            }
        }
        None
    }

    pub(super) fn merge_const_off(
        map: &mut HashMap<ValueId, ConstOffset>,
        vid: ValueId,
        val: ConstOffset,
        changed: &mut bool,
    ) {
        let prev = map.get(&vid).copied();
        let next = match prev {
            Some(p) => p.merge(val),
            None => val,
        };
        if prev != Some(next) {
            map.insert(vid, next);
            *changed = true;
        }
    }

    fn ranges_overlap(a_start: u32, a_len: u32, b_start: u32, b_len: u32) -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let a_end = (a_start as u64).saturating_add(a_len as u64);
        let b_end = (b_start as u64).saturating_add(b_len as u64);
        (a_start as u64) < b_end && (b_start as u64) < a_end
    }

    pub(super) fn slot_overlaps_clobbered(
        clobbered: &HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<(u32, u32)>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
    ) -> bool {
        clobbered.get(&local).is_some_and(|ranges| {
            ranges
                .iter()
                .any(|&(w_off, w_len)| Self::ranges_overlap(slot_off, 8, w_off, w_len))
        })
    }

    pub(super) fn slot_overlaps_other_ptr_write(
        ptr_writes: &HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<u32>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
    ) -> bool {
        ptr_writes.get(&local).is_some_and(|offs| {
            offs.iter()
                .any(|&other| other != slot_off && Self::ranges_overlap(slot_off, 8, other, 8))
        })
    }

    pub(super) fn record_ptr_slot_write(
        &mut self,
        ptr_writes: &mut HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<u32>>,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
        changed: &mut bool,
    ) {
        if ptr_writes.entry(local).or_default().insert(slot_off) {
            *changed = true;
        }
        let affected: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, s_off)| {
                if loc == local && s_off != slot_off && Self::ranges_overlap(s_off, 8, slot_off, 8)
                {
                    Some(s_off)
                } else {
                    None
                }
            })
            .collect();
        for s_off in affected {
            if self
                .alloca_stored_ptr_off
                .insert((local, s_off), ConstOffset::Dynamic)
                != Some(ConstOffset::Dynamic)
            {
                *changed = true;
            }
        }
    }

    pub(super) fn record_clobbered_range(
        &mut self,
        clobbered: &mut HashMap<naga::Handle<naga::LocalVariable>, BTreeSet<(u32, u32)>>,
        local: naga::Handle<naga::LocalVariable>,
        w_off: u32,
        w_len: u32,
        changed: &mut bool,
    ) {
        if w_len == 0 {
            return;
        }
        clobbered.entry(local).or_default().insert((w_off, w_len));
        let affected: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, s_off)| {
                if loc == local && Self::ranges_overlap(s_off, 8, w_off, w_len) {
                    Some(s_off)
                } else {
                    None
                }
            })
            .collect();
        for s_off in affected {
            if self
                .alloca_stored_ptr_off
                .insert((local, s_off), ConstOffset::Dynamic)
                != Some(ConstOffset::Dynamic)
            {
                *changed = true;
            }
        }
    }

    pub(super) fn merge_alloca_slot_off(
        &mut self,
        local: naga::Handle<naga::LocalVariable>,
        slot_off: u32,
        co: ConstOffset,
        changed: &mut bool,
    ) {
        let overlapping: Vec<u32> = self
            .alloca_stored_ptr_off
            .keys()
            .filter_map(|&(loc, other)| {
                if loc == local && other != slot_off && Self::ranges_overlap(other, 8, slot_off, 8)
                {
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
                if self
                    .alloca_stored_ptr_off
                    .insert((local, other), ConstOffset::Dynamic)
                    != Some(ConstOffset::Dynamic)
                {
                    *changed = true;
                }
            }
        }
        let key = (local, slot_off);
        let prev = self.alloca_stored_ptr_off.get(&key).copied();
        let next = match prev {
            Some(p) => p.merge(next_co),
            None => next_co,
        };
        if prev != Some(next) {
            self.alloca_stored_ptr_off.insert(key, next);
            *changed = true;
        }
    }

    pub(super) fn clobber_multi_locals(&mut self, multi_id: u32, changed: &mut bool) {
        let locals: Vec<_> = self.multi_ptr_sets[multi_id as usize]
            .iter()
            .filter_map(|b| match *b {
                PtrBase::Local { local } => Some(local),
                _ => None,
            })
            .collect();
        for local in locals {
            if self.alloca_clobbered_locals.insert(local) {
                *changed = true;
            }
        }
    }

    pub(super) fn merge_alloca_slot_base(
        &mut self,
        key: (naga::Handle<naga::LocalVariable>, Option<u32>),
        base: PtrBase,
        changed: &mut bool,
    ) -> Result<(), AirError> {
        let prev = self.alloca_stored_ptr_base.get(&key).copied();
        let next = match prev {
            Some(p) => self.merge_ptr_bases(p, base)?,
            None => base,
        };
        if prev != Some(next) {
            self.alloca_stored_ptr_base.insert(key, next);
            *changed = true;
        }
        Ok(())
    }

    /// Mark an alloca as having dynamic-offset pointer accesses (loads or stores), folding
    /// all previously recorded constant-offset pointer bases on `local` into `(local, None)`.
    pub(in crate::lower) fn mark_alloca_dyn_ptr_access(
        &mut self,
        local: naga::Handle<naga::LocalVariable>,
    ) -> Result<bool, AirError> {
        if !self.alloca_dyn_ptr_accesses.insert(local) {
            return Ok(false);
        }
        let mut const_slots: Vec<(u32, PtrBase)> = self
            .alloca_stored_ptr_base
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
            self.merge_alloca_slot_base((local, None), b, &mut dummy)?;
        }
        Ok(true)
    }

    pub(super) fn agg_path_byte_offset(&self, mut ty_id: TypeId, path: &[u32]) -> Option<u32> {
        let mut off = 0u32;
        for &idx in path {
            match self.air.get_type(ty_id).ok()? {
                AirType::Struct { .. } => {
                    let (foff, fty) = self.air.struct_field_offset(ty_id, idx).ok()?;
                    off = off.checked_add(foff)?;
                    ty_id = fty;
                }
                AirType::Array { elem, len } => {
                    if (idx as u64) >= *len {
                        return None;
                    }
                    let elem = *elem;
                    let (es, _) = self.air.type_layout(elem, 0).ok()?;
                    off = off.checked_add(idx.checked_mul(es)?)?;
                    ty_id = elem;
                }
                _ => return None,
            }
        }
        Some(off)
    }

    pub(in crate::lower) fn collect_agg_ptr_field_offsets(
        &self,
        ty_id: TypeId,
        prefix: &mut Vec<u32>,
        base_off: u32,
        depth: u32,
        out: &mut Vec<(Vec<u32>, u32)>,
    ) {
        if depth > MAX_RECURSION_DEPTH || out.len() >= 64 {
            return;
        }
        match self.air.get_type(ty_id) {
            Ok(AirType::Pointer { .. }) => {
                out.push((prefix.clone(), base_off));
            }
            Ok(AirType::Struct { fields, .. }) => {
                let n = fields.len();
                for i in 0..n {
                    if let Ok((foff, fty)) = self.air.struct_field_offset(ty_id, i as u32) {
                        if let Some(next_off) = base_off.checked_add(foff) {
                            prefix.push(i as u32);
                            self.collect_agg_ptr_field_offsets(
                                fty,
                                prefix,
                                next_off,
                                depth + 1,
                                out,
                            );
                            prefix.pop();
                        }
                    }
                }
            }
            Ok(AirType::Array { elem, len }) if *len <= 16 => {
                let elem = *elem;
                let len = *len as u32;
                if let Ok((es, _)) = self.air.type_layout(elem, 0) {
                    for i in 0..len {
                        if let Some(delta) = i.checked_mul(es) {
                            if let Some(next_off) = base_off.checked_add(delta) {
                                prefix.push(i);
                                self.collect_agg_ptr_field_offsets(
                                    elem,
                                    prefix,
                                    next_off,
                                    depth + 1,
                                    out,
                                );
                                prefix.pop();
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
