// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Naga-specific SSA/PHI/alloca local allocation delegating provenance and i64 liveness to `air2-lower`.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{AirInst, AirType, BlockId, TypeId, ValueId};
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;
use air2_lower::{
    compute_i64_needs_hi, propagate_ptr_provenance, ConstOffset, PtrMergeOps, PtrProvenanceState,
};

use crate::lower::{
    add_type, ByteOffset, LowerCtx, PtrBase, PtrInfo, PtrPhiVar, MAX_ALLOCA_BYTES,
    MAX_TOTAL_ALLOCA_BYTES,
};

struct NagaPtrMerger<'m> {
    multi_ptr_sets: &'m mut Vec<Vec<PtrBase>>,
    multi_ptr_intern: &'m mut HashMap<Vec<PtrBase>, u32>,
}

impl PtrMergeOps<PtrBase> for NagaPtrMerger<'_> {
    fn merge_bases(&mut self, a: PtrBase, b: PtrBase) -> Result<PtrBase, AirError> {
        LowerCtx::merge_ptr_bases_in(self.multi_ptr_sets, self.multi_ptr_intern, a, b)
    }

    fn multi_set_locals(&self, multi_id: u32) -> Vec<naga::Handle<naga::LocalVariable>> {
        self.multi_ptr_sets[multi_id as usize]
            .iter()
            .filter_map(|b| match *b {
                PtrBase::Local { local } => Some(local),
                _ => None,
            })
            .collect()
    }
}

impl<'a> LowerCtx<'a> {
    /// Mark an alloca as having dynamic-offset pointer accesses (loads or stores), folding
    /// all previously recorded constant-offset pointer bases on `local` into `(local, None)`.
    pub(in crate::lower) fn mark_alloca_dyn_ptr_access(
        &mut self,
        local: naga::Handle<naga::LocalVariable>,
    ) -> Result<bool, AirError> {
        let mut merger = NagaPtrMerger {
            multi_ptr_sets: &mut self.multi_ptr_sets,
            multi_ptr_intern: &mut self.multi_ptr_intern,
        };
        air2_lower::mark_alloca_dyn_ptr_access(
            &mut self.alloca_dyn_ptr_accesses,
            &mut self.alloca_stored_ptr_base,
            &mut merger,
            local,
        )
    }

    pub(in crate::lower) fn collect_agg_ptr_field_offsets(
        &self,
        ty_id: TypeId,
        prefix: &mut Vec<u32>,
        base_off: u32,
        depth: u32,
        out: &mut Vec<(Vec<u32>, u32)>,
    ) -> bool {
        air2_lower::collect_agg_ptr_field_offsets(self.air, ty_id, prefix, base_off, depth, out)
    }

    /// Pre-scan PHIs, cross-block SSA values, and `alloca` instructions so every
    /// `LocalVariable` is registered in `naga_fn.local_variables` before codegen.
    pub(in crate::lower) fn prescan_ssa_and_allocas(
        &mut self,
        tree: &[StructuredNode],
    ) -> Result<(), AirError> {
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut def_ty: HashMap<ValueId, TypeId> = HashMap::new();

        for (bi, bb) in self.func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                if let Some(res) = inst.result_id() {
                    def_block.insert(res, bi);
                    if let Ok(v) = self.air.resolve_value(self.func, res) {
                        def_ty.insert(res, v.ty);
                    }
                }
                match inst {
                    AirInst::Alloca {
                        result,
                        alloc_ty,
                        count,
                        ..
                    } => {
                        let cnt = self.const_u32(*count).ok_or_else(|| {
                            AirError::Lower("dynamic-size alloca is unsupported".to_string())
                        })?;
                        let cnt = cnt.max(1);
                        let (elem_sz, _) = self.air.type_layout(*alloc_ty, 0)?;
                        let bytes = elem_sz
                            .checked_mul(cnt)
                            .ok_or_else(|| AirError::Lower("alloca size overflow".to_string()))?;
                        if bytes > MAX_ALLOCA_BYTES {
                            return Err(AirError::Lower(format!(
                                "alloca size {bytes} exceeds {MAX_ALLOCA_BYTES} bytes"
                            )));
                        }
                        self.total_alloca_bytes = self
                            .total_alloca_bytes
                            .checked_add(bytes)
                            .ok_or_else(|| AirError::Lower("total alloca overflow".to_string()))?;
                        if self.total_alloca_bytes > MAX_TOTAL_ALLOCA_BYTES {
                            return Err(AirError::Lower(
                                "total alloca stack size exceeds 64 KiB".to_string(),
                            ));
                        }
                        let words = bytes.div_ceil(4).max(1);
                        let arr_ty = add_type(
                            &mut self.module,
                            naga::TypeInner::Array {
                                base: self.ty_u32,
                                size: naga::ArraySize::Constant(
                                    NonZeroU32::new(words).expect("non-zero"),
                                ),
                                stride: 4,
                            },
                            None,
                        );
                        let lv = self.naga_fn.local_variables.append(
                            naga::LocalVariable {
                                name: Some(format!("alloca_{result}")),
                                ty: arr_ty,
                                init: None,
                            },
                            naga::Span::UNDEFINED,
                        );
                        let base = PtrBase::Local { local: lv };
                        self.ptr_bases.insert(*result, base);
                        self.ptr_info.insert(
                            *result,
                            PtrInfo::single(base, ByteOffset::Const(0)),
                        );
                    }
                    AirInst::Phi {
                        result,
                        ty,
                        incoming,
                    } => {
                        self.block_phis
                            .entry(bi)
                            .or_default()
                            .push((*result, *ty, incoming.clone()));
                        self.cross_block_vals.insert(*result);
                    }
                    _ => {}
                }
            }
        }

        // Delegate fixed-point pointer base, constant byte offset, and alloca slot
        // provenance propagation to `air2-lower`.
        let mut initial_offsets: HashMap<ValueId, ConstOffset> = HashMap::new();
        for (&vid, pinfo) in &self.ptr_info {
            if let ByteOffset::Const(c) = pinfo.offset {
                initial_offsets.insert(vid, ConstOffset::Const(c));
            } else {
                initial_offsets.insert(vid, ConstOffset::Dynamic);
            }
        }
        let phi_count: usize = self.block_phis.values().map(Vec::len).sum();
        let mut prov_state = PtrProvenanceState {
            ptr_bases: &mut self.ptr_bases,
            alloca_stored_ptr_base: &mut self.alloca_stored_ptr_base,
            alloca_stored_ptr_off: &mut self.alloca_stored_ptr_off,
            alloca_clobbered_locals: &mut self.alloca_clobbered_locals,
            alloca_dyn_ptr_accesses: &mut self.alloca_dyn_ptr_accesses,
            agg_ptr_bases: &mut self.agg_ptr_bases,
        };
        let mut merger = NagaPtrMerger {
            multi_ptr_sets: &mut self.multi_ptr_sets,
            multi_ptr_intern: &mut self.multi_ptr_intern,
        };
        let const_gep_off = propagate_ptr_provenance(
            self.air,
            self.func,
            phi_count,
            initial_offsets,
            &mut prov_state,
            &mut merger,
        )?;

        // Identify values that escape their lexical StructuredNode scope (or cross StateMachine
        // blocks) so we only allocate LocalVariable spill slots where actually read across scopes.
        let mut scope_defs: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new()];
        self.collect_needed_spills(tree, &def_block, &mut scope_defs);

        // Identify `AirType::Int(64)` values that may hold non-zero bits in `[32..63]` via `air2-lower`.
        self.i64_needs_hi.clear();
        self.i64_zero_hi_vals.clear();
        if !self.use_native_i64() {
            let baseline = self.options.effective_matrix_tier()
                == air2_core::caps::SubgroupMatrixTier::Baseline;
            let liveness = compute_i64_needs_hi(
                self.air,
                self.func,
                self.helpers,
                self.arg_i64_hi.keys().copied(),
                |ptr| matches!(self.ptr_bases.get(&ptr), Some(PtrBase::Local { .. })),
                baseline,
            );
            self.i64_needs_hi = liveness.needs_hi;
            self.i64_zero_hi_vals = liveness.zero_hi_vals;
        }

        // Allocate `LocalVariable` slots for PHIs and cross-block non-pointer values.
        let mut all_phis: BTreeSet<ValueId> = BTreeSet::new();
        let phi_items: Vec<(ValueId, TypeId)> = self
            .block_phis
            .values()
            .flat_map(|v| v.iter().map(|&(res, ty, _)| (res, ty)))
            .collect();
        for (res, ty) in phi_items {
            all_phis.insert(res);
            if matches!(self.air.get_type(ty), Ok(AirType::Pointer { .. })) {
                let base = self.ptr_bases.get(&res).copied().unwrap_or(PtrBase::Null);
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("ptr_phi_{res}")),
                        ty: self.ty_u32,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                let tag_var = if matches!(base, PtrBase::Multi(_)) {
                    Some(self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("ptr_phi_{res}_tag")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    ))
                } else {
                    None
                };
                let const_offset = match const_gep_off.get(&res).copied() {
                    Some(ConstOffset::Const(c)) => Some(c),
                    _ => None,
                };
                self.ptr_phi_vars.insert(
                    res,
                    PtrPhiVar {
                        base,
                        offset_var: lv,
                        tag_var,
                        word_aligned: self.ptr_align4.contains(&res),
                        const_offset,
                    },
                );
            } else {
                let nty = self.lower_value_type(ty)?;
                let lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("phi_{res}")),
                        ty: nty,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.spill_vars.insert(res, lv);
                if matches!(self.air.get_type(ty), Ok(AirType::Int(64)))
                    && self.i64_needs_hi.contains(&res)
                {
                    let hi_lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("phi_{res}_hi")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.i64_hi_spill_vars.insert(res, hi_lv);
                }
            }
        }

        let cross_vids: Vec<ValueId> = self.cross_block_vals.iter().copied().collect();
        for vid in cross_vids {
            if all_phis.contains(&vid)
                || self.spill_vars.contains_key(&vid)
                || self.is_ray_intersect_def(vid)
            {
                continue;
            }
            let Some(&ty_id) = def_ty.get(&vid) else {
                continue;
            };
            if matches!(
                self.air.get_type(ty_id),
                Ok(AirType::Void | AirType::Label | AirType::Metadata | AirType::Opaque)
            ) {
                continue;
            }
            if matches!(self.air.get_type(ty_id), Ok(AirType::Pointer { .. })) {
                if let Some(&base) = self.ptr_bases.get(&vid) {
                    let lv = self.naga_fn.local_variables.append(
                        naga::LocalVariable {
                            name: Some(format!("ptr_v_{vid}")),
                            ty: self.ty_u32,
                            init: None,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let tag_var = if matches!(base, PtrBase::Multi(_)) {
                        Some(self.naga_fn.local_variables.append(
                            naga::LocalVariable {
                                name: Some(format!("ptr_v_{vid}_tag")),
                                ty: self.ty_u32,
                                init: None,
                            },
                            naga::Span::UNDEFINED,
                        ))
                    } else {
                        None
                    };
                    let const_offset = match const_gep_off.get(&vid).copied() {
                        Some(ConstOffset::Const(c)) => Some(c),
                        _ => None,
                    };
                    self.ptr_phi_vars.insert(
                        vid,
                        PtrPhiVar {
                            base,
                            offset_var: lv,
                            tag_var,
                            word_aligned: self.ptr_align4.contains(&vid),
                            const_offset,
                        },
                    );
                }
                continue;
            }
            let nty = self.lower_value_type(ty_id)?;
            let lv = self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("v_{vid}")),
                    ty: nty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            self.spill_vars.insert(vid, lv);
            if matches!(self.air.get_type(ty_id), Ok(AirType::Int(64)))
                && self.i64_needs_hi.contains(&vid)
            {
                let hi_lv = self.naga_fn.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("v_{vid}_hi")),
                        ty: self.ty_u32,
                        init: None,
                    },
                    naga::Span::UNDEFINED,
                );
                self.i64_hi_spill_vars.insert(vid, hi_lv);
            }
        }

        Ok(())
    }
}
