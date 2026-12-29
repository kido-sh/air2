// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Lowering pass translating prepared Apple AIR functions into a self-contained,
//! fail-closed canonical [`LirModule`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirModule, AirType, AirValueKind, CastOp, TypeId, ValueId,
};
use air2_core::caps::{SAMP_BIND_BASE, TEX_BIND_BASE};
use air2_core::error::AirError;
use air2_core::graphics_ir::{parse_air_entry, ShaderArgKind, ShaderStageKind, TextureAccess};

use crate::air_util::{
    build_val_def_inst, collect_referenced_module_values, is_fc_predicate_statically_false,
    sanitize_ident, MAX_RECURSION_DEPTH,
};
use crate::align::{compute_ptr_align4, try_const_gep_byte_offset};
use crate::inline::prepare_program;
use crate::lir::{
    AirLowerOptions, LirBinding, LirConst, LirGlobal, LirModule, LirParamKind, LirStageOutput,
    LirType, LirValId, PointerModel, PtrAccess, PtrRoot, PtrSpace, RootId, StorageElemKind,
};
use crate::prescan::{
    analyze_immediate_candidates, analyze_storage_elem_kinds, prescan_memory_usage,
};
use crate::lir_inst::{build_lir_func, lower_air_type_cached, LirTypeCache};
use crate::push_ssbo::classify_push_ssbo_and_flags;
use crate::tg_slots::inspect_dynamic_tg_slots;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrackedPtrMeta {
    pub(crate) space: PtrSpace,
    pub(crate) root: PtrRoot,
    pub(crate) access: PtrAccess,
    pub(crate) const_offset: Option<i64>,
}

pub(crate) type PtrMetaMap = HashMap<ValueId, TrackedPtrMeta>;

pub(crate) struct LirLowerState<'a> {
    pub(crate) air: &'a AirModule,
    pub(crate) pointer_model: PointerModel,
    gv_roots: HashMap<ValueId, RootId>,
    select_roots: Vec<Vec<RootId>>,
    type_cache: LirTypeCache,
}

impl<'a> LirLowerState<'a> {
    pub(crate) fn lower_type(&mut self, ty_id: TypeId) -> Result<LirType, AirError> {
        lower_air_type_cached(self.air, ty_id, 0, &mut self.type_cache)
    }

    fn intern_select_roots(&mut self, roots: Vec<RootId>) -> PtrRoot {
        if let Some(idx) = self.select_roots.iter().position(|r| r == &roots) {
            return PtrRoot::Select(idx as u32);
        }
        let idx = self.select_roots.len() as u32;
        self.select_roots.push(roots);
        PtrRoot::Select(idx)
    }

    fn expand_root_ids(&self, root: PtrRoot) -> Option<Vec<RootId>> {
        match root {
            PtrRoot::Arg(r) | PtrRoot::Global(r) => Some(vec![r]),
            PtrRoot::Select(idx) => self.select_roots.get(idx as usize).cloned(),
            _ => None,
        }
    }

    pub(crate) fn merge_tracked_ptrs(
        &mut self,
        a: TrackedPtrMeta,
        b: TrackedPtrMeta,
    ) -> Option<TrackedPtrMeta> {
        if a.space != b.space {
            return None;
        }
        let access = merge_access(a.access, b.access);
        let const_offset = match (a.const_offset, b.const_offset) {
            (Some(oa), Some(ob)) if oa == ob => Some(oa),
            _ => None,
        };
        if a.root == b.root {
            return Some(TrackedPtrMeta {
                space: a.space,
                root: a.root,
                access,
                const_offset,
            });
        }
        let mut set = BTreeSet::new();
        for r in self.expand_root_ids(a.root)? {
            set.insert(r);
        }
        for r in self.expand_root_ids(b.root)? {
            set.insert(r);
        }
        let merged: Vec<RootId> = set.into_iter().collect();
        let root = if merged.len() == 1 {
            a.root
        } else {
            self.intern_select_roots(merged)
        };
        Some(TrackedPtrMeta {
            space: a.space,
            root,
            access,
            const_offset,
        })
    }

    fn lower_air_const_val(
        &mut self,
        func: Option<&AirFunction>,
        val_id: ValueId,
        depth: u32,
    ) -> Result<(LirType, LirConst), AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Unsupported(
                "AIR constant recursion depth exceeded in canonical LIR".to_string(),
            ));
        }
        let air = self.air;
        let val = match func {
            Some(f) => air.resolve_value(f, val_id)?,
            None => air.module_values.get(val_id).ok_or_else(|| {
                AirError::Lower(format!("invalid module constant value id {val_id}"))
            })?,
        };
        let ty = self.lower_type(val.ty)?;
        match &val.kind {
            AirValueKind::Global(_) => {
                let Some(&root) = self.gv_roots.get(&val_id) else {
                    return Err(AirError::Unsupported(format!(
                        "untracked global value {val_id} referenced in canonical LIR constant"
                    )));
                };
                Ok((
                    ty,
                    LirConst::GlobalAddr {
                        root,
                        byte_offset: 0,
                    },
                ))
            }
            AirValueKind::Const(c) => {
                let lc = self.lower_air_const(func, val.ty, c, depth + 1)?;
                Ok((ty, lc))
            }
            other => Err(AirError::Unsupported(format!(
                "unsupported non-constant initializer value {other:?} in canonical LIR"
            ))),
        }
    }

    fn lower_air_const(
        &mut self,
        func: Option<&AirFunction>,
        ty_id: TypeId,
        c: &AirConst,
        depth: u32,
    ) -> Result<LirConst, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Unsupported(
                "AIR constant recursion depth exceeded in canonical LIR".to_string(),
            ));
        }
        match c {
            AirConst::Null => Ok(LirConst::Null),
            AirConst::Undef | AirConst::Poison => Ok(LirConst::Undef),
            AirConst::Int(v) => match self.air.get_type(ty_id)? {
                AirType::Int(1) => Ok(LirConst::Bool(*v != 0)),
                AirType::Int(bits) if *bits > 0 && *bits <= 64 => Ok(LirConst::Int {
                    bits: *bits as u8,
                    value: *v,
                }),
                other => Err(AirError::Unsupported(format!(
                    "unsupported integer constant type {other:?} in canonical LIR"
                ))),
            },
            AirConst::Float16(bits) => Ok(LirConst::F16(*bits)),
            AirConst::BFloat16(bits) => Ok(LirConst::BF16(*bits)),
            AirConst::Float32(f) => Ok(LirConst::F32(*f)),
            AirConst::Float64(f) => Ok(LirConst::F64(*f)),
            AirConst::Aggregate(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for &eid in elems {
                    let (_, ec) = self.lower_air_const_val(func, eid, depth + 1)?;
                    out.push(ec);
                }
                Ok(LirConst::Aggregate(out))
            }
            AirConst::Data(words) => Ok(LirConst::Data(words.clone())),
            AirConst::ConstCast {
                op: CastOp::BitCast | CastOp::AddrSpaceCast,
                val,
            } => {
                let (_, inner) = self.lower_air_const_val(func, *val, depth + 1)?;
                Ok(inner)
            }
            AirConst::ConstGep {
                source_elem_ty,
                base,
                indices,
            } => {
                let (_, inner) = self.lower_air_const_val(func, *base, depth + 1)?;
                let LirConst::GlobalAddr { root, byte_offset } = inner else {
                    return Err(AirError::Unsupported(
                        "constant GEP base is not a global address in canonical LIR".to_string(),
                    ));
                };
                let delta = match func {
                    Some(f) => try_const_gep_byte_offset(self.air, f, *base, *source_elem_ty, indices),
                    None => try_module_const_gep_byte_offset(self.air, *base, *source_elem_ty, indices),
                };
                let Some(d) = delta else {
                    return Err(AirError::Unsupported(
                        "non-constant GEP expression in canonical LIR".to_string(),
                    ));
                };
                Ok(LirConst::GlobalAddr {
                    root,
                    byte_offset: byte_offset.saturating_add(d),
                })
            }
            other => Err(AirError::Unsupported(format!(
                "unsupported constant expression {other:?} in canonical LIR"
            ))),
        }
    }

    pub(crate) fn record_operand_const(
        &mut self,
        func: &AirFunction,
        val_id: ValueId,
        fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    ) -> Result<(), AirError> {
        let lir_id = LirValId(val_id as u32);
        if fn_consts.contains_key(&lir_id) {
            return Ok(());
        }
        let Ok(v) = self.air.resolve_value(func, val_id) else {
            return Ok(());
        };
        if matches!(v.kind, AirValueKind::Const(_)) {
            let entry = self.lower_air_const_val(Some(func), val_id, 0)?;
            fn_consts.insert(lir_id, entry);
        }
        Ok(())
    }
}

fn try_module_const_gep_byte_offset(
    air: &AirModule,
    base: ValueId,
    source_elem_ty: Option<TypeId>,
    indices: &[ValueId],
) -> Option<i64> {
    let mut cur_ty = if let Some(sty) = source_elem_ty {
        sty
    } else {
        let v = air.module_values.get(base)?;
        match air.get_type(v.ty).ok()? {
            AirType::Pointer {
                pointee: Some(pty), ..
            } => *pty,
            _ => return None,
        }
    };
    let mut off: i64 = 0;
    for (idx_pos, &idx_val) in indices.iter().enumerate() {
        let iv = air.module_values.get(idx_val)?;
        let raw_idx = match iv.kind {
            AirValueKind::Const(AirConst::Int(v)) => {
                let bits = match air.get_type(iv.ty).ok()? {
                    AirType::Int(b) if *b > 0 && *b <= 64 => *b,
                    _ => return None,
                };
                if bits < 64 && (v & (1u64 << (bits - 1))) != 0 {
                    (v | (!0u64 << bits)) as i64
                } else {
                    v as i64
                }
            }
            AirValueKind::Const(AirConst::Null) => 0i64,
            _ => return None,
        };
        if idx_pos == 0 {
            let (sz, _) = air.type_layout(cur_ty, 0).ok()?;
            off = off.checked_add(raw_idx.checked_mul(sz as i64)?)?;
        } else {
            match air.get_type(cur_ty).ok()? {
                AirType::Array { elem, .. } | AirType::Vector { elem, .. } => {
                    let (esz, _) = air.type_layout(*elem, 0).ok()?;
                    off = off.checked_add(raw_idx.checked_mul(esz as i64)?)?;
                    cur_ty = *elem;
                }
                AirType::Struct { fields, packed, .. } => {
                    let fi = usize::try_from(raw_idx).ok()?;
                    if fi >= fields.len() {
                        return None;
                    }
                    let mut foff: u32 = 0;
                    for &fty in &fields[..fi] {
                        let (fsz, fal) = air.type_layout(fty, 0).ok()?;
                        if !*packed && fal > 1 {
                            let rem = foff % fal;
                            if rem != 0 {
                                foff = foff.checked_add(fal - rem)?;
                            }
                        }
                        foff = foff.checked_add(fsz)?;
                    }
                    let target_fty = fields[fi];
                    let (_, fal) = air.type_layout(target_fty, 0).ok()?;
                    if !*packed && fal > 1 {
                        let rem = foff % fal;
                        if rem != 0 {
                            foff = foff.checked_add(fal - rem)?;
                        }
                    }
                    off = off.checked_add(foff as i64)?;
                    cur_ty = target_fty;
                }
                _ => return None,
            }
        }
    }
    Some(off)
}

fn merge_access(a: PtrAccess, b: PtrAccess) -> PtrAccess {
    if a == PtrAccess::Atomic || b == PtrAccess::Atomic {
        PtrAccess::Atomic
    } else if a == PtrAccess::ReadWrite || b == PtrAccess::ReadWrite {
        PtrAccess::ReadWrite
    } else {
        PtrAccess::ReadOnly
    }
}

/// Lower an Apple AIR module's named entry point into a self-contained, fail-closed
/// canonical backend-agnostic [`LirModule`].
pub fn lower_air_to_lir(
    air: &AirModule,
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &AirLowerOptions,
) -> Result<LirModule, AirError> {
    let entry_meta = parse_air_entry(air, shader_name, stage_hint)?;
    if entry_meta.stage == ShaderStageKind::Compute
        && (options.workgroup_size[0] == 0
            || options.workgroup_size[1] == 0
            || options.workgroup_size[2] == 0)
    {
        return Err(AirError::Lower(
            "workgroup_size components must be non-zero".to_string(),
        ));
    }

    let raw_func = &air.functions[entry_meta.fn_idx];
    if raw_func.is_proto || raw_func.blocks.is_empty() {
        return Err(AirError::Lower(format!(
            "{} shader '{shader_name}' has no body",
            entry_meta.stage.as_str()
        )));
    }

    let prepared = prepare_program(air, entry_meta.fn_idx)?;
    let fc_map = air.parse_function_constants()?;
    let val_def_inst = build_val_def_inst(&prepared.entry);
    let empty_hints = HashMap::new();
    let (ptr_align4, ptr_misaligned4) =
        compute_ptr_align4(air, &prepared.entry, &val_def_inst, false, &empty_hints);
    let mem_usage = prescan_memory_usage(
        air,
        &prepared.entry,
        &prepared.helpers,
        &ptr_align4,
        &ptr_misaligned4,
    );
    let imm_cands = analyze_immediate_candidates(
        air,
        &prepared.entry,
        &entry_meta,
        &fc_map,
        &options.function_constants,
        options.emit_overrides_for_unspecified,
        options.max_immediate_bytes,
        &mem_usage,
    );
    let storage_elems = analyze_storage_elem_kinds(
        air,
        &prepared.entry,
        &val_def_inst,
        &entry_meta,
        &fc_map,
        &options.function_constants,
        options.emit_overrides_for_unspecified,
        options.has_float16 && options.has_storage_16bit,
        false,
        &empty_hints,
        &imm_cands,
        &mem_usage,
    );
    let tg_slots = inspect_dynamic_tg_slots(
        air,
        &prepared.entry,
        &prepared.helpers,
        &entry_meta,
        &fc_map,
        options,
        &mem_usage,
    )?;

    let bind_group = match entry_meta.stage {
        ShaderStageKind::Compute | ShaderStageKind::Vertex => options.bind_group,
        ShaderStageKind::Fragment => options.fragment_bind_group,
    };

    let mut bindings = Vec::new();
    let mut used_bindings = BTreeSet::new();
    let mut immediate_slot = None;
    let mut used_fc_ids = BTreeSet::new();
    let mut root_seq = 0u32;
    let mut entry_ptr_meta: PtrMetaMap = HashMap::new();
    let mut entry_param_kinds: Vec<LirParamKind> =
        vec![LirParamKind::Plain; prepared.entry.param_tys.len()];

    let mut register_binding = |b: LirBinding| -> Result<(), AirError> {
        if !used_bindings.insert((b.group, b.binding)) {
            return Err(AirError::Lower(format!(
                "duplicate canonical binding (group={}, binding={})",
                b.group, b.binding
            )));
        }
        bindings.push(b);
        Ok(())
    };

    for (i, arg_kind) in entry_meta.args.iter().enumerate() {
        let arg_val_id = prepared.entry.arg_value_base + i;
        match arg_kind {
            ShaderArgKind::Builtin(b) => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Builtin(*b);
                }
            }
            ShaderArgKind::Buffer(meta) => {
                if let Some(pred_gv) = meta.fc_predicate_global {
                    if let Some(fc) = fc_map.get(&pred_gv) {
                        used_fc_ids.insert(fc.spec_id);
                    }
                    if is_fc_predicate_statically_false(
                        &fc_map,
                        &options.function_constants,
                        options.emit_overrides_for_unspecified,
                        pred_gv,
                    ) {
                        if i < entry_param_kinds.len() {
                            entry_param_kinds[i] = LirParamKind::DisabledFc;
                        }
                        entry_ptr_meta.insert(
                            arg_val_id,
                            TrackedPtrMeta {
                                space: PtrSpace::Null,
                                root: PtrRoot::DisabledFc,
                                access: PtrAccess::ReadOnly,
                                const_offset: Some(0),
                            },
                        );
                        continue;
                    }
                }
                if !mem_usage.accessed.contains(&arg_val_id) {
                    if i < entry_param_kinds.len() {
                        entry_param_kinds[i] = LirParamKind::DisabledFc;
                    }
                    entry_ptr_meta.insert(
                        arg_val_id,
                        TrackedPtrMeta {
                            space: PtrSpace::Null,
                            root: PtrRoot::DisabledFc,
                            access: PtrAccess::ReadOnly,
                            const_offset: Some(0),
                        },
                    );
                    continue;
                }
                let root = RootId(root_seq);
                root_seq += 1;
                if meta.addr_space == 3 {
                    let is_atomic = mem_usage.atomic.contains(&arg_val_id)
                        || mem_usage.has_unknown_atomic_provenance;
                    if i < entry_param_kinds.len() {
                        entry_param_kinds[i] = LirParamKind::TgSlot {
                            slot: meta.slot,
                            root,
                        };
                    }
                    entry_ptr_meta.insert(
                        arg_val_id,
                        TrackedPtrMeta {
                            space: PtrSpace::Workgroup,
                            root: PtrRoot::Arg(root),
                            access: if is_atomic {
                                PtrAccess::Atomic
                            } else {
                                PtrAccess::ReadWrite
                            },
                            const_offset: Some(0),
                        },
                    );
                    continue;
                }
                if immediate_slot.is_none() {
                    if let Some(&imm_bytes) = imm_cands.get(&arg_val_id) {
                        immediate_slot = Some((meta.slot, imm_bytes));
                        register_binding(LirBinding {
                            root,
                            group: bind_group,
                            binding: meta.slot,
                            space: PtrSpace::Immediate,
                            read_only: true,
                            atomic: false,
                            elem_kind: StorageElemKind::U32,
                            immediate_bytes: Some(imm_bytes),
                            push_ssbo_eligible: false,
                        })?;
                        if i < entry_param_kinds.len() {
                            entry_param_kinds[i] = LirParamKind::Binding(root);
                        }
                        entry_ptr_meta.insert(
                            arg_val_id,
                            TrackedPtrMeta {
                                space: PtrSpace::Immediate,
                                root: PtrRoot::Arg(root),
                                access: PtrAccess::ReadOnly,
                                const_offset: Some(0),
                            },
                        );
                        continue;
                    }
                }
                let elem_kind = storage_elems
                    .get(&arg_val_id)
                    .copied()
                    .unwrap_or(StorageElemKind::U32);
                let is_atomic = elem_kind == StorageElemKind::U32
                    && (mem_usage.atomic.contains(&arg_val_id)
                        || (mem_usage.has_unknown_atomic_provenance
                            && meta.addr_space == 1
                            && meta.is_writable));
                let is_written = mem_usage.written.contains(&arg_val_id);
                let read_only = entry_meta.stage == ShaderStageKind::Vertex
                    || (!is_atomic
                        && !is_written
                        && (!mem_usage.has_unknown_write_provenance
                            || meta.addr_space == 2
                            || !meta.is_writable));
                let space = if meta.addr_space == 2 {
                    PtrSpace::Constant
                } else {
                    PtrSpace::Device
                };
                let access = if read_only {
                    PtrAccess::ReadOnly
                } else if is_atomic {
                    PtrAccess::Atomic
                } else {
                    PtrAccess::ReadWrite
                };
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: meta.slot,
                    space,
                    read_only,
                    atomic: is_atomic && !read_only,
                    elem_kind,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                })?;
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Binding(root);
                }
                entry_ptr_meta.insert(
                    arg_val_id,
                    TrackedPtrMeta {
                        space,
                        root: PtrRoot::Arg(root),
                        access,
                        const_offset: Some(0),
                    },
                );
            }
            ShaderArgKind::Texture(tm) => {
                if let Some(pred_gv) = tm.fc_predicate_global {
                    if let Some(fc) = fc_map.get(&pred_gv) {
                        used_fc_ids.insert(fc.spec_id);
                    }
                    if is_fc_predicate_statically_false(
                        &fc_map,
                        &options.function_constants,
                        options.emit_overrides_for_unspecified,
                        pred_gv,
                    ) {
                        if i < entry_param_kinds.len() {
                            entry_param_kinds[i] = LirParamKind::DisabledFc;
                        }
                        entry_ptr_meta.insert(
                            arg_val_id,
                            TrackedPtrMeta {
                                space: PtrSpace::Null,
                                root: PtrRoot::DisabledFc,
                                access: PtrAccess::ReadOnly,
                                const_offset: Some(0),
                            },
                        );
                        continue;
                    }
                }
                let root = RootId(root_seq);
                root_seq += 1;
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: TEX_BIND_BASE + tm.slot,
                    space: PtrSpace::Image,
                    read_only: !matches!(tm.access, TextureAccess::Write | TextureAccess::ReadWrite),
                    atomic: false,
                    elem_kind: StorageElemKind::U32,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                })?;
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Binding(root);
                }
                entry_ptr_meta.insert(
                    arg_val_id,
                    TrackedPtrMeta {
                        space: PtrSpace::Image,
                        root: PtrRoot::Arg(root),
                        access: if matches!(tm.access, TextureAccess::Write | TextureAccess::ReadWrite) {
                            PtrAccess::ReadWrite
                        } else {
                            PtrAccess::ReadOnly
                        },
                        const_offset: Some(0),
                    },
                );
            }
            ShaderArgKind::Sampler(sm) => {
                if let Some(pred_gv) = sm.fc_predicate_global {
                    if let Some(fc) = fc_map.get(&pred_gv) {
                        used_fc_ids.insert(fc.spec_id);
                    }
                    if is_fc_predicate_statically_false(
                        &fc_map,
                        &options.function_constants,
                        options.emit_overrides_for_unspecified,
                        pred_gv,
                    ) {
                        if i < entry_param_kinds.len() {
                            entry_param_kinds[i] = LirParamKind::DisabledFc;
                        }
                        entry_ptr_meta.insert(
                            arg_val_id,
                            TrackedPtrMeta {
                                space: PtrSpace::Null,
                                root: PtrRoot::DisabledFc,
                                access: PtrAccess::ReadOnly,
                                const_offset: Some(0),
                            },
                        );
                        continue;
                    }
                }
                let root = RootId(root_seq);
                root_seq += 1;
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: SAMP_BIND_BASE + sm.slot,
                    space: PtrSpace::Sampler,
                    read_only: true,
                    atomic: false,
                    elem_kind: StorageElemKind::U32,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                })?;
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Binding(root);
                }
                entry_ptr_meta.insert(
                    arg_val_id,
                    TrackedPtrMeta {
                        space: PtrSpace::Sampler,
                        root: PtrRoot::Arg(root),
                        access: PtrAccess::ReadOnly,
                        const_offset: Some(0),
                    },
                );
            }
            ShaderArgKind::AccelerationStructure(am) => {
                if let Some(pred_gv) = am.fc_predicate_global {
                    if let Some(fc) = fc_map.get(&pred_gv) {
                        used_fc_ids.insert(fc.spec_id);
                    }
                    if is_fc_predicate_statically_false(
                        &fc_map,
                        &options.function_constants,
                        options.emit_overrides_for_unspecified,
                        pred_gv,
                    ) {
                        if i < entry_param_kinds.len() {
                            entry_param_kinds[i] = LirParamKind::DisabledFc;
                        }
                        entry_ptr_meta.insert(
                            arg_val_id,
                            TrackedPtrMeta {
                                space: PtrSpace::Null,
                                root: PtrRoot::DisabledFc,
                                access: PtrAccess::ReadOnly,
                                const_offset: Some(0),
                            },
                        );
                        continue;
                    }
                }
                let root = RootId(root_seq);
                root_seq += 1;
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: am.slot,
                    space: PtrSpace::AccelStruct,
                    read_only: true,
                    atomic: false,
                    elem_kind: StorageElemKind::U32,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                })?;
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Binding(root);
                }
                entry_ptr_meta.insert(
                    arg_val_id,
                    TrackedPtrMeta {
                        space: PtrSpace::AccelStruct,
                        root: PtrRoot::Arg(root),
                        access: PtrAccess::ReadOnly,
                        const_offset: Some(0),
                    },
                );
            }
            ShaderArgKind::VertexInput(vi) => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::VertexInput {
                        location: vi.location,
                    };
                }
            }
            ShaderArgKind::FragmentInput(fi) => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::FragmentInput {
                        location: fi.explicit_location,
                        user_tag: fi.user_tag.clone(),
                        interpolation: fi.interpolation,
                    };
                }
            }
            ShaderArgKind::RenderTargetInput { index, .. } => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::RenderTargetInput { index: *index };
                }
            }
            ShaderArgKind::Unused => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::DisabledFc;
                }
            }
        }
    }

    let referenced = collect_referenced_module_values(air, &prepared.entry, &prepared.helpers);
    let mut gv_roots = HashMap::new();
    for (&gv_id, fc) in &fc_map {
        if referenced.contains(&gv_id) {
            used_fc_ids.insert(fc.spec_id);
            entry_ptr_meta.insert(
                gv_id,
                TrackedPtrMeta {
                    space: PtrSpace::FuncConst,
                    root: PtrRoot::FuncConst(fc.spec_id),
                    access: PtrAccess::ReadOnly,
                    const_offset: Some(0),
                },
            );
        }
    }
    let mut pending_globals = Vec::new();
    for gv in &air.globals {
        if !referenced.contains(&gv.value_id) || entry_ptr_meta.contains_key(&gv.value_id) {
            continue;
        }
        let root = RootId(root_seq);
        root_seq += 1;
        gv_roots.insert(gv.value_id, root);
        let is_wg = gv.addr_space == 3;
        let is_atomic = is_wg
            && (mem_usage.atomic.contains(&gv.value_id) || mem_usage.has_unknown_atomic_provenance);
        let space = if is_wg {
            PtrSpace::Workgroup
        } else {
            PtrSpace::PrivateConst
        };
        let access = if !is_wg {
            PtrAccess::ReadOnly
        } else if is_atomic {
            PtrAccess::Atomic
        } else {
            PtrAccess::ReadWrite
        };
        entry_ptr_meta.insert(
            gv.value_id,
            TrackedPtrMeta {
                space,
                root: PtrRoot::Global(root),
                access,
                const_offset: Some(0),
            },
        );
        pending_globals.push((gv, root, space, is_atomic));
    }

    let mut state = LirLowerState {
        air,
        pointer_model: options.pointer_model,
        gv_roots,
        select_roots: Vec::new(),
        type_cache: LirTypeCache::default(),
    };

    let mut stage_outputs = Vec::new();
    for out_meta in &entry_meta.outputs {
        if let Some(pred_gv) = out_meta.fc_predicate_global {
            if let Some(fc) = fc_map.get(&pred_gv) {
                used_fc_ids.insert(fc.spec_id);
            }
            if is_fc_predicate_statically_false(
                &fc_map,
                &options.function_constants,
                options.emit_overrides_for_unspecified,
                pred_gv,
            ) {
                continue;
            }
        }
        stage_outputs.push(LirStageOutput {
            field_index: out_meta.field_index,
            kind: out_meta.kind.clone(),
        });
    }

    let mut globals = Vec::with_capacity(pending_globals.len());
    for (gv, root, space, is_atomic) in pending_globals {
        let ty = state.lower_type(gv.value_ty)?;
        let (byte_size, align) = air.type_layout(gv.value_ty, 0)?;
        let init = match gv.init_val {
            Some(init_id) => Some(state.lower_air_const_val(None, init_id, 0)?.1),
            None => None,
        };
        globals.push(LirGlobal {
            root,
            value: LirValId(gv.value_id as u32),
            name: sanitize_ident(&gv.name),
            space,
            ty,
            byte_size,
            align: align.max(1),
            atomic: is_atomic,
            init,
        });
    }

    // Build deterministic remapping from AIR function index -> compacted LirModule::funcs index.
    let mut fn_index_map: HashMap<usize, usize> = HashMap::new();
    for (lir_idx, &air_fi) in prepared.helpers.keys().enumerate() {
        fn_index_map.insert(air_fi, lir_idx);
    }
    fn_index_map.insert(entry_meta.fn_idx, prepared.helpers.len());

    let mut funcs = Vec::with_capacity(1 + prepared.helpers.len());
    for hf in prepared.helpers.values() {
        let h_defs = build_val_def_inst(hf);
        let (h_align4, _) = compute_ptr_align4(air, hf, &h_defs, true, &empty_hints);
        let mut h_ptr_meta = HashMap::new();
        for (&gv_id, &meta) in &entry_ptr_meta {
            if matches!(meta.root, PtrRoot::Global(_) | PtrRoot::FuncConst(_)) {
                h_ptr_meta.insert(gv_id, meta);
            }
        }
        for (i, &pty) in hf.param_tys.iter().enumerate() {
            if let Ok(AirType::Pointer { addr_space, .. }) = air.get_type(pty) {
                let h_root = RootId(root_seq);
                root_seq += 1;
                let space = match *addr_space {
                    1 => PtrSpace::Device,
                    2 => PtrSpace::Constant,
                    3 => PtrSpace::Workgroup,
                    _ => PtrSpace::Local,
                };
                h_ptr_meta.insert(
                    hf.arg_value_base + i,
                    TrackedPtrMeta {
                        space,
                        root: PtrRoot::Arg(h_root),
                        access: PtrAccess::ReadWrite,
                        const_offset: Some(0),
                    },
                );
            }
        }
        let h_kinds = vec![LirParamKind::Plain; hf.param_tys.len()];
        funcs.push(build_lir_func(
            &mut state,
            hf,
            None,
            false,
            [0, 0, 0],
            &h_kinds,
            &h_align4,
            &h_ptr_meta,
            &fn_index_map,
        )?);
    }
    let entry_func = build_lir_func(
        &mut state,
        &prepared.entry,
        Some(entry_meta.stage),
        true,
        if entry_meta.stage == ShaderStageKind::Compute {
            options.workgroup_size
        } else {
            [0, 0, 0]
        },
        &entry_param_kinds,
        &ptr_align4,
        &entry_ptr_meta,
        &fn_index_map,
    )?;
    funcs.push(entry_func);

    let mut module = LirModule {
        entry_point: sanitize_ident(&prepared.entry.name),
        stage: entry_meta.stage,
        pointer_model: options.pointer_model,
        workgroup_size: if entry_meta.stage == ShaderStageKind::Compute {
            options.workgroup_size
        } else {
            [0, 0, 0]
        },
        bindings,
        tg_slots,
        stage_outputs,
        globals,
        select_roots: state.select_roots,
        immediate_slot,
        function_constants: used_fc_ids.into_iter().collect(),
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
        funcs,
    };
    classify_push_ssbo_and_flags(&mut module, options);
    Ok(module)
}
