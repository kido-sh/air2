// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Lowering pass translating prepared Apple AIR functions into a self-contained,
//! fail-closed canonical [`LirModule`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirBuiltin, AirConst, AirFunction, AirModule, AirType, AirValueKind, CastOp, TypeId, ValueId,
};
use air2_core::caps::{INPUT_ATT_BIND_BASE, SAMP_BIND_BASE, TEX_BIND_BASE};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    is_signed_metal_type_name, parse_air_entry, InterpolationMode, ShaderArgKind, ShaderStageKind,
    StageOutputKind, TextureAccess, TextureSampleKind, VaryingMeta,
};
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air_util::{
    build_val_def_inst, collect_referenced_module_values, is_fc_predicate_statically_false,
    sanitize_ident, MAX_RECURSION_DEPTH,
};
use crate::align::{compute_ptr_align4, try_const_gep_byte_offset};
use crate::graphics_prescan::prescan_graphics_resources;
use crate::inline::prepare_program;
use crate::lir::{
    AirLowerOptions, LirBinding, LirConst, LirGlobal, LirModule, LirParamKind, LirStageOutput,
    LirType, LirValId, PointerModel, PtrAccess, PtrRoot, PtrSpace, PushSsboKind, RootId,
    StorageElemKind,
};
use crate::lir_graphics::{
    assign_varying_locations, is_air_bool_scalar_or_vec, is_air_int_scalar_or_vec,
    LirAccelStructMeta, LirColorInputMeta, LirColorOutputInfo, LirGraphicsMeta, LirSamplerMeta,
    LirTextureMeta, LirVaryingInfo, LirVertexInputInfo,
};
use crate::lir_inst::build_lir_func;
use crate::lir_types::{lower_air_type_cached, LirTypeCache};
use crate::prescan::{
    analyze_immediate_candidates, analyze_storage_elem_kinds, prescan_memory_usage,
};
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
    pub(crate) stage: ShaderStageKind,
    pub(crate) pointer_model: PointerModel,
    pub(crate) has_int64: bool,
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
            if matches!(self.air.get_type(v.ty), Ok(AirType::Pointer { .. })) {
                if let Ok(entry) = self.lower_air_const_val(Some(func), val_id, 0) {
                    fn_consts.insert(lir_id, entry);
                }
            } else {
                let entry = self.lower_air_const_val(Some(func), val_id, 0)?;
                fn_consts.insert(lir_id, entry);
            }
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
    if entry_meta.stage == ShaderStageKind::Compute && options.max_workgroup_invocations > 0 {
        let wg_total = options.workgroup_size[0]
            .saturating_mul(options.workgroup_size[1])
            .saturating_mul(options.workgroup_size[2]);
        if wg_total > options.max_workgroup_invocations {
            return Err(Air2Refusal::new(
                RefusalReason::WorkgroupLimitExceeded,
                shader_name,
                format!(
                    "workgroup invocations {wg_total} ({}x{}x{}) exceed target limit {}",
                    options.workgroup_size[0],
                    options.workgroup_size[1],
                    options.workgroup_size[2],
                    options.max_workgroup_invocations
                ),
            )
            .with_capability("maxComputeWorkGroupInvocations")
            .into_error());
        }
    }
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
    let gscan = prescan_graphics_resources(air, &prepared.entry, &prepared.helpers);

    let bind_group = match entry_meta.stage {
        ShaderStageKind::Compute | ShaderStageKind::Vertex => options.bind_group,
        ShaderStageKind::Fragment => options.fragment_bind_group,
    };

    let frag_varyings: Vec<&VaryingMeta> = entry_meta
        .args
        .iter()
        .filter_map(|a| match a {
            ShaderArgKind::FragmentInput(v) => Some(v),
            _ => None,
        })
        .collect();
    let frag_locations =
        assign_varying_locations(frag_varyings.into_iter(), &options.varying_locations);
    let mut frag_var_cursor = 0usize;

    let mut graphics = LirGraphicsMeta {
        early_fragment_tests: entry_meta.early_fragment_tests,
        ..Default::default()
    };
    let mut bindings = Vec::new();
    let mut used_bindings = BTreeSet::new();
    let mut used_samp_slots = BTreeSet::new();
    let mut used_color_inputs = BTreeSet::new();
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
        let param_ty = prepared.entry.param_tys.get(i).copied();
        match arg_kind {
            ShaderArgKind::Builtin(b) => {
                if *b == AirBuiltin::RenderTargetArrayIndex {
                    graphics.uses_layer = true;
                }
                if i < entry_param_kinds.len() {
                    if (entry_meta.stage == ShaderStageKind::Fragment || b.is_subgroup())
                        && !gscan.referenced_args.contains(&arg_val_id)
                    {
                        entry_param_kinds[i] = LirParamKind::DisabledFc;
                    } else {
                        entry_param_kinds[i] = LirParamKind::Builtin(*b);
                    }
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
                            push_ssbo_kind: PushSsboKind::U32,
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
                let has_write = is_atomic
                    || is_written
                    || (mem_usage.has_unknown_write_provenance
                        && meta.addr_space == 1
                        && meta.is_writable);
                if entry_meta.stage == ShaderStageKind::Vertex
                    && has_write
                    && !options.has_vertex_stores_and_atomics
                {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingVertexStores,
                        shader_name,
                        "vertex shader buffer stores or atomics require caps.has_vertex_stores_and_atomics",
                    )
                    .into_error());
                }
                let read_only = !has_write;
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
                    push_ssbo_kind: PushSsboKind::U32,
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
                if !gscan.used_textures.contains(&arg_val_id) {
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
                let is_depth = tm.sample_kind == TextureSampleKind::Depth
                    || gscan.depth_textures.contains(&arg_val_id);
                let is_storage = !is_depth
                    && (matches!(tm.access, TextureAccess::Write | TextureAccess::ReadWrite)
                        || gscan.written_textures.contains(&arg_val_id));
                if entry_meta.stage == ShaderStageKind::Vertex
                    && is_storage
                    && !options.has_vertex_stores_and_atomics
                {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingVertexStores,
                        shader_name,
                        "vertex shader storage texture writes require caps.has_vertex_stores_and_atomics",
                    )
                    .into_error());
                }
                let root = RootId(root_seq);
                root_seq += 1;
                let binding_idx = TEX_BIND_BASE + tm.slot;
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: binding_idx,
                    space: PtrSpace::Image,
                    read_only: !is_storage,
                    atomic: false,
                    elem_kind: StorageElemKind::U32,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                    push_ssbo_kind: PushSsboKind::U32,
                })?;
                graphics.textures.push(LirTextureMeta {
                    root,
                    group: bind_group,
                    binding: binding_idx,
                    metal_slot: tm.slot,
                    dim: tm.dim,
                    sample_kind: if is_depth {
                        TextureSampleKind::Depth
                    } else {
                        tm.sample_kind
                    },
                    access: tm.access,
                    is_storage,
                    name: tm.arg_name.clone(),
                });
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::Binding(root);
                }
                entry_ptr_meta.insert(
                    arg_val_id,
                    TrackedPtrMeta {
                        space: PtrSpace::Image,
                        root: PtrRoot::Arg(root),
                        access: if is_storage {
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
                if !gscan.used_samplers.contains(&arg_val_id) {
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
                used_samp_slots.insert(sm.slot);
                let binding_idx = SAMP_BIND_BASE + sm.slot;
                let comparison = gscan.comparison_samplers.contains(&arg_val_id);
                register_binding(LirBinding {
                    root,
                    group: bind_group,
                    binding: binding_idx,
                    space: PtrSpace::Sampler,
                    read_only: true,
                    atomic: false,
                    elem_kind: StorageElemKind::U32,
                    immediate_bytes: None,
                    push_ssbo_eligible: false,
                    push_ssbo_kind: PushSsboKind::U32,
                })?;
                graphics.samplers.push(LirSamplerMeta {
                    root,
                    group: bind_group,
                    binding: binding_idx,
                    metal_slot: sm.slot,
                    comparison,
                    is_constexpr: false,
                    state: None,
                    name: sm.arg_name.clone(),
                });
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
                if !options.has_ray_query {
                    return Err(Air2Refusal::new(
                        RefusalReason::UnsupportedRayTracing,
                        shader_name,
                        "acceleration_structure parameter requires caps.has_ray_query",
                    )
                    .into_error());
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
                    push_ssbo_kind: PushSsboKind::U32,
                })?;
                graphics.accel_structs.push(LirAccelStructMeta {
                    root,
                    group: bind_group,
                    binding: am.slot,
                    metal_slot: am.slot,
                    is_instance: am.is_instance,
                    name: am.arg_name.clone(),
                });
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
                let is_bool = param_ty.is_some_and(|t| is_air_bool_scalar_or_vec(air, t));
                let is_signed = !is_bool && is_signed_metal_type_name(&vi.arg_type_name);
                graphics.vertex_inputs.push(LirVertexInputInfo {
                    location: vi.location,
                    name: vi.arg_name.clone(),
                    type_name: vi.arg_type_name.clone(),
                    is_bool,
                    is_signed,
                });
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::VertexInput {
                        location: vi.location,
                        is_bool,
                        is_signed,
                    };
                }
            }
            ShaderArgKind::FragmentInput(fi) => {
                let location = frag_locations[frag_var_cursor];
                frag_var_cursor += 1;
                let is_int = param_ty.is_some_and(|t| is_air_int_scalar_or_vec(air, t));
                let is_bool = param_ty.is_some_and(|t| is_air_bool_scalar_or_vec(air, t));
                let eff_interp = if is_int || is_bool {
                    InterpolationMode::Flat
                } else {
                    fi.interpolation
                };
                graphics.varyings.push(LirVaryingInfo {
                    user_tag: fi.user_tag.clone(),
                    name: fi.arg_name.clone(),
                    location,
                    interpolation: eff_interp,
                    sampling: fi.sampling,
                    is_bool,
                    is_int,
                    type_name: fi.arg_type_name.clone(),
                });
                let unused = fi.unused && !gscan.referenced_args.contains(&arg_val_id);
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::FragmentInput {
                        location,
                        user_tag: fi.user_tag.clone(),
                        interpolation: eff_interp,
                        sampling: fi.sampling,
                        is_bool,
                        is_int,
                        unused,
                    };
                }
            }
            ShaderArgKind::RenderTargetInput {
                index,
                arg_type_name,
                arg_name,
            } => {
                if !options.allow_framebuffer_fetch {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingFramebufferFetch,
                        shader_name,
                        format!(
                            "fragment [[color({index})]] framebuffer fetch is unavailable on target"
                        ),
                    )
                    .into_error());
                }
                if *index >= 8 {
                    return Err(AirError::Lower(format!(
                        "fragment color input attachment index {index} out of range (max 8)"
                    )));
                }
                if !used_color_inputs.insert(*index) {
                    return Err(AirError::Lower(format!(
                        "duplicate fragment color input attachment index {index}"
                    )));
                }
                let root = RootId(root_seq);
                root_seq += 1;
                let is_int = param_ty.is_some_and(|t| is_air_int_scalar_or_vec(air, t));
                let is_signed = is_int && is_signed_metal_type_name(arg_type_name);
                let binding_idx = INPUT_ATT_BIND_BASE + *index;
                graphics.color_inputs.push(LirColorInputMeta {
                    root,
                    index: *index,
                    group: bind_group,
                    binding: binding_idx,
                    is_signed,
                    is_int,
                    name: arg_name.clone(),
                    type_name: arg_type_name.clone(),
                });
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::RenderTargetInput {
                        index: *index,
                        root,
                        is_signed,
                        is_int,
                    };
                }
            }
            ShaderArgKind::Unused => {
                if i < entry_param_kinds.len() {
                    entry_param_kinds[i] = LirParamKind::DisabledFc;
                }
                if param_ty.is_some_and(|t| matches!(air.get_type(t), Ok(AirType::Pointer { .. }))) {
                    entry_ptr_meta.insert(
                        arg_val_id,
                        TrackedPtrMeta {
                            space: PtrSpace::Null,
                            root: PtrRoot::DisabledFc,
                            access: PtrAccess::ReadOnly,
                            const_offset: Some(0),
                        },
                    );
                }
            }
        }
    }

    let mut gv_roots = HashMap::new();
    // Bind referenced `!air.sampler_states` constexpr sampler globals to free sampler slots.
    let mut next_cs_slot = 0u32;
    for cs in &entry_meta.constexpr_samplers {
        if !gscan.used_samplers.contains(&cs.global_val_id) {
            continue;
        }
        while used_samp_slots.contains(&next_cs_slot) {
            next_cs_slot += 1;
        }
        if next_cs_slot >= 16 {
            return Err(AirError::Lower(
                "constexpr sampler allocation exceeded 16 sampler slots".to_string(),
            ));
        }
        let slot = next_cs_slot;
        used_samp_slots.insert(slot);
        next_cs_slot += 1;
        let root = RootId(root_seq);
        root_seq += 1;
        let binding_idx = SAMP_BIND_BASE + slot;
        let comparison = gscan.comparison_samplers.contains(&cs.global_val_id);
        register_binding(LirBinding {
            root,
            group: bind_group,
            binding: binding_idx,
            space: PtrSpace::Sampler,
            read_only: true,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        })?;
        graphics.samplers.push(LirSamplerMeta {
            root,
            group: bind_group,
            binding: binding_idx,
            metal_slot: slot,
            comparison,
            is_constexpr: true,
            state: cs.state,
            name: cs.name.clone(),
        });
        gv_roots.insert(cs.global_val_id, root);
        entry_ptr_meta.insert(
            cs.global_val_id,
            TrackedPtrMeta {
                space: PtrSpace::Sampler,
                root: PtrRoot::Arg(root),
                access: PtrAccess::ReadOnly,
                const_offset: Some(0),
            },
        );
    }

    let referenced = collect_referenced_module_values(air, &prepared.entry, &prepared.helpers);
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
        stage: entry_meta.stage,
        pointer_model: options.pointer_model,
        has_int64: options.has_int64,
        gv_roots,
        select_roots: Vec::new(),
        type_cache: LirTypeCache::default(),
    };

    let ret_air_fields: Vec<TypeId> = match air.get_type(prepared.entry.ret_ty) {
        Ok(AirType::Struct { fields, .. }) => fields.clone(),
        Ok(AirType::Void) | Err(_) => Vec::new(),
        Ok(_) => vec![prepared.entry.ret_ty],
    };
    let v_varyings: Vec<&VaryingMeta> = entry_meta
        .outputs
        .iter()
        .filter_map(|o| match &o.kind {
            StageOutputKind::VertexVarying(v) => Some(v),
            _ => None,
        })
        .collect();
    let v_locations = assign_varying_locations(v_varyings.into_iter(), &options.varying_locations);
    let mut v_cursor = 0usize;

    let mut stage_outputs = Vec::new();
    for out_meta in &entry_meta.outputs {
        let v_loc_for_this = if matches!(out_meta.kind, StageOutputKind::VertexVarying(_)) {
            let l = v_locations[v_cursor];
            v_cursor += 1;
            Some(l)
        } else {
            None
        };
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
        let fty = ret_air_fields.get(out_meta.field_index).copied();
        let mut assigned_loc = None;
        let mut is_bool = false;
        let mut is_signed = false;
        let mut wrap_scalar_array = false;
        let mut eff_kind = out_meta.kind.clone();
        match &out_meta.kind {
            StageOutputKind::Layer => {
                graphics.uses_layer = true;
            }
            StageOutputKind::ClipDistance { count } => {
                if !options.has_clip_distance {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingClipDistance,
                        shader_name,
                        "vertex [[clip_distance]] requires caps.has_clip_distance",
                    )
                    .into_error());
                }
                let (eff_count, is_scalar) = match fty.and_then(|t| air.get_type(t).ok()) {
                    Some(AirType::Array { len, .. }) => (*len as u32, false),
                    _ => ((*count).max(1), true),
                };
                if eff_count == 0 || eff_count > 8 {
                    return Err(AirError::Lower(format!(
                        "clip_distance count {eff_count} out of Vulkan range 1..=8"
                    )));
                }
                graphics.clip_distance_count = eff_count;
                wrap_scalar_array = is_scalar;
                eff_kind = StageOutputKind::ClipDistance { count: eff_count };
            }
            StageOutputKind::VertexVarying(vm) => {
                let loc = v_loc_for_this.expect("varying location computed");
                let is_int = fty.is_some_and(|t| is_air_int_scalar_or_vec(air, t));
                is_bool = fty.is_some_and(|t| is_air_bool_scalar_or_vec(air, t));
                let eff_interp = if is_int || is_bool {
                    InterpolationMode::Flat
                } else {
                    vm.interpolation
                };
                assigned_loc = Some(loc);
                graphics.varyings.push(LirVaryingInfo {
                    user_tag: vm.user_tag.clone(),
                    name: vm.arg_name.clone(),
                    location: loc,
                    interpolation: eff_interp,
                    sampling: vm.sampling,
                    is_bool,
                    is_int,
                    type_name: vm.arg_type_name.clone(),
                });
            }
            StageOutputKind::RenderTarget {
                index,
                dual_source_index,
                arg_type_name,
                arg_name,
            } => {
                is_bool = fty.is_some_and(|t| is_air_bool_scalar_or_vec(air, t));
                is_signed = !is_bool && is_signed_metal_type_name(arg_type_name);
                assigned_loc = Some(*index);
                graphics.color_outputs.push(LirColorOutputInfo {
                    location: *index,
                    dual_source_index: *dual_source_index,
                    name: arg_name.clone(),
                    type_name: arg_type_name.clone(),
                    is_bool,
                    is_signed,
                });
            }
            StageOutputKind::FragDepth => {
                graphics.writes_depth = true;
            }
            StageOutputKind::FragStencil => {
                graphics.writes_stencil = true;
                if !options.allow_stencil_export {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingStencilExport,
                        shader_name,
                        "fragment [[stencil]] export requires caps.has_stencil_export",
                    )
                    .into_error());
                }
            }
            _ => {}
        }
        stage_outputs.push(LirStageOutput {
            field_index: out_meta.field_index,
            kind: eff_kind,
            location: assigned_loc,
            is_bool,
            is_signed,
            wrap_scalar_array,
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
            if matches!(
                meta.root,
                PtrRoot::Global(_) | PtrRoot::FuncConst(_)
            ) || meta.space == PtrSpace::Sampler
            {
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
            options.has_ray_query,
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
        options.has_ray_query,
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
        graphics,
        globals,
        select_roots: state.select_roots,
        immediate_slot,
        function_constants: used_fc_ids.into_iter().collect(),
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
        funcs,
    };
    crate::vft_inline::expand_closed_vft_dispatches(&mut module)?;
    classify_push_ssbo_and_flags(&mut module, options);
    if air
        .functions
        .iter()
        .any(|f| !f.blocks.is_empty() && f.name.ends_with(".MTL_VISIBLE_FN_REF"))
    {
        module.shader_flags |= air2_core::SHADER_FLAG_USES_VFT;
    }
    crate::vft_inline::check_module_lir_node_budget(&module)?;
    Ok(module)
}
