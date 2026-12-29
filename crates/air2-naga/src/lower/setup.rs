// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Naga buffer, builtin, immediate, and module-global setup delegating shared AIR analyses
//! to `air2-lower`.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{AirBuiltin, AirType, KernelArgMeta, TypeId, ValueId};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::error::AirError;
use air2_core::graphics_ir::{ShaderArgKind, ShaderStageKind};
use air2_core::refusal::{Air2Refusal, RefusalReason};
use air2_lower::{MemoryUsagePrescan, ParamAlignHint, StorageElemKind};

use super::{
    add_type, BufferBindingInfo, ByteOffset, ImmediateBufferInfo, LowerCtx, PtrBase, PtrInfo,
    MAX_ALLOCA_BYTES, MAX_TOTAL_CONST_GLOBAL_WORDS,
};

impl<'a> LowerCtx<'a> {
    fn helper_param_align_hints(&self) -> HashMap<ValueId, ParamAlignHint> {
        if !self.is_helper_fn {
            return HashMap::new();
        }
        let mut hints = HashMap::new();
        for i in 0..self.func.param_tys.len() {
            let vid = self.func.arg_value_base + i;
            if let Some(p) = self.ptr_info.get(&vid) {
                let h = match p.offset {
                    ByteOffset::Const(c) => ParamAlignHint::Const(c),
                    ByteOffset::WordDynamic(_) => ParamAlignHint::WordAligned,
                    ByteOffset::Dynamic(_) => ParamAlignHint::Unknown,
                };
                hints.insert(vid, h);
            }
        }
        hints
    }

    pub(super) fn is_ptr_word_aligned(&self, ptr: ValueId, align: u32) -> bool {
        air2_lower::is_ptr_word_aligned(&self.ptr_align4, &self.ptr_misaligned4, ptr, align)
    }

    pub(super) fn analyze_immediate_candidates(
        &self,
        mem_usage: &MemoryUsagePrescan,
    ) -> HashMap<ValueId, u32> {
        air2_lower::analyze_immediate_candidates(
            self.air,
            self.func,
            self.entry_meta,
            self.fc_map,
            &self.options.function_constants,
            self.options.emit_overrides_for_unspecified,
            self.options.max_immediate_bytes,
            mem_usage,
        )
    }

    pub(super) fn compute_ptr_align4(&self) -> (BTreeSet<ValueId>, BTreeSet<ValueId>) {
        let hints = self.helper_param_align_hints();
        air2_lower::compute_ptr_align4(
            self.air,
            self.func,
            &self.val_def_inst,
            self.is_helper_fn,
            &hints,
        )
    }

    pub(super) fn prescan_memory_usage(&self) -> MemoryUsagePrescan {
        air2_lower::prescan_memory_usage(
            self.air,
            self.func,
            self.helpers,
            &self.ptr_align4,
            &self.ptr_misaligned4,
        )
    }

    pub(super) fn analyze_storage_elem_kinds(
        &self,
        mem_usage: &MemoryUsagePrescan,
    ) -> HashMap<ValueId, StorageElemKind> {
        let hints = self.helper_param_align_hints();
        air2_lower::analyze_storage_elem_kinds(
            self.air,
            self.func,
            &self.val_def_inst,
            self.entry_meta,
            self.fc_map,
            &self.options.function_constants,
            self.options.emit_overrides_for_unspecified,
            self.use_native_f16() && self.options.has_storage_16bit,
            self.is_helper_fn,
            &hints,
            &self.immediate_candidates,
            mem_usage,
        )
    }

    pub(super) fn is_coalesced_subword_vector(&self, elem: TypeId, len: u32) -> bool {
        air2_lower::is_coalesced_subword_vector(self.air, elem, len)
    }

    pub(crate) fn is_fc_predicate_statically_false(&self, pred_gv: ValueId) -> bool {
        air2_lower::is_fc_predicate_statically_false(
            self.fc_map,
            &self.options.function_constants,
            self.options.emit_overrides_for_unspecified,
            pred_gv,
        )
    }

    pub(crate) fn setup_single_buffer_arg(
        &mut self,
        arg_val_id: ValueId,
        meta: &KernelArgMeta,
        bind_group: u32,
        mem_usage: &MemoryUsagePrescan,
        used_slots: &mut BTreeSet<u32>,
    ) -> Result<(), AirError> {
        let accessed_roots = &mem_usage.accessed;
        let written_roots = &mem_usage.written;
        let atomic_roots = &mem_usage.atomic;
        if let Some(pred_gv) = meta.fc_predicate_global {
            if let Some(fc) = self.fc_map.get(&pred_gv) {
                self.used_fc_ids.insert(fc.spec_id);
            }
            if self.is_fc_predicate_statically_false(pred_gv) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
        }
        let param_idx = arg_val_id.saturating_sub(self.func.arg_value_base);
        if let Some(&pty) = self.func.param_tys.get(param_idx) {
            if let Ok(AirType::Pointer { addr_space, .. }) = self.air.get_type(pty) {
                if (meta.addr_space == 3) != (*addr_space == 3) {
                    return Err(AirError::Lower(format!(
                        "buffer parameter {} address space metadata ({}) disagrees with pointer addrspace({})",
                        param_idx, meta.addr_space, addr_space
                    )));
                }
            }
        }
        if meta.addr_space == 3 {
            // Dynamic threadgroup shared memory pointer parameter.
            if !accessed_roots.contains(&arg_val_id) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
            self.has_user_workgroup_mem = true;
            let lower_opts = self.options.to_air_lower_options();
            let max_wg_bytes = lower_opts.effective_max_workgroup_memory();
            let bytes =
                air2_lower::resolved_dyn_tg_alloc_bytes_for(&lower_opts, &self.func.name)?;
            self.total_workgroup_bytes = self
                .total_workgroup_bytes
                .checked_add(bytes)
                .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
            if self.total_workgroup_bytes > max_wg_bytes {
                return Err(Air2Refusal::new(
                    RefusalReason::WorkgroupLimitExceeded,
                    &self.func.name,
                    format!(
                        "total workgroup memory {} exceeds {max_wg_bytes} bytes",
                        self.total_workgroup_bytes
                    ),
                )
                .with_capability("maxComputeSharedMemorySize")
                .into_error());
            }
            let words = (bytes / 4).max(1);
            let is_atomic =
                atomic_roots.contains(&arg_val_id) || mem_usage.has_unknown_atomic_provenance;
            let elem_ty = if is_atomic {
                add_type(
                    &mut self.module,
                    naga::TypeInner::Atomic(naga::Scalar::U32),
                    None,
                )
            } else {
                self.ty_u32
            };
            let arr_ty = add_type(
                &mut self.module,
                naga::TypeInner::Array {
                    base: elem_ty,
                    size: naga::ArraySize::Constant(NonZeroU32::new(words).expect("non-zero")),
                    stride: 4,
                },
                None,
            );
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("tg_dyn_slot_{}", meta.slot)),
                    space: naga::AddressSpace::WorkGroup,
                    binding: None,
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            let base = PtrBase::Workgroup {
                global: gv,
                atomic: is_atomic,
            };
            self.ptr_bases.insert(arg_val_id, base);
            self.ptr_info
                .insert(arg_val_id, PtrInfo::single(base, ByteOffset::Const(0)));
        } else {
            // Storage buffer (addrspace 1 = device, addrspace 2 = constant).
            if !used_slots.insert(meta.slot) {
                return Err(AirError::Lower(format!(
                    "duplicate buffer binding slot {}",
                    meta.slot
                )));
            }
            // Omit unreferenced Metal buffer arguments so shaders with dead scalar or
            // optional buffer parameters stay within WebGPU maxStorageBuffersPerShaderStage.
            if !accessed_roots.contains(&arg_val_id) {
                self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
                self.ptr_info.insert(
                    arg_val_id,
                    PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
                );
                return Ok(());
            }
            // Opt-in promotion of a small read-only `constant` (`addr_space == 2`) buffer
            // into Naga `AddressSpace::Immediate` (max one immediate block per entry point).
            if self.immediate_buffer.is_none() {
                if let Some(&imm_bytes) = self.immediate_candidates.get(&arg_val_id) {
                    let num_words = imm_bytes / 4;
                    let members: Vec<naga::StructMember> = (0..num_words)
                        .map(|w| naga::StructMember {
                            name: Some(format!("w{w}")),
                            ty: self.ty_u32,
                            binding: None,
                            offset: w * 4,
                        })
                        .collect();
                    let imm_struct_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Struct {
                            members,
                            span: imm_bytes,
                        },
                        Some(format!("ImmediateBuf{}", meta.slot)),
                    );
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(format!("imm_buf_{}", meta.slot)),
                            space: naga::AddressSpace::Immediate,
                            binding: None,
                            ty: imm_struct_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    self.used_capabilities |= naga::valid::Capabilities::IMMEDIATES;
                    self.immediate_buffer = Some(ImmediateBufferInfo {
                        slot: meta.slot,
                        size_bytes: imm_bytes,
                    });
                    let base = PtrBase::Immediate {
                        global: gv,
                        num_words,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info
                        .insert(arg_val_id, PtrInfo::single(base, ByteOffset::Const(0)));
                    return Ok(());
                }
            }
            let elem_kind = self
                .storage_elem_kinds
                .get(&arg_val_id)
                .copied()
                .unwrap_or(StorageElemKind::U32);
            let proven_atomic = elem_kind == StorageElemKind::U32 && atomic_roots.contains(&arg_val_id);
            let is_atomic = elem_kind == StorageElemKind::U32
                && (proven_atomic
                    || (mem_usage.has_unknown_atomic_provenance
                        && meta.addr_space == 1
                        && meta.is_writable));
            let is_written = written_roots.contains(&arg_val_id);
            let has_write = is_atomic
                || is_written
                || (mem_usage.has_unknown_write_provenance
                    && meta.addr_space == 1
                    && meta.is_writable);
            // WebGPU WGSL forbids writable storage buffers in vertex shaders; Vulkan SPIR-V
            // allows them only when `vertexPipelineStoresAndAtomics` (`allow_vertex_stores`) is set.
            let allow_vs_store =
                self.options.allow_vertex_stores && self.options.allow_non_wgsl_builtins;
            let vertex_ro = self.entry_meta.stage == ShaderStageKind::Vertex && !allow_vs_store;
            if vertex_ro && (proven_atomic || is_written) {
                return Err(Air2Refusal::new(
                    RefusalReason::MissingVertexStores,
                    &self.func.name,
                    "vertex shader storage buffer is read-only without vertexPipelineStoresAndAtomics",
                )
                .into_error());
            }
            let read_only = vertex_ro || !has_write;
            let access = if read_only {
                naga::StorageAccess::LOAD
            } else {
                naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            };
            let arr_ty = match elem_kind {
                StorageElemKind::U32 => {
                    if is_atomic && !read_only {
                        self.ty_arr_atomic_u32_dyn
                    } else {
                        self.ty_arr_u32_dyn
                    }
                }
                StorageElemKind::Vec2U32 => self.ensure_ty_arr_vec2_u32_dyn(),
                StorageElemKind::Vec4U32 => self.ensure_ty_arr_vec4_u32_dyn(),
                StorageElemKind::F16 => self.ensure_ty_arr_f16_dyn(),
            };
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("buf_{}", meta.slot)),
                    space: naga::AddressSpace::Storage { access },
                    binding: Some(naga::ResourceBinding {
                        group: bind_group,
                        binding: meta.slot,
                    }),
                    ty: arr_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            self.binding_infos.push(BufferBindingInfo {
                group: bind_group,
                binding: meta.slot,
                read_only,
                atomic: is_atomic && !read_only,
            });
            if self.options.max_storage_buffers_per_stage > 0
                && self.binding_infos.len() > self.options.max_storage_buffers_per_stage as usize
            {
                return Err(Air2Refusal::new(
                    RefusalReason::StorageBufferLimitExceeded,
                    &self.func.name,
                    format!(
                        "active storage buffer count {} exceeds target limit {}",
                        self.binding_infos.len(),
                        self.options.max_storage_buffers_per_stage
                    ),
                )
                .into_error());
            }
            let base = PtrBase::Storage {
                global: gv,
                atomic: is_atomic && !read_only,
                read_only,
                elem: elem_kind,
            };
            self.ptr_bases.insert(arg_val_id, base);
            self.ptr_info
                .insert(arg_val_id, PtrInfo::single(base, ByteOffset::Const(0)));
        }
        Ok(())
    }

    pub(super) fn make_vec3_u32_const(
        &mut self,
        name: &str,
        v: [u32; 3],
    ) -> naga::Handle<naga::Expression> {
        let gx = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[0])),
            naga::Span::UNDEFINED,
        );
        let gy = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[1])),
            naga::Span::UNDEFINED,
        );
        let gz = self.module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(v[2])),
            naga::Span::UNDEFINED,
        );
        let gvec = self.module.global_expressions.append(
            naga::Expression::Compose {
                ty: self.ty_vec3_u32,
                components: vec![gx, gy, gz],
            },
            naga::Span::UNDEFINED,
        );
        let c = self.module.constants.append(
            naga::Constant {
                name: Some(name.to_string()),
                ty: self.ty_vec3_u32,
                init: gvec,
            },
            naga::Span::UNDEFINED,
        );
        self.add_pre_emit(naga::Expression::Constant(c))
    }

    pub(super) fn uses_virtual_simdgroup_builtins(&self) -> bool {
        self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline
            || self.use_fast_mma_scratchpad
    }

    pub(super) fn estimate_pre_mma_workgroup_bytes(&self) -> u32 {
        let mut total = 0u32;
        for arg_kind in &self.entry_meta.args {
            let ShaderArgKind::Buffer(meta) = arg_kind else {
                continue;
            };
            if meta.addr_space != 3 {
                continue;
            }
            if let Some(pred_gv) = meta.fc_predicate_global {
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            let max_wg_bytes = self.options.effective_max_workgroup_memory();
            let bytes = self.options.dynamic_threadgroup_bytes.clamp(4, max_wg_bytes);
            total = total.saturating_add(bytes);
        }
        let referenced = self.collect_referenced_module_values();
        for gv in &self.air.globals {
            if gv.addr_space != 3
                || !referenced.contains(&gv.value_id)
                || self.fc_map.contains_key(&gv.value_id)
            {
                continue;
            }
            if let Ok((sz, _)) = self.air.type_layout(gv.value_ty, 0) {
                total = total.saturating_add(sz);
            }
        }
        total
    }

    pub(super) fn compute_use_fast_mma_scratchpad(&self) -> bool {
        if !self.has_simdgroup_matrix || self.options.local_size_spec_id_base != 0 {
            return false;
        }
        match self.options.effective_matrix_tier() {
            SubgroupMatrixTier::Baseline => true,
            SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                let pre_wg_bytes = self.estimate_pre_mma_workgroup_bytes();
                let max_sgs = self.workgroup_max_simdgroups();
                let Some(dual_bytes) =
                    max_sgs.checked_mul(super::MMA_DUAL_VEC2S * super::MMA_VEC2_BYTES)
                else {
                    return false;
                };
                pre_wg_bytes.saturating_add(dual_bytes) <= super::WEBGPU_MIN_WG_MEM
            }
            SubgroupMatrixTier::SubgroupMatrix => false,
        }
    }

    pub(crate) fn get_or_add_builtin(
        &mut self,
        builtin: AirBuiltin,
        param_ty: TypeId,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let virtual_sg = self.uses_virtual_simdgroup_builtins();
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2]);
        let base_expr = match builtin {
            AirBuiltin::WorkgroupSize => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    self.make_vec3_u32_const("workgroup_size_val", self.options.workgroup_size)
                }
            }
            AirBuiltin::GridSize => {
                if let Some(grid) = self.options.grid_size {
                    self.make_vec3_u32_const("grid_size_val", grid)
                } else {
                    self.ensure_naga_builtin_arg(AirBuiltin::NumWorkgroups)?
                }
            }
            AirBuiltin::LocalInvocationId if self.flatten_workgroup_1d => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::GlobalInvocationId if self.flatten_workgroup_1d => {
                let _ = self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupId)?;
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupLocalInvocationId | AirBuiltin::QuadgroupId => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::QuadgroupSize => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(4)))
            }
            AirBuiltin::NumQuadgroups => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nq = wg_total.div_ceil(4).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nq)))
                }
            }
            AirBuiltin::SubgroupLocalInvocationId | AirBuiltin::SubgroupId if virtual_sg => {
                self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
            }
            AirBuiltin::SubgroupSize if virtual_sg => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)))
            }
            AirBuiltin::NumSubgroups if virtual_sg => {
                if self.options.local_size_spec_id_base != 0 {
                    self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupSize)?
                } else {
                    let nsg = wg_total.div_ceil(32).max(1);
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(nsg)))
                }
            }
            other => self.ensure_naga_builtin_arg(other)?,
        };

        let _ = param_ty;
        Ok(base_expr)
    }

    pub(super) fn ensure_naga_builtin_arg(
        &mut self,
        builtin: AirBuiltin,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let Some(&h) = self.builtin_args.get(&builtin) {
            return Ok(h);
        }
        if let Some(expr) = self.ensure_graphics_builtin_arg(builtin)? {
            return Ok(expr);
        }
        let (nb, ty, name) = match builtin {
            AirBuiltin::GlobalInvocationId => (
                naga::BuiltIn::GlobalInvocationId,
                self.ty_vec3_u32,
                "global_id",
            ),
            AirBuiltin::LocalInvocationId => (
                naga::BuiltIn::LocalInvocationId,
                self.ty_vec3_u32,
                "local_id",
            ),
            AirBuiltin::WorkgroupId => (naga::BuiltIn::WorkGroupId, self.ty_vec3_u32, "group_id"),
            AirBuiltin::WorkgroupSize => (
                naga::BuiltIn::WorkGroupSize,
                self.ty_vec3_u32,
                "workgroup_size",
            ),
            AirBuiltin::NumWorkgroups => (
                naga::BuiltIn::NumWorkGroups,
                self.ty_vec3_u32,
                "num_groups",
            ),
            AirBuiltin::LocalInvocationIndex => (
                naga::BuiltIn::LocalInvocationIndex,
                self.ty_u32,
                "local_idx",
            ),
            AirBuiltin::SubgroupLocalInvocationId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (
                    naga::BuiltIn::SubgroupInvocationId,
                    self.ty_u32,
                    "sg_lane_id",
                )
            }
            AirBuiltin::SubgroupSize => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupSize, self.ty_u32, "sg_size")
            }
            AirBuiltin::SubgroupId => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::SubgroupId, self.ty_u32, "sg_id")
            }
            AirBuiltin::NumSubgroups => {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                (naga::BuiltIn::NumSubgroups, self.ty_u32, "num_sgs")
            }
            _ => {
                return Err(AirError::Lower(
                    "internal builtin dispatch error".to_string(),
                ));
            }
        };

        let arg_idx = self.naga_fn.arguments.len() as u32;
        self.naga_fn.arguments.push(naga::FunctionArgument {
            name: Some(name.to_string()),
            ty,
            binding: Some(naga::Binding::BuiltIn(nb)),
        });
        let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
        self.builtin_args.insert(builtin, expr);
        Ok(expr)
    }

    pub(super) fn setup_module_globals(
        &mut self,
        mem_usage: &MemoryUsagePrescan,
    ) -> Result<(), AirError> {
        let referenced = self.collect_referenced_module_values();

        // Register function constant globals first.
        for (&gv_id, fc) in self.fc_map {
            if !referenced.contains(&gv_id) {
                continue;
            }
            self.used_fc_ids.insert(fc.spec_id);
            let base = PtrBase::FuncConst(fc.spec_id);
            self.ptr_bases.insert(gv_id, base);
            self.ptr_info
                .insert(gv_id, PtrInfo::single(base, ByteOffset::Const(0)));

            if self.options.emit_overrides_for_unspecified
                && !self.options.function_constants.contains_key(&fc.spec_id)
                && !self.fc_overrides.contains_key(&fc.spec_id)
            {
                let (ov_ty, init_lit) = if fc.is_air_bool {
                    (self.ty_bool, naga::Literal::Bool(false))
                } else {
                    match self.air.get_type(fc.value_ty)? {
                        AirType::Int(1) => (self.ty_bool, naga::Literal::Bool(false)),
                        AirType::Float | AirType::Half | AirType::BFloat => {
                            (self.ty_f32, naga::Literal::F32(0.0))
                        }
                        _ => (self.ty_u32, naga::Literal::U32(0)),
                    }
                };
                let init_expr = self
                    .module
                    .global_expressions
                    .append(naga::Expression::Literal(init_lit), naga::Span::UNDEFINED);
                let ov = self.module.overrides.append(
                    naga::Override {
                        name: Some(format!("fc_{}", fc.spec_id)),
                        id: Some(fc.spec_id as u16),
                        ty: ov_ty,
                        init: Some(init_expr),
                    },
                    naga::Span::UNDEFINED,
                );
                self.fc_overrides.insert(fc.spec_id, ov);
            }
        }

        // Declare referenced threadgroup (`addr_space == 3`) and constant LUT globals.
        for (gi, gv) in self.air.globals.iter().enumerate() {
            if !referenced.contains(&gv.value_id) {
                continue;
            }
            if self.ptr_bases.contains_key(&gv.value_id) {
                continue;
            }
            if gv.addr_space == 3 {
                if mem_usage.accessed.contains(&gv.value_id) {
                    self.has_user_workgroup_mem = true;
                }
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                let words = sz.div_ceil(4).max(1);
                let emitted_bytes = words
                    .checked_mul(4)
                    .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
                self.total_workgroup_bytes = self
                    .total_workgroup_bytes
                    .checked_add(emitted_bytes)
                    .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
                let max_wg_bytes = self.options.effective_max_workgroup_memory();
                if self.total_workgroup_bytes > max_wg_bytes {
                    return Err(Air2Refusal::new(
                        RefusalReason::WorkgroupLimitExceeded,
                        &self.func.name,
                        format!(
                            "threadgroup global '{}' pushes total workgroup memory past {max_wg_bytes} bytes",
                            gv.name
                        ),
                    )
                    .with_capability("maxComputeSharedMemorySize")
                    .into_error());
                }
                let is_atomic = mem_usage.atomic.contains(&gv.value_id)
                    || mem_usage.has_unknown_atomic_provenance;
                let elem_ty = if is_atomic {
                    add_type(
                        &mut self.module,
                        naga::TypeInner::Atomic(naga::Scalar::U32),
                        None,
                    )
                } else {
                    self.ty_u32
                };
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: elem_ty,
                        size: naga::ArraySize::Constant(NonZeroU32::new(words).expect("non-zero")),
                        stride: 4,
                    },
                    None,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("tg_{gi}")),
                        space: naga::AddressSpace::WorkGroup,
                        binding: None,
                        ty: arr_ty,
                        init: None,
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::Workgroup {
                    global: handle,
                    atomic: is_atomic,
                };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info
                    .insert(gv.value_id, PtrInfo::single(base, ByteOffset::Const(0)));
            } else if let Some(init_id) = gv.init_val {
                let (sz, _) = self.air.type_layout(gv.value_ty, 0)?;
                if sz > MAX_ALLOCA_BYTES {
                    return Err(AirError::Lower(format!(
                        "constant global '{}' size {sz} exceeds {MAX_ALLOCA_BYTES} bytes",
                        gv.name
                    )));
                }
                let word_count_est = sz.div_ceil(4).max(1) as usize;
                self.total_const_global_words = self
                    .total_const_global_words
                    .saturating_add(word_count_est);
                if self.total_const_global_words > MAX_TOTAL_CONST_GLOBAL_WORDS {
                    return Err(AirError::Lower(
                        "cumulative constant global word budget exceeded".to_string(),
                    ));
                }
                let mut bytes = vec![0u8; sz.max(4) as usize];
                air2_lower::serialize_const_bytes(self.air, init_id, gv.value_ty, &mut bytes, 0, 0)?;
                let words: Vec<u32> = bytes
                    .chunks(4)
                    .map(|c| {
                        let mut b = [0u8; 4];
                        b[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect();
                let word_count = words.len() as u32;
                let arr_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Array {
                        base: self.ty_u32,
                        size: naga::ArraySize::Constant(
                            NonZeroU32::new(word_count).expect("non-zero"),
                        ),
                        stride: 4,
                    },
                    None,
                );
                let mut comps = Vec::with_capacity(words.len());
                for w in words {
                    comps.push(self.module.global_expressions.append(
                        naga::Expression::Literal(naga::Literal::U32(w)),
                        naga::Span::UNDEFINED,
                    ));
                }
                let init_expr = self.module.global_expressions.append(
                    naga::Expression::Compose {
                        ty: arr_ty,
                        components: comps,
                    },
                    naga::Span::UNDEFINED,
                );
                let handle = self.module.global_variables.append(
                    naga::GlobalVariable {
                        name: Some(format!("cg_{gi}")),
                        space: naga::AddressSpace::Private,
                        binding: None,
                        ty: arr_ty,
                        init: Some(init_expr),
                        memory_decorations: naga::MemoryDecorations::empty(),
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::PrivateConst { global: handle };
                self.ptr_bases.insert(gv.value_id, base);
                self.ptr_info
                    .insert(gv.value_id, PtrInfo::single(base, ByteOffset::Const(0)));
            }
        }
        Ok(())
    }

    pub(super) fn collect_referenced_module_values(&self) -> BTreeSet<ValueId> {
        air2_lower::collect_referenced_module_values(self.air, self.func, self.helpers)
    }
}
