// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Graphics entry argument, texture/sampler/color-input binding, and builtin lowering.

use std::collections::BTreeSet;

use air2_core::air_ir::{AirBuiltin, AirType, ValueId};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    is_signed_metal_type_name, InterpolationMode, ShaderArgKind, ShaderStageKind, TextureAccess,
    TextureDim, TextureSampleKind, VaryingMeta,
};
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air2naga::{add_type, sanitize_ident, ByteOffset, LowerCtx, PtrBase, PtrInfo};
use crate::lower::MemoryUsagePrescan;
use crate::raytracing::AccelStructBindingInfo;

use super::{
    assign_varying_locations, default_storage_format, ColorInputInfo, GraphicsPrescan,
    PendingColorInput, SamplerBindingInfo, TextureBindingInfo, VaryingInfo, VertexInputInfo,
    INPUT_ATT_BINDING_BASE, MAX_COLOR_ATTACHMENTS, SAMPLER_BINDING_BASE, SENTINEL_LOC_LAYER,
    TEXTURE_BINDING_BASE,
};

impl<'a> LowerCtx<'a> {
    pub(crate) fn setup_shader_args(
        &mut self,
        mem_usage: &MemoryUsagePrescan,
        gscan: &GraphicsPrescan,
    ) -> Result<(), AirError> {
        let bind_group = self.effective_bind_group();
        self.graphics.stage = self.entry_meta.stage;
        self.graphics.bind_group = bind_group;
        self.graphics.early_fragment_tests = self.entry_meta.early_fragment_tests;

        // Pre-compute deterministic varying locations for all FragmentInput args.
        let frag_varyings: Vec<&VaryingMeta> = self
            .entry_meta
            .args
            .iter()
            .filter_map(|a| match a {
                ShaderArgKind::FragmentInput(v) => Some(v),
                _ => None,
            })
            .collect();
        let frag_locations =
            assign_varying_locations(frag_varyings.into_iter(), &self.options.varying_locations);
        let mut frag_var_cursor = 0usize;

        let mut used_buf_slots: BTreeSet<u32> = BTreeSet::new();
        let mut used_tex_slots: BTreeSet<u32> = BTreeSet::new();
        let mut used_samp_slots: BTreeSet<u32> = BTreeSet::new();
        let mut used_color_input_slots: BTreeSet<u32> = BTreeSet::new();

        let args_meta = self.entry_meta.args.clone();
        for (i, arg_kind) in args_meta.iter().enumerate() {
            let arg_val_id = self.func.arg_value_base + i;
            let param_ty = self.func.param_tys[i];

            match arg_kind {
                ShaderArgKind::Buffer(meta) => {
                    self.setup_single_buffer_arg(
                        arg_val_id,
                        meta,
                        bind_group,
                        mem_usage,
                        &mut used_buf_slots,
                    )?;
                }
                ShaderArgKind::Texture(tm) => {
                    if let Some(pred_gv) = tm.fc_predicate_global {
                        if let Some(fc) = self.fc_map.get(&pred_gv) {
                            self.used_fc_ids.insert(fc.spec_id);
                        }
                        if self.is_fc_predicate_statically_false(pred_gv) {
                            self.bind_disabled_ptr(arg_val_id);
                            continue;
                        }
                    }
                    if !gscan.used_textures.contains(&arg_val_id) {
                        self.bind_disabled_ptr(arg_val_id);
                        continue;
                    }
                    if !used_tex_slots.insert(tm.slot) {
                        return Err(AirError::Lower(format!(
                            "duplicate texture binding slot {}",
                            tm.slot
                        )));
                    }

                    let is_depth = tm.sample_kind == TextureSampleKind::Depth
                        || gscan.depth_textures.contains(&arg_val_id);
                    let is_storage = !is_depth
                        && (matches!(tm.access, TextureAccess::Write | TextureAccess::ReadWrite)
                            || gscan.written_textures.contains(&arg_val_id));
                    if self.entry_meta.stage == ShaderStageKind::Vertex
                        && is_storage
                        && !self.options.allow_vertex_stores
                    {
                        return Err(Air2Refusal::new(
                            RefusalReason::MissingVertexStores,
                            &self.func.name,
                            "vertex shader storage texture writes require vertexPipelineStoresAndAtomics",
                        )
                        .into_error());
                    }

                    let (naga_dim, arrayed) = match tm.dim {
                        TextureDim::D1 => (naga::ImageDimension::D1, false),
                        TextureDim::D1Array => (naga::ImageDimension::D1, true),
                        TextureDim::D2 | TextureDim::D2Ms => (naga::ImageDimension::D2, false),
                        TextureDim::D2Array => (naga::ImageDimension::D2, true),
                        TextureDim::D3 => (naga::ImageDimension::D3, false),
                        TextureDim::Cube => {
                            if is_storage {
                                // WGSL/Vulkan storage textures have no Cube dim; use 2D array (6 faces).
                                (naga::ImageDimension::D2, true)
                            } else {
                                (naga::ImageDimension::Cube, false)
                            }
                        }
                        TextureDim::CubeArray => {
                            if is_storage {
                                (naga::ImageDimension::D2, true)
                            } else {
                                self.used_capabilities |=
                                    naga::valid::Capabilities::CUBE_ARRAY_TEXTURES;
                                (naga::ImageDimension::Cube, true)
                            }
                        }
                    };
                    let multi = tm.dim == TextureDim::D2Ms;

                    let (class, storage_format) = if is_depth {
                        (naga::ImageClass::Depth { multi }, None)
                    } else if is_storage {
                        let fmt = self
                            .options
                            .storage_texture_formats
                            .get(&tm.slot)
                            .copied()
                            .unwrap_or_else(|| default_storage_format(tm.sample_kind));
                        let access = if tm.access == TextureAccess::ReadWrite {
                            naga::StorageAccess::LOAD | naga::StorageAccess::STORE
                        } else {
                            naga::StorageAccess::STORE
                        };
                        (
                            naga::ImageClass::Storage {
                                format: fmt,
                                access,
                            },
                            Some(fmt),
                        )
                    } else {
                        let kind = match tm.sample_kind {
                            TextureSampleKind::Sint => naga::ScalarKind::Sint,
                            TextureSampleKind::Uint => naga::ScalarKind::Uint,
                            _ => naga::ScalarKind::Float,
                        };
                        (naga::ImageClass::Sampled { kind, multi }, None)
                    };

                    let img_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Image {
                            dim: naga_dim,
                            arrayed,
                            class,
                        },
                        None,
                    );
                    let binding = TEXTURE_BINDING_BASE + tm.slot;
                    let gv_name = if tm.arg_name.is_empty() {
                        format!("tex_{}", tm.slot)
                    } else {
                        format!("tex_{}_{}", tm.slot, sanitize_ident(&tm.arg_name))
                    };
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(gv_name),
                            space: naga::AddressSpace::Handle,
                            binding: Some(naga::ResourceBinding {
                                group: bind_group,
                                binding,
                            }),
                            ty: img_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::Texture {
                        global: gv,
                        dim: tm.dim,
                        sample_kind: if is_depth {
                            TextureSampleKind::Depth
                        } else {
                            tm.sample_kind
                        },
                        is_storage,
                        storage_format,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                    self.graphics.textures.push(TextureBindingInfo {
                        group: bind_group,
                        binding,
                        metal_slot: tm.slot,
                        dim: tm.dim,
                        sample_kind: if is_depth {
                            TextureSampleKind::Depth
                        } else {
                            tm.sample_kind
                        },
                        access: tm.access,
                        is_storage,
                        storage_format,
                        name: tm.arg_name.clone(),
                    });
                }
                ShaderArgKind::Sampler(sm) => {
                    if let Some(pred_gv) = sm.fc_predicate_global {
                        if let Some(fc) = self.fc_map.get(&pred_gv) {
                            self.used_fc_ids.insert(fc.spec_id);
                        }
                        if self.is_fc_predicate_statically_false(pred_gv) {
                            self.bind_disabled_ptr(arg_val_id);
                            continue;
                        }
                    }
                    if !gscan.used_samplers.contains(&arg_val_id) {
                        self.bind_disabled_ptr(arg_val_id);
                        continue;
                    }
                    if !used_samp_slots.insert(sm.slot) {
                        return Err(AirError::Lower(format!(
                            "duplicate sampler binding slot {}",
                            sm.slot
                        )));
                    }
                    let comparison = gscan.comparison_samplers.contains(&arg_val_id);
                    let samp_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Sampler { comparison },
                        None,
                    );
                    let binding = SAMPLER_BINDING_BASE + sm.slot;
                    let gv_name = if sm.arg_name.is_empty() {
                        format!("samp_{}", sm.slot)
                    } else {
                        format!("samp_{}_{}", sm.slot, sanitize_ident(&sm.arg_name))
                    };
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(gv_name),
                            space: naga::AddressSpace::Handle,
                            binding: Some(naga::ResourceBinding {
                                group: bind_group,
                                binding,
                            }),
                            ty: samp_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::Sampler {
                        global: gv,
                        comparison,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                    self.graphics.samplers.push(SamplerBindingInfo {
                        group: bind_group,
                        binding,
                        metal_slot: sm.slot,
                        comparison,
                        is_constexpr: false,
                        name: sm.arg_name.clone(),
                    });
                }
                ShaderArgKind::AccelerationStructure(am) => {
                    if let Some(pred_gv) = am.fc_predicate_global {
                        if let Some(fc) = self.fc_map.get(&pred_gv) {
                            self.used_fc_ids.insert(fc.spec_id);
                        }
                        if self.is_fc_predicate_statically_false(pred_gv) {
                            self.bind_disabled_ptr(arg_val_id);
                            continue;
                        }
                    }
                    if !self.options.allow_ray_query {
                        return Err(Air2Refusal::new(
                            RefusalReason::UnsupportedRayTracing,
                            &self.func.name,
                            "acceleration_structure parameter requires VK_KHR_ray_query",
                        )
                        .into_error());
                    }
                    if !used_buf_slots.insert(am.slot) {
                        return Err(AirError::Lower(format!(
                            "duplicate buffer/acceleration_structure binding slot {}",
                            am.slot
                        )));
                    }
                    self.used_capabilities |= naga::valid::Capabilities::RAY_QUERY;
                    let as_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::AccelerationStructure {
                            vertex_return: false,
                        },
                        None,
                    );
                    let gv_name = if am.arg_name.is_empty() {
                        format!("accel_{}", am.slot)
                    } else {
                        format!("accel_{}_{}", am.slot, sanitize_ident(&am.arg_name))
                    };
                    let gv = self.module.global_variables.append(
                        naga::GlobalVariable {
                            name: Some(gv_name),
                            space: naga::AddressSpace::Handle,
                            binding: Some(naga::ResourceBinding {
                                group: bind_group,
                                binding: am.slot,
                            }),
                            ty: as_ty,
                            init: None,
                            memory_decorations: naga::MemoryDecorations::empty(),
                        },
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::AccelStruct {
                        global: gv,
                        is_instance: am.is_instance,
                    };
                    self.ptr_bases.insert(arg_val_id, base);
                    self.ptr_info.insert(
                        arg_val_id,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                    self.graphics.accel_structs.push(AccelStructBindingInfo {
                        group: bind_group,
                        binding: am.slot,
                        metal_slot: am.slot,
                        is_instance: am.is_instance,
                        name: am.arg_name.clone(),
                    });
                }
                ShaderArgKind::VertexInput(vi) => {
                    let is_bool = self.is_air_bool_scalar_or_vec(param_ty);
                    let is_signed = !is_bool && is_signed_metal_type_name(&vi.arg_type_name);
                    let (naga_ty, components, scalar) =
                        self.lower_stage_io_type(param_ty, is_signed)?;
                    let arg_idx = self.naga_fn.arguments.len() as u32;
                    let aname = if vi.arg_name.is_empty() {
                        format!("attr_{}", vi.location)
                    } else {
                        format!("in_{}", sanitize_ident(&vi.arg_name))
                    };
                    self.naga_fn.arguments.push(naga::FunctionArgument {
                        name: Some(aname),
                        ty: naga_ty,
                        binding: Some(naga::Binding::Location {
                            location: vi.location,
                            interpolation: None,
                            sampling: None,
                            blend_src: None,
                            per_primitive: false,
                        }),
                    });
                    let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
                    self.arg_values.insert(arg_val_id, expr);
                    self.scope_stack[0].insert(arg_val_id, expr);
                    if is_bool {
                        self.bool_stage_in_args.insert(arg_val_id);
                    } else if is_signed {
                        self.signed_stage_in_args.insert(arg_val_id);
                    } else if self.use_native_f16() && self.is_half_scalar_or_vec(param_ty) {
                        self.half_stage_in_args.insert(arg_val_id);
                    }
                    self.graphics.vertex_inputs.push(VertexInputInfo {
                        location: vi.location,
                        name: vi.arg_name.clone(),
                        type_name: vi.arg_type_name.clone(),
                        components,
                        scalar,
                    });
                }
                ShaderArgKind::FragmentInput(vm) => {
                    let location = frag_locations[frag_var_cursor];
                    frag_var_cursor += 1;

                    let is_int_ty = self.is_air_int_scalar_or_vec(param_ty);
                    let is_bool = self.is_air_bool_scalar_or_vec(param_ty);
                    // Normalize all inter-stage integer varyings to unsigned (u32/vecN<u32>)
                    // so vertex outputs without air.arg_type_name and signed fragment inputs
                    // agree on a single flat integer interface type across WGSL and SPIR-V.
                    let is_signed = false;
                    let eff_interp = if is_int_ty || is_bool {
                        InterpolationMode::Flat
                    } else {
                        vm.interpolation
                    };

                    // Always record the varying in reflection for cross-stage matching,
                    // even if unused in the fragment body.
                    self.graphics.varyings.push(VaryingInfo {
                        user_tag: vm.user_tag.clone(),
                        name: vm.arg_name.clone(),
                        location,
                        interpolation: eff_interp,
                        sampling: vm.sampling,
                        type_name: vm.arg_type_name.clone(),
                    });

                    if vm.unused && !gscan.referenced_args.contains(&arg_val_id) {
                        let nty = self.lower_value_type(param_ty)?;
                        let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                        self.arg_values.insert(arg_val_id, z);
                        self.scope_stack[0].insert(arg_val_id, z);
                        continue;
                    }

                    let (naga_ty, _, _) = self.lower_stage_io_type(param_ty, is_signed)?;
                    let (naga_interp, naga_sampling) =
                        self.lower_interpolation(eff_interp, vm.sampling);
                    let arg_idx = self.naga_fn.arguments.len() as u32;
                    let aname = if vm.arg_name.is_empty() {
                        format!("var_{location}")
                    } else {
                        format!("in_{}", sanitize_ident(&vm.arg_name))
                    };
                    self.naga_fn.arguments.push(naga::FunctionArgument {
                        name: Some(aname),
                        ty: naga_ty,
                        binding: Some(naga::Binding::Location {
                            location,
                            interpolation: Some(naga_interp),
                            sampling: naga_sampling,
                            blend_src: None,
                            per_primitive: false,
                        }),
                    });
                    let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
                    self.arg_values.insert(arg_val_id, expr);
                    self.scope_stack[0].insert(arg_val_id, expr);
                    if is_bool {
                        self.bool_stage_in_args.insert(arg_val_id);
                    } else if is_signed {
                        self.signed_stage_in_args.insert(arg_val_id);
                    } else if self.use_native_f16() && self.is_half_scalar_or_vec(param_ty) {
                        self.half_stage_in_args.insert(arg_val_id);
                    }
                }
                ShaderArgKind::Builtin(builtin) => {
                    // Skip unreferenced fragment builtins and unreferenced subgroup builtins
                    // (e.g., template-unused [[thread_index_in_simdgroup]] / [[simdgroup_index_*]])
                    // so dead parameters do not introduce unused interface vars or Subgroup caps.
                    if (self.entry_meta.stage == ShaderStageKind::Fragment || builtin.is_subgroup())
                        && !gscan.referenced_args.contains(&arg_val_id)
                    {
                        let nty = self.lower_value_type(param_ty)?;
                        let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                        self.arg_values.insert(arg_val_id, z);
                        self.scope_stack[0].insert(arg_val_id, z);
                        continue;
                    }
                    let expr = self.get_or_add_builtin(*builtin, param_ty)?;
                    self.arg_values.insert(arg_val_id, expr);
                    self.scope_stack[0].insert(arg_val_id, expr);
                }
                ShaderArgKind::RenderTargetInput {
                    index,
                    arg_type_name,
                    arg_name,
                } => {
                    if !self.options.allow_framebuffer_fetch {
                        return Err(Air2Refusal::new(
                            RefusalReason::MissingFramebufferFetch,
                            &self.func.name,
                            format!(
                                "fragment [[color({index})]] framebuffer fetch is unavailable on target"
                            ),
                        )
                        .into_error());
                    }
                    if *index >= MAX_COLOR_ATTACHMENTS {
                        return Err(AirError::Lower(format!(
                            "fragment color input attachment index {index} out of range (max {MAX_COLOR_ATTACHMENTS})"
                        )));
                    }
                    if !used_color_input_slots.insert(*index) {
                        return Err(AirError::Lower(format!(
                            "duplicate fragment color input attachment index {index}"
                        )));
                    }
                    let binding = INPUT_ATT_BINDING_BASE + *index;
                    self.graphics.color_inputs.push(ColorInputInfo {
                        index: *index,
                        group: bind_group,
                        binding,
                        name: arg_name.clone(),
                        type_name: arg_type_name.clone(),
                    });
                    if self.entry_meta.stage == ShaderStageKind::Fragment {
                        let is_int_ty = self.is_air_int_scalar_or_vec(param_ty);
                        let is_signed = is_int_ty && is_signed_metal_type_name(arg_type_name);
                        let kind = if is_signed {
                            naga::ScalarKind::Sint
                        } else if is_int_ty {
                            naga::ScalarKind::Uint
                        } else {
                            naga::ScalarKind::Float
                        };
                        let img_ty = add_type(
                            &mut self.module,
                            naga::TypeInner::Image {
                                dim: naga::ImageDimension::D2,
                                arrayed: false,
                                class: naga::ImageClass::Sampled { kind, multi: false },
                            },
                            None,
                        );
                        let gv_name = if arg_name.is_empty() {
                            format!("input_att_{index}")
                        } else {
                            format!("input_att_{index}_{}", sanitize_ident(arg_name))
                        };
                        let gv = self.module.global_variables.append(
                            naga::GlobalVariable {
                                name: Some(gv_name),
                                space: naga::AddressSpace::Handle,
                                binding: Some(naga::ResourceBinding {
                                    group: bind_group,
                                    binding,
                                }),
                                ty: img_ty,
                                init: None,
                                memory_decorations: naga::MemoryDecorations::empty(),
                            },
                            naga::Span::UNDEFINED,
                        );
                        self.pending_color_inputs.push(PendingColorInput {
                            arg_val_id,
                            param_ty,
                            global: gv,
                            is_signed,
                        });
                    } else {
                        let nty = self.lower_value_type(param_ty)?;
                        let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                        self.arg_values.insert(arg_val_id, z);
                        self.scope_stack[0].insert(arg_val_id, z);
                    }
                }
                ShaderArgKind::Unused => {
                    if matches!(self.air.get_type(param_ty), Ok(AirType::Pointer { .. })) {
                        self.bind_disabled_ptr(arg_val_id);
                    } else {
                        let nty = self.lower_value_type(param_ty)?;
                        let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                        self.arg_values.insert(arg_val_id, z);
                        self.scope_stack[0].insert(arg_val_id, z);
                    }
                }
            }
        }

        // Bind any referenced `!air.sampler_states` constexpr sampler globals to the next free slots.
        self.setup_constexpr_samplers(bind_group, gscan, &mut used_samp_slots)?;
        Ok(())
    }

    fn setup_constexpr_samplers(
        &mut self,
        bind_group: u32,
        gscan: &GraphicsPrescan,
        used_samp_slots: &mut BTreeSet<u32>,
    ) -> Result<(), AirError> {
        let mut next_slot = 0u32;
        for cs in &self.entry_meta.constexpr_samplers {
            if !gscan.used_samplers.contains(&cs.global_val_id) {
                continue;
            }
            while used_samp_slots.contains(&next_slot) {
                next_slot += 1;
            }
            if next_slot >= 16 {
                return Err(AirError::Lower(
                    "constexpr sampler allocation exceeded 16 sampler slots".to_string(),
                ));
            }
            let slot = next_slot;
            used_samp_slots.insert(slot);
            next_slot += 1;

            let comparison = gscan.comparison_samplers.contains(&cs.global_val_id);
            let samp_ty = add_type(
                &mut self.module,
                naga::TypeInner::Sampler { comparison },
                None,
            );
            let binding = SAMPLER_BINDING_BASE + slot;
            let gv = self.module.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("constexpr_samp_{slot}")),
                    space: naga::AddressSpace::Handle,
                    binding: Some(naga::ResourceBinding {
                        group: bind_group,
                        binding,
                    }),
                    ty: samp_ty,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                naga::Span::UNDEFINED,
            );
            if let Some(st) = cs.state {
                self.constexpr_sampler_states.insert(gv, st);
            }
            let base = PtrBase::Sampler {
                global: gv,
                comparison,
            };
            self.ptr_bases.insert(cs.global_val_id, base);
            self.ptr_info.insert(
                cs.global_val_id,
                PtrInfo::single(base, ByteOffset::Const(0)),
            );
            self.graphics.samplers.push(SamplerBindingInfo {
                group: bind_group,
                binding,
                metal_slot: slot,
                comparison,
                is_constexpr: true,
                name: cs.name.clone(),
            });
        }
        Ok(())
    }

    pub(crate) fn bind_disabled_ptr(&mut self, arg_val_id: ValueId) {
        self.ptr_bases.insert(arg_val_id, PtrBase::DisabledFc);
        self.ptr_info.insert(
            arg_val_id,
            PtrInfo::single(PtrBase::DisabledFc, ByteOffset::Const(0)),
        );
    }

    pub(crate) fn ensure_graphics_builtin_arg(
        &mut self,
        builtin: AirBuiltin,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        if let Some(&h) = self.builtin_args.get(&builtin) {
            return Ok(Some(h));
        }
        let spec = match builtin {
            AirBuiltin::VertexId => (naga::BuiltIn::VertexIndex, self.ty_u32, "vertex_id"),
            AirBuiltin::InstanceId => (naga::BuiltIn::InstanceIndex, self.ty_u32, "instance_id"),
            AirBuiltin::BaseVertex => {
                if !self.options.allow_non_wgsl_builtins {
                    let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    self.builtin_args.insert(builtin, z);
                    return Ok(Some(z));
                }
                (naga::BuiltIn::BaseVertex, self.ty_u32, "base_vertex")
            }
            AirBuiltin::BaseInstance => {
                if !self.options.allow_non_wgsl_builtins {
                    let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    self.builtin_args.insert(builtin, z);
                    return Ok(Some(z));
                }
                (naga::BuiltIn::BaseInstance, self.ty_u32, "base_instance")
            }
            AirBuiltin::Position => {
                let ty_vec4_f32 = add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size: naga::VectorSize::Quad,
                        scalar: naga::Scalar::F32,
                    },
                    None,
                );
                (
                    naga::BuiltIn::Position { invariant: false },
                    ty_vec4_f32,
                    "frag_pos",
                )
            }
            AirBuiltin::FrontFacing => (naga::BuiltIn::FrontFacing, self.ty_bool, "front_facing"),
            AirBuiltin::SampleId => {
                self.used_capabilities |= naga::valid::Capabilities::MULTISAMPLED_SHADING;
                (naga::BuiltIn::SampleIndex, self.ty_u32, "sample_id")
            }
            AirBuiltin::PointCoord => {
                if !self.options.allow_non_wgsl_builtins {
                    let half =
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
                    let v = self.add_pre_emit(naga::Expression::Splat {
                        size: naga::VectorSize::Bi,
                        value: half,
                    });
                    self.builtin_args.insert(builtin, v);
                    return Ok(Some(v));
                }
                (naga::BuiltIn::PointCoord, self.ty_vec2_f32, "point_coord")
            }
            AirBuiltin::RenderTargetArrayIndex => {
                self.graphics.uses_layer = true;
                if !self.options.allow_non_wgsl_builtins {
                    let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    self.builtin_args.insert(builtin, z);
                    return Ok(Some(z));
                }
                let arg_idx = self.naga_fn.arguments.len() as u32;
                self.naga_fn.arguments.push(naga::FunctionArgument {
                    name: Some("layer".to_string()),
                    ty: self.ty_u32,
                    binding: Some(naga::Binding::Location {
                        location: SENTINEL_LOC_LAYER,
                        interpolation: Some(naga::Interpolation::Flat),
                        sampling: None,
                        blend_src: None,
                        per_primitive: false,
                    }),
                });
                let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
                self.builtin_args.insert(builtin, expr);
                return Ok(Some(expr));
            }
            _ => return Ok(None),
        };

        let (nb, ty, name) = spec;
        let arg_idx = self.naga_fn.arguments.len() as u32;
        self.naga_fn.arguments.push(naga::FunctionArgument {
            name: Some(name.to_string()),
            ty,
            binding: Some(naga::Binding::BuiltIn(nb)),
        });
        let expr = self.add_pre_emit(naga::Expression::FunctionArgument(arg_idx));
        self.builtin_args.insert(builtin, expr);
        Ok(Some(expr))
    }
}
