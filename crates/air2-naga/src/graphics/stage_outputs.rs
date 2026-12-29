// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Vertex and fragment stage output setup, type lowering, and return packing.

use std::collections::BTreeSet;

use air2_core::air_ir::{AirType, TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    is_signed_metal_type_name, InterpolationMode, SamplingMode, ShaderStageKind, StageOutputKind,
    VaryingMeta,
};
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air2naga::{add_type, sanitize_ident, to_vec_size, LowerCtx};

use super::{
    assign_varying_locations, ColorOutputInfo, StageOutputFieldPlan, StageReturnPlan,
    VaryingInfo, SENTINEL_LOC_LAYER, SENTINEL_LOC_STENCIL,
};

impl<'a> LowerCtx<'a> {
    pub(crate) fn setup_stage_outputs(&mut self) -> Result<(), AirError> {
        if self.entry_meta.stage == ShaderStageKind::Compute {
            return Ok(());
        }
        let ret_ty = self.func.ret_ty;
        if matches!(self.air.get_type(ret_ty)?, AirType::Void) {
            return Ok(());
        }

        let (is_air_struct, air_fields) = match self.air.get_type(ret_ty)?.clone() {
            AirType::Struct { fields, .. } => (true, fields),
            _ => (false, vec![ret_ty]),
        };

        // Assign deterministic varying locations for VertexVarying outputs.
        let v_varyings: Vec<&VaryingMeta> = self
            .entry_meta
            .outputs
            .iter()
            .filter_map(|o| match &o.kind {
                StageOutputKind::VertexVarying(v) => Some(v),
                _ => None,
            })
            .collect();
        let v_locations =
            assign_varying_locations(v_varyings.into_iter(), &self.options.varying_locations);
        let mut v_cursor = 0usize;

        struct PreparedOut {
            name: String,
            ty: naga::Handle<naga::Type>,
            binding: naga::Binding,
            plan: StageOutputFieldPlan,
        }
        let mut prepared: Vec<PreparedOut> = Vec::new();

        for om in &self.entry_meta.outputs {
            let v_loc_for_this = if matches!(om.kind, StageOutputKind::VertexVarying(_)) {
                let l = v_locations[v_cursor];
                v_cursor += 1;
                Some(l)
            } else {
                None
            };

            if let Some(pred_gv) = om.fc_predicate_global {
                if let Some(fc) = self.fc_map.get(&pred_gv) {
                    self.used_fc_ids.insert(fc.spec_id);
                }
                if self.is_fc_predicate_statically_false(pred_gv) {
                    continue;
                }
            }
            if om.field_index >= air_fields.len() {
                continue;
            }
            let fty = air_fields[om.field_index];

            match &om.kind {
                StageOutputKind::Position => {
                    let ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Vector {
                            size: naga::VectorSize::Quad,
                            scalar: naga::Scalar::F32,
                        },
                        None,
                    );
                    prepared.push(PreparedOut {
                        name: "position".to_string(),
                        ty,
                        binding: naga::Binding::BuiltIn(naga::BuiltIn::Position {
                            invariant: false,
                        }),
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: ty,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::PointSize => {
                    if !self.options.allow_non_wgsl_builtins {
                        continue;
                    }
                    prepared.push(PreparedOut {
                        name: "point_size".to_string(),
                        ty: self.ty_f32,
                        binding: naga::Binding::BuiltIn(naga::BuiltIn::PointSize),
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: self.ty_f32,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::Layer => {
                    self.graphics.uses_layer = true;
                    if !self.options.allow_non_wgsl_builtins {
                        continue;
                    }
                    prepared.push(PreparedOut {
                        name: "layer".to_string(),
                        ty: self.ty_u32,
                        binding: naga::Binding::Location {
                            location: SENTINEL_LOC_LAYER,
                            interpolation: Some(naga::Interpolation::Flat),
                            sampling: None,
                            blend_src: None,
                            per_primitive: false,
                        },
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: self.ty_u32,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::ClipDistance { count } => {
                    if !self.options.allow_clip_distance {
                        return Err(Air2Refusal::new(
                            RefusalReason::MissingClipDistance,
                            &self.func.name,
                            "vertex [[clip_distance]] requires shaderClipDistance",
                        )
                        .into_error());
                    }
                    if !self.options.allow_non_wgsl_builtins {
                        continue;
                    }
                    let air_fty = self.air.get_type(fty)?.clone();
                    let (eff_count, is_scalar) = match air_fty {
                        AirType::Array { len, .. } => (len as u32, false),
                        _ => ((*count).max(1), true),
                    };
                    if eff_count == 0 || eff_count > 8 {
                        return Err(AirError::Lower(format!(
                            "clip_distance count {eff_count} out of Vulkan range 1..=8"
                        )));
                    }
                    self.graphics.clip_distance_count = eff_count;
                    self.used_capabilities |= naga::valid::Capabilities::CLIP_DISTANCES;
                    let nz = std::num::NonZeroU32::new(eff_count).expect("eff_count in 1..=8");
                    let arr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base: self.ty_f32,
                            size: naga::ArraySize::Constant(nz),
                            stride: 4,
                        },
                        None,
                    );
                    prepared.push(PreparedOut {
                        name: "clip_distance".to_string(),
                        ty: arr_ty,
                        binding: naga::Binding::BuiltIn(naga::BuiltIn::ClipDistances),
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: arr_ty,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: is_scalar,
                        },
                    });
                }
                StageOutputKind::VertexVarying(vm) => {
                    let location = v_loc_for_this.expect("varying location computed");
                    let is_int_ty = self.is_air_int_scalar_or_vec(fty);
                    let is_bool = self.is_air_bool_scalar_or_vec(fty);
                    // Normalize inter-stage integer varyings to unsigned (u32/vecN<u32>)
                    // to match FragmentInput regardless of whether air.arg_type_name is emitted.
                    let is_signed = false;
                    let (ty, _, _) = self.lower_stage_io_type(fty, is_signed)?;
                    let eff_interp = if is_int_ty || is_bool {
                        InterpolationMode::Flat
                    } else {
                        vm.interpolation
                    };
                    let (naga_interp, naga_sampling) =
                        self.lower_interpolation(eff_interp, vm.sampling);
                    let mname = if vm.arg_name.is_empty() {
                        format!("var_{location}")
                    } else {
                        sanitize_ident(&vm.arg_name)
                    };
                    self.graphics.varyings.push(VaryingInfo {
                        user_tag: vm.user_tag.clone(),
                        name: vm.arg_name.clone(),
                        location,
                        interpolation: eff_interp,
                        sampling: vm.sampling,
                        type_name: vm.arg_type_name.clone(),
                    });
                    prepared.push(PreparedOut {
                        name: mname,
                        ty,
                        binding: naga::Binding::Location {
                            location,
                            interpolation: Some(naga_interp),
                            sampling: naga_sampling,
                            blend_src: None,
                            per_primitive: false,
                        },
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: ty,
                            is_signed_int: is_signed,
                            is_bool_to_u32: is_bool,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::RenderTarget {
                    index,
                    dual_source_index,
                    arg_type_name,
                    arg_name,
                } => {
                    let is_bool = self.is_air_bool_scalar_or_vec(fty);
                    let is_signed = !is_bool && is_signed_metal_type_name(arg_type_name);
                    let (ty, _, _) = self.lower_stage_io_type(fty, is_signed)?;
                    let blend_src = if *dual_source_index > 0 {
                        self.used_capabilities |= naga::valid::Capabilities::DUAL_SOURCE_BLENDING;
                        Some(*dual_source_index)
                    } else {
                        None
                    };
                    let mname = if arg_name.is_empty() {
                        format!("color_{index}")
                    } else {
                        sanitize_ident(arg_name)
                    };
                    self.graphics.color_outputs.push(ColorOutputInfo {
                        location: *index,
                        name: arg_name.clone(),
                        type_name: arg_type_name.clone(),
                    });
                    prepared.push(PreparedOut {
                        name: mname,
                        ty,
                        binding: naga::Binding::Location {
                            location: *index,
                            interpolation: None,
                            sampling: None,
                            blend_src,
                            per_primitive: false,
                        },
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: ty,
                            is_signed_int: is_signed,
                            is_bool_to_u32: is_bool,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::FragDepth => {
                    self.graphics.writes_depth = true;
                    prepared.push(PreparedOut {
                        name: "frag_depth".to_string(),
                        ty: self.ty_f32,
                        binding: naga::Binding::BuiltIn(naga::BuiltIn::FragDepth),
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: self.ty_f32,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::FragStencil => {
                    self.graphics.writes_stencil = true;
                    if !self.options.allow_stencil_export {
                        return Err(Air2Refusal::new(
                            RefusalReason::MissingStencilExport,
                            &self.func.name,
                            "fragment [[stencil]] export requires SPV_EXT_shader_stencil_export",
                        )
                        .into_error());
                    }
                    prepared.push(PreparedOut {
                        name: "frag_stencil".to_string(),
                        ty: self.ty_u32,
                        binding: naga::Binding::Location {
                            location: SENTINEL_LOC_STENCIL,
                            interpolation: None,
                            sampling: None,
                            blend_src: None,
                            per_primitive: false,
                        },
                        plan: StageOutputFieldPlan {
                            air_field_idx: om.field_index,
                            air_field_ty: fty,
                            naga_out_ty: self.ty_u32,
                            is_signed_int: false,
                            is_bool_to_u32: false,
                            wrap_scalar_array: false,
                        },
                    });
                }
                StageOutputKind::Other(_) => {}
            }
        }

        if prepared.is_empty() {
            return Ok(());
        }

        if prepared.len() == 1 && !is_air_struct {
            let single = prepared.remove(0);
            self.naga_fn.result = Some(naga::FunctionResult {
                ty: single.ty,
                binding: Some(single.binding),
            });
            self.stage_return_plan = Some(StageReturnPlan {
                ret_ty: single.ty,
                is_air_struct: false,
                is_naga_struct: false,
                fields: vec![single.plan],
            });
        } else {
            let mut members = Vec::with_capacity(prepared.len());
            let mut field_plans = Vec::with_capacity(prepared.len());
            let mut offset = 0u32;
            let mut max_align = 1u32;
            let mut used_names: BTreeSet<String> = BTreeSet::new();

            for (idx, p) in prepared.into_iter().enumerate() {
                let (sz, align) = self.naga_type_size_align(p.ty);
                let align = align.max(1);
                max_align = max_align.max(align);
                offset = offset
                    .checked_next_multiple_of(align)
                    .ok_or_else(|| AirError::Lower("stage output struct offset overflow".into()))?;
                let mut mname = p.name;
                if !used_names.insert(mname.clone()) {
                    mname = format!("{mname}_{idx}");
                    used_names.insert(mname.clone());
                }
                members.push(naga::StructMember {
                    name: Some(mname),
                    ty: p.ty,
                    binding: Some(p.binding),
                    offset,
                });
                offset = offset
                    .checked_add(sz)
                    .ok_or_else(|| AirError::Lower("stage output struct size overflow".into()))?;
                field_plans.push(p.plan);
            }
            let span = offset
                .checked_next_multiple_of(max_align)
                .ok_or_else(|| AirError::Lower("stage output struct span overflow".into()))?;
            let struct_name = match self.entry_meta.stage {
                ShaderStageKind::Vertex => "VertexOutput",
                ShaderStageKind::Fragment => "FragmentOutput",
                ShaderStageKind::Compute => "ComputeOutput",
            };
            // Always insert a distinct struct type (never deduplicated against non-IO structs).
            let struct_ty = self.module.types.insert(
                naga::Type {
                    name: Some(struct_name.to_string()),
                    inner: naga::TypeInner::Struct { members, span },
                },
                naga::Span::UNDEFINED,
            );
            self.naga_fn.result = Some(naga::FunctionResult {
                ty: struct_ty,
                binding: None,
            });
            self.stage_return_plan = Some(StageReturnPlan {
                ret_ty: struct_ty,
                is_air_struct,
                is_naga_struct: true,
                fields: field_plans,
            });
        }

        if self.entry_meta.early_fragment_tests {
            self.used_capabilities |= naga::valid::Capabilities::EARLY_DEPTH_TEST;
        }
        Ok(())
    }

    pub(crate) fn lower_stage_io_type(
        &mut self,
        ty_id: TypeId,
        is_signed: bool,
    ) -> Result<(naga::Handle<naga::Type>, u32, naga::Scalar), AirError> {
        let scalar_for = |elem: &AirType| -> Result<naga::Scalar, AirError> {
            match elem {
                AirType::Half | AirType::Float | AirType::Double | AirType::BFloat => {
                    Ok(naga::Scalar::F32)
                }
                AirType::Int(_) => Ok(if is_signed {
                    naga::Scalar::I32
                } else {
                    naga::Scalar::U32
                }),
                other => Err(AirError::Lower(format!(
                    "unsupported stage IO scalar type: {other:?}"
                ))),
            }
        };

        match self.air.get_type(ty_id)?.clone() {
            AirType::Vector { elem, len } => {
                let s = scalar_for(self.air.get_type(elem)?)?;
                let vs = to_vec_size(len)?;
                let h = add_type(
                    &mut self.module,
                    naga::TypeInner::Vector { size: vs, scalar: s },
                    None,
                );
                Ok((h, len, s))
            }
            other => {
                let s = scalar_for(&other)?;
                let h = add_type(&mut self.module, naga::TypeInner::Scalar(s), None);
                Ok((h, 1, s))
            }
        }
    }

    pub(super) fn is_air_int_scalar_or_vec(&self, ty_id: TypeId) -> bool {
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(_)) => true,
            Ok(AirType::Vector { elem, .. }) => matches!(self.air.get_type(*elem), Ok(AirType::Int(_))),
            _ => false,
        }
    }

    pub(super) fn is_air_bool_scalar_or_vec(&self, ty_id: TypeId) -> bool {
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(1)) => true,
            Ok(AirType::Vector { elem, .. }) => matches!(self.air.get_type(*elem), Ok(AirType::Int(1))),
            _ => false,
        }
    }

    pub(super) fn lower_interpolation(
        &mut self,
        interp: InterpolationMode,
        sampling: SamplingMode,
    ) -> (naga::Interpolation, Option<naga::Sampling>) {
        match interp {
            InterpolationMode::Flat => (naga::Interpolation::Flat, None),
            InterpolationMode::Linear => {
                self.used_capabilities |= naga::valid::Capabilities::LINEAR_INTERPOLATION;
                let ns = self.lower_sampling(sampling);
                (naga::Interpolation::Linear, Some(ns))
            }
            InterpolationMode::Perspective => {
                let ns = self.lower_sampling(sampling);
                (naga::Interpolation::Perspective, Some(ns))
            }
        }
    }

    pub(super) fn lower_sampling(&mut self, sampling: SamplingMode) -> naga::Sampling {
        match sampling {
            SamplingMode::Center => naga::Sampling::Center,
            SamplingMode::Centroid => naga::Sampling::Centroid,
            SamplingMode::Sample => {
                self.used_capabilities |= naga::valid::Capabilities::MULTISAMPLED_SHADING;
                naga::Sampling::Sample
            }
        }
    }

    /// Pack an AIR return value into the Naga stage-output struct or scalar and emit `Return`.
    pub(crate) fn emit_stage_return(
        &mut self,
        ret_val: Option<ValueId>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let Some((ret_air_ty, ret_naga_ty)) = self.helper_ret_naga_ty {
            let val = self.eval_helper_return_value(ret_air_ty, ret_naga_ty, ret_val, out)?;
            out.push(
                naga::Statement::Return { value: Some(val) },
                naga::Span::UNDEFINED,
            );
            return Ok(());
        }
        let Some(plan) = self.stage_return_plan.clone() else {
            out.push(
                naga::Statement::Return { value: None },
                naga::Span::UNDEFINED,
            );
            return Ok(());
        };
        let packed = self.pack_stage_return_value(&plan, ret_val, out)?;
        out.push(
            naga::Statement::Return {
                value: Some(packed),
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    pub(crate) fn pack_stage_return_value(
        &mut self,
        plan: &StageReturnPlan,
        ret_val: Option<ValueId>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let Some(rv_id) = ret_val else {
            return Ok(self.add_pre_emit(naga::Expression::ZeroValue(plan.ret_ty)));
        };
        let raw = self.eval_value(rv_id, out)?;

        let adapt_field = |ctx: &mut Self,
                           f: &StageOutputFieldPlan,
                           expr: naga::Handle<naga::Expression>,
                           out: &mut naga::Block|
         -> Result<naga::Handle<naga::Expression>, AirError> {
            let mut v = expr;
            if f.is_bool_to_u32 {
                let cond = ctx.coerce_to_bool_like(v, out);
                let one = ctx.splat_u32_like(f.air_field_ty, 1, out)?;
                let zero = ctx.splat_u32_like(f.air_field_ty, 0, out)?;
                v = ctx.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: cond,
                        accept: one,
                        reject: zero,
                    },
                );
            }
            if f.is_signed_int {
                v = ctx.bitcast_kind(v, naga::ScalarKind::Sint, out);
            } else {
                v = ctx.ensure_f32_expr(v, out);
            }
            if f.wrap_scalar_array {
                v = ctx.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: f.naga_out_ty,
                        components: vec![v],
                    },
                );
            }
            Ok(v)
        };

        if !plan.is_naga_struct {
            let f = &plan.fields[0];
            let field_expr = if plan.is_air_struct {
                self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: raw,
                        index: f.air_field_idx as u32,
                    },
                )
            } else {
                raw
            };
            return adapt_field(self, f, field_expr, out);
        }

        let mut comps = Vec::with_capacity(plan.fields.len());
        for f in &plan.fields {
            let fexpr = if plan.is_air_struct {
                self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: raw,
                        index: f.air_field_idx as u32,
                    },
                )
            } else {
                raw
            };
            comps.push(adapt_field(self, f, fexpr, out)?);
        }
        Ok(self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: plan.ret_ty,
                components: comps,
            },
        ))
    }

}
