// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Graphics call dispatch, derivatives, and float/depth texture sampling lowering.

use air2_core::air_ir::{AirConst, AirType, AirValueKind, TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    ConstexprSamplerState, SamplerMipFilter, ShaderStageKind, TextureSampleKind,
};

use crate::air2naga::{add_type, to_vec_size, ByteOffset, LowerCtx, PtrBase, PtrInfo};

use super::ResolvedTexture;

impl<'a> LowerCtx<'a> {
    /// Lower Apple AIR graphics, fragment derivative/discard, and texture/sampler intrinsics.
    /// Returns `Ok(true)` if the call was handled.
    pub(crate) fn try_emit_graphics_call(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        // 1. Fragment discard (`air.discard_fragment`).
        if name == "air.discard_fragment" || name.starts_with("air.discard_fragment.") {
            out.push(naga::Statement::Kill, naga::Span::UNDEFINED);
            return Ok(true);
        }

        // 2. Screen-space derivatives (`air.dfdx*`, `air.dfdy*`, `air.fwidth*`).
        if name.starts_with("air.dfdx")
            || name.starts_with("air.dfdy")
            || name.starts_with("air.fwidth")
        {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let axis = if name.starts_with("air.dfdx") {
                    naga::DerivativeAxis::X
                } else if name.starts_with("air.dfdy") {
                    naga::DerivativeAxis::Y
                } else {
                    naga::DerivativeAxis::Width
                };
                let ctrl = if name.contains("_fine") {
                    naga::DerivativeControl::Fine
                } else if name.contains("_coarse") {
                    naga::DerivativeControl::Coarse
                } else {
                    naga::DerivativeControl::None
                };
                let v = self.eval_value(a0, out)?;
                let v_f32 = self.ensure_f32_expr(v, out);
                let d = self.emit_expr(
                    out,
                    naga::Expression::Derivative {
                        axis,
                        ctrl,
                        expr: v_f32,
                    },
                );
                let d_out = self.adapt_f32_to_air_float(d, ret_ty, out);
                self.bind_val(r, d_out, out);
            }
            return Ok(true);
        }

        // 3. Dummy sampler helper for `air.read_texture_*`.
        if name == "air.get_read_sampler" || name.starts_with("air.get_read_sampler.") {
            if let Some(r) = result {
                self.bind_ptr(r, PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)), out)?;
            }
            return Ok(true);
        }

        // 3b. Null texture handle constructor (`air.get_null_texture_*`, `air.get_null_depth_*`).
        if name.starts_with("air.get_null_texture_") || name.starts_with("air.get_null_depth_") {
            if let Some(r) = result {
                self.bind_ptr(r, PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)), out)?;
            }
            return Ok(true);
        }

        // 4. Null-texture check (`air.is_null_texture_*`, `air.is_null_depth_*`).
        if name.starts_with("air.is_null_texture_") || name.starts_with("air.is_null_depth_") {
            if let Some(r) = result {
                let is_null = args
                    .first()
                    .and_then(|&a0| self.eval_ptr(a0, out).ok())
                    .map(|p| matches!(p.base, PtrBase::Null | PtrBase::DisabledFc))
                    .unwrap_or(false);
                let b = self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(is_null)));
                self.bind_val(r, b, out);
            }
            return Ok(true);
        }

        // 5. Texture sampling (`air.sample_texture_*`, `air.sample_depth_*`, `air.sample_compare_depth_*`, `air.gather_texture_*`).
        if name.starts_with("air.sample_texture_")
            || name.starts_with("air.sample_depth_")
            || name.starts_with("air.sample_compare_depth_")
            || name.starts_with("air.gather_texture_")
        {
            if args
                .first()
                .and_then(|&a0| self.eval_ptr(a0, out).ok())
                .map(|p| matches!(p.base, PtrBase::Null | PtrBase::DisabledFc))
                .unwrap_or(false)
            {
                if let Some(r) = result {
                    let nty = self.lower_value_type(ret_ty)?;
                    let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                    self.bind_val(r, z, out);
                }
                return Ok(true);
            }
            self.emit_texture_sample(name, result, ret_ty, args, out)?;
            return Ok(true);
        }

        // 6. Texture texel read (`air.read_texture_*`, `air.read_depth_*`).
        if name.starts_with("air.read_texture_") || name.starts_with("air.read_depth_") {
            if args
                .first()
                .and_then(|&a0| self.eval_ptr(a0, out).ok())
                .map(|p| matches!(p.base, PtrBase::Null | PtrBase::DisabledFc))
                .unwrap_or(false)
            {
                if let Some(r) = result {
                    let nty = self.lower_value_type(ret_ty)?;
                    let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                    self.bind_val(r, z, out);
                }
                return Ok(true);
            }
            self.emit_texture_read(name, result, ret_ty, args, out)?;
            return Ok(true);
        }

        // 7. Texture texel write (`air.write_texture_*`).
        if name.starts_with("air.write_texture_") {
            if args
                .first()
                .and_then(|&a0| self.eval_ptr(a0, out).ok())
                .map(|p| matches!(p.base, PtrBase::Null | PtrBase::DisabledFc))
                .unwrap_or(false)
            {
                return Ok(true);
            }
            self.emit_texture_write(name, args, out)?;
            return Ok(true);
        }

        // 8. Texture dimension & mipmap queries.
        if name.starts_with("air.get_width_texture_")
            || name.starts_with("air.get_height_texture_")
            || name.starts_with("air.get_depth_texture_")
            || name.starts_with("air.get_width_depth_")
            || name.starts_with("air.get_height_depth_")
            || name.starts_with("air.get_num_mip_levels_")
            || name.starts_with("air.get_num_mipmaps_")
            || name.starts_with("air.get_array_size_")
            || name.starts_with("air.get_num_samples_")
        {
            if args
                .first()
                .and_then(|&a0| self.eval_ptr(a0, out).ok())
                .map(|p| matches!(p.base, PtrBase::Null | PtrBase::DisabledFc))
                .unwrap_or(false)
            {
                if let Some(r) = result {
                    let nty = self.lower_value_type(ret_ty)?;
                    let z = self.add_pre_emit(naga::Expression::ZeroValue(nty));
                    self.bind_val(r, z, out);
                }
                return Ok(true);
            }
            self.emit_texture_query(name, result, ret_ty, args, out)?;
            return Ok(true);
        }

        Ok(false)
    }

    pub(super) fn resolve_texture_handle(
        &mut self,
        val: ValueId,
        out: &mut naga::Block,
    ) -> Result<ResolvedTexture, AirError> {
        let p = self.eval_ptr(val, out)?;
        match p.base {
            PtrBase::Texture {
                global,
                dim,
                sample_kind,
                is_storage,
                storage_format,
            } => {
                let image = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                Ok(ResolvedTexture {
                    image,
                    dim,
                    sample_kind,
                    is_storage,
                    storage_format,
                })
            }
            _ => Err(AirError::Lower(format!(
                "expected texture handle pointer for value {val}, got {:?}",
                p.base
            ))),
        }
    }

    pub(super) fn resolve_sampler_handle(
        &mut self,
        val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(naga::Handle<naga::Expression>, bool), AirError> {
        let p = self.eval_ptr(val, out)?;
        match p.base {
            PtrBase::Sampler { global, comparison } => {
                let expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                Ok((expr, comparison))
            }
            _ => Err(AirError::Lower(format!(
                "expected sampler handle pointer for value {val}, got {:?}",
                p.base
            ))),
        }
    }

    pub(super) fn resolve_sampler_state(
        &mut self,
        val: ValueId,
        out: &mut naga::Block,
    ) -> Option<ConstexprSamplerState> {
        if let Ok(p) = self.eval_ptr(val, out) {
            if let PtrBase::Sampler { global, .. } = p.base {
                return self.constexpr_sampler_states.get(&global).copied();
            }
        }
        None
    }

    pub(super) fn wrap_texture_residency_result(
        &mut self,
        val_expr: naga::Handle<naga::Expression>,
        ret_ty: TypeId,
        sample_kind: TextureSampleKind,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let mut v = if sample_kind == TextureSampleKind::Sint {
            self.bitcast_kind(val_expr, naga::ScalarKind::Uint, out)
        } else {
            val_expr
        };
        if let AirType::Struct { fields, .. } = self.air.get_type(ret_ty)?.clone() {
            if fields.len() == 2 {
                v = self.adapt_f32_to_air_float(v, fields[0], out);
                let nty = self.lower_value_type(ret_ty)?;
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: vec![v, zero],
                    },
                ));
            }
        }
        v = self.adapt_f32_to_air_float(v, ret_ty, out);
        Ok(v)
    }

    pub(super) fn parse_const_texel_offset_i32s(&self, offset_val: ValueId) -> Result<Option<Vec<i32>>, AirError> {
        let av = self.air.resolve_value(self.func, offset_val)?.clone();
        let AirValueKind::Const(c) = av.kind else {
            return Ok(None);
        };
        let raw_elems: Vec<i32> = match c {
            AirConst::Null | AirConst::Undef | AirConst::Poison => return Ok(None),
            AirConst::Int(n) => {
                let count = match self.air.get_type(av.ty) {
                    Ok(AirType::Vector { len, .. }) => *len as usize,
                    _ => 1,
                };
                vec![n as i32; count]
            }
            AirConst::Data(ref d) => d.iter().map(|&x| x as i32).collect(),
            AirConst::Aggregate(ref ids) => {
                let mut v = Vec::with_capacity(ids.len());
                for &id in ids {
                    let ev = self.air.resolve_value(self.func, id)?;
                    match ev.kind {
                        AirValueKind::Const(AirConst::Int(n)) => v.push(n as i32),
                        AirValueKind::Const(AirConst::Null) => v.push(0),
                        _ => return Ok(None),
                    }
                }
                v
            }
            _ => return Ok(None),
        };
        if raw_elems.is_empty() || raw_elems.iter().all(|&x| x == 0) {
            return Ok(None);
        }
        Ok(Some(raw_elems))
    }

    pub(super) fn try_make_const_texel_offset(
        &mut self,
        offset_val: ValueId,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        let Some(raw_elems) = self.parse_const_texel_offset_i32s(offset_val)? else {
            return Ok(None);
        };
        // WebGPU/SPIR-V texel offsets must be in [-8, 7].
        let clamped: Vec<i32> = raw_elems.into_iter().map(|x| x.clamp(-8, 7)).collect();
        let ty_i32 = add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::I32), None);
        if clamped.len() == 1 {
            let gexpr = self.module.global_expressions.append(
                naga::Expression::Literal(naga::Literal::I32(clamped[0])),
                naga::Span::UNDEFINED,
            );
            let ch = self.module.constants.append(
                naga::Constant {
                    name: None,
                    ty: ty_i32,
                    init: gexpr,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(self.add_pre_emit(naga::Expression::Constant(ch))));
        }
        let vs = to_vec_size(clamped.len() as u32)?;
        let vec_ty = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: vs,
                scalar: naga::Scalar::I32,
            },
            None,
        );
        let comps: Vec<_> = clamped
            .into_iter()
            .map(|x| {
                self.module.global_expressions.append(
                    naga::Expression::Literal(naga::Literal::I32(x)),
                    naga::Span::UNDEFINED,
                )
            })
            .collect();
        let gvec = self.module.global_expressions.append(
            naga::Expression::Compose {
                ty: vec_ty,
                components: comps,
            },
            naga::Span::UNDEFINED,
        );
        let ch = self.module.constants.append(
            naga::Constant {
                name: None,
                ty: vec_ty,
                init: gvec,
            },
            naga::Span::UNDEFINED,
        );
        Ok(Some(self.add_pre_emit(naga::Expression::Constant(ch))))
    }

    pub(super) fn const_bool(&self, val: ValueId) -> Option<bool> {
        let v = self.air.resolve_value(self.func, val).ok()?;
        match v.kind {
            AirValueKind::Const(AirConst::Int(n)) => Some(n != 0),
            AirValueKind::Const(AirConst::Null) => Some(false),
            _ => None,
        }
    }

    pub(super) fn const_f32(&self, val: ValueId) -> Option<f32> {
        let v = self.air.resolve_value(self.func, val).ok()?;
        match v.kind {
            AirValueKind::Const(AirConst::Float32(f)) => Some(f),
            AirValueKind::Const(AirConst::Null) => Some(0.0),
            _ => None,
        }
    }

    fn emit_texture_sample(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture sample intrinsic '{name}' missing arguments"
            )));
        }
        let ResolvedTexture {
            image,
            dim,
            sample_kind,
            ..
        } = self.resolve_texture_handle(args[0], out)?;

        let is_compare = name.starts_with("air.sample_compare_depth_");
        let is_depth = is_compare || name.starts_with("air.sample_depth_");
        let is_gather = name.starts_with("air.gather_texture_");
        let is_grad = name.contains("_grad.") || name.ends_with("_grad");
        let is_explicit_lod_name = name.contains("_lod.") || name.ends_with("_lod");
        let is_array = name.contains("_array.") || name.contains("_array_");
        let is_cube = name.contains("_cube.") || name.contains("_cube_");
        let is_int_sample =
            matches!(sample_kind, TextureSampleKind::Uint | TextureSampleKind::Sint) && !is_gather;

        let mut idx = 2usize;
        if is_depth {
            // Apple AIR depth sample intrinsics have a leading i32 component/mode arg.
            idx += 1;
        }
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing coordinate arg")))?;
        idx += 1;
        let coordinate = self.eval_value(coord_vid, out)?;
        let coordinate = self.ensure_f32_expr(coordinate, out);

        let array_index = if is_array {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array index arg")))?;
            idx += 1;
            Some(self.eval_u32_index(av, out)?)
        } else {
            None
        };

        let depth_ref = if is_compare {
            let rv = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing depth compare ref arg")))?;
            idx += 1;
            let dr = self.eval_value(rv, out)?;
            Some(self.ensure_f32_expr(dr, out))
        } else {
            None
        };

        // Non-cube textures have `(i1 has_offset_or_clamp, <N x i32> offset)` before LOD/grad args.
        let (offset, offset_i32s) = if !is_cube {
            if let Some(&off_vid) = args.get(idx + 1) {
                idx += 2;
                if is_int_sample {
                    (None, self.parse_const_texel_offset_i32s(off_vid)?)
                } else {
                    (self.try_make_const_texel_offset(off_vid)?, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        // WGSL and Naga reject non-gather `ImageSample` on `Sampled { kind: Uint | Sint }`,
        // and Vulkan forbids linear-filtering samplers on integer formats. Lower integer
        // texture `.sample()` to nearest-neighbor `ImageLoad` with decoded sampler addressing
        // (or coordinate-selected per-channel `gather` for cube/cube-array textures).
        if is_int_sample {
            let samp_state = self.resolve_sampler_state(args[1], out);
            let mip_disabled = samp_state
                .is_some_and(|st| st.mip_filter == SamplerMipFilter::None);
            let explicit_lod = if is_grad {
                if mip_disabled {
                    None
                } else {
                    return Err(AirError::Lower(
                        "integer texture sampling with explicit gradients and mip filtering is unsupported"
                            .to_string(),
                    ));
                }
            } else if is_explicit_lod_name {
                let lod_vid = *args
                    .get(idx)
                    .ok_or_else(|| AirError::Lower(format!("'{name}' missing lod arg")))?;
                if mip_disabled || self.const_f32(lod_vid) == Some(0.0) {
                    None
                } else {
                    Some(self.eval_value(lod_vid, out)?)
                }
            } else {
                // Standard Apple AIR form: `(i1 is_explicit_level, float lod_or_bias, ...)`.
                let is_lod_opt = args.get(idx).and_then(|&v| self.const_bool(v));
                let lod_vid = args.get(idx + 1).copied();
                let in_fragment = self.entry_meta.stage == ShaderStageKind::Fragment;
                match is_lod_opt {
                    Some(true) => {
                        if mip_disabled {
                            None
                        } else {
                            match lod_vid {
                                Some(lv) if self.const_f32(lv) != Some(0.0) => {
                                    Some(self.eval_value(lv, out)?)
                                }
                                _ => None,
                            }
                        }
                    }
                    Some(false) => {
                        if in_fragment && !mip_disabled {
                            let has_nonzero_bias =
                                lod_vid.is_some_and(|lv| self.const_f32(lv) != Some(0.0));
                            if has_nonzero_bias {
                                return Err(AirError::Lower(
                                    "integer texture sampling with fragment LOD bias and mip filtering is unsupported"
                                        .to_string(),
                                ));
                            }
                            return Err(AirError::Lower(
                                "integer texture sampling with implicit fragment LOD and mip filtering is unsupported"
                                    .to_string(),
                            ));
                        }
                        None
                    }
                    None => {
                        if args.get(idx).is_some() && !mip_disabled {
                            return Err(AirError::Lower(
                                "integer texture sampling with dynamic LOD/bias selector and mip filtering is unsupported"
                                    .to_string(),
                            ));
                        }
                        None
                    }
                }
            };
            let sampled = self.emit_integer_texture_sample(
                image,
                args[1],
                samp_state,
                dim,
                sample_kind,
                coordinate,
                array_index,
                offset_i32s.as_deref(),
                explicit_lod,
                out,
            )?;
            if let Some(r) = result {
                let wrapped =
                    self.wrap_texture_residency_result(sampled, ret_ty, sample_kind, out)?;
                self.bind_val(r, wrapped, out);
            }
            return Ok(());
        }

        let (sampler, _is_cmp) = self.resolve_sampler_handle(args[1], out)?;

        let mut gather: Option<naga::SwizzleComponent> = None;
        let level = if is_gather {
            let comp_idx = args
                .get(idx)
                .and_then(|&v| self.const_u32(v))
                .unwrap_or(0);
            gather = Some(match comp_idx {
                1 => naga::SwizzleComponent::Y,
                2 => naga::SwizzleComponent::Z,
                3 => naga::SwizzleComponent::W,
                _ => naga::SwizzleComponent::X,
            });
            naga::SampleLevel::Zero
        } else if is_grad {
            let ddx_vid = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing ddx gradient arg")))?;
            let ddy_vid = *args
                .get(idx + 1)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing ddy gradient arg")))?;
            let x = self.eval_value(ddx_vid, out)?;
            let x = self.ensure_f32_expr(x, out);
            let y = self.eval_value(ddy_vid, out)?;
            let y = self.ensure_f32_expr(y, out);
            if depth_ref.is_some() {
                naga::SampleLevel::Zero
            } else {
                naga::SampleLevel::Gradient { x, y }
            }
        } else if is_explicit_lod_name {
            let lod_vid = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing lod arg")))?;
            if depth_ref.is_some() {
                naga::SampleLevel::Zero
            } else {
                let lod = self.eval_value(lod_vid, out)?;
                let lod = self.ensure_f32_expr(lod, out);
                naga::SampleLevel::Exact(lod)
            }
        } else {
            // Standard Apple AIR form: `(i1 is_explicit_level, float lod_or_bias, float min_lod_clamp, i32 flags)`.
            let is_lod = args
                .get(idx)
                .and_then(|&v| self.const_bool(v))
                .unwrap_or(false);
            let lod_vid = args.get(idx + 1).copied();
            let in_fragment = self.entry_meta.stage == ShaderStageKind::Fragment;
            if is_lod {
                if depth_ref.is_some() {
                    naga::SampleLevel::Zero
                } else if let Some(lv) = lod_vid {
                    let le = self.eval_value(lv, out)?;
                    let le = self.ensure_f32_expr(le, out);
                    naga::SampleLevel::Exact(le)
                } else {
                    naga::SampleLevel::Zero
                }
            } else if in_fragment {
                if depth_ref.is_some() {
                    naga::SampleLevel::Auto
                } else if let Some(lv) = lod_vid {
                    if self.const_f32(lv) == Some(0.0) {
                        naga::SampleLevel::Auto
                    } else {
                        let bias = self.eval_value(lv, out)?;
                        let bias = self.ensure_f32_expr(bias, out);
                        naga::SampleLevel::Bias(bias)
                    }
                } else {
                    naga::SampleLevel::Auto
                }
            } else {
                // Vertex and Compute stages cannot use implicit-LOD `SampleLevel::Auto`.
                if depth_ref.is_some() {
                    naga::SampleLevel::Zero
                } else {
                    let zero_f =
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                    naga::SampleLevel::Exact(zero_f)
                }
            }
        };

        let sampled = self.emit_expr(
            out,
            naga::Expression::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge: false,
            },
        );

        if let Some(r) = result {
            let wrapped = self.wrap_texture_residency_result(sampled, ret_ty, sample_kind, out)?;
            self.bind_val(r, wrapped, out);
        }
        Ok(())
    }

}
