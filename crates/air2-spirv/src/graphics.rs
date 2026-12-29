// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Vertex and Fragment Stage I/O, graphics builtins, framebuffer-fetch (`SubpassData`),
//! screen-space derivatives, and fragment discard emission for `air2-spirv`.

use air2_core::air_ir::AirBuiltin;
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    InterpolationMode, SamplingMode, ShaderStageKind, StageOutputKind,
};
use air2_core::{BDA_SET_RING_INPUT, INPUT_ATT_BIND_BASE};
use air2_lower::{
    LirDerivAxis, LirDerivControl, LirFunc, LirProgram, LirStageOutput, LirType, LirValId,
};

use crate::emit::FuncEmitCtx;
use crate::spv::{
    push_inst, Id, BI_BASE_INSTANCE, BI_BASE_VERTEX, BI_CLIP_DISTANCE, BI_FRAG_COORD,
    BI_FRAG_DEPTH, BI_FRAG_STENCIL_REF_EXT, BI_FRONT_FACING, BI_INSTANCE_INDEX, BI_LAYER,
    BI_POINT_COORD, BI_POINT_SIZE, BI_POSITION, BI_SAMPLE_ID, BI_VERTEX_INDEX,
    CAP_CLIP_DISTANCE, CAP_DERIVATIVE_CONTROL, CAP_DRAW_PARAMETERS, CAP_INPUT_ATTACHMENT,
    CAP_SAMPLE_RATE_SHADING, CAP_SHADER_LAYER, CAP_STENCIL_EXPORT_EXT, DEC_BINDING, DEC_BUILTIN,
    DEC_CENTROID, DEC_DESCRIPTOR_SET, DEC_FLAT, DEC_INDEX, DEC_INPUT_ATTACHMENT_INDEX,
    DEC_LOCATION, DEC_NO_PERSPECTIVE, DEC_SAMPLE, DIM_SUBPASS_DATA, EXEC_MODE_DEPTH_REPLACING,
    EXEC_MODE_STENCIL_REF_REPLACING_EXT, IMG_FMT_UNKNOWN, OP_BITCAST, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_DPDX,
    OP_DPDX_COARSE, OP_DPDX_FINE, OP_DPDY, OP_DPDY_COARSE, OP_DPDY_FINE, OP_FWIDTH,
    OP_FWIDTH_COARSE, OP_FWIDTH_FINE, OP_F_CONVERT, OP_IMAGE_READ, OP_I_NOT_EQUAL, OP_KILL,
    OP_LOAD, OP_RETURN, OP_SELECT, OP_STORE, OP_S_CONVERT, OP_U_CONVERT, SC_INPUT, SC_OUTPUT,
    SC_UNIFORM_CONSTANT,
};

/// Declared SPIR-V `Output` global variable mapped to one field of a VS/FS return value.
#[derive(Debug, Clone)]
pub(crate) struct StageOutputVar {
    pub(crate) field_index: usize,
    pub(crate) var_id: Id,
    pub(crate) out_spv_ty: Id,
    pub(crate) air_field_ty: LirType,
    pub(crate) is_bool: bool,
    pub(crate) is_signed: bool,
    pub(crate) wrap_scalar_array: bool,
}

/// Complete stage output return plan for a Vertex or Fragment entry point.
#[derive(Debug, Clone, Default)]
pub(crate) struct StageOutputPlan {
    pub(crate) is_struct_return: bool,
    pub(crate) outputs: Vec<StageOutputVar>,
}

fn scalar_is_float(ty: &LirType) -> bool {
    match ty {
        LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => true,
        LirType::Vec { elem, .. } => scalar_is_float(elem),
        _ => false,
    }
}

fn vec_len(ty: &LirType) -> Option<u32> {
    match ty {
        LirType::Vec { len, .. } => Some(u32::from(*len)),
        _ => None,
    }
}

impl<'a> FuncEmitCtx<'a> {
    /// Lower a stage I/O scalar or vector type to Vulkan 32-bit SPIR-V interface types
    /// (`f32`/`i32`/`u32` or `vecN<...>`).
    fn lower_stage_io_spv_ty(
        &mut self,
        ty: &LirType,
        is_signed: bool,
    ) -> Result<(Id, Id), AirError> {
        let scalar_spv = if scalar_is_float(ty) {
            self.b.ty_f32()
        } else if is_signed {
            self.b.ty_i32()
        } else {
            self.b.ty_u32()
        };
        let full_ty = match vec_len(ty) {
            Some(n) if (2..=4).contains(&n) => self.b.ty_vec(scalar_spv, n),
            _ => scalar_spv,
        };
        Ok((full_ty, scalar_spv))
    }

    fn decorate_interpolation(
        &mut self,
        var_id: Id,
        interp: InterpolationMode,
        sampling: SamplingMode,
    ) {
        match interp {
            InterpolationMode::Flat => {
                self.b.decorate(var_id, DEC_FLAT, &[]);
                return;
            }
            InterpolationMode::Linear => {
                self.b.decorate(var_id, DEC_NO_PERSPECTIVE, &[]);
            }
            InterpolationMode::Perspective => {}
        }
        match sampling {
            SamplingMode::Center => {}
            SamplingMode::Centroid => {
                self.b.decorate(var_id, DEC_CENTROID, &[]);
            }
            SamplingMode::Sample => {
                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                self.b.decorate(var_id, DEC_SAMPLE, &[]);
            }
        }
    }

    /// Declare all `Output` interface globals for a Vertex or Fragment entry point.
    pub(crate) fn setup_stage_outputs(
        &mut self,
        program: &LirProgram,
        entry_func: &LirFunc,
        entry_fn_id: Id,
    ) -> Result<StageOutputPlan, AirError> {
        if program.stage == ShaderStageKind::Compute || matches!(entry_func.ret_ty, LirType::Void) {
            return Ok(StageOutputPlan::default());
        }
        let (is_struct_return, field_tys): (bool, Vec<LirType>) = match &entry_func.ret_ty {
            LirType::Struct { fields, .. } => (true, fields.iter().cloned().collect()),
            other => (false, vec![other.clone()]),
        };

        let mut outputs = Vec::new();
        let mut declared_builtins: std::collections::HashSet<u8> = std::collections::HashSet::new();
        for out_meta in &program.stage_outputs {
            let builtin_key = match &out_meta.kind {
                StageOutputKind::Position => Some(1u8),
                StageOutputKind::PointSize => Some(2u8),
                StageOutputKind::Layer => Some(3u8),
                StageOutputKind::ClipDistance { .. } => Some(4u8),
                StageOutputKind::FragDepth => Some(5u8),
                StageOutputKind::FragStencil => Some(6u8),
                _ => None,
            };
            if let Some(k) = builtin_key {
                if !declared_builtins.insert(k) {
                    continue;
                }
            }
            let Some(air_field_ty) = field_tys.get(out_meta.field_index).cloned() else {
                continue;
            };
            if let Some(var) = self.declare_one_stage_output(out_meta, air_field_ty, entry_fn_id)? {
                outputs.push(var);
            }
        }
        Ok(StageOutputPlan {
            is_struct_return,
            outputs,
        })
    }

    fn declare_one_stage_output(
        &mut self,
        out_meta: &LirStageOutput,
        air_field_ty: LirType,
        entry_fn_id: Id,
    ) -> Result<Option<StageOutputVar>, AirError> {
        let ty_f32 = self.b.ty_f32();
        let ty_u32 = self.b.ty_u32();

        match &out_meta.kind {
            StageOutputKind::Position => {
                let ty_v4f = self.b.ty_vec(ty_f32, 4);
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty_v4f);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_BUILTIN, &[BI_POSITION]);
                self.b.name(var_id, "out_position");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: ty_v4f,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::PointSize => {
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty_f32);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_BUILTIN, &[BI_POINT_SIZE]);
                self.b.name(var_id, "out_point_size");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: ty_f32,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::Layer => {
                self.b.add_capability(CAP_SHADER_LAYER);
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty_u32);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_BUILTIN, &[BI_LAYER]);
                self.b.name(var_id, "out_layer");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: ty_u32,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::ClipDistance { count } => {
                self.b.add_capability(CAP_CLIP_DISTANCE);
                let c_len = self.b.const_u32((*count).max(1));
                let arr_ty = self.b.ty_array(ty_f32, c_len);
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, arr_ty);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_BUILTIN, &[BI_CLIP_DISTANCE]);
                self.b.name(var_id, "out_clip_distance");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: arr_ty,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: out_meta.wrap_scalar_array,
                }))
            }
            StageOutputKind::VertexVarying(vm) => {
                let loc = out_meta.location.unwrap_or(0);
                // Normalize inter-stage integer varyings to unsigned u32/uvecN + Flat.
                let (out_spv_ty, _) = self.lower_stage_io_spv_ty(&air_field_ty, false)?;
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, out_spv_ty);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_LOCATION, &[loc]);
                let eff_interp = if !scalar_is_float(&air_field_ty) || out_meta.is_bool {
                    InterpolationMode::Flat
                } else {
                    vm.interpolation
                };
                self.decorate_interpolation(var_id, eff_interp, vm.sampling);
                self.b.name(var_id, &format!("out_var_{loc}"));
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty,
                    air_field_ty,
                    is_bool: out_meta.is_bool,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::RenderTarget {
                index,
                dual_source_index,
                ..
            } => {
                let (out_spv_ty, _) =
                    self.lower_stage_io_spv_ty(&air_field_ty, out_meta.is_signed)?;
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, out_spv_ty);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_LOCATION, &[*index]);
                if *dual_source_index > 0 {
                    self.b.decorate(var_id, DEC_INDEX, &[*dual_source_index]);
                }
                self.b.name(var_id, &format!("out_color_{index}"));
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty,
                    air_field_ty,
                    is_bool: out_meta.is_bool,
                    is_signed: out_meta.is_signed,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::FragDepth => {
                self.b
                    .add_exec_mode(entry_fn_id, EXEC_MODE_DEPTH_REPLACING, &[]);
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty_f32);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b.decorate(var_id, DEC_BUILTIN, &[BI_FRAG_DEPTH]);
                self.b.name(var_id, "out_frag_depth");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: ty_f32,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::FragStencil => {
                self.b.add_capability(CAP_STENCIL_EXPORT_EXT);
                self.b.add_extension("SPV_EXT_shader_stencil_export");
                self.b
                    .add_exec_mode(entry_fn_id, EXEC_MODE_STENCIL_REF_REPLACING_EXT, &[]);
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty_u32);
                let var_id = self.b.global_var(ptr_ty, SC_OUTPUT, None);
                self.b
                    .decorate(var_id, DEC_BUILTIN, &[BI_FRAG_STENCIL_REF_EXT]);
                self.b.name(var_id, "out_frag_stencil");
                Ok(Some(StageOutputVar {
                    field_index: out_meta.field_index,
                    var_id,
                    out_spv_ty: ty_u32,
                    air_field_ty,
                    is_bool: false,
                    is_signed: false,
                    wrap_scalar_array: false,
                }))
            }
            StageOutputKind::Other(_) => Ok(None),
        }
    }

    /// Adapt a lowered stage I/O input value loaded from `in_spv_ty` (32-bit float/int)
    /// into the exact internal LIR parameter type (`bool`, `i8`/`i16`, `f16`, `f32`, etc.).
    fn adapt_stage_input_to_lir(
        &mut self,
        raw: Id,
        in_spv_ty: Id,
        target_ty: &LirType,
        is_bool: bool,
        is_signed: bool,
    ) -> Result<Id, AirError> {
        let dst_spv = self.lower_type(target_ty)?;
        if is_bool {
            let zero_u = self.b.const_u32(0);
            let ty_u32 = self.b.ty_u32();
            let zero_cmp = match vec_len(target_ty) {
                Some(n) if (2..=4).contains(&n) => {
                    let vty = self.b.ty_vec(ty_u32, n);
                    let lanes = vec![zero_u; n as usize];
                    self.b.const_composite(vty, &lanes)
                }
                _ => zero_u,
            };
            let res = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_I_NOT_EQUAL,
                &[dst_spv, res, raw, zero_cmp],
            );
            return Ok(res);
        }
        if scalar_is_float(target_ty) {
            return self.adapt_f32_to_lir_float(raw, target_ty);
        }
        if in_spv_ty == dst_spv {
            return Ok(raw);
        }
        // Integer input: bitcast signed i32 -> u32 if same width, else convert.
        let ty_u32 = self.b.ty_u32();
        let u32_shape = match vec_len(target_ty) {
            Some(n) if (2..=4).contains(&n) => self.b.ty_vec(ty_u32, n),
            _ => ty_u32,
        };
        let as_u32 = if is_signed && in_spv_ty != u32_shape {
            let bc = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[u32_shape, bc, raw]);
            bc
        } else {
            raw
        };
        if dst_spv == u32_shape {
            return Ok(as_u32);
        }
        let conv = self.b.alloc_id();
        let op = if is_signed { OP_S_CONVERT } else { OP_U_CONVERT };
        push_inst(&mut self.body, op, &[dst_spv, conv, as_u32]);
        Ok(conv)
    }

    /// Adapt an internal LIR value to the exact 32-bit Vulkan stage output variable type.
    fn adapt_lir_to_stage_output(
        &mut self,
        raw: Id,
        field_ty: &LirType,
        out_spv_ty: Id,
        is_bool: bool,
        is_signed: bool,
        wrap_scalar_array: bool,
    ) -> Result<Id, AirError> {
        if wrap_scalar_array {
            let (f_val, _) = self.ensure_f32_val(raw, field_ty)?;
            let arr = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_CONSTRUCT,
                &[out_spv_ty, arr, f_val],
            );
            return Ok(arr);
        }
        if matches!(field_ty, LirType::Array { .. }) {
            let src_spv = self.lower_type(field_ty)?;
            if src_spv == out_spv_ty {
                return Ok(raw);
            }
            if let LirType::Array { elem, len } = field_ty {
                let elem_spv = self.lower_type(elem)?;
                let mut elems = Vec::with_capacity(*len as usize);
                for idx in 0..*len {
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[elem_spv, ex, raw, idx],
                    );
                    let (f, _) = self.ensure_f32_val(ex, elem)?;
                    elems.push(f);
                }
                let arr = self.b.alloc_id();
                let mut ops = vec![out_spv_ty, arr];
                ops.extend(elems);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                return Ok(arr);
            }
        }
        if is_bool {
            let one_u = self.b.const_u32(1);
            let zero_u = self.b.const_u32(0);
            let ty_u32 = self.b.ty_u32();
            let (c1, c0) = match vec_len(field_ty) {
                Some(n) if (2..=4).contains(&n) => {
                    let vty = self.b.ty_vec(ty_u32, n);
                    (
                        self.b.const_composite(vty, &vec![one_u; n as usize]),
                        self.b.const_composite(vty, &vec![zero_u; n as usize]),
                    )
                }
                _ => (one_u, zero_u),
            };
            let res = self.b.alloc_id();
            push_inst(&mut self.body, OP_SELECT, &[out_spv_ty, res, raw, c1, c0]);
            return Ok(res);
        }
        if scalar_is_float(field_ty) {
            let (f_val, _) = self.ensure_f32_val(raw, field_ty)?;
            return Ok(f_val);
        }
        let src_spv = self.lower_type(field_ty)?;
        if src_spv == out_spv_ty {
            return Ok(raw);
        }
        let ty_u32 = self.b.ty_u32();
        let u32_shape = match vec_len(field_ty) {
            Some(n) if (2..=4).contains(&n) => self.b.ty_vec(ty_u32, n),
            _ => ty_u32,
        };
        let as_32 = if src_spv != u32_shape {
            let conv = self.b.alloc_id();
            let op = if is_signed { OP_S_CONVERT } else { OP_U_CONVERT };
            push_inst(&mut self.body, op, &[u32_shape, conv, raw]);
            conv
        } else {
            raw
        };
        if out_spv_ty == u32_shape {
            return Ok(as_32);
        }
        let bc = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[out_spv_ty, bc, as_32]);
        Ok(bc)
    }

    /// Seed a vertex `[[attribute(location)]]` input parameter.
    pub(crate) fn seed_vertex_input(
        &mut self,
        location: u32,
        param_ty: &LirType,
        is_bool: bool,
        is_signed: bool,
    ) -> Result<Id, AirError> {
        let (in_spv_ty, _) = self.lower_stage_io_spv_ty(param_ty, is_signed)?;
        let ptr_ty = self.b.ty_ptr(SC_INPUT, in_spv_ty);
        let var_id = self.b.global_var(ptr_ty, SC_INPUT, None);
        self.b.decorate(var_id, DEC_LOCATION, &[location]);
        self.b.name(var_id, &format!("in_attr_{location}"));
        let raw = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[in_spv_ty, raw, var_id]);
        self.adapt_stage_input_to_lir(raw, in_spv_ty, param_ty, is_bool, is_signed)
    }

    /// Seed a fragment `[[user(...)]]` varying input parameter.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seed_fragment_input(
        &mut self,
        location: u32,
        interpolation: InterpolationMode,
        sampling: SamplingMode,
        param_ty: &LirType,
        is_bool: bool,
        is_int: bool,
        unused: bool,
    ) -> Result<Id, AirError> {
        if unused {
            let spv_ty = self.lower_type(param_ty)?;
            return Ok(self.b.const_null(spv_ty));
        }
        let (in_spv_ty, _) = self.lower_stage_io_spv_ty(param_ty, false)?;
        let ptr_ty = self.b.ty_ptr(SC_INPUT, in_spv_ty);
        let var_id = self.b.global_var(ptr_ty, SC_INPUT, None);
        self.b.decorate(var_id, DEC_LOCATION, &[location]);
        let eff_interp = if is_int || is_bool {
            InterpolationMode::Flat
        } else {
            interpolation
        };
        self.decorate_interpolation(var_id, eff_interp, sampling);
        self.b.name(var_id, &format!("in_var_{location}"));
        let raw = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[in_spv_ty, raw, var_id]);
        self.adapt_stage_input_to_lir(raw, in_spv_ty, param_ty, is_bool, false)
    }

    /// Seed a fragment `[[color(index)]]` framebuffer-fetch input parameter using
    /// `OpTypeImage (Dim = SubpassData)` on Set 1 (`VK_KHR_dynamic_rendering_local_read`).
    pub(crate) fn seed_render_target_input(
        &mut self,
        index: u32,
        param_ty: &LirType,
        is_signed: bool,
        is_int: bool,
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_INPUT_ATTACHMENT);
        let sampled_scalar = if is_signed {
            self.b.ty_i32()
        } else if is_int {
            self.b.ty_u32()
        } else {
            self.b.ty_f32()
        };
        let img_ty = self.b.ty_image(
            sampled_scalar,
            DIM_SUBPASS_DATA,
            0,
            0,
            0,
            2,
            IMG_FMT_UNKNOWN,
        );
        let ptr_img = self.b.ty_ptr(SC_UNIFORM_CONSTANT, img_ty);
        let var_id = self.b.global_var(ptr_img, SC_UNIFORM_CONSTANT, None);
        self.b
            .decorate(var_id, DEC_DESCRIPTOR_SET, &[BDA_SET_RING_INPUT]);
        self.b
            .decorate(var_id, DEC_BINDING, &[INPUT_ATT_BIND_BASE + index]);
        self.b
            .decorate(var_id, DEC_INPUT_ATTACHMENT_INDEX, &[index]);
        self.b.name(var_id, &format!("in_subpass_color_{index}"));

        let img_val = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[img_ty, img_val, var_id]);

        let ty_i32 = self.b.ty_i32();
        let ty_ivec2 = self.b.ty_vec(ty_i32, 2);
        let c0_i = self.b.const_i32(0);
        let coord0 = self.b.const_composite(ty_ivec2, &[c0_i, c0_i]);
        let vec4_ty = self.b.ty_vec(sampled_scalar, 4);
        let raw4 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_IMAGE_READ,
            &[vec4_ty, raw4, img_val, coord0],
        );

        // Adapt vec4 subpass load to the exact component count & scalar type of `param_ty`.
        let n_comps = vec_len(param_ty).unwrap_or(1);
        let shaped = if n_comps == 4 {
            raw4
        } else if n_comps == 1 {
            let ex = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_EXTRACT,
                &[sampled_scalar, ex, raw4, 0],
            );
            ex
        } else {
            let sub_ty = self.b.ty_vec(sampled_scalar, n_comps);
            let mut lanes = Vec::with_capacity(n_comps as usize);
            for i in 0..n_comps {
                let ex = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[sampled_scalar, ex, raw4, i],
                );
                lanes.push(ex);
            }
            let out = self.b.alloc_id();
            let mut ops = vec![sub_ty, out];
            ops.extend(lanes);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            out
        };
        let shaped_spv_ty = if n_comps == 1 {
            sampled_scalar
        } else {
            self.b.ty_vec(sampled_scalar, n_comps)
        };
        self.adapt_stage_input_to_lir(shaped, shaped_spv_ty, param_ty, false, is_signed)
    }

    /// Lower graphics-stage builtins (`VertexId`, `InstanceId`, `BaseVertex`, `BaseInstance`,
    /// `Position`/`FragCoord`, `FrontFacing`, `SampleId`, `SampleMask`, `PointCoord`, `Layer`).
    pub(crate) fn try_emit_graphics_builtin(
        &mut self,
        bi: AirBuiltin,
        target_ty: &LirType,
    ) -> Result<Option<Id>, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let ty_bool = self.b.ty_bool();

        let (spv_bi, raw_ty, add_flat, is_sample_mask) = match bi {
            AirBuiltin::VertexId => (BI_VERTEX_INDEX, ty_u32, false, false),
            AirBuiltin::InstanceId => (BI_INSTANCE_INDEX, ty_u32, false, false),
            AirBuiltin::BaseVertex => {
                self.b.add_capability(CAP_DRAW_PARAMETERS);
                (BI_BASE_VERTEX, ty_u32, false, false)
            }
            AirBuiltin::BaseInstance => {
                self.b.add_capability(CAP_DRAW_PARAMETERS);
                (BI_BASE_INSTANCE, ty_u32, false, false)
            }
            AirBuiltin::Position => (BI_FRAG_COORD, self.b.ty_vec(ty_f32, 4), false, false),
            AirBuiltin::FrontFacing => (BI_FRONT_FACING, ty_bool, false, false),
            AirBuiltin::SampleId => {
                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                (BI_SAMPLE_ID, ty_u32, true, false)
            }
            AirBuiltin::PointCoord => (BI_POINT_COORD, self.b.ty_vec(ty_f32, 2), false, false),
            AirBuiltin::RenderTargetArrayIndex => {
                self.b.add_capability(CAP_SHADER_LAYER);
                (BI_LAYER, ty_u32, true, false)
            }
            _ => return Ok(None),
        };

        let var_id = if let Some(&vid) = self.builtin_vars.get(&bi) {
            vid
        } else {
            let ptr_ty = self.b.ty_ptr(SC_INPUT, raw_ty);
            let vid = self.b.global_var(ptr_ty, SC_INPUT, None);
            self.b.decorate(vid, DEC_BUILTIN, &[spv_bi]);
            if add_flat {
                self.b.decorate(vid, DEC_FLAT, &[]);
            }
            self.builtin_vars.insert(bi, vid);
            vid
        };

        let mut loaded = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[raw_ty, loaded, var_id]);
        if is_sample_mask {
            let ex = self.b.alloc_id();
            push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, ex, loaded, 0]);
            loaded = ex;
        }

        let dst_spv = self.lower_type(target_ty)?;
        let eff_raw_ty = if is_sample_mask { ty_u32 } else { raw_ty };
        if eff_raw_ty == dst_spv {
            return Ok(Some(loaded));
        }
        if bi == AirBuiltin::FrontFacing {
            return Ok(Some(loaded));
        }
        if scalar_is_float(target_ty) {
            // Handle e.g. vec4<f32> FragCoord -> vec3<f32> / vec2<f32> / vec4<f16>.
            let adapted = if let (AirBuiltin::Position, Some(n)) = (bi, vec_len(target_ty)) {
                if n < 4 {
                    let sub_ty = self.b.ty_vec(ty_f32, n);
                    let mut lanes = Vec::with_capacity(n as usize);
                    for i in 0..n {
                        let ex = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_f32, ex, loaded, i],
                        );
                        lanes.push(ex);
                    }
                    let c = self.b.alloc_id();
                    let mut ops = vec![sub_ty, c];
                    ops.extend(lanes);
                    push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                    c
                } else {
                    loaded
                }
            } else {
                loaded
            };
            return Ok(Some(self.adapt_f32_to_lir_float(adapted, target_ty)?));
        }
        let conv = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[dst_spv, conv, loaded]);
        Ok(Some(conv))
    }

    /// Store all Vertex/Fragment output fields into their declared `Output` globals and return.
    pub(crate) fn emit_stage_return(&mut self, val: Option<LirValId>) -> Result<(), AirError> {
        if self.stage_outputs.outputs.is_empty() {
            push_inst(&mut self.body, OP_RETURN, &[]);
            return Ok(());
        }
        let plan = self.stage_outputs.clone();
        let ret_val = match val {
            Some(vid) => Some(self.eval_val(vid)?),
            None => None,
        };
        for out_var in &plan.outputs {
            let field_val = if let Some(rv) = ret_val {
                if plan.is_struct_return {
                    let f_spv = self.lower_type(&out_var.air_field_ty)?;
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[f_spv, ex, rv, out_var.field_index as u32],
                    );
                    ex
                } else {
                    rv
                }
            } else {
                let f_spv = self.lower_type(&out_var.air_field_ty)?;
                self.b.const_null(f_spv)
            };
            let adapted = self.adapt_lir_to_stage_output(
                field_val,
                &out_var.air_field_ty,
                out_var.out_spv_ty,
                out_var.is_bool,
                out_var.is_signed,
                out_var.wrap_scalar_array,
            )?;
            push_inst(&mut self.body, OP_STORE, &[out_var.var_id, adapted]);
        }
        push_inst(&mut self.body, OP_RETURN, &[]);
        Ok(())
    }

    /// Lower `LirInst::Derivative` (`dFdx`, `dFdy`, `fwidth`, fine/coarse).
    pub(crate) fn emit_derivative(
        &mut self,
        ty: &LirType,
        axis: LirDerivAxis,
        ctrl: LirDerivControl,
        val_id: LirValId,
    ) -> Result<Id, AirError> {
        let raw = self.eval_val(val_id)?;
        let val_ty = self.type_of_val(val_id);
        let (f32_val, f32_spv) = self.ensure_f32_val(raw, &val_ty)?;
        let opcode = match (axis, ctrl) {
            (LirDerivAxis::X, LirDerivControl::None) => OP_DPDX,
            (LirDerivAxis::Y, LirDerivControl::None) => OP_DPDY,
            (LirDerivAxis::Width, LirDerivControl::None) => OP_FWIDTH,
            (LirDerivAxis::X, LirDerivControl::Fine) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_DPDX_FINE
            }
            (LirDerivAxis::Y, LirDerivControl::Fine) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_DPDY_FINE
            }
            (LirDerivAxis::Width, LirDerivControl::Fine) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_FWIDTH_FINE
            }
            (LirDerivAxis::X, LirDerivControl::Coarse) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_DPDX_COARSE
            }
            (LirDerivAxis::Y, LirDerivControl::Coarse) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_DPDY_COARSE
            }
            (LirDerivAxis::Width, LirDerivControl::Coarse) => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                OP_FWIDTH_COARSE
            }
        };
        let d = self.b.alloc_id();
        push_inst(&mut self.body, opcode, &[f32_spv, d, f32_val]);
        let dst_spv = self.lower_type(ty)?;
        if dst_spv != f32_spv {
            let conv = self.b.alloc_id();
            push_inst(&mut self.body, OP_F_CONVERT, &[dst_spv, conv, d]);
            Ok(conv)
        } else {
            Ok(d)
        }
    }

    /// Lower `LirInst::Discard` in Fragment shaders via SPIR-V `OpKill`.
    pub(crate) fn emit_discard(&mut self) -> Result<(), AirError> {
        if self.stage != ShaderStageKind::Fragment {
            return Err(AirError::Unsupported(
                "fragment discard is only supported in fragment shaders".to_string(),
            ));
        }
        push_inst(&mut self.body, OP_KILL, &[]);
        Ok(())
    }
}
