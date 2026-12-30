// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Texture, sampler, and storage image descriptor declaration & instruction emission
//! on Vulkan Set 2 (`BDA_SET_TEXTURES = 2`) for `air2-spirv`.

use std::collections::HashMap;

use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    ConstexprSamplerState, SamplerAddressMode, SamplerBorderColor, SamplerMipFilter, TextureAccess,
    TextureDim, TextureSampleKind,
};
use air2_core::BDA_SET_TEXTURES;
use air2_lower::{
    LirProgram, LirPtr, LirSampleLod, LirSamplerMeta, LirTexQueryKind, LirTextureMeta, LirType,
    LirValId, RootId,
};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, SpvBuilder, CAP_IMAGE_1D, CAP_IMAGE_CUBE_ARRAY, CAP_IMAGE_QUERY, CAP_SAMPLED_1D,
    CAP_SAMPLED_CUBE_ARRAY, CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
    CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT, DEC_BINDING, DEC_DESCRIPTOR_SET, DEC_NON_READABLE,
    DIM_1D, DIM_2D, DIM_3D, DIM_CUBE, GLSL_FLOOR, GLSL_FMAX, GLSL_NCLAMP, GLSL_ROUND_EVEN,
    GLSL_SCLAMP, GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, IMG_FMT_RGBA16F, IMG_FMT_RGBA32F,
    IMG_FMT_RGBA32I, IMG_FMT_RGBA32UI, IMG_FMT_UNKNOWN, IMG_OP_BIAS, IMG_OP_CONST_OFFSET,
    IMG_OP_GRAD, IMG_OP_LOD, IMG_OP_SAMPLE, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U,
    OP_CONVERT_U_TO_F, OP_EXT_INST, OP_F_ADD, OP_F_DIV, OP_F_MUL, OP_F_ORD_GREATER_THAN_EQUAL,
    OP_F_ORD_LESS_THAN, OP_F_SUB, OP_IMAGE_FETCH, OP_IMAGE_GATHER, OP_IMAGE_QUERY_LEVELS,
    OP_IMAGE_QUERY_SAMPLES, OP_IMAGE_QUERY_SIZE, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_READ,
    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_WRITE, OP_I_EQUAL,
    OP_I_SUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SAMPLED_IMAGE,
    OP_SELECT, OP_SELECTION_MERGE, OP_STORE, OP_S_CONVERT, OP_U_CONVERT, OP_VARIABLE, SC_FUNCTION,
    SC_UNIFORM_CONSTANT,
};

#[derive(Debug, Clone)]
pub(crate) struct DeclaredTexture {
    pub(crate) var_id: Id,
    pub(crate) img_ty: Id,
    pub(crate) sampled_scalar_ty: Id,
    pub(crate) dim: TextureDim,
    pub(crate) sample_kind: TextureSampleKind,
    pub(crate) is_storage: bool,
    pub(crate) spv_dim: u32,
    pub(crate) arrayed: bool,
    pub(crate) ms: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct DeclaredSampler {
    pub(crate) var_id: Id,
    pub(crate) samp_ty: Id,
    pub(crate) state: Option<ConstexprSamplerState>,
}

/// Declare Set 2 `UniformConstant` texture and sampler globals for a `LirProgram`.
pub(crate) fn declare_textures_and_samplers(
    b: &mut SpvBuilder,
    program: &LirProgram,
    caps: &TargetCaps,
) -> (
    Vec<DeclaredTexture>,
    Vec<DeclaredSampler>,
    HashMap<RootId, SpvPtrVal>,
) {
    let mut textures = Vec::with_capacity(program.graphics.textures.len());
    let mut samplers = Vec::with_capacity(program.graphics.samplers.len());
    let mut root_ptrs = HashMap::new();

    for tm in &program.graphics.textures {
        let decl = declare_one_texture(b, tm, caps);
        let idx = textures.len() as u32;
        let ptr_val = SpvPtrVal::Texture {
            var_id: decl.var_id,
            tex_idx: idx,
        };
        textures.push(decl);
        root_ptrs.insert(tm.root, ptr_val);
    }

    for sm in &program.graphics.samplers {
        let decl = declare_one_sampler(b, sm);
        let idx = samplers.len() as u32;
        let ptr_val = SpvPtrVal::Sampler {
            var_id: decl.var_id,
            samp_idx: idx,
        };
        samplers.push(decl);
        root_ptrs.insert(sm.root, ptr_val);
    }

    (textures, samplers, root_ptrs)
}

fn declare_one_texture(
    b: &mut SpvBuilder,
    tm: &LirTextureMeta,
    caps: &TargetCaps,
) -> DeclaredTexture {
    let sampled_scalar_ty = match tm.sample_kind {
        TextureSampleKind::Sint => b.ty_i32(),
        TextureSampleKind::Uint => b.ty_u32(),
        TextureSampleKind::Float | TextureSampleKind::Half | TextureSampleKind::Depth => b.ty_f32(),
    };
    let is_depth = tm.sample_kind == TextureSampleKind::Depth;
    let is_storage = tm.is_storage && !is_depth;
    let (spv_dim, arrayed, ms) = match tm.dim {
        TextureDim::D1 => {
            if is_storage {
                b.add_capability(CAP_IMAGE_1D);
            } else {
                b.add_capability(CAP_SAMPLED_1D);
            }
            (DIM_1D, false, false)
        }
        TextureDim::D1Array => {
            if is_storage {
                b.add_capability(CAP_IMAGE_1D);
            } else {
                b.add_capability(CAP_SAMPLED_1D);
            }
            (DIM_1D, true, false)
        }
        TextureDim::D2 => (DIM_2D, false, false),
        TextureDim::D2Array => (DIM_2D, true, false),
        TextureDim::D2Ms => (DIM_2D, false, true),
        TextureDim::D3 => (DIM_3D, false, false),
        TextureDim::Cube => {
            if is_storage {
                (DIM_2D, true, false)
            } else {
                (DIM_CUBE, false, false)
            }
        }
        TextureDim::CubeArray => {
            if is_storage {
                (DIM_2D, true, false)
            } else {
                b.add_capability(CAP_SAMPLED_CUBE_ARRAY);
                b.add_capability(CAP_IMAGE_CUBE_ARRAY);
                (DIM_CUBE, true, false)
            }
        }
    };

    let depth_word = u32::from(is_depth);
    let sampled_word = if is_storage { 2 } else { 1 };
    let img_fmt = if !is_storage {
        IMG_FMT_UNKNOWN
    } else if tm.access == TextureAccess::Write {
        // Write-only storage images only require StorageImageWriteWithoutFormat (universally
        // supported across RADV/Turnip/PanVK/ANV) and must stay Unknown to match any bound VkFormat.
        b.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        IMG_FMT_UNKNOWN
    } else if caps.has_storage_image_read_without_format {
        b.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        b.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        IMG_FMT_UNKNOWN
    } else {
        // Explicit SPIR-V image format for read/rw storage images on targets without
        // StorageImageReadWithoutFormat (e.g. ANV); host vk_common_spv_storage_fmt patches
        // this OpTypeImage format word to the exact bound VkImageView format at PSO creation.
        match tm.sample_kind {
            TextureSampleKind::Half => IMG_FMT_RGBA16F,
            TextureSampleKind::Sint => IMG_FMT_RGBA32I,
            TextureSampleKind::Uint => IMG_FMT_RGBA32UI,
            TextureSampleKind::Float | TextureSampleKind::Depth => IMG_FMT_RGBA32F,
        }
    };

    let img_ty = b.ty_image(
        sampled_scalar_ty,
        spv_dim,
        depth_word,
        u32::from(arrayed),
        u32::from(ms),
        sampled_word,
        img_fmt,
    );
    let ptr_img = b.ty_ptr(SC_UNIFORM_CONSTANT, img_ty);
    let var_id = b.global_var(ptr_img, SC_UNIFORM_CONSTANT, None);
    b.decorate(var_id, DEC_DESCRIPTOR_SET, &[BDA_SET_TEXTURES]);
    b.decorate(var_id, DEC_BINDING, &[tm.binding]);
    if is_storage && tm.access == TextureAccess::Write && img_fmt == IMG_FMT_UNKNOWN {
        b.decorate(var_id, DEC_NON_READABLE, &[]);
    }
    b.name(var_id, &format!("tex_{}", tm.metal_slot));

    DeclaredTexture {
        var_id,
        img_ty,
        sampled_scalar_ty,
        dim: tm.dim,
        sample_kind: tm.sample_kind,
        is_storage,
        spv_dim,
        arrayed,
        ms,
    }
}

fn declare_one_sampler(b: &mut SpvBuilder, sm: &LirSamplerMeta) -> DeclaredSampler {
    let samp_ty = b.ty_sampler();
    let ptr_samp = b.ty_ptr(SC_UNIFORM_CONSTANT, samp_ty);
    let var_id = b.global_var(ptr_samp, SC_UNIFORM_CONSTANT, None);
    b.decorate(var_id, DEC_DESCRIPTOR_SET, &[BDA_SET_TEXTURES]);
    b.decorate(var_id, DEC_BINDING, &[sm.binding]);
    b.name(var_id, &format!("samp_{}", sm.metal_slot));
    DeclaredSampler {
        var_id,
        samp_ty,
        state: sm.state,
    }
}

fn vec_len_of(ty: &LirType) -> u32 {
    match ty {
        LirType::Vec { len, .. } => u32::from(*len),
        _ => 1,
    }
}

impl<'a> FuncEmitCtx<'a> {
    fn resolve_tex_decl(&mut self, ptr: &LirPtr) -> Result<Option<DeclaredTexture>, AirError> {
        let p = self.resolve_lir_ptr(ptr)?;
        match p {
            SpvPtrVal::Texture { tex_idx, .. } => Ok(self.textures.get(tex_idx as usize).cloned()),
            SpvPtrVal::Null => Ok(None),
            other => Err(AirError::Lower(format!(
                "expected texture pointer for texture op, got {other:?}"
            ))),
        }
    }

    fn coerce_scalar_to_i32(&mut self, val: Id, val_ty: &LirType) -> Result<Id, AirError> {
        let ty_i32 = self.b.ty_i32();
        let src_spv = self.lower_type(val_ty)?;
        if src_spv == ty_i32 {
            return Ok(val);
        }
        let ty_u32 = self.b.ty_u32();
        let as_u32 = if src_spv == ty_u32 {
            val
        } else {
            let c = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, c, val]);
            c
        };
        let bc = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[ty_i32, bc, as_u32]);
        Ok(bc)
    }

    fn coerce_scalar_to_f32(&mut self, val: Id, val_ty: &LirType) -> Result<Id, AirError> {
        let ty_f32 = self.b.ty_f32();
        match val_ty {
            LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64 => {
                Ok(self.ensure_f32_val(val, val_ty)?.0)
            }
            _ => {
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_CONVERT_U_TO_F, &[ty_f32, res, val]);
                Ok(res)
            }
        }
    }

    fn build_float_sample_coord(
        &mut self,
        coord_id: LirValId,
        array_index: Option<LirValId>,
        dim: TextureDim,
    ) -> Result<Id, AirError> {
        let raw_ty = self.type_of_val(coord_id);
        let raw = self.eval_val(coord_id)?;
        let (f_coord, _) = self.ensure_f32_val(raw, &raw_ty)?;
        let ty_f32 = self.b.ty_f32();
        let base_n = match dim {
            TextureDim::D1 | TextureDim::D1Array => 1u32,
            TextureDim::D2 | TextureDim::D2Array | TextureDim::D2Ms => 2u32,
            TextureDim::D3 | TextureDim::Cube | TextureDim::CubeArray => 3u32,
        };
        let src_n = vec_len_of(&raw_ty);
        let mut lanes = Vec::with_capacity((base_n + 1) as usize);
        if src_n == 1 {
            lanes.push(f_coord);
            for _ in 1..base_n {
                lanes.push(self.b.const_f32(0.0));
            }
        } else {
            for i in 0..base_n {
                if i < src_n {
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_f32, ex, f_coord, i],
                    );
                    lanes.push(ex);
                } else {
                    lanes.push(self.b.const_f32(0.0));
                }
            }
        }
        if let Some(ai) = array_index {
            let ai_ty = self.type_of_val(ai);
            let ai_v = self.eval_val(ai)?;
            lanes.push(self.coerce_scalar_to_f32(ai_v, &ai_ty)?);
        }
        if lanes.len() == 1 {
            Ok(lanes[0])
        } else {
            let vty = self.b.ty_vec(ty_f32, lanes.len() as u32);
            let out = self.b.alloc_id();
            let mut ops = vec![vty, out];
            ops.extend(lanes);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            Ok(out)
        }
    }

    fn build_int_texel_coord(
        &mut self,
        coord_id: LirValId,
        array_index: Option<LirValId>,
        decl: &DeclaredTexture,
    ) -> Result<Id, AirError> {
        let raw_ty = self.type_of_val(coord_id);
        let raw = self.eval_val(coord_id)?;
        let ty_i32 = self.b.ty_i32();
        let base_n = match decl.spv_dim {
            DIM_1D => 1u32,
            DIM_2D => 2u32,
            _ => 3u32,
        };
        let src_n = vec_len_of(&raw_ty);
        let elem_ty = match &raw_ty {
            LirType::Vec { elem, .. } => elem.as_ref().clone(),
            other => other.clone(),
        };
        let elem_spv = self.lower_type(&elem_ty)?;
        let mut lanes = Vec::with_capacity((base_n + 1) as usize);
        if src_n == 1 {
            lanes.push(self.coerce_scalar_to_i32(raw, &elem_ty)?);
            for _ in 1..base_n {
                lanes.push(self.b.const_i32(0));
            }
        } else {
            for i in 0..base_n {
                if i < src_n {
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[elem_spv, ex, raw, i],
                    );
                    lanes.push(self.coerce_scalar_to_i32(ex, &elem_ty)?);
                } else {
                    lanes.push(self.b.const_i32(0));
                }
            }
        }
        if decl.arrayed {
            if let Some(ai) = array_index {
                let ai_ty = self.type_of_val(ai);
                let ai_v = self.eval_val(ai)?;
                lanes.push(self.coerce_scalar_to_i32(ai_v, &ai_ty)?);
            } else {
                lanes.push(self.b.const_i32(0));
            }
        }
        if lanes.len() == 1 {
            Ok(lanes[0])
        } else {
            let vty = self.b.ty_vec(ty_i32, lanes.len() as u32);
            let out = self.b.alloc_id();
            let mut ops = vec![vty, out];
            ops.extend(lanes);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            Ok(out)
        }
    }

    fn make_const_offset_id(&mut self, offsets: &[i32], dim: TextureDim) -> Id {
        let n = match dim {
            TextureDim::D1 | TextureDim::D1Array => 1usize,
            TextureDim::D2 | TextureDim::D2Array | TextureDim::D2Ms => 2usize,
            _ => 3usize,
        };
        if n == 1 {
            return self.b.const_i32(offsets.first().copied().unwrap_or(0));
        }
        let ty_i32 = self.b.ty_i32();
        let vty = self.b.ty_vec(ty_i32, n as u32);
        let elems: Vec<Id> = (0..n)
            .map(|i| self.b.const_i32(offsets.get(i).copied().unwrap_or(0)))
            .collect();
        self.b.const_composite(vty, &elems)
    }

    /// Adapt a SPIR-V image load/sample result (`vec4<f32/i32/u32>` or scalar `f32`)
    /// to the destination LIR type (including optional 2-field Apple Metal residency struct).
    fn adapt_tex_result(
        &mut self,
        raw: Id,
        raw_is_scalar: bool,
        decl: &DeclaredTexture,
        dst_ty: &LirType,
    ) -> Result<Id, AirError> {
        if let LirType::Struct { fields, .. } = dst_ty {
            if fields.len() == 2 {
                let v0 = self.adapt_tex_value_core(raw, raw_is_scalar, decl, &fields[0])?;
                let z_spv = self.lower_type(&fields[1])?;
                let z = self.b.const_null(z_spv);
                let st_spv = self.lower_type(dst_ty)?;
                let out = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_CONSTRUCT,
                    &[st_spv, out, v0, z],
                );
                return Ok(out);
            }
        }
        self.adapt_tex_value_core(raw, raw_is_scalar, decl, dst_ty)
    }

    fn adapt_tex_value_core(
        &mut self,
        raw: Id,
        raw_is_scalar: bool,
        decl: &DeclaredTexture,
        dst_ty: &LirType,
    ) -> Result<Id, AirError> {
        let dst_n = vec_len_of(dst_ty);
        let shaped = if raw_is_scalar || dst_n == 4 {
            raw
        } else if dst_n == 1 {
            let ex = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_EXTRACT,
                &[decl.sampled_scalar_ty, ex, raw, 0],
            );
            ex
        } else {
            let sub_ty = self.b.ty_vec(decl.sampled_scalar_ty, dst_n);
            let mut lanes = Vec::with_capacity(dst_n as usize);
            for i in 0..dst_n {
                let ex = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[decl.sampled_scalar_ty, ex, raw, i],
                );
                lanes.push(ex);
            }
            let c = self.b.alloc_id();
            let mut ops = vec![sub_ty, c];
            ops.extend(lanes);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            c
        };

        let dst_spv = self.lower_type(dst_ty)?;
        let shaped_ty = if raw_is_scalar || dst_n == 1 {
            decl.sampled_scalar_ty
        } else {
            self.b.ty_vec(decl.sampled_scalar_ty, dst_n)
        };
        if shaped_ty == dst_spv {
            return Ok(shaped);
        }
        match decl.sample_kind {
            TextureSampleKind::Float | TextureSampleKind::Half | TextureSampleKind::Depth => {
                self.adapt_f32_to_lir_float(shaped, dst_ty)
            }
            TextureSampleKind::Sint => {
                let ty_u32 = self.b.ty_u32();
                let u32_ty = if dst_n == 1 {
                    ty_u32
                } else {
                    self.b.ty_vec(ty_u32, dst_n)
                };
                let bc = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[u32_ty, bc, shaped]);
                if dst_spv == u32_ty {
                    Ok(bc)
                } else {
                    let conv = self.b.alloc_id();
                    push_inst(&mut self.body, OP_S_CONVERT, &[dst_spv, conv, bc]);
                    Ok(conv)
                }
            }
            TextureSampleKind::Uint => {
                let conv = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[dst_spv, conv, shaped]);
                Ok(conv)
            }
        }
    }

    /// Lower `LirInst::TexSample` (float/depth sampling, depth compare, gather, and
    /// integer-texture nearest fetch fallback), supporting dynamically tagged texture/sampler pointers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_tex_sample(
        &mut self,
        ty: &LirType,
        tex: &LirPtr,
        sampler: &LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        depth_ref: Option<LirValId>,
        const_offset: Option<&[i32]>,
        lod: LirSampleLod,
        gather_comp: Option<u32>,
    ) -> Result<Id, AirError> {
        let tp = self.resolve_lir_ptr(tex)?;
        let sp = self.resolve_lir_ptr(sampler)?;
        if let SpvPtrVal::Tagged {
            tag,
            candidates_idx,
            ..
        } = tp
        {
            let spv_ty = self.lower_type(ty)?;
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
            let res_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
            let c0 = self.b.const_null(spv_ty);
            push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
            let ty_bool = self.b.ty_bool();
            let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
            for (idx, cand) in cands.into_iter().enumerate() {
                if let SpvPtrVal::Texture { tex_idx, .. } = cand {
                    let c_idx = self.b.const_u32(idx as u32);
                    let is_arm = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_arm, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let tdecl = self.textures[tex_idx as usize].clone();
                    let v = self.emit_tex_sample_with_decls(
                        ty,
                        &tdecl,
                        sp,
                        coord,
                        array_index,
                        depth_ref,
                        const_offset,
                        lod,
                        gather_comp,
                    )?;
                    push_inst(&mut self.body, OP_STORE, &[res_var, v]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
            return Ok(out);
        }
        let Some(tdecl) = self.resolve_tex_decl(tex)? else {
            let spv_ty = self.lower_type(ty)?;
            return Ok(self.b.const_null(spv_ty));
        };
        self.emit_tex_sample_with_decls(
            ty,
            &tdecl,
            sp,
            coord,
            array_index,
            depth_ref,
            const_offset,
            lod,
            gather_comp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tex_sample_with_decls(
        &mut self,
        ty: &LirType,
        tdecl: &DeclaredTexture,
        sp: SpvPtrVal,
        coord: LirValId,
        array_index: Option<LirValId>,
        depth_ref: Option<LirValId>,
        const_offset: Option<&[i32]>,
        lod: LirSampleLod,
        gather_comp: Option<u32>,
    ) -> Result<Id, AirError> {
        if let SpvPtrVal::Tagged {
            tag,
            candidates_idx,
            ..
        } = sp
        {
            let spv_ty = self.lower_type(ty)?;
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
            let res_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
            let c0 = self.b.const_null(spv_ty);
            push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
            let ty_bool = self.b.ty_bool();
            let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
            for (idx, cand) in cands.into_iter().enumerate() {
                if let SpvPtrVal::Sampler { samp_idx, .. } = cand {
                    let c_idx = self.b.const_u32(idx as u32);
                    let is_arm = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_arm, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let sdecl = self.samplers[samp_idx as usize].clone();
                    let v = self.emit_tex_sample_direct(
                        ty,
                        tdecl,
                        &sdecl,
                        coord,
                        array_index,
                        depth_ref,
                        const_offset,
                        lod,
                        gather_comp,
                    )?;
                    push_inst(&mut self.body, OP_STORE, &[res_var, v]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
            return Ok(out);
        }
        let sdecl = match sp {
            SpvPtrVal::Sampler { samp_idx, .. } => self.samplers[samp_idx as usize].clone(),
            SpvPtrVal::Null => {
                let spv_ty = self.lower_type(ty)?;
                return Ok(self.b.const_null(spv_ty));
            }
            other => {
                return Err(AirError::Lower(format!(
                    "expected sampler pointer for texture op, got {other:?}"
                )));
            }
        };
        self.emit_tex_sample_direct(
            ty,
            tdecl,
            &sdecl,
            coord,
            array_index,
            depth_ref,
            const_offset,
            lod,
            gather_comp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tex_sample_direct(
        &mut self,
        ty: &LirType,
        tdecl: &DeclaredTexture,
        sdecl: &DeclaredSampler,
        coord: LirValId,
        array_index: Option<LirValId>,
        depth_ref: Option<LirValId>,
        const_offset: Option<&[i32]>,
        lod: LirSampleLod,
        gather_comp: Option<u32>,
    ) -> Result<Id, AirError> {
        let int_state = sdecl.state.filter(|s| {
            gather_comp.is_none()
                && !tdecl.ms
                && matches!(
                    tdecl.sample_kind,
                    TextureSampleKind::Uint | TextureSampleKind::Sint
                )
                && !matches!(tdecl.dim, TextureDim::Cube | TextureDim::CubeArray)
                && (s.mip_filter == SamplerMipFilter::None
                    || matches!(lod, LirSampleLod::Zero | LirSampleLod::Explicit(_)))
        });
        if let Some(samp_state) = int_state {
            return self.emit_integer_texture_sample(
                ty,
                tdecl,
                samp_state,
                coord,
                array_index,
                const_offset,
                lod,
            );
        }

        let img_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[tdecl.img_ty, img_val, tdecl.var_id],
        );

        let samp_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[sdecl.samp_ty, samp_val, sdecl.var_id],
        );
        let si_ty = self.b.ty_sampled_image(tdecl.img_ty);
        let si_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SAMPLED_IMAGE,
            &[si_ty, si_val, img_val, samp_val],
        );

        let coord_id = self.build_float_sample_coord(coord, array_index, tdecl.dim)?;
        let vec4_ty = self.b.ty_vec(tdecl.sampled_scalar_ty, 4);

        if let Some(comp) = gather_comp {
            let c_comp = self.b.const_u32(comp.min(3));
            let res = self.b.alloc_id();
            let mut ops = vec![vec4_ty, res, si_val, coord_id, c_comp];
            if let Some(off) = const_offset {
                let off_id = self.make_const_offset_id(off, tdecl.dim);
                ops.push(IMG_OP_CONST_OFFSET);
                ops.push(off_id);
            }
            push_inst(&mut self.body, OP_IMAGE_GATHER, &ops);
            return self.adapt_tex_result(res, false, tdecl, ty);
        }

        if let Some(dref_vid) = depth_ref {
            let dref_ty = self.type_of_val(dref_vid);
            let dref_raw = self.eval_val(dref_vid)?;
            let (dref_f32, _) = self.ensure_f32_val(dref_raw, &dref_ty)?;
            let ty_f32 = self.b.ty_f32();
            let res = self.b.alloc_id();
            let mut img_mask = 0u32;
            let mut img_args = Vec::new();
            let opcode = match lod {
                LirSampleLod::Auto => OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                LirSampleLod::Bias(bv) => {
                    let bty = self.type_of_val(bv);
                    let bval = self.eval_val(bv)?;
                    let (bf32, _) = self.ensure_f32_val(bval, &bty)?;
                    img_mask |= IMG_OP_BIAS;
                    img_args.push(bf32);
                    OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                }
                LirSampleLod::Zero => {
                    img_mask |= IMG_OP_LOD;
                    img_args.push(self.b.const_f32(0.0));
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                }
                LirSampleLod::Explicit(lv) => {
                    let lty = self.type_of_val(lv);
                    let lval = self.eval_val(lv)?;
                    let (lf32, _) = self.ensure_f32_val(lval, &lty)?;
                    img_mask |= IMG_OP_LOD;
                    img_args.push(lf32);
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                }
                LirSampleLod::Grad { ddx, ddy } => {
                    let xty = self.type_of_val(ddx);
                    let xval = self.eval_val(ddx)?;
                    let (xf32, _) = self.ensure_f32_val(xval, &xty)?;
                    let yty = self.type_of_val(ddy);
                    let yval = self.eval_val(ddy)?;
                    let (yf32, _) = self.ensure_f32_val(yval, &yty)?;
                    img_mask |= IMG_OP_GRAD;
                    img_args.push(xf32);
                    img_args.push(yf32);
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                }
            };
            if let Some(off) = const_offset {
                let off_id = self.make_const_offset_id(off, tdecl.dim);
                img_mask |= IMG_OP_CONST_OFFSET;
                img_args.push(off_id);
            }
            let mut ops = vec![ty_f32, res, si_val, coord_id, dref_f32];
            if img_mask != 0 {
                ops.push(img_mask);
                ops.extend(img_args);
            }
            push_inst(&mut self.body, opcode, &ops);
            return self.adapt_tex_result(res, true, tdecl, ty);
        }

        let res = self.b.alloc_id();
        let mut img_mask = 0u32;
        let mut img_args = Vec::new();
        let opcode = match lod {
            LirSampleLod::Auto => OP_IMAGE_SAMPLE_IMPLICIT_LOD,
            LirSampleLod::Bias(bv) => {
                let bty = self.type_of_val(bv);
                let bval = self.eval_val(bv)?;
                let (bf32, _) = self.ensure_f32_val(bval, &bty)?;
                img_mask |= IMG_OP_BIAS;
                img_args.push(bf32);
                OP_IMAGE_SAMPLE_IMPLICIT_LOD
            }
            LirSampleLod::Zero => {
                img_mask |= IMG_OP_LOD;
                img_args.push(self.b.const_f32(0.0));
                OP_IMAGE_SAMPLE_EXPLICIT_LOD
            }
            LirSampleLod::Explicit(lv) => {
                let lty = self.type_of_val(lv);
                let lval = self.eval_val(lv)?;
                let (lf32, _) = self.ensure_f32_val(lval, &lty)?;
                img_mask |= IMG_OP_LOD;
                img_args.push(lf32);
                OP_IMAGE_SAMPLE_EXPLICIT_LOD
            }
            LirSampleLod::Grad { ddx, ddy } => {
                let xty = self.type_of_val(ddx);
                let xval = self.eval_val(ddx)?;
                let (xf32, _) = self.ensure_f32_val(xval, &xty)?;
                let yty = self.type_of_val(ddy);
                let yval = self.eval_val(ddy)?;
                let (yf32, _) = self.ensure_f32_val(yval, &yty)?;
                img_mask |= IMG_OP_GRAD;
                img_args.push(xf32);
                img_args.push(yf32);
                OP_IMAGE_SAMPLE_EXPLICIT_LOD
            }
        };
        if let Some(off) = const_offset {
            let off_id = self.make_const_offset_id(off, tdecl.dim);
            img_mask |= IMG_OP_CONST_OFFSET;
            img_args.push(off_id);
        }
        let mut ops = vec![vec4_ty, res, si_val, coord_id];
        if img_mask != 0 {
            ops.push(img_mask);
            ops.extend(img_args);
        }
        push_inst(&mut self.body, opcode, &ops);
        self.adapt_tex_result(res, false, tdecl, ty)
    }

    fn clamp_texel_index(&mut self, v: Id, max_f: Id, max_i: Id) -> Id {
        let glsl = self.b.glsl_ext_id;
        let ty_f32 = self.b.ty_f32();
        let ty_i32 = self.b.ty_i32();
        let zero_f = self.b.const_f32(0.0);
        let zero_i = self.b.const_i32(0);
        let clamped_f = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[ty_f32, clamped_f, glsl, GLSL_NCLAMP, v, zero_f, max_f],
        );
        let as_i = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_CONVERT_F_TO_S,
            &[ty_i32, as_i, clamped_f],
        );
        let out_i = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[ty_i32, out_i, glsl, GLSL_SCLAMP, as_i, zero_i, max_i],
        );
        out_i
    }

    /// Lower non-cube integer texture `.sample()` with a constexpr sampler and known LOD
    /// (`mip_filter == None`, `Zero`, or `Explicit`) to nearest-neighbor `OpImageFetch` with
    /// exact constexpr sampler addressing/coordinates.
    #[allow(clippy::too_many_arguments)]
    fn emit_integer_texture_sample(
        &mut self,
        ty: &LirType,
        tdecl: &DeclaredTexture,
        samp_state: ConstexprSamplerState,
        coord: LirValId,
        array_index: Option<LirValId>,
        const_offset: Option<&[i32]>,
        lod: LirSampleLod,
    ) -> Result<Id, AirError> {
        self.b.add_capability(CAP_IMAGE_QUERY);
        let glsl = self.b.glsl_ext_id;
        let ty_f32 = self.b.ty_f32();
        let ty_i32 = self.b.ty_i32();
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let vec4_ty = self.b.ty_vec(tdecl.sampled_scalar_ty, 4);

        let img_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[tdecl.img_ty, img_val, tdecl.var_id],
        );

        let zero_f = self.b.const_f32(0.0);
        let one_f = self.b.const_f32(1.0);
        let two_f = self.b.const_f32(2.0);
        let zero_i = self.b.const_i32(0);
        let one_i = self.b.const_i32(1);
        let zero_u = self.b.const_u32(0);
        let one_u = self.b.const_u32(1);

        let lod_i = if samp_state.mip_filter == SamplerMipFilter::None {
            zero_i
        } else if let LirSampleLod::Explicit(lv) = lod {
            let lty = self.type_of_val(lv);
            let lval = self.eval_val(lv)?;
            let (lod_f, _) = self.ensure_f32_val(lval, &lty)?;
            let num_levels = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_IMAGE_QUERY_LEVELS,
                &[ty_u32, num_levels, img_val],
            );
            let safe_levels = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_u32, safe_levels, glsl, GLSL_UMAX, num_levels, one_u],
            );
            let max_lod = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_I_SUB,
                &[ty_u32, max_lod, safe_levels, one_u],
            );
            let max_lod_f = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_CONVERT_U_TO_F,
                &[ty_f32, max_lod_f, max_lod],
            );
            let rounded = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_f32, rounded, glsl, GLSL_ROUND_EVEN, lod_f],
            );
            let clamped_f = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[
                    ty_f32,
                    clamped_f,
                    glsl,
                    GLSL_NCLAMP,
                    rounded,
                    zero_f,
                    max_lod_f,
                ],
            );
            let lod_raw = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_CONVERT_F_TO_U,
                &[ty_u32, lod_raw, clamped_f],
            );
            let lod_u = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_u32, lod_u, glsl, GLSL_UMIN, lod_raw, max_lod],
            );
            let lod_s = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[ty_i32, lod_s, lod_u]);
            lod_s
        } else {
            zero_i
        };

        let num_axes: u32 = match tdecl.dim {
            TextureDim::D1 | TextureDim::D1Array => 1,
            TextureDim::D2 | TextureDim::D2Array => 2,
            TextureDim::D3 => 3,
            TextureDim::Cube | TextureDim::CubeArray | TextureDim::D2Ms => unreachable!(),
        };
        let size_n = num_axes + u32::from(tdecl.arrayed);
        let size_ty = if size_n == 1 {
            ty_u32
        } else {
            self.b.ty_vec(ty_u32, size_n)
        };
        let sz_u = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_IMAGE_QUERY_SIZE_LOD,
            &[size_ty, sz_u, img_val, lod_i],
        );

        let raw_coord_ty = self.type_of_val(coord);
        let raw_coord = self.eval_val(coord)?;
        let (f_coord, _) = self.ensure_f32_val(raw_coord, &raw_coord_ty)?;
        let src_n = vec_len_of(&raw_coord_ty);

        let mut axis_coords = Vec::with_capacity((num_axes + 1) as usize);
        let mut any_oob: Option<Id> = None;

        for axis in 0..num_axes {
            let coord_c = if src_n == 1 {
                if axis == 0 {
                    f_coord
                } else {
                    zero_f
                }
            } else if axis < src_n {
                let ex = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_f32, ex, f_coord, axis],
                );
                ex
            } else {
                zero_f
            };
            let dim_u_c = if size_n == 1 {
                sz_u
            } else {
                let ex = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_COMPOSITE_EXTRACT,
                    &[ty_u32, ex, sz_u, axis],
                );
                ex
            };
            let dim_i_c = self.b.alloc_id();
            push_inst(&mut self.body, OP_BITCAST, &[ty_i32, dim_i_c, dim_u_c]);
            let dim_f_c = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_CONVERT_U_TO_F,
                &[ty_f32, dim_f_c, dim_u_c],
            );

            let dim_f_m1 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_F_SUB,
                &[ty_f32, dim_f_m1, dim_f_c, one_f],
            );
            let max_f = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_f32, max_f, glsl, GLSL_FMAX, dim_f_m1, zero_f],
            );
            let dim_i_m1 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_I_SUB,
                &[ty_i32, dim_i_m1, dim_i_c, one_i],
            );
            let max_i = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_i32, max_i, glsl, GLSL_SMAX, dim_i_m1, zero_i],
            );

            let unnorm = if samp_state.pixel_coords {
                coord_c
            } else {
                let m = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_MUL, &[ty_f32, m, coord_c, dim_f_c]);
                m
            };
            let mut p = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_f32, p, glsl, GLSL_FLOOR, unnorm],
            );
            let off_i = const_offset
                .and_then(|s| s.get(axis as usize).copied())
                .unwrap_or(0);
            if off_i != 0 {
                let off_lit = self.b.const_f32(off_i as f32);
                let add = self.b.alloc_id();
                push_inst(&mut self.body, OP_F_ADD, &[ty_f32, add, p, off_lit]);
                p = add;
            }

            let wrapped = match samp_state.address[axis as usize] {
                SamplerAddressMode::ClampToEdge => p,
                SamplerAddressMode::ClampToBorder => {
                    let ge_zero = self.b.alloc_id();
                    let lt_dim = self.b.alloc_id();
                    let in_b = self.b.alloc_id();
                    let oob_c = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[ty_bool, ge_zero, p, zero_f],
                    );
                    push_inst(
                        &mut self.body,
                        OP_F_ORD_LESS_THAN,
                        &[ty_bool, lt_dim, p, dim_f_c],
                    );
                    push_inst(
                        &mut self.body,
                        OP_LOGICAL_AND,
                        &[ty_bool, in_b, ge_zero, lt_dim],
                    );
                    push_inst(&mut self.body, OP_LOGICAL_NOT, &[ty_bool, oob_c, in_b]);
                    any_oob = Some(match any_oob {
                        Some(prev) => {
                            let o = self.b.alloc_id();
                            push_inst(&mut self.body, OP_LOGICAL_OR, &[ty_bool, o, prev, oob_c]);
                            o
                        }
                        None => oob_c,
                    });
                    p
                }
                SamplerAddressMode::Repeat => {
                    let safe_dim = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, safe_dim, glsl, GLSL_FMAX, dim_f_c, one_f],
                    );
                    let p_over = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_DIV, &[ty_f32, p_over, p, safe_dim]);
                    let q = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, q, glsl, GLSL_FLOOR, p_over],
                    );
                    let q_dim = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, q_dim, q, safe_dim]);
                    let t = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_SUB, &[ty_f32, t, p, q_dim]);
                    t
                }
                SamplerAddressMode::MirroredRepeat => {
                    let two_dim = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, two_dim, dim_f_c, two_f]);
                    let period = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, period, glsl, GLSL_FMAX, two_dim, two_f],
                    );
                    let p_over = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_DIV, &[ty_f32, p_over, p, period]);
                    let q = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_EXT_INST,
                        &[ty_f32, q, glsl, GLSL_FLOOR, p_over],
                    );
                    let q_per = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_MUL, &[ty_f32, q_per, q, period]);
                    let t = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_SUB, &[ty_f32, t, p, q_per]);
                    let ge_dim = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[ty_bool, ge_dim, t, dim_f_c],
                    );
                    let per_m1 = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_SUB, &[ty_f32, per_m1, period, one_f]);
                    let refl = self.b.alloc_id();
                    push_inst(&mut self.body, OP_F_SUB, &[ty_f32, refl, per_m1, t]);
                    let sel = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECT, &[ty_f32, sel, ge_dim, refl, t]);
                    sel
                }
            };
            axis_coords.push(self.clamp_texel_index(wrapped, max_f, max_i));
        }

        if tdecl.arrayed {
            let num_layers = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_EXTRACT,
                &[ty_u32, num_layers, sz_u, num_axes],
            );
            let safe_layers = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_EXT_INST,
                &[ty_u32, safe_layers, glsl, GLSL_UMAX, num_layers, one_u],
            );
            let max_layer = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_I_SUB,
                &[ty_u32, max_layer, safe_layers, one_u],
            );
            let layer_i = if let Some(ai) = array_index {
                let ai_ty = self.type_of_val(ai);
                let ai_v = self.eval_val(ai)?;
                let ai_s = self.coerce_scalar_to_i32(ai_v, &ai_ty)?;
                let ai_u = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[ty_u32, ai_u, ai_s]);
                let cl_u = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_EXT_INST,
                    &[ty_u32, cl_u, glsl, GLSL_UMIN, ai_u, max_layer],
                );
                let cl_i = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[ty_i32, cl_i, cl_u]);
                cl_i
            } else {
                zero_i
            };
            axis_coords.push(layer_i);
        }

        let texel_coord = if axis_coords.len() == 1 {
            axis_coords[0]
        } else {
            let coord_vty = self.b.ty_vec(ty_i32, axis_coords.len() as u32);
            let c = self.b.alloc_id();
            let mut ops = vec![coord_vty, c];
            ops.extend(axis_coords);
            push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
            c
        };

        let loaded = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_IMAGE_FETCH,
            &[vec4_ty, loaded, img_val, texel_coord, IMG_OP_LOD, lod_i],
        );

        let final_val = if let Some(oob) = any_oob {
            let (z, o) = if tdecl.sample_kind == TextureSampleKind::Sint {
                (zero_i, one_i)
            } else {
                (zero_u, one_u)
            };
            let bcomps = match samp_state.border_color {
                SamplerBorderColor::TransparentBlack => [z, z, z, z],
                SamplerBorderColor::OpaqueBlack => [z, z, z, o],
                SamplerBorderColor::OpaqueWhite => [o, o, o, o],
            };
            let border_vec = self.b.const_composite(vec4_ty, &bcomps);
            let ty_v4b = self.b.ty_vec(ty_bool, 4);
            let oob_v4 = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v4b, oob_v4, oob, oob, oob, oob],
            );
            let sel = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SELECT,
                &[vec4_ty, sel, oob_v4, border_vec, loaded],
            );
            sel
        } else {
            loaded
        };

        self.adapt_tex_result(final_val, false, tdecl, ty)
    }

    /// Lower `LirInst::TexRead` (`OpImageRead` for storage images, `OpImageFetch` for sampled).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_tex_read(
        &mut self,
        ty: &LirType,
        tex: &LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        lod: Option<LirValId>,
        sample: Option<LirValId>,
    ) -> Result<Id, AirError> {
        let tp = self.resolve_lir_ptr(tex)?;
        if let SpvPtrVal::Tagged {
            tag,
            candidates_idx,
            ..
        } = tp
        {
            let spv_ty = self.lower_type(ty)?;
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
            let res_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
            let c0 = self.b.const_null(spv_ty);
            push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
            let ty_bool = self.b.ty_bool();
            let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
            for (idx, cand) in cands.into_iter().enumerate() {
                if let SpvPtrVal::Texture { tex_idx, .. } = cand {
                    let c_idx = self.b.const_u32(idx as u32);
                    let is_arm = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_arm, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let tdecl = self.textures[tex_idx as usize].clone();
                    let v =
                        self.emit_tex_read_direct(ty, &tdecl, coord, array_index, lod, sample)?;
                    push_inst(&mut self.body, OP_STORE, &[res_var, v]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
            return Ok(out);
        }
        let Some(tdecl) = self.resolve_tex_decl(tex)? else {
            let spv_ty = self.lower_type(ty)?;
            return Ok(self.b.const_null(spv_ty));
        };
        self.emit_tex_read_direct(ty, &tdecl, coord, array_index, lod, sample)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tex_read_direct(
        &mut self,
        ty: &LirType,
        tdecl: &DeclaredTexture,
        coord: LirValId,
        array_index: Option<LirValId>,
        lod: Option<LirValId>,
        sample: Option<LirValId>,
    ) -> Result<Id, AirError> {
        let img_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[tdecl.img_ty, img_val, tdecl.var_id],
        );
        let coord_id = self.build_int_texel_coord(coord, array_index, tdecl)?;
        let vec4_ty = self.b.ty_vec(tdecl.sampled_scalar_ty, 4);
        let res = self.b.alloc_id();

        if tdecl.is_storage {
            push_inst(
                &mut self.body,
                OP_IMAGE_READ,
                &[vec4_ty, res, img_val, coord_id],
            );
        } else if tdecl.ms {
            let samp_i = if let Some(sv) = sample {
                let sty = self.type_of_val(sv);
                let sval = self.eval_val(sv)?;
                self.coerce_scalar_to_i32(sval, &sty)?
            } else {
                self.b.const_i32(0)
            };
            push_inst(
                &mut self.body,
                OP_IMAGE_FETCH,
                &[vec4_ty, res, img_val, coord_id, IMG_OP_SAMPLE, samp_i],
            );
        } else {
            if tdecl.spv_dim == DIM_CUBE {
                return Err(AirError::Unsupported(
                    "direct texel fetch (OpImageFetch) on Cube texture is invalid in Vulkan SPIR-V"
                        .to_string(),
                ));
            }
            let lod_i = if let Some(lv) = lod {
                let lty = self.type_of_val(lv);
                let lval = self.eval_val(lv)?;
                self.coerce_scalar_to_i32(lval, &lty)?
            } else {
                self.b.const_i32(0)
            };
            push_inst(
                &mut self.body,
                OP_IMAGE_FETCH,
                &[vec4_ty, res, img_val, coord_id, IMG_OP_LOD, lod_i],
            );
        }
        self.adapt_tex_result(res, false, tdecl, ty)
    }

    /// Lower `LirInst::TexWrite` (`OpImageWrite` onto a Set 2 storage image).
    pub(crate) fn emit_tex_write(
        &mut self,
        tex: &LirPtr,
        coord: LirValId,
        array_index: Option<LirValId>,
        val_id: LirValId,
    ) -> Result<(), AirError> {
        let tp = self.resolve_lir_ptr(tex)?;
        if let SpvPtrVal::Tagged {
            tag,
            candidates_idx,
            ..
        } = tp
        {
            let ty_bool = self.b.ty_bool();
            let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
            for (idx, cand) in cands.into_iter().enumerate() {
                if let SpvPtrVal::Texture { tex_idx, .. } = cand {
                    let tdecl = self.textures[tex_idx as usize].clone();
                    if !tdecl.is_storage {
                        continue;
                    }
                    let c_idx = self.b.const_u32(idx as u32);
                    let is_arm = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_arm, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    self.emit_tex_write_direct(&tdecl, coord, array_index, val_id)?;
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            return Ok(());
        }
        let Some(tdecl) = self.resolve_tex_decl(tex)? else {
            return Ok(());
        };
        self.emit_tex_write_direct(&tdecl, coord, array_index, val_id)
    }

    fn emit_tex_write_direct(
        &mut self,
        tdecl: &DeclaredTexture,
        coord: LirValId,
        array_index: Option<LirValId>,
        val_id: LirValId,
    ) -> Result<(), AirError> {
        let img_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[tdecl.img_ty, img_val, tdecl.var_id],
        );
        let coord_id = self.build_int_texel_coord(coord, array_index, tdecl)?;
        let val_ty = self.type_of_val(val_id);
        let raw_val = self.eval_val(val_id)?;

        // Coerce value to vec4<sampled_scalar_ty>.
        let vec4_ty = self.b.ty_vec(tdecl.sampled_scalar_ty, 4);
        let texel = match tdecl.sample_kind {
            TextureSampleKind::Sint => {
                let n = vec_len_of(&val_ty);
                let ty_i32 = self.b.ty_i32();
                let v4_u = self.pad_or_extract_vec4_int(raw_val, &val_ty, n)?;
                let bc = self.b.alloc_id();
                push_inst(&mut self.body, OP_BITCAST, &[vec4_ty, bc, v4_u]);
                let _ = ty_i32;
                bc
            }
            TextureSampleKind::Uint => {
                let n = vec_len_of(&val_ty);
                self.pad_or_extract_vec4_int(raw_val, &val_ty, n)?
            }
            _ => {
                let (f_val, _) = self.ensure_f32_val(raw_val, &val_ty)?;
                let n = vec_len_of(&val_ty);
                if n == 4 {
                    f_val
                } else {
                    let ty_f32 = self.b.ty_f32();
                    let mut lanes = Vec::with_capacity(4);
                    for i in 0..4u32 {
                        if i < n {
                            if n == 1 {
                                lanes.push(f_val);
                            } else {
                                let ex = self.b.alloc_id();
                                push_inst(
                                    &mut self.body,
                                    OP_COMPOSITE_EXTRACT,
                                    &[ty_f32, ex, f_val, i],
                                );
                                lanes.push(ex);
                            }
                        } else {
                            lanes.push(self.b.const_f32(if i == 3 { 1.0 } else { 0.0 }));
                        }
                    }
                    let c = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_CONSTRUCT,
                        &[vec4_ty, c, lanes[0], lanes[1], lanes[2], lanes[3]],
                    );
                    c
                }
            }
        };

        push_inst(&mut self.body, OP_IMAGE_WRITE, &[img_val, coord_id, texel]);
        Ok(())
    }

    fn pad_or_extract_vec4_int(
        &mut self,
        val: Id,
        val_ty: &LirType,
        n: u32,
    ) -> Result<Id, AirError> {
        let ty_u32 = self.b.ty_u32();
        let ty_v4u = self.b.ty_vec(ty_u32, 4);
        let elem_ty = match val_ty {
            LirType::Vec { elem, .. } => elem.as_ref().clone(),
            other => other.clone(),
        };
        let elem_spv = self.lower_type(&elem_ty)?;
        if n == 4 && elem_spv == ty_u32 {
            return Ok(val);
        }
        let mut lanes = Vec::with_capacity(4);
        for i in 0..4u32 {
            if i < n {
                let raw_e = if n == 1 {
                    val
                } else {
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[elem_spv, ex, val, i],
                    );
                    ex
                };
                if elem_spv == ty_u32 {
                    lanes.push(raw_e);
                } else {
                    let c = self.b.alloc_id();
                    push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, c, raw_e]);
                    lanes.push(c);
                }
            } else {
                lanes.push(self.b.const_u32(0));
            }
        }
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[ty_v4u, out, lanes[0], lanes[1], lanes[2], lanes[3]],
        );
        Ok(out)
    }

    /// Lower `LirInst::TexQuery` (`Width`, `Height`, `Depth`, `NumMipLevels`, `ArraySize`, `NumSamples`).
    pub(crate) fn emit_tex_query(
        &mut self,
        ty: &LirType,
        tex: &LirPtr,
        kind: LirTexQueryKind,
        lod: Option<LirValId>,
    ) -> Result<Id, AirError> {
        let tp = self.resolve_lir_ptr(tex)?;
        if kind == LirTexQueryKind::IsNull {
            return self.emit_is_null_resource_query(&tp);
        }
        if let SpvPtrVal::Tagged {
            tag,
            candidates_idx,
            ..
        } = tp
        {
            let spv_ty = self.lower_type(ty)?;
            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
            let res_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
            let c0 = self.b.const_null(spv_ty);
            push_inst(&mut self.body, OP_STORE, &[res_var, c0]);
            let ty_bool = self.b.ty_bool();
            let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
            for (idx, cand) in cands.into_iter().enumerate() {
                if let SpvPtrVal::Texture { tex_idx, .. } = cand {
                    let c_idx = self.b.const_u32(idx as u32);
                    let is_arm = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_arm, tag, c_idx]);
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[is_arm, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let tdecl = self.textures[tex_idx as usize].clone();
                    let v = self.emit_tex_query_direct(ty, &tdecl, kind, lod)?;
                    push_inst(&mut self.body, OP_STORE, &[res_var, v]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                }
            }
            let out = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
            return Ok(out);
        }
        let dst_spv = self.lower_type(ty)?;
        let Some(tdecl) = self.resolve_tex_decl(tex)? else {
            return Ok(self.b.const_null(dst_spv));
        };
        self.emit_tex_query_direct(ty, &tdecl, kind, lod)
    }

    fn emit_tex_query_direct(
        &mut self,
        ty: &LirType,
        tdecl: &DeclaredTexture,
        kind: LirTexQueryKind,
        lod: Option<LirValId>,
    ) -> Result<Id, AirError> {
        let dst_spv = self.lower_type(ty)?;
        self.b.add_capability(CAP_IMAGE_QUERY);
        let ty_u32 = self.b.ty_u32();
        let img_val = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_LOAD,
            &[tdecl.img_ty, img_val, tdecl.var_id],
        );

        let raw_u32 = match kind {
            LirTexQueryKind::NumMipLevels => {
                if tdecl.is_storage || tdecl.ms {
                    self.b.const_u32(1)
                } else {
                    let r = self.b.alloc_id();
                    push_inst(&mut self.body, OP_IMAGE_QUERY_LEVELS, &[ty_u32, r, img_val]);
                    r
                }
            }
            LirTexQueryKind::NumSamples => {
                if tdecl.ms {
                    let r = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_IMAGE_QUERY_SAMPLES,
                        &[ty_u32, r, img_val],
                    );
                    r
                } else {
                    self.b.const_u32(1)
                }
            }
            LirTexQueryKind::Width
            | LirTexQueryKind::Height
            | LirTexQueryKind::Depth
            | LirTexQueryKind::ArraySize => {
                let base_n = match tdecl.spv_dim {
                    DIM_1D => 1u32,
                    DIM_2D | DIM_CUBE => 2u32,
                    _ => 3u32,
                };
                let size_n = base_n + u32::from(tdecl.arrayed);
                let size_ty = if size_n == 1 {
                    ty_u32
                } else {
                    self.b.ty_vec(ty_u32, size_n)
                };
                let sz = self.b.alloc_id();
                if tdecl.is_storage || tdecl.ms {
                    push_inst(&mut self.body, OP_IMAGE_QUERY_SIZE, &[size_ty, sz, img_val]);
                } else {
                    let lod_v = if let Some(lv) = lod {
                        let lty = self.type_of_val(lv);
                        let lval = self.eval_val(lv)?;
                        self.coerce_scalar_to_i32(lval, &lty)?
                    } else {
                        self.b.const_i32(0)
                    };
                    push_inst(
                        &mut self.body,
                        OP_IMAGE_QUERY_SIZE_LOD,
                        &[size_ty, sz, img_val, lod_v],
                    );
                }
                let comp = match kind {
                    LirTexQueryKind::Width => 0u32,
                    LirTexQueryKind::Height => 1u32,
                    LirTexQueryKind::Depth => 2u32,
                    LirTexQueryKind::ArraySize => size_n.saturating_sub(1),
                    _ => 0u32,
                };
                if size_n == 1 {
                    sz
                } else if comp < size_n {
                    let ex = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, ex, sz, comp],
                    );
                    ex
                } else {
                    self.b.const_u32(1)
                }
            }
            LirTexQueryKind::IsNull => self.b.const_u32(0),
        };

        if dst_spv == ty_u32 {
            Ok(raw_u32)
        } else {
            let conv = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[dst_spv, conv, raw_u32]);
            Ok(conv)
        }
    }

    fn emit_is_null_resource_query(&mut self, tp: &SpvPtrVal) -> Result<Id, AirError> {
        let ty_bool = self.b.ty_bool();
        match *tp {
            SpvPtrVal::Null => Ok(self.b.const_bool(true)),
            SpvPtrVal::Texture { .. } | SpvPtrVal::Sampler { .. } => Ok(self.b.const_bool(false)),
            SpvPtrVal::Tagged {
                tag,
                candidates_idx,
                ..
            } => {
                let c_none = self.b.const_u32(u32::MAX);
                let mut is_null = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, is_null, tag, c_none]);
                let cands = self.tagged_ptr_sets[candidates_idx as usize].clone();
                for (idx, cand) in cands.into_iter().enumerate() {
                    if matches!(cand, SpvPtrVal::Null) {
                        let c_idx = self.b.const_u32(idx as u32);
                        let eq = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_EQUAL, &[ty_bool, eq, tag, c_idx]);
                        let or_id = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            crate::spv::OP_LOGICAL_OR,
                            &[ty_bool, or_id, is_null, eq],
                        );
                        is_null = or_id;
                    }
                }
                Ok(is_null)
            }
            _ => Ok(self.b.const_bool(false)),
        }
    }
}
