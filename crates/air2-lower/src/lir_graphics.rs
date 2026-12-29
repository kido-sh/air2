// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Canonical graphics reflection metadata and graphics/texture/sampler intrinsic lowering
//! into backend-agnostic LIR instructions.

use std::collections::{BTreeMap, BTreeSet};

use air2_core::air_ir::{AirConst, AirFunction, AirModule, AirType, AirValueKind, TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    strip_user_tag, ConstexprSamplerState, InterpolationMode, SamplingMode, ShaderStageKind,
    TextureAccess, TextureDim, TextureSampleKind, VaryingMeta,
};

use crate::air_util::const_u32;
use crate::lir::{LirConst, LirInst, LirType, LirValId, PtrRoot, RootId};
use crate::lir_inst::build_lir_ptr;
use crate::lir_lower::{LirLowerState, PtrMetaMap};

const MAX_MASK_SLOT: u32 = 31;
const MAX_COLOR_ATTACHMENTS: u32 = 8;

/// Screen-space derivative axis for [`LirInst::Derivative`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirDerivAxis {
    X,
    Y,
    Width,
}

/// Screen-space derivative precision control for [`LirInst::Derivative`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirDerivControl {
    None,
    Fine,
    Coarse,
}

/// Texture sampling LOD mode for [`LirInst::TexSample`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirSampleLod {
    Auto,
    Zero,
    Explicit(LirValId),
    Bias(LirValId),
    Grad { ddx: LirValId, ddy: LirValId },
}

/// Texture dimension/level/layer/sample query kind for [`LirInst::TexQuery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirTexQueryKind {
    Width,
    Height,
    Depth,
    NumMipLevels,
    ArraySize,
    NumSamples,
    IsNull,
}

/// Canonical texture resource reflection descriptor in [`LirGraphicsMeta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirTextureMeta {
    pub root: RootId,
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub dim: TextureDim,
    pub sample_kind: TextureSampleKind,
    pub access: TextureAccess,
    pub is_storage: bool,
    pub name: String,
}

/// Canonical sampler resource reflection descriptor in [`LirGraphicsMeta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirSamplerMeta {
    pub root: RootId,
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub comparison: bool,
    pub is_constexpr: bool,
    pub state: Option<ConstexprSamplerState>,
    pub name: String,
}

/// Canonical fragment `[[color(i)]]` framebuffer-fetch input attachment descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirColorInputMeta {
    pub root: RootId,
    pub index: u32,
    pub group: u32,
    pub binding: u32,
    pub is_signed: bool,
    pub is_int: bool,
    pub name: String,
    pub type_name: String,
}

/// Canonical acceleration structure binding descriptor in [`LirGraphicsMeta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirAccelStructMeta {
    pub root: RootId,
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub is_instance: bool,
    pub name: String,
}

/// Canonical vertex `[[attribute(location)]]` input reflection descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirVertexInputInfo {
    pub location: u32,
    pub name: String,
    pub type_name: String,
    pub is_bool: bool,
    pub is_signed: bool,
}

/// Canonical inter-stage varying reflection descriptor (vertex output or fragment input).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirVaryingInfo {
    pub user_tag: String,
    pub name: String,
    pub location: u32,
    pub interpolation: InterpolationMode,
    pub sampling: SamplingMode,
    pub is_bool: bool,
    pub is_int: bool,
    pub type_name: String,
}

/// Canonical fragment color output (`[[color(location)]]`) reflection descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirColorOutputInfo {
    pub location: u32,
    pub dual_source_index: u32,
    pub name: String,
    pub type_name: String,
    pub is_bool: bool,
    pub is_signed: bool,
}

/// Complete graphics, texture/sampler, and stage I/O reflection metadata on [`crate::LirModule`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LirGraphicsMeta {
    pub textures: Vec<LirTextureMeta>,
    pub samplers: Vec<LirSamplerMeta>,
    pub color_inputs: Vec<LirColorInputMeta>,
    pub accel_structs: Vec<LirAccelStructMeta>,
    pub vertex_inputs: Vec<LirVertexInputInfo>,
    pub varyings: Vec<LirVaryingInfo>,
    pub color_outputs: Vec<LirColorOutputInfo>,
    pub writes_depth: bool,
    pub writes_stencil: bool,
    pub uses_layer: bool,
    pub clip_distance_count: u32,
    pub early_fragment_tests: bool,
}

impl LirGraphicsMeta {
    pub fn texture_mask(&self) -> u32 {
        let mut mask = 0u32;
        for t in &self.textures {
            if t.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << t.metal_slot;
            }
        }
        mask
    }

    pub fn sampler_mask(&self) -> u32 {
        let mut mask = 0u32;
        for s in &self.samplers {
            if s.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << s.metal_slot;
            }
        }
        mask
    }

    pub fn accel_struct_mask(&self) -> u32 {
        let mut mask = 0u32;
        for a in &self.accel_structs {
            if a.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << a.metal_slot;
            }
        }
        mask
    }

    pub fn vertex_input_mask(&self) -> u32 {
        let mut mask = 0u32;
        for vi in &self.vertex_inputs {
            if vi.location < MAX_MASK_SLOT {
                mask |= 1u32 << vi.location;
            }
        }
        mask
    }

    pub fn color_output_mask(&self) -> u32 {
        let mut mask = 0u32;
        for co in &self.color_outputs {
            if co.location < MAX_MASK_SLOT {
                mask |= 1u32 << co.location;
            }
        }
        mask
    }

    pub fn color_input_mask(&self) -> u32 {
        let mut mask = 0u32;
        for ci in &self.color_inputs {
            if ci.index < MAX_COLOR_ATTACHMENTS {
                mask |= 1u32 << ci.index;
            }
        }
        mask
    }

    /// Map varying user tag / name -> assigned `@location(N)` for paired stage compilation.
    pub fn varying_location_map(&self) -> BTreeMap<String, u32> {
        let mut map = BTreeMap::new();
        for v in &self.varyings {
            if !v.user_tag.is_empty() {
                map.insert(v.user_tag.clone(), v.location);
                let stripped = strip_user_tag(&v.user_tag);
                if !stripped.is_empty() && stripped != v.user_tag {
                    map.entry(stripped.to_string()).or_insert(v.location);
                }
            }
            if !v.name.is_empty() {
                map.entry(v.name.clone()).or_insert(v.location);
            }
        }
        map
    }
}

/// Deterministically assign Vulkan `@location(N)` values for inter-stage varyings,
/// respecting caller `overrides` and explicit `[[user(locnN)]]` annotations.
pub fn assign_varying_locations<'a>(
    items: impl Iterator<Item = &'a VaryingMeta>,
    overrides: &BTreeMap<String, u32>,
) -> Vec<u32> {
    let list: Vec<&VaryingMeta> = items.collect();
    let mut assigned: Vec<Option<u32>> = vec![None; list.len()];
    let mut used: BTreeSet<u32> = BTreeSet::new();

    for (i, vm) in list.iter().enumerate() {
        let stripped = strip_user_tag(&vm.user_tag);
        let explicit = overrides
            .get(&vm.user_tag)
            .or_else(|| overrides.get(stripped))
            .or_else(|| overrides.get(&vm.arg_name))
            .copied()
            .or(vm.explicit_location);
        if let Some(loc) = explicit {
            if used.insert(loc) {
                assigned[i] = Some(loc);
            }
        }
    }

    let mut next_loc = 0u32;
    let mut out = Vec::with_capacity(list.len());
    for slot in assigned {
        if let Some(loc) = slot {
            out.push(loc);
        } else {
            while used.contains(&next_loc) {
                next_loc += 1;
            }
            used.insert(next_loc);
            out.push(next_loc);
            next_loc += 1;
        }
    }
    out
}

pub(crate) fn is_air_int_scalar_or_vec(air: &AirModule, ty_id: TypeId) -> bool {
    match air.get_type(ty_id) {
        Ok(AirType::Int(_)) => true,
        Ok(AirType::Vector { elem, .. }) => matches!(air.get_type(*elem), Ok(AirType::Int(_))),
        _ => false,
    }
}

pub(crate) fn is_air_bool_scalar_or_vec(air: &AirModule, ty_id: TypeId) -> bool {
    match air.get_type(ty_id) {
        Ok(AirType::Int(1)) => true,
        Ok(AirType::Vector { elem, .. }) => matches!(air.get_type(*elem), Ok(AirType::Int(1))),
        _ => false,
    }
}

fn const_bool(air: &AirModule, func: &AirFunction, val: ValueId) -> Option<bool> {
    let v = air.resolve_value(func, val).ok()?;
    match v.kind {
        AirValueKind::Const(AirConst::Int(n)) => Some(n != 0),
        AirValueKind::Const(AirConst::Null) => Some(false),
        _ => None,
    }
}

fn const_f32(air: &AirModule, func: &AirFunction, val: ValueId) -> Option<f32> {
    let v = air.resolve_value(func, val).ok()?;
    match v.kind {
        AirValueKind::Const(AirConst::Float32(f)) => Some(f),
        AirValueKind::Const(AirConst::Null) => Some(0.0),
        _ => None,
    }
}

fn parse_const_texel_offset_i32s(
    air: &AirModule,
    func: &AirFunction,
    offset_val: ValueId,
) -> Result<Option<Vec<i32>>, AirError> {
    let av = air.resolve_value(func, offset_val)?;
    let AirValueKind::Const(c) = &av.kind else {
        return Ok(None);
    };
    let raw_elems: Vec<i32> = match c {
        AirConst::Null | AirConst::Undef | AirConst::Poison => return Ok(None),
        AirConst::Int(n) => {
            let count = match air.get_type(av.ty) {
                Ok(AirType::Vector { len, .. }) => *len as usize,
                _ => 1,
            };
            vec![*n as i32; count]
        }
        AirConst::Data(d) => d.iter().map(|&x| x as i32).collect(),
        AirConst::Aggregate(ids) => {
            let mut v = Vec::with_capacity(ids.len());
            for &id in ids {
                let ev = air.resolve_value(func, id)?;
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
    // SPIR-V ConstOffset components must be in [-8, 7].
    Ok(Some(raw_elems.into_iter().map(|x| x.clamp(-8, 7)).collect()))
}

fn is_null_or_disabled_ptr(ptr_meta: &PtrMetaMap, air: &AirModule, func: &AirFunction, val: ValueId) -> bool {
    if let Some(m) = ptr_meta.get(&val) {
        return matches!(m.root, PtrRoot::Null | PtrRoot::DisabledFc);
    }
    air.resolve_value(func, val)
        .ok()
        .is_some_and(|v| matches!(v.kind, AirValueKind::Const(AirConst::Null)))
}

/// Attempt to lower an Apple AIR graphics, derivative, or texture/sampler call into canonical LIR.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_graphics_call(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    cname: &str,
    result: Option<ValueId>,
    ret_ty: TypeId,
    args: &[ValueId],
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<Option<LirInst>, AirError> {
    if cname == "air.discard_fragment" || cname.starts_with("air.discard_fragment.") {
        return Ok(Some(LirInst::Discard));
    }

    // Screen-space derivatives (`air.dfdx*`, `air.dfdy*`, `air.fwidth*`).
    if cname.starts_with("air.dfdx")
        || cname.starts_with("air.dfdy")
        || cname.starts_with("air.fwidth")
    {
        if let (Some(r), Some(&a0)) = (result, args.first()) {
            state.record_operand_const(func, a0, fn_consts)?;
            let axis = if cname.starts_with("air.dfdx") {
                LirDerivAxis::X
            } else if cname.starts_with("air.dfdy") {
                LirDerivAxis::Y
            } else {
                LirDerivAxis::Width
            };
            let ctrl = if cname.contains("_fine") {
                LirDerivControl::Fine
            } else if cname.contains("_coarse") {
                LirDerivControl::Coarse
            } else {
                LirDerivControl::None
            };
            return Ok(Some(LirInst::Derivative {
                result: LirValId(r as u32),
                ty: state.lower_type(ret_ty)?,
                axis,
                ctrl,
                val: LirValId(a0 as u32),
            }));
        }
        return Ok(Some(LirInst::Nop));
    }

    // Null-handle constructors (tracked in pointer metadata as `PtrRoot::Null`).
    if cname == "air.get_read_sampler"
        || cname.starts_with("air.get_read_sampler.")
        || cname.starts_with("air.get_null_texture_")
        || cname.starts_with("air.get_null_depth_")
    {
        if let Some(r) = result {
            return Ok(Some(LirInst::Const {
                result: LirValId(r as u32),
                ty: state.lower_type(ret_ty)?,
                value: LirConst::Null,
            }));
        }
        return Ok(Some(LirInst::Nop));
    }

    // Null-texture / null-sampler check (`air.is_null_texture_*`, `air.is_null_depth_*`, `air.is_null_sampler`).
    if cname.starts_with("air.is_null_texture_")
        || cname.starts_with("air.is_null_depth_")
        || cname == "air.is_null_sampler"
        || cname.starts_with("air.is_null_sampler.")
    {
        if let Some(r) = result {
            let lty = state.lower_type(ret_ty)?;
            if let Some(&a0) = args.first() {
                if is_null_or_disabled_ptr(ptr_meta, state.air, func, a0) {
                    return Ok(Some(LirInst::Const {
                        result: LirValId(r as u32),
                        ty: lty,
                        value: LirConst::Bool(true),
                    }));
                }
                if ptr_meta
                    .get(&a0)
                    .is_some_and(|m| matches!(m.root, PtrRoot::Arg(_) | PtrRoot::Global(_)))
                {
                    return Ok(Some(LirInst::Const {
                        result: LirValId(r as u32),
                        ty: lty,
                        value: LirConst::Bool(false),
                    }));
                }
                let tex = build_lir_ptr(state, func, a0, ptr_align4, ptr_meta, false)?;
                return Ok(Some(LirInst::TexQuery {
                    result: LirValId(r as u32),
                    ty: lty,
                    tex,
                    kind: LirTexQueryKind::IsNull,
                    lod: None,
                }));
            }
            return Ok(Some(LirInst::Const {
                result: LirValId(r as u32),
                ty: lty,
                value: LirConst::Bool(true),
            }));
        }
        return Ok(Some(LirInst::Nop));
    }

    // Texture sampling & gather (`air.sample_*`, `air.gather_*`).
    if cname.starts_with("air.sample_texture_")
        || cname.starts_with("air.sample_depth_")
        || cname.starts_with("air.sample_compare_depth_")
        || cname.starts_with("air.gather_texture_")
    {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture sample intrinsic '{cname}' missing arguments"
            )));
        }
        if is_null_or_disabled_ptr(ptr_meta, state.air, func, args[0]) {
            if let Some(r) = result {
                return Ok(Some(LirInst::Const {
                    result: LirValId(r as u32),
                    ty: state.lower_type(ret_ty)?,
                    value: LirConst::Null,
                }));
            }
            return Ok(Some(LirInst::Nop));
        }

        let tex = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, false)?;
        let sampler = build_lir_ptr(state, func, args[1], ptr_align4, ptr_meta, false)?;
        let is_compare = cname.starts_with("air.sample_compare_depth_");
        let is_depth = is_compare || cname.starts_with("air.sample_depth_");
        let is_gather = cname.starts_with("air.gather_texture_");
        let is_grad = cname.contains("_grad.") || cname.ends_with("_grad");
        let is_explicit_lod_name = cname.contains("_lod.") || cname.ends_with("_lod");
        let is_array = cname.contains("_array.") || cname.contains("_array_");
        let is_cube = cname.contains("_cube.") || cname.contains("_cube_");

        let mut idx = 2usize;
        if is_depth {
            idx += 1;
        }
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{cname}' missing coordinate arg")))?;
        idx += 1;
        state.record_operand_const(func, coord_vid, fn_consts)?;

        let array_index = if is_array {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing array index arg")))?;
            idx += 1;
            state.record_operand_const(func, av, fn_consts)?;
            Some(LirValId(av as u32))
        } else {
            None
        };

        let depth_ref = if is_compare {
            let rv = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing depth compare ref")))?;
            idx += 1;
            state.record_operand_const(func, rv, fn_consts)?;
            Some(LirValId(rv as u32))
        } else {
            None
        };

        let const_offset = if !is_cube {
            if let Some(&off_vid) = args.get(idx + 1) {
                idx += 2;
                parse_const_texel_offset_i32s(state.air, func, off_vid)?
            } else {
                None
            }
        } else {
            None
        };

        let mut gather_comp = None;
        let lod = if is_gather {
            let comp = args
                .get(idx)
                .and_then(|&v| const_u32(state.air, func, v))
                .unwrap_or(0)
                .min(3);
            gather_comp = Some(comp);
            LirSampleLod::Zero
        } else if is_grad {
            let ddx_vid = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing ddx gradient")))?;
            let ddy_vid = *args
                .get(idx + 1)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing ddy gradient")))?;
            state.record_operand_const(func, ddx_vid, fn_consts)?;
            state.record_operand_const(func, ddy_vid, fn_consts)?;
            if is_compare {
                LirSampleLod::Zero
            } else {
                LirSampleLod::Grad {
                    ddx: LirValId(ddx_vid as u32),
                    ddy: LirValId(ddy_vid as u32),
                }
            }
        } else if is_explicit_lod_name {
            let lod_vid = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing lod arg")))?;
            if is_compare {
                LirSampleLod::Zero
            } else {
                state.record_operand_const(func, lod_vid, fn_consts)?;
                LirSampleLod::Explicit(LirValId(lod_vid as u32))
            }
        } else {
            let is_lod = args
                .get(idx)
                .and_then(|&v| const_bool(state.air, func, v))
                .unwrap_or(false);
            let lod_vid = args.get(idx + 1).copied();
            let in_fragment = state.stage == ShaderStageKind::Fragment;
            if is_lod {
                if is_compare {
                    LirSampleLod::Zero
                } else if let Some(lv) = lod_vid {
                    state.record_operand_const(func, lv, fn_consts)?;
                    LirSampleLod::Explicit(LirValId(lv as u32))
                } else {
                    LirSampleLod::Zero
                }
            } else if in_fragment {
                if is_compare {
                    LirSampleLod::Auto
                } else if let Some(lv) = lod_vid {
                    if const_f32(state.air, func, lv) == Some(0.0) {
                        LirSampleLod::Auto
                    } else {
                        state.record_operand_const(func, lv, fn_consts)?;
                        LirSampleLod::Bias(LirValId(lv as u32))
                    }
                } else {
                    LirSampleLod::Auto
                }
            } else {
                LirSampleLod::Zero
            }
        };

        return Ok(Some(LirInst::TexSample {
            result: result.map(|r| LirValId(r as u32)),
            ty: state.lower_type(ret_ty)?,
            tex,
            sampler,
            coord: LirValId(coord_vid as u32),
            array_index,
            depth_ref,
            const_offset,
            lod,
            gather_comp,
            is_depth,
        }));
    }

    // Texture texel read (`air.read_texture_*`, `air.read_depth_*`).
    if cname.starts_with("air.read_texture_") || cname.starts_with("air.read_depth_") {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture read intrinsic '{cname}' missing arguments"
            )));
        }
        if is_null_or_disabled_ptr(ptr_meta, state.air, func, args[0]) {
            if let Some(r) = result {
                return Ok(Some(LirInst::Const {
                    result: LirValId(r as u32),
                    ty: state.lower_type(ret_ty)?,
                    value: LirConst::Null,
                }));
            }
            return Ok(Some(LirInst::Nop));
        }

        let tex = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, false)?;
        let is_depth = cname.starts_with("air.read_depth_");
        let is_array = cname.contains("_array.") || cname.contains("_array_");
        let is_cube = cname.contains("_cube.") || cname.contains("_cube_");
        let is_ms = cname.contains("_ms.") || cname.contains("_ms_");

        let mut idx = 2usize;
        if is_depth {
            idx += 1;
        }
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{cname}' missing coordinate arg")))?;
        idx += 1;
        state.record_operand_const(func, coord_vid, fn_consts)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing array/face index")))?;
            idx += 1;
            state.record_operand_const(func, av, fn_consts)?;
            Some(LirValId(av as u32))
        } else {
            None
        };

        if !is_cube {
            idx += 1;
        }

        let (lod, sample) = if is_ms {
            let s = args.get(idx).copied();
            if let Some(sv) = s {
                state.record_operand_const(func, sv, fn_consts)?;
            }
            (None, s.map(|sv| LirValId(sv as u32)))
        } else {
            let l = args.get(idx).copied();
            if let Some(lv) = l {
                state.record_operand_const(func, lv, fn_consts)?;
            }
            (l.map(|lv| LirValId(lv as u32)), None)
        };

        return Ok(Some(LirInst::TexRead {
            result: result.map(|r| LirValId(r as u32)),
            ty: state.lower_type(ret_ty)?,
            tex,
            coord: LirValId(coord_vid as u32),
            array_index,
            lod,
            sample,
            is_depth,
        }));
    }

    // Storage texture write (`air.write_texture_*`).
    if cname.starts_with("air.write_texture_") {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture write intrinsic '{cname}' missing arguments"
            )));
        }
        if is_null_or_disabled_ptr(ptr_meta, state.air, func, args[0]) {
            return Ok(Some(LirInst::Nop));
        }

        let tex = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, true)?;
        let is_array = cname.contains("_array.") || cname.contains("_array_");
        let is_cube = cname.contains("_cube.") || cname.contains("_cube_");

        let mut idx = 1usize;
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{cname}' missing coordinate arg")))?;
        idx += 1;
        state.record_operand_const(func, coord_vid, fn_consts)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{cname}' missing array/face index")))?;
            idx += 1;
            state.record_operand_const(func, av, fn_consts)?;
            Some(LirValId(av as u32))
        } else {
            None
        };

        let val_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{cname}' missing value arg")))?;
        state.record_operand_const(func, val_vid, fn_consts)?;

        return Ok(Some(LirInst::TexWrite {
            tex,
            coord: LirValId(coord_vid as u32),
            array_index,
            val: LirValId(val_vid as u32),
        }));
    }

    // Texture dimension, mip-level, array-layer, and sample-count queries.
    let query_kind = if cname.starts_with("air.get_width_texture_")
        || cname.starts_with("air.get_width_depth_")
    {
        Some(LirTexQueryKind::Width)
    } else if cname.starts_with("air.get_height_texture_")
        || cname.starts_with("air.get_height_depth_")
    {
        Some(LirTexQueryKind::Height)
    } else if cname.starts_with("air.get_depth_texture_") {
        Some(LirTexQueryKind::Depth)
    } else if cname.starts_with("air.get_num_mip_levels_")
        || cname.starts_with("air.get_num_mipmaps_")
    {
        Some(LirTexQueryKind::NumMipLevels)
    } else if cname.starts_with("air.get_array_size_") {
        Some(LirTexQueryKind::ArraySize)
    } else if cname.starts_with("air.get_num_samples_") {
        Some(LirTexQueryKind::NumSamples)
    } else {
        None
    };

    if let Some(kind) = query_kind {
        let Some(r) = result else {
            return Ok(Some(LirInst::Nop));
        };
        let &tex_vid = args
            .first()
            .ok_or_else(|| AirError::Lower(format!("'{cname}' missing texture arg")))?;
        if is_null_or_disabled_ptr(ptr_meta, state.air, func, tex_vid) {
            return Ok(Some(LirInst::Const {
                result: LirValId(r as u32),
                ty: state.lower_type(ret_ty)?,
                value: LirConst::Null,
            }));
        }
        let tex = build_lir_ptr(state, func, tex_vid, ptr_align4, ptr_meta, false)?;
        let lod = if matches!(
            kind,
            LirTexQueryKind::Width | LirTexQueryKind::Height | LirTexQueryKind::Depth
        ) {
            if let Some(&lv) = args.get(1) {
                state.record_operand_const(func, lv, fn_consts)?;
                Some(LirValId(lv as u32))
            } else {
                None
            }
        } else {
            None
        };
        return Ok(Some(LirInst::TexQuery {
            result: LirValId(r as u32),
            ty: state.lower_type(ret_ty)?,
            tex,
            kind,
            lod,
        }));
    }

    Ok(None)
}
