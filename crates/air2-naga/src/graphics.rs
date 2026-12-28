// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Vertex, Fragment, and Texture/Sampler lowering for `air2-naga`.
//!
//! Implements the deterministic graphics binding and location ABI contract:
//! - Compute & Vertex use bind group 0 (`options.bind_group`); Fragment uses
//!   bind group 1 (`options.fragment_bind_group`).
//! - Within each stage's bind group:
//!   - `[[buffer(i)]]` (`0..31`)  -> `binding = i` (`0..30`)
//!   - `[[texture(i)]]` (`0..16`) -> `binding = 32 + i` (`32..47`)
//!   - `[[sampler(i)]]` (`0..16`) -> `binding = 48 + i` (`48..63`)
//! - Vertex inputs `[[attribute(i)]]` map directly to `@location(i)`.
//! - Inter-stage varyings map deterministically to `@location(0), @location(1), ...`
//!   (respecting explicit `[[user(locnN)]]` and optional `CompileOptions::varying_locations`).
//! - Fragment color outputs `[[color(i)]]` map directly to `@location(i)`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirBuiltin, AirConst, AirInst, AirType, AirValue, AirValueKind, CastOp, TypeId, ValueId,
};
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    is_signed_metal_type_name, strip_user_tag, ConstexprSamplerState, InterpolationMode,
    SamplerAddressMode, SamplerBorderColor, SamplerMipFilter, SamplingMode, ShaderArgKind,
    ShaderStageKind, StageOutputKind, TextureAccess, TextureDim, TextureSampleKind, VaryingMeta,
};

use crate::air2naga::{add_type, sanitize_ident, to_vec_size, ByteOffset, LowerCtx, PtrBase, PtrInfo};
use crate::raytracing::AccelStructBindingInfo;

/// Base binding offset for Metal `[[texture(i)]]` inside a stage bind group.
pub const TEXTURE_BINDING_BASE: u32 = air2_core::TEX_BIND_BASE;
/// Base binding offset for Metal `[[sampler(i)]]` inside a stage bind group.
pub const SAMPLER_BINDING_BASE: u32 = air2_core::SAMP_BIND_BASE;
/// Base binding offset for Metal fragment `[[color(i)]]` input attachments inside bind group 1.
pub const INPUT_ATT_BINDING_BASE: u32 = air2_core::INPUT_ATT_BIND_BASE;

/// Internal sentinel locations patched into SPIR-V `BuiltIn` decorations by `spv_patch`.
pub(crate) const SENTINEL_LOC_LAYER: u32 = 0x00FF_FF01;
pub(crate) const SENTINEL_LOC_STENCIL: u32 = 0x00FF_FF02;

const MAX_MASK_SLOT: u32 = 31;
const MAX_COLOR_ATTACHMENTS: u32 = 8;

const _: () = {
    assert!(TEXTURE_BINDING_BASE == 32);
    assert!(SAMPLER_BINDING_BASE == 48);
    assert!(INPUT_ATT_BINDING_BASE == 64);
};

/// Reflected texture binding metadata emitted by `air2-naga`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureBindingInfo {
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub dim: TextureDim,
    pub sample_kind: TextureSampleKind,
    pub access: TextureAccess,
    pub is_storage: bool,
    pub storage_format: Option<naga::StorageFormat>,
    pub name: String,
}

/// Reflected sampler binding metadata emitted by `air2-naga`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerBindingInfo {
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub comparison: bool,
    pub is_constexpr: bool,
    pub name: String,
}

/// Reflected vertex stage input (`[[attribute(location)]]`) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexInputInfo {
    pub location: u32,
    pub name: String,
    pub type_name: String,
    pub components: u32,
    pub scalar: naga::Scalar,
}

/// Reflected inter-stage varying metadata (vertex output or fragment input).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaryingInfo {
    pub user_tag: String,
    pub name: String,
    pub location: u32,
    pub interpolation: InterpolationMode,
    pub sampling: SamplingMode,
    pub type_name: String,
}

/// Reflected fragment color attachment output (`[[color(location)]]`) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorOutputInfo {
    pub location: u32,
    pub name: String,
    pub type_name: String,
}

/// Reflected fragment color attachment input (`[[color(index)]]`, framebuffer fetch) metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorInputInfo {
    pub index: u32,
    pub group: u32,
    pub binding: u32,
    pub name: String,
    pub type_name: String,
}

/// Complete graphics & texture/sampler reflection metadata for a lowered shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsReflection {
    pub stage: ShaderStageKind,
    pub bind_group: u32,
    pub textures: Vec<TextureBindingInfo>,
    pub samplers: Vec<SamplerBindingInfo>,
    pub accel_structs: Vec<AccelStructBindingInfo>,
    pub vertex_inputs: Vec<VertexInputInfo>,
    pub varyings: Vec<VaryingInfo>,
    pub color_outputs: Vec<ColorOutputInfo>,
    pub color_inputs: Vec<ColorInputInfo>,
    pub writes_depth: bool,
    pub writes_stencil: bool,
    pub uses_layer: bool,
    pub clip_distance_count: u32,
    pub early_fragment_tests: bool,
}

impl Default for GraphicsReflection {
    fn default() -> Self {
        Self {
            stage: ShaderStageKind::Compute,
            bind_group: 0,
            textures: Vec::new(),
            samplers: Vec::new(),
            accel_structs: Vec::new(),
            vertex_inputs: Vec::new(),
            varyings: Vec::new(),
            color_outputs: Vec::new(),
            color_inputs: Vec::new(),
            writes_depth: false,
            writes_stencil: false,
            uses_layer: false,
            clip_distance_count: 0,
            early_fragment_tests: false,
        }
    }
}

impl GraphicsReflection {
    /// Bitmask of referenced Metal texture slots (`0..16`, bit `i` => `[[texture(i)]]`).
    pub fn texture_mask(&self) -> u32 {
        let mut mask = 0u32;
        for t in &self.textures {
            if t.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << t.metal_slot;
            }
        }
        mask
    }

    /// Bitmask of referenced Metal sampler slots (`0..16`, bit `i` => `[[sampler(i)]]`).
    pub fn sampler_mask(&self) -> u32 {
        let mut mask = 0u32;
        for s in &self.samplers {
            if s.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << s.metal_slot;
            }
        }
        mask
    }

    /// Bitmask of referenced Metal acceleration structure slots (`0..31`, bit `i` => `[[buffer(i)]]`).
    pub fn accel_struct_mask(&self) -> u32 {
        let mut mask = 0u32;
        for a in &self.accel_structs {
            if a.metal_slot < MAX_MASK_SLOT {
                mask |= 1u32 << a.metal_slot;
            }
        }
        mask
    }

    /// Bitmask of referenced vertex attribute locations (`0..31`, bit `i` => `@location(i)`).
    pub fn vertex_input_mask(&self) -> u32 {
        let mut mask = 0u32;
        for vi in &self.vertex_inputs {
            if vi.location < MAX_MASK_SLOT {
                mask |= 1u32 << vi.location;
            }
        }
        mask
    }

    /// Bitmask of fragment color attachment locations (`0..8`, bit `i` => `@location(i)`).
    pub fn color_output_mask(&self) -> u32 {
        let mut mask = 0u32;
        for co in &self.color_outputs {
            if co.location < MAX_MASK_SLOT {
                mask |= 1u32 << co.location;
            }
        }
        mask
    }

    /// Bitmask of fragment color attachment inputs (`0..8`, bit `i` => `[[color(i)]]` at binding `64 + i`).
    pub fn color_input_mask(&self) -> u32 {
        let mut mask = 0u32;
        for ci in &self.color_inputs {
            if ci.index < MAX_COLOR_ATTACHMENTS {
                mask |= 1u32 << ci.index;
            }
        }
        mask
    }

    /// Build a lookup map from varying tag/name to assigned `@location(N)`.
    /// Pass this into `CompileOptions::varying_locations` when compiling a paired
    /// fragment shader whose inputs subset or reorder the vertex shader's outputs.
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

#[derive(Debug, Clone)]
pub(crate) struct StageOutputFieldPlan {
    pub air_field_idx: usize,
    pub air_field_ty: TypeId,
    pub naga_out_ty: naga::Handle<naga::Type>,
    pub is_signed_int: bool,
    pub is_bool_to_u32: bool,
    pub wrap_scalar_array: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingColorInput {
    pub arg_val_id: ValueId,
    pub param_ty: TypeId,
    pub global: naga::Handle<naga::GlobalVariable>,
    pub is_signed: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct StageReturnPlan {
    pub ret_ty: naga::Handle<naga::Type>,
    pub is_air_struct: bool,
    pub is_naga_struct: bool,
    pub fields: Vec<StageOutputFieldPlan>,
}

#[derive(Debug, Default)]
pub(crate) struct GraphicsPrescan {
    pub used_textures: BTreeSet<ValueId>,
    pub written_textures: BTreeSet<ValueId>,
    pub depth_textures: BTreeSet<ValueId>,
    pub used_samplers: BTreeSet<ValueId>,
    pub comparison_samplers: BTreeSet<ValueId>,
    pub referenced_args: BTreeSet<ValueId>,
}

pub(crate) fn to_naga_stage(stage: ShaderStageKind) -> naga::ShaderStage {
    match stage {
        ShaderStageKind::Compute => naga::ShaderStage::Compute,
        ShaderStageKind::Vertex => naga::ShaderStage::Vertex,
        ShaderStageKind::Fragment => naga::ShaderStage::Fragment,
    }
}

fn default_storage_format(sample_kind: TextureSampleKind) -> naga::StorageFormat {
    match sample_kind {
        TextureSampleKind::Half => naga::StorageFormat::Rgba16Float,
        TextureSampleKind::Sint => naga::StorageFormat::Rgba32Sint,
        TextureSampleKind::Uint => naga::StorageFormat::Rgba32Uint,
        TextureSampleKind::Float | TextureSampleKind::Depth => naga::StorageFormat::Rgba32Float,
    }
}

fn assign_varying_locations<'a>(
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

struct ResolvedTexture {
    image: naga::Handle<naga::Expression>,
    dim: TextureDim,
    sample_kind: TextureSampleKind,
    is_storage: bool,
    storage_format: Option<naga::StorageFormat>,
}

impl<'a> LowerCtx<'a> {
    pub(crate) fn effective_bind_group(&self) -> u32 {
        match self.entry_meta.stage {
            ShaderStageKind::Compute | ShaderStageKind::Vertex => self.options.bind_group,
            ShaderStageKind::Fragment => self.options.fragment_bind_group,
        }
    }

    pub(crate) fn prescan_graphics_resources(&self) -> GraphicsPrescan {
        let mut parent: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        let mut referenced_args = BTreeSet::new();
        let arg_base = self.func.arg_value_base;
        let arg_end = arg_base + self.func.param_tys.len();

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                match inst {
                    AirInst::Gep { result, base, .. } => {
                        parent.entry(*result).or_default().push(*base);
                    }
                    AirInst::Cast {
                        result,
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        operand,
                        ..
                    } => {
                        parent.entry(*result).or_default().push(*operand);
                    }
                    AirInst::Phi {
                        result, incoming, ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        for &(v, _) in incoming {
                            e.push(v);
                        }
                    }
                    AirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let e = parent.entry(*result).or_default();
                        e.push(*true_val);
                        e.push(*false_val);
                    }
                    _ => {}
                }
                crate::air2naga::for_each_inst_operand(inst, &mut |v| {
                    if v >= arg_base && v < arg_end {
                        referenced_args.insert(v);
                    }
                });
            }
        }

        // Also walk module-level and function-local constant GEPs/casts (e.g., constexpr sampler casts).
        for (vid, v) in self.air.module_values.iter().enumerate() {
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }
        let mod_len = self.air.module_values.len();
        for (li, v) in self.func.local_values.iter().enumerate() {
            let vid = mod_len + li;
            match &v.kind {
                AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                    parent.entry(vid).or_default().push(*base);
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    parent.entry(vid).or_default().push(*val);
                }
                _ => {}
            }
        }

        Self::propagate_agg_and_alloca_ptr_parents(self.air, self.func, &mut parent);

        let find_roots = |start: ValueId| -> Vec<ValueId> {
            let mut roots = Vec::new();
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(ps) = parent.get(&v) {
                    for &p in ps {
                        stack.push(p);
                    }
                } else {
                    roots.push(v);
                }
            }
            roots
        };

        let mut scan = GraphicsPrescan {
            referenced_args,
            ..Default::default()
        };

        // Compute per-helper texture/sampler parameter usage (and collect module-level
        // constexpr samplers used directly inside outlined helpers) via fixed-point iteration.
        let mut h_used_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_depth_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_written_tex: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_used_samp: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut h_cmp_samp: HashMap<usize, BTreeSet<usize>> = HashMap::new();

        if !self.helpers.is_empty() {
            // Build per-helper provenance parent maps once.
            let mut h_parents: HashMap<usize, HashMap<ValueId, Vec<ValueId>>> = HashMap::new();
            for (&hidx, hf) in self.helpers {
                let mut hp: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
                for bb in &hf.blocks {
                    for inst in &bb.insts {
                        match inst {
                            AirInst::Gep { result, base, .. } => {
                                hp.entry(*result).or_default().push(*base);
                            }
                            AirInst::Cast {
                                result,
                                op: CastOp::BitCast | CastOp::AddrSpaceCast,
                                operand,
                                ..
                            } => {
                                hp.entry(*result).or_default().push(*operand);
                            }
                            AirInst::Phi {
                                result, incoming, ..
                            } => {
                                let e = hp.entry(*result).or_default();
                                for &(v, _) in incoming {
                                    e.push(v);
                                }
                            }
                            AirInst::Select {
                                result,
                                true_val,
                                false_val,
                                ..
                            } => {
                                let e = hp.entry(*result).or_default();
                                e.push(*true_val);
                                e.push(*false_val);
                            }
                            _ => {}
                        }
                    }
                }
                for (vid, v) in self.air.module_values.iter().enumerate() {
                    match &v.kind {
                        AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                            hp.entry(vid).or_default().push(*base);
                        }
                        AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                            hp.entry(vid).or_default().push(*val);
                        }
                        _ => {}
                    }
                }
                for (li, v) in hf.local_values.iter().enumerate() {
                    let vid = mod_len + li;
                    match &v.kind {
                        AirValueKind::Const(AirConst::ConstGep { base, .. }) => {
                            hp.entry(vid).or_default().push(*base);
                        }
                        AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                            hp.entry(vid).or_default().push(*val);
                        }
                        _ => {}
                    }
                }
                h_parents.insert(hidx, hp);
            }

            let find_helper_roots =
                |hp: &HashMap<ValueId, Vec<ValueId>>, start: ValueId| -> Vec<ValueId> {
                    let mut roots = Vec::new();
                    let mut seen = BTreeSet::new();
                    let mut stack = vec![start];
                    while let Some(v) = stack.pop() {
                        if !seen.insert(v) {
                            continue;
                        }
                        if let Some(ps) = hp.get(&v) {
                            for &p in ps {
                                stack.push(p);
                            }
                        } else {
                            roots.push(v);
                        }
                    }
                    roots
                };

            loop {
                let mut changed = false;
                for (&hidx, hf) in self.helpers {
                    let hp = &h_parents[&hidx];
                    let h_arg_base = hf.arg_value_base;
                    let h_arg_end = h_arg_base + hf.param_tys.len();
                    for bb in &hf.blocks {
                        for inst in &bb.insts {
                            let AirInst::Call { callee, args, .. } = inst else {
                                continue;
                            };
                            let Ok(AirValue {
                                kind: AirValueKind::Function(ci),
                                ..
                            }) = self.air.resolve_value(hf, *callee)
                            else {
                                continue;
                            };
                            if self.helpers.contains_key(ci) {
                                let mut prop = |src_map: &mut HashMap<usize, BTreeSet<usize>>,
                                                dst_global: &mut BTreeSet<ValueId>| {
                                    let params: Vec<usize> = src_map
                                        .get(ci)
                                        .map(|s| s.iter().copied().collect())
                                        .unwrap_or_default();
                                    for p in params {
                                        if let Some(&arg_v) = args.get(p) {
                                            for r in find_helper_roots(hp, arg_v) {
                                                if r >= h_arg_base && r < h_arg_end {
                                                    if src_map
                                                        .entry(hidx)
                                                        .or_default()
                                                        .insert(r - h_arg_base)
                                                    {
                                                        changed = true;
                                                    }
                                                } else if r < mod_len {
                                                    dst_global.insert(r);
                                                }
                                            }
                                        }
                                    }
                                };
                                prop(&mut h_used_tex, &mut scan.used_textures);
                                prop(&mut h_depth_tex, &mut scan.depth_textures);
                                prop(&mut h_written_tex, &mut scan.written_textures);
                                prop(&mut h_used_samp, &mut scan.used_samplers);
                                prop(&mut h_cmp_samp, &mut scan.comparison_samplers);
                                continue;
                            }
                            let cname = self.air.functions[*ci].name.as_str();
                            let mut mark = |val: ValueId,
                                            param_map: &mut HashMap<usize, BTreeSet<usize>>,
                                            global_set: &mut BTreeSet<ValueId>| {
                                for r in find_helper_roots(hp, val) {
                                    if r >= h_arg_base && r < h_arg_end {
                                        if param_map
                                            .entry(hidx)
                                            .or_default()
                                            .insert(r - h_arg_base)
                                        {
                                            changed = true;
                                        }
                                    } else if r < mod_len {
                                        global_set.insert(r);
                                    }
                                }
                            };
                            if cname.starts_with("air.sample_") || cname.starts_with("air.gather_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    if cname.contains("_depth_") {
                                        mark(tex, &mut h_depth_tex, &mut scan.depth_textures);
                                    }
                                }
                                if let Some(&samp) = args.get(1) {
                                    mark(samp, &mut h_used_samp, &mut scan.used_samplers);
                                    if cname.starts_with("air.sample_compare_") {
                                        mark(samp, &mut h_cmp_samp, &mut scan.comparison_samplers);
                                    }
                                }
                            } else if cname.starts_with("air.read_texture_")
                                || cname.starts_with("air.read_depth_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    if cname.starts_with("air.read_depth_") {
                                        mark(tex, &mut h_depth_tex, &mut scan.depth_textures);
                                    }
                                }
                            } else if cname.starts_with("air.write_texture_") {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                    mark(tex, &mut h_written_tex, &mut scan.written_textures);
                                }
                            } else if cname.starts_with("air.get_width_texture_")
                                || cname.starts_with("air.get_height_texture_")
                                || cname.starts_with("air.get_depth_texture_")
                                || cname.starts_with("air.get_num_mip")
                                || cname.starts_with("air.get_array_size_")
                                || cname.starts_with("air.get_num_samples_")
                                || cname.starts_with("air.calculate_")
                            {
                                if let Some(&tex) = args.first() {
                                    mark(tex, &mut h_used_tex, &mut scan.used_textures);
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        for bb in &self.func.blocks {
            for inst in &bb.insts {
                let AirInst::Call { callee, args, .. } = inst else {
                    continue;
                };
                if let Ok(AirValue {
                    kind: AirValueKind::Function(ci),
                    ..
                }) = self.air.resolve_value(self.func, *callee)
                {
                    if self.helpers.contains_key(ci) {
                        if let Some(ps) = h_used_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.used_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_depth_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.depth_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_written_tex.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.written_textures.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_used_samp.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.used_samplers.insert(r);
                                    }
                                }
                            }
                        }
                        if let Some(ps) = h_cmp_samp.get(ci) {
                            for &p in ps {
                                if let Some(&v) = args.get(p) {
                                    for r in find_roots(v) {
                                        scan.comparison_samplers.insert(r);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
                let Some(cname) = self.callee_name(*callee) else {
                    continue;
                };
                if cname.starts_with("air.sample_") || cname.starts_with("air.gather_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            if cname.contains("_depth_") {
                                scan.depth_textures.insert(r);
                            }
                        }
                    }
                    if let Some(&samp) = args.get(1) {
                        for r in find_roots(samp) {
                            scan.used_samplers.insert(r);
                            if cname.starts_with("air.sample_compare_") {
                                scan.comparison_samplers.insert(r);
                            }
                        }
                    }
                } else if cname.starts_with("air.read_texture_") || cname.starts_with("air.read_depth_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            if cname.starts_with("air.read_depth_") {
                                scan.depth_textures.insert(r);
                            }
                        }
                    }
                } else if cname.starts_with("air.write_texture_") {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                            scan.written_textures.insert(r);
                        }
                    }
                } else if cname.starts_with("air.get_width_texture_")
                    || cname.starts_with("air.get_height_texture_")
                    || cname.starts_with("air.get_depth_texture_")
                    || cname.starts_with("air.get_num_mip")
                    || cname.starts_with("air.get_array_size_")
                    || cname.starts_with("air.get_num_samples_")
                {
                    if let Some(&tex) = args.first() {
                        for r in find_roots(tex) {
                            scan.used_textures.insert(r);
                        }
                    }
                }
            }
        }

        scan
    }

    pub(crate) fn setup_shader_args(
        &mut self,
        accessed_roots: &BTreeSet<ValueId>,
        written_roots: &BTreeSet<ValueId>,
        atomic_roots: &BTreeSet<ValueId>,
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
        let mut dyn_wg_counter = 0u32;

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
                        accessed_roots,
                        written_roots,
                        atomic_roots,
                        &mut used_buf_slots,
                        &mut dyn_wg_counter,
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
                    }
                }
                ShaderArgKind::Builtin(builtin) => {
                    // Skip unreferenced fragment `[[position]]` / `[[front_facing]]` args to keep IR clean.
                    if self.entry_meta.stage == ShaderStageKind::Fragment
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
                    if *index >= MAX_COLOR_ATTACHMENTS {
                        return Err(AirError::Lower(format!(
                            "fragment color input attachment index {index} out of range (max {MAX_COLOR_ATTACHMENTS})"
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
                    if self.options.allow_non_wgsl_builtins
                        && self.entry_meta.stage == ShaderStageKind::Fragment
                    {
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
                        return Err(AirError::Unsupported(
                            "fragment [[stencil]] export requires SPV_EXT_shader_stencil_export"
                                .to_string(),
                        ));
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

    fn is_air_int_scalar_or_vec(&self, ty_id: TypeId) -> bool {
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(_)) => true,
            Ok(AirType::Vector { elem, .. }) => matches!(self.air.get_type(*elem), Ok(AirType::Int(_))),
            _ => false,
        }
    }

    fn is_air_bool_scalar_or_vec(&self, ty_id: TypeId) -> bool {
        match self.air.get_type(ty_id) {
            Ok(AirType::Int(1)) => true,
            Ok(AirType::Vector { elem, .. }) => matches!(self.air.get_type(*elem), Ok(AirType::Int(1))),
            _ => false,
        }
    }

    fn lower_interpolation(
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

    fn lower_sampling(&mut self, sampling: SamplingMode) -> naga::Sampling {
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
                let d = self.emit_expr(
                    out,
                    naga::Expression::Derivative {
                        axis,
                        ctrl,
                        expr: v,
                    },
                );
                self.bind_val(r, d, out);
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

    fn resolve_texture_handle(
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

    fn resolve_sampler_handle(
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

    fn resolve_sampler_state(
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

    fn wrap_texture_residency_result(
        &mut self,
        val_expr: naga::Handle<naga::Expression>,
        ret_ty: TypeId,
        sample_kind: TextureSampleKind,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let v = if sample_kind == TextureSampleKind::Sint {
            self.bitcast_kind(val_expr, naga::ScalarKind::Uint, out)
        } else {
            val_expr
        };
        if let AirType::Struct { fields, .. } = self.air.get_type(ret_ty)?.clone() {
            if fields.len() == 2 {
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
        Ok(v)
    }

    fn parse_const_texel_offset_i32s(&self, offset_val: ValueId) -> Result<Option<Vec<i32>>, AirError> {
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

    fn try_make_const_texel_offset(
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

    fn const_bool(&self, val: ValueId) -> Option<bool> {
        let v = self.air.resolve_value(self.func, val).ok()?;
        match v.kind {
            AirValueKind::Const(AirConst::Int(n)) => Some(n != 0),
            AirValueKind::Const(AirConst::Null) => Some(false),
            _ => None,
        }
    }

    fn const_f32(&self, val: ValueId) -> Option<f32> {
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

        let array_index = if is_array {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array index arg")))?;
            idx += 1;
            Some(self.eval_value(av, out)?)
        } else {
            None
        };

        let depth_ref = if is_compare {
            let rv = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing depth compare ref arg")))?;
            idx += 1;
            Some(self.eval_value(rv, out)?)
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
            let y = self.eval_value(ddy_vid, out)?;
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

    #[allow(clippy::too_many_arguments)]
    fn emit_integer_texture_sample(
        &mut self,
        image: naga::Handle<naga::Expression>,
        sampler_vid: ValueId,
        samp_state_opt: Option<ConstexprSamplerState>,
        dim: TextureDim,
        sample_kind: TextureSampleKind,
        coordinate: naga::Handle<naga::Expression>,
        array_index: Option<naga::Handle<naga::Expression>>,
        offset_i32s: Option<&[i32]>,
        explicit_lod: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_sint = sample_kind == TextureSampleKind::Sint;
        let vec4_scalar = if is_sint {
            naga::Scalar::I32
        } else {
            naga::Scalar::U32
        };
        let vec4_ty = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Quad,
                scalar: vec4_scalar,
            },
            None,
        );

        // Cube / CubeArray images do not support `ImageLoad` in WGSL or SPIR-V,
        // so lower mip-0 integer cube sampling to per-channel `ImageSample { gather }`
        // and select the exact nearest-texel quadrant from projected face UVs.
        if matches!(dim, TextureDim::Cube | TextureDim::CubeArray) {
            if explicit_lod.is_some() {
                return Err(AirError::Lower(
                    "integer cube texture sampling with non-zero explicit LOD is unsupported"
                        .to_string(),
                ));
            }
            let (sampler, _) = self.resolve_sampler_handle(sampler_vid, out)?;
            let rx = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 0,
                },
            );
            let ry = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 1,
                },
            );
            let rz = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 2,
                },
            );
            let ax = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: rx,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let ay = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: ry,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let az = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: rz,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let neg_rx = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: rx,
                },
            );
            let neg_ry = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: ry,
                },
            );
            let neg_rz = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: rz,
                },
            );
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            let half_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
            let one_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
            let eps_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1e-30)));

            let ax_ge_ay = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ax,
                    right: ay,
                },
            );
            let ax_ge_az = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ax,
                    right: az,
                },
            );
            let is_x = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: ax_ge_ay,
                    right: ax_ge_az,
                },
            );
            let ay_ge_az = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ay,
                    right: az,
                },
            );
            let not_x = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: is_x,
                },
            );
            let is_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: not_x,
                    right: ay_ge_az,
                },
            );
            let rx_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: rx,
                    right: zero_f,
                },
            );
            let ry_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ry,
                    right: zero_f,
                },
            );
            let rz_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: rz,
                    right: zero_f,
                },
            );

            // Cube face projection table (Vulkan/WGSL):
            //   +X: (-rz, -ry)  -X: (+rz, -ry)
            //   +Y: (+rx, +rz)  -Y: (+rx, -rz)
            //   +Z: (+rx, -ry)  -Z: (-rx, -ry)
            let sc_x = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rx_pos,
                    accept: neg_rz,
                    reject: rz,
                },
            );
            let tc_y = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: ry_pos,
                    accept: rz,
                    reject: neg_rz,
                },
            );
            let sc_z = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rz_pos,
                    accept: rx,
                    reject: neg_rx,
                },
            );
            let sc_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: rx,
                    reject: sc_z,
                },
            );
            let sc = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: sc_x,
                    reject: sc_yz,
                },
            );
            let tc_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: tc_y,
                    reject: neg_ry,
                },
            );
            let tc = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: neg_ry,
                    reject: tc_yz,
                },
            );
            let ma_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: ay,
                    reject: az,
                },
            );
            let ma_raw = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: ax,
                    reject: ma_yz,
                },
            );
            let ma = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: ma_raw,
                    arg1: Some(eps_f),
                    arg2: None,
                    arg3: None,
                },
            );
            let sc_div = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: sc,
                    right: ma,
                },
            );
            let tc_div = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: tc,
                    right: ma,
                },
            );
            let sc_p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sc_div,
                    right: one_f,
                },
            );
            let tc_p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: tc_div,
                    right: one_f,
                },
            );
            let s_norm = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: sc_p1,
                    right: half_f,
                },
            );
            let t_norm = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: tc_p1,
                    right: half_f,
                },
            );

            let dims_u = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::Size { level: None },
                },
            );
            let dims_f = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: dims_u,
                    target: naga::Scalar::F32,
                },
            );
            let dim_w = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims_f,
                    index: 0,
                },
            );
            let dim_h = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims_f,
                    index: 1,
                },
            );
            let u_px = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: s_norm,
                    right: dim_w,
                },
            );
            let v_px = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: t_norm,
                    right: dim_h,
                },
            );
            let fu = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Fract,
                    arg: u_px,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let fv = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Fract,
                    arg: v_px,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let u_hi = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: fu,
                    right: half_f,
                },
            );
            let v_hi = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: fv,
                    right: half_f,
                },
            );

            let mut chans = Vec::with_capacity(4);
            for comp in [
                naga::SwizzleComponent::X,
                naga::SwizzleComponent::Y,
                naga::SwizzleComponent::Z,
                naga::SwizzleComponent::W,
            ] {
                let gathered = self.emit_expr(
                    out,
                    naga::Expression::ImageSample {
                        image,
                        sampler,
                        gather: Some(comp),
                        coordinate,
                        array_index,
                        offset: None,
                        level: naga::SampleLevel::Zero,
                        depth_ref: None,
                        clamp_to_edge: false,
                    },
                );
                // Gather footprint around (i0, j0) = (floor(u - 0.5), floor(v - 0.5)):
                //   lane 0 = (i0, j1), lane 1 = (i1, j1),
                //   lane 2 = (i1, j0), lane 3 = (i0, j0).
                // Nearest texel (floor(u), floor(v)) selects:
                //   fu >= 0.5 && fv <  0.5 -> lane 0
                //   fu <  0.5 && fv <  0.5 -> lane 1
                //   fu <  0.5 && fv >= 0.5 -> lane 2
                //   fu >= 0.5 && fv >= 0.5 -> lane 3
                let g0 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 0,
                    },
                );
                let g1 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 1,
                    },
                );
                let g2 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 2,
                    },
                );
                let g3 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 3,
                    },
                );
                let top = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: u_hi,
                        accept: g0,
                        reject: g1,
                    },
                );
                let bot = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: u_hi,
                        accept: g3,
                        reject: g2,
                    },
                );
                let ch = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: v_hi,
                        accept: bot,
                        reject: top,
                    },
                );
                chans.push(ch);
            }
            return Ok(self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: vec4_ty,
                    components: chans,
                },
            ));
        }

        let samp_state = samp_state_opt.ok_or_else(|| {
            AirError::Lower(
                "integer texture sampling requires a decoded constexpr sampler (runtime [[sampler]] addressing/coords cannot be lowered to ImageLoad)"
                    .to_string(),
            )
        })?;
        let zero_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let lod_u32 = if let Some(lod_f) = explicit_lod {
            let num_levels = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLevels,
                },
            );
            let one_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let safe_levels = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: num_levels,
                    arg1: Some(one_u),
                    arg2: None,
                    arg3: None,
                },
            );
            let max_lod = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: safe_levels,
                    right: one_u,
                },
            );
            let max_lod_f = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: max_lod,
                    target: naga::Scalar::F32,
                },
            );
            let rounded = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Round,
                    arg: lod_f,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            let clamped_f = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Clamp,
                    arg: rounded,
                    arg1: Some(zero_f),
                    arg2: Some(max_lod_f),
                    arg3: None,
                },
            );
            let lod_raw = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: clamped_f,
                    target: naga::Scalar::U32,
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: lod_raw,
                    arg1: Some(max_lod),
                    arg2: None,
                    arg3: None,
                },
            )
        } else {
            zero_u
        };

        let is_ms = dim == TextureDim::D2Ms;
        let size_level = if is_ms { None } else { Some(lod_u32) };
        let dims_u = self.emit_expr(
            out,
            naga::Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level: size_level },
            },
        );
        let dims_i = self.emit_expr(
            out,
            naga::Expression::As {
                expr: dims_u,
                target: naga::Scalar::I32,
            },
        );
        let dims_f = self.emit_expr(
            out,
            naga::Expression::As {
                expr: dims_u,
                target: naga::Scalar::F32,
            },
        );

        let num_axes: usize = match dim {
            TextureDim::D1 | TextureDim::D1Array => 1,
            TextureDim::D2 | TextureDim::D2Array | TextureDim::D2Ms => 2,
            TextureDim::D3 => 3,
            TextureDim::Cube | TextureDim::CubeArray => unreachable!(),
        };

        let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
        let one_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
        let half_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
        let two_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(2.0)));
        let zero_i = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
        let one_i = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(1)));

        let mut axis_coords = Vec::with_capacity(num_axes);
        let mut any_oob: Option<naga::Handle<naga::Expression>> = None;

        for axis in 0..num_axes {
            let (coord_c, dim_f_c, dim_i_c) = if num_axes == 1 {
                (coordinate, dims_f, dims_i)
            } else {
                let idx_u32 = axis as u32;
                let c = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: coordinate,
                        index: idx_u32,
                    },
                );
                let df = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: dims_f,
                        index: idx_u32,
                    },
                );
                let di = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: dims_i,
                        index: idx_u32,
                    },
                );
                (c, df, di)
            };

            let dim_f_minus_1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: dim_f_c,
                    right: one_f,
                },
            );
            let max_f = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: dim_f_minus_1,
                    arg1: Some(zero_f),
                    arg2: None,
                    arg3: None,
                },
            );
            let dim_i_minus_1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: dim_i_c,
                    right: one_i,
                },
            );
            let max_i = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: dim_i_minus_1,
                    arg1: Some(zero_i),
                    arg2: None,
                    arg3: None,
                },
            );

            let off_i = offset_i32s
                .and_then(|s| s.get(axis).copied())
                .unwrap_or(0);
            let addr = samp_state.address[axis];

            let idx_i = match addr {
                SamplerAddressMode::ClampToEdge | SamplerAddressMode::ClampToBorder => {
                    let unnorm = if samp_state.pixel_coords {
                        coord_c
                    } else {
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: coord_c,
                                right: dim_f_c,
                            },
                        )
                    };
                    let mut floored = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Floor,
                            arg: unnorm,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    if off_i != 0 {
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::F32(off_i as f32),
                        ));
                        floored = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: floored,
                                right: off_lit,
                            },
                        );
                    }
                    if addr == SamplerAddressMode::ClampToBorder {
                        let ge_zero = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: floored,
                                right: zero_f,
                            },
                        );
                        let lt_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: floored,
                                right: dim_f_c,
                            },
                        );
                        let in_bounds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::LogicalAnd,
                                left: ge_zero,
                                right: lt_dim,
                            },
                        );
                        let oob_c = self.emit_expr(
                            out,
                            naga::Expression::Unary {
                                op: naga::UnaryOperator::LogicalNot,
                                expr: in_bounds,
                            },
                        );
                        any_oob = Some(match any_oob {
                            Some(prev) => self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::LogicalOr,
                                    left: prev,
                                    right: oob_c,
                                },
                            ),
                            None => oob_c,
                        });
                    }
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: floored,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    )
                }
                SamplerAddressMode::Repeat => {
                    let norm_c = if samp_state.pixel_coords {
                        let safe_dim_f = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: dim_f_c,
                                arg1: Some(one_f),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Divide,
                                left: coord_c,
                                right: safe_dim_f,
                            },
                        )
                    } else {
                        coord_c
                    };
                    let frac_c = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Fract,
                            arg: norm_c,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let scaled = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: frac_c,
                            right: dim_f_c,
                        },
                    );
                    let floored = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Floor,
                            arg: scaled,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: floored,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    let base_i = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    );
                    if off_i == 0 {
                        base_i
                    } else {
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::I32(off_i),
                        ));
                        let shifted = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: base_i,
                                right: off_lit,
                            },
                        );
                        let safe_dim_i = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: dim_i_c,
                                arg1: Some(one_i),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let rem = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Modulo,
                                left: shifted,
                                right: safe_dim_i,
                            },
                        );
                        let is_neg = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: rem,
                                right: zero_i,
                            },
                        );
                        let rem_pos = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: rem,
                                right: safe_dim_i,
                            },
                        );
                        let wrapped = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: rem_pos,
                                reject: rem,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Clamp,
                                arg: wrapped,
                                arg1: Some(zero_i),
                                arg2: Some(max_i),
                                arg3: None,
                            },
                        )
                    }
                }
                SamplerAddressMode::MirroredRepeat => {
                    let mir_f = if off_i == 0 {
                        let norm_c = if samp_state.pixel_coords {
                            let safe_dim_f = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Max,
                                    arg: dim_f_c,
                                    arg1: Some(one_f),
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::Divide,
                                    left: coord_c,
                                    right: safe_dim_f,
                                },
                            )
                        } else {
                            coord_c
                        };
                        let half_coord = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: norm_c,
                                right: half_f,
                            },
                        );
                        let frac_half = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Fract,
                                arg: half_coord,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let tri_in = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: frac_half,
                                right: two_f,
                            },
                        );
                        let centered = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: tri_in,
                                right: one_f,
                            },
                        );
                        let abs_centered = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Abs,
                                arg: centered,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let mir_u = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: one_f,
                                right: abs_centered,
                            },
                        );
                        let scaled = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: mir_u,
                                right: dim_f_c,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: scaled,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        )
                    } else {
                        let unnorm = if samp_state.pixel_coords {
                            coord_c
                        } else {
                            self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::Multiply,
                                    left: coord_c,
                                    right: dim_f_c,
                                },
                            )
                        };
                        let floored = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: unnorm,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::F32(off_i as f32),
                        ));
                        let p = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: floored,
                                right: off_lit,
                            },
                        );
                        let two_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: dim_f_c,
                                right: two_f,
                            },
                        );
                        let period = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: two_dim,
                                arg1: Some(two_f),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let p_over_period = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Divide,
                                left: p,
                                right: period,
                            },
                        );
                        let q = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: p_over_period,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let q_period = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: q,
                                right: period,
                            },
                        );
                        let t = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: p,
                                right: q_period,
                            },
                        );
                        let ge_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: t,
                                right: dim_f_c,
                            },
                        );
                        let period_minus_1 = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: period,
                                right: one_f,
                            },
                        );
                        let reflected = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: period_minus_1,
                                right: t,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: ge_dim,
                                accept: reflected,
                                reject: t,
                            },
                        )
                    };
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: mir_f,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    )
                }
            };
            axis_coords.push(idx_i);
        }

        let texel_coord = if num_axes == 1 {
            axis_coords[0]
        } else {
            let coord_ty = add_type(
                &mut self.module,
                naga::TypeInner::Vector {
                    size: to_vec_size(num_axes as u32)?,
                    scalar: naga::Scalar::I32,
                },
                None,
            );
            self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: coord_ty,
                    components: axis_coords,
                },
            )
        };

        let clamped_array_index = if let Some(ai) = array_index {
            let num_layers = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLayers,
                },
            );
            let one_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let safe_layers = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: num_layers,
                    arg1: Some(one_u),
                    arg2: None,
                    arg3: None,
                },
            );
            let max_layer = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: safe_layers,
                    right: one_u,
                },
            );
            Some(self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: ai,
                    arg1: Some(max_layer),
                    arg2: None,
                    arg3: None,
                },
            ))
        } else {
            None
        };

        let loaded = self.emit_expr(
            out,
            naga::Expression::ImageLoad {
                image,
                coordinate: texel_coord,
                array_index: clamped_array_index,
                sample: if is_ms { Some(zero_u) } else { None },
                level: if is_ms { None } else { Some(lod_u32) },
            },
        );

        if let Some(oob) = any_oob {
            let (z, o) = if is_sint {
                (zero_i, one_i)
            } else {
                (
                    zero_u,
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1))),
                )
            };
            let border_comps = match samp_state.border_color {
                SamplerBorderColor::TransparentBlack => vec![z, z, z, z],
                SamplerBorderColor::OpaqueBlack => vec![z, z, z, o],
                SamplerBorderColor::OpaqueWhite => vec![o, o, o, o],
            };
            let border_vec = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: vec4_ty,
                    components: border_comps,
                },
            );
            return Ok(self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: oob,
                    accept: border_vec,
                    reject: loaded,
                },
            ));
        }

        Ok(loaded)
    }

    fn emit_texture_read(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture read intrinsic '{name}' missing arguments"
            )));
        }
        let ResolvedTexture {
            image,
            dim,
            sample_kind,
            is_storage,
            ..
        } = self.resolve_texture_handle(args[0], out)?;
        let is_depth = name.starts_with("air.read_depth_");
        let is_array = name.contains("_array.") || name.contains("_array_");
        let is_cube = name.contains("_cube.") || name.contains("_cube_");

        // args[0] = tex, args[1] = read_sampler (ignored), optional i32 comp for depth.
        let mut idx = 2usize;
        if is_depth {
            idx += 1;
        }
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing coordinate arg")))?;
        idx += 1;
        let coordinate = self.eval_value(coord_vid, out)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array/face index arg")))?;
            idx += 1;
            Some(self.eval_value(av, out)?)
        } else {
            None
        };

        // Non-cube reads have an offset vector arg before lod: `(coord, offset, lod, flags)`.
        if !is_cube {
            idx += 1;
        }

        let level = if is_storage || dim == TextureDim::D2Ms {
            None
        } else if let Some(&lod_vid) = args.get(idx) {
            Some(self.eval_value(lod_vid, out)?)
        } else {
            Some(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
        };

        let sample = if dim == TextureDim::D2Ms {
            let s = args
                .get(idx)
                .map(|&sv| self.eval_value(sv, out))
                .transpose()?
                .unwrap_or_else(|| {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                });
            Some(s)
        } else {
            None
        };

        let loaded = self.emit_expr(
            out,
            naga::Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            },
        );

        if let Some(r) = result {
            let wrapped = self.wrap_texture_residency_result(loaded, ret_ty, sample_kind, out)?;
            self.bind_val(r, wrapped, out);
        }
        Ok(())
    }

    fn emit_texture_write(
        &mut self,
        name: &str,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "texture write intrinsic '{name}' missing arguments"
            )));
        }
        let ResolvedTexture {
            image,
            sample_kind,
            storage_format: storage_fmt,
            ..
        } = self.resolve_texture_handle(args[0], out)?;
        let is_array = name.contains("_array.") || name.contains("_array_");
        let is_cube = name.contains("_cube.") || name.contains("_cube_");

        let mut idx = 1usize;
        let coord_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing coordinate arg")))?;
        idx += 1;
        let coordinate = self.eval_value(coord_vid, out)?;

        let array_index = if is_array || is_cube {
            let av = *args
                .get(idx)
                .ok_or_else(|| AirError::Lower(format!("'{name}' missing array/face index arg")))?;
            idx += 1;
            Some(self.eval_value(av, out)?)
        } else {
            None
        };

        let val_vid = *args
            .get(idx)
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing value arg")))?;
        let mut value = self.eval_value(val_vid, out)?;
        let wants_sint = matches!(
            storage_fmt,
            Some(
                naga::StorageFormat::R32Sint
                    | naga::StorageFormat::Rg32Sint
                    | naga::StorageFormat::Rgba32Sint
                    | naga::StorageFormat::Rgba16Sint
                    | naga::StorageFormat::Rgba8Sint
            )
        ) || (storage_fmt.is_none() && sample_kind == TextureSampleKind::Sint);
        if wants_sint {
            value = self.bitcast_kind(value, naga::ScalarKind::Sint, out);
        }

        out.push(
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    fn emit_texture_query(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        _ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let Some(r) = result else {
            return Ok(());
        };
        let &tex_vid = args
            .first()
            .ok_or_else(|| AirError::Lower(format!("'{name}' missing texture arg")))?;
        let ResolvedTexture {
            image,
            dim,
            is_storage,
            ..
        } = self.resolve_texture_handle(tex_vid, out)?;

        if name.starts_with("air.get_num_mip_levels_") || name.starts_with("air.get_num_mipmaps_") {
            let val = if is_storage {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
            } else {
                self.emit_expr(
                    out,
                    naga::Expression::ImageQuery {
                        image,
                        query: naga::ImageQuery::NumLevels,
                    },
                )
            };
            self.bind_val(r, val, out);
            return Ok(());
        }

        if name.starts_with("air.get_array_size_") {
            let val = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLayers,
                },
            );
            self.bind_val(r, val, out);
            return Ok(());
        }

        if name.starts_with("air.get_num_samples_") {
            let val = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumSamples,
                },
            );
            self.bind_val(r, val, out);
            return Ok(());
        }

        // Width / Height / Depth queries.
        let level = if is_storage || dim == TextureDim::D2Ms {
            None
        } else if let Some(&lod_vid) = args.get(1) {
            Some(self.eval_value(lod_vid, out)?)
        } else {
            None
        };
        let dims = self.emit_expr(
            out,
            naga::Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level },
            },
        );
        let val = if matches!(dim, TextureDim::D1 | TextureDim::D1Array) {
            dims
        } else {
            let comp_idx = if name.starts_with("air.get_height_") {
                1
            } else if name.starts_with("air.get_depth_") {
                2
            } else {
                0
            };
            self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims,
                    index: comp_idx,
                },
            )
        };
        self.bind_val(r, val, out);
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
