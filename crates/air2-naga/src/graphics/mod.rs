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

use std::collections::{BTreeMap, BTreeSet};

use air2_core::air_ir::{TypeId, ValueId};
use air2_core::graphics_ir::{
    strip_user_tag, InterpolationMode, SamplingMode, ShaderStageKind, TextureAccess, TextureDim,
    TextureSampleKind, VaryingMeta,
};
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

pub(crate) use air2_lower::GraphicsPrescan;

impl<'a> crate::air2naga::LowerCtx<'a> {
    pub(crate) fn effective_bind_group(&self) -> u32 {
        match self.entry_meta.stage {
            ShaderStageKind::Compute | ShaderStageKind::Vertex => self.options.bind_group,
            ShaderStageKind::Fragment => self.options.fragment_bind_group,
        }
    }

    pub(crate) fn prescan_graphics_resources(&self) -> GraphicsPrescan {
        air2_lower::prescan_graphics_resources(self.air, self.func, self.helpers)
    }
}

pub(crate) fn to_naga_stage(stage: ShaderStageKind) -> naga::ShaderStage {
    match stage {
        ShaderStageKind::Compute => naga::ShaderStage::Compute,
        ShaderStageKind::Vertex => naga::ShaderStage::Vertex,
        ShaderStageKind::Fragment => naga::ShaderStage::Fragment,
    }
}

pub(super) fn default_storage_format(sample_kind: TextureSampleKind) -> naga::StorageFormat {
    match sample_kind {
        TextureSampleKind::Half => naga::StorageFormat::Rgba16Float,
        TextureSampleKind::Sint => naga::StorageFormat::Rgba32Sint,
        TextureSampleKind::Uint => naga::StorageFormat::Rgba32Uint,
        TextureSampleKind::Float | TextureSampleKind::Depth => naga::StorageFormat::Rgba32Float,
    }
}

pub(super) fn assign_varying_locations<'a>(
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

pub(super) struct ResolvedTexture {
    pub(super) image: naga::Handle<naga::Expression>,
    pub(super) dim: TextureDim,
    pub(super) sample_kind: TextureSampleKind,
    pub(super) is_storage: bool,
    pub(super) storage_format: Option<naga::StorageFormat>,
}


mod int_sample;
mod stage_args;
mod stage_outputs;
mod texture_ops;
mod texture_sample;
