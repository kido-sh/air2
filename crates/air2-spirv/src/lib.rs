// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Direct Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V emitter (`air2-spirv`).
//!
//! Consumes canonical [`air2_lower::LirProgram`] directly with zero dependency on
//! `air2-naga`, `air2-nir`, or `air2-llvm`, compiling cleanly on native targets and
//! `wasm32-unknown-unknown`.

pub mod emit;
pub(crate) mod emit_helpers;
pub(crate) mod graphics;
pub(crate) mod guest_va;
pub(crate) mod helpers;
pub(crate) mod matrix;
pub mod mem;
pub(crate) mod mem_atomic;
pub mod ops;
pub(crate) mod ops_ext;
pub(crate) mod push_ssbo;
pub(crate) mod push_ssbo_gep;
pub(crate) mod ray_query;
pub mod root_block;
pub mod spv;
pub(crate) mod textures;
pub mod validator;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_push_ssbo_gep;
#[cfg(test)]
mod tests_push_ssbo_phi;

use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_core::{
    unwrap_bitcode_slice, Backend, CompiledOutput, MetallibArchive, INPUT_AIR_BITCODE,
    INPUT_METALLIB, TARGET_SPIRV_BDA,
};
use air2_lower::{
    lower_air_to_lir, AirLowerOptions, LirEmitter, LirGraphicsMeta, LirProgram, LirTgSlot,
    PointerModel,
};

pub use emit::emit_spirv_bda_module;
pub use validator::validate_spirv_bda;

/// Compiled direct BDA SPIR-V artifact and reflection metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvBdaOutput {
    pub words: Vec<u32>,
    pub entry_point: String,
    pub stage: ShaderStageKind,
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub push_ssbo_mask: u32,
    pub shader_flags: u32,
    pub workgroup_size: [u32; 3],
    pub tg_slots: Vec<LirTgSlot>,
    pub graphics: LirGraphicsMeta,
}

impl SpirvBdaOutput {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn spirv_declares_subgroup_capability(words: &[u32]) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == spv::OP_CAPABILITY && wc >= 2 {
            let cap = words[i + 1];
            if (spv::CAP_GROUP_NON_UNIFORM..=spv::CAP_GROUP_NON_UNIFORM_QUAD).contains(&cap) {
                return true;
            }
        } else if op != spv::OP_CAPABILITY {
            break;
        }
        i += wc;
    }
    false
}

/// Canonical [`LirEmitter`] emitting Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V.
#[derive(Debug, Clone, Default)]
pub struct SpirvBdaEmitter {
    pub caps: TargetCaps,
}

impl SpirvBdaEmitter {
    pub fn new(caps: TargetCaps) -> Self {
        Self { caps }
    }
}

impl LirEmitter for SpirvBdaEmitter {
    type Output = SpirvBdaOutput;

    fn name(&self) -> &str {
        "air2-spirv-bda"
    }

    fn pointer_model(&self) -> PointerModel {
        PointerModel::Physical64
    }

    fn emit(
        &self,
        module: &LirProgram,
        options: &AirLowerOptions,
    ) -> Result<Self::Output, AirError> {
        if !self.caps.has_int64 {
            return Err(AirError::Unsupported(
                "PhysicalStorageBuffer64 SPIR-V target requires shaderInt64 capability".to_string(),
            ));
        }
        let words = emit_spirv_bda_module(module, &self.caps, options)?;
        validate_spirv_bda(&words)
            .map_err(|e| AirError::Lower(format!("SPIR-V BDA validation failed: {e}")))?;
        let mut binding_mask = 0u32;
        let mut readonly_mask = 0u32;
        for b in &module.bindings {
            if b.binding < 32 {
                binding_mask |= 1u32 << b.binding;
                if b.read_only {
                    readonly_mask |= 1u32 << b.binding;
                }
            }
        }
        let mut shader_flags = module.shader_flags;
        if spirv_declares_subgroup_capability(&words) {
            shader_flags |= air2_core::SHADER_FLAG_USES_SUBGROUPS;
        }
        Ok(SpirvBdaOutput {
            words,
            entry_point: module.entry_point.clone(),
            stage: module.stage,
            binding_mask,
            readonly_mask,
            push_ssbo_mask: module.push_ssbo_mask,
            shader_flags,
            workgroup_size: module.workgroup_size,
            tg_slots: module.tg_slots.clone(),
            graphics: module.graphics.clone(),
        })
    }
}

/// Emit Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V directly from a [`LirProgram`].
pub fn emit_spirv_bda(
    program: &LirProgram,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<SpirvBdaOutput, AirError> {
    SpirvBdaEmitter::new(*caps).emit(program, options)
}

/// Compile a named compute kernel from a `.metallib` archive to direct BDA SPIR-V.
pub fn compile_metallib_to_spirv_bda(
    mlib: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<SpirvBdaOutput, AirError> {
    let opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    compile_metallib_to_spirv_bda_with_options(mlib, kernel_name, caps, &opts)
}

/// Compile a named shader (Compute, Vertex, or Fragment) from a `.metallib` archive to direct BDA SPIR-V.
pub fn compile_metallib_to_spirv_bda_with_options(
    mlib: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<SpirvBdaOutput, AirError> {
    compile_metallib_shader_to_spirv_bda(mlib, kernel_name, None, caps, options)
}

/// Compile a named shader with an optional explicit stage hint from a `.metallib` archive to direct BDA SPIR-V.
pub fn compile_metallib_shader_to_spirv_bda(
    mlib: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<SpirvBdaOutput, AirError> {
    caps.validate()?;
    let archive = MetallibArchive::parse(mlib)?;
    let mf = match stage_hint {
        Some(ShaderStageKind::Compute) => archive
            .find_compute(shader_name)
            .or_else(|| archive.find_function(shader_name)),
        _ => archive.find_function(shader_name),
    }
    .ok_or_else(|| AirError::Metallib(format!("shader '{shader_name}' not found in metallib")))?;
    let eff_stage = stage_hint.or_else(|| ShaderStageKind::from_fn_type(mf.fn_type));
    let raw = unwrap_bitcode_slice(mf.bitcode)?;
    let mut air = air2_core::bitcode::parse_bitcode(raw)?;
    if !air2_core::parse_visible_function_refs_for_entry(&air, Some(shader_name)).is_empty() {
        air2_core::link_visible_functions(&mut air, &archive)?;
    }
    let lir = lower_air_to_lir(&air, shader_name, eff_stage, options)?;
    emit_spirv_bda(&lir, caps, options)
}

/// Compile a named shader from raw Apple AIR bitcode to direct BDA SPIR-V.
pub fn compile_bitcode_to_spirv_bda(
    bc: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<SpirvBdaOutput, AirError> {
    let opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    compile_bitcode_to_spirv_bda_with_options(bc, kernel_name, caps, &opts)
}

/// Compile a named shader from raw Apple AIR bitcode to direct BDA SPIR-V with custom options.
pub fn compile_bitcode_to_spirv_bda_with_options(
    bc: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<SpirvBdaOutput, AirError> {
    compile_bitcode_shader_to_spirv_bda(bc, kernel_name, None, caps, options)
}

/// Compile a named shader with an optional explicit stage hint from raw Apple AIR bitcode to direct BDA SPIR-V.
pub fn compile_bitcode_shader_to_spirv_bda(
    bc: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<SpirvBdaOutput, AirError> {
    caps.validate()?;
    let raw = unwrap_bitcode_slice(bc)?;
    let air = air2_core::bitcode::parse_bitcode(raw)?;
    let lir = lower_air_to_lir(&air, shader_name, stage_hint, options)?;
    emit_spirv_bda(&lir, caps, options)
}

/// Hub-and-spoke [`Backend`] implementation for `TARGET_SPIRV_BDA` (`AIR2_TARGET_SPIRV_BDA`).
#[derive(Debug, Default)]
pub struct SpirvBdaBackend;

impl Backend for SpirvBdaBackend {
    fn name(&self) -> &str {
        "air2-spirv-bda"
    }

    fn target_format(&self) -> u32 {
        TARGET_SPIRV_BDA
    }

    fn compile_air(
        &self,
        air: &[u8],
        input_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError> {
        let out = match input_format {
            INPUT_METALLIB => compile_metallib_to_spirv_bda(air, kernel_name, caps)?,
            INPUT_AIR_BITCODE => compile_bitcode_to_spirv_bda(air, kernel_name, caps)?,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2-spirv expects AIR or metallib input, got 0x{other:x}"
                )));
            }
        };
        Ok(CompiledOutput {
            bytes: out.to_bytes(),
            target_format: TARGET_SPIRV_BDA,
            binding_mask: out.binding_mask,
            readonly_mask: out.readonly_mask,
            workgroup_size: out.workgroup_size,
            entry_point: out.entry_point,
        })
    }
}
