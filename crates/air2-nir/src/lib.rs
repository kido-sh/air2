// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Versioned binary `AIRN` v1 emitter and strict verifier (`air2-nir`).
//!
//! Consumes canonical [`air2_lower::LirProgram`] directly with zero dependency on
//! `air2-naga`, `air2-spirv`, or `air2-llvm`, compiling cleanly on native targets and
//! `wasm32-unknown-unknown`.

pub mod encode;
pub(crate) mod encode_func;
pub(crate) mod encode_tables;
pub mod format;
pub mod validate;

#[cfg(test)]
mod tests;

use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_core::{
    unwrap_bitcode_slice, Backend, CompiledOutput, MetallibArchive, INPUT_AIR_BITCODE,
    INPUT_METALLIB, TARGET_AIRN,
};
use air2_lower::{
    lower_air_to_lir, AirLowerOptions, LirEmitter, LirProgram, LirTgSlot, PointerModel,
};

pub use encode::encode_airn_module;
pub use format::{
    crc32_ieee, AIRN_HEADER_BYTES, AIRN_MAGIC, AIRN_ROOT_BLOCK_VERSION, AIRN_SPV_COMPAT_VERSION,
    AIRN_VERSION,
};
pub use validate::{validate_airn, AirnSummary};

/// Compiled `AIRN` v1 binary artifact and reflection metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirnOutput {
    pub bytes: Vec<u8>,
    pub entry_point: String,
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub workgroup_size: [u32; 3],
    pub tg_slots: Vec<LirTgSlot>,
}

/// Canonical [`LirEmitter`] emitting versioned binary `AIRN` v1 blobs.
#[derive(Debug, Clone, Default)]
pub struct AirnEmitter {
    pub caps: TargetCaps,
}

impl AirnEmitter {
    pub fn new(caps: TargetCaps) -> Self {
        Self { caps }
    }
}

impl LirEmitter for AirnEmitter {
    type Output = AirnOutput;

    fn name(&self) -> &str {
        "air2-nir-airn"
    }

    fn pointer_model(&self) -> PointerModel {
        PointerModel::Physical64
    }

    fn emit(
        &self,
        module: &LirProgram,
        options: &AirLowerOptions,
    ) -> Result<Self::Output, AirError> {
        let bytes = encode_airn_module(module, &self.caps, options)?;
        let summary = validate_airn(&bytes)?;
        Ok(AirnOutput {
            bytes,
            entry_point: summary.entry_point,
            binding_mask: summary.binding_mask,
            readonly_mask: summary.readonly_mask,
            workgroup_size: summary.workgroup_size,
            tg_slots: module.tg_slots.clone(),
        })
    }
}

/// Emit a validated `AIRN` v1 binary blob directly from a [`LirProgram`].
pub fn emit_airn(
    program: &LirProgram,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<AirnOutput, AirError> {
    AirnEmitter::new(*caps).emit(program, options)
}

/// Compile a named compute kernel from a `.metallib` archive to an `AIRN` v1 blob.
pub fn compile_metallib_to_airn(
    mlib: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<AirnOutput, AirError> {
    let opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    compile_metallib_to_airn_with_options(mlib, kernel_name, caps, &opts)
}

/// Compile a named compute kernel from a `.metallib` archive to an `AIRN` v1 blob with custom options.
pub fn compile_metallib_to_airn_with_options(
    mlib: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<AirnOutput, AirError> {
    caps.validate()?;
    let archive = MetallibArchive::parse(mlib)?;
    let mf = archive
        .find_compute(kernel_name)
        .or_else(|| archive.find_function(kernel_name))
        .ok_or_else(|| {
            AirError::Metallib(format!("kernel '{kernel_name}' not found in metallib"))
        })?;
    compile_bitcode_to_airn_with_options(mf.bitcode, kernel_name, caps, options)
}

/// Compile a named compute kernel from raw Apple AIR bitcode to an `AIRN` v1 blob.
pub fn compile_bitcode_to_airn(
    bc: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<AirnOutput, AirError> {
    let opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    compile_bitcode_to_airn_with_options(bc, kernel_name, caps, &opts)
}

/// Compile a named compute kernel from raw Apple AIR bitcode to an `AIRN` v1 blob with custom options.
pub fn compile_bitcode_to_airn_with_options(
    bc: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<AirnOutput, AirError> {
    caps.validate()?;
    let raw = unwrap_bitcode_slice(bc)?;
    let air = air2_core::bitcode::parse_bitcode(raw)?;
    let lir = lower_air_to_lir(&air, kernel_name, Some(ShaderStageKind::Compute), options)?;
    emit_airn(&lir, caps, options)
}

/// Hub-and-spoke [`Backend`] implementation for `TARGET_AIRN` (`AIR2_TARGET_AIRN`).
#[derive(Debug, Default)]
pub struct AirnBackend;

impl Backend for AirnBackend {
    fn name(&self) -> &str {
        "air2-nir-airn"
    }

    fn target_format(&self) -> u32 {
        TARGET_AIRN
    }

    fn compile_air(
        &self,
        air: &[u8],
        input_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError> {
        let out = match input_format {
            INPUT_METALLIB => compile_metallib_to_airn(air, kernel_name, caps)?,
            INPUT_AIR_BITCODE => compile_bitcode_to_airn(air, kernel_name, caps)?,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2-nir expects AIR or metallib input, got 0x{other:x}"
                )));
            }
        };
        Ok(CompiledOutput {
            bytes: out.bytes,
            target_format: TARGET_AIRN,
            binding_mask: out.binding_mask,
            readonly_mask: out.readonly_mask,
            workgroup_size: out.workgroup_size,
            entry_point: out.entry_point,
        })
    }
}
