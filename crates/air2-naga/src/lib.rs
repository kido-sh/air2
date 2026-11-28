// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust, zero-LLVM Apple `.metallib` / AIR bitcode to Naga IR and WebGPU WGSL
//! compute shader backend (`air2-naga`).
//!
//! Compiles cleanly on both native platforms and `wasm32-unknown-unknown` with zero
//! C/C++ dependencies.

pub mod air2naga;

pub use air2_core::{
    unwrap_bitcode_slice, AirError, Backend, CompiledOutput, MetallibArchive, MetallibFunc,
    TargetCaps, INPUT_AIR_BITCODE, INPUT_METALLIB, METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT,
    METALLIB_FN_VERTEX, TARGET_WGSL,
};
pub use air2naga::{
    lower_kernel, BufferBindingInfo, CompileOptions, FunctionConstantValue, LoweredKernel,
};

/// Compiled WGSL compute shader plus buffer binding and workgroup metadata.
#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub function_constants: Vec<u32>,
    pub wgsl: String,
}

impl CompiledWgsl {
    /// Compute bitmask of referenced Metal buffer binding slots (`0..31`).
    pub fn binding_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.binding < 31 {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }

    /// Compute bitmask of read-only buffer binding slots (`0..31`).
    pub fn readonly_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.read_only && b.binding < 31 {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }
}

/// List all compute kernel names present inside an Apple `.metallib` or FAT Mach-O
/// container wrapping `.metallib`.
pub fn list_metallib_compute_kernels(data: &[u8]) -> Result<Vec<String>, AirError> {
    let archive = MetallibArchive::parse(data)?;
    Ok(archive
        .functions
        .into_iter()
        .filter(|f| f.fn_type == METALLIB_FN_COMPUTE)
        .map(|f| f.name.to_string())
        .collect())
}

/// Emit validated WebGPU WGSL source from a lowered Naga kernel.
pub fn to_wgsl(lowered: &LoweredKernel) -> Result<String, AirError> {
    naga::back::wgsl::write_string(
        &lowered.module,
        &lowered.module_info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|e| AirError::Backend(format!("wgsl emit failed: {e}")))
}

/// Emit validated SPIR-V words from a lowered Naga kernel (available with feature `spv`).
#[cfg(any(feature = "spv", test))]
pub fn to_spirv(lowered: &LoweredKernel) -> Result<Vec<u32>, AirError> {
    let constants = naga::back::PipelineConstants::default();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &lowered.module,
        &lowered.module_info,
        Some((naga::ShaderStage::Compute, &lowered.entry_point)),
        &constants,
    )
    .map_err(|e| AirError::Backend(format!("spirv override processing failed: {e}")))?;

    let spv_opts = naga::back::spv::Options {
        lang_version: (1, 3),
        ..Default::default()
    };
    let pipe_opts = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: lowered.entry_point.clone(),
    };
    naga::back::spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts))
        .map_err(|e| AirError::Backend(format!("spirv emit failed: {e}")))
}

/// Decode raw LLVM AIR bitcode (or `0x0B17C0DE` wrapper) and lower a named compute
/// kernel into a validated `LoweredKernel`.
pub fn compile_air_bitcode(
    bitcode: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    let raw = air2_core::metallib::unwrap_bitcode_slice(bitcode)?;
    let air = air2_core::bitcode::parse_bitcode(raw)?;
    lower_kernel(&air, kernel_name, options)
}

/// Compile raw Apple AIR bitcode directly to validated WebGPU WGSL.
pub fn compile_bitcode_kernel_to_wgsl(
    bitcode: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let lowered = compile_air_bitcode(bitcode, kernel_name, options)?;
    let wgsl = to_wgsl(&lowered)?;
    Ok(CompiledWgsl {
        entry_point: lowered.entry_point,
        workgroup_size: lowered.workgroup_size,
        bindings: lowered.bindings,
        function_constants: lowered.function_constants,
        wgsl,
    })
}

/// Parse an Apple `.metallib` container (or raw AIR bitcode), locate the named
/// compute kernel, lower via `air2naga`, and validate with `naga::valid::Validator`.
pub fn compile_metallib_kernel_to_naga(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    if let Ok(raw) = air2_core::metallib::unwrap_bitcode_slice(data) {
        return compile_air_bitcode(raw, kernel_name, options);
    }
    let archive = MetallibArchive::parse(data)?;
    if let Some(mf) = archive
        .functions
        .iter()
        .find(|f| f.name == kernel_name && f.fn_type == METALLIB_FN_COMPUTE)
        .or_else(|| archive.functions.iter().find(|f| f.name == kernel_name))
    {
        return compile_air_bitcode(mf.bitcode, kernel_name, options);
    }
    Err(AirError::Metallib(format!(
        "compute kernel '{kernel_name}' not found in metallib"
    )))
}

/// End-to-end convenience entry point: Apple `.metallib` (or raw AIR) to validated WebGPU WGSL.
pub fn compile_metallib_kernel_to_wgsl(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let lowered = compile_metallib_kernel_to_naga(data, kernel_name, options)?;
    let wgsl = to_wgsl(&lowered)?;
    Ok(CompiledWgsl {
        entry_point: lowered.entry_point,
        workgroup_size: lowered.workgroup_size,
        bindings: lowered.bindings,
        function_constants: lowered.function_constants,
        wgsl,
    })
}

/// Hub-and-spoke [`Backend`] implementation emitting validated WebGPU WGSL via `air2-naga`.
#[derive(Debug, Clone, Default)]
pub struct WgslBackend {
    pub default_options: CompileOptions,
}

impl WgslBackend {
    pub fn with_options(options: CompileOptions) -> Self {
        Self {
            default_options: options,
        }
    }
}

impl Backend for WgslBackend {
    fn name(&self) -> &str {
        "air2-naga-wgsl"
    }

    fn target_format(&self) -> u32 {
        TARGET_WGSL
    }

    fn compile_air(
        &self,
        air: &[u8],
        input_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError> {
        let mut opts = self.default_options.clone();
        if caps.max_workgroup_memory > 0 {
            opts.dynamic_threadgroup_bytes = opts
                .dynamic_threadgroup_bytes
                .min(caps.max_workgroup_memory);
        }
        let compiled = match input_format {
            INPUT_AIR_BITCODE => compile_bitcode_kernel_to_wgsl(air, kernel_name, &opts)?,
            INPUT_METALLIB => compile_metallib_kernel_to_wgsl(air, kernel_name, &opts)?,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2-naga backend expects AIR or metallib input, got 0x{other:x}"
                )));
            }
        };
        let binding_mask = compiled.binding_mask();
        let readonly_mask = compiled.readonly_mask();
        Ok(CompiledOutput {
            bytes: compiled.wgsl.into_bytes(),
            target_format: TARGET_WGSL,
            binding_mask,
            readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: compiled.entry_point,
        })
    }
}
