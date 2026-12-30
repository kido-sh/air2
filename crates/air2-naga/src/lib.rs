// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust, zero-LLVM Apple `.metallib` / AIR bitcode to Naga IR and WebGPU WGSL
//! compute shader backend (`air2-naga`).
//!
//! Compiles cleanly on both native platforms and `wasm32-unknown-unknown` with zero
//! C/C++ dependencies.

pub mod air2naga;
pub mod graphics;
pub(crate) mod lower;
pub mod opt;
pub mod raytracing;
#[cfg(any(feature = "spv", test))]
pub mod spv_patch;

pub use air2_core::{
    classify_metal_pixel_format, extract_metallib_subset, extract_metallib_subset_with_spec,
    resolve_gpu_quirk_flags, resolve_gpu_quirks, unwrap_bitcode_slice, validate_pixel_format_support,
    Air2Refusal, AirError, Backend, CompiledOutput, DriverVersion, FunctionConstantValue,
    GpuDeviceDescriptor, GpuDriverId, GpuQuirkFlags, GpuVendor, InterpolationMode,
    MetalPixelFormatClass, MetallibArchive, MetallibFunc, RefusalReason, ResolvedGpuQuirks,
    SamplingMode, ShaderStageKind, SubgroupMatrixTier, SubsetReport, SubsetSpec, TargetCaps,
    TextureAccess, TextureDim, TextureSampleKind, INPUT_AIR_BITCODE, INPUT_ATT_BIND_BASE,
    INPUT_METALLIB, METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX, SAMP_BIND_BASE,
    TARGET_SPIRV, TARGET_WGSL, TEX_BIND_BASE,
};
pub use air2_lower::LirTgSlot;
pub use air2naga::{
    lower_kernel, lower_shader, BufferBindingInfo, CompileOptions, ImmediateBufferInfo,
    LoweredKernel, MAX_IMMEDIATE_BYTES,
};
pub use naga::StorageFormat;
pub use opt::OptPasses;
pub use graphics::{
    ColorInputInfo, ColorOutputInfo, GraphicsReflection, SamplerBindingInfo, TextureBindingInfo,
    VaryingInfo, VertexInputInfo, INPUT_ATT_BINDING_BASE, SAMPLER_BINDING_BASE,
    TEXTURE_BINDING_BASE,
};
pub use raytracing::AccelStructBindingInfo;

const MAX_BUF_SLOTS: u32 = 31;

/// Compiled WGSL compute, vertex, or fragment shader plus full binding and stage I/O metadata.
#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    pub entry_point: String,
    pub stage: ShaderStageKind,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub tg_slots: Vec<LirTgSlot>,
    pub immediate_buffer: Option<ImmediateBufferInfo>,
    pub graphics: GraphicsReflection,
    pub function_constants: Vec<u32>,
    pub uses_subgroups: bool,
    pub uses_subgroup_matrix: bool,
    pub uses_ray_query: bool,
    pub matrix_tier: SubgroupMatrixTier,
    pub wgsl: String,
}

impl CompiledWgsl {
    /// Compute bitmask of referenced Metal buffer binding slots (`0..31`).
    pub fn binding_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.binding < MAX_BUF_SLOTS {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }

    /// Compute bitmask of read-only buffer binding slots (`0..31`).
    pub fn readonly_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.read_only && b.binding < MAX_BUF_SLOTS {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }

    /// Bitmask of referenced Metal texture slots (`0..16`).
    pub fn texture_mask(&self) -> u32 {
        self.graphics.texture_mask()
    }

    /// Bitmask of referenced Metal sampler slots (`0..16`).
    pub fn sampler_mask(&self) -> u32 {
        self.graphics.sampler_mask()
    }

    /// Bitmask of referenced Metal acceleration structure slots (`0..31`).
    pub fn accel_struct_mask(&self) -> u32 {
        self.graphics.accel_struct_mask()
    }

    /// Bitmask of fragment color attachment inputs (`0..8`, bit `i` => `[[color(i)]]` at binding `64 + i`).
    pub fn color_input_mask(&self) -> u32 {
        self.graphics.color_input_mask()
    }
}

/// Compiled Vulkan 1.3 SPIR-V shader plus full binding and stage I/O reflection metadata.
#[cfg(any(feature = "spv", test))]
#[derive(Debug, Clone)]
pub struct CompiledSpirv {
    pub entry_point: String,
    pub stage: ShaderStageKind,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub tg_slots: Vec<LirTgSlot>,
    pub immediate_buffer: Option<ImmediateBufferInfo>,
    pub graphics: GraphicsReflection,
    pub function_constants: Vec<u32>,
    pub uses_subgroups: bool,
    pub uses_ray_query: bool,
    pub words: Vec<u32>,
}

#[cfg(any(feature = "spv", test))]
impl CompiledSpirv {
    /// Encode SPIR-V 32-bit words as little-endian bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Compute bitmask of referenced Metal buffer binding slots (`0..31`).
    pub fn binding_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.binding < MAX_BUF_SLOTS {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }

    /// Compute bitmask of read-only buffer binding slots (`0..31`).
    pub fn readonly_mask(&self) -> u32 {
        let mut mask = 0u32;
        for b in &self.bindings {
            if b.read_only && b.binding < MAX_BUF_SLOTS {
                mask |= 1u32 << b.binding;
            }
        }
        mask
    }

    /// Bitmask of referenced Metal texture slots (`0..16`).
    pub fn texture_mask(&self) -> u32 {
        self.graphics.texture_mask()
    }

    /// Bitmask of referenced Metal sampler slots (`0..16`).
    pub fn sampler_mask(&self) -> u32 {
        self.graphics.sampler_mask()
    }

    /// Bitmask of referenced Metal acceleration structure slots (`0..31`).
    pub fn accel_struct_mask(&self) -> u32 {
        self.graphics.accel_struct_mask()
    }

    /// Bitmask of fragment color attachment inputs (`0..8`, bit `i` => `[[color(i)]]` at binding `64 + i`).
    pub fn color_input_mask(&self) -> u32 {
        self.graphics.color_input_mask()
    }
}

/// Map a Metal `MTLPixelFormat` numeric code to a WebGPU WGSL `StorageFormat`.
///
/// sRGB variants map to their underlying linear storage format (`Rgba8Unorm` / `Bgra8Unorm`),
/// matching WebGPU storage texture views. Returns `None` for formats without WGSL storage support.
pub fn storage_format_from_mtl_pixel_format(mtl_pixel_format: u32) -> Option<StorageFormat> {
    match mtl_pixel_format {
        53 => Some(StorageFormat::R32Uint),
        54 => Some(StorageFormat::R32Sint),
        55 => Some(StorageFormat::R32Float),
        70 | 71 => Some(StorageFormat::Rgba8Unorm),
        72 => Some(StorageFormat::Rgba8Snorm),
        73 => Some(StorageFormat::Rgba8Uint),
        74 => Some(StorageFormat::Rgba8Sint),
        80 | 81 => Some(StorageFormat::Bgra8Unorm),
        103 => Some(StorageFormat::Rg32Uint),
        104 => Some(StorageFormat::Rg32Sint),
        105 => Some(StorageFormat::Rg32Float),
        113 => Some(StorageFormat::Rgba16Uint),
        114 => Some(StorageFormat::Rgba16Sint),
        115 => Some(StorageFormat::Rgba16Float),
        123 => Some(StorageFormat::Rgba32Uint),
        124 => Some(StorageFormat::Rgba32Sint),
        125 => Some(StorageFormat::Rgba32Float),
        _ => None,
    }
}

/// Map a Metal `MTLPixelFormat` numeric code to a WebGPU WGSL `StorageFormat`, returning
/// a typed [`RefusalReason::UnsupportedPixelFormat`] refusal when direct WGSL storage format
/// mapping is unavailable (for example XR10, 2-plane YCbCr, or block-compressed formats).
pub fn storage_format_from_mtl_pixel_format_checked(
    mtl_pixel_format: u32,
    shader_name: &str,
) -> Result<StorageFormat, AirError> {
    storage_format_from_mtl_pixel_format(mtl_pixel_format).ok_or_else(|| {
        let class = classify_metal_pixel_format(mtl_pixel_format);
        Air2Refusal::new(
            RefusalReason::UnsupportedPixelFormat,
            shader_name,
            format!(
                "MTLPixelFormat {mtl_pixel_format} ({class:?}) has no direct WGSL storage texture format"
            ),
        )
        .with_capability("wgsl.storage_texture_format")
        .into_error()
    })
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
    if lowered.uses_ray_query {
        return Err(Air2Refusal::new(
            RefusalReason::UnsupportedRayTracing,
            &lowered.entry_point,
            "WGSL backend does not support ray queries; target Vulkan SPIR-V 1.4 instead",
        )
        .into_error());
    }
    let mut wgsl = naga::back::wgsl::write_string(
        &lowered.module,
        &lowered.module_info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|e| AirError::Backend(format!("wgsl emit failed: {e}")))?;

    if lowered.uses_subgroup_matrix {
        wgsl = rewrite_coop_to_dawn_subgroup_matrix(&wgsl);
    }

    // Naga's identifier namer appends a trailing `_` to any identifier ending
    // in a digit (e.g. `vv_Addfloat32` -> `vv_Addfloat32_`). Restore the exact
    // requested entry point name when safe so WebGPU callers passing the Metal
    // kernel name to `createComputePipeline` match directly.
    wgsl = restore_numeric_entry_point_name(&wgsl, &lowered.entry_point);

    // Metal allows texture sampling and implicit derivatives inside non-uniform
    // control flow (for example CoreAnimation 3D color-cube LUT branches), while
    // WebGPU WGSL rejects them under default uniformity analysis unless disabled.
    if lowered.stage == ShaderStageKind::Fragment
        && !wgsl.starts_with("diagnostic(off, derivative_uniformity);")
        && !wgsl.contains("\ndiagnostic(off, derivative_uniformity);")
    {
        wgsl = format!("diagnostic(off, derivative_uniformity);\n{wgsl}");
    }

    // Naga 31.0 WGSL writer does not yet emit `enable subgroups;` automatically even when
    // subgroup builtins or collective/shuffle calls are emitted. Prepend the W3C WGSL
    // enable directive cleanly whenever the lowered module uses subgroup operations.
    if lowered.uses_subgroups
        && !wgsl.starts_with("enable subgroups;")
        && !wgsl.contains("\nenable subgroups;")
    {
        wgsl = format!("enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n{wgsl}");
    }
    let uses_immediates = lowered.immediate_buffer.is_some()
        || lowered
            .module
            .global_variables
            .iter()
            .any(|(_, gv)| gv.space == naga::AddressSpace::Immediate);
    if uses_immediates
        && !wgsl.starts_with("requires immediate_address_space;")
        && !wgsl.contains("\nrequires immediate_address_space;")
    {
        wgsl = format!("requires immediate_address_space;\n{wgsl}");
    }
    Ok(wgsl)
}

fn is_wgsl_reserved_numeric_ident(s: &str) -> bool {
    matches!(
        s,
        "f16"
            | "f32"
            | "i32"
            | "u32"
            | "vec2"
            | "vec3"
            | "vec4"
            | "vec2f"
            | "vec3f"
            | "vec4f"
            | "vec2i"
            | "vec3i"
            | "vec4i"
            | "vec2u"
            | "vec3u"
            | "vec4u"
            | "vec2h"
            | "vec3h"
            | "vec4h"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
    )
}

fn restore_numeric_entry_point_name(wgsl: &str, expected: &str) -> String {
    if !expected.ends_with(|c: char| c.is_ascii_digit())
        || is_wgsl_reserved_numeric_ident(expected)
        || expected.contains("__")
    {
        return wgsl.to_string();
    }
    let mangled = format!("\nfn {expected}_(");
    let clean = format!("\nfn {expected}(");
    if wgsl.contains(&mangled) {
        wgsl.replacen(&mangled, &clean, 1)
    } else {
        wgsl.to_string()
    }
}

fn extract_wgsl_entry_point(wgsl: &str) -> Option<String> {
    let stage_pos = ["@compute", "@vertex", "@fragment"]
        .into_iter()
        .filter_map(|attr| wgsl.find(attr))
        .min()?;
    let after = &wgsl[stage_pos..];
    let fn_pos = after.find("\nfn ")?;
    let name_start = &after[fn_pos + 4..];
    let lp = name_start.find('(')?;
    let name = name_start[..lp].trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

/// Translate Naga's `wgpu_cooperative_matrix` WGSL output into Chrome/Dawn's
/// `chromium_experimental_subgroup_matrix` WGSL syntax.
fn rewrite_coop_to_dawn_subgroup_matrix(src: &str) -> String {
    // 1. Replace extension directive and matrix type spellings.
    let s = src
        .replace(
            "enable wgpu_cooperative_matrix;",
            "enable chromium_experimental_subgroup_matrix;",
        )
        .replace("coop_mat8x8<f32,A>", "subgroup_matrix_left<f32, 8, 8>")
        .replace("coop_mat8x8<f32,B>", "subgroup_matrix_right<f32, 8, 8>")
        .replace("coop_mat8x8<f32,C>", "subgroup_matrix_result<f32, 8, 8>")
        .replace("coop_mat8x8<f16,A>", "subgroup_matrix_left<f16, 8, 8>")
        .replace("coop_mat8x8<f16,B>", "subgroup_matrix_right<f16, 8, 8>")
        .replace("coop_mat8x8<f16,C>", "subgroup_matrix_result<f16, 8, 8>")
        .replace("coopMultiplyAdd(", "subgroupMatrixMultiplyAccumulate(");

    // 2. Rewrite `coopLoad[T]<TYPE>(ptr, stride)` and `coopStore[T](mat, ptr, stride)`
    // into Dawn's `(ptr_base, offset, col_major, stride)` / `(ptr_base, offset, mat, col_major, stride)`.
    // Track any temporary pointer bindings `let _eN = (&arr[off]);` emitted by Naga.
    let mut ptr_aliases: std::collections::HashMap<String, (String, String)> =
        std::collections::HashMap::new();
    let mut out_lines: Vec<String> = Vec::with_capacity(s.lines().count());

    for line in s.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("let ") {
            if let Some((lhs, rhs)) = rest.split_once(" = ") {
                let rhs_clean = rhs.trim_end_matches(';').trim();
                if let Some((arr, off)) = parse_indexed_addr(rhs_clean) {
                    ptr_aliases.insert(lhs.trim().to_string(), (arr, off));
                }
            }
        }
        let rewritten = rewrite_coop_mem_line(line, &ptr_aliases);
        out_lines.push(rewritten);
    }

    let mut joined = out_lines.join("\n");
    if src.ends_with('\n') {
        joined.push('\n');
    }
    if !joined.starts_with("enable chromium_experimental_subgroup_matrix;")
        && !joined.contains("\nenable chromium_experimental_subgroup_matrix;")
    {
        joined = format!("enable chromium_experimental_subgroup_matrix;\n{joined}");
    }
    joined
}

fn find_matching_paren(s: &str) -> Option<usize> {
    let mut depth = 1i32;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_indexed_addr(expr: &str) -> Option<(String, String)> {
    let mut inner = expr.trim();
    while inner.starts_with('(') && inner.ends_with(')') {
        inner = inner[1..inner.len() - 1].trim();
    }
    let body = inner.strip_prefix('&')?.trim();
    let lbr = body.find('[')?;
    if !body.ends_with(']') {
        return None;
    }
    let arr = body[..lbr].trim();
    let off = body[lbr + 1..body.len() - 1].trim();
    if arr.is_empty() || off.is_empty() {
        return None;
    }
    Some((arr.to_string(), off.to_string()))
}

fn split_top_level_args(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth_paren = 0i32;
    let mut depth_angle = 0i32;
    let mut depth_bracket = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren -= 1,
            '<' => depth_angle += 1,
            '>' => depth_angle -= 1,
            '[' => depth_bracket += 1,
            ']' => depth_bracket -= 1,
            ',' if depth_paren == 0 && depth_angle == 0 && depth_bracket == 0 => {
                parts.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim().to_string());
    parts
}

fn resolve_ptr_base_and_offset(
    ptr_arg: &str,
    aliases: &std::collections::HashMap<String, (String, String)>,
) -> (String, String) {
    let clean = ptr_arg.trim();
    if let Some((arr, off)) = parse_indexed_addr(clean) {
        return (format!("&{arr}"), off);
    }
    if let Some((arr, off)) = aliases.get(clean) {
        return (format!("&{arr}"), off.clone());
    }
    (clean.to_string(), "0u".to_string())
}

fn rewrite_coop_mem_line(
    line: &str,
    aliases: &std::collections::HashMap<String, (String, String)>,
) -> String {
    let mut cur = line.to_string();
    loop {
        let mut changed = false;

        // Handle all `coopLoadT<...>(ptr, stride)` and `coopLoad<...>(ptr, stride)` on the line.
        for (needle, col_major) in [("coopLoadT<", "false"), ("coopLoad<", "true")] {
            if let Some(pos) = cur.find(needle) {
                let after_tag = &cur[pos + needle.len()..];
                let mut depth = 1i32;
                let mut end_angle = None;
                for (i, ch) in after_tag.char_indices() {
                    match ch {
                        '<' => depth += 1,
                        '>' => {
                            depth -= 1;
                            if depth == 0 {
                                end_angle = Some(i);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(ea) = end_angle {
                    let mat_ty = &after_tag[..ea];
                    let after_ty = &after_tag[ea + 1..];
                    if let Some(after_lp) = after_ty.strip_prefix('(') {
                        if let Some(rp) = find_matching_paren(after_lp) {
                            let args_str = &after_lp[..rp];
                            let tail = &after_lp[rp + 1..];
                            let args = split_top_level_args(args_str);
                            if args.len() == 2 {
                                let (base, off) = resolve_ptr_base_and_offset(&args[0], aliases);
                                let stride = &args[1];
                                cur = format!(
                                    "{}subgroupMatrixLoad<{mat_ty}>({base}, {off}, {col_major}, {stride}){tail}",
                                    &cur[..pos]
                                );
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if changed {
            continue;
        }

        // Handle all `coopStoreT(mat, ptr, stride)` and `coopStore(mat, ptr, stride)` on the line.
        for (needle, col_major) in [("coopStoreT(", "false"), ("coopStore(", "true")] {
            if let Some(pos) = cur.find(needle) {
                let after_lp = &cur[pos + needle.len()..];
                if let Some(rp) = find_matching_paren(after_lp) {
                    let args_str = &after_lp[..rp];
                    let tail = &after_lp[rp + 1..];
                    let args = split_top_level_args(args_str);
                    if args.len() == 3 {
                        let mat = &args[0];
                        let (base, off) = resolve_ptr_base_and_offset(&args[1], aliases);
                        let stride = &args[2];
                        cur = format!(
                            "{}subgroupMatrixStore({base}, {off}, {mat}, {col_major}, {stride}){tail}",
                            &cur[..pos]
                        );
                        changed = true;
                        break;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    cur
}

/// Emit validated Vulkan 1.3 SPIR-V words from a lowered Naga compute, vertex, or fragment shader
/// (available with feature `spv`).
///
/// `WriterFlags::ADJUST_COORDINATE_SPACE` is intentionally disabled so Metal / WebGPU Y-up `[0, 1]`
/// NDC coordinates remain untouched and Vulkan render passes handle Y-up via negative viewport height.
/// `force_loop_bounding` is disabled because WebGPU's 64-bit loop-fuel counter is not a GPU
/// watchdog on Vulkan and adds register pressure and branches across every loop.
/// `emit_int_div_checks` is disabled to avoid extra guard selects on active lanes: integer
/// division/modulo by zero or signed `INT_MIN / -1` overflow yields an unspecified result in MSL
/// and is undefined behavior in Vulkan SPIR-V, while predicated inactive lanes are explicitly
/// guarded during lowering.
#[cfg(any(feature = "spv", test))]
pub fn to_spirv(lowered: &LoweredKernel) -> Result<Vec<u32>, AirError> {
    let naga_stage = graphics::to_naga_stage(lowered.stage);
    let constants = naga::back::PipelineConstants::default();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &lowered.module,
        &lowered.module_info,
        Some((naga_stage, &lowered.entry_point)),
        &constants,
    )
    .map_err(|e| AirError::Backend(format!("spirv override processing failed: {e}")))?;

    let mut spv_opts = naga::back::spv::Options {
        lang_version: if lowered.uses_ray_query {
            (1, 4)
        } else {
            (1, 5)
        },
        bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        ray_query_initialization_tracking: true,
        trace_ray_argument_validation: true,
        use_storage_input_output_16: false,
        emit_int_div_checks: false,
        ..Default::default()
    };
    let has_tg_dyn_slot = module.global_variables.iter().any(|(_, gv)| {
        gv.space == naga::AddressSpace::WorkGroup
            && gv
                .name
                .as_deref()
                .is_some_and(|n| n.starts_with("tg_dyn_slot_"))
    });
    spv_opts
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    if has_tg_dyn_slot {
        // Guarantee canonical `OpName %var "tg_dyn_slot_<slot>"` emission for dynamic
        // threadgroup arrays even if Naga's default WriterFlags ever drops DEBUG.
        spv_opts.flags.insert(naga::back::spv::WriterFlags::DEBUG);
    }

    let pipe_opts = naga::back::spv::PipelineOptions {
        shader_stage: naga_stage,
        entry_point: lowered.entry_point.clone(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts))
        .map_err(|e| AirError::Backend(format!("spirv emit failed: {e}")))?;
    let words = spv_patch::strip_non_explicit_array_strides(&words)?;
    let patch_info = spv_patch::GraphicsPatchInfo {
        fragment_bind_group: lowered.graphics.bind_group,
        color_input_mask: lowered.graphics.color_input_mask(),
        uses_layer: lowered.graphics.uses_layer,
        writes_stencil: lowered.graphics.writes_stencil,
    };
    let words = spv_patch::patch_graphics_spirv(&words, &patch_info)?;
    let words = spv_patch::patch_storage_image_unknown_format_for_target(
        &words,
        lowered.allow_storage_image_read_without_format,
    )?;
    let words = spv_patch::strip_unused_16bit_storage_caps(&words)?;
    spv_patch::patch_logical_not_equal(&words)
}

/// Emit validated Vulkan 1.3 SPIR-V words, rewriting compute `OpExecutionMode LocalSize`
/// into `OpExecutionModeId LocalSizeId` with `SpecId(base..=base+2)` when
/// `local_size_spec_id_base != 0`.
#[cfg(any(feature = "spv", test))]
pub fn to_spirv_with_local_size_id(
    lowered: &LoweredKernel,
    local_size_spec_id_base: u32,
) -> Result<Vec<u32>, AirError> {
    let words = to_spirv(lowered)?;
    if lowered.stage == ShaderStageKind::Compute && local_size_spec_id_base != 0 {
        spv_patch::patch_local_size_id(&words, local_size_spec_id_base)
    } else {
        Ok(words)
    }
}

/// Decode raw LLVM AIR bitcode (or `0x0B17C0DE` wrapper) and lower a named compute,
/// vertex, or fragment shader into a validated `LoweredKernel`.
pub fn compile_air_bitcode(
    bitcode: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    compile_air_bitcode_with_stage(bitcode, kernel_name, None, options)
}

/// Decode raw LLVM AIR bitcode and lower a named shader with an optional stage hint.
pub fn compile_air_bitcode_with_stage(
    bitcode: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    let raw = air2_core::metallib::unwrap_bitcode_slice(bitcode)?;
    let air = air2_core::bitcode::parse_bitcode(raw)?;
    lower_shader(&air, shader_name, stage_hint, options)
}

fn wgsl_compile_options(options: &CompileOptions) -> CompileOptions {
    let mut wgsl_opts = options.clone();
    wgsl_opts.local_size_spec_id_base = 0;
    wgsl_opts.has_int64 = false;
    wgsl_opts.has_float16 = false;
    wgsl_opts.has_storage_16bit = false;
    wgsl_opts.has_subgroup_extended_types = false;
    wgsl_opts.allow_vertex_stores = false;
    wgsl_opts
}

/// Compile raw Apple AIR bitcode directly to validated WebGPU WGSL.
pub fn compile_bitcode_kernel_to_wgsl(
    bitcode: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let wgsl_opts = wgsl_compile_options(options);
    let lowered = compile_air_bitcode(bitcode, kernel_name, &wgsl_opts)?;
    lowered_to_compiled_wgsl(lowered)
}

fn lowered_to_compiled_wgsl(lowered: LoweredKernel) -> Result<CompiledWgsl, AirError> {
    let wgsl = to_wgsl(&lowered)?;
    let entry_point = extract_wgsl_entry_point(&wgsl).unwrap_or(lowered.entry_point);
    Ok(CompiledWgsl {
        entry_point,
        stage: lowered.stage,
        workgroup_size: lowered.workgroup_size,
        bindings: lowered.bindings,
        tg_slots: lowered.tg_slots,
        immediate_buffer: lowered.immediate_buffer,
        graphics: lowered.graphics,
        function_constants: lowered.function_constants,
        uses_subgroups: lowered.uses_subgroups,
        uses_subgroup_matrix: lowered.uses_subgroup_matrix,
        uses_ray_query: lowered.uses_ray_query,
        matrix_tier: lowered.matrix_tier,
        wgsl,
    })
}

/// Parse an Apple `.metallib` container (or raw AIR bitcode), locate the named
/// shader (compute, vertex, or fragment), lower via `air2naga`, and validate with `naga::valid::Validator`.
pub fn compile_metallib_kernel_to_naga(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    compile_metallib_shader_to_naga(data, kernel_name, None, options)
}

/// Parse an Apple `.metallib` container (or raw AIR bitcode) and lower a named shader
/// with an optional stage filter (`Compute`, `Vertex`, or `Fragment`).
pub fn compile_metallib_shader_to_naga(
    data: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    if let Ok(raw) = air2_core::metallib::unwrap_bitcode_slice(data) {
        return compile_air_bitcode_with_stage(raw, shader_name, stage_hint, options);
    }
    let archive = MetallibArchive::parse(data)?;
    let found = if let Some(stage) = stage_hint {
        let ftype = stage.to_fn_type();
        archive.find_by_type(shader_name, ftype)
    } else {
        archive
            .functions
            .iter()
            .copied()
            .find(|f| f.name == shader_name && f.fn_type == METALLIB_FN_COMPUTE)
            .or_else(|| archive.find_function(shader_name))
    };
    if let Some(mf) = found {
        let hint = stage_hint.or_else(|| ShaderStageKind::from_fn_type(mf.fn_type));
        let raw = air2_core::metallib::unwrap_bitcode_slice(mf.bitcode)?;
        let mut air = air2_core::bitcode::parse_bitcode(raw)?;
        air2_core::link::link_visible_functions(&mut air, &archive)?;
        return lower_shader(&air, shader_name, hint, options);
    }
    Err(AirError::Metallib(format!(
        "shader '{shader_name}' not found in metallib"
    )))
}

/// End-to-end convenience entry point: Apple `.metallib` (or raw AIR) to validated WebGPU WGSL.
pub fn compile_metallib_kernel_to_wgsl(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let wgsl_opts = wgsl_compile_options(options);
    let lowered = compile_metallib_kernel_to_naga(data, kernel_name, &wgsl_opts)?;
    lowered_to_compiled_wgsl(lowered)
}

/// End-to-end convenience entry point for any stage (Vertex, Fragment, Compute) to WGSL.
pub fn compile_metallib_shader_to_wgsl(
    data: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let wgsl_opts = wgsl_compile_options(options);
    let lowered = compile_metallib_shader_to_naga(data, shader_name, stage_hint, &wgsl_opts)?;
    lowered_to_compiled_wgsl(lowered)
}

/// Compile raw Apple AIR bitcode directly to validated Vulkan 1.3 SPIR-V via `air2-naga`.
#[cfg(any(feature = "spv", test))]
pub fn compile_bitcode_shader_to_spirv(
    bitcode: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<CompiledSpirv, AirError> {
    let mut spv_opts = options.clone();
    spv_opts.allow_non_wgsl_builtins = true;
    let lowered = compile_air_bitcode_with_stage(bitcode, shader_name, stage_hint, &spv_opts)?;
    lowered_to_compiled_spirv(lowered, spv_opts.local_size_spec_id_base)
}

/// Compile an Apple `.metallib` (or raw AIR bitcode) shader directly to validated Vulkan 1.3 SPIR-V.
#[cfg(any(feature = "spv", test))]
pub fn compile_metallib_shader_to_spirv(
    data: &[u8],
    shader_name: &str,
    stage_hint: Option<ShaderStageKind>,
    options: &CompileOptions,
) -> Result<CompiledSpirv, AirError> {
    let mut spv_opts = options.clone();
    spv_opts.allow_non_wgsl_builtins = true;
    let lowered = compile_metallib_shader_to_naga(data, shader_name, stage_hint, &spv_opts)?;
    lowered_to_compiled_spirv(lowered, spv_opts.local_size_spec_id_base)
}

#[cfg(any(feature = "spv", test))]
fn lowered_to_compiled_spirv(
    lowered: LoweredKernel,
    local_size_spec_id_base: u32,
) -> Result<CompiledSpirv, AirError> {
    let words = to_spirv_with_local_size_id(&lowered, local_size_spec_id_base)?;
    let workgroup_size =
        if lowered.stage == ShaderStageKind::Compute && local_size_spec_id_base != 0 {
            [0, 0, 0]
        } else {
            lowered.workgroup_size
        };
    Ok(CompiledSpirv {
        entry_point: lowered.entry_point,
        stage: lowered.stage,
        workgroup_size,
        bindings: lowered.bindings,
        tg_slots: lowered.tg_slots,
        immediate_buffer: lowered.immediate_buffer,
        graphics: lowered.graphics,
        function_constants: lowered.function_constants,
        uses_subgroups: lowered.uses_subgroups,
        uses_ray_query: lowered.uses_ray_query,
        words,
    })
}

/// Hub-and-spoke [`Backend`] implementation emitting validated Vulkan 1.3 SPIR-V via `air2-naga`.
#[cfg(any(feature = "spv", test))]
#[derive(Debug, Clone, Default)]
pub struct NagaSpirvBackend {
    pub default_options: CompileOptions,
}

#[cfg(any(feature = "spv", test))]
impl Backend for NagaSpirvBackend {
    fn name(&self) -> &str {
        "air2-naga-spirv"
    }

    fn target_format(&self) -> u32 {
        TARGET_SPIRV
    }

    fn compile_air(
        &self,
        air: &[u8],
        input_format: u32,
        kernel_name: &str,
        caps: &TargetCaps,
    ) -> Result<CompiledOutput, AirError> {
        let mut opts = self.default_options.clone();
        opts.apply_spirv_target_caps(caps);
        if opts.local_size_spec_id_base == 0 {
            opts.local_size_spec_id_base = caps.effective_local_size_spec_id_base();
        }
        if self.default_options.max_immediate_bytes > 0 {
            opts.max_immediate_bytes = self.default_options.max_immediate_bytes;
        }
        let compiled = match input_format {
            INPUT_AIR_BITCODE => compile_bitcode_shader_to_spirv(air, kernel_name, None, &opts)?,
            INPUT_METALLIB => compile_metallib_shader_to_spirv(air, kernel_name, None, &opts)?,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2-naga-spirv backend expects AIR or metallib input, got 0x{other:x}"
                )));
            }
        };
        let binding_mask = compiled.binding_mask();
        let readonly_mask = compiled.readonly_mask();
        Ok(CompiledOutput {
            bytes: compiled.to_bytes(),
            target_format: TARGET_SPIRV,
            binding_mask,
            readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: compiled.entry_point,
        })
    }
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
            opts.max_workgroup_memory = caps.max_workgroup_memory;
            opts.dynamic_threadgroup_bytes = opts
                .dynamic_threadgroup_bytes
                .min(caps.max_workgroup_memory);
        }
        if opts.matrix_tier == SubgroupMatrixTier::Auto {
            opts.matrix_tier = caps.wgsl_matrix_tier.resolve(caps);
        }
        if opts.max_immediate_bytes == 0 && caps.max_immediate_bytes > 0 {
            opts.max_immediate_bytes = caps.max_immediate_bytes;
        }
        opts.allow_stencil_export = caps.has_stencil_export;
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
