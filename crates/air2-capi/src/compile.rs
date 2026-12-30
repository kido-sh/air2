// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend routing, telemetry, pluggable C frontend adapter, and target compilation dispatch.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use air2_cache::{hash_input_bytes, CacheKeyInput, CompileCacheOptions, DiskCache, InputDigest};
use air2_core::{
    detect_air_entry_stage, parse_air_entry, unwrap_bitcode_slice, Air2Refusal, AirError,
    AirPayload, Backend, CompiledOutput, Frontend, FunctionConstantValue, MetallibArchive,
    RefusalReason, ShaderArgKind, ShaderStageKind, TargetCaps, INPUT_AIR_BITCODE, INPUT_METALLIB,
    INPUT_MSL_SOURCE, TARGET_AIRN, TARGET_GLSL, TARGET_SPIRV, TARGET_SPIRV_BDA, TARGET_WGSL,
};
#[cfg(feature = "llvm")]
use air2_lower::LirTgSlot;
use air2_lower::{AirLowerOptions, PointerModel};
use air2_naga::opt::OptPasses;
use air2_naga::CompileOptions;

use crate::abi::{
    c_buf_to_string, default_compute_graphics_info, graphics_info_from_reflection,
    graphics_info_from_spirv_bda, tg_slot_info_from_lir, Air2FreeAirFn, Air2LowerToAirFn,
    Air2Status, ResultReflectionMeta, DEF_WG_SIZE, ERR_BUF_CAP, TARGET_BIT_AIRN, TARGET_BIT_GLSL,
    TARGET_BIT_SPIRV, TARGET_BIT_SPIRV_BDA, TARGET_BIT_WGSL,
};
use crate::cache;
use crate::msl;

pub(crate) struct CFrontendAdapter {
    pub(crate) name: String,
    pub(crate) input_format: u32,
    pub(crate) lower_to_air: Air2LowerToAirFn,
    pub(crate) free_air: Option<Air2FreeAirFn>,
    pub(crate) user_ctx: usize,
}

// SAFETY: Callers registering a C frontend on a shared air2_context_t are responsible
// for callback thread-safety, matching standard C plugin handle contracts.
unsafe impl Send for CFrontendAdapter {}
unsafe impl Sync for CFrontendAdapter {}

struct ForeignAirGuard {
    free_air: Option<Air2FreeAirFn>,
    user_ctx: *mut c_void,
    ptr: *mut u8,
    len: usize,
}

impl Drop for ForeignAirGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(free_fn) = self.free_air {
                // SAFETY: releases the buffer returned by `lower_to_air` using the
                // frontend's paired `free_air` callback even on error or unwind.
                unsafe { free_fn(self.user_ctx, self.ptr, self.len) };
            }
            self.ptr = ptr::null_mut();
        }
    }
}

impl Frontend for CFrontendAdapter {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_format(&self) -> u32 {
        self.input_format
    }

    fn lower_to_air(&self, input: &[u8], kernel_name: Option<&str>) -> Result<AirPayload, AirError> {
        let c_kname = match kernel_name {
            Some(k) => Some(
                CString::new(k)
                    .map_err(|_| AirError::InvalidInput("kernel name contains NUL".to_string()))?,
            ),
            None => None,
        };
        let mut out_ptr: *mut u8 = ptr::null_mut();
        let mut out_len: usize = 0;
        let mut out_fmt: u32 = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];

        // SAFETY: all pointers are valid for the duration of the C callback invocation.
        let status = unsafe {
            (self.lower_to_air)(
                self.user_ctx as *mut c_void,
                input.as_ptr(),
                input.len(),
                c_kname.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                &mut out_ptr,
                &mut out_len,
                &mut out_fmt,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        let _guard = ForeignAirGuard {
            free_air: self.free_air,
            user_ctx: self.user_ctx as *mut c_void,
            ptr: out_ptr,
            len: out_len,
        };

        if status != Air2Status::Ok {
            let msg = c_buf_to_string(&err_buf);
            let detail = if msg.is_empty() {
                format!("frontend '{}' failed with status {:?}", self.name, status)
            } else {
                msg
            };
            return Err(AirError::Backend(detail));
        }
        if out_ptr.is_null() || out_len == 0 {
            return Err(AirError::Backend(format!(
                "frontend '{}' returned empty AIR buffer",
                self.name
            )));
        }
        if out_fmt != INPUT_METALLIB && out_fmt != INPUT_AIR_BITCODE {
            return Err(AirError::Backend(format!(
                "frontend '{}' returned invalid AIR format 0x{:x}",
                self.name, out_fmt
            )));
        }

        // SAFETY: `lower_to_air` returned Ok with a valid buffer of `out_len` bytes,
        // and `_guard` frees it immediately after copying into owned Rust storage.
        let data = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();
        Ok(AirPayload {
            data,
            format: out_fmt,
        })
    }
}

pub(crate) fn detect_shader_stage(
    input: &[u8],
    is_metallib: bool,
    name: &str,
) -> Option<ShaderStageKind> {
    if is_metallib {
        let archive = MetallibArchive::parse(input).ok()?;
        let mf = archive
            .find_compute(name)
            .or_else(|| archive.find_function(name))?;
        ShaderStageKind::from_fn_type(mf.fn_type)
    } else {
        let raw = unwrap_bitcode_slice(input).ok()?;
        let air = air2_core::bitcode::parse_bitcode(raw).ok()?;
        detect_air_entry_stage(&air, name)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct ComputeRoutingHints {
    pub(crate) uses_texture_or_sampler: bool,
    pub(crate) uses_ray_query: bool,
    pub(crate) uses_visible_functions: bool,
    pub(crate) uses_simdgroup_matrix: bool,
    pub(crate) uses_subgroup_ops: bool,
}

pub(crate) fn inspect_compute_routing(
    input: &[u8],
    is_metallib: bool,
    name: &str,
) -> Result<ComputeRoutingHints, AirError> {
    let mut hints = ComputeRoutingHints::default();
    let bc = if is_metallib {
        let Ok(archive) = MetallibArchive::parse(input) else {
            return Ok(hints);
        };
        let Some(mf) = archive
            .find_compute(name)
            .or_else(|| archive.find_function(name))
        else {
            return Ok(hints);
        };
        mf.bitcode
    } else {
        input
    };
    let Ok(raw) = unwrap_bitcode_slice(bc) else {
        return Ok(hints);
    };
    let Ok(air) = air2_core::bitcode::parse_bitcode(raw) else {
        return Ok(hints);
    };
    match parse_air_entry(&air, name, Some(ShaderStageKind::Compute)) {
        Ok(entry) => {
            hints.uses_texture_or_sampler = entry
                .args
                .iter()
                .any(|a| matches!(a, ShaderArgKind::Texture(_) | ShaderArgKind::Sampler(_)));
            hints.uses_ray_query = entry
                .args
                .iter()
                .any(|a| matches!(a, ShaderArgKind::AccelerationStructure(_)));
            let ref_arg_ids = air.functions.get(entry.fn_idx).map(|f| {
                let arg_base = f.arg_value_base;
                let arg_end = arg_base + f.param_tys.len();
                let mut refs = std::collections::BTreeSet::new();
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        inst.for_each_operand(&mut |v| {
                            if v >= arg_base && v < arg_end {
                                refs.insert(v - arg_base);
                            }
                        });
                    }
                }
                refs
            });
            hints.uses_subgroup_ops = entry.args.iter().enumerate().any(|(i, a)| {
                matches!(a, ShaderArgKind::Builtin(b) if b.is_subgroup())
                    && ref_arg_ids.as_ref().is_none_or(|refs| refs.contains(&i))
            });
        }
        Err(err) if err.is_refusal() => return Err(err),
        Err(_) => {}
    }
    if !air2_core::parse_visible_function_refs_for_entry(&air, Some(name)).is_empty() {
        hints.uses_visible_functions = true;
    }
    for f in &air.functions {
        if f.name.starts_with("air.simdgroup_matrix_") {
            hints.uses_simdgroup_matrix = true;
        } else if f.name.starts_with("air.simd_") || f.name.starts_with("air.quad_") {
            hints.uses_subgroup_ops = true;
        } else if f.name == "air.intersect"
            || f.name.starts_with("air.intersect.")
            || f.name.contains("_intersection_query")
        {
            hints.uses_ray_query = true;
        }
    }
    Ok(hints)
}

/// Deterministic SPIR-V backend routing decision for a single shader compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpirvBackendChoice {
    /// Shader requires `air2-naga` (graphics, textures/samplers, ray queries, visible functions).
    NagaRequired,
    /// Compute shader tries `air2-naga` first for PushConstant immediate promotion, falling
    /// back to `air2-llvm` if no immediate buffer is promoted or lowering fails.
    NagaImmediatePreferred,
    /// Compute shader routes directly to `air2-llvm` (simdgroup matrix, non-32-lane/no-Int64
    /// subgroup ops, or immediate promotion disabled).
    LlvmDirect,
    /// Build has no `llvm` feature enabled; compute shader routes unconditionally to `air2-naga`.
    NagaOnlyNoLlvm,
}

/// Reason a speculative `NagaImmediatePreferred` attempt fell back to `air2-llvm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingFallbackReason {
    None,
    NagaImmediateNotPromoted,
    NagaImmediateError,
}

/// Snapshot of process-wide SPIR-V backend routing and fallback counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutingTelemetrySnapshot {
    pub naga_required: u64,
    pub naga_immediate_used: u64,
    pub naga_immediate_fallback_not_promoted: u64,
    pub naga_immediate_fallback_error: u64,
    pub llvm_direct: u64,
    pub naga_only: u64,
}

struct RoutingTelemetryCounters {
    naga_required: AtomicU64,
    naga_immediate_used: AtomicU64,
    naga_immediate_fallback_not_promoted: AtomicU64,
    naga_immediate_fallback_error: AtomicU64,
    llvm_direct: AtomicU64,
    naga_only: AtomicU64,
}

static ROUTING_TELEMETRY: RoutingTelemetryCounters = RoutingTelemetryCounters {
    naga_required: AtomicU64::new(0),
    naga_immediate_used: AtomicU64::new(0),
    naga_immediate_fallback_not_promoted: AtomicU64::new(0),
    naga_immediate_fallback_error: AtomicU64::new(0),
    llvm_direct: AtomicU64::new(0),
    naga_only: AtomicU64::new(0),
};

/// Read the current process-wide SPIR-V backend routing telemetry counters.
pub fn routing_telemetry_snapshot() -> RoutingTelemetrySnapshot {
    RoutingTelemetrySnapshot {
        naga_required: ROUTING_TELEMETRY.naga_required.load(Ordering::Relaxed),
        naga_immediate_used: ROUTING_TELEMETRY
            .naga_immediate_used
            .load(Ordering::Relaxed),
        naga_immediate_fallback_not_promoted: ROUTING_TELEMETRY
            .naga_immediate_fallback_not_promoted
            .load(Ordering::Relaxed),
        naga_immediate_fallback_error: ROUTING_TELEMETRY
            .naga_immediate_fallback_error
            .load(Ordering::Relaxed),
        llvm_direct: ROUTING_TELEMETRY.llvm_direct.load(Ordering::Relaxed),
        naga_only: ROUTING_TELEMETRY.naga_only.load(Ordering::Relaxed),
    }
}

fn trace_routing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AIR2_TRACE_ROUTING")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
    })
}

pub(crate) fn choose_spirv_backend(
    stage: Option<ShaderStageKind>,
    hints: ComputeRoutingHints,
    caps: &TargetCaps,
    has_llvm: bool,
) -> SpirvBackendChoice {
    let route_to_naga = matches!(
        stage,
        Some(ShaderStageKind::Vertex | ShaderStageKind::Fragment)
    ) || hints.uses_texture_or_sampler
        || hints.uses_ray_query
        || hints.uses_visible_functions;
    if route_to_naga {
        return SpirvBackendChoice::NagaRequired;
    }
    if !has_llvm {
        return SpirvBackendChoice::NagaOnlyNoLlvm;
    }
    let prefer_llvm_compute = stage == Some(ShaderStageKind::Compute)
        && (hints.uses_simdgroup_matrix
            || (hints.uses_subgroup_ops
                && (caps.subgroup_size != 32 || !caps.has_int64 || caps.subgroup_ops == 0)));
    if caps.max_immediate_bytes > 0 && !prefer_llvm_compute {
        SpirvBackendChoice::NagaImmediatePreferred
    } else {
        SpirvBackendChoice::LlvmDirect
    }
}

/// Encode Naga optimizer pass flags into the canonical 4-bit cache key bitmask.
pub fn opt_passes_to_bits(p: OptPasses) -> u32 {
    u32::from(p.cfg)
        | (u32::from(p.algebra) << 1)
        | (u32::from(p.local_fwd) << 2)
        | (u32::from(p.dce) << 3)
}

/// Resolve active Naga optimizer passes once (honoring `AIR2_OPT_PASSES`) and return
/// both the concrete [`OptPasses`] struct and its canonical 4-bit mask.
pub fn resolve_runtime_opt_passes() -> (OptPasses, u32) {
    let p = OptPasses::resolve(None);
    (p, opt_passes_to_bits(p))
}

pub(crate) fn spirv_compile_options_from_caps(
    stage: Option<ShaderStageKind>,
    caps: &TargetCaps,
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
    opt_passes: OptPasses,
) -> CompileOptions {
    let matrix_tier = if caps.subgroup_size == 32 && caps.subgroup_ops != 0 {
        air2_core::SubgroupMatrixTier::Subgroups
    } else {
        air2_core::SubgroupMatrixTier::Baseline
    };
    let mut opts = CompileOptions {
        local_size_spec_id_base: if stage == Some(ShaderStageKind::Compute) || stage.is_none() {
            caps.effective_local_size_spec_id_base()
        } else {
            0
        },
        matrix_tier,
        function_constants: fc_map.clone(),
        opt_passes: Some(opt_passes),
        ..Default::default()
    };
    opts.apply_spirv_target_caps(caps);
    opts
}

pub(crate) fn compile_spirv_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
    opt_passes: OptPasses,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let stage = detect_shader_stage(input, is_metallib, kernel_name);
    let hints = if stage == Some(ShaderStageKind::Compute) || stage.is_none() {
        inspect_compute_routing(input, is_metallib, kernel_name)?
    } else {
        ComputeRoutingHints::default()
    };
    if hints.uses_ray_query && !caps.has_ray_query {
        return Err(Air2Refusal::new(
            RefusalReason::UnsupportedRayTracing,
            kernel_name,
            "shader uses raytracing queries but target caps.has_ray_query is false",
        )
        .into_error());
    }

    let choice = if !fc_map.is_empty() {
        SpirvBackendChoice::NagaRequired
    } else {
        choose_spirv_backend(stage, hints, caps, cfg!(feature = "llvm"))
    };
    let mut fallback_reason = RoutingFallbackReason::None;

    if matches!(
        choice,
        SpirvBackendChoice::NagaRequired
            | SpirvBackendChoice::NagaImmediatePreferred
            | SpirvBackendChoice::NagaOnlyNoLlvm
    ) {
        let opts = spirv_compile_options_from_caps(stage, caps, fc_map, opt_passes);
        let naga_res = if is_metallib {
            air2_naga::compile_metallib_shader_to_spirv(input, kernel_name, stage, &opts)
        } else {
            air2_naga::compile_bitcode_shader_to_spirv(input, kernel_name, stage, &opts)
        };
        match choice {
            SpirvBackendChoice::NagaRequired | SpirvBackendChoice::NagaOnlyNoLlvm => {
                if choice == SpirvBackendChoice::NagaRequired {
                    ROUTING_TELEMETRY
                        .naga_required
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    ROUTING_TELEMETRY.naga_only.fetch_add(1, Ordering::Relaxed);
                }
                if trace_routing_enabled() {
                    eprintln!(
                        "[air2-routing] shader={kernel_name} choice={choice:?} int64={} f16={} s16={}",
                        opts.has_int64, opts.has_float16, opts.has_storage_16bit
                    );
                }
                let compiled = naga_res?;
                let binding_mask = compiled.binding_mask();
                let readonly_mask = compiled.readonly_mask();
                let ginfo = graphics_info_from_reflection(
                    &compiled.graphics,
                    compiled.immediate_buffer,
                    &compiled.tg_slots,
                    compiled.uses_subgroups,
                    compiled.uses_ray_query,
                );
                let tg_slots = compiled.tg_slots.iter().map(tg_slot_info_from_lir).collect();
                return Ok((
                    CompiledOutput {
                        bytes: compiled.to_bytes(),
                        target_format: TARGET_SPIRV,
                        binding_mask,
                        readonly_mask,
                        workgroup_size: compiled.workgroup_size,
                        entry_point: compiled.entry_point,
                    },
                    ResultReflectionMeta {
                        info: ginfo,
                        tg_slots,
                    },
                ));
            }
            SpirvBackendChoice::NagaImmediatePreferred => match naga_res {
                Ok(compiled) if compiled.immediate_buffer.is_some() => {
                    ROUTING_TELEMETRY
                        .naga_immediate_used
                        .fetch_add(1, Ordering::Relaxed);
                    if trace_routing_enabled() {
                        eprintln!(
                            "[air2-routing] shader={kernel_name} choice=NagaImmediatePreferred promoted=true"
                        );
                    }
                    let binding_mask = compiled.binding_mask();
                    let readonly_mask = compiled.readonly_mask();
                    let ginfo = graphics_info_from_reflection(
                        &compiled.graphics,
                        compiled.immediate_buffer,
                        &compiled.tg_slots,
                        compiled.uses_subgroups,
                        compiled.uses_ray_query,
                    );
                    let tg_slots = compiled.tg_slots.iter().map(tg_slot_info_from_lir).collect();
                    return Ok((
                        CompiledOutput {
                            bytes: compiled.to_bytes(),
                            target_format: TARGET_SPIRV,
                            binding_mask,
                            readonly_mask,
                            workgroup_size: compiled.workgroup_size,
                            entry_point: compiled.entry_point,
                        },
                        ResultReflectionMeta {
                            info: ginfo,
                            tg_slots,
                        },
                    ));
                }
                Ok(_) => {
                    fallback_reason = RoutingFallbackReason::NagaImmediateNotPromoted;
                    ROUTING_TELEMETRY
                        .naga_immediate_fallback_not_promoted
                        .fetch_add(1, Ordering::Relaxed);
                    if trace_routing_enabled() {
                        eprintln!(
                            "[air2-routing] shader={kernel_name} fallback=Llvm reason={fallback_reason:?}"
                        );
                    }
                }
                Err(err) => {
                    if err.is_refusal() {
                        return Err(err);
                    }
                    fallback_reason = RoutingFallbackReason::NagaImmediateError;
                    ROUTING_TELEMETRY
                        .naga_immediate_fallback_error
                        .fetch_add(1, Ordering::Relaxed);
                    if trace_routing_enabled() {
                        eprintln!(
                            "[air2-routing] shader={kernel_name} fallback=Llvm reason={fallback_reason:?} err={err}"
                        );
                    }
                }
            },
            SpirvBackendChoice::LlvmDirect => unreachable!(),
        }
    }

    #[cfg(feature = "llvm")]
    {
        if fallback_reason == RoutingFallbackReason::None {
            ROUTING_TELEMETRY
                .llvm_direct
                .fetch_add(1, Ordering::Relaxed);
            if trace_routing_enabled() {
                eprintln!("[air2-routing] shader={kernel_name} choice=LlvmDirect");
            }
        }
        let compiled = if is_metallib {
            air2_llvm::compile_metallib_to_spirv(input, kernel_name, caps)?
        } else {
            air2_llvm::compile_bitcode_to_spirv(input, kernel_name, caps)?
        };
        let lir_tg_slots: Vec<LirTgSlot> = compiled
            .tg_slots
            .iter()
            .map(|s| LirTgSlot {
                slot: s.slot,
                elem_size: s.elem_size,
                elem_align: s.elem_align,
                alloc_bytes: s.alloc_bytes,
                atomic: s.atomic,
            })
            .collect();
        let ginfo = default_compute_graphics_info(&lir_tg_slots);
        let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
        Ok((
            CompiledOutput {
                bytes: compiled.to_bytes(),
                target_format: TARGET_SPIRV,
                binding_mask: compiled.binding_mask,
                readonly_mask: compiled.readonly_mask,
                workgroup_size: [0, 0, 0],
                entry_point: "main".to_string(),
            },
            ResultReflectionMeta {
                info: ginfo,
                tg_slots,
            },
        ))
    }
    #[cfg(not(feature = "llvm"))]
    {
        let _ = fallback_reason;
        unreachable!("NagaOnlyNoLlvm returns directly above when llvm feature is disabled")
    }
}

pub(crate) struct HybridSpirvBackend;

impl Backend for HybridSpirvBackend {
    fn name(&self) -> &str {
        "air2-hybrid-spirv"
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
        let is_metallib = match input_format {
            INPUT_METALLIB => true,
            INPUT_AIR_BITCODE => false,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2 SPIR-V backend expects AIR or metallib input, got 0x{other:x}"
                )));
            }
        };
        let empty = BTreeMap::new();
        let (opt_passes, _) = resolve_runtime_opt_passes();
        let (out, _) = compile_spirv_impl(air, is_metallib, kernel_name, caps, &empty, opt_passes)?;
        Ok(out)
    }
}

pub(crate) fn compile_wgsl_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
    opt_passes: OptPasses,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let stage = detect_shader_stage(input, is_metallib, kernel_name);
    let mut opts = CompileOptions {
        workgroup_size: wg,
        max_immediate_bytes: caps.max_immediate_bytes,
        matrix_tier: caps.wgsl_matrix_tier.resolve(caps),
        allow_stencil_export: false,
        allow_vertex_stores: false,
        function_constants: fc_map.clone(),
        opt_passes: Some(opt_passes),
        ..Default::default()
    };
    if caps.max_workgroup_memory > 0 {
        opts.max_workgroup_memory = caps.max_workgroup_memory;
        opts.dynamic_threadgroup_bytes = opts
            .dynamic_threadgroup_bytes
            .min(caps.max_workgroup_memory);
    }
    if !caps.quirk_flags.is_empty() {
        opts.apply_quirks(caps.quirk_flags);
    }
    opts.has_int64 = false;
    opts.has_float16 = false;
    opts.has_storage_16bit = false;
    opts.has_subgroup_extended_types = false;
    opts.allow_vertex_stores = false;
    let compiled = if is_metallib {
        air2_naga::compile_metallib_shader_to_wgsl(input, kernel_name, stage, &opts)?
    } else {
        air2_naga::compile_bitcode_kernel_to_wgsl(input, kernel_name, &opts)?
    };
    let binding_mask = compiled.binding_mask();
    let readonly_mask = compiled.readonly_mask();
    let ginfo = graphics_info_from_reflection(
        &compiled.graphics,
        compiled.immediate_buffer,
        &compiled.tg_slots,
        compiled.uses_subgroups,
        compiled.uses_ray_query,
    );
    let tg_slots = compiled.tg_slots.iter().map(tg_slot_info_from_lir).collect();
    Ok((
        CompiledOutput {
            bytes: compiled.wgsl.into_bytes(),
            target_format: TARGET_WGSL,
            binding_mask,
            readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: compiled.entry_point,
        },
        ResultReflectionMeta {
            info: ginfo,
            tg_slots,
        },
    ))
}

pub(crate) fn compile_airn_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let mut opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    opts.workgroup_size = wg;
    opts.function_constants = fc_map.clone();
    let compiled = if is_metallib {
        air2_nir::compile_metallib_to_airn_with_options(input, kernel_name, caps, &opts)?
    } else {
        air2_nir::compile_bitcode_to_airn_with_options(input, kernel_name, caps, &opts)?
    };
    let ginfo = default_compute_graphics_info(&compiled.tg_slots);
    let tg_slots = compiled.tg_slots.iter().map(tg_slot_info_from_lir).collect();
    Ok((
        CompiledOutput {
            bytes: compiled.bytes,
            target_format: TARGET_AIRN,
            binding_mask: compiled.binding_mask,
            readonly_mask: compiled.readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: compiled.entry_point,
        },
        ResultReflectionMeta {
            info: ginfo,
            tg_slots,
        },
    ))
}

pub(crate) fn compile_spirv_bda_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let mut opts = AirLowerOptions::from_caps(caps, PointerModel::Physical64);
    opts.workgroup_size = wg;
    opts.function_constants = fc_map.clone();
    let compiled = if is_metallib {
        air2_spirv::compile_metallib_to_spirv_bda_with_options(input, kernel_name, caps, &opts)?
    } else {
        air2_spirv::compile_bitcode_to_spirv_bda_with_options(input, kernel_name, caps, &opts)?
    };
    let ginfo = graphics_info_from_spirv_bda(&compiled);
    let tg_slots = compiled.tg_slots.iter().map(tg_slot_info_from_lir).collect();
    Ok((
        CompiledOutput {
            bytes: compiled.to_bytes(),
            target_format: TARGET_SPIRV_BDA,
            binding_mask: compiled.binding_mask,
            readonly_mask: compiled.readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: compiled.entry_point,
        },
        ResultReflectionMeta {
            info: ginfo,
            tg_slots,
        },
    ))
}

/// Output of the unified cached AIR compilation pipeline shared by `air2-capi` and `air2-cli`.
#[derive(Debug, Clone)]
pub struct CachedCompileOutcome {
    pub output: CompiledOutput,
    pub meta: ResultReflectionMeta,
    pub cache_hit: bool,
}

/// Single source of truth for cached built-in AIR/metallib compilation across `air2-capi`
/// and `air2-cli`. Resolves runtime `AIR2_OPT_PASSES` and capability defaults identically
/// for both cache key derivation and live compilation, and stores complete reflection
/// metadata for all targets (`SPIRV`, `WGSL`, `AIRN`, `SPIRV_BDA`).
#[allow(clippy::too_many_arguments)]
pub fn compile_air_cached(
    disk_cache: Option<&DiskCache>,
    data: &[u8],
    prehashed_input: Option<InputDigest>,
    input_format: u32,
    target_format: u32,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
    extra_options: &[u8],
) -> Result<CachedCompileOutcome, AirError> {
    if input_format != INPUT_METALLIB && input_format != INPUT_AIR_BITCODE {
        return Err(AirError::InvalidInput(format!(
            "compile_air_cached requires INPUT_METALLIB or INPUT_AIR_BITCODE, got 0x{input_format:x}"
        )));
    }
    if !matches!(
        target_format,
        TARGET_WGSL | TARGET_SPIRV | TARGET_AIRN | TARGET_SPIRV_BDA
    ) {
        return Err(AirError::NoBackend(target_format));
    }
    caps.validate()?;

    let norm_wg = if wg[0] > 0 && wg[1] > 0 && wg[2] > 0 {
        wg
    } else {
        DEF_WG_SIZE
    };
    let (opt_passes, opt_passes_bits) = resolve_runtime_opt_passes();

    let cache_key = disk_cache.filter(|c| c.is_enabled()).map(|_| {
        let ver = cache::capi_compiler_version();
        let digest = prehashed_input.unwrap_or_else(|| hash_input_bytes(data));
        CacheKeyInput {
            input_digest: digest,
            input_format,
            entry_point: kernel_name,
            target_backend: target_format,
            target_caps: caps,
            compiler_version: &ver,
            options: CompileCacheOptions {
                wgsl_workgroup_size: norm_wg,
                function_constants: fc_map,
                msl_macros: &[],
                dynamic_tg_bytes: 0,
                quirk_flags: 0,
                opt_passes_bits,
                extra_options,
            },
        }
        .compute_key()
    });

    if let (Some(dc), Some(ref key)) = (disk_cache, &cache_key) {
        if let Ok(Some(art)) = dc.get(key) {
            if art.target_format == target_format && art.graphics_info.is_some() {
                let (output, meta_opt) = cache::compiled_from_artifact(art);
                if let Some(meta) = meta_opt {
                    return Ok(CachedCompileOutcome {
                        output,
                        meta,
                        cache_hit: true,
                    });
                }
            }
        }
    }

    let is_metallib = input_format == INPUT_METALLIB;
    let (output, meta) = match target_format {
        TARGET_WGSL => compile_wgsl_impl(data, is_metallib, kernel_name, caps, norm_wg, fc_map, opt_passes)?,
        TARGET_SPIRV => compile_spirv_impl(data, is_metallib, kernel_name, caps, fc_map, opt_passes)?,
        TARGET_AIRN => compile_airn_impl(data, is_metallib, kernel_name, caps, norm_wg, fc_map)?,
        TARGET_SPIRV_BDA => {
            compile_spirv_bda_impl(data, is_metallib, kernel_name, caps, norm_wg, fc_map)?
        }
        other => return Err(AirError::NoBackend(other)),
    };

    if let (Some(dc), Some(ref key)) = (disk_cache, &cache_key) {
        let art = cache::artifact_from_compiled(&output, Some(&meta));
        let _ = dc.put_best_effort(key, &art);
    }

    Ok(CachedCompileOutcome {
        output,
        meta,
        cache_hit: false,
    })
}

pub(crate) fn builtin_supported_targets(input_format: u32) -> u32 {
    match input_format {
        INPUT_METALLIB | INPUT_AIR_BITCODE => {
            TARGET_BIT_SPIRV | TARGET_BIT_WGSL | TARGET_BIT_AIRN | TARGET_BIT_SPIRV_BDA
        }
        INPUT_MSL_SOURCE => {
            let mut mask = TARGET_BIT_GLSL;
            if msl::has_glslang_validator() {
                mask |= TARGET_BIT_SPIRV;
            }
            mask
        }
        _ => 0,
    }
}

pub(crate) fn target_format_to_bit(target_format: u32) -> u32 {
    match target_format {
        TARGET_SPIRV => TARGET_BIT_SPIRV,
        TARGET_WGSL => TARGET_BIT_WGSL,
        TARGET_GLSL => TARGET_BIT_GLSL,
        TARGET_AIRN => TARGET_BIT_AIRN,
        TARGET_SPIRV_BDA => TARGET_BIT_SPIRV_BDA,
        _ => 0,
    }
}
