// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Stable versioned C99 ABI (`libair2`) matching `include/air2.h`.
//!
//! Enforces three FFI safety invariants on every entrypoint:
//! 1. Forward-compatible versioned structs (`struct_size` + `abi_version` validation).
//! 2. Zero panics across FFI via `std::panic::catch_unwind`.
//! 3. Strict allocator ownership via `air2_result_free`, `air2_index_free`,
//!    `air2_binary_free`, and `air2_context_destroy`.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::{Arc, RwLock};

mod abi;
mod cache;
mod compile;
mod msl;

#[cfg(test)]
mod tests;

use air2_cache::DiskCache;
use air2_core::{
    extract_native_binary, resolve_gpu_quirks, AirError, ArchiveError, CompilerContext,
    FunctionConstantValue, GpuArch, GpuDeviceDescriptor, GpuDriverId, GpuQuirkFlags,
    MetallibArchive, RefusalReason, TargetCaps, TargetProfile, INPUT_AIR_BITCODE, INPUT_METALLIB,
    INPUT_MSL_SOURCE, TARGET_AIRN, TARGET_GLSL, TARGET_SPIRV, TARGET_SPIRV_BDA, TARGET_WGSL,
};
use air2_lower::inspect_input_dynamic_tg_slots;
use air2_naga::WgslBackend;
use air2_nir::AirnBackend;
use air2_spirv::SpirvBdaBackend;

pub use abi::{
    Air2CompileResult, Air2FreeAirFn, Air2Frontend, Air2FuncConst, Air2GpuDeviceDesc,
    Air2GpuQuirkResult, Air2GraphicsInfo, Air2LowerToAirFn, Air2MetallibFunc, Air2MetallibIndex,
    Air2MslMacro, Air2NativeBinary, Air2RefusalInfo, Air2Status, Air2TargetCaps, Air2TgSlotInfo,
    ResultReflectionMeta, AIR2_ABI_VERSION, AIR2_REFUSAL_CAP_MAX, AIR2_REFUSAL_DETAIL_MAX,
    AIR2_REFUSAL_SHADER_MAX, FC_TYPE_BOOL, FC_TYPE_F32, FC_TYPE_I32, FC_TYPE_I64, FC_TYPE_U32,
    FC_TYPE_U64, TARGET_BIT_AIRN, TARGET_BIT_GLSL, TARGET_BIT_SPIRV, TARGET_BIT_SPIRV_BDA,
    TARGET_BIT_WGSL,
};
pub use cache::{
    Air2Cache, Air2CacheConfig, Air2CacheKeyDesc, Air2CacheStats, AIR2_CACHE_OPT_PASSES_EXPLICIT,
};
pub use compile::{
    compile_air_cached, opt_passes_to_bits, resolve_runtime_opt_passes, routing_telemetry_snapshot,
    CachedCompileOutcome, RoutingFallbackReason, RoutingTelemetrySnapshot, SpirvBackendChoice,
};

use abi::{
    clear_last_refusal, copy_utf8_to_c_array, get_last_refusal_snapshot, guard_ffi, parse_c_str,
    parse_caps, parse_driver_version_from_desc, parse_func_consts, parse_optional_utf8_slice,
    result_meta_table, slice_from_raw, tg_slot_info_from_lir, vec_to_raw_owned,
    write_compile_output, write_compile_output_with_meta, write_tg_slots_out, zero_result,
    DEF_WG_SIZE, MAX_DEVICE_NAME_LEN,
};
use compile::{
    builtin_supported_targets, compile_airn_impl, compile_spirv_bda_impl, compile_spirv_impl,
    compile_wgsl_impl, target_format_to_bit, CFrontendAdapter, HybridSpirvBackend,
};

/// Opaque session handle backed by [`CompilerContext`].
pub struct Air2Context {
    pub(crate) inner: CompilerContext,
    pub(crate) cache: RwLock<Option<Arc<DiskCache>>>,
}

#[no_mangle]
pub extern "C" fn air2_abi_version() -> u32 {
    AIR2_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn air2_supported_targets(input_format: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        builtin_supported_targets(input_format)
    }))
    .unwrap_or(0)
}

/// # Safety
/// `ctx` must be null or a valid pointer returned by `air2_context_create`.
#[no_mangle]
pub unsafe extern "C" fn air2_context_supports_target(
    ctx: *const Air2Context,
    input_format: u32,
    target_format: u32,
) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if input_format == 0 || target_format == 0 {
            return false;
        }
        if !ctx.is_null() {
            // SAFETY: caller guarantees `ctx` is a valid live `Air2Context` pointer.
            let ctx_ref = unsafe { &(*ctx).inner };
            if ctx_ref.has_frontend(input_format) {
                return ctx_ref.has_backend(target_format);
            }
            if input_format == INPUT_METALLIB || input_format == INPUT_AIR_BITCODE {
                return ctx_ref.has_backend(target_format);
            }
            if input_format == INPUT_MSL_SOURCE {
                return (builtin_supported_targets(INPUT_MSL_SOURCE)
                    & target_format_to_bit(target_format))
                    != 0;
            }
            return false;
        }
        (builtin_supported_targets(input_format) & target_format_to_bit(target_format)) != 0
    }))
    .unwrap_or(false)
}

/// # Safety
/// `caps` must be a valid writable pointer to an `Air2TargetCaps` struct.
#[no_mangle]
pub unsafe extern "C" fn air2_caps_init_preset(caps: *mut Air2TargetCaps, profile: u32) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if caps.is_null() {
            return Err(AirError::InvalidInput("caps pointer is null".to_string()));
        }
        if !caps.is_aligned() {
            return Err(AirError::InvalidInput(
                "caps pointer is misaligned".to_string(),
            ));
        }
        let prof = TargetProfile::from_u32(profile).ok_or_else(|| {
            AirError::InvalidInput(format!("unknown target profile id {profile}"))
        })?;
        let tc = TargetCaps::from_profile(prof);
        // SAFETY: caller passed valid writable aligned pointer to Air2TargetCaps.
        unsafe {
            *caps = Air2TargetCaps {
                struct_size: std::mem::size_of::<Air2TargetCaps>() as u32,
                abi_version: AIR2_ABI_VERSION,
                local_size_spec_id_base: tc.local_size_spec_id_base,
                max_workgroup_memory: tc.max_workgroup_memory,
                subgroup_ops: tc.subgroup_ops,
                subgroup_size: tc.subgroup_size,
                ssbo_offset_align: tc.ssbo_offset_align,
                wgsl_workgroup_size: DEF_WG_SIZE,
                has_float16: tc.has_float16,
                has_bfloat16: tc.has_bfloat16,
                has_int16: tc.has_int16,
                has_int8: tc.has_int8,
                has_storage_16bit: tc.has_storage_16bit,
                has_storage_8bit: tc.has_storage_8bit,
                has_int64: tc.has_int64,
                has_coop_matrix_fp16_8x8: tc.has_coop_matrix_fp16_8x8,
                has_coop_matrix_fp32_8x8: tc.has_coop_matrix_fp32_8x8,
                has_ray_query: tc.has_ray_query,
                has_subgroup_extended_types: tc.has_subgroup_extended_types,
                has_stencil_export: tc.has_stencil_export,
                max_immediate_bytes: tc.max_immediate_bytes,
                has_robust_buffer_access2: tc.has_robust_buffer_access2,
                has_storage_image_read_without_format: tc.has_storage_image_read_without_format,
                has_clip_distance: tc.has_clip_distance,
                has_vertex_stores_and_atomics: tc.has_vertex_stores_and_atomics,
                max_storage_buffer_range: tc.max_storage_buffer_range,
                quirk_flags_lo: tc.quirk_flags.bits() as u32,
                quirk_flags_hi: (tc.quirk_flags.bits() >> 32) as u32,
                reserved: [0; 3],
            };
        }
        Ok(())
    })
}

/// # Safety
/// `desc` and `out` must be valid aligned pointers to initialized `Air2GpuDeviceDesc` and
/// zero-initialized (or header-initialized) `Air2GpuQuirkResult` structs.
#[no_mangle]
pub unsafe extern "C" fn air2_resolve_gpu_quirks(
    desc: *const Air2GpuDeviceDesc,
    out: *mut Air2GpuQuirkResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    guard_ffi(err_buf, err_cap, || {
        if desc.is_null() || out.is_null() {
            return Err(AirError::InvalidInput(
                "gpu device descriptor or quirk result pointer is null".to_string(),
            ));
        }
        if !desc.is_aligned() || !out.is_aligned() {
            return Err(AirError::InvalidInput(
                "gpu device descriptor or quirk result pointer is misaligned".to_string(),
            ));
        }
        // SAFETY: validate struct_size BEFORE reading abi_version or creating references
        // so undersized buffers are rejected without reading past struct_size.
        let out_size = unsafe { ptr::addr_of!((*out).struct_size).read() };
        if out_size != 0 && out_size as usize != std::mem::size_of::<Air2GpuQuirkResult>() {
            return Err(AirError::InvalidInput(format!(
                "air2_gpu_quirk_result_t struct_size mismatch: got {out_size}, expected {}",
                std::mem::size_of::<Air2GpuQuirkResult>()
            )));
        }
        let out_abi = unsafe { ptr::addr_of!((*out).abi_version).read() };
        if out_abi != 0 && out_abi != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_gpu_quirk_result_t abi_version mismatch: got {out_abi}, expected {AIR2_ABI_VERSION}"
            )));
        }
        let desc_size = unsafe { ptr::addr_of!((*desc).struct_size).read() };
        if desc_size as usize != std::mem::size_of::<Air2GpuDeviceDesc>() {
            return Err(AirError::InvalidInput(format!(
                "air2_gpu_device_desc_t struct_size mismatch: got {desc_size}, expected {}",
                std::mem::size_of::<Air2GpuDeviceDesc>()
            )));
        }
        let desc_abi = unsafe { ptr::addr_of!((*desc).abi_version).read() };
        if desc_abi != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_gpu_device_desc_t abi_version mismatch: got {desc_abi}, expected {AIR2_ABI_VERSION}"
            )));
        }
        // SAFETY: pointer alignment, struct_size, and abi_version verified against exact layout.
        let out_ref = unsafe { &mut *out };
        *out_ref = Air2GpuQuirkResult {
            struct_size: std::mem::size_of::<Air2GpuQuirkResult>() as u32,
            abi_version: AIR2_ABI_VERSION,
            resolved_vendor: 0,
            matched_rule_count: 0,
            quirk_flags: 0,
            recommended_subgroup_size: 0,
            recommended_max_workgroup_memory: 0,
            recommended_max_workgroup_invocations: 0,
            reserved: [0; 3],
        };
        let raw = unsafe { &*desc };
        let device_name = parse_optional_utf8_slice(
            raw.device_name,
            raw.device_name_len,
            MAX_DEVICE_NAME_LEN,
            "device_name",
        )?;
        let driver_version = parse_driver_version_from_desc(raw)?;
        let driver_id = GpuDriverId::from_u32(raw.driver_id);
        let d = GpuDeviceDescriptor::new(raw.vendor_id, driver_id, driver_version, device_name);
        let resolved = resolve_gpu_quirks(&d);
        *out_ref = Air2GpuQuirkResult {
            struct_size: std::mem::size_of::<Air2GpuQuirkResult>() as u32,
            abi_version: AIR2_ABI_VERSION,
            resolved_vendor: resolved.vendor as u32,
            matched_rule_count: resolved.matched_rules.len().min(u32::MAX as usize) as u32,
            quirk_flags: resolved.flags.bits(),
            recommended_subgroup_size: resolved.recommended_subgroup_size,
            recommended_max_workgroup_memory: resolved.recommended_max_workgroup_memory,
            recommended_max_workgroup_invocations: resolved.recommended_max_workgroup_invocations,
            reserved: [0; 3],
        };
        Ok(())
    })
}

/// # Safety
/// `caps` must be a valid aligned writable pointer to an initialized `Air2TargetCaps` struct.
#[no_mangle]
pub unsafe extern "C" fn air2_caps_apply_gpu_quirks(
    caps: *mut Air2TargetCaps,
    quirk_flags: u64,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if caps.is_null() {
            return Err(AirError::InvalidInput("caps pointer is null".to_string()));
        }
        let (mut tc, _) = parse_caps(caps.cast_const(), TargetProfile::VulkanGeneric)?;
        let flags = GpuQuirkFlags::from_bits_truncate(quirk_flags);
        flags.apply_to_caps(&mut tc);
        // SAFETY: `caps` was validated non-null, aligned, and exact struct_size by `parse_caps`.
        let out = unsafe { &mut *caps };
        out.has_int64 = tc.has_int64;
        out.has_subgroup_extended_types = tc.has_subgroup_extended_types;
        out.has_storage_image_read_without_format = tc.has_storage_image_read_without_format;
        out.has_clip_distance = tc.has_clip_distance;
        out.has_vertex_stores_and_atomics = tc.has_vertex_stores_and_atomics;
        out.has_storage_8bit = tc.has_storage_8bit;
        out.max_workgroup_memory = tc.max_workgroup_memory;
        out.subgroup_ops = tc.subgroup_ops;
        out.subgroup_size = tc.subgroup_size;
        let combined_bits = tc.quirk_flags.bits();
        out.quirk_flags_lo = combined_bits as u32;
        out.quirk_flags_hi = (combined_bits >> 32) as u32;
        Ok(())
    })
}

/// # Safety
/// `out` must be a valid aligned writable pointer to a zero-initialized (or header-initialized)
/// `Air2RefusalInfo` struct.
#[no_mangle]
pub unsafe extern "C" fn air2_last_refusal_info(out: *mut Air2RefusalInfo) -> Air2Status {
    match catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() || !out.is_aligned() {
            return Air2Status::ErrInvalidArg;
        }
        // SAFETY: validate struct_size BEFORE reading abi_version or creating `&mut`.
        let out_size = unsafe { ptr::addr_of!((*out).struct_size).read() };
        if out_size != 0 && out_size as usize != std::mem::size_of::<Air2RefusalInfo>() {
            return Air2Status::ErrInvalidArg;
        }
        let out_abi = unsafe { ptr::addr_of!((*out).abi_version).read() };
        if out_abi != 0 && out_abi != AIR2_ABI_VERSION {
            return Air2Status::ErrInvalidArg;
        }
        // SAFETY: validated alignment, struct_size, and abi_version match `Air2RefusalInfo`.
        let o = unsafe { &mut *out };
        o.struct_size = std::mem::size_of::<Air2RefusalInfo>() as u32;
        o.abi_version = AIR2_ABI_VERSION;
        o._pad = 0;
        o.capability.fill(0);
        o.shader_name.fill(0);
        o.detail.fill(0);
        if let Some(refusal) = get_last_refusal_snapshot() {
            o.code = refusal.reason as u32;
            copy_utf8_to_c_array(&refusal.required_capability, &mut o.capability);
            copy_utf8_to_c_array(&refusal.shader_name, &mut o.shader_name);
            copy_utf8_to_c_array(&refusal.detail, &mut o.detail);
        } else {
            o.code = RefusalReason::None as u32;
        }
        Air2Status::Ok
    })) {
        Ok(st) => st,
        Err(_) => Air2Status::ErrInternal,
    }
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_metallib_inspect(
    mlib: *const u8,
    mlib_len: usize,
    out: *mut Air2MetallibIndex,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    if !out.is_null() {
        // SAFETY: zero output on entry for clean error state.
        unsafe {
            *out = Air2MetallibIndex {
                funcs: ptr::null_mut(),
                count: 0,
            };
        }
    }
    guard_ffi(err_buf, err_cap, || {
        if out.is_null() {
            return Err(AirError::InvalidInput("output index pointer is null".to_string()));
        }
        let data = slice_from_raw(mlib, mlib_len, "metallib")?;
        let archive = MetallibArchive::parse(data)?;
        let mut entries = Vec::with_capacity(archive.functions.len());
        for f in archive.functions {
            let c_name = CString::new(f.name)
                .map_err(|_| AirError::Metallib("function name contains NUL".to_string()))?;
            entries.push(Air2MetallibFunc {
                name: c_name.into_raw(),
                fn_type: f.fn_type,
                _pad: [0; 7],
                bitcode_len: f.bitcode.len(),
            });
        }
        let boxed = entries.into_boxed_slice();
        let count = boxed.len();
        let ptr = if count == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(boxed) as *mut Air2MetallibFunc
        };
        // SAFETY: `out` is validated non-null.
        unsafe {
            *out = Air2MetallibIndex { funcs: ptr, count };
        }
        Ok(())
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_msl_inspect(
    src: *const c_char,
    src_len: usize,
    include_graphics: bool,
    out: *mut Air2MetallibIndex,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    if !out.is_null() {
        // SAFETY: zero output on entry for clean error state.
        unsafe {
            *out = Air2MetallibIndex {
                funcs: ptr::null_mut(),
                count: 0,
            };
        }
    }
    guard_ffi(err_buf, err_cap, || {
        if out.is_null() {
            return Err(AirError::InvalidInput("output index pointer is null".to_string()));
        }
        let data = slice_from_raw(src.cast::<u8>(), src_len, "msl_source")?;
        let funcs = msl::inspect_msl(data, include_graphics)?;
        let mut entries = Vec::with_capacity(funcs.len());
        for f in funcs {
            let c_name = CString::new(f.name)
                .map_err(|_| AirError::InvalidInput("function name contains NUL".to_string()))?;
            entries.push(Air2MetallibFunc {
                name: c_name.into_raw(),
                fn_type: f.fn_type,
                _pad: [0; 7],
                bitcode_len: 0,
            });
        }
        let boxed = entries.into_boxed_slice();
        let count = boxed.len();
        let ptr = if count == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(boxed) as *mut Air2MetallibFunc
        };
        // SAFETY: `out` is validated non-null.
        unsafe {
            *out = Air2MetallibIndex { funcs: ptr, count };
        }
        Ok(())
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_msl(
    src: *const c_char,
    src_len: usize,
    macros: *const Air2MslMacro,
    num_macros: usize,
    kernel_name: *const c_char,
    target_format: u32,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(src.cast::<u8>(), src_len, "msl_source")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, _) = parse_caps(caps, TargetProfile::VulkanGeneric)?;

        let mut rust_macros = Vec::with_capacity(num_macros);
        if num_macros > 0 {
            if macros.is_null() {
                return Err(AirError::InvalidInput(
                    "macros pointer is null with non-zero num_macros".to_string(),
                ));
            }
            // SAFETY: caller guarantees `macros` is valid for `num_macros` entries.
            let slice = unsafe { std::slice::from_raw_parts(macros, num_macros) };
            for m in slice {
                if m.key.is_null() || m.key_len == 0 {
                    return Err(AirError::InvalidInput("MSL macro key is empty".to_string()));
                }
                // SAFETY: caller guarantees `key` is valid for `key_len` bytes.
                let key = unsafe { std::slice::from_raw_parts(m.key.cast::<u8>(), m.key_len) };
                let val = if m.val_len == 0 {
                    &[][..]
                } else {
                    if m.val.is_null() {
                        return Err(AirError::InvalidInput(
                            "MSL macro value pointer is null with non-zero val_len".to_string(),
                        ));
                    }
                    // SAFETY: caller guarantees `val` is valid for `val_len` bytes.
                    unsafe { std::slice::from_raw_parts(m.val.cast::<u8>(), m.val_len) }
                };
                rust_macros.push(msl::MslMacro { key, val });
            }
        }

        let (res, ginfo, lir_tg_slots) = match target_format {
            TARGET_GLSL => msl::compile_msl_to_glsl(data, &rust_macros, name, &tc)?,
            TARGET_SPIRV => msl::compile_msl_to_spirv(data, &rust_macros, name, &tc)?,
            other => {
                return Err(AirError::Unsupported(format!(
                    "built-in MSL frontend supports AIR2_TARGET_GLSL and AIR2_TARGET_SPIRV (got target 0x{other:x})"
                )));
            }
        };
        let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
        write_compile_output_with_meta(
            out,
            res,
            Some(ResultReflectionMeta {
                info: ginfo,
                tg_slots,
            }),
        )
    })
}

/// # Safety
/// `idx` must be null or point to an index populated by `air2_metallib_inspect`.
#[no_mangle]
pub unsafe extern "C" fn air2_index_free(idx: *mut Air2MetallibIndex) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if idx.is_null() {
            return;
        }
        // SAFETY: `idx` was populated by `air2_metallib_inspect`.
        unsafe {
            let ptr = (*idx).funcs;
            let count = (*idx).count;
            if !ptr.is_null() && count > 0 {
                let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, count);
                let boxed = Box::from_raw(slice_ptr);
                for f in boxed.iter() {
                    if !f.name.is_null() {
                        drop(CString::from_raw(f.name));
                    }
                }
            }
            (*idx).funcs = ptr::null_mut();
            (*idx).count = 0;
        }
    }));
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_metallib_spirv(
    mlib: *const u8,
    mlib_len: usize,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(mlib, mlib_len, "metallib")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, _) = parse_caps(caps, TargetProfile::VulkanGeneric)?;
        let empty = BTreeMap::new();
        let (opt_passes, _) = resolve_runtime_opt_passes();
        let (res, meta) = compile_spirv_impl(data, true, name, &tc, &empty, opt_passes)?;
        write_compile_output_with_meta(out, res, Some(meta))
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_bitcode_spirv(
    bc: *const u8,
    bc_len: usize,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(bc, bc_len, "bitcode")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, _) = parse_caps(caps, TargetProfile::VulkanGeneric)?;
        let empty = BTreeMap::new();
        let (opt_passes, _) = resolve_runtime_opt_passes();
        let (res, meta) = compile_spirv_impl(data, false, name, &tc, &empty, opt_passes)?;
        write_compile_output_with_meta(out, res, Some(meta))
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_metallib_wgsl(
    mlib: *const u8,
    mlib_len: usize,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(mlib, mlib_len, "metallib")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, wg) = parse_caps(caps, TargetProfile::WebGpu)?;
        let empty = BTreeMap::new();
        let (opt_passes, _) = resolve_runtime_opt_passes();
        let (res, meta) = compile_wgsl_impl(data, true, name, &tc, wg, &empty, opt_passes)?;
        write_compile_output_with_meta(out, res, Some(meta))
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_bitcode_wgsl(
    bc: *const u8,
    bc_len: usize,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(bc, bc_len, "bitcode")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, wg) = parse_caps(caps, TargetProfile::WebGpu)?;
        let empty = BTreeMap::new();
        let (opt_passes, _) = resolve_runtime_opt_passes();
        let (res, meta) = compile_wgsl_impl(data, false, name, &tc, wg, &empty, opt_passes)?;
        write_compile_output_with_meta(out, res, Some(meta))
    })
}

/// # Safety
/// `res` must be null or point to a result populated by an `air2_compile_*` function.
#[no_mangle]
pub unsafe extern "C" fn air2_result_free(res: *mut Air2CompileResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if res.is_null() {
            return;
        }
        // SAFETY: buffers were allocated by `write_compile_output_with_meta`.
        unsafe {
            if !(*res).data.is_null() {
                if let Ok(mut tbl) = result_meta_table().lock() {
                    tbl.remove(&((*res).data as usize));
                }
            }
            if !(*res).data.is_null() && (*res).data_len > 0 {
                let slice_ptr = ptr::slice_from_raw_parts_mut((*res).data, (*res).data_len);
                drop(Box::from_raw(slice_ptr));
            }
            if !(*res).entry_point.is_null() {
                drop(CString::from_raw((*res).entry_point));
            }
            zero_result(res);
        }
    }));
}

/// # Safety
/// `res` must point to a live `Air2CompileResult` prior to `air2_result_free`, and `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn air2_result_get_graphics_info(
    res: *const Air2CompileResult,
    out: *mut Air2GraphicsInfo,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if res.is_null() || out.is_null() {
            return Err(AirError::InvalidInput(
                "result or graphics info pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointers.
        let r = unsafe { &*res };
        let o = unsafe { &mut *out };
        if o.struct_size != 0 && o.struct_size as usize != std::mem::size_of::<Air2GraphicsInfo>() {
            return Err(AirError::InvalidInput(format!(
                "air2_graphics_info_t struct_size mismatch: got {}, expected {}",
                o.struct_size,
                std::mem::size_of::<Air2GraphicsInfo>()
            )));
        }
        if o.abi_version != 0 && o.abi_version != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_graphics_info_t abi_version mismatch: got {}, expected {}",
                o.abi_version, AIR2_ABI_VERSION
            )));
        }
        if r.data.is_null() {
            return Err(AirError::Archive(ArchiveError::NotFound(
                "compile result has no graphics info".to_string(),
            )));
        }
        let found = result_meta_table()
            .lock()
            .ok()
            .and_then(|tbl| tbl.get(&(r.data as usize)).map(|m| m.info));
        match found {
            Some(info) => {
                *o = info;
                Ok(())
            }
            None => Err(AirError::Archive(ArchiveError::NotFound(
                "graphics reflection metadata not available for this result".to_string(),
            ))),
        }
    })
}

/// # Safety
/// `res` must point to a live `Air2CompileResult` prior to `air2_result_free`, `out_num_slots`
/// must be writable, and if `out_slots` is non-null it must have capacity for `max_slots` items.
#[no_mangle]
pub unsafe extern "C" fn air2_result_get_tg_slots(
    res: *const Air2CompileResult,
    out_slots: *mut Air2TgSlotInfo,
    max_slots: usize,
    out_num_slots: *mut usize,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if res.is_null() {
            return Err(AirError::InvalidInput("result pointer is null".to_string()));
        }
        // SAFETY: validated non-null pointer.
        let r = unsafe { &*res };
        if r.data.is_null() {
            return Err(AirError::Archive(ArchiveError::NotFound(
                "compile result has no reflection metadata".to_string(),
            )));
        }
        let found = result_meta_table()
            .lock()
            .ok()
            .and_then(|tbl| tbl.get(&(r.data as usize)).map(|m| m.tg_slots.clone()));
        match found {
            Some(slots) => write_tg_slots_out(&slots, out_slots, max_slots, out_num_slots),
            None => Err(AirError::Archive(ArchiveError::NotFound(
                "threadgroup slot reflection metadata not available for this result".to_string(),
            ))),
        }
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_inspect_tg_slots(
    input: *const u8,
    input_len: usize,
    input_format: u32,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out_slots: *mut Air2TgSlotInfo,
    max_slots: usize,
    out_num_slots: *mut usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    guard_ffi(err_buf, err_cap, || {
        if out_num_slots.is_null() {
            return Err(AirError::InvalidInput(
                "out_num_slots pointer is null".to_string(),
            ));
        }
        if out_slots.is_null() && max_slots > 0 {
            return Err(AirError::InvalidInput(
                "out_slots pointer is null with non-zero max_slots".to_string(),
            ));
        }
        let is_metallib = match input_format {
            INPUT_METALLIB => true,
            INPUT_AIR_BITCODE => false,
            other => {
                return Err(AirError::Unsupported(format!(
                    "air2_inspect_tg_slots supports AIR2_INPUT_METALLIB and AIR2_INPUT_AIR_BITCODE (got 0x{other:x})"
                )));
            }
        };
        let data = slice_from_raw(input, input_len, "input")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let (tc, _) = parse_caps(caps, TargetProfile::VulkanGeneric)?;
        let lir_slots = inspect_input_dynamic_tg_slots(data, is_metallib, name, &tc)?;
        let abi_slots: Vec<Air2TgSlotInfo> = lir_slots.iter().map(tg_slot_info_from_lir).collect();
        write_tg_slots_out(&abi_slots, out_slots, max_slots, out_num_slots)
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_archive_extract_native(
    archive: *const u8,
    archive_len: usize,
    arch_filter: u32,
    out: *mut Air2NativeBinary,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    if !out.is_null() {
        // SAFETY: initialize output struct cleanly.
        unsafe {
            *out = Air2NativeBinary {
                code: ptr::null_mut(),
                code_len: 0,
                arch: 0,
                cputype: 0,
                cpusubtype: 0,
                preamble_stripped: false,
                _pad: [0; 3],
                macho_offset: 0,
            };
        }
    }
    guard_ffi(err_buf, err_cap, || {
        if out.is_null() {
            return Err(AirError::InvalidInput("output binary pointer is null".to_string()));
        }
        let data = slice_from_raw(archive, archive_len, "archive")?;
        let arch = GpuArch::from_u32(arch_filter).ok_or_else(|| {
            AirError::InvalidInput(format!("unknown GPU arch filter {arch_filter}"))
        })?;
        let extracted = extract_native_binary(data, arch)?;
        let (code_ptr, code_len) = vec_to_raw_owned(extracted.code);
        // SAFETY: `out` is validated non-null.
        unsafe {
            *out = Air2NativeBinary {
                code: code_ptr,
                code_len,
                arch: extracted.arch.map_or(0, |a| a as u32),
                cputype: extracted.cputype,
                cpusubtype: extracted.cpusubtype,
                preamble_stripped: extracted.preamble_stripped,
                _pad: [0; 3],
                macho_offset: extracted.macho_offset,
            };
        }
        Ok(())
    })
}

/// # Safety
/// `bin` must be null or point to a struct populated by `air2_archive_extract_native`.
#[no_mangle]
pub unsafe extern "C" fn air2_binary_free(bin: *mut Air2NativeBinary) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if bin.is_null() {
            return;
        }
        // SAFETY: buffer was allocated by `air2_archive_extract_native`.
        unsafe {
            if !(*bin).code.is_null() && (*bin).code_len > 0 {
                let slice_ptr = ptr::slice_from_raw_parts_mut((*bin).code, (*bin).code_len);
                drop(Box::from_raw(slice_ptr));
            }
            (*bin).code = ptr::null_mut();
            (*bin).code_len = 0;
        }
    }));
}

#[no_mangle]
pub extern "C" fn air2_context_create() -> *mut Air2Context {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        let ctx = CompilerContext::new();
        let _ = ctx.register_backend(Arc::new(WgslBackend::default()));
        let _ = ctx.register_backend(Arc::new(HybridSpirvBackend));
        let _ = ctx.register_backend(Arc::new(AirnBackend));
        let _ = ctx.register_backend(Arc::new(SpirvBdaBackend));
        Box::into_raw(Box::new(Air2Context {
            inner: ctx,
            cache: RwLock::new(None),
        }))
    }));
    res.unwrap_or(ptr::null_mut())
}

/// # Safety
/// `ctx` must be null or a pointer returned by `air2_context_create`.
#[no_mangle]
pub unsafe extern "C" fn air2_context_destroy(ctx: *mut Air2Context) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if !ctx.is_null() {
            // SAFETY: pointer was created by `air2_context_create`.
            unsafe { drop(Box::from_raw(ctx)) };
        }
    }));
}

/// # Safety
/// `ctx` and `frontend` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn air2_context_register_frontend(
    ctx: *mut Air2Context,
    frontend: *const Air2Frontend,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if ctx.is_null() || frontend.is_null() {
            return Err(AirError::InvalidInput(
                "context or frontend pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointers.
        let fe = unsafe { &*frontend };
        if fe.struct_size as usize != std::mem::size_of::<Air2Frontend>() {
            return Err(AirError::InvalidInput(format!(
                "air2_frontend_t struct_size mismatch: got {}, expected {}",
                fe.struct_size,
                std::mem::size_of::<Air2Frontend>()
            )));
        }
        if fe.abi_version != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_frontend_t abi_version mismatch: got {}, expected {}",
                fe.abi_version, AIR2_ABI_VERSION
            )));
        }
        let lower_fn = fe.lower_to_air.ok_or_else(|| {
            AirError::InvalidInput("frontend lower_to_air callback is null".to_string())
        })?;
        let name = if fe.name.is_null() {
            format!("custom-0x{:x}", fe.input_format)
        } else {
            parse_c_str(fe.name, "frontend.name")?.to_string()
        };
        let adapter = Arc::new(CFrontendAdapter {
            name,
            input_format: fe.input_format,
            lower_to_air: lower_fn,
            free_air: fe.free_air,
            user_ctx: fe.user_ctx as usize,
        });
        // SAFETY: `ctx` is valid for the duration of this call.
        unsafe { (*ctx).inner.register_frontend(adapter) }
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_dispatch(
    ctx_ref: Option<&CompilerContext>,
    disk_cache: Option<&DiskCache>,
    data: &[u8],
    input_format: u32,
    target_format: u32,
    name: &str,
    fc_map: &BTreeMap<u32, FunctionConstantValue>,
    tc: &TargetCaps,
    wg: [u32; 3],
    out: *mut Air2CompileResult,
) -> Result<(), AirError> {
    let has_custom_fe = ctx_ref.is_some_and(|c| c.has_frontend(input_format));

    if (input_format == INPUT_METALLIB || input_format == INPUT_AIR_BITCODE) && !has_custom_fe {
        if matches!(
            target_format,
            TARGET_WGSL | TARGET_SPIRV | TARGET_AIRN | TARGET_SPIRV_BDA
        ) {
            let eff_wg = if target_format == TARGET_WGSL {
                wg
            } else {
                DEF_WG_SIZE
            };
            let outcome = compile_air_cached(
                disk_cache,
                data,
                None,
                input_format,
                target_format,
                name,
                tc,
                eff_wg,
                fc_map,
                &[],
            )?;
            return write_compile_output_with_meta(out, outcome.output, Some(outcome.meta));
        }
        if let Some(c) = ctx_ref {
            let compiled = c.compile(data, input_format, target_format, name, tc)?;
            return write_compile_output(out, compiled);
        }
        return Err(AirError::NoBackend(target_format));
    }

    if input_format == INPUT_MSL_SOURCE && !has_custom_fe {
        if !fc_map.is_empty() {
            return Err(AirError::Unsupported(
                "function constant specialization is not supported for built-in MSL source frontend"
                    .to_string(),
            ));
        }
        return match target_format {
            TARGET_GLSL => {
                let (res, ginfo, lir_tg_slots) = msl::compile_msl_to_glsl(data, &[], name, tc)?;
                let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
                write_compile_output_with_meta(
                    out,
                    res,
                    Some(ResultReflectionMeta {
                        info: ginfo,
                        tg_slots,
                    }),
                )
            }
            TARGET_SPIRV => {
                let (res, ginfo, lir_tg_slots) = msl::compile_msl_to_spirv(data, &[], name, tc)?;
                let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
                write_compile_output_with_meta(
                    out,
                    res,
                    Some(ResultReflectionMeta {
                        info: ginfo,
                        tg_slots,
                    }),
                )
            }
            other => Err(AirError::Unsupported(format!(
                "built-in MSL frontend supports AIR2_TARGET_GLSL and AIR2_TARGET_SPIRV (got target 0x{other:x})"
            ))),
        };
    }

    if let Some(c) = ctx_ref {
        if matches!(
            target_format,
            TARGET_WGSL | TARGET_SPIRV | TARGET_AIRN | TARGET_SPIRV_BDA
        ) && has_custom_fe
        {
            tc.validate()?;
            if let Some(air) = c.lower_with_frontend(data, input_format, name)? {
                let is_metallib = air.format == INPUT_METALLIB;
                let (opt_passes, _) = resolve_runtime_opt_passes();
                return match target_format {
                    TARGET_WGSL => {
                        let (res, meta) = compile_wgsl_impl(
                            &air.data,
                            is_metallib,
                            name,
                            tc,
                            wg,
                            fc_map,
                            opt_passes,
                        )?;
                        write_compile_output_with_meta(out, res, Some(meta))
                    }
                    TARGET_AIRN => {
                        let (res, meta) = compile_airn_impl(
                            &air.data,
                            is_metallib,
                            name,
                            tc,
                            DEF_WG_SIZE,
                            fc_map,
                        )?;
                        write_compile_output_with_meta(out, res, Some(meta))
                    }
                    TARGET_SPIRV_BDA => {
                        let (res, meta) = compile_spirv_bda_impl(
                            &air.data,
                            is_metallib,
                            name,
                            tc,
                            DEF_WG_SIZE,
                            fc_map,
                        )?;
                        write_compile_output_with_meta(out, res, Some(meta))
                    }
                    _ => {
                        let (res, meta) = compile_spirv_impl(
                            &air.data,
                            is_metallib,
                            name,
                            tc,
                            fc_map,
                            opt_passes,
                        )?;
                        write_compile_output_with_meta(out, res, Some(meta))
                    }
                };
            }
        }
        let compiled = c.compile(data, input_format, target_format, name, tc)?;
        return write_compile_output(out, compiled);
    }

    Err(AirError::NoFrontend(input_format))
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_context_compile(
    ctx: *mut Air2Context,
    input: *const u8,
    input_len: usize,
    input_format: u32,
    target_format: u32,
    kernel_name: *const c_char,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        if ctx.is_null() {
            return Err(AirError::InvalidInput("context pointer is null".to_string()));
        }
        let data = slice_from_raw(input, input_len, "input")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let default_prof = if target_format == TARGET_WGSL {
            TargetProfile::WebGpu
        } else {
            TargetProfile::VulkanGeneric
        };
        let (tc, wg) = parse_caps(caps, default_prof)?;
        let empty = BTreeMap::new();
        // SAFETY: `ctx` is validated non-null and internally synchronized via RwLock.
        let ctx_ref = unsafe { &(*ctx).inner };
        let ctx_cache = unsafe { (*ctx).cache.read().ok().and_then(|g| g.clone()) };
        compile_dispatch(
            Some(ctx_ref),
            ctx_cache.as_deref(),
            data,
            input_format,
            target_format,
            name,
            &empty,
            &tc,
            wg,
            out,
        )
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths. `ctx` may be null.
#[no_mangle]
pub unsafe extern "C" fn air2_compile_with_fc(
    ctx: *mut Air2Context,
    input: *const u8,
    input_len: usize,
    input_format: u32,
    target_format: u32,
    kernel_name: *const c_char,
    fc: *const Air2FuncConst,
    num_fc: usize,
    caps: *const Air2TargetCaps,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        let data = slice_from_raw(input, input_len, "input")?;
        let name = parse_c_str(kernel_name, "kernel_name")?;
        let default_prof = if target_format == TARGET_WGSL {
            TargetProfile::WebGpu
        } else {
            TargetProfile::VulkanGeneric
        };
        let (tc, wg) = parse_caps(caps, default_prof)?;
        let fc_map = parse_func_consts(fc, num_fc)?;
        let (ctx_ref, ctx_cache) = if ctx.is_null() {
            (None, None)
        } else {
            // SAFETY: caller passed valid live `Air2Context` pointer.
            let c = unsafe { &*ctx };
            (
                Some(&c.inner),
                c.cache.read().ok().and_then(|g| g.clone()),
            )
        };
        compile_dispatch(
            ctx_ref,
            ctx_cache.as_deref(),
            data,
            input_format,
            target_format,
            name,
            &fc_map,
            &tc,
            wg,
            out,
        )
    })
}
