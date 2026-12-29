// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Built-in MSL source frontend (`AIR2_INPUT_MSL_SOURCE`) backed by the unified
//! C11 `msl2glsl` translator.
//!
//! Emits Vulkan 1.3 GLSL 450 (`AIR2_TARGET_GLSL`) directly in-process and compiles
//! to Vulkan 1.3 SPIR-V (`AIR2_TARGET_SPIRV`) when `glslangValidator` is available.
//! Honors `TargetCaps::local_size_spec_id_base` (`65536` default, `1000` for
//! custom SpecId 1000 profiles) and `TargetCaps::max_workgroup_memory` (dynamic
//! `[[threadgroup(N)]]` sizing: `16384` B on Broadcom V3D, `32768` B on 32 KiB profiles).

use std::env;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use air2_core::{
    AirError, CompiledOutput, TargetCaps, METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT,
    METALLIB_FN_VERTEX, TARGET_GLSL, TARGET_SPIRV,
};

use air2_lower::{LirTgSlot, MAX_TG_SLOTS};

use crate::{Air2GraphicsInfo, AIR2_ABI_VERSION};

const MSL_STAGE_VERTEX: c_int = 1;
const MSL_STAGE_FRAGMENT: c_int = 2;
const MSL_STAGE_COMPUTE: c_int = 3;

const ERR_BUF_CAP: usize = 512;
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_HDR_BYTES: usize = 20;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
struct RawMslMacro {
    key: *const c_char,
    key_len: usize,
    val: *const c_char,
    val_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawMslTgSlot {
    slot: u32,
    elem_size: u32,
    elem_align: u32,
    alloc_bytes: u32,
    is_atomic: u32,
}

#[repr(C)]
struct RawMslTranslateResult {
    glsl: *mut c_char,
    glsl_len: usize,
    stage: c_int,
    binding_mask: u32,
    readonly_mask: u32,
    texture_mask: u32,
    storage_tex_mask: u32,
    sampler_mask: u32,
    vertex_input_mask: u32,
    color_output_mask: u32,
    varying_count: u32,
    writes_depth: bool,
    num_tg_slots: u32,
    tg_slots: [RawMslTgSlot; MAX_TG_SLOTS],
}

#[repr(C)]
struct RawMslFuncInfo {
    name: [c_char; 128],
    stage: c_int,
}

extern "C" {
    fn air2_msl_list_functions(
        src: *const c_char,
        src_len: usize,
        include_graphics: bool,
        out_funcs: *mut *mut RawMslFuncInfo,
        out_count: *mut usize,
    ) -> bool;

    fn air2_msl_translate_function_opts(
        src: *const c_char,
        src_len: usize,
        macros: *const RawMslMacro,
        num_macros: usize,
        fn_name: *const c_char,
        allow_graphics: bool,
        max_tg_mem_bytes: u32,
        local_size_spec_id_base: u32,
        out: *mut RawMslTranslateResult,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn air2_msl_free(ptr: *mut c_void);
}

/// Discovered entry point inside an MSL source library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MslFuncInfo {
    pub name: String,
    pub fn_type: u8,
}

/// Preprocessor macro passed to MSL compilation.
#[derive(Debug, Clone, Copy)]
pub struct MslMacro<'a> {
    pub key: &'a [u8],
    pub val: &'a [u8],
}

fn map_stage_to_fn_type(stage: c_int) -> Result<u8, AirError> {
    match stage {
        MSL_STAGE_VERTEX => Ok(METALLIB_FN_VERTEX),
        MSL_STAGE_FRAGMENT => Ok(METALLIB_FN_FRAGMENT),
        MSL_STAGE_COMPUTE => Ok(METALLIB_FN_COMPUTE),
        other => Err(AirError::Backend(format!(
            "msl2glsl returned unknown stage {other}"
        ))),
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    // SAFETY: `buf` is zero-initialized and NUL-terminated.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Inspect shader entry points in an MSL source string.
pub fn inspect_msl(src: &[u8], include_graphics: bool) -> Result<Vec<MslFuncInfo>, AirError> {
    if src.is_empty() {
        return Err(AirError::InvalidInput("MSL source is empty".to_string()));
    }
    let mut raw_ptr: *mut RawMslFuncInfo = ptr::null_mut();
    let mut count: usize = 0;

    // SAFETY: `src` is valid for `src.len()` bytes; output pointers are valid.
    let ok = unsafe {
        air2_msl_list_functions(
            src.as_ptr().cast::<c_char>(),
            src.len(),
            include_graphics,
            &mut raw_ptr,
            &mut count,
        )
    };
    if !ok {
        return Err(AirError::InvalidInput(
            "failed scanning MSL source (control bytes or invalid syntax)".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(count);
    if !raw_ptr.is_null() && count > 0 {
        // SAFETY: `air2_msl_list_functions` returned `count` initialized `RawMslFuncInfo` records.
        let slice = unsafe { std::slice::from_raw_parts(raw_ptr, count) };
        for item in slice {
            // SAFETY: `item.name` is NUL-terminated by `snprintf` in `air2_msl_list_functions`.
            let name = unsafe { CStr::from_ptr(item.name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let fn_type = map_stage_to_fn_type(item.stage)?;
            out.push(MslFuncInfo { name, fn_type });
        }
    }
    if !raw_ptr.is_null() {
        // SAFETY: `raw_ptr` was allocated by `air2_msl_list_functions` and freed via `air2_msl_free`.
        unsafe { air2_msl_free(raw_ptr.cast::<c_void>()) };
    }
    Ok(out)
}

/// Translate MSL source into Vulkan 1.3 GLSL 450 in-process.
pub fn compile_msl_to_glsl(
    src: &[u8],
    macros: &[MslMacro<'_>],
    fn_name: &str,
    caps: &TargetCaps,
) -> Result<(CompiledOutput, Air2GraphicsInfo, Vec<LirTgSlot>), AirError> {
    if src.is_empty() {
        return Err(AirError::InvalidInput("MSL source is empty".to_string()));
    }
    if fn_name.is_empty() {
        return Err(AirError::InvalidInput("kernel name is empty".to_string()));
    }
    caps.validate()?;

    let c_name = CString::new(fn_name)
        .map_err(|_| AirError::InvalidInput("kernel name contains NUL byte".to_string()))?;

    let raw_macros: Vec<RawMslMacro> = macros
        .iter()
        .map(|m| RawMslMacro {
            key: if m.key.is_empty() {
                ptr::null()
            } else {
                m.key.as_ptr().cast::<c_char>()
            },
            key_len: m.key.len(),
            val: if m.val.is_empty() {
                ptr::null()
            } else {
                m.val.as_ptr().cast::<c_char>()
            },
            val_len: m.val.len(),
        })
        .collect();

    let mut raw_res = RawMslTranslateResult {
        glsl: ptr::null_mut(),
        glsl_len: 0,
        stage: 0,
        binding_mask: 0,
        readonly_mask: 0,
        texture_mask: 0,
        storage_tex_mask: 0,
        sampler_mask: 0,
        vertex_input_mask: 0,
        color_output_mask: 0,
        varying_count: 0,
        writes_depth: false,
        num_tg_slots: 0,
        tg_slots: [RawMslTgSlot::default(); MAX_TG_SLOTS],
    };
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];

    let ls_base = caps.effective_local_size_spec_id_base();
    let max_tg = caps.max_workgroup_memory;

    // SAFETY: all buffers and lengths are valid for the duration of the FFI call.
    let ok = unsafe {
        air2_msl_translate_function_opts(
            src.as_ptr().cast::<c_char>(),
            src.len(),
            if raw_macros.is_empty() {
                ptr::null()
            } else {
                raw_macros.as_ptr()
            },
            raw_macros.len(),
            c_name.as_ptr(),
            true,
            max_tg,
            ls_base,
            &mut raw_res,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };

    if !ok {
        if !raw_res.glsl.is_null() {
            // SAFETY: defensive cleanup if C populated output before erroring.
            unsafe { air2_msl_free(raw_res.glsl.cast::<c_void>()) };
        }
        let msg = c_buf_to_string(&err_buf);
        let detail = if msg.is_empty() {
            format!("failed translating MSL function '{fn_name}'")
        } else {
            msg
        };
        if detail.contains("not found in MSL library") {
            return Err(AirError::Archive(air2_core::ArchiveError::NotFound(detail)));
        }
        return Err(AirError::Backend(detail));
    }

    if raw_res.glsl.is_null() || raw_res.glsl_len == 0 {
        if !raw_res.glsl.is_null() {
            // SAFETY: allocated by `air2_msl_translate_function_opts`.
            unsafe { air2_msl_free(raw_res.glsl.cast::<c_void>()) };
        }
        return Err(AirError::Backend(
            "msl2glsl returned empty GLSL output".to_string(),
        ));
    }

    // SAFETY: `raw_res.glsl` is valid for `raw_res.glsl_len` initialized bytes.
    let glsl_bytes =
        unsafe { std::slice::from_raw_parts(raw_res.glsl.cast::<u8>(), raw_res.glsl_len) }.to_vec();
    // SAFETY: release C-allocated GLSL buffer.
    unsafe { air2_msl_free(raw_res.glsl.cast::<c_void>()) };

    let n_tg = (raw_res.num_tg_slots as usize).min(MAX_TG_SLOTS);
    let mut tg_slot_mask = 0u32;
    let tg_slots: Vec<LirTgSlot> = raw_res.tg_slots[..n_tg]
        .iter()
        .map(|s| {
            if (s.slot as usize) < MAX_TG_SLOTS {
                tg_slot_mask |= 1u32 << s.slot;
            }
            LirTgSlot {
                slot: s.slot,
                elem_size: s.elem_size,
                elem_align: s.elem_align.max(1),
                alloc_bytes: s.alloc_bytes,
                atomic: s.is_atomic != 0,
            }
        })
        .collect();

    let fn_type = map_stage_to_fn_type(raw_res.stage)?;
    let bind_group = u32::from(fn_type == METALLIB_FN_FRAGMENT);
    let ginfo = Air2GraphicsInfo {
        struct_size: std::mem::size_of::<Air2GraphicsInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        fn_type,
        _pad: [0; 3],
        bind_group,
        texture_mask: raw_res.texture_mask | raw_res.storage_tex_mask,
        sampler_mask: raw_res.sampler_mask,
        vertex_input_mask: raw_res.vertex_input_mask,
        color_output_mask: raw_res.color_output_mask,
        varying_count: raw_res.varying_count,
        writes_depth: raw_res.writes_depth,
        early_fragment_tests: false,
        writes_stencil: false,
        uses_layer: false,
        immediate_slot: 0,
        immediate_size: 0,
        accel_struct_mask: 0,
        color_input_mask: 0,
        num_tg_slots: tg_slots.len() as u32,
        tg_slot_mask,
        push_ssbo_mask: 0,
        shader_flags: 0,
    };

    Ok((
        CompiledOutput {
            bytes: glsl_bytes,
            target_format: TARGET_GLSL,
            binding_mask: raw_res.binding_mask,
            readonly_mask: raw_res.readonly_mask,
            workgroup_size: [0, 0, 0],
            entry_point: "main".to_string(),
        },
        ginfo,
        tg_slots,
    ))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        const X_OK: c_int = 1;
        let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn faccessat(dirfd: c_int, path: *const c_char, mode: c_int, flag: c_int) -> c_int;
            }
            const AT_FDCWD: c_int = -2;
            const AT_EACCESS: c_int = 0x0010;
            // SAFETY: `c_path` is a valid NUL-terminated path string.
            unsafe { faccessat(AT_FDCWD, c_path.as_ptr(), X_OK, AT_EACCESS) == 0 }
        }
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn faccessat(dirfd: c_int, path: *const c_char, mode: c_int, flag: c_int) -> c_int;
            }
            const AT_FDCWD: c_int = -100;
            const AT_EACCESS: c_int = 0x0200;
            // SAFETY: `c_path` is a valid NUL-terminated path string.
            unsafe { faccessat(AT_FDCWD, c_path.as_ptr(), X_OK, AT_EACCESS) == 0 }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            extern "C" {
                fn access(path: *const c_char, mode: c_int) -> c_int;
            }
            // SAFETY: `c_path` is a valid NUL-terminated path string.
            unsafe { access(c_path.as_ptr(), X_OK) == 0 }
        }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve_executable_path(path: &Path, cwd: Option<&Path>) -> Option<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd?.join(path)
    };
    if abs.is_absolute() && is_executable_file(&abs) {
        Some(abs)
    } else {
        None
    }
}

fn find_glslang_validator_with(
    explicit: Option<&str>,
    path_var: Option<&std::ffi::OsStr>,
    cwd: Option<&Path>,
) -> Result<PathBuf, AirError> {
    if let Some(explicit) = explicit {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            if let Some(resolved) = resolve_executable_path(p, cwd) {
                return Ok(resolved);
            }
            return Err(AirError::Unsupported(format!(
                "AIR2_GLSLANG_PATH '{}' is not an executable file",
                p.display()
            )));
        }
    }
    if let Some(path_var) = path_var {
        for dir in env::split_paths(path_var) {
            let cand = dir.join("glslangValidator");
            if let Some(resolved) = resolve_executable_path(&cand, cwd) {
                return Ok(resolved);
            }
        }
    }
    for fixed in [
        "/usr/local/bin/glslangValidator",
        "/usr/bin/glslangValidator",
    ] {
        let cand = Path::new(fixed);
        if is_executable_file(cand) {
            return Ok(cand.to_path_buf());
        }
    }
    Err(AirError::Unsupported(
        "glslangValidator not found in PATH or AIR2_GLSLANG_PATH (use AIR2_TARGET_GLSL for in-process GLSL output)".to_string(),
    ))
}

fn find_glslang_validator() -> Result<PathBuf, AirError> {
    let explicit = env::var("AIR2_GLSLANG_PATH").ok();
    let path_var = env::var_os("PATH");
    let cwd = env::current_dir().ok();
    find_glslang_validator_with(explicit.as_deref(), path_var.as_deref(), cwd.as_deref())
}

/// Returns true when a usable `glslangValidator` binary is available for MSL -> SPIR-V.
pub(crate) fn has_glslang_validator() -> bool {
    find_glslang_validator().is_ok()
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn compile_glsl_to_spirv_with_bin(
    glslang: &Path,
    glsl_bytes: &[u8],
    fn_type: u8,
) -> Result<Vec<u8>, AirError> {
    let stage_flag = match fn_type {
        METALLIB_FN_VERTEX => "vert",
        METALLIB_FN_FRAGMENT => "frag",
        METALLIB_FN_COMPUTE => "comp",
        other => {
            return Err(AirError::InvalidInput(format!(
                "unsupported shader stage id {other} for glslangValidator"
            )));
        }
    };

    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = env::temp_dir();
    let in_path = tmp_dir.join(format!("air2_msl_{pid}_{seq}.{stage_flag}"));
    let out_path = tmp_dir.join(format!("air2_msl_{pid}_{seq}.spv"));
    let _in_guard = TempFileGuard(in_path.clone());
    let _out_guard = TempFileGuard(out_path.clone());

    fs::write(&in_path, glsl_bytes)
        .map_err(|e| AirError::Backend(format!("failed writing temporary GLSL file: {e}")))?;

    let output = Command::new(glslang)
        .arg("-V")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("-S")
        .arg(stage_flag)
        .arg("-o")
        .arg(&out_path)
        .arg(&in_path)
        .output()
        .map_err(|e| {
            AirError::Backend(format!("failed executing {}: {e}", glslang.display()))
        })?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let diag = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(AirError::Backend(format!(
            "glslangValidator failed (exit {:?}): {diag}",
            output.status.code()
        )));
    }

    let spv = fs::read(&out_path)
        .map_err(|e| AirError::Backend(format!("failed reading compiled SPIR-V output: {e}")))?;
    if spv.len() < SPV_HDR_BYTES || (spv.len() & 3) != 0 {
        return Err(AirError::Backend(format!(
            "glslangValidator produced invalid SPIR-V size ({} bytes)",
            spv.len()
        )));
    }
    let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
    if magic != SPV_MAGIC {
        return Err(AirError::Backend(format!(
            "glslangValidator produced invalid SPIR-V magic 0x{magic:08x}"
        )));
    }
    Ok(spv)
}

/// Compile MSL source into Vulkan 1.3 SPIR-V via `msl2glsl` + `glslangValidator`.
pub fn compile_msl_to_spirv(
    src: &[u8],
    macros: &[MslMacro<'_>],
    fn_name: &str,
    caps: &TargetCaps,
) -> Result<(CompiledOutput, Air2GraphicsInfo, Vec<LirTgSlot>), AirError> {
    let (glsl_out, ginfo, tg_slots) = compile_msl_to_glsl(src, macros, fn_name, caps)?;
    let glslang = find_glslang_validator()?;
    let spv = compile_glsl_to_spirv_with_bin(&glslang, &glsl_out.bytes, ginfo.fn_type)?;
    Ok((
        CompiledOutput {
            bytes: spv,
            target_format: TARGET_SPIRV,
            binding_mask: glsl_out.binding_mask,
            readonly_mask: glsl_out.readonly_mask,
            workgroup_size: [0, 0, 0],
            entry_point: glsl_out.entry_point,
        },
        ginfo,
        tg_slots,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use air2_core::{TargetProfile, G18_LOCAL_SIZE_ID, LOCAL_SIZE_ID_BASE};

    const DYNAMIC_TG_MSL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void tg_vec4(
    device float4 *out [[buffer(0)]],
    threadgroup float4 *smem [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  smem[tid] = float4(float(tid));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[tid] = smem[tid];
}
kernel void tg_dual(
    device float4 *out [[buffer(0)]],
    threadgroup float4 *a [[threadgroup(0)]],
    threadgroup float4 *b [[threadgroup(1)]],
    uint tid [[thread_index_in_threadgroup]]) {
  a[tid] = float4(1.0f);
  b[tid] = float4(2.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[tid] = a[tid] + b[tid];
}
kernel void tg_mixed(
    device float4 *out [[buffer(0)]],
    threadgroup float4 *dyn [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[256];
  scratch[tid] = float(tid);
  dyn[tid] = float4(scratch[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[tid] = dyn[tid];
}
"#;

    const GRAPHICS_MSL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
struct VertexIn {
  float3 pos [[attribute(0)]];
  float2 uv [[attribute(1)]];
};
struct VertexOut {
  float4 position [[position]];
  float2 uv;
};
struct FragOut {
  float4 color0 [[color(0)]];
  float4 color1 [[color(1)]];
  float depth [[depth(any)]];
};
vertex VertexOut vs_main(VertexIn in [[stage_in]], constant float4x4 &mvp [[buffer(1)]]) {
  VertexOut o;
  o.position = mvp * float4(in.pos, 1.0f);
  o.uv = in.uv;
  return o;
}
fragment FragOut fs_main(
    VertexOut in [[stage_in]],
    texture2d<float> tex [[texture(0)]],
    sampler samp [[sampler(0)]],
    constant float4 &tint [[buffer(0)]]) {
  FragOut o;
  o.color0 = tex.sample(samp, in.uv) * tint;
  o.color1 = float4(in.uv, 0.0f, 1.0f);
  o.depth = 0.5f;
  return o;
}
kernel void cs_noop(device float *buf [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  buf[id] = SCALE_K * buf[id];
}
"#;

    #[test]
    fn dynamic_threadgroup_sizing_16k_and_32k_and_profile_spec_ids() {
        let v3d = TargetCaps::from_profile(TargetProfile::BroadcomV3d);
        assert_eq!(v3d.max_workgroup_memory, 16384);
        assert_eq!(v3d.effective_local_size_spec_id_base(), LOCAL_SIZE_ID_BASE);

        // Broadcom V3D 16 KiB: vec4 (16 B) -> 1024 elements, SpecId 65536..65538.
        let (out_16k, info_16k, tg_16k) =
            compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_vec4", &v3d).unwrap();
        let glsl_16k = String::from_utf8(out_16k.bytes).unwrap();
        assert_eq!(out_16k.target_format, TARGET_GLSL);
        assert_eq!(out_16k.binding_mask, 0x1);
        assert_eq!(info_16k.fn_type, METALLIB_FN_COMPUTE);
        assert_eq!(info_16k.num_tg_slots, 1);
        assert_eq!(info_16k.tg_slot_mask, 1);
        assert_eq!(tg_16k.len(), 1);
        assert_eq!(tg_16k[0].slot, 0);
        assert_eq!(tg_16k[0].elem_size, 16);
        assert_eq!(tg_16k[0].alloc_bytes, 16384);
        assert!(glsl_16k.contains("shared vec4 _kmtl_tg0[1024];"));
        assert!(glsl_16k.contains("local_size_x_id = 65536, local_size_y_id = 65537, local_size_z_id = 65538"));

        // 32 KiB workgroup profile: vec4 (16 B) -> 2048 elements, SpecId 1000..1002.
        let g18 = TargetCaps::from_profile(TargetProfile::HikariG18);
        assert_eq!(g18.max_workgroup_memory, 32768);
        assert_eq!(g18.effective_local_size_spec_id_base(), G18_LOCAL_SIZE_ID);
        let (out_32k, _, tg_32k) = compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_vec4", &g18).unwrap();
        let glsl_32k = String::from_utf8(out_32k.bytes).unwrap();
        assert_eq!(tg_32k.len(), 1);
        assert_eq!(tg_32k[0].alloc_bytes, 32768);
        assert!(glsl_32k.contains("shared vec4 _kmtl_tg0[2048];"));
        assert!(glsl_32k.contains("local_size_x_id = 1000, local_size_y_id = 1001, local_size_z_id = 1002"));

        // Two threadgroup params split evenly: 16 KiB -> 512 each; 32 KiB -> 1024 each.
        let (dual_16k, dual_16k_info, dual_16k_tg) =
            compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_dual", &v3d).unwrap();
        let dual_16k_s = String::from_utf8(dual_16k.bytes).unwrap();
        assert_eq!(dual_16k_info.num_tg_slots, 2);
        assert_eq!(dual_16k_info.tg_slot_mask, 0b11);
        assert_eq!(dual_16k_tg.len(), 2);
        assert_eq!(dual_16k_tg[0].alloc_bytes, 8192);
        assert_eq!(dual_16k_tg[1].alloc_bytes, 8192);
        assert!(dual_16k_s.contains("shared vec4 _kmtl_tg0[512];"));
        assert!(dual_16k_s.contains("shared vec4 _kmtl_tg1[512];"));

        let (dual_32k, _, dual_32k_tg) =
            compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_dual", &g18).unwrap();
        let dual_32k_s = String::from_utf8(dual_32k.bytes).unwrap();
        assert_eq!(dual_32k_tg[0].alloc_bytes, 16384);
        assert_eq!(dual_32k_tg[1].alloc_bytes, 16384);
        assert!(dual_32k_s.contains("shared vec4 _kmtl_tg0[1024];"));
        assert!(dual_32k_s.contains("shared vec4 _kmtl_tg1[1024];"));

        // Mixed static float[256] (1 KiB) + dynamic vec4 on 16 KiB -> 15 KiB / 16 B = 960.
        let (mixed_16k, _, mixed_tg) =
            compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_mixed", &v3d).unwrap();
        let mixed_16k_s = String::from_utf8(mixed_16k.bytes).unwrap();
        assert_eq!(mixed_tg.len(), 1);
        assert_eq!(mixed_tg[0].alloc_bytes, 960 * 16);
        assert!(mixed_16k_s.contains("shared vec4 _kmtl_tg0[960];"));
    }

    #[test]
    fn msl_inspect_macros_graphics_reflection_and_security_guards() {
        let compute_only = inspect_msl(GRAPHICS_MSL, false).unwrap();
        assert_eq!(compute_only.len(), 1);
        assert_eq!(compute_only[0].name, "cs_noop");
        assert_eq!(compute_only[0].fn_type, METALLIB_FN_COMPUTE);

        let all_fns = inspect_msl(GRAPHICS_MSL, true).unwrap();
        assert_eq!(all_fns.len(), 3);
        assert_eq!(all_fns[0], MslFuncInfo { name: "vs_main".to_string(), fn_type: METALLIB_FN_VERTEX });
        assert_eq!(all_fns[1], MslFuncInfo { name: "fs_main".to_string(), fn_type: METALLIB_FN_FRAGMENT });
        assert_eq!(all_fns[2], MslFuncInfo { name: "cs_noop".to_string(), fn_type: METALLIB_FN_COMPUTE });

        let vk = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let (vs_out, vs_info, _) = compile_msl_to_glsl(GRAPHICS_MSL, &[], "vs_main", &vk).unwrap();
        let vs_glsl = String::from_utf8(vs_out.bytes).unwrap();
        assert_eq!(vs_out.binding_mask, 1 << 1);
        assert_eq!(vs_info.fn_type, METALLIB_FN_VERTEX);
        assert_eq!(vs_info.bind_group, 0);
        assert_eq!(vs_info.vertex_input_mask, 0b11);
        assert_eq!(vs_info.varying_count, 1);
        assert!(vs_glsl.contains("layout(std430, set = 0, binding = 1)"));

        let (fs_out, fs_info, _) = compile_msl_to_glsl(GRAPHICS_MSL, &[], "fs_main", &vk).unwrap();
        let fs_glsl = String::from_utf8(fs_out.bytes).unwrap();
        assert_eq!(fs_out.binding_mask, 1);
        assert_eq!(fs_info.fn_type, METALLIB_FN_FRAGMENT);
        assert_eq!(fs_info.bind_group, 1);
        assert_eq!(fs_info.texture_mask, 1);
        assert_eq!(fs_info.sampler_mask, 1);
        assert_eq!(fs_info.color_output_mask, 0b11);
        assert_eq!(fs_info.varying_count, 1);
        assert!(fs_info.writes_depth);
        assert!(fs_glsl.contains("layout(set = 1, binding = 32) uniform texture2D _kmtl_tex0;"));
        assert!(fs_glsl.contains("layout(set = 1, binding = 48) uniform sampler _kmtl_samp0;"));

        let macros = [MslMacro { key: b"SCALE_K", val: b"2.5f" }];
        let (cs_out, _, _) = compile_msl_to_glsl(GRAPHICS_MSL, &macros, "cs_noop", &vk).unwrap();
        let cs_glsl = String::from_utf8(cs_out.bytes).unwrap();
        assert!(cs_glsl.contains("#define SCALE_K 2.5f"));

        // Function constant collision guard: SpecId 1000 rejected on SpecId-1000 profile, allowed on VulkanGeneric.
        let fc_msl = b"constant float F [[function_constant(1000)]];\nkernel void k(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = F; }\n";
        let g18 = TargetCaps::from_profile(TargetProfile::HikariG18);
        assert!(compile_msl_to_glsl(fc_msl, &[], "k", &g18).is_err());
        assert!(compile_msl_to_glsl(fc_msl, &[], "k", &vk).is_ok());

        // Security guard: arbitrary #include rejected.
        let bad_msl = b"#include \"/etc/passwd\"\nkernel void k(uint i [[thread_position_in_grid]]) {}\n";
        assert!(compile_msl_to_glsl(bad_msl, &[], "k", &vk).is_err());
    }

    #[cfg(unix)]
    fn create_unique_test_file(
        prefix: &str,
        contents: &[u8],
        mode: u32,
    ) -> (PathBuf, TempFileGuard) {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let pid = std::process::id();
        let tmp_dir = env::temp_dir();
        for attempt in 0..256u32 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = tmp_dir.join(format!("{prefix}_{pid}_{seq}_{attempt}.sh"));
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    let guard = TempFileGuard(path.clone());
                    file.write_all(contents).unwrap();
                    let mut perms = file.metadata().unwrap().permissions();
                    perms.set_mode(mode);
                    file.set_permissions(perms).unwrap();
                    drop(file);
                    return (path, guard);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create unique test file {}: {e}", path.display()),
            }
        }
        panic!("failed to allocate unique test file for {prefix}");
    }

    #[test]
    fn spirv_subprocess_helper_validates_magic_and_error_paths() {
        #[cfg(unix)]
        {
            // Minimal mock glslangValidator writing a valid 20-byte SPIR-V header to `-o <path>`.
            let script = b"#!/bin/sh\nout=''\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; else shift; fi\ndone\nprintf '\\003\\002\\043\\007\\000\\006\\001\\000\\000\\000\\000\\000\\001\\000\\000\\000\\000\\000\\000\\000' > \"$out\"\n";
            let (script_path, _guard) =
                create_unique_test_file("air2_mock_glslang", script, 0o755);

            let vk = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
            let (glsl_out, ginfo, _) =
                compile_msl_to_glsl(DYNAMIC_TG_MSL, &[], "tg_vec4", &vk).unwrap();
            let spv =
                compile_glsl_to_spirv_with_bin(&script_path, &glsl_out.bytes, ginfo.fn_type)
                    .unwrap();
            assert_eq!(spv.len(), 20);
            assert_eq!(u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]), SPV_MAGIC);
            assert!(is_executable_file(&script_path));
            assert!(!is_executable_file(&env::temp_dir()));

            // Bare relative AIR2_GLSLANG_PATH must resolve to an absolute launchable path
            // so probe and Command::new agree even when the executable is absent from PATH.
            let script_name = script_path.file_name().unwrap().to_str().unwrap();
            let resolved =
                find_glslang_validator_with(Some(script_name), None, Some(&env::temp_dir()))
                    .unwrap();
            assert!(resolved.is_absolute());
            assert_eq!(resolved, script_path);
            let spv_via_resolved =
                compile_glsl_to_spirv_with_bin(&resolved, &glsl_out.bytes, ginfo.fn_type).unwrap();
            assert_eq!(spv_via_resolved.len(), 20);

            // Relative AIR2_GLSLANG_PATH with unavailable cwd must fail closed cleanly.
            assert!(find_glslang_validator_with(Some(script_name), None, None).is_err());

            // Regular file without execute permission for the current user must fail the probe.
            let (nonexec_path, _nonexec_guard) =
                create_unique_test_file("air2_nonexec_probe", b"#!/bin/sh\n", 0o644);
            assert!(!is_executable_file(&nonexec_path));
            let nonexec_name = nonexec_path.file_name().unwrap().to_str().unwrap();
            assert!(
                find_glslang_validator_with(Some(nonexec_name), None, Some(&env::temp_dir()))
                    .is_err()
            );
        }

        // If a real glslangValidator is installed (e.g., Linux CI / Docker), verify full end-to-end SPIR-V!
        if find_glslang_validator().is_ok() {
            let g18 = TargetCaps::from_profile(TargetProfile::HikariG18);
            let (spv_out, info, _) =
                compile_msl_to_spirv(DYNAMIC_TG_MSL, &[], "tg_vec4", &g18).unwrap();
            assert_eq!(spv_out.target_format, TARGET_SPIRV);
            assert_eq!(info.fn_type, METALLIB_FN_COMPUTE);
            assert!(spv_out.bytes.len() >= SPV_HDR_BYTES);
            let magic = u32::from_le_bytes(spv_out.bytes[..4].try_into().unwrap());
            assert_eq!(magic, SPV_MAGIC);
        }
    }

    #[test]
    fn msl_bounded_slice_matching_and_recursion_limits() {
        let vk = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let base = b"kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = SCALE_K; }";

        // Slice immediately followed by forbidden extension bytes must not false-positive beyond len.
        let key_backing = b"SCALE_KGL_GOOGLE_include_directive";
        let val_backing = b"2.0fGL_ARB_shading_language_include";
        let ok_macros = [MslMacro {
            key: &key_backing[..7],
            val: &val_backing[..4],
        }];
        let (ok_out, _, _) = compile_msl_to_glsl(base, &ok_macros, "k", &vk).unwrap();
        let ok_glsl = String::from_utf8(ok_out.bytes).unwrap();
        assert!(ok_glsl.contains("#define SCALE_K 2.0f"));

        // Forbidden extension inside slice must be rejected.
        let bad_macros = [MslMacro {
            key: b"SCALE_K",
            val: b"GL_GOOGLE_include_directive",
        }];
        assert!(compile_msl_to_glsl(base, &bad_macros, "k", &vk).is_err());

        // Deeply nested saturate() exceeding recursion depth must fail closed.
        let mut deep_expr = String::from(
            "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = ",
        );
        for _ in 0..70 {
            deep_expr.push_str("saturate(");
        }
        deep_expr.push_str("out[i]");
        for _ in 0..70 {
            deep_expr.push(')');
        }
        deep_expr.push_str("; }");
        let err = compile_msl_to_glsl(deep_expr.as_bytes(), &[], "k", &vk).unwrap_err();
        assert!(err.to_string().contains("recursion depth"));

        // Deeply nested blocks must fail closed on both compile and inspect.
        let mut deep_blocks = String::from(
            "kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) ",
        );
        for _ in 0..200 {
            deep_blocks.push('{');
        }
        deep_blocks.push_str("out[i] = 1.0f;");
        for _ in 0..200 {
            deep_blocks.push('}');
        }
        assert!(compile_msl_to_glsl(deep_blocks.as_bytes(), &[], "k", &vk).is_err());
        assert!(inspect_msl(deep_blocks.as_bytes(), false).is_err());
    }
}
