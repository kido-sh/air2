// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Stable versioned C99 ABI (`libair2`) matching `include/air2.h`.
//!
//! Enforces three FFI safety invariants on every entrypoint:
//! 1. Forward-compatible versioned structs (`struct_size` + `abi_version` validation).
//! 2. Zero panics across FFI via `std::panic::catch_unwind`.
//! 3. Strict allocator ownership via `air2_result_free`, `air2_index_free`,
//!    `air2_binary_free`, and `air2_context_destroy`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

use air2_core::{
    extract_native_binary, AirError, AirPayload, ArchiveError, CompiledOutput, CompilerContext,
    Frontend, GpuArch, MetallibArchive, TargetCaps, TargetProfile, INPUT_AIR_BITCODE,
    INPUT_METALLIB, TARGET_SPIRV, TARGET_WGSL,
};
use air2_naga::{CompileOptions, WgslBackend};

pub const AIR2_ABI_VERSION: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Air2Status {
    Ok = 0,
    ErrInvalidArg = 1,
    ErrParse = 2,
    ErrNotFound = 3,
    ErrArchMismatch = 4,
    ErrCompile = 5,
    ErrUnsupported = 6,
    ErrNoFrontend = 7,
    ErrNoBackend = 8,
    ErrInternal = 9,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2TargetCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub local_size_spec_id_base: u32,
    pub max_workgroup_memory: u32,
    pub subgroup_ops: u32,
    pub subgroup_size: u32,
    pub ssbo_offset_align: u32,
    pub wgsl_workgroup_size: [u32; 3],
    pub has_float16: bool,
    pub has_bfloat16: bool,
    pub has_int16: bool,
    pub has_int8: bool,
    pub has_storage_16bit: bool,
    pub has_storage_8bit: bool,
    pub has_int64: bool,
    pub has_coop_matrix_fp16_8x8: bool,
    pub has_coop_matrix_fp32_8x8: bool,
    pub _pad: [u8; 3],
    pub reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug)]
pub struct Air2MetallibFunc {
    pub name: *mut c_char,
    pub fn_type: u8,
    pub _pad: [u8; 7],
    pub bitcode_len: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct Air2MetallibIndex {
    pub funcs: *mut Air2MetallibFunc,
    pub count: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct Air2CompileResult {
    pub data: *mut u8,
    pub data_len: usize,
    pub target_format: u32,
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub workgroup_size: [u32; 3],
    pub entry_point: *mut c_char,
}

#[repr(C)]
#[derive(Debug)]
pub struct Air2NativeBinary {
    pub code: *mut u8,
    pub code_len: usize,
    pub arch: u32,
    pub cputype: u32,
    pub cpusubtype: u32,
    pub preamble_stripped: bool,
    pub _pad: [u8; 3],
    pub macho_offset: usize,
}

pub type Air2LowerToAirFn = unsafe extern "C" fn(
    user_ctx: *mut c_void,
    input: *const u8,
    input_len: usize,
    kernel_name: *const c_char,
    out_air: *mut *mut u8,
    out_air_len: *mut usize,
    out_air_format: *mut u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status;

pub type Air2FreeAirFn = unsafe extern "C" fn(user_ctx: *mut c_void, air: *mut u8, air_len: usize);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2Frontend {
    pub struct_size: u32,
    pub abi_version: u32,
    pub name: *const c_char,
    pub input_format: u32,
    pub flags: u32,
    pub lower_to_air: Option<Air2LowerToAirFn>,
    pub free_air: Option<Air2FreeAirFn>,
    pub user_ctx: *mut c_void,
    pub reserved: [u64; 4],
}

/// Opaque session handle backed by [`CompilerContext`].
pub struct Air2Context {
    inner: CompilerContext,
}

struct CFrontendAdapter {
    name: String,
    input_format: u32,
    lower_to_air: Air2LowerToAirFn,
    free_air: Option<Air2FreeAirFn>,
    user_ctx: usize,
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
        let mut err_buf = [0 as c_char; 512];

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

fn c_buf_to_string(buf: &[c_char]) -> String {
    // SAFETY: `buf` is zero-initialized and NUL-terminated.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn write_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let max_copy = err_cap.saturating_sub(1);
    let mut n = bytes.len().min(max_copy);
    if let Some(nul) = bytes[..n].iter().position(|&b| b == 0) {
        n = nul;
    }
    // SAFETY: caller guarantees `err_buf` has `err_cap` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), err_buf, n);
        *err_buf.add(n) = 0;
    }
}

fn map_error(err: &AirError) -> Air2Status {
    match err {
        AirError::InvalidInput(_) => Air2Status::ErrInvalidArg,
        AirError::Metallib(_) | AirError::Bitstream(_) | AirError::Bitcode(_) => {
            Air2Status::ErrParse
        }
        AirError::Archive(ArchiveError::NotFound(_)) => Air2Status::ErrNotFound,
        AirError::Archive(ArchiveError::ArchMismatch { .. }) => Air2Status::ErrArchMismatch,
        AirError::Archive(ArchiveError::Malformed(_)) => Air2Status::ErrParse,
        AirError::Lower(_) | AirError::Validate(_) | AirError::Backend(_) => {
            Air2Status::ErrCompile
        }
        AirError::Unsupported(_) => Air2Status::ErrUnsupported,
        AirError::NoFrontend(_) => Air2Status::ErrNoFrontend,
        AirError::NoBackend(_) => Air2Status::ErrNoBackend,
    }
}

fn parse_caps(
    caps_ptr: *const Air2TargetCaps,
    default_profile: TargetProfile,
) -> Result<(TargetCaps, [u32; 3]), AirError> {
    if caps_ptr.is_null() {
        return Ok((TargetCaps::from_profile(default_profile), [64, 1, 1]));
    }
    // SAFETY: caller passed non-null pointer to Air2TargetCaps; check size/ABI fields first.
    let raw = unsafe { &*caps_ptr };
    if raw.struct_size as usize != std::mem::size_of::<Air2TargetCaps>() {
        return Err(AirError::InvalidInput(format!(
            "air2_target_caps_t struct_size mismatch: got {}, expected {}",
            raw.struct_size,
            std::mem::size_of::<Air2TargetCaps>()
        )));
    }
    if raw.abi_version != AIR2_ABI_VERSION {
        return Err(AirError::InvalidInput(format!(
            "air2_target_caps_t abi_version mismatch: got {}, expected {}",
            raw.abi_version, AIR2_ABI_VERSION
        )));
    }
    let tc = TargetCaps {
        local_size_spec_id_base: raw.local_size_spec_id_base,
        has_float16: raw.has_float16,
        has_bfloat16: raw.has_bfloat16,
        has_int16: raw.has_int16,
        has_int8: raw.has_int8,
        has_storage_16bit: raw.has_storage_16bit,
        has_storage_8bit: raw.has_storage_8bit,
        has_int64: raw.has_int64,
        has_coop_matrix_fp16_8x8: raw.has_coop_matrix_fp16_8x8,
        has_coop_matrix_fp32_8x8: raw.has_coop_matrix_fp32_8x8,
        max_workgroup_memory: raw.max_workgroup_memory,
        subgroup_ops: raw.subgroup_ops,
        subgroup_size: raw.subgroup_size,
        ssbo_offset_align: raw.ssbo_offset_align,
        wgsl_matrix_tier: air2_core::SubgroupMatrixTier::Auto,
    };
    tc.validate()?;
    let wg = if raw.wgsl_workgroup_size[0] > 0
        && raw.wgsl_workgroup_size[1] > 0
        && raw.wgsl_workgroup_size[2] > 0
    {
        raw.wgsl_workgroup_size
    } else {
        [64, 1, 1]
    };
    Ok((tc, wg))
}

fn parse_c_str<'a>(p: *const c_char, label: &str) -> Result<&'a str, AirError> {
    if p.is_null() {
        return Err(AirError::InvalidInput(format!("{label} is null")));
    }
    // SAFETY: caller guarantees NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| AirError::InvalidInput(format!("{label} is not valid UTF-8")))?;
    if s.is_empty() {
        return Err(AirError::InvalidInput(format!("{label} is empty")));
    }
    Ok(s)
}

fn slice_from_raw<'a>(data: *const u8, len: usize, label: &str) -> Result<&'a [u8], AirError> {
    if data.is_null() || len == 0 {
        return Err(AirError::InvalidInput(format!("{label} buffer is empty")));
    }
    // SAFETY: caller guarantees `data` is valid for `len` readable bytes.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

fn vec_to_raw_owned(mut data: Vec<u8>) -> (*mut u8, usize) {
    data.shrink_to_fit();
    let boxed = data.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    (ptr, len)
}

fn write_compile_output(out: *mut Air2CompileResult, compiled: CompiledOutput) -> Result<(), AirError> {
    if out.is_null() {
        return Err(AirError::InvalidInput("output pointer is null".to_string()));
    }
    let entry_c = CString::new(compiled.entry_point)
        .unwrap_or_else(|_| CString::new("main").expect("literal without NUL"));
    let (ptr, len) = vec_to_raw_owned(compiled.bytes);
    // SAFETY: caller guarantees `out` is a valid writable `Air2CompileResult`.
    unsafe {
        *out = Air2CompileResult {
            data: ptr,
            data_len: len,
            target_format: compiled.target_format,
            binding_mask: compiled.binding_mask,
            readonly_mask: compiled.readonly_mask,
            workgroup_size: compiled.workgroup_size,
            entry_point: entry_c.into_raw(),
        };
    }
    Ok(())
}

fn guard_ffi<F>(err_buf: *mut c_char, err_cap: usize, f: F) -> Air2Status
where
    F: FnOnce() -> Result<(), AirError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => Air2Status::Ok,
        Ok(Err(e)) => {
            write_err(err_buf, err_cap, &e.to_string());
            map_error(&e)
        }
        Err(_) => {
            write_err(err_buf, err_cap, "internal compiler panic trapped at FFI boundary");
            Air2Status::ErrInternal
        }
    }
}

fn compile_spirv_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<CompiledOutput, AirError> {
    #[cfg(feature = "llvm")]
    {
        let compiled = if is_metallib {
            air2_llvm::compile_metallib_to_spirv(input, kernel_name, caps)?
        } else {
            air2_llvm::compile_bitcode_to_spirv(input, kernel_name, caps)?
        };
        Ok(CompiledOutput {
            bytes: compiled.to_bytes(),
            target_format: TARGET_SPIRV,
            binding_mask: compiled.binding_mask,
            readonly_mask: compiled.readonly_mask,
            workgroup_size: [0, 0, 0],
            entry_point: "main".to_string(),
        })
    }
    #[cfg(not(feature = "llvm"))]
    {
        let _ = (input, is_metallib, kernel_name, caps);
        Err(AirError::Unsupported(
            "air2 was built without the llvm SPIR-V backend feature".to_string(),
        ))
    }
}

fn compile_wgsl_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
) -> Result<CompiledOutput, AirError> {
    let mut opts = CompileOptions {
        workgroup_size: wg,
        ..Default::default()
    };
    if caps.max_workgroup_memory > 0 {
        opts.dynamic_threadgroup_bytes = opts
            .dynamic_threadgroup_bytes
            .min(caps.max_workgroup_memory);
    }
    let compiled = if is_metallib {
        air2_naga::compile_metallib_kernel_to_wgsl(input, kernel_name, &opts)?
    } else {
        air2_naga::compile_bitcode_kernel_to_wgsl(input, kernel_name, &opts)?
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

#[no_mangle]
pub extern "C" fn air2_abi_version() -> u32 {
    AIR2_ABI_VERSION
}

/// # Safety
/// `caps` must be a valid writable pointer to an `Air2TargetCaps` struct.
#[no_mangle]
pub unsafe extern "C" fn air2_caps_init_preset(caps: *mut Air2TargetCaps, profile: u32) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if caps.is_null() {
            return Err(AirError::InvalidInput("caps pointer is null".to_string()));
        }
        let prof = TargetProfile::from_u32(profile).ok_or_else(|| {
            AirError::InvalidInput(format!("unknown target profile id {profile}"))
        })?;
        let tc = TargetCaps::from_profile(prof);
        // SAFETY: caller passed valid writable pointer to Air2TargetCaps.
        unsafe {
            *caps = Air2TargetCaps {
                struct_size: std::mem::size_of::<Air2TargetCaps>() as u32,
                abi_version: AIR2_ABI_VERSION,
                local_size_spec_id_base: tc.local_size_spec_id_base,
                max_workgroup_memory: tc.max_workgroup_memory,
                subgroup_ops: tc.subgroup_ops,
                subgroup_size: tc.subgroup_size,
                ssbo_offset_align: tc.ssbo_offset_align,
                wgsl_workgroup_size: [64, 1, 1],
                has_float16: tc.has_float16,
                has_bfloat16: tc.has_bfloat16,
                has_int16: tc.has_int16,
                has_int8: tc.has_int8,
                has_storage_16bit: tc.has_storage_16bit,
                has_storage_8bit: tc.has_storage_8bit,
                has_int64: tc.has_int64,
                has_coop_matrix_fp16_8x8: tc.has_coop_matrix_fp16_8x8,
                has_coop_matrix_fp32_8x8: tc.has_coop_matrix_fp32_8x8,
                _pad: [0; 3],
                reserved: [0; 8],
            };
        }
        Ok(())
    })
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
/// `idx` must be null or point to an index populated by `air2_metallib_inspect`.
#[no_mangle]
pub unsafe extern "C" fn air2_index_free(idx: *mut Air2MetallibIndex) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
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
        let res = compile_spirv_impl(data, true, name, &tc)?;
        write_compile_output(out, res)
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
        let res = compile_spirv_impl(data, false, name, &tc)?;
        write_compile_output(out, res)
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
        let res = compile_wgsl_impl(data, true, name, &tc, wg)?;
        write_compile_output(out, res)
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
        let res = compile_wgsl_impl(data, false, name, &tc, wg)?;
        write_compile_output(out, res)
    })
}

fn zero_result(out: *mut Air2CompileResult) {
    if !out.is_null() {
        // SAFETY: caller passed writable result struct.
        unsafe {
            *out = Air2CompileResult {
                data: ptr::null_mut(),
                data_len: 0,
                target_format: 0,
                binding_mask: 0,
                readonly_mask: 0,
                workgroup_size: [0, 0, 0],
                entry_point: ptr::null_mut(),
            };
        }
    }
}

/// # Safety
/// `res` must be null or point to a result populated by an `air2_compile_*` function.
#[no_mangle]
pub unsafe extern "C" fn air2_result_free(res: *mut Air2CompileResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if res.is_null() {
            return;
        }
        // SAFETY: buffers were allocated by `write_compile_output`.
        unsafe {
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
        let ctx = CompilerContext::new();
        let _ = ctx.register_backend(Arc::new(WgslBackend::default()));
        #[cfg(feature = "llvm")]
        {
            let _ = ctx.register_backend(Arc::new(air2_llvm::SpirvBackend));
        }
        Box::into_raw(Box::new(Air2Context { inner: ctx }))
    }));
    res.unwrap_or(ptr::null_mut())
}

/// # Safety
/// `ctx` must be null or a pointer returned by `air2_context_create`.
#[no_mangle]
pub unsafe extern "C" fn air2_context_destroy(ctx: *mut Air2Context) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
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
        let lower_fn = fe
            .lower_to_air
            .ok_or_else(|| AirError::InvalidInput("frontend lower_to_air callback is null".to_string()))?;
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

        // If WGSL custom workgroup size was specified in caps, honor it cleanly.
        if target_format == TARGET_WGSL && wg != [64, 1, 1] {
            let ctx_ref = unsafe { &(*ctx).inner };
            if (input_format == INPUT_METALLIB || input_format == INPUT_AIR_BITCODE)
                && !ctx_ref.has_frontend(input_format)
            {
                let res = compile_wgsl_impl(data, input_format == INPUT_METALLIB, name, &tc, wg)?;
                return write_compile_output(out, res);
            }
        }

        // SAFETY: `ctx` is validated non-null and internally synchronized via RwLock.
        let compiled = unsafe {
            (*ctx)
                .inner
                .compile(data, input_format, target_format, name, &tc)?
        };
        write_compile_output(out, compiled)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_init_and_struct_size_validation_work() {
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        let st = unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::HikariG18 as u32) };
        assert_eq!(st, Air2Status::Ok);
        let mut caps = unsafe { caps.assume_init() };
        assert_eq!(caps.abi_version, AIR2_ABI_VERSION);
        assert_eq!(caps.local_size_spec_id_base, 1000);
        assert!(caps.has_bfloat16);

        // Corrupt struct_size -> cleanly rejected.
        caps.struct_size = 4;
        assert!(parse_caps(&caps, TargetProfile::VulkanGeneric).is_err());
    }
}
