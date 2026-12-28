// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Stable versioned C99 ABI (`libair2`) matching `include/air2.h`.
//!
//! Enforces three FFI safety invariants on every entrypoint:
//! 1. Forward-compatible versioned structs (`struct_size` + `abi_version` validation).
//! 2. Zero panics across FFI via `std::panic::catch_unwind`.
//! 3. Strict allocator ownership via `air2_result_free`, `air2_index_free`,
//!    `air2_binary_free`, and `air2_context_destroy`.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

mod msl;

use air2_core::{
    detect_air_entry_stage, extract_native_binary, parse_air_entry, unwrap_bitcode_slice, AirError,
    AirPayload, ArchiveError, Backend, CompiledOutput, CompilerContext, Frontend, GpuArch,
    MetallibArchive, ShaderArgKind, ShaderStageKind, TargetCaps, TargetProfile, AIRN_MAGIC,
    AIRN_SPV_COMPAT_VERSION, G18_LOCAL_SIZE_ID, INPUT_AIR_BITCODE, INPUT_ATT_BIND_BASE,
    INPUT_METALLIB, INPUT_MSL_SOURCE, LOCAL_SIZE_ID_BASE, MAX_FC_SPEC_ID, MAX_IMMEDIATE_BYTES,
    METALLIB_FN_COMPUTE, PTR_TAG_BYTES, PTR_TAG_FN, PTR_TAG_LUT, PTR_TAG_TG,
    ROOT_BLOCK_ALIGNED_BYTES, ROOT_BLOCK_BYTES, ROOT_PUSH_CONST_BYTES, SAMP_BIND_BASE,
    TARGET_AIRN, TARGET_GLSL, TARGET_SPIRV, TARGET_SPIRV_BDA, TARGET_WGSL, TEX_BIND_BASE,
};
use air2_lower::{inspect_input_dynamic_tg_slots, LirTgSlot, MAX_TG_SLOTS};
use air2_naga::{CompileOptions, GraphicsReflection, ImmediateBufferInfo, WgslBackend};
use air2_nir::AirnBackend;
use air2_spirv::SpirvBdaBackend;

pub const AIR2_ABI_VERSION: u32 = 1;

pub const TARGET_BIT_SPIRV: u32 = 1 << (TARGET_SPIRV - 1);
pub const TARGET_BIT_WGSL: u32 = 1 << (TARGET_WGSL - 1);
pub const TARGET_BIT_GLSL: u32 = 1 << (TARGET_GLSL - 1);
pub const TARGET_BIT_AIRN: u32 = 1 << (TARGET_AIRN - 1);
pub const TARGET_BIT_SPIRV_BDA: u32 = 1 << (TARGET_SPIRV_BDA - 1);

const DEF_WG_SIZE: [u32; 3] = [64, 1, 1];
const ERR_BUF_CAP: usize = 512;

// Compile-time parity checks against canonical shader ABI constants in `include/air2.h`.
const _: () = {
    assert!(TEX_BIND_BASE == 32);
    assert!(SAMP_BIND_BASE == 48);
    assert!(INPUT_ATT_BIND_BASE == 64);
    assert!(LOCAL_SIZE_ID_BASE == 65536);
    assert!(G18_LOCAL_SIZE_ID == 1000);
    assert!(MAX_FC_SPEC_ID == 65535);
    assert!(MAX_IMMEDIATE_BYTES == 256);
    assert!(PTR_TAG_BYTES == 0x8000_0000);
    assert!(PTR_TAG_TG == 0x4000_0000);
    assert!(PTR_TAG_FN == 0x2000_0000);
    assert!(PTR_TAG_LUT == 0x1000_0000);
    assert!(MAX_TG_SLOTS == 32);
    assert!(TARGET_AIRN == 4);
    assert!(TARGET_SPIRV_BDA == 5);
    assert!(TARGET_BIT_SPIRV == 1 << 0);
    assert!(TARGET_BIT_WGSL == 1 << 1);
    assert!(TARGET_BIT_GLSL == 1 << 2);
    assert!(TARGET_BIT_AIRN == 1 << 3);
    assert!(TARGET_BIT_SPIRV_BDA == 1 << 4);
    assert!(AIRN_MAGIC == 0x4E52_4941);
    assert!(AIRN_SPV_COMPAT_VERSION == 0x0001_0500);
    assert!(ROOT_PUSH_CONST_BYTES == 16);
    assert!(ROOT_BLOCK_BYTES == 1296);
    assert!(ROOT_BLOCK_ALIGNED_BYTES == 1344);
    assert!(std::mem::size_of::<Air2TgSlotInfo>() == 32);
    assert!(std::mem::align_of::<Air2TgSlotInfo>() == 4);
    assert!(std::mem::size_of::<Air2GraphicsInfo>() == 72);
};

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
    pub has_ray_query: bool,
    pub has_subgroup_extended_types: bool,
    pub has_stencil_export: bool,
    pub max_immediate_bytes: u32,
    pub reserved: [u32; 7],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2MslMacro {
    pub key: *const c_char,
    pub key_len: usize,
    pub val: *const c_char,
    pub val_len: usize,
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
#[derive(Debug, Clone, Copy)]
pub struct Air2GraphicsInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub fn_type: u8,
    pub _pad: [u8; 3],
    pub bind_group: u32,
    pub texture_mask: u32,
    pub sampler_mask: u32,
    pub vertex_input_mask: u32,
    pub color_output_mask: u32,
    pub varying_count: u32,
    pub writes_depth: bool,
    pub early_fragment_tests: bool,
    pub writes_stencil: bool,
    pub uses_layer: bool,
    pub immediate_slot: u32,
    pub immediate_size: u32,
    pub accel_struct_mask: u32,
    pub color_input_mask: u32,
    pub num_tg_slots: u32,
    pub tg_slot_mask: u32,
    pub reserved: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Air2TgSlotInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub slot: u32,
    pub elem_size: u32,
    pub elem_align: u32,
    pub alloc_bytes: u32,
    pub atomic: bool,
    pub _pad: [u8; 3],
    pub reserved: [u32; 1],
}

#[derive(Debug, Clone)]
struct ResultReflectionMeta {
    info: Air2GraphicsInfo,
    tg_slots: Vec<Air2TgSlotInfo>,
}

fn result_meta_table() -> &'static Mutex<HashMap<usize, ResultReflectionMeta>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, ResultReflectionMeta>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn tg_slot_info_from_lir(s: &LirTgSlot) -> Air2TgSlotInfo {
    Air2TgSlotInfo {
        struct_size: std::mem::size_of::<Air2TgSlotInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        slot: s.slot,
        elem_size: s.elem_size,
        elem_align: s.elem_align,
        alloc_bytes: s.alloc_bytes,
        atomic: s.atomic,
        _pad: [0; 3],
        reserved: [0; 1],
    }
}

fn tg_slot_mask_from_lir(slots: &[LirTgSlot]) -> u32 {
    let mut mask = 0u32;
    for s in slots {
        if (s.slot as usize) < MAX_TG_SLOTS {
            mask |= 1u32 << s.slot;
        }
    }
    mask
}

fn graphics_info_from_reflection(
    g: &GraphicsReflection,
    imm: Option<ImmediateBufferInfo>,
    tg_slots: &[LirTgSlot],
) -> Air2GraphicsInfo {
    let (immediate_slot, immediate_size) = match imm {
        Some(info) => (info.slot, info.size_bytes),
        None => (0, 0),
    };
    Air2GraphicsInfo {
        struct_size: std::mem::size_of::<Air2GraphicsInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        fn_type: g.stage.to_fn_type(),
        _pad: [0; 3],
        bind_group: g.bind_group,
        texture_mask: g.texture_mask(),
        sampler_mask: g.sampler_mask(),
        vertex_input_mask: g.vertex_input_mask(),
        color_output_mask: g.color_output_mask(),
        varying_count: g.varyings.len() as u32,
        writes_depth: g.writes_depth,
        early_fragment_tests: g.early_fragment_tests,
        writes_stencil: g.writes_stencil,
        uses_layer: g.uses_layer,
        immediate_slot,
        immediate_size,
        accel_struct_mask: g.accel_struct_mask(),
        color_input_mask: g.color_input_mask(),
        num_tg_slots: tg_slots.len() as u32,
        tg_slot_mask: tg_slot_mask_from_lir(tg_slots),
        reserved: [0; 2],
    }
}

fn default_compute_graphics_info(tg_slots: &[LirTgSlot]) -> Air2GraphicsInfo {
    Air2GraphicsInfo {
        struct_size: std::mem::size_of::<Air2GraphicsInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        fn_type: METALLIB_FN_COMPUTE,
        _pad: [0; 3],
        bind_group: 0,
        texture_mask: 0,
        sampler_mask: 0,
        vertex_input_mask: 0,
        color_output_mask: 0,
        varying_count: 0,
        writes_depth: false,
        early_fragment_tests: false,
        writes_stencil: false,
        uses_layer: false,
        immediate_slot: 0,
        immediate_size: 0,
        accel_struct_mask: 0,
        color_input_mask: 0,
        num_tg_slots: tg_slots.len() as u32,
        tg_slot_mask: tg_slot_mask_from_lir(tg_slots),
        reserved: [0; 2],
    }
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
        return Ok((TargetCaps::from_profile(default_profile), DEF_WG_SIZE));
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
        has_ray_query: raw.has_ray_query,
        has_subgroup_extended_types: raw.has_subgroup_extended_types,
        has_stencil_export: raw.has_stencil_export,
        max_workgroup_memory: raw.max_workgroup_memory,
        subgroup_ops: raw.subgroup_ops,
        subgroup_size: raw.subgroup_size,
        ssbo_offset_align: raw.ssbo_offset_align,
        max_immediate_bytes: raw.max_immediate_bytes,
        wgsl_matrix_tier: air2_core::SubgroupMatrixTier::Auto,
    };
    tc.validate()?;
    let wg = if raw.wgsl_workgroup_size[0] > 0
        && raw.wgsl_workgroup_size[1] > 0
        && raw.wgsl_workgroup_size[2] > 0
    {
        raw.wgsl_workgroup_size
    } else {
        DEF_WG_SIZE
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
    write_compile_output_with_meta(out, compiled, None)
}

fn write_compile_output_with_meta(
    out: *mut Air2CompileResult,
    compiled: CompiledOutput,
    meta: Option<ResultReflectionMeta>,
) -> Result<(), AirError> {
    if out.is_null() {
        return Err(AirError::InvalidInput("output pointer is null".to_string()));
    }
    let entry_c = CString::new(compiled.entry_point)
        .unwrap_or_else(|_| CString::new("main").expect("literal without NUL"));
    let (ptr, len) = vec_to_raw_owned(compiled.bytes);
    if let Some(m) = meta {
        if !ptr.is_null() {
            if let Ok(mut tbl) = result_meta_table().lock() {
                tbl.insert(ptr as usize, m);
            }
        }
    }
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

fn write_tg_slots_out(
    slots: &[Air2TgSlotInfo],
    out_slots: *mut Air2TgSlotInfo,
    max_slots: usize,
    out_num_slots: *mut usize,
) -> Result<(), AirError> {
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
    // SAFETY: validated non-null writable pointer.
    unsafe {
        *out_num_slots = slots.len();
    }
    if out_slots.is_null() {
        return Ok(());
    }
    if max_slots < slots.len() {
        return Err(AirError::InvalidInput(format!(
            "out_slots capacity {max_slots} is smaller than required {} dynamic threadgroup slots",
            slots.len()
        )));
    }
    if !slots.is_empty() {
        // SAFETY: caller guarantees `out_slots` has space for at least `max_slots >= slots.len()` items.
        unsafe {
            ptr::copy_nonoverlapping(slots.as_ptr(), out_slots, slots.len());
        }
    }
    Ok(())
}

fn detect_shader_stage(input: &[u8], is_metallib: bool, name: &str) -> Option<ShaderStageKind> {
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
struct ComputeRoutingHints {
    uses_texture_or_sampler: bool,
    uses_ray_query: bool,
    uses_visible_functions: bool,
    uses_simdgroup_matrix: bool,
    uses_subgroup_ops: bool,
}

fn inspect_compute_routing(input: &[u8], is_metallib: bool, name: &str) -> ComputeRoutingHints {
    let mut hints = ComputeRoutingHints::default();
    let bc = if is_metallib {
        let Ok(archive) = MetallibArchive::parse(input) else {
            return hints;
        };
        let Some(mf) = archive
            .find_compute(name)
            .or_else(|| archive.find_function(name))
        else {
            return hints;
        };
        mf.bitcode
    } else {
        input
    };
    let Ok(raw) = unwrap_bitcode_slice(bc) else {
        return hints;
    };
    let Ok(air) = air2_core::bitcode::parse_bitcode(raw) else {
        return hints;
    };
    if let Ok(entry) = parse_air_entry(&air, name, Some(ShaderStageKind::Compute)) {
        hints.uses_texture_or_sampler = entry
            .args
            .iter()
            .any(|a| matches!(a, ShaderArgKind::Texture(_) | ShaderArgKind::Sampler(_)));
        hints.uses_ray_query = entry
            .args
            .iter()
            .any(|a| matches!(a, ShaderArgKind::AccelerationStructure(_)));
        hints.uses_subgroup_ops = entry.args.iter().any(|a| {
            matches!(
                a,
                ShaderArgKind::Builtin(
                    air2_core::air_ir::AirBuiltin::SubgroupLocalInvocationId
                        | air2_core::air_ir::AirBuiltin::SubgroupSize
                        | air2_core::air_ir::AirBuiltin::SubgroupId
                        | air2_core::air_ir::AirBuiltin::NumSubgroups
                )
            )
        });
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
    hints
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

fn choose_spirv_backend(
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
    // Keep simdgroup_matrix and non-32-lane / no-Int64 subgroup compute kernels on the LLVM
    // SPIR-V backend when available so cooperative-matrix lowering, 16/64/128-lane emulation,
    // and no-Int64 ballot narrowing are preserved instead of opportunistic push-constant routing.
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

fn spirv_compile_options_from_caps(
    stage: Option<ShaderStageKind>,
    caps: &TargetCaps,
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
        ..Default::default()
    };
    opts.apply_spirv_target_caps(caps);
    opts
}

fn compile_spirv_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let stage = detect_shader_stage(input, is_metallib, kernel_name);
    let hints = if stage == Some(ShaderStageKind::Compute) {
        inspect_compute_routing(input, is_metallib, kernel_name)
    } else {
        ComputeRoutingHints::default()
    };
    if hints.uses_ray_query && !caps.has_ray_query {
        return Err(AirError::Unsupported(
            "shader uses raytracing queries but target caps.has_ray_query is false".to_string(),
        ));
    }

    let choice = choose_spirv_backend(stage, hints, caps, cfg!(feature = "llvm"));
    let mut fallback_reason = RoutingFallbackReason::None;

    if matches!(
        choice,
        SpirvBackendChoice::NagaRequired
            | SpirvBackendChoice::NagaImmediatePreferred
            | SpirvBackendChoice::NagaOnlyNoLlvm
    ) {
        let opts = spirv_compile_options_from_caps(stage, caps);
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

struct HybridSpirvBackend;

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
        let (out, _) = compile_spirv_impl(air, is_metallib, kernel_name, caps)?;
        Ok(out)
    }
}

fn compile_wgsl_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
    wg: [u32; 3],
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let mut opts = CompileOptions {
        workgroup_size: wg,
        max_immediate_bytes: caps.max_immediate_bytes,
        matrix_tier: caps.wgsl_matrix_tier.resolve(caps),
        allow_stencil_export: false,
        ..Default::default()
    };
    if caps.max_workgroup_memory > 0 {
        opts.max_workgroup_memory = caps.max_workgroup_memory;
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
    let ginfo = graphics_info_from_reflection(
        &compiled.graphics,
        compiled.immediate_buffer,
        &compiled.tg_slots,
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

fn compile_airn_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let compiled = if is_metallib {
        air2_nir::compile_metallib_to_airn(input, kernel_name, caps)?
    } else {
        air2_nir::compile_bitcode_to_airn(input, kernel_name, caps)?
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

fn compile_spirv_bda_impl(
    input: &[u8],
    is_metallib: bool,
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<(CompiledOutput, ResultReflectionMeta), AirError> {
    let compiled = if is_metallib {
        air2_spirv::compile_metallib_to_spirv_bda(input, kernel_name, caps)?
    } else {
        air2_spirv::compile_bitcode_to_spirv_bda(input, kernel_name, caps)?
    };
    let ginfo = default_compute_graphics_info(&compiled.tg_slots);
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

fn builtin_supported_targets(input_format: u32) -> u32 {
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

fn target_format_to_bit(target_format: u32) -> u32 {
    match target_format {
        TARGET_SPIRV => TARGET_BIT_SPIRV,
        TARGET_WGSL => TARGET_BIT_WGSL,
        TARGET_GLSL => TARGET_BIT_GLSL,
        TARGET_AIRN => TARGET_BIT_AIRN,
        TARGET_SPIRV_BDA => TARGET_BIT_SPIRV_BDA,
        _ => 0,
    }
}

#[no_mangle]
pub extern "C" fn air2_abi_version() -> u32 {
    AIR2_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn air2_supported_targets(input_format: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| builtin_supported_targets(input_format))).unwrap_or(0)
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
                reserved: [0; 7],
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
        let (res, meta) = compile_spirv_impl(data, true, name, &tc)?;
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
        let (res, meta) = compile_spirv_impl(data, false, name, &tc)?;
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
        let (res, meta) = compile_wgsl_impl(data, true, name, &tc, wg)?;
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
        let (res, meta) = compile_wgsl_impl(data, false, name, &tc, wg)?;
        write_compile_output_with_meta(out, res, Some(meta))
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
        let _ = ctx.register_backend(Arc::new(HybridSpirvBackend));
        let _ = ctx.register_backend(Arc::new(AirnBackend));
        let _ = ctx.register_backend(Arc::new(SpirvBdaBackend));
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

        // When compiling built-in AIR/metallib without a custom frontend override,
        // use the direct built-in paths so graphics reflection metadata and custom WGSL
        // workgroup sizes are preserved in `air2_result_get_graphics_info`.
        let ctx_ref = unsafe { &(*ctx).inner };
        if (input_format == INPUT_METALLIB || input_format == INPUT_AIR_BITCODE)
            && !ctx_ref.has_frontend(input_format)
        {
            if target_format == TARGET_WGSL {
                let (res, meta) =
                    compile_wgsl_impl(data, input_format == INPUT_METALLIB, name, &tc, wg)?;
                return write_compile_output_with_meta(out, res, Some(meta));
            }
            if target_format == TARGET_SPIRV {
                let (res, meta) =
                    compile_spirv_impl(data, input_format == INPUT_METALLIB, name, &tc)?;
                return write_compile_output_with_meta(out, res, Some(meta));
            }
            if target_format == TARGET_AIRN {
                let (res, meta) =
                    compile_airn_impl(data, input_format == INPUT_METALLIB, name, &tc)?;
                return write_compile_output_with_meta(out, res, Some(meta));
            }
            if target_format == TARGET_SPIRV_BDA {
                let (res, meta) =
                    compile_spirv_bda_impl(data, input_format == INPUT_METALLIB, name, &tc)?;
                return write_compile_output_with_meta(out, res, Some(meta));
            }
        }

        // Built-in MSL source frontend (when no custom AIR-emitting MSL frontend is registered).
        if input_format == INPUT_MSL_SOURCE && !ctx_ref.has_frontend(INPUT_MSL_SOURCE) {
            if target_format == TARGET_GLSL {
                let (res, ginfo, lir_tg_slots) = msl::compile_msl_to_glsl(data, &[], name, &tc)?;
                let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
                return write_compile_output_with_meta(
                    out,
                    res,
                    Some(ResultReflectionMeta {
                        info: ginfo,
                        tg_slots,
                    }),
                );
            }
            if target_format == TARGET_SPIRV {
                let (res, ginfo, lir_tg_slots) = msl::compile_msl_to_spirv(data, &[], name, &tc)?;
                let tg_slots = lir_tg_slots.iter().map(tg_slot_info_from_lir).collect();
                return write_compile_output_with_meta(
                    out,
                    res,
                    Some(ResultReflectionMeta {
                        info: ginfo,
                        tg_slots,
                    }),
                );
            }
            return Err(AirError::Unsupported(format!(
                "built-in MSL frontend supports AIR2_TARGET_GLSL and AIR2_TARGET_SPIRV (got target 0x{target_format:x})"
            )));
        }

        // If a registered custom frontend produces AIR for a built-in target (WGSL/SPIR-V),
        // route through the built-in compiler path so graphics & threadgroup reflection metadata
        // remain available via air2_result_get_graphics_info / air2_result_get_tg_slots.
        if matches!(
            target_format,
            TARGET_WGSL | TARGET_SPIRV | TARGET_AIRN | TARGET_SPIRV_BDA
        ) && ctx_ref.has_frontend(input_format)
        {
            tc.validate()?;
            if let Some(air) = ctx_ref.lower_with_frontend(data, input_format, name)? {
                let is_metallib = air.format == INPUT_METALLIB;
                if target_format == TARGET_WGSL {
                    let (res, meta) = compile_wgsl_impl(&air.data, is_metallib, name, &tc, wg)?;
                    return write_compile_output_with_meta(out, res, Some(meta));
                }
                if target_format == TARGET_AIRN {
                    let (res, meta) = compile_airn_impl(&air.data, is_metallib, name, &tc)?;
                    return write_compile_output_with_meta(out, res, Some(meta));
                }
                if target_format == TARGET_SPIRV_BDA {
                    let (res, meta) = compile_spirv_bda_impl(&air.data, is_metallib, name, &tc)?;
                    return write_compile_output_with_meta(out, res, Some(meta));
                }
                let (res, meta) = compile_spirv_impl(&air.data, is_metallib, name, &tc)?;
                return write_compile_output_with_meta(out, res, Some(meta));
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
    use air2_core::{METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX};

    #[test]
    fn preset_init_and_struct_size_validation_work() {
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        let st = unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::HikariG18 as u32) };
        assert_eq!(st, Air2Status::Ok);
        let mut caps = unsafe { caps.assume_init() };
        assert_eq!(caps.abi_version, AIR2_ABI_VERSION);
        assert_eq!(caps.local_size_spec_id_base, G18_LOCAL_SIZE_ID);
        assert!(caps.has_bfloat16);

        // Corrupt struct_size -> cleanly rejected.
        caps.struct_size = 4;
        assert!(parse_caps(&caps, TargetProfile::VulkanGeneric).is_err());
    }

    #[test]
    fn capi_graphics_wgsl_spirv_and_reflection_info_work() {
        const GFX_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_graphics_shaders.metallib");

        let mut err = [0 as c_char; 512];
        let mut idx = Air2MetallibIndex {
            funcs: ptr::null_mut(),
            count: 0,
        };
        let st = unsafe {
            air2_metallib_inspect(
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                &mut idx,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(st, Air2Status::Ok);
        assert_eq!(idx.count, 6);
        let funcs = unsafe { std::slice::from_raw_parts(idx.funcs, idx.count) };
        let vertex_count = funcs
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_VERTEX)
            .count();
        let fragment_count = funcs
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_FRAGMENT)
            .count();
        let compute_count = funcs
            .iter()
            .filter(|f| f.fn_type == METALLIB_FN_COMPUTE)
            .count();
        assert_eq!(vertex_count, 2);
        assert_eq!(fragment_count, 3);
        assert_eq!(compute_count, 1);
        unsafe { air2_index_free(&mut idx) };

        // 1. Vertex shader -> WGSL + SPIR-V + air2_result_get_graphics_info.
        let mut vk_caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(vk_caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32)
            },
            Air2Status::Ok
        );
        let vk_caps = unsafe { vk_caps.assume_init() };

        let cname_vs = CString::new("cube_vertex").unwrap();
        let mut vs_spv = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        let st = unsafe {
            air2_compile_metallib_spirv(
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                cname_vs.as_ptr(),
                &vk_caps,
                vs_spv.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(st, Air2Status::Ok);
        let mut vs_spv = unsafe { vs_spv.assume_init() };
        assert_eq!(vs_spv.target_format, TARGET_SPIRV);
        assert!(vs_spv.data_len >= 20 && vs_spv.data_len % 4 == 0);
        const SPV_MAGIC: u32 = 0x0723_0203;
        let magic = unsafe { std::slice::from_raw_parts(vs_spv.data, 4) };
        assert_eq!(u32::from_le_bytes(magic.try_into().unwrap()), SPV_MAGIC);
        assert_eq!(vs_spv.binding_mask, 1);

        let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&vs_spv, ginfo.as_mut_ptr()) },
            Air2Status::Ok
        );
        let ginfo = unsafe { ginfo.assume_init() };
        assert_eq!(ginfo.struct_size as usize, std::mem::size_of::<Air2GraphicsInfo>());
        assert_eq!(ginfo.abi_version, AIR2_ABI_VERSION);
        assert_eq!(ginfo.fn_type, METALLIB_FN_VERTEX);
        assert_eq!(ginfo.bind_group, 0);
        assert_eq!(ginfo.vertex_input_mask, 0b111);
        assert_eq!(ginfo.varying_count, 2);
        assert_eq!(ginfo.texture_mask, 0);
        assert_eq!(ginfo.sampler_mask, 0);

        let stale_ptr = vs_spv.data;
        unsafe { air2_result_free(&mut vs_spv) };
        assert!(vs_spv.data.is_null());
        // Side-table entry must be cleaned up after air2_result_free.
        let fake_stale = Air2CompileResult {
            data: stale_ptr,
            data_len: 0,
            target_format: TARGET_SPIRV,
            binding_mask: 0,
            readonly_mask: 0,
            workgroup_size: [0; 3],
            entry_point: ptr::null_mut(),
        };
        let mut stale_info = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&fake_stale, stale_info.as_mut_ptr()) },
            Air2Status::ErrNotFound
        );

        // 2. Fragment shader with texture + sampler via air2_context_compile (both WGSL and SPIR-V).
        let ctx = air2_context_create();
        assert!(!ctx.is_null());
        let cname_fs = CString::new("textured_quad_fragment").unwrap();

        let mut fs_wgsl = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        let st = unsafe {
            air2_context_compile(
                ctx,
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                INPUT_METALLIB,
                TARGET_WGSL,
                cname_fs.as_ptr(),
                ptr::null(),
                fs_wgsl.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(st, Air2Status::Ok);
        let mut fs_wgsl = unsafe { fs_wgsl.assume_init() };
        let wgsl_text = std::str::from_utf8(unsafe {
            std::slice::from_raw_parts(fs_wgsl.data, fs_wgsl.data_len)
        })
        .unwrap();
        assert!(wgsl_text.contains("@fragment"));
        assert!(wgsl_text.contains("@group(1) @binding(32)"));
        assert!(wgsl_text.contains("@group(1) @binding(48)"));
        let mut fs_info = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&fs_wgsl, fs_info.as_mut_ptr()) },
            Air2Status::Ok
        );
        let fs_info = unsafe { fs_info.assume_init() };
        assert_eq!(fs_info.fn_type, METALLIB_FN_FRAGMENT);
        assert_eq!(fs_info.bind_group, 1);
        assert_eq!(fs_info.texture_mask, 1);
        assert_eq!(fs_info.sampler_mask, 1);
        assert_eq!(fs_info.color_output_mask, 1);
        assert!(!fs_info.writes_depth);
        unsafe { air2_result_free(&mut fs_wgsl) };

        // 3. MRT + frag_depth shader -> SPIR-V via air2_context_compile.
        let cname_mrt = CString::new("mrt_fragment").unwrap();
        let mut mrt_spv = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        let st = unsafe {
            air2_context_compile(
                ctx,
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                INPUT_METALLIB,
                TARGET_SPIRV,
                cname_mrt.as_ptr(),
                &vk_caps,
                mrt_spv.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(st, Air2Status::Ok);
        let mut mrt_spv = unsafe { mrt_spv.assume_init() };
        let mut mrt_info = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&mrt_spv, mrt_info.as_mut_ptr()) },
            Air2Status::Ok
        );
        let mrt_info = unsafe { mrt_info.assume_init() };
        assert_eq!(mrt_info.fn_type, METALLIB_FN_FRAGMENT);
        assert_eq!(mrt_info.bind_group, 1);
        assert_eq!(mrt_info.color_output_mask, 0b11);
        assert!(mrt_info.writes_depth);
        unsafe { air2_result_free(&mut mrt_spv) };

        unsafe { air2_context_destroy(ctx) };
    }

    #[test]
    fn capi_builtin_msl_frontend_works_for_16k_32k_and_context() {
        const MSL_SRC: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void tg_copy(
    device float4 *out [[buffer(0)]],
    threadgroup float4 *smem [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  smem[tid] = float4(float(tid)) * SCALE_M;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[tid] = smem[tid];
}
"#;
        let mut err = [0 as c_char; 512];
        let mut idx = Air2MetallibIndex {
            funcs: ptr::null_mut(),
            count: 0,
        };
        assert_eq!(
            unsafe {
                air2_msl_inspect(
                    MSL_SRC.as_ptr().cast::<c_char>(),
                    MSL_SRC.len(),
                    false,
                    &mut idx,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        assert_eq!(idx.count, 1);
        let funcs = unsafe { std::slice::from_raw_parts(idx.funcs, idx.count) };
        assert_eq!(funcs[0].fn_type, METALLIB_FN_COMPUTE);
        let name0 = unsafe { CStr::from_ptr(funcs[0].name) }.to_str().unwrap();
        assert_eq!(name0, "tg_copy");
        unsafe { air2_index_free(&mut idx) };

        // Broadcom V3D (16 KiB) + macro via air2_compile_msl -> GLSL
        let mut v3d_caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(v3d_caps.as_mut_ptr(), TargetProfile::BroadcomV3d as u32)
            },
            Air2Status::Ok
        );
        let v3d_caps = unsafe { v3d_caps.assume_init() };
        let key = b"SCALE_M";
        let val = b"2.0f";
        let m = Air2MslMacro {
            key: key.as_ptr().cast::<c_char>(),
            key_len: key.len(),
            val: val.as_ptr().cast::<c_char>(),
            val_len: val.len(),
        };
        let cname = CString::new("tg_copy").unwrap();
        let mut res_v3d = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_msl(
                    MSL_SRC.as_ptr().cast::<c_char>(),
                    MSL_SRC.len(),
                    &m,
                    1,
                    cname.as_ptr(),
                    TARGET_GLSL,
                    &v3d_caps,
                    res_v3d.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_v3d = unsafe { res_v3d.assume_init() };
        let glsl_v3d = std::str::from_utf8(unsafe {
            std::slice::from_raw_parts(res_v3d.data, res_v3d.data_len)
        })
        .unwrap();
        assert_eq!(res_v3d.target_format, TARGET_GLSL);
        assert!(glsl_v3d.contains("shared vec4 _kmtl_tg0[1024];"));
        assert!(glsl_v3d.contains("#define SCALE_M 2.0f"));
        assert!(glsl_v3d.contains("local_size_x_id = 65536"));
        unsafe { air2_result_free(&mut res_v3d) };

        // 32 KiB / SpecId 1000 profile via air2_context_compile(INPUT_MSL_SOURCE, TARGET_GLSL)
        let mut g18_caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(g18_caps.as_mut_ptr(), TargetProfile::HikariG18 as u32)
            },
            Air2Status::Ok
        );
        let g18_caps = unsafe { g18_caps.assume_init() };
        let ctx = air2_context_create();
        assert!(!ctx.is_null());
        let mut res_g18 = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_context_compile(
                    ctx,
                    MSL_SRC.as_ptr(),
                    MSL_SRC.len(),
                    INPUT_MSL_SOURCE,
                    TARGET_GLSL,
                    cname.as_ptr(),
                    &g18_caps,
                    res_g18.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_g18 = unsafe { res_g18.assume_init() };
        let glsl_g18 = std::str::from_utf8(unsafe {
            std::slice::from_raw_parts(res_g18.data, res_g18.data_len)
        })
        .unwrap();
        assert!(glsl_g18.contains("shared vec4 _kmtl_tg0[2048];"));
        assert!(glsl_g18.contains("local_size_x_id = 1000, local_size_y_id = 1001, local_size_z_id = 1002"));
        let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_g18, ginfo.as_mut_ptr()) },
            Air2Status::Ok
        );
        let ginfo = unsafe { ginfo.assume_init() };
        assert_eq!(ginfo.fn_type, METALLIB_FN_COMPUTE);
        unsafe { air2_result_free(&mut res_g18) };
        unsafe { air2_context_destroy(ctx) };
    }

    #[test]
    fn capi_compute_spirv_emits_local_size_id_for_g18_and_vulkan13() {
        const KERNEL_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");
        const OP_EXEC_MODE: u16 = 16;
        const OP_DECORATE: u16 = 71;
        const OP_EXEC_MODE_ID: u16 = 331;
        const EXEC_LOCAL_SIZE: u32 = 17;
        const EXEC_LOCAL_SIZE_ID: u32 = 38;
        const DEC_SPEC_ID: u32 = 1;

        for (profile, expected_base) in [
            (TargetProfile::HikariG18, G18_LOCAL_SIZE_ID),
            (TargetProfile::VulkanGeneric, LOCAL_SIZE_ID_BASE),
        ] {
            let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
            assert_eq!(
                unsafe { air2_caps_init_preset(caps.as_mut_ptr(), profile as u32) },
                Air2Status::Ok
            );
            let caps = unsafe { caps.assume_init() };
            let cname = CString::new("matmul_tiled").unwrap();
            let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
            let mut err = [0 as c_char; 512];
            assert_eq!(
                unsafe {
                    air2_compile_metallib_spirv(
                        KERNEL_MLIB.as_ptr(),
                        KERNEL_MLIB.len(),
                        cname.as_ptr(),
                        &caps,
                        res.as_mut_ptr(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                Air2Status::Ok
            );
            let mut res = unsafe { res.assume_init() };
            assert_eq!(res.target_format, TARGET_SPIRV);
            assert_eq!(res.workgroup_size, [0, 0, 0]);
            let bytes = unsafe { std::slice::from_raw_parts(res.data, res.data_len) };
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(words[0], 0x0723_0203);
            assert!(words[1] >= 0x0001_0400);

            let mut local_size_ids: Option<[u32; 3]> = None;
            let mut has_static_local_size = false;
            let mut spec_ids = std::collections::HashMap::<u32, u32>::new();
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                let op = (words[pos] & 0xFFFF) as u16;
                let inst = &words[pos..pos + wc];
                if op == OP_EXEC_MODE && wc == 6 && inst[2] == EXEC_LOCAL_SIZE {
                    has_static_local_size = true;
                } else if op == OP_EXEC_MODE_ID && wc == 6 && inst[2] == EXEC_LOCAL_SIZE_ID {
                    local_size_ids = Some([inst[3], inst[4], inst[5]]);
                } else if op == OP_DECORATE && wc == 4 && inst[2] == DEC_SPEC_ID {
                    spec_ids.insert(inst[1], inst[3]);
                }
                pos += wc;
            }
            assert!(!has_static_local_size);
            let [sx, sy, sz] = local_size_ids.expect("missing OpExecutionModeId LocalSizeId");
            assert_eq!(spec_ids.get(&sx), Some(&expected_base));
            assert_eq!(spec_ids.get(&sy), Some(&(expected_base + 1)));
            assert_eq!(spec_ids.get(&sz), Some(&(expected_base + 2)));
            unsafe { air2_result_free(&mut res) };
        }
    }

    #[test]
    fn capi_metal4_immediate_push_constants_and_texture_compute_routing() {
        const M41_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_metal41_shaders.metallib");

        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32)
            },
            Air2Status::Ok
        );
        let mut caps = unsafe { caps.assume_init() };
        assert_eq!(caps.max_immediate_bytes, 0);

        let mut err = [0 as c_char; 512];
        let vs_name = CString::new("render_vs").unwrap();

        // 1. Default max_immediate_bytes=0 keeps buffer(0) as a regular binding.
        let mut res_off = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    vs_name.as_ptr(),
                    &caps,
                    res_off.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_off = unsafe { res_off.assume_init() };
        assert_eq!(res_off.binding_mask, 1);
        let mut info_off = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_off, info_off.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_off = unsafe { info_off.assume_init() };
        assert_eq!(info_off.immediate_size, 0);
        unsafe { air2_result_free(&mut res_off) };

        // 2. Opt-in max_immediate_bytes=128 promotes FrameUniforms (96B) at buffer(0).
        caps.max_immediate_bytes = 128;
        let mut res_on = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    vs_name.as_ptr(),
                    &caps,
                    res_on.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_on = unsafe { res_on.assume_init() };
        assert_eq!(res_on.binding_mask, 0);
        let mut info_on = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_on, info_on.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_on = unsafe { info_on.assume_init() };
        assert_eq!(info_on.fn_type, METALLIB_FN_VERTEX);
        assert_eq!(info_on.immediate_slot, 0);
        assert_eq!(info_on.immediate_size, 96);
        unsafe { air2_result_free(&mut res_on) };

        // 3. Reject max_immediate_bytes > 256 cleanly.
        caps.max_immediate_bytes = 512;
        let mut res_bad = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    vs_name.as_ptr(),
                    &caps,
                    res_bad.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrInvalidArg
        );

        // 4. Metal 4.1 texture compute kernel routes cleanly to Naga SPIR-V with texture_mask=0x3.
        caps.max_immediate_bytes = 0;
        let tex_name = CString::new("texture_scale_compute").unwrap();
        let mut res_tex = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    tex_name.as_ptr(),
                    &caps,
                    res_tex.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_tex = unsafe { res_tex.assume_init() };
        let mut info_tex = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_tex, info_tex.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_tex = unsafe { info_tex.assume_init() };
        assert_eq!(info_tex.fn_type, METALLIB_FN_COMPUTE);
        assert_eq!(info_tex.texture_mask, 0b11);
        unsafe { air2_result_free(&mut res_tex) };

        // 5. Metal 4.1 compute kernel with small constant struct promotes to Immediate when
        //    max_immediate_bytes > 0, while oversized (288B) falls back cleanly.
        caps.max_immediate_bytes = 256;
        let small_name = CString::new("add_small_uniform").unwrap();
        let mut res_small = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    small_name.as_ptr(),
                    &caps,
                    res_small.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_small = unsafe { res_small.assume_init() };
        assert_eq!(res_small.binding_mask & (1 << 2), 0);
        let mut info_small = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_small, info_small.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_small = unsafe { info_small.assume_init() };
        assert_eq!(info_small.fn_type, METALLIB_FN_COMPUTE);
        assert_eq!(info_small.immediate_slot, 2);
        assert_eq!(info_small.immediate_size, 32);
        unsafe { air2_result_free(&mut res_small) };

        let over_name = CString::new("add_oversized_uniform").unwrap();
        let mut res_over = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    over_name.as_ptr(),
                    &caps,
                    res_over.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_over = unsafe { res_over.assume_init() };
        assert_ne!(res_over.binding_mask & (1 << 2), 0);
        let mut info_over = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_over, info_over.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_over = unsafe { info_over.assume_init() };
        assert_eq!(info_over.immediate_size, 0);
        unsafe { air2_result_free(&mut res_over) };

        // 6. On subgroup_size=16 GPUs, simdgroup_matrix kernels stay on the LLVM SPIR-V backend
        //    rather than routing opportunistically through Naga's 32-lane subgroup shuffle path,
        //    while non-subgroup compute kernels (add_small_uniform) still promote to Immediate.
        let mut caps_sg16 = caps;
        caps_sg16.subgroup_size = 16;
        caps_sg16.has_float16 = true;
        caps_sg16.has_int64 = false;
        caps_sg16.max_immediate_bytes = 256;
        let mma_name = CString::new("simdgroup_matmul_f16_f32acc").unwrap();
        let mut res_mma = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    mma_name.as_ptr(),
                    &caps_sg16,
                    res_mma.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_mma = unsafe { res_mma.assume_init() };
        let mut info_mma = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_mma, info_mma.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_mma = unsafe { info_mma.assume_init() };
        assert_eq!(info_mma.fn_type, METALLIB_FN_COMPUTE);
        #[cfg(feature = "llvm")]
        assert_eq!(info_mma.immediate_size, 0);
        unsafe { air2_result_free(&mut res_mma) };

        let mut res_small16 = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    M41_MLIB.as_ptr(),
                    M41_MLIB.len(),
                    small_name.as_ptr(),
                    &caps_sg16,
                    res_small16.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_small16 = unsafe { res_small16.assume_init() };
        let mut info_small16 = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_small16, info_small16.as_mut_ptr()) },
            Air2Status::Ok
        );
        let info_small16 = unsafe { info_small16.assume_init() };
        assert_eq!(info_small16.immediate_slot, 2);
        assert_eq!(info_small16.immediate_size, 32);
        unsafe { air2_result_free(&mut res_small16) };
    }

    #[test]
    fn capi_metal4_raytracing_spirv_and_fail_closed_caps() {
        const RT40_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_metal40_raytracing.metallib");
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let mut caps = unsafe { caps.assume_init() };
        assert!(!caps.has_ray_query);

        let kname = CString::new("rt_trace_instances").unwrap();
        let mut err = [0 as c_char; 512];
        let mut res_denied = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    RT40_MLIB.as_ptr(),
                    RT40_MLIB.len(),
                    kname.as_ptr(),
                    &caps,
                    res_denied.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );

        caps.has_ray_query = true;
        let mut res_ok = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    RT40_MLIB.as_ptr(),
                    RT40_MLIB.len(),
                    kname.as_ptr(),
                    &caps,
                    res_ok.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res_ok = unsafe { res_ok.assume_init() };
        assert!(!res_ok.data.is_null() && res_ok.data_len >= 20);
        assert_eq!(res_ok.binding_mask, (1 << 1) | (1 << 2));
        assert_eq!(res_ok.readonly_mask, 1 << 1);

        let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res_ok, ginfo.as_mut_ptr()) },
            Air2Status::Ok
        );
        let ginfo = unsafe { ginfo.assume_init() };
        assert_eq!(ginfo.fn_type, METALLIB_FN_COMPUTE);
        assert_eq!(ginfo.accel_struct_mask, 1 << 0);
        unsafe { air2_result_free(&mut res_ok) };
    }

    #[cfg(feature = "llvm")]
    #[test]
    fn capi_visible_function_routing_scoped_to_entry_kernel() {
        use std::io::Write;
        use std::path::PathBuf;
        use std::process::{Command, Stdio};

        let llvm_as = std::env::var("AIR2_LLVM_CONFIG")
            .or_else(|_| std::env::var("LLVM_CONFIG"))
            .ok()
            .and_then(|cfg| PathBuf::from(cfg).parent().map(|d| d.join("llvm-as")))
            .filter(|p| p.is_file())
            .or_else(|| {
                [
                    "/opt/homebrew/opt/llvm/bin/llvm-as",
                    "/usr/local/opt/llvm/bin/llvm-as",
                ]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| p.is_file())
            })
            .or_else(|| {
                ["llvm-as-23", "llvm-as-22", "llvm-as-21", "llvm-as-20", "llvm-as"]
                    .into_iter()
                    .find(|cand| Command::new(cand).arg("--version").output().is_ok())
                    .map(PathBuf::from)
            })
            .expect("llvm-as required when llvm feature is enabled");

        const MULTI_KERNEL_IR: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare float @custom_op.MTL_VISIBLE_FN_REF(float)

define internal float @invoke_visible(float %x) {
entry:
  %r = call float @custom_op.MTL_VISIBLE_FN_REF(float %x)
  ret float %r
}

define void @visible_caller_kernel(ptr addrspace(1) readonly %in_f,
                                   ptr addrspace(1) writeonly %out_f,
                                   i32 %tid) {
entry:
  %pi = getelementptr inbounds float, ptr addrspace(1) %in_f, i32 %tid
  %v = load float, ptr addrspace(1) %pi, align 4
  %r = call float @invoke_visible(float %v)
  %po = getelementptr inbounds float, ptr addrspace(1) %out_f, i32 %tid
  store float %r, ptr addrspace(1) %po, align 4
  ret void
}

define void @plain_sibling_kernel(ptr addrspace(1) readonly %in_f,
                                  ptr addrspace(1) writeonly %out_f,
                                  i32 %tid) {
entry:
  %pi = getelementptr inbounds float, ptr addrspace(1) %in_f, i32 %tid
  %v = load float, ptr addrspace(1) %pi, align 4
  %r = fadd float %v, 1.0
  %po = getelementptr inbounds float, ptr addrspace(1) %out_f, i32 %tid
  store float %r, ptr addrspace(1) %po, align 4
  ret void
}

!air.kernel = !{!0, !6}
!air.visible_function_references = !{!8}
!0 = !{ptr @visible_caller_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_position_in_grid"}
!6 = !{ptr @plain_sibling_kernel, !1, !2}
!8 = !{!"air.visible_function_reference", ptr @custom_op.MTL_VISIBLE_FN_REF, !"custom_op"}
"#;

        let mut child = Command::new(llvm_as)
            .args(["-o", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llvm-as");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(MULTI_KERNEL_IR.as_bytes())
            .expect("write IR");
        let out = child.wait_with_output().expect("wait llvm-as");
        assert!(
            out.status.success(),
            "llvm-as failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bc = out.stdout;

        // Visible-function routing hint must trigger only for visible_caller_kernel.
        assert!(
            inspect_compute_routing(&bc, false, "visible_caller_kernel").uses_visible_functions
        );
        assert!(
            !inspect_compute_routing(&bc, false, "plain_sibling_kernel").uses_visible_functions
        );

        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32)
            },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };
        let mut err = [0 as c_char; 512];

        // 1. visible_caller_kernel routes to air2-naga (preserves kernel entry name).
        let vis_name = CString::new("visible_caller_kernel").unwrap();
        let mut res_vis = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_bitcode_spirv(
                    bc.as_ptr(),
                    bc.len(),
                    vis_name.as_ptr(),
                    &caps,
                    res_vis.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok,
            "visible_caller_kernel error: {}",
            c_buf_to_string(&err)
        );
        let mut res_vis = unsafe { res_vis.assume_init() };
        let vis_entry = unsafe { CStr::from_ptr(res_vis.entry_point) }
            .to_str()
            .unwrap();
        assert_eq!(vis_entry, "visible_caller_kernel");
        unsafe { air2_result_free(&mut res_vis) };

        // 2. plain_sibling_kernel stays on air2-llvm (emits canonical "main" entry point).
        let plain_name = CString::new("plain_sibling_kernel").unwrap();
        let mut res_plain = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_bitcode_spirv(
                    bc.as_ptr(),
                    bc.len(),
                    plain_name.as_ptr(),
                    &caps,
                    res_plain.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok,
            "plain_sibling_kernel error: {}",
            c_buf_to_string(&err)
        );
        let mut res_plain = unsafe { res_plain.assume_init() };
        let plain_entry = unsafe { CStr::from_ptr(res_plain.entry_point) }
            .to_str()
            .unwrap();
        assert_eq!(plain_entry, "main");
        unsafe { air2_result_free(&mut res_plain) };
    }

    #[test]
    fn spirv_backend_routing_decision_caps_plumbing_and_telemetry() {
        let vk = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let v3d = TargetCaps::from_profile(TargetProfile::BroadcomV3d);
        let plain = ComputeRoutingHints::default();

        // Graphics and texture/ray-query/visible-function shaders always require air2-naga.
        assert_eq!(
            choose_spirv_backend(Some(ShaderStageKind::Vertex), plain, &vk, true),
            SpirvBackendChoice::NagaRequired
        );
        assert_eq!(
            choose_spirv_backend(
                Some(ShaderStageKind::Compute),
                ComputeRoutingHints {
                    uses_texture_or_sampler: true,
                    ..Default::default()
                },
                &vk,
                true,
            ),
            SpirvBackendChoice::NagaRequired
        );
        // Without LLVM feature, plain compute routes directly to air2-naga.
        assert_eq!(
            choose_spirv_backend(Some(ShaderStageKind::Compute), plain, &vk, false),
            SpirvBackendChoice::NagaOnlyNoLlvm
        );
        // With LLVM feature and max_immediate_bytes == 0, plain compute routes to LLVM.
        assert_eq!(
            choose_spirv_backend(Some(ShaderStageKind::Compute), plain, &vk, true),
            SpirvBackendChoice::LlvmDirect
        );
        // With max_immediate_bytes > 0, plain compute tries Naga immediate promotion first,
        // while simdgroup_matrix and no-Int64 subgroup ops stay on LLVM directly.
        let mut vk_imm = vk;
        vk_imm.max_immediate_bytes = 128;
        assert_eq!(
            choose_spirv_backend(Some(ShaderStageKind::Compute), plain, &vk_imm, true),
            SpirvBackendChoice::NagaImmediatePreferred
        );
        assert_eq!(
            choose_spirv_backend(
                Some(ShaderStageKind::Compute),
                ComputeRoutingHints {
                    uses_simdgroup_matrix: true,
                    ..Default::default()
                },
                &vk_imm,
                true,
            ),
            SpirvBackendChoice::LlvmDirect
        );
        let mut v3d_imm = v3d;
        v3d_imm.max_immediate_bytes = 128;
        assert_eq!(
            choose_spirv_backend(
                Some(ShaderStageKind::Compute),
                ComputeRoutingHints {
                    uses_subgroup_ops: true,
                    ..Default::default()
                },
                &v3d_imm,
                true,
            ),
            SpirvBackendChoice::LlvmDirect
        );

        // Capability plumbing forwards hardware Int64/Float16/16-bit/subgroup-extended flags accurately.
        let vk_opts = spirv_compile_options_from_caps(Some(ShaderStageKind::Compute), &vk);
        assert!(vk_opts.has_int64);
        assert!(vk_opts.has_float16);
        assert!(vk_opts.has_storage_16bit);
        assert!(!vk_opts.has_subgroup_extended_types);
        let mut vk_ext = vk;
        vk_ext.has_subgroup_extended_types = true;
        let vk_ext_opts = spirv_compile_options_from_caps(Some(ShaderStageKind::Compute), &vk_ext);
        assert!(vk_ext_opts.has_subgroup_extended_types);
        let v3d_opts = spirv_compile_options_from_caps(Some(ShaderStageKind::Compute), &v3d);
        assert!(!v3d_opts.has_int64);
        assert!(v3d_opts.has_float16);
        assert!(v3d_opts.has_storage_16bit);
        assert_eq!(v3d_opts.matrix_tier, air2_core::SubgroupMatrixTier::Baseline);

        // Telemetry counter advances when compiling a real shader through compile_spirv_impl.
        let before = routing_telemetry_snapshot();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../air2-naga/tests/fixtures/real_apple_kernels.metallib");
        let data = std::fs::read(&fixture).expect("read real_apple_kernels.metallib");
        let kernels = air2_naga::list_metallib_compute_kernels(&data).expect("list kernels");
        let _ = compile_spirv_impl(&data, true, &kernels[0], &vk).expect("compile spirv");
        let after = routing_telemetry_snapshot();
        let before_total = before.naga_required
            + before.naga_immediate_used
            + before.naga_immediate_fallback_not_promoted
            + before.naga_immediate_fallback_error
            + before.llvm_direct
            + before.naga_only;
        let after_total = after.naga_required
            + after.naga_immediate_used
            + after.naga_immediate_fallback_not_promoted
            + after.naga_immediate_fallback_error
            + after.llvm_direct
            + after.naga_only;
        assert!(
            after_total > before_total,
            "routing telemetry counters must record every SPIR-V compile decision"
        );
    }

    #[test]
    fn capi_tg_slot_reflection_error_handling_and_zero_slot_kernel() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../air2-naga/tests/fixtures/real_apple_kernels.metallib");
        let data = std::fs::read(&fixture).expect("read real_apple_kernels.metallib");
        let kname = CString::new("vec_add").unwrap();

        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };

        // Standalone inspection of a kernel with 0 dynamic threadgroup slots.
        let mut count = 99usize;
        let mut err = [0 as c_char; 256];
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    data.as_ptr(),
                    data.len(),
                    INPUT_METALLIB,
                    kname.as_ptr(),
                    &caps,
                    ptr::null_mut(),
                    0,
                    &mut count,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        assert_eq!(count, 0);

        // Null out_slots with non-zero max_slots must fail closed.
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    data.as_ptr(),
                    data.len(),
                    INPUT_METALLIB,
                    kname.as_ptr(),
                    &caps,
                    ptr::null_mut(),
                    4,
                    &mut count,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrInvalidArg
        );

        // Unsupported input format must fail closed with ErrUnsupported.
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    data.as_ptr(),
                    data.len(),
                    INPUT_MSL_SOURCE,
                    kname.as_ptr(),
                    &caps,
                    ptr::null_mut(),
                    0,
                    &mut count,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );

        // Compile result reflection query works and returns NotFound after air2_result_free.
        let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_metallib_wgsl(
                    data.as_ptr(),
                    data.len(),
                    kname.as_ptr(),
                    ptr::null(),
                    res.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut res = unsafe { res.assume_init() };
        let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&res, ginfo.as_mut_ptr()) },
            Air2Status::Ok
        );
        let ginfo = unsafe { ginfo.assume_init() };
        assert_eq!(ginfo.num_tg_slots, 0);
        assert_eq!(ginfo.tg_slot_mask, 0);

        let mut res_count = 99usize;
        assert_eq!(
            unsafe { air2_result_get_tg_slots(&res, ptr::null_mut(), 0, &mut res_count) },
            Air2Status::Ok
        );
        assert_eq!(res_count, 0);

        unsafe { air2_result_free(&mut res) };
        assert_eq!(
            unsafe { air2_result_get_tg_slots(&res, ptr::null_mut(), 0, &mut res_count) },
            Air2Status::ErrNotFound
        );
    }

    #[cfg(feature = "llvm")]
    fn assemble_test_llvm_ir(ir: &str) -> Vec<u8> {
        use std::io::Write;
        use std::path::PathBuf;
        use std::process::{Command, Stdio};

        let llvm_as = std::env::var("AIR2_LLVM_CONFIG")
            .or_else(|_| std::env::var("LLVM_CONFIG"))
            .ok()
            .and_then(|cfg| PathBuf::from(cfg).parent().map(|d| d.join("llvm-as")))
            .filter(|p| p.is_file())
            .or_else(|| {
                [
                    "/opt/homebrew/opt/llvm/bin/llvm-as",
                    "/usr/local/opt/llvm/bin/llvm-as",
                ]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| p.is_file())
            })
            .or_else(|| {
                [
                    "llvm-as-23",
                    "llvm-as-22",
                    "llvm-as-21",
                    "llvm-as-20",
                    "llvm-as-19",
                    "llvm-as-18",
                    "llvm-as",
                ]
                .into_iter()
                .find(|cand| Command::new(cand).arg("--version").output().is_ok())
                .map(PathBuf::from)
            })
            .expect("llvm-as required when llvm feature is enabled");

        let mut child = Command::new(llvm_as)
            .args(["-o", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llvm-as");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(ir.as_bytes())
            .expect("write IR");
        let out = child.wait_with_output().expect("wait llvm-as");
        assert!(out.status.success(), "llvm-as failed");
        out.stdout
    }

    #[cfg(feature = "llvm")]
    const DYN_TG_REFLECT_IR: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

define void @dyn_tg_reflect(ptr addrspace(3) %tg_half,
                            ptr addrspace(3) %tg_vec4,
                            ptr addrspace(1) %out_buf,
                            i32 %tid) {
entry:
  %p2 = getelementptr inbounds half, ptr addrspace(3) %tg_half, i32 %tid
  %hv = load half, ptr addrspace(3) %p2, align 2
  store half %hv, ptr addrspace(3) %p2, align 2
  %p0 = getelementptr inbounds <4 x float>, ptr addrspace(3) %tg_vec4, i32 %tid
  %vv = load <4 x float>, ptr addrspace(3) %p0, align 16
  %f0 = extractelement <4 x float> %vv, i32 0
  %po = getelementptr inbounds float, ptr addrspace(1) %out_buf, i32 %tid
  store float %f0, ptr addrspace(1) %po, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @dyn_tg_reflect, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 3}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_index_in_threadgroup"}
"#;

    #[cfg(feature = "llvm")]
    #[test]
    fn capi_inspect_tg_slots_reports_out_of_order_slots_and_capacity_errors() {
        let bc = assemble_test_llvm_ir(DYN_TG_REFLECT_IR);
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };
        let kname = CString::new("dyn_tg_reflect").unwrap();
        let mut err = [0 as c_char; 512];

        let mut count = 0usize;
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    bc.as_ptr(), bc.len(), INPUT_AIR_BITCODE, kname.as_ptr(), &caps,
                    ptr::null_mut(), 0, &mut count, err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
        assert_eq!(count, 2);

        let mut small = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 1];
        let mut req_count = 0usize;
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    bc.as_ptr(), bc.len(), INPUT_AIR_BITCODE, kname.as_ptr(), &caps,
                    small.as_mut_ptr().cast::<Air2TgSlotInfo>(), 1, &mut req_count,
                    err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::ErrInvalidArg
        );
        assert_eq!(req_count, 2);

        let mut slots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 4];
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    bc.as_ptr(), bc.len(), INPUT_AIR_BITCODE, kname.as_ptr(), &caps,
                    slots.as_mut_ptr().cast::<Air2TgSlotInfo>(), 4, &mut count,
                    err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
        let s0 = unsafe { slots[0].assume_init() };
        let s1 = unsafe { slots[1].assume_init() };
        assert_eq!(s0.struct_size as usize, std::mem::size_of::<Air2TgSlotInfo>());
        assert_eq!(s0.abi_version, AIR2_ABI_VERSION);
        assert_eq!((s0.slot, s0.elem_size, s0.elem_align, s0.atomic), (2, 2, 2, true));
        assert_eq!((s1.slot, s1.elem_size, s1.elem_align, s1.atomic), (0, 16, 16, false));
    }

    #[cfg(feature = "llvm")]
    #[test]
    fn capi_compiled_wgsl_spirv_and_v3d_split_match_tg_reflection() {
        let bc = assemble_test_llvm_ir(DYN_TG_REFLECT_IR);
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };
        let kname = CString::new("dyn_tg_reflect").unwrap();
        let mut err = [0 as c_char; 512];

        for compile_spv in [false, true] {
            let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
            let st = if compile_spv {
                unsafe {
                    air2_compile_bitcode_spirv(
                        bc.as_ptr(), bc.len(), kname.as_ptr(), &caps,
                        res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                    )
                }
            } else {
                unsafe {
                    air2_compile_bitcode_wgsl(
                        bc.as_ptr(), bc.len(), kname.as_ptr(), &caps,
                        res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                    )
                }
            };
            assert_eq!(st, Air2Status::Ok, "compile err: {}", c_buf_to_string(&err));
            let mut res = unsafe { res.assume_init() };
            let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
            assert_eq!(unsafe { air2_result_get_graphics_info(&res, ginfo.as_mut_ptr()) }, Air2Status::Ok);
            let ginfo = unsafe { ginfo.assume_init() };
            assert_eq!((ginfo.num_tg_slots, ginfo.tg_slot_mask), (2, (1u32 << 2) | 1));
            let mut rslots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 4];
            let mut rcount = 0usize;
            assert_eq!(
                unsafe { air2_result_get_tg_slots(&res, rslots.as_mut_ptr().cast(), 4, &mut rcount) },
                Air2Status::Ok
            );
            let (rs0, rs1) = unsafe { (rslots[0].assume_init(), rslots[1].assume_init()) };
            assert_eq!((rs0.slot, rs0.alloc_bytes, rs1.slot, rs1.alloc_bytes), (2, 16384, 0, 16384));
            if compile_spv {
                assert_eq!((rs0.elem_size, rs0.atomic, rs1.elem_size, rs1.atomic), (2, false, 4, false));
            } else {
                assert_eq!((rs0.elem_size, rs0.atomic, rs1.elem_size, rs1.atomic), (2, true, 16, false));
            }
            unsafe { air2_result_free(&mut res) };
        }

        let mut v3d = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(v3d.as_mut_ptr(), TargetProfile::BroadcomV3d as u32) },
            Air2Status::Ok
        );
        let v3d = unsafe { v3d.assume_init() };
        let mut n = 0usize;
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    bc.as_ptr(), bc.len(), INPUT_AIR_BITCODE, kname.as_ptr(), &v3d,
                    ptr::null_mut(), 0, &mut n, err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::ErrCompile
        );
        let mut v3d_spv = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_bitcode_spirv(
                    bc.as_ptr(), bc.len(), kname.as_ptr(), &v3d,
                    v3d_spv.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
        let mut v3d_spv = unsafe { v3d_spv.assume_init() };
        let mut slots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 4];
        assert_eq!(
            unsafe { air2_result_get_tg_slots(&v3d_spv, slots.as_mut_ptr().cast(), 4, &mut n) },
            Air2Status::Ok
        );
        let (vs0, vs1) = unsafe { (slots[0].assume_init(), slots[1].assume_init()) };
        assert_eq!((n, vs0.alloc_bytes, vs1.alloc_bytes), (2, 8192, 8192));
        unsafe { air2_result_free(&mut v3d_spv) };
    }

    #[cfg(feature = "llvm")]
    #[test]
    fn capi_llvm_tg_validation_and_atomic_load_reflection() {
        const ATOMIC_LOAD_IR: &str = r#"
target datalayout = "e-p:64:64:64-i32:32:32"
define void @tg_atomic_ld(ptr addrspace(3) %tg, ptr addrspace(1) %out, i32 %tid) {
entry:
  %p = getelementptr inbounds i32, ptr addrspace(3) %tg, i32 %tid
  %v = load atomic i32, ptr addrspace(3) %p acquire, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %v, ptr addrspace(1) %o, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @tg_atomic_ld, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 3}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
"#;
        let bc = assemble_test_llvm_ir(ATOMIC_LOAD_IR);
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };
        let kname = CString::new("tg_atomic_ld").unwrap();
        let mut err = [0 as c_char; 512];
        let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_compile_bitcode_spirv(
                    bc.as_ptr(), bc.len(), kname.as_ptr(), &caps,
                    res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok,
            "err: {}",
            c_buf_to_string(&err)
        );
        let mut res = unsafe { res.assume_init() };
        let mut slots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 2];
        let mut n = 0usize;
        assert_eq!(
            unsafe { air2_result_get_tg_slots(&res, slots.as_mut_ptr().cast(), 2, &mut n) },
            Air2Status::Ok
        );
        let s0 = unsafe { slots[0].assume_init() };
        assert_eq!((n, s0.slot, s0.atomic), (1, 1, true));
        unsafe { air2_result_free(&mut res) };

        // Standalone inspection must also report atomic == true for `load atomic`.
        let mut insp_slots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 2];
        let mut insp_n = 0usize;
        assert_eq!(
            unsafe {
                air2_inspect_tg_slots(
                    bc.as_ptr(), bc.len(), INPUT_AIR_BITCODE, kname.as_ptr(), &caps,
                    insp_slots.as_mut_ptr().cast(), 2, &mut insp_n, err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
        let is0 = unsafe { insp_slots[0].assume_init() };
        assert_eq!((insp_n, is0.slot, is0.atomic), (1, 1, true));

        // Out-of-range slot 32 must be rejected by LLVM backend too.
        let bad_bc = assemble_test_llvm_ir(&ATOMIC_LOAD_IR.replace("i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 3", "i32 32, i32 1, !\"air.read_write\", !\"air.address_space\", i32 3"));
        let mut bad_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_ne!(
            unsafe {
                air2_compile_bitcode_spirv(
                    bad_bc.as_ptr(), bad_bc.len(), kname.as_ptr(), &caps,
                    bad_res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );

        // 64-bit atomic load truncated to i32 under has_int64=false (V3D) must fail closed.
        const I64_ATOMIC_TRUNC_IR: &str = r#"
target datalayout = "e-p:64:64:64-i32:32:32-i64:64:64"
define void @tg_atomic_i64(ptr addrspace(1) %buf) {
entry:
  %v = load atomic i64, ptr addrspace(1) %buf seq_cst, align 8
  %t = trunc i64 %v to i32
  store i32 %t, ptr addrspace(1) %buf, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @tg_atomic_i64, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
"#;
        let i64_bc = assemble_test_llvm_ir(I64_ATOMIC_TRUNC_IR);
        let i64_name = CString::new("tg_atomic_i64").unwrap();
        let mut v3d = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(v3d.as_mut_ptr(), TargetProfile::BroadcomV3d as u32) },
            Air2Status::Ok
        );
        let v3d = unsafe { v3d.assume_init() };
        let mut i64_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_ne!(
            unsafe {
                air2_compile_bitcode_spirv(
                    i64_bc.as_ptr(), i64_bc.len(), i64_name.as_ptr(), &v3d,
                    i64_res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
    }

    #[test]
    fn capi_msl_tg_reflection_reports_atomic_struct_layout_and_rejects_dup_slots() {
        let mut caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe { air2_caps_init_preset(caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        let caps = unsafe { caps.assume_init() };
        let ctx = air2_context_create();
        let mut err = [0 as c_char; 512];

        const MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Padded { uint a; float4 b; };
struct Tile { float values[8]; uint tag; };
kernel void tg_meta(device uint *out [[buffer(0)]],
                    threadgroup atomic_uint *cnt [[threadgroup(0)]],
                    threadgroup Padded *items [[threadgroup(2)]],
                    threadgroup Tile *tiles [[threadgroup(4)]],
                    threadgroup uint *addends [[threadgroup(5)]],
                    threadgroup half4x4 *mats [[threadgroup(6)]],
                    uint tid [[thread_index_in_threadgroup]]) {
    uint prev = atomic_fetch_add_explicit(&cnt[0], addends[0], memory_order_relaxed);
    out[tid] = prev + items[tid].a + tiles[tid].tag + uint(mats[0][0][0]);
}
"#;
        let kname = CString::new("tg_meta").unwrap();
        let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_context_compile(
                    ctx, MSL_SRC.as_ptr(), MSL_SRC.len(), INPUT_MSL_SOURCE, TARGET_GLSL,
                    kname.as_ptr(), &caps, res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok,
            "msl err: {}",
            c_buf_to_string(&err)
        );
        let mut res = unsafe { res.assume_init() };
        let mut slots = [std::mem::MaybeUninit::<Air2TgSlotInfo>::zeroed(); 8];
        let mut n = 0usize;
        assert_eq!(
            unsafe { air2_result_get_tg_slots(&res, slots.as_mut_ptr().cast(), 8, &mut n) },
            Air2Status::Ok
        );
        let s0 = unsafe { slots[0].assume_init() };
        let s1 = unsafe { slots[1].assume_init() };
        let s2 = unsafe { slots[2].assume_init() };
        let s3 = unsafe { slots[3].assume_init() };
        let s4 = unsafe { slots[4].assume_init() };
        assert_eq!((n, s0.slot, s0.elem_size, s0.elem_align, s0.atomic), (5, 0, 4, 4, true));
        assert_eq!((s1.slot, s1.elem_size, s1.elem_align, s1.atomic), (2, 32, 16, false));
        assert_eq!((s2.slot, s2.elem_size, s2.elem_align, s2.atomic), (4, 36, 4, false));
        assert_eq!((s3.slot, s3.elem_size, s3.elem_align, s3.atomic), (5, 4, 4, false));
        assert_eq!((s4.slot, s4.elem_size, s4.elem_align, s4.atomic), (6, 32, 8, false));
        unsafe { air2_result_free(&mut res) };

        const DUP_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void dup_tg(device uint *out [[buffer(0)]],
                   threadgroup uint *a [[threadgroup(3)]],
                   threadgroup uint *b [[threadgroup(3)]],
                   uint tid [[thread_index_in_threadgroup]]) {
    out[tid] = a[tid] + b[tid];
}
"#;
        let dname = CString::new("dup_tg").unwrap();
        let mut dup_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_ne!(
            unsafe {
                air2_context_compile(
                    ctx, DUP_MSL.as_ptr(), DUP_MSL.len(), INPUT_MSL_SOURCE, TARGET_GLSL,
                    dname.as_ptr(), &caps, dup_res.as_mut_ptr(), err.as_mut_ptr(), err.len(),
                )
            },
            Air2Status::Ok
        );
        unsafe { air2_context_destroy(ctx) };
    }

    #[test]
    fn capi_target_probe_and_all_real_kernels_airn_and_spirv_bda() {
        const KERNEL_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");
        const GFX_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_graphics_shaders.metallib");

        // Built-in target capability bitmask queries.
        let air_mask = TARGET_BIT_SPIRV | TARGET_BIT_WGSL | TARGET_BIT_AIRN | TARGET_BIT_SPIRV_BDA;
        assert_eq!(air2_supported_targets(INPUT_METALLIB), air_mask);
        assert_eq!(air2_supported_targets(INPUT_AIR_BITCODE), air_mask);
        let msl_mask = air2_supported_targets(INPUT_MSL_SOURCE);
        assert_ne!(msl_mask & TARGET_BIT_GLSL, 0);
        assert_eq!(msl_mask & (TARGET_BIT_AIRN | TARGET_BIT_SPIRV_BDA | TARGET_BIT_WGSL), 0);
        assert_eq!(air2_supported_targets(air2_core::INPUT_CUDA_PTX), 0);
        assert_eq!(air2_supported_targets(0), 0);

        let ctx = air2_context_create();
        assert!(!ctx.is_null());
        unsafe {
            assert!(air2_context_supports_target(ptr::null(), INPUT_METALLIB, TARGET_AIRN));
            assert!(air2_context_supports_target(ptr::null(), INPUT_METALLIB, TARGET_SPIRV_BDA));
            assert!(!air2_context_supports_target(ptr::null(), INPUT_METALLIB, TARGET_GLSL));
            assert!(air2_context_supports_target(ctx, INPUT_AIR_BITCODE, TARGET_AIRN));
            assert!(air2_context_supports_target(ctx, INPUT_AIR_BITCODE, TARGET_SPIRV_BDA));
            assert!(!air2_context_supports_target(ctx, INPUT_MSL_SOURCE, TARGET_AIRN));
            assert!(!air2_context_supports_target(ctx, INPUT_MSL_SOURCE, TARGET_SPIRV_BDA));
            assert!(air2_context_supports_target(ctx, INPUT_MSL_SOURCE, TARGET_GLSL));
            assert!(!air2_context_supports_target(ctx, 0, TARGET_AIRN));
            assert!(!air2_context_supports_target(ctx, INPUT_METALLIB, 0));
        }

        let mut vk_caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(vk_caps.as_mut_ptr(), TargetProfile::VulkanGeneric as u32)
            },
            Air2Status::Ok
        );
        let vk_caps = unsafe { vk_caps.assume_init() };
        let mut v3d_caps = std::mem::MaybeUninit::<Air2TargetCaps>::zeroed();
        assert_eq!(
            unsafe {
                air2_caps_init_preset(v3d_caps.as_mut_ptr(), TargetProfile::BroadcomV3d as u32)
            },
            Air2Status::Ok
        );
        let v3d_caps = unsafe { v3d_caps.assume_init() };
        let mut err = [0 as c_char; 512];

        // Compile all 6 real Apple compute kernels to both AIRN and SPIRV_BDA via C ABI.
        let kernels = [
            "vec_add",
            "saxpy_fc",
            "matmul_tiled",
            "mandelbrot",
            "math_intrinsics",
            "half_scale_add",
        ];
        for k in kernels {
            let cname = CString::new(k).unwrap();
            for target in [TARGET_AIRN, TARGET_SPIRV_BDA] {
                let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
                let st = unsafe {
                    air2_context_compile(
                        ctx,
                        KERNEL_MLIB.as_ptr(),
                        KERNEL_MLIB.len(),
                        INPUT_METALLIB,
                        target,
                        cname.as_ptr(),
                        &vk_caps,
                        res.as_mut_ptr(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                assert_eq!(
                    st,
                    Air2Status::Ok,
                    "kernel {k} target {target} failed: {}",
                    c_buf_to_string(&err)
                );
                let mut res = unsafe { res.assume_init() };
                assert_eq!(res.target_format, target);
                assert!(res.data_len >= 20 && res.data_len % 4 == 0);
                let bytes = unsafe { std::slice::from_raw_parts(res.data, res.data_len) };
                let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
                if target == TARGET_AIRN {
                    assert_eq!(magic, AIRN_MAGIC);
                    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
                    assert_eq!(ver, AIRN_SPV_COMPAT_VERSION);
                } else {
                    assert_eq!(magic, 0x0723_0203);
                }
                let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
                assert_eq!(
                    unsafe { air2_result_get_graphics_info(&res, ginfo.as_mut_ptr()) },
                    Air2Status::Ok
                );
                let ginfo = unsafe { ginfo.assume_init() };
                assert_eq!(ginfo.fn_type, METALLIB_FN_COMPUTE);
                unsafe { air2_result_free(&mut res) };
            }
        }

        // Raw MSL routed to AIRN or SPIRV_BDA must fail closed with ErrUnsupported.
        const SIMPLE_MSL: &[u8] =
            b"kernel void k(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 1.0f; }\n";
        let kname = CString::new("k").unwrap();
        for target in [TARGET_AIRN, TARGET_SPIRV_BDA] {
            let mut res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
            let st = unsafe {
                air2_context_compile(
                    ctx,
                    SIMPLE_MSL.as_ptr(),
                    SIMPLE_MSL.len(),
                    INPUT_MSL_SOURCE,
                    target,
                    kname.as_ptr(),
                    &vk_caps,
                    res.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(st, Air2Status::ErrUnsupported);
            let res = unsafe { res.assume_init() };
            assert!(res.data.is_null() && res.data_len == 0);

            let mut msl_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
            let mst = unsafe {
                air2_compile_msl(
                    SIMPLE_MSL.as_ptr().cast::<c_char>(),
                    SIMPLE_MSL.len(),
                    ptr::null(),
                    0,
                    kname.as_ptr(),
                    target,
                    &vk_caps,
                    msl_res.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(mst, Air2Status::ErrUnsupported);
        }

        // SPIRV_BDA without shaderInt64 (Broadcom V3D caps) must fail closed with ErrUnsupported.
        let vname = CString::new("vec_add").unwrap();
        let mut no_i64_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        assert_eq!(
            unsafe {
                air2_context_compile(
                    ctx,
                    KERNEL_MLIB.as_ptr(),
                    KERNEL_MLIB.len(),
                    INPUT_METALLIB,
                    TARGET_SPIRV_BDA,
                    vname.as_ptr(),
                    &v3d_caps,
                    no_i64_res.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );

        // Non-compute graphics shader routed to AIRN/SPIRV_BDA must fail cleanly without panic.
        let vs_name = CString::new("cube_vertex").unwrap();
        for target in [TARGET_AIRN, TARGET_SPIRV_BDA] {
            let mut gfx_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
            let st = unsafe {
                air2_context_compile(
                    ctx,
                    GFX_MLIB.as_ptr(),
                    GFX_MLIB.len(),
                    INPUT_METALLIB,
                    target,
                    vs_name.as_ptr(),
                    &vk_caps,
                    gfx_res.as_mut_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_ne!(st, Air2Status::Ok);
        }

        unsafe { air2_context_destroy(ctx) };
    }
}
