// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! C99 ABI types, compile-time layout parity checks, reflection side-table, and FFI helpers.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use air2_core::{
    Air2Refusal, AirError, ArchiveError, CompiledOutput, DriverVersion, FunctionConstantValue,
    GpuDriverId, GpuQuirkFlags, GpuVendor, RefusalReason, TargetCaps, TargetProfile, AIRN_MAGIC,
    AIRN_SPV_COMPAT_VERSION, BDA_GFX_FRAG_SSBO_BASE, BDA_GFX_MAX_STAGE_SSBOS, BDA_SET_ACCEL_STRUCT,
    BDA_SET_PUSH_SSBO, BDA_SET_RING_INPUT, BDA_SET_TEXTURES, G18_LOCAL_SIZE_ID,
    GUEST_VA_ENTRY_STRIDE, INPUT_ATT_BIND_BASE, LOCAL_SIZE_ID_BASE, MAX_FC_SPEC_ID,
    MAX_IMMEDIATE_BYTES, METALLIB_FN_COMPUTE, PTR_TAG_BYTES, PTR_TAG_FN, PTR_TAG_LUT, PTR_TAG_TG,
    ROOT_BLOCK_ALIGNED_BYTES, ROOT_BLOCK_BYTES, ROOT_BLOCK_V2_BYTES, ROOT_PUSH_CONST_BYTES,
    ROOT_PUSH_CONST_GFX_BYTES, ROOT_PUSH_FRAGMENT_OFF, ROOT_PUSH_VERTEX_OFF,
    ROOT_VA_DIR_COMPUTE_OFF, ROOT_VA_DIR_FRAGMENT_OFF, ROOT_VA_DIR_STRIDE, ROOT_VA_DIR_VERTEX_OFF,
    SAMP_BIND_BASE, SHADER_FLAG_USES_FBFETCH, SHADER_FLAG_USES_RAY_QUERY,
    SHADER_FLAG_USES_SUBGROUPS, TARGET_AIRN, TARGET_GLSL, TARGET_SPIRV, TARGET_SPIRV_BDA,
    TARGET_WGSL, TEX_BIND_BASE,
};
use air2_lower::{LirTgSlot, MAX_TG_SLOTS};
use air2_naga::{GraphicsReflection, ImmediateBufferInfo};

pub const AIR2_ABI_VERSION: u32 = 1;

pub const TARGET_BIT_SPIRV: u32 = 1 << (TARGET_SPIRV - 1);
pub const TARGET_BIT_WGSL: u32 = 1 << (TARGET_WGSL - 1);
pub const TARGET_BIT_GLSL: u32 = 1 << (TARGET_GLSL - 1);
pub const TARGET_BIT_AIRN: u32 = 1 << (TARGET_AIRN - 1);
pub const TARGET_BIT_SPIRV_BDA: u32 = 1 << (TARGET_SPIRV_BDA - 1);

pub const FC_TYPE_BOOL: u32 = 1;
pub const FC_TYPE_U32: u32 = 2;
pub const FC_TYPE_I32: u32 = 3;
pub const FC_TYPE_F32: u32 = 4;
pub const FC_TYPE_U64: u32 = 5;
pub const FC_TYPE_I64: u32 = 6;

pub(crate) const DEF_WG_SIZE: [u32; 3] = [64, 1, 1];
pub(crate) const ERR_BUF_CAP: usize = 512;
const MAX_FUNC_CONST_ENTRIES: usize = 4096;
pub const AIR2_REFUSAL_CAP_MAX: usize = 64;
pub const AIR2_REFUSAL_SHADER_MAX: usize = 128;
pub const AIR2_REFUSAL_DETAIL_MAX: usize = 256;
pub(crate) const MAX_DEVICE_NAME_LEN: usize = 4096;
pub(crate) const MAX_DRIVER_VERSION_STR_LEN: usize = 64;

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
    assert!(ROOT_PUSH_CONST_GFX_BYTES == 32);
    assert!(ROOT_PUSH_VERTEX_OFF == 0);
    assert!(ROOT_PUSH_FRAGMENT_OFF == 16);
    assert!(ROOT_BLOCK_BYTES == 1296);
    assert!(ROOT_BLOCK_ALIGNED_BYTES == 1344);
    assert!(ROOT_BLOCK_V2_BYTES == 1344);
    assert!(ROOT_VA_DIR_COMPUTE_OFF == 1296);
    assert!(ROOT_VA_DIR_VERTEX_OFF == 1312);
    assert!(ROOT_VA_DIR_FRAGMENT_OFF == 1328);
    assert!(ROOT_VA_DIR_STRIDE == 16);
    assert!(GUEST_VA_ENTRY_STRIDE == 32);
    assert!(BDA_SET_PUSH_SSBO == 0);
    assert!(BDA_SET_RING_INPUT == 1);
    assert!(BDA_SET_TEXTURES == 2);
    assert!(BDA_SET_ACCEL_STRUCT == 3);
    assert!(BDA_GFX_FRAG_SSBO_BASE == 16);
    assert!(BDA_GFX_MAX_STAGE_SSBOS == 16);
    assert!(std::mem::size_of::<Air2TargetCaps>() == 84);
    assert!(std::mem::align_of::<Air2TargetCaps>() == 4);
    assert!(std::mem::size_of::<Air2TgSlotInfo>() == 32);
    assert!(std::mem::align_of::<Air2TgSlotInfo>() == 4);
    assert!(std::mem::size_of::<Air2GraphicsInfo>() == 72);
    assert!(std::mem::align_of::<Air2GraphicsInfo>() == 4);
    assert!(std::mem::size_of::<Air2FuncConst>() == 16);
    assert!(std::mem::align_of::<Air2FuncConst>() == 8);
    assert!(std::mem::size_of::<Air2RefusalInfo>() == 464);
    assert!(std::mem::align_of::<Air2RefusalInfo>() == 4);
    assert!(std::mem::size_of::<Air2GpuQuirkResult>() == 48);
    assert!(std::mem::align_of::<Air2GpuQuirkResult>() == std::mem::align_of::<u64>());
    assert!(
        std::mem::size_of::<Air2GpuDeviceDesc>() == 48 + 4 * std::mem::size_of::<usize>()
    );
    assert!(std::mem::offset_of!(Air2GpuDeviceDesc, has_driver_version) == 28);
    assert!(std::mem::offset_of!(Air2GpuDeviceDesc, device_name) == 32);
    assert!(std::mem::offset_of!(Air2TargetCaps, quirk_flags_lo) == 64);
    assert!(std::mem::offset_of!(Air2TargetCaps, quirk_flags_hi) == 68);
    assert!(std::mem::offset_of!(Air2TargetCaps, reserved) == 72);
    assert!(GpuVendor::Unknown as u32 == 0);
    assert!(GpuVendor::Software as u32 == 9);
    assert!(GpuDriverId::MesaRadv as u32 == 3);
    assert!(GpuDriverId::NvidiaProprietary as u32 == 4);
    assert!(GpuDriverId::IntelOpenSourceMesa as u32 == 6);
    assert!(GpuDriverId::ArmProprietary as u32 == 9);
    assert!(GpuDriverId::MesaTurnip as u32 == 18);
    assert!(GpuDriverId::MesaV3dv as u32 == 19);
    assert!(GpuDriverId::MesaPanvk as u32 == 20);
    assert!(GpuDriverId::MesaNvk as u32 == 24);
    assert!(GpuDriverId::MesaHoneykrisp as u32 == 26);
    assert!(GpuDriverId::WebGpuDawn as u32 == 0x1_0001);
    assert!(GpuDriverId::WebGpuWebKit as u32 == 0x1_0002);
    assert!(GpuDriverId::WebGpuWgpu as u32 == 0x1_0003);
    assert!(RefusalReason::None as u32 == 0);
    assert!(RefusalReason::UnsupportedTileImageblock as u32 == 6);
    assert!(RefusalReason::UnsupportedStorageTextureFormat as u32 == 15);
    assert!(GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL.bits() == (1u64 << 3));
    assert!(GpuQuirkFlags::DISABLE_SUBGROUPS.bits() == (1u64 << 29));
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
    pub has_robust_buffer_access2: bool,
    pub has_storage_image_read_without_format: bool,
    pub has_clip_distance: bool,
    pub has_vertex_stores_and_atomics: bool,
    pub max_storage_buffer_range: u32,
    pub quirk_flags_lo: u32,
    pub quirk_flags_hi: u32,
    pub reserved: [u32; 3],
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
    pub push_ssbo_mask: u32,
    pub shader_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Air2FuncConst {
    pub index: u32,
    pub fc_type: u32,
    pub value_bits: u64,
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2RefusalInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub code: u32,
    pub _pad: u32,
    pub capability: [c_char; AIR2_REFUSAL_CAP_MAX],
    pub shader_name: [c_char; AIR2_REFUSAL_SHADER_MAX],
    pub detail: [c_char; AIR2_REFUSAL_DETAIL_MAX],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2GpuDeviceDesc {
    pub struct_size: u32,
    pub abi_version: u32,
    pub vendor_id: u32,
    pub driver_id: u32,
    pub driver_version_major: u32,
    pub driver_version_minor: u32,
    pub driver_version_patch: u32,
    pub has_driver_version: bool,
    pub _pad: [u8; 3],
    pub device_name: *const c_char,
    pub device_name_len: usize,
    pub driver_version_str: *const c_char,
    pub driver_version_str_len: usize,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Air2GpuQuirkResult {
    pub struct_size: u32,
    pub abi_version: u32,
    pub resolved_vendor: u32,
    pub matched_rule_count: u32,
    pub quirk_flags: u64,
    pub recommended_subgroup_size: u32,
    pub recommended_max_workgroup_memory: u32,
    pub recommended_max_workgroup_invocations: u32,
    pub reserved: [u32; 3],
}

thread_local! {
    static LAST_REFUSAL: RefCell<Option<Air2Refusal>> = const { RefCell::new(None) };
}

pub(crate) fn clear_last_refusal() {
    let _ = LAST_REFUSAL.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = None;
        }
    });
}

pub(crate) fn set_last_refusal(refusal: Air2Refusal) {
    let _ = LAST_REFUSAL.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = Some(refusal);
        }
    });
}

pub(crate) fn get_last_refusal_snapshot() -> Option<Air2Refusal> {
    LAST_REFUSAL
        .try_with(|slot| slot.try_borrow().ok().and_then(|g| g.clone()))
        .ok()
        .flatten()
}

pub(crate) fn copy_utf8_to_c_array<const N: usize>(src: &str, dst: &mut [c_char; N]) {
    dst.fill(0);
    if N <= 1 {
        return;
    }
    let max_bytes = N - 1;
    let bytes = src.as_bytes();
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let mut len = nul_pos.min(max_bytes);
    while len > 0 && !src.is_char_boundary(len) {
        len -= 1;
    }
    for (d, &b) in dst.iter_mut().zip(&bytes[..len]) {
        *d = b as c_char;
    }
    dst[len] = 0;
}

pub(crate) fn parse_optional_utf8_slice<'a>(
    ptr: *const c_char,
    len: usize,
    max_len: usize,
    label: &str,
) -> Result<&'a str, AirError> {
    if len == 0 {
        return Ok("");
    }
    if ptr.is_null() {
        return Err(AirError::InvalidInput(format!(
            "{label} pointer is null with non-zero length {len}"
        )));
    }
    if len > max_len {
        return Err(AirError::InvalidInput(format!(
            "{label} length {len} exceeds maximum {max_len}"
        )));
    }
    // SAFETY: caller guarantees `ptr` is valid for `len` readable bytes.
    let raw = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    if raw.contains(&0) {
        return Err(AirError::InvalidInput(format!(
            "{label} contains an embedded NUL byte"
        )));
    }
    std::str::from_utf8(raw)
        .map_err(|_| AirError::InvalidInput(format!("{label} is not valid UTF-8")))
}

pub(crate) fn parse_driver_version_from_desc(
    raw: &Air2GpuDeviceDesc,
) -> Result<Option<DriverVersion>, AirError> {
    if raw.has_driver_version {
        return Ok(Some(DriverVersion::new(
            raw.driver_version_major,
            raw.driver_version_minor,
            raw.driver_version_patch,
        )));
    }
    let ver_str = parse_optional_utf8_slice(
        raw.driver_version_str,
        raw.driver_version_str_len,
        MAX_DRIVER_VERSION_STR_LEN,
        "driver_version_str",
    )?;
    if ver_str.is_empty() {
        return Ok(None);
    }
    DriverVersion::parse(ver_str).map(Some).ok_or_else(|| {
        AirError::InvalidInput(format!("invalid driver_version_str '{ver_str}'"))
    })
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

#[derive(Debug, Clone)]
pub struct ResultReflectionMeta {
    pub info: Air2GraphicsInfo,
    pub tg_slots: Vec<Air2TgSlotInfo>,
}

pub(crate) fn result_meta_table() -> &'static Mutex<HashMap<usize, ResultReflectionMeta>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, ResultReflectionMeta>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn tg_slot_info_from_lir(s: &LirTgSlot) -> Air2TgSlotInfo {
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

pub(crate) fn tg_slot_mask_from_lir(slots: &[LirTgSlot]) -> u32 {
    let mut mask = 0u32;
    for s in slots {
        if (s.slot as usize) < MAX_TG_SLOTS {
            mask |= 1u32 << s.slot;
        }
    }
    mask
}

pub(crate) fn graphics_info_from_reflection(
    g: &GraphicsReflection,
    imm: Option<ImmediateBufferInfo>,
    tg_slots: &[LirTgSlot],
    uses_subgroups: bool,
    uses_ray_query: bool,
) -> Air2GraphicsInfo {
    let (immediate_slot, immediate_size) = match imm {
        Some(info) => (info.slot, info.size_bytes),
        None => (0, 0),
    };
    let color_input_mask = g.color_input_mask();
    let mut shader_flags = 0u32;
    if uses_subgroups {
        shader_flags |= SHADER_FLAG_USES_SUBGROUPS;
    }
    if uses_ray_query || g.accel_struct_mask() != 0 {
        shader_flags |= SHADER_FLAG_USES_RAY_QUERY;
    }
    if color_input_mask != 0 {
        shader_flags |= SHADER_FLAG_USES_FBFETCH;
    }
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
        color_input_mask,
        num_tg_slots: tg_slots.len() as u32,
        tg_slot_mask: tg_slot_mask_from_lir(tg_slots),
        push_ssbo_mask: 0,
        shader_flags,
    }
}

pub(crate) fn graphics_info_from_spirv_bda(out: &air2_spirv::SpirvBdaOutput) -> Air2GraphicsInfo {
    let g = &out.graphics;
    Air2GraphicsInfo {
        struct_size: std::mem::size_of::<Air2GraphicsInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        fn_type: out.stage.to_fn_type(),
        _pad: [0; 3],
        bind_group: out.stage.default_bind_group(),
        texture_mask: g.texture_mask(),
        sampler_mask: g.sampler_mask(),
        vertex_input_mask: g.vertex_input_mask(),
        color_output_mask: g.color_output_mask(),
        varying_count: g.varyings.len() as u32,
        writes_depth: g.writes_depth,
        early_fragment_tests: g.early_fragment_tests,
        writes_stencil: g.writes_stencil,
        uses_layer: g.uses_layer,
        immediate_slot: 0,
        immediate_size: 0,
        accel_struct_mask: g.accel_struct_mask(),
        color_input_mask: g.color_input_mask(),
        num_tg_slots: out.tg_slots.len() as u32,
        tg_slot_mask: tg_slot_mask_from_lir(&out.tg_slots),
        push_ssbo_mask: out.push_ssbo_mask,
        shader_flags: out.shader_flags,
    }
}

pub(crate) fn default_compute_graphics_info(tg_slots: &[LirTgSlot]) -> Air2GraphicsInfo {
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
        push_ssbo_mask: 0,
        shader_flags: 0,
    }
}

pub(crate) fn c_buf_to_string(buf: &[c_char]) -> String {
    // SAFETY: `buf` is zero-initialized and NUL-terminated.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn write_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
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

pub(crate) fn map_error(err: &AirError) -> Air2Status {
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
        AirError::Unsupported(_) | AirError::Refused(_) => Air2Status::ErrUnsupported,
        AirError::NoFrontend(_) => Air2Status::ErrNoFrontend,
        AirError::NoBackend(_) => Air2Status::ErrNoBackend,
    }
}

pub(crate) fn parse_caps(
    caps_ptr: *const Air2TargetCaps,
    default_profile: TargetProfile,
) -> Result<(TargetCaps, [u32; 3]), AirError> {
    if caps_ptr.is_null() {
        return Ok((TargetCaps::from_profile(default_profile), DEF_WG_SIZE));
    }
    if !caps_ptr.is_aligned() {
        return Err(AirError::InvalidInput(
            "air2_target_caps_t pointer is misaligned".to_string(),
        ));
    }
    // SAFETY: validate struct_size before reading abi_version or dereferencing full struct.
    let struct_size = unsafe { ptr::addr_of!((*caps_ptr).struct_size).read() };
    if struct_size as usize != std::mem::size_of::<Air2TargetCaps>() {
        return Err(AirError::InvalidInput(format!(
            "air2_target_caps_t struct_size mismatch: got {struct_size}, expected {}",
            std::mem::size_of::<Air2TargetCaps>()
        )));
    }
    let abi_version = unsafe { ptr::addr_of!((*caps_ptr).abi_version).read() };
    if abi_version != AIR2_ABI_VERSION {
        return Err(AirError::InvalidInput(format!(
            "air2_target_caps_t abi_version mismatch: got {abi_version}, expected {AIR2_ABI_VERSION}"
        )));
    }
    // SAFETY: pointer alignment, struct_size, and abi_version are verified above.
    let raw = unsafe { &*caps_ptr };
    let quirk_bits = (u64::from(raw.quirk_flags_hi) << 32) | u64::from(raw.quirk_flags_lo);
    let mut tc = TargetCaps {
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
        has_robust_buffer_access2: raw.has_robust_buffer_access2,
        has_storage_image_read_without_format: raw.has_storage_image_read_without_format,
        has_clip_distance: raw.has_clip_distance,
        has_vertex_stores_and_atomics: raw.has_vertex_stores_and_atomics,
        max_storage_buffer_range: raw.max_storage_buffer_range,
        max_workgroup_memory: raw.max_workgroup_memory,
        subgroup_ops: raw.subgroup_ops,
        subgroup_size: raw.subgroup_size,
        ssbo_offset_align: raw.ssbo_offset_align,
        max_immediate_bytes: raw.max_immediate_bytes,
        wgsl_matrix_tier: air2_core::SubgroupMatrixTier::Auto,
        quirk_flags: GpuQuirkFlags::from_bits_truncate(quirk_bits),
    };
    if !tc.quirk_flags.is_empty() {
        tc.quirk_flags.apply_to_caps(&mut tc);
    }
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

pub(crate) fn parse_func_consts(
    fc_ptr: *const Air2FuncConst,
    num_fc: usize,
) -> Result<BTreeMap<u32, FunctionConstantValue>, AirError> {
    if num_fc == 0 {
        return Ok(BTreeMap::new());
    }
    if fc_ptr.is_null() {
        return Err(AirError::InvalidInput(
            "fc pointer is null with non-zero num_fc".to_string(),
        ));
    }
    if num_fc > MAX_FUNC_CONST_ENTRIES {
        return Err(AirError::InvalidInput(format!(
            "num_fc {num_fc} exceeds maximum {MAX_FUNC_CONST_ENTRIES}"
        )));
    }
    // SAFETY: caller guarantees `fc_ptr` is valid for `num_fc` readable entries.
    let entries = unsafe { std::slice::from_raw_parts(fc_ptr, num_fc) };
    let mut map = BTreeMap::new();
    for entry in entries {
        if entry.index > MAX_FC_SPEC_ID {
            return Err(AirError::InvalidInput(format!(
                "function constant index {} exceeds {MAX_FC_SPEC_ID}",
                entry.index
            )));
        }
        let val = match entry.fc_type {
            FC_TYPE_BOOL => FunctionConstantValue::Bool(entry.value_bits != 0),
            FC_TYPE_U32 => FunctionConstantValue::U32(entry.value_bits as u32),
            FC_TYPE_I32 => FunctionConstantValue::I32(entry.value_bits as u32 as i32),
            FC_TYPE_F32 => FunctionConstantValue::F32(f32::from_bits(entry.value_bits as u32)),
            FC_TYPE_U64 => FunctionConstantValue::U64(entry.value_bits),
            FC_TYPE_I64 => FunctionConstantValue::I64(entry.value_bits as i64),
            other => {
                return Err(AirError::InvalidInput(format!(
                    "unknown function constant type {other}"
                )));
            }
        };
        map.insert(entry.index, val);
    }
    Ok(map)
}

pub(crate) fn parse_c_str<'a>(p: *const c_char, label: &str) -> Result<&'a str, AirError> {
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

pub(crate) fn slice_from_raw<'a>(
    data: *const u8,
    len: usize,
    label: &str,
) -> Result<&'a [u8], AirError> {
    if data.is_null() || len == 0 {
        return Err(AirError::InvalidInput(format!("{label} buffer is empty")));
    }
    if len > isize::MAX as usize {
        return Err(AirError::InvalidInput(format!(
            "{label} buffer length {len} exceeds maximum addressable size"
        )));
    }
    // SAFETY: caller guarantees `data` is valid for `len` readable bytes.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(crate) fn vec_to_raw_owned(mut data: Vec<u8>) -> (*mut u8, usize) {
    data.shrink_to_fit();
    let boxed = data.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    (ptr, len)
}

pub(crate) fn zero_result(out: *mut Air2CompileResult) {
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

pub(crate) fn write_compile_output(
    out: *mut Air2CompileResult,
    compiled: CompiledOutput,
) -> Result<(), AirError> {
    write_compile_output_with_meta(out, compiled, None)
}

pub(crate) fn write_compile_output_with_meta(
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

pub(crate) fn write_tg_slots_out(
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

pub(crate) fn guard_ffi<F>(err_buf: *mut c_char, err_cap: usize, f: F) -> Air2Status
where
    F: FnOnce() -> Result<(), AirError>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        f()
    })) {
        Ok(Ok(())) => Air2Status::Ok,
        Ok(Err(e)) => {
            if let Some(refusal) = e.refusal() {
                set_last_refusal(refusal.clone());
            }
            write_err(err_buf, err_cap, &e.to_string());
            map_error(&e)
        }
        Err(_) => {
            write_err(
                err_buf,
                err_cap,
                "internal compiler panic trapped at FFI boundary",
            );
            Air2Status::ErrInternal
        }
    }
}
