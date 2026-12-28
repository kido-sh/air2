// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Native LLVM-backed Apple AIR to Vulkan 1.3 SPIR-V backend (`air2-llvm`).
//!
//! Wraps the battle-hardened C++ `air2spv` compiler with safe Rust types, configurable
//! `LocalSizeId` SpecId base (`65536` default, `1000` for Hikari G18), and first-class
//! capability-gated `SPV_KHR_cooperative_matrix` 8x8 MMA lowering.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

use air2_core::{
    AirError, Backend, CompiledOutput, TargetCaps, INPUT_AIR_BITCODE, INPUT_METALLIB, TARGET_SPIRV,
};

const SPV_HDR_BYTES: usize = 20;
const ERR_BUF_CAP: usize = 512;
const AIR2SPV_MAX_TG_SLOTS: usize = 32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Air2SpvTgSlot {
    slot: u32,
    elem_size: u32,
    elem_align: u32,
    alloc_bytes: u32,
    atomic: bool,
    _pad: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Air2SpvCaps {
    has_float16: bool,
    has_bfloat16: bool,
    has_int16: bool,
    has_int8: bool,
    has_storage_16bit: bool,
    has_storage_8bit: bool,
    has_int64: bool,
    has_coop_matrix_fp16_8x8: bool,
    has_coop_matrix_fp32_8x8: bool,
    has_subgroup_extended_types: bool,
    local_size_spec_id_base: u32,
    max_workgroup_memory: u32,
    subgroup_ops: u32,
    subgroup_size: u32,
    ssbo_offset_align: u32,
}

impl From<&TargetCaps> for Air2SpvCaps {
    fn from(c: &TargetCaps) -> Self {
        Self {
            has_float16: c.has_float16,
            has_bfloat16: c.has_bfloat16,
            has_int16: c.has_int16,
            has_int8: c.has_int8,
            has_storage_16bit: c.has_storage_16bit,
            has_storage_8bit: c.has_storage_8bit,
            has_int64: c.has_int64,
            has_coop_matrix_fp16_8x8: c.has_coop_matrix_fp16_8x8,
            has_coop_matrix_fp32_8x8: c.has_coop_matrix_fp32_8x8,
            has_subgroup_extended_types: c.has_subgroup_extended_types,
            local_size_spec_id_base: c.effective_local_size_spec_id_base(),
            max_workgroup_memory: c.max_workgroup_memory,
            subgroup_ops: c.subgroup_ops,
            subgroup_size: c.subgroup_size,
            ssbo_offset_align: c.ssbo_offset_align,
        }
    }
}

#[repr(C)]
#[derive(Debug)]
struct Air2SpvResult {
    spirv: *mut u32,
    spirv_bytes: usize,
    binding_mask: u32,
    readonly_mask: u32,
    num_tg_slots: u32,
    tg_slots: [Air2SpvTgSlot; AIR2SPV_MAX_TG_SLOTS],
}

extern "C" {
    fn air2spv_compile_bitcode(
        bc: *const u8,
        bc_len: usize,
        kernel_name: *const c_char,
        caps: *const Air2SpvCaps,
        out: *mut Air2SpvResult,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn air2spv_compile_metallib(
        mlib: *const u8,
        mlib_len: usize,
        kernel_name: *const c_char,
        caps: *const Air2SpvCaps,
        out: *mut Air2SpvResult,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> bool;

    fn air2spv_free(ptr: *mut c_void);
}

/// Dynamic threadgroup slot allocation emitted by `air2-llvm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledTgSlot {
    pub slot: u32,
    pub elem_size: u32,
    pub elem_align: u32,
    pub alloc_bytes: u32,
    pub atomic: bool,
}

/// Compiled SPIR-V 1.6 compute module and buffer binding metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledSpirv {
    /// Emitted SPIR-V 32-bit words (starts with `0x07230203`).
    pub words: Vec<u32>,
    /// Bitmask of referenced Metal buffer binding slots (`0..31`).
    pub binding_mask: u32,
    /// Bitmask of read-only buffer binding slots (`0..31`).
    pub readonly_mask: u32,
    /// Exact dynamic `[[threadgroup(slot)]]` arrays emitted into the SPIR-V module.
    pub tg_slots: Vec<CompiledTgSlot>,
}

impl CompiledSpirv {
    /// Serialize SPIR-V words to little-endian bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn c_err_string(buf: &[c_char]) -> String {
    // SAFETY: buf is always NUL-terminated before inspection.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn take_result(raw: Air2SpvResult) -> Result<CompiledSpirv, AirError> {
    if raw.spirv.is_null() || raw.spirv_bytes < SPV_HDR_BYTES || (raw.spirv_bytes & 3) != 0 {
        if !raw.spirv.is_null() {
            // SAFETY: pointer was allocated by air2spv C++ backend.
            unsafe { air2spv_free(raw.spirv.cast::<c_void>()) };
        }
        return Err(AirError::Backend(
            "air2spv returned invalid SPIR-V buffer".to_string(),
        ));
    }
    let word_count = raw.spirv_bytes / 4;
    // SAFETY: air2spv allocated `word_count` initialized u32 words.
    let slice = unsafe { std::slice::from_raw_parts(raw.spirv, word_count) };
    let words = slice.to_vec();
    // SAFETY: pointer was allocated by air2spv C++ backend.
    unsafe { air2spv_free(raw.spirv.cast::<c_void>()) };

    let n_tg = (raw.num_tg_slots as usize).min(AIR2SPV_MAX_TG_SLOTS);
    let tg_slots = raw.tg_slots[..n_tg]
        .iter()
        .map(|s| CompiledTgSlot {
            slot: s.slot,
            elem_size: s.elem_size,
            elem_align: s.elem_align,
            alloc_bytes: s.alloc_bytes,
            atomic: s.atomic,
        })
        .collect();

    Ok(CompiledSpirv {
        words,
        binding_mask: raw.binding_mask,
        readonly_mask: raw.readonly_mask,
        tg_slots,
    })
}

/// Compile raw Apple AIR LLVM bitcode (or `0x0B17C0DE` wrapped bitcode) into SPIR-V 1.6.
pub fn compile_bitcode_to_spirv(
    bitcode: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<CompiledSpirv, AirError> {
    caps.validate()?;
    let raw_bc = air2_core::unwrap_bitcode_slice(bitcode)?;
    let c_name = CString::new(kernel_name)
        .map_err(|_| AirError::InvalidInput("kernel name contains NUL byte".to_string()))?;
    let c_caps = Air2SpvCaps::from(caps);
    let mut out = Air2SpvResult {
        spirv: std::ptr::null_mut(),
        spirv_bytes: 0,
        binding_mask: 0,
        readonly_mask: 0,
        num_tg_slots: 0,
        tg_slots: [Air2SpvTgSlot::default(); AIR2SPV_MAX_TG_SLOTS],
    };
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];

    // SAFETY: all pointers and lengths are valid for the duration of the FFI call.
    let ok = unsafe {
        air2spv_compile_bitcode(
            raw_bc.as_ptr(),
            raw_bc.len(),
            c_name.as_ptr(),
            &c_caps,
            &mut out,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if !ok {
        if !out.spirv.is_null() {
            // SAFETY: defensive free if C++ side populated output before failing.
            unsafe { air2spv_free(out.spirv.cast::<c_void>()) };
        }
        return Err(AirError::Backend(c_err_string(&err_buf)));
    }
    take_result(out)
}

/// Compile an Apple `.metallib` archive (or Mach-O FAT wrapping MTLB) into SPIR-V 1.6.
pub fn compile_metallib_to_spirv(
    metallib: &[u8],
    kernel_name: &str,
    caps: &TargetCaps,
) -> Result<CompiledSpirv, AirError> {
    caps.validate()?;
    if metallib.is_empty() {
        return Err(AirError::InvalidInput("metallib buffer is empty".to_string()));
    }
    let c_name = CString::new(kernel_name)
        .map_err(|_| AirError::InvalidInput("kernel name contains NUL byte".to_string()))?;
    let c_caps = Air2SpvCaps::from(caps);
    let mut out = Air2SpvResult {
        spirv: std::ptr::null_mut(),
        spirv_bytes: 0,
        binding_mask: 0,
        readonly_mask: 0,
        num_tg_slots: 0,
        tg_slots: [Air2SpvTgSlot::default(); AIR2SPV_MAX_TG_SLOTS],
    };
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];

    // SAFETY: all pointers and lengths are valid for the duration of the FFI call.
    let ok = unsafe {
        air2spv_compile_metallib(
            metallib.as_ptr(),
            metallib.len(),
            c_name.as_ptr(),
            &c_caps,
            &mut out,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if !ok {
        if !out.spirv.is_null() {
            // SAFETY: defensive free if C++ side populated output before failing.
            unsafe { air2spv_free(out.spirv.cast::<c_void>()) };
        }
        return Err(AirError::Backend(c_err_string(&err_buf)));
    }
    take_result(out)
}

/// Hub-and-spoke [`Backend`] implementation compiling Apple AIR to Vulkan 1.3 SPIR-V.
#[derive(Debug, Clone, Default)]
pub struct SpirvBackend;

impl Backend for SpirvBackend {
    fn name(&self) -> &str {
        "air2-llvm-spirv"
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
        let compiled = match input_format {
            INPUT_AIR_BITCODE => compile_bitcode_to_spirv(air, kernel_name, caps)?,
            INPUT_METALLIB => compile_metallib_to_spirv(air, kernel_name, caps)?,
            other => {
                return Err(AirError::InvalidInput(format!(
                    "air2-llvm backend expects AIR or metallib input, got 0x{other:x}"
                )));
            }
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
}
