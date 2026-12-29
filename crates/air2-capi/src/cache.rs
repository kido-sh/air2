// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! C99 ABI wrapper for the content-addressed persistent compilation cache (`air2-cache`).

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use air2_cache::{
    default_compiler_version, hash_input_bytes, CacheConfig, CacheKey, CacheKeyInput, CacheMode,
    CachedArtifact, CachedGraphicsInfo, CachedTgSlot, CompileCacheOptions, DiskCache, InputDigest,
    AIR2_CACHE_SCHEMA_VERSION, DEFAULT_MAX_CACHE_BYTES, DEFAULT_MAX_ENTRY_BYTES,
    DEFAULT_TOUCH_INTERVAL_SECS, MAX_CACHED_TG_SLOTS,
};
use air2_core::{
    AirError, ArchiveError, CompiledOutput, TargetProfile, INPUT_MSL_SOURCE, TARGET_WGSL,
};

use crate::abi::{
    clear_last_refusal, guard_ffi, parse_c_str, parse_caps, parse_func_consts, result_meta_table,
    slice_from_raw, write_compile_output_with_meta, zero_result, Air2CompileResult, Air2FuncConst,
    Air2GraphicsInfo, Air2Status, Air2TargetCaps, Air2TgSlotInfo, ResultReflectionMeta,
    AIR2_ABI_VERSION,
};
use crate::compile::resolve_runtime_opt_passes;
use crate::Air2Context;

/// Bit 31 flag in `Air2CacheKeyDesc::opt_passes_bits` selecting an explicit 4-bit pass mask.
pub const AIR2_CACHE_OPT_PASSES_EXPLICIT: u32 = 0x8000_0000;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2CacheConfig {
    pub struct_size: u32,
    pub abi_version: u32,
    pub mode: u32,
    pub max_entry_bytes: u32,
    pub max_bytes: u64,
    pub dir: *const c_char,
    pub fsync_writes: bool,
    pub _pad: [u8; 3],
    pub touch_interval_secs: u32,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Air2CacheKeyDesc {
    pub struct_size: u32,
    pub abi_version: u32,
    pub input_format: u32,
    pub target_format: u32,
    pub input: *const u8,
    pub input_len: usize,
    pub entry_point: *const c_char,
    pub caps: *const Air2TargetCaps,
    pub fc: *const Air2FuncConst,
    pub num_fc: usize,
    pub extra_opts: *const u8,
    pub extra_opts_len: usize,
    pub compiler_version: *const c_char,
    pub quirk_flags: u64,
    pub dynamic_tg_bytes: u32,
    pub opt_passes_bits: u32,
    pub input_digest: [u8; 32],
    pub has_input_digest: bool,
    pub _digest_pad: [u8; 3],
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Air2CacheStats {
    pub struct_size: u32,
    pub abi_version: u32,
    pub hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
    pub corruptions: u64,
    pub io_errors: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub estimated_bytes: u64,
}

// Compile-time ABI layout parity checks matching `include/air2.h`.
const _: () = {
    assert!(AIR2_CACHE_SCHEMA_VERSION == 1);
    assert!(std::mem::size_of::<Air2CacheStats>() == 80);
    assert!(std::mem::align_of::<Air2CacheStats>() == 8);
    #[cfg(target_pointer_width = "64")]
    {
        assert!(std::mem::size_of::<Air2CacheConfig>() == 56);
        assert!(std::mem::align_of::<Air2CacheConfig>() == 8);
        assert!(std::mem::size_of::<Air2CacheKeyDesc>() == 152);
        assert!(std::mem::align_of::<Air2CacheKeyDesc>() == 8);
    }
};

/// Opaque C handle to a thread-safe persistent compilation cache.
pub struct Air2Cache {
    pub(crate) inner: Arc<DiskCache>,
}

pub(crate) fn capi_compiler_version() -> String {
    default_compiler_version(cfg!(feature = "llvm"))
}

pub(crate) fn graphics_info_to_cached(g: &Air2GraphicsInfo) -> CachedGraphicsInfo {
    CachedGraphicsInfo {
        fn_type: g.fn_type,
        bind_group: g.bind_group,
        texture_mask: g.texture_mask,
        sampler_mask: g.sampler_mask,
        vertex_input_mask: g.vertex_input_mask,
        color_output_mask: g.color_output_mask,
        varying_count: g.varying_count,
        writes_depth: g.writes_depth,
        early_fragment_tests: g.early_fragment_tests,
        writes_stencil: g.writes_stencil,
        uses_layer: g.uses_layer,
        immediate_slot: g.immediate_slot,
        immediate_size: g.immediate_size,
        accel_struct_mask: g.accel_struct_mask,
        color_input_mask: g.color_input_mask,
        num_tg_slots: g.num_tg_slots,
        tg_slot_mask: g.tg_slot_mask,
        push_ssbo_mask: g.push_ssbo_mask,
        shader_flags: g.shader_flags,
    }
}

pub(crate) fn graphics_info_from_cached(g: &CachedGraphicsInfo) -> Air2GraphicsInfo {
    Air2GraphicsInfo {
        struct_size: std::mem::size_of::<Air2GraphicsInfo>() as u32,
        abi_version: AIR2_ABI_VERSION,
        fn_type: g.fn_type,
        _pad: [0; 3],
        bind_group: g.bind_group,
        texture_mask: g.texture_mask,
        sampler_mask: g.sampler_mask,
        vertex_input_mask: g.vertex_input_mask,
        color_output_mask: g.color_output_mask,
        varying_count: g.varying_count,
        writes_depth: g.writes_depth,
        early_fragment_tests: g.early_fragment_tests,
        writes_stencil: g.writes_stencil,
        uses_layer: g.uses_layer,
        immediate_slot: g.immediate_slot,
        immediate_size: g.immediate_size,
        accel_struct_mask: g.accel_struct_mask,
        color_input_mask: g.color_input_mask,
        num_tg_slots: g.num_tg_slots,
        tg_slot_mask: g.tg_slot_mask,
        push_ssbo_mask: g.push_ssbo_mask,
        shader_flags: g.shader_flags,
    }
}

pub(crate) fn tg_slot_to_cached(s: &Air2TgSlotInfo) -> CachedTgSlot {
    CachedTgSlot {
        slot: s.slot,
        elem_size: s.elem_size,
        elem_align: s.elem_align,
        alloc_bytes: s.alloc_bytes,
        atomic: s.atomic,
    }
}

pub(crate) fn tg_slot_from_cached(s: &CachedTgSlot) -> Air2TgSlotInfo {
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

pub(crate) fn artifact_from_compiled(
    compiled: &CompiledOutput,
    meta: Option<&ResultReflectionMeta>,
) -> CachedArtifact {
    let (graphics_info, tg_slots) = match meta {
        Some(m) => {
            let mut gi = graphics_info_to_cached(&m.info);
            let slots: Vec<CachedTgSlot> = m.tg_slots.iter().map(tg_slot_to_cached).collect();
            gi.num_tg_slots = slots.len() as u32;
            (Some(gi), slots)
        }
        None => (None, Vec::new()),
    };
    CachedArtifact {
        target_format: compiled.target_format,
        binding_mask: compiled.binding_mask,
        readonly_mask: compiled.readonly_mask,
        workgroup_size: compiled.workgroup_size,
        entry_point: compiled.entry_point.clone(),
        bytecode: compiled.bytes.clone(),
        graphics_info,
        tg_slots,
    }
}

pub(crate) fn compiled_from_artifact(
    art: CachedArtifact,
) -> (CompiledOutput, Option<ResultReflectionMeta>) {
    let meta = art.graphics_info.map(|gi| ResultReflectionMeta {
        info: graphics_info_from_cached(&gi),
        tg_slots: art.tg_slots.iter().map(tg_slot_from_cached).collect(),
    });
    let compiled = CompiledOutput {
        bytes: art.bytecode,
        target_format: art.target_format,
        binding_mask: art.binding_mask,
        readonly_mask: art.readonly_mask,
        workgroup_size: art.workgroup_size,
        entry_point: art.entry_point,
    };
    (compiled, meta)
}

fn parse_key_desc(desc_ptr: *const Air2CacheKeyDesc) -> Result<(CacheKey, u32), AirError> {
    if desc_ptr.is_null() {
        return Err(AirError::InvalidInput(
            "air2_cache_key_desc_t pointer is null".to_string(),
        ));
    }
    // SAFETY: validated non-null pointer.
    let desc = unsafe { &*desc_ptr };
    if desc.struct_size as usize != std::mem::size_of::<Air2CacheKeyDesc>() {
        return Err(AirError::InvalidInput(format!(
            "air2_cache_key_desc_t struct_size mismatch: got {}, expected {}",
            desc.struct_size,
            std::mem::size_of::<Air2CacheKeyDesc>()
        )));
    }
    if desc.abi_version != AIR2_ABI_VERSION {
        return Err(AirError::InvalidInput(format!(
            "air2_cache_key_desc_t abi_version mismatch: got {}, expected {}",
            desc.abi_version, AIR2_ABI_VERSION
        )));
    }
    if desc.reserved != [0; 3] {
        return Err(AirError::InvalidInput(
            "air2_cache_key_desc_t reserved fields must be zero".to_string(),
        ));
    }
    if desc.input_format == 0 || desc.target_format == 0 {
        return Err(AirError::InvalidInput(
            "cache key input_format and target_format must be non-zero".to_string(),
        ));
    }
    if desc.input_format == INPUT_MSL_SOURCE {
        return Err(AirError::Unsupported(
            "persistent C ABI cache keys do not support raw MSL source without macro descriptors"
                .to_string(),
        ));
    }

    let input_digest = if desc.has_input_digest {
        InputDigest(desc.input_digest)
    } else {
        let input_bytes = slice_from_raw(desc.input, desc.input_len, "cache_key.input")?;
        hash_input_bytes(input_bytes)
    };

    let opt_passes_bits = if desc.opt_passes_bits == 0 {
        resolve_runtime_opt_passes().1
    } else if (desc.opt_passes_bits & AIR2_CACHE_OPT_PASSES_EXPLICIT) != 0 {
        let mask = desc.opt_passes_bits & !AIR2_CACHE_OPT_PASSES_EXPLICIT;
        if mask > 0x0f {
            return Err(AirError::InvalidInput(format!(
                "invalid opt_passes_bits mask 0x{mask:x} (expected 0x0..=0x0f)"
            )));
        }
        mask
    } else {
        return Err(AirError::InvalidInput(
            "non-zero opt_passes_bits must set AIR2_CACHE_OPT_PASSES_EXPLICIT".to_string(),
        ));
    };

    let entry_point = parse_c_str(desc.entry_point, "cache_key.entry_point")?;
    let default_prof = if desc.target_format == TARGET_WGSL {
        TargetProfile::WebGpu
    } else {
        TargetProfile::VulkanGeneric
    };
    let (tc, wg) = parse_caps(desc.caps, default_prof)?;
    let fc_map = parse_func_consts(desc.fc, desc.num_fc)?;
    let extra_opts: &[u8] = if desc.extra_opts_len == 0 {
        &[]
    } else {
        slice_from_raw(desc.extra_opts, desc.extra_opts_len, "cache_key.extra_opts")?
    };
    let default_ver = capi_compiler_version();
    let compiler_ver = if desc.compiler_version.is_null() {
        default_ver.as_str()
    } else {
        parse_c_str(desc.compiler_version, "cache_key.compiler_version")?
    };

    let key = CacheKeyInput {
        input_digest,
        input_format: desc.input_format,
        entry_point,
        target_backend: desc.target_format,
        target_caps: &tc,
        compiler_version: compiler_ver,
        options: CompileCacheOptions {
            wgsl_workgroup_size: wg,
            function_constants: &fc_map,
            msl_macros: &[],
            dynamic_tg_bytes: desc.dynamic_tg_bytes,
            quirk_flags: desc.quirk_flags,
            opt_passes_bits,
            extra_options: extra_opts,
        },
    }
    .compute_key();
    Ok((key, desc.target_format))
}

/// # Safety
/// `input` must be valid for `input_len` bytes, and `out_digest` must point to 32 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_hash_input(
    input: *const u8,
    input_len: usize,
    out_digest: *mut u8,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if out_digest.is_null() {
            return Err(AirError::InvalidInput(
                "out_digest pointer is null".to_string(),
            ));
        }
        let bytes = slice_from_raw(input, input_len, "cache_hash.input")?;
        let digest = hash_input_bytes(bytes);
        // SAFETY: caller guarantees `out_digest` has capacity for 32 bytes.
        unsafe {
            ptr::copy_nonoverlapping(digest.0.as_ptr(), out_digest, 32);
        }
        Ok(())
    })
}

/// # Safety
/// `cfg` must be a valid writable pointer to `Air2CacheConfig`. `dir` may be null.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_config_init(
    cfg: *mut Air2CacheConfig,
    mode: u32,
    dir: *const c_char,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if cfg.is_null() {
            return Err(AirError::InvalidInput(
                "air2_cache_config_t pointer is null".to_string(),
            ));
        }
        let m = CacheMode::from_u32(mode)
            .ok_or_else(|| AirError::InvalidInput(format!("unknown cache mode {mode}")))?;
        // SAFETY: validated non-null writable pointer.
        unsafe {
            *cfg = Air2CacheConfig {
                struct_size: std::mem::size_of::<Air2CacheConfig>() as u32,
                abi_version: AIR2_ABI_VERSION,
                mode: m as u32,
                max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
                max_bytes: DEFAULT_MAX_CACHE_BYTES,
                dir,
                fsync_writes: false,
                _pad: [0; 3],
                touch_interval_secs: DEFAULT_TOUCH_INTERVAL_SECS as u32,
                reserved: [0; 4],
            };
        }
        Ok(())
    })
}

/// # Safety
/// `cfg` and `out_cache` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_open(
    cfg: *const Air2CacheConfig,
    out_cache: *mut *mut Air2Cache,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    if !out_cache.is_null() {
        // SAFETY: initialize output cleanly before fallible work.
        unsafe {
            *out_cache = ptr::null_mut();
        }
    }
    guard_ffi(err_buf, err_cap, || {
        if cfg.is_null() || out_cache.is_null() {
            return Err(AirError::InvalidInput(
                "cache config or output pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointer.
        let c = unsafe { &*cfg };
        if c.struct_size as usize != std::mem::size_of::<Air2CacheConfig>() {
            return Err(AirError::InvalidInput(format!(
                "air2_cache_config_t struct_size mismatch: got {}, expected {}",
                c.struct_size,
                std::mem::size_of::<Air2CacheConfig>()
            )));
        }
        if c.abi_version != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_cache_config_t abi_version mismatch: got {}, expected {}",
                c.abi_version, AIR2_ABI_VERSION
            )));
        }
        if c.reserved != [0; 4] {
            return Err(AirError::InvalidInput(
                "air2_cache_config_t reserved fields must be zero".to_string(),
            ));
        }
        let mode = CacheMode::from_u32(c.mode)
            .ok_or_else(|| AirError::InvalidInput(format!("unknown cache mode {}", c.mode)))?;

        let rust_cfg = if mode == CacheMode::Off {
            CacheConfig::disabled()
        } else {
            let dir_str = parse_c_str(c.dir, "cache_config.dir")?;
            CacheConfig {
                dir: PathBuf::from(dir_str),
                mode,
                max_bytes: c.max_bytes,
                max_entry_bytes: c.max_entry_bytes,
                fsync_writes: c.fsync_writes,
                touch_interval_secs: u64::from(c.touch_interval_secs),
            }
        };

        let disk = DiskCache::open(rust_cfg).map_err(|e| match e {
            air2_cache::CacheError::InvalidConfig(m) | air2_cache::CacheError::UnsafePath(m) => {
                AirError::InvalidInput(m)
            }
            other => AirError::Backend(other.to_string()),
        })?;
        let handle = Box::into_raw(Box::new(Air2Cache {
            inner: Arc::new(disk),
        }));
        // SAFETY: validated non-null writable pointer.
        unsafe {
            *out_cache = handle;
        }
        Ok(())
    })
}

/// # Safety
/// `cache` must be null or a pointer returned by `air2_cache_open`.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_close(cache: *mut Air2Cache) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        clear_last_refusal();
        if !cache.is_null() {
            // SAFETY: pointer was created by `air2_cache_open`.
            unsafe { drop(Box::from_raw(cache)) };
        }
    }));
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_get(
    cache: *mut Air2Cache,
    key_desc: *const Air2CacheKeyDesc,
    out: *mut Air2CompileResult,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    zero_result(out);
    guard_ffi(err_buf, err_cap, || {
        if cache.is_null() || out.is_null() {
            return Err(AirError::InvalidInput(
                "cache handle or output result pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointer.
        let disk = unsafe { &(*cache).inner };
        if !disk.is_enabled() {
            return Err(AirError::Archive(ArchiveError::NotFound(
                "cache disabled".to_string(),
            )));
        }
        let (key, expected_target) = parse_key_desc(key_desc)?;
        match disk.get(&key) {
            Ok(Some(art)) => {
                if art.target_format != expected_target {
                    return Err(AirError::Archive(ArchiveError::NotFound(
                        "cached artifact target_format mismatch".to_string(),
                    )));
                }
                let (compiled, meta) = compiled_from_artifact(art);
                write_compile_output_with_meta(out, compiled, meta)
            }
            Ok(None) => Err(AirError::Archive(ArchiveError::NotFound(
                "cache miss".to_string(),
            ))),
            Err(e) => Err(AirError::Backend(e.to_string())),
        }
    })
}

/// # Safety
/// All non-null pointers must be valid for their declared lengths.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_put(
    cache: *mut Air2Cache,
    key_desc: *const Air2CacheKeyDesc,
    res: *const Air2CompileResult,
    gfx_info: *const Air2GraphicsInfo,
    tg_slots: *const Air2TgSlotInfo,
    num_tg_slots: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    guard_ffi(err_buf, err_cap, || {
        if cache.is_null() || res.is_null() {
            return Err(AirError::InvalidInput(
                "cache handle or compile result pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointer.
        let disk = unsafe { &(*cache).inner };
        if disk.mode() != CacheMode::ReadWrite {
            return Ok(());
        }
        let (key, expected_target) = parse_key_desc(key_desc)?;
        // SAFETY: validated non-null pointer.
        let r = unsafe { &*res };
        if r.target_format != expected_target {
            return Err(AirError::InvalidInput(format!(
                "result.target_format 0x{:x} disagrees with key target_format 0x{:x}",
                r.target_format, expected_target
            )));
        }
        if num_tg_slots > MAX_CACHED_TG_SLOTS {
            return Err(AirError::InvalidInput(format!(
                "num_tg_slots {num_tg_slots} exceeds maximum {MAX_CACHED_TG_SLOTS}"
            )));
        }
        if num_tg_slots > 0 && tg_slots.is_null() {
            return Err(AirError::InvalidInput(
                "tg_slots is null with non-zero num_tg_slots".to_string(),
            ));
        }
        if gfx_info.is_null() && num_tg_slots > 0 {
            return Err(AirError::InvalidInput(
                "num_tg_slots is non-zero but gfx_info is null".to_string(),
            ));
        }

        let raw_slice = slice_from_raw(r.data, r.data_len, "result.data")?;
        // Avoid allocating a huge copy when the bytecode alone exceeds the cache's single-entry cap.
        if raw_slice.len() > disk.max_single_entry_bytes() {
            return Ok(());
        }

        let entry_point = if r.entry_point.is_null() {
            "main".to_string()
        } else {
            // SAFETY: caller guarantees NUL-terminated entry_point string.
            unsafe { CStr::from_ptr(r.entry_point) }
                .to_str()
                .map_err(|_| {
                    AirError::InvalidInput("result.entry_point is not valid UTF-8".to_string())
                })?
                .to_string()
        };

        let (cached_gfx, cached_tg) = if !gfx_info.is_null() {
            // SAFETY: validated non-null pointer.
            let g = unsafe { &*gfx_info };
            if g.struct_size != 0
                && g.struct_size as usize != std::mem::size_of::<Air2GraphicsInfo>()
            {
                return Err(AirError::InvalidInput(format!(
                    "air2_graphics_info_t struct_size mismatch: got {}, expected {}",
                    g.struct_size,
                    std::mem::size_of::<Air2GraphicsInfo>()
                )));
            }
            if g.abi_version != 0 && g.abi_version != AIR2_ABI_VERSION {
                return Err(AirError::InvalidInput(format!(
                    "air2_graphics_info_t abi_version mismatch: got {}, expected {}",
                    g.abi_version, AIR2_ABI_VERSION
                )));
            }
            let slots: Vec<CachedTgSlot> = if num_tg_slots > 0 {
                // SAFETY: caller guarantees `tg_slots` holds `num_tg_slots` readable entries.
                let slice = unsafe { std::slice::from_raw_parts(tg_slots, num_tg_slots) };
                for s in slice {
                    if s.struct_size != 0
                        && s.struct_size as usize != std::mem::size_of::<Air2TgSlotInfo>()
                    {
                        return Err(AirError::InvalidInput(
                            "air2_tg_slot_info_t struct_size mismatch".to_string(),
                        ));
                    }
                    if s.abi_version != 0 && s.abi_version != AIR2_ABI_VERSION {
                        return Err(AirError::InvalidInput(
                            "air2_tg_slot_info_t abi_version mismatch".to_string(),
                        ));
                    }
                }
                slice.iter().map(tg_slot_to_cached).collect()
            } else {
                Vec::new()
            };
            let cg = graphics_info_to_cached(g);
            if cg.num_tg_slots as usize != slots.len() {
                return Err(AirError::InvalidInput(format!(
                    "graphics_info.num_tg_slots ({}) disagrees with num_tg_slots ({})",
                    cg.num_tg_slots,
                    slots.len()
                )));
            }
            (Some(cg), slots)
        } else {
            let live_meta = result_meta_table()
                .lock()
                .ok()
                .and_then(|tbl| tbl.get(&(r.data as usize)).cloned());
            match live_meta {
                Some(m) => {
                    let mut cg = graphics_info_to_cached(&m.info);
                    let slots: Vec<CachedTgSlot> =
                        m.tg_slots.iter().map(tg_slot_to_cached).collect();
                    cg.num_tg_slots = slots.len() as u32;
                    (Some(cg), slots)
                }
                None => (None, Vec::new()),
            }
        };

        let art = CachedArtifact {
            target_format: r.target_format,
            binding_mask: r.binding_mask,
            readonly_mask: r.readonly_mask,
            workgroup_size: r.workgroup_size,
            entry_point,
            bytecode: raw_slice.to_vec(),
            graphics_info: cached_gfx,
            tg_slots: cached_tg,
        };
        disk.put(&key, &art).map_err(|e| match e {
            air2_cache::CacheError::InvalidConfig(_)
            | air2_cache::CacheError::UnsafePath(_)
            | air2_cache::CacheError::Format(_) => AirError::InvalidInput(e.to_string()),
            other => AirError::Backend(other.to_string()),
        })?;
        Ok(())
    })
}

/// # Safety
/// `cache` and `out_stats` must be valid pointers. Caller must zero-initialize `*out_stats`
/// (or set `struct_size` and `abi_version`) before invoking.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_stats(
    cache: *const Air2Cache,
    out_stats: *mut Air2CacheStats,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if cache.is_null() || out_stats.is_null() {
            return Err(AirError::InvalidInput(
                "cache handle or stats pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointers.
        let o = unsafe { &mut *out_stats };
        if o.struct_size != 0 && o.struct_size as usize != std::mem::size_of::<Air2CacheStats>() {
            return Err(AirError::InvalidInput(format!(
                "air2_cache_stats_t struct_size mismatch: got {}, expected {}",
                o.struct_size,
                std::mem::size_of::<Air2CacheStats>()
            )));
        }
        if o.abi_version != 0 && o.abi_version != AIR2_ABI_VERSION {
            return Err(AirError::InvalidInput(format!(
                "air2_cache_stats_t abi_version mismatch: got {}, expected {}",
                o.abi_version, AIR2_ABI_VERSION
            )));
        }
        let st = unsafe { (*cache).inner.stats() };
        *o = Air2CacheStats {
            struct_size: std::mem::size_of::<Air2CacheStats>() as u32,
            abi_version: AIR2_ABI_VERSION,
            hits: st.hits,
            misses: st.misses,
            puts: st.puts,
            evictions: st.evictions,
            corruptions: st.corruptions,
            io_errors: st.io_errors,
            bytes_read: st.bytes_read,
            bytes_written: st.bytes_written,
            estimated_bytes: st.estimated_bytes,
        };
        Ok(())
    })
}

/// # Safety
/// `cache` must be a valid pointer; `out_removed` may be null.
#[no_mangle]
pub unsafe extern "C" fn air2_cache_purge(
    cache: *mut Air2Cache,
    out_removed: *mut u64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> Air2Status {
    if !out_removed.is_null() {
        // SAFETY: zero output on entry.
        unsafe {
            *out_removed = 0;
        }
    }
    guard_ffi(err_buf, err_cap, || {
        if cache.is_null() {
            return Err(AirError::InvalidInput(
                "cache handle pointer is null".to_string(),
            ));
        }
        // SAFETY: validated non-null pointer.
        let removed = unsafe { (*cache).inner.purge() }
            .map_err(|e| AirError::Backend(e.to_string()))?;
        if !out_removed.is_null() {
            // SAFETY: caller passed writable pointer.
            unsafe {
                *out_removed = removed;
            }
        }
        Ok(())
    })
}

/// # Safety
/// `ctx` must be a valid pointer returned by `air2_context_create`; `cache` may be null to detach.
#[no_mangle]
pub unsafe extern "C" fn air2_context_set_cache(
    ctx: *mut Air2Context,
    cache: *mut Air2Cache,
) -> Air2Status {
    guard_ffi(ptr::null_mut(), 0, || {
        if ctx.is_null() {
            return Err(AirError::InvalidInput("context pointer is null".to_string()));
        }
        let next = if cache.is_null() {
            None
        } else {
            // SAFETY: caller guarantees `cache` is a live `Air2Cache`.
            Some(Arc::clone(unsafe { &(*cache).inner }))
        };
        // SAFETY: caller guarantees `ctx` is a live `Air2Context`.
        let mut slot = unsafe { (*ctx).cache.write() }
            .map_err(|_| AirError::Backend("context cache lock poisoned".to_string()))?;
        *slot = next;
        Ok(())
    })
}
