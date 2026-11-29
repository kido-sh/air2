// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust SPIR-V binary post-processor for compute `OpExecutionModeId LocalSizeId`.
//!
//! Naga 30 emits static `OpExecutionMode %ep LocalSize X Y Z`. Vulkan 1.3
//! (`VK_KHR_maintenance4`) and custom `SpecId 1000..1002` profiles require
//! runtime-specializable compute workgroup dimensions via:
//! - `OpExecutionModeId %ep LocalSizeId %sx %sy %sz`
//! - `OpDecorate %sx/%sy/%sz SpecId (base + 0/1/2)`
//! - `OpSpecConstant %u32 %sx/%sy/%sz 1`
//! - Optional `OpSpecConstantComposite %v3u %wg %sx %sy %sz` replacing any
//!   `BuiltIn WorkgroupSize` input variable loads emitted by Naga.

use air2_core::error::AirError;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_HDR_WORDS: usize = 5;
const SPV_VER_1_4: u32 = 0x0001_0400;

const OP_SOURCE_CONT: u16 = 2;
const OP_SOURCE: u16 = 3;
const OP_SOURCE_EXT: u16 = 4;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_STRING: u16 = 7;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMP: u16 = 11;
const OP_MEM_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXEC_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VEC: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_PTR: u16 = 32;
const OP_SPEC_CONST: u16 = 50;
const OP_SPEC_COMP: u16 = 51;
const OP_FUNCTION: u16 = 54;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_MEM_DECORATE: u16 = 72;
const OP_DEC_GROUP: u16 = 73;
const OP_GRP_DECORATE: u16 = 74;
const OP_GRP_MEM_DEC: u16 = 75;
const OP_COPY_OBJECT: u16 = 83;
const OP_MOD_PROCESSED: u16 = 330;
const OP_EXEC_MODE_ID: u16 = 331;
const OP_DECORATE_ID: u16 = 332;
const OP_DECORATE_STR: u16 = 5632;
const OP_MEM_DEC_STR: u16 = 5633;

const EXEC_LOCAL_SIZE: u32 = 17;
const EXEC_LOCAL_SIZE_ID: u32 = 38;
const DEC_SPEC_ID: u32 = 1;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const BI_WG_SIZE: u32 = 25;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONST: u32 = 9;
const SC_STORAGE_BUF: u32 = 12;
const SC_PHYS_STORAGE: u32 = 5349;

fn pack_hdr(word_count: usize, opcode: u16) -> u32 {
    ((word_count as u32) << 16) | u32::from(opcode)
}

fn is_pre_types_section(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_CAPABILITY
            | OP_EXTENSION
            | OP_EXT_INST_IMP
            | OP_MEM_MODEL
            | OP_ENTRY_POINT
            | OP_EXEC_MODE
            | OP_EXEC_MODE_ID
            | OP_STRING
            | OP_SOURCE_EXT
            | OP_SOURCE
            | OP_SOURCE_CONT
            | OP_NAME
            | OP_MEMBER_NAME
            | OP_MOD_PROCESSED
            | OP_DECORATE
            | OP_MEM_DECORATE
            | OP_DEC_GROUP
            | OP_GRP_DECORATE
            | OP_GRP_MEM_DEC
            | OP_DECORATE_ID
            | OP_DECORATE_STR
            | OP_MEM_DEC_STR
    )
}

fn entry_point_iface_start(inst: &[u32]) -> Result<usize, AirError> {
    if inst.len() < 4 {
        return Err(AirError::Backend("truncated OpEntryPoint in SPIR-V".to_string()));
    }
    let mut idx = 3usize;
    while idx < inst.len() {
        let w = inst[idx];
        idx += 1;
        if (w & 0xFF) == 0
            || ((w >> 8) & 0xFF) == 0
            || ((w >> 16) & 0xFF) == 0
            || ((w >> 24) & 0xFF) == 0
        {
            return Ok(idx);
        }
    }
    Err(AirError::Backend(
        "unterminated entry point name in OpEntryPoint".to_string(),
    ))
}

struct SpvScan {
    has_local_size: bool,
    u32_ty_id: Option<u32>,
    v3u_ty_id: Option<u32>,
    wg_builtin_var: Option<u32>,
    wg_only_arrays: Vec<u32>,
}

fn validate_and_scan(words: &[u32], spec_id_base: u32) -> Result<SpvScan, AirError> {
    if words.len() < SPV_HDR_WORDS || words[0] != SPV_MAGIC {
        return Err(AirError::Backend("invalid SPIR-V header".to_string()));
    }
    let mut has_local_size = false;
    let mut u32_ty_id: Option<u32> = None;
    let mut vec3_candidates: Vec<(u32, u32)> = Vec::new();
    let mut wg_builtin_var: Option<u32> = None;
    let mut array_types: Vec<u32> = Vec::new();
    let mut wg_ptr_pointees: Vec<u32> = Vec::new();
    let mut explicit_layout_refs: Vec<u32> = Vec::new();

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(AirError::Backend("corrupt SPIR-V instruction stream".to_string()));
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                has_local_size = true;
            }
            OP_DECORATE if wc == 4 && inst[2] == DEC_SPEC_ID => {
                let sid = inst[3];
                if sid >= spec_id_base && sid <= spec_id_base + 2 {
                    return Err(AirError::InvalidInput(format!(
                        "existing SpecId {sid} collides with LocalSizeId range [{spec_id_base}..={}]",
                        spec_id_base + 2
                    )));
                }
            }
            OP_DECORATE if wc == 4 && inst[2] == DEC_BUILTIN && inst[3] == BI_WG_SIZE => {
                wg_builtin_var = Some(inst[1]);
            }
            OP_TYPE_INT if wc == 4 && inst[2] == 32 && inst[3] == 0 => {
                if u32_ty_id.is_none() {
                    u32_ty_id = Some(inst[1]);
                }
            }
            OP_TYPE_VEC if wc == 4 && inst[3] == 3 => {
                vec3_candidates.push((inst[1], inst[2]));
            }
            OP_TYPE_ARRAY if wc == 4 => {
                array_types.push(inst[1]);
            }
            OP_TYPE_STRUCT if wc >= 2 => {
                explicit_layout_refs.extend_from_slice(&inst[2..]);
            }
            OP_TYPE_PTR if wc == 4 => {
                if inst[2] == SC_WORKGROUP {
                    wg_ptr_pointees.push(inst[3]);
                } else if matches!(
                    inst[2],
                    SC_UNIFORM | SC_PUSH_CONST | SC_STORAGE_BUF | SC_PHYS_STORAGE
                ) {
                    explicit_layout_refs.push(inst[3]);
                }
            }
            _ => {}
        }
        pos += wc;
    }

    let wg_only_arrays: Vec<u32> = array_types
        .into_iter()
        .filter(|id| wg_ptr_pointees.contains(id) && !explicit_layout_refs.contains(id))
        .collect();

    let v3u_ty_id = u32_ty_id.and_then(|u32_id| {
        vec3_candidates
            .iter()
            .find(|&&(_, elem)| elem == u32_id)
            .map(|&(vid, _)| vid)
    });

    if let Some(wg_var) = wg_builtin_var {
        // Fail closed if `wg_var` is referenced in function bodies by anything other than OpLoad.
        let mut in_funcs = false;
        let mut p = SPV_HDR_WORDS;
        while p < words.len() {
            let hdr = words[p];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            let inst = &words[p..p + wc];
            if op == OP_FUNCTION {
                in_funcs = true;
            }
            if in_funcs && op != OP_LOAD && inst[1..].contains(&wg_var) {
                return Err(AirError::Backend(format!(
                    "unsupported instruction opcode {op} referencing BuiltIn WorkgroupSize variable %{wg_var}"
                )));
            }
            p += wc;
        }
    }

    Ok(SpvScan {
        has_local_size,
        u32_ty_id,
        v3u_ty_id,
        wg_builtin_var,
        wg_only_arrays,
    })
}

/// Rewrite a SPIR-V compute module's static `OpExecutionMode LocalSize` into
/// SPIR-V 1.4+ `OpExecutionModeId LocalSizeId` specialized by `SpecId(base..=base+2)`.
///
/// Non-compute modules (no `OpExecutionMode LocalSize`) are returned unchanged.
pub fn patch_local_size_id(words: &[u32], spec_id_base: u32) -> Result<Vec<u32>, AirError> {
    if spec_id_base == 0 {
        return Ok(words.to_vec());
    }
    if spec_id_base > u32::MAX - 2 {
        return Err(AirError::InvalidInput(
            "local_size_spec_id_base overflows u32 range".to_string(),
        ));
    }

    let SpvScan {
        has_local_size,
        u32_ty_id: existing_u32_ty,
        v3u_ty_id: existing_v3u_ty,
        wg_builtin_var,
        wg_only_arrays,
    } = validate_and_scan(words, spec_id_base)?;
    if !has_local_size {
        return Ok(words.to_vec());
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> Result<u32, AirError> {
        let id = next_id;
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| AirError::Backend("SPIR-V ID space exhausted".to_string()))?;
        Ok(id)
    };

    let need_u32_ty = existing_u32_ty.is_none();
    let u32_ty = match existing_u32_ty {
        Some(id) => id,
        None => alloc_id()?,
    };
    let spec_lx = alloc_id()?;
    let spec_ly = alloc_id()?;
    let spec_lz = alloc_id()?;

    let (need_v3u_ty, v3u_ty, wg_v3_id) = if wg_builtin_var.is_some() {
        let need_v3 = existing_v3u_ty.is_none();
        let v3 = match existing_v3u_ty {
            Some(id) => id,
            None => alloc_id()?,
        };
        let comp = alloc_id()?;
        (need_v3, Some(v3), Some(comp))
    } else {
        (false, None, None)
    };

    let mut out = Vec::with_capacity(words.len() + 32);
    out.push(words[0]);
    out.push(words[1].max(SPV_VER_1_4));
    out.push(words[2]);
    out.push(next_id);
    out.push(words[4]);

    let mut emitted_spec_decs = false;
    let mut emitted_spec_consts = false;
    let mut in_funcs = false;

    let emit_spec_decs = |dst: &mut Vec<u32>| {
        for (sid, idx) in [(spec_lx, 0u32), (spec_ly, 1u32), (spec_lz, 2u32)] {
            dst.push(pack_hdr(4, OP_DECORATE));
            dst.push(sid);
            dst.push(DEC_SPEC_ID);
            dst.push(spec_id_base + idx);
        }
    };

    let emit_spec_consts = |dst: &mut Vec<u32>| {
        if need_u32_ty {
            dst.push(pack_hdr(4, OP_TYPE_INT));
            dst.push(u32_ty);
            dst.push(32);
            dst.push(0);
        }
        if need_v3u_ty {
            if let Some(v3) = v3u_ty {
                dst.push(pack_hdr(4, OP_TYPE_VEC));
                dst.push(v3);
                dst.push(u32_ty);
                dst.push(3);
            }
        }
        for sid in [spec_lx, spec_ly, spec_lz] {
            dst.push(pack_hdr(4, OP_SPEC_CONST));
            dst.push(u32_ty);
            dst.push(sid);
            dst.push(1);
        }
        if let (Some(v3), Some(wg_comp)) = (v3u_ty, wg_v3_id) {
            dst.push(pack_hdr(6, OP_SPEC_COMP));
            dst.push(v3);
            dst.push(wg_comp);
            dst.push(spec_lx);
            dst.push(spec_ly);
            dst.push(spec_lz);
        }
    };

    let mut pos = SPV_HDR_WORDS;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        let inst = &words[pos..pos + wc];
        pos += wc;

        if !emitted_spec_decs && !is_pre_types_section(op) {
            emit_spec_decs(&mut out);
            emitted_spec_decs = true;
        }
        if !emitted_spec_consts && op == OP_FUNCTION {
            emit_spec_consts(&mut out);
            emitted_spec_consts = true;
            in_funcs = true;
        }

        match op {
            OP_ENTRY_POINT if wg_builtin_var.is_some() => {
                let wg_var = wg_builtin_var.expect("checked is_some");
                let iface_start = entry_point_iface_start(inst)?;
                let mut filtered = Vec::with_capacity(wc);
                filtered.extend_from_slice(&inst[..iface_start]);
                for &id in &inst[iface_start..] {
                    if id != wg_var {
                        filtered.push(id);
                    }
                }
                filtered[0] = pack_hdr(filtered.len(), OP_ENTRY_POINT);
                out.extend_from_slice(&filtered);
            }
            OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                out.push(pack_hdr(6, OP_EXEC_MODE_ID));
                out.push(inst[1]);
                out.push(EXEC_LOCAL_SIZE_ID);
                out.push(spec_lx);
                out.push(spec_ly);
                out.push(spec_lz);
            }
            OP_NAME if wg_builtin_var == Some(inst[1]) => {}
            OP_DECORATE if wc >= 3 && wg_builtin_var == Some(inst[1]) => {}
            // Vulkan 1.3 forbids ArrayStride on Workgroup-only arrays without WorkgroupMemoryExplicitLayoutKHR.
            OP_DECORATE
                if wc == 4
                    && inst[2] == DEC_ARRAY_STRIDE
                    && wg_only_arrays.contains(&inst[1]) => {}
            OP_VARIABLE if !in_funcs && wc >= 4 && wg_builtin_var == Some(inst[2]) && inst[3] == SC_INPUT => {}
            OP_LOAD if in_funcs && wc >= 4 && wg_builtin_var == Some(inst[3]) => {
                let wg_comp = wg_v3_id.expect("wg_v3_id allocated when wg_builtin_var is Some");
                out.push(pack_hdr(4, OP_COPY_OBJECT));
                out.push(inst[1]);
                out.push(inst[2]);
                out.push(wg_comp);
            }
            _ => out.extend_from_slice(inst),
        }
    }

    if !emitted_spec_decs {
        emit_spec_decs(&mut out);
    }
    if !emitted_spec_consts {
        emit_spec_consts(&mut out);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compile_metallib_shader_to_spirv, compile_metallib_shader_to_wgsl, CompileOptions,
        NagaSpirvBackend,
    };
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, MdId, TypeId, ValueId,
    };
    use air2_core::{
        Backend, ShaderStageKind, TargetCaps, TargetProfile, G18_LOCAL_SIZE_ID, INPUT_METALLIB,
        LOCAL_SIZE_ID_BASE,
    };
    use std::collections::{BTreeMap, HashMap};

    const REAL_KERNELS: &[u8] = include_bytes!("../tests/fixtures/real_apple_kernels.metallib");
    const REAL_GFX: &[u8] = include_bytes!("../tests/fixtures/real_graphics_shaders.metallib");

    struct DecodedSpv {
        version: u32,
        bound: u32,
        has_static_local_size: bool,
        local_size_id_args: Option<[u32; 3]>,
        spec_id_for_target: HashMap<u32, u32>,
        spec_const_val: HashMap<u32, u32>,
        spec_comp_members: HashMap<u32, Vec<u32>>,
        has_builtin_wg_size: bool,
        has_copy_object_from_spec_comp: bool,
    }

    fn decode_spirv(words: &[u32]) -> DecodedSpv {
        assert!(words.len() >= SPV_HDR_WORDS);
        assert_eq!(words[0], SPV_MAGIC);
        let mut info = DecodedSpv {
            version: words[1],
            bound: words[3],
            has_static_local_size: false,
            local_size_id_args: None,
            spec_id_for_target: HashMap::new(),
            spec_const_val: HashMap::new(),
            spec_comp_members: HashMap::new(),
            has_builtin_wg_size: false,
            has_copy_object_from_spec_comp: false,
        };
        let mut pos = SPV_HDR_WORDS;
        while pos < words.len() {
            let hdr = words[pos];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(wc > 0 && pos + wc <= words.len(), "corrupt instruction at {pos}");
            let inst = &words[pos..pos + wc];
            match op {
                OP_EXEC_MODE if wc == 6 && inst[2] == EXEC_LOCAL_SIZE => {
                    info.has_static_local_size = true;
                }
                OP_EXEC_MODE_ID if wc == 6 && inst[2] == EXEC_LOCAL_SIZE_ID => {
                    info.local_size_id_args = Some([inst[3], inst[4], inst[5]]);
                }
                OP_DECORATE if wc == 4 && inst[2] == DEC_SPEC_ID => {
                    info.spec_id_for_target.insert(inst[1], inst[3]);
                }
                OP_DECORATE if wc == 4 && inst[2] == DEC_BUILTIN && inst[3] == BI_WG_SIZE => {
                    info.has_builtin_wg_size = true;
                }
                OP_SPEC_CONST if wc == 4 => {
                    assert!(inst[2] < info.bound, "SpecConstant ID exceeds header bound");
                    info.spec_const_val.insert(inst[2], inst[3]);
                }
                OP_SPEC_COMP if wc >= 4 => {
                    assert!(inst[2] < info.bound, "SpecConstantComposite ID exceeds header bound");
                    info.spec_comp_members.insert(inst[2], inst[3..].to_vec());
                }
                OP_COPY_OBJECT if wc == 4 => {
                    if info.spec_comp_members.contains_key(&inst[3]) {
                        info.has_copy_object_from_spec_comp = true;
                    }
                }
                _ => {}
            }
            pos += wc;
        }
        info
    }

    fn maybe_run_spirv_val(words: &[u32], label: &str) {
        let Ok(status) = std::process::Command::new("spirv-val")
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
        else {
            return;
        };
        if !status.success() {
            return;
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!(
            "air2_naga_spv_{}_{}.spv",
            std::process::id(),
            label
        ));
        std::fs::write(&path, &bytes).expect("write temp spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {label}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn real_metallib_compute_kernels_emit_local_size_id_for_g18_and_vulkan13() {
        let kernels = [
            "matmul_tiled",
            "mandelbrot",
            "vec_add",
            "saxpy_fc",
            "math_intrinsics",
            "half_scale_add",
        ];

        for (profile, expected_base) in [
            (TargetProfile::HikariG18, G18_LOCAL_SIZE_ID),
            (TargetProfile::VulkanGeneric, LOCAL_SIZE_ID_BASE),
        ] {
            let caps = TargetCaps::from_profile(profile);
            let backend = NagaSpirvBackend::default();
            for &name in &kernels {
                let out = backend
                    .compile_air(REAL_KERNELS, INPUT_METALLIB, name, &caps)
                    .unwrap_or_else(|e| panic!("failed {name} on {}: {e}", profile.as_str()));
                assert_eq!(out.workgroup_size, [0, 0, 0], "{name} must report runtime sizing");
                assert_eq!(out.bytes.len() % 4, 0);
                let words: Vec<u32> = out
                    .bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let info = decode_spirv(&words);
                assert!(info.version >= SPV_VER_1_4);
                assert!(
                    !info.has_static_local_size,
                    "{name} still has static OpExecutionMode LocalSize"
                );
                let [sx, sy, sz] = info
                    .local_size_id_args
                    .unwrap_or_else(|| panic!("{name} missing OpExecutionModeId LocalSizeId"));
                assert_eq!(info.spec_id_for_target.get(&sx), Some(&expected_base));
                assert_eq!(info.spec_id_for_target.get(&sy), Some(&(expected_base + 1)));
                assert_eq!(info.spec_id_for_target.get(&sz), Some(&(expected_base + 2)));
                assert_eq!(info.spec_const_val.get(&sx), Some(&1));
                assert_eq!(info.spec_const_val.get(&sy), Some(&1));
                assert_eq!(info.spec_const_val.get(&sz), Some(&1));
                assert!(!info.has_builtin_wg_size);
                maybe_run_spirv_val(&words, &format!("{name}_{}", profile.as_str()));
            }
        }
    }

    #[test]
    fn static_local_size_and_graphics_and_wgsl_stay_clean() {
        // local_size_spec_id_base == 0 keeps static OpExecutionMode LocalSize.
        let static_opts = CompileOptions::default();
        let spv_static = compile_metallib_shader_to_spirv(
            REAL_KERNELS,
            "matmul_tiled",
            Some(ShaderStageKind::Compute),
            &static_opts,
        )
        .expect("static spirv");
        let info = decode_spirv(&spv_static.words);
        assert!(info.has_static_local_size);
        assert!(info.local_size_id_args.is_none());
        assert_eq!(spv_static.workgroup_size, [64, 1, 1]);

        // Graphics shaders are untouched even when local_size_spec_id_base is non-zero.
        let g18_opts = CompileOptions {
            local_size_spec_id_base: G18_LOCAL_SIZE_ID,
            ..Default::default()
        };
        let vs = compile_metallib_shader_to_spirv(
            REAL_GFX,
            "cube_vertex",
            Some(ShaderStageKind::Vertex),
            &g18_opts,
        )
        .expect("cube_vertex spirv");
        let vs_info = decode_spirv(&vs.words);
        assert!(vs_info.local_size_id_args.is_none());
        assert!(vs_info.spec_id_for_target.is_empty());

        // WGSL ignores local_size_spec_id_base and stays valid with static @workgroup_size.
        let wgsl = compile_metallib_shader_to_wgsl(
            REAL_KERNELS,
            "matmul_tiled",
            Some(ShaderStageKind::Compute),
            &g18_opts,
        )
        .expect("wgsl with spec_id_base ignored");
        assert!(wgsl.wgsl.contains("@workgroup_size(64, 1, 1)"));
    }

    #[test]
    fn dynamic_workgroup_size_and_grid_size_builtins_rewrite_to_spec_composite() {
        // Synthetic AIR kernel reading both [[threads_per_threadgroup]] and [[threads_per_grid]].
        let ty_void: TypeId = 0;
        let ty_i32: TypeId = 1;
        let ty_v3i32: TypeId = 2;
        let ty_ptr_dev: TypeId = 3;
        let ty_fn: TypeId = 4;
        let types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Vector {
                elem: ty_i32,
                len: 3,
            },
            AirType::Pointer {
                pointee: Some(ty_i32),
                addr_space: 1,
            },
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_dev, ty_v3i32, ty_v3i32, ty_i32],
                vararg: false,
            },
        ];

        // Module values: 0=fn, 1=const0, 2=const1, 3=const2, 4=const3
        let module_values = vec![
            AirValue {
                ty: ty_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(1)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(2)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(3)),
            },
        ];
        let mv_len = module_values.len();
        let c_0: ValueId = 1;
        let c_1: ValueId = 2;
        let c_2: ValueId = 3;
        let c_3: ValueId = 4;

        // Args: mv_len + 0..3 -> out, wg, grid, gid
        let v_out: ValueId = mv_len;
        let v_wg: ValueId = mv_len + 1;
        let v_grid: ValueId = mv_len + 2;
        let v_gid: ValueId = mv_len + 3;

        let mut local_values: Vec<AirValue> = vec![
            AirValue {
                ty: ty_ptr_dev,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_v3i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_v3i32,
                kind: AirValueKind::Arg(2),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(3),
            },
        ];
        let mut push_local = |ty: TypeId, kind: AirValueKind| -> ValueId {
            let id = mv_len + local_values.len();
            local_values.push(AirValue { ty, kind });
            id
        };
        let v_wgx = push_local(ty_i32, AirValueKind::Inst);
        let v_grx = push_local(ty_i32, AirValueKind::Inst);
        let v_sum = push_local(ty_i32, AirValueKind::Inst);
        let v_gep = push_local(ty_ptr_dev, AirValueKind::Inst);

        let functions = vec![AirFunction {
            name: "wg_grid_probe".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev, ty_v3i32, ty_v3i32, ty_i32],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::ExtractElement {
                        result: v_wgx,
                        ty: ty_i32,
                        vec: v_wg,
                        index: c_0,
                    },
                    AirInst::ExtractElement {
                        result: v_grx,
                        ty: ty_i32,
                        vec: v_grid,
                        index: c_0,
                    },
                    AirInst::BinOp {
                        result: v_sum,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_wgx,
                        rhs: v_grx,
                    },
                    AirInst::Gep {
                        result: v_gep,
                        ty: ty_ptr_dev,
                        source_elem_ty: Some(ty_i32),
                        base: v_out,
                        indices: vec![v_gid],
                    },
                    AirInst::Store {
                        ptr: v_gep,
                        val: v_sum,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        }];

        let mut metadata: Vec<AirMd> = Vec::new();
        let mut add_md = |m: AirMd| -> MdId {
            let id = metadata.len();
            metadata.push(m);
            id
        };
        let md_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let md_empty = add_md(AirMd::Node(vec![]));
        let md_0 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_0,
        });
        let md_1 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_1,
        });
        let md_2 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_2,
        });
        let md_3 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c_3,
        });
        let s_buf = add_md(AirMd::String("air.buffer".to_string()));
        let s_loc = add_md(AirMd::String("air.location_index".to_string()));
        let s_rw = add_md(AirMd::String("air.read_write".to_string()));
        let s_as = add_md(AirMd::String("air.address_space".to_string()));
        let s_wg = add_md(AirMd::String("air.threads_per_threadgroup".to_string()));
        let s_grid = add_md(AirMd::String("air.threads_per_grid".to_string()));
        let s_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));

        let a0 = add_md(AirMd::Node(vec![
            Some(md_0),
            Some(s_buf),
            Some(s_loc),
            Some(md_0),
            Some(md_1),
            Some(s_rw),
            Some(s_as),
            Some(md_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(md_1), Some(s_wg)]));
        let a2 = add_md(AirMd::Node(vec![Some(md_2), Some(s_grid)]));
        let a3 = add_md(AirMd::Node(vec![Some(md_3), Some(s_gid)]));
        let md_args = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
        let md_kern = add_md(AirMd::Node(vec![Some(md_fn), Some(md_empty), Some(md_args)]));
        let mut named_metadata = BTreeMap::new();
        named_metadata.insert("air.kernel".to_string(), vec![md_kern]);

        let air = AirModule {
            types,
            globals: Vec::new(),
            functions,
            module_values,
            metadata,
            named_metadata,
            sections: Vec::new(),
            target_triple: "air64-apple-macosx14.0.0".to_string(),
            data_layout: String::new(),
        };

        let opts = CompileOptions {
            local_size_spec_id_base: G18_LOCAL_SIZE_ID,
            ..Default::default()
        };
        let lowered = crate::lower_shader(&air, "wg_grid_probe", Some(ShaderStageKind::Compute), &opts)
            .expect("lower synthetic wg_grid_probe");
        let words = crate::to_spirv_with_local_size_id(&lowered, G18_LOCAL_SIZE_ID)
            .expect("emit LocalSizeId SPIR-V");
        let info = decode_spirv(&words);
        let [sx, sy, sz] = info.local_size_id_args.expect("LocalSizeId present");
        assert_eq!(info.spec_id_for_target.get(&sx), Some(&1000));
        assert_eq!(info.spec_id_for_target.get(&sy), Some(&1001));
        assert_eq!(info.spec_id_for_target.get(&sz), Some(&1002));
        assert!(!info.has_builtin_wg_size, "BuiltIn WorkgroupSize variable must be removed");
        assert!(
            info.spec_comp_members.values().any(|m| m.as_slice() == [sx, sy, sz]),
            "missing OpSpecConstantComposite(%sx, %sy, %sz)"
        );
        assert!(
            info.has_copy_object_from_spec_comp,
            "loads of BuiltIn WorkgroupSize must be rewritten to OpCopyObject from SpecConstantComposite"
        );
        maybe_run_spirv_val(&words, "wg_grid_probe_g18");
    }
}

