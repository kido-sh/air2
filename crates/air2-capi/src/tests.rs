// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::abi::*;
use crate::compile::*;
use air2_core::{
    ShaderStageKind, AIRN_MAGIC, AIRN_SPV_COMPAT_VERSION, G18_LOCAL_SIZE_ID, LOCAL_SIZE_ID_BASE,
    METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX,
};
use std::ffi::CStr;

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
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| u32::from_le_bytes(chunk))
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
            inspect_compute_routing(&bc, false, "visible_caller_kernel")
                .expect("visible_caller_kernel routing")
                .uses_visible_functions
        );
        assert!(
            !inspect_compute_routing(&bc, false, "plain_sibling_kernel")
                .expect("plain_sibling_kernel routing")
                .uses_visible_functions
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
        let empty_fc = BTreeMap::new();
        let all_opt = air2_naga::opt::OptPasses::all();
        let vk_opts =
            spirv_compile_options_from_caps(Some(ShaderStageKind::Compute), &vk, &empty_fc, all_opt);
        assert!(vk_opts.has_int64);
        assert!(vk_opts.has_float16);
        assert!(vk_opts.has_storage_16bit);
        assert!(!vk_opts.has_subgroup_extended_types);
        let mut vk_ext = vk;
        vk_ext.has_subgroup_extended_types = true;
        let vk_ext_opts = spirv_compile_options_from_caps(
            Some(ShaderStageKind::Compute),
            &vk_ext,
            &empty_fc,
            all_opt,
        );
        assert!(vk_ext_opts.has_subgroup_extended_types);
        let v3d_opts = spirv_compile_options_from_caps(
            Some(ShaderStageKind::Compute),
            &v3d,
            &empty_fc,
            all_opt,
        );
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
        let _ = compile_spirv_impl(&data, true, &kernels[0], &vk, &empty_fc, all_opt)
            .expect("compile spirv");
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
            Air2Status::ErrUnsupported
        );
        let mut rinfo = unsafe { std::mem::zeroed::<Air2RefusalInfo>() };
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo) }, Air2Status::Ok);
        assert_eq!(rinfo.code, RefusalReason::WorkgroupLimitExceeded as u32);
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

        // Non-compute graphics shader routed to AIRN must fail cleanly (compute-only experimental).
        let vs_name = CString::new("cube_vertex").unwrap();
        let mut airn_gfx_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        let st_airn = unsafe {
            air2_context_compile(
                ctx,
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                INPUT_METALLIB,
                TARGET_AIRN,
                vs_name.as_ptr(),
                &vk_caps,
                airn_gfx_res.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_ne!(st_airn, Air2Status::Ok);

        // TARGET_SPIRV_BDA now compiles vertex/fragment graphics shaders directly.
        let mut bda_gfx_res = std::mem::MaybeUninit::<Air2CompileResult>::zeroed();
        let st_bda = unsafe {
            air2_context_compile(
                ctx,
                GFX_MLIB.as_ptr(),
                GFX_MLIB.len(),
                INPUT_METALLIB,
                TARGET_SPIRV_BDA,
                vs_name.as_ptr(),
                &vk_caps,
                bda_gfx_res.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(st_bda, Air2Status::Ok);
        let bda_gfx = unsafe { bda_gfx_res.assume_init() };
        assert!(bda_gfx.data_len >= 20 && bda_gfx.data_len % 4 == 0);
        let mut ginfo = std::mem::MaybeUninit::<Air2GraphicsInfo>::zeroed();
        assert_eq!(
            unsafe { air2_result_get_graphics_info(&bda_gfx, ginfo.as_mut_ptr()) },
            Air2Status::Ok
        );
        let ginfo = unsafe { ginfo.assume_init() };
        assert_eq!(ginfo.fn_type, air2_core::METALLIB_FN_VERTEX);
        unsafe { air2_result_free(&mut { bda_gfx }) };

        unsafe { air2_context_destroy(ctx) };
    }

    #[test]
    fn capi_resolve_gpu_quirks_apply_caps_and_refusal_info() {
        use std::ffi::CStr;

        // 1. Resolve ARM Mali r53p0 via untrusted version string slice.
        let dev_name = b"Mali-G720-Immortalis MC10";
        let ver_str = b"r53p0";
        let desc = Air2GpuDeviceDesc {
            struct_size: std::mem::size_of::<Air2GpuDeviceDesc>() as u32,
            abi_version: AIR2_ABI_VERSION,
            vendor_id: air2_core::PCI_VID_ARM,
            driver_id: air2_core::GpuDriverId::ArmProprietary as u32,
            driver_version_major: 0,
            driver_version_minor: 0,
            driver_version_patch: 0,
            has_driver_version: false,
            _pad: [0; 3],
            device_name: dev_name.as_ptr().cast::<c_char>(),
            device_name_len: dev_name.len(),
            driver_version_str: ver_str.as_ptr().cast::<c_char>(),
            driver_version_str_len: ver_str.len(),
            reserved: [0; 4],
        };
        let mut qres = unsafe { std::mem::zeroed::<Air2GpuQuirkResult>() };
        let mut err = [0 as c_char; 256];
        assert_eq!(
            unsafe { air2_resolve_gpu_quirks(&desc, &mut qres, err.as_mut_ptr(), err.len()) },
            Air2Status::Ok
        );
        assert_eq!(qres.resolved_vendor, air2_core::GpuVendor::Arm as u32);
        assert!(qres.matched_rule_count >= 3);
        let flags = GpuQuirkFlags::from_bits_truncate(qres.quirk_flags);
        assert!(flags.contains(GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL));
        assert!(flags.contains(GpuQuirkFlags::ENABLE_HW_ASTC));
        assert!(flags.contains(GpuQuirkFlags::DISABLE_CLIP_DISTANCE));
        assert_eq!(qres.recommended_subgroup_size, 16);

        // 2. Reject invalid version string, null+nonzero len, embedded NUL, and bad struct_size.
        let bad_ver = b"not-a-version";
        let mut bad_desc = desc;
        bad_desc.driver_version_str = bad_ver.as_ptr().cast::<c_char>();
        bad_desc.driver_version_str_len = bad_ver.len();
        assert_eq!(
            unsafe { air2_resolve_gpu_quirks(&bad_desc, &mut qres, err.as_mut_ptr(), err.len()) },
            Air2Status::ErrInvalidArg
        );

        let nul_name = b"Mali\0G720";
        let mut nul_desc = desc;
        nul_desc.device_name = nul_name.as_ptr().cast::<c_char>();
        nul_desc.device_name_len = nul_name.len();
        assert_eq!(
            unsafe { air2_resolve_gpu_quirks(&nul_desc, &mut qres, err.as_mut_ptr(), err.len()) },
            Air2Status::ErrInvalidArg
        );

        let mut null_name_nonzero = desc;
        null_name_nonzero.device_name = ptr::null();
        null_name_nonzero.device_name_len = 8;
        assert_eq!(
            unsafe {
                air2_resolve_gpu_quirks(&null_name_nonzero, &mut qres, err.as_mut_ptr(), err.len())
            },
            Air2Status::ErrInvalidArg
        );

        let mut null_ver_nonzero = desc;
        null_ver_nonzero.driver_version_str = ptr::null();
        null_ver_nonzero.driver_version_str_len = 5;
        assert_eq!(
            unsafe {
                air2_resolve_gpu_quirks(&null_ver_nonzero, &mut qres, err.as_mut_ptr(), err.len())
            },
            Air2Status::ErrInvalidArg
        );

        let mut bad_out = qres;
        bad_out.struct_size = 8;
        assert_eq!(
            unsafe { air2_resolve_gpu_quirks(&desc, &mut bad_out, err.as_mut_ptr(), err.len()) },
            Air2Status::ErrInvalidArg
        );

        // 3. Apply V3D quirks onto a VulkanGeneric caps struct (and verify quirk_flags_lo/hi).
        let v3d_desc = Air2GpuDeviceDesc {
            struct_size: std::mem::size_of::<Air2GpuDeviceDesc>() as u32,
            abi_version: AIR2_ABI_VERSION,
            vendor_id: air2_core::PCI_VID_BROADCOM,
            driver_id: air2_core::GpuDriverId::MesaV3dv as u32,
            driver_version_major: 26,
            driver_version_minor: 2,
            driver_version_patch: 8,
            has_driver_version: true,
            _pad: [0; 3],
            device_name: b"V3D 7.1".as_ptr().cast::<c_char>(),
            device_name_len: 7,
            driver_version_str: ptr::null(),
            driver_version_str_len: 0,
            reserved: [0; 4],
        };
        let mut v3d_res = unsafe { std::mem::zeroed::<Air2GpuQuirkResult>() };
        assert_eq!(
            unsafe { air2_resolve_gpu_quirks(&v3d_desc, &mut v3d_res, err.as_mut_ptr(), err.len()) },
            Air2Status::Ok
        );
        let mut caps = unsafe { std::mem::zeroed::<Air2TargetCaps>() };
        assert_eq!(
            unsafe { air2_caps_init_preset(&mut caps, TargetProfile::VulkanGeneric as u32) },
            Air2Status::Ok
        );
        assert!(caps.has_int64);
        assert!(caps.has_clip_distance);
        assert_eq!(
            unsafe { air2_caps_apply_gpu_quirks(&mut caps, v3d_res.quirk_flags) },
            Air2Status::Ok
        );
        assert!(!caps.has_int64);
        assert!(!caps.has_clip_distance);
        assert!(!caps.has_vertex_stores_and_atomics);
        assert_eq!(caps.subgroup_size, 16);
        assert_eq!(caps.max_workgroup_memory, 16 * 1024);
        let stored_quirks = u64::from(caps.quirk_flags_lo) | (u64::from(caps.quirk_flags_hi) << 32);
        assert_eq!(stored_quirks, v3d_res.quirk_flags);

        // Verify quirk flags propagate into WGSL compilation (CAP_WORKGROUP_INVOCATIONS_256).
        const KERNEL_MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");
        let mut wg_caps = unsafe { std::mem::zeroed::<Air2TargetCaps>() };
        assert_eq!(
            unsafe { air2_caps_init_preset(&mut wg_caps, TargetProfile::WebGpu as u32) },
            Air2Status::Ok
        );
        assert_eq!(
            unsafe {
                air2_caps_apply_gpu_quirks(
                    &mut wg_caps,
                    GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256.bits(),
                )
            },
            Air2Status::Ok
        );
        wg_caps.wgsl_workgroup_size = [16, 32, 1];
        let vec_add = CString::new("vec_add").unwrap();
        let mut wg_res = unsafe { std::mem::zeroed::<Air2CompileResult>() };
        assert_eq!(
            unsafe {
                air2_compile_metallib_wgsl(
                    KERNEL_MLIB.as_ptr(),
                    KERNEL_MLIB.len(),
                    vec_add.as_ptr(),
                    &wg_caps,
                    &mut wg_res,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );
        let mut wg_rinfo = unsafe { std::mem::zeroed::<Air2RefusalInfo>() };
        assert_eq!(unsafe { air2_last_refusal_info(&mut wg_rinfo) }, Air2Status::Ok);
        assert_eq!(wg_rinfo.code, RefusalReason::WorkgroupLimitExceeded as u32);
        let wg_sh = unsafe { CStr::from_ptr(wg_rinfo.shader_name.as_ptr()) }.to_str().unwrap();
        assert_eq!(wg_sh, "vec_add");

        // 4. Typed refusal propagation through C ABI: clip_distance on Mali/V3D & stencil export.
        let comp_mlib =
            include_bytes!("../../air2-naga/tests/fixtures/real_compositor_shaders.metallib");
        let clip_name = CString::new("clip_halfplane_vs").unwrap();
        let mut res = unsafe { std::mem::zeroed::<Air2CompileResult>() };
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    comp_mlib.as_ptr(),
                    comp_mlib.len(),
                    clip_name.as_ptr(),
                    &caps,
                    &mut res,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );
        let mut rinfo = unsafe { std::mem::zeroed::<Air2RefusalInfo>() };
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo) }, Air2Status::Ok);
        assert_eq!(rinfo.code, RefusalReason::MissingClipDistance as u32);
        let cap_str = unsafe { CStr::from_ptr(rinfo.capability.as_ptr()) }.to_str().unwrap();
        let sh_str = unsafe { CStr::from_ptr(rinfo.shader_name.as_ptr()) }.to_str().unwrap();
        assert_eq!(cap_str, "shaderClipDistance");
        assert_eq!(sh_str, "clip_halfplane_vs");

        // Second read is non-destructive; subsequent successful call clears thread-local refusal.
        let mut rinfo2 = unsafe { std::mem::zeroed::<Air2RefusalInfo>() };
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo2) }, Air2Status::Ok);
        assert_eq!(rinfo2.code, RefusalReason::MissingClipDistance as u32);

        let stencil_name = CString::new("stencil_export_fs").unwrap();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    comp_mlib.as_ptr(),
                    comp_mlib.len(),
                    stencil_name.as_ptr(),
                    &caps,
                    &mut res,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::ErrUnsupported
        );
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo) }, Air2Status::Ok);
        assert_eq!(rinfo.code, RefusalReason::MissingStencilExport as u32);

        // Compile succeeds on valid shader -> clears thread-local refusal to NONE.
        let fbfetch_name = CString::new("fbfetch_invert_fs").unwrap();
        assert_eq!(
            unsafe {
                air2_compile_metallib_spirv(
                    comp_mlib.as_ptr(),
                    comp_mlib.len(),
                    fbfetch_name.as_ptr(),
                    &caps,
                    &mut res,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            Air2Status::Ok
        );
        unsafe { air2_result_free(&mut res) };
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo) }, Air2Status::Ok);
        assert_eq!(rinfo.code, RefusalReason::None as u32);

        // Null and bad struct_size rejected cleanly.
        assert_eq!(unsafe { air2_last_refusal_info(ptr::null_mut()) }, Air2Status::ErrInvalidArg);
        rinfo.struct_size = 12;
        assert_eq!(unsafe { air2_last_refusal_info(&mut rinfo) }, Air2Status::ErrInvalidArg);
    }

    #[test]
    fn capi_header_quirk_vendor_driver_and_refusal_constants_match_rust() {
        use air2_core::{GpuDriverId, GpuVendor};

        const HEADER: &str = include_str!("../../../include/air2.h");

        let parse_c_u64 = |expr: &str| -> u64 {
            let expr = expr.trim().trim_end_matches(',');
            if let Some(inner) = expr.strip_prefix("(1ULL << ").and_then(|s| s.strip_suffix(')')) {
                let shift: u32 = inner.trim().parse().expect("bit shift");
                return 1u64 << shift;
            }
            let cleaned = expr
                .trim_end_matches("ULL")
                .trim_end_matches('u')
                .trim_end_matches('U');
            if let Some(hex) = cleaned.strip_prefix("0x").or_else(|| cleaned.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).expect("hex constant")
            } else {
                cleaned.parse::<u64>().expect("decimal constant")
            }
        };

        let find_define = |name: &str| -> u64 {
            for line in HEADER.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("#define ") {
                    let mut parts = rest.splitn(2, char::is_whitespace);
                    if parts.next() == Some(name) {
                        let val = parts.next().unwrap().trim();
                        let val = val.split("/*").next().unwrap().trim();
                        return parse_c_u64(val);
                    }
                }
            }
            panic!("missing #define {name} in include/air2.h");
        };

        let find_enum = |name: &str| -> u64 {
            for line in HEADER.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix(name) {
                    if let Some(eq_rest) = rest.trim_start().strip_prefix('=') {
                        let val = eq_rest.split("/*").next().unwrap().trim();
                        return parse_c_u64(val);
                    }
                }
            }
            panic!("missing enum value {name} in include/air2.h");
        };

        let vendor_pairs = [
            ("AIR2_GPU_VENDOR_UNKNOWN", GpuVendor::Unknown as u64),
            ("AIR2_GPU_VENDOR_AMD", GpuVendor::Amd as u64),
            ("AIR2_GPU_VENDOR_INTEL", GpuVendor::Intel as u64),
            ("AIR2_GPU_VENDOR_NVIDIA", GpuVendor::Nvidia as u64),
            ("AIR2_GPU_VENDOR_ARM", GpuVendor::Arm as u64),
            ("AIR2_GPU_VENDOR_QUALCOMM", GpuVendor::Qualcomm as u64),
            ("AIR2_GPU_VENDOR_BROADCOM", GpuVendor::Broadcom as u64),
            ("AIR2_GPU_VENDOR_APPLE", GpuVendor::Apple as u64),
            ("AIR2_GPU_VENDOR_WEBGPU", GpuVendor::WebGpu as u64),
            ("AIR2_GPU_VENDOR_SOFTWARE", GpuVendor::Software as u64),
        ];
        for (c_name, rust_val) in vendor_pairs {
            assert_eq!(find_define(c_name), rust_val, "vendor mismatch for {c_name}");
        }

        let driver_pairs = [
            ("AIR2_DRIVER_ID_UNKNOWN", GpuDriverId::Unknown as u64),
            ("AIR2_DRIVER_ID_AMD_PROPRIETARY", GpuDriverId::AmdProprietary as u64),
            ("AIR2_DRIVER_ID_AMD_OPEN_SOURCE", GpuDriverId::AmdOpenSource as u64),
            ("AIR2_DRIVER_ID_MESA_RADV", GpuDriverId::MesaRadv as u64),
            ("AIR2_DRIVER_ID_NVIDIA_PROPRIETARY", GpuDriverId::NvidiaProprietary as u64),
            (
                "AIR2_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS",
                GpuDriverId::IntelProprietaryWindows as u64,
            ),
            ("AIR2_DRIVER_ID_INTEL_OPEN_SOURCE_MESA", GpuDriverId::IntelOpenSourceMesa as u64),
            ("AIR2_DRIVER_ID_QUALCOMM_PROPRIETARY", GpuDriverId::QualcommProprietary as u64),
            ("AIR2_DRIVER_ID_ARM_PROPRIETARY", GpuDriverId::ArmProprietary as u64),
            ("AIR2_DRIVER_ID_GOOGLE_SWIFTSHADER", GpuDriverId::GoogleSwiftshader as u64),
            ("AIR2_DRIVER_ID_BROADCOM_PROPRIETARY", GpuDriverId::BroadcomProprietary as u64),
            ("AIR2_DRIVER_ID_MESA_LLVMPIPE", GpuDriverId::MesaLlvmPipe as u64),
            ("AIR2_DRIVER_ID_MOLTENVK", GpuDriverId::MoltenVk as u64),
            ("AIR2_DRIVER_ID_MESA_TURNIP", GpuDriverId::MesaTurnip as u64),
            ("AIR2_DRIVER_ID_MESA_V3DV", GpuDriverId::MesaV3dv as u64),
            ("AIR2_DRIVER_ID_MESA_PANVK", GpuDriverId::MesaPanvk as u64),
            ("AIR2_DRIVER_ID_MESA_NVK", GpuDriverId::MesaNvk as u64),
            ("AIR2_DRIVER_ID_MESA_HONEYKRISP", GpuDriverId::MesaHoneykrisp as u64),
            ("AIR2_DRIVER_ID_WEBGPU_DAWN", GpuDriverId::WebGpuDawn as u64),
            ("AIR2_DRIVER_ID_WEBGPU_WEBKIT", GpuDriverId::WebGpuWebKit as u64),
            ("AIR2_DRIVER_ID_WEBGPU_WGPU", GpuDriverId::WebGpuWgpu as u64),
        ];
        for (c_name, rust_val) in driver_pairs {
            assert_eq!(find_define(c_name), rust_val, "driver_id mismatch for {c_name}");
        }

        let quirk_pairs = [
            ("AIR2_QUIRK_NONE", GpuQuirkFlags::NONE.bits()),
            ("AIR2_QUIRK_PREFER_SUBGROUP_SIZE_32", GpuQuirkFlags::PREFER_SUBGROUP_SIZE_32.bits()),
            (
                "AIR2_QUIRK_EMULATE_32_LANE_SUBGROUPS",
                GpuQuirkFlags::EMULATE_32_LANE_SUBGROUPS.bits(),
            ),
            ("AIR2_QUIRK_CLAMP_SUBGROUP_SIZE_64", GpuQuirkFlags::CLAMP_SUBGROUP_SIZE_64.bits()),
            ("AIR2_QUIRK_AVOID_LOGICAL_NOT_EQUAL", GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL.bits()),
            ("AIR2_QUIRK_ENABLE_HEADER_SPEC_OPT", GpuQuirkFlags::ENABLE_HEADER_SPEC_OPT.bits()),
            ("AIR2_QUIRK_NO_SHADER_INT64", GpuQuirkFlags::NO_SHADER_INT64.bits()),
            (
                "AIR2_QUIRK_NO_SUBGROUP_EXTENDED_TYPES",
                GpuQuirkFlags::NO_SUBGROUP_EXTENDED_TYPES.bits(),
            ),
            ("AIR2_QUIRK_NO_HW_ASTC", GpuQuirkFlags::NO_HW_ASTC.bits()),
            ("AIR2_QUIRK_NO_HW_BC_COMPRESSION", GpuQuirkFlags::NO_HW_BC_COMPRESSION.bits()),
            (
                "AIR2_QUIRK_REQUIRE_EXPLICIT_STORAGE_IMAGE_FMT",
                GpuQuirkFlags::REQUIRE_EXPLICIT_STORAGE_IMAGE_FORMAT.bits(),
            ),
            (
                "AIR2_QUIRK_REQUIRE_HOST_PTR_EXT_MEMORY",
                GpuQuirkFlags::REQUIRE_HOST_PTR_EXT_MEMORY.bits(),
            ),
            ("AIR2_QUIRK_DISABLE_CLIP_DISTANCE", GpuQuirkFlags::DISABLE_CLIP_DISTANCE.bits()),
            ("AIR2_QUIRK_DISABLE_VERTEX_STORES", GpuQuirkFlags::DISABLE_VERTEX_STORES.bits()),
            (
                "AIR2_QUIRK_CAP_WORKGROUP_INVOCATIONS_256",
                GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256.bits(),
            ),
            (
                "AIR2_QUIRK_AVOID_ATOMIC_CMPXCHG_WEAK",
                GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK.bits(),
            ),
            ("AIR2_QUIRK_CAP_STORAGE_BUFFERS_10", GpuQuirkFlags::CAP_STORAGE_BUFFERS_10.bits()),
            (
                "AIR2_QUIRK_REQUIRE_NON_UNIFORM_DERIVATIVE_DIAG",
                GpuQuirkFlags::REQUIRE_NON_UNIFORM_DERIVATIVE_DIAG.bits(),
            ),
            (
                "AIR2_QUIRK_REQUIRE_16K_PAGE_ALIGNMENT",
                GpuQuirkFlags::REQUIRE_16K_PAGE_ALIGNMENT.bits(),
            ),
            ("AIR2_QUIRK_FALLBACK_D24S8_ONLY", GpuQuirkFlags::FALLBACK_D24S8_ONLY.bits()),
            ("AIR2_QUIRK_NO_D24S8_FORMAT", GpuQuirkFlags::NO_D24S8_FORMAT.bits()),
            ("AIR2_QUIRK_REQUIRE_TAIL_GUARD_PAGE", GpuQuirkFlags::REQUIRE_TAIL_GUARD_PAGE.bits()),
            (
                "AIR2_QUIRK_DISABLE_STORAGE_BUFFER_8BIT",
                GpuQuirkFlags::DISABLE_STORAGE_BUFFER_8BIT.bits(),
            ),
            (
                "AIR2_QUIRK_REQUIRE_FBFETCH_RENDERPASS_FALLBACK",
                GpuQuirkFlags::REQUIRE_FBFETCH_RENDERPASS_FALLBACK.bits(),
            ),
            (
                "AIR2_QUIRK_FORCE_NO_LOOP_BOUNDING_SPIRV",
                GpuQuirkFlags::FORCE_NO_LOOP_BOUNDING_SPIRV.bits(),
            ),
            (
                "AIR2_QUIRK_PREFER_BDA_OVER_SSBO_RANGE",
                GpuQuirkFlags::PREFER_BDA_OVER_SSBO_RANGE.bits(),
            ),
            (
                "AIR2_QUIRK_SERIALIZE_WGPU_INSTANCE_TEARDOWN",
                GpuQuirkFlags::SERIALIZE_WGPU_INSTANCE_TEARDOWN.bits(),
            ),
            ("AIR2_QUIRK_BLOCK_TILE_IMAGEBLOCK", GpuQuirkFlags::BLOCK_TILE_IMAGEBLOCK.bits()),
            ("AIR2_QUIRK_ENABLE_HW_ASTC", GpuQuirkFlags::ENABLE_HW_ASTC.bits()),
            ("AIR2_QUIRK_CAP_WORKGROUP_MEM_16K", GpuQuirkFlags::CAP_WORKGROUP_MEM_16K.bits()),
            ("AIR2_QUIRK_DISABLE_SUBGROUPS", GpuQuirkFlags::DISABLE_SUBGROUPS.bits()),
        ];
        let mut union = 0u64;
        for (c_name, rust_val) in quirk_pairs {
            assert_eq!(find_define(c_name), rust_val, "quirk mismatch for {c_name}");
            union |= rust_val;
        }
        assert_eq!(union, GpuQuirkFlags::ALL_KNOWN_MASK, "missing quirk flag from header parity test");

        let refusal_pairs = [
            ("AIR2_REFUSAL_NONE", RefusalReason::None as u64),
            ("AIR2_REFUSAL_MISSING_INT64", RefusalReason::MissingInt64 as u64),
            ("AIR2_REFUSAL_MISSING_FLOAT16", RefusalReason::MissingFloat16 as u64),
            ("AIR2_REFUSAL_MISSING_SUBGROUP_OPS", RefusalReason::MissingSubgroupOps as u64),
            (
                "AIR2_REFUSAL_MISSING_SUBGROUP_EXTENDED_TYPES",
                RefusalReason::MissingSubgroupExtendedTypes as u64,
            ),
            (
                "AIR2_REFUSAL_MISSING_FRAMEBUFFER_FETCH",
                RefusalReason::MissingFramebufferFetch as u64,
            ),
            (
                "AIR2_REFUSAL_UNSUPPORTED_TILE_IMAGEBLOCK",
                RefusalReason::UnsupportedTileImageblock as u64,
            ),
            (
                "AIR2_REFUSAL_UNSUPPORTED_RAY_TRACING",
                RefusalReason::UnsupportedRayTracing as u64,
            ),
            (
                "AIR2_REFUSAL_UNSUPPORTED_PIXEL_FORMAT",
                RefusalReason::UnsupportedPixelFormat as u64,
            ),
            (
                "AIR2_REFUSAL_WORKGROUP_LIMIT_EXCEEDED",
                RefusalReason::WorkgroupLimitExceeded as u64,
            ),
            ("AIR2_REFUSAL_MISSING_STENCIL_EXPORT", RefusalReason::MissingStencilExport as u64),
            ("AIR2_REFUSAL_MISSING_CLIP_DISTANCE", RefusalReason::MissingClipDistance as u64),
            ("AIR2_REFUSAL_MISSING_VERTEX_STORES", RefusalReason::MissingVertexStores as u64),
            ("AIR2_REFUSAL_DRIVER_QUIRK_BLOCKED", RefusalReason::DriverQuirkBlocked as u64),
            (
                "AIR2_REFUSAL_STORAGE_BUFFER_LIMIT_EXCEEDED",
                RefusalReason::StorageBufferLimitExceeded as u64,
            ),
            (
                "AIR2_REFUSAL_UNSUPPORTED_STORAGE_TEXTURE_FORMAT",
                RefusalReason::UnsupportedStorageTextureFormat as u64,
            ),
        ];
        for (c_name, rust_val) in refusal_pairs {
            assert_eq!(find_enum(c_name), rust_val, "refusal mismatch for {c_name}");
        }
    }

    #[test]
    fn cached_compile_hashes_quirk_flags_and_never_caches_refusals() {
        const MLIB: &[u8] =
            include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");

        let dir = std::env::temp_dir().join(format!(
            "air2-capi-quirk-refusal-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut cfg = air2_cache::CacheConfig::read_write(dir.clone());
        cfg.fsync_writes = false;
        let cache = air2_cache::DiskCache::open(cfg).expect("open temp DiskCache");
        let empty_fc = BTreeMap::new();

        // 1. Typed refusal must never be cached and must remain AirError::Refused on repeat calls.
        let mut ref_caps = TargetCaps::from_profile(TargetProfile::WebGpu);
        air2_core::GpuQuirkFlags::CAP_WORKGROUP_INVOCATIONS_256.apply_to_caps(&mut ref_caps);
        for _ in 0..2 {
            let err = compile_air_cached(
                Some(&cache),
                MLIB,
                None,
                INPUT_METALLIB,
                TARGET_WGSL,
                "vec_add",
                &ref_caps,
                [512, 1, 1],
                &empty_fc,
                &[],
            )
            .expect_err("workgroup limit must fail closed with typed refusal");
            let refusal = err.refusal().expect("expected AirError::Refused");
            assert_eq!(refusal.reason, RefusalReason::WorkgroupLimitExceeded);
        }
        let st_after_refusal = cache.stats();
        assert_eq!(st_after_refusal.puts, 0, "refused compile must never write to cache");
        assert_eq!(st_after_refusal.hits, 0, "refused compile must never hit cache");

        // 2. Distinct TargetCaps::quirk_flags must map to distinct cache entries.
        let base_caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let mut quirk_caps = base_caps;
        quirk_caps.quirk_flags = air2_core::GpuQuirkFlags::AVOID_LOGICAL_NOT_EQUAL;

        let out_base_cold = compile_air_cached(
            Some(&cache),
            MLIB,
            None,
            INPUT_METALLIB,
            TARGET_SPIRV,
            "vec_add",
            &base_caps,
            [64, 1, 1],
            &empty_fc,
            &[],
        )
        .expect("base compile");
        assert!(!out_base_cold.cache_hit);

        let out_quirk_cold = compile_air_cached(
            Some(&cache),
            MLIB,
            None,
            INPUT_METALLIB,
            TARGET_SPIRV,
            "vec_add",
            &quirk_caps,
            [64, 1, 1],
            &empty_fc,
            &[],
        )
        .expect("quirk compile");
        assert!(
            !out_quirk_cold.cache_hit,
            "changing TargetCaps::quirk_flags must not collide with base cache entry"
        );

        let out_quirk_warm = compile_air_cached(
            Some(&cache),
            MLIB,
            None,
            INPUT_METALLIB,
            TARGET_SPIRV,
            "vec_add",
            &quirk_caps,
            [64, 1, 1],
            &empty_fc,
            &[],
        )
        .expect("quirk warm compile");
        assert!(out_quirk_warm.cache_hit);
        assert_eq!(out_quirk_cold.output.bytes, out_quirk_warm.output.bytes);

        let _ = std::fs::remove_dir_all(&dir);
    }
