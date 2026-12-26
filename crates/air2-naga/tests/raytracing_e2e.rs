// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for real Apple Metal 3.2 and Metal 4.0 hardware raytracing
//! (`metal::raytracing`) AIR bitcode -> Naga IR -> SPIR-V 1.4 (`RayQueryKHR`).

#[cfg(feature = "spv")]
use air2_naga::compile_metallib_shader_to_spirv;
use air2_naga::{
    compile_metallib_shader_to_naga, compile_metallib_shader_to_wgsl, CompileOptions,
    ShaderStageKind,
};

const REAL_METAL32_RT: &[u8] = include_bytes!("fixtures/real_metal32_raytracing.metallib");
const REAL_METAL40_RT: &[u8] = include_bytes!("fixtures/real_metal40_raytracing.metallib");
const REAL_METAL40_NON_RT: &[u8] = include_bytes!("fixtures/real_metal40_shaders.metallib");

#[cfg(feature = "spv")]
const SPV_MAGIC: u32 = 0x0723_0203;
#[cfg(feature = "spv")]
const SPV_VER_1_4: u32 = 0x0001_0400;
#[cfg(feature = "spv")]
const OP_EXTENSION: u16 = 10;
#[cfg(feature = "spv")]
const OP_CAPABILITY: u16 = 17;
#[cfg(feature = "spv")]
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
#[cfg(feature = "spv")]
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
#[cfg(feature = "spv")]
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;
#[cfg(feature = "spv")]
const CAP_RAY_QUERY_KHR: u32 = 4472;

#[cfg(feature = "spv")]
fn spv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

#[cfg(feature = "spv")]
fn spv_has_extension(words: &[u32], ext: &str) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_EXTENSION && wc >= 2 {
            let mut bytes = Vec::with_capacity((wc - 1) * 4);
            for &w in &words[i + 1..i + wc] {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(nul) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(nul);
            }
            if bytes.as_slice() == ext.as_bytes() {
                return true;
            }
        }
        i += wc;
    }
    false
}

#[cfg(feature = "spv")]
fn spv_has_opcode(words: &[u32], target_op: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == target_op {
            return true;
        }
        i += wc;
    }
    false
}

fn verify_rt_metallib(label: &str, mlib: &[u8]) {
    let kernels = [
        ("rt_trace_instances", true),
        ("rt_trace_primitive", false),
        ("rt_trace_any_hit", true),
        ("rt_intersection_query", true),
        ("rt_camera_grid", true),
    ];

    for (kname, is_instance) in kernels {
        let lowered = compile_metallib_shader_to_naga(
            mlib,
            kname,
            Some(ShaderStageKind::Compute),
            &CompileOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label}:{kname} Naga lowering failed: {e}"));
        assert!(lowered.uses_ray_query);
        assert_eq!(lowered.graphics.accel_struct_mask(), 1u32 << 0);
        assert_eq!(lowered.graphics.accel_structs.len(), 1);
        assert_eq!(lowered.graphics.accel_structs[0].metal_slot, 0);
        assert_eq!(lowered.graphics.accel_structs[0].is_instance, is_instance);

        // WGSL cleanly fails closed without panicking.
        let wgsl_err = compile_metallib_shader_to_wgsl(
            mlib,
            kname,
            Some(ShaderStageKind::Compute),
            &CompileOptions::default(),
        );
        assert!(
            wgsl_err.is_err(),
            "{label}:{kname} WGSL emit must fail closed with Unsupported"
        );

        #[cfg(feature = "spv")]
        {
            let opts = CompileOptions {
                local_size_spec_id_base: 65536,
                ..Default::default()
            };
            let spv = compile_metallib_shader_to_spirv(
                mlib,
                kname,
                Some(ShaderStageKind::Compute),
                &opts,
            )
            .unwrap_or_else(|e| panic!("{label}:{kname} SPIR-V compile failed: {e}"));

            assert!(spv.uses_ray_query, "{label}:{kname} must set uses_ray_query");
            assert_eq!(spv.words[0], SPV_MAGIC);
            assert_eq!(
                spv.words[1], SPV_VER_1_4,
                "{label}:{kname} must emit SPIR-V 1.4"
            );
            assert!(
                spv_has_capability(&spv.words, CAP_RAY_QUERY_KHR),
                "{label}:{kname} missing OpCapability RayQueryKHR"
            );
            assert!(
                spv_has_extension(&spv.words, "SPV_KHR_ray_query"),
                "{label}:{kname} missing OpExtension SPV_KHR_ray_query"
            );
            assert!(
                spv_has_opcode(&spv.words, OP_TYPE_ACCEL_STRUCT_KHR),
                "{label}:{kname} missing OpTypeAccelerationStructureKHR"
            );
            assert!(
                spv_has_opcode(&spv.words, OP_RAY_QUERY_INITIALIZE_KHR),
                "{label}:{kname} missing OpRayQueryInitializeKHR"
            );
            assert!(
                spv_has_opcode(&spv.words, OP_RAY_QUERY_PROCEED_KHR),
                "{label}:{kname} missing OpRayQueryProceedKHR"
            );
            assert_eq!(spv.accel_struct_mask(), 1u32 << 0);
            assert_eq!(spv.binding_mask(), (1u32 << 1) | (1u32 << 2));
            assert_eq!(spv.readonly_mask(), 1u32 << 1);
        }
    }
}

#[test]
fn real_metal32_and_metal40_raytracing_shaders_to_spirv14() {
    verify_rt_metallib("metal3.2", REAL_METAL32_RT);
    verify_rt_metallib("metal4.0", REAL_METAL40_RT);
}

#[test]
fn non_rt_shaders_do_not_emit_ray_query_capability() {
    let lowered = compile_metallib_shader_to_naga(
        REAL_METAL40_NON_RT,
        "add_small_uniform",
        Some(ShaderStageKind::Compute),
        &CompileOptions::default(),
    )
    .expect("lower non-RT compute shader");
    assert!(!lowered.uses_ray_query);
    assert_eq!(lowered.graphics.accel_struct_mask(), 0);

    #[cfg(feature = "spv")]
    {
        let spv = compile_metallib_shader_to_spirv(
            REAL_METAL40_NON_RT,
            "add_small_uniform",
            Some(ShaderStageKind::Compute),
            &CompileOptions {
                local_size_spec_id_base: 65536,
                ..Default::default()
            },
        )
        .expect("compile non-RT compute shader");
        assert!(!spv.uses_ray_query);
        assert_eq!(spv.accel_struct_mask(), 0);
        assert!(!spv_has_capability(&spv.words, CAP_RAY_QUERY_KHR));
        assert!(!spv_has_extension(&spv.words, "SPV_KHR_ray_query"));
    }
}
