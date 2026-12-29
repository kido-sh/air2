// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use air2_core::{
    AirError, CompilerContext, TargetCaps, TargetProfile, INPUT_METALLIB, SUBGROUP_ALL,
    SUBGROUP_CLUSTERED, TARGET_SPIRV,
};
use air2_llvm::{compile_bitcode_to_spirv, compile_metallib_to_spirv, SpirvBackend};

const REAL_METALLIB: &[u8] = include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");

// SPIR-V 1.6 constants for structural inspection.
const SPV_MAGIC: u32 = 0x0723_0203;
const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_IADD: u16 = 234;
const OP_PHI: u16 = 245;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
const OP_TYPE_COOP_MATRIX_KHR: u16 = 4456;
const OP_COOP_MATRIX_LOAD_KHR: u16 = 4457;
const OP_COOP_MATRIX_STORE_KHR: u16 = 4458;
const OP_COOP_MATRIX_MUL_ADD_KHR: u16 = 4459;

const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
const CAP_COOP_MATRIX_KHR: u32 = 6022;
const DEC_SPEC_ID: u32 = 1;
const MEMORY_MODEL_GLSL450: u32 = 1;
const MEMORY_MODEL_VULKAN: u32 = 3;
const STORAGE_CLASS_PRIVATE: u32 = 6;

struct SpvInspection {
    capabilities: Vec<u32>,
    extensions: Vec<String>,
    memory_model: (u32, u32),
    spec_ids: Vec<u32>,
    opcodes: Vec<u16>,
    private_init_vars: usize,
}

fn inspect_spirv(words: &[u32]) -> SpvInspection {
    assert!(words.len() >= 5, "SPIR-V binary too short");
    assert_eq!(words[0], SPV_MAGIC, "invalid SPIR-V magic");
    let bound = words[3];
    assert!(bound > 1, "invalid SPIR-V ID bound");

    let mut caps = Vec::new();
    let mut exts = Vec::new();
    let mut mem_model = (0u32, 0u32);
    let mut spec_ids = Vec::new();
    let mut opcodes = Vec::new();
    let mut private_init_vars = 0usize;

    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let wc = (header >> 16) as usize;
        let op = (header & 0xFFFF) as u16;
        assert!(wc >= 1, "SPIR-V instruction with zero word count at {i}");
        assert!(
            i + wc <= words.len(),
            "SPIR-V instruction overflows binary at {i} (wc={wc}, len={})",
            words.len()
        );
        let ops = &words[i + 1..i + wc];
        opcodes.push(op);

        match op {
            OP_CAPABILITY if !ops.is_empty() => caps.push(ops[0]),
            OP_EXTENSION => {
                let mut bytes = Vec::new();
                for &w in ops {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                if let Some(nul) = bytes.iter().position(|&b| b == 0) {
                    bytes.truncate(nul);
                }
                exts.push(String::from_utf8(bytes).expect("valid UTF-8 extension name"));
            }
            OP_MEMORY_MODEL if ops.len() >= 2 => {
                mem_model = (ops[0], ops[1]);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                assert!(
                    (2..=4).contains(&ops[2]),
                    "illegal SPIR-V vector width {} emitted",
                    ops[2]
                );
            }
            OP_VARIABLE if ops.len() == 4 && ops[2] == STORAGE_CLASS_PRIVATE => {
                private_init_vars += 1;
            }
            OP_DECORATE if ops.len() >= 3 && ops[1] == DEC_SPEC_ID => {
                spec_ids.push(ops[2]);
            }
            _ => {}
        }
        i += wc;
    }

    // If spirv-val is installed locally, run full Vulkan 1.3 spec validation too.
    if let Ok(mut child) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&bytes).expect("write spirv to spirv-val");
        }
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val rejected SPIR-V:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    SpvInspection {
        capabilities: caps,
        extensions: exts,
        memory_model: mem_model,
        spec_ids,
        opcodes,
        private_init_vars,
    }
}

fn find_llvm_as() -> Option<PathBuf> {
    if let Ok(cfg) = std::env::var("AIR2_LLVM_CONFIG").or_else(|_| std::env::var("LLVM_CONFIG")) {
        if let Some(dir) = PathBuf::from(cfg).parent() {
            let p = dir.join("llvm-as");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for path in [
        "/opt/homebrew/opt/llvm/bin/llvm-as",
        "/usr/local/opt/llvm/bin/llvm-as",
    ] {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    for cand in ["llvm-as-23", "llvm-as-22", "llvm-as-21", "llvm-as-20", "llvm-as"] {
        if Command::new(cand).arg("--version").output().is_ok() {
            return Some(PathBuf::from(cand));
        }
    }
    None
}

fn assemble_ir_to_bitcode(ir: &str) -> Vec<u8> {
    use std::io::Write;
    let llvm_as = find_llvm_as().expect("llvm-as required for IR assembly tests");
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
        .expect("write IR to llvm-as");
    let out = child.wait_with_output().expect("wait llvm-as");
    assert!(
        out.status.success(),
        "llvm-as failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn real_apple_metallib_compiles_under_all_profiles_with_configurable_spec_ids() {
    let kernels = [
        "vec_add",
        "saxpy_fc",
        "matmul_tiled",
        "mandelbrot",
        "math_intrinsics",
        "half_scale_add",
    ];

    for (profile, expected_base) in [
        (TargetProfile::VulkanGeneric, 65536u32),
        (TargetProfile::HikariG18, 1000u32),
        (TargetProfile::MaliPanvk, 65536u32),
        (TargetProfile::BroadcomV3d, 65536u32),
    ] {
        let caps = TargetCaps::from_profile(profile);
        for name in kernels {
            let compiled = compile_metallib_to_spirv(REAL_METALLIB, name, &caps)
                .unwrap_or_else(|e| panic!("failed {name} on {}: {e}", profile.as_str()));
            let info = inspect_spirv(&compiled.words);
            assert!(
                info.spec_ids.contains(&expected_base)
                    && info.spec_ids.contains(&(expected_base + 1))
                    && info.spec_ids.contains(&(expected_base + 2)),
                "missing expected LocalSizeId SpecIds [{expected_base}..={}] for {name} on {}: got {:?}",
                expected_base + 2,
                profile.as_str(),
                info.spec_ids
            );
            assert_eq!(info.memory_model, (0, MEMORY_MODEL_GLSL450));
            assert!(info.extensions.is_empty());
            if profile == TargetProfile::BroadcomV3d {
                assert!(
                    !info.capabilities.contains(&CAP_INT64),
                    "BroadcomV3d leaked CapabilityInt64 for {name}"
                );
            }
        }
    }
}

#[test]
fn function_constant_spec_id_collision_is_checked_dynamically_against_base() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i32:32:32-f32:32:32"
@fc1000 = external addrspace(2) constant float

define void @fc_at_1000(ptr addrspace(1) %out, i32 %gid) {
entry:
  %v = load float, ptr addrspace(2) @fc1000, align 4
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %v, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!air.function_constants = !{!10}
!0 = !{ptr @fc_at_1000, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.thread_position_in_grid"}
!10 = !{ptr addrspace(2) @fc1000, !"air.location_index", i32 1000}
"#;
    let bc = assemble_ir_to_bitcode(ir);

    // Base 65536 (VulkanGeneric): FC SpecId 1000 does NOT collide and must succeed.
    let vk_caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let ok = compile_bitcode_to_spirv(&bc, "fc_at_1000", &vk_caps).expect("base 65536 allows FC 1000");
    let info = inspect_spirv(&ok.words);
    assert!(info.spec_ids.contains(&1000));
    assert!(info.spec_ids.contains(&65536));

    // Base 1000 (HikariG18): FC SpecId 1000 collides with LocalSizeId [1000..=1002] and must fail cleanly.
    let g18_caps = TargetCaps::from_profile(TargetProfile::HikariG18);
    let err = compile_bitcode_to_spirv(&bc, "fc_at_1000", &g18_caps)
        .expect_err("base 1000 must reject colliding FC SpecId 1000");
    assert!(
        err.to_string().contains("location_index"),
        "unexpected error: {err}"
    );
}

#[test]
fn coop_matrix_fp16_8x8_on_vs_off_with_loop_accumulator() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare <2 x half> @air.simdgroup_matrix_8x8_create.v2f16(half)
declare <2 x half> @air.simdgroup_matrix_8x8_load.v2f16.p1(ptr addrspace(1), i64, i1)
declare <2 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v2f16(<2 x half>, <2 x half>, <2 x half>)
declare void @air.simdgroup_matrix_8x8_store.v2f16.p1(<2 x half>, ptr addrspace(1), i64, i1)

define void @gemm_fp16_8x8(ptr addrspace(1) readonly %a,
                           ptr addrspace(1) readonly %b,
                           ptr addrspace(1) writeonly %d,
                           ptr addrspace(2) readonly %k_ptr) {
entry:
  %k_tiles = load i32, ptr addrspace(2) %k_ptr, align 4
  %acc0 = call <2 x half> @air.simdgroup_matrix_8x8_create.v2f16(half 0xH0000)
  br label %loop

loop:
  %k = phi i32 [ 0, %entry ], [ %k_next, %loop ]
  %acc = phi <2 x half> [ %acc0, %entry ], [ %acc_next, %loop ]
  %off = mul i32 %k, 8
  %off64 = zext i32 %off to i64
  %pa = getelementptr inbounds half, ptr addrspace(1) %a, i64 %off64
  %row_off = mul i32 %off, 8
  %row64 = zext i32 %row_off to i64
  %pb = getelementptr inbounds half, ptr addrspace(1) %b, i64 %row64
  %ma = call <2 x half> @air.simdgroup_matrix_8x8_load.v2f16.p1(ptr addrspace(1) %pa, i64 64, i1 false)
  %mb = call <2 x half> @air.simdgroup_matrix_8x8_load.v2f16.p1(ptr addrspace(1) %pb, i64 8, i1 false)
  %acc_next = call <2 x half> @air.simdgroup_matrix_8x8_multiply_accumulate.v2f16(<2 x half> %ma, <2 x half> %mb, <2 x half> %acc)
  %k_next = add i32 %k, 1
  %cont = icmp ult i32 %k_next, %k_tiles
  br i1 %cont, label %loop, label %done

done:
  call void @air.simdgroup_matrix_8x8_store.v2f16.p1(<2 x half> %acc_next, ptr addrspace(1) %d, i64 8, i1 false)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @gemm_fp16_8x8, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2}
"#;
    let bc = assemble_ir_to_bitcode(ir);

    // 1. Capability ON (HikariG18 + coop_matrix_fp16_8x8)
    let mut caps_on = TargetCaps::from_profile(TargetProfile::HikariG18);
    caps_on.has_coop_matrix_fp16_8x8 = true;
    let spv_on = compile_bitcode_to_spirv(&bc, "gemm_fp16_8x8", &caps_on)
        .expect("coop-matrix FP16 compile");
    assert_eq!(spv_on.binding_mask, 0b1111);
    assert_eq!(spv_on.readonly_mask, 0b1011);

    let info_on = inspect_spirv(&spv_on.words);
    assert!(info_on.extensions.iter().any(|e| e == "SPV_KHR_cooperative_matrix"));
    assert!(info_on.capabilities.contains(&CAP_COOP_MATRIX_KHR));
    assert!(info_on.capabilities.contains(&CAP_VULKAN_MEMORY_MODEL));
    assert_eq!(info_on.memory_model, (0, MEMORY_MODEL_VULKAN));
    assert!(info_on.spec_ids.contains(&1000));
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_TYPE_COOP_MATRIX_KHR).count(),
        3,
        "expected MatrixA, MatrixB, and MatrixAccumulator types"
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_LOAD_KHR).count(),
        2
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_MUL_ADD_KHR).count(),
        1
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_STORE_KHR).count(),
        1
    );
    assert!(info_on.opcodes.contains(&OP_COMPOSITE_CONSTRUCT));
    assert!(info_on.opcodes.contains(&OP_PHI));

    // 2. Capability OFF (VulkanGeneric and BroadcomV3d 16-lane) -> subgroup fallback
    for prof in [TargetProfile::VulkanGeneric, TargetProfile::BroadcomV3d] {
        let caps_off = TargetCaps::from_profile(prof);
        let spv_off = compile_bitcode_to_spirv(&bc, "gemm_fp16_8x8", &caps_off)
            .unwrap_or_else(|e| panic!("fallback failed on {}: {e}", prof.as_str()));
        let info_off = inspect_spirv(&spv_off.words);
        assert!(info_off.extensions.is_empty());
        assert!(!info_off.capabilities.contains(&CAP_COOP_MATRIX_KHR));
        assert_eq!(info_off.memory_model, (0, MEMORY_MODEL_GLSL450));
        assert!(!info_off.opcodes.contains(&OP_COOP_MATRIX_MUL_ADD_KHR));
    }
}

#[test]
fn coop_matrix_fp32_8x8_and_graceful_fallback_on_extractelement() {
    let ir_fp32 = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i32:32:32-i64:64:64-f32:32:32"

declare <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1), i64, i1)
declare <2 x float> @air.simdgroup_matrix_8x8_multiply.v2f32(<2 x float>, <2 x float>)
declare void @air.simdgroup_matrix_8x8_store.v2f32.p1(<2 x float>, ptr addrspace(1), i64, i1)

define void @gemm_fp32_8x8(ptr addrspace(1) readonly %a,
                           ptr addrspace(1) readonly %b,
                           ptr addrspace(1) writeonly %d) {
entry:
  %ma = call <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1) %a, i64 8, i1 false)
  %mb = call <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1) %b, i64 8, i1 true)
  %md = call <2 x float> @air.simdgroup_matrix_8x8_multiply.v2f32(<2 x float> %ma, <2 x float> %mb)
  call void @air.simdgroup_matrix_8x8_store.v2f32.p1(<2 x float> %md, ptr addrspace(1) %d, i64 8, i1 false)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @gemm_fp32_8x8, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
"#;
    let bc = assemble_ir_to_bitcode(ir_fp32);
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_coop_matrix_fp32_8x8 = true;
    let spv = compile_bitcode_to_spirv(&bc, "gemm_fp32_8x8", &caps).expect("coop FP32 compile");
    let info = inspect_spirv(&spv.words);
    assert!(info.capabilities.contains(&CAP_COOP_MATRIX_KHR));
    assert!(info.opcodes.contains(&OP_COOP_MATRIX_MUL_ADD_KHR));

    // Incompatible extractelement use must gracefully fall back instead of emitting invalid SPIR-V.
    let ir_fallback = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i32:32:32-i64:64:64-f32:32:32"

declare <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1), i64, i1)
declare <2 x float> @air.simdgroup_matrix_8x8_multiply.v2f32(<2 x float>, <2 x float>)

define void @gemm_extract_fallback(ptr addrspace(1) readonly %a,
                                   ptr addrspace(1) readonly %b,
                                   ptr addrspace(1) writeonly %out,
                                   i32 %gid) {
entry:
  %ma = call <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1) %a, i64 8, i1 false)
  %mb = call <2 x float> @air.simdgroup_matrix_8x8_load.v2f32.p1(ptr addrspace(1) %b, i64 8, i1 false)
  %md = call <2 x float> @air.simdgroup_matrix_8x8_multiply.v2f32(<2 x float> %ma, <2 x float> %mb)
  %e0 = extractelement <2 x float> %md, i32 0
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %e0, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @gemm_extract_fallback, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_position_in_grid"}
"#;
    let bc_fb = assemble_ir_to_bitcode(ir_fallback);
    let spv_fb = compile_bitcode_to_spirv(&bc_fb, "gemm_extract_fallback", &caps)
        .expect("graceful fallback must succeed");
    let info_fb = inspect_spirv(&spv_fb.words);
    assert!(!info_fb.capabilities.contains(&CAP_COOP_MATRIX_KHR));
    assert_eq!(info_fb.memory_model, (0, MEMORY_MODEL_GLSL450));
}

#[test]
fn context_spirv_backend_compiles_real_metallib() {
    let ctx = CompilerContext::new();
    ctx.register_backend(Arc::new(SpirvBackend)).unwrap();
    let caps = TargetCaps::from_profile(TargetProfile::HikariG18);
    let out = ctx
        .compile(REAL_METALLIB, INPUT_METALLIB, TARGET_SPIRV, "matmul_tiled", &caps)
        .expect("context SPIR-V compile");
    assert_eq!(out.target_format, TARGET_SPIRV);
    assert_eq!(out.bytes.len() % 4, 0);
    let words: Vec<u32> = out
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let info = inspect_spirv(&words);
    assert!(info.spec_ids.contains(&1000));
}

#[test]
fn metal4_simdgroup_matrix_mixed_fp16_fp32_and_alloca_tile_array() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

%"struct.metal::simdgroup_matrix.2" = type { <64 x float> }

declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float)
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>)

define void @m4_mixed_gemm(ptr addrspace(1) readonly %a,
                           ptr addrspace(1) readonly %b,
                           ptr addrspace(1) writeonly %d,
                           ptr addrspace(2) readonly %params) {
entry:
  %acc = alloca [2 x %"struct.metal::simdgroup_matrix.2"], align 256
  %stride32 = load i32, ptr addrspace(2) %params, align 4
  %stride64 = zext i32 %stride32 to i64
  %z0 = call <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00)
  br label %init_loop

init_loop:
  %i = phi i32 [ 0, %entry ], [ %i_next, %init_loop ]
  %i64 = zext i32 %i to i64
  %slot = getelementptr inbounds [2 x %"struct.metal::simdgroup_matrix.2"], ptr %acc, i64 0, i64 %i64, i32 0
  store <64 x float> %z0, ptr %slot, align 256
  %i_next = add i32 %i, 1
  %init_cont = icmp ult i32 %i_next, 2
  br i1 %init_cont, label %init_loop, label %mma_loop

mma_loop:
  %t = phi i32 [ 0, %init_loop ], [ %t_next, %mma_loop ]
  %t64 = zext i32 %t to i64
  %mslot = getelementptr inbounds [2 x %"struct.metal::simdgroup_matrix.2"], ptr %acc, i64 0, i64 %t64, i32 0
  %cur = load <64 x float>, ptr %mslot, align 256
  %a_strides = insertelement <2 x i64> <i64 1, i64 poison>, i64 %stride64, i64 1
  %b_strides = insertelement <2 x i64> <i64 poison, i64 1>, i64 %stride64, i64 0
  %ma = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 8, i64 8>, <2 x i64> %a_strides, <2 x i64> zeroinitializer)
  %mb = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 8, i64 8>, <2 x i64> %b_strides, <2 x i64> zeroinitializer)
  %next = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %ma, <64 x half> %mb, <64 x float> %cur)
  store <64 x float> %next, ptr %mslot, align 256
  %t_next = add i32 %t, 1
  %mma_cont = icmp ult i32 %t_next, 2
  br i1 %mma_cont, label %mma_loop, label %store_done

store_done:
  %p0 = getelementptr inbounds [2 x %"struct.metal::simdgroup_matrix.2"], ptr %acc, i64 0, i64 0, i32 0
  %r0 = load <64 x float>, ptr %p0, align 256
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %r0, ptr addrspace(1) %d, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @m4_mixed_gemm, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2}
"#;
    let bc = assemble_ir_to_bitcode(ir);

    // 1. HikariG18 + coop_matrix_fp16_8x8 ON -> real SPV_KHR_cooperative_matrix (f16*f16+f32->f32)
    let mut caps_on = TargetCaps::from_profile(TargetProfile::HikariG18);
    caps_on.has_coop_matrix_fp16_8x8 = true;
    let spv_on = compile_bitcode_to_spirv(&bc, "m4_mixed_gemm", &caps_on)
        .expect("Metal 4 mixed coop-matrix compile");
    let info_on = inspect_spirv(&spv_on.words);
    assert!(info_on.extensions.iter().any(|e| e == "SPV_KHR_cooperative_matrix"));
    assert!(info_on.capabilities.contains(&CAP_COOP_MATRIX_KHR));
    assert!(info_on.capabilities.contains(&CAP_VULKAN_MEMORY_MODEL));
    assert_eq!(info_on.memory_model, (0, MEMORY_MODEL_VULKAN));
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_TYPE_COOP_MATRIX_KHR).count(),
        3
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_LOAD_KHR).count(),
        2
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_MUL_ADD_KHR).count(),
        1
    );
    assert_eq!(
        info_on.opcodes.iter().filter(|&&o| o == OP_COOP_MATRIX_STORE_KHR).count(),
        1
    );
    assert!(info_on.opcodes.contains(&OP_COMPOSITE_CONSTRUCT));

    // 2. VulkanGeneric + BroadcomV3d (coop OFF) -> 32-lane fallback with zero >4-lane vectors / zero Int64
    for prof in [TargetProfile::VulkanGeneric, TargetProfile::BroadcomV3d] {
        let caps_off = TargetCaps::from_profile(prof);
        let spv_off = compile_bitcode_to_spirv(&bc, "m4_mixed_gemm", &caps_off)
            .unwrap_or_else(|e| panic!("Metal 4 fallback failed on {}: {e}", prof.as_str()));
        let info_off = inspect_spirv(&spv_off.words);
        assert!(info_off.extensions.is_empty());
        assert!(!info_off.capabilities.contains(&CAP_COOP_MATRIX_KHR));
        assert_eq!(info_off.memory_model, (0, MEMORY_MODEL_GLSL450));
        if prof == TargetProfile::BroadcomV3d {
            assert!(!info_off.capabilities.contains(&CAP_INT64));
        }
    }
}

#[test]
fn metal4_simdgroup_matrix_thread_element_ops_fall_back_cleanly() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32(<64 x half>, <64 x float>, <64 x float>)

define void @m4_mv_mma(ptr addrspace(1) readonly %a,
                       ptr addrspace(1) readonly %b,
                       ptr addrspace(1) writeonly %out,
                       i32 %gid) {
entry:
  %p2 = getelementptr inbounds <2 x half>, ptr addrspace(1) %a, i32 %gid
  %ah = load <2 x half>, ptr addrspace(1) %p2, align 4
  %pb0 = getelementptr inbounds float, ptr addrspace(1) %b, i32 %gid
  %bv = load float, ptr addrspace(1) %pb0, align 4
  %ma = shufflevector <2 x half> %ah, <2 x half> poison, <64 x i32> <i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>
  %mb0 = insertelement <64 x float> undef, float %bv, i64 0
  %mb1 = insertelement <64 x float> %mb0, float %bv, i64 1
  %acc = call <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00)
  %res = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f32.v64f32(<64 x half> %ma, <64 x float> %mb1, <64 x float> %acc)
  %e0 = extractelement <64 x float> %res, i64 0
  %e1 = extractelement <64 x float> %res, i64 1
  %sum = fadd float %e0, %e1
  %po = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %sum, ptr addrspace(1) %po, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @m4_mv_mma, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_position_in_grid"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    let mut caps = TargetCaps::from_profile(TargetProfile::HikariG18);
    caps.has_coop_matrix_fp16_8x8 = true;
    let spv = compile_bitcode_to_spirv(&bc, "m4_mv_mma", &caps).expect("m4_mv_mma compile");
    let info = inspect_spirv(&spv.words);
    assert!(!info.capabilities.contains(&CAP_COOP_MATRIX_KHR));
    assert_eq!(info.memory_model, (0, MEMORY_MODEL_GLSL450));
}

#[test]
fn sroa_dual_root_pointer_alloca_and_pointer_phi() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i32:32:32-i64:64:64-f32:32:32"

define void @dual_ptr_alloca_phi(ptr addrspace(1) readonly %buf0,
                                 ptr addrspace(1) readonly %buf1,
                                 ptr addrspace(1) writeonly %out,
                                 ptr addrspace(2) readonly %cfg,
                                 i32 %gid) {
entry:
  %pm = alloca [2 x ptr addrspace(1)], align 8
  %st = alloca { float, float }, align 4
  %s0 = getelementptr inbounds { float, float }, ptr %st, i64 0, i32 0
  %s1 = getelementptr inbounds { float, float }, ptr %st, i64 0, i32 1
  store float 1.000000e+00, ptr %s0, align 4
  store float 2.000000e+00, ptr %s1, align 4
  %p0 = getelementptr inbounds [2 x ptr addrspace(1)], ptr %pm, i64 0, i64 0
  %p1 = getelementptr inbounds [2 x ptr addrspace(1)], ptr %pm, i64 0, i64 1
  store ptr addrspace(1) %buf0, ptr %p0, align 8
  store ptr addrspace(1) %buf1, ptr %p1, align 8
  %flag = load i32, ptr addrspace(2) %cfg, align 4
  %cond = icmp ne i32 %flag, 0
  br i1 %cond, label %then_bb, label %else_bb

then_bb:
  %idx_t = and i32 %gid, 1
  %idx_t64 = zext i32 %idx_t to i64
  %slot_t = getelementptr inbounds [2 x ptr addrspace(1)], ptr %pm, i64 0, i64 %idx_t64
  %lp_t = load ptr addrspace(1), ptr %slot_t, align 8
  %adv_t = getelementptr inbounds float, ptr addrspace(1) %lp_t, i64 4
  store ptr addrspace(1) %adv_t, ptr %slot_t, align 8
  br label %merge_bb

else_bb:
  %lp_e = load ptr addrspace(1), ptr %p1, align 8
  br label %merge_bb

merge_bb:
  %merged_ptr = phi ptr addrspace(1) [ %adv_t, %then_bb ], [ %lp_e, %else_bb ]
  %val = load float, ptr addrspace(1) %merged_ptr, align 4
  %a = load float, ptr %s0, align 4
  %b = load float, ptr %s1, align 4
  %acc = fadd float %val, %a
  %res = fadd float %acc, %b
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %res, ptr addrspace(1) %dst, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @dual_ptr_alloca_phi, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2}
!7 = !{i32 4, !"air.thread_position_in_grid"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    for prof in [TargetProfile::VulkanGeneric, TargetProfile::HikariG18, TargetProfile::BroadcomV3d] {
        let caps = TargetCaps::from_profile(prof);
        let spv = compile_bitcode_to_spirv(&bc, "dual_ptr_alloca_phi", &caps)
            .unwrap_or_else(|e| panic!("dual_ptr_alloca_phi failed on {}: {e}", prof.as_str()));
        assert_eq!(spv.binding_mask, 0b1111);
        assert_eq!(spv.readonly_mask, 0b1011);
        let info = inspect_spirv(&spv.words);
        assert!(info.opcodes.contains(&OP_PHI));
        if prof == TargetProfile::BroadcomV3d {
            assert!(!info.capabilities.contains(&CAP_INT64));
        }
    }
}

#[test]
fn addrspace2_constant_lut_globals_lower_to_private_arrays() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i32:32:32-i64:64:64-f32:32:32"

@lut_f32 = internal unnamed_addr addrspace(2) constant [4 x float] [float 0.0, float 1.5, float -2.5, float 4.0], align 4
@lut_i64 = internal unnamed_addr addrspace(2) constant [2 x i64] [i64 578721382704613384, i64 3110627432037296939], align 8

define void @lut_lookup(ptr addrspace(1) writeonly %out, i32 %gid) {
entry:
  %i0 = and i32 %gid, 3
  %i0_64 = zext i32 %i0 to i64
  %pf = getelementptr inbounds [4 x float], ptr addrspace(2) @lut_f32, i64 0, i64 %i0_64
  %vf = load float, ptr addrspace(2) %pf, align 4
  %i1 = and i32 %gid, 1
  %i1_64 = zext i32 %i1 to i64
  %pq = getelementptr inbounds [2 x i64], ptr addrspace(2) @lut_i64, i64 0, i64 %i1_64
  %b_idx = and i32 %gid, 7
  %b_64 = zext i32 %b_idx to i64
  %pb = getelementptr inbounds i8, ptr addrspace(2) %pq, i64 %b_64
  %vb = load i8, ptr addrspace(2) %pb, align 1
  %vb_f = uitofp i8 %vb to float
  %sum = fadd float %vf, %vb_f
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %sum, ptr addrspace(1) %dst, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @lut_lookup, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.thread_position_in_grid"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    for prof in [TargetProfile::VulkanGeneric, TargetProfile::HikariG18, TargetProfile::BroadcomV3d] {
        let caps = TargetCaps::from_profile(prof);
        let spv = compile_bitcode_to_spirv(&bc, "lut_lookup", &caps)
            .unwrap_or_else(|e| panic!("lut_lookup failed on {}: {e}", prof.as_str()));
        let info = inspect_spirv(&spv.words);
        assert_eq!(info.private_init_vars, 2, "expected 2 initialized Private LUT arrays");
        assert!(info.opcodes.contains(&OP_CONSTANT_COMPOSITE));
        if prof == TargetProfile::BroadcomV3d {
            assert!(!info.capabilities.contains(&CAP_INT64));
        }
    }
}

#[test]
fn long_tail_bool_convert_usub_sat_wide_vec_atomic_and_aligned_ptr() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare i1 @air.convert.u.i1.f.f32(float)
declare i32 @llvm.usub.sat.i32(i32, i32)
declare i32 @air.atomic.global.add.s.i32(ptr addrspace(1), i32, i32, i32, i32, i1)

define void @long_tail_ops(ptr addrspace(1) readonly %src_h,
                           ptr addrspace(1) writeonly %dst_h,
                           ptr addrspace(1) readonly %raw,
                           ptr addrspace(1) %counter,
                           i32 %gid) {
entry:
  %g64 = zext i32 %gid to i64
  %ps = getelementptr inbounds <8 x half>, ptr addrspace(1) %src_h, i64 %g64
  %v8 = load <8 x half>, ptr addrspace(1) %ps, align 16
  %pd = getelementptr inbounds <8 x half>, ptr addrspace(1) %dst_h, i64 %g64
  store <8 x half> %v8, ptr addrspace(1) %pd, align 16
  %bp = getelementptr inbounds i8, ptr addrspace(1) %raw, i64 %g64
  %pi = ptrtoint ptr addrspace(1) %bp to i64
  %aligned_i = and i64 %pi, -4
  %aligned_p = inttoptr i64 %aligned_i to ptr addrspace(1)
  %w = load i32, ptr addrspace(1) %aligned_p, align 4
  %sat = call i32 @llvm.usub.sat.i32(i32 %w, i32 7)
  %f = uitofp i32 %sat to float
  %nz = call i1 @air.convert.u.i1.f.f32(float %f)
  %inc = select i1 %nz, i32 1, i32 0
  %old = call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %counter, i32 %inc, i32 0, i32 2, i32 0, i1 true)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @long_tail_ops, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1}
!7 = !{i32 4, !"air.thread_position_in_grid"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    for prof in [TargetProfile::VulkanGeneric, TargetProfile::BroadcomV3d] {
        let caps = TargetCaps::from_profile(prof);
        let spv = compile_bitcode_to_spirv(&bc, "long_tail_ops", &caps)
            .unwrap_or_else(|e| panic!("long_tail_ops failed on {}: {e}", prof.as_str()));
        assert_eq!(spv.binding_mask, 0b1111);
        assert_eq!(spv.readonly_mask, 0b0101, "slot 1 (store) and slot 3 (atomic) must be writable");
        let info = inspect_spirv(&spv.words);
        assert!(info.opcodes.contains(&OP_ATOMIC_IADD));
        if prof == TargetProfile::BroadcomV3d {
            assert!(!info.capabilities.contains(&CAP_INT64));
        }
    }
}

#[test]
fn compile_metallib_handles_large_archive_and_long_kernel_name() {
    let long_name = format!("mlx_large_archive_{}", "a".repeat(160));
    assert!(long_name.len() > 127);
    let ir = format!(
        r#"
target datalayout = "e-p:64:64:64-i32:32:32-f32:32:32"

define void @{long_name}(ptr addrspace(1) %out, i32 %gid) {{
entry:
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float 1.0, ptr addrspace(1) %p, align 4
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @{long_name}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}}
!4 = !{{i32 1, !"air.thread_position_in_grid"}}
"#
    );
    let bc = assemble_ir_to_bitcode(&ir);

    // Build a >32 MiB synthetic MTLB container with the >127-char kernel name.
    let mut entry_body = Vec::new();
    entry_body.extend_from_slice(b"NAME");
    entry_body.extend_from_slice(&((long_name.len() + 1) as u16).to_le_bytes());
    entry_body.extend_from_slice(long_name.as_bytes());
    entry_body.push(0);
    entry_body.extend_from_slice(b"TYPE");
    entry_body.extend_from_slice(&1u16.to_le_bytes());
    entry_body.push(2);
    entry_body.extend_from_slice(b"OFFT");
    entry_body.extend_from_slice(&24u16.to_le_bytes());
    entry_body.extend_from_slice(&0u64.to_le_bytes());
    entry_body.extend_from_slice(&0u64.to_le_bytes());
    entry_body.extend_from_slice(&0u64.to_le_bytes());
    entry_body.extend_from_slice(b"MDSZ");
    entry_body.extend_from_slice(&8u16.to_le_bytes());
    entry_body.extend_from_slice(&(bc.len() as u64).to_le_bytes());
    entry_body.extend_from_slice(b"ENDT");

    let mut fn_entries = Vec::new();
    fn_entries.extend_from_slice(&((4 + entry_body.len()) as u32).to_le_bytes());
    fn_entries.extend_from_slice(&entry_body);

    let pad = 34 * 1024 * 1024usize;
    let fn_off = 88u64;
    let fn_sz = fn_entries.len() as u64;
    let bc_off = fn_off + 4 + fn_sz;
    let bc_sz = (bc.len() + pad) as u64;
    let declared_sz = bc_off + bc_sz;

    let mut mlib = Vec::with_capacity(declared_sz as usize);
    mlib.extend_from_slice(b"MTLB");
    mlib.extend_from_slice(&[0u8; 12]);
    mlib.extend_from_slice(&declared_sz.to_le_bytes());
    mlib.extend_from_slice(&fn_off.to_le_bytes());
    mlib.extend_from_slice(&fn_sz.to_le_bytes());
    mlib.extend_from_slice(&[0u8; 32]);
    mlib.extend_from_slice(&bc_off.to_le_bytes());
    mlib.extend_from_slice(&bc_sz.to_le_bytes());
    mlib.extend_from_slice(&1u32.to_le_bytes());
    mlib.extend_from_slice(&fn_entries);
    mlib.extend_from_slice(&bc);
    mlib.resize(declared_sz as usize, 0);
    assert!(mlib.len() > 32 * 1024 * 1024);

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let spv = compile_metallib_to_spirv(&mlib, &long_name, &caps)
        .expect("large metallib with long kernel name must compile");
    let _ = inspect_spirv(&spv.words);
}

#[test]
fn real_metal40_and_metal41_compute_kernels_compile_to_spirv() {
    const M40_MLIB: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");
    const M41_MLIB: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_metal41_shaders.metallib");

    let mut vk_caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    vk_caps.has_coop_matrix_fp16_8x8 = true;
    vk_caps.has_coop_matrix_fp32_8x8 = true;
    let v3d_caps = TargetCaps::from_profile(TargetProfile::BroadcomV3d);

    for mlib in [M40_MLIB, M41_MLIB] {
        for kernel in [
            "add_small_uniform",
            "add_oversized_uniform",
            "simdgroup_matmul_f16_f32acc",
            "atomics_tg_and_ballot",
        ] {
            let spv = compile_metallib_to_spirv(mlib, kernel, &vk_caps)
                .unwrap_or_else(|e| panic!("air2-llvm failed for Metal 4 kernel {kernel}: {e}"));
            let info = inspect_spirv(&spv.words);
            assert!(info.spec_ids.contains(&65536));

            let spv_v3d = compile_metallib_to_spirv(mlib, kernel, &v3d_caps)
                .unwrap_or_else(|e| panic!("air2-llvm v3d failed for Metal 4 kernel {kernel}: {e}"));
            let info_v3d = inspect_spirv(&spv_v3d.words);
            assert!(info_v3d.spec_ids.contains(&65536));
            assert!(!info_v3d.capabilities.contains(&CAP_INT64));
        }
    }
}

fn find_extended_type_group_ops(words: &[u32]) -> Vec<(u16, u32)> {
    use std::collections::HashSet;
    let mut ext_types: HashSet<u32> = HashSet::new();
    let mut hits = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let wc = (header >> 16) as usize;
        let op = (header & 0xFFFF) as u16;
        let ops = &words[i + 1..i + wc];
        match op {
            OP_TYPE_FLOAT if ops.len() >= 2 && ops[1] == 16 => {
                ext_types.insert(ops[0]);
            }
            OP_TYPE_INT if ops.len() >= 2 && matches!(ops[1], 8 | 16 | 64) => {
                ext_types.insert(ops[0]);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 && ext_types.contains(&ops[1]) => {
                ext_types.insert(ops[0]);
            }
            333..=366 if ops.len() >= 2 => {
                if ext_types.contains(&ops[0]) {
                    hits.push((op, ops[0]));
                }
            }
            _ => {}
        }
        i += wc;
    }
    hits
}

#[test]
fn subgroup_emulation_16_32_64_128_builtins_shuffle_ballot_reduce_prefix() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare i64 @air.simd_ballot.i64(i1)
declare i32 @air.simd_shuffle.u.i32(i32, i16)
declare i32 @air.simd_shuffle_xor.u.i32(i32, i16)
declare i32 @air.simd_shuffle_down.u.i32(i32, i16)
declare i32 @air.simd_shuffle_up.u.i32(i32, i16)
declare i32 @air.simd_broadcast.u.i32(i32, i16)
declare i32 @air.simd_sum.u.i32(i32)
declare i32 @air.simd_product.u.i32(i32)
declare i32 @air.simd_prefix_exclusive_sum.u.i32(i32)
declare i32 @air.simd_prefix_inclusive_sum.u.i32(i32)
declare i32 @air.simd_max.u.i32(i32)
declare i32 @air.simd_min.u.i32(i32)
declare i32 @air.simd_max.s.i32(i32)
declare i32 @air.simd_min.s.i32(i32)
declare i32 @air.simd_and.u.i32(i32)
declare i32 @air.simd_or.u.i32(i32)
declare i32 @air.simd_xor.u.i32(i32)
declare i1 @air.simd_any.i1(i1)
declare i1 @air.simd_all.i1(i1)

define void @sg_all_ops(ptr addrspace(1) writeonly %out,
                        i32 %tid,
                        i32 %sg_size,
                        i32 %sg_lane,
                        i32 %sg_id,
                        i32 %sg_cnt) {
entry:
  %base = add i32 %tid, %sg_size
  %v0 = add i32 %base, %sg_lane
  %v1 = add i32 %v0, %sg_id
  %v = add i32 %v1, %sg_cnt
  %s0 = call i32 @air.simd_shuffle.u.i32(i32 %v, i16 0)
  %sx = call i32 @air.simd_shuffle_xor.u.i32(i32 %s0, i16 16)
  %sd = call i32 @air.simd_shuffle_down.u.i32(i32 %sx, i16 1)
  %su = call i32 @air.simd_shuffle_up.u.i32(i32 %sd, i16 1)
  %sb = call i32 @air.simd_broadcast.u.i32(i32 %su, i16 3)
  %pred = icmp eq i32 %sg_lane, 0
  %bal64 = call i64 @air.simd_ballot.i64(i1 %pred)
  %bal32 = trunc i64 %bal64 to i32
  %sum = call i32 @air.simd_sum.u.i32(i32 %sb)
  %prod = call i32 @air.simd_product.u.i32(i32 %v)
  %pex = call i32 @air.simd_prefix_exclusive_sum.u.i32(i32 %v)
  %pin = call i32 @air.simd_prefix_inclusive_sum.u.i32(i32 %v)
  %umx = call i32 @air.simd_max.u.i32(i32 %v)
  %umn = call i32 @air.simd_min.u.i32(i32 %v)
  %smx = call i32 @air.simd_max.s.i32(i32 %v)
  %smn = call i32 @air.simd_min.s.i32(i32 %v)
  %band = call i32 @air.simd_and.u.i32(i32 %v)
  %bor = call i32 @air.simd_or.u.i32(i32 %v)
  %bxor = call i32 @air.simd_xor.u.i32(i32 %v)
  %anyv = call i1 @air.simd_any.i1(i1 %pred)
  %allv = call i1 @air.simd_all.i1(i1 %pred)
  %va = zext i1 %anyv to i32
  %vl = zext i1 %allv to i32
  %a0 = add i32 %bal32, %sum
  %a1 = add i32 %a0, %prod
  %a2 = add i32 %a1, %pex
  %a3 = add i32 %a2, %pin
  %a4 = add i32 %a3, %umx
  %a5 = add i32 %a4, %umn
  %a6 = add i32 %a5, %smx
  %a7 = add i32 %a6, %smn
  %a8 = add i32 %a7, %band
  %a9 = add i32 %a8, %bor
  %a10 = add i32 %a9, %bxor
  %a11 = add i32 %a10, %va
  %res = add i32 %a11, %vl
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %res, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @sg_all_ops, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.thread_index_in_threadgroup"}
!5 = !{i32 2, !"air.threads_per_simdgroup"}
!6 = !{i32 3, !"air.thread_index_in_simdgroup"}
!7 = !{i32 4, !"air.simdgroup_index_in_threadgroup"}
!8 = !{i32 5, !"air.simdgroups_per_threadgroup"}
"#;
    let bc = assemble_ir_to_bitcode(ir);

    for sg_size in [16u32, 32, 64, 128] {
        for clustered in [false, true] {
            if sg_size <= 32 && clustered {
                continue;
            }
            let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
            caps.subgroup_size = sg_size;
            caps.subgroup_ops = if clustered {
                SUBGROUP_ALL | SUBGROUP_CLUSTERED
            } else {
                SUBGROUP_ALL
            };
            let spv = compile_bitcode_to_spirv(&bc, "sg_all_ops", &caps).unwrap_or_else(|e| {
                panic!("sg_all_ops failed (sg={sg_size}, clustered={clustered}): {e}")
            });
            let info = inspect_spirv(&spv.words);
            if sg_size == 16 {
                assert!(info.opcodes.contains(&OP_CONTROL_BARRIER));
                assert!(!info.capabilities.contains(&CAP_GROUP_NON_UNIFORM_CLUSTERED));
            } else if sg_size > 32 {
                assert!(
                    !info.opcodes.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN),
                    "sg={sg_size} must not emit raw ShuffleDown across 32-lane boundary"
                );
                assert!(
                    !info.opcodes.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE_UP),
                    "sg={sg_size} must not emit raw ShuffleUp across 32-lane boundary"
                );
                assert!(
                    !info.opcodes.contains(&OP_GROUP_NON_UNIFORM_BROADCAST),
                    "sg={sg_size} must isolate broadcast via Shuffle"
                );
                assert!(info.opcodes.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE));
                assert!(info.opcodes.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE_XOR));
                assert_eq!(
                    info.capabilities.contains(&CAP_GROUP_NON_UNIFORM_CLUSTERED),
                    clustered
                );
            }
        }
    }

    // Verify no-Int64 ballot narrowing works on sg=64/128 as well as sg=16/32.
    for sg_size in [16u32, 32, 64, 128] {
        let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        caps.has_int64 = false;
        caps.subgroup_size = sg_size;
        caps.subgroup_ops = SUBGROUP_ALL | SUBGROUP_CLUSTERED;
        let spv = compile_bitcode_to_spirv(&bc, "sg_all_ops", &caps)
            .unwrap_or_else(|e| panic!("sg_all_ops no-int64 failed (sg={sg_size}): {e}"));
        let info = inspect_spirv(&spv.words);
        assert!(!info.capabilities.contains(&CAP_INT64));
    }
}

#[test]
fn subgroup_extended_types_widens_fp16_when_disabled_and_uses_native_when_enabled() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float)
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>)
declare half @air.simd_shuffle.f16(half, i16)

define void @mma_and_f16_shuf(ptr addrspace(1) readonly %a,
                              ptr addrspace(1) readonly %b,
                              ptr addrspace(1) writeonly %c,
                              i32 %tid) {
entry:
  %ma = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  %mb = call <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  %acc = call <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00)
  %mc = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %ma, <64 x half> %mb, <64 x float> %acc)
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %mc, ptr addrspace(1) %c, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  %pa = getelementptr inbounds half, ptr addrspace(1) %a, i32 %tid
  %hv = load half, ptr addrspace(1) %pa, align 2
  %sh = call half @air.simd_shuffle.f16(half %hv, i16 1)
  %fv = fpext half %sh to float
  %pc = getelementptr inbounds float, ptr addrspace(1) %c, i32 %tid
  store float %fv, ptr addrspace(1) %pc, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @mma_and_f16_shuf, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_index_in_threadgroup"}
"#;
    let bc = assemble_ir_to_bitcode(ir);

    for sg_size in [16u32, 32, 64, 128] {
        let mut caps_no_ext = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        caps_no_ext.subgroup_size = sg_size;
        caps_no_ext.has_subgroup_extended_types = false;
        let spv_no_ext = compile_bitcode_to_spirv(&bc, "mma_and_f16_shuf", &caps_no_ext)
            .unwrap_or_else(|e| panic!("mma_and_f16_shuf no-ext failed (sg={sg_size}): {e}"));
        let _ = inspect_spirv(&spv_no_ext.words);
        let ext_hits = find_extended_type_group_ops(&spv_no_ext.words);
        assert!(
            ext_hits.is_empty(),
            "sg={sg_size} without shaderSubgroupExtendedTypes must widen all f16/i16/i8 group ops, got {ext_hits:?}"
        );

        let mut caps_ext = caps_no_ext;
        caps_ext.has_subgroup_extended_types = true;
        let spv_ext = compile_bitcode_to_spirv(&bc, "mma_and_f16_shuf", &caps_ext)
            .unwrap_or_else(|e| panic!("mma_and_f16_shuf ext failed (sg={sg_size}): {e}"));
        let _ = inspect_spirv(&spv_ext.words);
        let native_hits = find_extended_type_group_ops(&spv_ext.words);
        if sg_size >= 32 {
            assert!(
                !native_hits.is_empty(),
                "sg={sg_size} with shaderSubgroupExtendedTypes=true should emit native f16 shuffle"
            );
        } else {
            assert!(
                native_hits.is_empty(),
                "sg=16 uses f32 workgroup scratch and never emits f16 group ops"
            );
        }
    }
}

#[test]
fn ldexp_normalizes_exponent_width_and_vector_splat_and_rejects_mismatch() {
    let ir_valid = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare <4 x float> @air.fast_ldexp.v4f32.i32(<4 x float>, i32)
declare <4 x half> @air.fast_ldexp.v4f16.v4i16(<4 x half>, <4 x i16>)
declare <4 x half> @air.fast_ldexp.v4f16.i16(<4 x half>, i16)
declare <4 x bfloat> @air.fast_ldexp.v4bf16.i16(<4 x bfloat>, i16)

define void @ldexp_variants(ptr addrspace(1) readonly %in_f,
                            ptr addrspace(1) readonly %in_h,
                            ptr addrspace(1) readonly %in_bf,
                            ptr addrspace(1) writeonly %out_f,
                            ptr addrspace(1) writeonly %out_h,
                            ptr addrspace(1) writeonly %out_bf,
                            i32 %tid) {
entry:
  %pf = getelementptr inbounds <4 x float>, ptr addrspace(1) %in_f, i32 %tid
  %vf = load <4 x float>, ptr addrspace(1) %pf, align 16
  %rf = call <4 x float> @air.fast_ldexp.v4f32.i32(<4 x float> %vf, i32 %tid)
  %of = getelementptr inbounds <4 x float>, ptr addrspace(1) %out_f, i32 %tid
  store <4 x float> %rf, ptr addrspace(1) %of, align 16

  %ph = getelementptr inbounds <4 x half>, ptr addrspace(1) %in_h, i32 %tid
  %vh = load <4 x half>, ptr addrspace(1) %ph, align 8
  %e16 = trunc i32 %tid to i16
  %rh1 = call <4 x half> @air.fast_ldexp.v4f16.v4i16(<4 x half> %vh, <4 x i16> <i16 1, i16 -2, i16 3, i16 -4>)
  %rh2 = call <4 x half> @air.fast_ldexp.v4f16.i16(<4 x half> %rh1, i16 %e16)
  %oh = getelementptr inbounds <4 x half>, ptr addrspace(1) %out_h, i32 %tid
  store <4 x half> %rh2, ptr addrspace(1) %oh, align 8

  %pb = getelementptr inbounds <4 x bfloat>, ptr addrspace(1) %in_bf, i32 %tid
  %vb = load <4 x bfloat>, ptr addrspace(1) %pb, align 8
  %rb = call <4 x bfloat> @air.fast_ldexp.v4bf16.i16(<4 x bfloat> %vb, i16 %e16)
  %ob = getelementptr inbounds <4 x bfloat>, ptr addrspace(1) %out_bf, i32 %tid
  store <4 x bfloat> %rb, ptr addrspace(1) %ob, align 8
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @ldexp_variants, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1}
!7 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1}
!8 = !{i32 5, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.read_write", !"air.address_space", i32 1}
!9 = !{i32 6, !"air.thread_position_in_grid"}
"#;
    let bc_valid = assemble_ir_to_bitcode(ir_valid);
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let spv = compile_bitcode_to_spirv(&bc_valid, "ldexp_variants", &caps)
        .expect("valid ldexp width/splat variants must compile");
    let info = inspect_spirv(&spv.words);
    // OpSConvert = 114, OpCompositeConstruct = 80, OpExtInst = 12
    assert!(info.opcodes.contains(&114), "narrow ldexp exponent must emit OpSConvert");
    assert!(info.opcodes.contains(&80), "scalar ldexp exponent for vector must splat via OpCompositeConstruct");
    assert!(info.opcodes.contains(&12), "ldexp must emit OpExtInst GLSLstd450Ldexp");

    // Verify Naga SPIR-V frontend + validator accepts every Ldexp instruction's exact types.
    let mut parsed_types: std::collections::HashMap<u32, (u16, Vec<u32>)> = std::collections::HashMap::new();
    let mut val_types: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut pos = 5usize;
    let mut checked_ldexp = 0usize;
    while pos < spv.words.len() {
        let wc = (spv.words[pos] >> 16) as usize;
        let op = (spv.words[pos] & 0xFFFF) as u16;
        let inst = &spv.words[pos..pos + wc];
        match op {
            21..=23 => {
                // OpTypeInt (21), OpTypeFloat (22), OpTypeVector (23)
                parsed_types.insert(inst[1], (op, inst[2..].to_vec()));
            }
            12 => {
                // OpExtInst: [hdr, res_ty, res_id, set, ext_op, args...]
                val_types.insert(inst[2], inst[1]);
                if inst[4] == 53 {
                    // GLSLstd450Ldexp == 53
                    checked_ldexp += 1;
                    let x_ty_id = *val_types.get(&inst[5]).expect("ldexp x type");
                    let e_ty_id = *val_types.get(&inst[6]).expect("ldexp exp type");
                    let (x_op, x_ops) = &parsed_types[&x_ty_id];
                    let (e_op, e_ops) = &parsed_types[&e_ty_id];
                    assert_eq!(*x_op, 23, "ldexp x should be vector");
                    assert_eq!(*e_op, 23, "ldexp exp must be vector matching x");
                    assert_eq!(x_ops[1], e_ops[1], "ldexp exp vector lane count must match x");
                    let (e_elem_op, e_elem_ops) = &parsed_types[&e_ops[0]];
                    assert_eq!(*e_elem_op, 21, "ldexp exp element must be OpTypeInt");
                    assert_eq!(e_elem_ops[0], 32, "ldexp exp element width must be 32-bit");
                }
            }
            _ => {
                if wc >= 3 && matches!(op, 61 | 80 | 114 | 115 | 124 | 126 | 128 | 196 | 197 | 199 | 200 | 202) {
                    val_types.insert(inst[2], inst[1]);
                }
            }
        }
        pos += wc;
    }
    assert_eq!(checked_ldexp, 4, "expected all 4 Ldexp calls (f32, 2x f16, bf16) validated");

    // Mismatched non-scalar exponent vector (<4 x float> with <2 x i32>) must fail cleanly.
    let ir_bad = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

declare <4 x float> @air.fast_ldexp.v4f32.v2i32(<4 x float>, <2 x i32>)

define void @ldexp_bad(ptr addrspace(1) readonly %in_f,
                       ptr addrspace(1) writeonly %out_f,
                       i32 %tid) {
entry:
  %pf = getelementptr inbounds <4 x float>, ptr addrspace(1) %in_f, i32 %tid
  %vf = load <4 x float>, ptr addrspace(1) %pf, align 16
  %rf = call <4 x float> @air.fast_ldexp.v4f32.v2i32(<4 x float> %vf, <2 x i32> <i32 1, i32 2>)
  %of = getelementptr inbounds <4 x float>, ptr addrspace(1) %out_f, i32 %tid
  store <4 x float> %rf, ptr addrspace(1) %of, align 16
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @ldexp_bad, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_position_in_grid"}
"#;
    let bc_bad = assemble_ir_to_bitcode(ir_bad);
    let err = compile_bitcode_to_spirv(&bc_bad, "ldexp_bad", &caps)
        .expect_err("ldexp with mismatched vector lanes must fail");
    assert!(
        err.to_string().contains("lane mismatch"),
        "expected ldexp lane mismatch error, got: {err}"
    );
}

#[test]
fn bool_xor_and_icmp_ne_never_emit_op_logical_not_equal() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

define void @bool_ops_no_lne(ptr addrspace(1) readonly %in_u,
                             ptr addrspace(1) writeonly %out_u,
                             i32 %tid) {
entry:
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %in_u, i32 %tid
  %a = load i32, ptr addrspace(1) %p0, align 4
  %i1 = add i32 %tid, 1
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %in_u, i32 %i1
  %b = load i32, ptr addrspace(1) %p1, align 4
  %ba = icmp ne i32 %a, 0
  %bb = icmp ne i32 %b, 0
  %x1 = xor i1 %ba, %bb
  %x2 = xor i1 %ba, true
  %n1 = icmp ne i1 %x1, %x2

  %pv0 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %in_u, i32 %tid
  %va = load <2 x i32>, ptr addrspace(1) %pv0, align 8
  %pv1 = getelementptr inbounds <2 x i32>, ptr addrspace(1) %in_u, i32 %i1
  %vb = load <2 x i32>, ptr addrspace(1) %pv1, align 8
  %vba = icmp ne <2 x i32> %va, zeroinitializer
  %vbb = icmp ne <2 x i32> %vb, zeroinitializer
  %vx = xor <2 x i1> %vba, %vbb
  %vn = icmp ne <2 x i1> %vx, %vba
  %vn0 = extractelement <2 x i1> %vn, i32 0
  %comb = or i1 %n1, %vn0
  %res = zext i1 %comb to i32
  %po = getelementptr inbounds i32, ptr addrspace(1) %out_u, i32 %tid
  store i32 %res, ptr addrspace(1) %po, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @bool_ops_no_lne, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_position_in_grid"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    for profile in [TargetProfile::VulkanGeneric, TargetProfile::MaliPanvk] {
        let caps = TargetCaps::from_profile(profile);
        let spv = compile_bitcode_to_spirv(&bc, "bool_ops_no_lne", &caps)
            .expect("bool xor and icmp ne must compile cleanly");
        let info = inspect_spirv(&spv.words);
        // OpLogicalNotEqual = 165, OpLogicalNot = 168, OpSelect = 169
        assert!(
            !info.opcodes.contains(&165),
            "{profile:?}: air2-llvm must NEVER emit OpLogicalNotEqual (165)"
        );
        assert!(
            info.opcodes.contains(&168) && info.opcodes.contains(&169),
            "{profile:?}: bool xor/ne should lower via OpLogicalNot + OpSelect"
        );
    }
}

#[test]
fn dynamic_threadgroup_args_emit_canonical_slot_opnames_out_of_order() {
    let ir = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32"

define void @dyn_tg_slots(ptr addrspace(3) %tg1,
                          ptr addrspace(3) %tg0,
                          ptr addrspace(1) writeonly %out,
                          i32 %tid) {
entry:
  %p1 = getelementptr inbounds i32, ptr addrspace(3) %tg1, i32 %tid
  %p0 = getelementptr inbounds i32, ptr addrspace(3) %tg0, i32 %tid
  store i32 %tid, ptr addrspace(3) %p1, align 4
  store i32 7, ptr addrspace(3) %p0, align 4
  %a = load i32, ptr addrspace(3) %p1, align 4
  %b = load i32, ptr addrspace(3) %p0, align 4
  %sum = add i32 %a, %b
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %sum, ptr addrspace(1) %po, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @dyn_tg_slots, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 3}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_index_in_threadgroup"}
"#;
    let bc = assemble_ir_to_bitcode(ir);
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let spv = compile_bitcode_to_spirv(&bc, "dyn_tg_slots", &caps)
        .expect("out-of-order dynamic threadgroup kernel must compile cleanly");
    let _ = inspect_spirv(&spv.words);

    let mut wg_vars = Vec::new();
    let mut names = std::collections::HashMap::new();
    let mut pos = 5usize;
    while pos < spv.words.len() {
        let wc = (spv.words[pos] >> 16) as usize;
        let op = (spv.words[pos] & 0xFFFF) as u16;
        let inst = &spv.words[pos..pos + wc];
        pos += wc;
        if op == 59 && wc >= 4 && inst[3] == 4 {
            wg_vars.push(inst[2]);
        } else if op == 5 && wc >= 3 {
            let mut bytes = Vec::new();
            'outer: for &w in &inst[2..] {
                for shift in [0u32, 8, 16, 24] {
                    let b = ((w >> shift) & 0xFF) as u8;
                    if b == 0 {
                        break 'outer;
                    }
                    bytes.push(b);
                }
            }
            names.insert(inst[1], String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    assert_eq!(wg_vars.len(), 2, "expected 2 Workgroup OpVariables: {wg_vars:?}");
    assert_eq!(
        names.get(&wg_vars[0]).map(String::as_str),
        Some("tg_dyn_slot_1"),
        "first dynamic threadgroup var must be named tg_dyn_slot_1: {names:?}"
    );
    assert_eq!(
        names.get(&wg_vars[1]).map(String::as_str),
        Some("tg_dyn_slot_0"),
        "second dynamic threadgroup var must be named tg_dyn_slot_0: {names:?}"
    );
}

#[test]
fn compile_metallib_rejects_invalid_archive_and_non_compute_entries() {
    const GFX_MLIB: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_graphics_shaders.metallib");
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);

    assert!(matches!(
        compile_metallib_to_spirv(&[], "vec_add", &caps),
        Err(AirError::InvalidInput(_))
    ));
    assert!(matches!(
        compile_metallib_to_spirv(REAL_METALLIB, "vec\0add", &caps),
        Err(AirError::InvalidInput(_))
    ));
    assert!(matches!(
        compile_metallib_to_spirv(&REAL_METALLIB[..16], "vec_add", &caps),
        Err(AirError::Metallib(_))
    ));
    assert!(matches!(
        compile_metallib_to_spirv(REAL_METALLIB, "missing_kernel", &caps),
        Err(AirError::Metallib(_))
    ));
    assert!(matches!(
        compile_metallib_to_spirv(GFX_MLIB, "cube_vertex", &caps),
        Err(AirError::Metallib(_))
    ));
}
