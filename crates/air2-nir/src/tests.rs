// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Unit, real-fixture, and malformed-input fuzz tests for `air2-nir`.

use air2_core::caps::{TargetCaps, TargetProfile};

use crate::format::{crc32_ieee, AIRN_HEADER_BYTES, AIRN_MAGIC, AIRN_SPV_COMPAT_VERSION};
use crate::{compile_metallib_to_airn, validate_airn};

const REAL_APPLE_KERNELS: &[u8] =
    include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");
const REAL_METAL40_SHADERS: &[u8] =
    include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");

#[test]
fn real_apple_kernels_encode_and_verify_as_airn_v1() {
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let kernels = [
        "vec_add",
        "saxpy_fc",
        "matmul_tiled",
        "mandelbrot",
        "math_intrinsics",
        "half_scale_add",
    ];
    for k in kernels {
        let out = compile_metallib_to_airn(REAL_APPLE_KERNELS, k, &caps)
            .unwrap_or_else(|e| panic!("compile_metallib_to_airn failed for {k}: {e}"));
        assert_eq!(out.bytes.len() % 4, 0);
        let w0 = u32::from_le_bytes(out.bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(out.bytes[4..8].try_into().unwrap());
        assert_eq!(w0, AIRN_MAGIC);
        assert_eq!(w1, AIRN_SPV_COMPAT_VERSION);
        let summary = validate_airn(&out.bytes).expect("validate_airn");
        assert_eq!(summary.entry_point, k);
        assert!(summary.total_insts > 0);
    }
    let m40 = compile_metallib_to_airn(REAL_METAL40_SHADERS, "atomics_tg_and_ballot", &caps)
        .expect("compile atomics_tg_and_ballot to AIRN");
    let s40 = validate_airn(&m40.bytes).expect("validate atomics_tg_and_ballot AIRN");
    assert_eq!(s40.entry_point, "atomics_tg_and_ballot");
}

#[test]
fn validate_airn_rejects_corrupted_truncated_and_malformed_blobs() {
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let valid = compile_metallib_to_airn(REAL_APPLE_KERNELS, "vec_add", &caps)
        .expect("encode vec_add")
        .bytes;

    // 1. Every truncation fails cleanly
    for cut in [0, 4, 16, 63, 64, 68, valid.len() - 4, valid.len() - 1] {
        assert!(
            validate_airn(&valid[..cut]).is_err(),
            "truncation at {cut} must fail"
        );
    }

    // 2. Trailing garbage fails
    let mut padded = valid.clone();
    padded.extend_from_slice(&[0, 0, 0, 0]);
    assert!(validate_airn(&padded).is_err());

    // 3. Bit-flip anywhere in payload fails CRC check
    for pos in (AIRN_HEADER_BYTES..valid.len()).step_by(7) {
        let mut mutated = valid.clone();
        mutated[pos] ^= 0x01;
        assert!(validate_airn(&mutated).is_err(), "bit flip at {pos} must fail");
    }

    // 4. Re-signed bad magic, bad version, OOB table counts, corrupted opcode/SSA all fail
    let resign = |buf: &mut [u8]| {
        let crc = crc32_ieee(&buf[AIRN_HEADER_BYTES..]);
        buf[20..24].copy_from_slice(&crc.to_le_bytes());
    };

    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0xFF;
    assert!(validate_airn(&bad_magic).is_err());

    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert!(validate_airn(&bad_ver).is_err());

    let mut huge_types = valid.clone();
    huge_types[48..52].copy_from_slice(&999_999u32.to_le_bytes());
    assert!(validate_airn(&huge_types).is_err());

    // Re-signed payload corruption across 100 deterministic offsets
    for i in 0..100usize {
        let mut m = valid.clone();
        let off = AIRN_HEADER_BYTES + (i * 13) % (m.len() - AIRN_HEADER_BYTES);
        m[off] ^= 0xFF;
        resign(&mut m);
        // Must NEVER panic; malformed structure or OOB indices should error cleanly.
        let _ = validate_airn(&m);
    }
}

#[test]
fn validate_airn_rejects_bad_type_shape_and_cross_branch_ssa_use() {
    use crate::format::{
        AIRN_CONST_SCALAR, AIRN_NO_SSA, AIRN_OP_BINOP, AIRN_OP_CONST, AIRN_OP_ELSE,
        AIRN_OP_IF_BEGIN, AIRN_OP_IF_END, AIRN_OP_RETURN, AIRN_ROOT_BLOCK_VERSION,
        AIRN_STAGE_COMPUTE, AIRN_TY_BOOL, AIRN_TY_UINT, AIRN_TY_VOID, AIRN_VERSION,
    };

    let build_blob = |uint_bits: u8, cross_branch: bool| -> Vec<u8> {
        let mut payload = Vec::new();
        let w = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        // Entry metadata: name "test" (len=4)
        w(&mut payload, 4);
        payload.extend_from_slice(b"test");
        for v in [0u32, 0, 0, 0, 0, 0, 0, 0] {
            w(&mut payload, v);
        }
        // Types: 0=void, 1=bool, 2=uint(uint_bits)
        payload.extend_from_slice(&[AIRN_TY_VOID, 0, 0, 0]);
        for v in [0u32, 0, 0] {
            w(&mut payload, v);
        }
        payload.extend_from_slice(&[AIRN_TY_BOOL, 1, 1, 0]);
        for v in [0u32, 0, 1] {
            w(&mut payload, v);
        }
        payload.extend_from_slice(&[AIRN_TY_UINT, uint_bits, 1, 0]);
        for v in [0u32, 0, 4] {
            w(&mut payload, v);
        }
        w(&mut payload, 0); // num_struct_fields
        // Consts: 0=bool(true), 1=u32(42)
        w(&mut payload, 1);
        w(&mut payload, AIRN_CONST_SCALAR);
        payload.extend_from_slice(&1u64.to_le_bytes());
        payload.extend_from_slice(&0u64.to_le_bytes());
        w(&mut payload, 2);
        w(&mut payload, AIRN_CONST_SCALAR);
        payload.extend_from_slice(&42u64.to_le_bytes());
        payload.extend_from_slice(&0u64.to_le_bytes());
        // Function "test"
        w(&mut payload, 4);
        payload.extend_from_slice(b"test");
        w(&mut payload, 1); // is_entry
        w(&mut payload, 0); // ret_type = void
        w(&mut payload, 0); // num_params
        w(&mut payload, 3); // num_ssa_defs
        w(&mut payload, 0); // num_locals
        let num_insts = if cross_branch { 7 } else { 6 };
        w(&mut payload, num_insts);
        w(&mut payload, 0); // num_phis
        // inst 0: %0 = const(bool true)
        w(&mut payload, u32::from(AIRN_OP_CONST));
        w(&mut payload, 0);
        w(&mut payload, 1);
        w(&mut payload, 1);
        w(&mut payload, 0);
        // inst 1: if (%0)
        w(&mut payload, u32::from(AIRN_OP_IF_BEGIN));
        w(&mut payload, AIRN_NO_SSA);
        w(&mut payload, 0);
        w(&mut payload, 1);
        w(&mut payload, 0);
        // inst 2: %1 = const(u32 42) inside THEN branch
        w(&mut payload, u32::from(AIRN_OP_CONST));
        w(&mut payload, 1);
        w(&mut payload, 2);
        w(&mut payload, 1);
        w(&mut payload, 1);
        // inst 3: else
        w(&mut payload, u32::from(AIRN_OP_ELSE));
        w(&mut payload, AIRN_NO_SSA);
        w(&mut payload, 0);
        w(&mut payload, 0);
        if cross_branch {
            // inst 4: %2 = add %1, %1 inside ELSE branch (NON-DOMINATING!)
            w(&mut payload, u32::from(AIRN_OP_BINOP));
            w(&mut payload, 2);
            w(&mut payload, 2);
            w(&mut payload, 2);
            w(&mut payload, 1);
            w(&mut payload, 1);
        }
        // if_end
        w(&mut payload, u32::from(AIRN_OP_IF_END));
        w(&mut payload, AIRN_NO_SSA);
        w(&mut payload, 0);
        w(&mut payload, 0);
        // return
        w(&mut payload, u32::from(AIRN_OP_RETURN));
        w(&mut payload, AIRN_NO_SSA);
        w(&mut payload, 0);
        w(&mut payload, 0);

        let crc = crc32_ieee(&payload);
        let mut blob = Vec::with_capacity(AIRN_HEADER_BYTES + payload.len());
        for word in [
            AIRN_MAGIC,
            AIRN_SPV_COMPAT_VERSION,
            AIRN_VERSION,
            0,
            payload.len() as u32,
            crc,
            AIRN_ROOT_BLOCK_VERSION,
            AIRN_STAGE_COMPUTE,
            1,
            1,
            1,
            0,
            3,
            2,
            0,
            1,
        ] {
            w(&mut blob, word);
        }
        blob.extend_from_slice(&payload);
        blob
    };

    assert!(validate_airn(&build_blob(32, false)).is_ok());
    assert!(
        validate_airn(&build_blob(7, false)).is_err(),
        "invalid uint bit_size=7 must be rejected"
    );
    assert!(
        validate_airn(&build_blob(32, true)).is_err(),
        "cross-branch SSA use from THEN inside ELSE must be rejected"
    );
}

#[test]
fn emit_airn_rejects_flat_pointer_and_preserves_global_offset() {
    use air2_core::graphics_ir::ShaderStageKind;
    use air2_lower::{
        AirLowerOptions, LirAtomicSem, LirBlock, LirConst, LirFunc, LirGlobal, LirInst, LirProgram,
        LirPtr, LirType, LirValId, PointerModel, PtrAccess, PtrRoot, PtrSpace, RootId,
    };
    use std::collections::BTreeMap;

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::default();
    let mut flat_prog = LirProgram {
        entry_point: "flat_k".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [1, 1, 1],
        bindings: Vec::new(),
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: Default::default(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
        funcs: vec![LirFunc {
            name: "flat_k".to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params: Vec::new(),
            ret_ty: LirType::Void,
            consts: BTreeMap::new(),
            workgroup_size: [1, 1, 1],
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Load {
                        result: LirValId(1),
                        ty: LirType::Int {
                            bits: 32,
                            signed: false,
                        },
                        ptr: LirPtr {
                            val: LirValId(99),
                            space: PtrSpace::Device,
                            root: PtrRoot::Flat,
                            access: PtrAccess::ReadOnly,
                            align_mul: 4,
                            align_off: 0,
                            const_offset: None,
                        },
                        align: 4,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Return { val: None },
                ],
            }],
        }],
    };
    assert!(
        crate::emit_airn(&flat_prog, &caps, &opts).is_err(),
        "PtrRoot::Flat must fail closed in emit_airn"
    );

    // Replace with global pointer carrying a non-zero const_offset (must emit GEP and validate).
    flat_prog.globals.push(LirGlobal {
        root: RootId(0),
        value: LirValId(10),
        name: "g_shared".to_string(),
        space: PtrSpace::Workgroup,
        ty: LirType::Array {
            elem: std::sync::Arc::new(LirType::Int {
                bits: 32,
                signed: false,
            }),
            len: 8,
        },
        byte_size: 32,
        align: 4,
        atomic: false,
        init: Some(LirConst::Null),
    });
    flat_prog.funcs[0].blocks[0].insts[0] = LirInst::Load {
        result: LirValId(1),
        ty: LirType::Int {
            bits: 32,
            signed: false,
        },
        ptr: LirPtr {
            val: LirValId(99),
            space: PtrSpace::Workgroup,
            root: PtrRoot::Global(RootId(0)),
            access: PtrAccess::ReadWrite,
            align_mul: 4,
            align_off: 0,
            const_offset: Some(8),
        },
        align: 4,
        atomic: false,
        atomic_sem: LirAtomicSem::RELAXED,
    };
    let out = crate::emit_airn(&flat_prog, &caps, &opts).expect("global offset should emit");
    validate_airn(&out.bytes).expect("global offset AIRN blob must validate");
}

#[test]
fn airn_specializes_function_constants_from_options() {
    use air2_core::air_ir::FunctionConstantValue;
    use air2_lower::{AirLowerOptions, PointerModel};
    use std::collections::BTreeMap;

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let mut fc_false = BTreeMap::new();
    fc_false.insert(0u32, FunctionConstantValue::Bool(false));
    let opts_false = AirLowerOptions {
        function_constants: fc_false,
        ..AirLowerOptions::from_caps(&caps, PointerModel::Physical64)
    };
    let mut fc_true = BTreeMap::new();
    fc_true.insert(0u32, FunctionConstantValue::Bool(true));
    let opts_true = AirLowerOptions {
        function_constants: fc_true,
        ..AirLowerOptions::from_caps(&caps, PointerModel::Physical64)
    };

    let out_false = crate::compile_metallib_to_airn_with_options(
        REAL_APPLE_KERNELS,
        "saxpy_fc",
        &caps,
        &opts_false,
    )
    .expect("emit false");
    let out_true = crate::compile_metallib_to_airn_with_options(
        REAL_APPLE_KERNELS,
        "saxpy_fc",
        &caps,
        &opts_true,
    )
    .expect("emit true");
    assert_ne!(
        out_false.bytes, out_true.bytes,
        "distinct --fc specializations must produce distinct AIRN blobs"
    );
    validate_airn(&out_false.bytes).expect("validate specialized false");
    validate_airn(&out_true.bytes).expect("validate specialized true");

    // Verify typed function-constant conversions for F16, BF16, F32, and signed ints.
    assert_eq!(
        air2_lower::func_const_to_lir_const(&FunctionConstantValue::F32(0.5), &air2_lower::LirType::F16),
        air2_lower::LirConst::F16(0x3800)
    );
    assert_eq!(
        air2_lower::func_const_to_lir_const(&FunctionConstantValue::I32(-1), &air2_lower::LirType::F32),
        air2_lower::LirConst::F32(-1.0)
    );
    assert_eq!(
        air2_lower::func_const_to_lir_const(&FunctionConstantValue::I32(-1), &air2_lower::LirType::F16),
        air2_lower::LirConst::F16(0xBC00)
    );
    assert_eq!(air2_lower::f32_to_bf16_bits(f32::from_bits(0x3F80_C000)), 0x3F81);
    assert_eq!(
        air2_lower::func_const_to_lir_const(
            &FunctionConstantValue::I32(16_842_753),
            &air2_lower::LirType::BF16
        ),
        air2_lower::LirConst::BF16(0x4B81)
    );
}

#[test]
fn airn_subgroup_flag_tracks_actual_shader_usage() {
    use crate::format::AIRN_FLAG_HAS_SUBGROUPS;

    const METAL40_MLIB: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    assert_ne!(caps.subgroup_ops, 0);

    // Non-subgroup kernel must NOT set AIRN_FLAG_HAS_SUBGROUPS even when caps.subgroup_ops != 0.
    let plain = compile_metallib_to_airn(REAL_APPLE_KERNELS, "vec_add", &caps).expect("vec_add");
    let plain_flags = u32::from_le_bytes(plain.bytes[12..16].try_into().unwrap());
    assert_eq!(
        plain_flags & AIRN_FLAG_HAS_SUBGROUPS,
        0,
        "vec_add does not use subgroups and must not set AIRN_FLAG_HAS_SUBGROUPS"
    );

    // Subgroup-using kernel MUST set AIRN_FLAG_HAS_SUBGROUPS.
    let sg = compile_metallib_to_airn(METAL40_MLIB, "atomics_tg_and_ballot", &caps)
        .expect("atomics_tg_and_ballot");
    let sg_flags = u32::from_le_bytes(sg.bytes[12..16].try_into().unwrap());
    assert_ne!(
        sg_flags & AIRN_FLAG_HAS_SUBGROUPS,
        0,
        "atomics_tg_and_ballot uses subgroup ballot and must set AIRN_FLAG_HAS_SUBGROUPS"
    );
}

#[test]
fn airn_rejects_dynamic_size_alloca_fail_closed() {
    use air2_core::air_ir::AirBuiltin;
    use air2_core::error::AirError;
    use air2_lower::{
        AirLowerOptions, LirBlock, LirFunc, LirInst, LirParam, LirParamKind, LirProgram, LirType,
        LirValId, LocalId, PointerModel,
    };
    use std::collections::BTreeMap;

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let prog = LirProgram {
        entry_point: "dyn_alloca_airn".to_string(),
        stage: air2_core::graphics_ir::ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [1, 1, 1],
        bindings: Vec::new(),
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: air2_lower::LirGraphicsMeta::default(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 0,
        uses_subgroups: false,
        shader_flags: 0,
        funcs: vec![LirFunc {
            name: "dyn_alloca_airn".to_string(),
            is_entry: true,
            stage: Some(air2_core::graphics_ir::ShaderStageKind::Compute),
            workgroup_size: [1, 1, 1],
            ret_ty: LirType::Void,
            params: vec![LirParam {
                value: LirValId(1),
                ty: u32_ty.clone(),
                kind: LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex),
            }],
            consts: BTreeMap::new(),
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Alloca {
                        result: LirValId(2),
                        local: LocalId(0),
                        elem_ty: u32_ty,
                        count: LirValId(1),
                    },
                    LirInst::Return { val: None },
                ],
            }],
        }],
    };
    let err = crate::emit_airn(&prog, &caps, &opts)
        .expect_err("AIRN backend must reject runtime-sized alloca fail-closed");
    assert!(
        matches!(err, AirError::Unsupported(_)),
        "expected AirError::Unsupported, got {err:?}"
    );
}
