// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Unit and real-Apple-fixture tests for `air2-spirv` direct PhysicalStorageBuffer64 emitter.

use std::collections::BTreeMap;

use air2_core::air_ir::{AirBuiltin, AtomicRmwOp};
use air2_core::caps::{TargetCaps, TargetProfile};
use air2_core::graphics_ir::ShaderStageKind;
use air2_lower::{
    AirLowerOptions, LirBarrierFlags, LirBarrierScope, LirBinOp, LirBinding, LirBlock, LirCmpPred,
    LirConst, LirFunc, LirInst, LirMathOp, LirParam, LirParamKind, LirProgram, LirPtr,
    LirSubgroupKind, LirSubgroupScope, LirTgSlot, LirType, LirValId, PointerModel, PtrAccess,
    PtrRoot, PtrSpace, RootId, StorageElemKind,
};

use crate::spv::{
    CAP_STORAGE_BUFFER_8BIT, OP_ATOMIC_COMPARE_EXCHANGE, OP_CAPABILITY, OP_CONTROL_BARRIER,
    OP_GROUP_NON_UNIFORM_F_ADD,
};
use crate::validator::{try_run_spirv_val, validate_spirv_bda};
use crate::{compile_metallib_to_spirv_bda, emit_spirv_bda};

const REAL_APPLE_KERNELS: &[u8] =
    include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib");
const REAL_METAL40_SHADERS: &[u8] =
    include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");

fn check_spv_valid(words: &[u32], label: &str) {
    validate_spirv_bda(words)
        .unwrap_or_else(|e| panic!("structural SPIR-V validation failed for {label}: {e}"));
    match try_run_spirv_val(words) {
        Ok(Some(())) | Ok(None) => {}
        Err(e) => panic!("spirv-val --target-env vulkan1.3 failed for {label}: {e}"),
    }
}

fn contains_opcode(words: &[u32], target_op: u16) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == target_op {
            return true;
        }
        i += wc.max(1);
    }
    false
}

fn contains_capability(words: &[u32], target_cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_CAPABILITY && wc >= 2 && words[i + 1] == target_cap {
            return true;
        }
        i += wc.max(1);
    }
    false
}

#[test]
fn real_apple_kernels_compile_and_validate_under_spirv_bda() {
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
        let out = compile_metallib_to_spirv_bda(REAL_APPLE_KERNELS, k, &caps)
            .unwrap_or_else(|e| panic!("compile_metallib_to_spirv_bda failed for {k}: {e}"));
        assert_eq!(out.entry_point, k);
        assert!(out.words.len() > 20, "kernel {k} produced tiny SPIR-V");
        check_spv_valid(&out.words, k);
    }
    let m40 = compile_metallib_to_spirv_bda(REAL_METAL40_SHADERS, "atomics_tg_and_ballot", &caps)
        .expect("compile atomics_tg_and_ballot under SPIR-V BDA");
    check_spv_valid(&m40.words, "atomics_tg_and_ballot");

    // Targets without shaderInt64 must fail closed for PhysicalStorageBuffer64.
    let mut no_i64 = caps;
    no_i64.has_int64 = false;
    assert!(
        compile_metallib_to_spirv_bda(REAL_APPLE_KERNELS, "vec_add", &no_i64).is_err(),
        "SPIR-V BDA must fail closed when !has_int64"
    );
}

#[test]
fn subword_store_uses_cas_fallback_when_no_8bit_storage() {
    let u8_ty = LirType::Int {
        bits: 8,
        signed: false,
    };
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let ptr_ty = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(10),
        (
            u8_ty.clone(),
            LirConst::Int {
                bits: 8,
                value: 0xAB,
            },
        ),
    );
    let prog = LirProgram {
        entry_point: "subword_byte_store".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [64, 1, 1],
        bindings: vec![LirBinding {
            root: RootId(0),
            group: 0,
            binding: 0,
            space: PtrSpace::Device,
            read_only: false,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        funcs: vec![LirFunc {
            name: "subword_byte_store".to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params: vec![
                LirParam {
                    value: LirValId(1),
                    ty: ptr_ty,
                    kind: LirParamKind::Binding(RootId(0)),
                },
                LirParam {
                    value: LirValId(2),
                    ty: u32_ty,
                    kind: LirParamKind::Builtin(AirBuiltin::GlobalInvocationId),
                },
            ],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Gep {
                        result: LirValId(3),
                        base: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 1,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        source_elem_ty: u8_ty.clone(),
                        source_elem_size: 1,
                        indices: vec![LirValId(2)],
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(3),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: None,
                            align_mul: 1,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(10),
                        align: 1,
                        atomic: false,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    // With has_storage_8bit = false -> must emit 32-bit CAS fallback and zero StorageBuffer8BitAccess.
    let mut no8 = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    no8.has_storage_8bit = false;
    no8.has_int8 = false;
    let opts_no8 = AirLowerOptions::from_caps(&no8, PointerModel::Physical64);
    let out_no8 = emit_spirv_bda(&prog, &no8, &opts_no8).expect("emit no8");
    check_spv_valid(&out_no8.words, "subword_no8");
    assert!(
        contains_opcode(&out_no8.words, OP_ATOMIC_COMPARE_EXCHANGE),
        "expected 32-bit CAS RMW fallback when !has_storage_8bit"
    );
    assert!(
        !contains_capability(&out_no8.words, CAP_STORAGE_BUFFER_8BIT),
        "must not emit StorageBuffer8BitAccess when !has_storage_8bit"
    );

    // With has_storage_8bit = true -> direct 8-bit PhysicalStorageBuffer store.
    let yes8 = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts_yes8 = AirLowerOptions::from_caps(&yes8, PointerModel::Physical64);
    let out_yes8 = emit_spirv_bda(&prog, &yes8, &opts_yes8).expect("emit yes8");
    check_spv_valid(&out_yes8.words, "subword_yes8");
    assert!(contains_capability(&out_yes8.words, CAP_STORAGE_BUFFER_8BIT));
}

#[test]
fn ptr_select_dyn_tg_barrier_subgroup_and_atomics_validate() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let f32_ty = LirType::F32;
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let wg_ptr = LirType::Ptr {
        space: PtrSpace::Workgroup,
    };
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(50),
        (
            u32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: 1,
            },
        ),
    );
    consts.insert(
        LirValId(51),
        (
            u32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: 0,
            },
        ),
    );
    let prog = LirProgram {
        entry_point: "ptr_sel_tg_sg".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [64, 1, 1],
        bindings: vec![
            LirBinding {
                root: RootId(0),
                group: 0,
                binding: 0,
                space: PtrSpace::Device,
                read_only: true,
                atomic: false,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
            },
            LirBinding {
                root: RootId(1),
                group: 0,
                binding: 1,
                space: PtrSpace::Device,
                read_only: false,
                atomic: true,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
            },
        ],
        tg_slots: vec![LirTgSlot {
            slot: 0,
            elem_size: 4,
            elem_align: 4,
            alloc_bytes: 1024,
            atomic: false,
        }],
        stage_outputs: Vec::new(),
        globals: Vec::new(),
        select_roots: vec![vec![RootId(0), RootId(1)]],
        immediate_slot: None,
        function_constants: Vec::new(),
        funcs: vec![LirFunc {
            name: "ptr_sel_tg_sg".to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params: vec![
                LirParam {
                    value: LirValId(1),
                    ty: dev_ptr.clone(),
                    kind: LirParamKind::Binding(RootId(0)),
                },
                LirParam {
                    value: LirValId(2),
                    ty: dev_ptr.clone(),
                    kind: LirParamKind::Binding(RootId(1)),
                },
                LirParam {
                    value: LirValId(3),
                    ty: wg_ptr,
                    kind: LirParamKind::TgSlot {
                        slot: 0,
                        root: RootId(2),
                    },
                },
                LirParam {
                    value: LirValId(4),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex),
                },
            ],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Cmp {
                        result: LirValId(10),
                        pred: LirCmpPred::IEq,
                        lhs: LirValId(4),
                        rhs: LirValId(51),
                    },
                    LirInst::Select {
                        result: LirValId(11),
                        ty: dev_ptr,
                        cond: LirValId(10),
                        true_val: LirValId(1),
                        false_val: LirValId(2),
                    },
                    LirInst::Load {
                        result: LirValId(12),
                        ty: f32_ty.clone(),
                        ptr: LirPtr {
                            val: LirValId(11),
                            space: PtrSpace::Device,
                            root: PtrRoot::Select(0),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadOnly,
                        },
                        align: 4,
                        atomic: false,
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(13)),
                        ty: f32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::ReduceAdd,
                        args: vec![LirValId(12)],
                    },
                    LirInst::MathOp {
                        result: LirValId(14),
                        ty: f32_ty.clone(),
                        op: LirMathOp::SinPi,
                        args: vec![LirValId(13)],
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(3),
                            space: PtrSpace::Workgroup,
                            root: PtrRoot::Arg(RootId(2)),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(14),
                        align: 4,
                        atomic: false,
                    },
                    LirInst::Barrier {
                        scope: LirBarrierScope::Workgroup,
                        flags: LirBarrierFlags::Const(2),
                    },
                    LirInst::AtomicRmw {
                        result: LirValId(15),
                        ty: u32_ty.clone(),
                        op: AtomicRmwOp::Add,
                        ptr: LirPtr {
                            val: LirValId(2),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(1)),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::Atomic,
                        },
                        val: LirValId(50),
                    },
                    LirInst::BinOp {
                        result: LirValId(16),
                        ty: u32_ty,
                        op: LirBinOp::Add,
                        lhs: LirValId(15),
                        rhs: LirValId(4),
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit complex");
    check_spv_valid(&out.words, "ptr_sel_tg_sg");
    assert!(contains_opcode(&out.words, OP_CONTROL_BARRIER));
    assert!(contains_opcode(&out.words, OP_GROUP_NON_UNIFORM_F_ADD));
}

#[test]
fn spirv_bda_handles_64bit_switch_bitops_workgroup_size_struct_select_quad_and_flat_reject() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let u64_ty = LirType::Int {
        bits: 64,
        signed: false,
    };
    let f32_ty = LirType::F32;
    let st_ty = LirType::Struct {
        fields: std::sync::Arc::from([u32_ty.clone(), f32_ty.clone()]),
        packed: false,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(90),
        (
            u32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: 1,
            },
        ),
    );
    consts.insert(LirValId(91), (st_ty.clone(), LirConst::Null));
    consts.insert(LirValId(92), (f32_ty.clone(), LirConst::F32(2.5)));

    let prog = LirProgram {
        entry_point: "edge_cases_kernel".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [64, 1, 1],
        bindings: vec![LirBinding {
            root: RootId(0),
            group: 0,
            binding: 0,
            space: PtrSpace::Device,
            read_only: false,
            atomic: true,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        funcs: vec![LirFunc {
            name: "edge_cases_kernel".to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params: vec![
                LirParam {
                    value: LirValId(1),
                    ty: dev_ptr,
                    kind: LirParamKind::Binding(RootId(0)),
                },
                LirParam {
                    value: LirValId(2),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::WorkgroupSize),
                },
            ],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Cast {
                        result: LirValId(10),
                        ty: u64_ty.clone(),
                        op: air2_lower::LirCastOp::ZExt,
                        operand: LirValId(2),
                    },
                    LirInst::MathOp {
                        result: LirValId(11),
                        ty: u64_ty.clone(),
                        op: LirMathOp::Clz,
                        args: vec![LirValId(10)],
                    },
                    LirInst::MathOp {
                        result: LirValId(12),
                        ty: u64_ty.clone(),
                        op: LirMathOp::PopCount,
                        args: vec![LirValId(11)],
                    },
                    LirInst::InsertValue {
                        result: LirValId(13),
                        ty: st_ty.clone(),
                        agg: LirValId(91),
                        elem: LirValId(92),
                        indices: vec![1],
                    },
                    LirInst::Cmp {
                        result: LirValId(14),
                        pred: LirCmpPred::IEq,
                        lhs: LirValId(2),
                        rhs: LirValId(90),
                    },
                    LirInst::Select {
                        result: LirValId(15),
                        ty: st_ty,
                        cond: LirValId(14),
                        true_val: LirValId(13),
                        false_val: LirValId(91),
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(16)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Quad,
                        kind: LirSubgroupKind::ReduceAdd,
                        args: vec![LirValId(2)],
                    },
                    LirInst::Switch {
                        cond: LirValId(12),
                        cases: vec![(
                            vec![1, 0x1_0000_0001],
                            vec![LirBlock {
                                id: 1,
                                insts: vec![LirInst::Store {
                                    ptr: LirPtr {
                                        val: LirValId(1),
                                        space: PtrSpace::Device,
                                        root: PtrRoot::Arg(RootId(0)),
                                        const_offset: Some(0),
                                        align_mul: 4,
                                        align_off: 0,
                                        access: PtrAccess::Atomic,
                                    },
                                    val: LirValId(16),
                                    align: 4,
                                    atomic: true,
                                }],
                            }],
                        )],
                        default_blocks: Vec::new(),
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit edge_cases_kernel");
    check_spv_valid(&out.words, "edge_cases_kernel");

    // Flat pointer without Root Block provenance must fail closed.
    let mut bad_prog = prog.clone();
    bad_prog.funcs[0].blocks[0].insts.insert(
        0,
        LirInst::Load {
            result: LirValId(99),
            ty: u32_ty,
            ptr: LirPtr {
                val: LirValId(98),
                space: PtrSpace::Device,
                root: PtrRoot::Flat,
                const_offset: None,
                align_mul: 4,
                align_off: 0,
                access: PtrAccess::ReadOnly,
            },
            align: 4,
            atomic: false,
        },
    );
    assert!(emit_spirv_bda(&bad_prog, &caps, &opts).is_err());
}

#[test]
fn spirv_bda_handles_bool_fc_pingpong_phi_i33_const_and_bf16_bitcast() {
    use air2_core::air_ir::FunctionConstantValue;
    use air2_lower::{
        AirLowerOptions, LirBinding, LirBlock, LirCastOp, LirCmpPred, LirConst, LirFunc, LirGlobal,
        LirInst, LirParam, LirParamKind, LirProgram, LirPtr, LirType, LirValId, PointerModel,
        PtrAccess, PtrRoot, PtrSpace, RootId, StorageElemKind,
    };
    use std::collections::BTreeMap;

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);

    // 1. Bool function constant read as i8 on real Apple saxpy_fc fixture.
    for flag in [false, true] {
        let mut fcs = BTreeMap::new();
        fcs.insert(0u32, FunctionConstantValue::Bool(flag));
        let opts = AirLowerOptions {
            function_constants: fcs,
            ..AirLowerOptions::from_caps(&caps, PointerModel::Physical64)
        };
        let out = crate::compile_metallib_to_spirv_bda_with_options(
            REAL_APPLE_KERNELS,
            "saxpy_fc",
            &caps,
            &opts,
        )
        .expect("emit saxpy_fc");
        check_spv_valid(&out.words, "saxpy_fc_bool_fc");
    }

    // 2. Ping-pong static WG PHI swap in loop + i33 constant + bf16 bitcast & store.
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let u16_ty = LirType::Int {
        bits: 16,
        signed: false,
    };
    let i33_ty = LirType::Int {
        bits: 33,
        signed: false,
    };
    let wg_ptr = LirType::Ptr {
        space: PtrSpace::Workgroup,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(100),
        (
            i33_ty.clone(),
            LirConst::Int {
                bits: 33,
                value: 0x1_0000_0005,
            },
        ),
    );
    consts.insert(
        LirValId(101),
        (
            u16_ty.clone(),
            LirConst::Int {
                bits: 16,
                value: 0x3F80,
            },
        ),
    );
    consts.insert(
        LirValId(102),
        (
            u32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: 0,
            },
        ),
    );
    let synth = LirProgram {
        entry_point: "pingpong_i33_bf16".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [1, 1, 1],
        bindings: vec![LirBinding {
            root: RootId(0),
            group: 0,
            binding: 0,
            space: PtrSpace::Device,
            read_only: false,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        globals: vec![
            LirGlobal {
                root: RootId(1),
                value: LirValId(2),
                name: "wg_a".to_string(),
                space: PtrSpace::Workgroup,
                ty: LirType::Array {
                    elem: std::sync::Arc::new(u32_ty.clone()),
                    len: 4,
                },
                byte_size: 16,
                align: 4,
                atomic: false,
                init: Some(LirConst::Null),
            },
            LirGlobal {
                root: RootId(2),
                value: LirValId(3),
                name: "wg_b".to_string(),
                space: PtrSpace::Workgroup,
                ty: LirType::Array {
                    elem: std::sync::Arc::new(u32_ty.clone()),
                    len: 4,
                },
                byte_size: 16,
                align: 4,
                atomic: false,
                init: Some(LirConst::Null),
            },
        ],
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        funcs: vec![LirFunc {
            name: "pingpong_i33_bf16".to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params: vec![LirParam {
                value: LirValId(1),
                ty: dev_ptr.clone(),
                kind: LirParamKind::Binding(RootId(0)),
            }],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::PhiCopy {
                        dst: LirValId(10),
                        src: LirValId(2),
                    },
                    LirInst::PhiCopy {
                        dst: LirValId(11),
                        src: LirValId(3),
                    },
                    LirInst::Loop {
                        header: 1,
                        body: vec![LirBlock {
                            id: 1,
                            insts: vec![
                                LirInst::Phi {
                                    result: LirValId(10),
                                    ty: wg_ptr.clone(),
                                    incoming: vec![],
                                },
                                LirInst::Phi {
                                    result: LirValId(11),
                                    ty: wg_ptr.clone(),
                                    incoming: vec![],
                                },
                                LirInst::Load {
                                    result: LirValId(12),
                                    ty: u32_ty.clone(),
                                    ptr: LirPtr {
                                        val: LirValId(10),
                                        space: PtrSpace::Workgroup,
                                        root: PtrRoot::Global(RootId(1)),
                                        const_offset: None,
                                        align_mul: 4,
                                        align_off: 0,
                                        access: PtrAccess::ReadWrite,
                                    },
                                    align: 4,
                                    atomic: false,
                                },
                                LirInst::PhiCopy {
                                    dst: LirValId(10),
                                    src: LirValId(11),
                                },
                                LirInst::PhiCopy {
                                    dst: LirValId(11),
                                    src: LirValId(10),
                                },
                                LirInst::Cmp {
                                    result: LirValId(13),
                                    pred: LirCmpPred::IEq,
                                    lhs: LirValId(12),
                                    rhs: LirValId(102),
                                },
                                LirInst::If {
                                    cond: LirValId(13),
                                    then_blocks: vec![LirBlock {
                                        id: 2,
                                        insts: vec![LirInst::Break],
                                    }],
                                    else_blocks: Vec::new(),
                                },
                            ],
                        }],
                    },
                    LirInst::Cast {
                        result: LirValId(20),
                        ty: LirType::BF16,
                        op: LirCastOp::BitCast,
                        operand: LirValId(101),
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 2,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(20),
                        align: 2,
                        atomic: false,
                    },
                    LirInst::Cast {
                        result: LirValId(21),
                        ty: u16_ty,
                        op: LirCastOp::BitCast,
                        operand: LirValId(20),
                    },
                    LirInst::Cast {
                        result: LirValId(22),
                        ty: u32_ty.clone(),
                        op: LirCastOp::Trunc,
                        operand: LirValId(100),
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(4),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(22),
                        align: 4,
                        atomic: false,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [1, 1, 1],
        }],
    };
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&synth, &caps, &opts).expect("emit synth");
    check_spv_valid(&out.words, "pingpong_i33_bf16");
}
