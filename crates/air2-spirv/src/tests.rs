// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Unit and real-Apple-fixture tests for `air2-spirv` direct PhysicalStorageBuffer64 emitter.

use std::collections::BTreeMap;

use air2_core::air_ir::{AirBuiltin, AtomicRmwOp};
use air2_core::caps::{TargetCaps, TargetProfile};
use air2_core::graphics_ir::ShaderStageKind;
use air2_lower::{
    AirLowerOptions, LirAtomicOrder, LirAtomicSem, LirBarrierFlags, LirBarrierScope, LirBinOp, LirBinding, LirBlock, LirCmpPred,
    LirConst, LirFunc, LirInst, LirMathOp, LirParam, LirParamKind, LirProgram, LirPtr,
    LirSubgroupKind, LirSubgroupScope, LirTgSlot, LirType, LirValId, PointerModel, PtrAccess,
    PtrRoot, PtrSpace, PushSsboKind, RootId, StorageElemKind,
};

use crate::spv::{
    CAP_STORAGE_BUFFER_8BIT, OP_ATOMIC_AND, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_OR,
    OP_CAPABILITY, OP_CONTROL_BARRIER, OP_GROUP_NON_UNIFORM_F_ADD,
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
fn subword_store_uses_atomic_and_or_fallback_when_no_8bit_storage() {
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
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        }],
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
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    // With has_storage_8bit = false -> must emit 32-bit atomic AND/OR RMW fallback and zero StorageBuffer8BitAccess.
    let mut no8 = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    no8.has_storage_8bit = false;
    no8.has_int8 = false;
    let opts_no8 = AirLowerOptions::from_caps(&no8, PointerModel::Physical64);
    let out_no8 = emit_spirv_bda(&prog, &no8, &opts_no8).expect("emit no8");
    check_spv_valid(&out_no8.words, "subword_no8");
    assert!(
        contains_opcode(&out_no8.words, OP_ATOMIC_AND)
            && contains_opcode(&out_no8.words, OP_ATOMIC_OR),
        "expected 32-bit atomic AND/OR RMW fallback when !has_storage_8bit"
    );
    assert!(
        !contains_opcode(&out_no8.words, OP_ATOMIC_COMPARE_EXCHANGE),
        "must not emit OpAtomicCompareExchange CAS loop for sub-word store fallback"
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
    assert!(contains_capability(
        &out_yes8.words,
        CAP_STORAGE_BUFFER_8BIT
    ));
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
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(51),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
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
                push_ssbo_eligible: false,
                push_ssbo_kind: PushSsboKind::U32,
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
                push_ssbo_eligible: false,
                push_ssbo_kind: PushSsboKind::U32,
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
        graphics: Default::default(),
        globals: Vec::new(),
        select_roots: vec![vec![RootId(0), RootId(1)]],
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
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
                        atomic_sem: LirAtomicSem::RELAXED,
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
                        atomic_sem: LirAtomicSem::RELAXED,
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
                        sem: LirAtomicSem::RELAXED,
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
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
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
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        }],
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
                                    atomic_sem: LirAtomicSem::RELAXED,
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
            atomic_sem: LirAtomicSem::RELAXED,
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
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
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
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: Default::default(),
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
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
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
                                    atomic_sem: LirAtomicSem::RELAXED,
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
                        atomic_sem: LirAtomicSem::RELAXED,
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
                        atomic_sem: LirAtomicSem::RELAXED,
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

#[test]
fn push_ssbo_fast_path_and_128bit_root_block_validate_on_real_kernels() {
    use crate::spv::{MEM_ACCESS_ALIGNED, OP_CONVERT_U_TO_PTR, OP_LOAD};

    let mut caps_push = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_push.has_robust_buffer_access2 = true;

    let caps_bda = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    assert!(!caps_bda.has_robust_buffer_access2);

    let archive = air2_core::MetallibArchive::parse(REAL_APPLE_KERNELS).expect("parse metallib");
    for mf in &archive.functions {
        // 1. With has_robust_buffer_access2 = true -> Set 0 Push-SSBO fast path.
        let out_push = compile_metallib_to_spirv_bda(REAL_APPLE_KERNELS, mf.name, &caps_push)
            .unwrap_or_else(|e| panic!("push_ssbo compile {} failed: {e}", mf.name));
        check_spv_valid(&out_push.words, &format!("{}_push_ssbo", mf.name));
        assert_eq!(
            out_push.push_ssbo_mask, out_push.binding_mask,
            "expected all direct buffers in {} to use Set 0 Push-SSBO",
            mf.name
        );
        assert!(
            !contains_opcode(&out_push.words, OP_CONVERT_U_TO_PTR),
            "pure Push-SSBO kernel {} should emit zero OpConvertUToPtr BDA casts",
            mf.name
        );

        // 2. With has_robust_buffer_access2 = false -> pure checked BDA with 128-bit Aligned 16 Root Block load.
        let out_bda = compile_metallib_to_spirv_bda(REAL_APPLE_KERNELS, mf.name, &caps_bda)
            .unwrap_or_else(|e| panic!("bda compile {} failed: {e}", mf.name));
        check_spv_valid(&out_bda.words, &format!("{}_bda128", mf.name));
        assert_eq!(out_bda.push_ssbo_mask, 0);
        // Verify at least one OpLoad with Aligned 16 (128-bit uvec4 Root Block descriptor fetch).
        let mut saw_aligned16 = false;
        let mut idx = 5usize;
        while idx < out_bda.words.len() {
            let hdr = out_bda.words[idx];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            if op == OP_LOAD
                && wc >= 6
                && (out_bda.words[idx + 4] & MEM_ACCESS_ALIGNED) != 0
                && out_bda.words[idx + 5] == 16
            {
                saw_aligned16 = true;
                break;
            }
            idx += wc;
        }
        assert!(
            saw_aligned16,
            "expected 128-bit Aligned 16 Root Block load in {}",
            mf.name
        );
    }
}

#[test]
fn validator_handles_12500_blocks_in_linear_memory_and_catches_dominance_bug() {
    use crate::spv::{
        push_inst, SpvBuilder, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_FUNCTION, OP_FUNCTION_END,
        OP_I_ADD, OP_LABEL, OP_RETURN, OP_SELECTION_MERGE,
    };

    const NUM_DIAMONDS: usize = 4200; // 4200 * 3 + 1 = 12,601 basic blocks

    let build_large_cfg = |inject_dom_violation: bool| -> Vec<u32> {
        let mut b = SpvBuilder::new("large_cfg");
        let ty_void = b.ty_void();
        let ty_u32 = b.ty_u32();
        let fn_ty = b.ty_func(ty_void, &[]);
        let fn_id = b.alloc_id();
        b.set_entry_func(fn_id);
        let c_true = b.const_bool(true);
        let c1 = b.const_u32(1);

        let mut fn_words = Vec::with_capacity(NUM_DIAMONDS * 24);
        push_inst(&mut fn_words, OP_FUNCTION, &[ty_void, fn_id, 0, fn_ty]);
        let entry_lbl = b.alloc_id();
        push_inst(&mut fn_words, OP_LABEL, &[entry_lbl]);
        let root_val = b.alloc_id();
        push_inst(&mut fn_words, OP_I_ADD, &[ty_u32, root_val, c1, c1]);

        let mut last_then_val = root_val;
        for _ in 0..NUM_DIAMONDS {
            let lbl_then = b.alloc_id();
            let lbl_else = b.alloc_id();
            let lbl_merge = b.alloc_id();
            push_inst(&mut fn_words, OP_SELECTION_MERGE, &[lbl_merge, 0]);
            push_inst(
                &mut fn_words,
                OP_BRANCH_CONDITIONAL,
                &[c_true, lbl_then, lbl_else],
            );

            push_inst(&mut fn_words, OP_LABEL, &[lbl_then]);
            last_then_val = b.alloc_id();
            push_inst(
                &mut fn_words,
                OP_I_ADD,
                &[ty_u32, last_then_val, root_val, c1],
            );
            push_inst(&mut fn_words, OP_BRANCH, &[lbl_merge]);

            push_inst(&mut fn_words, OP_LABEL, &[lbl_else]);
            push_inst(&mut fn_words, OP_BRANCH, &[lbl_merge]);

            push_inst(&mut fn_words, OP_LABEL, &[lbl_merge]);
        }
        let final_use = b.alloc_id();
        let operand = if inject_dom_violation {
            last_then_val
        } else {
            root_val
        };
        push_inst(&mut fn_words, OP_I_ADD, &[ty_u32, final_use, operand, c1]);
        push_inst(&mut fn_words, OP_RETURN, &[]);
        push_inst(&mut fn_words, OP_FUNCTION_END, &[]);
        b.append_function_words(&fn_words);
        b.finish()
    };

    let valid_words = build_large_cfg(false);
    let t0 = std::time::Instant::now();
    crate::validate_spirv_bda(&valid_words).expect("12,601-block valid CFG must pass");
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "12,601-block CHK dominance check took too long: {elapsed:?}"
    );

    let invalid_words = build_large_cfg(true);
    let err = crate::validate_spirv_bda(&invalid_words)
        .expect_err("dominance violation in block 12,600 must be rejected");
    assert!(
        err.contains("dominance violation"),
        "unexpected error: {err}"
    );
}

#[test]
fn real_graphics_and_compositor_fixtures_validate_with_spirv_val() {
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    caps.has_stencil_export = true;
    caps.has_clip_distance = true;
    caps.has_vertex_stores_and_atomics = true;

    let gfx_mlib: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_graphics_shaders.metallib");
    let comp_mlib: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_compositor_shaders.metallib");

    for (label, mlib) in [
        ("real_graphics_shaders", gfx_mlib),
        ("real_compositor_shaders", comp_mlib),
    ] {
        let archive = air2_core::MetallibArchive::parse(mlib).expect("parse fixture metallib");
        for mf in &archive.functions {
            let out = crate::compile_metallib_to_spirv_bda(mlib, mf.name, &caps)
                .unwrap_or_else(|e| panic!("compile {label}::{} failed: {e}", mf.name));
            if let Err(e) = crate::validator::try_run_spirv_val(&out.words) {
                panic!("spirv-val failed for {label}::{}: {e}", mf.name);
            }
        }
    }

    // Verify ANV explicit storage format (no StorageImageReadWithoutFormat capability when false).
    let mut anv_caps = caps;
    anv_caps.has_storage_image_read_without_format = false;
    let inv_out =
        crate::compile_metallib_to_spirv_bda(gfx_mlib, "texture_invert_compute", &anv_caps)
            .expect("texture_invert_compute must compile under ANV caps");
    if let Err(e) = crate::validator::try_run_spirv_val(&inv_out.words) {
        panic!("spirv-val failed for ANV texture_invert_compute: {e}");
    }
    let mut pos = 5usize;
    while pos < inv_out.words.len() {
        let wc = (inv_out.words[pos] >> 16) as usize;
        let op = (inv_out.words[pos] & 0xFFFF) as u16;
        if op == crate::spv::OP_CAPABILITY && wc >= 2 {
            assert_ne!(
                inv_out.words[pos + 1],
                crate::spv::CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
                "ANV mode must not emit StorageImageReadWithoutFormat"
            );
        }
        pos += wc;
    }

    // Verify PanVK capability gates reject ClipDistance and FragStencil fail-closed.
    let panvk_caps = TargetCaps::from_profile(TargetProfile::MaliPanvk);
    assert!(!panvk_caps.has_clip_distance);
    assert!(!panvk_caps.has_vertex_stores_and_atomics);
    assert!(
        crate::compile_metallib_to_spirv_bda(comp_mlib, "clip_halfplane_vs", &panvk_caps).is_err(),
        "PanVK without shaderClipDistance must reject clip_halfplane_vs"
    );
    assert!(
        crate::compile_metallib_to_spirv_bda(comp_mlib, "stencil_export_fs", &panvk_caps).is_err(),
        "PanVK without stencil export must reject stencil_export_fs"
    );

    // Verify fbfetch shader sets SHADER_FLAG_USES_FBFETCH and SubpassData input attachment.
    let fbf = crate::compile_metallib_to_spirv_bda(comp_mlib, "fbfetch_dual_fs", &caps)
        .expect("fbfetch_dual_fs compile");
    assert_ne!(fbf.shader_flags & air2_core::SHADER_FLAG_USES_FBFETCH, 0);
    assert_eq!(fbf.graphics.color_input_mask(), 0b11);
}

#[test]
fn quartzcore_system_metallib_compiles_and_validates_under_spirv_bda() {
    let p = std::path::Path::new(
        "/System/Library/Frameworks/QuartzCore.framework/Versions/A/Resources/default.metallib",
    );
    if !p.exists() {
        return;
    }
    let data = std::fs::read(p).expect("read QuartzCore default.metallib");
    let archive = air2_core::MetallibArchive::parse(&data).expect("parse QuartzCore metallib");
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    caps.has_stencil_export = true;

    let mut passed = 0usize;
    let mut compile_errs: Vec<(String, String)> = Vec::new();
    let mut val_errs: Vec<(String, String)> = Vec::new();
    for mf in &archive.functions {
        match crate::compile_metallib_to_spirv_bda(&data, mf.name, &caps) {
            Ok(out) => match crate::validator::try_run_spirv_val(&out.words) {
                Ok(_) => passed += 1,
                Err(e) => val_errs.push((mf.name.to_string(), e)),
            },
            Err(e) => compile_errs.push((mf.name.to_string(), e.to_string())),
        }
    }
    let non_imgblk_errs: Vec<_> = compile_errs
        .iter()
        .filter(|(_, e)| !e.contains("air.imageblock"))
        .collect();
    let imgblk_cnt = compile_errs.len() - non_imgblk_errs.len();
    eprintln!(
        "[quartzcore-spirv-bda] total={} passed={} non_imgblk_errs={} imgblk_skipped={} val_errs={}",
        archive.functions.len(),
        passed,
        non_imgblk_errs.len(),
        imgblk_cnt,
        val_errs.len()
    );
    for (n, e) in &non_imgblk_errs {
        eprintln!("  NON_IMGBLK_ERR {n}: {e}");
    }
    for (n, e) in val_errs.iter().take(20) {
        eprintln!("  VAL_ERR {n}: {e}");
    }
    assert!(
        val_errs.is_empty(),
        "spirv-val errors on QuartzCore shaders: {}",
        val_errs.len()
    );
    assert!(
        non_imgblk_errs.is_empty(),
        "unexpected non-imageblock compile errors on QuartzCore shaders: {}",
        non_imgblk_errs.len()
    );
    assert!(
        passed >= 190,
        "expected >= 190 QuartzCore shaders to pass, got {passed}"
    );
}

#[test]
fn guest_va_arg_buffer_binary_search_hoisting_and_spirv_val() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let f32_ty = LirType::F32;
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(90),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(91),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(92),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 4 }),
    );
    consts.insert(LirValId(93), (f32_ty.clone(), LirConst::F32(1.0)));

    let mut prog = LirProgram {
        entry_point: "argbuf_loop_kernel".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [64, 1, 1],
        bindings: vec![LirBinding {
            root: RootId(0),
            group: 0,
            binding: 0,
            space: PtrSpace::Device,
            read_only: true,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        }],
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
            name: "argbuf_loop_kernel".to_string(),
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
                    // Load guest VA pointer `device float* arr` from argument buffer 0 outside loop.
                    LirInst::Load {
                        result: LirValId(10),
                        ty: dev_ptr.clone(),
                        ptr: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 8,
                            align_off: 0,
                            access: PtrAccess::ReadOnly,
                        },
                        align: 8,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::PhiCopy {
                        dst: LirValId(20),
                        src: LirValId(90),
                    },
                    LirInst::Loop {
                        header: 1,
                        body: vec![LirBlock {
                            id: 1,
                            insts: vec![
                                LirInst::Phi {
                                    result: LirValId(20),
                                    ty: u32_ty.clone(),
                                    incoming: vec![(LirValId(90), 0), (LirValId(25), 1)],
                                },
                                LirInst::Cmp {
                                    result: LirValId(21),
                                    pred: LirCmpPred::IUlt,
                                    lhs: LirValId(20),
                                    rhs: LirValId(92),
                                },
                                LirInst::If {
                                    cond: LirValId(21),
                                    then_blocks: vec![LirBlock {
                                        id: 2,
                                        insts: vec![
                                            LirInst::Gep {
                                                result: LirValId(22),
                                                base: LirPtr {
                                                    val: LirValId(10),
                                                    space: PtrSpace::Device,
                                                    root: PtrRoot::Flat,
                                                    const_offset: None,
                                                    align_mul: 4,
                                                    align_off: 0,
                                                    access: PtrAccess::ReadWrite,
                                                },
                                                source_elem_ty: f32_ty.clone(),
                                                source_elem_size: 4,
                                                indices: vec![LirValId(20)],
                                            },
                                            LirInst::Load {
                                                result: LirValId(23),
                                                ty: f32_ty.clone(),
                                                ptr: LirPtr {
                                                    val: LirValId(22),
                                                    space: PtrSpace::Device,
                                                    root: PtrRoot::Flat,
                                                    const_offset: None,
                                                    align_mul: 4,
                                                    align_off: 0,
                                                    access: PtrAccess::ReadWrite,
                                                },
                                                align: 4,
                                                atomic: false,
                                                atomic_sem: LirAtomicSem::RELAXED,
                                            },
                                            LirInst::BinOp {
                                                result: LirValId(24),
                                                ty: f32_ty.clone(),
                                                op: air2_lower::LirBinOp::FAdd,
                                                lhs: LirValId(23),
                                                rhs: LirValId(93),
                                            },
                                            LirInst::Store {
                                                ptr: LirPtr {
                                                    val: LirValId(22),
                                                    space: PtrSpace::Device,
                                                    root: PtrRoot::Flat,
                                                    const_offset: None,
                                                    align_mul: 4,
                                                    align_off: 0,
                                                    access: PtrAccess::ReadWrite,
                                                },
                                                val: LirValId(24),
                                                align: 4,
                                                atomic: false,
                                                atomic_sem: LirAtomicSem::RELAXED,
                                            },
                                            LirInst::BinOp {
                                                result: LirValId(25),
                                                ty: u32_ty.clone(),
                                                op: air2_lower::LirBinOp::Add,
                                                lhs: LirValId(20),
                                                rhs: LirValId(91),
                                            },
                                            LirInst::PhiCopy {
                                                dst: LirValId(20),
                                                src: LirValId(25),
                                            },
                                            LirInst::Continue,
                                        ],
                                    }],
                                    else_blocks: vec![LirBlock {
                                        id: 3,
                                        insts: vec![LirInst::Break],
                                    }],
                                },
                            ],
                        }],
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    air2_lower::classify_push_ssbo_and_flags(&mut prog, &opts);
    assert_ne!(
        prog.shader_flags & air2_core::SHADER_FLAG_USES_GUEST_VA_TABLE,
        0
    );

    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit argbuf_loop_kernel");
    check_spv_valid(&out.words, "argbuf_loop_kernel");

    // Verify Guest-VA binary search is hoisted out of the loop: exactly 1 OpFunctionCall emitted.
    let mut call_count = 0usize;
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == crate::spv::OP_FUNCTION_CALL {
            call_count += 1;
        }
        i += wc;
    }
    assert_eq!(
        call_count, 1,
        "expected 1 hoisted Guest-VA lookup call, got {call_count}"
    );

    // PtrToInt on a direct host buffer parameter must fail closed (never leak device_base).
    let mut leak_prog = prog.clone();
    leak_prog.funcs[0].blocks[0].insts.insert(
        0,
        LirInst::Cast {
            result: LirValId(88),
            ty: LirType::Int {
                bits: 64,
                signed: false,
            },
            op: air2_lower::LirCastOp::PtrToInt,
            operand: LirValId(1),
        },
    );
    assert!(
        emit_spirv_bda(&leak_prog, &caps, &opts).is_err(),
        "ptrtoint on direct host buffer parameter must fail closed"
    );
}

#[test]
fn closed_vft_if_and_switch_inline_expansion_validates_and_enforces_caps() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };

    let make_target = |idx: usize, add_val: u64| -> LirFunc {
        let mut consts = BTreeMap::new();
        consts.insert(
            LirValId(50),
            (
                u32_ty.clone(),
                LirConst::Int {
                    bits: 32,
                    value: add_val,
                },
            ),
        );
        LirFunc {
            name: format!("vft_target_{idx}"),
            stage: None,
            is_entry: false,
            params: vec![LirParam {
                value: LirValId(1),
                ty: u32_ty.clone(),
                kind: LirParamKind::Plain,
            }],
            ret_ty: u32_ty.clone(),
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::BinOp {
                        result: LirValId(2),
                        ty: u32_ty.clone(),
                        op: air2_lower::LirBinOp::Add,
                        lhs: LirValId(1),
                        rhs: LirValId(50),
                    },
                    LirInst::Return {
                        val: Some(LirValId(2)),
                    },
                ],
            }],
            workgroup_size: [0, 0, 0],
        }
    };

    let build_vft_prog = |num_targets: usize| -> LirProgram {
        let mut funcs: Vec<LirFunc> = (0..num_targets)
            .map(|i| make_target(i, (i as u64 + 1) * 10))
            .collect();
        let target_ids: Vec<usize> = (0..num_targets).collect();
        funcs.push(LirFunc {
            name: format!("vft_entry_{num_targets}"),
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
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex),
                },
            ],
            ret_ty: LirType::Void,
            consts: BTreeMap::new(),
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::VftCall {
                        result: Some(LirValId(10)),
                        ty: u32_ty.clone(),
                        selector: LirValId(2),
                        target_funcs: target_ids,
                        args: vec![LirValId(2)],
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(10),
                        align: 4,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        });
        LirProgram {
            entry_point: format!("vft_entry_{num_targets}"),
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
                push_ssbo_eligible: false,
                push_ssbo_kind: PushSsboKind::U32,
            }],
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
            funcs,
        }
    };

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    // 1. <= 4 targets -> bounded binary/chain If dispatch + SHADER_FLAG_USES_VFT + spirv-val.
    let mut prog_if = build_vft_prog(3);
    assert!(air2_lower::expand_closed_vft_dispatches(&mut prog_if).expect("expand 3-target VFT"));
    assert_ne!(prog_if.shader_flags & air2_core::SHADER_FLAG_USES_VFT, 0);
    assert!(prog_if.funcs.last().unwrap().blocks[0]
        .insts
        .iter()
        .any(|i| matches!(i, LirInst::If { .. })));
    let spv_if = emit_spirv_bda(&prog_if, &caps, &opts).expect("emit 3-target VFT");
    check_spv_valid(&spv_if.words, "vft_entry_3");

    // 2. > 4 targets -> bounds-checked Switch dispatch + spirv-val.
    let mut prog_sw = build_vft_prog(6);
    assert!(air2_lower::expand_closed_vft_dispatches(&mut prog_sw).expect("expand 6-target VFT"));
    assert_ne!(prog_sw.shader_flags & air2_core::SHADER_FLAG_USES_VFT, 0);
    assert!(prog_sw.funcs.last().unwrap().blocks[0]
        .insts
        .iter()
        .any(|i| matches!(i, LirInst::Switch { .. })));
    let spv_sw = emit_spirv_bda(&prog_sw, &caps, &opts).expect("emit 6-target VFT");
    check_spv_valid(&spv_sw.words, "vft_entry_6");

    // 3. Exceeding MAX_VFT_EXPANSIONS (512) fails closed.
    let mut prog_cap = build_vft_prog(1);
    let huge_targets = vec![0usize; air2_lower::MAX_VFT_EXPANSIONS + 1];
    prog_cap.funcs.last_mut().unwrap().blocks[0].insts[0] = LirInst::VftCall {
        result: Some(LirValId(10)),
        ty: u32_ty.clone(),
        selector: LirValId(2),
        target_funcs: huge_targets,
        args: vec![LirValId(2)],
    };
    assert!(
        air2_lower::expand_closed_vft_dispatches(&mut prog_cap).is_err(),
        "VFT exceeding MAX_VFT_EXPANSIONS must fail closed"
    );

    // 4. Recursive VFT cycle fails closed.
    let mut prog_cyc = build_vft_prog(1);
    prog_cyc.funcs[0].blocks[0].insts.insert(
        0,
        LirInst::VftCall {
            result: Some(LirValId(9)),
            ty: u32_ty,
            selector: LirValId(1),
            target_funcs: vec![0],
            args: vec![LirValId(1)],
        },
    );
    assert!(
        air2_lower::expand_closed_vft_dispatches(&mut prog_cyc).is_err(),
        "recursive VFT cycle must fail closed"
    );
}

#[test]
fn real_metal32_and_metal40_raytracing_validate_with_spirv_val() {
    let m32: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_metal32_raytracing.metallib");
    let m40: &[u8] =
        include_bytes!("../../air2-naga/tests/fixtures/real_metal40_raytracing.metallib");

    let mut caps_rt = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_rt.has_robust_buffer_access2 = true;
    caps_rt.has_ray_query = true;

    let caps_no_rt = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    assert!(!caps_no_rt.has_ray_query);

    let mut total = 0usize;
    for (tag, data) in [("metal32_rt", m32), ("metal40_rt", m40)] {
        let archive = air2_core::MetallibArchive::parse(data).expect("parse rt metallib");
        for mf in &archive.functions {
            total += 1;
            // Must fail closed when caps.has_ray_query is false.
            assert!(
                crate::compile_metallib_to_spirv_bda(data, mf.name, &caps_no_rt).is_err(),
                "{tag}::{} must fail closed when has_ray_query == false",
                mf.name
            );
            let out = crate::compile_metallib_to_spirv_bda(data, mf.name, &caps_rt)
                .unwrap_or_else(|e| panic!("compile {tag}::{} failed: {e}", mf.name));
            assert_ne!(
                out.shader_flags & air2_core::SHADER_FLAG_USES_RAY_QUERY,
                0,
                "{tag}::{} must set SHADER_FLAG_USES_RAY_QUERY",
                mf.name
            );
            assert_ne!(
                out.graphics.accel_struct_mask(),
                0,
                "{tag}::{} must reflect accel_struct_mask",
                mf.name
            );
            check_spv_valid(&out.words, &format!("{tag}::{}", mf.name));
        }
    }
    assert_eq!(total, 10, "expected 10 real Apple raytracing shaders");
}

#[test]
fn all_47_real_apple_fixture_shaders_compile_and_validate_under_spirv_bda() {
    let fixtures: &[(&str, &[u8])] = &[
        (
            "real_apple_kernels",
            include_bytes!("../../air2-naga/tests/fixtures/real_apple_kernels.metallib"),
        ),
        (
            "real_graphics_shaders",
            include_bytes!("../../air2-naga/tests/fixtures/real_graphics_shaders.metallib"),
        ),
        (
            "real_compositor_shaders",
            include_bytes!("../../air2-naga/tests/fixtures/real_compositor_shaders.metallib"),
        ),
        (
            "real_metal32_raytracing",
            include_bytes!("../../air2-naga/tests/fixtures/real_metal32_raytracing.metallib"),
        ),
        (
            "real_metal40_raytracing",
            include_bytes!("../../air2-naga/tests/fixtures/real_metal40_raytracing.metallib"),
        ),
        (
            "real_metal40_shaders",
            include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib"),
        ),
        (
            "real_metal41_shaders",
            include_bytes!("../../air2-naga/tests/fixtures/real_metal41_shaders.metallib"),
        ),
    ];

    let mut caps_push = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_push.has_robust_buffer_access2 = true;
    caps_push.has_stencil_export = true;
    caps_push.has_ray_query = true;

    let mut caps_bda = caps_push;
    caps_bda.has_robust_buffer_access2 = false;

    let mut total_shaders = 0usize;
    let mut validated_push = 0usize;
    let mut validated_bda = 0usize;
    for &(label, bytes) in fixtures {
        let archive = air2_core::MetallibArchive::parse(bytes)
            .unwrap_or_else(|e| panic!("parse {label}: {e}"));
        for mf in &archive.functions {
            total_shaders += 1;
            let out_push = crate::compile_metallib_to_spirv_bda(bytes, mf.name, &caps_push)
                .unwrap_or_else(|e| panic!("compile {label}::{} (push) failed: {e}", mf.name));
            check_spv_valid(&out_push.words, &format!("{label}::{}[push]", mf.name));
            validated_push += 1;

            let out_bda = crate::compile_metallib_to_spirv_bda(bytes, mf.name, &caps_bda)
                .unwrap_or_else(|e| panic!("compile {label}::{} (bda) failed: {e}", mf.name));
            check_spv_valid(&out_bda.words, &format!("{label}::{}[bda]", mf.name));
            assert_eq!(
                out_bda.push_ssbo_mask, 0,
                "{label}::{} must not enable Push-SSBO when robustBufferAccess2 is false",
                mf.name
            );
            validated_bda += 1;
        }
    }
    assert_eq!(
        total_shaders, 47,
        "expected all 47 real Apple fixture shaders"
    );
    assert_eq!(validated_push, 47);
    assert_eq!(validated_bda, 47);

    // 16-lane Mali subgroup profile must fail closed on 32-lane simdgroup_matrix_8x8.
    let m40: &[u8] = include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");
    let mali_caps = TargetCaps::from_profile(TargetProfile::MaliPanvk);
    assert_eq!(mali_caps.subgroup_size, 16);
    assert!(
        crate::compile_metallib_to_spirv_bda(m40, "simdgroup_matmul_f16_f32acc", &mali_caps)
            .is_err(),
        "16-lane Mali profile must reject 32-lane simdgroup_matrix_8x8"
    );
}

#[test]
fn vft_early_return_in_loop_and_push_ssbo_64bit_span_guard_validate() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let u64_ty = LirType::Int {
        bits: 64,
        signed: false,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };

    // VFT target with an early return inside a loop, plus a 64-bit Push-SSBO store in entry.
    let mut t_consts = BTreeMap::new();
    t_consts.insert(
        LirValId(50),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 7 }),
    );
    t_consts.insert(
        LirValId(51),
        (
            u32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: 99,
            },
        ),
    );
    let target = LirFunc {
        name: "early_ret_loop".to_string(),
        stage: None,
        is_entry: false,
        params: vec![LirParam {
            value: LirValId(1),
            ty: u32_ty.clone(),
            kind: LirParamKind::Plain,
        }],
        ret_ty: u32_ty.clone(),
        consts: t_consts,
        blocks: vec![LirBlock {
            id: 0,
            insts: vec![
                LirInst::Loop {
                    header: 1,
                    body: vec![LirBlock {
                        id: 1,
                        insts: vec![
                            LirInst::Cmp {
                                result: LirValId(2),
                                pred: LirCmpPred::IEq,
                                lhs: LirValId(1),
                                rhs: LirValId(50),
                            },
                            LirInst::If {
                                cond: LirValId(2),
                                then_blocks: vec![LirBlock {
                                    id: 2,
                                    insts: vec![LirInst::Return {
                                        val: Some(LirValId(51)),
                                    }],
                                }],
                                else_blocks: vec![LirBlock {
                                    id: 3,
                                    insts: vec![LirInst::Break],
                                }],
                            },
                        ],
                    }],
                },
                LirInst::Return {
                    val: Some(LirValId(1)),
                },
            ],
        }],
        workgroup_size: [0, 0, 0],
    };

    let mut prog = LirProgram {
        entry_point: "vft_early_ret_and_u64_ssbo".to_string(),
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
            push_ssbo_eligible: true,
            push_ssbo_kind: PushSsboKind::U32,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: Default::default(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 1,
        shader_flags: 0,
        uses_subgroups: false,
        funcs: vec![
            target,
            LirFunc {
                name: "vft_early_ret_and_u64_ssbo".to_string(),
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
                        kind: LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex),
                    },
                ],
                ret_ty: LirType::Void,
                consts: BTreeMap::new(),
                blocks: vec![LirBlock {
                    id: 0,
                    insts: vec![
                        LirInst::VftCall {
                            result: Some(LirValId(10)),
                            ty: u32_ty,
                            selector: LirValId(2),
                            target_funcs: vec![0],
                            args: vec![LirValId(2)],
                        },
                        LirInst::Cast {
                            result: LirValId(11),
                            ty: u64_ty,
                            op: air2_lower::LirCastOp::ZExt,
                            operand: LirValId(10),
                        },
                        LirInst::Store {
                            ptr: LirPtr {
                                val: LirValId(1),
                                space: PtrSpace::Device,
                                root: PtrRoot::Arg(RootId(0)),
                                const_offset: Some(0),
                                align_mul: 8,
                                align_off: 0,
                                access: PtrAccess::ReadWrite,
                            },
                            val: LirValId(11),
                            align: 8,
                            atomic: false,
                            atomic_sem: LirAtomicSem::RELAXED,
                        },
                        LirInst::Return { val: None },
                    ],
                }],
                workgroup_size: [64, 1, 1],
            },
        ],
    };

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    assert!(air2_lower::expand_closed_vft_dispatches(&mut prog).expect("expand VFT early-ret"));
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit VFT early-ret + u64 Push-SSBO");
    check_spv_valid(&out.words, "vft_early_ret_and_u64_ssbo");

    // Verify 64-bit Push-SSBO store emitted OpArrayLength span check (no partial commit).
    let mut has_arr_len = false;
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == crate::spv::OP_ARRAY_LENGTH {
            has_arr_len = true;
        }
        i += wc;
    }
    assert!(
        has_arr_len,
        "multi-word Push-SSBO store must guard full span with OpArrayLength"
    );
}

#[test]
fn sg64_partitioned_subgroup_ops_and_matrix_validate() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let f32_ty = LirType::F32;
    let bool_ty = LirType::Bool;
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };

    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(100),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(101),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(102),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 3 }),
    );
    consts.insert(
        LirValId(103),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 4 }),
    );
    consts.insert(LirValId(104), (f32_ty.clone(), LirConst::F32(1.5)));
    consts.insert(LirValId(105), (bool_ty.clone(), LirConst::Bool(true)));

    let prog = LirProgram {
        entry_point: "sg64_partition_kernel".to_string(),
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
            push_ssbo_eligible: true,
            push_ssbo_kind: PushSsboKind::U32,
        }],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: Default::default(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 1,
        shader_flags: 0,
        uses_subgroups: true,
        funcs: vec![LirFunc {
            name: "sg64_partition_kernel".to_string(),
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
                    kind: LirParamKind::Builtin(AirBuiltin::SubgroupSize),
                },
                LirParam {
                    value: LirValId(3),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::SubgroupLocalInvocationId),
                },
                LirParam {
                    value: LirValId(4),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::SubgroupId),
                },
                LirParam {
                    value: LirValId(5),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::NumSubgroups),
                },
            ],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::SubgroupOp {
                        result: Some(LirValId(10)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::Ballot,
                        args: vec![LirValId(105)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(11)),
                        ty: bool_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::All,
                        args: vec![LirValId(105)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(12)),
                        ty: bool_ty,
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::Any,
                        args: vec![LirValId(11)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(13)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::Broadcast,
                        args: vec![LirValId(3), LirValId(102)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(14)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::BroadcastFirst,
                        args: vec![LirValId(4)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(15)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::ShuffleXor,
                        args: vec![LirValId(13), LirValId(101)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(16)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::ShuffleUp,
                        args: vec![LirValId(15), LirValId(101)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(17)),
                        ty: u32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::ShuffleDown,
                        args: vec![LirValId(16), LirValId(101)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(18)),
                        ty: f32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::ReduceAdd,
                        args: vec![LirValId(104)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(19)),
                        ty: f32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::PrefixInclusiveAdd,
                        args: vec![LirValId(18)],
                    },
                    LirInst::SubgroupOp {
                        result: Some(LirValId(20)),
                        ty: f32_ty.clone(),
                        scope: LirSubgroupScope::Simd,
                        kind: LirSubgroupKind::PrefixExclusiveAdd,
                        args: vec![LirValId(19)],
                    },
                    LirInst::Cast {
                        result: LirValId(21),
                        ty: u32_ty.clone(),
                        op: air2_lower::LirCastOp::FpToUi,
                        operand: LirValId(20),
                    },
                    LirInst::BinOp {
                        result: LirValId(22),
                        ty: u32_ty.clone(),
                        op: air2_lower::LirBinOp::Add,
                        lhs: LirValId(10),
                        rhs: LirValId(14),
                    },
                    LirInst::BinOp {
                        result: LirValId(23),
                        ty: u32_ty.clone(),
                        op: air2_lower::LirBinOp::Add,
                        lhs: LirValId(22),
                        rhs: LirValId(17),
                    },
                    LirInst::BinOp {
                        result: LirValId(24),
                        ty: u32_ty.clone(),
                        op: air2_lower::LirBinOp::Add,
                        lhs: LirValId(23),
                        rhs: LirValId(21),
                    },
                    LirInst::Select {
                        result: LirValId(25),
                        ty: u32_ty.clone(),
                        cond: LirValId(12),
                        true_val: LirValId(24),
                        false_val: LirValId(5),
                    },
                    LirInst::BinOp {
                        result: LirValId(26),
                        ty: u32_ty,
                        op: air2_lower::LirBinOp::Add,
                        lhs: LirValId(25),
                        rhs: LirValId(2),
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(26),
                        align: 4,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    // 1. 64-lane subgroup with SUBGROUP_CLUSTERED: ClusteredReduce(32) + per-half scan.
    let mut caps_clustered = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_clustered.subgroup_size = 64;
    caps_clustered.subgroup_ops = air2_core::SUBGROUP_ALL | air2_core::SUBGROUP_CLUSTERED;
    caps_clustered.has_robust_buffer_access2 = true;
    let opts_c = AirLowerOptions::from_caps(&caps_clustered, PointerModel::Physical64);
    let out_c = emit_spirv_bda(&prog, &caps_clustered, &opts_c).expect("emit sg64 clustered");
    check_spv_valid(&out_c.words, "sg64_partition_clustered");
    assert!(
        contains_capability(&out_c.words, crate::spv::CAP_GROUP_NON_UNIFORM_CLUSTERED),
        "64-lane subgroup ReduceAdd with SUBGROUP_CLUSTERED must use GroupNonUniformClustered"
    );

    // 2. 64-lane subgroup without SUBGROUP_CLUSTERED: branchless partitioned reduce + scan must validate.
    let mut caps_no_cluster = caps_clustered;
    caps_no_cluster.subgroup_ops = air2_core::SUBGROUP_ALL;
    let opts_nc = AirLowerOptions::from_caps(&caps_no_cluster, PointerModel::Physical64);
    let out_nc = emit_spirv_bda(&prog, &caps_no_cluster, &opts_nc).expect("emit sg64 fallback");
    check_spv_valid(&out_nc.words, "sg64_partition_fallback");
    assert!(
        !contains_capability(&out_nc.words, crate::spv::CAP_GROUP_NON_UNIFORM_CLUSTERED),
        "64-lane subgroup without SUBGROUP_CLUSTERED must not declare GroupNonUniformClustered"
    );
    let mut sel_merges = 0usize;
    let mut p = 5;
    while p < out_nc.words.len() {
        let wc = (out_nc.words[p] >> 16) as usize;
        if (out_nc.words[p] & 0xFFFF) as u16 == crate::spv::OP_SELECTION_MERGE {
            sel_merges += 1;
        }
        p += wc.max(1);
    }
    assert_eq!(
        sel_merges, 0,
        "branchless partitioned subgroup ops must not split basic blocks"
    );

    // 3. Missing required subgroup_ops bit on 64-lane GPU fails closed.
    let mut caps_no_ballot = caps_no_cluster;
    caps_no_ballot.subgroup_ops &= !air2_core::SUBGROUP_BALLOT;
    let opts_nb = AirLowerOptions::from_caps(&caps_no_ballot, PointerModel::Physical64);
    assert!(
        emit_spirv_bda(&prog, &caps_no_ballot, &opts_nb).is_err(),
        "64-lane partitioned Ballot/Any/All must fail closed without SUBGROUP_BALLOT"
    );

    // 4. Real Apple Metal 4.0 simdgroup_matmul_f16_f32acc validates under 64-lane subgroup caps.
    let m40: &[u8] = include_bytes!("../../air2-naga/tests/fixtures/real_metal40_shaders.metallib");
    let out_mm =
        crate::compile_metallib_to_spirv_bda(m40, "simdgroup_matmul_f16_f32acc", &caps_clustered)
            .expect("compile simdgroup_matmul_f16_f32acc for sg64");
    check_spv_valid(&out_mm.words, "simdgroup_matmul_f16_f32acc_sg64");
}

#[test]
fn vectorized_push_ssbo_coalesced_uchar4_bda_and_branchless_wg_validate() {
    let u8_ty = LirType::Int {
        bits: 8,
        signed: false,
    };
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let f32_ty = LirType::F32;
    let v4_u8 = LirType::Vec {
        elem: std::sync::Arc::new(u8_ty),
        len: 4,
    };
    let v4_f32 = LirType::Vec {
        elem: std::sync::Arc::new(f32_ty),
        len: 4,
    };
    let v3_u32 = LirType::Vec {
        elem: std::sync::Arc::new(u32_ty.clone()),
        len: 3,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };

    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(50),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );

    let prog = LirProgram {
        entry_point: "vec4_and_uchar4_kernel".to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [64, 1, 1],
        bindings: vec![
            LirBinding {
                root: RootId(0),
                group: 0,
                binding: 0,
                space: PtrSpace::Device,
                read_only: false,
                atomic: false,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
                push_ssbo_eligible: true,
                push_ssbo_kind: PushSsboKind::U32,
            },
            LirBinding {
                root: RootId(1),
                group: 0,
                binding: 1,
                space: PtrSpace::Device,
                read_only: false,
                atomic: false,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
                push_ssbo_eligible: false,
                push_ssbo_kind: PushSsboKind::U32,
            },
        ],
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics: Default::default(),
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 1,
        shader_flags: 0,
        uses_subgroups: false,
        funcs: vec![LirFunc {
            name: "vec4_and_uchar4_kernel".to_string(),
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
                    ty: dev_ptr,
                    kind: LirParamKind::Binding(RootId(1)),
                },
                LirParam {
                    value: LirValId(3),
                    ty: u32_ty.clone(),
                    kind: LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex),
                },
                LirParam {
                    value: LirValId(4),
                    ty: v3_u32,
                    kind: LirParamKind::Builtin(AirBuiltin::GridSize),
                },
            ],
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock {
                id: 0,
                insts: vec![
                    LirInst::Gep {
                        result: LirValId(10),
                        base: LirPtr {
                            val: LirValId(1),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: Some(0),
                            align_mul: 16,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        source_elem_ty: v4_f32.clone(),
                        source_elem_size: 16,
                        indices: vec![LirValId(3)],
                    },
                    LirInst::Load {
                        result: LirValId(11),
                        ty: v4_f32.clone(),
                        ptr: LirPtr {
                            val: LirValId(10),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: None,
                            align_mul: 16,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        align: 16,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(10),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(0)),
                            const_offset: None,
                            align_mul: 16,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(11),
                        align: 16,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Gep {
                        result: LirValId(12),
                        base: LirPtr {
                            val: LirValId(2),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(1)),
                            const_offset: Some(0),
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        source_elem_ty: v4_u8.clone(),
                        source_elem_size: 4,
                        indices: vec![LirValId(3)],
                    },
                    LirInst::Load {
                        result: LirValId(13),
                        ty: v4_u8.clone(),
                        ptr: LirPtr {
                            val: LirValId(12),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(1)),
                            const_offset: None,
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        align: 4,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Store {
                        ptr: LirPtr {
                            val: LirValId(12),
                            space: PtrSpace::Device,
                            root: PtrRoot::Arg(RootId(1)),
                            const_offset: None,
                            align_mul: 4,
                            align_off: 0,
                            access: PtrAccess::ReadWrite,
                        },
                        val: LirValId(13),
                        align: 4,
                        atomic: false,
                        atomic_sem: LirAtomicSem::RELAXED,
                    },
                    LirInst::Return { val: None },
                ],
            }],
            workgroup_size: [64, 1, 1],
        }],
    };

    // Turnip-like caps: no storageBuffer8BitAccess, has storageBuffer16BitAccess + int8 + robustness2.
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_storage_8bit = false;
    caps.has_storage_16bit = true;
    caps.has_int8 = true;
    caps.has_int16 = true;
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit vec4 push-ssbo + uchar4 BDA");
    check_spv_valid(&out.words, "vec4_push_ssbo_and_uchar4_bda");
    assert!(
        !contains_capability(&out.words, CAP_STORAGE_BUFFER_8BIT),
        "must not emit StorageBuffer8BitAccess when caps.has_storage_8bit is false"
    );

    // Coalesced 4B-aligned uchar4 load/store must NOT emit sub-word atomic RMW ops.
    let mut subword_atomic_count = 0usize;
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == OP_ATOMIC_COMPARE_EXCHANGE || op == OP_ATOMIC_AND || op == OP_ATOMIC_OR {
            subword_atomic_count += 1;
        }
        i += wc.max(1);
    }
    assert_eq!(
        subword_atomic_count, 0,
        "4B-aligned uchar4 BDA store must coalesce without sub-word atomic RMW"
    );

    // Verify matmul_tiled static workgroup loads emit cleanly with branchless reads.
    let mm = compile_metallib_to_spirv_bda(REAL_APPLE_KERNELS, "matmul_tiled", &caps)
        .expect("compile matmul_tiled");
    check_spv_valid(&mm.words, "matmul_tiled_branchless_wg");
    let mut sel_merges = 0usize;
    let mut p = 5;
    while p < mm.words.len() {
        let wc = (mm.words[p] >> 16) as usize;
        let op = (mm.words[p] & 0xFFFF) as u16;
        if op == crate::spv::OP_SELECTION_MERGE {
            sel_merges += 1;
        }
        p += wc.max(1);
    }
    assert!(
        sel_merges <= 8,
        "matmul_tiled should have branchless StaticWg loads (got {sel_merges} OpSelectionMerge)"
    );
}

fn make_minimal_compute_prog(
    name: &str,
    bindings: Vec<LirBinding>,
    graphics: air2_lower::LirGraphicsMeta,
    params: Vec<LirParam>,
    consts: BTreeMap<LirValId, (LirType, LirConst)>,
    insts: Vec<LirInst>,
) -> LirProgram {
    LirProgram {
        entry_point: name.to_string(),
        stage: ShaderStageKind::Compute,
        pointer_model: PointerModel::Physical64,
        workgroup_size: [32, 1, 1],
        bindings,
        tg_slots: Vec::new(),
        stage_outputs: Vec::new(),
        graphics,
        globals: Vec::new(),
        select_roots: Vec::new(),
        immediate_slot: None,
        function_constants: Vec::new(),
        push_ssbo_mask: 0,
        shader_flags: 0,
        uses_subgroups: false,
        funcs: vec![LirFunc {
            name: name.to_string(),
            stage: Some(ShaderStageKind::Compute),
            is_entry: true,
            params,
            ret_ty: LirType::Void,
            consts,
            blocks: vec![LirBlock { id: 0, insts }],
            workgroup_size: [32, 1, 1],
        }],
    }
}

fn default_test_dev_bindings() -> (Vec<LirBinding>, Vec<LirParam>) {
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let bindings = vec![
        LirBinding {
            root: RootId(0),
            group: 0,
            binding: 0,
            space: PtrSpace::Device,
            read_only: true,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        },
        LirBinding {
            root: RootId(1),
            group: 0,
            binding: 1,
            space: PtrSpace::Device,
            read_only: false,
            atomic: false,
            elem_kind: StorageElemKind::U32,
            immediate_bytes: None,
            push_ssbo_eligible: false,
            push_ssbo_kind: PushSsboKind::U32,
        },
    ];
    let params = vec![
        LirParam {
            value: LirValId(1),
            ty: dev_ptr.clone(),
            kind: LirParamKind::Binding(RootId(0)),
        },
        LirParam {
            value: LirValId(2),
            ty: dev_ptr,
            kind: LirParamKind::Binding(RootId(1)),
        },
    ];
    (bindings, params)
}

#[test]
fn ldexp_uses_glsl_opcode_53_and_chunked_dispatch_adds_push_constant_bases() {
    use crate::spv::{GLSL_LDEXP, OP_EXT_INST, OP_I_ADD, OP_SELECT};
    use std::sync::Arc;

    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let i32_ty = LirType::Int {
        bits: 32,
        signed: true,
    };
    let vec3_u32 = LirType::Vec {
        elem: Arc::new(u32_ty),
        len: 3,
    };
    let mut consts = BTreeMap::new();
    consts.insert(LirValId(10), (LirType::F32, LirConst::F32(1.5f32)));
    consts.insert(LirValId(11), (i32_ty, LirConst::Int { bits: 32, value: 3 }));
    let (bindings, params) = default_test_dev_bindings();
    let prog = make_minimal_compute_prog(
        "ldexp_and_chunked",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        consts,
        vec![
            LirInst::ReadBuiltin {
                result: LirValId(20),
                ty: vec3_u32.clone(),
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ReadBuiltin {
                result: LirValId(21),
                ty: vec3_u32.clone(),
                builtin: AirBuiltin::WorkgroupId,
            },
            LirInst::ReadBuiltin {
                result: LirValId(22),
                ty: vec3_u32,
                builtin: AirBuiltin::NumWorkgroups,
            },
            LirInst::MathOp {
                result: LirValId(23),
                ty: LirType::F32,
                op: LirMathOp::Ldexp,
                args: vec![LirValId(10), LirValId(11)],
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(23),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = false;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit ldexp_and_chunked");
    check_spv_valid(&out.words, "ldexp_and_chunked");

    let mut found_ldexp_53 = false;
    let mut vec3_iadd_count = 0u32;
    let mut select_count = 0u32;
    let mut vec3_u32_ty_ids = std::collections::BTreeSet::new();
    let mut u32_ty_id = 0u32;
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == crate::spv::OP_TYPE_INT
            && wc == 4
            && out.words[i + 2] == 32
            && out.words[i + 3] == 0
        {
            u32_ty_id = out.words[i + 1];
        } else if op == crate::spv::OP_TYPE_VECTOR
            && wc == 4
            && out.words[i + 2] == u32_ty_id
            && out.words[i + 3] == 3
        {
            vec3_u32_ty_ids.insert(out.words[i + 1]);
        } else if op == OP_EXT_INST && wc >= 5 && out.words[i + 4] == GLSL_LDEXP {
            found_ldexp_53 = true;
        } else if op == OP_I_ADD && wc == 5 && vec3_u32_ty_ids.contains(&out.words[i + 1]) {
            vec3_iadd_count += 1;
        } else if op == OP_SELECT && wc == 6 && vec3_u32_ty_ids.contains(&out.words[i + 1]) {
            select_count += 1;
        }
        i += wc.max(1);
    }
    assert!(found_ldexp_53, "expected GLSL.std.450 Ldexp opcode 53");
    assert!(
        vec3_iadd_count >= 2,
        "chunked dispatch must add push-constant wg_base & gid_base to vec3 builtins (got {vec3_iadd_count})"
    );
    assert!(
        select_count >= 1,
        "chunked dispatch must select push-constant num_workgroups when chunk flag is set"
    );
}

#[test]
fn workgroup_barrier_promotes_device_mem_without_tg_but_keeps_mem_none_execution_only() {
    let (bindings, params) = default_test_dev_bindings();
    let prog = make_minimal_compute_prog(
        "barrier_promotion",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        BTreeMap::new(),
        vec![
            LirInst::Barrier {
                scope: LirBarrierScope::Workgroup,
                flags: LirBarrierFlags::Const(0),
            },
            LirInst::Barrier {
                scope: LirBarrierScope::Workgroup,
                flags: LirBarrierFlags::Const(2),
            },
            LirInst::Return { val: None },
        ],
    );
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit barrier_promotion");
    check_spv_valid(&out.words, "barrier_promotion");

    let mut const_u32_map = BTreeMap::new();
    let mut barriers = Vec::new();
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == crate::spv::OP_CONSTANT && wc == 4 {
            const_u32_map.insert(out.words[i + 2], out.words[i + 3]);
        } else if op == OP_CONTROL_BARRIER && wc == 4 {
            barriers.push((
                const_u32_map.get(&out.words[i + 2]).copied(),
                const_u32_map.get(&out.words[i + 3]).copied(),
            ));
        }
        i += wc.max(1);
    }
    assert_eq!(barriers.len(), 2);
    assert_eq!(
        barriers[0],
        (
            Some(crate::spv::SCOPE_WORKGROUP),
            Some(crate::spv::MEM_SEM_NONE)
        ),
        "mem_none barrier must stay execution-only"
    );
    let expected_sem = crate::spv::MEM_SEM_ACQUIRE_RELEASE
        | crate::spv::MEM_SEM_UNIFORM_MEM
        | crate::spv::MEM_SEM_WORKGROUP_MEM;
    assert_eq!(
        barriers[1],
        (Some(crate::spv::SCOPE_DEVICE), Some(expected_sem)),
        "mem_threadgroup barrier without threadgroup storage must promote to Device+UniformMemory"
    );
}

#[test]
fn integer_texture_constexpr_uses_fetch_and_runtime_sampler_falls_back_to_sample() {
    use crate::spv::{OP_IMAGE_FETCH, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_SAMPLE_EXPLICIT_LOD};
    use air2_core::graphics_ir::{
        ConstexprSamplerState, SamplerAddressMode, SamplerBorderColor, SamplerMipFilter,
        TextureAccess, TextureDim, TextureSampleKind,
    };
    use air2_lower::{LirGraphicsMeta, LirSampleLod, LirSamplerMeta, LirTextureMeta};
    use std::sync::Arc;

    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let vec2_f32 = LirType::Vec {
        elem: Arc::new(LirType::F32),
        len: 2,
    };
    let vec4_u32 = LirType::Vec {
        elem: Arc::new(u32_ty),
        len: 4,
    };
    let run_case = |state: Option<ConstexprSamplerState>, name: &str| {
        let mut consts = BTreeMap::new();
        consts.insert(
            LirValId(12),
            (
                vec2_f32.clone(),
                LirConst::Aggregate(vec![LirConst::F32(0.25f32), LirConst::F32(0.75f32)]),
            ),
        );
        let mut gfx = LirGraphicsMeta::default();
        gfx.textures.push(LirTextureMeta {
            root: RootId(2),
            group: 0,
            binding: 32,
            metal_slot: 0,
            dim: TextureDim::D2,
            sample_kind: TextureSampleKind::Uint,
            access: TextureAccess::Sample,
            is_storage: false,
            name: "tex_u32".to_string(),
        });
        gfx.samplers.push(LirSamplerMeta {
            root: RootId(3),
            group: 0,
            binding: 48,
            metal_slot: 0,
            comparison: false,
            is_constexpr: state.is_some(),
            state,
            name: "samp".to_string(),
        });
        let (bindings, mut params) = default_test_dev_bindings();
        params.push(LirParam {
            value: LirValId(3),
            ty: LirType::Ptr {
                space: PtrSpace::Image,
            },
            kind: LirParamKind::Binding(RootId(2)),
        });
        params.push(LirParam {
            value: LirValId(4),
            ty: LirType::Ptr {
                space: PtrSpace::Sampler,
            },
            kind: LirParamKind::Binding(RootId(3)),
        });
        let prog = make_minimal_compute_prog(
            name,
            bindings,
            gfx,
            params,
            consts,
            vec![
                LirInst::TexSample {
                    result: Some(LirValId(24)),
                    ty: vec4_u32.clone(),
                    tex: LirPtr {
                        val: LirValId(3),
                        space: PtrSpace::Image,
                        root: PtrRoot::Arg(RootId(2)),
                        const_offset: Some(0),
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    sampler: LirPtr {
                        val: LirValId(4),
                        space: PtrSpace::Sampler,
                        root: PtrRoot::Arg(RootId(3)),
                        const_offset: Some(0),
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    coord: LirValId(12),
                    array_index: None,
                    depth_ref: None,
                    const_offset: None,
                    lod: LirSampleLod::Zero,
                    gather_comp: None,
                    is_depth: false,
                },
                LirInst::Return { val: None },
            ],
        );
        let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
        let out = emit_spirv_bda(&prog, &caps, &opts).expect(name);
        check_spv_valid(&out.words, name);
        out.words
    };

    let constexpr_words = run_case(
        Some(ConstexprSamplerState {
            address: [
                SamplerAddressMode::Repeat,
                SamplerAddressMode::ClampToBorder,
                SamplerAddressMode::ClampToEdge,
            ],
            mip_filter: SamplerMipFilter::None,
            pixel_coords: false,
            border_color: SamplerBorderColor::TransparentBlack,
        }),
        "int_tex_constexpr",
    );
    assert!(
        contains_opcode(&constexpr_words, OP_IMAGE_FETCH)
            && contains_opcode(&constexpr_words, OP_IMAGE_QUERY_SIZE_LOD),
        "constexpr integer texture sample must lower to OpImageFetch + OpImageQuerySizeLod"
    );

    let runtime_words = run_case(None, "int_tex_runtime");
    assert!(
        contains_opcode(&runtime_words, OP_IMAGE_SAMPLE_EXPLICIT_LOD)
            && !contains_opcode(&runtime_words, OP_IMAGE_FETCH),
        "runtime sampler integer texture sample must fall back to OpImageSampleExplicitLod"
    );
}

#[test]
fn aligned_device_memcopy_avoids_subword_atomics() {
    let (bindings, params) = default_test_dev_bindings();
    let prog = make_minimal_compute_prog(
        "aligned_memcopy",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        BTreeMap::new(),
        vec![
            LirInst::MemCopy {
                dst: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                src: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                len: 16,
                is_memmove: false,
            },
            LirInst::Return { val: None },
        ],
    );
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_storage_8bit = false;
    caps.has_int8 = true;
    caps.has_robust_buffer_access2 = false;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit aligned_memcopy");
    check_spv_valid(&out.words, "aligned_memcopy");
    assert!(
        !contains_opcode(&out.words, OP_ATOMIC_AND)
            && !contains_opcode(&out.words, OP_ATOMIC_OR)
            && !contains_opcode(&out.words, OP_ATOMIC_COMPARE_EXCHANGE),
        "4-byte aligned MemCopy must not emit sub-word atomic RMW instructions"
    );
}

#[test]
fn push_ssbo_packed_4b_u32_and_narrow_kinds_validate() {
    use crate::spv::CAP_STORAGE_BUFFER_16BIT;
    use std::sync::Arc;

    let u8_ty = LirType::Int {
        bits: 8,
        signed: false,
    };
    let u16_ty = LirType::Int {
        bits: 16,
        signed: false,
    };
    let f16_ty = LirType::F16;
    let packed_types = [
        ("v4u8", LirType::Vec { elem: Arc::new(u8_ty.clone()), len: 4 }),
        ("v2u16", LirType::Vec { elem: Arc::new(u16_ty.clone()), len: 2 }),
        ("v2f16", LirType::Vec { elem: Arc::new(f16_ty.clone()), len: 2 }),
        ("v4u16", LirType::Vec { elem: Arc::new(u16_ty.clone()), len: 4 }),
        ("v4f16", LirType::Vec { elem: Arc::new(f16_ty.clone()), len: 4 }),
    ];

    let mut caps_no_narrow_ssbo = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_no_narrow_ssbo.has_robust_buffer_access2 = true;
    caps_no_narrow_ssbo.has_storage_8bit = false;
    caps_no_narrow_ssbo.has_storage_16bit = false;
    caps_no_narrow_ssbo.has_int8 = true;
    caps_no_narrow_ssbo.has_int16 = true;
    caps_no_narrow_ssbo.has_float16 = true;
    let opts_no_narrow = AirLowerOptions::from_caps(&caps_no_narrow_ssbo, PointerModel::Physical64);

    for (label, ty) in &packed_types {
        let (bindings, params) = default_test_dev_bindings();
        let mut prog = make_minimal_compute_prog(
            label,
            bindings,
            air2_lower::LirGraphicsMeta::default(),
            params,
            BTreeMap::new(),
            vec![
                LirInst::Load {
                    result: LirValId(20),
                    ty: ty.clone(),
                    ptr: LirPtr {
                        val: LirValId(1),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: Some(0),
                        align_mul: 4,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    align: 4,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Store {
                    ptr: LirPtr {
                        val: LirValId(2),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(1)),
                        const_offset: Some(0),
                        align_mul: 4,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    val: LirValId(20),
                    align: 4,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Return { val: None },
            ],
        );
        air2_lower::classify_push_ssbo_and_flags(&mut prog, &opts_no_narrow);
        assert_eq!(prog.push_ssbo_mask, 0b11, "{label} should promote both buffers to Push-SSBO");
        assert_eq!(prog.bindings[0].push_ssbo_kind, PushSsboKind::U32);
        assert_eq!(prog.bindings[1].push_ssbo_kind, PushSsboKind::U32);
        let out = emit_spirv_bda(&prog, &caps_no_narrow_ssbo, &opts_no_narrow).expect(label);
        check_spv_valid(&out.words, label);
        assert!(
            !contains_opcode(&out.words, OP_ATOMIC_AND)
                && !contains_opcode(&out.words, OP_ATOMIC_OR),
            "{label} packed 4B U32 Push-SSBO must not emit sub-word atomic RMW"
        );
    }

    // Native PushSsboKind::U16 (2B-aligned scalar u16 with StorageBuffer16BitAccess + Int16).
    let mut caps_16 = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_16.has_robust_buffer_access2 = true;
    caps_16.has_storage_16bit = true;
    caps_16.has_int16 = true;
    let opts_16 = AirLowerOptions::from_caps(&caps_16, PointerModel::Physical64);
    let (bindings, params) = default_test_dev_bindings();
    let mut prog_u16 = make_minimal_compute_prog(
        "push_ssbo_u16",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        BTreeMap::new(),
        vec![
            LirInst::Load {
                result: LirValId(20),
                ty: u16_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(2),
                    align_mul: 2,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                align: 2,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(2),
                    align_mul: 2,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(20),
                align: 2,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    air2_lower::classify_push_ssbo_and_flags(&mut prog_u16, &opts_16);
    assert_eq!(prog_u16.push_ssbo_mask, 0b11);
    assert_eq!(prog_u16.bindings[0].push_ssbo_kind, PushSsboKind::U16);
    assert_eq!(prog_u16.bindings[1].push_ssbo_kind, PushSsboKind::U16);
    let out_u16 = emit_spirv_bda(&prog_u16, &caps_16, &opts_16).expect("emit push_ssbo_u16");
    check_spv_valid(&out_u16.words, "push_ssbo_u16");
    assert!(contains_capability(&out_u16.words, CAP_STORAGE_BUFFER_16BIT));

    // Native PushSsboKind::U8 (scalar u8 with StorageBuffer8BitAccess + Int8).
    let mut caps_8 = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps_8.has_robust_buffer_access2 = true;
    caps_8.has_storage_8bit = true;
    caps_8.has_int8 = true;
    let opts_8 = AirLowerOptions::from_caps(&caps_8, PointerModel::Physical64);
    let (bindings, params) = default_test_dev_bindings();
    let mut prog_u8 = make_minimal_compute_prog(
        "push_ssbo_u8",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        BTreeMap::new(),
        vec![
            LirInst::Load {
                result: LirValId(20),
                ty: u8_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(1),
                    align_mul: 1,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                align: 1,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(1),
                    align_mul: 1,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(20),
                align: 1,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    air2_lower::classify_push_ssbo_and_flags(&mut prog_u8, &opts_8);
    assert_eq!(prog_u8.push_ssbo_mask, 0b11);
    assert_eq!(prog_u8.bindings[0].push_ssbo_kind, PushSsboKind::U8);
    assert_eq!(prog_u8.bindings[1].push_ssbo_kind, PushSsboKind::U8);
    let out_u8 = emit_spirv_bda(&prog_u8, &caps_8, &opts_8).expect("emit push_ssbo_u8");
    check_spv_valid(&out_u8.words, "push_ssbo_u8");
    assert!(contains_capability(&out_u8.words, CAP_STORAGE_BUFFER_8BIT));
}

#[test]
fn push_ssbo_byte_in_u32_uses_quad_ballot_shuffle_and_supports_mixed_4b() {
    use crate::spv::{
        GROUP_OP_CLUSTERED_REDUCE, OP_GROUP_NON_UNIFORM_BALLOT, OP_GROUP_NON_UNIFORM_BITWISE_AND,
        OP_GROUP_NON_UNIFORM_BITWISE_OR, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
    };
    use air2_core::caps::{SUBGROUP_BALLOT, SUBGROUP_BASIC, SUBGROUP_SHUFFLE};
    use std::sync::Arc;

    let u8_ty = LirType::Int {
        bits: 8,
        signed: false,
    };
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let v4f32_ty = LirType::Vec {
        elem: Arc::new(LirType::F32),
        len: 4,
    };

    for (sg_size, sg_ops, expect_quad_coalesce) in [
        (32u32, SUBGROUP_BASIC | SUBGROUP_BALLOT | SUBGROUP_SHUFFLE, true),
        (64u32, SUBGROUP_BASIC | SUBGROUP_BALLOT | SUBGROUP_SHUFFLE, true),
        (
            128u32,
            SUBGROUP_BASIC | SUBGROUP_BALLOT | SUBGROUP_SHUFFLE,
            true,
        ),
        (32u32, SUBGROUP_BASIC, false),
    ] {
        let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        caps.has_robust_buffer_access2 = true;
        caps.has_storage_8bit = false;
        caps.has_storage_16bit = false;
        caps.has_int8 = true;
        caps.subgroup_size = sg_size;
        caps.subgroup_ops = sg_ops;
        let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

        let (bindings, mut params) = default_test_dev_bindings();
        params.push(LirParam {
            value: LirValId(3),
            ty: LirType::Vec {
                elem: Arc::new(u32_ty.clone()),
                len: 3,
            },
            kind: LirParamKind::Builtin(AirBuiltin::GlobalInvocationId),
        });
        let mut consts = BTreeMap::new();
        consts.insert(
            LirValId(9),
            (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
        );
        consts.insert(
            LirValId(10),
            (
                LirType::Int {
                    bits: 64,
                    signed: false,
                },
                LirConst::Int { bits: 64, value: 1 },
            ),
        );
        let mut prog = make_minimal_compute_prog(
            "byte_in_u32_mixed",
            bindings,
            air2_lower::LirGraphicsMeta::default(),
            params,
            consts,
            vec![
                LirInst::ExtractElement {
                    result: LirValId(11),
                    ty: u32_ty.clone(),
                    vec: LirValId(3),
                    index: LirValId(9),
                },
                LirInst::Cast {
                    result: LirValId(12),
                    ty: LirType::Int {
                        bits: 64,
                        signed: false,
                    },
                    op: air2_lower::LirCastOp::ZExt,
                    operand: LirValId(11),
                },
                LirInst::Gep {
                    result: LirValId(13),
                    base: LirPtr {
                        val: LirValId(1),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: Some(0),
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    source_elem_ty: u8_ty.clone(),
                    source_elem_size: 1,
                    indices: vec![LirValId(12)],
                },
                LirInst::Load {
                    result: LirValId(14),
                    ty: u8_ty.clone(),
                    ptr: LirPtr {
                        val: LirValId(13),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: None,
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    align: 1,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                // Mixed-width 4B-aligned v4f32 access on the same ByteInU32 bindings.
                LirInst::Load {
                    result: LirValId(15),
                    ty: v4f32_ty.clone(),
                    ptr: LirPtr {
                        val: LirValId(1),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: Some(16),
                        align_mul: 4,
                        align_off: 0,
                        access: PtrAccess::ReadOnly,
                    },
                    align: 4,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Gep {
                    result: LirValId(16),
                    base: LirPtr {
                        val: LirValId(2),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(1)),
                        const_offset: Some(0),
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    source_elem_ty: u8_ty.clone(),
                    source_elem_size: 1,
                    indices: vec![LirValId(12)],
                },
                LirInst::Store {
                    ptr: LirPtr {
                        val: LirValId(16),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(1)),
                        const_offset: None,
                        align_mul: 1,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    val: LirValId(14),
                    align: 1,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Store {
                    ptr: LirPtr {
                        val: LirValId(2),
                        space: PtrSpace::Device,
                        root: PtrRoot::Arg(RootId(1)),
                        const_offset: Some(16),
                        align_mul: 4,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    val: LirValId(15),
                    align: 4,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Return { val: None },
            ],
        );

        air2_lower::classify_push_ssbo_and_flags(&mut prog, &opts);
        assert_eq!(prog.push_ssbo_mask, 0b11);
        assert_eq!(prog.bindings[0].push_ssbo_kind, PushSsboKind::ByteInU32);
        assert_eq!(prog.bindings[1].push_ssbo_kind, PushSsboKind::ByteInU32);

        let label = format!("byte_in_u32_sg{sg_size}_coal{expect_quad_coalesce}");
        let out = emit_spirv_bda(&prog, &caps, &opts).expect(&label);
        check_spv_valid(&out.words, &label);
        assert_eq!(
            (out.shader_flags & air2_core::SHADER_FLAG_USES_SUBGROUPS) != 0,
            expect_quad_coalesce,
            "{label}: SHADER_FLAG_USES_SUBGROUPS must reflect emitted subgroup capabilities"
        );
        assert_eq!(
            contains_opcode(&out.words, OP_GROUP_NON_UNIFORM_BALLOT),
            expect_quad_coalesce,
            "{label}: unexpected OpGroupNonUniformBallot presence"
        );
        assert_eq!(
            contains_opcode(&out.words, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR),
            expect_quad_coalesce,
            "{label}: unexpected OpGroupNonUniformShuffleXor presence"
        );
        // Must never emit ClusteredReduce(4) bitwise reductions (emulated slowly on Adreno ir3).
        let mut i = 5;
        while i < out.words.len() {
            let wc = (out.words[i] >> 16) as usize;
            let op = (out.words[i] & 0xFFFF) as u16;
            if matches!(
                op,
                OP_GROUP_NON_UNIFORM_BITWISE_AND | OP_GROUP_NON_UNIFORM_BITWISE_OR
            ) && wc >= 5
            {
                assert_ne!(
                    out.words[i + 4],
                    GROUP_OP_CLUSTERED_REDUCE,
                    "{label}: must not emit ClusteredReduce"
                );
            }
            i += wc.max(1);
        }
    }
}

#[test]
fn relaxed_atomics_use_none_semantics_while_barriers_keep_acqrel() {
    use crate::spv::{
        MEM_SEM_ACQUIRE_RELEASE, MEM_SEM_NONE, OP_ATOMIC_I_ADD, OP_ATOMIC_LOAD, OP_ATOMIC_STORE,
        OP_CONSTANT,
    };

    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let (mut bindings, params) = default_test_dev_bindings();
    bindings[1].atomic = true;
    let mut consts = BTreeMap::new();
    consts.insert(LirValId(10), (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }));
    let mut prog = make_minimal_compute_prog(
        "relaxed_atomics_push_ssbo",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        consts,
        vec![
            LirInst::Load {
                result: LirValId(20),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                align: 4,
                atomic: true,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::AtomicRmw {
                result: LirValId(21),
                ty: u32_ty.clone(),
                op: AtomicRmwOp::Add,
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(4),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(10),
                sem: LirAtomicSem::RELAXED,
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(8),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(21),
                align: 4,
                atomic: true,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Barrier {
                scope: LirBarrierScope::Workgroup,
                flags: LirBarrierFlags::Const(3),
            },
            LirInst::Return { val: None },
        ],
    );

    air2_lower::classify_push_ssbo_and_flags(&mut prog, &opts);
    assert!(
        prog.bindings[1].push_ssbo_eligible,
        "u32 atomic buffer should remain eligible for U32 Push-SSBO"
    );
    assert_eq!(prog.bindings[1].push_ssbo_kind, PushSsboKind::U32);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit relaxed_atomics_push_ssbo");
    check_spv_valid(&out.words, "relaxed_atomics_push_ssbo");

    // Collect u32 constants to inspect MemorySemantics operands on atomics vs barriers.
    let mut const_u32: BTreeMap<u32, u32> = BTreeMap::new();
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == OP_CONSTANT && wc == 4 {
            const_u32.insert(out.words[i + 2], out.words[i + 3]);
        }
        i += wc.max(1);
    }

    let mut saw_atomic = 0u32;
    let mut saw_barrier = 0u32;
    i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        match op {
            OP_ATOMIC_LOAD | OP_ATOMIC_I_ADD if wc >= 6 => {
                let sem_id = out.words[i + 5];
                assert_eq!(
                    const_u32.get(&sem_id).copied(),
                    Some(MEM_SEM_NONE),
                    "relaxed atomic load/rmw must use MEM_SEM_NONE"
                );
                saw_atomic += 1;
            }
            OP_ATOMIC_STORE if wc >= 5 => {
                let sem_id = out.words[i + 3];
                assert_eq!(
                    const_u32.get(&sem_id).copied(),
                    Some(MEM_SEM_NONE),
                    "relaxed atomic store must use MEM_SEM_NONE"
                );
                saw_atomic += 1;
            }
            OP_CONTROL_BARRIER if wc >= 4 => {
                let sem_id = out.words[i + 3];
                let sem = const_u32.get(&sem_id).copied().unwrap_or(0);
                assert_ne!(
                    sem & MEM_SEM_ACQUIRE_RELEASE,
                    0,
                    "explicit barrier must retain AcquireRelease semantics"
                );
                saw_barrier += 1;
            }
            _ => {}
        }
        i += wc.max(1);
    }
    assert!(saw_atomic >= 3, "expected at least 3 relaxed atomic instructions");
    assert_eq!(saw_barrier, 1, "expected 1 explicit control barrier");
}

#[test]
fn push_ssbo_capability_mismatch_and_const_static_wg_store() {
    use crate::spv::OP_BRANCH_CONDITIONAL;
    use air2_lower::LirGlobal;

    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };

    // 1. Capability defense-in-depth: PushSsboKind::U8 must fail closed when !has_storage_8bit.
    let (mut bindings, params) = default_test_dev_bindings();
    bindings[0].push_ssbo_eligible = true;
    bindings[0].push_ssbo_kind = PushSsboKind::U8;
    let prog_bad = make_minimal_compute_prog(
        "bad_cap_u8",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        BTreeMap::new(),
        vec![LirInst::Return { val: None }],
    );
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    caps.has_storage_8bit = false;
    caps.has_int8 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    assert!(
        emit_spirv_bda(&prog_bad, &caps, &opts).is_err(),
        "PushSsboKind::U8 without has_storage_8bit must fail closed"
    );

    // 2. Constant in-bounds StaticWg word store must omit tautological OpBranchConditional.
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(10),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 42 }),
    );
    let mut prog_wg = make_minimal_compute_prog(
        "const_static_wg_store",
        Vec::new(),
        air2_lower::LirGraphicsMeta::default(),
        Vec::new(),
        consts,
        vec![
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(50),
                    space: PtrSpace::Workgroup,
                    root: PtrRoot::Global(RootId(10)),
                    const_offset: Some(8),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(10),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    prog_wg.globals.push(LirGlobal {
        root: RootId(10),
        value: LirValId(50),
        name: "wg_arr".to_string(),
        space: PtrSpace::Workgroup,
        ty: LirType::Array {
            elem: std::sync::Arc::new(u32_ty),
            len: 16,
        },
        byte_size: 64,
        align: 4,
        atomic: false,
        init: None,
    });
    let out_wg = emit_spirv_bda(&prog_wg, &caps, &opts).expect("emit const_static_wg_store");
    check_spv_valid(&out_wg.words, "const_static_wg_store");
    assert!(
        !contains_opcode(&out_wg.words, OP_BRANCH_CONDITIONAL),
        "in-bounds constant-offset StaticWg store must not emit tautological OpBranchConditional"
    );
}

#[test]
fn ordered_atomics_emit_requested_spirv_memory_semantics() {
    use crate::spv::{
        MEM_SEM_ACQUIRE, MEM_SEM_ACQUIRE_RELEASE, MEM_SEM_NONE, MEM_SEM_RELEASE,
        MEM_SEM_UNIFORM_MEM, OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_I_ADD, OP_ATOMIC_LOAD,
        OP_ATOMIC_STORE, OP_CONSTANT,
    };

    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let (mut bindings, params) = default_test_dev_bindings();
    bindings[1].atomic = true;
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(10),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(11),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 2 }),
    );
    let acq = LirAtomicSem {
        order: LirAtomicOrder::Acquire,
        mem_flags: 1,
    };
    let rel = LirAtomicSem {
        order: LirAtomicOrder::Release,
        mem_flags: 1,
    };
    let acq_rel = LirAtomicSem {
        order: LirAtomicOrder::AcqRel,
        mem_flags: 1,
    };

    let mut prog = make_minimal_compute_prog(
        "ordered_atomics_push_ssbo",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        consts,
        vec![
            LirInst::Alloca {
                result: LirValId(19),
                local: air2_lower::LocalId(0),
                elem_ty: u32_ty.clone(),
                count: LirValId(10),
            },
            LirInst::Load {
                result: LirValId(20),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                align: 4,
                atomic: true,
                atomic_sem: acq,
            },
            LirInst::AtomicRmw {
                result: LirValId(21),
                ty: u32_ty.clone(),
                op: AtomicRmwOp::Add,
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(4),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(10),
                sem: acq_rel,
            },
            LirInst::AtomicCas {
                result: LirValId(22),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(8),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                expected_ptr: LirPtr {
                    val: LirValId(19),
                    space: PtrSpace::Local,
                    root: PtrRoot::Local(air2_lower::LocalId(0)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                desired: LirValId(11),
                succ_sem: acq_rel,
                fail_sem: acq,
            },
            // Release/Acquire CAS promotes Equal to AcquireRelease so failure Acquire is preserved
            // while still obeying SPIR-V's Equal >= Unequal requirement.
            LirInst::AtomicCas {
                result: LirValId(23),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(12),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                expected_ptr: LirPtr {
                    val: LirValId(19),
                    space: PtrSpace::Local,
                    root: PtrRoot::Local(air2_lower::LocalId(0)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                desired: LirValId(11),
                succ_sem: rel,
                fail_sem: acq,
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(2),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(1)),
                    const_offset: Some(16),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(21),
                align: 4,
                atomic: true,
                atomic_sem: rel,
            },
            LirInst::Return { val: None },
        ],
    );

    air2_lower::classify_push_ssbo_and_flags(&mut prog, &opts);
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit ordered_atomics_push_ssbo");
    check_spv_valid(&out.words, "ordered_atomics_push_ssbo");

    let mut const_u32: BTreeMap<u32, u32> = BTreeMap::new();
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == OP_CONSTANT && wc == 4 {
            const_u32.insert(out.words[i + 2], out.words[i + 3]);
        }
        i += wc.max(1);
    }

    let mut cas_pairs = Vec::new();
    let mut saw_load = false;
    let mut saw_store = false;
    let mut saw_add = false;
    i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        match op {
            OP_ATOMIC_LOAD if wc >= 6 => {
                assert_eq!(
                    const_u32.get(&out.words[i + 5]).copied(),
                    Some(MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM)
                );
                saw_load = true;
            }
            OP_ATOMIC_STORE if wc >= 5 => {
                assert_eq!(
                    const_u32.get(&out.words[i + 3]).copied(),
                    Some(MEM_SEM_RELEASE | MEM_SEM_UNIFORM_MEM)
                );
                saw_store = true;
            }
            OP_ATOMIC_I_ADD if wc >= 6 => {
                assert_eq!(
                    const_u32.get(&out.words[i + 5]).copied(),
                    Some(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM)
                );
                saw_add = true;
            }
            OP_ATOMIC_COMPARE_EXCHANGE if wc >= 7 => {
                cas_pairs.push((
                    const_u32.get(&out.words[i + 5]).copied().unwrap_or(u32::MAX),
                    const_u32.get(&out.words[i + 6]).copied().unwrap_or(u32::MAX),
                ));
            }
            _ => {}
        }
        i += wc.max(1);
    }
    assert!(saw_load && saw_store && saw_add);
    assert_eq!(
        cas_pairs,
        vec![
            (
                MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM,
                MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM
            ),
            (
                MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEM,
                MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM
            ),
        ]
    );
    // Verify Relaxed/Acquire promotes Equal to Acquire and Release/Relaxed keeps Unequal=NONE.
    assert_eq!(
        crate::mem_atomic::atomic_cas_spirv_mem_semantics(LirAtomicSem::RELAXED, acq, false),
        (
            MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM,
            MEM_SEM_ACQUIRE | MEM_SEM_UNIFORM_MEM
        )
    );
    assert_eq!(
        crate::mem_atomic::atomic_cas_spirv_mem_semantics(rel, LirAtomicSem::RELAXED, false),
        (MEM_SEM_RELEASE | MEM_SEM_UNIFORM_MEM, MEM_SEM_NONE)
    );
}

#[test]
fn unused_subgroup_builtins_do_not_require_subgroup_capabilities_in_spirv_bda() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, MdId,
    };

    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: String::new(),
        data_layout: String::new(),
    };
    let ty_void = m.types.len();
    m.types.push(AirType::Void);
    let ty_i32 = m.types.len();
    m.types.push(AirType::Int(32));
    let ty_ptr_dev = m.types.len();
    m.types.push(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let ty_fn = m.types.len();
    m.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_dev, ty_i32, ty_i32, ty_i32, ty_i32],
        vararg: false,
    });
    m.module_values = vec![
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
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(4)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(42)),
        },
    ];
    let (c0, c1, c2, c3, c4, c42) = (1, 2, 3, 4, 5, 6);
    let base = m.module_values.len();
    let (a_buf, a_tid, v_gep) = (base, base + 1, base + 5);
    m.functions.push(AirFunction {
        name: "unused_sg_params".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_i32, ty_i32, ty_i32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue {
                ty: ty_ptr_dev,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(2),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(3),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Arg(4),
            },
            AirValue {
                ty: ty_ptr_dev,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_gep,
                    ty: ty_ptr_dev,
                    source_elem_ty: Some(ty_i32),
                    base: a_buf,
                    indices: vec![a_tid],
                },
                AirInst::Store {
                    ptr: v_gep,
                    val: c42,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let mut md = Vec::new();
    let mut add_md = |node: AirMd| -> MdId {
        let id = md.len();
        md.push(node);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: c0 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: c1 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: c2 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: c3 });
    let m_4 = add_md(AirMd::Value { ty: ty_i32, val: c4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let m_lane = add_md(AirMd::String("air.thread_index_in_simdgroup".to_string()));
    let m_sid = add_md(AirMd::String("air.simdgroup_index_in_threadgroup".to_string()));
    let m_nsg = add_md(AirMd::String("air.simdgroups_per_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rw),
        Some(m_as),
        Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_lane)]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_sid)]));
    let a4 = add_md(AirMd::Node(vec![Some(m_4), Some(m_nsg)]));
    let args_md = add_md(AirMd::Node(vec![
        Some(a0),
        Some(a1),
        Some(a2),
        Some(a3),
        Some(a4),
    ]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.subgroup_size = 64;
    caps.subgroup_ops = 0;
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let lir = air2_lower::lower_air_to_lir(
        &m,
        "unused_sg_params",
        Some(ShaderStageKind::Compute),
        &opts,
    )
    .expect("lower unused subgroup builtins");
    assert!(
        !lir.uses_subgroups,
        "unused subgroup params must not set lir.uses_subgroups"
    );
    let out = emit_spirv_bda(&lir, &caps, &opts).expect("emit unused subgroup builtins");
    check_spv_valid(&out.words, "unused_sg_params");
    assert_eq!(
        out.shader_flags & air2_core::SHADER_FLAG_USES_SUBGROUPS,
        0,
        "unused subgroup params must not set SHADER_FLAG_USES_SUBGROUPS"
    );
    assert!(
        !contains_capability(&out.words, crate::spv::CAP_GROUP_NON_UNIFORM),
        "unused subgroup params must not emit GroupNonUniform capability"
    );
}

#[test]
fn push_ssbo_loop_carried_pointer_phi_eligible_and_null_phi_disqualified() {
    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, BinOp, CmpPred, MdId,
    };

    let build_loop_module = |include_null_arm: bool| -> AirModule {
        let mut m = AirModule {
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
        };
        let ty_void = m.types.len();
        m.types.push(AirType::Void);
        let ty_i1 = m.types.len();
        m.types.push(AirType::Int(1));
        let ty_i32 = m.types.len();
        m.types.push(AirType::Int(32));
        let ty_ptr_dev = m.types.len();
        m.types.push(AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        });
        let ty_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_i32],
            vararg: false,
        });
        m.module_values = vec![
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
                kind: AirValueKind::Const(AirConst::Int(4)),
            },
            AirValue {
                ty: ty_ptr_dev,
                kind: AirValueKind::Const(AirConst::Null),
            },
        ];
        let (c0, c1, c4, c_null) = (1, 2, 3, 4);
        let base = m.module_values.len();
        let a_buf = base;
        let a_tid = base + 1;
        let v_pphi = base + 2;
        let v_iphi = base + 3;
        let v_ld = base + 4;
        let v_sum = base + 5;
        let v_pnext = base + 6;
        let v_inext = base + 7;
        let v_cond = base + 8;

        let phi_in_0 = if include_null_arm { c_null } else { a_buf };
        m.functions.push(AirFunction {
            name: "loop_ptr_phi".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_dev,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Arg(1),
                },
                AirValue {
                    ty: ty_ptr_dev,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_ptr_dev,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![
                AirBasicBlock {
                    insts: vec![AirInst::Br { dest: 1 }],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Phi {
                            result: v_pphi,
                            ty: ty_ptr_dev,
                            incoming: vec![(phi_in_0, 0), (v_pnext, 1)],
                        },
                        AirInst::Phi {
                            result: v_iphi,
                            ty: ty_i32,
                            incoming: vec![(c0, 0), (v_inext, 1)],
                        },
                        AirInst::Load {
                            result: v_ld,
                            ty: ty_i32,
                            ptr: v_pphi,
                            align: 4,
                        },
                        AirInst::BinOp {
                            result: v_sum,
                            ty: ty_i32,
                            op: BinOp::Add,
                            lhs: v_ld,
                            rhs: a_tid,
                        },
                        AirInst::Store {
                            ptr: v_pphi,
                            val: v_sum,
                            align: 4,
                        },
                        AirInst::Gep {
                            result: v_pnext,
                            ty: ty_ptr_dev,
                            source_elem_ty: Some(ty_i32),
                            base: v_pphi,
                            indices: vec![c1],
                        },
                        AirInst::BinOp {
                            result: v_inext,
                            ty: ty_i32,
                            op: BinOp::Add,
                            lhs: v_iphi,
                            rhs: c1,
                        },
                        AirInst::Cmp {
                            result: v_cond,
                            ty: ty_i1,
                            pred: CmpPred::IUlt,
                            lhs: v_inext,
                            rhs: c4,
                        },
                        AirInst::CondBr {
                            cond: v_cond,
                            true_dest: 1,
                            false_dest: 2,
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Ret { val: None }],
                },
            ],
        });

        let mut md = Vec::new();
        let mut add_md = |node: AirMd| -> MdId {
            let id = md.len();
            md.push(node);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: c0 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: c1 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0),
            Some(m_buf),
            Some(m_loc),
            Some(m_0),
            Some(m_rw),
            Some(m_as),
            Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);
        m
    };

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let m_ok = build_loop_module(false);
    let lir_ok = air2_lower::lower_air_to_lir(
        &m_ok,
        "loop_ptr_phi",
        Some(ShaderStageKind::Compute),
        &opts,
    )
    .expect("lower loop pointer phi");
    assert_ne!(
        lir_ok.push_ssbo_mask & 1u32,
        0,
        "single-root loop-carried pointer PHI must be Push-SSBO eligible"
    );
    let out_ok = emit_spirv_bda(&lir_ok, &caps, &opts).expect("emit loop pointer phi");
    check_spv_valid(&out_ok.words, "push_ssbo_loop_ptr_phi");

    let m_null = build_loop_module(true);
    let lir_null = air2_lower::lower_air_to_lir(
        &m_null,
        "loop_ptr_phi",
        Some(ShaderStageKind::Compute),
        &opts,
    )
    .expect("lower null loop pointer phi");
    assert_eq!(
        lir_null.push_ssbo_mask & 1u32,
        0,
        "pointer PHI with null incoming arm must be disqualified from Push-SSBO"
    );
    let out_null = emit_spirv_bda(&lir_null, &caps, &opts).expect("emit null loop pointer phi");
    check_spv_valid(&out_null.words, "push_ssbo_null_ptr_phi");
}

#[test]
fn push_ssbo_gep_uses_32bit_umin_and_preserves_64bit_child_cancellation() {
    use crate::spv::{GLSL_UMIN, OP_EXT_INST, OP_S_CONVERT};

    let i32_ty = LirType::Int {
        bits: 32,
        signed: true,
    };
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };

    let make_prog = |with_neg_child: bool| -> LirProgram {
        let bindings = vec![
            LirBinding {
                root: RootId(0),
                group: 0,
                binding: 0,
                space: PtrSpace::Device,
                read_only: true,
                atomic: false,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
                push_ssbo_eligible: true,
                push_ssbo_kind: PushSsboKind::U32,
            },
            LirBinding {
                root: RootId(1),
                group: 0,
                binding: 1,
                space: PtrSpace::Device,
                read_only: false,
                atomic: false,
                elem_kind: StorageElemKind::U32,
                immediate_bytes: None,
                push_ssbo_eligible: true,
                push_ssbo_kind: PushSsboKind::U32,
            },
        ];
        let params = vec![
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
        ];
        let mut consts = BTreeMap::new();
        consts.insert(
            LirValId(6),
            (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
        );
        consts.insert(
            LirValId(5),
            (
                i32_ty.clone(),
                LirConst::Int {
                    bits: 32,
                    value: (-1i32) as u64,
                },
            ),
        );
        let mut insts = vec![
            LirInst::ReadBuiltin {
                result: LirValId(3),
                ty: LirType::Vec {
                    elem: std::sync::Arc::new(u32_ty.clone()),
                    len: 3,
                },
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ExtractElement {
                result: LirValId(4),
                ty: i32_ty.clone(),
                vec: LirValId(3),
                index: LirValId(6),
            },
            LirInst::Gep {
                result: LirValId(10),
                base: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(4)],
            },
        ];
        let load_ptr = if with_neg_child {
            insts.push(LirInst::Gep {
                result: LirValId(11),
                base: LirPtr {
                    val: LirValId(10),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(5)],
            });
            LirValId(11)
        } else {
            LirValId(10)
        };
        insts.push(LirInst::Load {
            result: LirValId(12),
            ty: u32_ty.clone(),
            ptr: LirPtr {
                val: load_ptr,
                space: PtrSpace::Device,
                root: PtrRoot::Arg(RootId(0)),
                const_offset: None,
                align_mul: 4,
                align_off: 0,
                access: PtrAccess::ReadOnly,
            },
            align: 4,
            atomic: false,
            atomic_sem: LirAtomicSem::RELAXED,
        });
        insts.push(LirInst::Store {
            ptr: LirPtr {
                val: LirValId(2),
                space: PtrSpace::Device,
                root: PtrRoot::Arg(RootId(1)),
                const_offset: Some(0),
                align_mul: 4,
                align_off: 0,
                access: PtrAccess::ReadWrite,
            },
            val: LirValId(12),
            align: 4,
            atomic: false,
            atomic_sem: LirAtomicSem::RELAXED,
        });
        insts.push(LirInst::Return { val: None });
        let mut p = make_minimal_compute_prog(
            "push_ssbo_gep_test",
            bindings,
            air2_lower::LirGraphicsMeta::default(),
            params,
            consts,
            insts,
        );
        p.push_ssbo_mask = 0b11;
        p
    };

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let out_direct = emit_spirv_bda(&make_prog(false), &caps, &opts).expect("emit direct 32b gep");
    check_spv_valid(&out_direct.words, "push_ssbo_32bit_umin_direct");
    let mut has_umin = false;
    let mut sconvert_cnt = 0usize;
    let mut i = 5;
    while i < out_direct.words.len() {
        let wc = (out_direct.words[i] >> 16) as usize;
        let op = (out_direct.words[i] & 0xFFFF) as u16;
        if op == OP_EXT_INST && wc >= 5 && out_direct.words[i + 4] == GLSL_UMIN {
            has_umin = true;
        }
        if op == OP_S_CONVERT {
            sconvert_cnt += 1;
        }
        i += wc.max(1);
    }
    assert!(has_umin, "direct 32-bit Push-SSBO GEP should emit GLSL_UMIN");
    assert_eq!(
        sconvert_cnt, 0,
        "direct 32-bit Push-SSBO GEP must not sign-extend to 64-bit"
    );

    let out_child =
        emit_spirv_bda(&make_prog(true), &caps, &opts).expect("emit neg child 64b gep");
    check_spv_valid(&out_child.words, "push_ssbo_child_gep_64bit_cancel");
    assert!(
        contains_opcode(&out_child.words, OP_S_CONVERT),
        "child GEP with negative offset must preserve exact 64-bit cancellation"
    );
}

#[test]
fn byte_in_u32_push_ssbo_quad_coalesce_uses_six_shuffles() {
    use crate::spv::OP_GROUP_NON_UNIFORM_SHUFFLE_XOR;

    let u8_ty = LirType::Int {
        bits: 8,
        signed: false,
    };
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let dev_ptr = LirType::Ptr {
        space: PtrSpace::Device,
    };
    let bindings = vec![LirBinding {
        root: RootId(0),
        group: 0,
        binding: 0,
        space: PtrSpace::Device,
        read_only: false,
        atomic: false,
        elem_kind: StorageElemKind::U32,
        immediate_bytes: None,
        push_ssbo_eligible: true,
        push_ssbo_kind: PushSsboKind::ByteInU32,
    }];
    let params = vec![LirParam {
        value: LirValId(1),
        ty: dev_ptr,
        kind: LirParamKind::Binding(RootId(0)),
    }];
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(5),
        (
            u8_ty.clone(),
            LirConst::Int {
                bits: 8,
                value: 0x5A,
            },
        ),
    );
    let mut prog = make_minimal_compute_prog(
        "byte_in_u32_quad_6shfl",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        params,
        consts,
        vec![
            LirInst::ReadBuiltin {
                result: LirValId(2),
                ty: LirType::Vec {
                    elem: std::sync::Arc::new(u32_ty.clone()),
                    len: 3,
                },
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ExtractElement {
                result: LirValId(3),
                ty: u32_ty,
                vec: LirValId(2),
                index: LirValId(6),
            },
            LirInst::Gep {
                result: LirValId(4),
                base: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(0),
                    align_mul: 1,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                source_elem_ty: u8_ty,
                source_elem_size: 1,
                indices: vec![LirValId(3)],
            },
            LirInst::Store {
                ptr: LirPtr {
                    val: LirValId(4),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 1,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(5),
                align: 1,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    prog.push_ssbo_mask = 1u32;

    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_storage_8bit = false;
    caps.has_int8 = true;
    caps.has_robust_buffer_access2 = true;
    caps.subgroup_size = 64;
    caps.subgroup_ops =
        air2_core::SUBGROUP_BASIC | air2_core::SUBGROUP_BALLOT | air2_core::SUBGROUP_SHUFFLE;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);

    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit ByteInU32 6-shuffle store");
    check_spv_valid(&out.words, "byte_in_u32_quad_6shfl");
    let mut shfl_cnt = 0usize;
    let mut i = 5;
    while i < out.words.len() {
        let wc = (out.words[i] >> 16) as usize;
        let op = (out.words[i] & 0xFFFF) as u16;
        if op == OP_GROUP_NON_UNIFORM_SHUFFLE_XOR {
            shfl_cnt += 1;
        }
        i += wc.max(1);
    }
    assert_eq!(
        shfl_cnt, 6,
        "30-bit ByteInU32 quad coalescing should emit 6 ShuffleXor ops (got {shfl_cnt})"
    );
}

#[test]
fn dyn_tg_vec_load_store_coalesces_bounds_checks() {
    use crate::spv::OP_SELECTION_MERGE;

    let count_sel_merges = |vec_len: u8| -> usize {
        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        let vec_f32 = LirType::Vec {
            elem: std::sync::Arc::new(LirType::F32),
            len: vec_len,
        };
        let vec_bytes = u32::from(vec_len) * 4;
        let tg_ptr = LirType::Ptr {
            space: PtrSpace::Workgroup,
        };
        let mut consts = BTreeMap::new();
        consts.insert(
            LirValId(6),
            (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
        );
        let mut prog = make_minimal_compute_prog(
            "dyn_tg_vec_coalesce",
            Vec::new(),
            air2_lower::LirGraphicsMeta::default(),
            vec![LirParam {
                value: LirValId(1),
                ty: tg_ptr,
                kind: LirParamKind::TgSlot {
                    slot: 0,
                    root: RootId(0),
                },
            }],
            consts,
            vec![
                LirInst::ReadBuiltin {
                    result: LirValId(2),
                    ty: LirType::Vec {
                        elem: std::sync::Arc::new(u32_ty.clone()),
                        len: 3,
                    },
                    builtin: AirBuiltin::LocalInvocationId,
                },
                LirInst::ExtractElement {
                    result: LirValId(3),
                    ty: u32_ty,
                    vec: LirValId(2),
                    index: LirValId(6),
                },
                LirInst::Gep {
                    result: LirValId(4),
                    base: LirPtr {
                        val: LirValId(1),
                        space: PtrSpace::Workgroup,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: Some(0),
                        align_mul: vec_bytes,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    source_elem_ty: vec_f32.clone(),
                    source_elem_size: vec_bytes,
                    indices: vec![LirValId(3)],
                },
                LirInst::Load {
                    result: LirValId(5),
                    ty: vec_f32.clone(),
                    ptr: LirPtr {
                        val: LirValId(4),
                        space: PtrSpace::Workgroup,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: None,
                        align_mul: vec_bytes,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    align: vec_bytes,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Store {
                    ptr: LirPtr {
                        val: LirValId(4),
                        space: PtrSpace::Workgroup,
                        root: PtrRoot::Arg(RootId(0)),
                        const_offset: None,
                        align_mul: vec_bytes,
                        align_off: 0,
                        access: PtrAccess::ReadWrite,
                    },
                    val: LirValId(5),
                    align: vec_bytes,
                    atomic: false,
                    atomic_sem: LirAtomicSem::RELAXED,
                },
                LirInst::Return { val: None },
            ],
        );
        prog.tg_slots.push(LirTgSlot {
            slot: 0,
            elem_size: vec_bytes,
            elem_align: vec_bytes,
            alloc_bytes: 0,
            atomic: false,
        });

        let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
        let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
        let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit DynTg vec load/store");
        check_spv_valid(&out.words, "dyn_tg_vec_coalesce");

        let mut sel_merges = 0usize;
        let mut i = 5;
        while i < out.words.len() {
            let wc = (out.words[i] >> 16) as usize;
            let op = (out.words[i] & 0xFFFF) as u16;
            if op == OP_SELECTION_MERGE {
                sel_merges += 1;
            }
            i += wc.max(1);
        }
        sel_merges
    };

    let merges_v2 = count_sel_merges(2);
    let merges_v4 = count_sel_merges(4);
    assert_eq!(
        merges_v2, merges_v4,
        "aligned DynTg vec2 and vec4 load+store must coalesce to the same bounds-check branch count ({merges_v2} vs {merges_v4})"
    );
    assert!(
        merges_v4 <= 4,
        "aligned DynTg vec4 load+store should emit <= 4 OpSelectionMerge total (got {merges_v4})"
    );
}
