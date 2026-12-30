// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for Push-SSBO 32-bit saturating GEPs, 64-bit cancellation,
//! 6-shuffle `ByteInU32` quad coalescing, and coalesced Workgroup vector ops.

use std::collections::BTreeMap;
use std::sync::Arc;

use air2_core::air_ir::AirBuiltin;
use air2_core::caps::{TargetCaps, TargetProfile};
use air2_lower::{
    AirLowerOptions, LirAtomicSem, LirBinding, LirCastOp, LirCmpPred, LirConst, LirInst, LirParam,
    LirParamKind, LirProgram, LirPtr, LirTgSlot, LirType, LirValId, PointerModel, PtrAccess,
    PtrRoot, PtrSpace, PushSsboKind, RootId, StorageElemKind,
};

use crate::emit_spirv_bda;
use crate::push_ssbo_gep::OOB_BYTES_U64;
use crate::spv::{
    GLSL_UMIN, OP_CONSTANT, OP_EXT_INST, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, OP_I_ADD,
    OP_SELECTION_MERGE, OP_S_CONVERT,
};
use crate::tests::{check_spv_valid, contains_opcode, make_minimal_compute_prog};

fn spirv_has_u32_const(words: &[u32], needle: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_CONSTANT && wc == 4 && words[i + 3] == needle {
            return true;
        }
        i += wc.max(1);
    }
    false
}

fn spirv_iadd_uses_u64_const(words: &[u32], needle: u64) -> bool {
    let lo = needle as u32;
    let hi = (needle >> 32) as u32;
    let mut const_ids = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_CONSTANT && wc == 5 && words[i + 3] == lo && words[i + 4] == hi {
            const_ids.push(words[i + 2]);
        }
        i += wc.max(1);
    }
    if const_ids.is_empty() {
        return false;
    }
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_I_ADD
            && wc == 5
            && (const_ids.contains(&words[i + 3]) || const_ids.contains(&words[i + 4]))
        {
            return true;
        }
        i += wc.max(1);
    }
    false
}

fn spirv_has_u64_const(words: &[u32], needle: u64) -> bool {
    let lo = needle as u32;
    let hi = (needle >> 32) as u32;
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_CONSTANT && wc == 5 && words[i + 3] == lo && words[i + 4] == hi {
            return true;
        }
        i += wc.max(1);
    }
    false
}

fn spirv_has_glsl_umin(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_EXT_INST && wc >= 5 && words[i + 4] == GLSL_UMIN {
            return true;
        }
        i += wc.max(1);
    }
    false
}

fn spirv_count_opcode(words: &[u32], target_op: u16) -> usize {
    let mut cnt = 0;
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == target_op {
            cnt += 1;
        }
        i += wc.max(1);
    }
    cnt
}

fn push_ssbo_caps_and_opts() -> (TargetCaps, AirLowerOptions) {
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    (caps, opts)
}

#[test]
fn push_ssbo_gep_uses_32bit_umin_and_preserves_64bit_child_cancellation() {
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
                    elem: Arc::new(u32_ty.clone()),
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

    let (caps, opts) = push_ssbo_caps_and_opts();

    let out_direct = emit_spirv_bda(&make_prog(false), &caps, &opts).expect("emit direct 32b gep");
    check_spv_valid(&out_direct.words, "push_ssbo_32bit_umin_direct");
    assert!(
        spirv_has_glsl_umin(&out_direct.words),
        "direct 32-bit Push-SSBO GEP should emit GLSL_UMIN"
    );
    assert_eq!(
        spirv_count_opcode(&out_direct.words, OP_S_CONVERT),
        0,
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
fn push_ssbo_gep_negative_const_base_cancels_with_positive_zext_child() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let i32_ty = LirType::Int {
        bits: 32,
        signed: true,
    };
    let u64_ty = LirType::Int {
        bits: 64,
        signed: false,
    };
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
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(7),
        (
            i32_ty.clone(),
            LirConst::Int {
                bits: 32,
                value: (-1i32) as u64,
            },
        ),
    );
    consts.insert(
        LirValId(8),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    // p = gep a, -1 (BytesU64(-4)); q = gep p, zext(gid.x + 1) -> must stay 64-bit, never clamp -4 to u32::MAX.
    let mut prog = make_minimal_compute_prog(
        "neg_const_base_zext_child",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        vec![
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
        ],
        consts,
        vec![
            LirInst::ReadBuiltin {
                result: LirValId(3),
                ty: LirType::Vec {
                    elem: Arc::new(u32_ty.clone()),
                    len: 3,
                },
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ExtractElement {
                result: LirValId(4),
                ty: u32_ty.clone(),
                vec: LirValId(3),
                index: LirValId(6),
            },
            LirInst::BinOp {
                result: LirValId(5),
                ty: u32_ty.clone(),
                op: air2_lower::LirBinOp::Add,
                lhs: LirValId(4),
                rhs: LirValId(8),
            },
            LirInst::Cast {
                result: LirValId(9),
                ty: u64_ty,
                op: LirCastOp::ZExt,
                operand: LirValId(5),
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
                indices: vec![LirValId(7)],
            },
            LirInst::Gep {
                result: LirValId(11),
                base: LirPtr {
                    val: LirValId(10),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(-4),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(9)],
            },
            LirInst::Load {
                result: LirValId(12),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(11),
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
                val: LirValId(12),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    prog.push_ssbo_mask = 0b11;

    let (caps, opts) = push_ssbo_caps_and_opts();
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit neg const base + zext child");
    check_spv_valid(&out.words, "neg_const_base_zext_child");
    assert!(
        spirv_has_u64_const(&out.words, (-4i64) as u64),
        "negative constant base (-4) must stay exact 64-bit so zext(i + 1) cancels to 4*i"
    );
    assert!(
        spirv_iadd_uses_u64_const(&out.words, (-4i64) as u64),
        "64-bit OpIAdd must consume the -4 byte base directly instead of saturating to u32::MAX"
    );
    assert!(
        !spirv_has_u32_const(&out.words, u32::MAX),
        "negative constant base must not be clamped to u32::MAX saturating OOB sentinel"
    );
    assert!(
        !spirv_has_glsl_umin(&out.words),
        "negative constant base child GEP must not clamp base to 32-bit saturating sentinel"
    );
}

#[test]
fn push_ssbo_oob_u64_promotion_uses_midrange_sentinel_and_grandchild_neg_gep_stays_64bit() {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let i32_ty = LirType::Int {
        bits: 32,
        signed: true,
    };
    let u64_ty = LirType::Int {
        bits: 64,
        signed: false,
    };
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

    // Part A: SatElemsU32 promoted to BytesU64 via Select with a BytesU64 arm must map OOB to
    // OOB_BYTES_U64 (1 << 62), never u64::MAX (which wraps to byte 0 on subsequent 64-bit adds).
    let mut consts_a = BTreeMap::new();
    consts_a.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts_a.insert(
        LirValId(7),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 4 }),
    );
    let mut prog_a = make_minimal_compute_prog(
        "oob_u64_sentinel_no_wrap",
        bindings.clone(),
        air2_lower::LirGraphicsMeta::default(),
        vec![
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
        ],
        consts_a,
        vec![
            LirInst::ReadBuiltin {
                result: LirValId(3),
                ty: LirType::Vec {
                    elem: Arc::new(u32_ty.clone()),
                    len: 3,
                },
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ExtractElement {
                result: LirValId(4),
                ty: u32_ty.clone(),
                vec: LirValId(3),
                index: LirValId(6),
            },
            LirInst::Cmp {
                result: LirValId(5),
                pred: LirCmpPred::IUgt,
                lhs: LirValId(4),
                rhs: LirValId(7),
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
            LirInst::Select {
                result: LirValId(11),
                ty: dev_ptr.clone(),
                cond: LirValId(5),
                true_val: LirValId(10),
                false_val: LirValId(1),
            },
            LirInst::Load {
                result: LirValId(12),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(11),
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
                val: LirValId(12),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    prog_a.push_ssbo_mask = 0b11;

    let (caps, opts) = push_ssbo_caps_and_opts();
    let out_a = emit_spirv_bda(&prog_a, &caps, &opts).expect("emit oob u64 sentinel");
    check_spv_valid(&out_a.words, "oob_u64_sentinel_no_wrap");
    assert!(
        spirv_has_u64_const(&out_a.words, OOB_BYTES_U64),
        "SatElemsU32 -> BytesU64 OOB promotion must use OOB_BYTES_U64 (1 << 62)"
    );
    assert!(
        !spirv_has_u64_const(&out_a.words, u64::MAX),
        "SatElemsU32 -> BytesU64 OOB promotion must never use u64::MAX (wraps to 0 on +delta)"
    );

    // Part B: Negative grandchild GEP (p1 = gep a, zext(i); p2 = gep p1, +1; p3 = gep p2, -1)
    // must propagate used_in_neg_child_gep backward through p2 to p1 so p1 stays exact 64-bit.
    let mut consts_b = BTreeMap::new();
    consts_b.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts_b.insert(
        LirValId(7),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts_b.insert(
        LirValId(8),
        (
            i32_ty,
            LirConst::Int {
                bits: 32,
                value: (-1i32) as u64,
            },
        ),
    );
    let mut prog_b = make_minimal_compute_prog(
        "grandchild_neg_gep_cancel",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        vec![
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
        ],
        consts_b,
        vec![
            LirInst::ReadBuiltin {
                result: LirValId(3),
                ty: LirType::Vec {
                    elem: Arc::new(u32_ty.clone()),
                    len: 3,
                },
                builtin: AirBuiltin::GlobalInvocationId,
            },
            LirInst::ExtractElement {
                result: LirValId(4),
                ty: u32_ty.clone(),
                vec: LirValId(3),
                index: LirValId(6),
            },
            LirInst::Cast {
                result: LirValId(9),
                ty: u64_ty,
                op: LirCastOp::ZExt,
                operand: LirValId(4),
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
                indices: vec![LirValId(9)],
            },
            LirInst::Gep {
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
                indices: vec![LirValId(7)],
            },
            LirInst::Gep {
                result: LirValId(12),
                base: LirPtr {
                    val: LirValId(11),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadOnly,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(8)],
            },
            LirInst::Load {
                result: LirValId(13),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(12),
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
                val: LirValId(13),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    prog_b.push_ssbo_mask = 0b11;

    let out_b = emit_spirv_bda(&prog_b, &caps, &opts).expect("emit grandchild neg gep");
    check_spv_valid(&out_b.words, "grandchild_neg_gep_cancel");
    assert!(
        !spirv_has_glsl_umin(&out_b.words),
        "grandchild negative GEP must propagate backward through parent GEP so p1 stays 64-bit"
    );
    assert!(
        contains_opcode(&out_b.words, OP_I_ADD),
        "grandchild negative GEP must keep 64-bit byte addition"
    );
}

#[test]
fn byte_in_u32_push_ssbo_quad_coalesce_uses_six_shuffles() {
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
                    elem: Arc::new(u32_ty.clone()),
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
    let shfl_cnt = spirv_count_opcode(&out.words, OP_GROUP_NON_UNIFORM_SHUFFLE_XOR);
    assert_eq!(
        shfl_cnt, 6,
        "30-bit ByteInU32 quad coalescing should emit 6 ShuffleXor ops (got {shfl_cnt})"
    );
}

#[test]
fn dyn_tg_vec_load_store_coalesces_bounds_checks() {
    let count_sel_merges = |vec_len: u8| -> usize {
        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        let vec_f32 = LirType::Vec {
            elem: Arc::new(LirType::F32),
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
                        elem: Arc::new(u32_ty.clone()),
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
        spirv_count_opcode(&out.words, OP_SELECTION_MERGE)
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
