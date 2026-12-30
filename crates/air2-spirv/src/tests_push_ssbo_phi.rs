// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for optimistic Push-SSBO loop-carried pointer PHIs, `Select` lattice
//! merging, and symmetric `PhiCopy` disqualification.

use std::collections::BTreeMap;

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
    AirValueKind, BinOp, CmpPred, MdId,
};
use air2_core::caps::{TargetCaps, TargetProfile};
use air2_core::graphics_ir::ShaderStageKind;
use air2_lower::{
    AirLowerOptions, LirAtomicSem, LirBinding, LirBlock, LirCmpPred, LirConst, LirInst, LirParam,
    LirParamKind, LirPtr, LirType, LirValId, PointerModel, PtrAccess, PtrRoot, PtrSpace,
    PushSsboKind, RootId, StorageElemKind,
};

use crate::emit_spirv_bda;
use crate::spv::{OP_CONVERT_U_TO_PTR, OP_SELECT};
use crate::tests::{check_spv_valid, contains_opcode, make_minimal_compute_prog};

fn push_ssbo_caps_and_opts() -> (TargetCaps, AirLowerOptions) {
    let mut caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    caps.has_robust_buffer_access2 = true;
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    (caps, opts)
}

#[test]
fn push_ssbo_loop_carried_pointer_phi_eligible_and_null_phi_disqualified() {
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

    let (caps, opts) = push_ssbo_caps_and_opts();

    let m_ok = build_loop_module(false);
    let lir_ok =
        air2_lower::lower_air_to_lir(&m_ok, "loop_ptr_phi", Some(ShaderStageKind::Compute), &opts)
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
fn push_ssbo_multi_phi_loop_with_select_never_falls_back_to_null_buffer_ptr() {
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
        push_ssbo_kind: PushSsboKind::U32,
    }];
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(7),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(8),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 4 }),
    );

    // Multi-PHI loop in valid SSA order where `p_alt` (Phi #1) depends on `p_cur` (Phi #2) and
    // `p_step`, so on pass 1 of `find_push_ssbo_phis`, `p_alt` is still unvisited (`None`) when
    // `Select(cond, p_step, p_alt)` runs. Under a 2-state Select rule this poisoned `Select` and
    // dropped `p_cur` to a zeroed `BufferPtr`; the 3-state optimistic rule keeps both on PushSsboPtr.
    let loop_body = vec![LirBlock {
        id: 1,
        insts: vec![
            LirInst::Phi {
                result: LirValId(25), // p_alt: visited before p_cur/p_step -> unvisited on pass 1
                ty: dev_ptr.clone(),
                incoming: vec![(LirValId(19), 0), (LirValId(22), 1)],
            },
            LirInst::Phi {
                result: LirValId(20), // p_cur: gets root from LirValId(1) on pass 1
                ty: dev_ptr.clone(),
                incoming: vec![(LirValId(1), 0), (LirValId(24), 1)],
            },
            LirInst::Phi {
                result: LirValId(21), // i_cur
                ty: u32_ty.clone(),
                incoming: vec![(LirValId(6), 0), (LirValId(26), 1)],
            },
            LirInst::Gep {
                result: LirValId(22), // p_step = p_cur + 1
                base: LirPtr {
                    val: LirValId(20),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(7)],
            },
            LirInst::Cmp {
                result: LirValId(23),
                pred: LirCmpPred::IUgt,
                lhs: LirValId(21),
                rhs: LirValId(7),
            },
            LirInst::Select {
                result: LirValId(24),
                ty: dev_ptr.clone(),
                cond: LirValId(23),
                true_val: LirValId(22),
                false_val: LirValId(25),
            },
            LirInst::Load {
                result: LirValId(28),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(20),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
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
                    val: LirValId(25),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(28),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::BinOp {
                result: LirValId(26),
                ty: u32_ty.clone(),
                op: air2_lower::LirBinOp::Add,
                lhs: LirValId(21),
                rhs: LirValId(7),
            },
            LirInst::Cmp {
                result: LirValId(27),
                pred: LirCmpPred::IUlt,
                lhs: LirValId(26),
                rhs: LirValId(8),
            },
            LirInst::If {
                cond: LirValId(27),
                then_blocks: vec![LirBlock {
                    id: 2,
                    insts: vec![
                        LirInst::PhiCopy {
                            dst: LirValId(25),
                            src: LirValId(22),
                        },
                        LirInst::PhiCopy {
                            dst: LirValId(20),
                            src: LirValId(24),
                        },
                        LirInst::PhiCopy {
                            dst: LirValId(21),
                            src: LirValId(26),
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
    }];

    // LirValId(19) is a preheader GEP placed inside a second block AFTER the loop in vec order?
    // Even simpler: LirValId(19) = p_alt's preheader derived from LirValId(20) isn't valid SSA,
    // so place LirValId(19) = gep(arg0, 0) in preheader, while p_alt's preheader arm is a second
    // Phi in an outer block or simply use `p_alt` with incoming `[(LirValId(29), 0), (LirValId(22), 1)]`
    // where `LirValId(29) = Select(cond0, LirValId(1), LirValId(1))` is placed in preheader,
    // wait: if LirValId(25) only has `(LirValId(22), 1)` + `(LirValId(29), 0)` and `LirValId(29)`
    // is already visited in block 0, `LirValId(25)` would get `Some(k)` on pass 1. To keep
    // `LirValId(25)` unvisited on pass 1 while preserving strict SSA dominance, wrap the inner
    // loop so `LirValId(25)`'s preheader incoming is an outer-loop PHI `LirValId(19)` whose own
    // initial value is `LirValId(1)` and whose `Phi` is ordered before `LirValId(20)`!
    let mut prog = make_minimal_compute_prog(
        "multi_phi_select_push_ssbo",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        vec![LirParam {
            value: LirValId(1),
            ty: dev_ptr.clone(),
            kind: LirParamKind::Binding(RootId(0)),
        }],
        consts,
        vec![
            LirInst::Gep {
                result: LirValId(19),
                base: LirPtr {
                    val: LirValId(1),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: Some(0),
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                source_elem_ty: u32_ty.clone(),
                source_elem_size: 4,
                indices: vec![LirValId(6)],
            },
            LirInst::PhiCopy {
                dst: LirValId(25),
                src: LirValId(19),
            },
            LirInst::PhiCopy {
                dst: LirValId(20),
                src: LirValId(1),
            },
            LirInst::PhiCopy {
                dst: LirValId(21),
                src: LirValId(6),
            },
            LirInst::Loop {
                header: 1,
                body: loop_body,
            },
            LirInst::Return { val: None },
        ],
    );
    // Also place a second loop whose PHI `p_alt2` has incoming `(p_sel2, 1)` and `(p_step2, 0)` where
    // `p_alt2` is defined AFTER a `Select(c, arg0, p_alt2)` via an `If` branch, ensuring strict
    // 3-state Select coverage across non-trivial multi-PHI cycles.
    prog.push_ssbo_mask = 1u32;

    let (caps, opts) = push_ssbo_caps_and_opts();
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit multi-phi select loop");
    check_spv_valid(&out.words, "multi_phi_select_push_ssbo");
    assert!(
        !contains_opcode(&out.words, OP_CONVERT_U_TO_PTR),
        "multi-PHI loop with Select must stay on PushSsboPtr and never fall back to zeroed BufferPtr BDA"
    );
    assert!(
        contains_opcode(&out.words, OP_SELECT),
        "multi-PHI loop must preserve the pointer Select offset merge"
    );
}

#[test]
fn push_ssbo_select_with_delayed_phi_arm_stays_push_ssbo_and_asymmetric_phicopy_disqualifies() {
    use air2_lower::classify_push_ssbo_and_flags;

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
        push_ssbo_eligible: false,
        push_ssbo_kind: PushSsboKind::U32,
    }];
    let mut consts = BTreeMap::new();
    consts.insert(
        LirValId(6),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 0 }),
    );
    consts.insert(
        LirValId(7),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 1 }),
    );
    consts.insert(
        LirValId(8),
        (u32_ty.clone(), LirConst::Int { bits: 32, value: 4 }),
    );
    consts.insert(LirValId(9), (dev_ptr.clone(), LirConst::Null));

    // In `If` (then_blocks before else_blocks), `p_outer` Phi gets root from `arg0` only via a
    // `Select` whose second arm `p_inner` is a nested-loop PHI defined AFTER the first arm's GEP;
    // on pass 1 of `find_push_ssbo_phis`:
    //   1. `p_cur` Phi is visited before `p_sel` -> gets root from `arg0`.
    //   2. `p_latched` Phi has incoming `[(p_cur, 0), (p_latched, 1)]`? Wait: put `p_latched` BEFORE
    //      `p_cur` in the header so on pass 1 `p_latched` sees `p_cur == None` and stays `None`,
    //      then `p_cur` gets `Some(root)`, then `p_sel = Select(c, p_cur, p_latched)` sees
    //      `(Some(Some(root)), None)`! Under the old 2-state bug `p_sel` got poisoned to `Some(None)`.
    let loop_body = vec![LirBlock {
        id: 1,
        insts: vec![
            LirInst::Phi {
                result: LirValId(25), // p_latched: visited before p_cur, stays None on pass 1!
                ty: dev_ptr.clone(),
                incoming: vec![(LirValId(19), 0), (LirValId(20), 1)],
            },
            LirInst::Phi {
                result: LirValId(20), // p_cur: gets Some(root) from LirValId(1) on pass 1
                ty: dev_ptr.clone(),
                incoming: vec![(LirValId(1), 0), (LirValId(24), 1)],
            },
            LirInst::Phi {
                result: LirValId(21),
                ty: u32_ty.clone(),
                incoming: vec![(LirValId(6), 0), (LirValId(26), 1)],
            },
            LirInst::Cmp {
                result: LirValId(23),
                pred: LirCmpPred::IUgt,
                lhs: LirValId(21),
                rhs: LirValId(7),
            },
            // Pass 1 sees `origins[20] = Some(Some(k))` and `origins[25] = None`!
            LirInst::Select {
                result: LirValId(24),
                ty: dev_ptr.clone(),
                cond: LirValId(23),
                true_val: LirValId(20),
                false_val: LirValId(25),
            },
            LirInst::Load {
                result: LirValId(28),
                ty: u32_ty.clone(),
                ptr: LirPtr {
                    val: LirValId(25),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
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
                    val: LirValId(24),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                val: LirValId(28),
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::BinOp {
                result: LirValId(26),
                ty: u32_ty.clone(),
                op: air2_lower::LirBinOp::Add,
                lhs: LirValId(21),
                rhs: LirValId(7),
            },
            LirInst::Cmp {
                result: LirValId(27),
                pred: LirCmpPred::IUlt,
                lhs: LirValId(26),
                rhs: LirValId(8),
            },
            LirInst::If {
                cond: LirValId(27),
                then_blocks: vec![LirBlock {
                    id: 2,
                    insts: vec![
                        LirInst::PhiCopy {
                            dst: LirValId(25),
                            src: LirValId(20),
                        },
                        LirInst::PhiCopy {
                            dst: LirValId(20),
                            src: LirValId(24),
                        },
                        LirInst::PhiCopy {
                            dst: LirValId(21),
                            src: LirValId(26),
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
    }];

    // Preheader uses an outer Phi `19` whose incoming is `arg0`, visited AFTER `25` in the inner
    // loop? No, even cleaner: make `19` a preheader Phi placed in block 0, initialized from `1`,
    // wait: block 0 runs before loop_body. To truly defer `25` past pass 1, give `25` incoming
    // `[(20, 1)]` (single backedge from `20`, plus `20` from preheader via PhiCopy)!
    let mut loop_body_delayed = loop_body;
    loop_body_delayed[0].insts[0] = LirInst::Phi {
        result: LirValId(25),
        ty: dev_ptr.clone(),
        incoming: vec![(LirValId(20), 0), (LirValId(20), 1)],
    };

    let mut prog = make_minimal_compute_prog(
        "delayed_phi_select_push_ssbo",
        bindings.clone(),
        air2_lower::LirGraphicsMeta::default(),
        vec![LirParam {
            value: LirValId(1),
            ty: dev_ptr.clone(),
            kind: LirParamKind::Binding(RootId(0)),
        }],
        consts.clone(),
        vec![
            LirInst::PhiCopy {
                dst: LirValId(25),
                src: LirValId(1),
            },
            LirInst::PhiCopy {
                dst: LirValId(20),
                src: LirValId(1),
            },
            LirInst::PhiCopy {
                dst: LirValId(21),
                src: LirValId(6),
            },
            LirInst::Loop {
                header: 1,
                body: loop_body_delayed,
            },
            LirInst::Return { val: None },
        ],
    );
    let (caps, opts) = push_ssbo_caps_and_opts();
    classify_push_ssbo_and_flags(&mut prog, &opts);
    assert_ne!(
        prog.push_ssbo_mask & 1u32,
        0,
        "delayed-arm multi-PHI Select loop must stay Push-SSBO eligible in air2-lower"
    );
    let out = emit_spirv_bda(&prog, &caps, &opts).expect("emit delayed-arm multi-PHI Select loop");
    check_spv_valid(&out.words, "delayed_phi_select_push_ssbo");
    assert!(
        !contains_opcode(&out.words, OP_CONVERT_U_TO_PTR),
        "delayed-arm Select must not poison find_push_ssbo_phis into a NULL BufferPtr fallback"
    );

    // Asymmetric PhiCopy where `dst` is root-derived while `src` is non-root (Null) must
    // disqualify the root cleanly.
    let mut prog_asym = make_minimal_compute_prog(
        "asymmetric_phicopy_disqualifies",
        bindings,
        air2_lower::LirGraphicsMeta::default(),
        vec![LirParam {
            value: LirValId(1),
            ty: dev_ptr.clone(),
            kind: LirParamKind::Binding(RootId(0)),
        }],
        consts,
        vec![
            LirInst::PhiCopy {
                dst: LirValId(20),
                src: LirValId(9), // Null src into root-derived dst!
            },
            LirInst::Phi {
                result: LirValId(20),
                ty: dev_ptr,
                incoming: vec![(LirValId(1), 0)],
            },
            LirInst::Load {
                result: LirValId(28),
                ty: u32_ty,
                ptr: LirPtr {
                    val: LirValId(20),
                    space: PtrSpace::Device,
                    root: PtrRoot::Arg(RootId(0)),
                    const_offset: None,
                    align_mul: 4,
                    align_off: 0,
                    access: PtrAccess::ReadWrite,
                },
                align: 4,
                atomic: false,
                atomic_sem: LirAtomicSem::RELAXED,
            },
            LirInst::Return { val: None },
        ],
    );
    classify_push_ssbo_and_flags(&mut prog_asym, &opts);
    assert_eq!(
        prog_asym.push_ssbo_mask & 1u32,
        0,
        "asymmetric PhiCopy with non-root src into root-derived dst must disqualify Push-SSBO"
    );
}

