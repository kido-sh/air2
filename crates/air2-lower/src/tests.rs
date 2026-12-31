// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for `air2-lower` shared analyses, pointer provenance, TG reflection, and LIR.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use air2_core::air_ir::{
    AirBasicBlock, AirBuiltin, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
    AirValueKind, BinOp, CastOp, MdId, TypeId, ValueId,
};
use air2_core::caps::{TargetCaps, TargetProfile};
use air2_core::error::AirError;
use air2_core::graphics_ir::{parse_air_entry, ShaderStageKind};

use crate::lir_types::{lower_air_type, lower_air_type_cached, LirTypeCache};
use crate::{
    build_val_def_inst, collect_agg_ptr_field_offsets, collect_agg_ptr_paths,
    compute_i64_needs_hi, compute_ptr_align4, compute_ptr_align_mod, inspect_air_dynamic_tg_slots,
    is_i64_provably_zero_hi, lir_type_layout, lower_air_to_lir, prepare_program,
    prescan_graphics_resources, prescan_memory_usage, propagate_ptr_provenance, ranges_overlap,
    resolved_dyn_tg_alloc_bytes, type_contains_pointer, type_has_subword_stores, AirLowerOptions,
    ConstOffset, LirBarrierFlags, LirBarrierScope, LirEmitter, LirInst, LirModule, LirParamKind,
    LirSubgroupKind, LirSubgroupScope, LocalId, PointerModel, PtrBase, PtrMergeOps,
    PtrProvenanceState, PtrSpace, RootId, StorageElemKind, TypeContainsPtrCache,
};

fn empty_air_module() -> AirModule {
    AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: String::new(),
        data_layout: String::new(),
    }
}

fn build_out_of_order_dyn_tg_module() -> AirModule {
    let mut m = empty_air_module();
    let ty_void = m.types.len();
    m.types.push(AirType::Void);
    let ty_i32 = m.types.len();
    m.types.push(AirType::Int(32));
    let ty_half = m.types.len();
    m.types.push(AirType::Half);
    let ty_f32 = m.types.len();
    m.types.push(AirType::Float);
    let ty_vec4_f32 = m.types.len();
    m.types.push(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_ptr_tg_half = m.types.len();
    m.types.push(AirType::Pointer {
        pointee: Some(ty_half),
        addr_space: 3,
    });
    let ty_ptr_tg_vec4 = m.types.len();
    m.types.push(AirType::Pointer {
        pointee: Some(ty_vec4_f32),
        addr_space: 3,
    });
    let ty_ptr_dev = m.types.len();
    m.types.push(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let ty_fn = m.types.len();
    m.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_tg_half, ty_ptr_tg_vec4, ty_ptr_dev, ty_i32],
        vararg: false,
    });

    m.module_values.push(AirValue {
        ty: ty_fn,
        kind: AirValueKind::Function(0),
    });
    let c0 = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_i32,
        kind: AirValueKind::Const(AirConst::Int(0)),
    });
    let c1 = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_i32,
        kind: AirValueKind::Const(AirConst::Int(1)),
    });
    let c2 = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_i32,
        kind: AirValueKind::Const(AirConst::Int(2)),
    });
    let c3 = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_i32,
        kind: AirValueKind::Const(AirConst::Int(3)),
    });

    let base = m.module_values.len();
    let mut local_values = Vec::new();
    let mut push_local = |ty: TypeId, kind: AirValueKind| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind });
        id
    };
    // Args: 0 -> tg_half (slot 2), 1 -> tg_vec4 (slot 0), 2 -> dev out (slot 0), 3 -> tid
    let v_tg2 = push_local(ty_ptr_tg_half, AirValueKind::Arg(0));
    let v_tg0 = push_local(ty_ptr_tg_vec4, AirValueKind::Arg(1));
    let v_out = push_local(ty_ptr_dev, AirValueKind::Arg(2));
    let v_tid = push_local(ty_i32, AirValueKind::Arg(3));

    let p_tg2 = push_local(ty_ptr_tg_half, AirValueKind::Inst);
    let v_h = push_local(ty_half, AirValueKind::Inst);
    let p_tg0 = push_local(ty_ptr_tg_vec4, AirValueKind::Inst);
    let v_v4 = push_local(ty_vec4_f32, AirValueKind::Inst);
    let v_f0 = push_local(ty_f32, AirValueKind::Inst);
    let v_i0 = push_local(ty_i32, AirValueKind::Inst);
    let p_out = push_local(ty_ptr_dev, AirValueKind::Inst);

    let insts = vec![
        AirInst::Gep {
            result: p_tg2,
            ty: ty_ptr_tg_half,
            source_elem_ty: Some(ty_half),
            base: v_tg2,
            indices: vec![v_tid],
        },
        AirInst::Load {
            result: v_h,
            ty: ty_half,
            ptr: p_tg2,
            align: 2,
        },
        // Store half into slot 2 -> requires atomic 32-bit backing (sub-word store)
        AirInst::Store {
            ptr: p_tg2,
            val: v_h,
            align: 2,
        },
        AirInst::Gep {
            result: p_tg0,
            ty: ty_ptr_tg_vec4,
            source_elem_ty: Some(ty_vec4_f32),
            base: v_tg0,
            indices: vec![v_tid],
        },
        AirInst::Load {
            result: v_v4,
            ty: ty_vec4_f32,
            ptr: p_tg0,
            align: 16,
        },
        AirInst::ExtractElement {
            result: v_f0,
            ty: ty_f32,
            vec: v_v4,
            index: c0,
        },
        AirInst::Cast {
            result: v_i0,
            ty: ty_i32,
            op: CastOp::BitCast,
            operand: v_f0,
        },
        AirInst::Gep {
            result: p_out,
            ty: ty_ptr_dev,
            source_elem_ty: Some(ty_i32),
            base: v_out,
            indices: vec![v_tid],
        },
        AirInst::Store {
            ptr: p_out,
            val: v_i0,
            align: 4,
        },
        AirInst::Ret { val: None },
    ];

    m.functions.push(AirFunction {
        name: "dyn_tg_multi".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_tg_half, ty_ptr_tg_vec4, ty_ptr_dev, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: c0 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: c1 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: c2 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: c3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    // Arg 0 -> [[threadgroup(2)]] (half), Arg 1 -> [[threadgroup(0)]] (float4)
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_2),
        Some(m_rw),
        Some(m_as),
        Some(m_3),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rw),
        Some(m_as),
        Some(m_3),
    ]));
    let a2 = add_md(AirMd::Node(vec![
        Some(m_2),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rw),
        Some(m_as),
        Some(m_1),
    ]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m
}

struct MockEmitter {
    model: PointerModel,
}

impl LirEmitter for MockEmitter {
    type Output = (String, PointerModel, usize, usize);

    fn name(&self) -> &str {
        "mock-lir-emitter"
    }

    fn pointer_model(&self) -> PointerModel {
        self.model
    }

    fn emit(
        &self,
        module: &LirModule,
        _options: &AirLowerOptions,
    ) -> Result<Self::Output, AirError> {
        Ok((
            module.entry_point.clone(),
            module.pointer_model,
            module.bindings.len(),
            module.tg_slots.len(),
        ))
    }
}

#[test]
fn dynamic_tg_slot_reflection_preserves_order_types_and_atomicity() {
    let air = build_out_of_order_dyn_tg_module();
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Bindful);
    let slots = inspect_air_dynamic_tg_slots(&air, "dyn_tg_multi", None, &opts)
        .expect("dynamic TG slot inspection must succeed");
    assert_eq!(slots.len(), 2);

    assert_eq!(slots[0].slot, 2);
    assert_eq!(slots[0].elem_size, 2);
    assert_eq!(slots[0].elem_align, 2);
    assert!(slots[0].atomic, "sub-word half store must mark slot 2 atomic");

    assert_eq!(slots[1].slot, 0);
    assert_eq!(slots[1].elem_size, 16);
    assert_eq!(slots[1].elem_align, 16);
    assert!(!slots[1].atomic, "read-only float4 slot 0 must not be atomic");
}

#[test]
fn lower_air_to_lir_and_emitter_trait_work_across_all_pointer_models() {
    let air = build_out_of_order_dyn_tg_module();
    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    for model in [
        PointerModel::Bindful,
        PointerModel::Physical64,
        PointerModel::Physical2x32,
    ] {
        let opts = AirLowerOptions::from_caps(&caps, model);
        let lir = lower_air_to_lir(&air, "dyn_tg_multi", Some(ShaderStageKind::Compute), &opts)
            .expect("LIR lowering must succeed");
        assert_eq!(lir.entry_point, "dyn_tg_multi");
        assert_eq!(lir.stage, ShaderStageKind::Compute);
        assert_eq!(lir.pointer_model, model);
        assert_eq!(lir.bindings.len(), 1);
        assert_eq!(lir.bindings[0].binding, 0);
        assert!(!lir.bindings[0].read_only);
        assert_eq!(lir.tg_slots.len(), 2);
        assert_eq!(lir.tg_slots[0].slot, 2);
        assert_eq!(lir.tg_slots[1].slot, 0);
        assert_eq!(lir.funcs.len(), 1);
        assert!(lir.funcs[0].is_entry);
        // Verify real pointer address spaces and vector lane extracts are preserved in LIR.
        let insts = &lir.funcs[0].blocks[0].insts;
        assert!(
            insts
                .iter()
                .any(|i| matches!(i, LirInst::Load { ptr, .. } if ptr.space == PtrSpace::Workgroup)),
            "workgroup loads must retain PtrSpace::Workgroup in LIR"
        );
        assert!(
            insts
                .iter()
                .any(|i| matches!(i, LirInst::Store { ptr, .. } if ptr.space == PtrSpace::Device)),
            "device stores must retain PtrSpace::Device in LIR"
        );
        assert!(
            insts
                .iter()
                .any(|i| matches!(i, LirInst::ExtractElement { .. })),
            "ExtractElement must be preserved in canonical LIR"
        );
        // Verify canonical LIR instructions carry zero `"air."` debug strings.
        let dbg_repr = format!("{:?}", lir.funcs[0].blocks);
        assert!(
            !dbg_repr.contains("air."),
            "canonical LIR must not contain raw air.* names: {dbg_repr}"
        );

        let emitter = MockEmitter { model };
        let (ep, pm, nb, ntg) = emitter.emit(&lir, &opts).expect("mock emit");
        assert_eq!(ep, "dyn_tg_multi");
        assert_eq!(pm, model);
        assert_eq!(nb, 1);
        assert_eq!(ntg, 2);
    }
}

#[test]
fn i64_liveness_tracks_high_word_producers_and_zero_hi_values() {
    let mut m = empty_air_module();
    let ty_void = m.types.len();
    m.types.push(AirType::Void);
    let ty_i32 = m.types.len();
    m.types.push(AirType::Int(32));
    let ty_i64 = m.types.len();
    m.types.push(AirType::Int(64));
    let ty_fn = m.types.len();
    m.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_i32],
        vararg: false,
    });

    m.module_values.push(AirValue {
        ty: ty_fn,
        kind: AirValueKind::Function(0),
    });
    let c32 = m.module_values.len();
    m.module_values.push(AirValue {
        ty: ty_i64,
        kind: AirValueKind::Const(AirConst::Int(32)),
    });

    let base = m.module_values.len();
    let local_values = vec![
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Inst,
        },
    ];
    let v_arg = base;
    let v_zext = base + 1;
    let v_shl = base + 2;
    let v_lshr = base + 3;

    let func = AirFunction {
        name: "i64_test".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Cast {
                    result: v_zext,
                    ty: ty_i64,
                    op: CastOp::ZExt,
                    operand: v_arg,
                },
                AirInst::BinOp {
                    result: v_shl,
                    ty: ty_i64,
                    op: BinOp::Shl,
                    lhs: v_zext,
                    rhs: c32,
                },
                AirInst::BinOp {
                    result: v_lshr,
                    ty: ty_i64,
                    op: BinOp::LShr,
                    lhs: v_shl,
                    rhs: c32,
                },
                AirInst::Ret { val: None },
            ],
        }],
    };
    m.functions.push(func);

    let helpers = BTreeMap::new();
    let res = compute_i64_needs_hi(&m, &m.functions[0], &helpers, [], |_| false, false);
    assert!(
        res.needs_hi.contains(&v_shl),
        "left shift by 32 must require high-word tracking"
    );
    assert!(
        !res.needs_hi.contains(&v_zext),
        "zero-extended i32 does not carry non-zero high bits"
    );
    assert!(is_i64_provably_zero_hi(&m, &m.functions[0], &res.zero_hi_vals, v_zext));
    assert!(is_i64_provably_zero_hi(&m, &m.functions[0], &res.zero_hi_vals, v_lshr));
    assert!(!is_i64_provably_zero_hi(&m, &m.functions[0], &res.zero_hi_vals, v_shl));
}

#[test]
fn ptr_alignment_mod4_and_mod16_proofs_detect_aligned_and_misaligned() {
    let air = build_out_of_order_dyn_tg_module();
    let func = &air.functions[0];
    let defs = build_val_def_inst(func);
    let hints = HashMap::new();
    let (align4, mis4) = compute_ptr_align4(&air, func, &defs, false, &hints);
    let (align16, _) = compute_ptr_align_mod(&air, func, &defs, false, &hints, 16);

    let p_tg2 = func.arg_value_base + 4; // GEP on half (stride 2) -> unknown mod 4
    let p_tg0 = func.arg_value_base + 6; // GEP on vec4<f32> (stride 16) -> aligned mod 4 & mod 16
    let p_out = func.arg_value_base + 10; // GEP on i32 (stride 4) -> aligned mod 4, not mod 16

    assert!(!align4.contains(&p_tg2));
    assert!(!mis4.contains(&p_tg2));
    assert!(align4.contains(&p_tg0));
    assert!(align16.contains(&p_tg0));
    assert!(align4.contains(&p_out));
    assert!(!align16.contains(&p_out));
}

#[test]
fn ptr_provenance_and_alloca_slot_overlap_work_with_backend_agnostic_ptr_base() {
    assert!(ranges_overlap(0, 8, 4, 4));
    assert!(!ranges_overlap(0, 8, 8, 4));
    assert!(!ranges_overlap(4, 0, 4, 8));

    struct SimpleMerger {
        sets: Vec<Vec<PtrBase>>,
    }
    impl PtrMergeOps<PtrBase> for SimpleMerger {
        fn merge_bases(&mut self, a: PtrBase, b: PtrBase) -> Result<PtrBase, AirError> {
            if a == b {
                return Ok(a);
            }
            let id = self.sets.len() as u32;
            self.sets.push(vec![a, b]);
            Ok(PtrBase::Multi(id))
        }
        fn multi_set_locals(&self, multi_id: u32) -> Vec<LocalId> {
            self.sets[multi_id as usize]
                .iter()
                .filter_map(|b| match *b {
                    PtrBase::Local { local } => Some(local),
                    _ => None,
                })
                .collect()
        }
    }

    let air = build_out_of_order_dyn_tg_module();
    let entry_meta = parse_air_entry(&air, "dyn_tg_multi", None).expect("parse entry");
    let prepared = prepare_program(&air, entry_meta.fn_idx).expect("prepare_program");
    let gscan = prescan_graphics_resources(&air, &prepared.entry, &prepared.helpers);
    assert!(gscan.used_textures.is_empty());
    assert!(!gscan.referenced_args.is_empty());

    let defs = build_val_def_inst(&prepared.entry);
    let (a4, m4) = compute_ptr_align4(&air, &prepared.entry, &defs, false, &HashMap::new());
    let mem = prescan_memory_usage(&air, &prepared.entry, &prepared.helpers, &a4, &m4);
    assert!(mem.written.contains(&(prepared.entry.arg_value_base + 2)));

    let mut ptr_bases = HashMap::new();
    ptr_bases.insert(
        prepared.entry.arg_value_base + 2,
        PtrBase::Storage {
            root: RootId(0),
            atomic: false,
            read_only: false,
            elem: StorageElemKind::U32,
        },
    );
    let mut initial_offs = HashMap::new();
    initial_offs.insert(prepared.entry.arg_value_base + 2, ConstOffset::Const(0));
    let mut alloca_stored_ptr_base = HashMap::new();
    let mut alloca_stored_ptr_off = HashMap::new();
    let mut alloca_clobbered_locals = BTreeSet::new();
    let mut alloca_dyn_ptr_accesses = BTreeSet::new();
    let mut agg_ptr_bases = HashMap::new();
    let mut state = PtrProvenanceState {
        ptr_bases: &mut ptr_bases,
        alloca_stored_ptr_base: &mut alloca_stored_ptr_base,
        alloca_stored_ptr_off: &mut alloca_stored_ptr_off,
        alloca_clobbered_locals: &mut alloca_clobbered_locals,
        alloca_dyn_ptr_accesses: &mut alloca_dyn_ptr_accesses,
        agg_ptr_bases: &mut agg_ptr_bases,
    };
    let mut merger = SimpleMerger { sets: Vec::new() };
    let offs = propagate_ptr_provenance(&air, &prepared.entry, 0, initial_offs, &mut state, &mut merger)
        .expect("provenance propagation must converge");
    let p_out = prepared.entry.arg_value_base + 10;
    assert!(matches!(ptr_bases.get(&p_out), Some(PtrBase::Storage { .. })));
    assert_eq!(offs.get(&p_out), Some(&ConstOffset::Dynamic));
    assert!(matches!(LirInst::Nop, LirInst::Nop));
}

#[test]
fn tg_slot_inspection_rejects_budget_overflow_and_tiny_limit_without_panic() {
    let air = build_out_of_order_dyn_tg_module();
    let v3d = TargetCaps::from_profile(TargetProfile::BroadcomV3d);
    let opts_v3d = AirLowerOptions::from_caps(&v3d, PointerModel::Bindful);
    assert!(
        inspect_air_dynamic_tg_slots(&air, "dyn_tg_multi", None, &opts_v3d).is_err(),
        "2x 16 KiB dynamic TG slots must fail budget check under 16 KiB limit"
    );

    let tiny = AirLowerOptions {
        max_workgroup_memory: 2,
        ..Default::default()
    };
    assert!(
        inspect_air_dynamic_tg_slots(&air, "dyn_tg_multi", None, &tiny).is_err(),
        "tiny max_workgroup_memory (< 4B) must return clean error instead of panicking"
    );

    // Word-rounded alloc_bytes: under 16381-byte cap, emitted allocation is 16380 (not 16381/16384).
    let odd_opts = AirLowerOptions {
        max_workgroup_memory: 16381,
        dynamic_threadgroup_bytes: 16384,
        ..Default::default()
    };
    assert_eq!(resolved_dyn_tg_alloc_bytes(&odd_opts).unwrap(), 16380);
}

#[test]
fn prepare_program_rejects_oob_index_and_lir_is_self_contained_and_single_return() {
    let empty = empty_air_module();
    assert!(
        prepare_program(&empty, 0).is_err(),
        "prepare_program must return Err on OOB root_idx instead of panicking"
    );

    let air = build_out_of_order_dyn_tg_module();
    let opts = AirLowerOptions {
        max_workgroup_memory: 32768,
        ..Default::default()
    };
    let lir = lower_air_to_lir(&air, "dyn_tg_multi", None, &opts).expect("lower_air_to_lir");
    assert_eq!(lir.funcs.len(), 1);
    let entry = &lir.funcs[0];
    // Entry parameter roles preserve TG slots (with root IDs), storage bindings, and builtins.
    assert!(matches!(entry.params[0].kind, LirParamKind::TgSlot { slot: 2, .. }));
    assert!(matches!(entry.params[1].kind, LirParamKind::TgSlot { slot: 0, .. }));
    assert!(matches!(entry.params[2].kind, LirParamKind::Binding(_)));
    assert_eq!(
        entry.params[3].kind,
        LirParamKind::Builtin(AirBuiltin::LocalInvocationIndex)
    );
    // Referenced integer constants are captured in the per-function constant pool.
    assert!(!entry.consts.is_empty(), "per-function constant pool must capture literals");
    // Single-block `ret void` emits exactly ONE Return, and synthetic block IDs never collide with 0.
    let mut ret_count = 0usize;
    let mut seen_ids = BTreeSet::new();
    for bb in &entry.blocks {
        assert!(seen_ids.insert(bb.id), "duplicate LIR block id {}", bb.id);
        for inst in &bb.insts {
            if matches!(inst, LirInst::Return { .. }) {
                ret_count += 1;
            }
            if let LirInst::Gep {
                base,
                source_elem_size,
                ..
            } = inst
            {
                assert_eq!(base.const_offset, Some(0));
                assert!(*source_elem_size > 0);
            }
        }
    }
    assert_eq!(ret_count, 1, "single-block ret void must emit exactly one Return");
}

#[test]
fn lir_preserves_subgroup_prefix_mul_barrier_flags_and_rejects_ambiguous_ops() {
    let mut air = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_ptr_dev = 2;
    let ty_fn_kernel = 3;
    let ty_fn_barrier = 4;
    let ty_fn_prefix_mul = 5;
    let ty_fn_bad_sg = 6;
    air.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Pointer {
            addr_space: 1,
            pointee: Some(ty_i32),
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_i32, ty_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32],
            vararg: false,
        },
    ];
    air.module_values = vec![
        AirValue { ty: ty_fn_kernel, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_barrier, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_fn_prefix_mul, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_fn_bad_sg, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) }, // mem_flags=threadgroup(2)
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];
    let arg_base = 7;
    let r_pmul = 9;
    air.functions.push(AirFunction {
        name: "sg_test".to_string(),
        value_id: 0,
        func_ty: ty_fn_kernel,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_i32],
        is_proto: false,
        section: String::new(),
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 1,
                    args: vec![4, 5],
                },
                AirInst::Call {
                    result: Some(r_pmul),
                    ty: ty_i32,
                    callee: 2,
                    args: vec![arg_base + 1],
                },
                AirInst::Store {
                    ptr: arg_base,
                    val: r_pmul,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
        local_values: vec![AirValue { ty: ty_i32, kind: AirValueKind::Inst }],
        arg_value_base: arg_base,
        strtab_range: None,
    });
    for (idx, (nm, fty, rty, ptys)) in [
        ("air.wg.barrier", ty_fn_barrier, ty_void, vec![ty_i32, ty_i32]),
        ("air.simd_prefix_exclusive_product.i32", ty_fn_prefix_mul, ty_i32, vec![ty_i32]),
        ("air.simd_unknown_op.i32", ty_fn_bad_sg, ty_i32, vec![ty_i32]),
    ]
    .into_iter()
    .enumerate()
    {
        air.functions.push(AirFunction {
            name: nm.to_string(),
            value_id: idx + 1,
            func_ty: fty,
            ret_ty: rty,
            param_tys: ptys,
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: 0,
            strtab_range: None,
        });
    }
    air.metadata = vec![
        AirMd::Value { ty: ty_fn_kernel, val: 0 },
        AirMd::Node(vec![]),
        AirMd::Value { ty: ty_i32, val: 6 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::String("air.read_write".to_string()),
        AirMd::String("air.address_space".to_string()),
        AirMd::Value { ty: ty_i32, val: 5 },
        AirMd::String("air.thread_index_in_threadgroup".to_string()),
        AirMd::Node(vec![Some(2), Some(3), Some(4), Some(2), Some(7), Some(5), Some(6), Some(7)]),
        AirMd::Node(vec![Some(7), Some(8)]),
        AirMd::Node(vec![Some(9), Some(10)]),
        AirMd::Node(vec![Some(0), Some(1), Some(11)]),
    ];
    air.named_metadata.insert("air.kernel".to_string(), vec![12]);

    let lir = lower_air_to_lir(&air, "sg_test", None, &AirLowerOptions::default()).unwrap();
    let insts = &lir.funcs[0].blocks[0].insts;
    assert!(matches!(
        insts[0],
        LirInst::Barrier {
            scope: LirBarrierScope::Workgroup,
            flags: LirBarrierFlags::Const(2),
        }
    ));
    assert!(matches!(
        insts[1],
        LirInst::SubgroupOp {
            scope: LirSubgroupScope::Simd,
            kind: LirSubgroupKind::PrefixExclusiveMul,
            ..
        }
    ));

    // Unrecognized subgroup intrinsic must fail closed instead of emitting an opaque `Other`.
    air.functions[0].blocks[0].insts[1] = AirInst::Call {
        result: Some(r_pmul),
        ty: ty_i32,
        callee: 3,
        args: vec![arg_base + 1],
    };
    assert!(lower_air_to_lir(&air, "sg_test", None, &AirLowerOptions::default()).is_err());
}

#[test]
fn memoized_type_walks_handle_deep_binary_and_wide_dags_in_linear_time() {
    let mut air = empty_air_module();
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_ptr = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });

    // Build 32-level binary DAG struct S_k = { S_{k-1}, S_{k-1} } (2^32 naive paths).
    let mut bin_levels = Vec::with_capacity(33);
    bin_levels.push(ty_i32);
    for lvl in 1..=32usize {
        let prev = bin_levels[lvl - 1];
        let id = air.types.len();
        air.types.push(AirType::Struct {
            name: Some(format!("bin_{lvl}")),
            packed: false,
            fields: vec![prev, prev],
        });
        bin_levels.push(id);
    }

    // Build 24-level binary DAG with a single pointer leaf on the rightmost path only.
    let mut right_ptr_levels = Vec::with_capacity(25);
    right_ptr_levels.push(ty_ptr);
    for lvl in 1..=24usize {
        let left = bin_levels[lvl - 1];
        let right = right_ptr_levels[lvl - 1];
        let id = air.types.len();
        air.types.push(AirType::Struct {
            name: Some(format!("rptr_{lvl}")),
            packed: false,
            fields: vec![left, right],
        });
        right_ptr_levels.push(id);
    }

    // Build 64-level 256-field DAG struct W_k = { W_{k-1} x 256 }.
    let mut wide_levels = Vec::with_capacity(65);
    wide_levels.push(ty_i32);
    for lvl in 1..=64usize {
        let prev = wide_levels[lvl - 1];
        let id = air.types.len();
        air.types.push(AirType::Struct {
            name: Some(format!("wide_{lvl}")),
            packed: false,
            fields: vec![prev; 256],
        });
        wide_levels.push(id);
    }

    // Hybrid struct: { S_23 (no pointers, 2^23 naive paths), ptr }.
    let ty_hybrid = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("hybrid_dag_ptr".to_string()),
        packed: false,
        fields: vec![bin_levels[23], ty_ptr],
    });

    // Cyclic self-referential struct C = { C, C }.
    let ty_cyclic = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("cyclic_dag".to_string()),
        packed: false,
        fields: vec![ty_cyclic, ty_cyclic],
    });

    // 1. 32-level binary DAG (2^32 naive paths): both type_contains_pointer and lower_air_type < 10 ms.
    let t0 = Instant::now();
    assert!(type_contains_pointer(&air, bin_levels[32], 0));
    assert!(matches!(
        lower_air_type(&air, bin_levels[32], 0),
        Err(AirError::Unsupported(_))
    ));
    assert!(type_has_subword_stores(&air, bin_levels[32], true, 0));
    let elapsed_32 = t0.elapsed();
    assert!(
        elapsed_32.as_millis() < 10,
        "32-level binary DAG walks took {} ms (expected < 10 ms)",
        elapsed_32.as_millis()
    );

    // 2. 24-level binary DAG (within MAX_RECURSION_DEPTH = 24, 2^24 naive paths): linear O(N).
    let t1 = Instant::now();
    assert!(!type_contains_pointer(&air, bin_levels[24], 0));
    assert!(type_contains_pointer(&air, right_ptr_levels[24], 0));
    assert!(!type_has_subword_stores(&air, bin_levels[24], true, 0));
    assert!(matches!(
        lower_air_type(&air, bin_levels[24], 0),
        Err(AirError::Unsupported(_))
    ));
    let elapsed_24 = t1.elapsed();
    assert!(
        elapsed_24.as_millis() < 10,
        "24-level binary DAG walks took {} ms (expected < 10 ms)",
        elapsed_24.as_millis()
    );

    // 3. 10-level and 64-level 256-field wide DAGs: linear O(N).
    let t2 = Instant::now();
    assert!(!type_contains_pointer(&air, wide_levels[10], 0));
    assert!(type_contains_pointer(&air, wide_levels[64], 0));
    assert!(!type_has_subword_stores(&air, wide_levels[3], true, 0));
    assert!(matches!(
        lower_air_type(&air, wide_levels[10], 0),
        Err(AirError::Unsupported(_))
    ));
    assert!(matches!(
        lower_air_type(&air, wide_levels[64], 0),
        Err(AirError::Unsupported(_))
    ));
    let elapsed_wide = t2.elapsed();
    assert!(
        elapsed_wide.as_millis() < 10,
        "256-field wide DAG walks took {} ms (expected < 10 ms)",
        elapsed_wide.as_millis()
    );

    // 4. Hybrid non-pointer DAG + pointer field, boundary depth 25/32, and wide ptr array fail closed.
    let t3 = Instant::now();
    let mut ptr_paths = Vec::new();
    assert!(collect_agg_ptr_paths(
        &air,
        ty_hybrid,
        &mut Vec::new(),
        0,
        &mut ptr_paths
    ));
    assert_eq!(ptr_paths, vec![vec![1]]);
    let mut ptr_field_offs = Vec::new();
    assert!(collect_agg_ptr_field_offsets(
        &air,
        ty_hybrid,
        &mut Vec::new(),
        0,
        0,
        &mut ptr_field_offs
    ));
    assert_eq!(ptr_field_offs.len(), 1);
    assert_eq!(ptr_field_offs[0].0, vec![1]);
    let mut s25_paths = Vec::new();
    assert!(!collect_agg_ptr_paths(
        &air,
        bin_levels[25],
        &mut Vec::new(),
        0,
        &mut s25_paths
    ));
    let mut s25_offs = Vec::new();
    assert!(!collect_agg_ptr_field_offsets(
        &air,
        bin_levels[25],
        &mut Vec::new(),
        0,
        0,
        &mut s25_offs
    ));
    let mut s32_offs = Vec::new();
    assert!(!collect_agg_ptr_field_offsets(
        &air,
        bin_levels[32],
        &mut Vec::new(),
        0,
        0,
        &mut s32_offs
    ));
    let elapsed_hybrid = t3.elapsed();
    assert!(
        elapsed_hybrid.as_millis() < 10,
        "hybrid and boundary-depth DAG pointer collection took {} ms (expected < 10 ms)",
        elapsed_hybrid.as_millis()
    );

    // 5. Cyclic struct and oversized pointer arrays fail closed cleanly without dropping provenance.
    let ty_big_ptr_arr = air.types.len();
    air.types.push(AirType::Array {
        elem: ty_ptr,
        len: 32,
    });
    let ty_struct_with_big_ptr_arr = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("big_ptr_arr_wrap".to_string()),
        packed: false,
        fields: vec![ty_big_ptr_arr, ty_ptr],
    });
    let t4 = Instant::now();
    assert!(type_contains_pointer(&air, ty_cyclic, 0));
    assert!(type_has_subword_stores(&air, ty_cyclic, true, 0));
    assert!(matches!(
        lower_air_type(&air, ty_cyclic, 0),
        Err(AirError::Unsupported(_))
    ));
    assert!(!collect_agg_ptr_field_offsets(
        &air,
        ty_struct_with_big_ptr_arr,
        &mut Vec::new(),
        0,
        0,
        &mut Vec::new()
    ));
    assert!(t4.elapsed().as_millis() < 10);

    // 6. Moderately shared valid DAG lowers accurately and borrow-bound caches honor depth.
    let mut lir_cache = LirTypeCache::default();
    let s6 = lower_air_type_cached(&air, bin_levels[6], 0, &mut lir_cache)
        .expect("6-level binary DAG (127 nodes) must lower cleanly");
    assert_eq!(lir_type_layout(&s6), (4 * 64, 4));
    assert!(
        matches!(
            lower_air_type_cached(&air, bin_levels[6], 19, &mut lir_cache),
            Err(AirError::Unsupported(_))
        ),
        "cached shape height 6 at depth 19 exceeds MAX_RECURSION_DEPTH=24"
    );

    let mut ptr_cache = TypeContainsPtrCache::new(&air);
    assert!(!ptr_cache.type_contains_pointer(bin_levels[10], 0));
    assert!(
        ptr_cache.type_contains_pointer(bin_levels[10], 15),
        "cached height 10 at depth 15 exceeds MAX_RECURSION_DEPTH=24"
    );
}

#[test]
fn lir_arc_sharing_allows_repeated_large_structs_while_budget_bounds_distinct_types() {
    use std::sync::Arc;
    use crate::lir::LirType;

    let mut air = empty_air_module();
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_f32 = air.types.len();
    air.types.push(AirType::Float);
    let ty_vec4 = air.types.len();
    air.types.push(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    // Realistic large compute struct: 200 float4 fields (401 expanded nodes).
    let ty_large_valid = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("large_valid_200xf4".to_string()),
        packed: false,
        fields: vec![ty_vec4; 200],
    });
    // Stress struct: 255-field inner struct (256 nodes) x 31 fields = 7,937 nodes (<= 8,192 cap).
    let ty_inner = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("inner_255".to_string()),
        packed: false,
        fields: vec![ty_i32; 255],
    });
    let ty_outer = air.types.len();
    air.types.push(AirType::Struct {
        name: Some("outer_31x255".to_string()),
        packed: false,
        fields: vec![ty_inner; 31],
    });

    // 1. Repeated lowering of the same large struct shares the Arc<[LirType]> in O(1) without
    //    tripping the module-wide budget or duplicating heap trees.
    let mut cache = LirTypeCache::default();
    let first_valid = lower_air_type_cached(&air, ty_large_valid, 0, &mut cache).unwrap();
    let first_outer = lower_air_type_cached(&air, ty_outer, 0, &mut cache).unwrap();
    let t0 = Instant::now();
    for _ in 0..4_200 {
        let v = lower_air_type_cached(&air, ty_large_valid, 0, &mut cache).unwrap();
        let o = lower_air_type_cached(&air, ty_outer, 0, &mut cache).unwrap();
        match (&first_valid, &v) {
            (LirType::Struct { fields: a, .. }, LirType::Struct { fields: b, .. }) => {
                assert!(Arc::ptr_eq(a, b));
            }
            _ => panic!("expected LirType::Struct"),
        }
        match (&first_outer, &o) {
            (LirType::Struct { fields: a, .. }, LirType::Struct { fields: b, .. }) => {
                assert!(Arc::ptr_eq(a, b));
            }
            _ => panic!("expected LirType::Struct"),
        }
    }
    assert!(
        t0.elapsed().as_millis() < 50,
        "4,200 Arc-shared large struct cache hits took {} ms",
        t0.elapsed().as_millis()
    );
    assert_eq!(lir_type_layout(&first_valid), (200 * 16, 16));
    assert_eq!(lir_type_layout(&first_outer), (31 * 255 * 4, 4));

    // 2. Distinct large wrapper TypeIds (each 7,937 expanded nodes) still trip
    //    MAX_MODULE_LIR_TYPE_NODES cleanly once unique materialized nodes exceed 262,144.
    let mut distinct_outers = Vec::with_capacity(40);
    for idx in 0..40usize {
        let id = air.types.len();
        air.types.push(AirType::Struct {
            name: Some(format!("distinct_outer_{idx}")),
            packed: false,
            fields: vec![ty_inner; 31],
        });
        distinct_outers.push(id);
    }
    let mut hit_budget = false;
    for ty_id in distinct_outers {
        match lower_air_type_cached(&air, ty_id, 0, &mut cache) {
            Ok(_) => {}
            Err(AirError::Unsupported(_)) => {
                hit_budget = true;
                break;
            }
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
    assert!(
        hit_budget,
        "distinct 7,937-node structs must trip module-wide LIR type node budget"
    );
}

#[test]
fn dynamic_size_alloca_is_rejected_during_lir_lowering() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_ptr_dev = 2;
    let ty_ptr_local = 3;
    let ty_fn = 4;
    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Pointer {
            addr_space: 1,
            pointee: Some(ty_i32),
        },
        AirType::Pointer {
            addr_space: 0,
            pointee: Some(ty_i32),
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_i32],
            vararg: false,
        },
    ];
    let c0 = 1;
    let c1 = 2;
    let c7 = 3;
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
            kind: AirValueKind::Const(AirConst::Int(7)),
        },
    ];
    let base = m.module_values.len();
    let a_out = base;
    let a_n = base + 1;
    let v_alloca = base + 2;
    let v_gep = base + 3;
    m.functions.push(AirFunction {
        name: "dyn_alloca_kernel".to_string(),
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
                ty: ty_ptr_local,
                kind: AirValueKind::Inst,
            },
            AirValue {
                ty: ty_ptr_local,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca {
                    result: v_alloca,
                    ty: ty_ptr_local,
                    alloc_ty: ty_i32,
                    count: a_n,
                },
                AirInst::Gep {
                    result: v_gep,
                    ty: ty_ptr_local,
                    source_elem_ty: Some(ty_i32),
                    base: v_alloca,
                    indices: vec![c1],
                },
                AirInst::Store {
                    ptr: v_gep,
                    val: c7,
                    align: 4,
                },
                AirInst::Store {
                    ptr: a_out,
                    val: c7,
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
    let m_0 = add_md(AirMd::Value {
        ty: ty_i32,
        val: c0,
    });
    let m_1 = add_md(AirMd::Value {
        ty: ty_i32,
        val: c1,
    });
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

    let caps = TargetCaps::from_profile(TargetProfile::VulkanGeneric);
    let opts = AirLowerOptions::from_caps(&caps, PointerModel::Physical64);
    let err = lower_air_to_lir(&m, "dyn_alloca_kernel", Some(ShaderStageKind::Compute), &opts)
        .expect_err("runtime-sized alloca must be rejected fail-closed");
    assert!(
        matches!(err, AirError::Unsupported(_)),
        "expected AirError::Unsupported for runtime-sized alloca, got {err:?}"
    );
}

#[test]
fn i64_switch_marks_loaded_selector_as_high_word_consumer() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i64 = 1;
    let ty_ptr_dev = 2;
    let ty_fn = 3;
    m.types = vec![
        AirType::Void,
        AirType::Int(64),
        AirType::Pointer {
            addr_space: 1,
            pointee: Some(ty_i64),
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev],
            vararg: false,
        },
    ];
    m.module_values = vec![AirValue {
        ty: ty_fn,
        kind: AirValueKind::Function(0),
    }];
    let base = m.module_values.len();
    let a_in = base;
    let v_sel = base + 1;
    m.functions.push(AirFunction {
        name: "switch_i64_liveness".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev],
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
                ty: ty_i64,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_sel,
                        ty: ty_i64,
                        ptr: a_in,
                        align: 8,
                    },
                    AirInst::Switch {
                        cond: v_sel,
                        default_dest: 1,
                        cases: vec![(0, 1), (1u64 << 32, 1)],
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Ret { val: None }],
            },
        ],
    });
    let helpers = BTreeMap::new();
    let res = compute_i64_needs_hi(&m, &m.functions[0], &helpers, [], |_| false, false);
    assert!(
        res.needs_hi.contains(&v_sel),
        "64-bit switch selector load must preserve upper 32-bit tracking"
    );
}
