// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::air_ir::{AirBasicBlock, AirConst, AirInst, BinOp};
use std::collections::BTreeMap;

#[test]
fn merge_visible_module_links_body_and_disambiguates_sampler_globals() {
    // Caller module declares `custom_fn.MTL_VISIBLE_FN_REF` and already owns `__air_sampler_state`.
    let mut caller = AirModule {
        types: vec![
            AirType::Void,  // 0
            AirType::Float, // 1
            AirType::Int(64), // 2
            AirType::Array { elem: 2, len: 2 }, // 3
            AirType::Pointer { pointee: Some(3), addr_space: 2 }, // 4
            AirType::Function { ret: 1, params: vec![1], vararg: false }, // 5
        ],
        globals: vec![AirGlobal {
            name: "__air_sampler_state".to_string(),
            value_id: 2,
            value_ty: 3,
            ptr_ty: 4,
            addr_space: 2,
            is_const: true,
            section: String::new(),
            init_val: None,
            strtab_range: None,
        }],
        functions: vec![
            AirFunction {
                name: "entry_frag".to_string(),
                value_id: 0,
                func_ty: 5,
                ret_ty: 1,
                param_tys: vec![1],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(4),
                            ty: 1,
                            callee: 1,
                            args: vec![3],
                        },
                        AirInst::Ret { val: Some(4) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 1, kind: AirValueKind::Arg(0) },
                    AirValue { ty: 1, kind: AirValueKind::Inst },
                ],
                arg_value_base: 3,
                strtab_range: None,
            },
            AirFunction {
                name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                value_id: 1,
                func_ty: 5,
                ret_ty: 1,
                param_tys: vec![1],
                is_proto: true,
                section: "air.externally_defined".to_string(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: 3,
                strtab_range: None,
            },
        ],
        module_values: vec![
            AirValue { ty: 5, kind: AirValueKind::Function(0) },
            AirValue { ty: 5, kind: AirValueKind::Function(1) },
            AirValue { ty: 4, kind: AirValueKind::Global(0) },
        ],
        metadata: vec![
            AirMd::String("air.visible_function_reference".to_string()),
            AirMd::Value { ty: 5, val: 1 },
            AirMd::String("custom_fn".to_string()),
            AirMd::Node(vec![Some(0), Some(1), Some(2)]),
        ],
        named_metadata: BTreeMap::from([(
            "air.visible_function_references".to_string(),
            vec![3],
        )]),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let refs = parse_visible_function_refs(&caller);
    assert_eq!(refs, vec![(1, "custom_fn".to_string())]);

    // Callee module defines `custom_fn(x) = x + 1.0` and also owns `__air_sampler_state`.
    let callee = AirModule {
        types: vec![
            AirType::Float, // 0
            AirType::Int(64), // 1
            AirType::Array { elem: 1, len: 2 }, // 2
            AirType::Pointer { pointee: Some(2), addr_space: 2 }, // 3
            AirType::Function { ret: 0, params: vec![0], vararg: false }, // 4
        ],
        globals: vec![AirGlobal {
            name: "__air_sampler_state".to_string(),
            value_id: 1,
            value_ty: 2,
            ptr_ty: 3,
            addr_space: 2,
            is_const: true,
            section: String::new(),
            init_val: None,
            strtab_range: None,
        }],
        functions: vec![AirFunction {
            name: "custom_fn".to_string(),
            value_id: 0,
            func_ty: 4,
            ret_ty: 0,
            param_tys: vec![0],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: 4,
                        ty: 0,
                        op: BinOp::FAdd,
                        lhs: 3,
                        rhs: 2,
                    },
                    AirInst::Ret { val: Some(4) },
                ],
            }],
            local_values: vec![
                AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                AirValue { ty: 0, kind: AirValueKind::Inst },
            ],
            arg_value_base: 3,
            strtab_range: None,
        }],
        module_values: vec![
            AirValue { ty: 4, kind: AirValueKind::Function(0) },
            AirValue { ty: 3, kind: AirValueKind::Global(0) },
            AirValue { ty: 0, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
        ],
        metadata: vec![
            AirMd::String("air.sampler_state".to_string()),
            AirMd::Value { ty: 3, val: 1 },
            AirMd::Node(vec![Some(0), Some(1)]),
        ],
        named_metadata: BTreeMap::from([("air.sampler_states".to_string(), vec![2])]),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    merge_visible_module(&mut caller, 1, &callee, 0, 0).expect("merge visible module");
    assert!(!caller.functions[1].is_proto);
    assert_eq!(caller.functions[1].blocks.len(), 1);
    assert_eq!(caller.functions[1].name, "custom_fn.MTL_VISIBLE_FN_REF");
    // Caller local values shifted cleanly by callee.module_values.len() (3).
    assert_eq!(caller.functions[0].arg_value_base, 6);
    assert_eq!(caller.functions[1].arg_value_base, 6);
    assert_eq!(caller.globals.len(), 2);
    assert_eq!(caller.globals[1].name, "__air_sampler_state.__vfn_0");
    assert_eq!(
        caller.named_metadata.get("air.sampler_states").map(Vec::len),
        Some(1)
    );
    // No unresolved visible function refs remain.
    assert!(parse_visible_function_refs(&caller).is_empty());
}

#[test]
fn visible_callee_signature_checks_return_and_prefix_types() {
    fn make_sig_mod(types: Vec<AirType>, ret_ty: TypeId, param_tys: Vec<TypeId>) -> AirModule {
        let func_ty = types.len();
        let mut all_types = types;
        all_types.push(AirType::Function {
            ret: ret_ty,
            params: param_tys.clone(),
            vararg: false,
        });
        AirModule {
            types: all_types,
            globals: Vec::new(),
            functions: vec![AirFunction {
                name: "fn_sig".to_string(),
                value_id: 0,
                func_ty,
                ret_ty,
                param_tys,
                is_proto: false,
                section: String::new(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: 1,
                strtab_range: None,
            }],
            module_values: vec![AirValue {
                ty: func_ty,
                kind: AirValueKind::Function(0),
            }],
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            sections: Vec::new(),
            target_triple: String::new(),
            data_layout: String::new(),
        }
    }

    // Caller decl: (float, ptr addrspace(1) float, i32) -> float
    let caller = make_sig_mod(
        vec![
            AirType::Float,                                      // 0
            AirType::Pointer { pointee: Some(0), addr_space: 1 }, // 1
            AirType::Int(32),                                    // 2
        ],
        0,
        vec![0, 1, 2],
    );

    // Valid: exact match (different TypeId ordering in callee module).
    let exact = make_sig_mod(
        vec![
            AirType::Int(32),                                    // 0
            AirType::Float,                                      // 1
            AirType::Pointer { pointee: Some(1), addr_space: 1 }, // 2
        ],
        1,
        vec![1, 2, 0],
    );
    assert!(visible_callee_signature_compatible(&caller, 0, &exact, 0));

    // Valid: omitted trailing parameter (e.g., stitched reduce callback omitting trailing i32).
    let omitted_trailing = make_sig_mod(
        vec![
            AirType::Float,                                   // 0
            AirType::Pointer { pointee: None, addr_space: 1 }, // 1 (opaque ptr, same addrspace)
        ],
        0,
        vec![0, 1],
    );
    assert!(visible_callee_signature_compatible(&caller, 0, &omitted_trailing, 0));

    // Rejected: callee expects more parameters than caller supplies.
    let extra_param = make_sig_mod(
        vec![
            AirType::Float,
            AirType::Pointer { pointee: None, addr_space: 1 },
            AirType::Int(32),
        ],
        0,
        vec![0, 1, 2, 2],
    );
    assert!(!visible_callee_signature_compatible(&caller, 0, &extra_param, 0));

    // Rejected: mismatched return type (half vs float).
    let bad_ret = make_sig_mod(
        vec![
            AirType::Half,
            AirType::Float,
            AirType::Pointer { pointee: None, addr_space: 1 },
        ],
        0,
        vec![1, 2],
    );
    assert!(!visible_callee_signature_compatible(&caller, 0, &bad_ret, 0));

    // Rejected: omitted middle parameter shifts i32 into slot 1 (expected ptr addrspace(1)).
    let omitted_middle = make_sig_mod(vec![AirType::Float, AirType::Int(32)], 0, vec![0, 1]);
    assert!(!visible_callee_signature_compatible(&caller, 0, &omitted_middle, 0));

    // Rejected: mismatched integer width (i64 vs i32).
    let bad_int_width = make_sig_mod(
        vec![
            AirType::Float,
            AirType::Pointer { pointee: None, addr_space: 1 },
            AirType::Int(64),
        ],
        0,
        vec![0, 1, 2],
    );
    assert!(!visible_callee_signature_compatible(&caller, 0, &bad_int_width, 0));

    // Rejected: mismatched pointer address space (addrspace 2 vs addrspace 1).
    let bad_addrspace = make_sig_mod(
        vec![
            AirType::Float,
            AirType::Pointer { pointee: None, addr_space: 2 },
        ],
        0,
        vec![0, 1],
    );
    assert!(!visible_callee_signature_compatible(&caller, 0, &bad_addrspace, 0));

    // Rejected: mismatched typed pointer pointee (i32* vs float*).
    let bad_pointee = make_sig_mod(
        vec![
            AirType::Float,
            AirType::Int(32),
            AirType::Pointer { pointee: Some(1), addr_space: 1 },
        ],
        0,
        vec![0, 2],
    );
    assert!(!visible_callee_signature_compatible(&caller, 0, &bad_pointee, 0));
}

#[test]
fn visible_function_refs_scoped_to_entry_and_transitive_callees() {
    let m = AirModule {
        types: vec![
            AirType::Float,                                      // 0
            AirType::Function { ret: 0, params: vec![0], vararg: false }, // 1
        ],
        globals: Vec::new(),
        functions: vec![
            // 0: direct_caller -> calls custom_fn.MTL_VISIBLE_FN_REF (4)
            AirFunction {
                name: "direct_caller".to_string(),
                value_id: 0,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(6),
                            ty: 0,
                            callee: 4,
                            args: vec![5],
                        },
                        AirInst::Ret { val: Some(6) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                    AirValue { ty: 0, kind: AirValueKind::Inst },
                ],
                arg_value_base: 5,
                strtab_range: None,
            },
            // 1: transitive_caller -> calls helper_calls_visible (2)
            AirFunction {
                name: "transitive_caller".to_string(),
                value_id: 1,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(6),
                            ty: 0,
                            callee: 2,
                            args: vec![5],
                        },
                        AirInst::Ret { val: Some(6) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                    AirValue { ty: 0, kind: AirValueKind::Inst },
                ],
                arg_value_base: 5,
                strtab_range: None,
            },
            // 2: helper_calls_visible -> calls custom_fn.MTL_VISIBLE_FN_REF (4)
            AirFunction {
                name: "helper_calls_visible".to_string(),
                value_id: 2,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(6),
                            ty: 0,
                            callee: 4,
                            args: vec![5],
                        },
                        AirInst::Ret { val: Some(6) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                    AirValue { ty: 0, kind: AirValueKind::Inst },
                ],
                arg_value_base: 5,
                strtab_range: None,
            },
            // 3: sibling_plain -> no visible function calls
            AirFunction {
                name: "sibling_plain".to_string(),
                value_id: 3,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![AirInst::Ret { val: Some(5) }],
                }],
                local_values: vec![AirValue { ty: 0, kind: AirValueKind::Arg(0) }],
                arg_value_base: 5,
                strtab_range: None,
            },
            // 4: custom_fn.MTL_VISIBLE_FN_REF
            AirFunction {
                name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                value_id: 4,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: true,
                section: "air.externally_defined".to_string(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: 5,
                strtab_range: None,
            },
        ],
        module_values: vec![
            AirValue { ty: 1, kind: AirValueKind::Function(0) },
            AirValue { ty: 1, kind: AirValueKind::Function(1) },
            AirValue { ty: 1, kind: AirValueKind::Function(2) },
            AirValue { ty: 1, kind: AirValueKind::Function(3) },
            AirValue { ty: 1, kind: AirValueKind::Function(4) },
        ],
        metadata: vec![
            AirMd::String("air.visible_function_reference".to_string()),
            AirMd::Value { ty: 1, val: 4 },
            AirMd::String("custom_fn".to_string()),
            AirMd::Node(vec![Some(0), Some(1), Some(2)]),
        ],
        named_metadata: BTreeMap::from([(
            "air.visible_function_references".to_string(),
            vec![3],
        )]),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let expected = vec![(4, "custom_fn".to_string())];
    assert_eq!(parse_visible_function_refs_for_entry(&m, Some("direct_caller")), expected);
    assert_eq!(
        parse_visible_function_refs_for_entry(&m, Some("transitive_caller")),
        expected
    );
    assert!(parse_visible_function_refs_for_entry(&m, Some("sibling_plain")).is_empty());
    assert!(parse_visible_function_refs_for_entry(&m, Some("missing_kernel")).is_empty());
    assert_eq!(parse_visible_function_refs_for_entry(&m, None), expected);
}

#[test]
fn parse_visible_function_refs_for_entry_visits_local_constants() {
    use crate::air_ir::{AirBasicBlock, CastOp};
    use std::collections::BTreeMap;

    let m = AirModule {
        types: vec![
            AirType::Int(32),
            AirType::Function {
                ret: 0,
                params: vec![0],
                vararg: false,
            },
            AirType::Pointer {
                pointee: Some(1),
                addr_space: 0,
            },
        ],
        globals: Vec::new(),
        functions: vec![
            // 0: local_const_caller references custom_fn via function-local ConstCast (val 4)
            AirFunction {
                name: "local_const_caller".to_string(),
                value_id: 0,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(5),
                            ty: 0,
                            callee: 4,
                            args: vec![3],
                        },
                        AirInst::Ret { val: Some(5) },
                    ],
                }],
                local_values: vec![
                    AirValue { ty: 0, kind: AirValueKind::Arg(0) },
                    AirValue {
                        ty: 2,
                        kind: AirValueKind::Const(AirConst::ConstCast {
                            op: CastOp::BitCast,
                            val: 2,
                        }),
                    },
                    AirValue { ty: 0, kind: AirValueKind::Inst },
                ],
                arg_value_base: 3,
                strtab_range: None,
            },
            // 1: plain_sibling
            AirFunction {
                name: "plain_sibling".to_string(),
                value_id: 1,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: false,
                section: String::new(),
                blocks: vec![AirBasicBlock {
                    insts: vec![AirInst::Ret { val: Some(3) }],
                }],
                local_values: vec![AirValue { ty: 0, kind: AirValueKind::Arg(0) }],
                arg_value_base: 3,
                strtab_range: None,
            },
            // 2: custom_fn.MTL_VISIBLE_FN_REF
            AirFunction {
                name: "custom_fn.MTL_VISIBLE_FN_REF".to_string(),
                value_id: 2,
                func_ty: 1,
                ret_ty: 0,
                param_tys: vec![0],
                is_proto: true,
                section: "air.externally_defined".to_string(),
                blocks: Vec::new(),
                local_values: Vec::new(),
                arg_value_base: 3,
                strtab_range: None,
            },
        ],
        module_values: vec![
            AirValue { ty: 1, kind: AirValueKind::Function(0) },
            AirValue { ty: 1, kind: AirValueKind::Function(1) },
            AirValue { ty: 1, kind: AirValueKind::Function(2) },
        ],
        metadata: vec![
            AirMd::String("air.visible_function_reference".to_string()),
            AirMd::Value { ty: 1, val: 2 },
            AirMd::String("custom_fn".to_string()),
            AirMd::Node(vec![Some(0), Some(1), Some(2)]),
        ],
        named_metadata: BTreeMap::from([(
            "air.visible_function_references".to_string(),
            vec![3],
        )]),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let expected = vec![(2, "custom_fn".to_string())];
    assert_eq!(
        parse_visible_function_refs_for_entry(&m, Some("local_const_caller")),
        expected
    );
    assert!(parse_visible_function_refs_for_entry(&m, Some("plain_sibling")).is_empty());
}

#[test]
fn air_types_compatible_allows_opaque_pointee_in_matching_addr_space() {
    let m_caller = AirModule {
        types: vec![
            AirType::Struct {
                name: Some("struct.metal::texture2d_array.1230".to_string()),
                packed: false,
                fields: vec![],
            },
            AirType::Pointer {
                pointee: Some(0),
                addr_space: 8,
            },
            AirType::Struct {
                name: Some("struct._MPSKernelInOut".to_string()),
                packed: false,
                fields: vec![1],
            },
            AirType::Pointer {
                pointee: Some(2),
                addr_space: 0,
            },
            AirType::Pointer {
                pointee: Some(0),
                addr_space: 1,
            },
        ],
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: String::new(),
        data_layout: String::new(),
    };
    let m_callee = AirModule {
        types: vec![
            AirType::Opaque,
            AirType::Pointer {
                pointee: Some(0),
                addr_space: 8,
            },
            AirType::Struct {
                name: Some("struct._MPSKernelInOut".to_string()),
                packed: false,
                fields: vec![1],
            },
            AirType::Pointer {
                pointee: Some(2),
                addr_space: 0,
            },
        ],
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: String::new(),
        data_layout: String::new(),
    };

    assert!(air_types_compatible(&m_caller, 3, &m_callee, 3));
    assert!(air_types_compatible(&m_callee, 3, &m_caller, 3));
    // Different address spaces must still be rejected even with opaque pointee.
    assert!(!air_types_compatible(&m_caller, 4, &m_callee, 1));
}

#[test]
fn verify_closed_call_graph_rejects_cycles_indirect_calls_and_unresolved_vft() {
    let make_fn = |name: &str, value_id: ValueId, blocks: Vec<AirBasicBlock>| AirFunction {
        name: name.to_string(),
        value_id,
        func_ty: 1,
        ret_ty: 0,
        param_tys: vec![0],
        is_proto: blocks.is_empty(),
        section: String::new(),
        blocks,
        local_values: vec![
            AirValue {
                ty: 0,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: 0,
                kind: AirValueKind::Inst,
            },
        ],
        arg_value_base: 3,
        strtab_range: None,
    };

    // 1. Cycle between helper_a (1) and helper_b (2) reachable from entry (0).
    let cyclic = AirModule {
        types: vec![
            AirType::Float,
            AirType::Function {
                ret: 0,
                params: vec![0],
                vararg: false,
            },
        ],
        globals: Vec::new(),
        functions: vec![
            make_fn(
                "entry",
                0,
                vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(4),
                            ty: 0,
                            callee: 1,
                            args: vec![3],
                        },
                        AirInst::Ret { val: Some(4) },
                    ],
                }],
            ),
            make_fn(
                "helper_a",
                1,
                vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(4),
                            ty: 0,
                            callee: 2,
                            args: vec![3],
                        },
                        AirInst::Ret { val: Some(4) },
                    ],
                }],
            ),
            make_fn(
                "helper_b",
                2,
                vec![AirBasicBlock {
                    insts: vec![
                        AirInst::Call {
                            result: Some(4),
                            ty: 0,
                            callee: 1,
                            args: vec![3],
                        },
                        AirInst::Ret { val: Some(4) },
                    ],
                }],
            ),
        ],
        module_values: vec![
            AirValue {
                ty: 1,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: 1,
                kind: AirValueKind::Function(1),
            },
            AirValue {
                ty: 1,
                kind: AirValueKind::Function(2),
            },
        ],
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: String::new(),
        data_layout: String::new(),
    };
    let err = verify_closed_call_graph(&cyclic, Some("entry"))
        .expect_err("reachable helper cycle must fail closed");
    assert!(err.to_string().contains("cycle"), "unexpected error: {err}");

    // 2. Residual indirect call (callee is arg value 3, not AirValueKind::Function).
    let mut indirect = cyclic.clone();
    indirect.functions[0].blocks[0].insts[0] = AirInst::Call {
        result: Some(4),
        ty: 0,
        callee: 3,
        args: vec![3],
    };
    let err2 = verify_closed_call_graph(&indirect, Some("entry"))
        .expect_err("residual indirect call must fail closed");
    assert!(
        err2.to_string().contains("indirect"),
        "unexpected error: {err2}"
    );

    // 3. Unresolved *.MTL_VISIBLE_FN_REF declaration fails closed.
    let mut unresolved = cyclic.clone();
    unresolved.functions[1].name = "missing.MTL_VISIBLE_FN_REF".to_string();
    unresolved.functions[1].blocks.clear();
    unresolved.functions[1].is_proto = true;
    let err3 = verify_closed_call_graph(&unresolved, Some("entry"))
        .expect_err("unresolved visible ref must fail closed");
    assert!(
        err3.to_string().contains("unresolved visible"),
        "unexpected error: {err3}"
    );
}
