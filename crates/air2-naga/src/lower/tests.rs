// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind,
    BinOp, CastOp, CmpPred,
};
use air2_core::graphics_ir::ShaderStageKind;

use super::*;
use air2_core::air_ir::AirMd;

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

#[test]
fn cyclic_struct_type_is_rejected_without_stack_overflow() {
    let mut m = empty_air_module();
    m.types.push(AirType::Struct {
        name: Some("cycle".to_string()),
        packed: false,
        fields: vec![0],
    });
    assert!(m.type_layout(0, 0).is_err());
}

#[test]
fn nonfinite_float_uses_runtime_local_bitcast_and_validates() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_ptr_f32 = 3;
    let ty_fn = 4;
    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32],
            vararg: false,
        },
    ];
    // Module values: 0 = kernel function, 1 = -inf f32 constant, 2 = i32 0 (slot index)
    m.module_values = vec![
        AirValue {
            ty: ty_fn,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(f32::NEG_INFINITY)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
    ];
    let arg_id = m.module_values.len();
    m.functions.push(AirFunction {
        name: "neg_inf_store".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_id,
        local_values: vec![AirValue {
            ty: ty_ptr_f32,
            kind: AirValueKind::Arg(0),
        }],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Store {
                    ptr: arg_id,
                    val: 1,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });
    // Minimal `air.kernel` metadata declaring arg 0 as `air.buffer` slot 0.
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata
        .insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(
        &m,
        "neg_inf_store",
        &CompileOptions {
            workgroup_size: [1, 1, 1],
            ..Default::default()
        },
    )
    .expect("neg_inf_store should validate cleanly in Naga");
    let wgsl = crate::to_wgsl(&lowered).expect("WGSL emission");
    assert!(
        wgsl.contains("_air_nf_bits"),
        "non-finite float must use runtime local var to satisfy Dawn/Tint:\n{wgsl}"
    );
}

#[test]
fn signed_math_intrinsic_missing_args_returns_err_instead_of_panicking() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_ptr_i32 = 2;
    let ty_fn = 3;
    let ty_smin_fn = 4;
    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32, ty_i32],
            vararg: false,
        },
    ];
    m.module_values = vec![
        AirValue {
            ty: ty_fn,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_smin_fn,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
    ];
    let arg_id = m.module_values.len();
    m.functions.push(AirFunction {
        name: "bad_smin".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_id,
        local_values: vec![
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Call {
                    result: Some(arg_id + 1),
                    ty: ty_i32,
                    callee: 1,
                    args: vec![],
                },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });
    m.functions.push(AirFunction {
        name: "llvm.smin.i32".to_string(),
        value_id: 1,
        func_ty: ty_smin_fn,
        ret_ty: ty_i32,
        param_tys: vec![ty_i32, ty_i32],
        is_proto: true,
        section: String::new(),
        arg_value_base: arg_id,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata
        .insert("air.kernel".to_string(), vec![6]);

    assert!(lower_kernel(&m, "bad_smin", &CompileOptions::default()).is_err());
}

fn assert_valid_wgsl_and_spirv(
    lowered: &LoweredKernel,
    #[allow(unused_variables)] expected_stage: naga::ShaderStage,
    #[allow(unused_variables)] expected_entry: &str,
) -> String {
    let wgsl = crate::to_wgsl(lowered).expect("WGSL emission should succeed");
    assert!(!wgsl.is_empty());

    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(lowered).expect("Vulkan 1.3 SPIR-V emission should succeed");
        assert!(words.len() > 16, "SPIR-V binary too small");
        assert_eq!(words[0], 0x0723_0203, "invalid SPIR-V magic word");
        assert!(
            words[1] >= 0x0001_0500,
            "expected SPIR-V >= 1.5 for Vulkan 1.3, got 0x{:08x}",
            words[1]
        );
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let spv_in_opts = naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        };
        let parsed = naga::front::spv::parse_u8_slice(&bytes, &spv_in_opts)
            .unwrap_or_else(|e| panic!("naga::front::spv failed for '{expected_entry}': {e}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&parsed).unwrap_or_else(|e| {
            panic!(
                "SPIR-V round-trip validation failed for '{expected_entry}': {}",
                e.emit_to_string("")
            )
        });
        let ep = parsed
            .entry_points
            .iter()
            .find(|e| e.name == expected_entry)
            .expect("round-tripped SPIR-V missing entry point");
        assert_eq!(ep.stage, expected_stage);
    }

    wgsl
}

#[test]
fn fragment_bool_varying_input_branch_and_select_validate_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_i1 = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_v2i1 = 3;
    let ty_v2f32 = 4;
    let ty_v4f32 = 5;
    let ty_fn = 6;
    m.types = vec![
        AirType::Int(1),
        AirType::Int(32),
        AirType::Float,
        AirType::Vector {
            elem: ty_i1,
            len: 2,
        },
        AirType::Vector {
            elem: ty_f32,
            len: 2,
        },
        AirType::Vector {
            elem: ty_f32,
            len: 4,
        },
        AirType::Function {
            ret: ty_v4f32,
            params: vec![ty_v4f32, ty_i1, ty_v2i1],
            vararg: false,
        },
    ];
    // Module values:
    // 0: fn, 1: i32 0, 2: i32 1, 3: i32 2, 4: i1 true,
    // 5: f32 1.0, 6: f32 0.25, 7: v2f32 {1.0, 1.0}, 8: v2f32 {0.5, 0.5},
    // 9: v4f32 zero, 10: i32 3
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
            ty: ty_i1,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(0.25)),
        },
        AirValue {
            ty: ty_v2f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_v2f32,
            kind: AirValueKind::Const(AirConst::Float32(0.5)),
        },
        AirValue {
            ty: ty_v4f32,
            kind: AirValueKind::Const(AirConst::Null),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(3)),
        },
    ];
    let base = m.module_values.len();
    let arg_pos = base;
    let arg_flag = base + 1;
    let arg_mask2 = base + 2;
    let v_inv = base + 3;
    let v_sel_f = base + 4;
    let v_zext = base + 5;
    let v_zext_f = base + 6;
    let v_sel_v2 = base + 7;
    let v_x = base + 8;
    let v_y = base + 9;
    let v_then_0 = base + 10;
    let v_then_1 = base + 11;
    let v_then_2 = base + 12;
    let v_then_3 = base + 13;
    let v_phi = base + 14;

    m.functions.push(AirFunction {
        name: "bool_varying_fragment".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_v4f32, ty_i1, ty_v2i1],
        is_proto: false,
        section: String::new(),
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_v4f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i1, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_v2i1, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v2f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            // bb0: directly branch on i1 fragment varying `arg_flag`
            AirBasicBlock {
                insts: vec![AirInst::CondBr {
                    cond: arg_flag,
                    true_dest: 1,
                    false_dest: 2,
                }],
            },
            // bb1: exercise xor/select/zext on scalar bool varying and vector select on bool2 varying
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_inv,
                        ty: ty_i1,
                        op: BinOp::Xor,
                        lhs: arg_flag,
                        rhs: 4,
                    },
                    AirInst::Select {
                        result: v_sel_f,
                        ty: ty_f32,
                        cond: v_inv,
                        true_val: 5,
                        false_val: 6,
                    },
                    AirInst::Cast {
                        result: v_zext,
                        ty: ty_i32,
                        op: CastOp::ZExt,
                        operand: arg_flag,
                    },
                    AirInst::Cast {
                        result: v_zext_f,
                        ty: ty_f32,
                        op: CastOp::UiToFp,
                        operand: v_zext,
                    },
                    AirInst::Select {
                        result: v_sel_v2,
                        ty: ty_v2f32,
                        cond: arg_mask2,
                        true_val: 7,
                        false_val: 8,
                    },
                    AirInst::ExtractElement {
                        result: v_x,
                        ty: ty_f32,
                        vec: v_sel_v2,
                        index: 1,
                    },
                    AirInst::ExtractElement {
                        result: v_y,
                        ty: ty_f32,
                        vec: v_sel_v2,
                        index: 2,
                    },
                    AirInst::InsertElement {
                        result: v_then_0,
                        ty: ty_v4f32,
                        vec: 9,
                        elem: v_x,
                        index: 1,
                    },
                    AirInst::InsertElement {
                        result: v_then_1,
                        ty: ty_v4f32,
                        vec: v_then_0,
                        elem: v_y,
                        index: 2,
                    },
                    AirInst::InsertElement {
                        result: v_then_2,
                        ty: ty_v4f32,
                        vec: v_then_1,
                        elem: v_sel_f,
                        index: 3,
                    },
                    AirInst::InsertElement {
                        result: v_then_3,
                        ty: ty_v4f32,
                        vec: v_then_2,
                        elem: v_zext_f,
                        index: 10,
                    },
                    AirInst::Br { dest: 2 },
                ],
            },
            // bb2: merge and return color0
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi,
                        ty: ty_v4f32,
                        incoming: vec![(v_then_3, 1), (arg_pos, 0)],
                    },
                    AirInst::Ret { val: Some(v_phi) },
                ],
            },
        ],
        strtab_range: None,
    });

    // !air.fragment metadata matching Apple AIR fragment stage-in bool & bool2 varyings.
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },                      // 0: fn
        AirMd::String("air.render_target".to_string()),          // 1
        AirMd::Value { ty: ty_i32, val: 1 },                     // 2: i32 0
        AirMd::String("air.arg_type_name".to_string()),          // 3
        AirMd::String("float4".to_string()),                     // 4
        AirMd::Node(vec![Some(1), Some(2), Some(2), Some(3), Some(4)]), // 5: rt0
        AirMd::Node(vec![Some(5)]),                              // 6: outputs
        AirMd::String("air.position".to_string()),               // 7
        AirMd::String("air.arg_name".to_string()),               // 8
        AirMd::String("pos".to_string()),                        // 9
        AirMd::Node(vec![Some(2), Some(7), Some(3), Some(4), Some(8), Some(9)]), // 10: arg0
        AirMd::Value { ty: ty_i32, val: 2 },                     // 11: i32 1
        AirMd::String("air.fragment_input".to_string()),         // 12
        AirMd::String("user(flag)".to_string()),                 // 13
        AirMd::String("air.flat".to_string()),                   // 14
        AirMd::String("bool".to_string()),                       // 15
        AirMd::String("flag".to_string()),                       // 16
        AirMd::Node(vec![
            Some(11), Some(12), Some(13), Some(14), Some(3), Some(15), Some(8), Some(16),
        ]), // 17: arg1
        AirMd::Value { ty: ty_i32, val: 3 },                     // 18: i32 2
        AirMd::String("user(mask_xy)".to_string()),              // 19
        AirMd::String("bool2".to_string()),                      // 20
        AirMd::String("mask_xy".to_string()),                    // 21
        AirMd::Node(vec![
            Some(18), Some(12), Some(19), Some(14), Some(3), Some(20), Some(8), Some(21),
        ]), // 22: arg2
        AirMd::Node(vec![Some(10), Some(17), Some(22)]),         // 23: inputs
        AirMd::Node(vec![Some(0), Some(6), Some(23)]),           // 24: entry
    ];
    m.named_metadata
        .insert("air.fragment".to_string(), vec![24]);

    let lowered = lower_shader(
        &m,
        "bool_varying_fragment",
        Some(ShaderStageKind::Fragment),
        &CompileOptions::default(),
    )
    .expect("bool varying fragment shader should validate cleanly in Naga");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Fragment,
        "bool_varying_fragment",
    );
    assert!(
        wgsl.contains("@interpolate(flat) in_flag: u32"),
        "scalar bool varying must enter as flat u32:\n{wgsl}"
    );
    assert!(
        wgsl.contains("@interpolate(flat) in_mask_xy: vec2<u32>"),
        "vector bool varying must enter as flat vec2<u32>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("in_flag != 0u"),
        "scalar bool varying must be coerced to bool before branch:\n{wgsl}"
    );
    assert!(
        wgsl.contains("in_mask_xy != vec2(0u)"),
        "vector bool varying must be coerced to vec2<bool>:\n{wgsl}"
    );
}

#[test]
fn vertex_bool_attribute_input_and_output_validate_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_i1 = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_v4f32 = 3;
    let ty_out = 4;
    let ty_fn = 5;
    m.types = vec![
        AirType::Int(1),
        AirType::Int(32),
        AirType::Float,
        AirType::Vector {
            elem: ty_f32,
            len: 4,
        },
        AirType::Struct {
            name: Some("vs_out".to_string()),
            packed: false,
            fields: vec![ty_v4f32, ty_i1],
        },
        AirType::Function {
            ret: ty_out,
            params: vec![ty_i1],
            vararg: false,
        },
    ];
    // Module values: 0 = fn, 1 = i32 0, 2 = i1 true, 3 = v4f32 1.0, 4 = v4f32 0.0, 5 = undef vs_out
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
            ty: ty_i1,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
        AirValue {
            ty: ty_v4f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_v4f32,
            kind: AirValueKind::Const(AirConst::Null),
        },
        AirValue {
            ty: ty_out,
            kind: AirValueKind::Const(AirConst::Undef),
        },
    ];
    let base = m.module_values.len();
    let arg_enabled = base;
    let v_not = base + 1;
    let v_phi = base + 2;
    let v_ins0 = base + 3;
    let v_ins1 = base + 4;

    m.functions.push(AirFunction {
        name: "bool_attr_vertex".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_out,
        param_tys: vec![ty_i1],
        is_proto: false,
        section: String::new(),
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_i1, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_out, kind: AirValueKind::Inst },
            AirValue { ty: ty_out, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![AirInst::CondBr {
                    cond: arg_enabled,
                    true_dest: 1,
                    false_dest: 2,
                }],
            },
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 2 }],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi,
                        ty: ty_v4f32,
                        incoming: vec![(3, 1), (4, 0)],
                    },
                    AirInst::BinOp {
                        result: v_not,
                        ty: ty_i1,
                        op: BinOp::Xor,
                        lhs: arg_enabled,
                        rhs: 2,
                    },
                    AirInst::InsertValue {
                        result: v_ins0,
                        ty: ty_out,
                        agg: 5,
                        elem: v_phi,
                        indices: vec![0],
                    },
                    AirInst::InsertValue {
                        result: v_ins1,
                        ty: ty_out,
                        agg: v_ins0,
                        elem: v_not,
                        indices: vec![1],
                    },
                    AirInst::Ret { val: Some(v_ins1) },
                ],
            },
        ],
        strtab_range: None,
    });

    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },                      // 0
        AirMd::String("air.position".to_string()),               // 1
        AirMd::String("air.vertex_output".to_string()),          // 2
        AirMd::String("user(enabled)".to_string()),              // 3
        AirMd::String("air.arg_type_name".to_string()),          // 4
        AirMd::String("bool".to_string()),                       // 5
        AirMd::String("air.arg_name".to_string()),               // 6
        AirMd::String("enabled".to_string()),                    // 7
        AirMd::Node(vec![Some(1)]),                              // 8: out0 position
        AirMd::Node(vec![Some(2), Some(3), Some(4), Some(5), Some(6), Some(7)]), // 9: out1 bool
        AirMd::Node(vec![Some(8), Some(9)]),                     // 10: outputs
        AirMd::Value { ty: ty_i32, val: 1 },                     // 11: i32 0
        AirMd::String("air.vertex_input".to_string()),           // 12
        AirMd::String("air.location_index".to_string()),         // 13
        AirMd::Node(vec![
            Some(11), Some(12), Some(13), Some(11), Some(4), Some(5), Some(6), Some(7),
        ]), // 14: arg0 attr(0) bool
        AirMd::Node(vec![Some(14)]),                             // 15: inputs
        AirMd::Node(vec![Some(0), Some(10), Some(15)]),          // 16: entry
    ];
    m.named_metadata
        .insert("air.vertex".to_string(), vec![16]);

    let lowered = lower_shader(
        &m,
        "bool_attr_vertex",
        Some(ShaderStageKind::Vertex),
        &CompileOptions::default(),
    )
    .expect("bool attribute vertex shader should validate cleanly in Naga");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Vertex,
        "bool_attr_vertex",
    );
    assert!(
        wgsl.contains("@location(0) in_enabled: u32"),
        "bool vertex attribute must enter as u32:\n{wgsl}"
    );
    assert!(
        wgsl.contains("@location(0) @interpolate(flat) enabled: u32"),
        "bool vertex output must exit as flat u32:\n{wgsl}"
    );
}

#[test]
fn fptoui_i1_and_bool_arith_conditions_validate_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i1 = 1;
    let ty_i32 = 2;
    let ty_f32 = 3;
    let ty_ptr_f32 = 4;
    let ty_fn = 5;
    m.types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32],
            vararg: false,
        },
    ];
    // Module values: 0 = fn, 1 = i32 0, 2 = f32 1.0, 3 = f32 2.0, 4 = i32 7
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
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(2.0)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(7)),
        },
    ];
    let base = m.module_values.len();
    let arg_buf = base;
    let v_ld = base + 1;
    let v_b1 = base + 2;
    let v_b2 = base + 3;
    let v_badd = base + 4;
    let v_bmul = base + 5;
    let v_sel = base + 6;
    let v_phi = base + 7;

    m.functions.push(AirFunction {
        name: "bool_casts_and_conds".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_ld,
                        ty: ty_f32,
                        ptr: arg_buf,
                        align: 4,
                    },
                    AirInst::Cast {
                        result: v_b1,
                        ty: ty_i1,
                        op: CastOp::FpToUi,
                        operand: v_ld,
                    },
                    AirInst::Cast {
                        result: v_b2,
                        ty: ty_i1,
                        op: CastOp::FpToSi,
                        operand: v_ld,
                    },
                    AirInst::BinOp {
                        result: v_badd,
                        ty: ty_i1,
                        op: BinOp::Add,
                        lhs: v_b1,
                        rhs: v_b2,
                    },
                    AirInst::BinOp {
                        result: v_bmul,
                        ty: ty_i1,
                        op: BinOp::Mul,
                        lhs: v_badd,
                        rhs: v_b1,
                    },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_f32,
                        cond: v_bmul,
                        true_val: 2,
                        false_val: 3,
                    },
                    AirInst::CondBr {
                        cond: v_b1,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 2 }],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi,
                        ty: ty_f32,
                        incoming: vec![(v_sel, 1), (2, 0)],
                    },
                    AirInst::Store {
                        ptr: arg_buf,
                        val: v_phi,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
        strtab_range: None,
    });

    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 1 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata
        .insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(
        &m,
        "bool_casts_and_conds",
        &CompileOptions {
            workgroup_size: [1, 1, 1],
            ..Default::default()
        },
    )
    .expect("fptoui/fptosi to i1 and i1 binops should validate cleanly in Naga");
    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "bool_casts_and_conds",
    );
}

fn build_const_struct_compute_module(
    struct_words: u32,
    dynamic_index: bool,
    second_const_struct: bool,
) -> AirModule {
    let mut m = empty_air_module();
    let ty_void = 0usize;
    let ty_i32 = 1usize;
    let ty_f32 = 2usize;
    let ty_dev_f32_ptr = 3usize;
    let ty_const_struct = 4usize;
    let ty_const_ptr = 5usize;
    let ty_f32_const_ptr = 6usize;
    let ty_fn = 7usize;

    let struct_fields = vec![ty_f32; struct_words as usize];
    let mut params = vec![ty_dev_f32_ptr, ty_const_ptr];
    if second_const_struct {
        params.push(ty_const_ptr);
    }
    if dynamic_index {
        params.push(ty_i32);
    }

    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Struct {
            name: Some("Params".to_string()),
            packed: false,
            fields: struct_fields,
        },
        AirType::Pointer {
            pointee: Some(ty_const_struct),
            addr_space: 2,
        },
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 2,
        },
        AirType::Function {
            ret: ty_void,
            params: params.clone(),
            vararg: false,
        },
    ];

    // Module values:
    // 0 = fn
    // 1 = i32 0
    // 2 = i32 1
    // 3 = i32 2
    // 4 = i32 (struct_words - 1)
    // 5 = i32 (struct_words * 4)  (air.buffer_size)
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
            kind: AirValueKind::Const(AirConst::Int((struct_words - 1) as u64)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int((struct_words * 4) as u64)),
        },
    ];

    let arg_base = 6usize;
    let arg_out = arg_base;
    let arg_params = arg_base + 1;
    let arg_params2 = if second_const_struct {
        Some(arg_base + 2)
    } else {
        None
    };
    let arg_tid = if dynamic_index {
        Some(arg_base + 2 + usize::from(second_const_struct))
    } else {
        None
    };

    let mut local_values: Vec<AirValue> = params
        .iter()
        .enumerate()
        .map(|(i, &ty)| AirValue {
            ty,
            kind: AirValueKind::Arg(i),
        })
        .collect();
    let mut alloc = |ty: usize| {
        let id = arg_base + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let mut insts = Vec::new();
    let mut v_sum;

    if let Some(tid) = arg_tid {
        // Dynamically index into the constant buffer as f32* via GEP(tid).
        let v_cast = alloc(ty_f32_const_ptr);
        let v_gep_dyn = alloc(ty_f32_const_ptr);
        v_sum = alloc(ty_f32);
        insts.push(AirInst::Cast {
            result: v_cast,
            ty: ty_f32_const_ptr,
            op: CastOp::BitCast,
            operand: arg_params,
        });
        insts.push(AirInst::Gep {
            result: v_gep_dyn,
            ty: ty_f32_const_ptr,
            source_elem_ty: Some(ty_f32),
            base: v_cast,
            indices: vec![tid],
        });
        insts.push(AirInst::Load {
            result: v_sum,
            ty: ty_f32,
            ptr: v_gep_dyn,
            align: 4,
        });
    } else {
        let v_gep0 = alloc(ty_f32_const_ptr);
        let v_ld0 = alloc(ty_f32);
        let v_gep_last = alloc(ty_f32_const_ptr);
        let v_ld_last = alloc(ty_f32);
        v_sum = alloc(ty_f32);
        insts.push(AirInst::Gep {
            result: v_gep0,
            ty: ty_f32_const_ptr,
            source_elem_ty: Some(ty_const_struct),
            base: arg_params,
            indices: vec![1, 1], // field 0
        });
        insts.push(AirInst::Load {
            result: v_ld0,
            ty: ty_f32,
            ptr: v_gep0,
            align: 4,
        });
        insts.push(AirInst::Gep {
            result: v_gep_last,
            ty: ty_f32_const_ptr,
            source_elem_ty: Some(ty_const_struct),
            base: arg_params,
            indices: vec![1, 4], // field (struct_words - 1)
        });
        insts.push(AirInst::Load {
            result: v_ld_last,
            ty: ty_f32,
            ptr: v_gep_last,
            align: 4,
        });
        insts.push(AirInst::BinOp {
            result: v_sum,
            ty: ty_f32,
            op: BinOp::FAdd,
            lhs: v_ld0,
            rhs: v_ld_last,
        });
    }

    if let Some(p2) = arg_params2 {
        let v_p2_gep = alloc(ty_f32_const_ptr);
        let v_p2_ld = alloc(ty_f32);
        let v_sum2 = alloc(ty_f32);
        insts.push(AirInst::Gep {
            result: v_p2_gep,
            ty: ty_f32_const_ptr,
            source_elem_ty: Some(ty_const_struct),
            base: p2,
            indices: vec![1, 1],
        });
        insts.push(AirInst::Load {
            result: v_p2_ld,
            ty: ty_f32,
            ptr: v_p2_gep,
            align: 4,
        });
        insts.push(AirInst::BinOp {
            result: v_sum2,
            ty: ty_f32,
            op: BinOp::FAdd,
            lhs: v_sum,
            rhs: v_p2_ld,
        });
        v_sum = v_sum2;
    }

    insts.push(AirInst::Store {
        ptr: arg_out,
        val: v_sum,
        align: 4,
    });
    insts.push(AirInst::Ret { val: None });

    m.functions.push(AirFunction {
        name: "const_struct_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: params,
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
        strtab_range: None,
    });

    // Metadata entries:
    // 0: fn val
    // 1: "air.buffer"
    // 2: "air.location_index"
    // 3: "air.address_space"
    // 4: "air.read"
    // 5: "air.read_write"
    // 6: "air.buffer_size"
    // 7: i32 0 (val 1)
    // 8: i32 1 (val 2)
    // 9: i32 2 (val 3)
    // 10: i32 (struct_words * 4) (val 5)
    // 11: "air.thread_position_in_grid"
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::String("air.address_space".to_string()),
        AirMd::String("air.read".to_string()),
        AirMd::String("air.read_write".to_string()),
        AirMd::String("air.buffer_size".to_string()),
        AirMd::Value { ty: ty_i32, val: 1 },
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Value { ty: ty_i32, val: 3 },
        AirMd::Value { ty: ty_i32, val: 5 },
        AirMd::String("air.thread_position_in_grid".to_string()),
    ];

    // Arg 0: device rw buffer(0)
    let md_arg0 = m.metadata.len();
    m.metadata.push(AirMd::Node(vec![
        Some(7),
        Some(1),
        Some(2),
        Some(7),
        Some(3),
        Some(8),
        Some(5),
    ]));
    // Arg 1: constant ro buffer(1), buffer_size = struct_words * 4
    let md_arg1 = m.metadata.len();
    m.metadata.push(AirMd::Node(vec![
        Some(8),
        Some(1),
        Some(2),
        Some(8),
        Some(3),
        Some(9),
        Some(4),
        Some(6),
        Some(10),
    ]));
    let mut arg_list = vec![Some(md_arg0), Some(md_arg1)];

    if second_const_struct {
        let md_arg2 = m.metadata.len();
        m.metadata.push(AirMd::Node(vec![
            Some(9),
            Some(1),
            Some(2),
            Some(9),
            Some(3),
            Some(9),
            Some(4),
            Some(6),
            Some(10),
        ]));
        arg_list.push(Some(md_arg2));
    }
    if dynamic_index {
        let tid_idx_md = if second_const_struct {
            // val for 3 not needed since dynamic_index & second_const_struct aren't combined
            9
        } else {
            9
        };
        let md_tid = m.metadata.len();
        m.metadata
            .push(AirMd::Node(vec![Some(tid_idx_md), Some(11)]));
        arg_list.push(Some(md_tid));
    }

    let md_inputs = m.metadata.len();
    m.metadata.push(AirMd::Node(arg_list));
    let md_kernel = m.metadata.len();
    m.metadata
        .push(AirMd::Node(vec![Some(0), None, Some(md_inputs)]));
    m.named_metadata
        .insert("air.kernel".to_string(), vec![md_kernel]);
    m
}

#[cfg(not(target_arch = "wasm32"))]
fn spirv_has_push_constant_var(words: &[u32]) -> bool {
    const OP_VARIABLE: u16 = 59;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    let mut pos = 5usize;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        if op == OP_VARIABLE && wc >= 4 && words[pos + 3] == STORAGE_CLASS_PUSH_CONSTANT {
            return true;
        }
        pos += wc;
    }
    false
}

#[test]
fn immediate_address_space_is_opt_in_and_validates_wgsl_and_spirv() {
    let m = build_const_struct_compute_module(8, false, false); // 32B constant struct

    // 1. Default options: immediate lowering MUST be disabled (100% unchanged).
    let default_lowered = lower_kernel(
        &m,
        "const_struct_kernel",
        &CompileOptions {
            workgroup_size: [1, 1, 1],
            ..Default::default()
        },
    )
    .expect("default lowering should succeed");
    assert_eq!(default_lowered.immediate_buffer, None);
    assert_eq!(default_lowered.bindings.len(), 2);
    let default_wgsl = assert_valid_wgsl_and_spirv(
        &default_lowered,
        naga::ShaderStage::Compute,
        "const_struct_kernel",
    );
    assert!(!default_wgsl.contains("immediate_address_space"));
    assert!(!default_wgsl.contains("var<immediate>"));
    #[cfg(not(target_arch = "wasm32"))]
    {
        let spv = crate::to_spirv(&default_lowered).expect("default spirv");
        assert!(!spirv_has_push_constant_var(&spv));
    }

    // 2. Opt-in `max_immediate_bytes: 256`: promotes 32B constant struct at slot 1.
    let imm_lowered = lower_kernel(
        &m,
        "const_struct_kernel",
        &CompileOptions {
            workgroup_size: [1, 1, 1],
            max_immediate_bytes: MAX_IMMEDIATE_BYTES,
            ..Default::default()
        },
    )
    .expect("opt-in immediate lowering should succeed");
    assert_eq!(
        imm_lowered.immediate_buffer,
        Some(ImmediateBufferInfo {
            slot: 1,
            size_bytes: 32,
        })
    );
    assert_eq!(imm_lowered.bindings.len(), 1);
    assert_eq!(imm_lowered.bindings[0].binding, 0);

    let imm_wgsl = assert_valid_wgsl_and_spirv(
        &imm_lowered,
        naga::ShaderStage::Compute,
        "const_struct_kernel",
    );
    assert!(
        imm_wgsl.starts_with("requires immediate_address_space;\n"),
        "expected immediate_address_space directive:\n{imm_wgsl}"
    );
    assert!(
        imm_wgsl.contains("var<immediate> imm_buf_1"),
        "expected immediate global variable:\n{imm_wgsl}"
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        // Round-trip parse and validate emitted WGSL via Naga v31 frontend.
        let parsed_wgsl = naga::front::wgsl::parse_str(&imm_wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}", e.emit_to_string(&imm_wgsl)));
        let mut wgsl_val = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::IMMEDIATES,
        );
        wgsl_val.validate(&parsed_wgsl).unwrap_or_else(|e| {
            panic!(
                "WGSL validation failed:\n{}",
                e.emit_to_string(&imm_wgsl)
            )
        });

        // Verify PushConstant storage class in emitted SPIR-V.
        let spv = crate::to_spirv(&imm_lowered).expect("immediate spirv");
        assert!(
            spirv_has_push_constant_var(&spv),
            "expected PushConstant OpVariable in SPIR-V output"
        );
    }
}

#[test]
fn immediate_address_space_respects_size_limit_dynamic_index_and_single_block_cap() {
    let opt_in = CompileOptions {
        workgroup_size: [1, 1, 1],
        max_immediate_bytes: MAX_IMMEDIATE_BYTES,
        ..Default::default()
    };

    // 1. Constant struct > 256B (65 words = 260B) MUST stay a storage buffer.
    let oversized = build_const_struct_compute_module(65, false, false);
    let lowered_over =
        lower_kernel(&oversized, "const_struct_kernel", &opt_in).expect("oversized lowers");
    assert_eq!(lowered_over.immediate_buffer, None);
    assert_eq!(lowered_over.bindings.len(), 2);
    let over_wgsl = assert_valid_wgsl_and_spirv(
        &lowered_over,
        naga::ShaderStage::Compute,
        "const_struct_kernel",
    );
    assert!(!over_wgsl.contains("var<immediate>"));

    // 2. Dynamically indexed constant buffer MUST stay a storage buffer.
    let dyn_mod = build_const_struct_compute_module(8, true, false);
    let lowered_dyn =
        lower_kernel(&dyn_mod, "const_struct_kernel", &opt_in).expect("dynamic lowers");
    assert_eq!(lowered_dyn.immediate_buffer, None);
    assert_eq!(lowered_dyn.bindings.len(), 2);
    let dyn_wgsl = assert_valid_wgsl_and_spirv(
        &lowered_dyn,
        naga::ShaderStage::Compute,
        "const_struct_kernel",
    );
    assert!(!dyn_wgsl.contains("var<immediate>"));

    // 3. Two small constant structs (slots 1 and 2): promote ONLY slot 1, keep slot 2 storage.
    let two_mod = build_const_struct_compute_module(4, false, true);
    let lowered_two =
        lower_kernel(&two_mod, "const_struct_kernel", &opt_in).expect("two structs lower");
    assert_eq!(
        lowered_two.immediate_buffer,
        Some(ImmediateBufferInfo {
            slot: 1,
            size_bytes: 16,
        })
    );
    assert_eq!(lowered_two.bindings.len(), 2);
    assert_eq!(lowered_two.bindings[0].binding, 0);
    assert_eq!(lowered_two.bindings[1].binding, 2);
    let two_wgsl = assert_valid_wgsl_and_spirv(
        &lowered_two,
        naga::ShaderStage::Compute,
        "const_struct_kernel",
    );
    assert!(two_wgsl.contains("var<immediate> imm_buf_1"));
    assert!(two_wgsl.contains("@binding(2)"));
}

#[cfg(not(target_arch = "wasm32"))]
fn spirv_opcode_count(words: &[u32], target_opcode: u16) -> usize {
    let mut count = 0usize;
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        if op == target_opcode {
            count += 1;
        }
        pos += wc;
    }
    count
}

#[test]
fn relational_any_all_and_float_classification_validate_wgsl_and_spirv() {
    use air2_core::air_ir::AirMd;

    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i1 = 1;
    let ty_i32 = 2;
    let ty_f32 = 3;
    let ty_v4f32 = 4;
    let ty_v4i1 = 5;
    let ty_ptr_f32 = 6;
    let ty_fn_kernel = 7;
    let ty_fn_v4f_to_v4i1 = 8;
    let ty_fn_v4i1_to_i1 = 9;
    let ty_fn_f_to_i1 = 10;

    m.types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Float,
        AirType::Vector {
            elem: ty_f32,
            len: 4,
        },
        AirType::Vector {
            elem: ty_i1,
            len: 4,
        },
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_v4i1,
            params: vec![ty_v4f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i1,
            params: vec![ty_v4i1],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i1,
            params: vec![ty_f32],
            vararg: false,
        },
    ];

    // Module values:
    // 0: kernel fn
    // 1: air.is_nan.v4f32
    // 2: air.is_inf.v4f32
    // 3: air.is_finite.f32
    // 4: air.any.v4i1
    // 5: air.all.v4i1
    // 6: const i32 0
    // 7: const f32 1.0
    // 8: const f32 0.0
    // 9: const v4f32 {1.0, 1.0, 1.0, 1.0}
    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_v4f_to_v4i1,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_fn_v4f_to_v4i1,
            kind: AirValueKind::Function(2),
        },
        AirValue {
            ty: ty_fn_f_to_i1,
            kind: AirValueKind::Function(3),
        },
        AirValue {
            ty: ty_fn_v4i1_to_i1,
            kind: AirValueKind::Function(4),
        },
        AirValue {
            ty: ty_fn_v4i1_to_i1,
            kind: AirValueKind::Function(5),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(0.0)),
        },
        AirValue {
            ty: ty_v4f32,
            kind: AirValueKind::Const(AirConst::Aggregate(vec![7, 7, 7, 7])),
        },
    ];

    let base = m.module_values.len();
    let v_buf = base; // arg 0
    let v_ld = base + 1;
    let v_nan = base + 2;
    let v_inf = base + 3;
    let v_fin = base + 4;
    let v_any = base + 5;
    let v_all = base + 6;
    let v_or1 = base + 7;
    let v_or2 = base + 8;
    let v_sel = base + 9;

    m.functions = vec![
        AirFunction {
            name: "relational_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_f32,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v4i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v4i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_ld,
                        ty: ty_f32,
                        ptr: v_buf,
                        align: 4,
                    },
                    AirInst::Call {
                        result: Some(v_nan),
                        ty: ty_v4i1,
                        callee: 1,
                        args: vec![9],
                    },
                    AirInst::Call {
                        result: Some(v_inf),
                        ty: ty_v4i1,
                        callee: 2,
                        args: vec![9],
                    },
                    AirInst::Call {
                        result: Some(v_fin),
                        ty: ty_i1,
                        callee: 3,
                        args: vec![v_ld],
                    },
                    AirInst::Call {
                        result: Some(v_any),
                        ty: ty_i1,
                        callee: 4,
                        args: vec![v_nan],
                    },
                    AirInst::Call {
                        result: Some(v_all),
                        ty: ty_i1,
                        callee: 5,
                        args: vec![v_inf],
                    },
                    AirInst::BinOp {
                        result: v_or1,
                        ty: ty_i1,
                        op: BinOp::Or,
                        lhs: v_any,
                        rhs: v_all,
                    },
                    AirInst::BinOp {
                        result: v_or2,
                        ty: ty_i1,
                        op: BinOp::And,
                        lhs: v_or1,
                        rhs: v_fin,
                    },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_f32,
                        cond: v_or2,
                        true_val: 7,
                        false_val: 8,
                    },
                    AirInst::Store {
                        ptr: v_buf,
                        val: v_sel,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "air.is_nan.v4f32".to_string(),
            value_id: 1,
            func_ty: ty_fn_v4f_to_v4i1,
            ret_ty: ty_v4i1,
            param_tys: vec![ty_v4f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.is_inf.v4f32".to_string(),
            value_id: 2,
            func_ty: ty_fn_v4f_to_v4i1,
            ret_ty: ty_v4i1,
            param_tys: vec![ty_v4f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.is_finite.f32".to_string(),
            value_id: 3,
            func_ty: ty_fn_f_to_i1,
            ret_ty: ty_i1,
            param_tys: vec![ty_f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.any.v4i1".to_string(),
            value_id: 4,
            func_ty: ty_fn_v4i1_to_i1,
            ret_ty: ty_i1,
            param_tys: vec![ty_v4i1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.all.v4i1".to_string(),
            value_id: 5,
            func_ty: ty_fn_v4i1_to_i1,
            ret_ty: ty_i1,
            param_tys: vec![ty_v4i1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
    ];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 6 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "relational_kernel", &CompileOptions::default())
        .expect("relational intrinsics should lower");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "relational_kernel",
    );
    assert!(wgsl.contains("any("), "expected WGSL any():\n{wgsl}");
    assert!(wgsl.contains("all("), "expected WGSL all():\n{wgsl}");
}

#[test]
fn pack_unpack_and_three_operand_minmax_median_validate_wgsl_and_spirv() {
    use air2_core::air_ir::AirMd;

    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_v2f32 = 3;
    let ty_v4f32 = 4;
    let ty_ptr_i32 = 5;
    let ty_fn_kernel = 6;
    let ty_fn_u32_to_v4f = 7;
    let ty_fn_v4f_to_u32 = 8;
    let ty_fn_u32_to_v2f = 9;
    let ty_fn_3f = 10;
    let ty_fn_3i = 11;

    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Vector {
            elem: ty_f32,
            len: 2,
        },
        AirType::Vector {
            elem: ty_f32,
            len: 4,
        },
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_v4f32,
            params: vec![ty_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_v4f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_v2f32,
            params: vec![ty_i32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_f32, ty_f32, ty_f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32, ty_i32, ty_i32],
            vararg: false,
        },
    ];

    // Module values:
    // 0: kernel
    // 1: air.unpack.unorm4x8.v4f32
    // 2: air.unpack.unorm4x8_srgb.v4f32
    // 3: air.pack.unorm4x8.v4f32
    // 4: air.unpack.float2x16.v2f32
    // 5: air.fast_fmin3.f32
    // 6: air.fast_fmax3.f32
    // 7: air.fast_fmedian3.f32
    // 8: air.median3.s.i32
    // 9: const i32 0
    // 10: const i32 7
    // 11: const i32 3
    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_u32_to_v4f,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_fn_u32_to_v4f,
            kind: AirValueKind::Function(2),
        },
        AirValue {
            ty: ty_fn_v4f_to_u32,
            kind: AirValueKind::Function(3),
        },
        AirValue {
            ty: ty_fn_u32_to_v2f,
            kind: AirValueKind::Function(4),
        },
        AirValue {
            ty: ty_fn_3f,
            kind: AirValueKind::Function(5),
        },
        AirValue {
            ty: ty_fn_3f,
            kind: AirValueKind::Function(6),
        },
        AirValue {
            ty: ty_fn_3f,
            kind: AirValueKind::Function(7),
        },
        AirValue {
            ty: ty_fn_3i,
            kind: AirValueKind::Function(8),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(7)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(3)),
        },
    ];

    let base = m.module_values.len();
    let v_buf = base;
    let v_in = base + 1;
    let v_u4 = base + 2;
    let v_srgb = base + 3;
    let v_sum4 = base + 4;
    let v_p4 = base + 5;
    let v_f2 = base + 6;
    let v_x = base + 7;
    let v_y = base + 8;
    let v_z = base + 9;
    let v_min3 = base + 10;
    let v_max3 = base + 11;
    let v_med3 = base + 12;
    let v_imed3 = base + 13;
    let v_fsum = base + 14;
    let v_fbits = base + 15;
    let v_out = base + 16;

    m.functions = vec![
        AirFunction {
            name: "pack_and_triop_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_i32,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v4f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v4f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v4f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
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
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_in,
                        ty: ty_i32,
                        ptr: v_buf,
                        align: 4,
                    },
                    AirInst::Call {
                        result: Some(v_u4),
                        ty: ty_v4f32,
                        callee: 1,
                        args: vec![v_in],
                    },
                    AirInst::Call {
                        result: Some(v_srgb),
                        ty: ty_v4f32,
                        callee: 2,
                        args: vec![v_in],
                    },
                    AirInst::BinOp {
                        result: v_sum4,
                        ty: ty_v4f32,
                        op: BinOp::FAdd,
                        lhs: v_u4,
                        rhs: v_srgb,
                    },
                    AirInst::Call {
                        result: Some(v_p4),
                        ty: ty_i32,
                        callee: 3,
                        args: vec![v_sum4],
                    },
                    AirInst::Call {
                        result: Some(v_f2),
                        ty: ty_v2f32,
                        callee: 4,
                        args: vec![v_p4],
                    },
                    AirInst::ExtractElement {
                        result: v_x,
                        ty: ty_f32,
                        vec: v_f2,
                        index: 9,
                    },
                    AirInst::ExtractElement {
                        result: v_y,
                        ty: ty_f32,
                        vec: v_f2,
                        index: 9,
                    },
                    AirInst::ExtractElement {
                        result: v_z,
                        ty: ty_f32,
                        vec: v_sum4,
                        index: 9,
                    },
                    AirInst::Call {
                        result: Some(v_min3),
                        ty: ty_f32,
                        callee: 5,
                        args: vec![v_x, v_y, v_z],
                    },
                    AirInst::Call {
                        result: Some(v_max3),
                        ty: ty_f32,
                        callee: 6,
                        args: vec![v_x, v_y, v_z],
                    },
                    AirInst::Call {
                        result: Some(v_med3),
                        ty: ty_f32,
                        callee: 7,
                        args: vec![v_min3, v_max3, v_z],
                    },
                    AirInst::Call {
                        result: Some(v_imed3),
                        ty: ty_i32,
                        callee: 8,
                        args: vec![v_p4, 10, 11],
                    },
                    AirInst::BinOp {
                        result: v_fsum,
                        ty: ty_f32,
                        op: BinOp::FAdd,
                        lhs: v_med3,
                        rhs: v_min3,
                    },
                    AirInst::Cast {
                        result: v_fbits,
                        ty: ty_i32,
                        op: CastOp::BitCast,
                        operand: v_fsum,
                    },
                    AirInst::BinOp {
                        result: v_out,
                        ty: ty_i32,
                        op: BinOp::Xor,
                        lhs: v_fbits,
                        rhs: v_imed3,
                    },
                    AirInst::Store {
                        ptr: v_buf,
                        val: v_out,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "air.unpack.unorm4x8.v4f32".to_string(),
            value_id: 1,
            func_ty: ty_fn_u32_to_v4f,
            ret_ty: ty_v4f32,
            param_tys: vec![ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.unpack.unorm4x8_srgb.v4f32".to_string(),
            value_id: 2,
            func_ty: ty_fn_u32_to_v4f,
            ret_ty: ty_v4f32,
            param_tys: vec![ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.pack.unorm4x8.v4f32".to_string(),
            value_id: 3,
            func_ty: ty_fn_v4f_to_u32,
            ret_ty: ty_i32,
            param_tys: vec![ty_v4f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.unpack.float2x16.v2f32".to_string(),
            value_id: 4,
            func_ty: ty_fn_u32_to_v2f,
            ret_ty: ty_v2f32,
            param_tys: vec![ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.fast_fmin3.f32".to_string(),
            value_id: 5,
            func_ty: ty_fn_3f,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_f32, ty_f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.fast_fmax3.f32".to_string(),
            value_id: 6,
            func_ty: ty_fn_3f,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_f32, ty_f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.fast_fmedian3.f32".to_string(),
            value_id: 7,
            func_ty: ty_fn_3f,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_f32, ty_f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
        AirFunction {
            name: "air.median3.s.i32".to_string(),
            value_id: 8,
            func_ty: ty_fn_3i,
            ret_ty: ty_i32,
            param_tys: vec![ty_i32, ty_i32, ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![],
            blocks: vec![],
        },
    ];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 9 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "pack_and_triop_kernel", &CompileOptions::default())
        .expect("pack/unpack and 3-operand intrinsics should lower");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "pack_and_triop_kernel",
    );
    assert!(wgsl.contains("unpack4x8unorm("));
    assert!(wgsl.contains("pack4x8unorm("));
    assert!(wgsl.contains("unpack2x16float("));
}

#[test]
fn inline_helper_remaps_local_aggregate_constants() {
    use air2_core::air_ir::AirMd;

    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_v2f32 = 3;
    let ty_ptr_v2f32 = 4;
    let ty_fn_kernel = 5;
    let ty_fn_helper = 6;

    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Vector {
            elem: ty_f32,
            len: 2,
        },
        AirType::Pointer {
            pointee: Some(ty_v2f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_v2f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_v2f32,
            params: vec![ty_v2f32],
            vararg: false,
        },
    ];

    // Module values: 0 = kernel, 1 = small_helper, 2 = const i32 0.
    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_helper,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
    ];

    let base = m.module_values.len(); // 3
    // Caller locals: 3 = arg0 (buf), 4 = ld, 5 = call_res
    // Callee locals: 3 = arg0 (x), 4 = local const f32 2.5, 5 = local const Aggregate([4, 4]), 6 = fadd(x, 5)
    // When inlined, callee local 4 and 5 shift past caller locals; without remap_const,
    // Aggregate([4, 4]) would point to caller's SSA value 4 instead of the remapped local const.
    m.functions = vec![
        AirFunction {
            name: "inline_const_remap_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_v2f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_v2f32,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: base + 1,
                        ty: ty_v2f32,
                        ptr: base,
                        align: 8,
                    },
                    AirInst::Call {
                        result: Some(base + 2),
                        ty: ty_v2f32,
                        callee: 1,
                        args: vec![base + 1],
                    },
                    AirInst::Store {
                        ptr: base,
                        val: base + 2,
                        align: 8,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "small_const_agg_helper".to_string(),
            value_id: 1,
            func_ty: ty_fn_helper,
            ret_ty: ty_v2f32,
            param_tys: vec![ty_v2f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Const(AirConst::Float32(2.5)),
                },
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Const(AirConst::Aggregate(vec![base + 1, base + 1])),
                },
                AirValue {
                    ty: ty_v2f32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: base + 3,
                        ty: ty_v2f32,
                        op: BinOp::FAdd,
                        lhs: base,
                        rhs: base + 2,
                    },
                    AirInst::Ret {
                        val: Some(base + 3),
                    },
                ],
            }],
        },
    ];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "inline_const_remap_kernel", &CompileOptions::default())
        .expect("inlined helper with local Aggregate constant should lower cleanly");
    assert!(
        lowered.module.functions.is_empty(),
        "single-use tiny helper should be inlined"
    );
    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "inline_const_remap_kernel",
    );
}

#[test]
fn state_machine_outgoing_phi_edge_spills_cross_block_values() {
    use air2_core::air_ir::AirMd;

    // Irreducible 2-entry loop (bb1 <-> bb2) reached from bb0, where bb2 exits to bb3
    // with a PHI consuming a value defined in bb1 (not bb2). This exercises outgoing
    // PhiEdge spill tracking from `StructuredNode::StateMachine`.
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i1 = 1;
    let ty_i32 = 2;
    let ty_ptr_i32 = 3;
    let ty_fn_kernel = 4;

    m.types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32],
            vararg: false,
        },
    ];

    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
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
    ];

    let base = m.module_values.len(); // 4
    let v_buf = base; // arg 0
    let v_x = base + 1;
    let v_c0 = base + 2;
    let v_b1_val = base + 3;
    let v_c1 = base + 4;
    let v_b2_phi = base + 5;
    let v_b2_inc = base + 6;
    let v_c2 = base + 7;
    let v_exit_phi = base + 8;

    m.functions = vec![AirFunction {
        name: "irreducible_exit_phi_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn_kernel,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i32],
        is_proto: false,
            section: String::new(),
            strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
            AirValue {
                ty: ty_i1,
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
            AirValue {
                ty: ty_i32,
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
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![
            // bb0: dispatch into either bb1 or bb2 (2-entry irreducible cycle)
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_x,
                        ty: ty_i32,
                        ptr: v_buf,
                        align: 4,
                    },
                    AirInst::Cmp {
                        result: v_c0,
                        ty: ty_i1,
                        pred: CmpPred::IEq,
                        lhs: v_x,
                        rhs: 1,
                    },
                    AirInst::CondBr {
                        cond: v_c0,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            // bb1: defines v_b1_val, branches to bb2 or exits to bb3
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_b1_val,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_x,
                        rhs: 2,
                    },
                    AirInst::Cmp {
                        result: v_c1,
                        ty: ty_i1,
                        pred: CmpPred::IUgt,
                        lhs: v_b1_val,
                        rhs: 3,
                    },
                    AirInst::CondBr {
                        cond: v_c1,
                        true_dest: 3,
                        false_dest: 2,
                    },
                ],
            },
            // bb2: merges from bb0/bb1, loops back to bb1 or exits to bb3
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_b2_phi,
                        ty: ty_i32,
                        incoming: vec![(v_x, 0), (v_b1_val, 1)],
                    },
                    AirInst::BinOp {
                        result: v_b2_inc,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_b2_phi,
                        rhs: 2,
                    },
                    AirInst::Cmp {
                        result: v_c2,
                        ty: ty_i1,
                        pred: CmpPred::IUlt,
                        lhs: v_b2_inc,
                        rhs: 3,
                    },
                    AirInst::CondBr {
                        cond: v_c2,
                        true_dest: 1,
                        false_dest: 3,
                    },
                ],
            },
            // bb3: exit block outside the state machine; consumes v_b1_val from bb1 and v_b2_inc from bb2
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_exit_phi,
                        ty: ty_i32,
                        incoming: vec![(v_b1_val, 1), (v_b2_inc, 2)],
                    },
                    AirInst::Store {
                        ptr: v_buf,
                        val: v_exit_phi,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    }];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 1 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "irreducible_exit_phi_kernel", &CompileOptions::default())
        .expect("irreducible CFG with outgoing PHI edge should lower cleanly");
    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "irreducible_exit_phi_kernel",
    );
}

#[test]
fn repeated_pure_and_readonly_buffer_helpers_emit_naga_functions_and_spirv_opfunction() {
    use air2_core::air_ir::AirMd;

    // Build a compute shader with:
    // - fn[1] `pure_sdf_helper(f32, f32) -> f32` (>= 24 insts, pure value helper, called 3x by fn[2])
    // - fn[2] `uniform_sdf_eval(f32, ptr<constant f32>) -> f32` (>= 24 insts, read-only buffer helper, called 2x by entry)
    // - fn[3] `tiny_leaf(f32) -> f32` (2 insts < HELPER_MIN_INSTS, called 2x by entry -> stays inlined)
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_ptr_out = 3;
    let ty_ptr_const = 4;
    let ty_fn_kernel = 5;
    let ty_fn_pure = 6;
    let ty_fn_ro = 7;
    let ty_fn_tiny = 8;

    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 2,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_out, ty_ptr_const],
            vararg: false,
        },
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_f32, ty_f32],
            vararg: false,
        },
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_f32, ty_ptr_const],
            vararg: false,
        },
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_f32],
            vararg: false,
        },
    ];

    // Module values:
    // 0: kernel, 1: pure_sdf_helper, 2: uniform_sdf_eval, 3: tiny_leaf
    // 4: const i32 0, 5: const i32 1, 6: const f32 0.25, 7: const f32 1.5
    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_pure,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_fn_ro,
            kind: AirValueKind::Function(2),
        },
        AirValue {
            ty: ty_fn_tiny,
            kind: AirValueKind::Function(3),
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
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(0.25)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.5)),
        },
    ];

    let base = m.module_values.len(); // 8

    // Build fn[1]: pure_sdf_helper(a, b) with 26 FMul/FAdd instructions (>= 24).
    let mut pure_locals = vec![
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Arg(1),
        },
    ];
    let mut pure_insts = Vec::new();
    let mut acc = base;
    for i in 0..26usize {
        let res = base + 2 + i;
        pure_locals.push(AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        });
        pure_insts.push(AirInst::BinOp {
            result: res,
            ty: ty_f32,
            op: if i % 2 == 0 { BinOp::FMul } else { BinOp::FAdd },
            lhs: acc,
            rhs: if i % 3 == 0 { base + 1 } else { 6 },
        });
        acc = res;
    }
    pure_insts.push(AirInst::Ret { val: Some(acc) });

    // Build fn[2]: uniform_sdf_eval(x, ptr_const) with 25 insts + 3 calls to fn[1].
    let mut ro_locals = vec![
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_ptr_const,
            kind: AirValueKind::Arg(1),
        },
    ];
    let mut ro_insts = Vec::new();
    let ro_ld = base + 2;
    ro_locals.push(AirValue {
        ty: ty_f32,
        kind: AirValueKind::Inst,
    });
    ro_insts.push(AirInst::Load {
        result: ro_ld,
        ty: ty_f32,
        ptr: base + 1,
        align: 4,
    });
    let mut ro_acc = base;
    for i in 0..3usize {
        let res = base + 3 + i;
        ro_locals.push(AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        });
        ro_insts.push(AirInst::Call {
            result: Some(res),
            ty: ty_f32,
            callee: 1,
            args: vec![ro_acc, ro_ld],
        });
        ro_acc = res;
    }
    for i in 0..22usize {
        let res = base + 6 + i;
        ro_locals.push(AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        });
        ro_insts.push(AirInst::BinOp {
            result: res,
            ty: ty_f32,
            op: BinOp::FAdd,
            lhs: ro_acc,
            rhs: ro_ld,
        });
        ro_acc = res;
    }
    ro_insts.push(AirInst::Ret { val: Some(ro_acc) });

    // Build fn[3]: tiny_leaf(x) = x + 1.5 (only 2 insts -> must stay inlined).
    let tiny_fn = AirFunction {
        name: "tiny_leaf".to_string(),
        value_id: 3,
        func_ty: ty_fn_tiny,
        ret_ty: ty_f32,
        param_tys: vec![ty_f32],
        is_proto: false,
            section: String::new(),
            strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: base + 1,
                    ty: ty_f32,
                    op: BinOp::FAdd,
                    lhs: base,
                    rhs: 7,
                },
                AirInst::Ret {
                    val: Some(base + 1),
                },
            ],
        }],
    };

    // Build fn[0]: entry kernel calling uniform_sdf_eval twice and tiny_leaf twice.
    let v_out = base;
    let v_const = base + 1;
    let v_init = base + 2;
    let v_t1 = base + 3;
    let v_r1 = base + 4;
    let v_t2 = base + 5;
    let v_r2 = base + 6;
    let v_sum = base + 7;

    m.functions = vec![
        AirFunction {
            name: "outlined_helpers_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_out, ty_ptr_const],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_out,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_ptr_const,
                    kind: AirValueKind::Arg(1),
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_init,
                        ty: ty_f32,
                        ptr: v_out,
                        align: 4,
                    },
                    AirInst::Call {
                        result: Some(v_t1),
                        ty: ty_f32,
                        callee: 3,
                        args: vec![v_init],
                    },
                    AirInst::Call {
                        result: Some(v_r1),
                        ty: ty_f32,
                        callee: 2,
                        args: vec![v_t1, v_const],
                    },
                    AirInst::Call {
                        result: Some(v_t2),
                        ty: ty_f32,
                        callee: 3,
                        args: vec![v_r1],
                    },
                    AirInst::Call {
                        result: Some(v_r2),
                        ty: ty_f32,
                        callee: 2,
                        args: vec![v_t2, v_const],
                    },
                    AirInst::BinOp {
                        result: v_sum,
                        ty: ty_f32,
                        op: BinOp::FAdd,
                        lhs: v_r1,
                        rhs: v_r2,
                    },
                    AirInst::Store {
                        ptr: v_out,
                        val: v_sum,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "pure_sdf_helper".to_string(),
            value_id: 1,
            func_ty: ty_fn_pure,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: pure_locals,
            blocks: vec![AirBasicBlock { insts: pure_insts }],
        },
        AirFunction {
            name: "uniform_sdf_eval".to_string(),
            value_id: 2,
            func_ty: ty_fn_ro,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_ptr_const],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: ro_locals,
            blocks: vec![AirBasicBlock { insts: ro_insts }],
        },
        tiny_fn,
    ];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 4 },
        AirMd::Value { ty: ty_i32, val: 5 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4), Some(1), Some(2), Some(4)]),
        AirMd::Node(vec![Some(5), Some(6)]),
        AirMd::Node(vec![Some(0), None, Some(7)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![8]);

    let lowered = lower_kernel(&m, "outlined_helpers_kernel", &CompileOptions::default())
        .expect("outlined helpers kernel should lower cleanly");

    // Expect exactly 2 Naga helper functions (`pure_sdf_helper` before `uniform_sdf_eval`);
    // `tiny_leaf` (< HELPER_MIN_INSTS) must remain inlined.
    assert_eq!(
        lowered.module.functions.len(),
        2,
        "expected 2 outlined Naga helpers (pure_sdf_helper + uniform_sdf_eval)"
    );
    let fn_names: Vec<&str> = lowered
        .module
        .functions
        .iter()
        .filter_map(|(_, f)| f.name.as_deref())
        .collect();
    assert!(
        fn_names[0].contains("pure_sdf_helper"),
        "expected callee pure_sdf_helper emitted first, got {:?}",
        fn_names
    );
    assert!(
        fn_names[1].contains("uniform_sdf_eval"),
        "expected caller uniform_sdf_eval emitted second, got {:?}",
        fn_names
    );

    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "outlined_helpers_kernel",
    );
    assert!(wgsl.contains("pure_sdf_helper"));
    assert!(wgsl.contains("uniform_sdf_eval"));
    assert!(
        !wgsl.contains("tiny_leaf"),
        "tiny leaf helper should be inlined rather than emitted as a Naga function"
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("SPIR-V emission should succeed");
        const OP_FUNCTION: u16 = 54;
        const OP_FUNCTION_CALL: u16 = 57;
        assert_eq!(
            spirv_opcode_count(&words, OP_FUNCTION),
            3,
            "expected 2 helper OpFunctions + 1 entry OpFunction"
        );
        assert!(
            spirv_opcode_count(&words, OP_FUNCTION_CALL) >= 5,
            "expected at least 5 OpFunctionCall instructions (3 nested + 2 from entry)"
        );
    }
}

#[test]
fn rerolls_chained_air_helper_calls_end_to_end() {
    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i32 = 1;
    let ty_f32 = 2;
    let ty_ptr_out = 3;
    let ty_fn_kernel = 4;
    let ty_fn_helper = 5;
    m.types = vec![
        AirType::Void,
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_out],
            vararg: false,
        },
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_f32, ty_f32],
            vararg: false,
        },
    ];

    // Module values:
    // 0: kernel, 1: large_accum_helper, 2: i32 0 (slot 0),
    // 3..7: varying f32 weights (1.0, 2.0, 3.0, 4.0)
    m.module_values = vec![
        AirValue {
            ty: ty_fn_kernel,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_helper,
            kind: AirValueKind::Function(1),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(2.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(3.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(4.0)),
        },
    ];
    let base = m.module_values.len();

    // Build fn[1]: large_accum_helper(acc, weight) with 144 shallow arithmetic ops across 8
    // independent lanes (keeps expression depth small while exceeding REROLL_MIN_CALLEE_EXPRS).
    let mut h_locals = vec![
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Arg(1),
        },
    ];
    let mut h_insts = Vec::new();
    let mut next_vid = base + 2;
    let mut lanes = [base; 8];
    for round in 0..18usize {
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let res = next_vid;
            next_vid += 1;
            h_locals.push(AirValue {
                ty: ty_f32,
                kind: AirValueKind::Inst,
            });
            h_insts.push(AirInst::BinOp {
                result: res,
                ty: ty_f32,
                op: if (round + lane_idx) % 2 == 0 {
                    BinOp::FAdd
                } else {
                    BinOp::FMul
                },
                lhs: *lane,
                rhs: base + 1,
            });
            *lane = res;
        }
    }
    let mut sum = lanes[0];
    for &lane in &lanes[1..] {
        let res = next_vid;
        next_vid += 1;
        h_locals.push(AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        });
        h_insts.push(AirInst::BinOp {
            result: res,
            ty: ty_f32,
            op: BinOp::FAdd,
            lhs: sum,
            rhs: lane,
        });
        sum = res;
    }
    h_insts.push(AirInst::Ret { val: Some(sum) });

    // Build fn[0]: entry kernel calling large_accum_helper 4 times in a direct accumulator chain.
    let v_out = base;
    let v_init = base + 1;
    let v_c0 = base + 2;
    let v_c1 = base + 3;
    let v_c2 = base + 4;
    let v_c3 = base + 5;

    m.functions = vec![
        AirFunction {
            name: "chained_helper_reroll_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_out],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_out,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_f32,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_init,
                        ty: ty_f32,
                        ptr: v_out,
                        align: 4,
                    },
                    AirInst::Call {
                        result: Some(v_c0),
                        ty: ty_f32,
                        callee: 1,
                        args: vec![v_init, 3],
                    },
                    AirInst::Call {
                        result: Some(v_c1),
                        ty: ty_f32,
                        callee: 1,
                        args: vec![v_c0, 4],
                    },
                    AirInst::Call {
                        result: Some(v_c2),
                        ty: ty_f32,
                        callee: 1,
                        args: vec![v_c1, 5],
                    },
                    AirInst::Call {
                        result: Some(v_c3),
                        ty: ty_f32,
                        callee: 1,
                        args: vec![v_c2, 6],
                    },
                    AirInst::Store {
                        ptr: v_out,
                        val: v_c3,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "large_accum_helper".to_string(),
            value_id: 1,
            func_ty: ty_fn_helper,
            ret_ty: ty_f32,
            param_tys: vec![ty_f32, ty_f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: h_locals,
            blocks: vec![AirBasicBlock { insts: h_insts }],
        },
    ];

    m.metadata = vec![
        AirMd::Value {
            ty: ty_fn_kernel,
            val: 0,
        },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "chained_helper_reroll_kernel", &CompileOptions::default())
        .expect("chained helper kernel should lower cleanly");
    assert_eq!(lowered.module.functions.len(), 1);

    let ep_body = &lowered.module.entry_points[0].function.body;
    let mut call_count = 0usize;
    let mut loop_count = 0usize;
    for stmt in ep_body.iter() {
        if let naga::Statement::Loop { body, .. } = stmt {
            loop_count += 1;
            for inner in body.iter() {
                if matches!(inner, naga::Statement::Call { .. }) {
                    call_count += 1;
                }
            }
        } else if matches!(stmt, naga::Statement::Call { .. }) {
            call_count += 1;
        }
    }
    assert_eq!(loop_count, 1, "expected rerolled Statement::Loop");
    assert_eq!(call_count, 1, "expected single call site inside loop");

    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "chained_helper_reroll_kernel",
    );
    assert!(wgsl.contains("loop {"), "expected loop in WGSL:\n{wgsl}");
}

#[test]
fn merge_short_circuit_branches_collapses_duplicated_branch_and_preserves_cfg() {
    use air2_core::cfg::{merge_short_circuit_branches, CfgInfo, StructuredNode};

    fn count_block_refs(nodes: &[StructuredNode], target: usize) -> usize {
        let mut total = 0;
        for node in nodes {
            match node {
                StructuredNode::BasicBlock(b) if *b == target => total += 1,
                StructuredNode::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    total += count_block_refs(then_body, target);
                    total += count_block_refs(else_body, target);
                }
                StructuredNode::Switch {
                    cases,
                    default_body,
                    ..
                } => {
                    for (_, body) in cases {
                        total += count_block_refs(body, target);
                    }
                    total += count_block_refs(default_body, target);
                }
                StructuredNode::Loop { body, .. } => {
                    total += count_block_refs(body, target);
                }
                StructuredNode::StateMachine { blocks, .. } => {
                    total += blocks.iter().filter(|&&b| b == target).count();
                }
                _ => {}
            }
        }
        total
    }

    let mut m = empty_air_module();
    let ty_void = 0;
    let ty_i1 = 1;
    let ty_i32 = 2;
    let ty_f32 = 3;
    let ty_ptr_f32 = 4;
    let ty_fn = 5;
    m.types = vec![
        AirType::Void,
        AirType::Int(1),
        AirType::Int(32),
        AirType::Float,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32],
            vararg: false,
        },
    ];

    // Module values: 0 = fn, 1 = i32 0, 2 = f32 0.0, 3 = f32 1.0, 4 = f32 2.0, 5 = f32 5.0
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
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(0.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(1.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(2.0)),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Const(AirConst::Float32(5.0)),
        },
    ];
    let base = m.module_values.len();

    let v_ptr = base;
    let v_x = base + 1;
    let v_c1 = base + 2;
    let v_c2 = base + 3;
    let v_phi_t = base + 4;
    let v_phi_f = base + 5;
    let mut local_values = vec![
        AirValue {
            ty: ty_ptr_f32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_i1,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_i1,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        },
        AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        },
    ];

    // Block 2 (`T`, non-trivial >= 8 insts): merges values from A (block 0) and B (block 1).
    let mut t_insts = vec![AirInst::Phi {
        result: v_phi_t,
        ty: ty_f32,
        incoming: vec![(3, 0), (4, 1)],
    }];
    let mut cur = v_phi_t;
    for i in 0..8usize {
        let res = base + 6 + i;
        local_values.push(AirValue {
            ty: ty_f32,
            kind: AirValueKind::Inst,
        });
        t_insts.push(AirInst::BinOp {
            result: res,
            ty: ty_f32,
            op: BinOp::FAdd,
            lhs: cur,
            rhs: v_x,
        });
        cur = res;
    }
    t_insts.push(AirInst::Store {
        ptr: v_ptr,
        val: cur,
        align: 4,
    });
    t_insts.push(AirInst::Ret { val: None });

    // Short-circuit CFG:
    //   0 (A): if (x > 0.0) goto 2 (T) else goto 1 (B)
    //   1 (B): if (x < 5.0) goto 2 (T) else goto 3 (F)
    //   2 (T): heavy shared target with Phi(1.0 from A, 2.0 from B)
    //   3 (F): alternate target with Phi(5.0 from B)
    let func = AirFunction {
        name: "short_circuit_merge_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_x,
                        ty: ty_f32,
                        ptr: v_ptr,
                        align: 4,
                    },
                    AirInst::Cmp {
                        result: v_c1,
                        ty: ty_i1,
                        pred: CmpPred::FOgt,
                        lhs: v_x,
                        rhs: 2,
                    },
                    AirInst::CondBr {
                        cond: v_c1,
                        true_dest: 2,
                        false_dest: 1,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Cmp {
                        result: v_c2,
                        ty: ty_i1,
                        pred: CmpPred::FOlt,
                        lhs: v_x,
                        rhs: 5,
                    },
                    AirInst::CondBr {
                        cond: v_c2,
                        true_dest: 2,
                        false_dest: 3,
                    },
                ],
            },
            AirBasicBlock { insts: t_insts },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi_f,
                        ty: ty_f32,
                        incoming: vec![(5, 1)],
                    },
                    AirInst::Store {
                        ptr: v_ptr,
                        val: v_phi_f,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    };

    // Before merging, structurization must duplicate non-trivial block 2 across both branches.
    let before_cfg = CfgInfo::analyze(&func).expect("CFG analysis before merge should succeed");
    let before_tree = before_cfg.structurize(&func);
    assert_eq!(
        count_block_refs(&before_tree, 2),
        2,
        "expected duplicated block 2 before short-circuit merge"
    );

    let mut merged_fn = func.clone();
    merge_short_circuit_branches(&m, &mut merged_fn);

    // Block 4 (`M`) should be inserted as the single merge point routing into 2 (`T`) or 3 (`F`).
    assert_eq!(merged_fn.blocks.len(), 5, "expected synthetic merge block 4");
    assert!(matches!(
        merged_fn.blocks[0].insts.last(),
        Some(AirInst::CondBr {
            true_dest: 4,
            false_dest: 1,
            ..
        })
    ));
    assert!(matches!(
        merged_fn.blocks[1].insts.last(),
        Some(AirInst::Br { dest: 4 })
    ));
    assert!(matches!(
        merged_fn.blocks[4].insts.last(),
        Some(AirInst::CondBr {
            true_dest: 2,
            false_dest: 3,
            ..
        })
    ));
    // Block 2's PHI should now have a single edge from block 4, and block 3's PHI from block 4.
    match &merged_fn.blocks[2].insts[0] {
        AirInst::Phi { incoming, .. } => {
            assert_eq!(incoming.len(), 1);
            assert_eq!(incoming[0].1, 4);
        }
        other => panic!("expected Phi in block 2, got {other:?}"),
    }
    match &merged_fn.blocks[3].insts[0] {
        AirInst::Phi { incoming, .. } => {
            assert_eq!(incoming.as_slice(), &[(5, 4)]);
        }
        other => panic!("expected Phi in block 3, got {other:?}"),
    }

    let after_cfg = CfgInfo::analyze(&merged_fn).expect("CFG analysis after merge should succeed");
    let after_tree = after_cfg.structurize(&merged_fn);
    assert_eq!(
        count_block_refs(&after_tree, 2),
        1,
        "expected block 2 to appear exactly once after short-circuit merge"
    );
    assert_eq!(
        count_block_refs(&after_tree, 3),
        1,
        "expected block 3 to appear exactly once after short-circuit merge"
    );

    // End-to-end lowering (which invokes merge_short_circuit_branches automatically) must validate.
    m.functions = vec![func];
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 1 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4)]),
        AirMd::Node(vec![Some(0), None, Some(5)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "short_circuit_merge_kernel", &CompileOptions::default())
        .expect("short-circuit merged kernel should lower cleanly");
    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "short_circuit_merge_kernel",
    );
}
