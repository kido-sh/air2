// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind,
    BinOp, CastOp,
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
