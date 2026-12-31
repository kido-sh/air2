// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirInst, AirModule, AirType, AirValue, AirValueKind,
    AtomicRmwOp, BinOp, CastOp, CmpPred,
};
use air2_core::graphics_ir::ShaderStageKind;

use super::*;
use air2_core::air_ir::{AirMd, MdId};

fn push_ty(m: &mut AirModule, ty: AirType) -> TypeId {
    let id = m.types.len();
    m.types.push(ty);
    id
}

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
        let mut has_storage_img_without_format = false;
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            assert!(wc > 0 && pos + wc <= words.len(), "corrupt SPIR-V instruction");
            if op == 17 && wc >= 2 && matches!(words[pos + 1], 55 | 56) {
                has_storage_img_without_format = true;
            }
            pos += wc;
        }
        if !has_storage_img_without_format {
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

#[test]
fn cross_lane_vector_and_scalar_bitcasts_validate_wgsl_and_spirv() {
    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i16 = push_ty(&mut m, AirType::Int(16));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f16 = push_ty(&mut m, AirType::Half);
    let ty_bf16 = push_ty(&mut m, AirType::BFloat);
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v2i8 = push_ty(&mut m, AirType::Vector { elem: ty_i8, len: 2 });
    let ty_v4i8 = push_ty(&mut m, AirType::Vector { elem: ty_i8, len: 4 });
    let ty_v2i16 = push_ty(&mut m, AirType::Vector { elem: ty_i16, len: 2 });
    let ty_v4i16 = push_ty(&mut m, AirType::Vector { elem: ty_i16, len: 4 });
    let ty_v4f16 = push_ty(&mut m, AirType::Vector { elem: ty_f16, len: 4 });
    let ty_v4bf16 = push_ty(&mut m, AirType::Vector { elem: ty_bf16, len: 4 });
    let ty_v2i32 = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_v2f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 2 });
    let ty_ptr_v2i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v2i32),
            addr_space: 1,
        },
    );
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_v2i32, ty_ptr_i32],
            vararg: false,
        },
    );

    // Module values: 0=kernel, 1=i32 0, 2=i32 1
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
    ];
    let base = m.module_values.len();
    let v_buf_v2 = base;
    let v_buf_u1 = base + 1;

    let mut local_values = vec![
        AirValue {
            ty: ty_ptr_v2i32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_ptr_i32,
            kind: AirValueKind::Arg(1),
        },
    ];
    let mut alloc_val = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_raw_v2 = alloc_val(ty_v2i32);
    let v_h4 = alloc_val(ty_v4f16);
    let v_f2 = alloc_val(ty_v2f32);
    let v_h4_b = alloc_val(ty_v4f16);
    let v_u2_from_h4 = alloc_val(ty_v2i32);
    let v_s4 = alloc_val(ty_v4i16);
    let v_u2_from_s4 = alloc_val(ty_v2i32);
    let v_bf4 = alloc_val(ty_v4bf16);
    let v_u2_from_bf4 = alloc_val(ty_v2i32);

    let v_raw_u1 = alloc_val(ty_i32);
    let v_b4 = alloc_val(ty_v4i8);
    let v_s2_from_b4 = alloc_val(ty_v2i16);
    let v_b4_from_s2 = alloc_val(ty_v4i8);
    let v_u1_from_b4 = alloc_val(ty_i32);
    let v_s2_from_u1 = alloc_val(ty_v2i16);
    let v_u1_from_s2 = alloc_val(ty_i32);
    let v_s0 = alloc_val(ty_i16);
    let v_b2 = alloc_val(ty_v2i8);
    let v_s0_rt = alloc_val(ty_i16);
    let v_s0_zext = alloc_val(ty_i32);
    let v_u1_sum = alloc_val(ty_i32);

    let insts = vec![
        AirInst::Load {
            result: v_raw_v2,
            ty: ty_v2i32,
            ptr: v_buf_v2,
            align: 8,
        },
        AirInst::Cast {
            result: v_h4,
            ty: ty_v4f16,
            op: CastOp::BitCast,
            operand: v_raw_v2,
        },
        AirInst::Cast {
            result: v_f2,
            ty: ty_v2f32,
            op: CastOp::BitCast,
            operand: v_h4,
        },
        AirInst::Cast {
            result: v_h4_b,
            ty: ty_v4f16,
            op: CastOp::BitCast,
            operand: v_f2,
        },
        AirInst::Cast {
            result: v_u2_from_h4,
            ty: ty_v2i32,
            op: CastOp::BitCast,
            operand: v_h4_b,
        },
        AirInst::Cast {
            result: v_s4,
            ty: ty_v4i16,
            op: CastOp::BitCast,
            operand: v_u2_from_h4,
        },
        AirInst::Cast {
            result: v_u2_from_s4,
            ty: ty_v2i32,
            op: CastOp::BitCast,
            operand: v_s4,
        },
        AirInst::Cast {
            result: v_bf4,
            ty: ty_v4bf16,
            op: CastOp::BitCast,
            operand: v_u2_from_s4,
        },
        AirInst::Cast {
            result: v_u2_from_bf4,
            ty: ty_v2i32,
            op: CastOp::BitCast,
            operand: v_bf4,
        },
        AirInst::Store {
            ptr: v_buf_v2,
            val: v_u2_from_bf4,
            align: 8,
        },
        AirInst::Load {
            result: v_raw_u1,
            ty: ty_i32,
            ptr: v_buf_u1,
            align: 4,
        },
        AirInst::Cast {
            result: v_b4,
            ty: ty_v4i8,
            op: CastOp::BitCast,
            operand: v_raw_u1,
        },
        AirInst::Cast {
            result: v_s2_from_b4,
            ty: ty_v2i16,
            op: CastOp::BitCast,
            operand: v_b4,
        },
        AirInst::Cast {
            result: v_b4_from_s2,
            ty: ty_v4i8,
            op: CastOp::BitCast,
            operand: v_s2_from_b4,
        },
        AirInst::Cast {
            result: v_u1_from_b4,
            ty: ty_i32,
            op: CastOp::BitCast,
            operand: v_b4_from_s2,
        },
        AirInst::Cast {
            result: v_s2_from_u1,
            ty: ty_v2i16,
            op: CastOp::BitCast,
            operand: v_u1_from_b4,
        },
        AirInst::Cast {
            result: v_u1_from_s2,
            ty: ty_i32,
            op: CastOp::BitCast,
            operand: v_s2_from_u1,
        },
        AirInst::ExtractElement {
            result: v_s0,
            ty: ty_i16,
            vec: v_s2_from_u1,
            index: 1,
        },
        AirInst::Cast {
            result: v_b2,
            ty: ty_v2i8,
            op: CastOp::BitCast,
            operand: v_s0,
        },
        AirInst::Cast {
            result: v_s0_rt,
            ty: ty_i16,
            op: CastOp::BitCast,
            operand: v_b2,
        },
        AirInst::Cast {
            result: v_s0_zext,
            ty: ty_i32,
            op: CastOp::ZExt,
            operand: v_s0_rt,
        },
        AirInst::BinOp {
            result: v_u1_sum,
            ty: ty_i32,
            op: BinOp::Add,
            lhs: v_u1_from_s2,
            rhs: v_s0_zext,
        },
        AirInst::Store {
            ptr: v_buf_u1,
            val: v_u1_sum,
            align: 4,
        },
        AirInst::Ret { val: None },
    ];

    m.functions = vec![AirFunction {
        name: "cross_lane_bitcasts".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_v2i32, ty_ptr_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
    }];

    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 1 },
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::Node(vec![Some(4), Some(1), Some(2), Some(4)]),
        AirMd::Node(vec![Some(5), Some(6)]),
        AirMd::Node(vec![Some(0), None, Some(7)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![8]);

    let lowered = lower_kernel(&m, "cross_lane_bitcasts", &CompileOptions::default())
        .expect("cross-lane vector bitcasts should lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "cross_lane_bitcasts",
    );
    assert!(wgsl.contains("pack2x16float("));
    assert!(wgsl.contains("unpack2x16float("));
}

#[test]
fn pointer_bearing_aggregate_insert_extract_and_phi_validate_wgsl_and_spirv() {
    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v2i32 = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_v2f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 2 });
    let ty_v4f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_ptr_tex = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: None,
            addr_space: 1,
        },
    );
    let ty_ptr_samp = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: None,
            addr_space: 2,
        },
    );
    let ty_ptr_const_f4 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4f32),
            addr_space: 2,
        },
    );
    let ty_tex_wrap = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("struct.metal::texture2d".to_string()),
            fields: vec![ty_ptr_tex],
            packed: false,
        },
    );
    let ty_samp_wrap = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("struct.metal::sampler".to_string()),
            fields: vec![ty_ptr_samp],
            packed: false,
        },
    );
    let ty_sampler_bundle = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("struct.image_sampler_bundle".to_string()),
            fields: vec![ty_tex_wrap, ty_samp_wrap, ty_ptr_const_f4, ty_v2f32],
            packed: false,
        },
    );
    let ty_writer_bundle = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("struct.texture_writer".to_string()),
            fields: vec![ty_tex_wrap],
            packed: false,
        },
    );
    let ty_sample_ret = push_ty(
        &mut m,
        AirType::Struct {
            name: None,
            fields: vec![ty_v4f32, ty_i8],
            packed: false,
        },
    );
    let ty_fn_sample = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_sample_ret,
            params: vec![
                ty_ptr_tex, ty_ptr_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32, ty_f32, ty_i32,
            ],
            vararg: false,
        },
    );
    let ty_fn_write = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_tex, ty_v2i32, ty_v4f32, ty_i32, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_helper = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v4f32,
            params: vec![ty_sampler_bundle],
            vararg: false,
        },
    );
    let ty_fn_kernel = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_tex, ty_ptr_samp, ty_ptr_const_f4, ty_ptr_tex, ty_v2i32],
            vararg: false,
        },
    );

    // Module values:
    // 0=kernel, 1=helper, 2=air.sample_texture_2d.v4f32, 3=air.write_texture_2d.i32.v4f32
    // 4=i32 0, 5=i32 1, 6=i32 2, 7=i32 3, 8=i32 4, 9=i1 true, 10=i1 false, 11=f32 0.0,
    // 12=v2i32 zero, 13=v2f32 zero, 14=poison sampler_bundle, 15=poison writer_bundle
    m.module_values = vec![
        AirValue { ty: ty_fn_kernel, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_helper, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_fn_sample, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_fn_write, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_v2i32, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_v2f32, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Const(AirConst::Poison) },
        AirValue { ty: ty_writer_bundle, kind: AirValueKind::Const(AirConst::Poison) },
    ];
    let base = m.module_values.len();

    // Helper: extracts sub-struct + nested pointers from `sampler_bundle`, samples texture,
    // loads scale from constant buffer pointer, and returns product.
    let h_arg = base;
    let h_tex_wrap = base + 1;
    let h_tex_ptr = base + 2;
    let h_samp_ptr = base + 3;
    let h_buf_ptr = base + 4;
    let h_uv = base + 5;
    let h_samp_res = base + 6;
    let h_px = base + 7;
    let h_scale = base + 8;
    let h_out = base + 9;

    let helper_fn = AirFunction {
        name: "sample_from_bundle".to_string(),
        value_id: 1,
        func_ty: ty_fn_helper,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_sampler_bundle],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_tex_wrap, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_tex, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_samp, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_const_f4, kind: AirValueKind::Inst },
            AirValue { ty: ty_v2f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_sample_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::ExtractValue {
                    result: h_tex_wrap,
                    ty: ty_tex_wrap,
                    agg: h_arg,
                    indices: vec![0],
                },
                AirInst::ExtractValue {
                    result: h_tex_ptr,
                    ty: ty_ptr_tex,
                    agg: h_tex_wrap,
                    indices: vec![0],
                },
                AirInst::ExtractValue {
                    result: h_samp_ptr,
                    ty: ty_ptr_samp,
                    agg: h_arg,
                    indices: vec![1, 0],
                },
                AirInst::ExtractValue {
                    result: h_buf_ptr,
                    ty: ty_ptr_const_f4,
                    agg: h_arg,
                    indices: vec![2],
                },
                AirInst::ExtractValue {
                    result: h_uv,
                    ty: ty_v2f32,
                    agg: h_arg,
                    indices: vec![3],
                },
                AirInst::Call {
                    result: Some(h_samp_res),
                    ty: ty_sample_ret,
                    callee: 2,
                    args: vec![h_tex_ptr, h_samp_ptr, h_uv, 9, 12, 10, 11, 11, 4],
                },
                AirInst::ExtractValue {
                    result: h_px,
                    ty: ty_v4f32,
                    agg: h_samp_res,
                    indices: vec![0],
                },
                AirInst::Load {
                    result: h_scale,
                    ty: ty_v4f32,
                    ptr: h_buf_ptr,
                    align: 16,
                },
                AirInst::BinOp {
                    result: h_out,
                    ty: ty_v4f32,
                    op: BinOp::FMul,
                    lhs: h_px,
                    rhs: h_scale,
                },
                AirInst::Ret { val: Some(h_out) },
            ],
        }],
    };

    // Entry kernel packs texture, sampler, and constant buffer pointers via InsertValue,
    // routes the writer bundle across a CFG diamond PHI, calls helper, and extracts the
    // write texture pointer after the PHI.
    let k_src_tex = base;
    let k_samp = base + 1;
    let k_buf = base + 2;
    let k_dst_tex = base + 3;
    let k_gid = base + 4;
    let k_s0 = base + 5;
    let k_s1 = base + 6;
    let k_s2 = base + 7;
    let k_s3 = base + 8;
    let k_w_a = base + 9;
    let k_w_b = base + 10;
    let k_gx = base + 11;
    let k_cond = base + 12;
    let k_w_phi = base + 13;
    let k_color = base + 14;
    let k_dst_ptr = base + 15;

    let kernel_fn = AirFunction {
        name: "ptr_aggregate_sampler_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn_kernel,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_tex, ty_ptr_samp, ty_ptr_const_f4, ty_ptr_tex, ty_v2i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_tex, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_samp, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_const_f4, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_tex, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_v2i32, kind: AirValueKind::Arg(4) },
            AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_sampler_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_writer_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_writer_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_writer_bundle, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_tex, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::InsertValue {
                        result: k_s0,
                        ty: ty_sampler_bundle,
                        agg: 14,
                        elem: k_src_tex,
                        indices: vec![0, 0],
                    },
                    AirInst::InsertValue {
                        result: k_s1,
                        ty: ty_sampler_bundle,
                        agg: k_s0,
                        elem: k_samp,
                        indices: vec![1, 0],
                    },
                    AirInst::InsertValue {
                        result: k_s2,
                        ty: ty_sampler_bundle,
                        agg: k_s1,
                        elem: k_buf,
                        indices: vec![2],
                    },
                    AirInst::InsertValue {
                        result: k_s3,
                        ty: ty_sampler_bundle,
                        agg: k_s2,
                        elem: 13,
                        indices: vec![3],
                    },
                    AirInst::ExtractElement {
                        result: k_gx,
                        ty: ty_i32,
                        vec: k_gid,
                        index: 4,
                    },
                    AirInst::Cmp {
                        result: k_cond,
                        ty: ty_i1,
                        pred: CmpPred::IEq,
                        lhs: k_gx,
                        rhs: 4,
                    },
                    AirInst::CondBr {
                        cond: k_cond,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::InsertValue {
                        result: k_w_a,
                        ty: ty_writer_bundle,
                        agg: 15,
                        elem: k_dst_tex,
                        indices: vec![0, 0],
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::InsertValue {
                        result: k_w_b,
                        ty: ty_writer_bundle,
                        agg: 15,
                        elem: k_dst_tex,
                        indices: vec![0, 0],
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: k_w_phi,
                        ty: ty_writer_bundle,
                        incoming: vec![(k_w_a, 1), (k_w_b, 2)],
                    },
                    AirInst::Call {
                        result: Some(k_color),
                        ty: ty_v4f32,
                        callee: 1,
                        args: vec![k_s3],
                    },
                    AirInst::ExtractValue {
                        result: k_dst_ptr,
                        ty: ty_ptr_tex,
                        agg: k_w_phi,
                        indices: vec![0, 0],
                    },
                    AirInst::Call {
                        result: None,
                        ty: ty_void,
                        callee: 3,
                        args: vec![k_dst_ptr, k_gid, k_color, 4, 4],
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    };

    let sample_proto = AirFunction {
        name: "air.sample_texture_2d.v4f32".to_string(),
        value_id: 2,
        func_ty: ty_fn_sample,
        ret_ty: ty_sample_ret,
        param_tys: vec![
            ty_ptr_tex, ty_ptr_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32, ty_f32, ty_i32,
        ],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    };
    let write_proto = AirFunction {
        name: "air.write_texture_2d.i32.v4f32".to_string(),
        value_id: 3,
        func_ty: ty_fn_write,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_tex, ty_v2i32, ty_v4f32, ty_i32, ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    };
    m.functions = vec![kernel_fn, helper_fn, sample_proto, write_proto];

    // Metadata for 5 kernel args:
    // arg 0: texture(0) read/sample
    // arg 1: sampler(0)
    // arg 2: buffer(0) read constant
    // arg 3: texture(1) write
    // arg 4: thread_position_in_grid
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_kernel, val: 0 });
    let m_s_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_s_samp = add_md(AirMd::String("air.sampler".to_string()));
    let m_s_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_s_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_s_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_s_sample = add_md(AirMd::String("air.sample".to_string()));
    let m_s_write = add_md(AirMd::String("air.write".to_string()));
    let m_s_read = add_md(AirMd::String("air.read".to_string()));
    let m_s_tn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_s_t2d_s = add_md(AirMd::String("texture2d<float, sample>".to_string()));
    let m_s_t2d_w = add_md(AirMd::String("texture2d<float, write>".to_string()));
    let m_s_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 6 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 7 });
    let m_4 = add_md(AirMd::Value { ty: ty_i32, val: 8 });

    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_s_tex), Some(m_s_loc), Some(m_0), Some(m_s_sample), Some(m_s_tn), Some(m_s_t2d_s),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_s_samp), Some(m_s_loc), Some(m_0),
    ]));
    let a2 = add_md(AirMd::Node(vec![
        Some(m_2), Some(m_s_buf), Some(m_s_loc), Some(m_0), Some(m_s_read), Some(m_s_as), Some(m_2),
    ]));
    let a3 = add_md(AirMd::Node(vec![
        Some(m_3), Some(m_s_tex), Some(m_s_loc), Some(m_1), Some(m_s_write), Some(m_s_tn), Some(m_s_t2d_w),
    ]));
    let a4 = add_md(AirMd::Node(vec![Some(m_4), Some(m_s_gid)]));
    let args_node = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3), Some(a4)]));
    let root_node = add_md(AirMd::Node(vec![Some(m_fn), None, Some(args_node)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root_node]);

    let lowered = lower_kernel(&m, "ptr_aggregate_sampler_kernel", &CompileOptions::default())
        .expect("pointer-bearing aggregate kernel should lower cleanly");
    assert_eq!(lowered.graphics.textures.len(), 2);
    assert_eq!(lowered.graphics.samplers.len(), 1);
    assert_eq!(lowered.bindings.len(), 1);
    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "ptr_aggregate_sampler_kernel",
    );
}

#[test]
fn virtual_simdgroup_builtins_align_with_mma_scratchpad_and_preserve_native_paths() {
    let mut m = AirModule {
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_ptr_u32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_v64f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 64 });
    let ty_v2i64 = push_ty(&mut m, AirType::Vector { elem: ty_i64, len: 2 });
    let ty_fn_kernel = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_u32, ty_i32, ty_i32, ty_i32, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_load = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v64f32,
            params: vec![ty_ptr_f32, ty_i64, ty_v2i64, ty_i1],
            vararg: false,
        },
    );
    let ty_fn_mac = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v64f32,
            params: vec![ty_v64f32, ty_v64f32, ty_v64f32],
            vararg: false,
        },
    );
    let ty_fn_store = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_v64f32, ty_ptr_f32, ty_i64, ty_v2i64, ty_i1],
            vararg: false,
        },
    );

    // Module values:
    // 0=kernel, 1=load, 2=mac, 3=store, 4..9=i32 0..5, 10=i64 8, 11=v2i64 zero, 12=i1 false
    m.module_values = vec![
        AirValue { ty: ty_fn_kernel, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_load, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_fn_mac, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_fn_store, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(5)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(8)) },
        AirValue { ty: ty_v2i64, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];
    let base = m.module_values.len();
    let v_mat_buf = base;
    let v_meta_buf = base + 1;
    let v_sg_id = base + 2;
    let v_sg_lane = base + 3;
    let v_sg_size = base + 4;
    let v_num_sgs = base + 5;
    let v_m = base + 6;
    let v_d = base + 7;
    let v_sum0 = base + 8;
    let v_sum1 = base + 9;
    let v_sum2 = base + 10;

    m.functions = vec![
        AirFunction {
            name: "mma_sg_builtins_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn_kernel,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32, ty_ptr_u32, ty_i32, ty_i32, ty_i32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr_u32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(4) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(5) },
                AirValue { ty: ty_v64f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_v64f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Call {
                        result: Some(v_m),
                        ty: ty_v64f32,
                        callee: 1,
                        args: vec![v_mat_buf, 10, 11, 12],
                    },
                    AirInst::Call {
                        result: Some(v_d),
                        ty: ty_v64f32,
                        callee: 2,
                        args: vec![v_m, v_m, v_m],
                    },
                    AirInst::Call {
                        result: None,
                        ty: ty_void,
                        callee: 3,
                        args: vec![v_d, v_mat_buf, 10, 11, 12],
                    },
                    AirInst::BinOp {
                        result: v_sum0,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_sg_id,
                        rhs: v_sg_lane,
                    },
                    AirInst::BinOp {
                        result: v_sum1,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_sum0,
                        rhs: v_sg_size,
                    },
                    AirInst::BinOp {
                        result: v_sum2,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: v_sum1,
                        rhs: v_num_sgs,
                    },
                    AirInst::Store {
                        ptr: v_meta_buf,
                        val: v_sum2,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_load.v64f32.p1f32".to_string(),
            value_id: 1,
            func_ty: ty_fn_load,
            ret_ty: ty_v64f32,
            param_tys: vec![ty_ptr_f32, ty_i64, ty_v2i64, ty_i1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32"
                .to_string(),
            value_id: 2,
            func_ty: ty_fn_mac,
            ret_ty: ty_v64f32,
            param_tys: vec![ty_v64f32, ty_v64f32, ty_v64f32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
        AirFunction {
            name: "air.simdgroup_matrix_8x8_store.v64f32.p1f32".to_string(),
            value_id: 3,
            func_ty: ty_fn_store,
            ret_ty: ty_void,
            param_tys: vec![ty_v64f32, ty_ptr_f32, ty_i64, ty_v2i64, ty_i1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_kernel, val: 0 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_sg_id = add_md(AirMd::String("air.simdgroup_index_in_threadgroup".to_string()));
    let m_sg_lane = add_md(AirMd::String("air.thread_index_in_simdgroup".to_string()));
    let m_sg_size = add_md(AirMd::String("air.threads_per_simdgroup".to_string()));
    let m_num_sgs = add_md(AirMd::String("air.simdgroups_per_threadgroup".to_string()));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 6 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 7 });
    let m_4 = add_md(AirMd::Value { ty: ty_i32, val: 8 });
    let m_5 = add_md(AirMd::Value { ty: ty_i32, val: 9 });

    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_sg_id)]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_sg_lane)]));
    let a4 = add_md(AirMd::Node(vec![Some(m_4), Some(m_sg_size)]));
    let a5 = add_md(AirMd::Node(vec![Some(m_5), Some(m_num_sgs)]));
    let args_node = add_md(AirMd::Node(vec![
        Some(a0), Some(a1), Some(a2), Some(a3), Some(a4), Some(a5),
    ]));
    let root_node = add_md(AirMd::Node(vec![Some(m_fn), None, Some(args_node)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root_node]);

    // 1. Static WGSL Subgroups mode using `_air2_mma_scratch`: virtualize all 4 simdgroup builtins.
    {
        let opts = CompileOptions {
            workgroup_size: [32, 2, 1],
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        };
        let lowered = lower_kernel(&m, "mma_sg_builtins_kernel", &opts)
            .expect("Subgroups scratchpad path should lower cleanly");
        assert!(!lowered.uses_subgroups);
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Compute,
            "mma_sg_builtins_kernel",
        );
        assert!(wgsl.contains("_air2_mma_scratch"));
        assert!(!wgsl.contains("@builtin(subgroup_id)"));
        assert!(!wgsl.contains("@builtin(subgroup_invocation_id)"));
        assert!(!wgsl.contains("@builtin(subgroup_size)"));
        assert!(!wgsl.contains("@builtin(num_subgroups)"));
    }

    // 2. Large workgroup exceeding 16 KiB scratchpad budget: falls back to `subgroupShuffle`
    //    and keeps native hardware `@builtin(subgroup_*)`.
    {
        let opts = CompileOptions {
            workgroup_size: [32, 32, 1],
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        };
        let lowered = lower_kernel(&m, "mma_sg_builtins_kernel", &opts)
            .expect("Subgroups shuffle fallback should lower cleanly");
        assert!(lowered.uses_subgroups);
        let wgsl = crate::to_wgsl(&lowered).expect("WGSL emit should succeed");
        assert!(wgsl.contains("subgroupShuffle("));
        assert!(wgsl.contains("@builtin(subgroup_id)"));
        assert!(wgsl.contains("@builtin(subgroup_invocation_id)"));
        assert!(!wgsl.contains("_air2_mma_scratch"));
    }

    // 3. Hardware SubgroupMatrix mode keeps native `@builtin(subgroup_id)`.
    {
        let opts = CompileOptions {
            workgroup_size: [32, 2, 1],
            matrix_tier: SubgroupMatrixTier::SubgroupMatrix,
            ..Default::default()
        };
        let lowered = lower_kernel(&m, "mma_sg_builtins_kernel", &opts)
            .expect("SubgroupMatrix path should lower cleanly");
        assert!(lowered.uses_subgroup_matrix);
        let wgsl = crate::to_wgsl(&lowered).expect("WGSL emit should succeed");
        assert!(wgsl.contains("@builtin(subgroup_id)"));
        assert!(wgsl.contains("subgroupMatrixMultiplyAccumulate("));
    }

    // 4. Vulkan LocalSizeId SPIR-V keeps native subgroup builtins & shuffle (no `_air2_mma_scratch`).
    #[cfg(not(target_arch = "wasm32"))]
    {
        let opts = CompileOptions {
            workgroup_size: [64, 1, 1],
            local_size_spec_id_base: 65536,
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        };
        let lowered = lower_kernel(&m, "mma_sg_builtins_kernel", &opts)
            .expect("LocalSizeId SPIR-V MMA path should lower cleanly");
        assert!(lowered.uses_subgroups);
        assert!(
            !lowered
                .module
                .global_variables
                .iter()
                .any(|(_, gv)| gv.name.as_deref() == Some("_air2_mma_scratch")),
            "LocalSizeId SPIR-V must not allocate _air2_mma_scratch"
        );
        let words = crate::to_spirv(&lowered).expect("SPIR-V emit should succeed");
        assert!(!words.is_empty());
    }
}

#[test]
fn outlined_texture_helper_specializes_global_without_uniform_constant_param() {
    // Fragment shader calling an outlined helper 3 times with the same texture2d
    // argument (matching VariableBlurFilter's sample_variable_blur_mipmap pattern).
    // Outlined helper must reference the module-global texture directly and emit
    // zero OpFunctionParameter instructions of OpTypePointer UniformConstant.
    let mut m = AirModule {
        types: vec![
            AirType::Void,                                                  // 0
            AirType::Int(32),                                               // 1
            AirType::Int(8),                                                // 2
            AirType::Int(1),                                                // 3
            AirType::Float,                                                 // 4
            AirType::Vector { elem: 4, len: 2 },                            // 5: v2f32
            AirType::Vector { elem: 4, len: 4 },                            // 6: v4f32
            AirType::Vector { elem: 1, len: 2 },                            // 7: v2i32
            AirType::Struct {
                name: Some("struct.metal::texture2d".to_string()),
                packed: false,
                fields: vec![],
            },                                                              // 8
            AirType::Pointer {
                pointee: Some(8),
                addr_space: 1,
            },                                                              // 9: tex ptr
            AirType::Struct {
                name: Some("struct.metal::sampler".to_string()),
                packed: false,
                fields: vec![],
            },                                                              // 10
            AirType::Pointer {
                pointee: Some(10),
                addr_space: 2,
            },                                                              // 11: samp ptr
            AirType::Struct {
                name: None,
                packed: false,
                fields: vec![6, 2],
            },                                                              // 12: { v4f32, i8 }
            AirType::Function {
                ret: 6,
                params: vec![9, 11, 5],
                vararg: false,
            },                                                              // 13: entry fn ty
            AirType::Function {
                ret: 6,
                params: vec![9, 11, 5, 4],
                vararg: false,
            },                                                              // 14: helper fn ty
            AirType::Function {
                ret: 12,
                params: vec![9, 11, 5, 3, 7, 3, 4, 4, 1],
                vararg: false,
            },                                                              // 15: sample_2d ty
        ],
        globals: Vec::new(),
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    m.module_values = vec![
        AirValue { ty: 13, kind: AirValueKind::Function(0) },               // 0: entry
        AirValue { ty: 14, kind: AirValueKind::Function(1) },               // 1: helper
        AirValue { ty: 15, kind: AirValueKind::Function(2) },               // 2: sample_2d
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },    // 3: i32 0
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(1)) },    // 4: i32 1
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(2)) },    // 5: i32 2
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(1)) },    // 6: i1 true
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(0)) },    // 7: i1 false
        AirValue { ty: 7, kind: AirValueKind::Const(AirConst::Null) },      // 8: v2i32 zero
        AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Float32(0.0)) }, // 9: 0.0
        AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Float32(1.0)) }, // 10: 1.0
        AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Float32(2.0)) }, // 11: 2.0
    ];
    let base = m.module_values.len();

    // Helper: 30 instructions (exceeds HELPER_MIN_INSTS = 24) sampling tex and accumulating.
    let mut h_locals = vec![
        AirValue { ty: 9, kind: AirValueKind::Arg(0) },
        AirValue { ty: 11, kind: AirValueKind::Arg(1) },
        AirValue { ty: 5, kind: AirValueKind::Arg(2) },
        AirValue { ty: 4, kind: AirValueKind::Arg(3) },
    ];
    let h_tex = base;
    let h_samp = base + 1;
    let h_uv = base + 2;
    let h_lod = base + 3;
    let mut h_insts = Vec::new();
    let mut acc_vid = None;
    for step in 0..10usize {
        let v_s = base + h_locals.len();
        h_locals.push(AirValue { ty: 12, kind: AirValueKind::Inst });
        h_insts.push(AirInst::Call {
            result: Some(v_s),
            ty: 12,
            callee: 2,
            args: vec![h_tex, h_samp, h_uv, 6, 8, 6, h_lod, 9, 3],
        });
        let v_c = base + h_locals.len();
        h_locals.push(AirValue { ty: 6, kind: AirValueKind::Inst });
        h_insts.push(AirInst::ExtractValue {
            result: v_c,
            ty: 6,
            agg: v_s,
            indices: vec![0],
        });
        if let Some(prev) = acc_vid {
            let v_add = base + h_locals.len();
            h_locals.push(AirValue { ty: 6, kind: AirValueKind::Inst });
            h_insts.push(AirInst::BinOp {
                result: v_add,
                ty: 6,
                op: BinOp::FAdd,
                lhs: prev,
                rhs: v_c,
            });
            acc_vid = Some(v_add);
        } else {
            acc_vid = Some(v_c);
        }
        let _ = step;
    }
    h_insts.push(AirInst::Ret { val: acc_vid });

    // Entry: calls helper 3 times with the same texture and sampler.
    let e_locals = vec![
        AirValue { ty: 9, kind: AirValueKind::Arg(0) },
        AirValue { ty: 11, kind: AirValueKind::Arg(1) },
        AirValue { ty: 5, kind: AirValueKind::Arg(2) },
        AirValue { ty: 6, kind: AirValueKind::Inst }, // c0
        AirValue { ty: 6, kind: AirValueKind::Inst }, // c1
        AirValue { ty: 6, kind: AirValueKind::Inst }, // c2
        AirValue { ty: 6, kind: AirValueKind::Inst }, // s0
        AirValue { ty: 6, kind: AirValueKind::Inst }, // s1
    ];
    let e_insts = vec![
        AirInst::Call {
            result: Some(base + 3),
            ty: 6,
            callee: 1,
            args: vec![base, base + 1, base + 2, 9],
        },
        AirInst::Call {
            result: Some(base + 4),
            ty: 6,
            callee: 1,
            args: vec![base, base + 1, base + 2, 10],
        },
        AirInst::Call {
            result: Some(base + 5),
            ty: 6,
            callee: 1,
            args: vec![base, base + 1, base + 2, 11],
        },
        AirInst::BinOp {
            result: base + 6,
            ty: 6,
            op: BinOp::FAdd,
            lhs: base + 3,
            rhs: base + 4,
        },
        AirInst::BinOp {
            result: base + 7,
            ty: 6,
            op: BinOp::FAdd,
            lhs: base + 6,
            rhs: base + 5,
        },
        AirInst::Ret { val: Some(base + 7) },
    ];

    m.functions = vec![
        AirFunction {
            name: "vblur_helper_frag".to_string(),
            value_id: 0,
            func_ty: 13,
            ret_ty: 6,
            param_tys: vec![9, 11, 5],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: e_locals,
            blocks: vec![AirBasicBlock { insts: e_insts }],
        },
        AirFunction {
            name: "sample_mipmap_helper".to_string(),
            value_id: 1,
            func_ty: 14,
            ret_ty: 6,
            param_tys: vec![9, 11, 5, 4],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: h_locals,
            blocks: vec![AirBasicBlock { insts: h_insts }],
        },
        AirFunction {
            name: "air.sample_texture_2d.v4f32".to_string(),
            value_id: 2,
            func_ty: 15,
            ret_ty: 12,
            param_tys: vec![9, 11, 5, 3, 7, 3, 4, 4, 1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: 13, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: 1, val: 3 });
    let m_1 = add_md(AirMd::Value { ty: 1, val: 4 });
    let m_2 = add_md(AirMd::Value { ty: 1, val: 5 });
    let m_rt = add_md(AirMd::String("air.render_target".to_string()));
    let m_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_samp = add_md(AirMd::String("air.sampler".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_sample = add_md(AirMd::String("air.sample".to_string()));
    let m_fin = add_md(AirMd::String("air.fragment_input".to_string()));
    let m_uv_tag = add_md(AirMd::String("user(uv)".to_string()));
    let m_atn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_t2d = add_md(AirMd::String("texture2d<float, sample>".to_string()));
    let m_f2 = add_md(AirMd::String("float2".to_string()));
    let m_f4 = add_md(AirMd::String("float4".to_string()));

    let out0 = add_md(AirMd::Node(vec![
        Some(m_rt), Some(m_0), Some(m_0), Some(m_atn), Some(m_f4),
    ]));
    let outs = add_md(AirMd::Node(vec![Some(out0)]));
    let arg0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_tex), Some(m_loc), Some(m_0), Some(m_sample), Some(m_atn), Some(m_t2d),
    ]));
    let arg1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_samp), Some(m_loc), Some(m_0),
    ]));
    let arg2 = add_md(AirMd::Node(vec![
        Some(m_2), Some(m_fin), Some(m_uv_tag), Some(m_atn), Some(m_f2),
    ]));
    let args_md = add_md(AirMd::Node(vec![Some(arg0), Some(arg1), Some(arg2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.fragment".to_string(), vec![root]);

    let lowered = lower_shader(
        &m,
        "vblur_helper_frag",
        Some(ShaderStageKind::Fragment),
        &CompileOptions::default(),
    )
    .expect("fragment shader with outlined texture helper should lower cleanly");
    assert!(
        !lowered.module.functions.is_empty(),
        "repeated texture helper should be outlined into module.functions"
    );
    for (_, f) in lowered.module.functions.iter() {
        for arg in &f.arguments {
            assert!(
                !matches!(
                    lowered.module.types[arg.ty].inner,
                    naga::TypeInner::Image { .. } | naga::TypeInner::Sampler { .. }
                ),
                "outlined helper must not take Image/Sampler function parameters"
            );
        }
    }
    let _wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Fragment,
        "vblur_helper_frag",
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("SPIR-V emit should succeed");
        // Verify zero OpFunctionParameter (op 55) referencing UniformConstant (sc 0) pointer types.
        let mut uc_ptr_ids = std::collections::HashSet::new();
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            if op == 32 && wc == 4 && words[pos + 2] == 0 {
                uc_ptr_ids.insert(words[pos + 1]);
            }
            if op == 55 && wc == 3 {
                assert!(
                    !uc_ptr_ids.contains(&words[pos + 1]),
                    "SPIR-V must not emit UniformConstant OpFunctionParameter"
                );
            }
            pos += wc;
        }
    }
}

#[test]
fn visible_fn_fallback_null_texture_rgb565_pack_and_i1_extract_element() {
    // Exercises RenderBox-style fragment patterns in a single shader:
    // - dynamic function-constant global `air.location_index` on a texture argument
    // - `air.get_null_texture_2d()` + `air.is_null_texture_2d()`
    // - unlinked `custom_blend.MTL_VISIBLE_FN_REF` passthrough fallback
    // - `air.pack.unorm.rgb565.v3f16`
    // - `extractelement` with an `i1` (bool) index
    let mut m = AirModule {
        types: vec![
            AirType::Void,                                                  // 0
            AirType::Int(32),                                               // 1
            AirType::Int(16),                                               // 2
            AirType::Int(1),                                                // 3
            AirType::Half,                                                  // 4
            AirType::Float,                                                 // 5
            AirType::Vector { elem: 5, len: 2 },                            // 6: v2f32
            AirType::Vector { elem: 4, len: 2 },                            // 7: v2f16
            AirType::Vector { elem: 4, len: 3 },                            // 8: v3f16
            AirType::Vector { elem: 4, len: 4 },                            // 9: v4f16
            AirType::Struct {
                name: Some("struct.metal::texture2d".to_string()),
                packed: false,
                fields: vec![],
            },                                                              // 10
            AirType::Pointer {
                pointee: Some(10),
                addr_space: 1,
            },                                                              // 11: tex ptr
            AirType::Pointer {
                pointee: Some(1),
                addr_space: 2,
            },                                                              // 12: const i32 ptr
            AirType::Function {
                ret: 9,
                params: vec![6, 7, 11],
                vararg: false,
            },                                                              // 13: entry fn ty
            AirType::Function {
                ret: 11,
                params: vec![],
                vararg: false,
            },                                                              // 14: get_null_tex
            AirType::Function {
                ret: 3,
                params: vec![11],
                vararg: false,
            },                                                              // 15: is_null_tex
            AirType::Function {
                ret: 9,
                params: vec![6, 9, 11],
                vararg: false,
            },                                                              // 16: custom_blend
            AirType::Function {
                ret: 2,
                params: vec![8],
                vararg: false,
            },                                                              // 17: pack_rgb565
        ],
        globals: vec![air2_core::air_ir::AirGlobal {
            name: "__metal_implicit_attr_int_expr_2".to_string(),
            value_id: 5,
            value_ty: 1,
            ptr_ty: 12,
            addr_space: 2,
            is_const: true,
            section: String::new(),
            init_val: None,
            strtab_range: None,
        }],
        functions: Vec::new(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        sections: Vec::new(),
        target_triple: "air64-apple-macosx27.0.0".to_string(),
        data_layout: String::new(),
    };

    m.module_values = vec![
        AirValue { ty: 13, kind: AirValueKind::Function(0) },               // 0: entry
        AirValue { ty: 14, kind: AirValueKind::Function(1) },               // 1: get_null_tex
        AirValue { ty: 15, kind: AirValueKind::Function(2) },               // 2: is_null_tex
        AirValue { ty: 16, kind: AirValueKind::Function(3) },               // 3: custom_blend
        AirValue { ty: 17, kind: AirValueKind::Function(4) },               // 4: pack_rgb565
        AirValue { ty: 12, kind: AirValueKind::Global(0) },                 // 5: attr global
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },    // 6: i32 0
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(1)) },    // 7: i32 1
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(2)) },    // 8: i32 2
        AirValue { ty: 5, kind: AirValueKind::Const(AirConst::Float32(0.5)) }, // 9: f32 0.5
        AirValue { ty: 8, kind: AirValueKind::Const(AirConst::Null) },      // 10: v3f16 zero
        AirValue { ty: 9, kind: AirValueKind::Const(AirConst::Null) },      // 11: v4f16 zero
    ];
    let base = m.module_values.len();

    let locals = vec![
        AirValue { ty: 6, kind: AirValueKind::Arg(0) },  // base+0: pos
        AirValue { ty: 7, kind: AirValueKind::Arg(1) },  // base+1: pair (v2f16)
        AirValue { ty: 11, kind: AirValueKind::Arg(2) }, // base+2: dynamic-slot tex
        AirValue { ty: 11, kind: AirValueKind::Inst },   // base+3: null_tex
        AirValue { ty: 3, kind: AirValueKind::Inst },    // base+4: is_null
        AirValue { ty: 4, kind: AirValueKind::Inst },    // base+5: picked half via i1 idx
        AirValue { ty: 8, kind: AirValueKind::Inst },    // base+6: v3f16
        AirValue { ty: 2, kind: AirValueKind::Inst },    // base+7: packed u16
        AirValue { ty: 4, kind: AirValueKind::Inst },    // base+8: packed->half
        AirValue { ty: 9, kind: AirValueKind::Inst },    // base+9: color
        AirValue { ty: 9, kind: AirValueKind::Inst },    // base+10: blended
    ];
    let insts = vec![
        AirInst::Call {
            result: Some(base + 3),
            ty: 11,
            callee: 1,
            args: vec![],
        },
        AirInst::Call {
            result: Some(base + 4),
            ty: 3,
            callee: 2,
            args: vec![base + 3],
        },
        AirInst::ExtractElement {
            result: base + 5,
            ty: 4,
            vec: base + 1,
            index: base + 4, // i1 index!
        },
        AirInst::InsertElement {
            result: base + 6,
            ty: 8,
            vec: 10,
            elem: base + 5,
            index: 6,
        },
        AirInst::Call {
            result: Some(base + 7),
            ty: 2,
            callee: 4,
            args: vec![base + 6],
        },
        AirInst::Cast {
            result: base + 8,
            ty: 4,
            op: CastOp::UiToFp,
            operand: base + 7,
        },
        AirInst::InsertElement {
            result: base + 9,
            ty: 9,
            vec: 11,
            elem: base + 8,
            index: 6,
        },
        AirInst::Call {
            result: Some(base + 10),
            ty: 9,
            callee: 3,
            args: vec![base, base + 9, base + 3],
        },
        AirInst::Ret {
            val: Some(base + 10),
        },
    ];

    m.functions = vec![
        AirFunction {
            name: "rb_patterns_frag".to_string(),
            value_id: 0,
            func_ty: 13,
            ret_ty: 9,
            param_tys: vec![6, 7, 11],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: locals,
            blocks: vec![AirBasicBlock { insts }],
        },
        AirFunction {
            name: "air.get_null_texture_2d".to_string(),
            value_id: 1,
            func_ty: 14,
            ret_ty: 11,
            param_tys: vec![],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
        AirFunction {
            name: "air.is_null_texture_2d".to_string(),
            value_id: 2,
            func_ty: 15,
            ret_ty: 3,
            param_tys: vec![11],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
        AirFunction {
            name: "custom_blend.MTL_VISIBLE_FN_REF".to_string(),
            value_id: 3,
            func_ty: 16,
            ret_ty: 9,
            param_tys: vec![6, 9, 11],
            is_proto: true,
            section: "air.externally_defined".to_string(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
        AirFunction {
            name: "air.pack.unorm.rgb565.v3f16".to_string(),
            value_id: 4,
            func_ty: 17,
            ret_ty: 2,
            param_tys: vec![8],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: 13, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: 1, val: 6 });
    let m_1 = add_md(AirMd::Value { ty: 1, val: 7 });
    let m_2 = add_md(AirMd::Value { ty: 1, val: 8 });
    let m_attr_gv = add_md(AirMd::Value { ty: 12, val: 5 });
    let m_rt = add_md(AirMd::String("air.render_target".to_string()));
    let m_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_read = add_md(AirMd::String("air.read".to_string()));
    let m_fin = add_md(AirMd::String("air.fragment_input".to_string()));
    let m_pos_tag = add_md(AirMd::String("user(pos)".to_string()));
    let m_pair_tag = add_md(AirMd::String("user(pair)".to_string()));
    let m_atn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_t2d = add_md(AirMd::String("texture2d<half, read>".to_string()));
    let m_f2 = add_md(AirMd::String("float2".to_string()));
    let m_h2 = add_md(AirMd::String("half2".to_string()));
    let m_h4 = add_md(AirMd::String("half4".to_string()));

    let out0 = add_md(AirMd::Node(vec![
        Some(m_rt), Some(m_0), Some(m_0), Some(m_atn), Some(m_h4),
    ]));
    let outs = add_md(AirMd::Node(vec![Some(out0)]));
    let arg0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_fin), Some(m_pos_tag), Some(m_atn), Some(m_f2),
    ]));
    let arg1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_fin), Some(m_pair_tag), Some(m_atn), Some(m_h2),
    ]));
    let arg2 = add_md(AirMd::Node(vec![
        Some(m_2), Some(m_tex), Some(m_loc), Some(m_attr_gv), Some(m_read), Some(m_atn), Some(m_t2d),
    ]));
    let args_md = add_md(AirMd::Node(vec![Some(arg0), Some(arg1), Some(arg2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.fragment".to_string(), vec![root]);

    let lowered = lower_shader(
        &m,
        "rb_patterns_frag",
        Some(ShaderStageKind::Fragment),
        &CompileOptions::default(),
    )
    .expect("RenderBox patterns fragment shader should lower cleanly");
    let _wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Fragment,
        "rb_patterns_frag",
    );
}

fn build_large_ptr_mutating_helper(
    ty_f32: naga::Handle<naga::Type>,
    ty_ptr_fn_f32: naga::Handle<naga::Type>,
) -> naga::Function {
    let mut helper = naga::Function {
        name: Some("mut_state_step".to_string()),
        result: Some(naga::FunctionResult {
            ty: ty_f32,
            binding: None,
        }),
        ..Default::default()
    };
    helper.arguments.push(naga::FunctionArgument {
        name: Some("acc".to_string()),
        ty: ty_f32,
        binding: None,
    });
    helper.arguments.push(naga::FunctionArgument {
        name: Some("state".to_string()),
        ty: ty_ptr_fn_f32,
        binding: None,
    });
    helper.arguments.push(naga::FunctionArgument {
        name: Some("weight".to_string()),
        ty: ty_f32,
        binding: None,
    });

    let a_acc = helper
        .expressions
        .append(naga::Expression::FunctionArgument(0), naga::Span::UNDEFINED);
    let a_state = helper
        .expressions
        .append(naga::Expression::FunctionArgument(1), naga::Span::UNDEFINED);
    let a_weight = helper
        .expressions
        .append(naga::Expression::FunctionArgument(2), naga::Span::UNDEFINED);

    // Mutate caller's local variable through the pointer argument.
    let cur_state = helper.expressions.append(
        naga::Expression::Load { pointer: a_state },
        naga::Span::UNDEFINED,
    );
    let next_state = helper.expressions.append(
        naga::Expression::Binary {
            op: naga::BinaryOperator::Add,
            left: cur_state,
            right: a_weight,
        },
        naga::Span::UNDEFINED,
    );
    helper.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(cur_state, next_state)),
        naga::Span::UNDEFINED,
    );
    helper.body.push(
        naga::Statement::Store {
            pointer: a_state,
            value: next_state,
        },
        naga::Span::UNDEFINED,
    );

    // Pad helper expression count above the reroll threshold.
    let tmp_lv = helper.local_variables.append(
        naga::LocalVariable {
            name: Some("tmp".to_string()),
            ty: ty_f32,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let tmp_ptr = helper
        .expressions
        .append(naga::Expression::LocalVariable(tmp_lv), naga::Span::UNDEFINED);
    helper.body.push(
        naga::Statement::Store {
            pointer: tmp_ptr,
            value: a_acc,
        },
        naga::Span::UNDEFINED,
    );
    for _ in 0..70 {
        let cur = helper.expressions.append(
            naga::Expression::Load { pointer: tmp_ptr },
            naga::Span::UNDEFINED,
        );
        let add = helper.expressions.append(
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: cur,
                right: next_state,
            },
            naga::Span::UNDEFINED,
        );
        helper.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(cur, add)),
            naga::Span::UNDEFINED,
        );
        helper.body.push(
            naga::Statement::Store {
                pointer: tmp_ptr,
                value: add,
            },
            naga::Span::UNDEFINED,
        );
    }
    let res = helper.expressions.append(
        naga::Expression::Load { pointer: tmp_ptr },
        naga::Span::UNDEFINED,
    );
    helper.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(res, res)),
        naga::Span::UNDEFINED,
    );
    helper.body.push(
        naga::Statement::Return { value: Some(res) },
        naga::Span::UNDEFINED,
    );
    helper
}

#[test]
fn reroll_does_not_hoist_load_across_mutating_pointer_callee() {
    // Case A: Interleaved Load of the local mutated by the pointer callee must not be hoisted.
    let mut module = naga::Module::default();
    let ty_u32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::U32), None);
    let ty_f32 = add_type(&mut module, naga::TypeInner::Scalar(naga::Scalar::F32), None);
    let ty_ptr_fn_f32 = add_type(
        &mut module,
        naga::TypeInner::Pointer {
            base: ty_f32,
            space: naga::AddressSpace::Function,
        },
        None,
    );
    let ty_arr_f32 = add_type(
        &mut module,
        naga::TypeInner::Array {
            base: ty_f32,
            size: naga::ArraySize::Dynamic,
            stride: 4,
        },
        None,
    );
    let out_global = module.global_variables.append(
        naga::GlobalVariable {
            name: Some("out_buf".to_string()),
            space: naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
            },
            binding: Some(naga::ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: ty_arr_f32,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        naga::Span::UNDEFINED,
    );
    let helper_h = module.functions.append(
        build_large_ptr_mutating_helper(ty_f32, ty_ptr_fn_f32),
        naga::Span::UNDEFINED,
    );

    let mut caller = naga::Function {
        name: Some("main".to_string()),
        ..Default::default()
    };
    let state_lv = caller.local_variables.append(
        naga::LocalVariable {
            name: Some("state".to_string()),
            ty: ty_f32,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let state_ptr = caller
        .expressions
        .append(naga::Expression::LocalVariable(state_lv), naga::Span::UNDEFINED);
    let zero = caller.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(0.0)),
        naga::Span::UNDEFINED,
    );
    let one = caller.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(1.0)),
        naga::Span::UNDEFINED,
    );
    let two = caller.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(2.0)),
        naga::Span::UNDEFINED,
    );
    caller.body.push(
        naga::Statement::Store {
            pointer: state_ptr,
            value: zero,
        },
        naga::Span::UNDEFINED,
    );

    let r0 = caller
        .expressions
        .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
    caller.body.push(
        naga::Statement::Call {
            function: helper_h,
            arguments: vec![zero, state_ptr, one],
            result: Some(r0),
        },
        naga::Span::UNDEFINED,
    );
    // Load state AFTER call 0 mutates it, BEFORE call 1.
    let mid_state = caller.expressions.append(
        naga::Expression::Load { pointer: state_ptr },
        naga::Span::UNDEFINED,
    );
    caller.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(mid_state, mid_state)),
        naga::Span::UNDEFINED,
    );
    let r1 = caller
        .expressions
        .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
    caller.body.push(
        naga::Statement::Call {
            function: helper_h,
            arguments: vec![r0, state_ptr, mid_state],
            result: Some(r1),
        },
        naga::Span::UNDEFINED,
    );
    let r2 = caller
        .expressions
        .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
    caller.body.push(
        naga::Statement::Call {
            function: helper_h,
            arguments: vec![r1, state_ptr, two],
            result: Some(r2),
        },
        naga::Span::UNDEFINED,
    );

    let buf_ptr = caller.expressions.append(
        naga::Expression::GlobalVariable(out_global),
        naga::Span::UNDEFINED,
    );
    let idx0 = caller.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(0)),
        naga::Span::UNDEFINED,
    );
    let elem0 = caller.expressions.append(
        naga::Expression::Access {
            base: buf_ptr,
            index: idx0,
        },
        naga::Span::UNDEFINED,
    );
    caller.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(elem0, elem0)),
        naga::Span::UNDEFINED,
    );
    caller.body.push(
        naga::Statement::Store {
            pointer: elem0,
            value: r2,
        },
        naga::Span::UNDEFINED,
    );

    assert!(
        !reroll::reroll_chained_helper_calls(&mut module, &mut caller, ty_u32),
        "must not hoist Load of pointer-mutated local across mutating callee"
    );

    // Case B: Interleaved Load of an unrelated read-only storage global still rerolls cleanly.
    let ro_global = module.global_variables.append(
        naga::GlobalVariable {
            name: Some("weights".to_string()),
            space: naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD,
            },
            binding: Some(naga::ResourceBinding {
                group: 0,
                binding: 1,
            }),
            ty: ty_arr_f32,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        naga::Span::UNDEFINED,
    );
    let mut caller_b = naga::Function {
        name: Some("main_ro".to_string()),
        ..Default::default()
    };
    let state_b = caller_b.local_variables.append(
        naga::LocalVariable {
            name: Some("state".to_string()),
            ty: ty_f32,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let state_b_ptr = caller_b
        .expressions
        .append(naga::Expression::LocalVariable(state_b), naga::Span::UNDEFINED);
    let zero_b = caller_b.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(0.0)),
        naga::Span::UNDEFINED,
    );
    caller_b.body.push(
        naga::Statement::Store {
            pointer: state_b_ptr,
            value: zero_b,
        },
        naga::Span::UNDEFINED,
    );
    let ro_ptr = caller_b.expressions.append(
        naga::Expression::GlobalVariable(ro_global),
        naga::Span::UNDEFINED,
    );
    let mut acc = zero_b;
    for k in 0..4u32 {
        let idx = caller_b.expressions.append(
            naga::Expression::Literal(naga::Literal::U32(k)),
            naga::Span::UNDEFINED,
        );
        let wp = caller_b.expressions.append(
            naga::Expression::Access {
                base: ro_ptr,
                index: idx,
            },
            naga::Span::UNDEFINED,
        );
        let wv = caller_b
            .expressions
            .append(naga::Expression::Load { pointer: wp }, naga::Span::UNDEFINED);
        caller_b.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(wp, wv)),
            naga::Span::UNDEFINED,
        );
        let res = caller_b
            .expressions
            .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
        caller_b.body.push(
            naga::Statement::Call {
                function: helper_h,
                arguments: vec![acc, state_b_ptr, wv],
                result: Some(res),
            },
            naga::Span::UNDEFINED,
        );
        acc = res;
    }
    let out_b_ptr = caller_b.expressions.append(
        naga::Expression::GlobalVariable(out_global),
        naga::Span::UNDEFINED,
    );
    let idx0_b = caller_b.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(0)),
        naga::Span::UNDEFINED,
    );
    let elem0_b = caller_b.expressions.append(
        naga::Expression::Access {
            base: out_b_ptr,
            index: idx0_b,
        },
        naga::Span::UNDEFINED,
    );
    caller_b.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(elem0_b, elem0_b)),
        naga::Span::UNDEFINED,
    );
    caller_b.body.push(
        naga::Statement::Store {
            pointer: elem0_b,
            value: acc,
        },
        naga::Span::UNDEFINED,
    );

    assert!(
        reroll::reroll_chained_helper_calls(&mut module, &mut caller_b, ty_u32),
        "disjoint storage-buffer loads between mutating local-pointer calls should still reroll"
    );
    module.entry_points.push(naga::EntryPoint {
        name: "main_ro".to_string(),
        stage: naga::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: caller_b,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .expect("rerolled disjoint-load module must validate");
}

#[test]
fn reroll_rewrites_subgroup_and_ray_query_consumers() {
    let build_pure_large_helper = |ty_f32: naga::Handle<naga::Type>| -> naga::Function {
        let mut h = naga::Function {
            name: Some("pure_step".to_string()),
            result: Some(naga::FunctionResult {
                ty: ty_f32,
                binding: None,
            }),
            ..Default::default()
        };
        h.arguments.push(naga::FunctionArgument {
            name: Some("acc".to_string()),
            ty: ty_f32,
            binding: None,
        });
        h.arguments.push(naga::FunctionArgument {
            name: Some("w".to_string()),
            ty: ty_f32,
            binding: None,
        });
        let a0 = h
            .expressions
            .append(naga::Expression::FunctionArgument(0), naga::Span::UNDEFINED);
        let a1 = h
            .expressions
            .append(naga::Expression::FunctionArgument(1), naga::Span::UNDEFINED);
        let lv = h.local_variables.append(
            naga::LocalVariable {
                name: Some("tmp".to_string()),
                ty: ty_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let lp = h
            .expressions
            .append(naga::Expression::LocalVariable(lv), naga::Span::UNDEFINED);
        h.body.push(
            naga::Statement::Store {
                pointer: lp,
                value: a0,
            },
            naga::Span::UNDEFINED,
        );
        for _ in 0..70 {
            let cur = h
                .expressions
                .append(naga::Expression::Load { pointer: lp }, naga::Span::UNDEFINED);
            let add = h.expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: cur,
                    right: a1,
                },
                naga::Span::UNDEFINED,
            );
            h.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(cur, add)),
                naga::Span::UNDEFINED,
            );
            h.body.push(
                naga::Statement::Store {
                    pointer: lp,
                    value: add,
                },
                naga::Span::UNDEFINED,
            );
        }
        let ret = h
            .expressions
            .append(naga::Expression::Load { pointer: lp }, naga::Span::UNDEFINED);
        h.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(ret, ret)),
            naga::Span::UNDEFINED,
        );
        h.body.push(
            naga::Statement::Return { value: Some(ret) },
            naga::Span::UNDEFINED,
        );
        h
    };

    // Part 1: SubgroupCollectiveOperation consumer of final rerolled result must be rewritten
    // to the post-loop accumulator load (NOT left pointing at ZeroValue).
    let mut sg_mod = naga::Module::default();
    let ty_u32 = add_type(&mut sg_mod, naga::TypeInner::Scalar(naga::Scalar::U32), None);
    let ty_f32 = add_type(&mut sg_mod, naga::TypeInner::Scalar(naga::Scalar::F32), None);
    let ty_arr_f32 = add_type(
        &mut sg_mod,
        naga::TypeInner::Array {
            base: ty_f32,
            size: naga::ArraySize::Dynamic,
            stride: 4,
        },
        None,
    );
    let out_global = sg_mod.global_variables.append(
        naga::GlobalVariable {
            name: Some("out_buf".to_string()),
            space: naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
            },
            binding: Some(naga::ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: ty_arr_f32,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        naga::Span::UNDEFINED,
    );
    let helper_h = sg_mod
        .functions
        .append(build_pure_large_helper(ty_f32), naga::Span::UNDEFINED);

    let mut sg_fn = naga::Function {
        name: Some("sg_main".to_string()),
        ..Default::default()
    };
    let mut acc = sg_fn.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(1.0)),
        naga::Span::UNDEFINED,
    );
    let mut call_results = Vec::new();
    for k in 0..4u32 {
        let w = sg_fn.expressions.append(
            naga::Expression::Literal(naga::Literal::F32((k + 1) as f32)),
            naga::Span::UNDEFINED,
        );
        let r = sg_fn
            .expressions
            .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
        sg_fn.body.push(
            naga::Statement::Call {
                function: helper_h,
                arguments: vec![acc, w],
                result: Some(r),
            },
            naga::Span::UNDEFINED,
        );
        call_results.push(r);
        acc = r;
    }
    let last_old_res = *call_results.last().unwrap();
    let sg_res = sg_fn.expressions.append(
        naga::Expression::SubgroupOperationResult { ty: ty_f32 },
        naga::Span::UNDEFINED,
    );
    sg_fn.body.push(
        naga::Statement::SubgroupCollectiveOperation {
            op: naga::SubgroupOperation::Add,
            collective_op: naga::CollectiveOperation::Reduce,
            argument: last_old_res,
            result: sg_res,
        },
        naga::Span::UNDEFINED,
    );
    let bp = sg_fn.expressions.append(
        naga::Expression::GlobalVariable(out_global),
        naga::Span::UNDEFINED,
    );
    let i0 = sg_fn.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(0)),
        naga::Span::UNDEFINED,
    );
    let ep0 = sg_fn.expressions.append(
        naga::Expression::Access {
            base: bp,
            index: i0,
        },
        naga::Span::UNDEFINED,
    );
    sg_fn.body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(ep0, ep0)),
        naga::Span::UNDEFINED,
    );
    sg_fn.body.push(
        naga::Statement::Store {
            pointer: ep0,
            value: sg_res,
        },
        naga::Span::UNDEFINED,
    );

    assert!(reroll::reroll_chained_helper_calls(
        &mut sg_mod,
        &mut sg_fn,
        ty_u32
    ));
    let mut saw_sg = false;
    for stmt in sg_fn.body.iter() {
        if let naga::Statement::SubgroupCollectiveOperation { argument, .. } = stmt {
            saw_sg = true;
            assert_ne!(
                *argument, last_old_res,
                "SubgroupCollectiveOperation argument must be rewritten off stale call result"
            );
            assert!(
                matches!(sg_fn.expressions[*argument], naga::Expression::Load { .. }),
                "SubgroupCollectiveOperation argument must reference post-loop accumulator Load, got {:?}",
                sg_fn.expressions[*argument]
            );
        }
    }
    assert!(saw_sg);
    sg_mod.entry_points.push(naga::EntryPoint {
        name: "sg_main".to_string(),
        stage: naga::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: sg_fn,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });
    let mut sg_val = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SUBGROUP,
    );
    sg_val
        .validate(&sg_mod)
        .expect("rerolled SubgroupCollectiveOperation module must validate");

    // Part 2: Intermediate call result consumed by SubgroupCollectiveOperation must be counted
    // as an extra use (use_count == 2), preventing invalid rerolling of that chain.
    let mut sg_inter_fn = naga::Function {
        name: Some("sg_inter".to_string()),
        ..Default::default()
    };
    let mut acc_i = sg_inter_fn.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(1.0)),
        naga::Span::UNDEFINED,
    );
    let mut first_i = None;
    for k in 0..3u32 {
        let w = sg_inter_fn.expressions.append(
            naga::Expression::Literal(naga::Literal::F32((k + 1) as f32)),
            naga::Span::UNDEFINED,
        );
        let r = sg_inter_fn
            .expressions
            .append(naga::Expression::CallResult(helper_h), naga::Span::UNDEFINED);
        sg_inter_fn.body.push(
            naga::Statement::Call {
                function: helper_h,
                arguments: vec![acc_i, w],
                result: Some(r),
            },
            naga::Span::UNDEFINED,
        );
        if first_i.is_none() {
            first_i = Some(r);
        }
        acc_i = r;
    }
    let sg_inter_res = sg_inter_fn.expressions.append(
        naga::Expression::SubgroupOperationResult { ty: ty_f32 },
        naga::Span::UNDEFINED,
    );
    sg_inter_fn.body.push(
        naga::Statement::SubgroupCollectiveOperation {
            op: naga::SubgroupOperation::Add,
            collective_op: naga::CollectiveOperation::Reduce,
            argument: first_i.unwrap(),
            result: sg_inter_res,
        },
        naga::Span::UNDEFINED,
    );
    assert!(
        !reroll::reroll_chained_helper_calls(&mut sg_mod, &mut sg_inter_fn, ty_u32),
        "intermediate call result read by SubgroupCollectiveOperation must block rerolling"
    );

    // Part 3: RayQuery GenerateIntersection consumer of final rerolled result must be rewritten.
    let mut rq_mod = naga::Module::default();
    let ty_u32_rq = add_type(&mut rq_mod, naga::TypeInner::Scalar(naga::Scalar::U32), None);
    let ty_f32_rq = add_type(&mut rq_mod, naga::TypeInner::Scalar(naga::Scalar::F32), None);
    let ty_rq = add_type(
        &mut rq_mod,
        naga::TypeInner::RayQuery {
            vertex_return: false,
        },
        None,
    );
    let rq_helper = rq_mod
        .functions
        .append(build_pure_large_helper(ty_f32_rq), naga::Span::UNDEFINED);
    let mut rq_fn = naga::Function {
        name: Some("rq_main".to_string()),
        ..Default::default()
    };
    let rq_lv = rq_fn.local_variables.append(
        naga::LocalVariable {
            name: Some("rq".to_string()),
            ty: ty_rq,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let rq_ptr = rq_fn
        .expressions
        .append(naga::Expression::LocalVariable(rq_lv), naga::Span::UNDEFINED);
    let mut acc_rq = rq_fn.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(0.25)),
        naga::Span::UNDEFINED,
    );
    let mut last_rq_res = acc_rq;
    for k in 0..4u32 {
        let w = rq_fn.expressions.append(
            naga::Expression::Literal(naga::Literal::F32((k + 1) as f32)),
            naga::Span::UNDEFINED,
        );
        let r = rq_fn
            .expressions
            .append(naga::Expression::CallResult(rq_helper), naga::Span::UNDEFINED);
        rq_fn.body.push(
            naga::Statement::Call {
                function: rq_helper,
                arguments: vec![acc_rq, w],
                result: Some(r),
            },
            naga::Span::UNDEFINED,
        );
        acc_rq = r;
        last_rq_res = r;
    }
    rq_fn.body.push(
        naga::Statement::RayQuery {
            query: rq_ptr,
            fun: naga::RayQueryFunction::GenerateIntersection { hit_t: last_rq_res },
        },
        naga::Span::UNDEFINED,
    );

    assert!(reroll::reroll_chained_helper_calls(
        &mut rq_mod,
        &mut rq_fn,
        ty_u32_rq
    ));
    let mut saw_rq = false;
    for stmt in rq_fn.body.iter() {
        if let naga::Statement::RayQuery {
            fun: naga::RayQueryFunction::GenerateIntersection { hit_t },
            ..
        } = stmt
        {
            saw_rq = true;
            assert_ne!(
                *hit_t, last_rq_res,
                "RayQuery::GenerateIntersection hit_t must be rewritten off stale call result"
            );
            assert!(
                matches!(rq_fn.expressions[*hit_t], naga::Expression::Load { .. }),
                "RayQuery::GenerateIntersection hit_t must reference post-loop accumulator Load, got {:?}",
                rq_fn.expressions[*hit_t]
            );
        }
    }
    assert!(saw_rq);
}

fn count_spv_loop_bound_counters(words: &[u32]) -> (usize, usize) {
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    let mut u32_max_ids = std::collections::HashSet::new();
    let mut u32_max_consts = 0usize;
    let mut u32_max_vec2_composites = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V instruction at word {i}");
        if op == OP_CONSTANT && wc == 4 && words[i + 3] == 0xFFFF_FFFF {
            u32_max_consts += 1;
            u32_max_ids.insert(words[i + 2]);
        } else if op == OP_CONSTANT_COMPOSITE
            && wc == 5
            && u32_max_ids.contains(&words[i + 3])
            && u32_max_ids.contains(&words[i + 4])
        {
            u32_max_vec2_composites += 1;
        }
        i += wc;
    }
    (u32_max_consts, u32_max_vec2_composites)
}

#[test]
fn to_spirv_disables_webgpu_loop_bounding_while_wgsl_is_unchanged() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32],
            vararg: false,
        },
    );

    // Module values: 0 = fn, 1 = const 0, 2 = const 1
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
    ];
    let arg_id = m.module_values.len(); // 3: buf ptr
    let n_id = arg_id + 1; // 4: load buf[0] (runtime trip count)
    let i_phi = arg_id + 2; // 5: loop induction variable
    let acc_phi = arg_id + 3; // 6: loop accumulator
    let cond_id = arg_id + 4; // 7: i < n
    let i_next = arg_id + 5; // 8: i + 1
    let acc_next = arg_id + 6; // 9: acc + i
    m.functions.push(AirFunction {
        name: "runtime_loop_kernel".to_string(),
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
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![
            // BB0: load runtime trip count n = buf[0]; br BB1
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: n_id,
                        ptr: arg_id,
                        ty: ty_i32,
                        align: 4,
                    },
                    AirInst::Br { dest: 1 },
                ],
            },
            // BB1: loop header
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: i_phi,
                        ty: ty_i32,
                        incoming: vec![(1, 0), (i_next, 2)],
                    },
                    AirInst::Phi {
                        result: acc_phi,
                        ty: ty_i32,
                        incoming: vec![(1, 0), (acc_next, 2)],
                    },
                    AirInst::Cmp {
                        result: cond_id,
                        ty: ty_i1,
                        pred: CmpPred::IUlt,
                        lhs: i_phi,
                        rhs: n_id,
                    },
                    AirInst::CondBr {
                        cond: cond_id,
                        true_dest: 2,
                        false_dest: 3,
                    },
                ],
            },
            // BB2: loop body
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: acc_next,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: acc_phi,
                        rhs: i_phi,
                    },
                    AirInst::BinOp {
                        result: i_next,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: i_phi,
                        rhs: 2,
                    },
                    AirInst::Br { dest: 1 },
                ],
            },
            // BB3: exit, store acc into buf[0]
            AirBasicBlock {
                insts: vec![
                    AirInst::Store {
                        ptr: arg_id,
                        val: acc_phi,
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
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);

    let lowered = lower_kernel(&m, "runtime_loop_kernel", &CompileOptions::default())
        .expect("lowering runtime loop kernel should succeed");

    // Control check: default naga spv::Options (force_loop_bounding = true) injects 0xFFFFFFFF counter.
    let bounded_words = naga::back::spv::write_vec(
        &lowered.module,
        &lowered.module_info,
        &naga::back::spv::Options {
            lang_version: (1, 5),
            ..Default::default()
        },
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: lowered.entry_point.clone(),
        }),
    )
    .expect("control SPIR-V emit with force_loop_bounding=true should succeed");
    let (bounded_consts, bounded_vec2s) = count_spv_loop_bound_counters(&bounded_words);
    assert!(
        bounded_consts > 0 && bounded_vec2s > 0,
        "control check expected Naga loop-bounding 0xFFFFFFFF counter injection"
    );

    // air2-naga::to_spirv must emit zero Naga loop-bounding 0xFFFFFFFF counters.
    let spv_words = crate::to_spirv(&lowered).expect("to_spirv should succeed");
    let (spv_consts, spv_vec2s) = count_spv_loop_bound_counters(&spv_words);
    assert_eq!(
        (spv_consts, spv_vec2s),
        (0, 0),
        "to_spirv must not inject WebGPU 0xFFFFFFFF loop-bounding counters"
    );

    // WGSL backend remains unchanged and preserves the structured loop.
    let wgsl = crate::to_wgsl(&lowered).expect("to_wgsl should succeed");
    assert!(
        wgsl.contains("loop {"),
        "WGSL output must preserve loop construct:\n{wgsl}"
    );
}

fn build_static_threadgroup_module(kernel_name: &str, u32_elems: u64) -> AirModule {
    use air2_core::air_ir::AirGlobal;

    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_buf = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_tg_arr = push_ty(
        &mut m,
        AirType::Array {
            elem: ty_i32,
            len: u32_elems,
        },
    );
    let ty_ptr_tg_arr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_tg_arr),
            addr_space: 3,
        },
    );
    let ty_ptr_tg_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 3,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_buf],
            vararg: false,
        },
    );

    // Module values: 0 = fn, 1 = tile global (addr_space 3), 2 = i32 0
    m.module_values = vec![
        AirValue {
            ty: ty_fn,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_ptr_tg_arr,
            kind: AirValueKind::Global(0),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
    ];
    m.globals.push(AirGlobal {
        name: "tile".to_string(),
        value_id: 1,
        value_ty: ty_tg_arr,
        ptr_ty: ty_ptr_tg_arr,
        addr_space: 3,
        is_const: false,
        section: String::new(),
        init_val: None,
        strtab_range: None,
    });
    let arg_id = m.module_values.len(); // 3: buf ptr
    let elem_ptr = arg_id + 1; // 4: &tile[0]
    let loaded = arg_id + 2; // 5: load tile[0]
    m.functions.push(AirFunction {
        name: kernel_name.to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_buf],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_id,
        local_values: vec![
            AirValue {
                ty: ty_ptr_buf,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_ptr_tg_i32,
                kind: AirValueKind::Inst,
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: elem_ptr,
                    ty: ty_ptr_tg_i32,
                    source_elem_ty: Some(ty_tg_arr),
                    base: 1,
                    indices: vec![2, 2],
                },
                AirInst::Store {
                    ptr: elem_ptr,
                    val: 2,
                    align: 4,
                },
                AirInst::Load {
                    result: loaded,
                    ptr: elem_ptr,
                    ty: ty_i32,
                    align: 4,
                },
                AirInst::Store {
                    ptr: arg_id,
                    val: loaded,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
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
    m.named_metadata.insert("air.kernel".to_string(), vec![6]);
    m
}

#[test]
fn configured_max_workgroup_memory_controls_static_threadgroup_cap() {
    // Verify effective limit resolution (0 -> 32 KiB, explicit values capped at 64 KiB).
    assert_eq!(CompileOptions::default().effective_max_workgroup_memory(), 32_768);
    assert_eq!(
        CompileOptions {
            max_workgroup_memory: 16_384,
            ..Default::default()
        }
        .effective_max_workgroup_memory(),
        16_384
    );
    assert_eq!(
        CompileOptions {
            max_workgroup_memory: 49_152,
            ..Default::default()
        }
        .effective_max_workgroup_memory(),
        49_152
    );
    assert_eq!(
        CompileOptions {
            max_workgroup_memory: 65_536,
            ..Default::default()
        }
        .effective_max_workgroup_memory(),
        65_536
    );
    assert_eq!(
        CompileOptions {
            max_workgroup_memory: 131_072,
            ..Default::default()
        }
        .effective_max_workgroup_memory(),
        65_536
    );

    // 48 KiB static threadgroup tile (12288 * 4 = 49152 bytes).
    let m48 = build_static_threadgroup_module("tg_48k", 12_288);

    // Default (0 -> 32 KiB) and explicit 32 KiB must reject 48 KiB.
    assert!(
        lower_kernel(&m48, "tg_48k", &CompileOptions::default()).is_err(),
        "default 32 KiB cap must reject 48 KiB threadgroup global"
    );
    assert!(
        lower_kernel(
            &m48,
            "tg_48k",
            &CompileOptions {
                max_workgroup_memory: 32_768,
                ..Default::default()
            },
        )
        .is_err(),
        "explicit 32 KiB cap must reject 48 KiB threadgroup global"
    );

    // 48 KiB and 64 KiB configured budgets must accept 48 KiB and emit valid SPIR-V.
    for limit in [49_152u32, 65_536u32] {
        let lowered = lower_kernel(
            &m48,
            "tg_48k",
            &CompileOptions {
                max_workgroup_memory: limit,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("limit {limit} must accept 48 KiB threadgroup global: {e}"));
        let spv = crate::to_spirv(&lowered).expect("to_spirv should succeed for 48 KiB tile");
        assert!(spv.len() > 5);
    }

    // Hard 64 KiB ceiling still rejects >64 KiB even if caller requests 128 KiB.
    let m68 = build_static_threadgroup_module("tg_68k", 17_408);
    assert!(
        lower_kernel(
            &m68,
            "tg_68k",
            &CompileOptions {
                max_workgroup_memory: 131_072,
                ..Default::default()
            },
        )
        .is_err(),
        "hard 64 KiB cap must reject 68 KiB threadgroup global"
    );
}

#[test]
fn simd_ballot_i64_preserves_upper_32_bits_in_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_v2i32 = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_ptr_i64 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i64),
            addr_space: 1,
        },
    );
    let ty_ptr_v2i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v2i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32, ty_i32],
            vararg: false,
        },
    );
    let ty_ballot = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i1],
            vararg: false,
        },
    );
    let ty_ctpop = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn
    // 1: air.simd_ballot.i64
    // 2: llvm.ctpop.i64
    // 3: i32 0, 4: i32 1, 5: i32 2, 6: i32 3, 7: i32 4, 8: i32 6, 9: i32 7
    // 10: i64 32
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ballot, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_ctpop, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(6)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(7)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(32)) },
    ];

    let base = m.module_values.len(); // 11
    let arg_out = base; // 11: ptr i32
    let arg_lane = base + 1; // 12: i32 lane
    let v_bit = base + 2; // 13: lane & 1
    let v_pred = base + 3; // 14: (lane & 1) == 0
    let v_bal = base + 4; // 15: i64 ballot
    let v_lo = base + 5; // 16: trunc i64 -> i32
    let v_shr32 = base + 6; // 17: lshr i64 %bal, 32
    let v_hi = base + 7; // 18: trunc i64 -> i32
    let v_p1 = base + 8; // 19: &out[1]
    let v_shift_u64 = base + 9; // 20: zext i32 %lane to i64
    let v_shr_dyn = base + 10; // 21: lshr i64 %bal, %shift_u64
    let v_dyn_u32 = base + 11; // 22: trunc
    let v_p2 = base + 12; // 23: &out[2]
    let v_p4 = base + 13; // 24: &out[4]
    let v_p4_i64 = base + 14; // 25: bitcast ptr -> ptr i64
    let v_bc_vec = base + 15; // 26: bitcast i64 %bal to <2 x i32>
    let v_p6 = base + 16; // 27: &out[6]
    let v_p6_v2 = base + 17; // 28: bitcast ptr -> ptr <2 x i32>
    let v_pop = base + 18; // 29: ctpop.i64(%bal)
    let v_pop32 = base + 19; // 30: trunc
    let v_p3 = base + 20; // 31: &out[3]

    m.functions.push(AirFunction {
        name: "ballot64_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i32, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_v2i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_v2i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_bit,
                    ty: ty_i32,
                    op: BinOp::And,
                    lhs: arg_lane,
                    rhs: 4, // 1
                },
                AirInst::Cmp {
                    result: v_pred,
                    ty: ty_i1,
                    pred: CmpPred::IEq,
                    lhs: v_bit,
                    rhs: 3, // 0
                },
                AirInst::Call {
                    result: Some(v_bal),
                    ty: ty_i64,
                    callee: 1,
                    args: vec![v_pred],
                },
                AirInst::Cast {
                    result: v_lo,
                    ty: ty_i32,
                    op: CastOp::Trunc,
                    operand: v_bal,
                },
                AirInst::Store {
                    ptr: arg_out,
                    val: v_lo,
                    align: 4,
                },
                AirInst::BinOp {
                    result: v_shr32,
                    ty: ty_i64,
                    op: BinOp::LShr,
                    lhs: v_bal,
                    rhs: 10, // i64 32
                },
                AirInst::Cast {
                    result: v_hi,
                    ty: ty_i32,
                    op: CastOp::Trunc,
                    operand: v_shr32,
                },
                AirInst::Gep {
                    result: v_p1,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: arg_out,
                    indices: vec![4], // 1
                },
                AirInst::Store {
                    ptr: v_p1,
                    val: v_hi,
                    align: 4,
                },
                AirInst::Cast {
                    result: v_shift_u64,
                    ty: ty_i64,
                    op: CastOp::ZExt,
                    operand: arg_lane,
                },
                AirInst::BinOp {
                    result: v_shr_dyn,
                    ty: ty_i64,
                    op: BinOp::LShr,
                    lhs: v_bal,
                    rhs: v_shift_u64,
                },
                AirInst::Cast {
                    result: v_dyn_u32,
                    ty: ty_i32,
                    op: CastOp::Trunc,
                    operand: v_shr_dyn,
                },
                AirInst::Gep {
                    result: v_p2,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: arg_out,
                    indices: vec![5], // 2
                },
                AirInst::Store {
                    ptr: v_p2,
                    val: v_dyn_u32,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_p4,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: arg_out,
                    indices: vec![7], // 4
                },
                AirInst::Cast {
                    result: v_p4_i64,
                    ty: ty_ptr_i64,
                    op: CastOp::BitCast,
                    operand: v_p4,
                },
                AirInst::Store {
                    ptr: v_p4_i64,
                    val: v_bal,
                    align: 8,
                },
                AirInst::Cast {
                    result: v_bc_vec,
                    ty: ty_v2i32,
                    op: CastOp::BitCast,
                    operand: v_bal,
                },
                AirInst::Gep {
                    result: v_p6,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: arg_out,
                    indices: vec![8], // 6
                },
                AirInst::Cast {
                    result: v_p6_v2,
                    ty: ty_ptr_v2i32,
                    op: CastOp::BitCast,
                    operand: v_p6,
                },
                AirInst::Store {
                    ptr: v_p6_v2,
                    val: v_bc_vec,
                    align: 8,
                },
                AirInst::Call {
                    result: Some(v_pop),
                    ty: ty_i64,
                    callee: 2,
                    args: vec![v_bal],
                },
                AirInst::Cast {
                    result: v_pop32,
                    ty: ty_i32,
                    op: CastOp::Trunc,
                    operand: v_pop,
                },
                AirInst::Gep {
                    result: v_p3,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: arg_out,
                    indices: vec![6], // 3
                },
                AirInst::Store {
                    ptr: v_p3,
                    val: v_pop32,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });
    m.functions.push(AirFunction {
        name: "air.simd_ballot.i64".to_string(),
        value_id: 1,
        func_ty: ty_ballot,
        ret_ty: ty_i64,
        param_tys: vec![ty_i1],
        is_proto: true,
        section: String::new(),
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
        strtab_range: None,
    });
    m.functions.push(AirFunction {
        name: "llvm.ctpop.i64".to_string(),
        value_id: 2,
        func_ty: ty_ctpop,
        ret_ty: ty_i64,
        param_tys: vec![ty_i64],
        is_proto: true,
        section: String::new(),
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
        strtab_range: None,
    });
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 3 }, // 0
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]), // arg0 = buffer(0)
        AirMd::String("air.thread_index_in_simdgroup".to_string()),
        AirMd::Value { ty: ty_i32, val: 4 }, // 1
        AirMd::Node(vec![Some(6), Some(5)]), // arg1 = sg_lane
        AirMd::Node(vec![Some(4), Some(7)]),
        AirMd::Node(vec![Some(0), None, Some(8)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![9]);

    // 1. Hardware Subgroups tier: WGSL and SPIR-V MUST extract BOTH `.x` (lanes 0..31) and `.y`
    //    (lanes 32..63, zero on 32-lane GPUs) without shift-wrapping `>> 32u` back to `.x`.
    let hw_lowered = lower_kernel(
        &m,
        "ballot64_kernel",
        &CompileOptions {
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        },
    )
    .expect("hardware subgroup ballot64 lowering should succeed");
    let hw_wgsl = crate::to_wgsl(&hw_lowered).expect("WGSL emit should succeed");
    assert!(hw_wgsl.contains("subgroupBallot("), "missing subgroupBallot:\n{hw_wgsl}");
    assert!(hw_wgsl.contains(".x"), "missing ballot .x extraction:\n{hw_wgsl}");
    assert!(hw_wgsl.contains(".y"), "missing ballot .y extraction for >> 32u:\n{hw_wgsl}");
    assert!(
        hw_wgsl.contains("countOneBits("),
        "missing 64-bit countOneBits:\n{hw_wgsl}"
    );
    // Out[0] stores `.x`, out[1] stores `.y` (never duplicated `.x`).
    assert!(
        hw_wgsl.contains("buf_0_[0] = ") && hw_wgsl.contains("buf_0_[1] = "),
        "expected stores to out[0] and out[1]:\n{hw_wgsl}"
    );
    let line0 = hw_wgsl
        .lines()
        .find(|l| l.contains("buf_0_[0] = "))
        .expect("out[0] store");
    let line1 = hw_wgsl
        .lines()
        .find(|l| l.contains("buf_0_[1] = "))
        .expect("out[1] store");
    assert!(line0.contains(".x"), "out[0] must store ballot.x: {line0}");
    assert!(line1.contains(".y"), "out[1] must store ballot.y: {line1}");

    let hw_spv = crate::to_spirv(&hw_lowered).expect("SPIR-V emit should succeed");
    assert!(hw_spv.len() > 5);
    let mut ballot_id = None;
    let mut saw_extract_x = false;
    let mut saw_extract_y = false;
    let mut pos = 5usize;
    while pos < hw_spv.len() {
        let wc = (hw_spv[pos] >> 16) as usize;
        let op = (hw_spv[pos] & 0xFFFF) as u16;
        assert!(wc > 0 && pos + wc <= hw_spv.len());
        if op == 339 && wc >= 5 {
            // OpGroupNonUniformBallot
            ballot_id = Some(hw_spv[pos + 2]);
        } else if op == 81 && wc == 5 && Some(hw_spv[pos + 3]) == ballot_id {
            // OpCompositeExtract from ballot result
            if hw_spv[pos + 4] == 0 {
                saw_extract_x = true;
            } else if hw_spv[pos + 4] == 1 {
                saw_extract_y = true;
            }
        }
        pos += wc;
    }
    assert!(ballot_id.is_some(), "missing OpGroupNonUniformBallot in SPIR-V");
    assert!(saw_extract_x, "missing OpCompositeExtract component 0 in SPIR-V");
    assert!(saw_extract_y, "missing OpCompositeExtract component 1 in SPIR-V");
    // Full Naga SPIR-V round-trip validation.
    let bytes: Vec<u8> = hw_spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = naga::front::spv::parse_u8_slice(
        &bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("SPIR-V round-trip parse must succeed");
    let mut caps = naga::valid::Capabilities::all();
    caps.remove(naga::valid::Capabilities::MESH_SHADER);
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    validator
        .validate(&parsed)
        .expect("SPIR-V round-trip validation must succeed");

    // 2. Baseline (32-lane emulated) tier: upper 32 bits of `>> 32u` MUST be literal `0u`
    //    with zero `enable subgroups;` dependency.
    let base_lowered = lower_kernel(
        &m,
        "ballot64_kernel",
        &CompileOptions {
            matrix_tier: SubgroupMatrixTier::Baseline,
            ..Default::default()
        },
    )
    .expect("baseline subgroup ballot64 lowering should succeed");
    let base_wgsl = crate::to_wgsl(&base_lowered).expect("baseline WGSL emit should succeed");
    assert!(
        !base_wgsl.contains("enable subgroups;"),
        "baseline tier must not require subgroups:\n{base_wgsl}"
    );
    assert!(
        base_wgsl.contains("buf_0_[1] = 0u;"),
        "baseline tier >> 32u must yield literal 0u:\n{base_wgsl}"
    );
    let base_spv = crate::to_spirv(&base_lowered).expect("baseline SPIR-V emit should succeed");
    assert!(base_spv.len() > 5);
}

#[test]
fn simd_ballot_i64_cross_block_phi_and_bitwise_ops_validate_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32, ty_i32],
            vararg: false,
        },
    );
    let ty_ballot = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i1],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn, 1: air.simd_ballot.i64
    // 2: i32 0, 3: i32 1, 4: i32 2
    // 5: i64 32, 6: i64 0x0000_0001_0000_0003, 7: i64 0
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ballot, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(32)) },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(0x0000_0001_0000_0003)),
        },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];

    let base = m.module_values.len(); // 8
    let arg_out = base;
    let arg_lane = base + 1;
    let v_cond = base + 2;
    let v_bal0 = base + 3;
    let v_masked = base + 4;
    let v_shl = base + 5;
    let v_phi = base + 6;
    let v_nz = base + 7;
    let v_sel = base + 8;
    let v_hi64 = base + 9;
    let v_hi32 = base + 10;
    let v_lo32 = base + 11;
    let v_p1 = base + 12;

    m.functions.push(AirFunction {
        name: "ballot64_phi_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i32, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            // bb0: compute ballot, branch on lane == 0
            AirBasicBlock {
                insts: vec![
                    AirInst::Cmp {
                        result: v_cond,
                        ty: ty_i1,
                        pred: CmpPred::IEq,
                        lhs: arg_lane,
                        rhs: 2,
                    },
                    AirInst::Call {
                        result: Some(v_bal0),
                        ty: ty_i64,
                        callee: 1,
                        args: vec![v_cond],
                    },
                    AirInst::CondBr {
                        cond: v_cond,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            // bb1: mask with 64-bit constant
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_masked,
                        ty: ty_i64,
                        op: BinOp::And,
                        lhs: v_bal0,
                        rhs: 6, // 0x0000_0001_0000_0003
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            // bb2: shift ballot left by 32 into upper half
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_shl,
                        ty: ty_i64,
                        op: BinOp::Shl,
                        lhs: v_bal0,
                        rhs: 5, // 32
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            // bb3: merge via phi i64, compare != 0, select, extract lo and >> 32 hi
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi,
                        ty: ty_i64,
                        incoming: vec![(v_masked, 1), (v_shl, 2)],
                    },
                    AirInst::Cmp {
                        result: v_nz,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: v_phi,
                        rhs: 7, // 0
                    },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_i64,
                        cond: v_nz,
                        true_val: v_phi,
                        false_val: 6,
                    },
                    AirInst::Cast {
                        result: v_lo32,
                        ty: ty_i32,
                        op: CastOp::Trunc,
                        operand: v_sel,
                    },
                    AirInst::Store {
                        ptr: arg_out,
                        val: v_lo32,
                        align: 4,
                    },
                    AirInst::BinOp {
                        result: v_hi64,
                        ty: ty_i64,
                        op: BinOp::LShr,
                        lhs: v_sel,
                        rhs: 5, // 32
                    },
                    AirInst::Cast {
                        result: v_hi32,
                        ty: ty_i32,
                        op: CastOp::Trunc,
                        operand: v_hi64,
                    },
                    AirInst::Gep {
                        result: v_p1,
                        ty: ty_ptr_i32,
                        source_elem_ty: Some(ty_i32),
                        base: arg_out,
                        indices: vec![3],
                    },
                    AirInst::Store {
                        ptr: v_p1,
                        val: v_hi32,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
        strtab_range: None,
    });
    m.functions.push(AirFunction {
        name: "air.simd_ballot.i64".to_string(),
        value_id: 1,
        func_ty: ty_ballot,
        ret_ty: ty_i64,
        param_tys: vec![ty_i1],
        is_proto: true,
        section: String::new(),
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
        strtab_range: None,
    });
    m.metadata = vec![
        AirMd::Value { ty: ty_fn, val: 0 },
        AirMd::String("air.buffer".to_string()),
        AirMd::String("air.location_index".to_string()),
        AirMd::Value { ty: ty_i32, val: 2 },
        AirMd::Node(vec![Some(3), Some(1), Some(2), Some(3)]),
        AirMd::String("air.thread_index_in_simdgroup".to_string()),
        AirMd::Value { ty: ty_i32, val: 3 },
        AirMd::Node(vec![Some(6), Some(5)]),
        AirMd::Node(vec![Some(4), Some(7)]),
        AirMd::Node(vec![Some(0), None, Some(8)]),
    ];
    m.named_metadata.insert("air.kernel".to_string(), vec![9]);

    let lowered = lower_kernel(
        &m,
        "ballot64_phi_kernel",
        &CompileOptions {
            matrix_tier: SubgroupMatrixTier::Subgroups,
            ..Default::default()
        },
    )
    .expect("cross-block phi ballot64 lowering should succeed");
    let wgsl = crate::to_wgsl(&lowered).expect("WGSL emit should succeed");
    assert!(wgsl.contains("subgroupBallot("), "missing subgroupBallot:\n{wgsl}");
    assert!(wgsl.contains("phi_14_hi"), "missing upper-32-bit PHI spill var:\n{wgsl}");
    assert!(wgsl.contains(".y"), "missing ballot .y in phi path:\n{wgsl}");

    let spv = crate::to_spirv(&lowered).expect("SPIR-V emit should succeed");
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = naga::front::spv::parse_u8_slice(
        &bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: false,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("SPIR-V round-trip parse must succeed");
    let mut caps = naga::valid::Capabilities::all();
    caps.remove(naga::valid::Capabilities::MESH_SHADER);
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    validator
        .validate(&parsed)
        .expect("SPIR-V round-trip validation must succeed");
}

#[test]
fn glir_semantic_varying_tags_and_flat_int_signedness_match_across_stages() {
    // Build a vertex shader emitting:
    //   0: position (float4)
    //   1: user(front_color) (float4) -> location 0
    //   2: user(back_color) (float4) -> location 1 (unconsumed by FS)
    //   3: user(slot10) (i32, NO air.arg_type_name, matching libGLVMPlugin) -> location 10, flat u32
    //   4: user(fog_coord) (float) -> location 4 (unconsumed by FS)
    //   5: user(custom_uv) (float2) -> mapped via CompileOptions::varying_locations
    let mut vs_mod = empty_air_module();
    let ty_f32 = 0;
    let ty_f2 = 1;
    let ty_f4 = 2;
    let ty_i32 = 3;
    let ty_ret = 4;
    let ty_fn = 5;
    vs_mod.types = vec![
        AirType::Float,
        AirType::Vector { elem: ty_f32, len: 2 },
        AirType::Vector { elem: ty_f32, len: 4 },
        AirType::Int(32),
        AirType::Struct {
            name: None,
            packed: false,
            fields: vec![ty_f4, ty_f4, ty_f4, ty_i32, ty_f32, ty_f2],
        },
        AirType::Function {
            ret: ty_ret,
            params: vec![ty_i32],
            vararg: false,
        },
    ];
    // Module values:
    // 0: fn #main
    // 1: i32 0
    // 2: i32 2 (subtracted from vertex_id to yield negative flat int -2)
    // 3: float4 zero
    // 4: float 1.0
    // 5: float2 zero
    // 6: undef ret struct
    vs_mod.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_f4, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
        AirValue { ty: ty_f2, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_ret, kind: AirValueKind::Const(AirConst::Undef) },
    ];
    let base = vs_mod.module_values.len();
    let arg_vid = base;
    let v_sub = base + 1;
    let s0 = base + 2;
    let s1 = base + 3;
    let s2 = base + 4;
    let s3 = base + 5;
    let s4 = base + 6;
    let s5 = base + 7;
    vs_mod.functions.push(AirFunction {
        name: "#main".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_ret,
        param_tys: vec![ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_sub,
                    ty: ty_i32,
                    op: BinOp::Sub,
                    lhs: arg_vid,
                    rhs: 2,
                },
                AirInst::InsertValue { result: s0, ty: ty_ret, agg: 6, elem: 3, indices: vec![0] },
                AirInst::InsertValue { result: s1, ty: ty_ret, agg: s0, elem: 3, indices: vec![1] },
                AirInst::InsertValue { result: s2, ty: ty_ret, agg: s1, elem: 3, indices: vec![2] },
                AirInst::InsertValue { result: s3, ty: ty_ret, agg: s2, elem: v_sub, indices: vec![3] },
                AirInst::InsertValue { result: s4, ty: ty_ret, agg: s3, elem: 4, indices: vec![4] },
                AirInst::InsertValue { result: s5, ty: ty_ret, agg: s4, elem: 5, indices: vec![5] },
                AirInst::Ret { val: Some(s5) },
            ],
        }],
    });
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_pos = add_md(AirMd::String("air.position".to_string()));
    let m_vout = add_md(AirMd::String("air.vertex_output".to_string()));
    let m_vid = add_md(AirMd::String("air.vertex_id".to_string()));
    let m_fc = add_md(AirMd::String("user(front_color)".to_string()));
    let m_bc = add_md(AirMd::String("user(back_color)".to_string()));
    let m_s10 = add_md(AirMd::String("user(slot10)".to_string()));
    let m_fog = add_md(AirMd::String("user(fog_coord)".to_string()));
    let m_cuv = add_md(AirMd::String("user(custom_uv)".to_string()));
    let o0 = add_md(AirMd::Node(vec![Some(m_pos)]));
    let o1 = add_md(AirMd::Node(vec![Some(m_vout), Some(m_fc)]));
    let o2 = add_md(AirMd::Node(vec![Some(m_vout), Some(m_bc)]));
    let o3 = add_md(AirMd::Node(vec![Some(m_vout), Some(m_s10)]));
    let o4 = add_md(AirMd::Node(vec![Some(m_vout), Some(m_fog)]));
    let o5 = add_md(AirMd::Node(vec![Some(m_vout), Some(m_cuv)]));
    let outs = add_md(AirMd::Node(vec![Some(o0), Some(o1), Some(o2), Some(o3), Some(o4), Some(o5)]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_vid)]));
    let args = add_md(AirMd::Node(vec![Some(a0)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs), Some(args)]));
    vs_mod.metadata = md;
    vs_mod.named_metadata.insert("air.vertex".to_string(), vec![root]);

    let vs_lowered = lower_shader(
        &vs_mod,
        "#main",
        Some(ShaderStageKind::Vertex),
        &CompileOptions::default(),
    )
    .expect("GLIR vertex shader must lower cleanly");
    assert_eq!(vs_lowered.entry_point, "_main");
    let vs_wgsl = assert_valid_wgsl_and_spirv(
        &vs_lowered,
        naga::ShaderStage::Vertex,
        &vs_lowered.entry_point,
    );
    let vmap = vs_lowered.graphics.varying_location_map();
    assert_eq!(vmap.get("user(front_color)"), Some(&0));
    assert_eq!(vmap.get("front_color"), Some(&0));
    assert_eq!(vmap.get("user(back_color)"), Some(&1));
    assert_eq!(vmap.get("user(slot10)"), Some(&10));
    assert_eq!(vmap.get("user(fog_coord)"), Some(&4));
    assert_eq!(vmap.get("user(custom_uv)"), Some(&2));
    assert_eq!(vmap.get("custom_uv"), Some(&2));
    assert!(
        vs_wgsl.contains("@location(10) @interpolate(flat) var_10_: u32"),
        "VS flat int varying must emit flat u32 at location 10:\n{vs_wgsl}"
    );

    // Build a paired fragment shader that subsets and reorders VS outputs:
    //   arg 0: user(slot10) with air.flat + air.arg_type_name="int" (signed!)
    //   arg 1: user(custom_uv) (float2)
    //   arg 2: user(front_color) (float4)
    // Converts arg 0 via sitofp to verify signed semantics are preserved after u32 normalization.
    let mut fs_mod = empty_air_module();
    let f_f32 = 0;
    let f_f2 = 1;
    let f_f4 = 2;
    let f_i32 = 3;
    let f_ret = 4;
    let f_fn = 5;
    fs_mod.types = vec![
        AirType::Float,
        AirType::Vector { elem: f_f32, len: 2 },
        AirType::Vector { elem: f_f32, len: 4 },
        AirType::Int(32),
        AirType::Struct { name: None, packed: false, fields: vec![f_f4] },
        AirType::Function {
            ret: f_ret,
            params: vec![f_i32, f_f2, f_f4],
            vararg: false,
        },
    ];
    fs_mod.module_values = vec![
        AirValue { ty: f_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: f_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: f_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: f_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: f_ret, kind: AirValueKind::Const(AirConst::Undef) },
    ];
    let fbase = fs_mod.module_values.len();
    let fa_slot10 = fbase;
    let fa_cuv = fbase + 1;
    let fa_fc = fbase + 2;
    let fv_f = fbase + 3;
    let fv_uvx = fbase + 4;
    let fv_sum = fbase + 5;
    let fv_c = fbase + 6;
    let fv_ret = fbase + 7;
    fs_mod.functions.push(AirFunction {
        name: "#main".to_string(),
        value_id: 0,
        func_ty: f_fn,
        ret_ty: f_ret,
        param_tys: vec![f_i32, f_f2, f_f4],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: fbase,
        local_values: vec![
            AirValue { ty: f_i32, kind: AirValueKind::Arg(0) },
            AirValue { ty: f_f2, kind: AirValueKind::Arg(1) },
            AirValue { ty: f_f4, kind: AirValueKind::Arg(2) },
            AirValue { ty: f_f32, kind: AirValueKind::Inst },
            AirValue { ty: f_f32, kind: AirValueKind::Inst },
            AirValue { ty: f_f32, kind: AirValueKind::Inst },
            AirValue { ty: f_f4, kind: AirValueKind::Inst },
            AirValue { ty: f_ret, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Cast {
                    result: fv_f,
                    ty: f_f32,
                    op: CastOp::SiToFp,
                    operand: fa_slot10,
                },
                AirInst::ExtractElement {
                    result: fv_uvx,
                    ty: f_f32,
                    vec: fa_cuv,
                    index: 1,
                },
                AirInst::BinOp {
                    result: fv_sum,
                    ty: f_f32,
                    op: BinOp::FAdd,
                    lhs: fv_f,
                    rhs: fv_uvx,
                },
                AirInst::InsertElement {
                    result: fv_c,
                    ty: f_f4,
                    vec: fa_fc,
                    elem: fv_sum,
                    index: 1,
                },
                AirInst::InsertValue {
                    result: fv_ret,
                    ty: f_ret,
                    agg: 4,
                    elem: fv_c,
                    indices: vec![0],
                },
                AirInst::Ret { val: Some(fv_ret) },
            ],
        }],
    });
    let mut fmd = Vec::new();
    let mut fadd_md = |x: AirMd| -> MdId {
        let id = fmd.len();
        fmd.push(x);
        id
    };
    let fm_fn = fadd_md(AirMd::Value { ty: f_fn, val: 0 });
    let fm_0 = fadd_md(AirMd::Value { ty: f_i32, val: 1 });
    let fm_1 = fadd_md(AirMd::Value { ty: f_i32, val: 2 });
    let fm_2 = fadd_md(AirMd::Value { ty: f_i32, val: 3 });
    let fm_rt = fadd_md(AirMd::String("air.render_target".to_string()));
    let fm_fin = fadd_md(AirMd::String("air.fragment_input".to_string()));
    let fm_flat = fadd_md(AirMd::String("air.flat".to_string()));
    let fm_atn = fadd_md(AirMd::String("air.arg_type_name".to_string()));
    let fm_int = fadd_md(AirMd::String("int".to_string()));
    let fm_f2s = fadd_md(AirMd::String("float2".to_string()));
    let fm_f4s = fadd_md(AirMd::String("float4".to_string()));
    let fm_s10 = fadd_md(AirMd::String("user(slot10)".to_string()));
    let fm_cuv = fadd_md(AirMd::String("user(custom_uv)".to_string()));
    let fm_fc = fadd_md(AirMd::String("user(front_color)".to_string()));
    let fo0 = fadd_md(AirMd::Node(vec![Some(fm_rt), Some(fm_0), Some(fm_0)]));
    let fouts = fadd_md(AirMd::Node(vec![Some(fo0)]));
    let fa0 = fadd_md(AirMd::Node(vec![
        Some(fm_0), Some(fm_fin), Some(fm_s10), Some(fm_flat), Some(fm_atn), Some(fm_int),
    ]));
    let fa1 = fadd_md(AirMd::Node(vec![
        Some(fm_1), Some(fm_fin), Some(fm_cuv), Some(fm_atn), Some(fm_f2s),
    ]));
    let fa2 = fadd_md(AirMd::Node(vec![
        Some(fm_2), Some(fm_fin), Some(fm_fc), Some(fm_atn), Some(fm_f4s),
    ]));
    let fargs = fadd_md(AirMd::Node(vec![Some(fa0), Some(fa1), Some(fa2)]));
    let froot = fadd_md(AirMd::Node(vec![Some(fm_fn), Some(fouts), Some(fargs)]));
    fs_mod.metadata = fmd;
    fs_mod.named_metadata.insert("air.fragment".to_string(), vec![froot]);

    // 1. Paired compilation with VS varying_location_map matches ALL varyings including custom_uv.
    let fs_opts = CompileOptions {
        varying_locations: vmap,
        ..Default::default()
    };
    let fs_lowered = lower_shader(
        &fs_mod,
        "#main",
        Some(ShaderStageKind::Fragment),
        &fs_opts,
    )
    .expect("GLIR fragment shader must lower cleanly");
    assert_eq!(fs_lowered.entry_point, "_main");
    let fs_wgsl = assert_valid_wgsl_and_spirv(
        &fs_lowered,
        naga::ShaderStage::Fragment,
        &fs_lowered.entry_point,
    );
    let fmap = fs_lowered.graphics.varying_location_map();
    assert_eq!(fmap.get("user(slot10)"), Some(&10));
    assert_eq!(fmap.get("user(custom_uv)"), Some(&2));
    assert_eq!(fmap.get("user(front_color)"), Some(&0));
    assert!(
        fs_wgsl.contains("@location(10) @interpolate(flat) var_10_: u32"),
        "FS flat int varying must normalize to flat u32 matching VS:\n{fs_wgsl}"
    );
    assert!(
        fs_wgsl.contains("bitcast<i32>"),
        "FS sitofp must still interpret normalized u32 varying as signed i32:\n{fs_wgsl}"
    );

    // 2. Bare stripped tag key in CompileOptions::varying_locations also matches user(custom_uv).
    let mut bare_map = BTreeMap::new();
    bare_map.insert("custom_uv".to_string(), 7u32);
    let fs_bare = lower_shader(
        &fs_mod,
        "#main",
        Some(ShaderStageKind::Fragment),
        &CompileOptions {
            varying_locations: bare_map,
            ..Default::default()
        },
    )
    .expect("bare varying_locations key must lower cleanly");
    assert_eq!(fs_bare.graphics.varying_location_map().get("user(custom_uv)"), Some(&7));
    assert_eq!(fs_bare.graphics.varying_location_map().get("user(slot10)"), Some(&10));
    assert_eq!(fs_bare.graphics.varying_location_map().get("user(front_color)"), Some(&0));
}

/// Helper to build `air.kernel` metadata for buffer arguments + optional `thread_position_in_grid`
/// builtin argument.
fn attach_compute_kernel_md(
    m: &mut AirModule,
    fn_ty: TypeId,
    fn_val: ValueId,
    ty_i32: TypeId,
    buf_slots: &[(usize, u32, bool)], // (arg_idx, metal_slot, is_writable)
    gid_arg_idx: Option<usize>,
) {
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let mut const_i32 = |val: u64| -> ValueId {
        let vid = m.module_values.len();
        m.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(val)),
        });
        vid
    };
    let m_fn = add_md(AirMd::Value {
        ty: fn_ty,
        val: fn_val,
    });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));

    let mut arg_nodes = Vec::new();
    for &(arg_idx, slot, writable) in buf_slots {
        let v_arg = const_i32(arg_idx as u64);
        let v_slot = const_i32(slot as u64);
        let ma = add_md(AirMd::Value {
            ty: ty_i32,
            val: v_arg,
        });
        let ms = add_md(AirMd::Value {
            ty: ty_i32,
            val: v_slot,
        });
        let m_acc = if writable { m_rw } else { m_ro };
        arg_nodes.push(Some(add_md(AirMd::Node(vec![
            Some(ma),
            Some(m_buf),
            Some(m_loc),
            Some(ms),
            Some(m_acc),
        ]))));
    }
    if let Some(arg_idx) = gid_arg_idx {
        let v_arg = const_i32(arg_idx as u64);
        let ma = add_md(AirMd::Value {
            ty: ty_i32,
            val: v_arg,
        });
        arg_nodes.push(Some(add_md(AirMd::Node(vec![Some(ma), Some(m_gid)]))));
    }
    let m_args = add_md(AirMd::Node(arg_nodes));
    let m_root = add_md(AirMd::Node(vec![Some(m_fn), None, Some(m_args)]));
    m.metadata = md;
    m.named_metadata
        .insert("air.kernel".to_string(), vec![m_root]);
}

#[test]
fn cross_buffer_select_gep_load_lowers_to_valid_wgsl_and_spirv() {
    // Cross-buffer pointer select between two read-only storage bindings followed by nested GEP and load:
    //   %sel = select i1 %cond, ptr %buf0, ptr %buf4
    //   %gep1 = gep float, ptr %sel, i32 %gid
    //   %gep2 = gep float, ptr %gep1, i32 2
    //   %v = load float, ptr %gep2
    //   store float %v, ptr %out[%gid]
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue {
            ty: ty_fn,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(2)),
        },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, false), (1, 4, false), (2, 1, true)],
        Some(3),
    );
    let base = m.module_values.len();
    let a_buf0 = base;
    let a_buf4 = base + 1;
    let a_out = base + 2;
    let a_gid = base + 3;
    let v_bit = base + 4;
    let v_cond = base + 5;
    let v_sel = base + 6;
    let v_gep1 = base + 7;
    let v_gep2 = base + 8;
    let v_val = base + 9;
    let v_dst = base + 10;
    m.functions.push(AirFunction {
        name: "cross_buf_select_gep_load".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_bit,
                    ty: ty_i32,
                    op: BinOp::And,
                    lhs: a_gid,
                    rhs: 1,
                },
                AirInst::Cmp {
                    result: v_cond,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_bit,
                    rhs: 2,
                },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_f32,
                    cond: v_cond,
                    true_val: a_buf0,
                    false_val: a_buf4,
                },
                AirInst::Gep {
                    result: v_gep1,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: v_sel,
                    indices: vec![a_gid],
                },
                AirInst::Gep {
                    result: v_gep2,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: v_gep1,
                    indices: vec![3],
                },
                AirInst::Load {
                    result: v_val,
                    ty: ty_f32,
                    ptr: v_gep2,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_dst,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: a_out,
                    indices: vec![a_gid],
                },
                AirInst::Store {
                    ptr: v_dst,
                    val: v_val,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let lowered = lower_kernel(
        &m,
        "cross_buf_select_gep_load",
        &CompileOptions {
            workgroup_size: [64, 1, 1],
            ..Default::default()
        },
    )
    .expect("cross-buffer select + nested GEP + load must lower cleanly");

    // Verify read-only classification is preserved for both source buffers.
    let b0 = lowered.bindings.iter().find(|b| b.binding == 0).expect("buf 0");
    let b4 = lowered.bindings.iter().find(|b| b.binding == 4).expect("buf 4");
    let b1 = lowered.bindings.iter().find(|b| b.binding == 1).expect("buf 1");
    assert!(b0.read_only, "buf 0 must stay read-only");
    assert!(b4.read_only, "buf 4 must stay read-only");
    assert!(!b1.read_only, "buf 1 must be read-write");

    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("if (") && wgsl.contains("buf_0_[") && wgsl.contains("buf_4_["),
        "WGSL must branch conditionally between buf_0_ and buf_4_:\n{wgsl}"
    );

    // Also verify LocalSizeId SPIR-V patching succeeds cleanly.
    let spv = crate::to_spirv_with_local_size_id(&lowered, 1000)
        .expect("LocalSizeId SPIR-V emission must succeed");
    assert!(!spv.is_empty());
}

#[test]
fn nested_cross_buffer_select_and_store_through_selected_pointer() {
    // 3-way nested select for load (`switch` dispatch) + 2-way select for store (`if` dispatch):
    //   %s01 = select i1 %c0, ptr %in0, ptr %in1
    //   %s012 = select i1 %c1, ptr %s01, ptr %in2
    //   %v = load float, ptr (gep %s012, %gid)
    //   %dst = select i1 %c0, ptr %out0, ptr %out1
    //   store float %v, ptr (gep %dst, %gid)
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![
                ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32,
            ],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[
            (0, 0, false),
            (1, 1, false),
            (2, 2, false),
            (3, 3, true),
            (4, 4, true),
        ],
        Some(5),
    );
    let base = m.module_values.len();
    let a_in0 = base;
    let a_in1 = base + 1;
    let a_in2 = base + 2;
    let a_out0 = base + 3;
    let a_out1 = base + 4;
    let a_gid = base + 5;
    let v_b0 = base + 6;
    let v_c0 = base + 7;
    let v_b1 = base + 8;
    let v_c1 = base + 9;
    let v_s01 = base + 10;
    let v_s012 = base + 11;
    let v_src_p = base + 12;
    let v_val = base + 13;
    let v_dst_sel = base + 14;
    let v_dst_p = base + 15;
    m.functions.push(AirFunction {
        name: "nested_select_load_and_store".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![
            ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32,
        ],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(4) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(5) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_b0,
                    ty: ty_i32,
                    op: BinOp::And,
                    lhs: a_gid,
                    rhs: 1,
                },
                AirInst::Cmp {
                    result: v_c0,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_b0,
                    rhs: 3,
                },
                AirInst::BinOp {
                    result: v_b1,
                    ty: ty_i32,
                    op: BinOp::And,
                    lhs: a_gid,
                    rhs: 2,
                },
                AirInst::Cmp {
                    result: v_c1,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_b1,
                    rhs: 3,
                },
                AirInst::Select {
                    result: v_s01,
                    ty: ty_ptr_f32,
                    cond: v_c0,
                    true_val: a_in0,
                    false_val: a_in1,
                },
                AirInst::Select {
                    result: v_s012,
                    ty: ty_ptr_f32,
                    cond: v_c1,
                    true_val: v_s01,
                    false_val: a_in2,
                },
                AirInst::Gep {
                    result: v_src_p,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: v_s012,
                    indices: vec![a_gid],
                },
                AirInst::Load {
                    result: v_val,
                    ty: ty_f32,
                    ptr: v_src_p,
                    align: 4,
                },
                AirInst::Select {
                    result: v_dst_sel,
                    ty: ty_ptr_f32,
                    cond: v_c0,
                    true_val: a_out0,
                    false_val: a_out1,
                },
                AirInst::Gep {
                    result: v_dst_p,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: v_dst_sel,
                    indices: vec![a_gid],
                },
                AirInst::Store {
                    ptr: v_dst_p,
                    val: v_val,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let lowered = lower_kernel(
        &m,
        "nested_select_load_and_store",
        &CompileOptions {
            workgroup_size: [32, 1, 1],
            ..Default::default()
        },
    )
    .expect("nested 3-way select load and 2-way select store must lower cleanly");

    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("switch ")
            && wgsl.contains("buf_0_[")
            && wgsl.contains("buf_1_[")
            && wgsl.contains("buf_2_["),
        "3-way multi-origin pointer load must emit switch over all 3 inputs:\n{wgsl}"
    );
    assert!(
        wgsl.contains("buf_3_[") && wgsl.contains("buf_4_["),
        "2-way multi-origin pointer store must dispatch to buf_3_ and buf_4_:\n{wgsl}"
    );
}

#[test]
fn cross_buffer_pointer_phi_and_loop_carried_gep_and_cmp() {
    // entry: br %cond, %bb_a, %bb_b
    // bb_a:  %pa = gep %buf0, 1; %enda = gep %buf0, 5; br %loop
    // bb_b:  %pb = gep %buf4, 2; %endb = gep %buf4, 6; br %loop
    // loop:  %p = phi [%pa, %bb_a], [%pb, %bb_b], [%p_next, %loop]
    //        %end = phi [%enda, %bb_a], [%endb, %bb_b], [%end, %loop]
    //        %acc = phi [0.0, %bb_a], [0.0, %bb_b], [%acc_next, %loop]
    //        %v = load float, ptr %p
    //        %acc_next = fadd %acc, %v
    //        %p_next = gep %p, 1
    //        %more = icmp ult ptr %p_next, %end
    //        br %more, %loop, %exit
    // exit:  store %acc_next, ptr %out[%gid]
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(5)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(6)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(0.0)) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, false), (1, 4, false), (2, 1, true)],
        Some(3),
    );
    let base = m.module_values.len();
    let a_buf0 = base;
    let a_buf4 = base + 1;
    let a_out = base + 2;
    let a_gid = base + 3;
    let v_bit = base + 4;
    let v_cond = base + 5;
    let v_pa = base + 6;
    let v_enda = base + 7;
    let v_pb = base + 8;
    let v_endb = base + 9;
    let v_p = base + 10;
    let v_end = base + 11;
    let v_acc = base + 12;
    let v_ld = base + 13;
    let v_acc_next = base + 14;
    let v_p_next = base + 15;
    let v_more = base + 16;
    let v_dst = base + 17;
    m.functions.push(AirFunction {
        name: "cross_buf_phi_loop_cmp".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            // bb0: entry
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp {
                        result: v_bit,
                        ty: ty_i32,
                        op: BinOp::And,
                        lhs: a_gid,
                        rhs: 2,
                    },
                    AirInst::Cmp {
                        result: v_cond,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: v_bit,
                        rhs: 1,
                    },
                    AirInst::CondBr {
                        cond: v_cond,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            // bb1: arm A (buf0)
            AirBasicBlock {
                insts: vec![
                    AirInst::Gep {
                        result: v_pa,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_buf0,
                        indices: vec![2],
                    },
                    AirInst::Gep {
                        result: v_enda,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_buf0,
                        indices: vec![4],
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            // bb2: arm B (buf4)
            AirBasicBlock {
                insts: vec![
                    AirInst::Gep {
                        result: v_pb,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_buf4,
                        indices: vec![3],
                    },
                    AirInst::Gep {
                        result: v_endb,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_buf4,
                        indices: vec![5],
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            // bb3: loop
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_p,
                        ty: ty_ptr_f32,
                        incoming: vec![(v_pa, 1), (v_pb, 2), (v_p_next, 3)],
                    },
                    AirInst::Phi {
                        result: v_end,
                        ty: ty_ptr_f32,
                        incoming: vec![(v_enda, 1), (v_endb, 2), (v_end, 3)],
                    },
                    AirInst::Phi {
                        result: v_acc,
                        ty: ty_f32,
                        incoming: vec![(6, 1), (6, 2), (v_acc_next, 3)],
                    },
                    AirInst::Load {
                        result: v_ld,
                        ty: ty_f32,
                        ptr: v_p,
                        align: 4,
                    },
                    AirInst::BinOp {
                        result: v_acc_next,
                        ty: ty_f32,
                        op: BinOp::FAdd,
                        lhs: v_acc,
                        rhs: v_ld,
                    },
                    AirInst::Gep {
                        result: v_p_next,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: v_p,
                        indices: vec![2],
                    },
                    AirInst::Cmp {
                        result: v_more,
                        ty: ty_i1,
                        pred: CmpPred::IUlt,
                        lhs: v_p_next,
                        rhs: v_end,
                    },
                    AirInst::CondBr {
                        cond: v_more,
                        true_dest: 3,
                        false_dest: 4,
                    },
                ],
            },
            // bb4: exit
            AirBasicBlock {
                insts: vec![
                    AirInst::Gep {
                        result: v_dst,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_out,
                        indices: vec![a_gid],
                    },
                    AirInst::Store {
                        ptr: v_dst,
                        val: v_acc_next,
                        align: 4,
                    },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    });

    let lowered = lower_kernel(
        &m,
        "cross_buf_phi_loop_cmp",
        &CompileOptions {
            workgroup_size: [16, 1, 1],
            ..Default::default()
        },
    )
    .expect("cross-buffer pointer PHI + loop-carried GEP + cmp must lower cleanly");

    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("ptr_phi_") && wgsl.contains("_tag"),
        "cross-buffer pointer PHI must materialize a companion tag local variable:\n{wgsl}"
    );
}

#[test]
fn cross_address_space_select_storage_alloca_and_null_guard() {
    // Select between Storage[0] and Local alloca, plus a second select between Storage[0] and Null
    // guarded by `icmp ne ptr %opt, null`.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_dev = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_ptr_priv = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 0,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_ptr_dev, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(3.5)) },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Const(AirConst::Null) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, false), (1, 1, true)],
        Some(2),
    );
    let base = m.module_values.len();
    let a_in = base;
    let a_out = base + 1;
    let a_gid = base + 2;
    let v_loc = base + 3;
    let v_loc_as = base + 4;
    let v_bit = base + 5;
    let v_cond = base + 6;
    let v_sel_as = base + 7;
    let v_v1 = base + 8;
    let v_sel_null = base + 9;
    let v_not_null = base + 10;
    let v_v2 = base + 11;
    let v_sum = base + 12;
    let v_dst = base + 13;
    m.functions.push(AirFunction {
        name: "cross_as_and_null_select".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_ptr_dev, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_priv, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Alloca {
                        result: v_loc,
                        ty: ty_ptr_priv,
                        alloc_ty: ty_f32,
                        count: 1,
                    },
                    AirInst::Store {
                        ptr: v_loc,
                        val: 3,
                        align: 4,
                    },
                    AirInst::Cast {
                        result: v_loc_as,
                        ty: ty_ptr_dev,
                        op: CastOp::AddrSpaceCast,
                        operand: v_loc,
                    },
                    AirInst::BinOp {
                        result: v_bit,
                        ty: ty_i32,
                        op: BinOp::And,
                        lhs: a_gid,
                        rhs: 1,
                    },
                    AirInst::Cmp {
                        result: v_cond,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: v_bit,
                        rhs: 2,
                    },
                    AirInst::Select {
                        result: v_sel_as,
                        ty: ty_ptr_dev,
                        cond: v_cond,
                        true_val: a_in,
                        false_val: v_loc_as,
                    },
                    AirInst::Load {
                        result: v_v1,
                        ty: ty_f32,
                        ptr: v_sel_as,
                        align: 4,
                    },
                    AirInst::Select {
                        result: v_sel_null,
                        ty: ty_ptr_dev,
                        cond: v_cond,
                        true_val: a_in,
                        false_val: 4, // null
                    },
                    AirInst::Cmp {
                        result: v_not_null,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: v_sel_null,
                        rhs: 4, // null
                    },
                    AirInst::CondBr {
                        cond: v_not_null,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Load {
                        result: v_v2,
                        ty: ty_f32,
                        ptr: v_sel_null,
                        align: 4,
                    },
                    AirInst::BinOp {
                        result: v_sum,
                        ty: ty_f32,
                        op: BinOp::FAdd,
                        lhs: v_v1,
                        rhs: v_v2,
                    },
                    AirInst::Gep {
                        result: v_dst,
                        ty: ty_ptr_dev,
                        source_elem_ty: Some(ty_f32),
                        base: a_out,
                        indices: vec![a_gid],
                    },
                    AirInst::Store {
                        ptr: v_dst,
                        val: v_sum,
                        align: 4,
                    },
                    AirInst::Br { dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Ret { val: None }],
            },
        ],
    });

    let lowered = lower_kernel(
        &m,
        "cross_as_and_null_select",
        &CompileOptions {
            workgroup_size: [16, 1, 1],
            ..Default::default()
        },
    )
    .expect("cross-address-space Storage/Local select and Null guard must lower cleanly");

    assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
}

#[test]
fn multi_origin_pointer_exceeding_cap_fails_closed() {
    // Chain 17 distinct storage buffers through nested selects (> MAX_MULTI_PTR_BASES = 16).
    let n_bufs = MAX_MULTI_PTR_BASES + 1;
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let mut params = vec![ty_ptr_f32; n_bufs + 1]; // n_bufs inputs + 1 output
    params.push(ty_i32); // gid
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: params.clone(),
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];
    let mut slot_specs = Vec::new();
    for i in 0..n_bufs {
        slot_specs.push((i, i as u32, false));
    }
    slot_specs.push((n_bufs, n_bufs as u32, true));
    attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &slot_specs, Some(n_bufs + 1));

    let base = m.module_values.len();
    let a_out = base + n_bufs;
    let a_gid = base + n_bufs + 1;
    let mut local_values = Vec::new();
    for (i, &pt) in params.iter().enumerate() {
        local_values.push(AirValue {
            ty: pt,
            kind: AirValueKind::Arg(i),
        });
    }
    let v_cond = base + local_values.len();
    local_values.push(AirValue { ty: ty_i1, kind: AirValueKind::Inst });
    let mut insts = vec![AirInst::Cmp {
        result: v_cond,
        ty: ty_i1,
        pred: CmpPred::INe,
        lhs: a_gid,
        rhs: 1,
    }];
    let mut cur = base; // buf 0
    for i in 1..n_bufs {
        let next_sel = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_ptr_f32,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Select {
            result: next_sel,
            ty: ty_ptr_f32,
            cond: v_cond,
            true_val: cur,
            false_val: base + i,
        });
        cur = next_sel;
    }
    let v_ld = base + local_values.len();
    local_values.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
    insts.push(AirInst::Load {
        result: v_ld,
        ty: ty_f32,
        ptr: cur,
        align: 4,
    });
    insts.push(AirInst::Store {
        ptr: a_out,
        val: v_ld,
        align: 4,
    });
    insts.push(AirInst::Ret { val: None });

    m.functions.push(AirFunction {
        name: "too_many_multi_ptrs".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: params,
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
    });

    let err = lower_kernel(
        &m,
        "too_many_multi_ptrs",
        &CompileOptions {
            workgroup_size: [16, 1, 1],
            ..Default::default()
        },
    )
    .expect_err("exceeding MAX_MULTI_PTR_BASES must fail closed");
    assert!(
        err.to_string().contains("exceeding limit"),
        "expected multi-origin limit error, got: {err}"
    );
}

#[test]
fn multi_origin_pointer_store_to_readonly_and_null_arms_fails_closed() {
    // Vertex shaders force all storage buffers read-only; storing through a select
    // between two read-only storage buffers must fail closed.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_f4 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f4,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    let _ = ty_void;
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
        AirValue { ty: ty_f4, kind: AirValueKind::Const(AirConst::Null) },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_vid = add_md(AirMd::String("air.vertex_id".to_string()));
    let m_pos = add_md(AirMd::String("air.position".to_string()));
    let o0 = add_md(AirMd::Node(vec![Some(m_pos)]));
    let outs = add_md(AirMd::Node(vec![Some(o0)]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_vid)]));
    let args = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs), Some(args)]));
    m.metadata = md;
    m.named_metadata.insert("air.vertex".to_string(), vec![root]);

    let base = m.module_values.len();
    let a_b0 = base;
    let a_b1 = base + 1;
    let a_vid = base + 2;
    let v_cond = base + 3;
    let v_sel = base + 4;
    m.functions.push(AirFunction {
        name: "ro_multi_store_vs".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_f4,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Cmp {
                    result: v_cond,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: a_vid,
                    rhs: 1,
                },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_f32,
                    cond: v_cond,
                    true_val: a_b0,
                    false_val: a_b1,
                },
                AirInst::Store {
                    ptr: v_sel,
                    val: 4,
                    align: 4,
                },
                AirInst::Ret { val: Some(5) },
            ],
        }],
    });

    let err = lower_shader(
        &m,
        "ro_multi_store_vs",
        Some(ShaderStageKind::Vertex),
        &CompileOptions::default(),
    )
    .expect_err("storing through read-only multi-origin pointer must fail closed");
    assert!(
        err.to_string().contains("read-only"),
        "expected read-only multi-origin store error, got: {err}"
    );
}

#[test]
fn alloca_dynamic_pointer_store_visible_to_constant_offset_load() {
    // arr = alloca [2 x ptr]
    // arr[0] = buf0; arr[idx] = buf1 (dynamic store); p = arr[0] (const load); out[gid] = *p
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_arr2_ptr = push_ty(
        &mut m,
        AirType::Array {
            elem: ty_ptr_f32,
            len: 2,
        },
    );
    let ty_local_arr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_arr2_ptr),
            addr_space: 0,
        },
    );
    let ty_local_ptr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_f32),
            addr_space: 0,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, false), (1, 1, false), (2, 2, true)],
        Some(3),
    );
    let base = m.module_values.len();
    let (a_b0, a_b1, a_out, a_gid) = (base, base + 1, base + 2, base + 3);
    let (v_arr, v_s0, v_idx, v_sdyn, v_p, v_val, v_dst) = (
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
        base + 9,
        base + 10,
    );
    m.functions.push(AirFunction {
        name: "dyn_ptr_store_const_load".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_local_arr, kind: AirValueKind::Inst },
            AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_arr, ty: ty_local_arr, alloc_ty: ty_arr2_ptr, count: 2 },
                AirInst::Gep {
                    result: v_s0,
                    ty: ty_local_ptr,
                    source_elem_ty: Some(ty_arr2_ptr),
                    base: v_arr,
                    indices: vec![1, 1],
                },
                AirInst::Store { ptr: v_s0, val: a_b0, align: 8 },
                AirInst::BinOp {
                    result: v_idx,
                    ty: ty_i32,
                    op: BinOp::And,
                    lhs: a_gid,
                    rhs: 2,
                },
                AirInst::Gep {
                    result: v_sdyn,
                    ty: ty_local_ptr,
                    source_elem_ty: Some(ty_arr2_ptr),
                    base: v_arr,
                    indices: vec![1, v_idx],
                },
                AirInst::Store { ptr: v_sdyn, val: a_b1, align: 8 },
                AirInst::Load { result: v_p, ty: ty_ptr_f32, ptr: v_s0, align: 8 },
                AirInst::Load { result: v_val, ty: ty_f32, ptr: v_p, align: 4 },
                AirInst::Gep {
                    result: v_dst,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: a_out,
                    indices: vec![a_gid],
                },
                AirInst::Store { ptr: v_dst, val: v_val, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let lowered = lower_kernel(&m, "dyn_ptr_store_const_load", &CompileOptions::default())
        .expect("dynamic pointer store followed by constant-offset load must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("buf_0_[") && wgsl.contains("buf_1_["),
        "constant-offset load after dynamic store must dispatch across both buf_0_ and buf_1_:\n{wgsl}"
    );
}

#[test]
fn alloca_const_offset_struct_with_over_16_buffer_fields_and_resources() {
    // 1. Local struct holding 17 distinct storage buffer pointers at constant offsets (> MAX_MULTI_PTR_BASES).
    let n_bufs = MAX_MULTI_PTR_BASES + 1;
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_arr = push_ty(
        &mut m,
        AirType::Array {
            elem: ty_ptr_f32,
            len: n_bufs as u64,
        },
    );
    let ty_local_arr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_arr),
            addr_space: 0,
        },
    );
    let ty_local_ptr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_f32),
            addr_space: 0,
        },
    );
    let mut params = vec![ty_ptr_f32; n_bufs + 1];
    params.push(ty_i32);
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: params.clone(),
            vararg: false,
        },
    );
    m.module_values = vec![AirValue { ty: ty_fn, kind: AirValueKind::Function(0) }];
    for i in 0..n_bufs {
        m.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(i as u64)),
        });
    }
    let mut slot_specs = Vec::new();
    for i in 0..n_bufs {
        slot_specs.push((i, i as u32, false));
    }
    slot_specs.push((n_bufs, n_bufs as u32, true));
    attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &slot_specs, Some(n_bufs + 1));

    let base = m.module_values.len();
    let a_out = base + n_bufs;
    let mut local_values: Vec<AirValue> = params
        .iter()
        .enumerate()
        .map(|(i, &ty)| AirValue {
            ty,
            kind: AirValueKind::Arg(i),
        })
        .collect();
    let v_arr = base + local_values.len();
    local_values.push(AirValue { ty: ty_local_arr, kind: AirValueKind::Inst });
    let mut insts = vec![AirInst::Alloca {
        result: v_arr,
        ty: ty_local_arr,
        alloc_ty: ty_arr,
        count: 2,
    }];
    let mut slot_ids = Vec::new();
    for i in 0..n_bufs {
        let s = base + local_values.len();
        local_values.push(AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst });
        slot_ids.push(s);
        insts.push(AirInst::Gep {
            result: s,
            ty: ty_local_ptr,
            source_elem_ty: Some(ty_arr),
            base: v_arr,
            indices: vec![1, 1 + i],
        });
        insts.push(AirInst::Store { ptr: s, val: base + i, align: 8 });
    }
    let v_p0 = base + local_values.len();
    local_values.push(AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst });
    let v_p16 = base + local_values.len();
    local_values.push(AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst });
    let v_f0 = base + local_values.len();
    local_values.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
    let v_f16 = base + local_values.len();
    local_values.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
    let v_sum = base + local_values.len();
    local_values.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
    insts.extend([
        AirInst::Load { result: v_p0, ty: ty_ptr_f32, ptr: slot_ids[0], align: 8 },
        AirInst::Load { result: v_p16, ty: ty_ptr_f32, ptr: slot_ids[n_bufs - 1], align: 8 },
        AirInst::Load { result: v_f0, ty: ty_f32, ptr: v_p0, align: 4 },
        AirInst::Load { result: v_f16, ty: ty_f32, ptr: v_p16, align: 4 },
        AirInst::BinOp { result: v_sum, ty: ty_f32, op: BinOp::FAdd, lhs: v_f0, rhs: v_f16 },
        AirInst::Store { ptr: a_out, val: v_sum, align: 4 },
        AirInst::Ret { val: None },
    ]);
    m.functions.push(AirFunction {
        name: "const_alloca_17_bufs".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: params,
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock { insts }],
    });
    let lowered = lower_kernel(&m, "const_alloca_17_bufs", &CompileOptions::default())
        .expect("17 constant-offset buffer slots in one alloca must not trigger multi-origin cap");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);

    // 2. Local struct holding `{ texture2d, device float* }` at constant offsets.
    let mut m2 = empty_air_module();
    let ty_void = push_ty(&mut m2, AirType::Void);
    let ty_i32 = push_ty(&mut m2, AirType::Int(32));
    let ty_f32 = push_ty(&mut m2, AirType::Float);
    let ty_v2u = push_ty(&mut m2, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_v4f = push_ty(&mut m2, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_tex_opaque = push_ty(&mut m2, AirType::Opaque);
    let ty_tex_ptr = push_ty(
        &mut m2,
        AirType::Pointer {
            pointee: Some(ty_tex_opaque),
            addr_space: 1,
        },
    );
    let ty_buf_ptr = push_ty(
        &mut m2,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_pair = push_ty(
        &mut m2,
        AirType::Struct {
            name: Some("TexAndBuf".to_string()),
            packed: false,
            fields: vec![ty_tex_ptr, ty_buf_ptr],
        },
    );
    let ty_local_pair = push_ty(&mut m2, AirType::Pointer { pointee: Some(ty_pair), addr_space: 0 });
    let ty_local_tex = push_ty(&mut m2, AirType::Pointer { pointee: Some(ty_tex_ptr), addr_space: 0 });
    let ty_local_buf = push_ty(&mut m2, AirType::Pointer { pointee: Some(ty_buf_ptr), addr_space: 0 });
    let ty_fn_k = push_ty(
        &mut m2,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_tex_ptr, ty_buf_ptr],
            vararg: false,
        },
    );
    let ty_read_tex = push_ty(
        &mut m2,
        AirType::Function {
            ret: ty_v4f,
            params: vec![ty_tex_ptr, ty_i32, ty_v2u, ty_v2u, ty_i32],
            vararg: false,
        },
    );
    m2.module_values = vec![
        AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_read_tex, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_v2u, kind: AirValueKind::Const(AirConst::Null) },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_k, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_s_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_s_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_s_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_s_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_s_read = add_md(AirMd::String("air.read".to_string()));
    let m_s_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_s_tn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_s_t2d = add_md(AirMd::String("texture2d<float, access::read>".to_string()));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_s_tex), Some(m_s_loc), Some(m_0), Some(m_s_read), Some(m_s_tn), Some(m_s_t2d),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_s_buf), Some(m_s_loc), Some(m_0), Some(m_s_rw), Some(m_s_as), Some(m_1),
    ]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    m2.metadata = md;
    m2.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let b2 = m2.module_values.len();
    let (a_tex, a_buf) = (b2, b2 + 1);
    let (v_st, v_f0, v_f1, v_t, v_b, v_px, v_x) =
        (b2 + 2, b2 + 3, b2 + 4, b2 + 5, b2 + 6, b2 + 7, b2 + 8);
    m2.functions.push(AirFunction {
        name: "const_alloca_tex_and_buf".to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_tex_ptr, ty_buf_ptr],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b2,
        local_values: vec![
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_buf_ptr, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_local_pair, kind: AirValueKind::Inst },
            AirValue { ty: ty_local_tex, kind: AirValueKind::Inst },
            AirValue { ty: ty_local_buf, kind: AirValueKind::Inst },
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_buf_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_st, ty: ty_local_pair, alloc_ty: ty_pair, count: 3 },
                AirInst::Gep {
                    result: v_f0,
                    ty: ty_local_tex,
                    source_elem_ty: Some(ty_pair),
                    base: v_st,
                    indices: vec![2, 2],
                },
                AirInst::Gep {
                    result: v_f1,
                    ty: ty_local_buf,
                    source_elem_ty: Some(ty_pair),
                    base: v_st,
                    indices: vec![2, 3],
                },
                AirInst::Store { ptr: v_f0, val: a_tex, align: 8 },
                AirInst::Store { ptr: v_f1, val: a_buf, align: 8 },
                AirInst::Load { result: v_t, ty: ty_tex_ptr, ptr: v_f0, align: 8 },
                AirInst::Load { result: v_b, ty: ty_buf_ptr, ptr: v_f1, align: 8 },
                AirInst::Call {
                    result: Some(v_px),
                    ty: ty_v4f,
                    callee: 1,
                    args: vec![v_t, 2, 4, 4, 2],
                },
                AirInst::ExtractElement { result: v_x, ty: ty_f32, vec: v_px, index: 2 },
                AirInst::Store { ptr: v_b, val: v_x, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    m2.functions.push(AirFunction {
        name: "air.read_texture_2d.v4f32".to_string(),
        value_id: 1,
        func_ty: ty_read_tex,
        ret_ty: ty_v4f,
        param_tys: vec![ty_tex_ptr, ty_i32, ty_v2u, ty_v2u, ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b2 + 9,
        local_values: vec![],
        blocks: vec![],
    });
    let lowered2 = lower_kernel(&m2, "const_alloca_tex_and_buf", &CompileOptions::default())
        .expect("local struct with constant-offset texture2d and buffer pointer must lower cleanly");
    let _ = assert_valid_wgsl_and_spirv(
        &lowered2,
        naga::ShaderStage::Compute,
        &lowered2.entry_point,
    );
}

#[test]
fn whole_aggregate_store_with_multi_origin_pointer_field_preserves_tag() {
    // Same-block InsertValue({ptr}, select(c, buf0, buf1), 0) -> Store whole struct to alloca ->
    // scalar Load ptr from alloca -> Load f32 -> Store out[gid].
    let build_mod = |cross_block: bool, store_to_storage: bool| {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i1 = push_ty(&mut m, AirType::Int(1));
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_f32 = push_ty(&mut m, AirType::Float);
        let ty_ptr_f32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
        let ty_wrap = push_ty(
            &mut m,
            AirType::Struct {
                name: Some("PtrWrap".to_string()),
                packed: false,
                fields: vec![ty_ptr_f32],
            },
        );
        let ty_local_wrap = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_wrap), addr_space: 0 });
        let ty_local_ptr = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_ptr_f32), addr_space: 0 });
        let ty_fn = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_wrap, kind: AirValueKind::Const(AirConst::Undef) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        ];
        attach_compute_kernel_md(
            &mut m,
            ty_fn,
            0,
            ty_i32,
            &[(0, 0, false), (1, 1, false), (2, 2, true)],
            Some(3),
        );
        let base = m.module_values.len();
        let (a_b0, a_b1, a_out, a_gid) = (base, base + 1, base + 2, base + 3);
        let (v_alloca, v_cond, v_sel, v_agg, v_fld, v_p, v_val, v_dst, v_agg1) = (
            base + 4,
            base + 5,
            base + 6,
            base + 7,
            base + 8,
            base + 9,
            base + 10,
            base + 11,
            base + 12,
        );
        let store_ptr = if store_to_storage { a_out } else { v_alloca };
        let blocks = if cross_block {
            // Merge `{ select(c, buf0, buf1) }` and `{ buf0 }` via aggregate PHI: fails closed.
            vec![
                AirBasicBlock {
                    insts: vec![
                        AirInst::Alloca { result: v_alloca, ty: ty_local_wrap, alloc_ty: ty_wrap, count: 3 },
                        AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                        AirInst::CondBr { cond: v_cond, true_dest: 1, false_dest: 2 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Select {
                            result: v_sel,
                            ty: ty_ptr_f32,
                            cond: v_cond,
                            true_val: a_b0,
                            false_val: a_b1,
                        },
                        AirInst::InsertValue {
                            result: v_agg,
                            ty: ty_wrap,
                            agg: 2,
                            elem: v_sel,
                            indices: vec![0],
                        },
                        AirInst::Br { dest: 3 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::InsertValue {
                            result: v_agg1,
                            ty: ty_wrap,
                            agg: 2,
                            elem: a_b0,
                            indices: vec![0],
                        },
                        AirInst::Br { dest: 3 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Phi {
                            result: v_fld,
                            ty: ty_wrap,
                            incoming: vec![(v_agg, 1), (v_agg1, 2)],
                        },
                        AirInst::Store { ptr: store_ptr, val: v_fld, align: 8 },
                        AirInst::Load { result: v_p, ty: ty_ptr_f32, ptr: v_alloca, align: 8 },
                        AirInst::Load { result: v_val, ty: ty_f32, ptr: v_p, align: 4 },
                        AirInst::Store { ptr: a_out, val: v_val, align: 4 },
                        AirInst::Ret { val: None },
                    ],
                },
            ]
        } else if store_to_storage {
            vec![AirBasicBlock {
                insts: vec![
                    AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_ptr_f32,
                        cond: v_cond,
                        true_val: a_b0,
                        false_val: a_b1,
                    },
                    AirInst::Load { result: v_val, ty: ty_f32, ptr: v_sel, align: 4 },
                    AirInst::InsertValue {
                        result: v_agg,
                        ty: ty_wrap,
                        agg: 2,
                        elem: v_sel,
                        indices: vec![0],
                    },
                    AirInst::Store { ptr: a_out, val: v_agg, align: 8 },
                    AirInst::Ret { val: None },
                ],
            }]
        } else {
            vec![AirBasicBlock {
                insts: vec![
                    AirInst::Alloca { result: v_alloca, ty: ty_local_wrap, alloc_ty: ty_wrap, count: 3 },
                    AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_ptr_f32,
                        cond: v_cond,
                        true_val: a_b0,
                        false_val: a_b1,
                    },
                    AirInst::InsertValue {
                        result: v_agg,
                        ty: ty_wrap,
                        agg: 2,
                        elem: v_sel,
                        indices: vec![0],
                    },
                    AirInst::Store { ptr: store_ptr, val: v_agg, align: 8 },
                    AirInst::Gep {
                        result: v_fld,
                        ty: ty_local_ptr,
                        source_elem_ty: Some(ty_wrap),
                        base: v_alloca,
                        indices: vec![1, 1],
                    },
                    AirInst::Load { result: v_p, ty: ty_ptr_f32, ptr: v_fld, align: 8 },
                    AirInst::Load { result: v_val, ty: ty_f32, ptr: v_p, align: 4 },
                    AirInst::Gep {
                        result: v_dst,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_out,
                        indices: vec![a_gid],
                    },
                    AirInst::Store { ptr: v_dst, val: v_val, align: 4 },
                    AirInst::Ret { val: None },
                ],
            }]
        };
        m.functions.push(AirFunction {
            name: "agg_multi_store".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
                AirValue { ty: ty_local_wrap, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_wrap, kind: AirValueKind::Inst },
                AirValue { ty: if cross_block { ty_wrap } else { ty_local_ptr }, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_wrap, kind: AirValueKind::Inst },
            ],
            blocks,
        });
        m
    };

    // Same-block aggregate store into local alloca writes both offset (+0) and tag (+4).
    let lowered = lower_kernel(&build_mod(false, false), "agg_multi_store", &CompileOptions::default())
        .expect("same-block whole-aggregate store of multi-origin pointer must preserve tag");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("buf_0_[") && wgsl.contains("buf_1_[") && wgsl.contains("[1] ="),
        "whole-aggregate store must write tag word at [1] and dispatch across buf_0_/buf_1_:\n{wgsl}"
    );

    // Cross-block aggregate PHI containing a multi-origin pointer field fails closed.
    let err_no_tag =
        lower_kernel(&build_mod(true, false), "agg_multi_store", &CompileOptions::default())
            .expect_err(
                "aggregate PHI containing multi-origin pointer field must fail closed",
            );
    assert!(
        err_no_tag.to_string().contains("aggregate PHI with multi-origin pointer field"),
        "expected aggregate PHI multi-origin error, got: {err_no_tag}"
    );

    // Storing aggregate containing multi-origin pointer into non-local storage fails closed.
    let err_non_local =
        lower_kernel(&build_mod(false, true), "agg_multi_store", &CompileOptions::default())
            .expect_err(
                "storing aggregate containing multi-origin pointer into storage buffer must fail closed",
            );
    assert!(
        err_non_local.to_string().contains("non-local memory"),
        "expected non-local memory error, got: {err_non_local}"
    );
}

#[test]
fn loop_widened_extractvalue_pointer_propagates_multi_origin_tag() {
    // entry: br loop
    // loop:  %i = phi [0, entry], [%i1, loop]
    //        %p = phi [buf0, entry], [%p_ext, loop]
    //        %v = load float, ptr %p
    //        %c = icmp ne %i, 0
    //        %sel = select %c, buf1, %p
    //        %agg = insertvalue {ptr} undef, %sel, 0
    //        %p_ext = extractvalue {ptr} %agg, 0
    //        %i1 = add %i, 1
    //        %more = icmp ult %i1, 2
    //        br %more, loop, exit
    // exit:  store %v, ptr out[gid]
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_wrap = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("LoopPtr".to_string()),
            packed: false,
            fields: vec![ty_ptr_f32],
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_wrap, kind: AirValueKind::Const(AirConst::Undef) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, false), (1, 1, false), (2, 2, true)],
        Some(3),
    );
    let base = m.module_values.len();
    let (a_b0, a_b1, a_out, a_gid) = (base, base + 1, base + 2, base + 3);
    let (v_i, v_p, v_val, v_c, v_sel, v_agg, v_pext, v_i1, v_more, v_dst) = (
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
        base + 9,
        base + 10,
        base + 11,
        base + 12,
        base + 13,
    );
    m.functions.push(AirFunction {
        name: "loop_extractvalue_multi".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_wrap, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 1 }],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi { result: v_i, ty: ty_i32, incoming: vec![(1, 0), (v_i1, 1)] },
                    AirInst::Phi { result: v_p, ty: ty_ptr_f32, incoming: vec![(a_b0, 0), (v_pext, 1)] },
                    AirInst::Load { result: v_val, ty: ty_f32, ptr: v_p, align: 4 },
                    AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: v_i, rhs: 1 },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_ptr_f32,
                        cond: v_c,
                        true_val: a_b1,
                        false_val: v_p,
                    },
                    AirInst::InsertValue {
                        result: v_agg,
                        ty: ty_wrap,
                        agg: 4,
                        elem: v_sel,
                        indices: vec![0],
                    },
                    AirInst::ExtractValue { result: v_pext, ty: ty_ptr_f32, agg: v_agg, indices: vec![0] },
                    AirInst::BinOp { result: v_i1, ty: ty_i32, op: BinOp::Add, lhs: v_i, rhs: 2 },
                    AirInst::Cmp { result: v_more, ty: ty_i1, pred: CmpPred::IUlt, lhs: v_i1, rhs: 3 },
                    AirInst::CondBr { cond: v_more, true_dest: 1, false_dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Gep {
                        result: v_dst,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: a_out,
                        indices: vec![a_gid],
                    },
                    AirInst::Store { ptr: v_dst, val: v_val, align: 4 },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    });

    let lowered = lower_kernel(&m, "loop_extractvalue_multi", &CompileOptions::default())
        .expect("ExtractValue widening across loop PHI must lower cleanly with tags");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("buf_0_[") && wgsl.contains("buf_1_["),
        "loop-widened ExtractValue PHI must dispatch across both buf_0_ and buf_1_:\n{wgsl}"
    );
}

#[test]
fn pointer_typed_load_and_store_through_multi_origin_alloca_fail_closed() {
    let build_mod = |is_load: bool| {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i1 = push_ty(&mut m, AirType::Int(1));
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_f32 = push_ty(&mut m, AirType::Float);
        let ty_ptr_f32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
        let ty_local_ptr = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_ptr_f32), addr_space: 0 });
        let ty_fn = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        ];
        attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &[(0, 0, false), (1, 1, true)], Some(2));
        let base = m.module_values.len();
        let (a_in, a_out, a_gid) = (base, base + 1, base + 2);
        let (v_a0, v_a1, v_c, v_sel, v_loaded, v_val) =
            (base + 3, base + 4, base + 5, base + 6, base + 7, base + 8);
        let mut insts = vec![
            AirInst::Alloca { result: v_a0, ty: ty_local_ptr, alloc_ty: ty_ptr_f32, count: 2 },
            AirInst::Alloca { result: v_a1, ty: ty_local_ptr, alloc_ty: ty_ptr_f32, count: 2 },
            AirInst::Store { ptr: v_a0, val: a_in, align: 8 },
            AirInst::Store { ptr: v_a1, val: a_in, align: 8 },
            AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
            AirInst::Select {
                result: v_sel,
                ty: ty_local_ptr,
                cond: v_c,
                true_val: v_a0,
                false_val: v_a1,
            },
        ];
        if is_load {
            insts.push(AirInst::Load { result: v_loaded, ty: ty_ptr_f32, ptr: v_sel, align: 8 });
            insts.push(AirInst::Load { result: v_val, ty: ty_f32, ptr: v_loaded, align: 4 });
            insts.push(AirInst::Store { ptr: a_out, val: v_val, align: 4 });
        } else {
            insts.push(AirInst::Store { ptr: v_sel, val: a_in, align: 8 });
        }
        insts.push(AirInst::Ret { val: None });
        m.functions.push(AirFunction {
            name: "multi_ptr_indirection".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst },
                AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_local_ptr, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock { insts }],
        });
        m
    };

    let err_ld = lower_kernel(&build_mod(true), "multi_ptr_indirection", &CompileOptions::default())
        .expect_err("loading a pointer value through a multi-origin pointer must fail closed");
    assert!(
        err_ld.to_string().contains("loading a pointer value through a multi-origin pointer"),
        "expected multi-origin pointer load error, got: {err_ld}"
    );
    let err_st = lower_kernel(&build_mod(false), "multi_ptr_indirection", &CompileOptions::default())
        .expect_err("storing a pointer value through a multi-origin pointer must fail closed");
    assert!(
        err_st.to_string().contains("storing a pointer value through a multi-origin pointer"),
        "expected multi-origin pointer store error, got: {err_st}"
    );
}

#[test]
fn texture_phi_and_select_with_null_texture_absorbs_null() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v2u = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_v4f = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_tex_opaque = push_ty(&mut m, AirType::Opaque);
    let ty_tex_ptr = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_tex_opaque), addr_space: 1 });
    let ty_buf_ptr = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_fn_k = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_tex_ptr, ty_buf_ptr, ty_i32],
            vararg: false,
        },
    );
    let ty_null_tex = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_tex_ptr,
            params: vec![],
            vararg: false,
        },
    );
    let ty_read_tex = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v4f,
            params: vec![ty_tex_ptr, ty_i32, ty_v2u, ty_v2u, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_null_tex, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_read_tex, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_v2u, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_tex_ptr, kind: AirValueKind::Const(AirConst::Null) },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_k, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_s_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_s_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_s_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_s_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_s_read = add_md(AirMd::String("air.read".to_string()));
    let m_s_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_s_tn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_s_t2d = add_md(AirMd::String("texture2d<float, access::read>".to_string()));
    let m_s_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_s_tex), Some(m_s_loc), Some(m_0), Some(m_s_read), Some(m_s_tn), Some(m_s_t2d),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_s_buf), Some(m_s_loc), Some(m_0), Some(m_s_rw), Some(m_s_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_s_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let base = m.module_values.len();
    let (a_tex, a_buf, a_gid) = (base, base + 1, base + 2);
    let (v_c, v_ntex, v_phi, v_sel, v_px, v_x) =
        (base + 3, base + 4, base + 5, base + 6, base + 7, base + 8);
    m.functions.push(AirFunction {
        name: "tex_phi_null_absorb".to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_tex_ptr, ty_buf_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_buf_ptr, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_tex_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 3 },
                    AirInst::CondBr { cond: v_c, true_dest: 1, false_dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 3 }],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Call { result: Some(v_ntex), ty: ty_tex_ptr, callee: 1, args: vec![] },
                    AirInst::Br { dest: 3 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi { result: v_phi, ty: ty_tex_ptr, incoming: vec![(a_tex, 1), (v_ntex, 2)] },
                    AirInst::Select {
                        result: v_sel,
                        ty: ty_tex_ptr,
                        cond: v_c,
                        true_val: v_phi,
                        false_val: 7,
                    },
                    AirInst::Call {
                        result: Some(v_px),
                        ty: ty_v4f,
                        callee: 2,
                        args: vec![v_sel, 3, 6, 6, 3],
                    },
                    AirInst::ExtractElement { result: v_x, ty: ty_f32, vec: v_px, index: 3 },
                    AirInst::Store { ptr: a_buf, val: v_x, align: 4 },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    });
    m.functions.push(AirFunction {
        name: "air.get_null_texture_2d".to_string(),
        value_id: 1,
        func_ty: ty_null_tex,
        ret_ty: ty_tex_ptr,
        param_tys: vec![],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base + 9,
        local_values: vec![],
        blocks: vec![],
    });
    m.functions.push(AirFunction {
        name: "air.read_texture_2d.v4f32".to_string(),
        value_id: 2,
        func_ty: ty_read_tex,
        ret_ty: ty_v4f,
        param_tys: vec![ty_tex_ptr, ty_i32, ty_v2u, ty_v2u, ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base + 9,
        local_values: vec![],
        blocks: vec![],
    });

    let lowered = lower_kernel(&m, "tex_phi_null_absorb", &CompileOptions::default())
        .expect("PHI/Select merging texture2d with null texture must absorb Null cleanly");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
}

#[test]
fn multi_origin_fixed_size_local_arm_statically_oob_const_offset_validates() {
    // local = alloca [4 x f32] (4 words)
    // p = select(c, buf0, local)
    // load p[16] (byte offset 64 -> word 16 >= 4) and store p[16] = val
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_arr4 = push_ty(&mut m, AirType::Array { elem: ty_f32, len: 4 });
    let ty_ptr_f32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_local_arr = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_arr4), addr_space: 0 });
    let ty_local_f32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 0 });
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(16)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &[(0, 0, true)], Some(1));
    let base = m.module_values.len();
    let (a_buf, a_gid) = (base, base + 1);
    let (v_loc, v_l0, v_lcast, v_c, v_sel, v_oob, v_val) =
        (base + 2, base + 3, base + 4, base + 5, base + 6, base + 7, base + 8);
    m.functions.push(AirFunction {
        name: "multi_fixed_oob_const".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_local_arr, kind: AirValueKind::Inst },
            AirValue { ty: ty_local_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_loc, ty: ty_local_arr, alloc_ty: ty_arr4, count: 3 },
                AirInst::Gep {
                    result: v_l0,
                    ty: ty_local_f32,
                    source_elem_ty: Some(ty_arr4),
                    base: v_loc,
                    indices: vec![1, 1],
                },
                AirInst::Cast {
                    result: v_lcast,
                    ty: ty_ptr_f32,
                    op: CastOp::AddrSpaceCast,
                    operand: v_l0,
                },
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_f32,
                    cond: v_c,
                    true_val: a_buf,
                    false_val: v_lcast,
                },
                AirInst::Gep {
                    result: v_oob,
                    ty: ty_ptr_f32,
                    source_elem_ty: Some(ty_f32),
                    base: v_sel,
                    indices: vec![2],
                },
                AirInst::Load { result: v_val, ty: ty_f32, ptr: v_oob, align: 4 },
                AirInst::Store { ptr: v_oob, val: v_val, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let lowered = lower_kernel(&m, "multi_fixed_oob_const", &CompileOptions::default())
        .expect("statically OOB untaken fixed-size local arm must not emit invalid AccessIndex");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
}

#[test]
fn outlined_helper_with_phi_alloca_null_inlines_cleanly() {
    // Helper with >= 16 instructions taking an addr_space 0 pointer called twice;
    // one call passes `phi(alloca, null)` so outlining must be disqualified and it must inline.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_g = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_ptr_l = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_f32), addr_space: 0 });
    let ty_fn_k = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_g, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_h = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_ptr_l, ty_f32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_h, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
        AirValue { ty: ty_ptr_l, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(&mut m, ty_fn_k, 0, ty_i32, &[(0, 0, true)], Some(1));

    // Caller (func 0)
    let b0 = m.module_values.len();
    let (a_out, a_gid) = (b0, b0 + 1);
    let (v_loc, v_c, v_phi, v_r0, v_r1, v_sum, v_dst) =
        (b0 + 2, b0 + 3, b0 + 4, b0 + 5, b0 + 6, b0 + 7, b0 + 8);
    m.functions.push(AirFunction {
        name: "caller_phi_alloca_null".to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_g, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b0,
        local_values: vec![
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_l, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_l, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Alloca { result: v_loc, ty: ty_ptr_l, alloc_ty: ty_f32, count: 5 },
                    AirInst::Store { ptr: v_loc, val: 3, align: 4 },
                    AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 2 },
                    AirInst::CondBr { cond: v_c, true_dest: 1, false_dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 3 }],
            },
            AirBasicBlock {
                insts: vec![AirInst::Br { dest: 3 }],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi { result: v_phi, ty: ty_ptr_l, incoming: vec![(v_loc, 1), (4, 2)] },
                    AirInst::Call { result: Some(v_r0), ty: ty_f32, callee: 1, args: vec![v_phi, 3] },
                    AirInst::Call { result: Some(v_r1), ty: ty_f32, callee: 1, args: vec![v_loc, v_r0] },
                    AirInst::BinOp { result: v_sum, ty: ty_f32, op: BinOp::FAdd, lhs: v_r0, rhs: v_r1 },
                    AirInst::Gep {
                        result: v_dst,
                        ty: ty_ptr_g,
                        source_elem_ty: Some(ty_f32),
                        base: a_out,
                        indices: vec![a_gid],
                    },
                    AirInst::Store { ptr: v_dst, val: v_sum, align: 4 },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    });

    // Helper (func 1) with > 16 insts so it would be outlined if not disqualified
    let bh = m.module_values.len();
    let (h_p, h_x) = (bh, bh + 1);
    let mut h_locals = vec![
        AirValue { ty: ty_ptr_l, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_f32, kind: AirValueKind::Arg(1) },
    ];
    let v_ld = bh + h_locals.len();
    h_locals.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
    let mut h_insts = vec![AirInst::Load { result: v_ld, ty: ty_f32, ptr: h_p, align: 4 }];
    let mut cur = v_ld;
    for _ in 0..18 {
        let nxt = bh + h_locals.len();
        h_locals.push(AirValue { ty: ty_f32, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp { result: nxt, ty: ty_f32, op: BinOp::FAdd, lhs: cur, rhs: h_x });
        cur = nxt;
    }
    h_insts.push(AirInst::Ret { val: Some(cur) });
    m.functions.push(AirFunction {
        name: "local_helper".to_string(),
        value_id: 1,
        func_ty: ty_fn_h,
        ret_ty: ty_f32,
        param_tys: vec![ty_ptr_l, ty_f32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: bh,
        local_values: h_locals,
        blocks: vec![AirBasicBlock { insts: h_insts }],
    });

    let lowered = lower_kernel(&m, "caller_phi_alloca_null", &CompileOptions::default())
        .expect("helper called with phi(alloca, null) must inline cleanly instead of failing outlining");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
}

#[test]
fn freeze_pointer_preserves_memory_usage_and_alignment() {
    // buf1 is ONLY accessed/atomically updated through `freeze ptr %buf1` inside `select(c, buf0, freeze(buf1))`.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_i32 = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i32, ty_ptr_i32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(
        &mut m,
        ty_fn,
        0,
        ty_i32,
        &[(0, 0, true), (1, 1, true)],
        Some(2),
    );
    let base = m.module_values.len();
    let (a_b0, a_b1, a_gid) = (base, base + 1, base + 2);
    let (v_c, v_frz, v_sel, v_gep, v_old) = (base + 3, base + 4, base + 5, base + 6, base + 7);
    m.functions.push(AirFunction {
        name: "freeze_atomic_buf".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i32, ty_ptr_i32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                AirInst::Freeze { result: v_frz, ty: ty_ptr_i32, val: a_b1 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_i32,
                    cond: v_c,
                    true_val: a_b0,
                    false_val: v_frz,
                },
                AirInst::Gep {
                    result: v_gep,
                    ty: ty_ptr_i32,
                    source_elem_ty: Some(ty_i32),
                    base: v_sel,
                    indices: vec![a_gid],
                },
                AirInst::AtomicRmw {
                    result: v_old,
                    ty: ty_i32,
                    op: AtomicRmwOp::Add,
                    ptr: v_gep,
                    val: 2,
                    ordering: 2,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let lowered = lower_kernel(&m, "freeze_atomic_buf", &CompileOptions::default())
        .expect("buffer accessed only through Freeze must preserve usage and atomic classification");
    let b1_info = lowered
        .bindings
        .iter()
        .find(|b| b.binding == 1)
        .expect("buf1 accessed via Freeze must be emitted in bindings");
    assert!(!b1_info.read_only && b1_info.atomic, "buf1 must be read_write + atomic: {b1_info:?}");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
}

#[test]
fn multi_origin_atomic_cmpxchg_null_and_readonly_or_non_atomic_arms() {
    // 1. cmpxchg on select(c, buf0, null) must return 1u (failure) in the Null arm, never 0u.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_g = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_ptr_l = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_i32), addr_space: 0 });
    let ty_fn_k = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_g, ty_ptr_g, ty_i32],
            vararg: false,
        },
    );
    let ty_cmpxchg = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_ptr_g, ty_ptr_l, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_cmpxchg, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(7)) },
        AirValue { ty: ty_ptr_g, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(&mut m, ty_fn_k, 0, ty_i32, &[(0, 0, true), (1, 1, true)], Some(2));
    let base = m.module_values.len();
    let (a_b0, a_out, a_gid) = (base, base + 1, base + 2);
    let (v_exp, v_c, v_sel, v_res, v_dst) = (base + 3, base + 4, base + 5, base + 6, base + 7);
    m.functions.push(AirFunction {
        name: "cmpxchg_multi_null".to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_g, ty_ptr_g, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_l, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_exp, ty: ty_ptr_l, alloc_ty: ty_i32, count: 5 },
                AirInst::Store { ptr: v_exp, val: 2, align: 4 },
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 2 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_g,
                    cond: v_c,
                    true_val: a_b0,
                    false_val: 4,
                },
                AirInst::Call {
                    result: Some(v_res),
                    ty: ty_i32,
                    callee: 1,
                    args: vec![v_sel, v_exp, 3],
                },
                AirInst::Gep {
                    result: v_dst,
                    ty: ty_ptr_g,
                    source_elem_ty: Some(ty_i32),
                    base: a_out,
                    indices: vec![a_gid],
                },
                AirInst::Store { ptr: v_dst, val: v_res, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    m.functions.push(AirFunction {
        name: "air.atomic.global.cmpxchg.weak.i32".to_string(),
        value_id: 1,
        func_ty: ty_cmpxchg,
        ret_ty: ty_i32,
        param_tys: vec![ty_ptr_g, ty_ptr_l, ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base + 8,
        local_values: vec![],
        blocks: vec![],
    });
    let lowered = lower_kernel(&m, "cmpxchg_multi_null", &CompileOptions::default())
        .expect("cmpxchg on Multi([Storage, Null]) must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("_mptr_val = 1u;") && !wgsl.contains("_mptr_val = 0u;"),
        "Null arm of atomic cmpxchg must return 1u (failure), never 0u (success):\n{wgsl}"
    );

    // 2. Atomic RMW on select(c, buf0, local_alloca) must fail closed (non-atomic concrete arm).
    let mut m_na = empty_air_module();
    let ty_void = push_ty(&mut m_na, AirType::Void);
    let ty_i1 = push_ty(&mut m_na, AirType::Int(1));
    let ty_i32 = push_ty(&mut m_na, AirType::Int(32));
    let ty_ptr_g = push_ty(&mut m_na, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_ptr_l = push_ty(&mut m_na, AirType::Pointer { pointee: Some(ty_i32), addr_space: 0 });
    let ty_fn = push_ty(
        &mut m_na,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_g, ty_i32],
            vararg: false,
        },
    );
    m_na.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    attach_compute_kernel_md(&mut m_na, ty_fn, 0, ty_i32, &[(0, 0, true)], Some(1));
    let bna = m_na.module_values.len();
    let (a_b0, a_gid) = (bna, bna + 1);
    let (v_loc, v_cast, v_c, v_sel, v_old) = (bna + 2, bna + 3, bna + 4, bna + 5, bna + 6);
    m_na.functions.push(AirFunction {
        name: "atomic_non_atomic_arm".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_g, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: bna,
        local_values: vec![
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_l, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_loc, ty: ty_ptr_l, alloc_ty: ty_i32, count: 2 },
                AirInst::Cast {
                    result: v_cast,
                    ty: ty_ptr_g,
                    op: CastOp::AddrSpaceCast,
                    operand: v_loc,
                },
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 1 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_g,
                    cond: v_c,
                    true_val: a_b0,
                    false_val: v_cast,
                },
                AirInst::AtomicRmw {
                    result: v_old,
                    ty: ty_i32,
                    op: AtomicRmwOp::Add,
                    ptr: v_sel,
                    val: 2,
                    ordering: 2,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let err_na = lower_kernel(&m_na, "atomic_non_atomic_arm", &CompileOptions::default())
        .expect_err("atomic RMW on Multi([Storage(atomic), Local]) must fail closed");
    assert!(
        err_na.to_string().contains("non-atomic multi-origin pointer"),
        "expected non-atomic multi-origin error, got: {err_na}"
    );

    // 3. Vertex shader store through select(c, vs_ro_storage, local_alloca) must fail closed.
    let mut m_vs = empty_air_module();
    let ty_i1 = push_ty(&mut m_vs, AirType::Int(1));
    let ty_i32 = push_ty(&mut m_vs, AirType::Int(32));
    let ty_f32 = push_ty(&mut m_vs, AirType::Float);
    let ty_f4 = push_ty(&mut m_vs, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_ptr_g = push_ty(&mut m_vs, AirType::Pointer { pointee: Some(ty_f32), addr_space: 1 });
    let ty_ptr_l = push_ty(&mut m_vs, AirType::Pointer { pointee: Some(ty_f32), addr_space: 0 });
    let ty_fn = push_ty(
        &mut m_vs,
        AirType::Function {
            ret: ty_f4,
            params: vec![ty_ptr_g, ty_i32],
            vararg: false,
        },
    );
    m_vs.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(1.0)) },
        AirValue { ty: ty_f4, kind: AirValueKind::Const(AirConst::Null) },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_vid = add_md(AirMd::String("air.vertex_id".to_string()));
    let m_pos = add_md(AirMd::String("air.position".to_string()));
    let o0 = add_md(AirMd::Node(vec![Some(m_pos)]));
    let outs = add_md(AirMd::Node(vec![Some(o0)]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_vid)]));
    let args = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs), Some(args)]));
    m_vs.metadata = md;
    m_vs.named_metadata.insert("air.vertex".to_string(), vec![root]);

    let bvs = m_vs.module_values.len();
    let (a_b0, a_vid) = (bvs, bvs + 1);
    let (v_loc, v_cast, v_c, v_sel) = (bvs + 2, bvs + 3, bvs + 4, bvs + 5);
    m_vs.functions.push(AirFunction {
        name: "vs_ro_plus_local_store".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_f4,
        param_tys: vec![ty_ptr_g, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: bvs,
        local_values: vec![
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_l, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca { result: v_loc, ty: ty_ptr_l, alloc_ty: ty_f32, count: 2 },
                AirInst::Cast {
                    result: v_cast,
                    ty: ty_ptr_g,
                    op: CastOp::AddrSpaceCast,
                    operand: v_loc,
                },
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_vid, rhs: 1 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_g,
                    cond: v_c,
                    true_val: a_b0,
                    false_val: v_cast,
                },
                AirInst::Store { ptr: v_sel, val: 3, align: 4 },
                AirInst::Ret { val: Some(4) },
            ],
        }],
    });
    let err_vs = lower_shader(
        &m_vs,
        "vs_ro_plus_local_store",
        Some(ShaderStageKind::Vertex),
        &CompileOptions::default(),
    )
    .expect_err("storing to Multi([Storage(read_only), Local]) must fail closed instead of dropping writes");
    assert!(
        err_vs.to_string().contains("read-only"),
        "expected read-only multi-origin store error, got: {err_vs}"
    );

    // 4. Selecting between a storage buffer and a function_constant global must fail closed.
    let mut m_fc = empty_air_module();
    let ty_void = push_ty(&mut m_fc, AirType::Void);
    let ty_i1 = push_ty(&mut m_fc, AirType::Int(1));
    let ty_i32 = push_ty(&mut m_fc, AirType::Int(32));
    let ty_ptr_g = push_ty(&mut m_fc, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_ptr_c = push_ty(&mut m_fc, AirType::Pointer { pointee: Some(ty_i32), addr_space: 2 });
    let ty_fn = push_ty(
        &mut m_fc,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_g, ty_i32],
            vararg: false,
        },
    );
    m_fc.globals.push(air2_core::air_ir::AirGlobal {
        name: "fc0".to_string(),
        value_id: 1,
        value_ty: ty_i32,
        ptr_ty: ty_ptr_c,
        addr_space: 2,
        is_const: true,
        section: String::new(),
        init_val: None,
        strtab_range: None,
    });
    m_fc.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ptr_c, kind: AirValueKind::Global(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
    ];
    attach_compute_kernel_md(&mut m_fc, ty_fn, 0, ty_i32, &[(0, 0, true)], Some(1));
    let m_fc_gv = m_fc.metadata.len();
    m_fc.metadata.push(AirMd::Value { ty: ty_ptr_c, val: 1 });
    let m_fc_key = m_fc.metadata.len();
    m_fc.metadata
        .push(AirMd::String("air.location_index".to_string()));
    let m_fc_idx = m_fc.metadata.len();
    m_fc.metadata.push(AirMd::Value { ty: ty_i32, val: 2 });
    let m_fc_node = m_fc.metadata.len();
    m_fc.metadata
        .push(AirMd::Node(vec![Some(m_fc_gv), Some(m_fc_key), Some(m_fc_idx)]));
    m_fc.named_metadata
        .insert("air.function_constants".to_string(), vec![m_fc_node]);
    let bfc = m_fc.module_values.len();
    let (a_b0, a_gid) = (bfc, bfc + 1);
    let (v_cast, v_c, v_sel, v_val) = (bfc + 2, bfc + 3, bfc + 4, bfc + 5);
    m_fc.functions.push(AirFunction {
        name: "select_buf_and_fc".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_g, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: bfc,
        local_values: vec![
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_g, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Cast {
                    result: v_cast,
                    ty: ty_ptr_g,
                    op: CastOp::AddrSpaceCast,
                    operand: 1,
                },
                AirInst::Cmp { result: v_c, ty: ty_i1, pred: CmpPred::INe, lhs: a_gid, rhs: 2 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr_g,
                    cond: v_c,
                    true_val: a_b0,
                    false_val: v_cast,
                },
                AirInst::Load { result: v_val, ty: ty_i32, ptr: v_sel, align: 4 },
                AirInst::Store { ptr: a_b0, val: v_val, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let err_fc = lower_kernel(&m_fc, "select_buf_and_fc", &CompileOptions::default())
        .expect_err("selecting between storage buffer and function_constant global must fail closed");
    assert!(
        err_fc.to_string().contains("non-addressable pointer origin"),
        "expected non-addressable pointer origin error for FuncConst, got: {err_fc}"
    );
}

#[test]
fn struct_alloca_field_pointer_provenance_through_inlined_helper_and_local_ptr_array() {
    // Models packing storage buffer arguments into a local pointer array, casting to
    // addrspace(8), storing into field 0 of a heterogeneous local struct alloca (alongside
    // null pointers, non-overlapping i64/i32 fields, and a constant-buffer pointer), passing
    // the struct pointer to inlined helpers that spill/reload the struct pointer through a
    // second alloca, and loading distinct element pointers from the local pointer array.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_dev_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_ptr_const_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 2,
        },
    );
    let ty_ptr_generic_p1 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_dev_f32),
            addr_space: 8,
        },
    );
    let ty_arr_ptrs = push_ty(
        &mut m,
        AirType::Array {
            elem: ty_ptr_dev_f32,
            len: 4,
        },
    );
    let ty_ptr_local_arr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_arr_ptrs),
            addr_space: 0,
        },
    );
    let ty_ptr_local_p1 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_dev_f32),
            addr_space: 0,
        },
    );
    let ty_array_ref = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("array_ref".to_string()),
            fields: vec![ty_ptr_generic_p1, ty_i64],
            packed: false,
        },
    );
    let ty_inout = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("kernel_inout".to_string()),
            fields: vec![ty_array_ref, ty_array_ref],
            packed: false,
        },
    );
    let ty_ctx = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("kernel_ctx".to_string()),
            fields: vec![ty_inout, ty_ptr_const_i32, ty_i32],
            packed: false,
        },
    );
    let ty_ptr_local_ctx = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ctx),
            addr_space: 0,
        },
    );
    let ty_ptr_local_inout = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_inout),
            addr_space: 0,
        },
    );
    let ty_ptr_local_ptr_inout = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_local_inout),
            addr_space: 0,
        },
    );
    let ty_ptr_local_p8 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_generic_p1),
            addr_space: 0,
        },
    );
    let ty_ptr_local_i64 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i64),
            addr_space: 0,
        },
    );
    let ty_ptr_local_p2 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_const_i32),
            addr_space: 0,
        },
    );
    let ty_ptr_local_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 0,
        },
    );

    let ty_fn_entry = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![
                ty_ptr_dev_f32,
                ty_ptr_dev_f32,
                ty_ptr_dev_f32,
                ty_ptr_dev_f32,
                ty_ptr_const_i32,
                ty_i32,
            ],
            vararg: false,
        },
    );
    let ty_fn_read = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f32,
            params: vec![ty_ptr_local_inout, ty_ptr_const_i32, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_write = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_local_inout, ty_i32, ty_f32],
            vararg: false,
        },
    );
    let ty_fn_lifetime = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_local_ctx],
            vararg: false,
        },
    );

    // Module values:
    // 0: fn entry
    // 1: fn read_helper
    // 2: fn write_helper
    // 3: fn llvm.lifetime.start.p0
    // 4: fn llvm.lifetime.end.p0
    // 5..=8: i32 0, 1, 2, 3
    // 9..=13: i64 0, 1, 2, 3, 4
    // 14: null ptr addrspace(8)
    // 15: i32 4
    m.module_values = vec![
        AirValue { ty: ty_fn_entry, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_read, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_fn_write, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_fn_lifetime, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_fn_lifetime, kind: AirValueKind::Function(4) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
    ];
    let (c_i32_0, c_i32_1, c_i32_2, c_i32_3, c_i32_4) = (5, 6, 7, 8, 15);
    let (c_i64_0, c_i64_1, c_i64_2, c_i64_3, c_i64_4) = (9, 10, 11, 12, 13);
    let c_null_p8 = 14;

    attach_compute_kernel_md(
        &mut m,
        ty_fn_entry,
        0,
        ty_i32,
        &[
            (0, 0, true),
            (1, 1, true),
            (2, 2, true),
            (3, 3, true),
            (4, 4, false),
        ],
        Some(5),
    );

    let b = m.module_values.len();
    let (a0, a1, a2, a3, a_params, a_gid) = (b, b + 1, b + 2, b + 3, b + 4, b + 5);
    let (
        v_arr,
        v_arr0,
        v_arr1,
        v_arr2,
        v_arr3,
        v_arr_bc,
        v_arr_p8,
        v_ctx,
        v_f0_ptr,
        v_f0_len,
        v_f1_ptr,
        v_f1_len,
        v_f2_params,
        v_f3_cnt,
        v_inout_ptr,
        v_ld_params,
        v_sum,
    ) = (
        b + 6,
        b + 7,
        b + 8,
        b + 9,
        b + 10,
        b + 11,
        b + 12,
        b + 13,
        b + 14,
        b + 15,
        b + 16,
        b + 17,
        b + 18,
        b + 19,
        b + 20,
        b + 21,
        b + 22,
    );
    m.functions.push(AirFunction {
        name: "struct_alloca_ptr_array_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn_entry,
        ret_ty: ty_void,
        param_tys: vec![
            ty_ptr_dev_f32,
            ty_ptr_dev_f32,
            ty_ptr_dev_f32,
            ty_ptr_dev_f32,
            ty_ptr_const_i32,
            ty_i32,
        ],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b,
        local_values: vec![
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_ptr_const_i32, kind: AirValueKind::Arg(4) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(5) },
            AirValue { ty: ty_ptr_local_arr, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_ctx, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_i64, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p2, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_inout, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_const_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca {
                    result: v_arr,
                    ty: ty_ptr_local_arr,
                    alloc_ty: ty_arr_ptrs,
                    count: c_i32_1,
                },
                AirInst::Gep {
                    result: v_arr0,
                    ty: ty_ptr_local_p1,
                    source_elem_ty: Some(ty_arr_ptrs),
                    base: v_arr,
                    indices: vec![c_i32_0, c_i32_0],
                },
                AirInst::Store { ptr: v_arr0, val: a0, align: 8 },
                AirInst::Gep {
                    result: v_arr1,
                    ty: ty_ptr_local_p1,
                    source_elem_ty: Some(ty_arr_ptrs),
                    base: v_arr,
                    indices: vec![c_i32_0, c_i32_1],
                },
                AirInst::Store { ptr: v_arr1, val: a1, align: 8 },
                AirInst::Gep {
                    result: v_arr2,
                    ty: ty_ptr_local_p1,
                    source_elem_ty: Some(ty_arr_ptrs),
                    base: v_arr,
                    indices: vec![c_i32_0, c_i32_2],
                },
                AirInst::Store { ptr: v_arr2, val: a2, align: 8 },
                AirInst::Gep {
                    result: v_arr3,
                    ty: ty_ptr_local_p1,
                    source_elem_ty: Some(ty_arr_ptrs),
                    base: v_arr,
                    indices: vec![c_i32_0, c_i32_3],
                },
                AirInst::Store { ptr: v_arr3, val: a3, align: 8 },
                AirInst::Cast {
                    result: v_arr_bc,
                    ty: ty_ptr_local_p1,
                    op: CastOp::BitCast,
                    operand: v_arr,
                },
                AirInst::Cast {
                    result: v_arr_p8,
                    ty: ty_ptr_generic_p1,
                    op: CastOp::AddrSpaceCast,
                    operand: v_arr_bc,
                },
                AirInst::Alloca {
                    result: v_ctx,
                    ty: ty_ptr_local_ctx,
                    alloc_ty: ty_ctx,
                    count: c_i32_1,
                },
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 3,
                    args: vec![v_ctx],
                },
                AirInst::Gep {
                    result: v_f0_ptr,
                    ty: ty_ptr_local_p8,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_0, c_i32_0, c_i32_0],
                },
                AirInst::Store { ptr: v_f0_ptr, val: v_arr_p8, align: 8 },
                AirInst::Gep {
                    result: v_f0_len,
                    ty: ty_ptr_local_i64,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_0, c_i32_0, c_i32_1],
                },
                AirInst::Store { ptr: v_f0_len, val: c_i64_4, align: 8 },
                AirInst::Gep {
                    result: v_f1_ptr,
                    ty: ty_ptr_local_p8,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_0, c_i32_1, c_i32_0],
                },
                AirInst::Store { ptr: v_f1_ptr, val: c_null_p8, align: 8 },
                AirInst::Gep {
                    result: v_f1_len,
                    ty: ty_ptr_local_i64,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_0, c_i32_1, c_i32_1],
                },
                AirInst::Store { ptr: v_f1_len, val: c_i64_0, align: 8 },
                AirInst::Gep {
                    result: v_f2_params,
                    ty: ty_ptr_local_p2,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_1],
                },
                AirInst::Store { ptr: v_f2_params, val: a_params, align: 8 },
                AirInst::Gep {
                    result: v_f3_cnt,
                    ty: ty_ptr_local_i32,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_2],
                },
                AirInst::Store { ptr: v_f3_cnt, val: c_i32_4, align: 4 },
                AirInst::Gep {
                    result: v_inout_ptr,
                    ty: ty_ptr_local_inout,
                    source_elem_ty: Some(ty_ctx),
                    base: v_ctx,
                    indices: vec![c_i64_0, c_i32_0],
                },
                AirInst::Load {
                    result: v_ld_params,
                    ty: ty_ptr_const_i32,
                    ptr: v_f2_params,
                    align: 8,
                },
                AirInst::Call {
                    result: Some(v_sum),
                    ty: ty_f32,
                    callee: 1,
                    args: vec![v_inout_ptr, v_ld_params, a_gid],
                },
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 2,
                    args: vec![v_inout_ptr, a_gid, v_sum],
                },
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 4,
                    args: vec![v_ctx],
                },
                AirInst::Ret { val: None },
            ],
        }],
    });

    // Helper 1: spills `%inout` into a local pointer alloca, reloads it to read element 0,
    // and also loads elements 1 and 2 via GEPs on the loaded addrspace(8) pointer.
    let (h_inout, h_params, h_idx) = (b, b + 1, b + 2);
    let (
        h_spill,
        h_gep_arr0,
        h_arr_ptr_a,
        h_stride,
        h_off,
        h_p_slot2,
        h_buf2,
        h_el2,
        h_val2,
        h_spill_bc,
        h_reloaded_inout,
        h_arr_ptr_b,
        h_buf0,
        h_el0,
        h_val0,
        h_p_slot1,
        h_buf1,
        h_el1,
        h_val1,
        h_add01,
        h_add_all,
    ) = (
        b + 3,
        b + 4,
        b + 5,
        b + 6,
        b + 7,
        b + 8,
        b + 9,
        b + 10,
        b + 11,
        b + 12,
        b + 13,
        b + 14,
        b + 15,
        b + 16,
        b + 17,
        b + 18,
        b + 19,
        b + 20,
        b + 21,
        b + 22,
        b + 23,
    );
    m.functions.push(AirFunction {
        name: "read_sum_helper".to_string(),
        value_id: 1,
        func_ty: ty_fn_read,
        ret_ty: ty_f32,
        param_tys: vec![ty_ptr_local_inout, ty_ptr_const_i32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b,
        local_values: vec![
            AirValue { ty: ty_ptr_local_inout, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_const_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_local_ptr_inout, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_ptr_inout, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_inout, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Alloca {
                    result: h_spill,
                    ty: ty_ptr_local_ptr_inout,
                    alloc_ty: ty_ptr_local_inout,
                    count: c_i32_1,
                },
                AirInst::Store { ptr: h_spill, val: h_inout, align: 8 },
                AirInst::Gep {
                    result: h_gep_arr0,
                    ty: ty_ptr_local_p8,
                    source_elem_ty: Some(ty_inout),
                    base: h_inout,
                    indices: vec![c_i64_0, c_i32_0, c_i32_0],
                },
                AirInst::Load {
                    result: h_arr_ptr_a,
                    ty: ty_ptr_generic_p1,
                    ptr: h_gep_arr0,
                    align: 8,
                },
                AirInst::Load {
                    result: h_stride,
                    ty: ty_i32,
                    ptr: h_params,
                    align: 4,
                },
                AirInst::BinOp {
                    result: h_off,
                    ty: ty_i32,
                    op: BinOp::Mul,
                    lhs: h_stride,
                    rhs: h_idx,
                },
                AirInst::Gep {
                    result: h_p_slot2,
                    ty: ty_ptr_generic_p1,
                    source_elem_ty: Some(ty_ptr_dev_f32),
                    base: h_arr_ptr_a,
                    indices: vec![c_i64_2],
                },
                AirInst::Load {
                    result: h_buf2,
                    ty: ty_ptr_dev_f32,
                    ptr: h_p_slot2,
                    align: 8,
                },
                AirInst::Gep {
                    result: h_el2,
                    ty: ty_ptr_dev_f32,
                    source_elem_ty: Some(ty_f32),
                    base: h_buf2,
                    indices: vec![h_off],
                },
                AirInst::Load { result: h_val2, ty: ty_f32, ptr: h_el2, align: 4 },
                // Reload the struct pointer through the secondary pointer alloca and load slot 0.
                AirInst::Cast {
                    result: h_spill_bc,
                    ty: ty_ptr_local_ptr_inout,
                    op: CastOp::BitCast,
                    operand: h_spill,
                },
                AirInst::Load {
                    result: h_reloaded_inout,
                    ty: ty_ptr_local_inout,
                    ptr: h_spill_bc,
                    align: 8,
                },
                AirInst::Load {
                    result: h_arr_ptr_b,
                    ty: ty_ptr_generic_p1,
                    ptr: h_reloaded_inout,
                    align: 8,
                },
                AirInst::Load {
                    result: h_buf0,
                    ty: ty_ptr_dev_f32,
                    ptr: h_arr_ptr_b,
                    align: 8,
                },
                AirInst::Gep {
                    result: h_el0,
                    ty: ty_ptr_dev_f32,
                    source_elem_ty: Some(ty_f32),
                    base: h_buf0,
                    indices: vec![h_off],
                },
                AirInst::Load { result: h_val0, ty: ty_f32, ptr: h_el0, align: 4 },
                // Load slot 1 through the original loaded addrspace(8) pointer.
                AirInst::Gep {
                    result: h_p_slot1,
                    ty: ty_ptr_generic_p1,
                    source_elem_ty: Some(ty_ptr_dev_f32),
                    base: h_arr_ptr_a,
                    indices: vec![c_i64_1],
                },
                AirInst::Load {
                    result: h_buf1,
                    ty: ty_ptr_dev_f32,
                    ptr: h_p_slot1,
                    align: 8,
                },
                AirInst::Gep {
                    result: h_el1,
                    ty: ty_ptr_dev_f32,
                    source_elem_ty: Some(ty_f32),
                    base: h_buf1,
                    indices: vec![h_off],
                },
                AirInst::Load { result: h_val1, ty: ty_f32, ptr: h_el1, align: 4 },
                AirInst::BinOp {
                    result: h_add01,
                    ty: ty_f32,
                    op: BinOp::FAdd,
                    lhs: h_val0,
                    rhs: h_val1,
                },
                AirInst::BinOp {
                    result: h_add_all,
                    ty: ty_f32,
                    op: BinOp::FAdd,
                    lhs: h_val2,
                    rhs: h_add01,
                },
                AirInst::Ret { val: Some(h_add_all) },
            ],
        }],
    });

    // Helper 2: loads element 3 from `%inout` and writes the output value.
    let (w_inout, w_idx, w_val) = (b, b + 1, b + 2);
    let (w_gep_arr0, w_arr_ptr, w_p_slot3, w_buf3, w_el3) = (b + 3, b + 4, b + 5, b + 6, b + 7);
    m.functions.push(AirFunction {
        name: "write_out_helper".to_string(),
        value_id: 2,
        func_ty: ty_fn_write,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_local_inout, ty_i32, ty_f32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b,
        local_values: vec![
            AirValue { ty: ty_ptr_local_inout, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_f32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_generic_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: w_gep_arr0,
                    ty: ty_ptr_local_p8,
                    source_elem_ty: Some(ty_inout),
                    base: w_inout,
                    indices: vec![c_i64_0, c_i32_0, c_i32_0],
                },
                AirInst::Load {
                    result: w_arr_ptr,
                    ty: ty_ptr_generic_p1,
                    ptr: w_gep_arr0,
                    align: 8,
                },
                AirInst::Gep {
                    result: w_p_slot3,
                    ty: ty_ptr_generic_p1,
                    source_elem_ty: Some(ty_ptr_dev_f32),
                    base: w_arr_ptr,
                    indices: vec![c_i64_3],
                },
                AirInst::Load {
                    result: w_buf3,
                    ty: ty_ptr_dev_f32,
                    ptr: w_p_slot3,
                    align: 8,
                },
                AirInst::Gep {
                    result: w_el3,
                    ty: ty_ptr_dev_f32,
                    source_elem_ty: Some(ty_f32),
                    base: w_buf3,
                    indices: vec![w_idx],
                },
                AirInst::Store { ptr: w_el3, val: w_val, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });

    // Lifetime intrinsic declarations.
    for (idx, lname) in [(3usize, "llvm.lifetime.start.p0"), (4usize, "llvm.lifetime.end.p0")] {
        m.functions.push(AirFunction {
            name: lname.to_string(),
            value_id: idx,
            func_ty: ty_fn_lifetime,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_local_ctx],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: b,
            local_values: vec![],
            blocks: vec![],
        });
    }

    let lowered = lower_kernel(&m, "struct_alloca_ptr_array_kernel", &CompileOptions::default())
        .expect("field-sensitive struct-alloca pointer provenance must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    for buf in ["buf_0_[", "buf_1_[", "buf_2_[", "buf_3_[", "buf_4_["] {
        assert!(
            wgsl.contains(buf),
            "lowered WGSL must directly reference {buf}:\n{wgsl}"
        );
    }
    assert!(
        !wgsl.contains("switch"),
        "constant-offset local pointer array should resolve without multi-origin switch dispatch:\n{wgsl}"
    );
    for base in [1000u32, 65536u32] {
        let spv = crate::to_spirv_with_local_size_id(&lowered, base)
            .expect("LocalSizeId SPIR-V emission must succeed");
        assert!(!spv.is_empty());
    }
}

#[test]
fn local_alloca_pointer_offset_clobber_and_conflict_stay_dynamic() {
    // Verify soundness: when a pointer slot receives two distinct constant offsets OR an
    // overlapping non-pointer write, the reloaded pointer must read its runtime offset from
    // the local variable rather than folding to a stale constant offset.
    let build_and_check = |clobber_with_i32: bool| {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i1 = push_ty(&mut m, AirType::Int(1));
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_f32 = push_ty(&mut m, AirType::Float);
        let ty_ptr_f32 = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_f32),
                addr_space: 1,
            },
        );
        let ty_ptr_local_p1 = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_ptr_f32),
                addr_space: 0,
            },
        );
        let ty_ptr_local_i32 = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_i32),
                addr_space: 0,
            },
        );
        let ty_fn = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        ];
        attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &[(0, 0, false), (1, 1, true)], Some(2));
        let b = m.module_values.len();
        let (a_in, a_out, a_gid) = (b, b + 1, b + 2);
        let (v_slot, v_p1, v_cond, v_bc, v_dyn_bytes, v_loaded, v_val) =
            (b + 3, b + 4, b + 5, b + 6, b + 7, b + 8, b + 9);

        let blocks = if clobber_with_i32 {
            vec![AirBasicBlock {
                insts: vec![
                    AirInst::Alloca {
                        result: v_slot,
                        ty: ty_ptr_local_p1,
                        alloc_ty: ty_ptr_f32,
                        count: 2,
                    },
                    AirInst::Store { ptr: v_slot, val: a_in, align: 8 },
                    AirInst::Cast {
                        result: v_bc,
                        ty: ty_ptr_local_i32,
                        op: CastOp::BitCast,
                        operand: v_slot,
                    },
                    AirInst::BinOp {
                        result: v_dyn_bytes,
                        ty: ty_i32,
                        op: BinOp::Mul,
                        lhs: a_gid,
                        rhs: 3,
                    },
                    AirInst::Store { ptr: v_bc, val: v_dyn_bytes, align: 4 },
                    AirInst::Load {
                        result: v_loaded,
                        ty: ty_ptr_f32,
                        ptr: v_slot,
                        align: 8,
                    },
                    AirInst::Load { result: v_val, ty: ty_f32, ptr: v_loaded, align: 4 },
                    AirInst::Store { ptr: a_out, val: v_val, align: 4 },
                    AirInst::Ret { val: None },
                ],
            }]
        } else {
            vec![
                AirBasicBlock {
                    insts: vec![
                        AirInst::Alloca {
                            result: v_slot,
                            ty: ty_ptr_local_p1,
                            alloc_ty: ty_ptr_f32,
                            count: 2,
                        },
                        AirInst::Cmp {
                            result: v_cond,
                            ty: ty_i1,
                            pred: CmpPred::INe,
                            lhs: a_gid,
                            rhs: 1,
                        },
                        AirInst::CondBr {
                            cond: v_cond,
                            true_dest: 1,
                            false_dest: 2,
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store { ptr: v_slot, val: a_in, align: 8 },
                        AirInst::Br { dest: 3 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Gep {
                            result: v_p1,
                            ty: ty_ptr_f32,
                            source_elem_ty: Some(ty_f32),
                            base: a_in,
                            indices: vec![2],
                        },
                        AirInst::Store { ptr: v_slot, val: v_p1, align: 8 },
                        AirInst::Br { dest: 3 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Load {
                            result: v_loaded,
                            ty: ty_ptr_f32,
                            ptr: v_slot,
                            align: 8,
                        },
                        AirInst::Load { result: v_val, ty: ty_f32, ptr: v_loaded, align: 4 },
                        AirInst::Store { ptr: a_out, val: v_val, align: 4 },
                        AirInst::Ret { val: None },
                    ],
                },
            ]
        };

        m.functions.push(AirFunction {
            name: "slot_dynamic_fallback".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: b,
            local_values: vec![
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i1, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_local_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
                AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            ],
            blocks,
        });

        let lowered = lower_kernel(&m, "slot_dynamic_fallback", &CompileOptions::default())
            .expect("conflicting/clobbered pointer slot must still lower soundly");
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Compute,
            &lowered.entry_point,
        );
        assert!(
            wgsl.contains("= alloca_"),
            "clobbered/conflicting pointer slot must reload its runtime offset from alloca:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("buf_0_[0]"),
            "clobbered/conflicting pointer slot must not fold load to constant index 0:\n{wgsl}"
        );
    };

    build_and_check(false);
    build_and_check(true);
}

#[test]
fn pointer_phi_preserves_constant_offset_into_heterogeneous_struct_alloca() {
    // A pointer PHI merging two identical constant-offset-0 pointers to a heterogeneous
    // struct alloca (slot 0 = &local_ptr_array, slot 8 = null) must preserve constant offset 0
    // so loading the nested pointer does not degrade the struct alloca to Multi.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_ptr_p8 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_f32),
            addr_space: 8,
        },
    );
    let ty_arr = push_ty(
        &mut m,
        AirType::Array {
            elem: ty_ptr_f32,
            len: 2,
        },
    );
    let ty_ptr_local_arr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_arr),
            addr_space: 0,
        },
    );
    let ty_ptr_local_p1 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_f32),
            addr_space: 0,
        },
    );
    let ty_pair = push_ty(
        &mut m,
        AirType::Struct {
            name: Some("ptr_pair".to_string()),
            fields: vec![ty_ptr_p8, ty_ptr_p8],
            packed: false,
        },
    );
    let ty_ptr_local_pair = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_pair),
            addr_space: 0,
        },
    );
    let ty_ptr_local_p8 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_ptr_p8),
            addr_space: 0,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_ptr_p8, kind: AirValueKind::Const(AirConst::Null) },
    ];
    attach_compute_kernel_md(&mut m, ty_fn, 0, ty_i32, &[(0, 0, false), (1, 1, true)], Some(2));
    let b = m.module_values.len();
    let (a_in, a_out, a_gid) = (b, b + 1, b + 2);
    let (
        v_arr,
        v_arr0,
        v_arr1,
        v_arr_bc,
        v_arr_p8,
        v_pair,
        v_f0,
        v_f1,
        v_cond,
        v_b1_ptr,
        v_b2_ptr,
        v_phi,
        v_ld_arr,
        v_ld_el0,
        v_ld_el1_gep,
        v_ld_el1,
        v_in_ptr,
        v_out_ptr,
        v_val,
    ) = (
        b + 3,
        b + 4,
        b + 5,
        b + 6,
        b + 7,
        b + 8,
        b + 9,
        b + 10,
        b + 11,
        b + 12,
        b + 13,
        b + 14,
        b + 15,
        b + 16,
        b + 17,
        b + 18,
        b + 19,
        b + 20,
        b + 21,
    );
    m.functions.push(AirFunction {
        name: "phi_const_offset_struct_alloca".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f32, ty_ptr_f32, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: b,
        local_values: vec![
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_local_arr, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_pair, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_local_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_p8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Alloca {
                        result: v_arr,
                        ty: ty_ptr_local_arr,
                        alloc_ty: ty_arr,
                        count: 2,
                    },
                    AirInst::Gep {
                        result: v_arr0,
                        ty: ty_ptr_local_p1,
                        source_elem_ty: Some(ty_arr),
                        base: v_arr,
                        indices: vec![1, 1],
                    },
                    AirInst::Store { ptr: v_arr0, val: a_in, align: 8 },
                    AirInst::Gep {
                        result: v_arr1,
                        ty: ty_ptr_local_p1,
                        source_elem_ty: Some(ty_arr),
                        base: v_arr,
                        indices: vec![1, 2],
                    },
                    AirInst::Store { ptr: v_arr1, val: a_out, align: 8 },
                    AirInst::Cast {
                        result: v_arr_bc,
                        ty: ty_ptr_local_p1,
                        op: CastOp::BitCast,
                        operand: v_arr,
                    },
                    AirInst::Cast {
                        result: v_arr_p8,
                        ty: ty_ptr_p8,
                        op: CastOp::AddrSpaceCast,
                        operand: v_arr_bc,
                    },
                    AirInst::Alloca {
                        result: v_pair,
                        ty: ty_ptr_local_pair,
                        alloc_ty: ty_pair,
                        count: 2,
                    },
                    AirInst::Gep {
                        result: v_f0,
                        ty: ty_ptr_local_p8,
                        source_elem_ty: Some(ty_pair),
                        base: v_pair,
                        indices: vec![1, 1],
                    },
                    AirInst::Store { ptr: v_f0, val: v_arr_p8, align: 8 },
                    AirInst::Gep {
                        result: v_f1,
                        ty: ty_ptr_local_p8,
                        source_elem_ty: Some(ty_pair),
                        base: v_pair,
                        indices: vec![1, 2],
                    },
                    AirInst::Store { ptr: v_f1, val: 3, align: 8 },
                    AirInst::Cmp {
                        result: v_cond,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: a_gid,
                        rhs: 1,
                    },
                    AirInst::CondBr {
                        cond: v_cond,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Cast {
                        result: v_b1_ptr,
                        ty: ty_ptr_local_p8,
                        op: CastOp::BitCast,
                        operand: v_pair,
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Cast {
                        result: v_b2_ptr,
                        ty: ty_ptr_local_p8,
                        op: CastOp::BitCast,
                        operand: v_f0,
                    },
                    AirInst::Br { dest: 3 },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::Phi {
                        result: v_phi,
                        ty: ty_ptr_local_p8,
                        incoming: vec![(v_b1_ptr, 1), (v_b2_ptr, 2)],
                    },
                    AirInst::Load {
                        result: v_ld_arr,
                        ty: ty_ptr_p8,
                        ptr: v_phi,
                        align: 8,
                    },
                    AirInst::Load {
                        result: v_ld_el0,
                        ty: ty_ptr_f32,
                        ptr: v_ld_arr,
                        align: 8,
                    },
                    AirInst::Gep {
                        result: v_ld_el1_gep,
                        ty: ty_ptr_p8,
                        source_elem_ty: Some(ty_ptr_f32),
                        base: v_ld_arr,
                        indices: vec![2],
                    },
                    AirInst::Load {
                        result: v_ld_el1,
                        ty: ty_ptr_f32,
                        ptr: v_ld_el1_gep,
                        align: 8,
                    },
                    AirInst::Gep {
                        result: v_in_ptr,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: v_ld_el0,
                        indices: vec![a_gid],
                    },
                    AirInst::Gep {
                        result: v_out_ptr,
                        ty: ty_ptr_f32,
                        source_elem_ty: Some(ty_f32),
                        base: v_ld_el1,
                        indices: vec![a_gid],
                    },
                    AirInst::Load { result: v_val, ty: ty_f32, ptr: v_in_ptr, align: 4 },
                    AirInst::Store { ptr: v_out_ptr, val: v_val, align: 4 },
                    AirInst::Ret { val: None },
                ],
            },
        ],
    });

    let lowered = lower_kernel(&m, "phi_const_offset_struct_alloca", &CompileOptions::default())
        .expect("PHI with uniform constant offset into struct alloca must preserve slot provenance");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("buf_0_[") && wgsl.contains("buf_1_["),
        "WGSL must directly access buf_0_ and buf_1_:\n{wgsl}"
    );
}

#[allow(clippy::too_many_arguments)]
fn build_integer_texture_sample_module(
    kernel_name: &str,
    tex_type_name: &str,
    intrinsic_name: &str,
    is_cube: bool,
    constexpr_sampler_word: Option<u64>,
    texel_offset: [i32; 2],
    explicit_lod: Option<f32>,
) -> AirModule {
    let mut m = empty_air_module();
    // Types:
    // 0: void
    // 1: i32
    // 2: i8
    // 3: i1
    // 4: f32
    // 5: <2 x f32>
    // 6: <3 x f32>
    // 7: <4 x i32>
    // 8: <2 x i32>
    // 9: ptr addrspace(1) (texture / buffer)
    // 10: ptr addrspace(2) (sampler)
    // 11: { <4 x i32>, i8 }
    // 12: [2 x i64]
    // 13: i64
    // 14: kernel fn type
    // 15: intrinsic fn type
    let coord_ty = if is_cube { 6 } else { 5 };
    let kernel_params = if constexpr_sampler_word.is_some() {
        vec![9, 9, 1]
    } else {
        vec![9, 10, 9, 1]
    };
    let intr_params = if is_cube {
        vec![9, 10, 6, 3, 4, 4, 1]
    } else {
        vec![9, 10, 5, 3, 8, 3, 4, 4, 1]
    };
    m.types = vec![
        AirType::Void,                                                                    // 0
        AirType::Int(32),                                                                 // 1
        AirType::Int(8),                                                                  // 2
        AirType::Int(1),                                                                  // 3
        AirType::Float,                                                                   // 4
        AirType::Vector { elem: 4, len: 2 },                                              // 5
        AirType::Vector { elem: 4, len: 3 },                                              // 6
        AirType::Vector { elem: 1, len: 4 },                                              // 7
        AirType::Vector { elem: 1, len: 2 },                                              // 8
        AirType::Pointer { pointee: None, addr_space: 1 },                                // 9
        AirType::Pointer { pointee: None, addr_space: 2 },                                // 10
        AirType::Struct { name: None, fields: vec![7, 2], packed: false },                // 11
        AirType::Array { elem: 13, len: 2 },                                              // 12
        AirType::Int(64),                                                                 // 13
        AirType::Function { ret: 0, params: kernel_params.clone(), vararg: false },       // 14
        AirType::Function { ret: 11, params: intr_params.clone(), vararg: false },        // 15
    ];

    // Module values:
    // 0: kernel fn
    // 1: intrinsic fn
    // 2: i32 0
    // 3: i32 1
    // 4: i32 2
    // 5: i32 3
    // 6: i1 true
    // 7: i1 false
    // 8: f32 0.0
    // 9: f32 lod
    // 10: <2 x i32> offset
    // 11: <2 x f32> / <3 x f32> coord
    // 12: [2 x i64] sampler init (if constexpr)
    // 13: global @__air_sampler_state (if constexpr)
    m.module_values = vec![
        AirValue { ty: 14, kind: AirValueKind::Function(0) },
        AirValue { ty: 15, kind: AirValueKind::Function(1) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: 1, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: 3, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: 4, kind: AirValueKind::Const(AirConst::Float32(0.0)) },
        AirValue {
            ty: 4,
            kind: AirValueKind::Const(AirConst::Float32(explicit_lod.unwrap_or(0.0))),
        },
        AirValue {
            ty: 8,
            kind: AirValueKind::Const(AirConst::Data(vec![
                texel_offset[0] as u32 as u64,
                texel_offset[1] as u32 as u64,
            ])),
        },
        if is_cube {
            AirValue {
                ty: 6,
                kind: AirValueKind::Const(AirConst::Data(vec![
                    0.25_f32.to_bits() as u64,
                    0.5_f32.to_bits() as u64,
                    0.75_f32.to_bits() as u64,
                ])),
            }
        } else {
            AirValue {
                ty: 5,
                kind: AirValueKind::Const(AirConst::Data(vec![
                    0.25_f32.to_bits() as u64,
                    0.75_f32.to_bits() as u64,
                ])),
            }
        },
    ];

    let mut sampler_global_vid: Option<ValueId> = None;
    if let Some(word0) = constexpr_sampler_word {
        let init_vid = m.module_values.len();
        m.module_values.push(AirValue {
            ty: 12,
            kind: AirValueKind::Const(AirConst::Data(vec![word0, 0])),
        });
        let gv_vid = m.module_values.len();
        m.module_values.push(AirValue {
            ty: 10,
            kind: AirValueKind::Global(0),
        });
        m.globals.push(air2_core::air_ir::AirGlobal {
            name: "__air_sampler_state".to_string(),
            value_id: gv_vid,
            value_ty: 12,
            ptr_ty: 10,
            addr_space: 2,
            is_const: true,
            section: String::new(),
            init_val: Some(init_vid),
            strtab_range: None,
        });
        sampler_global_vid = Some(gv_vid);
    }

    let base = m.module_values.len();
    let (a_tex, a_samp, a_out, a_gid, locals_start) = if let Some(gv_vid) = sampler_global_vid {
        (base, gv_vid, base + 1, base + 2, base + 3)
    } else {
        (base, base + 1, base + 2, base + 3, base + 4)
    };
    let v_gid_f = locals_start;
    let v_coord = locals_start + 1;
    let v_sample = locals_start + 2;
    let v_vec = locals_start + 3;
    let v_ptr = locals_start + 4;

    let mut locals = vec![
        AirValue { ty: 9, kind: AirValueKind::Arg(0) },
    ];
    if sampler_global_vid.is_none() {
        locals.push(AirValue { ty: 10, kind: AirValueKind::Arg(1) });
        locals.push(AirValue { ty: 9, kind: AirValueKind::Arg(2) });
        locals.push(AirValue { ty: 1, kind: AirValueKind::Arg(3) });
    } else {
        locals.push(AirValue { ty: 9, kind: AirValueKind::Arg(1) });
        locals.push(AirValue { ty: 1, kind: AirValueKind::Arg(2) });
    }
    locals.push(AirValue { ty: 4, kind: AirValueKind::Inst });
    locals.push(AirValue { ty: coord_ty, kind: AirValueKind::Inst });
    locals.push(AirValue { ty: 11, kind: AirValueKind::Inst });
    locals.push(AirValue { ty: 7, kind: AirValueKind::Inst });
    locals.push(AirValue { ty: 9, kind: AirValueKind::Inst });

    let is_lod_vid = if explicit_lod.is_some() { 6 } else { 7 };
    let call_args = if is_cube {
        vec![a_tex, a_samp, v_coord, is_lod_vid, 9, 8, 2]
    } else {
        vec![a_tex, a_samp, v_coord, 6, 10, is_lod_vid, 9, 8, 2]
    };

    let insts = vec![
        AirInst::Cast {
            result: v_gid_f,
            ty: 4,
            op: CastOp::UiToFp,
            operand: a_gid,
        },
        AirInst::InsertElement {
            result: v_coord,
            ty: coord_ty,
            vec: 11,
            elem: v_gid_f,
            index: 2,
        },
        AirInst::Call {
            result: Some(v_sample),
            ty: 11,
            callee: 1,
            args: call_args,
        },
        AirInst::ExtractValue {
            result: v_vec,
            ty: 7,
            agg: v_sample,
            indices: vec![0],
        },
        AirInst::Gep {
            result: v_ptr,
            ty: 9,
            source_elem_ty: Some(7),
            base: a_out,
            indices: vec![a_gid],
        },
        AirInst::Store {
            ptr: v_ptr,
            val: v_vec,
            align: 16,
        },
        AirInst::Ret { val: None },
    ];

    m.functions = vec![
        AirFunction {
            name: kernel_name.to_string(),
            value_id: 0,
            func_ty: 14,
            ret_ty: 0,
            param_tys: kernel_params,
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: locals,
            blocks: vec![AirBasicBlock { insts }],
        },
        AirFunction {
            name: intrinsic_name.to_string(),
            value_id: 1,
            func_ty: 15,
            ret_ty: 11,
            param_tys: intr_params,
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: 14, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: 1, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: 1, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: 1, val: 4 });
    let m_3 = add_md(AirMd::Value { ty: 1, val: 5 });
    let m_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_samp = add_md(AirMd::String("air.sampler".to_string()));
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_sample = add_md(AirMd::String("air.sample".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_atn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_tex_ty = add_md(AirMd::String(tex_type_name.to_string()));
    let m_u4 = add_md(AirMd::String("uint4".to_string()));
    let m_tpg = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let m_u32 = add_md(AirMd::String("uint".to_string()));

    let empty = add_md(AirMd::Node(vec![]));
    let arg0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_tex),
        Some(m_loc),
        Some(m_0),
        Some(m_1),
        Some(m_sample),
        Some(m_atn),
        Some(m_tex_ty),
    ]));
    let args_md = if sampler_global_vid.is_some() {
        let arg1 = add_md(AirMd::Node(vec![
            Some(m_1),
            Some(m_buf),
            Some(m_loc),
            Some(m_0),
            Some(m_1),
            Some(m_rw),
            Some(m_as),
            Some(m_1),
            Some(m_atn),
            Some(m_u4),
        ]));
        let arg2 = add_md(AirMd::Node(vec![
            Some(m_2),
            Some(m_tpg),
            Some(m_atn),
            Some(m_u32),
        ]));
        add_md(AirMd::Node(vec![Some(arg0), Some(arg1), Some(arg2)]))
    } else {
        let arg1 = add_md(AirMd::Node(vec![
            Some(m_1),
            Some(m_samp),
            Some(m_loc),
            Some(m_0),
            Some(m_1),
        ]));
        let arg2 = add_md(AirMd::Node(vec![
            Some(m_2),
            Some(m_buf),
            Some(m_loc),
            Some(m_0),
            Some(m_1),
            Some(m_rw),
            Some(m_as),
            Some(m_1),
            Some(m_atn),
            Some(m_u4),
        ]));
        let arg3 = add_md(AirMd::Node(vec![
            Some(m_3),
            Some(m_tpg),
            Some(m_atn),
            Some(m_u32),
        ]));
        add_md(AirMd::Node(vec![
            Some(arg0),
            Some(arg1),
            Some(arg2),
            Some(arg3),
        ]))
    };
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));

    let mut sampler_state_roots = Vec::new();
    if let Some(gv_vid) = sampler_global_vid {
        let m_ss = add_md(AirMd::String("air.sampler_state".to_string()));
        let m_gv = add_md(AirMd::Value { ty: 10, val: gv_vid });
        let ss_node = add_md(AirMd::Node(vec![Some(m_ss), Some(m_gv)]));
        sampler_state_roots.push(ss_node);
    }

    let _ = coord_ty;
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    if !sampler_state_roots.is_empty() {
        m.named_metadata
            .insert("air.sampler_states".to_string(), sampler_state_roots);
    }
    m
}

#[test]
fn sample_uint_texture2d_constexpr_repeat_lowers_to_image_load() {
    // constexpr sampler(coord::normalized, address::repeat, filter::linear)
    let m = build_integer_texture_sample_module(
        "sample_uint_repeat",
        "texture2d<uint, sample>",
        "air.sample_texture_2d.u.v4i32",
        false,
        Some(0x007b_ff00_0008_0a92),
        [0, 0],
        None,
    );
    let lowered = lower_kernel(&m, "sample_uint_repeat", &CompileOptions::default())
        .expect("sampling texture2d<uint> must lower to validated Naga IR");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("textureLoad(") && wgsl.contains("textureDimensions(") && wgsl.contains("fract("),
        "expected repeat normalized textureLoad lowering in WGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("textureSample"),
        "integer texture sample must not emit WGSL textureSample:\n{wgsl}"
    );
}

#[test]
fn sample_sint_texture2d_border_pixel_offset_lod_lowers_to_image_load() {
    // constexpr sampler(coord::pixel, address::clamp_to_border, border_color::opaque_black, mip_filter::nearest)
    let m = build_integer_texture_sample_module(
        "sample_sint_border_pixel_lod",
        "texture2d<int, sample>",
        "air.sample_texture_2d.s.v4i32",
        false,
        Some(0x017b_ff00_0008_a000),
        [2, 1],
        Some(1.4),
    );
    let lowered = lower_kernel(&m, "sample_sint_border_pixel_lod", &CompileOptions::default())
        .expect("sampling texture2d<int> with border+pixel+offset+lod must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("textureLoad(")
            && wgsl.contains("textureNumLevels(")
            && wgsl.contains("round(")
            && wgsl.contains("select("),
        "expected pixel-coord clamp_to_border + rounded explicit LOD textureLoad in WGSL:\n{wgsl}"
    );

    // Same shader with `mip_filter::none` (bits 13..14 = 0) must ignore non-zero LOD and load mip 0.
    let m_nomip = build_integer_texture_sample_module(
        "sample_sint_border_pixel_nomip",
        "texture2d<int, sample>",
        "air.sample_texture_2d.s.v4i32",
        false,
        Some(0x017b_ff00_0008_8000),
        [2, 1],
        Some(2.0),
    );
    let lowered_nomip = lower_kernel(&m_nomip, "sample_sint_border_pixel_nomip", &CompileOptions::default())
        .expect("mip_filter::none with explicit LOD must lower cleanly to mip 0");
    let wgsl_nomip = assert_valid_wgsl_and_spirv(
        &lowered_nomip,
        naga::ShaderStage::Compute,
        &lowered_nomip.entry_point,
    );
    assert!(
        wgsl_nomip.contains("textureLoad(") && !wgsl_nomip.contains("textureNumLevels("),
        "mip_filter::none must ignore explicit LOD and sample mip 0:\n{wgsl_nomip}"
    );
}

#[test]
fn sample_uint_texture2d_mirrored_repeat_and_runtime_sampler_rejection() {
    // Mirrored repeat constexpr sampler with non-zero texel offset.
    let m_mirror = build_integer_texture_sample_module(
        "sample_uint_mirror",
        "texture2d<uint, sample>",
        "air.sample_texture_2d.u.v4i32",
        false,
        Some(0x007b_ff00_0008_00db),
        [1, 1],
        None,
    );
    let lowered_mirror = lower_kernel(&m_mirror, "sample_uint_mirror", &CompileOptions::default())
        .expect("mirrored_repeat integer texture sample must lower cleanly");
    let wgsl_mirror = assert_valid_wgsl_and_spirv(
        &lowered_mirror,
        naga::ShaderStage::Compute,
        &lowered_mirror.entry_point,
    );
    assert!(wgsl_mirror.contains("textureLoad("));

    // Runtime [[sampler(0)]] argument on non-cube integer texture must fail closed
    // instead of silently dropping runtime addressing/pixel-coord state.
    let m_rt = build_integer_texture_sample_module(
        "sample_uint_runtime_samp",
        "texture2d<uint, sample>",
        "air.sample_texture_2d.u.v4i32",
        false,
        None,
        [0, 0],
        None,
    );
    let err = lower_kernel(&m_rt, "sample_uint_runtime_samp", &CompileOptions::default())
        .expect_err("runtime [[sampler]] on non-cube integer texture must fail closed");
    assert!(
        err.to_string().contains("constexpr sampler"),
        "expected constexpr sampler error, got: {err}"
    );
}

#[test]
fn sample_uint_texturecube_lowers_to_coord_selected_gather_and_rejects_lod() {
    let m = build_integer_texture_sample_module(
        "sample_uint_cube",
        "texturecube<uint, sample>",
        "air.sample_texture_cube.u.v4i32",
        true,
        Some(0x007b_ff00_0008_0049),
        [0, 0],
        None,
    );
    let lowered = lower_kernel(&m, "sample_uint_cube", &CompileOptions::default())
        .expect("sampling texturecube<uint> must lower to coordinate-selected gather");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("textureGather(")
            && wgsl.contains("textureDimensions(")
            && wgsl.contains("fract(")
            && wgsl.contains("select("),
        "cube integer texture sample must select gather quadrant via face UV:\n{wgsl}"
    );

    // Non-zero explicit LOD with `mip_filter::nearest` on cube integer texture must fail closed.
    let m_lod = build_integer_texture_sample_module(
        "sample_uint_cube_lod",
        "texturecube<uint, sample>",
        "air.sample_texture_cube.u.v4i32",
        true,
        Some(0x007b_ff00_0008_2049),
        [0, 0],
        Some(1.0),
    );
    let err = lower_kernel(&m_lod, "sample_uint_cube_lod", &CompileOptions::default())
        .expect_err("cube integer sample with non-zero explicit LOD must fail closed");
    assert!(
        err.to_string().contains("cube"),
        "expected cube explicit LOD error, got: {err}"
    );
}

#[test]
fn sample_uint_texture2d_array_clamps_layer_and_rejects_grad_with_mip_filter() {
    // Build a texture2d_array<uint, sample> kernel and verify `textureNumLayers` clamping.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v2f = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 2 });
    let ty_v4i = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 4 });
    let ty_v2i = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 2 });
    let ty_ptr1 = push_ty(&mut m, AirType::Pointer { pointee: None, addr_space: 1 });
    let ty_ptr2 = push_ty(&mut m, AirType::Pointer { pointee: None, addr_space: 2 });
    let ty_res = push_ty(&mut m, AirType::Struct { name: None, fields: vec![ty_v4i, ty_i8], packed: false });
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_samp_arr = push_ty(&mut m, AirType::Array { elem: ty_i64, len: 2 });
    let ty_kfn = push_ty(&mut m, AirType::Function { ret: ty_void, params: vec![ty_ptr1, ty_ptr1, ty_i32], vararg: false });
    // air.sample_texture_2d_array.u.v4i32(tex, samp, coord, array_idx, has_off, off, is_lod, lod, min_lod, flags)
    let ty_ifn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_res,
            params: vec![ty_ptr1, ty_ptr2, ty_v2f, ty_i32, ty_i1, ty_v2i, ty_i1, ty_f32, ty_f32, ty_i32],
            vararg: false,
        },
    );

    // 0: kernel, 1: intr, 2: i32 0, 3: i32 1, 4: i32 2, 5: i1 false, 6: f32 0.0, 7: v2i 0, 8: v2f (0.5, 0.5),
    // 9: sampler init, 10: sampler global
    m.module_values = vec![
        AirValue { ty: ty_kfn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ifn, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_f32, kind: AirValueKind::Const(AirConst::Float32(0.0)) },
        AirValue { ty: ty_v2i, kind: AirValueKind::Const(AirConst::Data(vec![0, 0])) },
        AirValue {
            ty: ty_v2f,
            kind: AirValueKind::Const(AirConst::Data(vec![
                0.5_f32.to_bits() as u64,
                0.5_f32.to_bits() as u64,
            ])),
        },
        AirValue { ty: ty_samp_arr, kind: AirValueKind::Const(AirConst::Data(vec![0x007b_ff00_0008_0049, 0])) },
        AirValue { ty: ty_ptr2, kind: AirValueKind::Global(0) },
    ];
    m.globals.push(air2_core::air_ir::AirGlobal {
        name: "__air_sampler_state".to_string(),
        value_id: 10,
        value_ty: ty_samp_arr,
        ptr_ty: ty_ptr2,
        addr_space: 2,
        is_const: true,
        section: String::new(),
        init_val: Some(9),
        strtab_range: None,
    });
    let base = m.module_values.len();
    let (a_tex, a_out, a_gid) = (base, base + 1, base + 2);
    let (v_s, v_vec, v_ptr) = (base + 3, base + 4, base + 5);
    m.functions = vec![
        AirFunction {
            name: "sample_uint_array".to_string(),
            value_id: 0,
            func_ty: ty_kfn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr1, ty_ptr1, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr1, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr1, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_res, kind: AirValueKind::Inst },
                AirValue { ty: ty_v4i, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr1, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Call {
                        result: Some(v_s),
                        ty: ty_res,
                        callee: 1,
                        args: vec![a_tex, 10, 8, a_gid, 5, 7, 5, 6, 6, 2],
                    },
                    AirInst::ExtractValue { result: v_vec, ty: ty_v4i, agg: v_s, indices: vec![0] },
                    AirInst::Gep { result: v_ptr, ty: ty_ptr1, source_elem_ty: Some(ty_v4i), base: a_out, indices: vec![a_gid] },
                    AirInst::Store { ptr: v_ptr, val: v_vec, align: 16 },
                    AirInst::Ret { val: None },
                ],
            }],
        },
        AirFunction {
            name: "air.sample_texture_2d_array.u.v4i32".to_string(),
            value_id: 1,
            func_ty: ty_ifn,
            ret_ty: ty_res,
            param_tys: vec![ty_ptr1, ty_ptr2, ty_v2f, ty_i32, ty_i1, ty_v2i, ty_i1, ty_f32, ty_f32, ty_i32],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_kfn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_tex = add_md(AirMd::String("air.texture".to_string()));
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tn = add_md(AirMd::String("air.arg_type_name".to_string()));
    let m_tval = add_md(AirMd::String("texture2d_array<uint, sample>".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_tex), Some(m_loc), Some(m_0), Some(m_rd), Some(m_tn), Some(m_tval)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    let m_ss = add_md(AirMd::String("air.sampler_state".to_string()));
    let m_gv = add_md(AirMd::Value { ty: ty_ptr2, val: 10 });
    let ss_node = add_md(AirMd::Node(vec![Some(m_ss), Some(m_gv)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m.named_metadata.insert("air.sampler_states".to_string(), vec![ss_node]);

    let lowered = lower_kernel(&m, "sample_uint_array", &CompileOptions::default())
        .expect("texture2d_array<uint> must lower cleanly");
    let wgsl = crate::to_wgsl(&lowered).expect("WGSL emit for texture2d_array<uint>");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL reparse failed:\n{wgsl}\n{e:?}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("WGSL validation failed:\n{wgsl}\n{e:?}"));
    assert!(
        wgsl.contains("textureNumLayers(") && wgsl.contains("textureLoad("),
        "integer texture2d_array ImageLoad must clamp layer via textureNumLayers:\n{wgsl}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("SPIR-V emit for texture2d_array<uint>");
        assert!(words.len() > 5 && words[0] == 0x0723_0203);
        let ops = collect_spv_opcodes(&words);
        // OpImageQuerySizeLod = 103, OpImageFetch = 95
        assert!(ops.contains(&103), "SPIR-V must emit OpImageQuerySizeLod for array layer clamp");
        assert!(ops.contains(&95), "SPIR-V must emit OpImageFetch for integer texture2d_array");
    }

    // Gradient sampling with `mip_filter::nearest` must fail closed.
    let m_grad = build_integer_texture_sample_module(
        "sample_uint_grad_mip",
        "texture2d<uint, sample>",
        "air.sample_texture_2d_grad.u.v4i32",
        false,
        Some(0x007b_ff00_0008_2049),
        [0, 0],
        None,
    );
    let err = lower_kernel(&m_grad, "sample_uint_grad_mip", &CompileOptions::default())
        .expect_err("gradient integer sample with mip_filter::nearest must fail closed");
    assert!(
        err.to_string().contains("gradients"),
        "expected gradient error, got: {err}"
    );
}

fn collect_spv_opcodes(words: &[u32]) -> Vec<u16> {
    let mut ops = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        assert!(wc > 0 && pos + wc <= words.len(), "corrupt SPIR-V instruction");
        ops.push(op);
        pos += wc;
    }
    ops
}

fn build_device_only_barrier_module(kernel_name: &str, barrier_flags: u64) -> AirModule {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_dev = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn_k = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_bar = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_i32, ty_i32, ty_i32],
            vararg: false,
        },
    );

    // Module values: 0 = kernel, 1 = air.wg.barrier, 2 = 0, 3 = 1, 4 = flags, 5 = 5 (mem_scope)
    m.module_values = vec![
        AirValue {
            ty: ty_fn_k,
            kind: AirValueKind::Function(0),
        },
        AirValue {
            ty: ty_fn_bar,
            kind: AirValueKind::Function(1),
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
            kind: AirValueKind::Const(AirConst::Int(barrier_flags)),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(5)),
        },
    ];
    let mv_len = m.module_values.len();
    let v_buf = mv_len;
    let v_tid = mv_len + 1;
    let v_p0 = mv_len + 2;
    let v_p1 = mv_len + 3;
    let v_other = mv_len + 4;
    let v_loaded = mv_len + 5;
    let v_sum = mv_len + 6;
    let local_values = vec![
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
    ];
    m.functions.push(AirFunction {
        name: kernel_name.to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: mv_len,
        local_values,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_p0,
                    ty: ty_ptr_dev,
                    source_elem_ty: Some(ty_i32),
                    base: v_buf,
                    indices: vec![v_tid],
                },
                AirInst::Store {
                    ptr: v_p0,
                    val: v_tid,
                    align: 4,
                },
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 1,
                    args: vec![4, 5, 3],
                },
                AirInst::BinOp {
                    result: v_other,
                    ty: ty_i32,
                    op: BinOp::Xor,
                    lhs: v_tid,
                    rhs: 3,
                },
                AirInst::Gep {
                    result: v_p1,
                    ty: ty_ptr_dev,
                    source_elem_ty: Some(ty_i32),
                    base: v_buf,
                    indices: vec![v_other],
                },
                AirInst::Load {
                    result: v_loaded,
                    ty: ty_i32,
                    ptr: v_p1,
                    align: 4,
                },
                AirInst::BinOp {
                    result: v_sum,
                    ty: ty_i32,
                    op: BinOp::Add,
                    lhs: v_tid,
                    rhs: v_loaded,
                },
                AirInst::Store {
                    ptr: v_p0,
                    val: v_sum,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });
    m.functions.push(AirFunction {
        name: "air.wg.barrier".to_string(),
        value_id: 1,
        func_ty: ty_fn_bar,
        ret_ty: ty_void,
        param_tys: vec![ty_i32, ty_i32, ty_i32],
        is_proto: true,
        section: String::new(),
        arg_value_base: mv_len,
        local_values: Vec::new(),
        blocks: Vec::new(),
        strtab_range: None,
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_k, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let arg0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rw),
        Some(m_as),
        Some(m_1),
    ]));
    let arg1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(arg0), Some(arg1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m
}

#[test]
fn workgroup_barrier_without_workgroup_memory_emits_control_barrier() {
    // Kernel has zero addrspace(3) variables and calls `@air.wg.barrier(i32 2, i32 5, i32 1)`
    // (`mem_threadgroup`) to synchronize device-buffer reduction across the workgroup.
    let m_tg = build_device_only_barrier_module("device_reduce_wg_barrier", 2);
    let lowered_tg = lower_kernel(&m_tg, "device_reduce_wg_barrier", &CompileOptions::default())
        .expect("device-only barrier kernel must lower cleanly");
    assert!(
        !lowered_tg
            .module
            .global_variables
            .iter()
            .any(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup),
        "test kernel must have zero WorkGroup variables"
    );
    let wgsl_tg = assert_valid_wgsl_and_spirv(
        &lowered_tg,
        naga::ShaderStage::Compute,
        &lowered_tg.entry_point,
    );
    assert!(
        wgsl_tg.contains("workgroupBarrier();"),
        "air.wg.barrier(2, 5, 1) without addrspace(3) vars must still emit workgroupBarrier():\n{wgsl_tg}"
    );
    assert!(
        wgsl_tg.contains("storageBarrier();"),
        "air.wg.barrier(2, 5, 1) must include storageBarrier() for device-buffer visibility:\n{wgsl_tg}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_tg).expect("SPIR-V emit");
        let ops = collect_spv_opcodes(&words);
        assert!(
            ops.contains(&224),
            "SPIR-V must emit OpControlBarrier (224), got opcodes: {ops:?}"
        );
    }

    // Texture flag (`flags = 6`: mem_threadgroup | mem_texture) must preserve TEXTURE barrier.
    let m_tex = build_device_only_barrier_module("device_reduce_tex_barrier", 6);
    let lowered_tex = lower_kernel(&m_tex, "device_reduce_tex_barrier", &CompileOptions::default())
        .expect("texture barrier kernel must lower cleanly");
    let wgsl_tex = assert_valid_wgsl_and_spirv(
        &lowered_tex,
        naga::ShaderStage::Compute,
        &lowered_tex.entry_point,
    );
    assert!(
        wgsl_tex.contains("workgroupBarrier();")
            && wgsl_tex.contains("storageBarrier();")
            && wgsl_tex.contains("textureBarrier();"),
        "air.wg.barrier(6, 5, 1) must emit workgroup, storage, and texture barriers:\n{wgsl_tex}"
    );
}

#[test]
fn i64_mul_add_sub_barrett_divmod_and_borrow_preserve_upper_bits() {
    // Tests:
    //  1. Barrett fast_divmod across basic blocks:
    //     mul nuw i64 (zext magic), (zext n) -> lshr 32 -> add (carry across 2^32) -> lshr shift
    //  2. 64-bit sub borrow from two zero-extended 32-bit inputs across 2^32 boundary -> lshr 32
    //  3. Signed i64 compare on zero-extended i32 value with bit 31 set (`icmp sgt i64 n64, 0`)
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_ptr_u32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn
    // 1..5: i32 0, 1, 2, 3, 4
    // 6: i64 0, 7: i64 32, 8: i64 2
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
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(32)),
        },
        AirValue {
            ty: ty_i64,
            kind: AirValueKind::Const(AirConst::Int(2)),
        },
    ];
    let mv_len = m.module_values.len();
    let mut local_values = vec![
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(1),
        },
        AirValue {
            ty: ty_i32,
            kind: AirValueKind::Arg(2),
        },
    ];
    let v_in = mv_len;
    let v_out = mv_len + 1;
    let v_gid = mv_len + 2;
    let mut add_inst_val = |ty: TypeId| -> ValueId {
        let id = mv_len + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_p_n = add_inst_val(ty_ptr_u32);
    let v_n = add_inst_val(ty_i32);
    let v_p_magic = add_inst_val(ty_ptr_u32);
    let v_magic = add_inst_val(ty_i32);
    let v_p_rhs = add_inst_val(ty_ptr_u32);
    let v_rhs = add_inst_val(ty_i32);
    let v_n64 = add_inst_val(ty_i64);
    let v_magic64 = add_inst_val(ty_i64);
    let v_rhs64 = add_inst_val(ty_i64);
    let v_prod = add_inst_val(ty_i64);
    let v_mul_hi = add_inst_val(ty_i64);
    let v_sum = add_inst_val(ty_i64);
    let v_q64 = add_inst_val(ty_i64);
    let v_q32 = add_inst_val(ty_i32);
    let v_diff = add_inst_val(ty_i64);
    let v_diff_hi64 = add_inst_val(ty_i64);
    let v_diff_hi32 = add_inst_val(ty_i32);
    let v_sgt_b = add_inst_val(ty_i1);
    let v_sgt_u32 = add_inst_val(ty_i32);
    let v_o0 = add_inst_val(ty_ptr_u32);
    let v_o1 = add_inst_val(ty_ptr_u32);
    let v_o2 = add_inst_val(ty_ptr_u32);
    let v_cond = add_inst_val(ty_i1);

    // Split across two blocks (`bb0 -> bb1`) so cross-block `i64_hi_spill_vars` is also tested.
    let bb0 = AirBasicBlock {
        insts: vec![
            AirInst::Gep {
                result: v_p_n,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_in,
                indices: vec![1],
            },
            AirInst::Load {
                result: v_n,
                ty: ty_i32,
                ptr: v_p_n,
                align: 4,
            },
            AirInst::Gep {
                result: v_p_magic,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_in,
                indices: vec![2],
            },
            AirInst::Load {
                result: v_magic,
                ty: ty_i32,
                ptr: v_p_magic,
                align: 4,
            },
            AirInst::Gep {
                result: v_p_rhs,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_in,
                indices: vec![3],
            },
            AirInst::Load {
                result: v_rhs,
                ty: ty_i32,
                ptr: v_p_rhs,
                align: 4,
            },
            AirInst::Cast {
                result: v_n64,
                ty: ty_i64,
                op: CastOp::ZExt,
                operand: v_n,
            },
            AirInst::Cast {
                result: v_magic64,
                ty: ty_i64,
                op: CastOp::ZExt,
                operand: v_magic,
            },
            AirInst::Cast {
                result: v_rhs64,
                ty: ty_i64,
                op: CastOp::ZExt,
                operand: v_rhs,
            },
            AirInst::BinOp {
                result: v_prod,
                ty: ty_i64,
                op: BinOp::Mul,
                lhs: v_magic64,
                rhs: v_n64,
            },
            AirInst::BinOp {
                result: v_diff,
                ty: ty_i64,
                op: BinOp::Sub,
                lhs: v_n64,
                rhs: v_rhs64,
            },
            AirInst::Cmp {
                result: v_cond,
                ty: ty_i1,
                pred: CmpPred::IUlt,
                lhs: v_gid,
                rhs: 5,
            },
            AirInst::CondBr {
                cond: v_cond,
                true_dest: 1,
                false_dest: 2,
            },
        ],
    };
    let bb1 = AirBasicBlock {
        insts: vec![
            AirInst::BinOp {
                result: v_mul_hi,
                ty: ty_i64,
                op: BinOp::LShr,
                lhs: v_prod,
                rhs: 7,
            },
            AirInst::BinOp {
                result: v_sum,
                ty: ty_i64,
                op: BinOp::Add,
                lhs: v_mul_hi,
                rhs: v_n64,
            },
            AirInst::BinOp {
                result: v_q64,
                ty: ty_i64,
                op: BinOp::LShr,
                lhs: v_sum,
                rhs: 8,
            },
            AirInst::Cast {
                result: v_q32,
                ty: ty_i32,
                op: CastOp::Trunc,
                operand: v_q64,
            },
            AirInst::BinOp {
                result: v_diff_hi64,
                ty: ty_i64,
                op: BinOp::LShr,
                lhs: v_diff,
                rhs: 7,
            },
            AirInst::Cast {
                result: v_diff_hi32,
                ty: ty_i32,
                op: CastOp::Trunc,
                operand: v_diff_hi64,
            },
            AirInst::Cmp {
                result: v_sgt_b,
                ty: ty_i1,
                pred: CmpPred::ISgt,
                lhs: v_n64,
                rhs: 6,
            },
            AirInst::Cast {
                result: v_sgt_u32,
                ty: ty_i32,
                op: CastOp::ZExt,
                operand: v_sgt_b,
            },
            AirInst::Gep {
                result: v_o0,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_out,
                indices: vec![1],
            },
            AirInst::Store {
                ptr: v_o0,
                val: v_q32,
                align: 4,
            },
            AirInst::Gep {
                result: v_o1,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_out,
                indices: vec![2],
            },
            AirInst::Store {
                ptr: v_o1,
                val: v_diff_hi32,
                align: 4,
            },
            AirInst::Gep {
                result: v_o2,
                ty: ty_ptr_u32,
                source_elem_ty: Some(ty_i32),
                base: v_out,
                indices: vec![3],
            },
            AirInst::Store {
                ptr: v_o2,
                val: v_sgt_u32,
                align: 4,
            },
            AirInst::Br { dest: 2 },
        ],
    };
    let bb2 = AirBasicBlock {
        insts: vec![AirInst::Ret { val: None }],
    };

    m.functions.push(AirFunction {
        name: "barrett_divmod_and_borrow".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: mv_len,
        local_values,
        blocks: vec![bb0, bb1, bb2],
        strtab_range: None,
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tpg = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rd),
        Some(m_as),
        Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1),
        Some(m_buf),
        Some(m_loc),
        Some(m_1),
        Some(m_rw),
        Some(m_as),
        Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tpg)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "barrett_divmod_and_borrow", &CompileOptions::default())
        .expect("Barrett i64 kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("65535u") && wgsl.contains(">> 16u"),
        "64-bit mul upper half must use 16-bit split and not be DCE'd away:\n{wgsl}"
    );
    assert!(
        wgsl.contains("<< 30u") && wgsl.contains("select(0u, 1u,"),
        "64-bit add carry across 2^32 boundary and lshr 2 must preserve bit 32 carry:\n{wgsl}"
    );
    assert!(
        wgsl.contains("(0u - "),
        "64-bit sub borrow from two zero-extended inputs must compute upper-word borrow:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("bitcast<i32>("),
        "signed i64 compare on zero-extended values must use unsigned 32-bit compare:\n{wgsl}"
    );
}

#[test]
fn bool_xor_and_cmp_avoid_spirv_logical_not_equal() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_v4i1 = push_ty(&mut m, AirType::Vector { elem: ty_i1, len: 4 });
    let ty_ptr_u32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_u32, ty_ptr_u32],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn
    // 1..6: i32 0..5
    // 7: i1 true, 8: i1 false
    // 9: <4 x i1> splat true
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
            kind: AirValueKind::Const(AirConst::Int(5)),
        },
        AirValue {
            ty: ty_i1,
            kind: AirValueKind::Const(AirConst::Int(1)),
        },
        AirValue {
            ty: ty_i1,
            kind: AirValueKind::Const(AirConst::Int(0)),
        },
        AirValue {
            ty: ty_v4i1,
            kind: AirValueKind::Const(AirConst::Aggregate(vec![7, 7, 7, 7])),
        },
    ];
    let mv_len = m.module_values.len();
    let mut local_values = vec![
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(0),
        },
        AirValue {
            ty: ty_ptr_u32,
            kind: AirValueKind::Arg(1),
        },
    ];
    let v_in = mv_len;
    let v_out = mv_len + 1;
    let mut add_inst_val = |ty: TypeId| -> ValueId {
        let id = mv_len + local_values.len();
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_pa = add_inst_val(ty_ptr_u32);
    let v_a_u = add_inst_val(ty_i32);
    let v_pb = add_inst_val(ty_ptr_u32);
    let v_b_u = add_inst_val(ty_i32);
    let v_a = add_inst_val(ty_i1);
    let v_b = add_inst_val(ty_i1);

    // 1. xor i1 %a, true -> LogicalNot(%a)
    let v_not_a = add_inst_val(ty_i1);
    // 2. xor i1 %a, %b -> Select { cond: %b, accept: !%a, reject: %a }
    let v_xor_ab = add_inst_val(ty_i1);
    // 3. icmp ne i1 %a, %b -> Select
    let v_ne_ab = add_inst_val(ty_i1);
    // 4. icmp eq i1 %b, false -> LogicalNot(%b)
    let v_eq_false = add_inst_val(ty_i1);
    // 5. icmp eq i1 %a, %b -> Select
    let v_eq_ab = add_inst_val(ty_i1);
    // 6. vector <4 x i1> xor with runtime vec and with true-splat
    let v_va0 = add_inst_val(ty_v4i1);
    let v_va = add_inst_val(ty_v4i1);
    let v_vb0 = add_inst_val(ty_v4i1);
    let v_vb = add_inst_val(ty_v4i1);
    let v_vxor = add_inst_val(ty_v4i1);
    let v_vnot = add_inst_val(ty_v4i1);
    let v_vlane = add_inst_val(ty_i1);

    let v_r0 = add_inst_val(ty_i32);
    let v_r1 = add_inst_val(ty_i32);
    let v_r2 = add_inst_val(ty_i32);
    let v_r3 = add_inst_val(ty_i32);
    let v_r4 = add_inst_val(ty_i32);
    let v_r5 = add_inst_val(ty_i32);
    let v_o0 = add_inst_val(ty_ptr_u32);
    let v_o1 = add_inst_val(ty_ptr_u32);
    let v_o2 = add_inst_val(ty_ptr_u32);
    let v_o3 = add_inst_val(ty_ptr_u32);
    let v_o4 = add_inst_val(ty_ptr_u32);
    let v_o5 = add_inst_val(ty_ptr_u32);

    m.functions.push(AirFunction {
        name: "bool_xor_and_cmp_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_u32, ty_ptr_u32],
        is_proto: false,
        section: String::new(),
        arg_value_base: mv_len,
        local_values,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_pa,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_in,
                    indices: vec![1],
                },
                AirInst::Load {
                    result: v_a_u,
                    ty: ty_i32,
                    ptr: v_pa,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_pb,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_in,
                    indices: vec![2],
                },
                AirInst::Load {
                    result: v_b_u,
                    ty: ty_i32,
                    ptr: v_pb,
                    align: 4,
                },
                AirInst::Cmp {
                    result: v_a,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_a_u,
                    rhs: 1,
                },
                AirInst::Cmp {
                    result: v_b,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_b_u,
                    rhs: 1,
                },
                AirInst::BinOp {
                    result: v_not_a,
                    ty: ty_i1,
                    op: BinOp::Xor,
                    lhs: v_a,
                    rhs: 7,
                },
                AirInst::BinOp {
                    result: v_xor_ab,
                    ty: ty_i1,
                    op: BinOp::Xor,
                    lhs: v_a,
                    rhs: v_b,
                },
                AirInst::Cmp {
                    result: v_ne_ab,
                    ty: ty_i1,
                    pred: CmpPred::INe,
                    lhs: v_a,
                    rhs: v_b,
                },
                AirInst::Cmp {
                    result: v_eq_false,
                    ty: ty_i1,
                    pred: CmpPred::IEq,
                    lhs: v_b,
                    rhs: 8,
                },
                AirInst::Cmp {
                    result: v_eq_ab,
                    ty: ty_i1,
                    pred: CmpPred::IEq,
                    lhs: v_a,
                    rhs: v_b,
                },
                AirInst::InsertElement {
                    result: v_va0,
                    ty: ty_v4i1,
                    vec: 9,
                    elem: v_a,
                    index: 1,
                },
                AirInst::InsertElement {
                    result: v_va,
                    ty: ty_v4i1,
                    vec: v_va0,
                    elem: v_b,
                    index: 2,
                },
                AirInst::InsertElement {
                    result: v_vb0,
                    ty: ty_v4i1,
                    vec: 9,
                    elem: v_b,
                    index: 1,
                },
                AirInst::InsertElement {
                    result: v_vb,
                    ty: ty_v4i1,
                    vec: v_vb0,
                    elem: v_a,
                    index: 2,
                },
                AirInst::BinOp {
                    result: v_vxor,
                    ty: ty_v4i1,
                    op: BinOp::Xor,
                    lhs: v_va,
                    rhs: v_vb,
                },
                AirInst::BinOp {
                    result: v_vnot,
                    ty: ty_v4i1,
                    op: BinOp::Xor,
                    lhs: v_vxor,
                    rhs: 9,
                },
                AirInst::ExtractElement {
                    result: v_vlane,
                    ty: ty_i1,
                    vec: v_vnot,
                    index: 1,
                },
                AirInst::Cast {
                    result: v_r0,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_not_a,
                },
                AirInst::Cast {
                    result: v_r1,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_xor_ab,
                },
                AirInst::Cast {
                    result: v_r2,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_ne_ab,
                },
                AirInst::Cast {
                    result: v_r3,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_eq_false,
                },
                AirInst::Cast {
                    result: v_r4,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_eq_ab,
                },
                AirInst::Cast {
                    result: v_r5,
                    ty: ty_i32,
                    op: CastOp::ZExt,
                    operand: v_vlane,
                },
                AirInst::Gep {
                    result: v_o0,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![1],
                },
                AirInst::Store {
                    ptr: v_o0,
                    val: v_r0,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_o1,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![2],
                },
                AirInst::Store {
                    ptr: v_o1,
                    val: v_r1,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_o2,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![3],
                },
                AirInst::Store {
                    ptr: v_o2,
                    val: v_r2,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_o3,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![4],
                },
                AirInst::Store {
                    ptr: v_o3,
                    val: v_r3,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_o4,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![5],
                },
                AirInst::Store {
                    ptr: v_o4,
                    val: v_r4,
                    align: 4,
                },
                AirInst::Gep {
                    result: v_o5,
                    ty: ty_ptr_u32,
                    source_elem_ty: Some(ty_i32),
                    base: v_out,
                    indices: vec![6],
                },
                AirInst::Store {
                    ptr: v_o5,
                    val: v_r5,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_rd),
        Some(m_as),
        Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1),
        Some(m_buf),
        Some(m_loc),
        Some(m_1),
        Some(m_rw),
        Some(m_as),
        Some(m_1),
    ]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let mali_caps = air2_core::TargetCaps::from_profile(air2_core::TargetProfile::MaliPanvk);
    let cases = [
        ("default", CompileOptions::default()),
        (
            "opt_none",
            CompileOptions {
                opt_passes: Some(crate::OptPasses::none()),
                ..Default::default()
            },
        ),
        (
            "mali_profile",
            CompileOptions {
                max_workgroup_memory: mali_caps.max_workgroup_memory,
                local_size_spec_id_base: mali_caps.effective_local_size_spec_id_base(),
                ..Default::default()
            },
        ),
    ];

    for (label, opts) in cases {
        let lowered = lower_kernel(&m, "bool_xor_and_cmp_kernel", &opts)
            .unwrap_or_else(|e| panic!("{label}: lowering failed: {e}"));
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered,
            naga::ShaderStage::Compute,
            &lowered.entry_point,
        );
        assert!(
            wgsl.contains("!("),
            "{label}: xor i1 x, true must emit logical negation in WGSL:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("!= true") && !wgsl.contains("== false"),
            "{label}: WGSL must not compare bool against constant true/false:\n{wgsl}"
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            let words = crate::to_spirv_with_local_size_id(&lowered, opts.local_size_spec_id_base)
                .unwrap_or_else(|e| panic!("{label}: SPIR-V emit failed: {e}"));
            let ops = collect_spv_opcodes(&words);
            assert!(
                ops.contains(&168),
                "{label}: SPIR-V must emit OpLogicalNot (168)"
            );
            assert!(
                !ops.contains(&165),
                "{label}: SPIR-V must NEVER emit OpLogicalNotEqual (165), found in {ops:?}"
            );
            assert!(
                !ops.contains(&164),
                "{label}: SPIR-V must NEVER emit OpLogicalEqual (164), found in {ops:?}"
            );
        }
    }
}

#[test]
fn signed_i64_producers_and_long_chain_liveness_validate_wgsl_and_spirv() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_ptr_u32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            vararg: false,
        },
    );
    let ty_conv_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_f32],
            vararg: false,
        },
    );
    let ty_min_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64, ty_i64],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn, 1: air.convert.s.i64.f.f32, 2: air.min.s.i64
    // 3: i32 0, 4: i32 1, 5: i32 2, 6: i32 3, 7: i32 4, 8: i32 5
    // 9: i64 0, 10: i64 2, 11: i64 5, 12: i64 32, 13: i64 0x8000_0000
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_conv_fn, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_min_fn, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(5)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(5)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(32)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0x8000_0000)) },
    ];
    let mv_len = m.module_values.len();
    let mut local_values = vec![
        AirValue { ty: ty_ptr_u32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_u32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let v_in = mv_len;
    let v_out = mv_len + 1;
    let v_gid = mv_len + 2;
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = mv_len + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let v_raw_s = push_v(ty_i32);
    let v_raw_f_bits = push_v(ty_i32);
    let v_p_f = push_v(ty_ptr_u32);
    let v_f = push_v(ty_f32);
    let v_sext = push_v(ty_i64);
    let v_sdiv = push_v(ty_i64);
    let v_srem = push_v(ty_i64);
    let v_fptosi = push_v(ty_i64);
    let v_conv = push_v(ty_i64);
    let v_frozen = push_v(ty_i64);
    let v_smin = push_v(ty_i64);
    let v_cond = push_v(ty_i1);

    // 24-op single-block i64 addition chain before cross-block branch (exceeds 16 passes).
    let mut chain_vals = Vec::with_capacity(24);
    let v_seed = push_v(ty_i64);
    for _ in 0..24 {
        chain_vals.push(push_v(ty_i64));
    }

    let v_c0 = push_v(ty_i1);
    let v_c1 = push_v(ty_i1);
    let v_c2 = push_v(ty_i1);
    let v_c3 = push_v(ty_i1);
    let v_c4 = push_v(ty_i1);
    let v_c5 = push_v(ty_i1);
    let v_u0 = push_v(ty_i32);
    let v_u1 = push_v(ty_i32);
    let v_u2 = push_v(ty_i32);
    let v_u3 = push_v(ty_i32);
    let v_u4 = push_v(ty_i32);
    let v_u5 = push_v(ty_i32);
    let v_chain_hi64 = push_v(ty_i64);
    let v_chain_hi32 = push_v(ty_i32);
    let v_o1 = push_v(ty_ptr_u32);
    let v_o2 = push_v(ty_ptr_u32);
    let v_o3 = push_v(ty_ptr_u32);
    let v_o4 = push_v(ty_ptr_u32);
    let v_o5 = push_v(ty_ptr_u32);
    let v_o6 = push_v(ty_ptr_u32);

    let mut bb0_insts = vec![
        AirInst::Load { result: v_raw_s, ty: ty_i32, ptr: v_in, align: 4 },
        AirInst::Gep { result: v_p_f, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![4] },
        AirInst::Load { result: v_raw_f_bits, ty: ty_i32, ptr: v_p_f, align: 4 },
        AirInst::Cast { result: v_f, ty: ty_f32, op: CastOp::BitCast, operand: v_raw_f_bits },
        AirInst::Cast { result: v_sext, ty: ty_i64, op: CastOp::SExt, operand: v_raw_s },
        AirInst::BinOp { result: v_sdiv, ty: ty_i64, op: BinOp::SDiv, lhs: v_sext, rhs: 10 },
        AirInst::BinOp { result: v_srem, ty: ty_i64, op: BinOp::SRem, lhs: v_sext, rhs: 11 },
        AirInst::Cast { result: v_fptosi, ty: ty_i64, op: CastOp::FpToSi, operand: v_f },
        AirInst::Call { result: Some(v_conv), ty: ty_i64, callee: 1, args: vec![v_f] },
        AirInst::Freeze { result: v_frozen, ty: ty_i64, val: v_sdiv },
        AirInst::Call { result: Some(v_smin), ty: ty_i64, callee: 2, args: vec![v_sdiv, 11] },
        AirInst::Cast { result: v_seed, ty: ty_i64, op: CastOp::ZExt, operand: v_raw_s },
    ];
    let mut prev = v_seed;
    for &cv in &chain_vals {
        bb0_insts.push(AirInst::BinOp {
            result: cv,
            ty: ty_i64,
            op: BinOp::Add,
            lhs: prev,
            rhs: 13,
        });
        prev = cv;
    }
    bb0_insts.push(AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::IUlt, lhs: v_gid, rhs: 8 });
    bb0_insts.push(AirInst::CondBr { cond: v_cond, true_dest: 1, false_dest: 2 });

    let bb1 = AirBasicBlock {
        insts: vec![
            AirInst::Cmp { result: v_c0, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_sdiv, rhs: 11 },
            AirInst::Cmp { result: v_c1, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_srem, rhs: 11 },
            AirInst::Cmp { result: v_c2, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_fptosi, rhs: 9 },
            AirInst::Cmp { result: v_c3, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_conv, rhs: 11 },
            AirInst::Cmp { result: v_c4, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_frozen, rhs: 11 },
            AirInst::Cmp { result: v_c5, ty: ty_i1, pred: CmpPred::ISlt, lhs: v_smin, rhs: 9 },
            AirInst::Cast { result: v_u0, ty: ty_i32, op: CastOp::ZExt, operand: v_c0 },
            AirInst::Cast { result: v_u1, ty: ty_i32, op: CastOp::ZExt, operand: v_c1 },
            AirInst::Cast { result: v_u2, ty: ty_i32, op: CastOp::ZExt, operand: v_c2 },
            AirInst::Cast { result: v_u3, ty: ty_i32, op: CastOp::ZExt, operand: v_c3 },
            AirInst::Cast { result: v_u4, ty: ty_i32, op: CastOp::ZExt, operand: v_c4 },
            AirInst::Cast { result: v_u5, ty: ty_i32, op: CastOp::ZExt, operand: v_c5 },
            AirInst::BinOp { result: v_chain_hi64, ty: ty_i64, op: BinOp::LShr, lhs: prev, rhs: 12 },
            AirInst::Cast { result: v_chain_hi32, ty: ty_i32, op: CastOp::Trunc, operand: v_chain_hi64 },
            AirInst::Gep { result: v_o1, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![4] },
            AirInst::Gep { result: v_o2, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![5] },
            AirInst::Gep { result: v_o3, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![6] },
            AirInst::Gep { result: v_o4, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![7] },
            AirInst::Gep { result: v_o5, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![8] },
            AirInst::Gep { result: v_o6, ty: ty_ptr_u32, source_elem_ty: Some(ty_i32), base: v_out, indices: vec![3] },
            AirInst::Store { ptr: v_o6, val: v_u0, align: 4 },
            AirInst::Store { ptr: v_o1, val: v_u1, align: 4 },
            AirInst::Store { ptr: v_o2, val: v_u2, align: 4 },
            AirInst::Store { ptr: v_o3, val: v_u3, align: 4 },
            AirInst::Store { ptr: v_o4, val: v_u4, align: 4 },
            AirInst::Store { ptr: v_o5, val: v_u5, align: 4 },
            AirInst::Store { ptr: v_out, val: v_chain_hi32, align: 4 },
            AirInst::Br { dest: 2 },
        ],
    };
    let bb2 = AirBasicBlock {
        insts: vec![AirInst::Ret { val: None }],
    };

    m.functions = vec![
        AirFunction {
            name: "signed_i64_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_u32, ty_ptr_u32, ty_i32],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock { insts: bb0_insts }, bb1, bb2],
            local_values,
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.convert.s.i64.f.f32".to_string(),
            value_id: 1,
            func_ty: ty_conv_fn,
            ret_ty: ty_i64,
            param_tys: vec![ty_f32],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.min.s.i64".to_string(),
            value_id: 2,
            func_ty: ty_min_fn,
            ret_ty: ty_i64,
            param_tys: vec![ty_i64, ty_i64],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
    ];

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rd), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "signed_i64_kernel", &CompileOptions::default())
        .expect("signed i64 producers + long chain must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("bitcast<i32>(") && wgsl.contains(">> 31u"),
        "signed i64 producers must preserve sign-extended upper 32-bit words:\n{wgsl}"
    );
}

#[test]
fn overlapping_unaligned_pointer_store_clobbers_tracked_slot_offset() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_arr16 = push_ty(&mut m, AirType::Array { elem: ty_i8, len: 16 });
    let ty_ptr_dev = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_ptr_loc = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_arr16), addr_space: 0 });
    let ty_ptr_loc_p = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_ptr_dev), addr_space: 0 });
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_ptr_dev],
            vararg: false,
        },
    );

    // Module values:
    // 0: kernel fn
    // 1: i32 0, 2: i32 1, 3: i32 4 (byte offset 4), 4: i32 7 (word index 7 -> byte 28)
    // 5: undef ptr addrspace(1)
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(4)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(7)) },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Const(AirConst::Undef) },
    ];
    let mv_len = m.module_values.len();
    let (v_in, v_out) = (mv_len, mv_len + 1);
    let (v_alloca, v_p_in7, v_slot4, v_loaded_p, v_val) = (
        mv_len + 2,
        mv_len + 3,
        mv_len + 4,
        mv_len + 5,
        mv_len + 6,
    );
    let local_values = vec![
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_ptr_loc, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_loc_p, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
        AirValue { ty: ty_i32, kind: AirValueKind::Inst },
    ];
    let insts = vec![
        AirInst::Alloca { result: v_alloca, ty: ty_ptr_loc, alloc_ty: ty_arr16, count: 2 },
        // Store a pointer with constant offset 28 into [0, 8).
        AirInst::Gep { result: v_p_in7, ty: ty_ptr_dev, source_elem_ty: Some(ty_i32), base: v_in, indices: vec![4] },
        AirInst::Store { ptr: v_alloca, val: v_p_in7, align: 8 },
        // Overlapping unaligned pointer store of `undef` at [4, 12) must clobber [0, 8)'s const offset.
        AirInst::Gep { result: v_slot4, ty: ty_ptr_loc_p, source_elem_ty: Some(ty_i8), base: v_alloca, indices: vec![3] },
        AirInst::Store { ptr: v_slot4, val: 5, align: 4 },
        AirInst::Load { result: v_loaded_p, ty: ty_ptr_dev, ptr: v_alloca, align: 8 },
        AirInst::Load { result: v_val, ty: ty_i32, ptr: v_loaded_p, align: 4 },
        AirInst::Store { ptr: v_out, val: v_val, align: 4 },
        AirInst::Ret { val: None },
    ];

    m.functions = vec![AirFunction {
        name: "overlapping_ptr_slot_clobber".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_ptr_dev],
        is_proto: false,
        section: String::new(),
        blocks: vec![AirBasicBlock { insts }],
        local_values,
        arg_value_base: mv_len,
        strtab_range: None,
    }];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rd = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rd), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(
        &m,
        "overlapping_ptr_slot_clobber",
        &CompileOptions {
            opt_passes: Some(crate::OptPasses::none()),
            ..Default::default()
        },
    )
    .expect("overlapping unaligned pointer store must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        !wgsl.contains("buf_0_[7u]"),
        "overlapping unaligned pointer store must prevent folding constant offset 7:\n{wgsl}"
    );
}

#[test]
fn dynamic_workgroup_barrier_flags_include_texture_barrier() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_dev = push_ty(&mut m, AirType::Pointer { pointee: Some(ty_i32), addr_space: 1 });
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev],
            vararg: false,
        },
    );
    let ty_bar = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_i32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_bar, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    let mv_len = m.module_values.len();
    let (v_buf, v_flags) = (mv_len, mv_len + 1);
    m.functions = vec![
        AirFunction {
            name: "dyn_barrier_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev],
            is_proto: false,
            section: String::new(),
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Load { result: v_flags, ty: ty_i32, ptr: v_buf, align: 4 },
                    AirInst::Call { result: None, ty: ty_void, callee: 1, args: vec![v_flags, 3] },
                    AirInst::Ret { val: None },
                ],
            }],
            local_values: vec![
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            ],
            arg_value_base: mv_len,
            strtab_range: None,
        },
        AirFunction {
            name: "air.wg.barrier".to_string(),
            value_id: 1,
            func_ty: ty_bar,
            ret_ty: ty_void,
            param_tys: vec![ty_i32, ty_i32],
            is_proto: true,
            section: String::new(),
            blocks: Vec::new(),
            local_values: Vec::new(),
            arg_value_base: mv_len,
            strtab_range: None,
        },
    ];
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let empty = add_md(AirMd::Node(vec![]));
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "dyn_barrier_kernel", &CompileOptions::default())
        .expect("dynamic barrier flags must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("textureBarrier()")
            && wgsl.contains("storageBarrier()")
            && wgsl.contains("workgroupBarrier()"),
        "dynamic workgroup barrier flags must include textureBarrier, storageBarrier, and workgroupBarrier:\n{wgsl}"
    );
}

#[test]
fn negative_word_aligned_gep_offset_subtracts_words() {
    let mut air = empty_air_module();
    let ty_void = air.types.len();
    air.types.push(AirType::Void);
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_f32 = air.types.len();
    air.types.push(AirType::Float);
    let ty_ptr_ro = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_f32),
        addr_space: 2,
    });
    let ty_ptr_rw = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_f32),
        addr_space: 1,
    });
    let ty_fn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
        vararg: false,
    });

    // Module values: 0 = fn, 1 = i32 0, 2 = i32 1, 3 = i32 2, 4 = i32 8, 5 = i32 -2, 6 = i32 -1
    air.module_values.push(AirValue {
        ty: ty_fn,
        kind: AirValueKind::Function(0),
    });
    for c in [0u64, 1, 2, 8, (-2i64) as u64, (-1i64) as u64] {
        air.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(c)),
        });
    }
    let c_stride = 4usize; // 8 words
    let c_neg2 = 5usize; // -2 words (-8 bytes)
    let c_neg1 = 6usize; // -1 word (-4 bytes)

    let arg_base = air.module_values.len(); // 7
    let v_in = arg_base; // ptr addrspace(2)
    let v_out = arg_base + 1; // ptr addrspace(1)
    let v_tid = arg_base + 2; // i32
    let lbase = arg_base + 3;
    let v_mul = lbase;
    let v_base_ptr = lbase + 1;
    let v_prev_a = lbase + 2;
    let v_prev_b = lbase + 3;
    let v_load_a = lbase + 4;
    let v_load_b = lbase + 5;
    let v_sum = lbase + 6;
    let v_out_ptr = lbase + 7;

    air.functions.push(AirFunction {
        name: "neg_gep_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: arg_base,
        local_values: vec![
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_rw, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_mul,
                    ty: ty_i32,
                    op: BinOp::Mul,
                    lhs: v_tid,
                    rhs: c_stride,
                },
                AirInst::Gep {
                    result: v_base_ptr,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_in,
                    indices: vec![v_mul],
                },
                AirInst::Gep {
                    result: v_prev_a,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_base_ptr,
                    indices: vec![c_neg2],
                },
                AirInst::Gep {
                    result: v_prev_b,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_base_ptr,
                    indices: vec![c_neg1],
                },
                AirInst::Load {
                    result: v_load_a,
                    ty: ty_f32,
                    ptr: v_prev_a,
                    align: 4,
                },
                AirInst::Load {
                    result: v_load_b,
                    ty: ty_f32,
                    ptr: v_prev_b,
                    align: 4,
                },
                AirInst::BinOp {
                    result: v_sum,
                    ty: ty_f32,
                    op: BinOp::FAdd,
                    lhs: v_load_a,
                    rhs: v_load_b,
                },
                AirInst::Gep {
                    result: v_out_ptr,
                    ty: ty_ptr_rw,
                    source_elem_ty: Some(ty_f32),
                    base: v_out,
                    indices: vec![v_tid],
                },
                AirInst::Store {
                    ptr: v_out_ptr,
                    val: v_sum,
                    align: 4,
                },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_1), Some(m_ro)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_1), Some(m_rw)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    air.metadata = md;
    air.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_shader(
        &air,
        "neg_gep_kernel",
        Some(ShaderStageKind::Compute),
        &CompileOptions::default(),
    )
    .expect("negative GEP kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, "neg_gep_kernel");
    assert!(
        !wgsl.contains("1073741822u") && !wgsl.contains("1073741823u"),
        "negative byte GEP must not shift logically to 0x3ffffffe/0x3fffffff:\n{wgsl}"
    );
    assert!(
        wgsl.contains("- 2u") && wgsl.contains("- 1u"),
        "expected signed word subtraction (- 2u and - 1u) in WGSL:\n{wgsl}"
    );
}

#[test]
fn large_positive_and_negative_gep_byte_offsets_preserve_sign() {
    let mut air = empty_air_module();
    let ty_void = air.types.len();
    air.types.push(AirType::Void);
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_f32 = air.types.len();
    air.types.push(AirType::Float);
    let ty_ptr_ro = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_f32),
        addr_space: 2,
    });
    let ty_ptr_rw = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_f32),
        addr_space: 1,
    });
    let ty_fn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
        vararg: false,
    });

    // Module values: 0 = fn, 1 = 0, 2 = 1, 3 = 2, 4 = -1 (-4B), 5 = +0x2000_0000 (+2 GiB / 4)
    air.module_values.push(AirValue {
        ty: ty_fn,
        kind: AirValueKind::Function(0),
    });
    for c in [0u64, 1, 2, (-1i64) as u64, 0x2000_0000u64] {
        air.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(c)),
        });
    }
    let c_neg1 = 4usize; // -1 word (-4 bytes)
    let c_pos_2gib_words = 5usize; // +0x2000_0000 words (+0x8000_0000 bytes = +2 GiB)

    let arg_base = air.module_values.len(); // 6
    let v_in = arg_base;
    let v_out = arg_base + 1;
    let v_tid = arg_base + 2;
    let lbase = arg_base + 3;
    let v_dyn_base = lbase;
    let v_neg_ptr = lbase + 1;
    let v_pos_dyn_ptr = lbase + 2;
    let v_pos_const_ptr = lbase + 3;
    let v_a = lbase + 4;
    let v_b = lbase + 5;
    let v_c = lbase + 6;
    let v_ab = lbase + 7;
    let v_abc = lbase + 8;
    let v_out_ptr = lbase + 9;

    air.functions.push(AirFunction {
        name: "signed_and_2gib_gep_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_ro, ty_ptr_rw, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: arg_base,
        local_values: vec![
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_ro, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_rw, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_dyn_base,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_in,
                    indices: vec![v_tid],
                },
                // Negative word displacement (-4 bytes) off dynamic pointer.
                AirInst::Gep {
                    result: v_neg_ptr,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_dyn_base,
                    indices: vec![c_neg1],
                },
                // +2 GiB byte displacement (+0x8000_0000 bytes = +536870912 words) off dynamic pointer.
                AirInst::Gep {
                    result: v_pos_dyn_ptr,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_dyn_base,
                    indices: vec![c_pos_2gib_words],
                },
                // +2 GiB constant byte displacement directly off buffer base.
                AirInst::Gep {
                    result: v_pos_const_ptr,
                    ty: ty_ptr_ro,
                    source_elem_ty: Some(ty_f32),
                    base: v_in,
                    indices: vec![c_pos_2gib_words],
                },
                AirInst::Load { result: v_a, ty: ty_f32, ptr: v_neg_ptr, align: 4 },
                AirInst::Load { result: v_b, ty: ty_f32, ptr: v_pos_dyn_ptr, align: 4 },
                AirInst::Load { result: v_c, ty: ty_f32, ptr: v_pos_const_ptr, align: 4 },
                AirInst::BinOp { result: v_ab, ty: ty_f32, op: BinOp::FAdd, lhs: v_a, rhs: v_b },
                AirInst::BinOp { result: v_abc, ty: ty_f32, op: BinOp::FAdd, lhs: v_ab, rhs: v_c },
                AirInst::Gep {
                    result: v_out_ptr,
                    ty: ty_ptr_rw,
                    source_elem_ty: Some(ty_f32),
                    base: v_out,
                    indices: vec![v_tid],
                },
                AirInst::Store { ptr: v_out_ptr, val: v_abc, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_1), Some(m_ro)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_1), Some(m_rw)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    air.metadata = md;
    air.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_shader(
        &air,
        "signed_and_2gib_gep_kernel",
        Some(ShaderStageKind::Compute),
        &CompileOptions::default(),
    )
    .expect("signed and +2 GiB GEP kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "signed_and_2gib_gep_kernel",
    );
    assert!(
        wgsl.contains("- 1u"),
        "expected negative GEP word subtraction (- 1u) in WGSL:\n{wgsl}"
    );
    assert!(
        wgsl.contains("+ 536870912u") && wgsl.contains("[536870912]"),
        "expected +2 GiB positive GEP word offsets (+ 536870912u and [536870912]) in WGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("- 536870912u") && !wgsl.contains("3758096384u"),
        "+2 GiB positive GEP offset must not wrap negative:\n{wgsl}"
    );
}

#[test]
fn outlined_helper_preserves_i64_hi_words_and_inlines_nested_i64_aggregates() {
    // Part 1: Outlined scalar `i64` helper (`>= 24` insts, called twice) must lower
    // `i64` params as `(lo: u32, hi: u32)` pairs and return `vec2<u32>`.
    let mut air = empty_air_module();
    let ty_void = air.types.len();
    air.types.push(AirType::Void);
    let ty_i1 = air.types.len();
    air.types.push(AirType::Int(1));
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_i64 = air.types.len();
    air.types.push(AirType::Int(64));
    let ty_ptr_rw = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let ty_kfn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_rw, ty_ptr_rw, ty_i32],
        vararg: false,
    });
    let ty_hfn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_i64,
        params: vec![ty_i64, ty_i64],
        vararg: false,
    });

    // Module values:
    // 0: kernel, 1: helper, 2: i32 0, 3: i32 1, 4: i32 2,
    // 5: i64 13, 6: i64 17, 7: i64 0x1_0000_0001
    air.module_values.push(AirValue { ty: ty_kfn, kind: AirValueKind::Function(0) });
    air.module_values.push(AirValue { ty: ty_hfn, kind: AirValueKind::Function(1) });
    air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) });
    air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) });
    air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) });
    air.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(13)) });
    air.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(17)) });
    air.module_values.push(AirValue {
        ty: ty_i64,
        kind: AirValueKind::Const(AirConst::Int(0x0000_0001_0000_0001u64)),
    });

    let base = air.module_values.len();

    // Helper: 26 instructions manipulating both low and high 32-bit halves + signed cmp.
    let mut h_locals = vec![
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(1) },
    ];
    let mut h_insts = Vec::new();
    let mut cur = base; // param a
    let b_param = base + 1;
    for step in 0..8usize {
        let v_add = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_add,
            ty: ty_i64,
            op: BinOp::Add,
            lhs: cur,
            rhs: if step % 2 == 0 { b_param } else { 7 },
        });
        let v_shl = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_shl,
            ty: ty_i64,
            op: BinOp::Shl,
            lhs: v_add,
            rhs: 5,
        });
        let v_shr = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_shr,
            ty: ty_i64,
            op: BinOp::LShr,
            lhs: v_add,
            rhs: 6,
        });
        let v_xor = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp {
            result: v_xor,
            ty: ty_i64,
            op: BinOp::Xor,
            lhs: v_shl,
            rhs: v_shr,
        });
        cur = v_xor;
    }
    let v_cmp = base + h_locals.len();
    h_locals.push(AirValue { ty: ty_i1, kind: AirValueKind::Inst });
    h_insts.push(AirInst::Cmp {
        result: v_cmp,
        ty: ty_i1,
        pred: CmpPred::ISlt,
        lhs: base,
        rhs: b_param,
    });
    let v_sel = base + h_locals.len();
    h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
    h_insts.push(AirInst::Select {
        result: v_sel,
        ty: ty_i64,
        cond: v_cmp,
        true_val: cur,
        false_val: b_param,
    });
    h_insts.push(AirInst::Ret { val: Some(v_sel) });

    // Kernel: loads two i64s, calls helper twice, stores resulting 64-bit value.
    let mut k_locals = vec![
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_k = |ty: TypeId| -> ValueId {
        let id = base + k_locals.len();
        k_locals.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let vp0 = push_k(ty_ptr_rw);
    let vp1 = push_k(ty_ptr_rw);
    let va = push_k(ty_i64);
    let vb = push_k(ty_i64);
    let vr1 = push_k(ty_i64);
    let vr2 = push_k(ty_i64);
    let vout = push_k(ty_ptr_rw);

    air.functions.push(AirFunction {
        name: "i64_helper_kernel".to_string(),
        value_id: 0,
        func_ty: ty_kfn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_rw, ty_ptr_rw, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: k_locals,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: vp0,
                    ty: ty_ptr_rw,
                    source_elem_ty: Some(ty_i64),
                    base,
                    indices: vec![base + 2],
                },
                AirInst::Gep {
                    result: vp1,
                    ty: ty_ptr_rw,
                    source_elem_ty: Some(ty_i64),
                    base: vp0,
                    indices: vec![3],
                },
                AirInst::Load { result: va, ty: ty_i64, ptr: vp0, align: 8 },
                AirInst::Load { result: vb, ty: ty_i64, ptr: vp1, align: 8 },
                AirInst::Call {
                    result: Some(vr1),
                    ty: ty_i64,
                    callee: 1,
                    args: vec![va, vb],
                },
                AirInst::Call {
                    result: Some(vr2),
                    ty: ty_i64,
                    callee: 1,
                    args: vec![vr1, va],
                },
                AirInst::Gep {
                    result: vout,
                    ty: ty_ptr_rw,
                    source_elem_ty: Some(ty_i64),
                    base: base + 1,
                    indices: vec![base + 2],
                },
                AirInst::Store { ptr: vout, val: vr2, align: 8 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    air.functions.push(AirFunction {
        name: "mix_i64_helper".to_string(),
        value_id: 1,
        func_ty: ty_hfn,
        ret_ty: ty_i64,
        param_tys: vec![ty_i64, ty_i64],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: h_locals,
        blocks: vec![AirBasicBlock { insts: h_insts }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_kfn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_1), Some(m_rw)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_1), Some(m_rw)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    air.metadata = md;
    air.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_shader(
        &air,
        "i64_helper_kernel",
        Some(ShaderStageKind::Compute),
        &CompileOptions::default(),
    )
    .expect("outlined i64 helper kernel must lower cleanly");
    assert!(
        !lowered.module.functions.is_empty(),
        "expected mix_i64_helper to be outlined as a Naga helper function"
    );
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, "i64_helper_kernel");
    assert!(
        wgsl.contains("p0_lo: u32, p0_hi: u32") && wgsl.contains("-> vec2<u32>"),
        "expected outlined i64 helper to pass (lo, hi) pairs and return vec2<u32>:\n{wgsl}"
    );

    // Part 2: A real multi-instruction helper whose signature returns a struct containing
    // an `i64` field must be kept inline (never selected for outlining).
    let mut air2 = air.clone();
    let ty_struct_i64 = air2.types.len();
    air2.types.push(AirType::Struct {
        name: Some("pair_i64".to_string()),
        fields: vec![ty_i64, ty_i32],
        packed: false,
    });
    let ty_sfn = air2.types.len();
    air2.types.push(AirType::Function {
        ret: ty_struct_i64,
        params: vec![ty_i64, ty_i64],
        vararg: false,
    });
    let v_undef_struct = air2.module_values.len();
    air2.module_values.push(AirValue {
        ty: ty_struct_i64,
        kind: AirValueKind::Const(AirConst::Undef),
    });
    air2.module_values[1].ty = ty_sfn;

    // Shift caller local IDs by +1 because we appended 1 module value (`v_undef_struct`).
    let base2 = air2.module_values.len();
    let mut s_locals = vec![
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(1) },
    ];
    let mut s_insts = Vec::new();
    let mut cur_s = base2;
    let b_param_s = base2 + 1;
    for _ in 0..8 {
        let v_add = base2 + s_locals.len();
        s_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        s_insts.push(AirInst::BinOp {
            result: v_add,
            ty: ty_i64,
            op: BinOp::Add,
            lhs: cur_s,
            rhs: b_param_s,
        });
        let v_shl = base2 + s_locals.len();
        s_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        s_insts.push(AirInst::BinOp {
            result: v_shl,
            ty: ty_i64,
            op: BinOp::Shl,
            lhs: v_add,
            rhs: 5,
        });
        let v_shr = base2 + s_locals.len();
        s_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        s_insts.push(AirInst::BinOp {
            result: v_shr,
            ty: ty_i64,
            op: BinOp::LShr,
            lhs: v_add,
            rhs: 6,
        });
        let v_xor = base2 + s_locals.len();
        s_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        s_insts.push(AirInst::BinOp {
            result: v_xor,
            ty: ty_i64,
            op: BinOp::Xor,
            lhs: v_shl,
            rhs: v_shr,
        });
        cur_s = v_xor;
    }
    let v_ins0 = base2 + s_locals.len();
    s_locals.push(AirValue { ty: ty_struct_i64, kind: AirValueKind::Inst });
    s_insts.push(AirInst::InsertValue {
        result: v_ins0,
        ty: ty_struct_i64,
        agg: v_undef_struct,
        elem: cur_s,
        indices: vec![0],
    });
    let v_ins1 = base2 + s_locals.len();
    s_locals.push(AirValue { ty: ty_struct_i64, kind: AirValueKind::Inst });
    s_insts.push(AirInst::InsertValue {
        result: v_ins1,
        ty: ty_struct_i64,
        agg: v_ins0,
        elem: 3,
        indices: vec![1],
    });
    s_insts.push(AirInst::Ret { val: Some(v_ins1) });

    air2.functions[1] = AirFunction {
        name: "struct_i64_helper".to_string(),
        value_id: 1,
        func_ty: ty_sfn,
        ret_ty: ty_struct_i64,
        param_tys: vec![ty_i64, ty_i64],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base2,
        local_values: s_locals,
        blocks: vec![AirBasicBlock { insts: s_insts }],
    };

    let mut k2_locals = vec![
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_k2 = |ty: TypeId| -> ValueId {
        let id = base2 + k2_locals.len();
        k2_locals.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let vp0_2 = push_k2(ty_ptr_rw);
    let vp1_2 = push_k2(ty_ptr_rw);
    let va_2 = push_k2(ty_i64);
    let vb_2 = push_k2(ty_i64);
    let vs1_2 = push_k2(ty_struct_i64);
    let vr1_2 = push_k2(ty_i64);
    let vs2_2 = push_k2(ty_struct_i64);
    let vr2_2 = push_k2(ty_i64);
    let vout_2 = push_k2(ty_ptr_rw);
    air2.functions[0].arg_value_base = base2;
    air2.functions[0].local_values = k2_locals;
    air2.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Gep {
                result: vp0_2,
                ty: ty_ptr_rw,
                source_elem_ty: Some(ty_i64),
                base: base2,
                indices: vec![base2 + 2],
            },
            AirInst::Gep {
                result: vp1_2,
                ty: ty_ptr_rw,
                source_elem_ty: Some(ty_i64),
                base: vp0_2,
                indices: vec![3],
            },
            AirInst::Load { result: va_2, ty: ty_i64, ptr: vp0_2, align: 8 },
            AirInst::Load { result: vb_2, ty: ty_i64, ptr: vp1_2, align: 8 },
            AirInst::Call {
                result: Some(vs1_2),
                ty: ty_struct_i64,
                callee: 1,
                args: vec![va_2, vb_2],
            },
            AirInst::ExtractValue {
                result: vr1_2,
                ty: ty_i64,
                agg: vs1_2,
                indices: vec![0],
            },
            AirInst::Call {
                result: Some(vs2_2),
                ty: ty_struct_i64,
                callee: 1,
                args: vec![vr1_2, va_2],
            },
            AirInst::ExtractValue {
                result: vr2_2,
                ty: ty_i64,
                agg: vs2_2,
                indices: vec![0],
            },
            AirInst::Gep {
                result: vout_2,
                ty: ty_ptr_rw,
                source_elem_ty: Some(ty_i64),
                base: base2 + 1,
                indices: vec![base2 + 2],
            },
            AirInst::Store { ptr: vout_2, val: vr2_2, align: 8 },
            AirInst::Ret { val: None },
        ],
    }];

    let prep = super::inline::prepare_program(&air2, 0)
        .expect("struct-nested i64 helper program must prepare cleanly");
    assert!(
        prep.helpers.is_empty(),
        "struct-nested i64 helper must be kept inline, not selected for outlining"
    );
}

#[test]
fn user_helper_with_bitop_name_preserves_i64_high_halves() {
    let mut air = empty_air_module();
    let ty_void = air.types.len();
    air.types.push(AirType::Void);
    let ty_i1 = air.types.len();
    air.types.push(AirType::Int(1));
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_i64 = air.types.len();
    air.types.push(AirType::Int(64));
    let ty_ptr_rw = air.types.len();
    air.types.push(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let ty_hfn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_i64,
        params: vec![ty_i64, ty_i64],
        vararg: false,
    });
    let ty_kfn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_rw, ty_ptr_rw, ty_i32],
        vararg: false,
    });

    // Module values: 0 = kernel, 1 = my_popcount_helper, 2..4 = i32 0,1,2, 5..7 = i64 consts
    air.module_values.push(AirValue { ty: ty_kfn, kind: AirValueKind::Function(0) });
    air.module_values.push(AirValue { ty: ty_hfn, kind: AirValueKind::Function(1) });
    for c in [0u64, 1, 2] {
        air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(c)) });
    }
    for c in [13u64, 7u64, 0u64] {
        air.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(c)) });
    }
    let c_i64_zero = 7usize;

    let base = air.module_values.len();
    let mut h_locals = vec![
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i64, kind: AirValueKind::Arg(1) },
    ];
    let mut h_insts = Vec::new();
    let mut cur = base;
    let b_param = base + 1;
    for _ in 0..8 {
        let v_add = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp { result: v_add, ty: ty_i64, op: BinOp::Add, lhs: cur, rhs: b_param });
        let v_shl = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp { result: v_shl, ty: ty_i64, op: BinOp::Shl, lhs: v_add, rhs: 5 });
        let v_shr = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp { result: v_shr, ty: ty_i64, op: BinOp::LShr, lhs: v_add, rhs: 6 });
        let v_xor = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_i64, kind: AirValueKind::Inst });
        h_insts.push(AirInst::BinOp { result: v_xor, ty: ty_i64, op: BinOp::Xor, lhs: v_shl, rhs: v_shr });
        cur = v_xor;
    }
    h_insts.push(AirInst::Ret { val: Some(cur) });

    let mut k_locals = vec![
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_rw, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_k = |ty: TypeId| -> ValueId {
        let id = base + k_locals.len();
        k_locals.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let vp0 = push_k(ty_ptr_rw);
    let vp1 = push_k(ty_ptr_rw);
    let va = push_k(ty_i64);
    let vb = push_k(ty_i64);
    let vr1 = push_k(ty_i64);
    let vr2 = push_k(ty_i64);
    let v_neg = push_k(ty_i1);
    let v_res = push_k(ty_i64);
    let vout = push_k(ty_ptr_rw);

    air.functions.push(AirFunction {
        name: "popcount_helper_kernel".to_string(),
        value_id: 0,
        func_ty: ty_kfn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_rw, ty_ptr_rw, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: k_locals,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep { result: vp0, ty: ty_ptr_rw, source_elem_ty: Some(ty_i64), base, indices: vec![base + 2] },
                AirInst::Gep { result: vp1, ty: ty_ptr_rw, source_elem_ty: Some(ty_i64), base: vp0, indices: vec![3] },
                AirInst::Load { result: va, ty: ty_i64, ptr: vp0, align: 8 },
                AirInst::Load { result: vb, ty: ty_i64, ptr: vp1, align: 8 },
                AirInst::Call { result: Some(vr1), ty: ty_i64, callee: 1, args: vec![va, vb] },
                AirInst::Call { result: Some(vr2), ty: ty_i64, callee: 1, args: vec![vr1, vb] },
                AirInst::Cmp { result: v_neg, ty: ty_i1, pred: CmpPred::ISlt, lhs: vr2, rhs: c_i64_zero },
                AirInst::Select { result: v_res, ty: ty_i64, cond: v_neg, true_val: vr1, false_val: vr2 },
                AirInst::Gep { result: vout, ty: ty_ptr_rw, source_elem_ty: Some(ty_i64), base: base + 1, indices: vec![base + 2] },
                AirInst::Store { ptr: vout, val: v_res, align: 8 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    air.functions.push(AirFunction {
        name: "my_popcount_helper".to_string(),
        value_id: 1,
        func_ty: ty_hfn,
        ret_ty: ty_i64,
        param_tys: vec![ty_i64, ty_i64],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: h_locals,
        blocks: vec![AirBasicBlock { insts: h_insts }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_kfn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_1), Some(m_rw)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_1), Some(m_rw)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let empty_md = add_md(AirMd::Node(vec![]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty_md), Some(args_md)]));
    air.metadata = md;
    air.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_shader(
        &air,
        "popcount_helper_kernel",
        Some(ShaderStageKind::Compute),
        &CompileOptions::default(),
    )
    .expect("my_popcount_helper kernel must lower cleanly");
    assert!(
        !lowered.module.functions.is_empty(),
        "expected my_popcount_helper to be outlined"
    );
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        "popcount_helper_kernel",
    );
    // Both call sites must pass the real loaded high word for `vb` (second i64 arg), never `0u`.
    let call_lines: Vec<&str> = wgsl
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            !t.starts_with("fn ") && t.contains("air_fn_0_my_popcount_helper(")
        })
        .collect();
    assert_eq!(
        call_lines.len(),
        2,
        "expected 2 calls to outlined air_fn_0_my_popcount_helper:\n{wgsl}"
    );
    for line in &call_lines {
        assert!(
            !line.contains(", 0u)"),
            "second i64 arg to user helper named my_popcount_helper must preserve its high word:\n{wgsl}"
        );
    }
    // Signed i64 `< 0` on the helper return value must inspect the signed high word (`bitcast<i32>`),
    // not treat the return value as provably-zero high half.
    assert!(
        wgsl.contains("bitcast<i32>("),
        "signed comparison on my_popcount_helper i64 return must inspect signed high word:\n{wgsl}"
    );
}

#[test]
fn duplicate_fragment_color_input_slot_is_rejected() {
    let mut air = empty_air_module();
    let ty_i32 = air.types.len();
    air.types.push(AirType::Int(32));
    let ty_f32 = air.types.len();
    air.types.push(AirType::Float);
    let ty_v4f = air.types.len();
    air.types.push(AirType::Vector { elem: ty_f32, len: 4 });
    let ty_fn = air.types.len();
    air.types.push(AirType::Function {
        ret: ty_v4f,
        params: vec![ty_v4f, ty_v4f],
        vararg: false,
    });

    air.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) });
    air.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) });

    let base = air.module_values.len();
    let v_sum = base + 2;
    air.functions.push(AirFunction {
        name: "dup_color_in_fs".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_v4f,
        param_tys: vec![ty_v4f, ty_v4f],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_v4f, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_v4f, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_v4f, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_sum,
                    ty: ty_v4f,
                    op: BinOp::FAdd,
                    lhs: base,
                    rhs: base + 1,
                },
                AirInst::Ret { val: Some(v_sum) },
            ],
        }],
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_rt = add_md(AirMd::String("air.render_target".to_string()));
    let m_out = add_md(AirMd::Node(vec![Some(m_rt), Some(m_0)]));
    let outs_md = add_md(AirMd::Node(vec![Some(m_out)]));
    // Both arg 0 and arg 1 bind `[[color(0)]]`.
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_rt), Some(m_0)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_rt), Some(m_0)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(outs_md), Some(args_md)]));
    air.metadata = md;
    air.named_metadata.insert("air.fragment".to_string(), vec![root]);

    let err = lower_shader(
        &air,
        "dup_color_in_fs",
        Some(ShaderStageKind::Fragment),
        &CompileOptions::default(),
    )
    .expect_err("duplicate [[color(0)]] input attachment must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("duplicate fragment color input attachment index 0"),
        "unexpected error message: {msg}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_spv_control_barrier_semantics(words: &[u32]) -> Vec<u32> {
    // Map OpConstant (43) scalar u32 result_id -> constant value.
    let mut const_u32: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut semantics = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V stream");
        if op == 43 && wc == 4 {
            const_u32.insert(words[i + 2], words[i + 3]);
        } else if op == 224 && wc == 4 {
            // OpControlBarrier Execution Scope, Memory Scope, Memory Semantics
            if let Some(&sem) = const_u32.get(&words[i + 3]) {
                semantics.push(sem);
            }
        }
        i += wc;
    }
    semantics
}

#[cfg(not(target_arch = "wasm32"))]
fn spv_binding_has_non_writable(words: &[u32], target_binding: u32) -> bool {
    let mut var_binding: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut non_writable_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut var_ptr_ty: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut ptr_pointee: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V stream");
        match op {
            // OpDecorate target decoration [literals...]
            71 if wc >= 3 => {
                let target = words[i + 1];
                let dec = words[i + 2];
                if dec == 33 && wc >= 4 {
                    // Binding
                    var_binding.insert(target, words[i + 3]);
                } else if dec == 24 {
                    // NonWritable
                    non_writable_ids.insert(target);
                }
            }
            // OpMemberDecorate struct_ty member decoration [literals...]
            72 if wc >= 4 => {
                let struct_ty = words[i + 1];
                let dec = words[i + 3];
                if dec == 24 {
                    non_writable_ids.insert(struct_ty);
                }
            }
            // OpTypePointer result_id storage_class pointee_ty
            32 if wc == 4 => {
                ptr_pointee.insert(words[i + 1], words[i + 3]);
            }
            // OpVariable result_ty result_id storage_class [init]
            59 if wc >= 4 => {
                var_ptr_ty.insert(words[i + 2], words[i + 1]);
            }
            _ => {}
        }
        i += wc;
    }
    var_binding.iter().any(|(&var_id, &b)| {
        if b != target_binding {
            return false;
        }
        if non_writable_ids.contains(&var_id) {
            return true;
        }
        var_ptr_ty
            .get(&var_id)
            .and_then(|pty| ptr_pointee.get(pty))
            .is_some_and(|st| non_writable_ids.contains(st))
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn has_any_spv_atomic_op(words: &[u32]) -> bool {
    collect_spv_opcodes(words)
        .into_iter()
        .any(|op| (227..=243).contains(&op))
}

#[test]
fn spirv_omits_integer_division_zero_checks() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr, ty_ptr, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
    ];
    let base = m.module_values.len();
    let (a_in, a_out, a_tid) = (base, base + 1, base + 2);
    let (v_pa, v_pb, v_a, v_b, v_ud, v_ur, v_sd, v_sr, v_s0, v_s1, v_sum, v_po) = (
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
        base + 9,
        base + 10,
        base + 11,
        base + 12,
        base + 13,
        base + 14,
    );
    let mut local_values = vec![
        AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    for ty in [
        ty_ptr, ty_ptr, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
        ty_ptr,
    ] {
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
    }
    m.functions.push(AirFunction {
        name: "int_div_rem_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr, ty_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_pa,
                    ty: ty_ptr,
                    source_elem_ty: Some(ty_i32),
                    base: a_in,
                    indices: vec![a_tid],
                },
                AirInst::Gep {
                    result: v_pb,
                    ty: ty_ptr,
                    source_elem_ty: Some(ty_i32),
                    base: v_pa,
                    indices: vec![2],
                },
                AirInst::Load { result: v_a, ty: ty_i32, ptr: v_pa, align: 4 },
                AirInst::Load { result: v_b, ty: ty_i32, ptr: v_pb, align: 4 },
                AirInst::BinOp { result: v_ud, ty: ty_i32, op: BinOp::UDiv, lhs: v_a, rhs: v_b },
                AirInst::BinOp { result: v_ur, ty: ty_i32, op: BinOp::URem, lhs: v_a, rhs: v_b },
                AirInst::BinOp { result: v_sd, ty: ty_i32, op: BinOp::SDiv, lhs: v_a, rhs: v_b },
                AirInst::BinOp { result: v_s0, ty: ty_i32, op: BinOp::Add, lhs: v_ud, rhs: v_ur },
                AirInst::BinOp { result: v_sum, ty: ty_i32, op: BinOp::Add, lhs: v_s0, rhs: v_sd },
                AirInst::Gep {
                    result: v_po,
                    ty: ty_ptr,
                    source_elem_ty: Some(ty_i32),
                    base: a_out,
                    indices: vec![a_tid],
                },
                AirInst::Store { ptr: v_po, val: v_sum, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let _ = (v_sr, v_s1);
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "int_div_rem_kernel", &CompileOptions::default())
        .expect("int div/rem kernel must lower cleanly");
    let _ = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("to_spirv");
        let ops = collect_spv_opcodes(&words);
        assert!(ops.contains(&134), "expected OpUDiv (134) in SPIR-V");
        assert!(ops.contains(&135), "expected OpSDiv (135) in SPIR-V");
        assert!(ops.contains(&137), "expected OpUMod (137) in SPIR-V");
        assert!(
            !ops.contains(&57) && !ops.contains(&169) && !ops.contains(&170),
            "Vulkan SPIR-V must omit OpFunctionCall (57) / OpSelect (169) / OpIEqual (170) int-div zero checks: {ops:?}"
        );

        // Control: enabling emit_int_div_checks injects wrapped OpFunctionCall + OpSelect + OpIEqual guards.
        let ctrl_opts = naga::back::spv::Options {
            lang_version: (1, 5),
            emit_int_div_checks: true,
            ..Default::default()
        };
        let pipe = naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: lowered.entry_point.clone(),
        };
        let ctrl_words = naga::back::spv::write_vec(
            &lowered.module,
            &lowered.module_info,
            &ctrl_opts,
            Some(&pipe),
        )
        .expect("control spirv emit");
        let ctrl_ops = collect_spv_opcodes(&ctrl_words);
        assert!(
            ctrl_ops.iter().filter(|&&o| o == 57).count() >= 3
                && ctrl_ops.contains(&169)
                && ctrl_ops.contains(&170),
            "control emit_int_div_checks=true must inject wrapped div/mod guard helpers"
        );
    }
}

fn build_workgroup_mem_barrier_module(kernel_name: &str, barrier_flags: u64) -> AirModule {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_dev = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_ptr_tg = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 3,
        },
    );
    let ty_fn_k = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_ptr_tg, ty_i32],
            vararg: false,
        },
    );
    let ty_fn_bar = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_i32, ty_i32, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_fn_bar, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(barrier_flags)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(5)) },
    ];
    let mv_len = m.module_values.len();
    let (v_buf, v_tg, v_tid) = (mv_len, mv_len + 1, mv_len + 2);
    let (v_tg_p, v_other, v_tg_p2, v_ld, v_out_p) = (
        mv_len + 3,
        mv_len + 4,
        mv_len + 5,
        mv_len + 6,
        mv_len + 7,
    );
    m.functions.push(AirFunction {
        name: kernel_name.to_string(),
        value_id: 0,
        func_ty: ty_fn_k,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_dev, ty_ptr_tg, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: mv_len,
        local_values: vec![
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr_tg, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_ptr_tg, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_tg, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_tg_p,
                    ty: ty_ptr_tg,
                    source_elem_ty: Some(ty_i32),
                    base: v_tg,
                    indices: vec![v_tid],
                },
                AirInst::Store { ptr: v_tg_p, val: v_tid, align: 4 },
                AirInst::Call {
                    result: None,
                    ty: ty_void,
                    callee: 1,
                    args: vec![6, 7, 3],
                },
                AirInst::BinOp { result: v_other, ty: ty_i32, op: BinOp::Xor, lhs: v_tid, rhs: 3 },
                AirInst::Gep {
                    result: v_tg_p2,
                    ty: ty_ptr_tg,
                    source_elem_ty: Some(ty_i32),
                    base: v_tg,
                    indices: vec![v_other],
                },
                AirInst::Load { result: v_ld, ty: ty_i32, ptr: v_tg_p2, align: 4 },
                AirInst::Gep {
                    result: v_out_p,
                    ty: ty_ptr_dev,
                    source_elem_ty: Some(ty_i32),
                    base: v_buf,
                    indices: vec![v_tid],
                },
                AirInst::Store { ptr: v_out_p, val: v_ld, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    m.functions.push(AirFunction {
        name: "air.wg.barrier".to_string(),
        value_id: 1,
        func_ty: ty_fn_bar,
        ret_ty: ty_void,
        param_tys: vec![ty_i32, ty_i32, ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: mv_len,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn_k, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 5 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_3),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m
}

#[test]
fn workgroup_barrier_memory_semantics_match_flags_and_workgroup_mem() {
    const SPV_MEM_UNIFORM: u32 = 0x0040;
    const SPV_MEM_WORKGROUP: u32 = 0x0100;
    const SPV_MEM_IMAGE: u32 = 0x0800;

    // 1. flags=2 (mem_threadgroup) WITH workgroup memory: WorkgroupMemory ONLY, no UniformMemory.
    let m_f2_wg = build_workgroup_mem_barrier_module("wg_bar_f2", 2);
    let l_f2_wg = lower_kernel(&m_f2_wg, "wg_bar_f2", &CompileOptions::default()).unwrap();
    let wgsl_f2_wg = assert_valid_wgsl_and_spirv(&l_f2_wg, naga::ShaderStage::Compute, "wg_bar_f2");
    assert!(wgsl_f2_wg.contains("workgroupBarrier();"));
    assert!(
        !wgsl_f2_wg.contains("storageBarrier();") && !wgsl_f2_wg.contains("textureBarrier();"),
        "flags=2 with workgroup mem must omit storageBarrier/textureBarrier:\n{wgsl_f2_wg}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sems = collect_spv_control_barrier_semantics(&crate::to_spirv(&l_f2_wg).unwrap());
        assert_eq!(sems.len(), 1);
        assert_ne!(sems[0] & SPV_MEM_WORKGROUP, 0);
        assert_eq!(sems[0] & SPV_MEM_UNIFORM, 0, "flags=2 with wg mem must omit UniformMemory");
        assert_eq!(sems[0] & SPV_MEM_IMAGE, 0);
    }

    // 2. flags=2 WITHOUT workgroup memory: keeps UniformMemory for device-memory reductions.
    let m_f2_nowg = build_device_only_barrier_module("nowg_bar_f2", 2);
    let l_f2_nowg = lower_kernel(&m_f2_nowg, "nowg_bar_f2", &CompileOptions::default()).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sems = collect_spv_control_barrier_semantics(&crate::to_spirv(&l_f2_nowg).unwrap());
        assert_eq!(sems.len(), 1);
        assert_ne!(sems[0] & SPV_MEM_WORKGROUP, 0);
        assert_ne!(
            sems[0] & SPV_MEM_UNIFORM,
            0,
            "flags=2 without wg mem must preserve UniformMemory"
        );
    }

    // 3. flags=1 (mem_device) and flags=3 (mem_device | mem_threadgroup) WITH workgroup mem:
    //    must include BOTH WorkgroupMemory and UniformMemory.
    for (name, flags) in [("wg_bar_f1", 1u64), ("wg_bar_f3", 3u64)] {
        let m = build_workgroup_mem_barrier_module(name, flags);
        let l = lower_kernel(&m, name, &CompileOptions::default()).unwrap();
        let wgsl = assert_valid_wgsl_and_spirv(&l, naga::ShaderStage::Compute, name);
        assert!(wgsl.contains("workgroupBarrier();") && wgsl.contains("storageBarrier();"));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sems = collect_spv_control_barrier_semantics(&crate::to_spirv(&l).unwrap());
            assert_eq!(sems.len(), 1);
            assert_ne!(sems[0] & SPV_MEM_WORKGROUP, 0);
            assert_ne!(sems[0] & SPV_MEM_UNIFORM, 0);
            assert_eq!(sems[0] & SPV_MEM_IMAGE, 0);
        }
    }

    // 4. flags=4 (mem_texture) WITH workgroup mem: WorkgroupMemory + ImageMemory, no UniformMemory.
    let m_f4 = build_workgroup_mem_barrier_module("wg_bar_f4", 4);
    let l_f4 = lower_kernel(&m_f4, "wg_bar_f4", &CompileOptions::default()).unwrap();
    let wgsl_f4 = assert_valid_wgsl_and_spirv(&l_f4, naga::ShaderStage::Compute, "wg_bar_f4");
    assert!(wgsl_f4.contains("workgroupBarrier();") && wgsl_f4.contains("textureBarrier();"));
    assert!(
        !wgsl_f4.contains("storageBarrier();"),
        "flags=4 with wg mem must omit storageBarrier:\n{wgsl_f4}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sems = collect_spv_control_barrier_semantics(&crate::to_spirv(&l_f4).unwrap());
        assert_eq!(sems.len(), 1);
        assert_ne!(sems[0] & SPV_MEM_WORKGROUP, 0);
        assert_eq!(sems[0] & SPV_MEM_UNIFORM, 0);
        assert_ne!(sems[0] & SPV_MEM_IMAGE, 0);
    }
}

#[test]
fn storage_buffer_readonly_inference_handles_unwritten_written_and_multi_origin() {
    // 3 device i32* args (all declared air.read_write in AIR metadata):
    //   buf0: read-only (never written) -> inferred read_only + SPIR-V NonWritable
    //   buf1 & buf2: selected via Select (PtrBase::Multi) and written -> BOTH stay writable
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr, ty_ptr, ty_ptr, ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
    ];
    let base = m.module_values.len();
    let (a_b0, a_b1, a_b2, a_tid) = (base, base + 1, base + 2, base + 3);
    let (v_p0, v_val, v_cmp, v_sel, v_dst) = (base + 4, base + 5, base + 6, base + 7, base + 8);
    m.functions.push(AirFunction {
        name: "ro_inference_multi_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr, ty_ptr, ty_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(2) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_p0,
                    ty: ty_ptr,
                    source_elem_ty: Some(ty_i32),
                    base: a_b0,
                    indices: vec![a_tid],
                },
                AirInst::Load { result: v_val, ty: ty_i32, ptr: v_p0, align: 4 },
                AirInst::Cmp { result: v_cmp, ty: ty_i1, pred: CmpPred::IEq, lhs: a_tid, rhs: 1 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_ptr,
                    cond: v_cmp,
                    true_val: a_b1,
                    false_val: a_b2,
                },
                AirInst::Gep {
                    result: v_dst,
                    ty: ty_ptr,
                    source_elem_ty: Some(ty_i32),
                    base: v_sel,
                    indices: vec![a_tid],
                },
                AirInst::Store { ptr: v_dst, val: v_val, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_3 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![
        Some(m_2), Some(m_buf), Some(m_loc), Some(m_2), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "ro_inference_multi_kernel", &CompileOptions::default())
        .expect("ro inference kernel must lower cleanly");
    let b0 = lowered.bindings.iter().find(|b| b.binding == 0).unwrap();
    let b1 = lowered.bindings.iter().find(|b| b.binding == 1).unwrap();
    let b2 = lowered.bindings.iter().find(|b| b.binding == 2).unwrap();
    assert!(b0.read_only, "unwritten device T* buf0 must be inferred read_only");
    assert!(!b1.read_only, "multi-written device T* buf1 must stay writable");
    assert!(!b2.read_only, "multi-written device T* buf2 must stay writable");

    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("var<storage> buf_0") || wgsl.contains("var<storage, read> buf_0"),
        "buf_0 must be read-only storage in WGSL:\n{wgsl}"
    );
    assert!(wgsl.contains("var<storage, read_write> buf_1"));
    assert!(wgsl.contains("var<storage, read_write> buf_2"));

    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("to_spirv");
        assert!(
            spv_binding_has_non_writable(&words, 0),
            "SPIR-V must decorate unwritten device T* buf0 with NonWritable"
        );
        assert!(
            !spv_binding_has_non_writable(&words, 1),
            "SPIR-V must NOT decorate multi-written buf1 with NonWritable"
        );
        assert!(
            !spv_binding_has_non_writable(&words, 2),
            "SPIR-V must NOT decorate multi-written buf2 with NonWritable"
        );
    }

    // Verify unknown write provenance (e.g. IntToPtr store) forces conservative writability
    // on an unwritten `device T*` buffer so read_only is never inferred unsoundly.
    let mut m_unk = empty_air_module();
    let ty_void = push_ty(&mut m_unk, AirType::Void);
    let ty_i32 = push_ty(&mut m_unk, AirType::Int(32));
    let ty_ptr = push_ty(
        &mut m_unk,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m_unk,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr, ty_i32],
            vararg: false,
        },
    );
    m_unk.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
    ];
    let ub = m_unk.module_values.len();
    let (ua_b0, ua_tid, uv_ld, uv_p) = (ub, ub + 1, ub + 2, ub + 3);
    m_unk.functions.push(AirFunction {
        name: "unknown_prov_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: ub,
        local_values: vec![
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Load { result: uv_ld, ty: ty_i32, ptr: ua_b0, align: 4 },
                AirInst::Cast {
                    result: uv_p,
                    ty: ty_ptr,
                    op: CastOp::IntToPtr,
                    operand: ua_tid,
                },
                AirInst::Store { ptr: uv_p, val: uv_ld, align: 4 },
                AirInst::Ret { val: None },
            ],
        }],
    });
    let mut umd = Vec::new();
    let mut uadd_md = |x: AirMd| -> MdId {
        let id = umd.len();
        umd.push(x);
        id
    };
    let um_fn = uadd_md(AirMd::Value { ty: ty_fn, val: 0 });
    let um_0 = uadd_md(AirMd::Value { ty: ty_i32, val: 1 });
    let um_1 = uadd_md(AirMd::Value { ty: ty_i32, val: 2 });
    let um_buf = uadd_md(AirMd::String("air.buffer".to_string()));
    let um_loc = uadd_md(AirMd::String("air.location_index".to_string()));
    let um_rw = uadd_md(AirMd::String("air.read_write".to_string()));
    let um_as = uadd_md(AirMd::String("air.address_space".to_string()));
    let um_tid = uadd_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let uempty = uadd_md(AirMd::Node(vec![]));
    let ua0 = uadd_md(AirMd::Node(vec![
        Some(um_0), Some(um_buf), Some(um_loc), Some(um_0), Some(um_rw), Some(um_as), Some(um_1),
    ]));
    let ua1 = uadd_md(AirMd::Node(vec![Some(um_1), Some(um_tid)]));
    let uargs = uadd_md(AirMd::Node(vec![Some(ua0), Some(ua1)]));
    let uroot = uadd_md(AirMd::Node(vec![Some(um_fn), Some(uempty), Some(uargs)]));
    m_unk.metadata = umd;
    m_unk.named_metadata.insert("air.kernel".to_string(), vec![uroot]);

    let meta_unk = parse_air_entry(&m_unk, "unknown_prov_kernel", None).unwrap();
    let fc_unk = BTreeMap::new();
    let helpers_unk = BTreeMap::new();
    let opts_unk = CompileOptions::default();
    let ctx_unk = LowerCtx::new(
        &m_unk,
        &m_unk.functions[0],
        &helpers_unk,
        &meta_unk,
        &fc_unk,
        &opts_unk,
    )
    .unwrap();
    let usage_unk = ctx_unk.prescan_memory_usage();
    assert!(
        usage_unk.has_unknown_write_provenance,
        "IntToPtr store must set has_unknown_write_provenance so unwritten device T* stays writable"
    );
}

fn build_subword_vec_copy_module(
    kernel_name: &str,
    elem_ty_kind: AirType,
    vec_len: u32,
    use_shifted_byte_gep: bool,
    store_align: u32,
    const_byte_offset: Option<u64>,
) -> AirModule {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_elem = push_ty(&mut m, elem_ty_kind);
    let ty_val = if vec_len == 1 {
        ty_elem
    } else {
        push_ty(&mut m, AirType::Vector { elem: ty_elem, len: vec_len })
    };
    let ty_ptr_val = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_val),
            addr_space: 1,
        },
    );
    let ty_ptr_i8 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i8),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_val, ty_ptr_val, ty_i32],
            vararg: false,
        },
    );
    let shift_amt = if use_shifted_byte_gep {
        let (sz, _) = m.type_layout(ty_val, 0).unwrap();
        u64::from(sz.trailing_zeros())
    } else {
        0
    };
    let extra_off = const_byte_offset.unwrap_or(0);
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(shift_amt)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(extra_off)) },
    ];
    let base = m.module_values.len();
    let (a_in, a_out, a_tid) = (base, base + 1, base + 2);
    let (v_off, v_in_p, v_ld, v_out_raw, v_out_p) =
        (base + 3, base + 4, base + 5, base + 6, base + 7);
    let mut insts = Vec::new();
    let mut local_values = vec![
        AirValue { ty: ty_ptr_val, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_val, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_val, kind: AirValueKind::Inst },
        AirValue { ty: ty_val, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_i8, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_val, kind: AirValueKind::Inst },
    ];
    if const_byte_offset.is_some() {
        insts.push(AirInst::Gep {
            result: v_in_p,
            ty: ty_ptr_val,
            source_elem_ty: Some(ty_val),
            base: a_in,
            indices: vec![a_tid],
        });
        insts.push(AirInst::Load { result: v_ld, ty: ty_val, ptr: v_in_p, align: 4 });
        insts.push(AirInst::Cast {
            result: v_out_raw,
            ty: ty_ptr_i8,
            op: CastOp::BitCast,
            operand: a_out,
        });
        insts.push(AirInst::Gep {
            result: v_out_p,
            ty: ty_ptr_i8,
            source_elem_ty: Some(ty_i8),
            base: v_out_raw,
            indices: vec![5],
        });
        local_values[7].ty = ty_ptr_i8;
        insts.push(AirInst::Store { ptr: v_out_p, val: v_ld, align: store_align });
    } else if use_shifted_byte_gep {
        insts.push(AirInst::BinOp {
            result: v_off,
            ty: ty_i32,
            op: BinOp::Shl,
            lhs: a_tid,
            rhs: 4,
        });
        insts.push(AirInst::Gep {
            result: v_in_p,
            ty: ty_ptr_i8,
            source_elem_ty: Some(ty_i8),
            base: a_in,
            indices: vec![v_off],
        });
        local_values[4].ty = ty_ptr_i8;
        insts.push(AirInst::Load { result: v_ld, ty: ty_val, ptr: v_in_p, align: store_align });
        insts.push(AirInst::Gep {
            result: v_out_p,
            ty: ty_ptr_i8,
            source_elem_ty: Some(ty_i8),
            base: a_out,
            indices: vec![v_off],
        });
        local_values[7].ty = ty_ptr_i8;
        insts.push(AirInst::Store { ptr: v_out_p, val: v_ld, align: store_align });
    } else if store_align == 1 && vec_len > 1 {
        // Dynamic unaligned byte GEP (`gep i8, out, tid`) with align 1.
        insts.push(AirInst::Gep {
            result: v_in_p,
            ty: ty_ptr_val,
            source_elem_ty: Some(ty_val),
            base: a_in,
            indices: vec![a_tid],
        });
        insts.push(AirInst::Load { result: v_ld, ty: ty_val, ptr: v_in_p, align: 4 });
        insts.push(AirInst::Gep {
            result: v_out_p,
            ty: ty_ptr_i8,
            source_elem_ty: Some(ty_i8),
            base: a_out,
            indices: vec![a_tid],
        });
        local_values[7].ty = ty_ptr_i8;
        insts.push(AirInst::Store { ptr: v_out_p, val: v_ld, align: 1 });
    } else {
        insts.push(AirInst::Gep {
            result: v_in_p,
            ty: ty_ptr_val,
            source_elem_ty: Some(ty_val),
            base: a_in,
            indices: vec![a_tid],
        });
        insts.push(AirInst::Load { result: v_ld, ty: ty_val, ptr: v_in_p, align: store_align });
        insts.push(AirInst::Gep {
            result: v_out_p,
            ty: ty_ptr_val,
            source_elem_ty: Some(ty_val),
            base: a_out,
            indices: vec![a_tid],
        });
        insts.push(AirInst::Store { ptr: v_out_p, val: v_ld, align: store_align });
    }
    insts.push(AirInst::Ret { val: None });
    m.functions.push(AirFunction {
        name: kernel_name.to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_val, ty_ptr_val, ty_i32],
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
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);
    m
}

#[test]
fn aligned_subword_vector_loads_and_stores_coalesce_without_atomics() {
    let cases = [
        ("copy_v4i8_typed", AirType::Int(8), 4, false, 4),
        ("copy_v4i8_shl", AirType::Int(8), 4, true, 0),
        ("copy_v8i8_typed", AirType::Int(8), 8, false, 8),
        ("copy_v2i16_typed", AirType::Int(16), 2, false, 4),
        ("copy_v4i16_typed", AirType::Int(16), 4, false, 8),
        ("copy_v2f16_typed", AirType::Half, 2, false, 4),
        ("copy_v4f16_typed", AirType::Half, 4, false, 8),
        ("copy_v4f16_shl", AirType::Half, 4, true, 0),
    ];
    for (name, elem_ty, len, shifted, align) in cases {
        let m = build_subword_vec_copy_module(name, elem_ty, len, shifted, align, None);
        let lowered = lower_kernel(&m, name, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("{name} must lower cleanly: {e}"));
        let b0 = lowered.bindings.iter().find(|b| b.binding == 0).unwrap();
        let b1 = lowered.bindings.iter().find(|b| b.binding == 1).unwrap();
        assert!(b0.read_only && !b0.atomic, "{name}: buf0 must be read_only non-atomic: {b0:?}");
        assert!(!b1.read_only && !b1.atomic, "{name}: buf1 must be read_write non-atomic: {b1:?}");
        let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, name);
        assert!(
            !wgsl.contains("atomic"),
            "{name}: 4B-aligned full-word vector copy must emit zero atomics:\n{wgsl}"
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            let words = crate::to_spirv(&lowered).expect("to_spirv");
            assert!(
                !has_any_spv_atomic_op(&words),
                "{name}: SPIR-V must emit zero OpAtomic* instructions"
            );
        }
    }
}

#[test]
fn unaligned_and_scalar_subword_stores_keep_atomic_fallback() {
    let cases = [
        ("store_scalar_i8", AirType::Int(8), 1, 1, None),
        ("store_scalar_i16", AirType::Int(16), 1, 2, None),
        ("store_scalar_f16", AirType::Half, 1, 2, None),
        ("store_v3i8_partial", AirType::Int(8), 3, 4, None),
        ("store_v4i8_unaligned_dyn", AirType::Int(8), 4, 1, None),
        // Constant odd offset (+2) must stay atomic even if align=4 is passed.
        ("store_v4i8_const_misaligned", AirType::Int(8), 4, 4, Some(2)),
    ];
    for (name, elem_ty, len, align, const_off) in cases {
        let m = build_subword_vec_copy_module(name, elem_ty, len, false, align, const_off);
        let lowered = lower_kernel(&m, name, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("{name} must lower cleanly: {e}"));
        let b1 = lowered.bindings.iter().find(|b| b.binding == 1).unwrap();
        assert!(
            !b1.read_only && b1.atomic,
            "{name}: partial/unaligned subword store must force atomic_roots: {b1:?}"
        );
        let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, name);
        assert!(
            wgsl.contains("atomicAnd(") && wgsl.contains("atomicOr("),
            "{name}: must emit atomicAnd+atomicOr masked RMW:\n{wgsl}"
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            let words = crate::to_spirv(&lowered).expect("to_spirv");
            let ops = collect_spv_opcodes(&words);
            assert!(
                ops.contains(&240) && ops.contains(&241),
                "{name}: SPIR-V must emit OpAtomicAnd (240) and OpAtomicOr (241), got: {ops:?}"
            );
        }
    }
}

#[test]
fn pointer_bearing_aggregate_alloca_load_and_memcpy_preserve_write_and_atomic_provenance() {
    // 1. Copy `{ ptr addrspace(1) }` between two allocas via aggregate load/store, combine with
    //    a coalesced 4B-aligned `<4 x i8>` store on `%b`, and write scalar `i8` through the
    //    loaded pointer. `%b` must stay writable AND atomic (never read_only, never non-atomic RMW).
    {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i8 = push_ty(&mut m, AirType::Int(8));
        let ty_v4i8 = push_ty(&mut m, AirType::Vector { elem: ty_i8, len: 4 });
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_ptr_dev = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_i8),
                addr_space: 1,
            },
        );
        let ty_ptr_v4 = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_v4i8),
                addr_space: 1,
            },
        );
        let ty_wrap = push_ty(
            &mut m,
            AirType::Struct {
                name: Some("PtrWrap".to_string()),
                fields: vec![ty_ptr_dev],
                packed: false,
            },
        );
        let ty_ptr_local = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_wrap),
                addr_space: 0,
            },
        );
        let ty_fn = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_dev, ty_ptr_dev, ty_i32],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
            AirValue { ty: ty_wrap, kind: AirValueKind::Const(AirConst::Undef) },
            AirValue { ty: ty_v4i8, kind: AirValueKind::Const(AirConst::Null) },
            AirValue { ty: ty_i8, kind: AirValueKind::Const(AirConst::Int(1)) },
        ];
        let base = m.module_values.len();
        let (a_b0, a_b1, a_tid) = (base, base + 1, base + 2);
        let (v_y, v_x, v_w0, v_copy, v_dest, v_b1_v4, v_b1_p, v_dst_p) = (
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
            base + 8,
            base + 9,
            base + 10,
        );
        m.functions.push(AirFunction {
            name: "agg_alloca_ptr_load_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev, ty_ptr_dev, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
                AirValue { ty: ty_ptr_local, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_local, kind: AirValueKind::Inst },
                AirValue { ty: ty_wrap, kind: AirValueKind::Inst },
                AirValue { ty: ty_wrap, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_v4, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_v4, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Alloca { result: v_y, ty: ty_ptr_local, alloc_ty: ty_wrap, count: 2 },
                    AirInst::Alloca { result: v_x, ty: ty_ptr_local, alloc_ty: ty_wrap, count: 2 },
                    AirInst::InsertValue { result: v_w0, ty: ty_wrap, agg: 4, elem: a_b1, indices: vec![0] },
                    AirInst::Store { ptr: v_y, val: v_w0, align: 8 },
                    AirInst::Load { result: v_copy, ty: ty_wrap, ptr: v_y, align: 8 },
                    AirInst::Store { ptr: v_x, val: v_copy, align: 8 },
                    AirInst::Load { result: v_dest, ty: ty_ptr_dev, ptr: v_x, align: 8 },
                    AirInst::Cast { result: v_b1_v4, ty: ty_ptr_v4, op: CastOp::BitCast, operand: a_b1 },
                    AirInst::Gep {
                        result: v_b1_p,
                        ty: ty_ptr_v4,
                        source_elem_ty: Some(ty_v4i8),
                        base: v_b1_v4,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_b1_p, val: 5, align: 4 },
                    AirInst::Gep {
                        result: v_dst_p,
                        ty: ty_ptr_dev,
                        source_elem_ty: Some(ty_i8),
                        base: v_dest,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_dst_p, val: 6, align: 1 },
                    AirInst::Ret { val: None },
                ],
            }],
        });
        let _ = a_b0;
        let mut md = Vec::new();
        let mut add_md = |x: AirMd| -> MdId {
            let id = md.len();
            md.push(x);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
        let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![
            Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);

        let lowered = lower_kernel(&m, "agg_alloca_ptr_load_kernel", &CompileOptions::default())
            .expect("pointer-bearing aggregate alloca load kernel must lower cleanly");
        let b1 = lowered.bindings.iter().find(|b| b.binding == 1).unwrap();
        assert!(
            !b1.read_only && b1.atomic,
            "buffer written through aggregate alloca load must stay writable and atomic: {b1:?}"
        );
        let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
        assert!(
            wgsl.contains("atomicAnd(") && wgsl.contains("atomicOr("),
            "sub-word write through aggregate-loaded pointer must use atomic RMW:\n{wgsl}"
        );
    }

    // 2. Alloca-to-alloca `llvm.memcpy` must propagate stored pointer roots into the destination alloca.
    {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i1 = push_ty(&mut m, AirType::Int(1));
        let ty_i8 = push_ty(&mut m, AirType::Int(8));
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_ptr_dev = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_i8),
                addr_space: 1,
            },
        );
        let ty_ptr_local = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_ptr_dev),
                addr_space: 0,
            },
        );
        let ty_fn = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_dev, ty_i32],
                vararg: false,
            },
        );
        let ty_memcpy = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_local, ty_ptr_local, ty_i32, ty_i1],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_memcpy, kind: AirValueKind::Function(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(8)) },
            AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i8, kind: AirValueKind::Const(AirConst::Int(7)) },
        ];
        let base = m.module_values.len();
        let (a_b0, a_tid, v_y, v_x, v_dest, v_dst_p) =
            (base, base + 1, base + 2, base + 3, base + 4, base + 5);
        m.functions.push(AirFunction {
            name: "alloca_memcpy_ptr_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_dev, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_ptr_local, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_local, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
                AirValue { ty: ty_ptr_dev, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Alloca { result: v_y, ty: ty_ptr_local, alloc_ty: ty_ptr_dev, count: 3 },
                    AirInst::Alloca { result: v_x, ty: ty_ptr_local, alloc_ty: ty_ptr_dev, count: 3 },
                    AirInst::Store { ptr: v_y, val: a_b0, align: 8 },
                    AirInst::Call {
                        result: None,
                        ty: ty_void,
                        callee: 1,
                        args: vec![v_x, v_y, 4, 5],
                    },
                    AirInst::Load { result: v_dest, ty: ty_ptr_dev, ptr: v_x, align: 8 },
                    AirInst::Gep {
                        result: v_dst_p,
                        ty: ty_ptr_dev,
                        source_elem_ty: Some(ty_i8),
                        base: v_dest,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_dst_p, val: 6, align: 1 },
                    AirInst::Ret { val: None },
                ],
            }],
        });
        m.functions.push(AirFunction {
            name: "llvm.memcpy.p0.p0.i32".to_string(),
            value_id: 1,
            func_ty: ty_memcpy,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_local, ty_ptr_local, ty_i32, ty_i1],
            is_proto: true,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
        });
        let mut md = Vec::new();
        let mut add_md = |x: AirMd| -> MdId {
            let id = md.len();
            md.push(x);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);

        let meta = parse_air_entry(&m, "alloca_memcpy_ptr_kernel", None).unwrap();
        let fc = BTreeMap::new();
        let helpers = BTreeMap::new();
        let opts = CompileOptions::default();
        let ctx = LowerCtx::new(&m, &m.functions[0], &helpers, &meta, &fc, &opts).unwrap();
        let usage = ctx.prescan_memory_usage();
        assert!(
            usage.written.contains(&a_b0) && usage.atomic.contains(&a_b0),
            "alloca-to-alloca memcpy must preserve written and atomic roots on copied pointer"
        );
    }

    // 3. Fail-closed check: `store_subword_masked` must reject non-atomic Storage/Workgroup bases.
    {
        let m = build_subword_vec_copy_module("fail_closed_rmw", AirType::Int(8), 4, false, 4, None);
        let meta = parse_air_entry(&m, "fail_closed_rmw", None).unwrap();
        let fc = BTreeMap::new();
        let helpers = BTreeMap::new();
        let opts = CompileOptions::default();
        let mut ctx = LowerCtx::new(&m, &m.functions[0], &helpers, &meta, &fc, &opts).unwrap();
        let arr_ty = add_type(
            &mut ctx.module,
            naga::TypeInner::Array {
                base: ctx.ty_u32,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
            None,
        );
        let st_gv = ctx.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("non_atomic_buf".to_string()),
                space: naga::AddressSpace::Storage {
                    access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
                },
                binding: Some(naga::ResourceBinding { group: 0, binding: 9 }),
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        let wg_arr_ty = add_type(
            &mut ctx.module,
            naga::TypeInner::Array {
                base: ctx.ty_u32,
                size: naga::ArraySize::Constant(std::num::NonZeroU32::new(4).unwrap()),
                stride: 4,
            },
            None,
        );
        let wg_gv = ctx.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("non_atomic_wg".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: wg_arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        let val = ctx.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let mut blk = naga::Block::new();
        for base in [
            PtrBase::Storage {
                global: st_gv,
                atomic: false,
                read_only: false,
                elem: super::StorageElemKind::U32,
            },
            PtrBase::Workgroup {
                global: wg_gv,
                atomic: false,
            },
        ] {
            let err = ctx
                .store_subword_masked(PtrInfo::single(base, ByteOffset::Const(1)), val, U8_MASK, 3, &mut blk)
                .expect_err("non-atomic storage/workgroup subword store must fail closed");
            assert!(
                err.to_string().contains("non-atomic"),
                "unexpected error message: {err}"
            );
        }
    }
}

#[test]
fn outlined_helper_with_freeze_pointer_store_is_rejected_and_buffer_stays_writable() {
    // Helper with >= 24 instructions called twice from entry kernel, writing through a frozen
    // `ptr addrspace(1)` parameter. Must be rejected from read-only outlining (inlined instead)
    // and the caller's storage buffer must stay writable (and atomic for sub-word writes).
    for (kernel_name, is_subword) in [
        ("freeze_helper_i32_store_kernel", false),
        ("freeze_helper_i8_store_kernel", true),
    ] {
        let mut m = empty_air_module();
        let ty_void = push_ty(&mut m, AirType::Void);
        let ty_i8 = push_ty(&mut m, AirType::Int(8));
        let ty_i32 = push_ty(&mut m, AirType::Int(32));
        let ty_elem = if is_subword { ty_i8 } else { ty_i32 };
        let ty_ptr = push_ty(
            &mut m,
            AirType::Pointer {
                pointee: Some(ty_elem),
                addr_space: 1,
            },
        );
        let ty_fn_k = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr, ty_i32],
                vararg: false,
            },
        );
        let ty_fn_h = push_ty(
            &mut m,
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr, ty_i32],
                vararg: false,
            },
        );
        m.module_values = vec![
            AirValue { ty: ty_fn_k, kind: AirValueKind::Function(0) },
            AirValue { ty: ty_fn_h, kind: AirValueKind::Function(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
            AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        ];
        let base = m.module_values.len();

        // Kernel calls helper twice so outlining eligibility is exercised.
        let (k_out, k_tid, k_t1) = (base, base + 1, base + 2);
        m.functions.push(AirFunction {
            name: kernel_name.to_string(),
            value_id: 0,
            func_ty: ty_fn_k,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
                AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            ],
            blocks: vec![AirBasicBlock {
                insts: vec![
                    AirInst::Call {
                        result: None,
                        ty: ty_void,
                        callee: 1,
                        args: vec![k_out, k_tid],
                    },
                    AirInst::BinOp {
                        result: k_t1,
                        ty: ty_i32,
                        op: BinOp::Add,
                        lhs: k_tid,
                        rhs: 3,
                    },
                    AirInst::Call {
                        result: None,
                        ty: ty_void,
                        callee: 1,
                        args: vec![k_out, k_t1],
                    },
                    AirInst::Ret { val: None },
                ],
            }],
        });

        // Helper body: 26 arithmetic instructions + freeze(out) + gep + store.
        let (h_out, h_idx) = (base, base + 1);
        let mut h_locals = vec![
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
        ];
        let mut h_insts = Vec::new();
        let mut acc = h_idx;
        for _ in 0..26 {
            let next = base + h_locals.len();
            h_locals.push(AirValue { ty: ty_i32, kind: AirValueKind::Inst });
            h_insts.push(AirInst::BinOp {
                result: next,
                ty: ty_i32,
                op: BinOp::Add,
                lhs: acc,
                rhs: 4,
            });
            acc = next;
        }
        let h_frozen = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_ptr, kind: AirValueKind::Inst });
        h_insts.push(AirInst::Freeze {
            result: h_frozen,
            ty: ty_ptr,
            val: h_out,
        });
        let h_gep = base + h_locals.len();
        h_locals.push(AirValue { ty: ty_ptr, kind: AirValueKind::Inst });
        h_insts.push(AirInst::Gep {
            result: h_gep,
            ty: ty_ptr,
            source_elem_ty: Some(ty_elem),
            base: h_frozen,
            indices: vec![h_idx],
        });
        let store_val = if is_subword {
            let tr = base + h_locals.len();
            h_locals.push(AirValue { ty: ty_i8, kind: AirValueKind::Inst });
            h_insts.push(AirInst::Cast {
                result: tr,
                ty: ty_i8,
                op: CastOp::Trunc,
                operand: acc,
            });
            tr
        } else {
            acc
        };
        h_insts.push(AirInst::Store {
            ptr: h_gep,
            val: store_val,
            align: if is_subword { 1 } else { 4 },
        });
        h_insts.push(AirInst::Ret { val: None });
        m.functions.push(AirFunction {
            name: "write_via_freeze_helper".to_string(),
            value_id: 1,
            func_ty: ty_fn_h,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: h_locals,
            blocks: vec![AirBasicBlock { insts: h_insts }],
        });

        let mut md = Vec::new();
        let mut add_md = |x: AirMd| -> MdId {
            let id = md.len();
            md.push(x);
            id
        };
        let m_fn = add_md(AirMd::Value { ty: ty_fn_k, val: 0 });
        let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
        let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);

        let lowered = lower_kernel(&m, kernel_name, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("{kernel_name} must lower cleanly: {e}"));
        assert!(
            lowered.module.functions.is_empty(),
            "{kernel_name}: writing helper using freeze must NOT be outlined"
        );
        let b0 = lowered.bindings.iter().find(|b| b.binding == 0).unwrap();
        assert!(!b0.read_only, "{kernel_name}: out buffer must stay writable: {b0:?}");
        assert_eq!(
            b0.atomic, is_subword,
            "{kernel_name}: atomic flag must match sub-word write: {b0:?}"
        );
        let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, kernel_name);
        if is_subword {
            assert!(
                wgsl.contains("atomicAnd(") && wgsl.contains("atomicOr("),
                "{kernel_name}: sub-word write in frozen helper must emit atomic RMW:\n{wgsl}"
            );
        }
    }
}

#[test]
fn predicated_integer_div_and_rem_guard_inactive_lanes_in_spirv() {
    // Non-uniform branch (`local_idx != 0`) containing emulated `air.simd_sum.u.i32` (forcing
    // branch predication under Baseline tier) plus UDiv/URem/SDiv/SRem dividing by `local_idx`
    // (0 on inactive lane 0). Predicated inactive lanes must guard divisors with `select(1, rhs, pred)`
    // (and signed dividends with `select(0, lhs, pred)`).
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr, ty_i32],
            vararg: false,
        },
    );
    let ty_sum = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32],
            vararg: false,
        },
    );
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_sum, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(42)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0x8000_0000)) },
    ];
    let base = m.module_values.len();
    let (a_out, a_tid) = (base, base + 1);
    let (v_cmp, v_ud, v_ur, v_sd, v_sr, v_s0, v_s1, v_s2, v_sum, v_po) = (
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
        base + 9,
        base + 10,
        base + 11,
    );
    m.functions.push(AirFunction {
        name: "pred_div_rem_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: vec![
            AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr, kind: AirValueKind::Inst },
        ],
        blocks: vec![
            AirBasicBlock {
                insts: vec![
                    AirInst::Cmp {
                        result: v_cmp,
                        ty: ty_i1,
                        pred: CmpPred::INe,
                        lhs: a_tid,
                        rhs: 2,
                    },
                    AirInst::CondBr {
                        cond: v_cmp,
                        true_dest: 1,
                        false_dest: 2,
                    },
                ],
            },
            AirBasicBlock {
                insts: vec![
                    AirInst::BinOp { result: v_ud, ty: ty_i32, op: BinOp::UDiv, lhs: 4, rhs: a_tid },
                    AirInst::BinOp { result: v_ur, ty: ty_i32, op: BinOp::URem, lhs: 4, rhs: a_tid },
                    AirInst::BinOp { result: v_sd, ty: ty_i32, op: BinOp::SDiv, lhs: 5, rhs: a_tid },
                    AirInst::BinOp { result: v_sr, ty: ty_i32, op: BinOp::SRem, lhs: 5, rhs: a_tid },
                    AirInst::BinOp { result: v_s0, ty: ty_i32, op: BinOp::Add, lhs: v_ud, rhs: v_ur },
                    AirInst::BinOp { result: v_s1, ty: ty_i32, op: BinOp::Add, lhs: v_s0, rhs: v_sd },
                    AirInst::BinOp { result: v_s2, ty: ty_i32, op: BinOp::Add, lhs: v_s1, rhs: v_sr },
                    AirInst::Call { result: Some(v_sum), ty: ty_i32, callee: 1, args: vec![v_s2] },
                    AirInst::Gep {
                        result: v_po,
                        ty: ty_ptr,
                        source_elem_ty: Some(ty_i32),
                        base: a_out,
                        indices: vec![a_tid],
                    },
                    AirInst::Store { ptr: v_po, val: v_sum, align: 4 },
                    AirInst::Br { dest: 2 },
                ],
            },
            AirBasicBlock {
                insts: vec![AirInst::Ret { val: None }],
            },
        ],
    });
    m.functions.push(AirFunction {
        name: "air.simd_sum.u.i32".to_string(),
        value_id: 1,
        func_ty: ty_sum,
        ret_ty: ty_i32,
        param_tys: vec![ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });
    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let opts = CompileOptions {
        matrix_tier: SubgroupMatrixTier::Baseline,
        workgroup_size: [32, 1, 1],
        ..Default::default()
    };
    let lowered = lower_kernel(&m, "pred_div_rem_kernel", &opts)
        .expect("predicated div/rem kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("select(1u,") && wgsl.contains("select(1i,") && wgsl.contains("select(0i,"),
        "predicated UDiv/URem/SDiv/SRem must guard inactive lanes via select(1/0, operand, pred):\n{wgsl}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("to_spirv");
        let ops = collect_spv_opcodes(&words);
        assert!(ops.contains(&134), "expected OpUDiv (134) in SPIR-V");
        assert!(ops.contains(&135), "expected OpSDiv (135) in SPIR-V");
        assert!(ops.contains(&137), "expected OpUMod (137) in SPIR-V");
        assert!(
            ops.iter().filter(|&&o| o == 169).count() >= 6,
            "expected OpSelect (169) guards for predicated UDiv/URem/SDiv/SRem operands: {ops:?}"
        );
    }
}

#[test]
fn unused_workgroup_param_preserves_storage_barrier_memory_semantics() {
    // A kernel declaring an unused dynamic `addrspace(3)` parameter alongside a device-memory
    // barrier (`flags=2`) must NOT set `has_user_workgroup_mem`, preserving UniformMemory/storageBarrier.
    const SPV_MEM_UNIFORM: u32 = 0x0040;
    let mut m = build_workgroup_mem_barrier_module("unused_tg_param_kernel", 2);
    // Replace body with device-buffer-only load/store + barrier (leaving the addrspace(3) param dead).
    let mv_len = m.module_values.len();
    let (v_buf, v_tid) = (mv_len, mv_len + 2);
    let v_out_p = mv_len + 7;
    m.functions[0].blocks[0].insts = vec![
        AirInst::Gep {
            result: v_out_p,
            ty: m.functions[0].param_tys[0],
            source_elem_ty: Some(m.functions[0].param_tys[2]),
            base: v_buf,
            indices: vec![v_tid],
        },
        AirInst::Store { ptr: v_out_p, val: v_tid, align: 4 },
        AirInst::Call {
            result: None,
            ty: m.functions[0].ret_ty,
            callee: 1,
            args: vec![6, 7, 3],
        },
        AirInst::Ret { val: None },
    ];
    let lowered = lower_kernel(&m, "unused_tg_param_kernel", &CompileOptions::default())
        .expect("unused tg param kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(&lowered, naga::ShaderStage::Compute, &lowered.entry_point);
    assert!(
        wgsl.contains("storageBarrier();") && !wgsl.contains("tg_dyn_"),
        "unused addrspace(3) arg must be omitted and preserve storageBarrier:\n{wgsl}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sems = collect_spv_control_barrier_semantics(&crate::to_spirv(&lowered).unwrap());
        assert_eq!(sems.len(), 1);
        assert_ne!(
            sems[0] & SPV_MEM_UNIFORM,
            0,
            "unused addrspace(3) arg must preserve SPIR-V UniformMemory barrier semantics"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_spirv_roundtrip_with_caps(
    words: &[u32],
    caps: naga::valid::Capabilities,
    strict_capabilities: bool,
) -> naga::Module {
    let spv_opts = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities,
        block_ctx_dump_prefix: None,
    };
    let parsed = naga::front::spv::parse_u8_slice(
        &words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
        &spv_opts,
    )
    .expect("naga spv-in must parse emitted SPIR-V");
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    validator
        .subgroup_stages(naga::valid::ShaderStages::all())
        .subgroup_operations(naga::valid::SubgroupOperationSet::all());
    validator
        .validate(&parsed)
        .expect("naga validator must accept parsed SPIR-V module");
    parsed
}

#[cfg(not(target_arch = "wasm32"))]
fn spv_capabilities(words: &[u32]) -> Vec<u32> {
    let mut caps = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == 17 && wc >= 2 {
            caps.push(words[i + 1]);
        }
        i += wc.max(1);
    }
    caps
}

#[cfg(not(target_arch = "wasm32"))]
fn spv_has_type_int(words: &[u32], width: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == 21 && wc >= 3 && words[i + 2] == width {
            return true;
        }
        i += wc.max(1);
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn spv_has_type_float(words: &[u32], width: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == 22 && wc >= 3 && words[i + 2] == width {
            return true;
        }
        i += wc.max(1);
    }
    false
}

#[test]
fn native_int64_spirv_emits_int64_capability_and_guards_predicated_div_rem() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_ptr_i64 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i64),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i64, ty_i32],
            vararg: false,
        },
    );
    let ty_sum = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i32,
            params: vec![ty_i32],
            vararg: false,
        },
    );
    let ty_ctpop64 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64],
            vararg: false,
        },
    );

    // Module values: 0=kernel, 1=air.simd_sum.u.i32, 2=llvm.ctpop.i64, 3=0i32, 4=1i32,
    // 5=0x1_0000_0003u64, 6=7u64, 7=13u64, 8=0i64.
    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    m.module_values.push(AirValue { ty: ty_sum, kind: AirValueKind::Function(1) });
    m.module_values.push(AirValue { ty: ty_ctpop64, kind: AirValueKind::Function(2) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) });
    m.module_values.push(AirValue {
        ty: ty_i64,
        kind: AirValueKind::Const(AirConst::Int(0x1_0000_0003)),
    });
    m.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(7)) });
    m.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(13)) });
    m.module_values.push(AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(0)) });
    let base = m.module_values.len();
    let v_buf = base;
    let v_tid = base + 1;
    let v_tid64 = base + 2;
    let v_p0 = base + 3;
    let v_a = base + 4;
    let v_mul = base + 5;
    let v_add = base + 6;
    let v_shl = base + 7;
    let v_shr = base + 8;
    let v_ashr = base + 9;
    let v_pop = base + 10;
    let v_cond = base + 11;
    let v_udiv = base + 12;
    let v_sdiv = base + 13;
    let v_srem = base + 14;
    let v_sg = base + 15;
    let v_sg64 = base + 16;
    let v_comb = base + 17;
    let v_phi = base + 18;
    let v_cmp = base + 19;
    let v_sel = base + 20;

    let mut local_values = vec![
        AirValue { ty: ty_ptr_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
    ];
    for ty in [
        ty_i64, ty_ptr_i64, ty_i64, ty_i64, ty_i64, ty_i64, ty_i64, ty_i64, ty_i64, ty_i1, ty_i64,
        ty_i64, ty_i64, ty_i32, ty_i64, ty_i64, ty_i64, ty_i1, ty_i64,
    ] {
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
    }

    let blocks = vec![
        AirBasicBlock {
            insts: vec![
                AirInst::Cast { result: v_tid64, ty: ty_i64, op: CastOp::ZExt, operand: v_tid },
                AirInst::Gep {
                    result: v_p0,
                    ty: ty_ptr_i64,
                    source_elem_ty: Some(ty_i64),
                    base: v_buf,
                    indices: vec![v_tid64],
                },
                AirInst::Load { result: v_a, ty: ty_i64, ptr: v_p0, align: 8 },
                AirInst::BinOp { result: v_mul, ty: ty_i64, op: BinOp::Mul, lhs: v_a, rhs: 5 },
                AirInst::BinOp { result: v_add, ty: ty_i64, op: BinOp::Add, lhs: v_mul, rhs: v_tid64 },
                AirInst::BinOp { result: v_shl, ty: ty_i64, op: BinOp::Shl, lhs: v_add, rhs: 6 },
                AirInst::BinOp { result: v_shr, ty: ty_i64, op: BinOp::LShr, lhs: v_shl, rhs: 6 },
                AirInst::BinOp { result: v_ashr, ty: ty_i64, op: BinOp::AShr, lhs: v_shr, rhs: 6 },
                AirInst::Call {
                    result: Some(v_pop),
                    ty: ty_i64,
                    callee: 2,
                    args: vec![v_ashr],
                },
                AirInst::Cmp { result: v_cond, ty: ty_i1, pred: CmpPred::INe, lhs: v_a, rhs: 8 },
                AirInst::CondBr { cond: v_cond, true_dest: 1, false_dest: 2 },
            ],
        },
        AirBasicBlock {
            insts: vec![
                AirInst::BinOp { result: v_udiv, ty: ty_i64, op: BinOp::UDiv, lhs: v_mul, rhs: v_a },
                AirInst::BinOp { result: v_sdiv, ty: ty_i64, op: BinOp::SDiv, lhs: v_udiv, rhs: v_a },
                AirInst::BinOp { result: v_srem, ty: ty_i64, op: BinOp::SRem, lhs: v_sdiv, rhs: 7 },
                AirInst::Call { result: Some(v_sg), ty: ty_i32, callee: 1, args: vec![v_tid] },
                AirInst::Cast { result: v_sg64, ty: ty_i64, op: CastOp::SExt, operand: v_sg },
                AirInst::BinOp { result: v_comb, ty: ty_i64, op: BinOp::Xor, lhs: v_srem, rhs: v_sg64 },
                AirInst::Br { dest: 2 },
            ],
        },
        AirBasicBlock {
            insts: vec![
                AirInst::Phi { result: v_phi, ty: ty_i64, incoming: vec![(v_pop, 0), (v_comb, 1)] },
                AirInst::Cmp { result: v_cmp, ty: ty_i1, pred: CmpPred::ISgt, lhs: v_phi, rhs: 8 },
                AirInst::Select {
                    result: v_sel,
                    ty: ty_i64,
                    cond: v_cmp,
                    true_val: v_phi,
                    false_val: v_pop,
                },
                AirInst::Store { ptr: v_p0, val: v_sel, align: 8 },
                AirInst::Ret { val: None },
            ],
        },
    ];

    m.functions.push(AirFunction {
        name: "native_i64_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i64, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks,
    });
    m.functions.push(AirFunction {
        name: "air.simd_sum.u.i32".to_string(),
        value_id: 1,
        func_ty: ty_sum,
        ret_ty: ty_i32,
        param_tys: vec![ty_i32],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });
    m.functions.push(AirFunction {
        name: "llvm.ctpop.i64".to_string(),
        value_id: 2,
        func_ty: ty_ctpop64,
        ret_ty: ty_i64,
        param_tys: vec![ty_i64],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 4 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    // 1. Conservative mode (has_int64 = false): split-u32 emulation, zero Int64 capability.
    let opts_compat = CompileOptions {
        matrix_tier: SubgroupMatrixTier::Baseline,
        workgroup_size: [32, 1, 1],
        ..Default::default()
    };
    let lowered_compat = lower_kernel(&m, "native_i64_kernel", &opts_compat)
        .expect("compat split-u32 i64 lowering must succeed");
    let _ = assert_valid_wgsl_and_spirv(
        &lowered_compat,
        naga::ShaderStage::Compute,
        &lowered_compat.entry_point,
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words_compat = crate::to_spirv(&lowered_compat).expect("compat to_spirv");
        assert!(
            !spv_capabilities(&words_compat).contains(&11),
            "compat mode must not emit Capability Int64"
        );
        assert!(
            !spv_has_type_int(&words_compat, 64),
            "compat mode must not emit OpTypeInt 64"
        );
    }

    // 2. Native Int64 mode (has_int64 = true): emits OpCapability Int64 + OpTypeInt 64,
    // eliminates split-u32 multiply emulation, and preserves predicated div/rem guards.
    let opts_i64 = CompileOptions {
        matrix_tier: SubgroupMatrixTier::Baseline,
        workgroup_size: [32, 1, 1],
        has_int64: true,
        ..Default::default()
    };
    let lowered_i64 = lower_kernel(&m, "native_i64_kernel", &opts_i64)
        .expect("native i64 lowering must succeed");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words_i64 = crate::to_spirv(&lowered_i64).expect("native i64 to_spirv");
        assert!(
            spv_capabilities(&words_i64).contains(&11),
            "native i64 SPIR-V must declare OpCapability Int64 (11)"
        );
        assert!(
            spv_has_type_int(&words_i64, 64),
            "native i64 SPIR-V must declare OpTypeInt 64"
        );
        // Native i64 eliminates the 16-bit split multiplication helper, dramatically shrinking SPIR-V.
        let words_compat = crate::to_spirv(&lowered_compat).unwrap();
        assert!(
            words_i64.len() < words_compat.len(),
            "native i64 SPIR-V ({} words) should be smaller than split-u32 emulation ({} words)",
            words_i64.len(),
            words_compat.len()
        );
        let ops = collect_spv_opcodes(&words_i64);
        assert!(ops.contains(&134), "expected OpUDiv (134) in native i64 SPIR-V");
        assert!(ops.contains(&135), "expected OpSDiv (135) in native i64 SPIR-V");
        assert!(
            ops.iter().filter(|&&o| o == 169).count() >= 5,
            "expected OpSelect guards for predicated native i64 div/rem"
        );
        validate_spirv_roundtrip_with_caps(
            &words_i64,
            naga::valid::Capabilities::SHADER_INT64,
            true,
        );
    }
}

#[test]
fn native_float16_spirv_emits_float16_and_strips_unused_16bit_storage_caps() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i16 = push_ty(&mut m, AirType::Int(16));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f16 = push_ty(&mut m, AirType::Half);
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v4f16 = push_ty(&mut m, AirType::Vector { elem: ty_f16, len: 4 });
    let ty_ptr_v4f16 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4f16),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_v4f16, ty_ptr_v4f16, ty_i32],
            vararg: false,
        },
    );
    let ty_fma = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v4f16,
            params: vec![ty_v4f16, ty_v4f16, ty_v4f16],
            vararg: false,
        },
    );

    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    m.module_values.push(AirValue { ty: ty_fma, kind: AirValueKind::Function(1) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) });
    m.module_values.push(AirValue {
        ty: ty_v4f16,
        kind: AirValueKind::Const(AirConst::Float16(0x3C00)), // 1.0h splat
    });
    m.module_values.push(AirValue {
        ty: ty_f32,
        kind: AirValueKind::Const(AirConst::Float32(0.5)),
    });
    m.module_values.push(AirValue {
        ty: ty_i32,
        kind: AirValueKind::Const(AirConst::Int(2)),
    });
    let base = m.module_values.len();
    let v_in = base;
    let v_out = base + 1;
    let v_gid = base + 2;
    let v_pin = base + 3;
    let v_pout = base + 4;
    let v_x = base + 5;
    let v_fma = base + 6;
    let v_lane0 = base + 7;
    let v_ext = base + 8;
    let v_add32 = base + 9;
    let v_trunc = base + 10;
    let v_bits = base + 11;
    let v_unbits = base + 12;
    let v_nan = base + 13;
    let v_sel = base + 14;
    let v_res = base + 15;

    let mut local_values = vec![
        AirValue { ty: ty_ptr_v4f16, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_v4f16, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    for ty in [
        ty_ptr_v4f16, ty_ptr_v4f16, ty_v4f16, ty_v4f16, ty_f16, ty_f32, ty_f32, ty_f16, ty_i16,
        ty_f16, ty_i1, ty_f16, ty_v4f16,
    ] {
        local_values.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
    }

    let blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Gep {
                result: v_pin,
                ty: ty_ptr_v4f16,
                source_elem_ty: Some(ty_v4f16),
                base: v_in,
                indices: vec![v_gid],
            },
            AirInst::Gep {
                result: v_pout,
                ty: ty_ptr_v4f16,
                source_elem_ty: Some(ty_v4f16),
                base: v_out,
                indices: vec![v_gid],
            },
            AirInst::Load { result: v_x, ty: ty_v4f16, ptr: v_pin, align: 8 },
            AirInst::Call {
                result: Some(v_fma),
                ty: ty_v4f16,
                callee: 1,
                args: vec![v_x, 4, v_x],
            },
            AirInst::ExtractElement { result: v_lane0, ty: ty_f16, vec: v_fma, index: 2 },
            AirInst::Cast { result: v_ext, ty: ty_f32, op: CastOp::FpExt, operand: v_lane0 },
            AirInst::BinOp { result: v_add32, ty: ty_f32, op: BinOp::FAdd, lhs: v_ext, rhs: 5 },
            AirInst::Cast { result: v_trunc, ty: ty_f16, op: CastOp::FpTrunc, operand: v_add32 },
            AirInst::Cast { result: v_bits, ty: ty_i16, op: CastOp::BitCast, operand: v_trunc },
            AirInst::Cast { result: v_unbits, ty: ty_f16, op: CastOp::BitCast, operand: v_bits },
            AirInst::Cmp { result: v_nan, ty: ty_i1, pred: CmpPred::FUno, lhs: v_unbits, rhs: v_lane0 },
            AirInst::Select {
                result: v_sel,
                ty: ty_f16,
                cond: v_nan,
                true_val: v_lane0,
                false_val: v_unbits,
            },
            AirInst::InsertElement {
                result: v_res,
                ty: ty_v4f16,
                vec: v_fma,
                elem: v_sel,
                index: 2,
            },
            AirInst::Store { ptr: v_pout, val: v_res, align: 8 },
            AirInst::Ret { val: None },
        ],
    }];

    m.functions.push(AirFunction {
        name: "native_f16_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_v4f16, ty_ptr_v4f16, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks,
    });
    m.functions.push(AirFunction {
        name: "air.fma.v4f16".to_string(),
        value_id: 1,
        func_ty: ty_fma,
        ret_ty: ty_v4f16,
        param_tys: vec![ty_v4f16, ty_v4f16, ty_v4f16],
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values: Vec::new(),
        blocks: Vec::new(),
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 6 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    // 1. Default mode (has_float16 = false): f32 widening, zero Float16 capability.
    let lowered_compat = lower_kernel(&m, "native_f16_kernel", &CompileOptions::default())
        .expect("compat f16->f32 lowering must succeed");
    let _ = assert_valid_wgsl_and_spirv(
        &lowered_compat,
        naga::ShaderStage::Compute,
        &lowered_compat.entry_point,
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words_compat = crate::to_spirv(&lowered_compat).unwrap();
        assert!(!spv_capabilities(&words_compat).contains(&9));
        assert!(!spv_has_type_float(&words_compat, 16));
    }

    // 2. Native Float16 mode (has_float16 = true): emits OpCapability Float16 + OpTypeFloat 16,
    // strips unused StorageBuffer16BitAccess / UniformAndStorageBuffer16BitAccess, and validates.
    let opts_f16 = CompileOptions {
        has_float16: true,
        ..Default::default()
    };
    let lowered_f16 =
        lower_kernel(&m, "native_f16_kernel", &opts_f16).expect("native f16 lowering must succeed");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words_f16 = crate::to_spirv(&lowered_f16).expect("native f16 to_spirv");
        let caps = spv_capabilities(&words_f16);
        assert!(
            caps.contains(&9),
            "native f16 SPIR-V must declare OpCapability Float16 (9): {caps:?}"
        );
        assert!(
            !caps.contains(&4433) && !caps.contains(&4434),
            "unused 16-bit storage capabilities must be stripped when no 16-bit SSBO/UBO exists: {caps:?}"
        );
        assert!(
            spv_has_type_float(&words_f16, 16),
            "native f16 SPIR-V must declare OpTypeFloat 16"
        );
        validate_spirv_roundtrip_with_caps(
            &words_f16,
            naga::valid::Capabilities::SHADER_FLOAT16,
            true,
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn real_apple_fixtures_validate_with_native_int64_and_float16_spirv() {
    let fixture_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let native_opts = CompileOptions {
        has_int64: true,
        has_float16: true,
        has_storage_16bit: true,
        allow_stencil_export: true,
        local_size_spec_id_base: 0,
        ..Default::default()
    };
    let valid_caps = naga::valid::Capabilities::all();
    let mut total_validated = 0usize;

    for fname in [
        "real_apple_kernels.metallib",
        "real_graphics_shaders.metallib",
        "real_compositor_shaders.metallib",
        "real_metal40_shaders.metallib",
        "real_metal41_shaders.metallib",
        "real_metal32_raytracing.metallib",
        "real_metal40_raytracing.metallib",
    ] {
        let data = std::fs::read(fixture_dir.join(fname))
            .unwrap_or_else(|e| panic!("read {fname}: {e}"));
        let archive = air2_core::MetallibArchive::parse(&data)
            .unwrap_or_else(|e| panic!("parse {fname}: {e}"));
        for mf in &archive.functions {
            let stage = air2_core::ShaderStageKind::from_fn_type(mf.fn_type);
            let compiled = crate::compile_metallib_shader_to_spirv(&data, mf.name, stage, &native_opts)
                .unwrap_or_else(|e| {
                    panic!("native f16+i64 SPIR-V compile failed for {fname}::{}: {e}", mf.name)
                });
            assert_eq!(compiled.words[0], 0x0723_0203);
            // Ray-query and SubpassData/stencil shaders use extensions outside naga spv-in;
            // validate all other shaders via full naga spv-in + Validator roundtrip.
            if !compiled.uses_ray_query
                && compiled.graphics.color_input_mask() == 0
                && !compiled.graphics.writes_stencil
                && !compiled.graphics.uses_layer
                && !compiled.graphics.textures.iter().any(|t| t.is_storage)
            {
                validate_spirv_roundtrip_with_caps(&compiled.words, valid_caps, false);
            }
            if stage == Some(air2_core::ShaderStageKind::Compute) {
                let mut lsid_opts = native_opts.clone();
                lsid_opts.local_size_spec_id_base = air2_core::LOCAL_SIZE_ID_BASE;
                let compiled_lsid =
                    crate::compile_metallib_shader_to_spirv(&data, mf.name, stage, &lsid_opts)
                        .unwrap_or_else(|e| {
                            panic!(
                                "native f16+i64 LocalSizeId compile failed for {fname}::{}: {e}",
                                mf.name
                            )
                        });
                assert_eq!(compiled_lsid.words[0], 0x0723_0203);
            }
            total_validated += 1;
        }
    }
    assert!(
        total_validated >= 20,
        "expected >= 20 real Apple fixture shaders validated, got {total_validated}"
    );
}

#[test]
fn aligned_vec4_and_vec2_storage_buffers_emit_coalesced_vector_views() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v4f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_v4i32 = push_ty(&mut m, AirType::Vector { elem: ty_i32, len: 4 });
    let ty_v2f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 2 });
    let ty_ptr_v4f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4f32),
            addr_space: 1,
        },
    );
    let ty_ptr_v4i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4i32),
            addr_space: 1,
        },
    );
    let ty_ptr_v2f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v2f32),
            addr_space: 1,
        },
    );
    let ty_ptr_f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![
                ty_ptr_v4f32, // buf_0: aligned <4 x f32> -> array<vec4<u32>>
                ty_ptr_v4i32, // buf_1: aligned <4 x i32> -> array<vec4<u32>>
                ty_ptr_v2f32, // buf_2: aligned <2 x f32> -> array<vec2<u32>>
                ty_ptr_v4f32, // buf_3: mixed <4 x f32> + scalar f32 -> array<u32>
                ty_ptr_f32,   // buf_4: +4 byte misaligned <4 x f32> -> array<u32>
                ty_i32,       // gid
            ],
            vararg: false,
        },
    );

    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    for c in 0..=5u64 {
        m.module_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Const(AirConst::Int(c)),
        });
    }
    let c0 = 1;
    let c1 = 2;
    let c2 = 3;
    let c3 = 4;
    let c4 = 5;
    let c5 = 6;

    let base = m.module_values.len();
    let (a_b0, a_b1, a_b2, a_b3, a_b4, a_gid) =
        (base, base + 1, base + 2, base + 3, base + 4, base + 5);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_v4f32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_v4i32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_ptr_v2f32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_ptr_v4f32, kind: AirValueKind::Arg(3) },
        AirValue { ty: ty_ptr_f32, kind: AirValueKind::Arg(4) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(5) },
    ];
    let mut push_inst_val = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    // buf_0: aligned <4 x f32> load + add + store
    let p0 = push_inst_val(ty_ptr_v4f32);
    let v0 = push_inst_val(ty_v4f32);
    let v0_add = push_inst_val(ty_v4f32);
    // buf_1: aligned <4 x i32> load + add + store
    let p1 = push_inst_val(ty_ptr_v4i32);
    let v1 = push_inst_val(ty_v4i32);
    let v1_add = push_inst_val(ty_v4i32);
    // buf_2: aligned <2 x f32> load + add + store
    let p2 = push_inst_val(ty_ptr_v2f32);
    let v2 = push_inst_val(ty_v2f32);
    let v2_add = push_inst_val(ty_v2f32);
    // buf_3: <4 x f32> load AND scalar f32 store (mixed -> must stay array<u32>)
    let p3_vec = push_inst_val(ty_ptr_v4f32);
    let v3 = push_inst_val(ty_v4f32);
    let v3_lane = push_inst_val(ty_f32);
    let p3_f32 = push_inst_val(ty_ptr_f32);
    let p3_elem = push_inst_val(ty_ptr_f32);
    // buf_4: base + 1 f32 (+4 bytes, misaligned for vec4) bitcast to <4 x f32>*
    let p4_off = push_inst_val(ty_ptr_f32);
    let p4_vec = push_inst_val(ty_ptr_v4f32);
    let p4_idx = push_inst_val(ty_ptr_v4f32);
    let v4 = push_inst_val(ty_v4f32);

    let insts = vec![
        AirInst::Gep { result: p0, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: a_b0, indices: vec![a_gid] },
        AirInst::Load { result: v0, ty: ty_v4f32, ptr: p0, align: 16 },
        AirInst::BinOp { result: v0_add, ty: ty_v4f32, op: BinOp::FAdd, lhs: v0, rhs: v0 },
        AirInst::Store { ptr: p0, val: v0_add, align: 16 },

        AirInst::Gep { result: p1, ty: ty_ptr_v4i32, source_elem_ty: Some(ty_v4i32), base: a_b1, indices: vec![a_gid] },
        AirInst::Load { result: v1, ty: ty_v4i32, ptr: p1, align: 16 },
        AirInst::BinOp { result: v1_add, ty: ty_v4i32, op: BinOp::Add, lhs: v1, rhs: v1 },
        AirInst::Store { ptr: p1, val: v1_add, align: 16 },

        AirInst::Gep { result: p2, ty: ty_ptr_v2f32, source_elem_ty: Some(ty_v2f32), base: a_b2, indices: vec![a_gid] },
        AirInst::Load { result: v2, ty: ty_v2f32, ptr: p2, align: 8 },
        AirInst::BinOp { result: v2_add, ty: ty_v2f32, op: BinOp::FAdd, lhs: v2, rhs: v2 },
        AirInst::Store { ptr: p2, val: v2_add, align: 8 },

        AirInst::Gep { result: p3_vec, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: a_b3, indices: vec![a_gid] },
        AirInst::Load { result: v3, ty: ty_v4f32, ptr: p3_vec, align: 16 },
        AirInst::ExtractElement { result: v3_lane, ty: ty_f32, vec: v3, index: c0 },
        AirInst::Cast { result: p3_f32, ty: ty_ptr_f32, op: CastOp::BitCast, operand: a_b3 },
        AirInst::Gep { result: p3_elem, ty: ty_ptr_f32, source_elem_ty: Some(ty_f32), base: p3_f32, indices: vec![a_gid] },
        AirInst::Store { ptr: p3_elem, val: v3_lane, align: 4 },

        AirInst::Gep { result: p4_off, ty: ty_ptr_f32, source_elem_ty: Some(ty_f32), base: a_b4, indices: vec![c1] },
        AirInst::Cast { result: p4_vec, ty: ty_ptr_v4f32, op: CastOp::BitCast, operand: p4_off },
        AirInst::Gep { result: p4_idx, ty: ty_ptr_v4f32, source_elem_ty: Some(ty_v4f32), base: p4_vec, indices: vec![a_gid] },
        AirInst::Load { result: v4, ty: ty_v4f32, ptr: p4_idx, align: 4 },
        AirInst::Store { ptr: p4_idx, val: v4, align: 4 },

        AirInst::Ret { val: None },
    ];

    m.functions.push(AirFunction {
        name: "coalesced_vec_storage_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_v4f32, ty_ptr_v4i32, ty_ptr_v2f32, ty_ptr_v4f32, ty_ptr_f32, ty_i32],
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
    let m_nums: Vec<MdId> = [c0, c1, c2, c3, c4, c5]
        .iter()
        .map(|&v| add_md(AirMd::Value { ty: ty_i32, val: v }))
        .collect();
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let mut arg_mds = Vec::new();
    for i in 0..5usize {
        let a = add_md(AirMd::Node(vec![
            Some(m_nums[i]), Some(m_buf), Some(m_loc), Some(m_nums[i]), Some(m_rw), Some(m_as), Some(m_nums[1]),
        ]));
        arg_mds.push(Some(a));
    }
    let a5 = add_md(AirMd::Node(vec![Some(m_nums[5]), Some(m_gid)]));
    arg_mds.push(Some(a5));
    let args_md = add_md(AirMd::Node(arg_mds));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "coalesced_vec_storage_kernel", &CompileOptions::default())
        .expect("coalesced vec storage lowering must succeed");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_0_: array<vec4<u32>>"),
        "buf_0 (<4 x f32> aligned) should use array<vec4<u32>>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_1_: array<vec4<u32>>"),
        "buf_1 (<4 x i32> aligned) should use array<vec4<u32>>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_2_: array<vec2<u32>>"),
        "buf_2 (<2 x f32> aligned) should use array<vec2<u32>>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_3_: array<u32>"),
        "buf_3 (mixed vec4 + scalar) must fall back to array<u32>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_4_: array<u32>"),
        "buf_4 (+4B misaligned vec4) must fall back to array<u32>:\n{wgsl}"
    );
}

#[test]
fn native_16bit_storage_buffer_eliminates_atomics_for_scalar_half_stores() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f16 = push_ty(&mut m, AirType::Half);
    let ty_ptr_f16 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f16),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f16, ty_ptr_f16, ty_i32],
            vararg: false,
        },
    );

    m.module_values.push(AirValue { ty: ty_fn, kind: AirValueKind::Function(0) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) });
    m.module_values.push(AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) });
    m.module_values.push(AirValue { ty: ty_f16, kind: AirValueKind::Const(AirConst::Float16(0x3C00)) });

    let base = m.module_values.len();
    let (v_in, v_out, v_gid, v_pin, v_pout, v_x, v_y) =
        (base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6);
    let local_values = vec![
        AirValue { ty: ty_ptr_f16, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_f16, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_ptr_f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_ptr_f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_f16, kind: AirValueKind::Inst },
    ];
    let blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Gep { result: v_pin, ty: ty_ptr_f16, source_elem_ty: Some(ty_f16), base: v_in, indices: vec![v_gid] },
            AirInst::Gep { result: v_pout, ty: ty_ptr_f16, source_elem_ty: Some(ty_f16), base: v_out, indices: vec![v_gid] },
            AirInst::Load { result: v_x, ty: ty_f16, ptr: v_pin, align: 2 },
            AirInst::BinOp { result: v_y, ty: ty_f16, op: BinOp::FAdd, lhs: v_x, rhs: 4 },
            AirInst::Store { ptr: v_pout, val: v_y, align: 2 },
            AirInst::Ret { val: None },
        ],
    }];
    m.functions.push(AirFunction {
        name: "scalar_half_storage_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_f16, ty_ptr_f16, ty_i32],
        is_proto: false,
        section: String::new(),
        strtab_range: None,
        arg_value_base: base,
        local_values,
        blocks,
    });

    let mut md = Vec::new();
    let mut add_md = |x: AirMd| -> MdId {
        let id = md.len();
        md.push(x);
        id
    };
    let m_fn = add_md(AirMd::Value { ty: ty_fn, val: 0 });
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![
        Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1),
    ]));
    let a1 = add_md(AirMd::Node(vec![
        Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1),
    ]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    // 1. Native f16 + 16-bit storage: zero atomics, array<f16> SSBOs, StorageBuffer16BitAccess only.
    let opts_16bit = CompileOptions {
        has_float16: true,
        has_storage_16bit: true,
        ..Default::default()
    };
    let lowered_16 =
        lower_kernel(&m, "scalar_half_storage_kernel", &opts_16bit).expect("16-bit storage lower");
    assert!(
        lowered_16.bindings.iter().all(|b| !b.atomic),
        "native 16-bit storage should eliminate atomic<u32> RMW on scalar half stores: {:?}",
        lowered_16.bindings
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_16).expect("16-bit storage to_spirv");
        let caps = spv_capabilities(&words);
        assert!(caps.contains(&9), "expected Float16 (9): {caps:?}");
        assert!(caps.contains(&4433), "expected StorageBuffer16BitAccess (4433): {caps:?}");
        assert!(!caps.contains(&4434), "unexpected UniformAndStorageBuffer16BitAccess (4434): {caps:?}");
        assert!(!caps.contains(&4436), "unexpected StorageInputOutput16 (4436): {caps:?}");
        let ops = collect_spv_opcodes(&words);
        assert!(
            !ops.contains(&227) && !ops.contains(&238) && !ops.contains(&239),
            "native 16-bit storage must emit ZERO atomic ops"
        );
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::all(), true);
    }

    // 2. Native f16 WITHOUT 16-bit storage: output stays atomic<u32>, zero 4433/4434 caps.
    let opts_f16_only = CompileOptions {
        has_float16: true,
        has_storage_16bit: false,
        ..Default::default()
    };
    let lowered_f16 =
        lower_kernel(&m, "scalar_half_storage_kernel", &opts_f16_only).expect("f16-only lower");
    assert!(
        lowered_f16.bindings.iter().any(|b| b.binding == 1 && b.atomic),
        "without has_storage_16bit, scalar half store must keep atomic<u32>"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_f16).expect("f16-only to_spirv");
        let caps = spv_capabilities(&words);
        assert!(caps.contains(&9), "expected Float16 (9): {caps:?}");
        assert!(!caps.contains(&4433) && !caps.contains(&4434), "must strip 16-bit storage caps: {caps:?}");
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::SHADER_FLOAT16, true);
    }

    // 3. Default conservative mode: valid WGSL + SPIR-V with f32 widening and zero 16-bit caps.
    let lowered_compat =
        lower_kernel(&m, "scalar_half_storage_kernel", &CompileOptions::default())
            .expect("compat scalar half lower");
    let _ = assert_valid_wgsl_and_spirv(
        &lowered_compat,
        naga::ShaderStage::Compute,
        &lowered_compat.entry_point,
    );
}

#[test]
fn native_f16_math_bit_unpack_and_derivative_intrinsics_validate() {
    // Part 1: Compute kernel exercising pow, log10, copysign, isinf, isfinite, and
    // unpack.unorm4x8_srgb under native f16.
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f16 = push_ty(&mut m, AirType::Half);
    let ty_v4f16 = push_ty(&mut m, AirType::Vector { elem: ty_f16, len: 4 });
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_ptr_f16 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_f16),
            addr_space: 1,
        },
    );
    let ty_ptr_v4f16 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4f16),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_f16, ty_ptr_i32, ty_ptr_v4f16, ty_i32],
            vararg: false,
        },
    );
    let ty_pow = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f16,
            params: vec![ty_f16, ty_f16],
            vararg: false,
        },
    );
    let ty_log10 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f16,
            params: vec![ty_f16],
            vararg: false,
        },
    );
    let ty_log10_v4 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v4f16,
            params: vec![ty_v4f16],
            vararg: false,
        },
    );
    let ty_copysign = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_f16,
            params: vec![ty_f16, ty_f16],
            vararg: false,
        },
    );
    let ty_pred_f16 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i1,
            params: vec![ty_f16],
            vararg: false,
        },
    );
    let ty_unpack_srgb = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v4f16,
            params: vec![ty_i32],
            vararg: false,
        },
    );

    // Module values: 0 = entry, 1..6 = intrinsic prototypes, 7..10 = i32 0..3, 11 = half 1.0, 12 = half 0.0
    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_pow, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_log10, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_log10_v4, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_copysign, kind: AirValueKind::Function(4) },
        AirValue { ty: ty_pred_f16, kind: AirValueKind::Function(5) },
        AirValue { ty: ty_pred_f16, kind: AirValueKind::Function(6) },
        AirValue { ty: ty_unpack_srgb, kind: AirValueKind::Function(7) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
        AirValue { ty: ty_f16, kind: AirValueKind::Const(AirConst::Float16(0x3C00)) },
        AirValue { ty: ty_f16, kind: AirValueKind::Const(AirConst::Float16(0x0000)) },
    ];
    let (fn_pow, fn_log10, fn_log10_v4, fn_copysign, fn_isinf, fn_isfinite, fn_unpack) =
        (1, 2, 3, 4, 5, 6, 7);
    let (c0, c1, c2, c3, h_one, h_zero) = (8, 9, 10, 11, 12, 13);

    let base = m.module_values.len();
    let (a_in, a_packed, a_out, a_gid) = (base, base + 1, base + 2, base + 3);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_f16, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_ptr_v4f16, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
    ];
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let p_in = push_v(ty_ptr_f16);
    let h_x = push_v(ty_f16);
    let h_pow = push_v(ty_f16);
    let h_log = push_v(ty_f16);
    let h_cs = push_v(ty_f16);
    let b_inf = push_v(ty_i1);
    let b_fin = push_v(ty_i1);
    let h_inf = push_v(ty_f16);
    let h_fin = push_v(ty_f16);
    let h_sum = push_v(ty_f16);
    let p_pk = push_v(ty_ptr_i32);
    let u_pk = push_v(ty_i32);
    let v_unp = push_v(ty_v4f16);
    let v_log = push_v(ty_v4f16);
    let v_ins = push_v(ty_v4f16);
    let p_out = push_v(ty_ptr_v4f16);

    let insts = vec![
        AirInst::Gep { result: p_in, ty: ty_ptr_f16, source_elem_ty: Some(ty_f16), base: a_in, indices: vec![a_gid] },
        AirInst::Load { result: h_x, ty: ty_f16, ptr: p_in, align: 2 },
        AirInst::Call { result: Some(h_pow), ty: ty_f16, callee: fn_pow, args: vec![h_x, h_one] },
        AirInst::Call { result: Some(h_log), ty: ty_f16, callee: fn_log10, args: vec![h_pow] },
        AirInst::Call { result: Some(h_cs), ty: ty_f16, callee: fn_copysign, args: vec![h_log, h_x] },
        AirInst::Call { result: Some(b_inf), ty: ty_i1, callee: fn_isinf, args: vec![h_cs] },
        AirInst::Call { result: Some(b_fin), ty: ty_i1, callee: fn_isfinite, args: vec![h_cs] },
        AirInst::Select { result: h_inf, ty: ty_f16, cond: b_inf, true_val: h_one, false_val: h_zero },
        AirInst::Select { result: h_fin, ty: ty_f16, cond: b_fin, true_val: h_cs, false_val: h_inf },
        AirInst::BinOp { result: h_sum, ty: ty_f16, op: BinOp::FAdd, lhs: h_fin, rhs: h_inf },
        AirInst::Gep { result: p_pk, ty: ty_ptr_i32, source_elem_ty: Some(ty_i32), base: a_packed, indices: vec![a_gid] },
        AirInst::Load { result: u_pk, ty: ty_i32, ptr: p_pk, align: 4 },
        AirInst::Call { result: Some(v_unp), ty: ty_v4f16, callee: fn_unpack, args: vec![u_pk] },
        AirInst::Call { result: Some(v_log), ty: ty_v4f16, callee: fn_log10_v4, args: vec![v_unp] },
        AirInst::InsertElement { result: v_ins, ty: ty_v4f16, vec: v_log, elem: h_sum, index: c0 },
        AirInst::Gep { result: p_out, ty: ty_ptr_v4f16, source_elem_ty: Some(ty_v4f16), base: a_out, indices: vec![a_gid] },
        AirInst::Store { ptr: p_out, val: v_ins, align: 8 },
        AirInst::Ret { val: None },
    ];

    let proto = |name: &str, vid: ValueId, fty: TypeId, ret: TypeId, params: Vec<TypeId>| AirFunction {
        name: name.to_string(),
        value_id: vid,
        func_ty: fty,
        ret_ty: ret,
        param_tys: params,
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
    };
    m.functions = vec![
        AirFunction {
            name: "f16_intrinsics_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_f16, ty_ptr_i32, ty_ptr_v4f16, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
        },
        proto("air.pow.f16", fn_pow, ty_pow, ty_f16, vec![ty_f16, ty_f16]),
        proto("air.log10.f16", fn_log10, ty_log10, ty_f16, vec![ty_f16]),
        proto("air.log10.v4f16", fn_log10_v4, ty_log10_v4, ty_v4f16, vec![ty_v4f16]),
        proto("air.copysign.f16", fn_copysign, ty_copysign, ty_f16, vec![ty_f16, ty_f16]),
        proto("air.isinf.f16", fn_isinf, ty_pred_f16, ty_i1, vec![ty_f16]),
        proto("air.isfinite.f16", fn_isfinite, ty_pred_f16, ty_i1, vec![ty_f16]),
        proto("air.unpack.unorm4x8_srgb.v4f16", fn_unpack, ty_unpack_srgb, ty_v4f16, vec![ty_i32]),
    ];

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
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_ro), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_buf), Some(m_loc), Some(m_2), Some(m_rw), Some(m_as), Some(m_1)]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let f16_opts = CompileOptions {
        has_float16: true,
        ..Default::default()
    };
    let lowered = lower_kernel(&m, "f16_intrinsics_kernel", &f16_opts)
        .expect("native f16 pow/log10/copysign/isinf/isfinite/unpack_srgb must lower cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("native f16 intrinsics to_spirv");
        let caps = spv_capabilities(&words);
        assert!(caps.contains(&9), "expected Float16 (9): {caps:?}");
        assert!(!caps.contains(&22), "must not require Int16 (22) for copysign/isinf/isfinite: {caps:?}");
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::SHADER_FLOAT16, true);
    }

    // Part 2: Fragment shader exercising dfdx, dfdy, and fwidth on native half / <2 x half>.
    let mut fm = empty_air_module();
    let f_i32 = push_ty(&mut fm, AirType::Int(32));
    let f_f32 = push_ty(&mut fm, AirType::Float);
    let f_f16 = push_ty(&mut fm, AirType::Half);
    let f_v2f16 = push_ty(&mut fm, AirType::Vector { elem: f_f16, len: 2 });
    let f_v4f32 = push_ty(&mut fm, AirType::Vector { elem: f_f32, len: 4 });
    let f_fn = push_ty(
        &mut fm,
        AirType::Function {
            ret: f_v4f32,
            params: vec![f_v4f32],
            vararg: false,
        },
    );
    let f_df_s = push_ty(
        &mut fm,
        AirType::Function {
            ret: f_f16,
            params: vec![f_f16],
            vararg: false,
        },
    );
    let f_df_v2 = push_ty(
        &mut fm,
        AirType::Function {
            ret: f_v2f16,
            params: vec![f_v2f16],
            vararg: false,
        },
    );
    fm.module_values = vec![
        AirValue { ty: f_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: f_df_s, kind: AirValueKind::Function(1) },
        AirValue { ty: f_df_s, kind: AirValueKind::Function(2) },
        AirValue { ty: f_df_v2, kind: AirValueKind::Function(3) },
        AirValue { ty: f_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: f_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: f_v2f16, kind: AirValueKind::Const(AirConst::Null) },
        AirValue { ty: f_v4f32, kind: AirValueKind::Const(AirConst::Null) },
    ];
    let fb = fm.module_values.len();
    let a_pos = fb;
    let mut flv = vec![AirValue { ty: f_v4f32, kind: AirValueKind::Arg(0) }];
    let mut fpush = |ty: TypeId| -> ValueId {
        let id = fb + flv.len();
        flv.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let fx = fpush(f_f32);
    let fh = fpush(f_f16);
    let fdx = fpush(f_f16);
    let fdy = fpush(f_f16);
    let fv2_0 = fpush(f_v2f16);
    let fv2_1 = fpush(f_v2f16);
    let ffw = fpush(f_v2f16);
    let ffw0 = fpush(f_f16);
    let ff32 = fpush(f_f32);
    let fout = fpush(f_v4f32);
    let finsts = vec![
        AirInst::ExtractElement { result: fx, ty: f_f32, vec: a_pos, index: 4 },
        AirInst::Cast { result: fh, ty: f_f16, op: CastOp::FpTrunc, operand: fx },
        AirInst::Call { result: Some(fdx), ty: f_f16, callee: 1, args: vec![fh] },
        AirInst::Call { result: Some(fdy), ty: f_f16, callee: 2, args: vec![fh] },
        AirInst::InsertElement { result: fv2_0, ty: f_v2f16, vec: 6, elem: fdx, index: 4 },
        AirInst::InsertElement { result: fv2_1, ty: f_v2f16, vec: fv2_0, elem: fdy, index: 5 },
        AirInst::Call { result: Some(ffw), ty: f_v2f16, callee: 3, args: vec![fv2_1] },
        AirInst::ExtractElement { result: ffw0, ty: f_f16, vec: ffw, index: 4 },
        AirInst::Cast { result: ff32, ty: f_f32, op: CastOp::FpExt, operand: ffw0 },
        AirInst::InsertElement { result: fout, ty: f_v4f32, vec: 7, elem: ff32, index: 4 },
        AirInst::Ret { val: Some(fout) },
    ];
    fm.functions = vec![
        AirFunction {
            name: "f16_derivatives_frag".to_string(),
            value_id: 0,
            func_ty: f_fn,
            ret_ty: f_v4f32,
            param_tys: vec![f_v4f32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: fb,
            local_values: flv,
            blocks: vec![AirBasicBlock { insts: finsts }],
        },
        proto("air.dfdx.f16", 1, f_df_s, f_f16, vec![f_f16]),
        proto("air.dfdy.f16", 2, f_df_s, f_f16, vec![f_f16]),
        proto("air.fwidth.v2f16", 3, f_df_v2, f_v2f16, vec![f_v2f16]),
    ];
    let mut fmd = Vec::new();
    let mut fadd = |x: AirMd| -> MdId {
        let id = fmd.len();
        fmd.push(x);
        id
    };
    let fm_fn = fadd(AirMd::Value { ty: f_fn, val: 0 });
    let fm_0 = fadd(AirMd::Value { ty: f_i32, val: 4 });
    let fm_pos = fadd(AirMd::String("air.position".to_string()));
    let fm_ro = fadd(AirMd::String("air.render_target".to_string()));
    let fm_out = fadd(AirMd::Node(vec![Some(fm_ro), Some(fm_0), Some(fm_0)]));
    let fm_outs = fadd(AirMd::Node(vec![Some(fm_out)]));
    let fm_in = fadd(AirMd::Node(vec![Some(fm_0), Some(fm_pos)]));
    let fm_ins = fadd(AirMd::Node(vec![Some(fm_in)]));
    let fm_root = fadd(AirMd::Node(vec![Some(fm_fn), Some(fm_outs), Some(fm_ins)]));
    fm.metadata = fmd;
    fm.named_metadata.insert("air.fragment".to_string(), vec![fm_root]);

    let lowered_frag = lower_shader(
        &fm,
        "f16_derivatives_frag",
        Some(air2_core::ShaderStageKind::Fragment),
        &f16_opts,
    )
    .expect("native f16 dfdx/dfdy/fwidth must lower cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_frag).expect("native f16 derivatives to_spirv");
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::SHADER_FLOAT16, true);
    }
}

#[test]
fn dynamic_byte_offset_with_align16_annotation_stays_u32_storage() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i8 = push_ty(&mut m, AirType::Int(8));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_f32 = push_ty(&mut m, AirType::Float);
    let ty_v4f32 = push_ty(&mut m, AirType::Vector { elem: ty_f32, len: 4 });
    let ty_ptr_i8 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i8),
            addr_space: 1,
        },
    );
    let ty_ptr_v4f32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v4f32),
            addr_space: 1,
        },
    );
    let ty_ptr_i32 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i8, ty_ptr_i32, ty_i32],
            vararg: false,
        },
    );

    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
    ];
    let base = m.module_values.len();
    let (a_buf, a_offs, a_gid) = (base, base + 1, base + 2);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_i8, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_i32, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };
    let p_off = push_v(ty_ptr_i32);
    let dyn_off = push_v(ty_i32);
    let p_byte = push_v(ty_ptr_i8);
    let p_vec = push_v(ty_ptr_v4f32);
    let val = push_v(ty_v4f32);

    let insts = vec![
        AirInst::Gep { result: p_off, ty: ty_ptr_i32, source_elem_ty: Some(ty_i32), base: a_offs, indices: vec![a_gid] },
        AirInst::Load { result: dyn_off, ty: ty_i32, ptr: p_off, align: 4 },
        // Dynamic byte offset with LLVM align 16 annotation cannot be trusted as binding-relative.
        AirInst::Gep { result: p_byte, ty: ty_ptr_i8, source_elem_ty: Some(ty_i8), base: a_buf, indices: vec![dyn_off] },
        AirInst::Cast { result: p_vec, ty: ty_ptr_v4f32, op: CastOp::BitCast, operand: p_byte },
        AirInst::Load { result: val, ty: ty_v4f32, ptr: p_vec, align: 16 },
        AirInst::Store { ptr: p_vec, val, align: 16 },
        AirInst::Ret { val: None },
    ];

    m.functions.push(AirFunction {
        name: "dyn_offset_align16_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i8, ty_ptr_i32, ty_i32],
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
    let m_0 = add_md(AirMd::Value { ty: ty_i32, val: 1 });
    let m_1 = add_md(AirMd::Value { ty: ty_i32, val: 2 });
    let m_2 = add_md(AirMd::Value { ty: ty_i32, val: 3 });
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_ro), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "dyn_offset_align16_kernel", &CompileOptions::default())
        .expect("dynamic byte offset kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        wgsl.contains("var<storage, read_write> buf_0_: array<u32>"),
        "dynamic byte offset with align 16 must NOT promote to array<vec4<u32>>:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("array<vec4<u32>>"),
        "unexpected vec4 promotion on dynamic byte offset:\n{wgsl}"
    );
}

#[test]
fn native_i64_vector_bitops_and_funnel_shifts_emit_valid_spirv() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i1 = push_ty(&mut m, AirType::Int(1));
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_v2i64 = push_ty(&mut m, AirType::Vector { elem: ty_i64, len: 2 });
    let ty_ptr_v2i64 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_v2i64),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_v2i64, ty_ptr_v2i64, ty_i32],
            vararg: false,
        },
    );
    let ty_ctz_v2 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v2i64,
            params: vec![ty_v2i64, ty_i1],
            vararg: false,
        },
    );
    let ty_un_v2 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v2i64,
            params: vec![ty_v2i64],
            vararg: false,
        },
    );
    let ty_fsh_s = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64, ty_i64, ty_i64],
            vararg: false,
        },
    );
    let ty_fsh_v2 = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_v2i64,
            params: vec![ty_v2i64, ty_v2i64, ty_v2i64],
            vararg: false,
        },
    );

    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_ctz_v2, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_ctz_v2, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_un_v2, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_un_v2, kind: AirValueKind::Function(4) },
        AirValue { ty: ty_fsh_s, kind: AirValueKind::Function(5) },
        AirValue { ty: ty_fsh_s, kind: AirValueKind::Function(6) },
        AirValue { ty: ty_fsh_v2, kind: AirValueKind::Function(7) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i1, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i64, kind: AirValueKind::Const(AirConst::Int(13)) },
    ];
    let (fn_ctlz, fn_cttz, fn_ctpop, fn_bitrev, fn_fshl, fn_fshr, fn_fshl_v2) =
        (1, 2, 3, 4, 5, 6, 7);
    let (c0, c1, c2, c_false, c_sh64) = (8, 9, 10, 11, 12);

    let base = m.module_values.len();
    let (a_in, a_out, a_gid) = (base, base + 1, base + 2);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_v2i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_v2i64, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let p_in = push_v(ty_ptr_v2i64);
    let v_in = push_v(ty_v2i64);
    let v_lz = push_v(ty_v2i64);
    let v_tz = push_v(ty_v2i64);
    let v_pop = push_v(ty_v2i64);
    let v_rev = push_v(ty_v2i64);
    let v_vfsh = push_v(ty_v2i64);
    let s0 = push_v(ty_i64);
    let s1 = push_v(ty_i64);
    let s_fl = push_v(ty_i64);
    let s_fr = push_v(ty_i64);
    let v_m0 = push_v(ty_v2i64);
    let v_m1 = push_v(ty_v2i64);
    let v_sum = push_v(ty_v2i64);
    let p_out = push_v(ty_ptr_v2i64);

    let insts = vec![
        AirInst::Gep { result: p_in, ty: ty_ptr_v2i64, source_elem_ty: Some(ty_v2i64), base: a_in, indices: vec![a_gid] },
        AirInst::Load { result: v_in, ty: ty_v2i64, ptr: p_in, align: 16 },
        AirInst::Call { result: Some(v_lz), ty: ty_v2i64, callee: fn_ctlz, args: vec![v_in, c_false] },
        AirInst::Call { result: Some(v_tz), ty: ty_v2i64, callee: fn_cttz, args: vec![v_in, c_false] },
        AirInst::Call { result: Some(v_pop), ty: ty_v2i64, callee: fn_ctpop, args: vec![v_lz] },
        AirInst::Call { result: Some(v_rev), ty: ty_v2i64, callee: fn_bitrev, args: vec![v_tz] },
        AirInst::Call { result: Some(v_vfsh), ty: ty_v2i64, callee: fn_fshl_v2, args: vec![v_pop, v_rev, v_in] },
        AirInst::ExtractElement { result: s0, ty: ty_i64, vec: v_vfsh, index: c0 },
        AirInst::ExtractElement { result: s1, ty: ty_i64, vec: v_vfsh, index: c1 },
        AirInst::Call { result: Some(s_fl), ty: ty_i64, callee: fn_fshl, args: vec![s0, s1, c_sh64] },
        AirInst::Call { result: Some(s_fr), ty: ty_i64, callee: fn_fshr, args: vec![s_fl, s1, c_sh64] },
        AirInst::InsertElement { result: v_m0, ty: ty_v2i64, vec: v_vfsh, elem: s_fl, index: c0 },
        AirInst::InsertElement { result: v_m1, ty: ty_v2i64, vec: v_m0, elem: s_fr, index: c1 },
        AirInst::BinOp { result: v_sum, ty: ty_v2i64, op: BinOp::Add, lhs: v_m1, rhs: v_rev },
        AirInst::Gep { result: p_out, ty: ty_ptr_v2i64, source_elem_ty: Some(ty_v2i64), base: a_out, indices: vec![a_gid] },
        AirInst::Store { ptr: p_out, val: v_sum, align: 16 },
        AirInst::Ret { val: None },
    ];

    let proto = |name: &str, vid: ValueId, fty: TypeId, ret: TypeId, params: Vec<TypeId>| AirFunction {
        name: name.to_string(),
        value_id: vid,
        func_ty: fty,
        ret_ty: ret,
        param_tys: params,
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
    };
    m.functions = vec![
        AirFunction {
            name: "i64_vbitops_funnel_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_v2i64, ty_ptr_v2i64, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
        },
        proto("llvm.ctlz.v2i64", fn_ctlz, ty_ctz_v2, ty_v2i64, vec![ty_v2i64, ty_i1]),
        proto("llvm.cttz.v2i64", fn_cttz, ty_ctz_v2, ty_v2i64, vec![ty_v2i64, ty_i1]),
        proto("llvm.ctpop.v2i64", fn_ctpop, ty_un_v2, ty_v2i64, vec![ty_v2i64]),
        proto("llvm.bitreverse.v2i64", fn_bitrev, ty_un_v2, ty_v2i64, vec![ty_v2i64]),
        proto("llvm.fshl.i64", fn_fshl, ty_fsh_s, ty_i64, vec![ty_i64, ty_i64, ty_i64]),
        proto("llvm.fshr.i64", fn_fshr, ty_fsh_s, ty_i64, vec![ty_i64, ty_i64, ty_i64]),
        proto("llvm.fshl.v2i64", fn_fshl_v2, ty_fsh_v2, ty_v2i64, vec![ty_v2i64, ty_v2i64, ty_v2i64]),
    ];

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
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let opts = CompileOptions {
        has_int64: true,
        ..Default::default()
    };
    let lowered = lower_kernel(&m, "i64_vbitops_funnel_kernel", &opts)
        .expect("native i64 vector bitops and funnel shifts must lower cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("native i64 vbitops/funnel to_spirv");
        let caps = spv_capabilities(&words);
        assert!(caps.contains(&11), "expected Int64 (11): {caps:?}");
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::SHADER_INT64, true);
    }
}

#[test]
fn native_i64_subgroup_collectives_baseline_and_without_extended_types() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_i64 = push_ty(&mut m, AirType::Int(64));
    let ty_ptr_i64 = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i64),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_i64, ty_ptr_i64, ty_i32],
            vararg: false,
        },
    );
    let ty_sg_un = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64],
            vararg: false,
        },
    );
    let ty_sg_shuf = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_i64,
            params: vec![ty_i64, ty_i32],
            vararg: false,
        },
    );

    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_sg_un, kind: AirValueKind::Function(1) },
        AirValue { ty: ty_sg_un, kind: AirValueKind::Function(2) },
        AirValue { ty: ty_sg_un, kind: AirValueKind::Function(3) },
        AirValue { ty: ty_sg_un, kind: AirValueKind::Function(4) },
        AirValue { ty: ty_sg_shuf, kind: AirValueKind::Function(5) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
    ];
    let (fn_sum, fn_min, fn_scan, fn_and, fn_shuf) = (1, 2, 3, 4, 5);
    let (c0, c1, c2) = (6, 7, 8);

    let base = m.module_values.len();
    let (a_in, a_out, a_gid) = (base, base + 1, base + 2);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_i64, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_i64, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(2) },
    ];
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let p_in = push_v(ty_ptr_i64);
    let v_in = push_v(ty_i64);
    let v_sum = push_v(ty_i64);
    let v_min = push_v(ty_i64);
    let v_scan = push_v(ty_i64);
    let v_and = push_v(ty_i64);
    let v_shuf = push_v(ty_i64);
    let t0 = push_v(ty_i64);
    let t1 = push_v(ty_i64);
    let t2 = push_v(ty_i64);
    let t3 = push_v(ty_i64);
    let p_out = push_v(ty_ptr_i64);

    let insts = vec![
        AirInst::Gep { result: p_in, ty: ty_ptr_i64, source_elem_ty: Some(ty_i64), base: a_in, indices: vec![a_gid] },
        AirInst::Load { result: v_in, ty: ty_i64, ptr: p_in, align: 8 },
        AirInst::Call { result: Some(v_sum), ty: ty_i64, callee: fn_sum, args: vec![v_in] },
        AirInst::Call { result: Some(v_min), ty: ty_i64, callee: fn_min, args: vec![v_in] },
        AirInst::Call { result: Some(v_scan), ty: ty_i64, callee: fn_scan, args: vec![v_in] },
        AirInst::Call { result: Some(v_and), ty: ty_i64, callee: fn_and, args: vec![v_in] },
        AirInst::Call { result: Some(v_shuf), ty: ty_i64, callee: fn_shuf, args: vec![v_in, c1] },
        AirInst::BinOp { result: t0, ty: ty_i64, op: BinOp::Add, lhs: v_sum, rhs: v_min },
        AirInst::BinOp { result: t1, ty: ty_i64, op: BinOp::Add, lhs: t0, rhs: v_scan },
        AirInst::BinOp { result: t2, ty: ty_i64, op: BinOp::Xor, lhs: t1, rhs: v_and },
        AirInst::BinOp { result: t3, ty: ty_i64, op: BinOp::Add, lhs: t2, rhs: v_shuf },
        AirInst::Gep { result: p_out, ty: ty_ptr_i64, source_elem_ty: Some(ty_i64), base: a_out, indices: vec![a_gid] },
        AirInst::Store { ptr: p_out, val: t3, align: 8 },
        AirInst::Ret { val: None },
    ];

    let proto = |name: &str, vid: ValueId, fty: TypeId, ret: TypeId, params: Vec<TypeId>| AirFunction {
        name: name.to_string(),
        value_id: vid,
        func_ty: fty,
        ret_ty: ret,
        param_tys: params,
        is_proto: true,
        section: String::new(),
        strtab_range: None,
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
    };
    m.functions = vec![
        AirFunction {
            name: "i64_subgroup_collectives_kernel".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_i64, ty_ptr_i64, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
        },
        proto("air.simd_sum.u.i64", fn_sum, ty_sg_un, ty_i64, vec![ty_i64]),
        proto("air.simd_min.s.i64", fn_min, ty_sg_un, ty_i64, vec![ty_i64]),
        proto("air.simd_prefix_inclusive_sum.u.i64", fn_scan, ty_sg_un, ty_i64, vec![ty_i64]),
        proto("air.simd_and.u.i64", fn_and, ty_sg_un, ty_i64, vec![ty_i64]),
        proto("air.simd_shuffle_xor.i64", fn_shuf, ty_sg_shuf, ty_i64, vec![ty_i64, ty_i32]),
    ];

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
    let m_buf = add_md(AirMd::String("air.buffer".to_string()));
    let m_loc = add_md(AirMd::String("air.location_index".to_string()));
    let m_ro = add_md(AirMd::String("air.read".to_string()));
    let m_rw = add_md(AirMd::String("air.read_write".to_string()));
    let m_as = add_md(AirMd::String("air.address_space".to_string()));
    let m_gid = add_md(AirMd::String("air.thread_position_in_grid".to_string()));
    let empty = add_md(AirMd::Node(vec![]));
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_0), Some(m_ro), Some(m_as), Some(m_1)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_1)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_gid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    // Helper: inspect SPIR-V for any OpGroupNonUniform* instruction with a 64-bit integer result type.
    #[cfg(not(target_arch = "wasm32"))]
    let has_64bit_group_non_uniform_op = |words: &[u32]| -> bool {
        let mut int64_tys = std::collections::HashSet::new();
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            let inst = &words[pos..pos + wc];
            pos += wc;
            if (op == 21 && wc >= 3 && inst[2] == 64)
                || (op == 23 && wc >= 3 && int64_tys.contains(&inst[2]))
            {
                int64_tys.insert(inst[1]);
            } else if (333..=364).contains(&op) && wc >= 3 && int64_tys.contains(&inst[1]) {
                return true;
            }
        }
        false
    };

    // 1. Baseline emulation (models 16-lane subgroup GPUs): uses workgroup lo/hi scratch, zero group ops.
    let opts_baseline = CompileOptions {
        has_int64: true,
        matrix_tier: SubgroupMatrixTier::Baseline,
        has_subgroup_extended_types: false,
        ..Default::default()
    };
    let lowered_base = lower_kernel(&m, "i64_subgroup_collectives_kernel", &opts_baseline)
        .expect("Baseline 64-bit subgroup collectives must lower cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_base).expect("Baseline i64 subgroup to_spirv");
        assert!(
            !has_64bit_group_non_uniform_op(&words),
            "Baseline tier must not emit 64-bit OpGroupNonUniform* ops"
        );
        validate_spirv_roundtrip_with_caps(&words, naga::valid::Capabilities::SHADER_INT64, true);
    }

    // 2. 32-lane Subgroups WITHOUT shaderSubgroupExtendedTypes: zero 64-bit OpGroupNonUniform* ops.
    let opts_no_ext = CompileOptions {
        has_int64: true,
        matrix_tier: SubgroupMatrixTier::Subgroups,
        has_subgroup_extended_types: false,
        ..Default::default()
    };
    let lowered_no_ext = lower_kernel(&m, "i64_subgroup_collectives_kernel", &opts_no_ext)
        .expect("Subgroups without extended types must lower 64-bit collectives cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_no_ext).expect("no-ext i64 subgroup to_spirv");
        assert!(
            !has_64bit_group_non_uniform_op(&words),
            "without has_subgroup_extended_types, SPIR-V must not emit 64-bit OpGroupNonUniform*"
        );
        validate_spirv_roundtrip_with_caps(
            &words,
            naga::valid::Capabilities::SHADER_INT64 | naga::valid::Capabilities::SUBGROUP,
            true,
        );
    }

    // 3. 32-lane Subgroups WITH shaderSubgroupExtendedTypes: emits native 64-bit OpGroupNonUniform*.
    let opts_ext = CompileOptions {
        has_int64: true,
        matrix_tier: SubgroupMatrixTier::Subgroups,
        has_subgroup_extended_types: true,
        ..Default::default()
    };
    let lowered_ext = lower_kernel(&m, "i64_subgroup_collectives_kernel", &opts_ext)
        .expect("Subgroups with extended types must lower 64-bit collectives cleanly");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered_ext).expect("ext i64 subgroup to_spirv");
        assert!(
            has_64bit_group_non_uniform_op(&words),
            "with has_subgroup_extended_types, SPIR-V should emit native 64-bit OpGroupNonUniform*"
        );
        validate_spirv_roundtrip_with_caps(
            &words,
            naga::valid::Capabilities::SHADER_INT64 | naga::valid::Capabilities::SUBGROUP,
            true,
        );
    }
}

#[test]
fn dynamic_threadgroup_args_emit_canonical_slot_opnames_out_of_order() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_dev = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_ptr_tg = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 3,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            // Out-of-order dynamic threadgroup args: slot 1 first, slot 0 second.
            params: vec![ty_ptr_tg, ty_ptr_tg, ty_ptr_dev, ty_i32],
            vararg: false,
        },
    );

    m.module_values = vec![
        AirValue { ty: ty_fn, kind: AirValueKind::Function(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(0)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(1)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(2)) },
        AirValue { ty: ty_i32, kind: AirValueKind::Const(AirConst::Int(3)) },
    ];
    let (c0, c1, c2, c3) = (1, 2, 3, 4);

    let base = m.module_values.len();
    let (a_tg1, a_tg0, a_out, a_tid) = (base, base + 1, base + 2, base + 3);
    let mut local_values = vec![
        AirValue { ty: ty_ptr_tg, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_ptr_tg, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_ptr_dev, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
    ];
    let mut push_v = |ty: TypeId| -> ValueId {
        let id = base + local_values.len();
        local_values.push(AirValue { ty, kind: AirValueKind::Inst });
        id
    };

    let p_tg1 = push_v(ty_ptr_tg);
    let p_tg0 = push_v(ty_ptr_tg);
    let v_tg1 = push_v(ty_i32);
    let v_tg0 = push_v(ty_i32);
    let v_sum = push_v(ty_i32);
    let p_out = push_v(ty_ptr_dev);

    let insts = vec![
        AirInst::Gep { result: p_tg1, ty: ty_ptr_tg, source_elem_ty: Some(ty_i32), base: a_tg1, indices: vec![a_tid] },
        AirInst::Gep { result: p_tg0, ty: ty_ptr_tg, source_elem_ty: Some(ty_i32), base: a_tg0, indices: vec![a_tid] },
        AirInst::Store { ptr: p_tg1, val: a_tid, align: 4 },
        AirInst::Store { ptr: p_tg0, val: c1, align: 4 },
        AirInst::Load { result: v_tg1, ty: ty_i32, ptr: p_tg1, align: 4 },
        AirInst::Load { result: v_tg0, ty: ty_i32, ptr: p_tg0, align: 4 },
        AirInst::BinOp { result: v_sum, ty: ty_i32, op: BinOp::Add, lhs: v_tg1, rhs: v_tg0 },
        AirInst::Gep { result: p_out, ty: ty_ptr_dev, source_elem_ty: Some(ty_i32), base: a_out, indices: vec![a_tid] },
        AirInst::Store { ptr: p_out, val: v_sum, align: 4 },
        AirInst::Ret { val: None },
    ];

    m.functions.push(AirFunction {
        name: "out_of_order_dyn_tg_kernel".to_string(),
        value_id: 0,
        func_ty: ty_fn,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_tg, ty_ptr_tg, ty_ptr_dev, ty_i32],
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
    // Arg 0 -> [[threadgroup(1)]], Arg 1 -> [[threadgroup(0)]]
    let a0 = add_md(AirMd::Node(vec![Some(m_0), Some(m_buf), Some(m_loc), Some(m_1), Some(m_rw), Some(m_as), Some(m_3)]));
    let a1 = add_md(AirMd::Node(vec![Some(m_1), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_3)]));
    let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_buf), Some(m_loc), Some(m_0), Some(m_rw), Some(m_as), Some(m_1)]));
    let a3 = add_md(AirMd::Node(vec![Some(m_3), Some(m_tid)]));
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(&m, "out_of_order_dyn_tg_kernel", &CompileOptions::default())
        .expect("out-of-order dynamic threadgroup kernel must lower cleanly");
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(wgsl.contains("tg_dyn_slot_1"), "expected tg_dyn_slot_1 in WGSL:\n{wgsl}");
    assert!(wgsl.contains("tg_dyn_slot_0"), "expected tg_dyn_slot_0 in WGSL:\n{wgsl}");

    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = crate::to_spirv(&lowered).expect("dyn tg to_spirv");
        let mut wg_vars = Vec::new();
        let mut names = std::collections::HashMap::new();
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            let inst = &words[pos..pos + wc];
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
}

#[test]
fn unused_subgroup_builtin_params_do_not_require_subgroup_capability() {
    let mut m = empty_air_module();
    let ty_void = push_ty(&mut m, AirType::Void);
    let ty_i32 = push_ty(&mut m, AirType::Int(32));
    let ty_ptr_dev = push_ty(
        &mut m,
        AirType::Pointer {
            pointee: Some(ty_i32),
            addr_space: 1,
        },
    );
    let ty_fn = push_ty(
        &mut m,
        AirType::Function {
            ret: ty_void,
            params: vec![ty_ptr_dev, ty_i32, ty_i32, ty_i32, ty_i32],
            vararg: false,
        },
    );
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
        name: "unused_subgroup_params_kernel".to_string(),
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
    let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2), Some(a3), Some(a4)]));
    let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
    m.metadata = md;
    m.named_metadata.insert("air.kernel".to_string(), vec![root]);

    let lowered = lower_kernel(
        &m,
        "unused_subgroup_params_kernel",
        &CompileOptions::default(),
    )
    .expect("unused subgroup builtin params should lower cleanly");
    assert!(
        !lowered.uses_subgroups,
        "unreferenced subgroup builtin params must not mark uses_subgroups"
    );
    let wgsl = assert_valid_wgsl_and_spirv(
        &lowered,
        naga::ShaderStage::Compute,
        &lowered.entry_point,
    );
    assert!(
        !wgsl.contains("subgroup_invocation_id")
            && !wgsl.contains("subgroup_id")
            && !wgsl.contains("num_subgroups"),
        "unused subgroup params must not appear in WGSL:\n{wgsl}"
    );
}

#[test]
fn i64_switch_preserves_upper_32_bits_in_wgsl_and_spirv_and_state_machine() {
    let build_i64_switch_module = |irreducible: bool| -> AirModule {
        let mut m = empty_air_module();
        let ty_void = 0;
        let ty_i32 = 1;
        let ty_i64 = 2;
        let ty_ptr_i64 = 3;
        let ty_ptr_i32 = 4;
        let ty_fn = 5;
        let ty_i1 = 6;
        m.types = vec![
            AirType::Void,
            AirType::Int(32),
            AirType::Int(64),
            AirType::Pointer {
                addr_space: 1,
                pointee: Some(ty_i64),
            },
            AirType::Pointer {
                addr_space: 1,
                pointee: Some(ty_i32),
            },
            AirType::Function {
                ret: ty_void,
                params: vec![ty_ptr_i64, ty_ptr_i32, ty_i32],
                vararg: false,
            },
            AirType::Int(1),
        ];
        let c0 = 1;
        let c1 = 2;
        let c2 = 3;
        let c11 = 4;
        let c22 = 5;
        let c33 = 6;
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
                kind: AirValueKind::Const(AirConst::Int(11)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(22)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(33)),
            },
        ];
        let base = m.module_values.len();
        let a_in = base;
        let a_out = base + 1;
        let a_tid = base + 2;
        let v_in_p = base + 3;
        let v_sel = base + 4;
        let v_out_p = base + 5;
        let v_cmp = base + 6;
        let blocks = if !irreducible {
            vec![
                AirBasicBlock {
                    insts: vec![
                        AirInst::Gep {
                            result: v_in_p,
                            ty: ty_ptr_i64,
                            source_elem_ty: Some(ty_i64),
                            base: a_in,
                            indices: vec![a_tid],
                        },
                        AirInst::Load {
                            result: v_sel,
                            ty: ty_i64,
                            ptr: v_in_p,
                            align: 8,
                        },
                        AirInst::Gep {
                            result: v_out_p,
                            ty: ty_ptr_i32,
                            source_elem_ty: Some(ty_i32),
                            base: a_out,
                            indices: vec![a_tid],
                        },
                        AirInst::Switch {
                            cond: v_sel,
                            default_dest: 3,
                            cases: vec![(0u64, 1), (4_294_967_296u64, 2)],
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c11,
                            align: 4,
                        },
                        AirInst::Br { dest: 4 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c22,
                            align: 4,
                        },
                        AirInst::Br { dest: 4 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c33,
                            align: 4,
                        },
                        AirInst::Br { dest: 4 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Ret { val: None }],
                },
            ]
        } else {
            // Irreducible 2-entry loop (blocks 1 <-> 2) forces state-machine lowering on AirInst::Switch.
            vec![
                AirBasicBlock {
                    insts: vec![
                        AirInst::Gep {
                            result: v_in_p,
                            ty: ty_ptr_i64,
                            source_elem_ty: Some(ty_i64),
                            base: a_in,
                            indices: vec![a_tid],
                        },
                        AirInst::Load {
                            result: v_sel,
                            ty: ty_i64,
                            ptr: v_in_p,
                            align: 8,
                        },
                        AirInst::Gep {
                            result: v_out_p,
                            ty: ty_ptr_i32,
                            source_elem_ty: Some(ty_i32),
                            base: a_out,
                            indices: vec![a_tid],
                        },
                        AirInst::Cmp {
                            result: v_cmp,
                            ty: ty_i1,
                            pred: CmpPred::IEq,
                            lhs: a_tid,
                            rhs: c0,
                        },
                        AirInst::CondBr {
                            cond: v_cmp,
                            true_dest: 1,
                            false_dest: 2,
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Switch {
                        cond: v_sel,
                        default_dest: 4,
                        cases: vec![(0u64, 2), (4_294_967_296u64, 3)],
                    }],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c11,
                            align: 4,
                        },
                        AirInst::CondBr {
                            cond: v_cmp,
                            true_dest: 5,
                            false_dest: 1,
                        },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c22,
                            align: 4,
                        },
                        AirInst::Br { dest: 5 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![
                        AirInst::Store {
                            ptr: v_out_p,
                            val: c33,
                            align: 4,
                        },
                        AirInst::Br { dest: 5 },
                    ],
                },
                AirBasicBlock {
                    insts: vec![AirInst::Ret { val: None }],
                },
            ]
        };
        m.functions.push(AirFunction {
            name: "i64_switch_k".to_string(),
            value_id: 0,
            func_ty: ty_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_ptr_i64, ty_ptr_i32, ty_i32],
            is_proto: false,
            section: String::new(),
            strtab_range: None,
            arg_value_base: base,
            local_values: vec![
                AirValue {
                    ty: ty_ptr_i64,
                    kind: AirValueKind::Arg(0),
                },
                AirValue {
                    ty: ty_ptr_i32,
                    kind: AirValueKind::Arg(1),
                },
                AirValue {
                    ty: ty_i32,
                    kind: AirValueKind::Arg(2),
                },
                AirValue {
                    ty: ty_ptr_i64,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i64,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_ptr_i32,
                    kind: AirValueKind::Inst,
                },
                AirValue {
                    ty: ty_i1,
                    kind: AirValueKind::Inst,
                },
            ],
            blocks,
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
        let m_2 = add_md(AirMd::Value {
            ty: ty_i32,
            val: c2,
        });
        let m_buf = add_md(AirMd::String("air.buffer".to_string()));
        let m_loc = add_md(AirMd::String("air.location_index".to_string()));
        let m_ro = add_md(AirMd::String("air.read".to_string()));
        let m_rw = add_md(AirMd::String("air.read_write".to_string()));
        let m_as = add_md(AirMd::String("air.address_space".to_string()));
        let m_tid = add_md(AirMd::String("air.thread_index_in_threadgroup".to_string()));
        let empty = add_md(AirMd::Node(vec![]));
        let a0 = add_md(AirMd::Node(vec![
            Some(m_0),
            Some(m_buf),
            Some(m_loc),
            Some(m_0),
            Some(m_ro),
            Some(m_as),
            Some(m_1),
        ]));
        let a1 = add_md(AirMd::Node(vec![
            Some(m_1),
            Some(m_buf),
            Some(m_loc),
            Some(m_1),
            Some(m_rw),
            Some(m_as),
            Some(m_1),
        ]));
        let a2 = add_md(AirMd::Node(vec![Some(m_2), Some(m_tid)]));
        let args_md = add_md(AirMd::Node(vec![Some(a0), Some(a1), Some(a2)]));
        let root = add_md(AirMd::Node(vec![Some(m_fn), Some(empty), Some(args_md)]));
        m.metadata = md;
        m.named_metadata.insert("air.kernel".to_string(), vec![root]);
        m
    };

    for irreducible in [false, true] {
        let m = build_i64_switch_module(irreducible);

        // 1. WGSL / split-u32 path: both 11u and 22u arms must be preserved with upper-word checks.
        let lowered_wgsl = lower_kernel(&m, "i64_switch_k", &CompileOptions::default())
            .expect("lower split i64 switch");
        let wgsl = assert_valid_wgsl_and_spirv(
            &lowered_wgsl,
            naga::ShaderStage::Compute,
            &lowered_wgsl.entry_point,
        );
        assert!(
            wgsl.contains("11u") && wgsl.contains("22u") && wgsl.contains("33u"),
            "split i64 switch (irreducible={irreducible}) must keep distinct 0 and 2^32 arms:\n{wgsl}"
        );

        // 2. Native-i64 SPIR-V path: must preserve full 64-bit literals and pass spirv-val.
        let spv_opts = CompileOptions {
            has_int64: true,
            ..Default::default()
        };
        let lowered_spv =
            lower_kernel(&m, "i64_switch_k", &spv_opts).expect("lower native i64 switch");
        let words = crate::to_spirv(&lowered_spv).expect("emit native i64 switch SPIR-V");
        let mut saw_11 = false;
        let mut saw_22 = false;
        let mut saw_2_32 = false;
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            if op == 43 && wc == 4 {
                if words[pos + 3] == 11 {
                    saw_11 = true;
                }
                if words[pos + 3] == 22 {
                    saw_22 = true;
                }
            } else if op == 43 && wc == 5 && words[pos + 3] == 0 && words[pos + 4] == 1 {
                saw_2_32 = true;
            }
            pos += wc.max(1);
        }
        assert!(
            saw_11 && saw_22 && saw_2_32,
            "native i64 switch (irreducible={irreducible}) must preserve 64-bit case 1<<32 and both arms"
        );
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let res = child.wait_with_output().unwrap();
            assert!(
                res.status.success(),
                "spirv-val failed for native i64 switch (irreducible={irreducible}): {}",
                String::from_utf8_lossy(&res.stderr)
            );
        }
    }
}
