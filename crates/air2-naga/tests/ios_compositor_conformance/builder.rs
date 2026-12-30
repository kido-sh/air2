// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Clean-room synthetic Apple AIR IR builders for iOS compositor conformance tests.

use std::collections::BTreeMap;

use air2_core::air_ir::{
    AirBasicBlock, AirConst, AirFunction, AirGlobal, AirInst, AirMd, AirModule, AirType, AirValue,
    AirValueKind, AtomicRmwOp, BinOp, CastOp, CmpPred, MdId, TypeId, ValueId,
};
use air2_core::refusal::AIR_ADDR_SPACE_IMAGEBLOCK;

pub struct AirBuilder {
    m: AirModule,
    u32_ty: TypeId,
    small_u32_vals: Vec<ValueId>,
}

impl AirBuilder {
    pub fn new() -> Self {
        let mut b = Self {
            m: AirModule {
                types: Vec::new(),
                globals: Vec::new(),
                functions: Vec::new(),
                module_values: Vec::new(),
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                sections: Vec::new(),
                target_triple: "air64-apple-ios26.0.0".to_string(),
                data_layout: String::new(),
            },
            u32_ty: 0,
            small_u32_vals: Vec::new(),
        };
        let ty_i32 = b.ty(AirType::Int(32));
        b.u32_ty = ty_i32;
        for n in 0..32u64 {
            let v = b.const_int(ty_i32, n);
            b.small_u32_vals.push(v);
        }
        b
    }

    /// Intern `AirType` so identical primitive/composite types reuse the same `TypeId`.
    pub fn ty(&mut self, t: AirType) -> TypeId {
        if let Some(pos) = self.m.types.iter().position(|existing| existing == &t) {
            return pos;
        }
        let id = self.m.types.len();
        self.m.types.push(t);
        id
    }

    pub fn val(&mut self, ty: TypeId, kind: AirValueKind) -> ValueId {
        let id = self.m.module_values.len();
        self.m.module_values.push(AirValue { ty, kind });
        id
    }

    pub fn const_int(&mut self, ty: TypeId, v: u64) -> ValueId {
        self.val(ty, AirValueKind::Const(AirConst::Int(v)))
    }

    pub fn const_f32(&mut self, ty: TypeId, v: f32) -> ValueId {
        self.val(ty, AirValueKind::Const(AirConst::Float32(v)))
    }

    pub fn const_null(&mut self, ty: TypeId) -> ValueId {
        self.val(ty, AirValueKind::Const(AirConst::Null))
    }

    pub fn const_v4f16(&mut self, ty_half: TypeId, ty_v4f16: TypeId, bits: u16) -> ValueId {
        let s = self.val(ty_half, AirValueKind::Const(AirConst::Float16(bits)));
        self.val(
            ty_v4f16,
            AirValueKind::Const(AirConst::Aggregate(vec![s; 4])),
        )
    }

    pub fn add_proto(&mut self, name: &str, ret: TypeId, params: Vec<TypeId>) -> ValueId {
        let fty = self.ty(AirType::Function {
            ret,
            params: params.clone(),
            vararg: false,
        });
        let fidx = self.m.functions.len();
        let vid = self.val(fty, AirValueKind::Function(fidx));
        self.m.functions.push(AirFunction {
            name: name.to_string(),
            value_id: vid,
            func_ty: fty,
            ret_ty: ret,
            param_tys: params,
            is_proto: true,
            section: String::new(),
            arg_value_base: 0,
            local_values: Vec::new(),
            blocks: Vec::new(),
            strtab_range: None,
        });
        vid
    }

    pub fn md_str(&mut self, s: &str) -> MdId {
        let id = self.m.metadata.len();
        self.m.metadata.push(AirMd::String(s.to_string()));
        id
    }

    pub fn md_val(&mut self, ty: TypeId, val: ValueId) -> MdId {
        let id = self.m.metadata.len();
        self.m.metadata.push(AirMd::Value { ty, val });
        id
    }

    pub fn md_u32(&mut self, ty_i32: TypeId, n: u32) -> MdId {
        let v = if (n as usize) < self.small_u32_vals.len() {
            self.small_u32_vals[n as usize]
        } else {
            self.const_int(ty_i32, u64::from(n))
        };
        self.md_val(self.u32_ty, v)
    }

    pub fn md_node(&mut self, ops: Vec<Option<MdId>>) -> MdId {
        let id = self.m.metadata.len();
        self.m.metadata.push(AirMd::Node(ops));
        id
    }

    pub fn add_global(
        &mut self,
        name: &str,
        value_ty: TypeId,
        addr_space: u32,
        is_const: bool,
        init_val: Option<ValueId>,
    ) -> ValueId {
        let ptr_ty = self.ty(AirType::Pointer {
            pointee: Some(value_ty),
            addr_space,
        });
        let gidx = self.m.globals.len();
        let vid = self.val(ptr_ty, AirValueKind::Global(gidx));
        self.m.globals.push(AirGlobal {
            name: name.to_string(),
            value_id: vid,
            value_ty,
            ptr_ty,
            addr_space,
            is_const,
            section: String::new(),
            init_val,
            strtab_range: None,
        });
        vid
    }

    pub fn finish(self) -> AirModule {
        for f in &self.m.functions {
            if !f.is_proto {
                assert_eq!(
                    f.arg_value_base,
                    self.m.module_values.len(),
                    "builder bug: function '{}' arg_value_base ({}) != module_values.len() ({})",
                    f.name,
                    f.arg_value_base,
                    self.m.module_values.len()
                );
                let mut prev_res: Option<ValueId> = None;
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        if let Some(res) = inst.result_id() {
                            if let Some(prev) = prev_res {
                                assert!(
                                    res > prev,
                                    "builder bug: function '{}' has non-monotonic result ID {} after {}",
                                    f.name,
                                    res,
                                    prev
                                );
                            }
                            prev_res = Some(res);
                        }
                    }
                }
            }
        }
        self.m
    }
}

/// Build a synthetic fragment shader performing multi-RT framebuffer fetch (`[[color(0)]]` +
/// `[[color(1)]]`) simulating Liquid Glass translucent backdrop composition on memoryless targets.
pub fn build_liquid_glass_fbfetch_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_half = b.ty(AirType::Half);
    let ty_v4f16 = b.ty(AirType::Vector {
        elem: ty_half,
        len: 4,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_ret_struct = b.ty(AirType::Struct {
        name: Some("GlassOut".to_string()),
        packed: false,
        fields: vec![ty_v4f32, ty_v4f32],
    });

    let c_half_weight = b.const_v4f16(ty_half, ty_v4f16, 0x3800); // 0.5h
    let c_f32_one = b.const_f32(ty_f32, 1.0);
    let c_v4_one = b.val(
        ty_v4f32,
        AirValueKind::Const(AirConst::Aggregate(vec![c_f32_one; 4])),
    );
    let c_undef_ret = b.val(ty_ret_struct, AirValueKind::Const(AirConst::Undef));

    let fn_ty = b.ty(AirType::Function {
        ret: ty_ret_struct,
        params: vec![ty_v4f16, ty_v4f32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let arg_base = b.m.module_values.len();

    // arg0 = [[color(0)]] (half4), arg1 = [[color(1)]] (float4)
    let v_scaled = arg_base + 2;
    let v_ext = arg_base + 3;
    let v_blend = arg_base + 4;
    let v_inv = arg_base + 5;
    let v_s0 = arg_base + 6;
    let v_s1 = arg_base + 7;

    b.m.functions.push(AirFunction {
        name: "glass_memoryless_fbfetch_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_ret_struct,
        param_tys: vec![ty_v4f16, ty_v4f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: vec![
            AirValue { ty: ty_v4f16, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret_struct, kind: AirValueKind::Inst },
            AirValue { ty: ty_ret_struct, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::BinOp {
                    result: v_scaled,
                    ty: ty_v4f16,
                    op: BinOp::FMul,
                    lhs: arg_base,
                    rhs: c_half_weight,
                },
                AirInst::Cast {
                    result: v_ext,
                    ty: ty_v4f32,
                    op: CastOp::FpExt,
                    operand: v_scaled,
                },
                AirInst::BinOp {
                    result: v_blend,
                    ty: ty_v4f32,
                    op: BinOp::FAdd,
                    lhs: v_ext,
                    rhs: arg_base + 1,
                },
                AirInst::BinOp {
                    result: v_inv,
                    ty: ty_v4f32,
                    op: BinOp::FSub,
                    lhs: c_v4_one,
                    rhs: arg_base + 1,
                },
                AirInst::InsertValue {
                    result: v_s0,
                    ty: ty_ret_struct,
                    agg: c_undef_ret,
                    elem: v_blend,
                    indices: vec![0],
                },
                AirInst::InsertValue {
                    result: v_s1,
                    ty: ty_ret_struct,
                    agg: v_s0,
                    elem: v_inv,
                    indices: vec![1],
                },
                AirInst::Ret { val: Some(v_s1) },
            ],
        }],
        strtab_range: None,
    });

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_rt = b.md_str("air.render_target");
    let m_tname = b.md_str("air.arg_type_name");
    let m_aname = b.md_str("air.arg_name");
    let m_half4 = b.md_str("half4");
    let m_float4 = b.md_str("float4");
    let m_c0_n = b.md_str("backdrop_color");
    let m_c1_n = b.md_str("mask_color");
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);

    let out0 = b.md_node(vec![
        Some(m_rt),
        Some(m_0),
        Some(m_0),
        Some(m_tname),
        Some(m_float4),
    ]);
    let out1 = b.md_node(vec![
        Some(m_rt),
        Some(m_1),
        Some(m_0),
        Some(m_tname),
        Some(m_float4),
    ]);
    let outputs = b.md_node(vec![Some(out0), Some(out1)]);

    let in0 = b.md_node(vec![
        Some(m_0),
        Some(m_rt),
        Some(m_0),
        Some(m_tname),
        Some(m_half4),
        Some(m_aname),
        Some(m_c0_n),
    ]);
    let in1 = b.md_node(vec![
        Some(m_1),
        Some(m_rt),
        Some(m_1),
        Some(m_tname),
        Some(m_float4),
        Some(m_aname),
        Some(m_c1_n),
    ]);
    let inputs = b.md_node(vec![Some(in0), Some(in1)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic `!air.tile` entry point for fail-closed refusal verification.
pub fn build_tile_entry_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let arg_base = b.m.module_values.len();
    b.m.functions.push(AirFunction {
        name: "glass_tile_kernel".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: vec![],
        blocks: vec![AirBasicBlock {
            insts: vec![AirInst::Ret { val: None }],
        }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(empty)]);
    b.m.named_metadata
        .insert("air.tile".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic fragment shader with an `air.imageblock` / `addrspace(4)` or tile metadata parameter.
pub fn build_imageblock_param_fragment_air(meta_tag: &str, addr_space: u32) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let param_ty = if addr_space == AIR_ADDR_SPACE_IMAGEBLOCK {
        b.ty(AirType::Pointer {
            pointee: Some(ty_v4f32),
            addr_space,
        })
    } else {
        b.ty(AirType::Vector {
            elem: ty_i32,
            len: 2,
        })
    };
    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![param_ty],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let c_zero = b.const_null(ty_v4f32);
    let arg_base = b.m.module_values.len();
    b.m.functions.push(AirFunction {
        name: "imageblock_param_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![param_ty],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: vec![AirValue {
            ty: param_ty,
            kind: AirValueKind::Arg(0),
        }],
        blocks: vec![AirBasicBlock {
            insts: vec![AirInst::Ret { val: Some(c_zero) }],
        }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_ib = b.md_str(meta_tag);
    let m_rt = b.md_str("air.render_target");
    let out0 = b.md_node(vec![Some(m_rt), Some(m_0), Some(m_0)]);
    let outputs = b.md_node(vec![Some(out0)]);
    let in0 = b.md_node(vec![Some(m_0), Some(m_ib)]);
    let inputs = b.md_node(vec![Some(in0)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic compute shader invoking a Metal imageblock/tile intrinsic.
pub fn build_imageblock_intrinsic_kernel_air(intrinsic_name: &str) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "imageblock_call_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });
    let intr_vid = b.add_proto(intrinsic_name, ty_i32, vec![]);
    let arg_base = b.m.module_values.len();
    let v_res = arg_base + 1;
    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i32, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_res),
                ty: ty_i32,
                callee: intr_vid,
                args: vec![],
            },
            AirInst::Store {
                ptr: arg_base,
                val: v_res,
                align: 4,
            },
            AirInst::Ret { val: None },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_buf = b.md_str("air.buffer");
    let m_loc = b.md_str("air.location_index");
    let m_as = b.md_str("air.address_space");
    let m_wr = b.md_str("air.write");
    let in0 = b.md_node(vec![
        Some(m_0),
        Some(m_buf),
        Some(m_loc),
        Some(m_0),
        Some(m_as),
        Some(m_1),
        Some(m_wr),
    ]);
    let inputs = b.md_node(vec![Some(in0)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic fragment shader implementing Apple extended-range XR10 sign-preserving
/// tone mapping (`half4` sample -> sign-preserving extended sRGB transfer -> `float4` color(0)).
pub fn build_xr10_extended_range_fragment_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_half = b.ty(AirType::Half);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v2f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 2,
    });
    let ty_v4f16 = b.ty(AirType::Vector {
        elem: ty_half,
        len: 4,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![ty_tex, ty_samp, ty_v2f32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "xr10_extended_tone_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_tex, ty_samp, ty_v2f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    let sample_fn = b.add_proto(
        "air.sample_texture_2d.v4f16",
        ty_v4f16,
        vec![ty_tex, ty_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32],
    );
    let abs_fn = b.add_proto("air.fabs.v4f16", ty_v4f16, vec![ty_v4f16]);
    let copysign_fn = b.add_proto("air.copysign.v4f16", ty_v4f16, vec![ty_v4f16, ty_v4f16]);
    let pow_fn = b.add_proto("air.pow.v4f16", ty_v4f16, vec![ty_v4f16, ty_v4f16]);

    let c_false = b.const_int(ty_i1, 0);
    let c_zero_off = b.const_null(ty_v2i32);
    let c_zero_lod = b.const_f32(ty_f32, 0.0);
    let c_gamma_h = b.const_v4f16(ty_half, ty_v4f16, 0x4066); // ~2.2h

    let arg_base = b.m.module_values.len();
    let v_samp = arg_base + 3;
    let v_abs = arg_base + 4;
    let v_pow = arg_base + 5;
    let v_signed = arg_base + 6;
    let v_f32 = arg_base + 7;

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_samp, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_v2f32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_samp),
                ty: ty_v4f16,
                callee: sample_fn,
                args: vec![
                    arg_base,
                    arg_base + 1,
                    arg_base + 2,
                    c_false,
                    c_zero_off,
                    c_false,
                    c_zero_lod,
                ],
            },
            AirInst::Call {
                result: Some(v_abs),
                ty: ty_v4f16,
                callee: abs_fn,
                args: vec![v_samp],
            },
            AirInst::Call {
                result: Some(v_pow),
                ty: ty_v4f16,
                callee: pow_fn,
                args: vec![v_abs, c_gamma_h],
            },
            AirInst::Call {
                result: Some(v_signed),
                ty: ty_v4f16,
                callee: copysign_fn,
                args: vec![v_pow, v_samp],
            },
            AirInst::Cast {
                result: v_f32,
                ty: ty_v4f32,
                op: CastOp::FpExt,
                operand: v_signed,
            },
            AirInst::Ret { val: Some(v_f32) },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let m_tex = b.md_str("air.texture");
    let m_samp = b.md_str("air.sampler");
    let m_fi = b.md_str("air.fragment_input");
    let m_loc = b.md_str("air.location_index");
    let m_sample = b.md_str("air.sample");
    let m_tname = b.md_str("air.arg_type_name");
    let m_aname = b.md_str("air.arg_name");
    let m_tex_ty = b.md_str("texture2d<half, sample>");
    let m_uv_tag = b.md_str("user(locn0)");
    let m_uv_ty = b.md_str("float2");
    let m_rt = b.md_str("air.render_target");
    let m_float4 = b.md_str("float4");

    let out0 = b.md_node(vec![
        Some(m_rt),
        Some(m_0),
        Some(m_0),
        Some(m_tname),
        Some(m_float4),
    ]);
    let outputs = b.md_node(vec![Some(out0)]);
    let m_xr10_name = b.md_str("xr10_tex");
    let m_lsamp_name = b.md_str("linear_samp");
    let in0 = b.md_node(vec![
        Some(m_0),
        Some(m_tex),
        Some(m_loc),
        Some(m_0),
        Some(m_sample),
        Some(m_tname),
        Some(m_tex_ty),
        Some(m_aname),
        Some(m_xr10_name),
    ]);
    let in1 = b.md_node(vec![
        Some(m_1),
        Some(m_samp),
        Some(m_loc),
        Some(m_0),
        Some(m_aname),
        Some(m_lsamp_name),
    ]);
    let in2 = b.md_node(vec![
        Some(m_2),
        Some(m_fi),
        Some(m_uv_tag),
        Some(m_tname),
        Some(m_uv_ty),
    ]);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic fragment shader sampling 2-plane YCbCr (plane 0 luma Y, plane 1 chroma CbCr)
/// with a constant color-conversion matrix in `[[buffer(0)]]`.
pub fn build_ycbcr_2plane_fragment_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v2f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 2,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });
    let ty_buf = b.ty(AirType::Pointer {
        pointee: Some(ty_v4f32),
        addr_space: 2,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![ty_tex, ty_tex, ty_samp, ty_buf, ty_v2f32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "ycbcr_2p_bt709_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_tex, ty_tex, ty_samp, ty_buf, ty_v2f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    let sample_fn = b.add_proto(
        "air.sample_texture_2d.v4f32",
        ty_v4f32,
        vec![ty_tex, ty_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32],
    );
    let c_false = b.const_int(ty_i1, 0);
    let c_zero_off = b.const_null(ty_v2i32);
    let c_zero_lod = b.const_f32(ty_f32, 0.0);
    let c_half = b.const_f32(ty_f32, 0.5);
    let c_one = b.const_f32(ty_f32, 1.0);
    let c_undef_v4 = b.val(ty_v4f32, AirValueKind::Const(AirConst::Undef));
    let c_0 = b.const_int(ty_i32, 0);
    let c_1 = b.const_int(ty_i32, 1);
    let c_2 = b.const_int(ty_i32, 2);
    let c_3 = b.const_int(ty_i32, 3);

    let arg_base = b.m.module_values.len();
    let mut next_v = arg_base + 5;
    let mut alloc_local = |locals: &mut Vec<AirValue>, ty: TypeId| -> ValueId {
        let id = next_v;
        next_v += 1;
        locals.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let mut locals = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_samp, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_buf, kind: AirValueKind::Arg(3) },
        AirValue { ty: ty_v2f32, kind: AirValueKind::Arg(4) },
    ];
    let v_y_texel = alloc_local(&mut locals, ty_v4f32);
    let v_cbcr_texel = alloc_local(&mut locals, ty_v4f32);
    let v_coeffs = alloc_local(&mut locals, ty_v4f32);
    let v_y = alloc_local(&mut locals, ty_f32);
    let v_cb_raw = alloc_local(&mut locals, ty_f32);
    let v_cr_raw = alloc_local(&mut locals, ty_f32);
    let v_cb = alloc_local(&mut locals, ty_f32);
    let v_cr = alloc_local(&mut locals, ty_f32);
    let v_k_rv = alloc_local(&mut locals, ty_f32);
    let v_k_gu = alloc_local(&mut locals, ty_f32);
    let v_k_gv = alloc_local(&mut locals, ty_f32);
    let v_k_bu = alloc_local(&mut locals, ty_f32);
    let v_r_off = alloc_local(&mut locals, ty_f32);
    let v_r = alloc_local(&mut locals, ty_f32);
    let v_g_u = alloc_local(&mut locals, ty_f32);
    let v_g_v = alloc_local(&mut locals, ty_f32);
    let v_g_0 = alloc_local(&mut locals, ty_f32);
    let v_g = alloc_local(&mut locals, ty_f32);
    let v_b_off = alloc_local(&mut locals, ty_f32);
    let v_b = alloc_local(&mut locals, ty_f32);
    let v_o0 = alloc_local(&mut locals, ty_v4f32);
    let v_o1 = alloc_local(&mut locals, ty_v4f32);
    let v_o2 = alloc_local(&mut locals, ty_v4f32);
    let v_o3 = alloc_local(&mut locals, ty_v4f32);

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = locals;
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_y_texel),
                ty: ty_v4f32,
                callee: sample_fn,
                args: vec![
                    arg_base,
                    arg_base + 2,
                    arg_base + 4,
                    c_false,
                    c_zero_off,
                    c_false,
                    c_zero_lod,
                ],
            },
            AirInst::Call {
                result: Some(v_cbcr_texel),
                ty: ty_v4f32,
                callee: sample_fn,
                args: vec![
                    arg_base + 1,
                    arg_base + 2,
                    arg_base + 4,
                    c_false,
                    c_zero_off,
                    c_false,
                    c_zero_lod,
                ],
            },
            AirInst::Load { result: v_coeffs, ty: ty_v4f32, ptr: arg_base + 3, align: 16 },
            AirInst::ExtractElement { result: v_y, ty: ty_f32, vec: v_y_texel, index: c_0 },
            AirInst::ExtractElement { result: v_cb_raw, ty: ty_f32, vec: v_cbcr_texel, index: c_0 },
            AirInst::ExtractElement { result: v_cr_raw, ty: ty_f32, vec: v_cbcr_texel, index: c_1 },
            AirInst::BinOp { result: v_cb, ty: ty_f32, op: BinOp::FSub, lhs: v_cb_raw, rhs: c_half },
            AirInst::BinOp { result: v_cr, ty: ty_f32, op: BinOp::FSub, lhs: v_cr_raw, rhs: c_half },
            AirInst::ExtractElement { result: v_k_rv, ty: ty_f32, vec: v_coeffs, index: c_0 },
            AirInst::ExtractElement { result: v_k_gu, ty: ty_f32, vec: v_coeffs, index: c_1 },
            AirInst::ExtractElement { result: v_k_gv, ty: ty_f32, vec: v_coeffs, index: c_2 },
            AirInst::ExtractElement { result: v_k_bu, ty: ty_f32, vec: v_coeffs, index: c_3 },
            AirInst::BinOp { result: v_r_off, ty: ty_f32, op: BinOp::FMul, lhs: v_k_rv, rhs: v_cr },
            AirInst::BinOp { result: v_r, ty: ty_f32, op: BinOp::FAdd, lhs: v_y, rhs: v_r_off },
            AirInst::BinOp { result: v_g_u, ty: ty_f32, op: BinOp::FMul, lhs: v_k_gu, rhs: v_cb },
            AirInst::BinOp { result: v_g_v, ty: ty_f32, op: BinOp::FMul, lhs: v_k_gv, rhs: v_cr },
            AirInst::BinOp { result: v_g_0, ty: ty_f32, op: BinOp::FSub, lhs: v_y, rhs: v_g_u },
            AirInst::BinOp { result: v_g, ty: ty_f32, op: BinOp::FSub, lhs: v_g_0, rhs: v_g_v },
            AirInst::BinOp { result: v_b_off, ty: ty_f32, op: BinOp::FMul, lhs: v_k_bu, rhs: v_cb },
            AirInst::BinOp { result: v_b, ty: ty_f32, op: BinOp::FAdd, lhs: v_y, rhs: v_b_off },
            AirInst::InsertElement { result: v_o0, ty: ty_v4f32, vec: c_undef_v4, elem: v_r, index: c_0 },
            AirInst::InsertElement { result: v_o1, ty: ty_v4f32, vec: v_o0, elem: v_g, index: c_1 },
            AirInst::InsertElement { result: v_o2, ty: ty_v4f32, vec: v_o1, elem: v_b, index: c_2 },
            AirInst::InsertElement { result: v_o3, ty: ty_v4f32, vec: v_o2, elem: c_one, index: c_3 },
            AirInst::Ret { val: Some(v_o3) },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let m_3 = b.md_u32(ty_i32, 3);
    let m_4 = b.md_u32(ty_i32, 4);
    let m_tex = b.md_str("air.texture");
    let m_samp = b.md_str("air.sampler");
    let m_buf = b.md_str("air.buffer");
    let m_fi = b.md_str("air.fragment_input");
    let m_loc = b.md_str("air.location_index");
    let m_as = b.md_str("air.address_space");
    let m_rd = b.md_str("air.read");
    let m_sample = b.md_str("air.sample");
    let m_tname = b.md_str("air.arg_type_name");
    let m_aname = b.md_str("air.arg_name");
    let m_tex_ty = b.md_str("texture2d<float, sample>");
    let m_rt = b.md_str("air.render_target");
    let m_float4 = b.md_str("float4");

    let out0 = b.md_node(vec![
        Some(m_rt),
        Some(m_0),
        Some(m_0),
        Some(m_tname),
        Some(m_float4),
    ]);
    let outputs = b.md_node(vec![Some(out0)]);
    let m_p0_name = b.md_str("plane0_y");
    let m_p1_name = b.md_str("plane1_cbcr");
    let m_ysamp_name = b.md_str("ycbcr_samp");
    let m_uv_loc = b.md_str("user(locn0)");
    let m_f2_ty = b.md_str("float2");
    let in0 = b.md_node(vec![
        Some(m_0), Some(m_tex), Some(m_loc), Some(m_0), Some(m_sample), Some(m_tname), Some(m_tex_ty), Some(m_aname), Some(m_p0_name),
    ]);
    let in1 = b.md_node(vec![
        Some(m_1), Some(m_tex), Some(m_loc), Some(m_1), Some(m_sample), Some(m_tname), Some(m_tex_ty), Some(m_aname), Some(m_p1_name),
    ]);
    let in2 = b.md_node(vec![
        Some(m_2), Some(m_samp), Some(m_loc), Some(m_0), Some(m_aname), Some(m_ysamp_name),
    ]);
    let in3 = b.md_node(vec![
        Some(m_3), Some(m_buf), Some(m_loc), Some(m_0), Some(m_as), Some(m_2), Some(m_rd),
    ]);
    let in4 = b.md_node(vec![
        Some(m_4), Some(m_fi), Some(m_uv_loc), Some(m_tname), Some(m_f2_ty),
    ]);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2), Some(in3), Some(in4)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a CoreAnimation-style separable compute Gaussian blur kernel using a shared
/// `threadgroup` tile (`tg_tile_elems` float4 entries), `air.wg.barrier`, and storage texture write.
pub fn build_ca_compute_blur_air(tg_tile_elems: u64) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_half = b.ty(AirType::Half);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v3i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 3,
    });
    let ty_v4f16 = b.ty(AirType::Vector {
        elem: ty_half,
        len: 4,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });
    let ty_tg_arr = b.ty(AirType::Array {
        elem: ty_v4f32,
        len: tg_tile_elems,
    });
    let ty_tg_elem_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_v4f32),
        addr_space: 3,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_tex, ty_tex, ty_v3i32, ty_i32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "ca_gaussian_blur_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_tex, ty_tex, ty_v3i32, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    let tg_gv = b.add_global("blur_tile", ty_tg_arr, 3, false, None);
    let read_samp_fn = b.add_proto("air.get_read_sampler", ty_samp, vec![]);
    let read_tex_fn = b.add_proto(
        "air.read_texture_2d.v4f16",
        ty_v4f16,
        vec![ty_tex, ty_samp, ty_v2i32, ty_v2i32, ty_i32],
    );
    let write_tex_fn = b.add_proto(
        "air.write_texture_2d.v4f16",
        ty_void,
        vec![ty_tex, ty_v2i32, ty_v4f16],
    );
    let barrier_fn = b.add_proto("air.wg.barrier", ty_void, vec![ty_i32, ty_i32, ty_i32]);

    let c_0 = b.const_int(ty_i32, 0);
    let c_1 = b.const_int(ty_i32, 1);
    let c_2 = b.const_int(ty_i32, 2);
    let c_5 = b.const_int(ty_i32, 5);
    let c_mask = b.const_int(ty_i32, tg_tile_elems.saturating_sub(1));
    let c_zero_v2 = b.const_null(ty_v2i32);
    let c_undef_v2 = b.val(ty_v2i32, AirValueKind::Const(AirConst::Undef));
    let c_half_w = b.const_f32(ty_f32, 0.5);
    let c_v4_half = b.val(
        ty_v4f32,
        AirValueKind::Const(AirConst::Aggregate(vec![c_half_w; 4])),
    );

    let arg_base = b.m.module_values.len();
    let mut next_v = arg_base + 4;
    let mut locals = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_v3i32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_i32, kind: AirValueKind::Arg(3) },
    ];
    let mut alloc = |ty: TypeId| -> ValueId {
        let id = next_v;
        next_v += 1;
        locals.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_gx = alloc(ty_i32);
    let v_gy = alloc(ty_i32);
    let v_c0 = alloc(ty_v2i32);
    let v_coord = alloc(ty_v2i32);
    let v_rsamp = alloc(ty_samp);
    let v_px_h = alloc(ty_v4f16);
    let v_px_f = alloc(ty_v4f32);
    let v_idx = alloc(ty_i32);
    let v_ptr_self = alloc(ty_tg_elem_ptr);
    let v_nbr_raw = alloc(ty_i32);
    let v_nbr = alloc(ty_i32);
    let v_ptr_nbr = alloc(ty_tg_elem_ptr);
    let v_t_self = alloc(ty_v4f32);
    let v_t_nbr = alloc(ty_v4f32);
    let v_sum = alloc(ty_v4f32);
    let v_avg = alloc(ty_v4f32);
    let v_out_h = alloc(ty_v4f16);

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = locals;
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::ExtractElement { result: v_gx, ty: ty_i32, vec: arg_base + 2, index: c_0 },
            AirInst::ExtractElement { result: v_gy, ty: ty_i32, vec: arg_base + 2, index: c_1 },
            AirInst::InsertElement { result: v_c0, ty: ty_v2i32, vec: c_undef_v2, elem: v_gx, index: c_0 },
            AirInst::InsertElement { result: v_coord, ty: ty_v2i32, vec: v_c0, elem: v_gy, index: c_1 },
            AirInst::Call { result: Some(v_rsamp), ty: ty_samp, callee: read_samp_fn, args: vec![] },
            AirInst::Call {
                result: Some(v_px_h),
                ty: ty_v4f16,
                callee: read_tex_fn,
                args: vec![arg_base, v_rsamp, v_coord, c_zero_v2, c_0],
            },
            AirInst::Cast { result: v_px_f, ty: ty_v4f32, op: CastOp::FpExt, operand: v_px_h },
            AirInst::BinOp { result: v_idx, ty: ty_i32, op: BinOp::And, lhs: arg_base + 3, rhs: c_mask },
            AirInst::Gep {
                result: v_ptr_self,
                ty: ty_tg_elem_ptr,
                source_elem_ty: Some(ty_tg_arr),
                base: tg_gv,
                indices: vec![c_0, v_idx],
            },
            AirInst::Store { ptr: v_ptr_self, val: v_px_f, align: 16 },
            AirInst::Call { result: None, ty: ty_void, callee: barrier_fn, args: vec![c_2, c_5, c_1] },
            AirInst::BinOp { result: v_nbr_raw, ty: ty_i32, op: BinOp::Xor, lhs: v_idx, rhs: c_1 },
            AirInst::BinOp { result: v_nbr, ty: ty_i32, op: BinOp::And, lhs: v_nbr_raw, rhs: c_mask },
            AirInst::Gep {
                result: v_ptr_nbr,
                ty: ty_tg_elem_ptr,
                source_elem_ty: Some(ty_tg_arr),
                base: tg_gv,
                indices: vec![c_0, v_nbr],
            },
            AirInst::Load { result: v_t_self, ty: ty_v4f32, ptr: v_ptr_self, align: 16 },
            AirInst::Load { result: v_t_nbr, ty: ty_v4f32, ptr: v_ptr_nbr, align: 16 },
            AirInst::BinOp { result: v_sum, ty: ty_v4f32, op: BinOp::FAdd, lhs: v_t_self, rhs: v_t_nbr },
            AirInst::BinOp { result: v_avg, ty: ty_v4f32, op: BinOp::FMul, lhs: v_sum, rhs: c_v4_half },
            AirInst::Cast { result: v_out_h, ty: ty_v4f16, op: CastOp::FpTrunc, operand: v_avg },
            AirInst::Call {
                result: None,
                ty: ty_void,
                callee: write_tex_fn,
                args: vec![arg_base + 1, v_coord, v_out_h],
            },
            AirInst::Ret { val: None },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let m_3 = b.md_u32(ty_i32, 3);
    let m_tex = b.md_str("air.texture");
    let m_loc = b.md_str("air.location_index");
    let m_rd = b.md_str("air.read");
    let m_wr = b.md_str("air.write");
    let m_tname = b.md_str("air.arg_type_name");
    let m_t_h_rd = b.md_str("texture2d<half, read>");
    let m_t_h_wr = b.md_str("texture2d<half, write>");
    let m_gid = b.md_str("air.thread_position_in_grid");
    let m_lid = b.md_str("air.thread_index_in_threadgroup");
    let in0 = b.md_node(vec![
        Some(m_0), Some(m_tex), Some(m_loc), Some(m_0), Some(m_rd), Some(m_tname), Some(m_t_h_rd),
    ]);
    let in1 = b.md_node(vec![
        Some(m_1), Some(m_tex), Some(m_loc), Some(m_1), Some(m_wr), Some(m_tname), Some(m_t_h_wr),
    ]);
    let in2 = b.md_node(vec![Some(m_2), Some(m_gid)]);
    let in3 = b.md_node(vec![Some(m_3), Some(m_lid)]);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2), Some(in3)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a CoreAnimation backdrop luminance reduction compute kernel using `air.simd_sum.f32`
/// and `air.simd_shuffle_xor.f32` over sampled backdrop pixels.
pub fn build_ca_backdrop_subgroup_compute_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v3i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 3,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });
    let ty_out_buf = b.ty(AirType::Pointer {
        pointee: Some(ty_f32),
        addr_space: 1,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_tex, ty_out_buf, ty_v3i32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "ca_backdrop_reduce_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_tex, ty_out_buf, ty_v3i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    let read_samp_fn = b.add_proto("air.get_read_sampler", ty_samp, vec![]);
    let read_tex_fn = b.add_proto(
        "air.read_texture_2d.v4f32",
        ty_v4f32,
        vec![ty_tex, ty_samp, ty_v2i32, ty_v2i32, ty_i32],
    );
    let simd_sum_fn = b.add_proto("air.simd_sum.f32", ty_f32, vec![ty_f32]);
    let simd_xor_fn = b.add_proto("air.simd_shuffle_xor.f32", ty_f32, vec![ty_f32, ty_i32]);

    let c_0 = b.const_int(ty_i32, 0);
    let c_1 = b.const_int(ty_i32, 1);
    let c_zero_v2 = b.const_null(ty_v2i32);
    let c_undef_v2 = b.val(ty_v2i32, AirValueKind::Const(AirConst::Undef));

    let arg_base = b.m.module_values.len();
    let mut next_v = arg_base + 3;
    let mut locals = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_out_buf, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_v3i32, kind: AirValueKind::Arg(2) },
    ];
    let mut alloc = |ty: TypeId| -> ValueId {
        let id = next_v;
        next_v += 1;
        locals.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_gx = alloc(ty_i32);
    let v_gy = alloc(ty_i32);
    let v_c0 = alloc(ty_v2i32);
    let v_coord = alloc(ty_v2i32);
    let v_rsamp = alloc(ty_samp);
    let v_px = alloc(ty_v4f32);
    let v_r = alloc(ty_f32);
    let v_sum = alloc(ty_f32);
    let v_shuf = alloc(ty_f32);
    let v_comb = alloc(ty_f32);
    let v_dst = alloc(ty_out_buf);

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = locals;
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::ExtractElement { result: v_gx, ty: ty_i32, vec: arg_base + 2, index: c_0 },
            AirInst::ExtractElement { result: v_gy, ty: ty_i32, vec: arg_base + 2, index: c_1 },
            AirInst::InsertElement { result: v_c0, ty: ty_v2i32, vec: c_undef_v2, elem: v_gx, index: c_0 },
            AirInst::InsertElement { result: v_coord, ty: ty_v2i32, vec: v_c0, elem: v_gy, index: c_1 },
            AirInst::Call { result: Some(v_rsamp), ty: ty_samp, callee: read_samp_fn, args: vec![] },
            AirInst::Call {
                result: Some(v_px),
                ty: ty_v4f32,
                callee: read_tex_fn,
                args: vec![arg_base, v_rsamp, v_coord, c_zero_v2, c_0],
            },
            AirInst::ExtractElement { result: v_r, ty: ty_f32, vec: v_px, index: c_0 },
            AirInst::Call { result: Some(v_sum), ty: ty_f32, callee: simd_sum_fn, args: vec![v_r] },
            AirInst::Call { result: Some(v_shuf), ty: ty_f32, callee: simd_xor_fn, args: vec![v_sum, c_1] },
            AirInst::BinOp { result: v_comb, ty: ty_f32, op: BinOp::FAdd, lhs: v_sum, rhs: v_shuf },
            AirInst::Gep {
                result: v_dst,
                ty: ty_out_buf,
                source_elem_ty: Some(ty_f32),
                base: arg_base + 1,
                indices: vec![v_gx],
            },
            AirInst::Store { ptr: v_dst, val: v_comb, align: 4 },
            AirInst::Ret { val: None },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let ops0 = vec![
        Some(m_0),
        Some(b.md_str("air.texture")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.read")),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("texture2d<float, read>")),
    ];
    let in0 = b.md_node(ops0);
    let ops1 = vec![
        Some(m_1),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.write")),
    ];
    let in1 = b.md_node(ops1);
    let m_gid = b.md_str("air.thread_position_in_grid");
    let in2 = b.md_node(vec![Some(m_2), Some(m_gid)]);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a CoreAnimation 2x2 downsample compute kernel with a `constexpr sampler` global
/// (`ClampToEdge`) sampling 2 taps from `texture2d<half, sample>` and writing `texture2d<half, write>`.
pub fn build_ca_downsample_compute_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_i64 = b.ty(AirType::Int(64));
    let ty_f32 = b.ty(AirType::Float);
    let ty_half = b.ty(AirType::Half);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v3i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 3,
    });
    let ty_v2f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 2,
    });
    let ty_v4f16 = b.ty(AirType::Vector {
        elem: ty_half,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_tex, ty_tex, ty_v3i32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "ca_downsample_2x2_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_tex, ty_tex, ty_v3i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    // Constexpr sampler global (`ClampToEdge` on S/T/R = 0x49).
    let samp_init = b.const_int(ty_i64, 0x007B_FF00_0008_0049);
    let cs_gv = b.add_global(
        "__air_sampler_state_clamp",
        ty_i64,
        2,
        true,
        Some(samp_init),
    );
    let sample_fn = b.add_proto(
        "air.sample_texture_2d.v4f16",
        ty_v4f16,
        vec![ty_tex, ty_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32],
    );
    let write_fn = b.add_proto(
        "air.write_texture_2d.v4f16",
        ty_void,
        vec![ty_tex, ty_v2i32, ty_v4f16],
    );

    let c_0 = b.const_int(ty_i32, 0);
    let c_1 = b.const_int(ty_i32, 1);
    let c_false = b.const_int(ty_i1, 0);
    let c_true = b.const_int(ty_i1, 1);
    let c_zero_off = b.const_null(ty_v2i32);
    let c_zero_lod = b.const_f32(ty_f32, 0.0);
    let c_scale = b.const_f32(ty_f32, 0.0625);
    let c_tap_delta = b.const_f32(ty_f32, 0.03125);
    let c_half_w = b.const_v4f16(ty_half, ty_v4f16, 0x3800); // 0.5h
    let c_undef_v2i = b.val(ty_v2i32, AirValueKind::Const(AirConst::Undef));
    let c_undef_v2f = b.val(ty_v2f32, AirValueKind::Const(AirConst::Undef));

    let arg_base = b.m.module_values.len();
    let mut next_v = arg_base + 3;
    let mut locals = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_v3i32, kind: AirValueKind::Arg(2) },
    ];
    let mut alloc = |ty: TypeId| -> ValueId {
        let id = next_v;
        next_v += 1;
        locals.push(AirValue {
            ty,
            kind: AirValueKind::Inst,
        });
        id
    };

    let v_gx = alloc(ty_i32);
    let v_gy = alloc(ty_i32);
    let v_ic0 = alloc(ty_v2i32);
    let v_icoord = alloc(ty_v2i32);
    let v_fx = alloc(ty_f32);
    let v_fy = alloc(ty_f32);
    let v_u0 = alloc(ty_f32);
    let v_v0 = alloc(ty_f32);
    let v_u1 = alloc(ty_f32);
    let v_uv0a = alloc(ty_v2f32);
    let v_uv0 = alloc(ty_v2f32);
    let v_uv1a = alloc(ty_v2f32);
    let v_uv1 = alloc(ty_v2f32);
    let v_t0 = alloc(ty_v4f16);
    let v_t1 = alloc(ty_v4f16);
    let v_sum = alloc(ty_v4f16);
    let v_avg = alloc(ty_v4f16);

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = locals;
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::ExtractElement { result: v_gx, ty: ty_i32, vec: arg_base + 2, index: c_0 },
            AirInst::ExtractElement { result: v_gy, ty: ty_i32, vec: arg_base + 2, index: c_1 },
            AirInst::InsertElement { result: v_ic0, ty: ty_v2i32, vec: c_undef_v2i, elem: v_gx, index: c_0 },
            AirInst::InsertElement { result: v_icoord, ty: ty_v2i32, vec: v_ic0, elem: v_gy, index: c_1 },
            AirInst::Cast { result: v_fx, ty: ty_f32, op: CastOp::UiToFp, operand: v_gx },
            AirInst::Cast { result: v_fy, ty: ty_f32, op: CastOp::UiToFp, operand: v_gy },
            AirInst::BinOp { result: v_u0, ty: ty_f32, op: BinOp::FMul, lhs: v_fx, rhs: c_scale },
            AirInst::BinOp { result: v_v0, ty: ty_f32, op: BinOp::FMul, lhs: v_fy, rhs: c_scale },
            AirInst::BinOp { result: v_u1, ty: ty_f32, op: BinOp::FAdd, lhs: v_u0, rhs: c_tap_delta },
            AirInst::InsertElement { result: v_uv0a, ty: ty_v2f32, vec: c_undef_v2f, elem: v_u0, index: c_0 },
            AirInst::InsertElement { result: v_uv0, ty: ty_v2f32, vec: v_uv0a, elem: v_v0, index: c_1 },
            AirInst::InsertElement { result: v_uv1a, ty: ty_v2f32, vec: c_undef_v2f, elem: v_u1, index: c_0 },
            AirInst::InsertElement { result: v_uv1, ty: ty_v2f32, vec: v_uv1a, elem: v_v0, index: c_1 },
            AirInst::Call {
                result: Some(v_t0),
                ty: ty_v4f16,
                callee: sample_fn,
                args: vec![arg_base, cs_gv, v_uv0, c_false, c_zero_off, c_true, c_zero_lod],
            },
            AirInst::Call {
                result: Some(v_t1),
                ty: ty_v4f16,
                callee: sample_fn,
                args: vec![arg_base, cs_gv, v_uv1, c_false, c_zero_off, c_true, c_zero_lod],
            },
            AirInst::BinOp { result: v_sum, ty: ty_v4f16, op: BinOp::FAdd, lhs: v_t0, rhs: v_t1 },
            AirInst::BinOp { result: v_avg, ty: ty_v4f16, op: BinOp::FMul, lhs: v_sum, rhs: c_half_w },
            AirInst::Call {
                result: None,
                ty: ty_void,
                callee: write_fn,
                args: vec![arg_base + 1, v_icoord, v_avg],
            },
            AirInst::Ret { val: None },
        ],
    }];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let ops0 = vec![
        Some(m_0),
        Some(b.md_str("air.texture")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.sample")),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("texture2d<half, sample>")),
    ];
    let in0 = b.md_node(ops0);
    let ops1 = vec![
        Some(m_1),
        Some(b.md_str("air.texture")),
        Some(b.md_str("air.location_index")),
        Some(m_1),
        Some(b.md_str("air.write")),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("texture2d<half, write>")),
    ];
    let in1 = b.md_node(ops1);
    let m_gid = b.md_str("air.thread_position_in_grid");
    let in2 = b.md_node(vec![Some(m_2), Some(m_gid)]);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a synthetic compressed CG image sampling fragment shader with half4 derivatives
/// (`air.dfdx.v4f16`, `air.dfdy.v4f16`) and conditional alpha-test `air.discard_fragment`.
pub fn build_compressed_cg_image_sample_fs_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_half = b.ty(AirType::Half);
    let ty_v2i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 2,
    });
    let ty_v2f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 2,
    });
    let ty_v4f16 = b.ty(AirType::Vector {
        elem: ty_half,
        len: 4,
    });
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_tex = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 1,
    });
    let ty_samp = b.ty(AirType::Pointer {
        pointee: None,
        addr_space: 2,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![ty_tex, ty_samp, ty_v2f32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "cg_compressed_image_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_tex, ty_samp, ty_v2f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });

    let sample_fn = b.add_proto(
        "air.sample_texture_2d.v4f16",
        ty_v4f16,
        vec![ty_tex, ty_samp, ty_v2f32, ty_i1, ty_v2i32, ty_i1, ty_f32],
    );
    let dfdx_fn = b.add_proto("air.dfdx.v4f16", ty_v4f16, vec![ty_v4f16]);
    let dfdy_fn = b.add_proto("air.dfdy.v4f16", ty_v4f16, vec![ty_v4f16]);
    let discard_fn = b.add_proto("air.discard_fragment", ty_void, vec![]);

    let c_false = b.const_int(ty_i1, 0);
    let c_zero_off = b.const_null(ty_v2i32);
    let c_zero_lod = b.const_f32(ty_f32, 0.0);
    let c_3 = b.const_int(ty_i32, 3);
    let c_alpha_cut = b.const_f32(ty_f32, 0.01);

    let arg_base = b.m.module_values.len();
    let v_px = arg_base + 3;
    let v_dx = arg_base + 4;
    let v_dy = arg_base + 5;
    let v_d = arg_base + 6;
    let v_comb = arg_base + 7;
    let v_f32 = arg_base + 8;
    let v_alpha = arg_base + 9;
    let v_cut = arg_base + 10;

    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_tex, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_samp, kind: AirValueKind::Arg(1) },
        AirValue { ty: ty_v2f32, kind: AirValueKind::Arg(2) },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f16, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
        AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        AirValue { ty: ty_i1, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![
        AirBasicBlock {
            insts: vec![
                AirInst::Call {
                    result: Some(v_px),
                    ty: ty_v4f16,
                    callee: sample_fn,
                    args: vec![
                        arg_base,
                        arg_base + 1,
                        arg_base + 2,
                        c_false,
                        c_zero_off,
                        c_false,
                        c_zero_lod,
                    ],
                },
                AirInst::Call { result: Some(v_dx), ty: ty_v4f16, callee: dfdx_fn, args: vec![v_px] },
                AirInst::Call { result: Some(v_dy), ty: ty_v4f16, callee: dfdy_fn, args: vec![v_px] },
                AirInst::BinOp { result: v_d, ty: ty_v4f16, op: BinOp::FAdd, lhs: v_dx, rhs: v_dy },
                AirInst::BinOp { result: v_comb, ty: ty_v4f16, op: BinOp::FAdd, lhs: v_px, rhs: v_d },
                AirInst::Cast { result: v_f32, ty: ty_v4f32, op: CastOp::FpExt, operand: v_comb },
                AirInst::ExtractElement { result: v_alpha, ty: ty_f32, vec: v_f32, index: c_3 },
                AirInst::Cmp { result: v_cut, ty: ty_i1, pred: CmpPred::FOlt, lhs: v_alpha, rhs: c_alpha_cut },
                AirInst::CondBr { cond: v_cut, true_dest: 1, false_dest: 2 },
            ],
        },
        AirBasicBlock {
            insts: vec![
                AirInst::Call { result: None, ty: ty_void, callee: discard_fn, args: vec![] },
                AirInst::Br { dest: 2 },
            ],
        },
        AirBasicBlock {
            insts: vec![AirInst::Ret { val: Some(v_f32) }],
        },
    ];

    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_2 = b.md_u32(ty_i32, 2);
    let out0_ops = vec![
        Some(b.md_str("air.render_target")),
        Some(m_0),
        Some(m_0),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("float4")),
    ];
    let out0 = b.md_node(out0_ops);
    let outputs = b.md_node(vec![Some(out0)]);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.texture")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.sample")),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("texture2d<half, sample>")),
    ];
    let in0 = b.md_node(in0_ops);
    let in1_ops = vec![
        Some(m_1),
        Some(b.md_str("air.sampler")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
    ];
    let in1 = b.md_node(in1_ops);
    let in2_ops = vec![
        Some(m_2),
        Some(b.md_str("air.fragment_input")),
        Some(b.md_str("user(locn0)")),
        Some(b.md_str("air.arg_type_name")),
        Some(b.md_str("float2")),
    ];
    let in2 = b.md_node(in2_ops);
    let inputs = b.md_node(vec![Some(in0), Some(in1), Some(in2)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a vertex shader that writes to a storage buffer (`[[buffer(0)]]`).
pub fn build_vertex_buffer_store_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let ty_buf = b.ty(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![ty_buf, ty_i32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let c_pos = b.const_null(ty_v4f32);
    let arg_base = b.m.module_values.len();
    let v_ptr = arg_base + 2;
    b.m.functions.push(AirFunction {
        name: "vertex_store_vs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_buf, ty_i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: vec![
            AirValue { ty: ty_buf, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_buf, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::Gep {
                    result: v_ptr,
                    ty: ty_buf,
                    source_elem_ty: Some(ty_i32),
                    base: arg_base,
                    indices: vec![arg_base + 1],
                },
                AirInst::Store {
                    ptr: v_ptr,
                    val: arg_base + 1,
                    align: 4,
                },
                AirInst::Ret { val: Some(c_pos) },
            ],
        }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let m_pos = b.md_str("air.position");
    let out0 = b.md_node(vec![Some(m_pos)]);
    let outputs = b.md_node(vec![Some(out0)]);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.write")),
    ];
    let in0 = b.md_node(in0_ops);
    let m_vid = b.md_str("air.vertex_id");
    let in1 = b.md_node(vec![Some(m_1), Some(m_vid)]);
    let inputs = b.md_node(vec![Some(in0), Some(in1)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.vertex".to_string(), vec![entry]);
    b.finish()
}

/// Build a fragment shader invoking `air.simd_sum.f32` (tests subgroup refusal on Safari WebKit).
pub fn build_fragment_subgroup_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_f32 = b.ty(AirType::Float);
    let ty_v4f32 = b.ty(AirType::Vector {
        elem: ty_f32,
        len: 4,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_v4f32,
        params: vec![ty_v4f32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "frag_subgroup_sum_fs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_v4f32,
        param_tys: vec![ty_v4f32],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });
    let simd_sum = b.add_proto("air.simd_sum.f32", ty_f32, vec![ty_f32]);
    let c_0 = b.const_int(ty_i32, 0);
    let arg_base = b.m.module_values.len();
    let v_x = arg_base + 1;
    let v_s = arg_base + 2;
    let v_out = arg_base + 3;
    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_v4f32, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        AirValue { ty: ty_f32, kind: AirValueKind::Inst },
        AirValue { ty: ty_v4f32, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::ExtractElement { result: v_x, ty: ty_f32, vec: arg_base, index: c_0 },
            AirInst::Call { result: Some(v_s), ty: ty_f32, callee: simd_sum, args: vec![v_x] },
            AirInst::InsertElement { result: v_out, ty: ty_v4f32, vec: arg_base, elem: v_s, index: c_0 },
            AirInst::Ret { val: Some(v_out) },
        ],
    }];
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_rt = b.md_str("air.render_target");
    let out0 = b.md_node(vec![Some(m_rt), Some(m_0), Some(m_0)]);
    let outputs = b.md_node(vec![Some(out0)]);
    let m_pos = b.md_str("air.position");
    let in0 = b.md_node(vec![Some(m_0), Some(m_pos)]);
    let inputs = b.md_node(vec![Some(in0)]);
    let entry = b.md_node(vec![Some(m_fn), Some(outputs), Some(inputs)]);
    b.m.named_metadata
        .insert("air.fragment".to_string(), vec![entry]);
    b.finish()
}

/// Build a compute kernel binding `num_bufs` active storage buffers (tests Dawn 10-buffer cap).
pub fn build_many_storage_buffers_compute_air(num_bufs: usize) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_i32),
        addr_space: 1,
    });
    let params = vec![ty_ptr; num_bufs];
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: params.clone(),
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let arg_base = b.m.module_values.len();
    let mut locals = Vec::new();
    for i in 0..num_bufs {
        locals.push(AirValue {
            ty: ty_ptr,
            kind: AirValueKind::Arg(i),
        });
    }
    let mut insts = Vec::new();
    let mut acc = None;
    for i in 1..num_bufs {
        let v_ld = arg_base + locals.len();
        locals.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Load {
            result: v_ld,
            ty: ty_i32,
            ptr: arg_base + i,
            align: 4,
        });
        if let Some(prev) = acc {
            let v_sum = arg_base + locals.len();
            locals.push(AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            });
            insts.push(AirInst::BinOp {
                result: v_sum,
                ty: ty_i32,
                op: BinOp::Add,
                lhs: prev,
                rhs: v_ld,
            });
            acc = Some(v_sum);
        } else {
            acc = Some(v_ld);
        }
    }
    if let Some(final_val) = acc {
        insts.push(AirInst::Store {
            ptr: arg_base,
            val: final_val,
            align: 4,
        });
    }
    insts.push(AirInst::Ret { val: None });
    b.m.functions.push(AirFunction {
        name: "many_buffers_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: params,
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: locals,
        blocks: vec![AirBasicBlock { insts }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_buf = b.md_str("air.buffer");
    let m_loc = b.md_str("air.location_index");
    let m_as = b.md_str("air.address_space");
    let m_as1 = b.md_u32(ty_i32, 1);
    let m_rd = b.md_str("air.read");
    let m_wr = b.md_str("air.write");
    let mut in_mds = Vec::new();
    for i in 0..num_bufs {
        let m_i = b.md_u32(ty_i32, i as u32);
        let access = if i == 0 { m_wr } else { m_rd };
        let node = b.md_node(vec![
            Some(m_i), Some(m_buf), Some(m_loc), Some(m_i), Some(m_as), Some(m_as1), Some(access),
        ]);
        in_mds.push(Some(node));
    }
    let inputs = b.md_node(in_mds);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a compute kernel executing a 64-bit atomic add (`air.atomic.global.add.u.i64`).
pub fn build_i64_atomic_compute_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_i64 = b.ty(AirType::Int(64));
    let ty_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    b.m.functions.push(AirFunction {
        name: "atomic_i64_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });
    let atom_fn = b.add_proto("air.atomic.global.add.u.i64", ty_i64, vec![ty_ptr, ty_i64]);
    let c_one = b.const_int(ty_i64, 1);
    let arg_base = b.m.module_values.len();
    let v_old = arg_base + 1;
    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_i64, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Call {
                result: Some(v_old),
                ty: ty_i64,
                callee: atom_fn,
                args: vec![arg_base, c_one],
            },
            AirInst::Ret { val: None },
        ],
    }];
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.read_write")),
    ];
    let in0 = b.md_node(in0_ops);
    let inputs = b.md_node(vec![Some(in0)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a compute kernel executing `air.atomic.global.cmpxchg.weak.{i32,i64}`.
pub fn build_atomic_cmpxchg_compute_air(bits: u32) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_elem = b.ty(AirType::Int(bits));
    let ty_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_elem),
        addr_space: 1,
    });
    let ty_exp_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_elem),
        addr_space: 0,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let fn_name = format!("atomic_cmpxchg_i{bits}_cs");
    b.m.functions.push(AirFunction {
        name: fn_name,
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr],
        is_proto: false,
        section: String::new(),
        arg_value_base: 0,
        local_values: vec![],
        blocks: vec![],
        strtab_range: None,
    });
    let intr = format!("air.atomic.global.cmpxchg.weak.i{bits}");
    let cmpxchg_fn = b.add_proto(&intr, ty_i1, vec![ty_ptr, ty_exp_ptr, ty_elem]);
    let c_zero = b.const_int(ty_elem, 0);
    let c_one = b.const_int(ty_elem, 1);
    let c_cnt = b.const_int(ty_i32, 1);
    let arg_base = b.m.module_values.len();
    let v_exp = arg_base + 1;
    let v_ok = arg_base + 2;
    b.m.functions[0].arg_value_base = arg_base;
    b.m.functions[0].local_values = vec![
        AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
        AirValue { ty: ty_exp_ptr, kind: AirValueKind::Inst },
        AirValue { ty: ty_i1, kind: AirValueKind::Inst },
    ];
    b.m.functions[0].blocks = vec![AirBasicBlock {
        insts: vec![
            AirInst::Alloca {
                result: v_exp,
                ty: ty_exp_ptr,
                alloc_ty: ty_elem,
                count: c_cnt,
            },
            AirInst::Store {
                ptr: v_exp,
                val: c_zero,
                align: bits / 8,
            },
            AirInst::Call {
                result: Some(v_ok),
                ty: ty_i1,
                callee: cmpxchg_fn,
                args: vec![arg_base, v_exp, c_one],
            },
            AirInst::Ret { val: None },
        ],
    }];
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.read_write")),
    ];
    let in0 = b.md_node(in0_ops);
    let inputs = b.md_node(vec![Some(in0)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a compute kernel executing LLVM `AtomicLoad`, `AtomicStore`, or `AtomicRmw` on `i64`.
pub fn build_i64_llvm_atomic_inst_air(kind: &str) -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_i64 = b.ty(AirType::Int(64));
    let ty_ptr = b.ty(AirType::Pointer {
        pointee: Some(ty_i64),
        addr_space: 1,
    });
    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let c_one = b.const_int(ty_i64, 1);
    let arg_base = b.m.module_values.len();

    let (locals, insts) = match kind {
        "load" => (
            vec![
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            ],
            vec![
                AirInst::AtomicLoad {
                    result: arg_base + 1,
                    ty: ty_i64,
                    ptr: arg_base,
                    align: 8,
                    ordering: 2,
                },
                AirInst::Ret { val: None },
            ],
        ),
        "store" => (
            vec![AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) }],
            vec![
                AirInst::AtomicStore {
                    ptr: arg_base,
                    val: c_one,
                    align: 8,
                    ordering: 2,
                },
                AirInst::Ret { val: None },
            ],
        ),
        "rmw" => (
            vec![
                AirValue { ty: ty_ptr, kind: AirValueKind::Arg(0) },
                AirValue { ty: ty_i64, kind: AirValueKind::Inst },
            ],
            vec![
                AirInst::AtomicRmw {
                    result: arg_base + 1,
                    ty: ty_i64,
                    op: AtomicRmwOp::Add,
                    ptr: arg_base,
                    val: c_one,
                    ordering: 2,
                },
                AirInst::Ret { val: None },
            ],
        ),
        other => panic!("unknown atomic kind '{other}'"),
    };

    b.m.functions.push(AirFunction {
        name: format!("llvm_atomic_{kind}_i64_cs"),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: locals,
        blocks: vec![AirBasicBlock { insts }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.read_write")),
    ];
    let in0 = b.md_node(in0_ops);
    let inputs = b.md_node(vec![Some(in0)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}

/// Build a compute kernel performing `xor i1 %cmp, true` and an `i8` sub-word store to verify
/// both Mali `AVOID_LOGICAL_NOT_EQUAL` and Safari WebKit `AVOID_ATOMIC_CMPXCHG_WEAK`.
pub fn build_quirk_sentinel_compute_air() -> AirModule {
    let mut b = AirBuilder::new();
    let ty_void = b.ty(AirType::Void);
    let ty_i1 = b.ty(AirType::Int(1));
    let ty_i8 = b.ty(AirType::Int(8));
    let ty_i32 = b.ty(AirType::Int(32));
    let ty_v3i32 = b.ty(AirType::Vector {
        elem: ty_i32,
        len: 3,
    });
    let ty_ptr_i8 = b.ty(AirType::Pointer {
        pointee: Some(ty_i8),
        addr_space: 1,
    });

    let fn_ty = b.ty(AirType::Function {
        ret: ty_void,
        params: vec![ty_ptr_i8, ty_v3i32],
        vararg: false,
    });
    let fn_vid = b.val(fn_ty, AirValueKind::Function(0));
    let c_0 = b.const_int(ty_i32, 0);
    let c_16 = b.const_int(ty_i32, 16);
    let c_true = b.const_int(ty_i1, 1);

    let arg_base = b.m.module_values.len();
    let v_gx = arg_base + 2;
    let v_cmp = arg_base + 3;
    let v_not = arg_base + 4;
    let v_byte = arg_base + 5;
    let v_dst = arg_base + 6;
    b.m.functions.push(AirFunction {
        name: "quirk_sentinel_cs".to_string(),
        value_id: fn_vid,
        func_ty: fn_ty,
        ret_ty: ty_void,
        param_tys: vec![ty_ptr_i8, ty_v3i32],
        is_proto: false,
        section: String::new(),
        arg_value_base: arg_base,
        local_values: vec![
            AirValue { ty: ty_ptr_i8, kind: AirValueKind::Arg(0) },
            AirValue { ty: ty_v3i32, kind: AirValueKind::Arg(1) },
            AirValue { ty: ty_i32, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i1, kind: AirValueKind::Inst },
            AirValue { ty: ty_i8, kind: AirValueKind::Inst },
            AirValue { ty: ty_ptr_i8, kind: AirValueKind::Inst },
        ],
        blocks: vec![AirBasicBlock {
            insts: vec![
                AirInst::ExtractElement { result: v_gx, ty: ty_i32, vec: arg_base + 1, index: c_0 },
                AirInst::Cmp { result: v_cmp, ty: ty_i1, pred: CmpPred::IUlt, lhs: v_gx, rhs: c_16 },
                AirInst::BinOp { result: v_not, ty: ty_i1, op: BinOp::Xor, lhs: v_cmp, rhs: c_true },
                AirInst::Cast { result: v_byte, ty: ty_i8, op: CastOp::ZExt, operand: v_not },
                AirInst::Gep {
                    result: v_dst,
                    ty: ty_ptr_i8,
                    source_elem_ty: Some(ty_i8),
                    base: arg_base,
                    indices: vec![v_gx],
                },
                AirInst::Store { ptr: v_dst, val: v_byte, align: 1 },
                AirInst::Ret { val: None },
            ],
        }],
        strtab_range: None,
    });
    let m_fn = b.md_val(fn_ty, fn_vid);
    let m_0 = b.md_u32(ty_i32, 0);
    let m_1 = b.md_u32(ty_i32, 1);
    let in0_ops = vec![
        Some(m_0),
        Some(b.md_str("air.buffer")),
        Some(b.md_str("air.location_index")),
        Some(m_0),
        Some(b.md_str("air.address_space")),
        Some(m_1),
        Some(b.md_str("air.write")),
    ];
    let in0 = b.md_node(in0_ops);
    let m_gid = b.md_str("air.thread_position_in_grid");
    let in1 = b.md_node(vec![Some(m_1), Some(m_gid)]);
    let inputs = b.md_node(vec![Some(in0), Some(in1)]);
    let empty = b.md_node(vec![]);
    let entry = b.md_node(vec![Some(m_fn), Some(empty), Some(inputs)]);
    b.m.named_metadata
        .insert("air.kernel".to_string(), vec![entry]);
    b.finish()
}
