// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Integer texture sampling lowering via ImageLoad and cube ImageGather.

use air2_core::air_ir::ValueId;
use air2_core::error::AirError;
use air2_core::graphics_ir::{
    ConstexprSamplerState, SamplerAddressMode, SamplerBorderColor, TextureDim, TextureSampleKind,
};

use crate::air2naga::{add_type, to_vec_size, LowerCtx};

impl<'a> LowerCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_integer_texture_sample(
        &mut self,
        image: naga::Handle<naga::Expression>,
        sampler_vid: ValueId,
        samp_state_opt: Option<ConstexprSamplerState>,
        dim: TextureDim,
        sample_kind: TextureSampleKind,
        coordinate: naga::Handle<naga::Expression>,
        array_index: Option<naga::Handle<naga::Expression>>,
        offset_i32s: Option<&[i32]>,
        explicit_lod: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_sint = sample_kind == TextureSampleKind::Sint;
        let vec4_scalar = if is_sint {
            naga::Scalar::I32
        } else {
            naga::Scalar::U32
        };
        let vec4_ty = add_type(
            &mut self.module,
            naga::TypeInner::Vector {
                size: naga::VectorSize::Quad,
                scalar: vec4_scalar,
            },
            None,
        );

        // Cube / CubeArray images do not support `ImageLoad` in WGSL or SPIR-V,
        // so lower mip-0 integer cube sampling to per-channel `ImageSample { gather }`
        // and select the exact nearest-texel quadrant from projected face UVs.
        if matches!(dim, TextureDim::Cube | TextureDim::CubeArray) {
            if explicit_lod.is_some() {
                return Err(AirError::Lower(
                    "integer cube texture sampling with non-zero explicit LOD is unsupported"
                        .to_string(),
                ));
            }
            let (sampler, _) = self.resolve_sampler_handle(sampler_vid, out)?;
            let rx = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 0,
                },
            );
            let ry = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 1,
                },
            );
            let rz = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: coordinate,
                    index: 2,
                },
            );
            let ax = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: rx,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let ay = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: ry,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let az = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: rz,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let neg_rx = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: rx,
                },
            );
            let neg_ry = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: ry,
                },
            );
            let neg_rz = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: rz,
                },
            );
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            let half_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
            let one_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
            let eps_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1e-30)));

            let ax_ge_ay = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ax,
                    right: ay,
                },
            );
            let ax_ge_az = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ax,
                    right: az,
                },
            );
            let is_x = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: ax_ge_ay,
                    right: ax_ge_az,
                },
            );
            let ay_ge_az = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ay,
                    right: az,
                },
            );
            let not_x = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: is_x,
                },
            );
            let is_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: not_x,
                    right: ay_ge_az,
                },
            );
            let rx_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: rx,
                    right: zero_f,
                },
            );
            let ry_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: ry,
                    right: zero_f,
                },
            );
            let rz_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: rz,
                    right: zero_f,
                },
            );

            // Cube face projection table (Vulkan/WGSL):
            //   +X: (-rz, -ry)  -X: (+rz, -ry)
            //   +Y: (+rx, +rz)  -Y: (+rx, -rz)
            //   +Z: (+rx, -ry)  -Z: (-rx, -ry)
            let sc_x = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rx_pos,
                    accept: neg_rz,
                    reject: rz,
                },
            );
            let tc_y = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: ry_pos,
                    accept: rz,
                    reject: neg_rz,
                },
            );
            let sc_z = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rz_pos,
                    accept: rx,
                    reject: neg_rx,
                },
            );
            let sc_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: rx,
                    reject: sc_z,
                },
            );
            let sc = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: sc_x,
                    reject: sc_yz,
                },
            );
            let tc_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: tc_y,
                    reject: neg_ry,
                },
            );
            let tc = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: neg_ry,
                    reject: tc_yz,
                },
            );
            let ma_yz = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_y,
                    accept: ay,
                    reject: az,
                },
            );
            let ma_raw = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: is_x,
                    accept: ax,
                    reject: ma_yz,
                },
            );
            let ma = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: ma_raw,
                    arg1: Some(eps_f),
                    arg2: None,
                    arg3: None,
                },
            );
            let sc_div = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: sc,
                    right: ma,
                },
            );
            let tc_div = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: tc,
                    right: ma,
                },
            );
            let sc_p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sc_div,
                    right: one_f,
                },
            );
            let tc_p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: tc_div,
                    right: one_f,
                },
            );
            let s_norm = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: sc_p1,
                    right: half_f,
                },
            );
            let t_norm = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: tc_p1,
                    right: half_f,
                },
            );

            let dims_u = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::Size { level: None },
                },
            );
            let dims_f = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: dims_u,
                    target: naga::Scalar::F32,
                },
            );
            let dim_w = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims_f,
                    index: 0,
                },
            );
            let dim_h = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: dims_f,
                    index: 1,
                },
            );
            let u_px = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: s_norm,
                    right: dim_w,
                },
            );
            let v_px = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: t_norm,
                    right: dim_h,
                },
            );
            let fu = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Fract,
                    arg: u_px,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let fv = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Fract,
                    arg: v_px,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let u_hi = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: fu,
                    right: half_f,
                },
            );
            let v_hi = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::GreaterEqual,
                    left: fv,
                    right: half_f,
                },
            );

            let mut chans = Vec::with_capacity(4);
            for comp in [
                naga::SwizzleComponent::X,
                naga::SwizzleComponent::Y,
                naga::SwizzleComponent::Z,
                naga::SwizzleComponent::W,
            ] {
                let gathered = self.emit_expr(
                    out,
                    naga::Expression::ImageSample {
                        image,
                        sampler,
                        gather: Some(comp),
                        coordinate,
                        array_index,
                        offset: None,
                        level: naga::SampleLevel::Zero,
                        depth_ref: None,
                        clamp_to_edge: false,
                    },
                );
                // Gather footprint around (i0, j0) = (floor(u - 0.5), floor(v - 0.5)):
                //   lane 0 = (i0, j1), lane 1 = (i1, j1),
                //   lane 2 = (i1, j0), lane 3 = (i0, j0).
                // Nearest texel (floor(u), floor(v)) selects:
                //   fu >= 0.5 && fv <  0.5 -> lane 0
                //   fu <  0.5 && fv <  0.5 -> lane 1
                //   fu <  0.5 && fv >= 0.5 -> lane 2
                //   fu >= 0.5 && fv >= 0.5 -> lane 3
                let g0 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 0,
                    },
                );
                let g1 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 1,
                    },
                );
                let g2 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 2,
                    },
                );
                let g3 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: gathered,
                        index: 3,
                    },
                );
                let top = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: u_hi,
                        accept: g0,
                        reject: g1,
                    },
                );
                let bot = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: u_hi,
                        accept: g3,
                        reject: g2,
                    },
                );
                let ch = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: v_hi,
                        accept: bot,
                        reject: top,
                    },
                );
                chans.push(ch);
            }
            return Ok(self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: vec4_ty,
                    components: chans,
                },
            ));
        }

        let samp_state = samp_state_opt.ok_or_else(|| {
            AirError::Lower(
                "integer texture sampling requires a decoded constexpr sampler (runtime [[sampler]] addressing/coords cannot be lowered to ImageLoad)"
                    .to_string(),
            )
        })?;
        let zero_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let lod_u32 = if let Some(lod_f) = explicit_lod {
            let num_levels = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLevels,
                },
            );
            let one_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let safe_levels = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: num_levels,
                    arg1: Some(one_u),
                    arg2: None,
                    arg3: None,
                },
            );
            let max_lod = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: safe_levels,
                    right: one_u,
                },
            );
            let max_lod_f = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: max_lod,
                    target: naga::Scalar::F32,
                },
            );
            let rounded = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Round,
                    arg: lod_f,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            let clamped_f = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Clamp,
                    arg: rounded,
                    arg1: Some(zero_f),
                    arg2: Some(max_lod_f),
                    arg3: None,
                },
            );
            let lod_raw = self.emit_expr(
                out,
                naga::Expression::As {
                    expr: clamped_f,
                    target: naga::Scalar::U32,
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: lod_raw,
                    arg1: Some(max_lod),
                    arg2: None,
                    arg3: None,
                },
            )
        } else {
            zero_u
        };

        let is_ms = dim == TextureDim::D2Ms;
        let size_level = if is_ms { None } else { Some(lod_u32) };
        let dims_u = self.emit_expr(
            out,
            naga::Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level: size_level },
            },
        );
        let dims_i = self.emit_expr(
            out,
            naga::Expression::As {
                expr: dims_u,
                target: naga::Scalar::I32,
            },
        );
        let dims_f = self.emit_expr(
            out,
            naga::Expression::As {
                expr: dims_u,
                target: naga::Scalar::F32,
            },
        );

        let num_axes: usize = match dim {
            TextureDim::D1 | TextureDim::D1Array => 1,
            TextureDim::D2 | TextureDim::D2Array | TextureDim::D2Ms => 2,
            TextureDim::D3 => 3,
            TextureDim::Cube | TextureDim::CubeArray => unreachable!(),
        };

        let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
        let one_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
        let half_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
        let two_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(2.0)));
        let zero_i = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
        let one_i = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(1)));

        let mut axis_coords = Vec::with_capacity(num_axes);
        let mut any_oob: Option<naga::Handle<naga::Expression>> = None;

        for axis in 0..num_axes {
            let (coord_c, dim_f_c, dim_i_c) = if num_axes == 1 {
                (coordinate, dims_f, dims_i)
            } else {
                let idx_u32 = axis as u32;
                let c = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: coordinate,
                        index: idx_u32,
                    },
                );
                let df = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: dims_f,
                        index: idx_u32,
                    },
                );
                let di = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: dims_i,
                        index: idx_u32,
                    },
                );
                (c, df, di)
            };

            let dim_f_minus_1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: dim_f_c,
                    right: one_f,
                },
            );
            let max_f = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: dim_f_minus_1,
                    arg1: Some(zero_f),
                    arg2: None,
                    arg3: None,
                },
            );
            let dim_i_minus_1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: dim_i_c,
                    right: one_i,
                },
            );
            let max_i = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: dim_i_minus_1,
                    arg1: Some(zero_i),
                    arg2: None,
                    arg3: None,
                },
            );

            let off_i = offset_i32s
                .and_then(|s| s.get(axis).copied())
                .unwrap_or(0);
            let addr = samp_state.address[axis];

            let idx_i = match addr {
                SamplerAddressMode::ClampToEdge | SamplerAddressMode::ClampToBorder => {
                    let unnorm = if samp_state.pixel_coords {
                        coord_c
                    } else {
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: coord_c,
                                right: dim_f_c,
                            },
                        )
                    };
                    let mut floored = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Floor,
                            arg: unnorm,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    if off_i != 0 {
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::F32(off_i as f32),
                        ));
                        floored = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: floored,
                                right: off_lit,
                            },
                        );
                    }
                    if addr == SamplerAddressMode::ClampToBorder {
                        let ge_zero = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: floored,
                                right: zero_f,
                            },
                        );
                        let lt_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: floored,
                                right: dim_f_c,
                            },
                        );
                        let in_bounds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::LogicalAnd,
                                left: ge_zero,
                                right: lt_dim,
                            },
                        );
                        let oob_c = self.emit_expr(
                            out,
                            naga::Expression::Unary {
                                op: naga::UnaryOperator::LogicalNot,
                                expr: in_bounds,
                            },
                        );
                        any_oob = Some(match any_oob {
                            Some(prev) => self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::LogicalOr,
                                    left: prev,
                                    right: oob_c,
                                },
                            ),
                            None => oob_c,
                        });
                    }
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: floored,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    )
                }
                SamplerAddressMode::Repeat => {
                    let norm_c = if samp_state.pixel_coords {
                        let safe_dim_f = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: dim_f_c,
                                arg1: Some(one_f),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Divide,
                                left: coord_c,
                                right: safe_dim_f,
                            },
                        )
                    } else {
                        coord_c
                    };
                    let frac_c = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Fract,
                            arg: norm_c,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let scaled = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: frac_c,
                            right: dim_f_c,
                        },
                    );
                    let floored = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Floor,
                            arg: scaled,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: floored,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    let base_i = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    );
                    if off_i == 0 {
                        base_i
                    } else {
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::I32(off_i),
                        ));
                        let shifted = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: base_i,
                                right: off_lit,
                            },
                        );
                        let safe_dim_i = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: dim_i_c,
                                arg1: Some(one_i),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let rem = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Modulo,
                                left: shifted,
                                right: safe_dim_i,
                            },
                        );
                        let is_neg = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: rem,
                                right: zero_i,
                            },
                        );
                        let rem_pos = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: rem,
                                right: safe_dim_i,
                            },
                        );
                        let wrapped = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: rem_pos,
                                reject: rem,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Clamp,
                                arg: wrapped,
                                arg1: Some(zero_i),
                                arg2: Some(max_i),
                                arg3: None,
                            },
                        )
                    }
                }
                SamplerAddressMode::MirroredRepeat => {
                    let mir_f = if off_i == 0 {
                        let norm_c = if samp_state.pixel_coords {
                            let safe_dim_f = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Max,
                                    arg: dim_f_c,
                                    arg1: Some(one_f),
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::Divide,
                                    left: coord_c,
                                    right: safe_dim_f,
                                },
                            )
                        } else {
                            coord_c
                        };
                        let half_coord = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: norm_c,
                                right: half_f,
                            },
                        );
                        let frac_half = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Fract,
                                arg: half_coord,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let tri_in = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: frac_half,
                                right: two_f,
                            },
                        );
                        let centered = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: tri_in,
                                right: one_f,
                            },
                        );
                        let abs_centered = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Abs,
                                arg: centered,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let mir_u = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: one_f,
                                right: abs_centered,
                            },
                        );
                        let scaled = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: mir_u,
                                right: dim_f_c,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: scaled,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        )
                    } else {
                        let unnorm = if samp_state.pixel_coords {
                            coord_c
                        } else {
                            self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::Multiply,
                                    left: coord_c,
                                    right: dim_f_c,
                                },
                            )
                        };
                        let floored = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: unnorm,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let off_lit = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::F32(off_i as f32),
                        ));
                        let p = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: floored,
                                right: off_lit,
                            },
                        );
                        let two_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: dim_f_c,
                                right: two_f,
                            },
                        );
                        let period = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Max,
                                arg: two_dim,
                                arg1: Some(two_f),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let p_over_period = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Divide,
                                left: p,
                                right: period,
                            },
                        );
                        let q = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Floor,
                                arg: p_over_period,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        let q_period = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: q,
                                right: period,
                            },
                        );
                        let t = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: p,
                                right: q_period,
                            },
                        );
                        let ge_dim = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: t,
                                right: dim_f_c,
                            },
                        );
                        let period_minus_1 = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: period,
                                right: one_f,
                            },
                        );
                        let reflected = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: period_minus_1,
                                right: t,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: ge_dim,
                                accept: reflected,
                                reject: t,
                            },
                        )
                    };
                    let clamped_f = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: mir_f,
                            arg1: Some(zero_f),
                            arg2: Some(max_f),
                            arg3: None,
                        },
                    );
                    let as_i = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: clamped_f,
                            target: naga::Scalar::I32,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: as_i,
                            arg1: Some(zero_i),
                            arg2: Some(max_i),
                            arg3: None,
                        },
                    )
                }
            };
            axis_coords.push(idx_i);
        }

        let texel_coord = if num_axes == 1 {
            axis_coords[0]
        } else {
            let coord_ty = add_type(
                &mut self.module,
                naga::TypeInner::Vector {
                    size: to_vec_size(num_axes as u32)?,
                    scalar: naga::Scalar::I32,
                },
                None,
            );
            self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: coord_ty,
                    components: axis_coords,
                },
            )
        };

        let clamped_array_index = if let Some(ai) = array_index {
            let num_layers = self.emit_expr(
                out,
                naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::NumLayers,
                },
            );
            let one_u = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let safe_layers = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: num_layers,
                    arg1: Some(one_u),
                    arg2: None,
                    arg3: None,
                },
            );
            let max_layer = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: safe_layers,
                    right: one_u,
                },
            );
            Some(self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: ai,
                    arg1: Some(max_layer),
                    arg2: None,
                    arg3: None,
                },
            ))
        } else {
            None
        };

        let loaded = self.emit_expr(
            out,
            naga::Expression::ImageLoad {
                image,
                coordinate: texel_coord,
                array_index: clamped_array_index,
                sample: if is_ms { Some(zero_u) } else { None },
                level: if is_ms { None } else { Some(lod_u32) },
            },
        );

        if let Some(oob) = any_oob {
            let (z, o) = if is_sint {
                (zero_i, one_i)
            } else {
                (
                    zero_u,
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1))),
                )
            };
            let border_comps = match samp_state.border_color {
                SamplerBorderColor::TransparentBlack => vec![z, z, z, z],
                SamplerBorderColor::OpaqueBlack => vec![z, z, z, o],
                SamplerBorderColor::OpaqueWhite => vec![o, o, o, o],
            };
            let border_vec = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: vec4_ty,
                    components: border_comps,
                },
            );
            return Ok(self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: oob,
                    accept: border_vec,
                    reject: loaded,
                },
            ));
        }

        Ok(loaded)
    }

}
