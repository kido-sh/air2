// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Apple Metal 3/4 hardware raytracing (`metal::raytracing`) lowering to Naga
//! `AccelerationStructure` + `RayQuery` IR (`SPV_KHR_ray_query` / SPIR-V 1.4+).
//!
//! Supports both Metal raytracing shader APIs:
//! - One-shot `intersector<...>::intersect(...)` (`@air.intersect.*`)
//! - Step-wise `intersection_query<...>` (`@air.*_intersection_query.*`)

use air2_core::air_ir::{AirConst, AirType, AirValueKind, TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air2naga::{add_type, ByteOffset, LowerCtx, PtrBase, PtrInfo};

/// SPIR-V / Naga `RayFlag` bit constants matching `naga::RayFlag`.
const RF_FORCE_OPAQUE: u32 = 0x0001;
const RF_FORCE_NO_OPAQUE: u32 = 0x0002;
const RF_TERMINATE_ON_FIRST_HIT: u32 = 0x0004;
const RF_CULL_BACK_FACING: u32 = 0x0010;
const RF_CULL_FRONT_FACING: u32 = 0x0020;
const RF_CULL_OPAQUE: u32 = 0x0040;
const RF_CULL_NO_OPAQUE: u32 = 0x0080;
const RF_SKIP_TRIANGLES: u32 = 0x0100;
const RF_SKIP_AABBS: u32 = 0x0200;

/// Naga `RayIntersection` struct member indices (`Module::generate_ray_intersection_type`).
const RI_KIND: u32 = 0;
const RI_T: u32 = 1;
const RI_INSTANCE_CUSTOM_DATA: u32 = 2;
const RI_INSTANCE_INDEX: u32 = 3;
const RI_GEOMETRY_INDEX: u32 = 5;
const RI_PRIMITIVE_INDEX: u32 = 6;
const RI_BARYCENTRICS: u32 = 7;
const RI_FRONT_FACE: u32 = 8;

/// Reflected acceleration structure binding metadata emitted by `air2-naga`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelStructBindingInfo {
    pub group: u32,
    pub binding: u32,
    pub metal_slot: u32,
    pub is_instance: bool,
    pub name: String,
}

/// Lowered ray flag bitmask and winding/opacity metadata produced by `build_ray_flags`.
struct BuiltRayFlags {
    flags: naga::Handle<naga::Expression>,
    flip_expr: naga::Handle<naga::Expression>,
    flip_static: Option<bool>,
    is_forced_opaque: bool,
}

/// Front-face winding polarity for a lowered `@air.intersect.*` result.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RayFlipState {
    Static(bool),
    Dynamic(naga::Handle<naga::LocalVariable>),
}

/// Stored committed intersection result from an `@air.intersect.*` call.
///
/// Kept in a function-local `RayIntersection` variable so subsequent `ExtractValue`
/// instructions work across arbitrary basic-block boundaries without ever trying to
/// materialize Apple AIR's pointer-bearing return tuple type in Naga.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayIntersectResult {
    pub hit_var: naga::Handle<naga::LocalVariable>,
    pub has_instancing: bool,
    pub has_triangle_data: bool,
    pub flip_front_face: RayFlipState,
}

pub(crate) use air2_lower::is_raytracing_intrinsic;

fn has_dot_tag(name: &str, tag: &str) -> bool {
    name.split('.').any(|part| part == tag)
}

impl<'a> LowerCtx<'a> {
    /// Returns true if `val_id` is defined by an `@air.intersect.*` call whose
    /// tuple result is tracked in `ray_intersect_results`.
    pub(crate) fn is_ray_intersect_def(&self, val_id: ValueId) -> bool {
        let Some(&(b_idx, i_idx)) = self.val_def_inst.get(&val_id) else {
            return false;
        };
        let Some(blk) = self.func.blocks.get(b_idx) else {
            return false;
        };
        let Some(air2_core::air_ir::AirInst::Call { callee, .. }) = blk.insts.get(i_idx) else {
            return false;
        };
        self.callee_name(*callee)
            .is_some_and(|n| n == "air.intersect" || n.starts_with("air.intersect."))
    }

    fn const_int_arg(&self, val_id: ValueId) -> Option<i64> {
        let val = self.air.resolve_value(self.func, val_id).ok()?;
        match val.kind {
            AirValueKind::Const(AirConst::Int(v)) => Some(v as i64),
            AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => Some(0),
            _ => None,
        }
    }

    fn alloc_ray_query_local(&mut self, prefix: &str) -> naga::Handle<naga::LocalVariable> {
        self.used_capabilities |= naga::valid::Capabilities::RAY_QUERY;
        let rq_ty = add_type(
            &mut self.module,
            naga::TypeInner::RayQuery {
                vertex_return: false,
            },
            None,
        );
        let idx = self.naga_fn.local_variables.len();
        self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some(format!("{prefix}_{idx}")),
                ty: rq_ty,
                init: None,
            },
            naga::Span::UNDEFINED,
        )
    }

    fn alloc_bool_local(&mut self, prefix: &str) -> naga::Handle<naga::LocalVariable> {
        let idx = self.naga_fn.local_variables.len();
        self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some(format!("{prefix}_{idx}")),
                ty: self.ty_bool,
                init: None,
            },
            naga::Span::UNDEFINED,
        )
    }

    fn resolve_accel_struct_global(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        let p = self.eval_ptr(val_id, out)?;
        match p.base {
            PtrBase::AccelStruct { global, .. } => Ok(global),
            _ => Err(AirError::Lower(
                "raytracing call argument is not an acceleration_structure".to_string(),
            )),
        }
    }

    fn resolve_ray_query_local(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<(naga::Handle<naga::LocalVariable>, naga::Handle<naga::LocalVariable>), AirError> {
        let p = self.eval_ptr(val_id, out)?;
        match p.base {
            PtrBase::RayQuery { local, flip_var } => Ok((local, flip_var)),
            _ => Err(AirError::Lower(
                "intersection_query method called on non-query pointer".to_string(),
            )),
        }
    }

    fn eval_flag_u32(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let expr = self.eval_value(val_id, out)?;
        let u32_expr = match self.expr_scalar_shape(expr, 0) {
            Some((None, s)) if s == naga::Scalar::U32 => expr,
            Some((None, s)) if s == naga::Scalar::BOOL => {
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: expr,
                        accept: one,
                        reject: zero,
                    },
                )
            }
            Some((None, s)) if s.kind == naga::ScalarKind::Sint && s.width == 4 => {
                self.bitcast_kind(expr, naga::ScalarKind::Uint, out)
            }
            Some((None, s)) if s.width == 8 => self.narrow_expr_to_u32(expr, out),
            _ => self.emit_expr(
                out,
                naga::Expression::As {
                    expr,
                    target: naga::Scalar::U32,
                },
            ),
        };
        let ty = self
            .air
            .resolve_value(self.func, val_id)
            .ok()
            .and_then(|v| self.air.get_type(v.ty).ok())
            .cloned();
        if let Some(AirType::Int(bits)) = ty {
            if bits > 1 && bits < 32 {
                let mask = (1u32 << bits) - 1;
                let mask_lit =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mask)));
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: u32_expr,
                        right: mask_lit,
                    },
                ));
            }
        }
        Ok(u32_expr)
    }

    fn emit_eq_u32_const(
        &mut self,
        val_u32: naga::Handle<naga::Expression>,
        target: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let rhs = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(target)));
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Equal,
                left: val_u32,
                right: rhs,
            },
        )
    }

    fn emit_or_flag_if(
        &mut self,
        cur_flags: naga::Handle<naga::Expression>,
        cond: naga::Handle<naga::Expression>,
        bit_expr: naga::Handle<naga::Expression>,
        zero_u32: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let dyn_bit = self.emit_expr(
            out,
            naga::Expression::Select {
                condition: cond,
                accept: bit_expr,
                reject: zero_u32,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: cur_flags,
                right: dyn_bit,
            },
        )
    }

    /// Translate compile-time and runtime Metal intersector / intersection_params enum
    /// arguments into a SPIR-V `RayFlags` bitmask (`u32`), a `flip_front_face` boolean
    /// expression (`true` when CCW winding), an optional static polarity hint, and a
    /// `is_forced_opaque` hint (true only when `force_opacity` is statically `opaque`).
    #[allow(clippy::too_many_arguments)]
    fn build_ray_flags(
        &mut self,
        winding_val: Option<ValueId>,
        cull_mode_val: Option<ValueId>,
        opacity_cull_val: Option<ValueId>,
        force_opacity_val: Option<ValueId>,
        geom_type_val: Option<ValueId>,
        accept_any_val: Option<ValueId>,
        out: &mut naga::Block,
    ) -> Result<BuiltRayFlags, AirError> {
        let winding_c = match winding_val {
            Some(v) => self.const_int_arg(v),
            None => Some(0),
        };
        let cull_c = match cull_mode_val {
            Some(v) => self.const_int_arg(v),
            None => Some(0),
        };
        let opac_c = match opacity_cull_val {
            Some(v) => self.const_int_arg(v),
            None => Some(0),
        };
        let force_c = match force_opacity_val {
            Some(v) => self.const_int_arg(v),
            None => Some(0),
        };
        let geom_c = match geom_type_val {
            Some(v) => self.const_int_arg(v),
            None => Some(3),
        };
        let accept_c = match accept_any_val {
            Some(v) => self.const_int_arg(v),
            None => Some(0),
        };

        let (flip_expr, flip_static) = match winding_c {
            Some(w) => {
                let flip = w == 1;
                (
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(flip))),
                    Some(flip),
                )
            }
            None => {
                let w_u32 = self.eval_flag_u32(winding_val.expect("winding"), out)?;
                (self.emit_eq_u32_const(w_u32, 1, out), None)
            }
        };

        let mut static_flags = 0u32;
        // Metal winding::clockwise (0) matches Vulkan default front-facing winding.
        // Under winding::counterclockwise (1), front and back culling swap roles.
        if let (Some(cm), Some(w)) = (cull_c, winding_c) {
            let flip = w == 1;
            match (cm, flip) {
                (1, false) | (2, true) => static_flags |= RF_CULL_FRONT_FACING,
                (2, false) | (1, true) => static_flags |= RF_CULL_BACK_FACING,
                _ => {}
            }
        }
        if let Some(oc) = opac_c {
            match oc {
                1 => static_flags |= RF_CULL_OPAQUE,
                2 => static_flags |= RF_CULL_NO_OPAQUE,
                _ => {}
            }
        }
        if let Some(fo) = force_c {
            match fo {
                1 => static_flags |= RF_FORCE_OPAQUE,
                2 => static_flags |= RF_FORCE_NO_OPAQUE,
                _ => {}
            }
        }
        if let Some(gt) = geom_c {
            match gt {
                1 => static_flags |= RF_SKIP_AABBS,
                2 => static_flags |= RF_SKIP_TRIANGLES,
                _ => {}
            }
        }
        if let Some(aa) = accept_c {
            if aa != 0 {
                static_flags |= RF_TERMINATE_ON_FIRST_HIT;
            }
        }

        let is_forced_opaque = force_c == Some(1);
        let mut flags_expr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            static_flags,
        )));
        let zero_u32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));

        // Dynamic cull_mode and/or winding.
        if cull_c.is_none() || winding_c.is_none() {
            let c_front =
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    RF_CULL_FRONT_FACING,
                )));
            let c_back =
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    RF_CULL_BACK_FACING,
                )));
            match cull_c {
                Some(1) => {
                    let bit_for_1 = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: flip_expr,
                            accept: c_back,
                            reject: c_front,
                        },
                    );
                    flags_expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: flags_expr,
                            right: bit_for_1,
                        },
                    );
                }
                Some(2) => {
                    let bit_for_2 = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: flip_expr,
                            accept: c_front,
                            reject: c_back,
                        },
                    );
                    flags_expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: flags_expr,
                            right: bit_for_2,
                        },
                    );
                }
                Some(_) => {}
                None => {
                    let c_u32 = self.eval_flag_u32(cull_mode_val.expect("cull_mode"), out)?;
                    let (bit_for_1, bit_for_2) = match flip_static {
                        Some(true) => (c_back, c_front),
                        Some(false) => (c_front, c_back),
                        None => (
                            self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: flip_expr,
                                    accept: c_back,
                                    reject: c_front,
                                },
                            ),
                            self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: flip_expr,
                                    accept: c_front,
                                    reject: c_back,
                                },
                            ),
                        ),
                    };
                    let is1 = self.emit_eq_u32_const(c_u32, 1, out);
                    flags_expr = self.emit_or_flag_if(flags_expr, is1, bit_for_1, zero_u32, out);
                    let is2 = self.emit_eq_u32_const(c_u32, 2, out);
                    flags_expr = self.emit_or_flag_if(flags_expr, is2, bit_for_2, zero_u32, out);
                }
            }
        }

        if opac_c.is_none() {
            let o_u32 = self.eval_flag_u32(opacity_cull_val.expect("opacity_cull"), out)?;
            let is1 = self.emit_eq_u32_const(o_u32, 1, out);
            let b1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_CULL_OPAQUE,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is1, b1, zero_u32, out);
            let is2 = self.emit_eq_u32_const(o_u32, 2, out);
            let b2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_CULL_NO_OPAQUE,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is2, b2, zero_u32, out);
        }

        if force_c.is_none() {
            let f_u32 = self.eval_flag_u32(force_opacity_val.expect("force_opacity"), out)?;
            let is1 = self.emit_eq_u32_const(f_u32, 1, out);
            let b1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_FORCE_OPAQUE,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is1, b1, zero_u32, out);
            let is2 = self.emit_eq_u32_const(f_u32, 2, out);
            let b2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_FORCE_NO_OPAQUE,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is2, b2, zero_u32, out);
        }

        if geom_c.is_none() {
            let g_u32 = self.eval_flag_u32(geom_type_val.expect("geom_type"), out)?;
            let is1 = self.emit_eq_u32_const(g_u32, 1, out);
            let b1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_SKIP_AABBS,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is1, b1, zero_u32, out);
            let is2 = self.emit_eq_u32_const(g_u32, 2, out);
            let b2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_SKIP_TRIANGLES,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, is2, b2, zero_u32, out);
        }

        if accept_c.is_none() {
            let cond = self.eval_bool(accept_any_val.expect("accept_any"), out)?;
            let b_term = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                RF_TERMINATE_ON_FIRST_HIT,
            )));
            flags_expr = self.emit_or_flag_if(flags_expr, cond, b_term, zero_u32, out);
        }

        Ok(BuiltRayFlags {
            flags: flags_expr,
            flip_expr,
            flip_static,
            is_forced_opaque,
        })
    }

    fn apply_front_face_flip(
        &mut self,
        val: naga::Handle<naga::Expression>,
        flip: RayFlipState,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match flip {
            RayFlipState::Static(false) => val,
            RayFlipState::Static(true) => self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: val,
                },
            ),
            RayFlipState::Dynamic(flip_var) => {
                let flip_ptr = self.add_pre_emit(naga::Expression::LocalVariable(flip_var));
                let flip_cond = self.emit_expr(out, naga::Expression::Load { pointer: flip_ptr });
                let inverted = self.emit_expr(
                    out,
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::LogicalNot,
                        expr: val,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: flip_cond,
                        accept: inverted,
                        reject: val,
                    },
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_ray_desc(
        &mut self,
        flags: naga::Handle<naga::Expression>,
        cull_mask: naga::Handle<naga::Expression>,
        tmin: naga::Handle<naga::Expression>,
        tmax: naga::Handle<naga::Expression>,
        origin: naga::Handle<naga::Expression>,
        dir: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let ray_desc_ty = self.module.generate_ray_desc_type();
        // Mask cull_mask to 8 bits matching Vulkan / Metal instance mask contract.
        let mask_ff = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFF)));
        let cull_mask_8 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: cull_mask,
                right: mask_ff,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: ray_desc_ty,
                components: vec![flags, cull_mask_8, tmin, tmax, origin, dir],
            },
        )
    }

    fn emit_ray_query_initialize(
        &mut self,
        rq_local: naga::Handle<naga::LocalVariable>,
        accel_gv: naga::Handle<naga::GlobalVariable>,
        desc_expr: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) {
        let rq_ptr = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
        let accel_expr = self.add_pre_emit(naga::Expression::GlobalVariable(accel_gv));
        out.push(
            naga::Statement::RayQuery {
                query: rq_ptr,
                fun: naga::RayQueryFunction::Initialize {
                    acceleration_structure: accel_expr,
                    descriptor: desc_expr,
                },
            },
            naga::Span::UNDEFINED,
        );
    }

    /// Lower `@air.intersect.*` into `RayQuery::{Initialize, Proceed, ConfirmIntersection}`
    /// and store the committed `RayIntersection` in a function-local variable.
    fn emit_air_intersect(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let has_instancing = has_dot_tag(name, "instancing");
        let has_triangle_data = has_dot_tag(name, "triangle_data");
        let min_args = if has_instancing { 15 } else { 14 };
        if args.len() < min_args {
            return Err(AirError::Lower(format!(
                "{name} requires at least {min_args} args, got {}",
                args.len()
            )));
        }

        let origin = self.eval_value(args[0], out)?;
        let dir = self.eval_value(args[1], out)?;
        let tmin = self.eval_value(args[2], out)?;
        let tmax = self.eval_value(args[3], out)?;
        let accel_gv = self.resolve_accel_struct_global(args[4], out)?;

        let (cull_mask, base) = if has_instancing {
            let m_u32 = self.eval_flag_u32(args[5], out)?;
            (m_u32, 9usize)
        } else {
            (
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFF))),
                8usize,
            )
        };

        let winding_val = args.get(base).copied();
        let cull_mode_val = args.get(base + 1).copied();
        let opacity_cull_val = args.get(base + 3).copied();
        let force_opacity_val = args.get(base + 4).copied();
        let geom_type_val = args.get(base + 5).copied();
        let accept_any_val = args.last().copied();

        let BuiltRayFlags {
            flags,
            flip_expr,
            flip_static,
            is_forced_opaque,
        } = self.build_ray_flags(
            winding_val,
            cull_mode_val,
            opacity_cull_val,
            force_opacity_val,
            geom_type_val,
            accept_any_val,
            out,
        )?;
        let desc = self.build_ray_desc(flags, cull_mask, tmin, tmax, origin, dir, out);

        let rq_local = self.alloc_ray_query_local("rq");
        self.emit_ray_query_initialize(rq_local, accel_gv, desc, out);

        // Traversal loop: proceed until hardware traversal completes; confirm any
        // non-opaque triangle candidates (Metal default without an IFT accepts them).
        let _ri_ty = self.module.generate_ray_intersection_type();
        let mut loop_body = naga::Block::new();
        let rq_ptr_loop = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
        let proceed_res = self.add_pre_emit(naga::Expression::RayQueryProceedResult);
        loop_body.push(
            naga::Statement::RayQuery {
                query: rq_ptr_loop,
                fun: naga::RayQueryFunction::Proceed {
                    result: proceed_res,
                },
            },
            naga::Span::UNDEFINED,
        );
        let mut break_block = naga::Block::new();
        break_block.push(naga::Statement::Break, naga::Span::UNDEFINED);
        let not_proceed = self.emit_expr(
            &mut loop_body,
            naga::Expression::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr: proceed_res,
            },
        );
        loop_body.push(
            naga::Statement::If {
                condition: not_proceed,
                accept: break_block,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );

        if !is_forced_opaque {
            let cand = self.emit_expr(
                &mut loop_body,
                naga::Expression::RayQueryGetIntersection {
                    query: rq_ptr_loop,
                    committed: false,
                },
            );
            let cand_kind = self.emit_expr(
                &mut loop_body,
                naga::Expression::AccessIndex {
                    base: cand,
                    index: RI_KIND,
                },
            );
            let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let is_tri = self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: cand_kind,
                    right: one,
                },
            );
            let mut confirm_blk = naga::Block::new();
            confirm_blk.push(
                naga::Statement::RayQuery {
                    query: rq_ptr_loop,
                    fun: naga::RayQueryFunction::ConfirmIntersection,
                },
                naga::Span::UNDEFINED,
            );
            loop_body.push(
                naga::Statement::If {
                    condition: is_tri,
                    accept: confirm_blk,
                    reject: naga::Block::new(),
                },
                naga::Span::UNDEFINED,
            );
        }

        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );

        if let Some(res_id) = result {
            let ri_ty = self.module.generate_ray_intersection_type();
            let hit_var = self.naga_fn.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("rt_hit_{res_id}")),
                    ty: ri_ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            let rq_ptr_post = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
            let hit_expr = self.emit_expr(
                out,
                naga::Expression::RayQueryGetIntersection {
                    query: rq_ptr_post,
                    committed: true,
                },
            );
            let hit_ptr = self.add_pre_emit(naga::Expression::LocalVariable(hit_var));
            out.push(
                naga::Statement::Store {
                    pointer: hit_ptr,
                    value: hit_expr,
                },
                naga::Span::UNDEFINED,
            );
            let flip_front_face = match flip_static {
                Some(b) => RayFlipState::Static(b),
                None => {
                    let flip_var = self.alloc_bool_local(&format!("rt_flip_{res_id}"));
                    let flip_ptr = self.add_pre_emit(naga::Expression::LocalVariable(flip_var));
                    out.push(
                        naga::Statement::Store {
                            pointer: flip_ptr,
                            value: flip_expr,
                        },
                        naga::Span::UNDEFINED,
                    );
                    RayFlipState::Dynamic(flip_var)
                }
            };
            self.ray_intersect_results.insert(
                res_id,
                RayIntersectResult {
                    hit_var,
                    has_instancing,
                    has_triangle_data,
                    flip_front_face,
                },
            );
        }

        Ok(())
    }

    fn emit_intersection_field_read(
        &mut self,
        rq_local: naga::Handle<naga::LocalVariable>,
        committed: bool,
        member_idx: u32,
        flip: RayFlipState,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let _ri_ty = self.module.generate_ray_intersection_type();
        let rq_ptr = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
        let hit = self.emit_expr(
            out,
            naga::Expression::RayQueryGetIntersection {
                query: rq_ptr,
                committed,
            },
        );
        let field = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: hit,
                index: member_idx,
            },
        );
        self.apply_front_face_flip(field, flip, out)
    }

    /// Lower `ExtractValue` on a tracked `@air.intersect.*` return tuple.
    pub(crate) fn try_extract_ray_intersect_field(
        &mut self,
        result: ValueId,
        agg: ValueId,
        indices: &[u32],
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        let Some(&info) = self.ray_intersect_results.get(&agg) else {
            return Ok(false);
        };
        if indices.is_empty() {
            return Err(AirError::Lower(
                "empty ExtractValue indices on air.intersect result".to_string(),
            ));
        }
        let field_idx = indices[0];
        let hit_ptr = self.add_pre_emit(naga::Expression::LocalVariable(info.hit_var));

        // Base tuple layout (all variants):
        //   0: type (i32)
        //   1: distance (f32)
        //   2: primitive_id (i32)
        //   3: geometry_id (i32)
        //   4: primitive_data (ptr)
        // If .instancing:
        //   5: instance_id (i32)
        //   6: user_instance_id (i32)
        // If .triangle_data (starts at 7 with instancing, 5 without):
        //   +0: triangle_barycentric_coord (<2 x float>)
        //   +1: triangle_front_facing (i1)
        let tri_base = if info.has_instancing { 7u32 } else { 5u32 };

        let (member_idx, flip_state) = match field_idx {
            0 => (RI_KIND, RayFlipState::Static(false)),
            1 => (RI_T, RayFlipState::Static(false)),
            2 => (RI_PRIMITIVE_INDEX, RayFlipState::Static(false)),
            3 => (RI_GEOMETRY_INDEX, RayFlipState::Static(false)),
            4 => {
                // primitive_data pointer: not supported without IFT, bind null pointer.
                self.ptr_bases.insert(result, PtrBase::Null);
                self.ptr_info.insert(
                    result,
                    PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)),
                );
                return Ok(true);
            }
            5 if info.has_instancing => (RI_INSTANCE_INDEX, RayFlipState::Static(false)),
            6 if info.has_instancing => (RI_INSTANCE_CUSTOM_DATA, RayFlipState::Static(false)),
            idx if info.has_triangle_data && idx == tri_base => {
                (RI_BARYCENTRICS, RayFlipState::Static(false))
            }
            idx if info.has_triangle_data && idx == tri_base + 1 => {
                (RI_FRONT_FACE, info.flip_front_face)
            }
            other => {
                return Err(AirError::Lower(format!(
                    "unsupported air.intersect tuple field index {other}"
                )));
            }
        };

        let member_ptr = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: hit_ptr,
                index: member_idx,
            },
        );
        let mut val = self.emit_expr(out, naga::Expression::Load { pointer: member_ptr });
        for &sub_idx in &indices[1..] {
            val = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: val,
                    index: sub_idx,
                },
            );
        }
        val = self.apply_front_face_flip(val, flip_state, out);
        self.bind_val(result, val, out);
        Ok(true)
    }

    /// Attempt to lower an Apple AIR `metal::raytracing` intrinsic call.
    pub(crate) fn try_emit_raytracing_call(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        _ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        if !is_raytracing_intrinsic(name) {
            return Ok(false);
        }
        if !self.options.allow_ray_query {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedRayTracing,
                &self.func.name,
                format!("raytracing intrinsic '{name}' requires VK_KHR_ray_query"),
            )
            .into_error());
        }

        if name == "air.get_null_intersection_function_table" {
            if let Some(res_id) = result {
                self.ptr_bases.insert(res_id, PtrBase::Null);
                self.ptr_info.insert(
                    res_id,
                    PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)),
                );
            }
            return Ok(true);
        }

        if name == "air.intersect" || name.starts_with("air.intersect.") {
            self.emit_air_intersect(name, result, args, out)?;
            return Ok(true);
        }

        if name.starts_with("air.allocate_intersection_query") {
            let rq_local = self.alloc_ray_query_local("iq");
            if let Some(res_id) = result {
                let flip_var = self.alloc_bool_local("iq_flip");
                let flip_ptr = self.add_pre_emit(naga::Expression::LocalVariable(flip_var));
                let c_false =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)));
                out.push(
                    naga::Statement::Store {
                        pointer: flip_ptr,
                        value: c_false,
                    },
                    naga::Span::UNDEFINED,
                );
                let base = PtrBase::RayQuery {
                    local: rq_local,
                    flip_var,
                };
                self.ptr_bases.insert(res_id, base);
                self.ptr_info.insert(
                    res_id,
                    PtrInfo::single(base, ByteOffset::Const(0)),
                );
            }
            return Ok(true);
        }

        if name.starts_with("air.deallocate_intersection_query") {
            return Ok(true);
        }

        if name.starts_with("air.reset_intersection_query") {
            let has_instancing = has_dot_tag(name, "instancing");
            let min_args = if has_instancing { 13 } else { 12 };
            if args.len() < min_args {
                return Err(AirError::Lower(format!(
                    "{name} requires at least {min_args} args, got {}",
                    args.len()
                )));
            }
            let (rq_local, flip_var) = self.resolve_ray_query_local(args[0], out)?;
            let origin = self.eval_value(args[1], out)?;
            let dir = self.eval_value(args[2], out)?;
            let tmin = self.eval_value(args[3], out)?;
            let tmax = self.eval_value(args[4], out)?;
            let accel_gv = self.resolve_accel_struct_global(args[5], out)?;

            let (cull_mask, base) = if has_instancing {
                let m_u32 = self.eval_flag_u32(args[6], out)?;
                (m_u32, 7usize)
            } else {
                (
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFF))),
                    6usize,
                )
            };

            let BuiltRayFlags {
                flags, flip_expr, ..
            } = self.build_ray_flags(
                args.get(base).copied(),
                args.get(base + 1).copied(),
                args.get(base + 3).copied(),
                args.get(base + 4).copied(),
                args.get(base + 5).copied(),
                args.last().copied(),
                out,
            )?;
            let flip_ptr = self.add_pre_emit(naga::Expression::LocalVariable(flip_var));
            out.push(
                naga::Statement::Store {
                    pointer: flip_ptr,
                    value: flip_expr,
                },
                naga::Span::UNDEFINED,
            );
            let desc = self.build_ray_desc(flags, cull_mask, tmin, tmax, origin, dir, out);
            self.emit_ray_query_initialize(rq_local, accel_gv, desc, out);
            return Ok(true);
        }

        if name.starts_with("air.next_intersection_query") {
            let (rq_local, _) = self.resolve_ray_query_local(
                *args
                    .first()
                    .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
                out,
            )?;
            let rq_ptr = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
            let res_expr = self.add_pre_emit(naga::Expression::RayQueryProceedResult);
            out.push(
                naga::Statement::RayQuery {
                    query: rq_ptr,
                    fun: naga::RayQueryFunction::Proceed { result: res_expr },
                },
                naga::Span::UNDEFINED,
            );
            if let Some(res_id) = result {
                self.bind_val(res_id, res_expr, out);
            }
            return Ok(true);
        }

        if name.starts_with("air.commit_triangle_intersection_intersection_query") {
            let (rq_local, _) = self.resolve_ray_query_local(
                *args
                    .first()
                    .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
                out,
            )?;
            let rq_ptr = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
            out.push(
                naga::Statement::RayQuery {
                    query: rq_ptr,
                    fun: naga::RayQueryFunction::ConfirmIntersection,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(true);
        }

        if name.starts_with("air.abort_intersection_query") {
            let (rq_local, _) = self.resolve_ray_query_local(
                *args
                    .first()
                    .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
                out,
            )?;
            let rq_ptr = self.add_pre_emit(naga::Expression::LocalVariable(rq_local));
            out.push(
                naga::Statement::RayQuery {
                    query: rq_ptr,
                    fun: naga::RayQueryFunction::Terminate,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(true);
        }

        // Committed & candidate query getters.
        let getter: Option<(bool, u32, bool)> =
            if name.starts_with("air.get_committed_intersection_type_intersection_query") {
                Some((true, RI_KIND, false))
            } else if name.starts_with("air.get_candidate_intersection_type_intersection_query") {
                Some((false, RI_KIND, false))
            } else if name.starts_with("air.get_committed_distance_intersection_query") {
                Some((true, RI_T, false))
            } else if name.starts_with("air.get_candidate_triangle_distance_intersection_query") {
                Some((false, RI_T, false))
            } else if name.starts_with("air.get_committed_primitive_id_intersection_query") {
                Some((true, RI_PRIMITIVE_INDEX, false))
            } else if name.starts_with("air.get_candidate_primitive_id_intersection_query") {
                Some((false, RI_PRIMITIVE_INDEX, false))
            } else if name.starts_with("air.get_committed_geometry_id_intersection_query") {
                Some((true, RI_GEOMETRY_INDEX, false))
            } else if name.starts_with("air.get_candidate_geometry_id_intersection_query") {
                Some((false, RI_GEOMETRY_INDEX, false))
            } else if name.starts_with("air.get_committed_instance_id_intersection_query") {
                Some((true, RI_INSTANCE_INDEX, false))
            } else if name.starts_with("air.get_candidate_instance_id_intersection_query") {
                Some((false, RI_INSTANCE_INDEX, false))
            } else if name.starts_with("air.get_committed_user_instance_id_intersection_query") {
                Some((true, RI_INSTANCE_CUSTOM_DATA, false))
            } else if name.starts_with("air.get_candidate_user_instance_id_intersection_query") {
                Some((false, RI_INSTANCE_CUSTOM_DATA, false))
            } else if name
                .starts_with("air.get_committed_triangle_barycentric_coord_intersection_query")
            {
                Some((true, RI_BARYCENTRICS, false))
            } else if name
                .starts_with("air.get_candidate_triangle_barycentric_coord_intersection_query")
            {
                Some((false, RI_BARYCENTRICS, false))
            } else if name
                .starts_with("air.is_committed_triangle_front_facing_intersection_query")
            {
                Some((true, RI_FRONT_FACE, true))
            } else if name
                .starts_with("air.is_candidate_triangle_front_facing_intersection_query")
            {
                Some((false, RI_FRONT_FACE, true))
            } else {
                None
            };

        if let Some((committed, member_idx, is_front_face)) = getter {
            let (rq_local, flip_var) = self.resolve_ray_query_local(
                *args
                    .first()
                    .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
                out,
            )?;
            let flip = if is_front_face {
                RayFlipState::Dynamic(flip_var)
            } else {
                RayFlipState::Static(false)
            };
            let val = self.emit_intersection_field_read(
                rq_local,
                committed,
                member_idx,
                flip,
                out,
            );
            if let Some(res_id) = result {
                self.bind_val(res_id, val, out);
            }
            return Ok(true);
        }

        Err(AirError::Unsupported(format!(
            "unsupported Metal raytracing intrinsic '{name}'"
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use air2_core::air_ir::{
        AirBasicBlock, AirConst, AirFunction, AirInst, AirMd, AirModule, AirType, AirValue,
        AirValueKind, CastOp,
    };

    use super::*;
    use crate::{lower_kernel, CompileOptions};

    const OP_CONSTANT: u16 = 43;
    const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;

    fn collect_u32_literals(
        exprs: &naga::Arena<naga::Expression>,
        root: naga::Handle<naga::Expression>,
        out: &mut BTreeSet<u32>,
        visited: &mut BTreeSet<naga::Handle<naga::Expression>>,
    ) {
        if !visited.insert(root) {
            return;
        }
        match &exprs[root] {
            naga::Expression::Literal(naga::Literal::U32(v)) => {
                out.insert(*v);
            }
            naga::Expression::Binary { left, right, .. } => {
                collect_u32_literals(exprs, *left, out, visited);
                collect_u32_literals(exprs, *right, out, visited);
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                collect_u32_literals(exprs, *condition, out, visited);
                collect_u32_literals(exprs, *accept, out, visited);
                collect_u32_literals(exprs, *reject, out, visited);
            }
            naga::Expression::Unary { expr, .. }
            | naga::Expression::As { expr, .. }
            | naga::Expression::Bitcast { expr, .. }
            | naga::Expression::AccessIndex { base: expr, .. }
            | naga::Expression::Load { pointer: expr } => {
                collect_u32_literals(exprs, *expr, out, visited);
            }
            naga::Expression::Compose { components, .. } => {
                for &c in components {
                    collect_u32_literals(exprs, c, out, visited);
                }
            }
            _ => {}
        }
    }

    fn find_ray_init_flags_expr(
        block: &naga::Block,
        exprs: &naga::Arena<naga::Expression>,
    ) -> Option<naga::Handle<naga::Expression>> {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::RayQuery {
                    fun: naga::RayQueryFunction::Initialize { descriptor, .. },
                    ..
                } => {
                    if let naga::Expression::Compose { components, .. } = &exprs[*descriptor] {
                        return components.first().copied();
                    }
                }
                naga::Statement::Block(b) => {
                    if let Some(f) = find_ray_init_flags_expr(b, exprs) {
                        return Some(f);
                    }
                }
                naga::Statement::If { accept, reject, .. } => {
                    if let Some(f) = find_ray_init_flags_expr(accept, exprs)
                        .or_else(|| find_ray_init_flags_expr(reject, exprs))
                    {
                        return Some(f);
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    if let Some(f) = find_ray_init_flags_expr(body, exprs)
                        .or_else(|| find_ray_init_flags_expr(continuing, exprs))
                    {
                        return Some(f);
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn block_has_confirm_intersection(block: &naga::Block) -> bool {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::RayQuery {
                    fun: naga::RayQueryFunction::ConfirmIntersection,
                    ..
                } => return true,
                naga::Statement::Block(b) => {
                    if block_has_confirm_intersection(b) {
                        return true;
                    }
                }
                naga::Statement::If { accept, reject, .. } => {
                    if block_has_confirm_intersection(accept)
                        || block_has_confirm_intersection(reject)
                    {
                        return true;
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    if block_has_confirm_intersection(body)
                        || block_has_confirm_intersection(continuing)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn expr_contains_dynamic_not_select(
        exprs: &naga::Arena<naga::Expression>,
        root: naga::Handle<naga::Expression>,
        visited: &mut BTreeSet<naga::Handle<naga::Expression>>,
    ) -> bool {
        if !visited.insert(root) {
            return false;
        }
        match &exprs[root] {
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let accept_inverts_reject = matches!(
                    &exprs[*accept],
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::LogicalNot,
                        expr,
                    } if *expr == *reject
                );
                let reject_inverts_accept = matches!(
                    &exprs[*reject],
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::LogicalNot,
                        expr,
                    } if *expr == *accept
                );
                if accept_inverts_reject || reject_inverts_accept {
                    return true;
                }
                expr_contains_dynamic_not_select(exprs, *condition, visited)
                    || expr_contains_dynamic_not_select(exprs, *accept, visited)
                    || expr_contains_dynamic_not_select(exprs, *reject, visited)
            }
            naga::Expression::Binary { left, right, .. } => {
                expr_contains_dynamic_not_select(exprs, *left, visited)
                    || expr_contains_dynamic_not_select(exprs, *right, visited)
            }
            naga::Expression::Unary { expr, .. }
            | naga::Expression::As { expr, .. }
            | naga::Expression::Bitcast { expr, .. }
            | naga::Expression::AccessIndex { base: expr, .. }
            | naga::Expression::Load { pointer: expr } => {
                expr_contains_dynamic_not_select(exprs, *expr, visited)
            }
            naga::Expression::Compose { components, .. } => components
                .iter()
                .any(|&c| expr_contains_dynamic_not_select(exprs, c, visited)),
            _ => false,
        }
    }

    fn block_stores_dynamic_front_face_flip(
        block: &naga::Block,
        exprs: &naga::Arena<naga::Expression>,
    ) -> bool {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::Store { value, .. } => {
                    let mut visited = BTreeSet::new();
                    if expr_contains_dynamic_not_select(exprs, *value, &mut visited) {
                        return true;
                    }
                }
                naga::Statement::Block(b) => {
                    if block_stores_dynamic_front_face_flip(b, exprs) {
                        return true;
                    }
                }
                naga::Statement::If { accept, reject, .. } => {
                    if block_stores_dynamic_front_face_flip(accept, exprs)
                        || block_stores_dynamic_front_face_flip(reject, exprs)
                    {
                        return true;
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    if block_stores_dynamic_front_face_flip(body, exprs)
                        || block_stores_dynamic_front_face_flip(continuing, exprs)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn assert_spirv_ray_init_flags_dynamic(words: &[u32], label: &str) {
        let mut const_ids = BTreeSet::new();
        let mut init_flags_id = None;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            assert!(wc > 0 && i + wc <= words.len(), "malformed SPIR-V word stream");
            if op == OP_CONSTANT && wc >= 3 {
                const_ids.insert(words[i + 2]);
            } else if op == OP_RAY_QUERY_INITIALIZE_KHR && wc >= 4 {
                init_flags_id = Some(words[i + 3]);
            }
            i += wc;
        }
        let flags_id = init_flags_id.expect("SPIR-V missing OpRayQueryInitializeKHR");
        assert!(
            !const_ids.contains(&flags_id),
            "OpRayQueryInitializeKHR RayFlags operand %{flags_id} must be runtime-computed, not a constant"
        );
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(mut stdin) = child.stdin.take() {
                stdin
                    .write_all(&bytes)
                    .expect("pipe SPIR-V bytes to spirv-val");
            }
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "spirv-val --target-env vulkan1.3 failed for {label}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    fn make_rt_base_module() -> (AirModule, [TypeId; 11]) {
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
        let ty_void = 0;
        let ty_i1 = 1;
        let ty_i8 = 2;
        let ty_i32 = 3;
        let ty_f32 = 4;
        let ty_v2f32 = 5;
        let ty_v3f32 = 6;
        let ty_ptr_i8 = 7;
        let ty_ptr_i32 = 8;
        let ty_accel = 9;
        let ty_hit_tuple = 10;
        m.types = vec![
            AirType::Void,
            AirType::Int(1),
            AirType::Int(8),
            AirType::Int(32),
            AirType::Float,
            AirType::Vector {
                elem: ty_f32,
                len: 2,
            },
            AirType::Vector {
                elem: ty_f32,
                len: 3,
            },
            AirType::Pointer {
                pointee: Some(ty_i8),
                addr_space: 0,
            },
            AirType::Pointer {
                pointee: Some(ty_i32),
                addr_space: 1,
            },
            AirType::Pointer {
                pointee: Some(ty_i8),
                addr_space: 1,
            },
            AirType::Struct {
                name: None,
                packed: false,
                fields: vec![
                    ty_i32, ty_f32, ty_i32, ty_i32, ty_ptr_i8, ty_i32, ty_i32, ty_v2f32, ty_i1,
                ],
            },
        ];
        (
            m,
            [
                ty_void,
                ty_i1,
                ty_i8,
                ty_i32,
                ty_f32,
                ty_v2f32,
                ty_v3f32,
                ty_ptr_i8,
                ty_ptr_i32,
                ty_accel,
                ty_hit_tuple,
            ],
        )
    }

    fn attach_rt_kernel_metadata(
        m: &mut AirModule,
        ty_kernel_fn: TypeId,
        ty_i32: TypeId,
        kernel_val: ValueId,
        c0: ValueId,
        c1: ValueId,
        c2: ValueId,
    ) {
        // Metadata slots:
        //   0: kernel fn value
        //   1: "air.instance_acceleration_structure"
        //   2: "air.buffer"
        //   3: "air.location_index"
        //   4: i32 0, 5: i32 1, 6: i32 2
        //   7: arg0 accel(slot 0), 8: arg1 buf(slot 1), 9: arg2 buf(slot 2)
        //  10: arg list [7, 8, 9]
        //  11: kernel tuple [0, None, 10]
        m.metadata = vec![
            AirMd::Value {
                ty: ty_kernel_fn,
                val: kernel_val,
            },
            AirMd::String("air.instance_acceleration_structure".to_string()),
            AirMd::String("air.buffer".to_string()),
            AirMd::String("air.location_index".to_string()),
            AirMd::Value {
                ty: ty_i32,
                val: c0,
            },
            AirMd::Value {
                ty: ty_i32,
                val: c1,
            },
            AirMd::Value {
                ty: ty_i32,
                val: c2,
            },
            AirMd::Node(vec![Some(4), Some(1), Some(3), Some(4)]),
            AirMd::Node(vec![Some(5), Some(2), Some(3), Some(5)]),
            AirMd::Node(vec![Some(6), Some(2), Some(3), Some(6)]),
            AirMd::Node(vec![Some(7), Some(8), Some(9)]),
            AirMd::Node(vec![Some(0), None, Some(10)]),
        ];
        m.named_metadata.insert("air.kernel".to_string(), vec![11]);
    }

    #[test]
    fn dynamic_ray_flags_preserved_in_intersect_naga_and_spirv() {
        let (mut m, tys) = make_rt_base_module();
        let [ty_void, ty_i1, _ty_i8, ty_i32, ty_f32, _ty_v2f32, ty_v3f32, _ty_ptr_i8, ty_ptr_i32, ty_accel, ty_hit_tuple] =
            tys;
        let ty_kernel_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_void,
            params: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            vararg: false,
        });
        let ty_intersect_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_hit_tuple,
            params: vec![
                ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i32, ty_i32, ty_i32,
                ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
            ],
            vararg: false,
        });

        // Module values:
        //  0: kernel fn
        //  1: @air.intersect.instancing.triangle_data
        //  2..=7: i32 constants 0..=5
        //  8: v3f32 zero, 9: f32 0.0, 10: f32 100.0, 11: i32 0xFF
        m.module_values = vec![
            AirValue {
                ty: ty_kernel_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_intersect_fn,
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
                ty: ty_v3f32,
                kind: AirValueKind::Const(AirConst::Null),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(0.0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(100.0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0xFF)),
            },
        ];

        let base = m.module_values.len();
        let (a_accel, a_params, a_out) = (base, base + 1, base + 2);
        let mut local_values = vec![
            AirValue {
                ty: ty_accel,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(2),
            },
        ];
        let mut insts = Vec::new();
        // Load 6 runtime flag operands from params[0..6].
        let mut flag_vals = [0usize; 6];
        for (idx, slot) in flag_vals.iter_mut().enumerate() {
            let p_id = base + local_values.len();
            local_values.push(AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Inst,
            });
            insts.push(AirInst::Gep {
                result: p_id,
                ty: ty_ptr_i32,
                source_elem_ty: Some(ty_i32),
                base: a_params,
                indices: vec![2 + idx],
            });
            let v_id = base + local_values.len();
            local_values.push(AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            });
            insts.push(AirInst::Load {
                result: v_id,
                ty: ty_i32,
                ptr: p_id,
                align: 4,
            });
            *slot = v_id;
        }
        let v_hit = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_hit_tuple,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Call {
            result: Some(v_hit),
            ty: ty_hit_tuple,
            callee: 1,
            args: vec![
                8,
                8,
                9,
                10,
                a_accel,
                11,
                2,
                2,
                2,
                flag_vals[0], // runtime winding
                flag_vals[1], // runtime cull_mode
                2,
                flag_vals[2], // runtime opacity_cull
                flag_vals[3], // runtime force_opacity
                flag_vals[4], // runtime geom_type
                flag_vals[5], // runtime accept_any (i32)
            ],
        });
        let v_ff = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i1,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::ExtractValue {
            result: v_ff,
            ty: ty_i1,
            agg: v_hit,
            indices: vec![8],
        });
        let v_ff_u32 = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Cast {
            result: v_ff_u32,
            ty: ty_i32,
            op: CastOp::ZExt,
            operand: v_ff,
        });
        insts.push(AirInst::Store {
            ptr: a_out,
            val: v_ff_u32,
            align: 4,
        });
        insts.push(AirInst::Ret { val: None });

        m.functions.push(AirFunction {
            name: "rt_dynamic_flags".to_string(),
            value_id: 0,
            func_ty: ty_kernel_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
            strtab_range: None,
        });
        m.functions.push(AirFunction {
            name: "air.intersect.instancing.triangle_data".to_string(),
            value_id: 1,
            func_ty: ty_intersect_fn,
            ret_ty: ty_hit_tuple,
            param_tys: vec![
                ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i32, ty_i32, ty_i32,
                ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
            ],
            is_proto: true,
            section: String::new(),
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
            strtab_range: None,
        });
        attach_rt_kernel_metadata(&mut m, ty_kernel_fn, ty_i32, 0, 2, 3, 4);

        let lowered = lower_kernel(
            &m,
            "rt_dynamic_flags",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("dynamic ray flags kernel should lower and validate cleanly in Naga");
        assert!(lowered.uses_ray_query);

        let ep = &lowered.module.entry_points[0].function;
        let flags_expr = find_ray_init_flags_expr(&ep.body, &ep.expressions)
            .expect("RayQuery::Initialize descriptor missing");
        assert!(
            !matches!(
                ep.expressions[flags_expr],
                naga::Expression::Literal(naga::Literal::U32(_))
            ),
            "runtime ray flags must not collapse to a constant literal"
        );
        let mut lits = BTreeSet::new();
        let mut visited = BTreeSet::new();
        collect_u32_literals(&ep.expressions, flags_expr, &mut lits, &mut visited);
        for required_flag in [
            RF_FORCE_OPAQUE,
            RF_FORCE_NO_OPAQUE,
            RF_TERMINATE_ON_FIRST_HIT,
            RF_CULL_BACK_FACING,
            RF_CULL_FRONT_FACING,
            RF_CULL_OPAQUE,
            RF_CULL_NO_OPAQUE,
            RF_SKIP_TRIANGLES,
            RF_SKIP_AABBS,
        ] {
            assert!(
                lits.contains(&required_flag),
                "lowered RayDesc.flags missing bit 0x{required_flag:x}; found {lits:?}"
            );
        }
        assert!(
            block_has_confirm_intersection(&ep.body),
            "dynamic force_opacity must keep ConfirmIntersection traversal check"
        );
        assert!(
            block_stores_dynamic_front_face_flip(&ep.body, &ep.expressions),
            "dynamic winding must conditionally invert triangle_front_facing via Select(!ff, ff)"
        );

        let spv_words = crate::to_spirv(&lowered).expect("SPIR-V 1.4 emit must succeed");
        assert_spirv_ray_init_flags_dynamic(&spv_words, "rt_dynamic_flags");
    }

    #[test]
    fn mixed_static_and_dynamic_ray_flags_in_intersection_query() {
        let (mut m, tys) = make_rt_base_module();
        let [ty_void, ty_i1, ty_i8, ty_i32, ty_f32, _ty_v2f32, ty_v3f32, ty_ptr_i8, ty_ptr_i32, ty_accel, _ty_hit_tuple] =
            tys;
        let ty_kernel_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_void,
            params: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            vararg: false,
        });
        let ty_alloc_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_ptr_i8,
            params: Vec::new(),
            vararg: false,
        });
        let ty_reset_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_void,
            params: vec![
                ty_ptr_i8, ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i8, ty_i32,
                ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
            ],
            vararg: false,
        });
        let ty_query_bool_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_i1,
            params: vec![ty_ptr_i8],
            vararg: false,
        });

        // Module values:
        //  0: kernel fn
        //  1: air.allocate_intersection_query
        //  2: air.reset_intersection_query.instancing
        //  3: air.next_intersection_query
        //  4: air.is_committed_triangle_front_facing_intersection_query
        //  5: i32 0, 6: i32 1, 7: i32 2, 8: i32 3
        //  9: v3f32 zero, 10: f32 0.0, 11: f32 100.0, 12: i32 0xFF
        m.module_values = vec![
            AirValue {
                ty: ty_kernel_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_alloc_fn,
                kind: AirValueKind::Function(1),
            },
            AirValue {
                ty: ty_reset_fn,
                kind: AirValueKind::Function(2),
            },
            AirValue {
                ty: ty_query_bool_fn,
                kind: AirValueKind::Function(3),
            },
            AirValue {
                ty: ty_query_bool_fn,
                kind: AirValueKind::Function(4),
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
                ty: ty_v3f32,
                kind: AirValueKind::Const(AirConst::Null),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(0.0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(100.0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0xFF)),
            },
        ];

        let base = m.module_values.len();
        let (a_accel, a_params, a_out) = (base, base + 1, base + 2);
        let mut local_values = vec![
            AirValue {
                ty: ty_accel,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(2),
            },
        ];
        let mut insts = Vec::new();
        let mut dyn_u32 = [0usize; 4];
        for (idx, slot) in dyn_u32.iter_mut().enumerate() {
            let p_id = base + local_values.len();
            local_values.push(AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Inst,
            });
            insts.push(AirInst::Gep {
                result: p_id,
                ty: ty_ptr_i32,
                source_elem_ty: Some(ty_i32),
                base: a_params,
                indices: vec![5 + idx],
            });
            let v_id = base + local_values.len();
            local_values.push(AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            });
            insts.push(AirInst::Load {
                result: v_id,
                ty: ty_i32,
                ptr: p_id,
                align: 4,
            });
            *slot = v_id;
        }
        // Narrow winding operand to i8 to exercise sub-32-bit flag handling.
        let v_wind_i8 = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i8,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Cast {
            result: v_wind_i8,
            ty: ty_i8,
            op: CastOp::Trunc,
            operand: dyn_u32[0],
        });

        let v_q = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_ptr_i8,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Call {
            result: Some(v_q),
            ty: ty_ptr_i8,
            callee: 1,
            args: Vec::new(),
        });
        // Static geom_type = 1 (RF_SKIP_AABBS) + static force_opacity = 0,
        // combined with runtime winding (i8), cull_mode, opacity_cull, and accept_any (i32).
        insts.push(AirInst::Call {
            result: None,
            ty: ty_void,
            callee: 2,
            args: vec![
                v_q,
                9,
                9,
                10,
                11,
                a_accel,
                12,
                v_wind_i8,  // dynamic i8 winding
                dyn_u32[1], // dynamic cull_mode
                5,
                dyn_u32[2], // dynamic opacity_cull
                5,          // static force_opacity = none
                6,          // static geom_type = 1 (RF_SKIP_AABBS = 0x200)
                dyn_u32[3], // dynamic accept_any (i32)
            ],
        });
        let v_next = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i1,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Call {
            result: Some(v_next),
            ty: ty_i1,
            callee: 3,
            args: vec![v_q],
        });
        let v_ff = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i1,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Call {
            result: Some(v_ff),
            ty: ty_i1,
            callee: 4,
            args: vec![v_q],
        });
        let v_ff_u32 = base + local_values.len();
        local_values.push(AirValue {
            ty: ty_i32,
            kind: AirValueKind::Inst,
        });
        insts.push(AirInst::Cast {
            result: v_ff_u32,
            ty: ty_i32,
            op: CastOp::ZExt,
            operand: v_ff,
        });
        insts.push(AirInst::Store {
            ptr: a_out,
            val: v_ff_u32,
            align: 4,
        });
        insts.push(AirInst::Ret { val: None });

        m.functions.push(AirFunction {
            name: "rt_query_mixed_flags".to_string(),
            value_id: 0,
            func_ty: ty_kernel_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
            strtab_range: None,
        });
        for (fid, (name, fty, rty, ptys)) in [
            ("air.allocate_intersection_query", ty_alloc_fn, ty_ptr_i8, vec![]),
            (
                "air.reset_intersection_query.instancing",
                ty_reset_fn,
                ty_void,
                vec![
                    ty_ptr_i8, ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i8, ty_i32,
                    ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
                ],
            ),
            (
                "air.next_intersection_query",
                ty_query_bool_fn,
                ty_i1,
                vec![ty_ptr_i8],
            ),
            (
                "air.is_committed_triangle_front_facing_intersection_query",
                ty_query_bool_fn,
                ty_i1,
                vec![ty_ptr_i8],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            m.functions.push(AirFunction {
                name: name.to_string(),
                value_id: fid + 1,
                func_ty: fty,
                ret_ty: rty,
                param_tys: ptys,
                is_proto: true,
                section: String::new(),
                arg_value_base: base,
                local_values: Vec::new(),
                blocks: Vec::new(),
                strtab_range: None,
            });
        }
        attach_rt_kernel_metadata(&mut m, ty_kernel_fn, ty_i32, 0, 5, 6, 7);

        let lowered = lower_kernel(
            &m,
            "rt_query_mixed_flags",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("mixed static + dynamic ray query flags should lower and validate cleanly");
        assert!(lowered.uses_ray_query);

        let ep = &lowered.module.entry_points[0].function;
        let flags_expr = find_ray_init_flags_expr(&ep.body, &ep.expressions)
            .expect("RayQuery::Initialize descriptor missing");
        let mut lits = BTreeSet::new();
        let mut visited = BTreeSet::new();
        collect_u32_literals(&ep.expressions, flags_expr, &mut lits, &mut visited);
        for required_flag in [
            RF_SKIP_AABBS,
            RF_CULL_FRONT_FACING,
            RF_CULL_BACK_FACING,
            RF_CULL_OPAQUE,
            RF_CULL_NO_OPAQUE,
            RF_TERMINATE_ON_FIRST_HIT,
        ] {
            assert!(
                lits.contains(&required_flag),
                "mixed RayDesc.flags missing bit 0x{required_flag:x}; found {lits:?}"
            );
        }
        assert!(
            block_stores_dynamic_front_face_flip(&ep.body, &ep.expressions),
            "intersection_query dynamic winding must conditionally invert front_face via Select(!ff, ff)"
        );

        let spv_words = crate::to_spirv(&lowered).expect("SPIR-V 1.4 emit must succeed");
        assert_spirv_ray_init_flags_dynamic(&spv_words, "rt_query_mixed_flags");

        // Also validate unoptimized lowering so un-promoted iq_flip bool LocalVariable
        // emission is validated directly against Vulkan 1.3 / SPIR-V 1.4.
        let unopt = lower_kernel(
            &m,
            "rt_query_mixed_flags",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                opt_passes: Some(crate::OptPasses::none()),
                ..Default::default()
            },
        )
        .expect("unoptimized mixed ray query flags should validate in Naga");
        assert!(unopt.module.entry_points[0]
            .function
            .local_variables
            .iter()
            .any(|(_, lv)| lv.name.as_deref().is_some_and(|n| n.starts_with("iq_flip_"))));
        let unopt_spv = crate::to_spirv(&unopt).expect("unoptimized SPIR-V 1.4 emit must succeed");
        assert_spirv_ray_init_flags_dynamic(&unopt_spv, "rt_query_mixed_flags_unopt");
    }

    #[test]
    fn dynamic_winding_with_static_cull_mode_swaps_front_and_back_culling() {
        let (mut m, tys) = make_rt_base_module();
        let [ty_void, _ty_i1, _ty_i8, ty_i32, ty_f32, _ty_v2f32, ty_v3f32, _ty_ptr_i8, ty_ptr_i32, ty_accel, ty_hit_tuple] =
            tys;
        let ty_kernel_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_void,
            params: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            vararg: false,
        });
        let ty_intersect_fn = m.types.len();
        m.types.push(AirType::Function {
            ret: ty_hit_tuple,
            params: vec![
                ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i32, ty_i32, ty_i32,
                ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
            ],
            vararg: false,
        });

        m.module_values = vec![
            AirValue {
                ty: ty_kernel_fn,
                kind: AirValueKind::Function(0),
            },
            AirValue {
                ty: ty_intersect_fn,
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
                kind: AirValueKind::Const(AirConst::Int(2)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(3)),
            },
            AirValue {
                ty: ty_v3f32,
                kind: AirValueKind::Const(AirConst::Null),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(0.0)),
            },
            AirValue {
                ty: ty_f32,
                kind: AirValueKind::Const(AirConst::Float32(100.0)),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Const(AirConst::Int(0xFF)),
            },
        ];

        let base = m.module_values.len();
        let (a_accel, a_params, a_out) = (base, base + 1, base + 2);
        let v_wind = base + 3;
        let v_hit = base + 4;
        let v_kind = base + 5;
        let local_values = vec![
            AirValue {
                ty: ty_accel,
                kind: AirValueKind::Arg(0),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(1),
            },
            AirValue {
                ty: ty_ptr_i32,
                kind: AirValueKind::Arg(2),
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
            AirValue {
                ty: ty_hit_tuple,
                kind: AirValueKind::Inst,
            },
            AirValue {
                ty: ty_i32,
                kind: AirValueKind::Inst,
            },
        ];
        let insts = vec![
            AirInst::Load {
                result: v_wind,
                ty: ty_i32,
                ptr: a_params,
                align: 4,
            },
            AirInst::Call {
                result: Some(v_hit),
                ty: ty_hit_tuple,
                callee: 1,
                args: vec![
                    6, 6, 7, 8, a_accel, 9, 2, 2, 2, v_wind, // dynamic winding
                    3,      // static cull_mode = 1 (front)
                    2, 2,   // opacity_cull = none
                    3,      // static force_opacity = 1 (RF_FORCE_OPAQUE)
                    5,      // static geom_type = 3 (all)
                    2,      // static accept_any = 0
                ],
            },
            AirInst::ExtractValue {
                result: v_kind,
                ty: ty_i32,
                agg: v_hit,
                indices: vec![0],
            },
            AirInst::Store {
                ptr: a_out,
                val: v_kind,
                align: 4,
            },
            AirInst::Ret { val: None },
        ];
        m.functions.push(AirFunction {
            name: "rt_dyn_winding_static_cull".to_string(),
            value_id: 0,
            func_ty: ty_kernel_fn,
            ret_ty: ty_void,
            param_tys: vec![ty_accel, ty_ptr_i32, ty_ptr_i32],
            is_proto: false,
            section: String::new(),
            arg_value_base: base,
            local_values,
            blocks: vec![AirBasicBlock { insts }],
            strtab_range: None,
        });
        m.functions.push(AirFunction {
            name: "air.intersect.instancing.triangle_data".to_string(),
            value_id: 1,
            func_ty: ty_intersect_fn,
            ret_ty: ty_hit_tuple,
            param_tys: vec![
                ty_v3f32, ty_v3f32, ty_f32, ty_f32, ty_accel, ty_i32, ty_i32, ty_i32, ty_i32,
                ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
            ],
            is_proto: true,
            section: String::new(),
            arg_value_base: base,
            local_values: Vec::new(),
            blocks: Vec::new(),
            strtab_range: None,
        });
        attach_rt_kernel_metadata(&mut m, ty_kernel_fn, ty_i32, 0, 2, 3, 4);

        let lowered = lower_kernel(
            &m,
            "rt_dyn_winding_static_cull",
            &CompileOptions {
                workgroup_size: [1, 1, 1],
                ..Default::default()
            },
        )
        .expect("dynamic winding + static cull_mode should lower cleanly");

        let ep = &lowered.module.entry_points[0].function;
        let flags_expr = find_ray_init_flags_expr(&ep.body, &ep.expressions)
            .expect("RayQuery::Initialize descriptor missing");
        let mut lits = BTreeSet::new();
        let mut visited = BTreeSet::new();
        collect_u32_literals(&ep.expressions, flags_expr, &mut lits, &mut visited);
        assert!(lits.contains(&RF_FORCE_OPAQUE));
        assert!(lits.contains(&RF_CULL_FRONT_FACING));
        assert!(lits.contains(&RF_CULL_BACK_FACING));
        assert!(
            !block_has_confirm_intersection(&ep.body),
            "static force_opacity=1 should still elide ConfirmIntersection"
        );

        let spv_words = crate::to_spirv(&lowered).expect("SPIR-V 1.4 emit must succeed");
        assert_spirv_ray_init_flags_dynamic(&spv_words, "rt_dyn_winding_static_cull");
    }
}
