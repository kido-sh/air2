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
    pub flip_front_face: bool,
}

/// Returns true if an AIR intrinsic callee name belongs to `metal::raytracing`.
pub(crate) fn is_raytracing_intrinsic(name: &str) -> bool {
    name == "air.intersect"
        || name.starts_with("air.intersect.")
        || name == "air.get_null_intersection_function_table"
        || name.starts_with("air.allocate_intersection_query")
        || name.starts_with("air.deallocate_intersection_query")
        || name.starts_with("air.reset_intersection_query")
        || name.starts_with("air.next_intersection_query")
        || name.starts_with("air.commit_triangle_intersection_intersection_query")
        || name.starts_with("air.abort_intersection_query")
        || name.contains("_intersection_query.")
        || name.ends_with("_intersection_query")
}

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
    ) -> Result<(naga::Handle<naga::LocalVariable>, bool), AirError> {
        let p = self.eval_ptr(val_id, out)?;
        match p.base {
            PtrBase::RayQuery {
                local,
                flip_front_face,
            } => Ok((local, flip_front_face)),
            _ => Err(AirError::Lower(
                "intersection_query method called on non-query pointer".to_string(),
            )),
        }
    }

    fn coerce_to_u32(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let ty = self
            .air
            .resolve_value(self.func, val_id)
            .ok()
            .and_then(|v| self.air.get_type(v.ty).ok())
            .cloned();
        match ty {
            Some(AirType::Int(32)) => Ok(expr),
            _ => Ok(self.emit_expr(
                out,
                naga::Expression::As {
                    expr,
                    target: naga::Scalar::U32,
                },
            )),
        }
    }

    /// Translate Metal intersector / intersection_params enum arguments into a SPIR-V
    /// `RayFlags` bitmask (`u32`) plus `flip_front_face` flag (true when CCW winding).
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
    ) -> Result<(naga::Handle<naga::Expression>, bool, bool), AirError> {
        let winding = winding_val.and_then(|v| self.const_int_arg(v)).unwrap_or(0);
        let flip_front_face = winding == 1;
        let cull_mode = cull_mode_val.and_then(|v| self.const_int_arg(v)).unwrap_or(0);
        let opacity_cull = opacity_cull_val
            .and_then(|v| self.const_int_arg(v))
            .unwrap_or(0);
        let force_opacity = force_opacity_val
            .and_then(|v| self.const_int_arg(v))
            .unwrap_or(0);
        let geom_type = geom_type_val.and_then(|v| self.const_int_arg(v)).unwrap_or(3);
        let accept_any_const = accept_any_val.and_then(|v| self.const_int_arg(v));

        let mut static_flags = 0u32;
        // Metal winding::clockwise (0) matches Vulkan default front-facing winding.
        // Under winding::counterclockwise (1), front and back culling swap roles.
        match (cull_mode, flip_front_face) {
            (1, false) | (2, true) => static_flags |= RF_CULL_FRONT_FACING,
            (2, false) | (1, true) => static_flags |= RF_CULL_BACK_FACING,
            _ => {}
        }
        match opacity_cull {
            1 => static_flags |= RF_CULL_OPAQUE,
            2 => static_flags |= RF_CULL_NO_OPAQUE,
            _ => {}
        }
        match force_opacity {
            1 => static_flags |= RF_FORCE_OPAQUE,
            2 => static_flags |= RF_FORCE_NO_OPAQUE,
            _ => {}
        }
        match geom_type {
            1 => static_flags |= RF_SKIP_AABBS,
            2 => static_flags |= RF_SKIP_TRIANGLES,
            _ => {}
        }
        let is_forced_opaque = force_opacity == 1;

        let mut flags_expr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
            static_flags,
        )));

        match accept_any_const {
            Some(v) => {
                if v != 0 {
                    flags_expr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        static_flags | RF_TERMINATE_ON_FIRST_HIT,
                    )));
                }
            }
            None => {
                if let Some(vid) = accept_any_val {
                    let cond = self.eval_value(vid, out)?;
                    let bit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        RF_TERMINATE_ON_FIRST_HIT,
                    )));
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let dyn_bit = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: bit,
                            reject: zero,
                        },
                    );
                    flags_expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: flags_expr,
                            right: dyn_bit,
                        },
                    );
                }
            }
        }

        Ok((flags_expr, flip_front_face, is_forced_opaque))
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
            let m = self.eval_value(args[5], out)?;
            let m_u32 = self.coerce_to_u32(m, args[5], out)?;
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

        let (flags, flip_front_face, is_forced_opaque) = self.build_ray_flags(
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
        flip_bool: bool,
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
        if flip_bool {
            self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: field,
                },
            )
        } else {
            field
        }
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

        let (member_idx, flip_bool) = match field_idx {
            0 => (RI_KIND, false),
            1 => (RI_T, false),
            2 => (RI_PRIMITIVE_INDEX, false),
            3 => (RI_GEOMETRY_INDEX, false),
            4 => {
                // primitive_data pointer: not supported without IFT, bind null pointer.
                self.ptr_bases.insert(result, PtrBase::Null);
                self.ptr_info.insert(
                    result,
                    PtrInfo {
                        base: PtrBase::Null,
                        offset: ByteOffset::Const(0),
                    },
                );
                return Ok(true);
            }
            5 if info.has_instancing => (RI_INSTANCE_INDEX, false),
            6 if info.has_instancing => (RI_INSTANCE_CUSTOM_DATA, false),
            idx if info.has_triangle_data && idx == tri_base => (RI_BARYCENTRICS, false),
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
        if flip_bool {
            val = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: val,
                },
            );
        }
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

        if name == "air.get_null_intersection_function_table" {
            if let Some(res_id) = result {
                self.ptr_bases.insert(res_id, PtrBase::Null);
                self.ptr_info.insert(
                    res_id,
                    PtrInfo {
                        base: PtrBase::Null,
                        offset: ByteOffset::Const(0),
                    },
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
                let base = PtrBase::RayQuery {
                    local: rq_local,
                    flip_front_face: false,
                };
                self.ptr_bases.insert(res_id, base);
                self.ptr_info.insert(
                    res_id,
                    PtrInfo {
                        base,
                        offset: ByteOffset::Const(0),
                    },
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
            let (rq_local, _) = self.resolve_ray_query_local(args[0], out)?;
            let origin = self.eval_value(args[1], out)?;
            let dir = self.eval_value(args[2], out)?;
            let tmin = self.eval_value(args[3], out)?;
            let tmax = self.eval_value(args[4], out)?;
            let accel_gv = self.resolve_accel_struct_global(args[5], out)?;

            let (cull_mask, base) = if has_instancing {
                let m = self.eval_value(args[6], out)?;
                let m_u32 = self.coerce_to_u32(m, args[6], out)?;
                (m_u32, 7usize)
            } else {
                (
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFF))),
                    6usize,
                )
            };

            let (flags, flip_front_face, _) = self.build_ray_flags(
                args.get(base).copied(),
                args.get(base + 1).copied(),
                args.get(base + 3).copied(),
                args.get(base + 4).copied(),
                args.get(base + 5).copied(),
                args.last().copied(),
                out,
            )?;
            // Record updated winding polarity on the query pointer slot.
            let updated = PtrBase::RayQuery {
                local: rq_local,
                flip_front_face,
            };
            self.ptr_bases.insert(args[0], updated);
            self.ptr_info.insert(
                args[0],
                PtrInfo {
                    base: updated,
                    offset: ByteOffset::Const(0),
                },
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
            let (rq_local, flip_front_face) = self.resolve_ray_query_local(
                *args
                    .first()
                    .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
                out,
            )?;
            let val = self.emit_intersection_field_read(
                rq_local,
                committed,
                member_idx,
                is_front_face && flip_front_face,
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
