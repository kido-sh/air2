// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Entry-point builtin adapters and core AIR instruction, arithmetic, comparison, and cast lowering.

use air2_core::air_ir::{
    AirBuiltin, AirInst, AirType, BinOp, CastOp, CmpPred, TypeId, UnOp, ValueId,
};
use air2_core::error::AirError;
use air2_core::refusal::{Air2Refusal, RefusalReason};
use air2_core::graphics_ir::ShaderArgKind;

use super::{
    add_type, to_vec_size, ByteOffset, LowerCtx, PtrBase, F32_ABS_MASK, F32_EXP_MASK, U16_MASK,
};

type PackedBitcastWords = (u32, Vec<naga::Handle<naga::Expression>>);

impl<'a> LowerCtx<'a> {
    pub(super) fn reconstruct_local_id_from_index(
        &mut self,
        local_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wx_u = self.options.workgroup_size[0];
        let wy_u = self.options.workgroup_size[1];
        let wxy_u = wx_u.saturating_mul(wy_u);
        let wx = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wx_u)));
        let wy = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wy_u)));
        let wxy = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wxy_u)));
        let lx = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Modulo,
                left: local_idx,
                right: wx,
            },
        );
        let div_x = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Divide,
                left: local_idx,
                right: wx,
            },
        );
        let ly = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Modulo,
                left: div_x,
                right: wy,
            },
        );
        let lz = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Divide,
                left: local_idx,
                right: wxy,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: self.ty_vec3_u32,
                components: vec![lx, ly, lz],
            },
        )
    }

    pub(super) fn emit_wg_group_count(
        &mut self,
        wg: naga::Handle<naga::Expression>,
        round_bias: u32,
        shift: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wx = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 0,
            },
        );
        let wy = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 1,
            },
        );
        let wz = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: wg,
                index: 2,
            },
        );
        let wxy = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: wx,
                right: wy,
            },
        );
        let total = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: wxy,
                right: wz,
            },
        );
        let bias = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(round_bias)));
        let numer = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: total,
                right: bias,
            },
        );
        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: numer,
                right: sh,
            },
        )
    }

    pub(super) fn emit_entry_arg_adapters(&mut self, out: &mut naga::Block) -> Result<(), AirError> {
        let pending_colors = std::mem::take(&mut self.pending_color_inputs);
        if !pending_colors.is_empty() {
            let zero_i32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
            let coord = if self.options.allow_non_wgsl_builtins {
                let ty_vec2_i32 = add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size: naga::VectorSize::Bi,
                        scalar: naga::Scalar::I32,
                    },
                    None,
                );
                self.add_pre_emit(naga::Expression::ZeroValue(ty_vec2_i32))
            } else {
                let frag_pos = self
                    .ensure_graphics_builtin_arg(AirBuiltin::Position)?
                    .ok_or_else(|| {
                        AirError::Lower(
                            "fragment position builtin unavailable for color input".to_string(),
                        )
                    })?;
                let pos_xy = self.emit_expr(
                    out,
                    naga::Expression::Swizzle {
                        size: naga::VectorSize::Bi,
                        vector: frag_pos,
                        pattern: [
                            naga::SwizzleComponent::X,
                            naga::SwizzleComponent::Y,
                            naga::SwizzleComponent::Z,
                            naga::SwizzleComponent::W,
                        ],
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: pos_xy,
                        target: naga::Scalar::I32,
                    },
                )
            };
            for pci in pending_colors {
                let img = self.add_pre_emit(naga::Expression::GlobalVariable(pci.global));
                let loaded = self.emit_expr(
                    out,
                    naga::Expression::ImageLoad {
                        image: img,
                        coordinate: coord,
                        array_index: None,
                        sample: None,
                        level: Some(zero_i32),
                    },
                );
                let mut val = match self.air.get_type(pci.param_ty)? {
                    AirType::Vector { len: 4, .. } => loaded,
                    AirType::Vector { len: 3, .. } => self.emit_expr(
                        out,
                        naga::Expression::Swizzle {
                            size: naga::VectorSize::Tri,
                            vector: loaded,
                            pattern: [
                                naga::SwizzleComponent::X,
                                naga::SwizzleComponent::Y,
                                naga::SwizzleComponent::Z,
                                naga::SwizzleComponent::W,
                            ],
                        },
                    ),
                    AirType::Vector { len: 2, .. } => self.emit_expr(
                        out,
                        naga::Expression::Swizzle {
                            size: naga::VectorSize::Bi,
                            vector: loaded,
                            pattern: [
                                naga::SwizzleComponent::X,
                                naga::SwizzleComponent::Y,
                                naga::SwizzleComponent::Z,
                                naga::SwizzleComponent::W,
                            ],
                        },
                    ),
                    _ => self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: loaded,
                            index: 0,
                        },
                    ),
                };
                if pci.is_signed {
                    val = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
                } else {
                    val = self.adapt_f32_to_air_float(val, pci.param_ty, out);
                }
                self.arg_values.insert(pci.arg_val_id, val);
                self.scope_stack[0].insert(pci.arg_val_id, val);
            }
        }
        let args_meta = self.entry_meta.args.clone();
        for (i, arg_kind) in args_meta.iter().enumerate() {
            let arg_val_id = self.func.arg_value_base + i;
            if self.bool_stage_in_args.contains(&arg_val_id) {
                if let Some(&raw_expr) = self.arg_values.get(&arg_val_id) {
                    let param_ty = self.func.param_tys[i];
                    let zero = self.splat_u32_like(param_ty, 0, out)?;
                    let b_expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: raw_expr,
                            right: zero,
                        },
                    );
                    self.arg_values.insert(arg_val_id, b_expr);
                    self.scope_stack[0].insert(arg_val_id, b_expr);
                }
                continue;
            }
            if self.half_stage_in_args.contains(&arg_val_id) {
                if let Some(&raw_expr) = self.arg_values.get(&arg_val_id) {
                    let param_ty = self.func.param_tys[i];
                    let h_expr = self.adapt_f32_to_air_float(raw_expr, param_ty, out);
                    self.arg_values.insert(arg_val_id, h_expr);
                    self.scope_stack[0].insert(arg_val_id, h_expr);
                }
                continue;
            }
            if self.signed_stage_in_args.contains(&arg_val_id) {
                if let Some(&raw_expr) = self.arg_values.get(&arg_val_id) {
                    let u_expr = self.bitcast_kind(raw_expr, naga::ScalarKind::Uint, out);
                    self.arg_values.insert(arg_val_id, u_expr);
                    self.scope_stack[0].insert(arg_val_id, u_expr);
                }
                continue;
            }
            let ShaderArgKind::Builtin(builtin) = arg_kind else {
                continue;
            };
            let param_ty = self.func.param_tys[i];
            let Some(&raw_expr) = self.arg_values.get(&arg_val_id) else {
                continue;
            };

            let mut expr = raw_expr;
            let virtual_sg = self.uses_virtual_simdgroup_builtins();
            match builtin {
                AirBuiltin::LocalInvocationId if self.flatten_workgroup_1d => {
                    expr = self.reconstruct_local_id_from_index(raw_expr, out);
                }
                AirBuiltin::GlobalInvocationId if self.flatten_workgroup_1d => {
                    let local_id = self.reconstruct_local_id_from_index(raw_expr, out);
                    let group_id = self.ensure_naga_builtin_arg(AirBuiltin::WorkgroupId)?;
                    let wg = self.get_or_add_builtin(AirBuiltin::WorkgroupSize, param_ty)?;
                    let base = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: group_id,
                            right: wg,
                        },
                    );
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: base,
                            right: local_id,
                        },
                    );
                }
                AirBuiltin::GridSize => {
                    if self.options.grid_size.is_none() {
                        let wg = self.get_or_add_builtin(AirBuiltin::WorkgroupSize, param_ty)?;
                        expr = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Multiply,
                                left: raw_expr,
                                right: wg,
                            },
                        );
                    }
                }
                AirBuiltin::QuadgroupLocalInvocationId => {
                    let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: raw_expr,
                            right: c3,
                        },
                    );
                }
                AirBuiltin::QuadgroupId => {
                    let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: raw_expr,
                            right: c2,
                        },
                    );
                }
                AirBuiltin::NumQuadgroups if self.options.local_size_spec_id_base != 0 => {
                    expr = self.emit_wg_group_count(raw_expr, 3, 2, out);
                }
                AirBuiltin::SubgroupLocalInvocationId if virtual_sg => {
                    let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: raw_expr,
                            right: c31,
                        },
                    );
                }
                AirBuiltin::SubgroupId if virtual_sg => {
                    let c5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(5)));
                    expr = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: raw_expr,
                            right: c5,
                        },
                    );
                }
                AirBuiltin::NumSubgroups if virtual_sg && self.options.local_size_spec_id_base != 0 => {
                    expr = self.emit_wg_group_count(raw_expr, 31, 5, out);
                }
                _ => {}
            }

            let base_is_vec3 = matches!(
                builtin,
                AirBuiltin::GlobalInvocationId
                    | AirBuiltin::LocalInvocationId
                    | AirBuiltin::WorkgroupId
                    | AirBuiltin::WorkgroupSize
                    | AirBuiltin::NumWorkgroups
                    | AirBuiltin::GridSize
            );
            if base_is_vec3 {
                match self.air.get_type(param_ty)? {
                    AirType::Int(_) => {
                        expr = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: expr,
                                index: 0,
                            },
                        );
                    }
                    AirType::Vector { len: 2, .. } => {
                        expr = self.emit_expr(
                            out,
                            naga::Expression::Swizzle {
                                size: naga::VectorSize::Bi,
                                vector: expr,
                                pattern: [
                                    naga::SwizzleComponent::X,
                                    naga::SwizzleComponent::Y,
                                    naga::SwizzleComponent::X,
                                    naga::SwizzleComponent::X,
                                ],
                            },
                        );
                    }
                    _ => {}
                }
            }
            self.arg_values.insert(arg_val_id, expr);
            self.scope_stack[0].insert(arg_val_id, expr);
        }
        Ok(())
    }

    pub(super) fn emit_inst(&mut self, inst: &AirInst, out: &mut naga::Block) -> Result<(), AirError> {
        match inst {
            AirInst::Phi { result, ty, .. } => {
                // Load current value from the PHI's `LocalVariable` into current lexical scope!
                if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                    self.emit_ptr_phi(*result, out);
                } else if let Some(&lv) = self.spill_vars.get(result) {
                    let loaded = if !self.in_state_machine
                        && self.active_pred.is_none()
                        && !self.loop_header_blocks.contains(&self.cur_block)
                    {
                        if let Some(&lit) = self.const_spill_vals.get(&lv) {
                            self.add_pre_emit(naga::Expression::Literal(lit))
                        } else {
                            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                            self.emit_expr(out, naga::Expression::Load { pointer: ptr })
                        }
                    } else {
                        let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
                        self.emit_expr(out, naga::Expression::Load { pointer: ptr })
                    };
                    // Insert into lexical scope only (no need to store back to itself).
                    if let Some(top) = self.scope_stack.last_mut() {
                        top.insert(*result, loaded);
                    }
                    if let Some(&hi_lv) = self.i64_hi_spill_vars.get(result) {
                        let hi_ptr = self.add_pre_emit(naga::Expression::LocalVariable(hi_lv));
                        let hi_loaded =
                            self.emit_expr(out, naga::Expression::Load { pointer: hi_ptr });
                        if let Some(top) = self.i64_hi_scope_stack.last_mut() {
                            top.insert(*result, hi_loaded);
                        }
                    }
                }
            }
            AirInst::Alloca { .. } => {
                // Already allocated in `prescan_ssa_and_allocas`.
            }
            AirInst::Gep {
                result,
                source_elem_ty,
                base,
                indices,
                ..
            } => {
                let pinfo = self.compute_gep(*base, *source_elem_ty, indices, out, 0)?;
                self.bind_ptr(*result, pinfo, out)?;
            }
            AirInst::Load {
                result,
                ty,
                ptr,
                align,
            }
            | AirInst::AtomicLoad {
                result,
                ty,
                ptr,
                align,
                ..
            } => {
                if matches!(inst, AirInst::AtomicLoad { .. }) {
                    match self.air.get_type(*ty)? {
                        AirType::Int(32) | AirType::Float => {}
                        AirType::Int(64) => {
                            return Err(Air2Refusal::new(
                                RefusalReason::MissingInt64,
                                &self.func.name,
                                "64-bit atomic load is unsupported on 32-bit atomic backing",
                            )
                            .with_capability("VK_KHR_shader_atomic_int64")
                            .into_error());
                        }
                        _ => {
                            return Err(AirError::Unsupported(
                                "atomic load only supports 32-bit scalar types".to_string(),
                            ));
                        }
                    }
                }
                let mut pinfo = self.eval_ptr(*ptr, out)?;
                if matches!(pinfo.offset, ByteOffset::Dynamic(_))
                    && (self.ptr_align4.contains(ptr)
                        || (self.is_ptr_word_aligned(*ptr, *align)
                            && self.air.type_layout(*ty, 0).is_ok_and(|(sz, _)| sz >= 4)))
                {
                    let w = self.offset_to_word_u32_expr(pinfo.offset, out);
                    pinfo = pinfo.with_offset(ByteOffset::WordDynamic(w));
                }
                if matches!(self.air.get_type(*ty)?, AirType::Pointer { .. }) {
                    self.emit_ptr_load(*result, pinfo, out)?;
                } else if let PtrBase::FuncConst(spec_id) = pinfo.base {
                    let val = self.eval_func_const(spec_id, *ty, out)?;
                    if !self.use_native_i64() && matches!(self.air.get_type(*ty)?, AirType::Int(64))
                    {
                        let hi = self.eval_func_const_i64_hi(spec_id);
                        self.bind_val_i64(*result, val, Some(hi), out);
                    } else {
                        self.bind_val(*result, val, out);
                    }
                } else if !self.use_native_i64()
                    && matches!(self.air.get_type(*ty)?, AirType::Int(64))
                    && self.i64_needs_hi.contains(result)
                    && pinfo.base != PtrBase::DisabledFc
                {
                    let lo = self.load_u32_word(pinfo, out)?;
                    let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    let hi = self.load_u32_word(hi_p, out)?;
                    self.bind_val_i64(*result, lo, Some(hi), out);
                } else {
                    let mut ptr_fields = Vec::new();
                    if matches!(
                        self.air.get_type(*ty)?,
                        AirType::Struct { .. } | AirType::Array { .. }
                    ) {
                        if !self.collect_agg_ptr_field_offsets(
                            *ty,
                            &mut Vec::new(),
                            0,
                            0,
                            &mut ptr_fields,
                        ) {
                            return Err(AirError::Unsupported(
                                "pointer-bearing aggregate exceeds pointer field tracking bounds"
                                    .to_string(),
                            ));
                        }
                        if !ptr_fields.is_empty() && matches!(pinfo.base, PtrBase::Multi(_)) {
                            return Err(AirError::Lower(
                                "loading a pointer-bearing aggregate through a multi-origin pointer is unsupported"
                                    .to_string(),
                            ));
                        }
                    }
                    let val = self.emit_mem_load(pinfo, *ty, out, 0)?;
                    self.bind_val(*result, val, out);
                    if !ptr_fields.is_empty() {
                        self.emit_agg_ptr_load_tags(*result, pinfo, val, ptr_fields, out)?;
                    }
                }
            }
            AirInst::Store { ptr, val, align } | AirInst::AtomicStore { ptr, val, align, .. } => {
                let mut pinfo = self.eval_ptr(*ptr, out)?;
                let val_ty = self.air.resolve_value(self.func, *val)?.ty;
                if matches!(inst, AirInst::AtomicStore { .. }) {
                    match self.air.get_type(val_ty)? {
                        AirType::Int(32) | AirType::Float => {}
                        AirType::Int(64) => {
                            return Err(Air2Refusal::new(
                                RefusalReason::MissingInt64,
                                &self.func.name,
                                "64-bit atomic store is unsupported on 32-bit atomic backing",
                            )
                            .with_capability("VK_KHR_shader_atomic_int64")
                            .into_error());
                        }
                        _ => {
                            return Err(AirError::Unsupported(
                                "atomic store only supports 32-bit scalar types".to_string(),
                            ));
                        }
                    }
                }
                if matches!(pinfo.offset, ByteOffset::Dynamic(_))
                    && (self.ptr_align4.contains(ptr)
                        || (self.is_ptr_word_aligned(*ptr, *align)
                            && self.air.type_layout(val_ty, 0).is_ok_and(|(sz, _)| sz >= 4)))
                {
                    let w = self.offset_to_word_u32_expr(pinfo.offset, out);
                    pinfo = pinfo.with_offset(ByteOffset::WordDynamic(w));
                }
                if matches!(self.air.get_type(val_ty)?, AirType::Pointer { .. }) {
                    self.emit_ptr_store(pinfo, *val, out)?;
                } else if !self.use_native_i64()
                    && matches!(self.air.get_type(val_ty)?, AirType::Int(64))
                {
                    if pinfo.base != PtrBase::DisabledFc {
                        let rhs = self.eval_value(*val, out)?;
                        let rhs_hi = self.eval_i64_hi_or_zero(*val, out)?;
                        self.store_u32_word(pinfo, rhs, out)?;
                        let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                        self.store_u32_word(hi_p, rhs_hi, out)?;
                    }
                } else {
                    let mut ptr_fields = Vec::new();
                    if matches!(
                        self.air.get_type(val_ty)?,
                        AirType::Struct { .. } | AirType::Array { .. }
                    ) && !self.collect_agg_ptr_field_offsets(
                        val_ty,
                        &mut Vec::new(),
                        0,
                        0,
                        &mut ptr_fields,
                    ) {
                        return Err(AirError::Unsupported(
                            "pointer-bearing aggregate exceeds pointer field tracking bounds"
                                .to_string(),
                        ));
                    }
                    if !ptr_fields.is_empty() {
                        self.check_agg_ptr_store(pinfo, *val, &ptr_fields)?;
                    }
                    let rhs = self.eval_value(*val, out)?;
                    self.emit_mem_store(pinfo, val_ty, rhs, out, 0)?;
                    if !ptr_fields.is_empty() {
                        self.emit_agg_ptr_store_tags(pinfo, *val, ptr_fields, out)?;
                    }
                }
            }
            AirInst::BinOp {
                result,
                ty,
                op,
                lhs,
                rhs,
            } => {
                if !self.use_native_i64() && matches!(self.air.get_type(*ty)?, AirType::Int(64)) {
                    let (lo, hi_opt) = self.emit_i64_binop(*op, *lhs, *rhs, out)?;
                    self.bind_val_i64(*result, lo, hi_opt, out);
                } else {
                    let l = self.eval_value(*lhs, out)?;
                    let r = self.eval_value(*rhs, out)?;
                    let v = self.emit_binop(*op, *ty, l, r, out)?;
                    self.bind_val(*result, v, out);
                }
            }
            AirInst::UnOp {
                result,
                op: UnOp::FNeg,
                operand,
                ..
            } => {
                let x = self.eval_value(*operand, out)?;
                let v = self.emit_expr(
                    out,
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::Negate,
                        expr: x,
                    },
                );
                self.bind_val(*result, v, out);
            }
            AirInst::Cast {
                result,
                ty,
                op,
                operand,
            } => {
                self.emit_cast(*result, *ty, *op, *operand, out)?;
            }
            AirInst::Cmp {
                result,
                pred,
                lhs,
                rhs,
                ..
            } => {
                let op_ty = self.air.resolve_value(self.func, *lhs)?.ty;
                let v = if matches!(self.air.get_type(op_ty)?, AirType::Pointer { .. }) {
                    let pl = self.eval_ptr(*lhs, out)?;
                    let pr = self.eval_ptr(*rhs, out)?;
                    self.emit_ptr_cmp(*pred, pl, pr, out)?
                } else if !self.use_native_i64()
                    && matches!(self.air.get_type(op_ty)?, AirType::Int(64))
                {
                    self.emit_i64_cmp_operands(*pred, op_ty, *lhs, *rhs, out)?
                } else {
                    let l = self.eval_value(*lhs, out)?;
                    let r = self.eval_value(*rhs, out)?;
                    self.emit_cmp(*pred, op_ty, l, r, out)?
                };
                self.bind_val(*result, v, out);
            }
            AirInst::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                if matches!(self.air.get_type(*ty), Ok(AirType::Pointer { .. })) {
                    self.emit_ptr_select(*result, *cond, *true_val, *false_val, out)?;
                } else {
                    let raw_c = self.eval_value(*cond, out)?;
                    let c = self.coerce_to_bool_like(raw_c, out);
                    let t = self.eval_value(*true_val, out)?;
                    let f = self.eval_value(*false_val, out)?;
                    let v = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: c,
                            accept: t,
                            reject: f,
                        },
                    );
                    if !self.use_native_i64() && matches!(self.air.get_type(*ty)?, AirType::Int(64))
                    {
                        self.emit_i64_select_hi(*result, c, v, *true_val, *false_val, out)?;
                    } else {
                        self.bind_val(*result, v, out);
                    }
                }
            }
            AirInst::ExtractElement {
                result,
                ty,
                vec,
                index,
            } => {
                let vec_ty = self.air.resolve_value(self.func, *vec)?.ty;
                let v = self.eval_value(*vec, out)?;
                let elem = if self.is_simdgroup_mat_type(vec_ty) {
                    let raw = if let Some(ci) = self.const_u32(*index) {
                        if ci < 2 {
                            self.emit_expr(
                                out,
                                naga::Expression::AccessIndex { base: v, index: ci },
                            )
                        } else {
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
                        }
                    } else {
                        let idx = self.eval_u32_index(*index, out)?;
                        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let clamped = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: idx,
                                right: c1,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Access {
                                base: v,
                                index: clamped,
                            },
                        )
                    };
                    self.adapt_f32_to_air_float(raw, *ty, out)
                } else if let Some(ci) = self.const_u32(*index) {
                    self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: v, index: ci },
                    )
                } else {
                    let raw_idx = self.eval_u32_index(*index, out)?;
                    let idx_ty = self.air.resolve_value(self.func, *index)?.ty;
                    let idx = if matches!(self.air.get_type(idx_ty), Ok(AirType::Int(1))) {
                        let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: raw_idx,
                                accept: one,
                                reject: zero,
                            },
                        )
                    } else {
                        raw_idx
                    };
                    self.emit_expr(out, naga::Expression::Access { base: v, index: idx })
                };
                self.bind_val(*result, elem, out);
            }
            AirInst::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                let AirType::Vector { len, .. } = self.air.get_type(*ty)? else {
                    return Err(AirError::Lower(
                        "insertelement on non-vector".to_string(),
                    ));
                };
                let is_sgm = self.is_simdgroup_mat_type(*ty);
                let eff_len = if is_sgm { 2 } else { *len };
                let nty = self.lower_value_type(*ty)?;
                let base_v = self.eval_value(*vec, out)?;
                let raw_ins_e = self.eval_value(*elem, out)?;
                let ins_e = if is_sgm {
                    self.ensure_f32_expr(raw_ins_e, out)
                } else {
                    raw_ins_e
                };
                if let Some(ci) = self.const_u32(*index) {
                    if ci >= eff_len {
                        self.bind_val(*result, base_v, out);
                    } else {
                        let mut comps = Vec::with_capacity(eff_len as usize);
                        for i in 0..eff_len {
                            if i == ci {
                                comps.push(ins_e);
                            } else {
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: base_v,
                                        index: i,
                                    },
                                ));
                            }
                        }
                        let res = self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: nty,
                                components: comps,
                            },
                        );
                        self.bind_val(*result, res, out);
                    }
                } else {
                    let raw_idx = self.eval_u32_index(*index, out)?;
                    let idx_ty = self.air.resolve_value(self.func, *index)?.ty;
                    let idx = if matches!(self.air.get_type(idx_ty), Ok(AirType::Int(1))) {
                        let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: raw_idx,
                                accept: one,
                                reject: zero,
                            },
                        )
                    } else {
                        raw_idx
                    };
                    let mut comps = Vec::with_capacity(eff_len as usize);
                    for i in 0..eff_len {
                        let orig = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: base_v,
                                index: i,
                            },
                        );
                        let ci = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32(i),
                        ));
                        let eq = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Equal,
                                left: idx,
                                right: ci,
                            },
                        );
                        comps.push(self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: eq,
                                accept: ins_e,
                                reject: orig,
                            },
                        ));
                    }
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: nty,
                            components: comps,
                        },
                    );
                    self.bind_val(*result, res, out);
                }
            }
            AirInst::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                let v1_ty = self.air.resolve_value(self.func, *v1)?.ty;
                let AirType::Vector { len: len1, .. } = self.air.get_type(v1_ty)? else {
                    return Err(AirError::Lower("shufflevector on non-vector".to_string()));
                };
                let AirType::Vector {
                    elem: out_elem,
                    len: out_len,
                } = self.air.get_type(*ty)?
                else {
                    return Err(AirError::Lower(
                        "shufflevector result must be vector".to_string(),
                    ));
                };
                let mask_lanes = self.extract_const_int_vec(*mask, *out_len as usize)?;
                if mask_lanes.len() != *out_len as usize {
                    return Err(AirError::Lower(
                        "shufflevector mask length mismatch".to_string(),
                    ));
                }
                let out_is_sgm = self.is_simdgroup_mat_type(*ty);
                let v1_is_sgm = self.is_simdgroup_mat_type(v1_ty);
                if out_is_sgm || v1_is_sgm {
                    // Per-lane `vec2<f32>` simdgroup_matrix packing/unpacking (Apple MLX steel_gemm!).
                    let eff_out_len = if out_is_sgm { 2usize } else { *out_len as usize };
                    let v1_eff_len = if v1_is_sgm { 2u32 } else { *len1 };
                    let a = self.eval_value(*v1, out)?;
                    if eff_out_len == 2
                        && v1_eff_len == 2
                        && mask_lanes.len() >= 2
                        && mask_lanes[0] == Some(0)
                        && mask_lanes[1] == Some(1)
                    {
                        self.bind_val(*result, a, out);
                    } else {
                        let b = self.eval_value(*v2, out)?;
                        let nty = self.lower_value_type(*ty)?;
                        let elem_nty = self.lower_value_type(*out_elem)?;
                        let two_len1 = len1.checked_mul(2).ok_or_else(|| {
                            AirError::Lower("shufflevector length overflow".to_string())
                        })?;
                        let mut comps = Vec::with_capacity(eff_out_len);
                        for &m in mask_lanes.iter().take(eff_out_len) {
                            let lane_expr = if let Some(idx) = m {
                                if idx < v1_eff_len {
                                    self.emit_expr(
                                        out,
                                        naga::Expression::AccessIndex {
                                            base: a,
                                            index: idx,
                                        },
                                    )
                                } else if idx >= *len1
                                    && idx < two_len1
                                    && (idx - *len1) < v1_eff_len
                                {
                                    self.emit_expr(
                                        out,
                                        naga::Expression::AccessIndex {
                                            base: b,
                                            index: idx - *len1,
                                        },
                                    )
                                } else {
                                    self.add_pre_emit(naga::Expression::ZeroValue(elem_nty))
                                }
                            } else {
                                self.add_pre_emit(naga::Expression::ZeroValue(elem_nty))
                            };
                            let adapted = if out_is_sgm {
                                self.ensure_f32_expr(lane_expr, out)
                            } else {
                                self.adapt_f32_to_air_float(lane_expr, *out_elem, out)
                            };
                            comps.push(adapted);
                        }
                        let res = self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: nty,
                                components: comps,
                            },
                        );
                        self.bind_val(*result, res, out);
                    }
                } else {
                    let a = self.eval_value(*v1, out)?;
                    let b = self.eval_value(*v2, out)?;
                    let two_len1 = len1.checked_mul(2).ok_or_else(|| {
                        AirError::Lower("shufflevector length overflow".to_string())
                    })?;
                    let nty = self.lower_value_type(*ty)?;
                    let elem_nty = self.lower_value_type(*out_elem)?;
                    let mut comps = Vec::with_capacity((*out_len as usize).min(64));
                    for m in mask_lanes {
                        if let Some(idx) = m {
                            if idx < *len1 {
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: a,
                                        index: idx,
                                    },
                                ));
                            } else if idx < two_len1 {
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: b,
                                        index: idx - *len1,
                                    },
                                ));
                            } else {
                                comps.push(
                                    self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)),
                                );
                            }
                        } else {
                            comps.push(self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)));
                        }
                    }
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: nty,
                            components: comps,
                        },
                    );
                    self.bind_val(*result, res, out);
                }
            }
            AirInst::ExtractValue {
                result,
                ty,
                agg,
                indices,
            } => {
                if self.try_extract_ray_intersect_field(*result, *agg, indices, out)? {
                    return Ok(());
                }
                if matches!(self.air.get_type(*ty)?, AirType::Pointer { .. }) {
                    self.emit_ptr_extract_value(*result, *agg, indices, out)?;
                    return Ok(());
                }
                let mut cur = self.eval_value(*agg, out)?;
                for &idx in indices {
                    cur = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: cur,
                            index: idx,
                        },
                    );
                }
                self.bind_val(*result, cur, out);
                self.propagate_agg_ptr_on_extract(*agg, indices, *result);
            }
            AirInst::InsertValue {
                result,
                ty,
                agg,
                elem,
                indices,
            } => {
                let base_val = self.eval_value(*agg, out)?;
                let elem_ty = self.air.resolve_value(self.func, *elem)?.ty;
                let (ins_val, inserted_ptr) =
                    if matches!(self.air.get_type(elem_ty)?, AirType::Pointer { .. }) {
                        let pinfo = self.eval_ptr(*elem, out)?;
                        let off_u32 = self.offset_to_u32_expr(pinfo.offset, out);
                        (off_u32, Some(pinfo))
                    } else {
                        (self.eval_value(*elem, out)?, None)
                    };
                let res = self.emit_insert_value(*ty, base_val, ins_val, indices, out)?;
                self.bind_val(*result, res, out);
                self.propagate_agg_ptr_on_insert(*agg, *elem, indices, *result, inserted_ptr);
            }
            AirInst::Freeze { result, ty, val } => {
                if matches!(self.air.get_type(*ty)?, AirType::Pointer { .. }) {
                    let p = self.eval_ptr(*val, out)?;
                    self.bind_ptr(*result, p, out)?;
                } else if !self.use_native_i64()
                    && matches!(self.air.get_type(*ty)?, AirType::Int(64))
                {
                    let v = self.eval_value(*val, out)?;
                    let hi = self.eval_i64_hi_opt(*val, out)?;
                    self.bind_val_i64(*result, v, hi, out);
                } else {
                    let v = self.eval_value(*val, out)?;
                    self.bind_val(*result, v, out);
                    self.propagate_agg_ptr_on_extract(*val, &[], *result);
                }
            }
            AirInst::AtomicRmw {
                result,
                ty,
                op,
                ptr,
                val,
                ..
            } => {
                if matches!(self.air.get_type(*ty), Ok(AirType::Int(64))) {
                    return Err(Air2Refusal::new(
                        RefusalReason::MissingInt64,
                        &self.func.name,
                        "64-bit atomic RMW instruction requires VK_KHR_shader_atomic_int64",
                    )
                    .with_capability("VK_KHR_shader_atomic_int64")
                    .into_error());
                }
                let pinfo = self.eval_ptr(*ptr, out)?;
                let v = self.eval_value(*val, out)?;
                let res = self.emit_atomic_rmw(pinfo, *op, v, out)?;
                self.bind_val(*result, res, out);
            }
            AirInst::Fence => {
                out.push(
                    naga::Statement::MemoryBarrier(
                        naga::Barrier::WORK_GROUP | naga::Barrier::STORAGE,
                    ),
                    naga::Span::UNDEFINED,
                );
            }
            AirInst::Call {
                result,
                ty,
                callee,
                args,
            } => {
                self.emit_call(*result, *ty, *callee, args, out)?;
            }
            AirInst::Ret { .. }
            | AirInst::Br { .. }
            | AirInst::CondBr { .. }
            | AirInst::Switch { .. }
            | AirInst::Unreachable => {}
        }
        Ok(())
    }

    pub(super) fn emit_insert_value(
        &mut self,
        agg_ty: TypeId,
        base: naga::Handle<naga::Expression>,
        elem: naga::Handle<naga::Expression>,
        indices: &[u32],
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if indices.is_empty() {
            return Ok(elem);
        }
        let target = indices[0];
        let rest = &indices[1..];
        let nty = self.lower_value_type(agg_ty)?;
        match self.air.get_type(agg_ty)?.clone() {
            AirType::Struct { fields, .. } => {
                let mut comps = Vec::with_capacity(fields.len());
                for (i, &fty) in fields.iter().enumerate() {
                    let old_f = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base,
                            index: i as u32,
                        },
                    );
                    if i as u32 == target {
                        comps.push(self.emit_insert_value(fty, old_f, elem, rest, out)?);
                    } else {
                        comps.push(old_f);
                    }
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Array { elem: ety, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array length exceeds u32".to_string()))?;
                let mut comps = Vec::with_capacity(len32 as usize);
                for i in 0..len32 {
                    let old_e = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base, index: i },
                    );
                    if i == target {
                        comps.push(self.emit_insert_value(ety, old_e, elem, rest, out)?);
                    } else {
                        comps.push(old_e);
                    }
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            _ => Err(AirError::Lower(
                "insertvalue on non-aggregate type".to_string(),
            )),
        }
    }

    pub(super) fn emit_bool_eq_or_ne(
        &mut self,
        is_ne: bool,
        ty_id: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let lb = self.try_eval_const_bool_or_splat(lhs);
        let rb = self.try_eval_const_bool_or_splat(rhs);
        if let (Some(a), Some(b)) = (lb, rb) {
            let res = if is_ne { a != b } else { a == b };
            return self.splat_bool_like(ty_id, res, out);
        }
        // Fold comparisons against boolean constants into identity or `LogicalNot`
        // (`OpLogicalNot`), avoiding `OpLogicalNotEqual` / `OpLogicalEqual`.
        let invert_const = is_ne;
        if lb == Some(invert_const) {
            return Ok(self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: rhs,
                },
            ));
        }
        if rb == Some(invert_const) {
            return Ok(self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: lhs,
                },
            ));
        }
        if lb == Some(!invert_const) {
            return Ok(rhs);
        }
        if rb == Some(!invert_const) {
            return Ok(lhs);
        }
        if lhs == rhs {
            return self.splat_bool_like(ty_id, !is_ne, out);
        }
        let not_lhs = self.emit_expr(
            out,
            naga::Expression::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr: lhs,
            },
        );
        let (accept, reject) = if is_ne {
            (not_lhs, lhs)
        } else {
            (lhs, not_lhs)
        };
        Ok(self.emit_expr(
            out,
            naga::Expression::Select {
                condition: rhs,
                accept,
                reject,
            },
        ))
    }

    /// Guard integer division/remainder operands on inactive lanes during branch predication
    /// (`self.active_pred.is_some()`): replace inactive divisors with `1` (and signed inactive
    /// dividends with `0`) so inactive lanes never hit div-by-zero or `INT_MIN / -1` UB on SPIR-V.
    pub(super) fn guard_predicated_int_div(
        &mut self,
        ty_id: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        signed: bool,
        out: &mut naga::Block,
    ) -> Result<(naga::Handle<naga::Expression>, naga::Handle<naga::Expression>), AirError> {
        let Some(pred) = self.active_pred else {
            return Ok((lhs, rhs));
        };
        let make_int_like = |this: &mut Self,
                             lit: naga::Literal,
                             out: &mut naga::Block|
         -> Result<naga::Handle<naga::Expression>, AirError> {
            let scalar = this.add_pre_emit(naga::Expression::Literal(lit));
            if let AirType::Vector { len, .. } = this.air.get_type(ty_id)? {
                let vs = to_vec_size(*len)?;
                Ok(this.emit_expr(
                    out,
                    naga::Expression::Splat {
                        size: vs,
                        value: scalar,
                    },
                ))
            } else {
                Ok(scalar)
            }
        };
        let is_native_i64 = self.use_native_i64() && self.int_elem_bits(ty_id) == Some(64);
        let one_lit = match (is_native_i64, signed) {
            (true, true) => {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                naga::Literal::I64(1)
            }
            (true, false) => {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                naga::Literal::U64(1)
            }
            (false, true) => naga::Literal::I32(1),
            (false, false) => naga::Literal::U32(1),
        };
        let one = make_int_like(self, one_lit, out)?;
        let safe_rhs = self.emit_expr(
            out,
            naga::Expression::Select {
                condition: pred,
                accept: rhs,
                reject: one,
            },
        );
        let safe_lhs = if signed {
            let zero_lit = if is_native_i64 {
                naga::Literal::I64(0)
            } else {
                naga::Literal::I32(0)
            };
            let zero = make_int_like(self, zero_lit, out)?;
            self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: pred,
                    accept: lhs,
                    reject: zero,
                },
            )
        } else {
            lhs
        };
        Ok((safe_lhs, safe_rhs))
    }

    pub(super) fn emit_binop(
        &mut self,
        op: BinOp,
        ty_id: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let elem_bits = self.int_elem_bits(ty_id);
        let is_bool = elem_bits == Some(1);
        let (lhs, rhs) = if is_bool {
            (
                self.coerce_to_bool_like(lhs, out),
                self.coerce_to_bool_like(rhs, out),
            )
        } else {
            (lhs, rhs)
        };

        let res = match op {
            BinOp::Add | BinOp::Sub if is_bool => {
                self.emit_bool_eq_or_ne(true, ty_id, lhs, rhs, out)?
            }
            BinOp::Mul if is_bool => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Add | BinOp::FAdd => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Sub | BinOp::FSub => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Mul | BinOp::FMul => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::UDiv => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let mr = self.mask_narrow_uint(rhs, ty_id, out)?;
                let (ml, mr) = self.guard_predicated_int_div(ty_id, ml, mr, false, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Divide,
                        left: ml,
                        right: mr,
                    },
                )
            }
            BinOp::FDiv => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::URem => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let mr = self.mask_narrow_uint(rhs, ty_id, out)?;
                let (ml, mr) = self.guard_predicated_int_div(ty_id, ml, mr, false, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Modulo,
                        left: ml,
                        right: mr,
                    },
                )
            }
            BinOp::FRem => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Modulo,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::SDiv | BinOp::SRem => {
                let sl = self.as_signed(lhs, ty_id, out)?;
                let sr = self.as_signed(rhs, ty_id, out)?;
                let (sl, sr) = self.guard_predicated_int_div(ty_id, sl, sr, true, out)?;
                let nop = if op == BinOp::SDiv {
                    naga::BinaryOperator::Divide
                } else {
                    naga::BinaryOperator::Modulo
                };
                let sv = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: nop,
                        left: sl,
                        right: sr,
                    },
                );
                self.bitcast_kind(sv, naga::ScalarKind::Uint, out)
            }
            BinOp::Shl => {
                // WGSL/SPIR-V require shift count < bit_width (mask with 63 for native u64, 31 otherwise).
                let is_native_i64 = self.use_native_i64() && elem_bits == Some(64);
                let sh_mask = self.splat_int_like(ty_id, if is_native_i64 { 63 } else { 31 }, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: lhs,
                        right: r_m,
                    },
                )
            }
            BinOp::LShr => {
                let ml = self.mask_narrow_uint(lhs, ty_id, out)?;
                let is_native_i64 = self.use_native_i64() && elem_bits == Some(64);
                let sh_mask = self.splat_int_like(ty_id, if is_native_i64 { 63 } else { 31 }, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: ml,
                        right: r_m,
                    },
                )
            }
            BinOp::AShr => {
                let sl = self.as_signed(lhs, ty_id, out)?;
                let is_native_i64 = self.use_native_i64() && elem_bits == Some(64);
                let sh_mask = self.splat_int_like(ty_id, if is_native_i64 { 63 } else { 31 }, out)?;
                let r_m = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: rhs,
                        right: sh_mask,
                    },
                );
                let sv = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: sl,
                        right: r_m,
                    },
                );
                self.bitcast_kind(sv, naga::ScalarKind::Uint, out)
            }
            // Note: In WGSL, `&` and `|` work on BOTH scalar `bool` AND `vecN<bool>` (whereas `&&`/`||` are illegal on vectors!).
            BinOp::And => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Or => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: lhs,
                    right: rhs,
                },
            ),
            BinOp::Xor => {
                if is_bool {
                    self.emit_bool_eq_or_ne(true, ty_id, lhs, rhs, out)?
                } else {
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: lhs,
                            right: rhs,
                        },
                    )
                }
            }
        };

        // Keep narrow integers cleanly masked after arithmetic.
        if matches!(elem_bits, Some(b) if b > 1 && b < 32) {
            return self.mask_narrow_uint(res, ty_id, out);
        }
        Ok(res)
    }

    pub(super) fn emit_cmp(
        &mut self,
        pred: CmpPred,
        op_ty: TypeId,
        lhs: naga::Handle<naga::Expression>,
        rhs: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_bool_op = self.int_elem_bits(op_ty) == Some(1);
        if is_bool_op && matches!(pred, CmpPred::IEq | CmpPred::INe) {
            let lb = self.coerce_to_bool_like(lhs, out);
            let rb = self.coerce_to_bool_like(rhs, out);
            return self.emit_bool_eq_or_ne(pred == CmpPred::INe, op_ty, lb, rb, out);
        }
        let is_signed = matches!(
            pred,
            CmpPred::ISgt | CmpPred::ISge | CmpPred::ISlt | CmpPred::ISle
        );
        let is_ordered_int = matches!(
            pred,
            CmpPred::IUgt
                | CmpPred::IUge
                | CmpPred::IUlt
                | CmpPred::IUle
                | CmpPred::ISgt
                | CmpPred::ISge
                | CmpPred::ISlt
                | CmpPred::ISle
        );
        let (l, r) = if is_bool_op && is_ordered_int {
            // Convert `bool` / `vecN<bool>` to `u32` / `i32` before ordered comparison.
            let one = self.splat_u32_like(op_ty, if is_signed { u32::MAX } else { 1 }, out)?;
            let zero = self.splat_u32_like(op_ty, 0, out)?;
            let lu = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: lhs,
                    accept: one,
                    reject: zero,
                },
            );
            let ru = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: rhs,
                    accept: one,
                    reject: zero,
                },
            );
            if is_signed {
                (
                    self.bitcast_kind(lu, naga::ScalarKind::Sint, out),
                    self.bitcast_kind(ru, naga::ScalarKind::Sint, out),
                )
            } else {
                (lu, ru)
            }
        } else if is_signed {
            (
                self.as_signed(lhs, op_ty, out)?,
                self.as_signed(rhs, op_ty, out)?,
            )
        } else if matches!(self.int_elem_bits(op_ty), Some(b) if b > 1 && b < 32) {
            (
                self.mask_narrow_uint(lhs, op_ty, out)?,
                self.mask_narrow_uint(rhs, op_ty, out)?,
            )
        } else {
            (lhs, rhs)
        };

        let mut make_const_bool = |ctx: &mut Self, b: bool| -> Result<naga::Handle<naga::Expression>, AirError> {
            let scalar = ctx.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(b)));
            if let AirType::Vector { len, .. } = ctx.air.get_type(op_ty)? {
                let vs = to_vec_size(*len)?;
                Ok(ctx.emit_expr(out, naga::Expression::Splat { size: vs, value: scalar }))
            } else {
                Ok(scalar)
            }
        };

        let make_u32_like = |ctx: &mut Self, v: u32, out: &mut naga::Block| -> Result<naga::Handle<naga::Expression>, AirError> {
            let scalar = ctx.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(v)));
            if let AirType::Vector { len, .. } = ctx.air.get_type(op_ty)? {
                let vs = to_vec_size(*len)?;
                Ok(ctx.emit_expr(out, naga::Expression::Splat { size: vs, value: scalar }))
            } else {
                Ok(scalar)
            }
        };
        // Bitwise IEEE-754 NaN test: `(bitcast<u32>(x) & 0x7FFF_FFFFu) > 0x7F80_0000u`.
        // Metal MSL compiles WebGPU shaders with fast-math by default, which optimizes
        // `x != x` to `false` and `x == x` to `true`; bitwise NaN checks remain exact.
        let emit_is_nan = |ctx: &mut Self,
                               x: naga::Handle<naga::Expression>,
                               ordered: bool,
                               out: &mut naga::Block|
         -> Result<naga::Handle<naga::Expression>, AirError> {
            let x_f32 = ctx.ensure_f32_expr(x, out);
            let bits = ctx.bitcast_kind(x_f32, naga::ScalarKind::Uint, out);
            let abs_mask = make_u32_like(ctx, F32_ABS_MASK, out)?;
            let exp_mask = make_u32_like(ctx, F32_EXP_MASK, out)?;
            let abs_bits = ctx.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: bits,
                    right: abs_mask,
                },
            );
            let cmp_op = if ordered {
                naga::BinaryOperator::LessEqual
            } else {
                naga::BinaryOperator::Greater
            };
            Ok(ctx.emit_expr(
                out,
                naga::Expression::Binary {
                    op: cmp_op,
                    left: abs_bits,
                    right: exp_mask,
                },
            ))
        };

        match pred {
            CmpPred::FFalse => return make_const_bool(self, false),
            CmpPred::FTrue => return make_const_bool(self, true),
            CmpPred::FOrd => {
                let a = emit_is_nan(self, l, true, out)?;
                if l == r {
                    return Ok(a);
                }
                let b = emit_is_nan(self, r, true, out)?;
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: a,
                        right: b,
                    },
                ));
            }
            CmpPred::FUno => {
                let a = emit_is_nan(self, l, false, out)?;
                if l == r {
                    return Ok(a);
                }
                let b = emit_is_nan(self, r, false, out)?;
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: a,
                        right: b,
                    },
                ));
            }
            CmpPred::FOne => {
                let ne = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l,
                        right: r,
                    },
                );
                let ord_l = emit_is_nan(self, l, true, out)?;
                let ord_r = emit_is_nan(self, r, true, out)?;
                let ord = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: ord_l,
                        right: ord_r,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: ne,
                        right: ord,
                    },
                ));
            }
            CmpPred::FUeq | CmpPred::FUgt | CmpPred::FUge | CmpPred::FUlt | CmpPred::FUle => {
                let nop = match pred {
                    CmpPred::FUeq => naga::BinaryOperator::Equal,
                    CmpPred::FUgt => naga::BinaryOperator::Greater,
                    CmpPred::FUge => naga::BinaryOperator::GreaterEqual,
                    CmpPred::FUlt => naga::BinaryOperator::Less,
                    CmpPred::FUle => naga::BinaryOperator::LessEqual,
                    _ => unreachable!(),
                };
                let cmp = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: nop,
                        left: l,
                        right: r,
                    },
                );
                let nan_l = emit_is_nan(self, l, false, out)?;
                let any_nan = if l == r {
                    nan_l
                } else {
                    let nan_r = emit_is_nan(self, r, false, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: nan_l,
                            right: nan_r,
                        },
                    )
                };
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: cmp,
                        right: any_nan,
                    },
                ));
            }
            _ => {}
        }

        let nop = match pred {
            CmpPred::FOeq | CmpPred::IEq => naga::BinaryOperator::Equal,
            CmpPred::FUne | CmpPred::INe => naga::BinaryOperator::NotEqual,
            CmpPred::FOgt | CmpPred::IUgt | CmpPred::ISgt => naga::BinaryOperator::Greater,
            CmpPred::FOge | CmpPred::IUge | CmpPred::ISge => naga::BinaryOperator::GreaterEqual,
            CmpPred::FOlt | CmpPred::IUlt | CmpPred::ISlt => naga::BinaryOperator::Less,
            CmpPred::FOle | CmpPred::IUle | CmpPred::ISle => naga::BinaryOperator::LessEqual,
            _ => unreachable!(),
        };

        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: nop,
                left: l,
                right: r,
            },
        ))
    }

    pub(super) fn emit_cast(
        &mut self,
        result: ValueId,
        dst_ty: TypeId,
        op: CastOp,
        operand: ValueId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let src_ty = self.air.resolve_value(self.func, operand)?.ty;
        if self.try_emit_ptr_cast(result, dst_ty, op, operand, out)? {
            return Ok(());
        }
        if matches!(op, CastOp::BitCast) {
            let src = self.eval_value(operand, out)?;
            if self.try_emit_i64_bitcast(result, src, src_ty, dst_ty, operand, out)? {
                return Ok(());
            }
            let v = self.emit_value_bitcast(src, src_ty, dst_ty, out)?;
            self.bind_val(result, v, out);
            return Ok(());
        }

        let src = self.eval_value(operand, out)?;
        let res = match op {
            CastOp::Trunc => {
                let src_is_native_i64 =
                    self.use_native_i64() && self.int_elem_bits(src_ty) == Some(64);
                let dst_bits = self.int_elem_bits(dst_ty);
                if dst_bits == Some(1) {
                    let one = self.splat_int_like(src_ty, 1, out)?;
                    let zero = self.splat_int_like(src_ty, 0, out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: src,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: masked,
                            right: zero,
                        },
                    )
                } else if src_is_native_i64 && dst_bits != Some(64) {
                    let u32_v = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: src,
                            target: naga::Scalar::U32,
                        },
                    );
                    self.mask_narrow_uint(u32_v, dst_ty, out)?
                } else {
                    self.mask_narrow_uint(src, dst_ty, out)?
                }
            }
            CastOp::ZExt => {
                let dst_is_native_i64 =
                    self.use_native_i64() && self.int_elem_bits(dst_ty) == Some(64);
                if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let one = self.splat_int_like(dst_ty, 1, out)?;
                    let zero = self.splat_int_like(dst_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: one,
                            reject: zero,
                        },
                    )
                } else {
                    let m = self.mask_narrow_uint(src, src_ty, out)?;
                    if dst_is_native_i64 && self.int_elem_bits(src_ty) != Some(64) {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: m,
                                target: naga::Scalar::U64,
                            },
                        )
                    } else {
                        m
                    }
                }
            }
            CastOp::SExt => {
                let dst_is_native_i64 =
                    self.use_native_i64() && self.int_elem_bits(dst_ty) == Some(64);
                if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let all_ones = self.splat_int_like(dst_ty, u64::MAX, out)?;
                    let zero = self.splat_int_like(dst_ty, 0, out)?;
                    let ext = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: all_ones,
                            reject: zero,
                        },
                    );
                    let res = self.mask_narrow_uint(ext, dst_ty, out)?;
                    if !self.use_native_i64()
                        && matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                        && self.i64_needs_hi.contains(&result)
                    {
                        self.bind_val_i64(result, res, Some(res), out);
                        return Ok(());
                    }
                    res
                } else {
                    let s = self.as_signed(src, src_ty, out)?;
                    if dst_is_native_i64 && self.int_elem_bits(src_ty) != Some(64) {
                        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                        let s64 = self.emit_expr(
                            out,
                            naga::Expression::As {
                                expr: s,
                                target: naga::Scalar::I64,
                            },
                        );
                        self.bitcast_kind(s64, naga::ScalarKind::Uint, out)
                    } else {
                        let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                        let res = self.mask_narrow_uint(u, dst_ty, out)?;
                        if !self.use_native_i64()
                            && matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                            && self.i64_needs_hi.contains(&result)
                        {
                            self.emit_i64_sext_from_i32_signed(result, res, s, out);
                            return Ok(());
                        }
                        res
                    }
                }
            }
            CastOp::UiToFp => {
                let target = self.float_scalar_for_air_ty(dst_ty);
                let m = if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let one = self.splat_u32_like(src_ty, 1, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: one,
                            reject: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(src, src_ty, out)?
                };
                self.emit_expr(out, naga::Expression::As { expr: m, target })
            }
            CastOp::SiToFp => {
                let target = self.float_scalar_for_air_ty(dst_ty);
                let s = if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let all_ones = self.splat_u32_like(src_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
                    let u = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: all_ones,
                            reject: zero,
                        },
                    );
                    self.bitcast_kind(u, naga::ScalarKind::Sint, out)
                } else {
                    self.as_signed(src, src_ty, out)?
                };
                self.emit_expr(out, naga::Expression::As { expr: s, target })
            }
            CastOp::FpToUi => {
                let dst_is_native_i64 =
                    self.use_native_i64() && self.int_elem_bits(dst_ty) == Some(64);
                let target = if dst_is_native_i64 {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    naga::Scalar::U64
                } else {
                    naga::Scalar::U32
                };
                let u = self.emit_expr(out, naga::Expression::As { expr: src, target });
                if self.int_elem_bits(dst_ty) == Some(1) {
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: u,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else {
                    self.mask_narrow_uint(u, dst_ty, out)?
                }
            }
            CastOp::FpToSi => {
                let dst_is_native_i64 =
                    self.use_native_i64() && self.int_elem_bits(dst_ty) == Some(64);
                let target = if dst_is_native_i64 {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    naga::Scalar::I64
                } else {
                    naga::Scalar::I32
                };
                let s = self.emit_expr(out, naga::Expression::As { expr: src, target });
                let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                if self.int_elem_bits(dst_ty) == Some(1) {
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: u,
                            right: one,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::NotEqual,
                            left: bit,
                            right: zero,
                        },
                    )
                } else {
                    let res = self.mask_narrow_uint(u, dst_ty, out)?;
                    if !self.use_native_i64()
                        && matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                        && self.i64_needs_hi.contains(&result)
                    {
                        self.emit_i64_sext_from_i32_signed(result, res, s, out);
                        return Ok(());
                    }
                    res
                }
            }
            CastOp::FpTrunc | CastOp::FpExt => {
                let src_s = self.float_scalar_for_air_ty(src_ty);
                let dst_s = self.float_scalar_for_air_ty(dst_ty);
                if src_s != dst_s {
                    self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: src,
                            target: dst_s,
                        },
                    )
                } else {
                    src
                }
            }
            CastOp::BitCast | CastOp::AddrSpaceCast | CastOp::PtrToInt | CastOp::IntToPtr => {
                unreachable!()
            }
        };
        self.bind_val(result, res, out);
        Ok(())
    }

    fn pack_u16_pair_to_u32(
        &mut self,
        lo: naga::Handle<naga::Expression>,
        hi: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let lo_m = self.mask_u32_bits(lo, 16, out);
        let hi_m = self.mask_u32_bits(hi, 16, out);
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let hi_sh = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: hi_m,
                right: c16,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: lo_m,
                right: hi_sh,
            },
        )
    }

    pub(super) fn pack_value_to_u32_words(
        &mut self,
        val: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<Option<PackedBitcastWords>, AirError> {
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(8) => Ok(Some((8, vec![self.mask_u32_bits(val, 8, out)]))),
            AirType::Int(16) => Ok(Some((16, vec![self.mask_u32_bits(val, 16, out)]))),
            AirType::Half => {
                let packed = if self.use_native_f16() {
                    let z = self.emit_f16_bits_lit(0, out);
                    let ty_v2h = self.ensure_ty_vec2_f16();
                    let v2 = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: ty_v2h,
                            components: vec![val, z],
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Bitcast {
                            expr: v2,
                            ty: self.ty_u32,
                        },
                    )
                } else {
                    let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                    let v2 = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: self.ty_vec2_f32,
                            components: vec![val, z],
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Pack2x16float,
                            arg: v2,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    )
                };
                let mask =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
                let lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: packed,
                        right: mask,
                    },
                );
                Ok(Some((16, vec![lo])))
            }
            AirType::BFloat => Ok(Some((16, vec![self.f32_to_bf16_u16_expr(val, out)]))),
            AirType::Int(32) => Ok(Some((32, vec![val]))),
            AirType::Float => Ok(Some((
                32,
                vec![self.bitcast_kind(val, naga::ScalarKind::Uint, out)],
            ))),
            AirType::Vector { elem, len } => match (self.air.get_type(elem)?.clone(), len) {
                (AirType::Int(8), 2 | 4 | 8) => {
                    let num_words = (len as usize).div_ceil(4);
                    let mut words = Vec::with_capacity(num_words);
                    for wi in 0..num_words {
                        let base_lane = (wi * 4) as u32;
                        let lanes_in_word = (len - base_lane).min(4);
                        let mut acc =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        for i in 0..lanes_in_word {
                            let lane = self.emit_expr(
                                out,
                                naga::Expression::AccessIndex {
                                    base: val,
                                    index: base_lane + i,
                                },
                            );
                            let b = self.mask_u32_bits(lane, 8, out);
                            let shifted = if i == 0 {
                                b
                            } else {
                                let sh = self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(i * 8),
                                ));
                                self.emit_expr(
                                    out,
                                    naga::Expression::Binary {
                                        op: naga::BinaryOperator::ShiftLeft,
                                        left: b,
                                        right: sh,
                                    },
                                )
                            };
                            acc = self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::InclusiveOr,
                                    left: acc,
                                    right: shifted,
                                },
                            );
                        }
                        words.push(acc);
                    }
                    Ok(Some((len * 8, words)))
                }
                (AirType::Int(16), 2 | 4 | 8) => {
                    let num_words = (len / 2) as usize;
                    let mut words = Vec::with_capacity(num_words);
                    for wi in 0..num_words {
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2) as u32,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2 + 1) as u32,
                            },
                        );
                        words.push(self.pack_u16_pair_to_u32(lo, hi, out));
                    }
                    Ok(Some((len * 16, words)))
                }
                (AirType::Half, 2) => {
                    let w = if self.use_native_f16() {
                        self.emit_expr(
                            out,
                            naga::Expression::Bitcast {
                                expr: val,
                                ty: self.ty_u32,
                            },
                        )
                    } else {
                        self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Pack2x16float,
                                arg: val,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        )
                    };
                    Ok(Some((32, vec![w])))
                }
                (AirType::Half, 4 | 8) => {
                    let num_words = (len / 2) as usize;
                    let mut words = Vec::with_capacity(num_words);
                    for wi in 0..num_words {
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2) as u32,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2 + 1) as u32,
                            },
                        );
                        let w = if self.use_native_f16() {
                            let ty_v2h = self.ensure_ty_vec2_f16();
                            let pair = self.emit_expr(
                                out,
                                naga::Expression::Compose {
                                    ty: ty_v2h,
                                    components: vec![lo, hi],
                                },
                            );
                            self.emit_expr(
                                out,
                                naga::Expression::Bitcast {
                                    expr: pair,
                                    ty: self.ty_u32,
                                },
                            )
                        } else {
                            let pair = self.emit_expr(
                                out,
                                naga::Expression::Compose {
                                    ty: self.ty_vec2_f32,
                                    components: vec![lo, hi],
                                },
                            );
                            self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Pack2x16float,
                                    arg: pair,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            )
                        };
                        words.push(w);
                    }
                    Ok(Some((len * 16, words)))
                }
                (AirType::BFloat, 2 | 4 | 8) => {
                    let num_words = (len / 2) as usize;
                    let mut words = Vec::with_capacity(num_words);
                    for wi in 0..num_words {
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2) as u32,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: (wi * 2 + 1) as u32,
                            },
                        );
                        let lo_u16 = self.f32_to_bf16_u16_expr(lo, out);
                        let hi_u16 = self.f32_to_bf16_u16_expr(hi, out);
                        words.push(self.pack_u16_pair_to_u32(lo_u16, hi_u16, out));
                    }
                    Ok(Some((len * 16, words)))
                }
                (AirType::Int(32), 2..=4) => {
                    let mut words = Vec::with_capacity(len as usize);
                    for i in 0..len {
                        words.push(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: i,
                            },
                        ));
                    }
                    Ok(Some((len * 32, words)))
                }
                (AirType::Float, 2..=4) => {
                    let mut words = Vec::with_capacity(len as usize);
                    for i in 0..len {
                        let lane = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: i,
                            },
                        );
                        words.push(self.bitcast_kind(lane, naga::ScalarKind::Uint, out));
                    }
                    Ok(Some((len * 32, words)))
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    pub(super) fn unpack_u32_words_to_value(
        &mut self,
        words: &[naga::Handle<naga::Expression>],
        total_bits: u32,
        dst_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        match self.air.get_type(dst_ty)?.clone() {
            AirType::Int(8) if total_bits == 8 => Ok(Some(self.mask_u32_bits(words[0], 8, out))),
            AirType::Int(16) if total_bits == 16 => Ok(Some(self.mask_u32_bits(words[0], 16, out))),
            AirType::Half if total_bits == 16 => {
                let unpacked = if self.use_native_f16() {
                    let ty_v2h = self.ensure_ty_vec2_f16();
                    self.emit_expr(
                        out,
                        naga::Expression::Bitcast {
                            expr: words[0],
                            ty: ty_v2h,
                        },
                    )
                } else {
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Unpack2x16float,
                            arg: words[0],
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    )
                };
                Ok(Some(self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: unpacked,
                        index: 0,
                    },
                )))
            }
            AirType::BFloat if total_bits == 16 => {
                Ok(Some(self.bf16_u16_to_f32_expr(words[0], out)))
            }
            AirType::Int(32) if total_bits == 32 => Ok(Some(words[0])),
            AirType::Float if total_bits == 32 => {
                Ok(Some(self.bitcast_kind(words[0], naga::ScalarKind::Float, out)))
            }
            AirType::Vector { elem, len } => match (self.air.get_type(elem)?.clone(), len) {
                (AirType::Int(8), 2 | 4 | 8) if total_bits == len * 8 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let mut comps = Vec::with_capacity(len as usize);
                    for i in 0..len {
                        let w = words[(i / 4) as usize];
                        let sh = (i % 4) * 8;
                        let s = if sh == 0 {
                            w
                        } else {
                            let sh_lit =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sh)));
                            self.emit_expr(
                                out,
                                naga::Expression::Binary {
                                    op: naga::BinaryOperator::ShiftRight,
                                    left: w,
                                    right: sh_lit,
                                },
                            )
                        };
                        comps.push(self.mask_u32_bits(s, 8, out));
                    }
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: comps,
                        },
                    )))
                }
                (AirType::Int(16), 2 | 4 | 8) if total_bits == len * 16 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                    let mut comps = Vec::with_capacity(len as usize);
                    for &w in words {
                        let lo = self.mask_u32_bits(w, 16, out);
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: w,
                                right: c16,
                            },
                        );
                        comps.push(lo);
                        comps.push(hi);
                    }
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: comps,
                        },
                    )))
                }
                (AirType::Half, 2) if total_bits == 32 => {
                    if self.use_native_f16() {
                        let ty_v2h = self.ensure_ty_vec2_f16();
                        Ok(Some(self.emit_expr(
                            out,
                            naga::Expression::Bitcast {
                                expr: words[0],
                                ty: ty_v2h,
                            },
                        )))
                    } else {
                        Ok(Some(self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Unpack2x16float,
                                arg: words[0],
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        )))
                    }
                }
                (AirType::Half, 4 | 8) if total_bits == len * 16 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let mut comps = Vec::with_capacity(len as usize);
                    for &w in words {
                        let pair = if self.use_native_f16() {
                            let ty_v2h = self.ensure_ty_vec2_f16();
                            self.emit_expr(
                                out,
                                naga::Expression::Bitcast {
                                    expr: w,
                                    ty: ty_v2h,
                                },
                            )
                        } else {
                            self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun: naga::MathFunction::Unpack2x16float,
                                    arg: w,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                },
                            )
                        };
                        comps.push(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: pair,
                                index: 0,
                            },
                        ));
                        comps.push(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: pair,
                                index: 1,
                            },
                        ));
                    }
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: comps,
                        },
                    )))
                }
                (AirType::BFloat, 2 | 4 | 8) if total_bits == len * 16 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                    let mut comps = Vec::with_capacity(len as usize);
                    for &w in words {
                        let lo_u16 = self.mask_u32_bits(w, 16, out);
                        let hi_u16 = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: w,
                                right: c16,
                            },
                        );
                        comps.push(self.bf16_u16_to_f32_expr(lo_u16, out));
                        comps.push(self.bf16_u16_to_f32_expr(hi_u16, out));
                    }
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: comps,
                        },
                    )))
                }
                (AirType::Int(32), 2..=4) if total_bits == len * 32 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: words.to_vec(),
                        },
                    )))
                }
                (AirType::Float, 2..=4) if total_bits == len * 32 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let comps = words
                        .iter()
                        .map(|&w| self.bitcast_kind(w, naga::ScalarKind::Float, out))
                        .collect();
                    Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: d_nty,
                            components: comps,
                        },
                    )))
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    pub(super) fn emit_value_bitcast(
        &mut self,
        src: naga::Handle<naga::Expression>,
        src_ty: TypeId,
        dst_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let st = self.air.get_type(src_ty)?.clone();
        let dt = self.air.get_type(dst_ty)?.clone();
        if st == dt {
            return Ok(src);
        }
        match (&st, &dt) {
            (AirType::Int(32), AirType::Float) => {
                return Ok(self.bitcast_kind(src, naga::ScalarKind::Float, out));
            }
            (AirType::Float, AirType::Int(32)) => {
                return Ok(self.bitcast_kind(src, naga::ScalarKind::Uint, out));
            }
            (AirType::Int(64), _) => {
                let (lo, hi) = if self.use_native_i64() {
                    self.split_u64_to_u32_pair(src, out)
                } else {
                    (
                        src,
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))),
                    )
                };
                if let Some(unpacked) =
                    self.unpack_u32_words_to_value(&[lo, hi], 64, dst_ty, out)?
                {
                    return Ok(unpacked);
                }
            }
            (_, AirType::Int(64)) => {
                if let Some((64, words)) = self.pack_value_to_u32_words(src, src_ty, out)? {
                    if self.use_native_i64() {
                        return Ok(self.combine_u32_pair_to_u64(words[0], words[1], out));
                    }
                    return Ok(words[0]);
                }
            }
            (AirType::Vector { elem: se, len: sl }, AirType::Vector { elem: de, len: dl })
                if sl == dl =>
            {
                let st_e = self.air.get_type(*se)?.clone();
                let dt_e = self.air.get_type(*de)?.clone();
                match (&st_e, &dt_e) {
                    (AirType::Int(32), AirType::Float) => {
                        return Ok(self.bitcast_kind(src, naga::ScalarKind::Float, out));
                    }
                    (AirType::Float, AirType::Int(32)) => {
                        return Ok(self.bitcast_kind(src, naga::ScalarKind::Uint, out));
                    }
                    _ => {
                        let s_nty = self.lower_value_type(src_ty)?;
                        let d_nty = self.lower_value_type(dst_ty)?;
                        if s_nty == d_nty {
                            return Ok(src);
                        }
                        if *sl <= 4 {
                            let mut comps = Vec::with_capacity(*sl as usize);
                            for i in 0..*sl {
                                let lane = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: src,
                                        index: i,
                                    },
                                );
                                comps.push(self.emit_value_bitcast(lane, *se, *de, out)?);
                            }
                            return Ok(self.emit_expr(
                                out,
                                naga::Expression::Compose {
                                    ty: d_nty,
                                    components: comps,
                                },
                            ));
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some((bits, words)) = self.pack_value_to_u32_words(src, src_ty, out)? {
            if let Some(unpacked) = self.unpack_u32_words_to_value(&words, bits, dst_ty, out)? {
                return Ok(unpacked);
            }
        }

        // Fallback when Naga lowered types already match.
        let s_nty = self.lower_value_type(src_ty)?;
        let d_nty = self.lower_value_type(dst_ty)?;
        if s_nty == d_nty {
            Ok(src)
        } else {
            Err(AirError::Lower(format!(
                "unsupported bitcast from {st:?} to {dt:?}"
            )))
        }
    }
}
