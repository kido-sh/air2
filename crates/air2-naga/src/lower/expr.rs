// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Entry-point builtin adapters and core AIR instruction, arithmetic, comparison, and cast lowering.

use air2_core::air_ir::{
    AirBuiltin, AirInst, AirType, BinOp, CastOp, CmpPred, TypeId, UnOp, ValueId,
};
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderArgKind;

use super::{
    add_type, to_vec_size, ByteOffset, LowerCtx, PtrBase, PtrInfo, F32_ABS_MASK, F32_EXP_MASK,
    U16_MASK,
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
            let ty_i32 = add_type(
                &mut self.module,
                naga::TypeInner::Scalar(naga::Scalar::I32),
                None,
            );
            let ty_vec2_i32 = add_type(
                &mut self.module,
                naga::TypeInner::Vector {
                    size: naga::VectorSize::Bi,
                    scalar: naga::Scalar::I32,
                },
                None,
            );
            let zero_i32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
            let coord_zero = self.add_pre_emit(naga::Expression::ZeroValue(ty_vec2_i32));
            let _ = ty_i32;
            for pci in pending_colors {
                let img = self.add_pre_emit(naga::Expression::GlobalVariable(pci.global));
                let loaded = self.emit_expr(
                    out,
                    naga::Expression::ImageLoad {
                        image: img,
                        coordinate: coord_zero,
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
                    if let Some(&ppv) = self.ptr_phi_vars.get(result) {
                        let offset = if let Some(c) = ppv.const_offset {
                            ByteOffset::Const(c)
                        } else {
                            let ptr =
                                self.add_pre_emit(naga::Expression::LocalVariable(ppv.offset_var));
                            let off = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
                            if ppv.word_aligned {
                                ByteOffset::WordDynamic(off)
                            } else {
                                ByteOffset::Dynamic(off)
                            }
                        };
                        let tag = ppv.tag_var.map(|tv| {
                            let tptr = self.add_pre_emit(naga::Expression::LocalVariable(tv));
                            self.emit_expr(out, naga::Expression::Load { pointer: tptr })
                        });
                        if let Some(top) = self.ptr_scope_stack.last_mut() {
                            top.insert(
                                *result,
                                PtrInfo {
                                    base: ppv.base,
                                    offset,
                                    tag,
                                },
                            );
                        }
                    }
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
                result, ty, ptr, ..
            } => {
                let pinfo = self.eval_ptr(*ptr, out)?;
                if matches!(self.air.get_type(*ty)?, AirType::Pointer { .. }) {
                    if matches!(pinfo.base, PtrBase::Multi(_)) {
                        return Err(AirError::Lower(
                            "loading a pointer value through a multi-origin pointer is unsupported"
                                .to_string(),
                        ));
                    }
                    let slot_off = match pinfo.offset {
                        ByteOffset::Const(c) => Some(c),
                        ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
                    };
                    let loaded_base = match pinfo.base {
                        PtrBase::Local { local } => {
                            let lookup_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                                None
                            } else {
                                slot_off
                            };
                            self.alloca_stored_ptr_base
                                .get(&(local, lookup_off))
                                .copied()
                                .or_else(|| self.ptr_bases.get(result).copied())
                                .unwrap_or(PtrBase::Null)
                        }
                        _ => self.ptr_bases.get(result).copied().unwrap_or(PtrBase::Null),
                    };
                    let const_slot_off = match (pinfo.base, slot_off) {
                        (PtrBase::Local { local }, Some(so))
                            if !self.alloca_dyn_ptr_accesses.contains(&local)
                                && !self.alloca_clobbered_locals.contains(&local) =>
                        {
                            match self.alloca_stored_ptr_off.get(&(local, so)) {
                                Some(&super::ConstOffset::Const(c)) => Some(c),
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let loaded_offset = if let Some(c) = const_slot_off {
                        ByteOffset::Const(c)
                    } else {
                        let off = self.load_u32_word(pinfo, out)?;
                        if self.ptr_align4.contains(result) {
                            let w = self.offset_to_word_u32_expr(ByteOffset::Dynamic(off), out);
                            ByteOffset::WordDynamic(w)
                        } else {
                            ByteOffset::Dynamic(off)
                        }
                    };
                    let loaded_ptr = if let PtrBase::Multi(id) = loaded_base {
                        let tag_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                        let tag = self.load_u32_word(tag_p, out)?;
                        PtrInfo::multi(id, loaded_offset, tag)
                    } else {
                        PtrInfo::single(loaded_base, loaded_offset)
                    };
                    self.bind_ptr(*result, loaded_ptr, out)?;
                } else if matches!(self.air.get_type(*ty)?, AirType::Int(64))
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
                        self.collect_agg_ptr_field_offsets(
                            *ty,
                            &mut Vec::new(),
                            0,
                            0,
                            &mut ptr_fields,
                        );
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
                        if let PtrBase::Local { local } = pinfo.base {
                            let is_dyn = self.alloca_dyn_ptr_accesses.contains(&local);
                            let base_off = match pinfo.offset {
                                ByteOffset::Const(c) => Some(c),
                                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => None,
                            };
                            for (path, field_off) in ptr_fields {
                                let key = if is_dyn {
                                    (local, None)
                                } else if let Some(c) = base_off {
                                    (local, Some(c.wrapping_add(field_off)))
                                } else {
                                    (local, None)
                                };
                                if let Some(&PtrBase::Multi(id)) =
                                    self.alloca_stored_ptr_base.get(&key)
                                {
                                    let mut cur = val;
                                    for &idx in &path {
                                        cur = self.emit_expr(
                                            out,
                                            naga::Expression::AccessIndex {
                                                base: cur,
                                                index: idx,
                                            },
                                        );
                                    }
                                    let tag_p = self.add_byte_offset(
                                        pinfo,
                                        ByteOffset::Const(field_off.wrapping_add(4)),
                                        out,
                                    );
                                    let tag = self.load_u32_word(tag_p, out)?;
                                    if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
                                        top.insert(
                                            (*result, path),
                                            PtrInfo::multi(id, ByteOffset::Dynamic(cur), tag),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            AirInst::Store { ptr, val, .. } => {
                let pinfo = self.eval_ptr(*ptr, out)?;
                let val_ty = self.air.resolve_value(self.func, *val)?.ty;
                if matches!(self.air.get_type(val_ty)?, AirType::Pointer { .. }) {
                    if matches!(pinfo.base, PtrBase::Multi(_)) {
                        return Err(AirError::Lower(
                            "storing a pointer value through a multi-origin pointer is unsupported"
                                .to_string(),
                        ));
                    }
                    let stored_ptr = self.eval_ptr(*val, out)?;
                    let slot_base = if let PtrBase::Local { local } = pinfo.base {
                        let slot_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                            None
                        } else {
                            match pinfo.offset {
                                ByteOffset::Const(c) => Some(c),
                                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => {
                                    self.mark_alloca_dyn_ptr_access(local)?;
                                    None
                                }
                            }
                        };
                        let key = (local, slot_off);
                        let existing = self.alloca_stored_ptr_base.get(&key).copied();
                        let merged = if self.is_undef_or_poison(*val) {
                            existing.unwrap_or(PtrBase::Null)
                        } else if let Some(prev) = existing {
                            self.merge_ptr_bases(prev, stored_ptr.base)?
                        } else {
                            stored_ptr.base
                        };
                        self.alloca_stored_ptr_base.insert(key, merged);
                        Some(merged)
                    } else if matches!(stored_ptr.base, PtrBase::Multi(_)) {
                        return Err(AirError::Lower(
                            "storing multi-origin pointer into non-local memory is unsupported"
                                .to_string(),
                        ));
                    } else {
                        None
                    };
                    let off = self.offset_to_u32_expr(stored_ptr.offset, out);
                    self.store_u32_word(pinfo, off, out)?;
                    if let Some(sb @ PtrBase::Multi(_)) = slot_base {
                        let tag = self.remap_ptr_tag_to_base(stored_ptr, sb, *val, out)?;
                        let tag_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                        self.store_u32_word(tag_p, tag, out)?;
                    }
                } else if matches!(self.air.get_type(val_ty)?, AirType::Int(64)) {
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
                    ) {
                        self.collect_agg_ptr_field_offsets(
                            val_ty,
                            &mut Vec::new(),
                            0,
                            0,
                            &mut ptr_fields,
                        );
                    }
                    if !ptr_fields.is_empty() {
                        if matches!(pinfo.base, PtrBase::Multi(_)) {
                            return Err(AirError::Lower(
                                "storing a pointer-bearing aggregate through a multi-origin pointer is unsupported"
                                    .to_string(),
                            ));
                        }
                        if !matches!(pinfo.base, PtrBase::Local { .. }) {
                            for (path, _) in &ptr_fields {
                                let is_multi = self
                                    .lookup_agg_ptr(*val, path)
                                    .is_some_and(|fp| matches!(fp.base, PtrBase::Multi(_)))
                                    || self
                                        .agg_ptr_bases
                                        .get(&(*val, path.clone()))
                                        .is_some_and(|b| matches!(b, PtrBase::Multi(_)));
                                if is_multi {
                                    return Err(AirError::Lower(
                                        "storing aggregate containing multi-origin pointer into non-local memory is unsupported"
                                            .to_string(),
                                    ));
                                }
                            }
                        }
                    }
                    let rhs = self.eval_value(*val, out)?;
                    self.emit_mem_store(pinfo, val_ty, rhs, out, 0)?;
                    if !ptr_fields.is_empty() {
                        if let PtrBase::Local { local } = pinfo.base {
                            let base_off = if self.alloca_dyn_ptr_accesses.contains(&local) {
                                None
                            } else {
                                match pinfo.offset {
                                    ByteOffset::Const(c) => Some(c),
                                    ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => {
                                        self.mark_alloca_dyn_ptr_access(local)?;
                                        None
                                    }
                                }
                            };
                            for (path, field_off) in ptr_fields {
                                let key = match base_off {
                                    Some(c) => (local, Some(c.wrapping_add(field_off))),
                                    None => (local, None),
                                };
                                let Some(sb @ PtrBase::Multi(_)) =
                                    self.alloca_stored_ptr_base.get(&key).copied()
                                else {
                                    continue;
                                };
                                let tag = if let Some(fp) = self.lookup_agg_ptr(*val, &path) {
                                    self.remap_ptr_tag_to_base(fp, sb, *val, out)?
                                } else if let Some(&fb) =
                                    self.agg_ptr_bases.get(&(*val, path.clone()))
                                {
                                    if matches!(fb, PtrBase::Multi(_)) {
                                        return Err(AirError::Lower(
                                            "storing aggregate containing multi-origin pointer without runtime tag is unsupported"
                                                .to_string(),
                                        ));
                                    }
                                    self.remap_ptr_tag_to_base(
                                        PtrInfo::single(fb, ByteOffset::Const(0)),
                                        sb,
                                        *val,
                                        out,
                                    )?
                                } else if self.is_undef_or_poison(*val) {
                                    continue;
                                } else {
                                    self.remap_ptr_tag_to_base(
                                        PtrInfo::single(PtrBase::Null, ByteOffset::Const(0)),
                                        sb,
                                        *val,
                                        out,
                                    )?
                                };
                                let tag_p = self.add_byte_offset(
                                    pinfo,
                                    ByteOffset::Const(field_off.wrapping_add(4)),
                                    out,
                                );
                                self.store_u32_word(tag_p, tag, out)?;
                            }
                        }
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
                if matches!(self.air.get_type(*ty)?, AirType::Int(64)) {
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
                } else if matches!(self.air.get_type(op_ty)?, AirType::Int(64)) {
                    let l_lo = self.eval_value(*lhs, out)?;
                    let r_lo = self.eval_value(*rhs, out)?;
                    let l_hi = self.eval_i64_hi_opt(*lhs, out)?;
                    let r_hi = self.eval_i64_hi_opt(*rhs, out)?;
                    if l_hi.is_some() || r_hi.is_some() {
                        let c0 = self
                            .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        self.emit_i64_cmp(
                            *pred,
                            l_lo,
                            l_hi.unwrap_or(c0),
                            r_lo,
                            r_hi.unwrap_or(c0),
                            out,
                        )?
                    } else {
                        // Both upper 32-bit halves are statically zero, so both 64-bit
                        // operands lie in [0, 2^32 - 1] and signed 64-bit ordering is
                        // identical to unsigned 32-bit ordering.
                        let u32_pred = match *pred {
                            CmpPred::ISlt => CmpPred::IUlt,
                            CmpPred::ISle => CmpPred::IUle,
                            CmpPred::ISgt => CmpPred::IUgt,
                            CmpPred::ISge => CmpPred::IUge,
                            other => other,
                        };
                        self.emit_cmp(u32_pred, op_ty, l_lo, r_lo, out)?
                    }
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
                    if self.is_undef_or_poison(*true_val) && !self.is_undef_or_poison(*false_val) {
                        let pf = self.eval_ptr(*false_val, out)?;
                        self.bind_ptr(*result, pf, out)?;
                    } else if self.is_undef_or_poison(*false_val)
                        && !self.is_undef_or_poison(*true_val)
                    {
                        let pt = self.eval_ptr(*true_val, out)?;
                        self.bind_ptr(*result, pt, out)?;
                    } else {
                        let pt = self.eval_ptr(*true_val, out)?;
                        let pf = self.eval_ptr(*false_val, out)?;
                        let c = self.eval_bool(*cond, out)?;
                        let new_offset = match (pt.offset, pf.offset) {
                            (ByteOffset::Const(a), ByteOffset::Const(b)) if a == b => {
                                ByteOffset::Const(a)
                            }
                            _ => {
                                let both_w = self.ptr_align4.contains(result)
                                    || (Self::offset_is_word_aligned(pt.offset)
                                        && Self::offset_is_word_aligned(pf.offset));
                                let (ot, of) = if both_w {
                                    (
                                        self.offset_to_word_u32_expr(pt.offset, out),
                                        self.offset_to_word_u32_expr(pf.offset, out),
                                    )
                                } else {
                                    (
                                        self.offset_to_u32_expr(pt.offset, out),
                                        self.offset_to_u32_expr(pf.offset, out),
                                    )
                                };
                                let sel_off = self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: c,
                                        accept: ot,
                                        reject: of,
                                    },
                                );
                                if both_w {
                                    ByteOffset::WordDynamic(sel_off)
                                } else {
                                    ByteOffset::Dynamic(sel_off)
                                }
                            }
                        };
                        if pt.base == pf.base && !matches!(pt.base, PtrBase::Multi(_)) {
                            self.bind_ptr(*result, PtrInfo::single(pt.base, new_offset), out)?;
                        } else {
                            let merged_base = self.merge_ptr_bases(pt.base, pf.base)?;
                            let pinfo = if let PtrBase::Multi(id) = merged_base {
                                let t_tag =
                                    self.remap_ptr_tag_to_base(pt, merged_base, *true_val, out)?;
                                let f_tag =
                                    self.remap_ptr_tag_to_base(pf, merged_base, *false_val, out)?;
                                let sel_tag = self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: c,
                                        accept: t_tag,
                                        reject: f_tag,
                                    },
                                );
                                PtrInfo::multi(id, new_offset, sel_tag)
                            } else {
                                PtrInfo::single(merged_base, new_offset)
                            };
                            self.bind_ptr(*result, pinfo, out)?;
                        }
                    }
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
                    if matches!(self.air.get_type(*ty)?, AirType::Int(64)) {
                        let t_hi = self.eval_i64_hi_opt(*true_val, out)?;
                        let f_hi = self.eval_i64_hi_opt(*false_val, out)?;
                        if t_hi.is_some() || f_hi.is_some() {
                            let c0 = self
                                .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                            let hi_v = self.emit_expr(
                                out,
                                naga::Expression::Select {
                                    condition: c,
                                    accept: t_hi.unwrap_or(c0),
                                    reject: f_hi.unwrap_or(c0),
                                },
                            );
                            self.bind_val_i64(*result, v, Some(hi_v), out);
                        } else {
                            self.bind_val(*result, v, out);
                        }
                    } else {
                        self.bind_val(*result, v, out);
                    }
                }
            }
            AirInst::ExtractElement {
                result,
                vec,
                index,
                ..
            } => {
                let vec_ty = self.air.resolve_value(self.func, *vec)?.ty;
                let v = self.eval_value(*vec, out)?;
                let elem = if self.is_simdgroup_mat_type(vec_ty) {
                    if let Some(ci) = self.const_u32(*index) {
                        if ci < 2 {
                            self.emit_expr(
                                out,
                                naga::Expression::AccessIndex { base: v, index: ci },
                            )
                        } else {
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
                        }
                    } else {
                        let idx = self.eval_value(*index, out)?;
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
                    }
                } else if let Some(ci) = self.const_u32(*index) {
                    self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: v, index: ci },
                    )
                } else {
                    let raw_idx = self.eval_value(*index, out)?;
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
                let eff_len = if self.is_simdgroup_mat_type(*ty) {
                    2
                } else {
                    *len
                };
                let nty = self.lower_value_type(*ty)?;
                let base_v = self.eval_value(*vec, out)?;
                let ins_e = self.eval_value(*elem, out)?;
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
                    let raw_idx = self.eval_value(*index, out)?;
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
                            if let Some(idx) = m {
                                if idx < v1_eff_len {
                                    comps.push(self.emit_expr(
                                        out,
                                        naga::Expression::AccessIndex {
                                            base: a,
                                            index: idx,
                                        },
                                    ));
                                } else if idx >= *len1 && idx < two_len1 && (idx - *len1) < v1_eff_len {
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
                                comps.push(
                                    self.add_pre_emit(naga::Expression::ZeroValue(elem_nty)),
                                );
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
                    let pinfo = if let Some(p) = self.lookup_agg_ptr(*agg, indices) {
                        p
                    } else {
                        let base = self
                            .agg_ptr_bases
                            .get(&(*agg, indices.clone()))
                            .copied()
                            .or_else(|| self.ptr_bases.get(result).copied())
                            .unwrap_or(PtrBase::Null);
                        let offset = if matches!(
                            base,
                            PtrBase::Texture { .. }
                                | PtrBase::Sampler { .. }
                                | PtrBase::Null
                                | PtrBase::DisabledFc
                                | PtrBase::FuncConst(_)
                        ) {
                            ByteOffset::Const(0)
                        } else {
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
                            if self.ptr_align4.contains(result) {
                                ByteOffset::WordDynamic(
                                    self.offset_to_word_u32_expr(ByteOffset::Dynamic(cur), out),
                                )
                            } else {
                                ByteOffset::Dynamic(cur)
                            }
                        };
                        if matches!(base, PtrBase::Multi(_)) {
                            return Err(AirError::Lower(
                                "multi-origin pointer in cross-block aggregate is unsupported"
                                    .to_string(),
                            ));
                        }
                        PtrInfo::single(base, offset)
                    };
                    self.bind_ptr(*result, pinfo, out)?;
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
                } else {
                    let v = self.eval_value(*val, out)?;
                    self.bind_val(*result, v, out);
                    self.propagate_agg_ptr_on_extract(*val, &[], *result);
                }
            }
            AirInst::AtomicRmw {
                result,
                op,
                ptr,
                val,
                ..
            } => {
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

    fn lookup_agg_ptr(&self, agg: ValueId, indices: &[u32]) -> Option<PtrInfo> {
        for scope in self.agg_ptr_scope_stack.iter().rev() {
            if let Some(&p) = scope.get(&(agg, indices.to_vec())) {
                return Some(p);
            }
        }
        None
    }

    fn collect_agg_ptrs_in_scope(&self, agg: ValueId) -> Vec<(Vec<u32>, PtrInfo)> {
        let mut merged: std::collections::BTreeMap<Vec<u32>, PtrInfo> =
            std::collections::BTreeMap::new();
        for scope in &self.agg_ptr_scope_stack {
            for ((vid, path), &pinfo) in scope {
                if *vid == agg {
                    merged.insert(path.clone(), pinfo);
                }
            }
        }
        merged.into_iter().collect()
    }

    fn propagate_agg_ptr_on_insert(
        &mut self,
        agg: ValueId,
        elem: ValueId,
        indices: &[u32],
        result: ValueId,
        inserted_ptr: Option<PtrInfo>,
    ) {
        let inherited = self.collect_agg_ptrs_in_scope(agg);
        let elem_subs = self.collect_agg_ptrs_in_scope(elem);
        if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
            for (path, pinfo) in inherited {
                if !path.starts_with(indices) {
                    top.insert((result, path), pinfo);
                }
            }
            if let Some(pinfo) = inserted_ptr {
                top.insert((result, indices.to_vec()), pinfo);
            }
            for (sub, pinfo) in elem_subs {
                let mut full = indices.to_vec();
                full.extend_from_slice(&sub);
                top.insert((result, full), pinfo);
            }
        }
    }

    fn propagate_agg_ptr_on_extract(&mut self, agg: ValueId, indices: &[u32], result: ValueId) {
        let inherited = self.collect_agg_ptrs_in_scope(agg);
        if let Some(top) = self.agg_ptr_scope_stack.last_mut() {
            for (path, pinfo) in inherited {
                if path.starts_with(indices) {
                    top.insert((result, path[indices.len()..].to_vec()), pinfo);
                }
            }
        }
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

    /// Lower a 64-bit integer binary operation using split `(low: u32, high: Option<u32>)`
    /// halves so 64-bit shifts (`>> 32u`, `<< 32u`, dynamic shifts), bitwise masks, and
    /// additions/subtractions preserve exact 64-bit semantics on both SPIR-V and WGSL without
    /// requiring native 64-bit integer capabilities.
    pub(super) fn emit_i64_binop(
        &mut self,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        out: &mut naga::Block,
    ) -> Result<
        (
            naga::Handle<naga::Expression>,
            Option<naga::Handle<naga::Expression>>,
        ),
        AirError,
    > {
        let l_lo = self.eval_value(lhs, out)?;
        let l_hi = self.eval_i64_hi_opt(lhs, out)?;

        match op {
            BinOp::LShr => {
                if let Some(c) = self.const_u64(rhs) {
                    if c == 0 {
                        return Ok((l_lo, l_hi));
                    }
                    if c >= 64 {
                        let c0 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        return Ok((c0, None));
                    }
                    if c == 32 {
                        let lo_r = match l_hi {
                            Some(hi) => hi,
                            None => self
                                .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))),
                        };
                        return Ok((lo_r, None));
                    }
                    if c > 32 {
                        let Some(hi) = l_hi else {
                            let c0 = self
                                .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                            return Ok((c0, None));
                        };
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            (c - 32) as u32,
                        )));
                        let lo_r = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: hi,
                                right: sh,
                            },
                        );
                        return Ok((lo_r, None));
                    }
                    // 1 <= c < 32
                    let sh = self
                        .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c as u32)));
                    let lo_sh = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: l_lo,
                            right: sh,
                        },
                    );
                    if let Some(hi) = l_hi {
                        let inv_sh = self.add_pre_emit(naga::Expression::Literal(
                            naga::Literal::U32((32 - c) as u32),
                        ));
                        let carry = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftLeft,
                                left: hi,
                                right: inv_sh,
                            },
                        );
                        let lo_r = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::InclusiveOr,
                                left: lo_sh,
                                right: carry,
                            },
                        );
                        let hi_r = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: hi,
                                right: sh,
                            },
                        );
                        return Ok((lo_r, Some(hi_r)));
                    }
                    return Ok((lo_sh, None));
                }

                // Dynamic shift count `r` (0..63).
                let r_lo = self.eval_value(rhs, out)?;
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
                let s_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: r_lo,
                        right: c31,
                    },
                );
                let is_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::GreaterEqual,
                        left: r_lo,
                        right: c32,
                    },
                );
                let lo_sh = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: l_lo,
                        right: s_lo,
                    },
                );
                let Some(hi) = l_hi else {
                    let lo_r = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: is_hi,
                            accept: c0,
                            reject: lo_sh,
                        },
                    );
                    return Ok((lo_r, None));
                };
                let s_lo_zero = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: s_lo,
                        right: c0,
                    },
                );
                let inv_raw = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Subtract,
                        left: c32,
                        right: s_lo,
                    },
                );
                let inv_s = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: inv_raw,
                        right: c31,
                    },
                );
                let hi_shl = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: hi,
                        right: inv_s,
                    },
                );
                let carry = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: s_lo_zero,
                        accept: c0,
                        reject: hi_shl,
                    },
                );
                let low_part = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo_sh,
                        right: carry,
                    },
                );
                let hi_part = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: hi,
                        right: s_lo,
                    },
                );
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: hi_part,
                        reject: low_part,
                    },
                );
                let hi_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: c0,
                        reject: hi_part,
                    },
                );
                Ok((lo_r, Some(hi_r)))
            }
            BinOp::AShr => {
                let Some(hi) = l_hi else {
                    // Upper 32 bits are 0, so sign bit 63 is 0 -> identical to logical shift.
                    return self.emit_i64_binop(BinOp::LShr, lhs, rhs, out);
                };
                let hi_s = self.bitcast_kind(hi, naga::ScalarKind::Sint, out);
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                let sign_s = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: hi_s,
                        right: c31,
                    },
                );
                let sign_fill = self.bitcast_kind(sign_s, naga::ScalarKind::Uint, out);

                if let Some(c) = self.const_u64(rhs) {
                    if c == 0 {
                        return Ok((l_lo, Some(hi)));
                    }
                    if c >= 64 {
                        return Ok((sign_fill, Some(sign_fill)));
                    }
                    if c == 32 {
                        return Ok((hi, Some(sign_fill)));
                    }
                    if c > 32 {
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            (c - 32) as u32,
                        )));
                        let lo_s = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: hi_s,
                                right: sh,
                            },
                        );
                        let lo_r = self.bitcast_kind(lo_s, naga::ScalarKind::Uint, out);
                        return Ok((lo_r, Some(sign_fill)));
                    }
                    let sh = self
                        .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c as u32)));
                    let inv_sh = self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::U32((32 - c) as u32),
                    ));
                    let lo_sh = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: l_lo,
                            right: sh,
                        },
                    );
                    let carry = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftLeft,
                            left: hi,
                            right: inv_sh,
                        },
                    );
                    let lo_r = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: lo_sh,
                            right: carry,
                        },
                    );
                    let hi_sh_s = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: hi_s,
                            right: sh,
                        },
                    );
                    let hi_r = self.bitcast_kind(hi_sh_s, naga::ScalarKind::Uint, out);
                    return Ok((lo_r, Some(hi_r)));
                }

                let r_lo = self.eval_value(rhs, out)?;
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
                let s_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: r_lo,
                        right: c31,
                    },
                );
                let is_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::GreaterEqual,
                        left: r_lo,
                        right: c32,
                    },
                );
                let s_lo_zero = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: s_lo,
                        right: c0,
                    },
                );
                let inv_raw = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Subtract,
                        left: c32,
                        right: s_lo,
                    },
                );
                let inv_s = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: inv_raw,
                        right: c31,
                    },
                );
                let lo_sh = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: l_lo,
                        right: s_lo,
                    },
                );
                let hi_shl = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: hi,
                        right: inv_s,
                    },
                );
                let carry = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: s_lo_zero,
                        accept: c0,
                        reject: hi_shl,
                    },
                );
                let low_part = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo_sh,
                        right: carry,
                    },
                );
                let hi_part_s = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: hi_s,
                        right: s_lo,
                    },
                );
                let hi_part = self.bitcast_kind(hi_part_s, naga::ScalarKind::Uint, out);
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: hi_part,
                        reject: low_part,
                    },
                );
                let hi_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: sign_fill,
                        reject: hi_part,
                    },
                );
                Ok((lo_r, Some(hi_r)))
            }
            BinOp::Shl => {
                if let Some(c) = self.const_u64(rhs) {
                    if c == 0 {
                        return Ok((l_lo, l_hi));
                    }
                    if c >= 64 {
                        let c0 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        return Ok((c0, None));
                    }
                    if c == 32 {
                        let c0 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        return Ok((c0, Some(l_lo)));
                    }
                    if c > 32 {
                        let c0 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            (c - 32) as u32,
                        )));
                        let hi_r = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftLeft,
                                left: l_lo,
                                right: sh,
                            },
                        );
                        return Ok((c0, Some(hi_r)));
                    }
                    let sh = self
                        .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c as u32)));
                    let inv_sh = self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::U32((32 - c) as u32),
                    ));
                    let lo_r = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftLeft,
                            left: l_lo,
                            right: sh,
                        },
                    );
                    let carry = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftRight,
                            left: l_lo,
                            right: inv_sh,
                        },
                    );
                    let hi_r = if let Some(hi) = l_hi {
                        let hi_sh = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftLeft,
                                left: hi,
                                right: sh,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::InclusiveOr,
                                left: hi_sh,
                                right: carry,
                            },
                        )
                    } else {
                        carry
                    };
                    return Ok((lo_r, Some(hi_r)));
                }

                let r_lo = self.eval_value(rhs, out)?;
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
                let s_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: r_lo,
                        right: c31,
                    },
                );
                let is_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::GreaterEqual,
                        left: r_lo,
                        right: c32,
                    },
                );
                let s_lo_zero = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: s_lo,
                        right: c0,
                    },
                );
                let inv_raw = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Subtract,
                        left: c32,
                        right: s_lo,
                    },
                );
                let inv_s = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: inv_raw,
                        right: c31,
                    },
                );
                let lo_shl = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: l_lo,
                        right: s_lo,
                    },
                );
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: c0,
                        reject: lo_shl,
                    },
                );
                let lo_shr = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: l_lo,
                        right: inv_s,
                    },
                );
                let carry = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: s_lo_zero,
                        accept: c0,
                        reject: lo_shr,
                    },
                );
                let hi_when_lo = if let Some(hi) = l_hi {
                    let hi_shl = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ShiftLeft,
                            left: hi,
                            right: s_lo,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: hi_shl,
                            right: carry,
                        },
                    )
                } else {
                    carry
                };
                let hi_r = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_hi,
                        accept: lo_shl,
                        reject: hi_when_lo,
                    },
                );
                Ok((lo_r, Some(hi_r)))
            }
            BinOp::And => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let hi_r = match (l_hi, r_hi) {
                    (Some(h1), Some(h2)) => Some(self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: h1,
                            right: h2,
                        },
                    )),
                    _ => None,
                };
                Ok((lo_r, hi_r))
            }
            BinOp::Or => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let hi_r = match (l_hi, r_hi) {
                    (Some(h1), Some(h2)) => Some(self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: h1,
                            right: h2,
                        },
                    )),
                    (Some(h), None) | (None, Some(h)) => Some(h),
                    (None, None) => None,
                };
                Ok((lo_r, hi_r))
            }
            BinOp::Xor => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ExclusiveOr,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let hi_r = match (l_hi, r_hi) {
                    (Some(h1), Some(h2)) => Some(self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: h1,
                            right: h2,
                        },
                    )),
                    (Some(h), None) | (None, Some(h)) => Some(h),
                    (None, None) => None,
                };
                Ok((lo_r, hi_r))
            }
            BinOp::Add => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let ovf = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Less,
                        left: lo_r,
                        right: l_lo,
                    },
                );
                let carry = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: ovf,
                        accept: c1,
                        reject: c0,
                    },
                );
                let hi_r = match (l_hi, r_hi) {
                    (Some(h1), Some(h2)) => {
                        let hi_sum = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: h1,
                                right: h2,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: hi_sum,
                                right: carry,
                            },
                        )
                    }
                    (Some(h), None) | (None, Some(h)) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: h,
                            right: carry,
                        },
                    ),
                    (None, None) => carry,
                };
                Ok((lo_r, Some(hi_r)))
            }
            BinOp::Sub => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Subtract,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let und = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Less,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let borrow = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: und,
                        accept: c1,
                        reject: c0,
                    },
                );
                let hi_r = match (l_hi, r_hi) {
                    (Some(h1), Some(h2)) => {
                        let hi_diff = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: h1,
                                right: h2,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: hi_diff,
                                right: borrow,
                            },
                        )
                    }
                    (Some(h1), None) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: h1,
                            right: borrow,
                        },
                    ),
                    (None, Some(h2)) => {
                        let hi_diff = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: c0,
                                right: h2,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: hi_diff,
                                right: borrow,
                            },
                        )
                    }
                    (None, None) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: c0,
                            right: borrow,
                        },
                    ),
                };
                Ok((lo_r, Some(hi_r)))
            }
            BinOp::Mul => {
                let r_lo = self.eval_value(rhs, out)?;
                let r_hi = self.eval_i64_hi_opt(rhs, out)?;
                let lo_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                // Exact 32x32 -> 64 upper half via 16-bit split (zero intermediate u32 overflow).
                let c_mask16 =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0xFFFF)));
                let c_16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                let a0 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: l_lo,
                        right: c_mask16,
                    },
                );
                let a1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: l_lo,
                        right: c_16,
                    },
                );
                let b0 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: r_lo,
                        right: c_mask16,
                    },
                );
                let b1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: r_lo,
                        right: c_16,
                    },
                );
                let p00 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: a0,
                        right: b0,
                    },
                );
                let p01 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: a0,
                        right: b1,
                    },
                );
                let p10 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: a1,
                        right: b0,
                    },
                );
                let p11 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: a1,
                        right: b1,
                    },
                );
                let p00_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: p00,
                        right: c_16,
                    },
                );
                let p01_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: p01,
                        right: c_mask16,
                    },
                );
                let p10_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: p10,
                        right: c_mask16,
                    },
                );
                let mid_a = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: p00_hi,
                        right: p01_lo,
                    },
                );
                let mid = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: mid_a,
                        right: p10_lo,
                    },
                );
                let p01_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: p01,
                        right: c_16,
                    },
                );
                let p10_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: p10,
                        right: c_16,
                    },
                );
                let mid_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: mid,
                        right: c_16,
                    },
                );
                let hi_0 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: p11,
                        right: p01_hi,
                    },
                );
                let hi_1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: hi_0,
                        right: p10_hi,
                    },
                );
                let mut hi_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: hi_1,
                        right: mid_hi,
                    },
                );
                if let Some(lh) = l_hi {
                    let cross = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: lh,
                            right: r_lo,
                        },
                    );
                    hi_r = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: hi_r,
                            right: cross,
                        },
                    );
                }
                if let Some(rh) = r_hi {
                    let cross = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: l_lo,
                            right: rh,
                        },
                    );
                    hi_r = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: hi_r,
                            right: cross,
                        },
                    );
                }
                Ok((lo_r, Some(hi_r)))
            }
            _ => {
                let r_lo = self.eval_value(rhs, out)?;
                let ty_id = self.air.resolve_value(self.func, lhs)?.ty;
                let v = self.emit_binop(op, ty_id, l_lo, r_lo, out)?;
                Ok((v, None))
            }
        }
    }

    pub(super) fn emit_i64_cmp(
        &mut self,
        pred: CmpPred,
        l_lo: naga::Handle<naga::Expression>,
        l_hi: naga::Handle<naga::Expression>,
        r_lo: naga::Handle<naga::Expression>,
        r_hi: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match pred {
            CmpPred::IEq => {
                let eq_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let eq_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: l_hi,
                        right: r_hi,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: eq_lo,
                        right: eq_hi,
                    },
                ))
            }
            CmpPred::INe => {
                let ne_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let ne_hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: l_hi,
                        right: r_hi,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: ne_lo,
                        right: ne_hi,
                    },
                ))
            }
            CmpPred::IUlt
            | CmpPred::IUle
            | CmpPred::IUgt
            | CmpPred::IUge
            | CmpPred::ISlt
            | CmpPred::ISle
            | CmpPred::ISgt
            | CmpPred::ISge => {
                let is_signed = matches!(
                    pred,
                    CmpPred::ISlt | CmpPred::ISle | CmpPred::ISgt | CmpPred::ISge
                );
                let (lh, rh) = if is_signed {
                    (
                        self.bitcast_kind(l_hi, naga::ScalarKind::Sint, out),
                        self.bitcast_kind(r_hi, naga::ScalarKind::Sint, out),
                    )
                } else {
                    (l_hi, r_hi)
                };
                let (hi_strict_op, lo_op) = match pred {
                    CmpPred::IUlt | CmpPred::ISlt => {
                        (naga::BinaryOperator::Less, naga::BinaryOperator::Less)
                    }
                    CmpPred::IUle | CmpPred::ISle => (
                        naga::BinaryOperator::Less,
                        naga::BinaryOperator::LessEqual,
                    ),
                    CmpPred::IUgt | CmpPred::ISgt => {
                        (naga::BinaryOperator::Greater, naga::BinaryOperator::Greater)
                    }
                    CmpPred::IUge | CmpPred::ISge => (
                        naga::BinaryOperator::Greater,
                        naga::BinaryOperator::GreaterEqual,
                    ),
                    _ => unreachable!(),
                };
                let hi_cmp = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: hi_strict_op,
                        left: lh,
                        right: rh,
                    },
                );
                let hi_eq = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: lh,
                        right: rh,
                    },
                );
                let lo_cmp = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: lo_op,
                        left: l_lo,
                        right: r_lo,
                    },
                );
                let eq_and_lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: hi_eq,
                        right: lo_cmp,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: hi_cmp,
                        right: eq_and_lo,
                    },
                ))
            }
            _ => Err(AirError::Lower(format!(
                "unsupported 64-bit integer comparison predicate {pred:?}"
            ))),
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
                // WGSL requires shift count < 32 (mask with 31u to prevent Chrome Tint validation error).
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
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
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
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
                let sh_mask = self.splat_u32_like(ty_id, 31, out)?;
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
            let bits = ctx.bitcast_kind(x, naga::ScalarKind::Uint, out);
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
        match op {
            CastOp::AddrSpaceCast => {
                let p = self.eval_ptr(operand, out)?;
                self.bind_ptr(result, p, out)?;
                return Ok(());
            }
            CastOp::BitCast => {
                if matches!(self.air.get_type(dst_ty)?, AirType::Pointer { .. }) {
                    let p = self.eval_ptr(operand, out)?;
                    self.bind_ptr(result, p, out)?;
                    return Ok(());
                }
                let src = self.eval_value(operand, out)?;
                let st = self.air.get_type(src_ty)?.clone();
                let dt = self.air.get_type(dst_ty)?.clone();
                if matches!(st, AirType::Int(64)) && st != dt {
                    let hi = self.eval_i64_hi_or_zero(operand, out)?;
                    if let Some(unpacked) =
                        self.unpack_u32_words_to_value(&[src, hi], 64, dst_ty, out)?
                    {
                        self.bind_val(result, unpacked, out);
                        return Ok(());
                    }
                } else if matches!(dt, AirType::Int(64)) && st != dt {
                    if let Some((64, words)) = self.pack_value_to_u32_words(src, src_ty, out)? {
                        self.bind_val_i64(result, words[0], Some(words[1]), out);
                        return Ok(());
                    }
                }
                let v = self.emit_value_bitcast(src, src_ty, dst_ty, out)?;
                self.bind_val(result, v, out);
                return Ok(());
            }
            CastOp::PtrToInt => {
                let p = self.eval_ptr(operand, out)?;
                let off = self.offset_to_u32_expr(p.offset, out);
                let val = if matches!(self.air.get_type(dst_ty)?, AirType::Int(1)) {
                    let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let bit = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: off,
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
                    off
                };
                self.bind_val(result, val, out);
                return Ok(());
            }
            CastOp::IntToPtr => {
                let off = self.eval_value(operand, out)?;
                self.bind_ptr(
                    result,
                    PtrInfo::single(PtrBase::Null, ByteOffset::Dynamic(off)),
                    out,
                )?;
                return Ok(());
            }
            _ => {}
        }

        let src = self.eval_value(operand, out)?;
        let res = match op {
            CastOp::Trunc => {
                let dst_bits = self.int_elem_bits(dst_ty);
                if dst_bits == Some(1) {
                    let one = self.splat_u32_like(src_ty, 1, out)?;
                    let zero = self.splat_u32_like(src_ty, 0, out)?;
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
                } else {
                    self.mask_narrow_uint(src, dst_ty, out)?
                }
            }
            CastOp::ZExt => {
                if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let one = self.splat_u32_like(dst_ty, 1, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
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
                }
            }
            CastOp::SExt => {
                if self.int_elem_bits(src_ty) == Some(1) {
                    let cond = self.coerce_to_bool_like(src, out);
                    let all_ones = self.splat_u32_like(dst_ty, u32::MAX, out)?;
                    let zero = self.splat_u32_like(dst_ty, 0, out)?;
                    let ext = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: all_ones,
                            reject: zero,
                        },
                    );
                    let res = self.mask_narrow_uint(ext, dst_ty, out)?;
                    if matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                        && self.i64_needs_hi.contains(&result)
                    {
                        self.bind_val_i64(result, res, Some(res), out);
                        return Ok(());
                    }
                    res
                } else {
                    let s = self.as_signed(src, src_ty, out)?;
                    let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                    let res = self.mask_narrow_uint(u, dst_ty, out)?;
                    if matches!(self.air.get_type(dst_ty)?, AirType::Int(64))
                        && self.i64_needs_hi.contains(&result)
                    {
                        let c31 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                        let sign_s = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: s,
                                right: c31,
                            },
                        );
                        let sign_u = self.bitcast_kind(sign_s, naga::ScalarKind::Uint, out);
                        self.bind_val_i64(result, res, Some(sign_u), out);
                        return Ok(());
                    }
                    res
                }
            }
            CastOp::UiToFp => {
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
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: m,
                        target: naga::Scalar::F32,
                    },
                )
            }
            CastOp::SiToFp => {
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
                self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: s,
                        target: naga::Scalar::F32,
                    },
                )
            }
            CastOp::FpToUi => {
                let u = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        target: naga::Scalar::U32,
                    },
                );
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
                let s = self.emit_expr(
                    out,
                    naga::Expression::As {
                        expr: src,
                        target: naga::Scalar::I32,
                    },
                );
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
                    self.mask_narrow_uint(u, dst_ty, out)?
                }
            }
            CastOp::FpTrunc | CastOp::FpExt => {
                // Half/Float/Double are all represented as f32 in universal core WebGPU mode.
                src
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

    fn pack_value_to_u32_words(
        &mut self,
        val: naga::Handle<naga::Expression>,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<Option<PackedBitcastWords>, AirError> {
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(8) => Ok(Some((8, vec![self.mask_u32_bits(val, 8, out)]))),
            AirType::Int(16) => Ok(Some((16, vec![self.mask_u32_bits(val, 16, out)]))),
            AirType::Half => {
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                let v2 = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: self.ty_vec2_f32,
                        components: vec![val, z],
                    },
                );
                let packed = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Pack2x16float,
                        arg: v2,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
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
                    let w = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Pack2x16float,
                            arg: val,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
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
                        let pair = self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: self.ty_vec2_f32,
                                components: vec![lo, hi],
                            },
                        );
                        let w = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Pack2x16float,
                                arg: pair,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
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

    fn unpack_u32_words_to_value(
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
                let unpacked = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: words[0],
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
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
                (AirType::Half, 2) if total_bits == 32 => Ok(Some(self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack2x16float,
                        arg: words[0],
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                ))),
                (AirType::Half, 4 | 8) if total_bits == len * 16 => {
                    let d_nty = self.lower_value_type(dst_ty)?;
                    let mut comps = Vec::with_capacity(len as usize);
                    for &w in words {
                        let pair = self.emit_expr(
                            out,
                            naga::Expression::Math {
                                fun: naga::MathFunction::Unpack2x16float,
                                arg: w,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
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
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                if let Some(unpacked) = self.unpack_u32_words_to_value(&[src, z], 64, dst_ty, out)? {
                    return Ok(unpacked);
                }
            }
            (_, AirType::Int(64)) => {
                if let Some((64, words)) = self.pack_value_to_u32_words(src, src_ty, out)? {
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

    fn emit_ptr_cmp(
        &mut self,
        pred: CmpPred,
        pl: PtrInfo,
        pr: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let map_ordered_op = |p: CmpPred| -> Result<naga::BinaryOperator, AirError> {
            match p {
                CmpPred::IEq => Ok(naga::BinaryOperator::Equal),
                CmpPred::INe => Ok(naga::BinaryOperator::NotEqual),
                CmpPred::IUgt | CmpPred::ISgt => Ok(naga::BinaryOperator::Greater),
                CmpPred::IUge | CmpPred::ISge => Ok(naga::BinaryOperator::GreaterEqual),
                CmpPred::IUlt | CmpPred::ISlt => Ok(naga::BinaryOperator::Less),
                CmpPred::IUle | CmpPred::ISle => Ok(naga::BinaryOperator::LessEqual),
                _ => Err(AirError::Lower(
                    "invalid pointer comparison predicate".to_string(),
                )),
            }
        };

        if !matches!(pl.base, PtrBase::Multi(_)) && !matches!(pr.base, PtrBase::Multi(_)) {
            if pl.base != pr.base {
                return match pred {
                    CmpPred::IEq => Ok(self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(false),
                    ))),
                    CmpPred::INe => Ok(self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(true),
                    ))),
                    _ => Err(AirError::Lower(
                        "ordered pointer comparison across different buffers is unsupported"
                            .to_string(),
                    )),
                };
            }
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let nop = map_ordered_op(pred)?;
            return Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: nop,
                    left: ol,
                    right: or,
                },
            ));
        }

        let l_bases = self.expand_ptr_base(pl.base);
        let r_bases = self.expand_ptr_base(pr.base);
        let mut overlap: Vec<(usize, usize, PtrBase)> = Vec::new();
        for (li, &lb) in l_bases.iter().enumerate() {
            if let Some(ri) = r_bases.iter().position(|&rb| rb == lb) {
                overlap.push((li, ri, lb));
            }
        }
        if overlap.is_empty() {
            return match pred {
                CmpPred::IEq => Ok(self.add_pre_emit(naga::Expression::Literal(
                    naga::Literal::Bool(false),
                ))),
                CmpPred::INe => Ok(self.add_pre_emit(naga::Expression::Literal(
                    naga::Literal::Bool(true),
                ))),
                _ => Err(AirError::Lower(
                    "ordered pointer comparison across different buffers is unsupported".to_string(),
                )),
            };
        }

        if !matches!(pred, CmpPred::IEq | CmpPred::INe) {
            if !overlap.iter().any(|&(_, _, b)| b != PtrBase::Null) {
                return Err(AirError::Lower(
                    "ordered pointer comparison across different buffers is unsupported".to_string(),
                ));
            }
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let nop = map_ordered_op(pred)?;
            return Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: nop,
                    left: ol,
                    right: or,
                },
            ));
        }

        let eq = if pl.base == pr.base {
            let lt = pl.tag.ok_or_else(|| {
                AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
            })?;
            let rt = pr.tag.ok_or_else(|| {
                AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
            })?;
            let same_tag = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: lt,
                    right: rt,
                },
            );
            let ol = self.offset_to_u32_expr(pl.offset, out);
            let or = self.offset_to_u32_expr(pr.offset, out);
            let off_eq = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: ol,
                    right: or,
                },
            );
            let off_match = if let Some(ni) = l_bases.iter().position(|&b| b == PtrBase::Null) {
                let nlit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    ni as u32,
                )));
                let is_null = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: lt,
                        right: nlit,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::LogicalOr,
                        left: is_null,
                        right: off_eq,
                    },
                )
            } else {
                off_eq
            };
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::LogicalAnd,
                    left: same_tag,
                    right: off_match,
                },
            )
        } else {
            let need_off_eq = overlap.iter().any(|&(_, _, b)| b != PtrBase::Null);
            let off_eq = if need_off_eq {
                let ol = self.offset_to_u32_expr(pl.offset, out);
                let or = self.offset_to_u32_expr(pr.offset, out);
                Some(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: ol,
                        right: or,
                    },
                ))
            } else {
                None
            };
            let mut acc: Option<naga::Handle<naga::Expression>> = None;
            let emit_arm_tag_eq = |this: &mut Self,
                                   p: PtrInfo,
                                   arm_idx: usize,
                                   out: &mut naga::Block|
             -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
                if !matches!(p.base, PtrBase::Multi(_)) {
                    return Ok(None);
                }
                let tag = p.tag.ok_or_else(|| {
                    AirError::Lower("internal error: multi-origin pointer missing tag".to_string())
                })?;
                let lit = this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    arm_idx as u32,
                )));
                Ok(Some(this.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: tag,
                        right: lit,
                    },
                )))
            };
            for (li, ri, b) in overlap {
                let lc = emit_arm_tag_eq(self, pl, li, out)?;
                let rc = emit_arm_tag_eq(self, pr, ri, out)?;
                let mut pair = match (lc, rc) {
                    (Some(a), Some(c)) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: a,
                            right: c,
                        },
                    ),
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => self.add_pre_emit(naga::Expression::Literal(
                        naga::Literal::Bool(true),
                    )),
                };
                if b != PtrBase::Null {
                    let oe = off_eq.expect("computed for non-Null overlap");
                    pair = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: pair,
                            right: oe,
                        },
                    );
                }
                acc = Some(match acc {
                    Some(prev) => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalOr,
                            left: prev,
                            right: pair,
                        },
                    ),
                    None => pair,
                });
            }
            acc.unwrap_or_else(|| {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)))
            })
        };

        if pred == CmpPred::INe {
            Ok(self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: eq,
                },
            ))
        } else {
            Ok(eq)
        }
    }

}
