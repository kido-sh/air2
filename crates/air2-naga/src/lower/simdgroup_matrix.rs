// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Three-tier 8x8 Apple `simdgroup_matrix` MMA lowering (CooperativeMatrix, Subgroups, Baseline).

use std::num::NonZeroU32;

use air2_core::air_ir::{AirBuiltin, AirType, TypeId, ValueId};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::error::AirError;

use super::{
    add_type, ByteOffset, LowerCtx, MmaScratchMode, PtrInfo, MMA_DUAL_VEC2S,
    MMA_PP_VEC2S, MMA_SINGLE_VEC2S, MMA_VEC2_BYTES, SG32_BASE_MASK, SG32_LANE_MASK,
    SGM_STAGE_FLOATS, WEBGPU_MIN_WG_MEM,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn is_simdgroup_mat_type(&self, ty_id: TypeId) -> bool {
        self.has_simdgroup_matrix
            && matches!(
                self.air.get_type(ty_id),
                Ok(AirType::Vector { elem, len: 64 })
                    if matches!(
                        self.air.get_type(*elem),
                        Ok(AirType::Float | AirType::Half | AirType::BFloat)
                    )
            )
    }

    pub(super) fn simdgroup_mat_elem_type(&self, ty_id: TypeId) -> Result<(TypeId, u32), AirError> {
        let AirType::Vector { elem, len: 64 } = self.air.get_type(ty_id)? else {
            return Err(AirError::Lower(
                "expected 64-element simdgroup_matrix vector type".to_string(),
            ));
        };
        let elem_bytes = match self.air.get_type(*elem)? {
            AirType::Float => 4u32,
            AirType::Half | AirType::BFloat => 2u32,
            other => {
                return Err(AirError::Lower(format!(
                    "unsupported simdgroup_matrix element type {other:?}"
                )));
            }
        };
        Ok((*elem, elem_bytes))
    }

    /// Compute `(sg_base, lane32, row, col0)` for Apple Silicon's exact 32-lane 8x8 Morton layout.
    ///
    /// On 64-lane AMD wavefronts `sg_base = sg_id & ~31u` isolates each 32-lane simdgroup
    /// independently when shuffling, while `lane32 = sg_id & 31u` indexes within 0..31.
    #[allow(clippy::type_complexity)]
    pub(super) fn emit_sg32_morton_coords(
        &mut self,
        use_subgroup_builtin: bool,
        out: &mut naga::Block,
    ) -> Result<
        (
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
        ),
        AirError,
    > {
        let raw_id = if use_subgroup_builtin {
            self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?
        } else {
            self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?
        };
        let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_LANE_MASK)));
        let c_mask_base =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_BASE_MASK)));
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: raw_id,
                right: c_mask_base,
            },
        );
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: raw_id,
                right: c31,
            },
        );
        // Apple Silicon Morton quad layout (matches MLX steel_gemm `get_coord(simd_lane_id)`):
        //   row  = ((lane & 16u) >> 2u) | ((lane & 6u) >> 1u)
        //   col0 = ((lane & 8u) >> 1u) | ((lane & 1u) << 1u)
        let c16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let c6 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(6)));
        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));

        let r_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c16,
            },
        );
        let r_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: r_hi,
                right: c2,
            },
        );
        let r_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c6,
            },
        );
        let r_lo_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: r_lo,
                right: c1,
            },
        );
        let row = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: r_hi_s,
                right: r_lo_s,
            },
        );

        let c_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c8,
            },
        );
        let c_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: c_hi,
                right: c1,
            },
        );
        let c_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c1,
            },
        );
        let c_lo_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: c_lo,
                right: c1,
            },
        );
        let col0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: c_hi_s,
                right: c_lo_s,
            },
        );

        Ok((sg_base, lane, row, col0))
    }

    pub(super) fn workgroup_max_simdgroups(&self) -> u32 {
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2]);
        wg_total.div_ceil(32).max(1)
    }

    /// Lazily allocate the reusable `vec2<f32>` accumulator local used to force step-by-step
    /// live-range termination of shuffled/loaded operands inside unrolled 8x8 MMA loops.
    pub(super) fn get_or_create_mma_acc_var(&mut self) -> naga::Handle<naga::LocalVariable> {
        if let Some(lv) = self.mma_acc_var {
            return lv;
        }
        let lv = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air2_mma_acc".to_string()),
                ty: self.ty_vec2_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        self.mma_acc_var = Some(lv);
        lv
    }

    /// Lazily allocate the ping-pong slot parity local (`0u` / `1u`) for 1-barrier MMA.
    pub(super) fn get_or_create_mma_slot_var(&mut self) -> naga::Handle<naga::LocalVariable> {
        if let Some(lv) = self.mma_slot_var {
            return lv;
        }
        let lv = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_air2_mma_slot".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        self.mma_slot_var = Some(lv);
        lv
    }

    /// Returns true when the fast bank-conflict-free workgroup scratchpad (PingPong 1-barrier
    /// or DualTile 2-barrier) fits inside WebGPU's 16 KiB minimum workgroup storage budget
    /// and the workgroup size is statically fixed (not specialized via Vulkan `LocalSizeId`).
    pub(super) fn can_use_fast_mma_scratchpad(&self) -> bool {
        self.use_fast_mma_scratchpad
    }

    /// Lazily allocate the compact bank-conflict-free `vec2<f32>` workgroup scratchpad for MMA.
    /// Layout hierarchy (all fitting within WebGPU's 16 KiB minimum workgroup storage limit):
    /// 1. `PingPong` (`144 vec2<f32>/sg` = 1,152 B/sg): 2 slots x (A stride-5 + B stride-4) ->
    ///    only **1** `workgroupBarrier()` per 8x8 MMA!
    /// 2. `DualTile` (`72 vec2<f32>/sg` = 576 B/sg): A stride-5 + B stride-4 -> 2 barriers/MMA.
    /// 3. `SingleTile` (`40 vec2<f32>/sg` = 320 B/sg): reused stride-5 tile -> 4 barriers/MMA.
    pub(super) fn get_or_create_mma_scratch_var(
        &mut self,
    ) -> Result<(naga::Handle<naga::GlobalVariable>, MmaScratchMode), AirError> {
        if let Some(cached) = self.mma_scratch_var {
            return Ok(cached);
        }
        let max_sgs = self.workgroup_max_simdgroups();
        let pp_elems = max_sgs.checked_mul(MMA_PP_VEC2S);
        let pp_bytes = pp_elems.and_then(|e| e.checked_mul(MMA_VEC2_BYTES));
        let dual_elems = max_sgs
            .checked_mul(MMA_DUAL_VEC2S)
            .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
        let dual_bytes = dual_elems
            .checked_mul(MMA_VEC2_BYTES)
            .ok_or_else(|| AirError::Lower("MMA scratchpad byte size overflow".to_string()))?;
        let (elems, bytes, mode) = if let (Some(pe), Some(pb)) = (pp_elems, pp_bytes) {
            if self.total_workgroup_bytes.saturating_add(pb) <= WEBGPU_MIN_WG_MEM {
                (pe, pb, MmaScratchMode::PingPong)
            } else if self.total_workgroup_bytes.saturating_add(dual_bytes) <= WEBGPU_MIN_WG_MEM {
                (dual_elems, dual_bytes, MmaScratchMode::DualTile)
            } else {
                let single_elems = max_sgs
                    .checked_mul(MMA_SINGLE_VEC2S)
                    .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
                let single_bytes = single_elems.checked_mul(MMA_VEC2_BYTES).ok_or_else(|| {
                    AirError::Lower("MMA scratchpad byte size overflow".to_string())
                })?;
                (single_elems, single_bytes, MmaScratchMode::SingleTile)
            }
        } else if self.total_workgroup_bytes.saturating_add(dual_bytes) <= WEBGPU_MIN_WG_MEM {
            (dual_elems, dual_bytes, MmaScratchMode::DualTile)
        } else {
            let single_elems = max_sgs
                .checked_mul(MMA_SINGLE_VEC2S)
                .ok_or_else(|| AirError::Lower("MMA scratchpad size overflow".to_string()))?;
            let single_bytes = single_elems.checked_mul(MMA_VEC2_BYTES).ok_or_else(|| {
                AirError::Lower("MMA scratchpad byte size overflow".to_string())
            })?;
            (single_elems, single_bytes, MmaScratchMode::SingleTile)
        };
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        let max_wg_bytes = self.options.effective_max_workgroup_memory();
        if self.total_workgroup_bytes > max_wg_bytes {
            return Err(AirError::Lower(format!(
                "Baseline MMA scratchpad pushes total workgroup memory past {max_wg_bytes} bytes"
            )));
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_vec2_f32,
                size: naga::ArraySize::Constant(NonZeroU32::new(elems).expect("non-zero")),
                stride: MMA_VEC2_BYTES,
            },
            None,
        );
        let gv = self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("_air2_mma_scratch".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        self.mma_scratch_var = Some((gv, mode));
        Ok((gv, mode))
    }

    /// Lazily allocate the compact reused 3-tile 8x8 workgroup staging array
    /// (`max_simdgroups * 192` floats: separate A, B, and C/D tiles per simdgroup,
    /// 3.0 KB for 4 simdgroups) for Tier 0 (`chromium_experimental_subgroup_matrix`).
    pub(super) fn get_or_create_sgm_stage_var(
        &mut self,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if let Some(gv) = self.sgm_stage_var {
            return Ok(gv);
        }
        let max_sgs = self.workgroup_max_simdgroups();
        let elems = max_sgs
            .checked_mul(SGM_STAGE_FLOATS)
            .ok_or_else(|| AirError::Lower("subgroup_matrix stage size overflow".to_string()))?;
        let bytes = elems
            .checked_mul(4)
            .ok_or_else(|| AirError::Lower("subgroup_matrix stage byte size overflow".to_string()))?;
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        let max_wg_bytes = self.options.effective_max_workgroup_memory();
        if self.total_workgroup_bytes > max_wg_bytes {
            return Err(AirError::Lower(format!(
                "SubgroupMatrix staging array pushes total workgroup memory past {max_wg_bytes} bytes"
            )));
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_f32,
                size: naga::ArraySize::Constant(NonZeroU32::new(elems).expect("non-zero")),
                stride: 4,
            },
            None,
        );
        let gv = self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some("_air2_sgm_stage".to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        self.sgm_stage_var = Some(gv);
        Ok(gv)
    }

    /// Compute element pointer for one `(row, col)` of an 8x8 Metal 3 or Metal 4 matrix load/store.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_mat_mem_elem_ptr(
        &mut self,
        base_ptr: PtrInfo,
        elem_bytes: u32,
        is_metal4: bool,
        row: naga::Handle<naga::Expression>,
        col: naga::Handle<naga::Expression>,
        ox: Option<naga::Handle<naga::Expression>>,
        oy: Option<naga::Handle<naga::Expression>>,
        m3_stride: Option<naga::Handle<naga::Expression>>,
        m3_trans: Option<naga::Handle<naga::Expression>>,
        m4_col_stride: Option<naga::Handle<naga::Expression>>,
        m4_row_stride: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> PtrInfo {
        let elem_off = if is_metal4 {
            let r = match oy {
                Some(y) => self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: row,
                        right: y,
                    },
                ),
                None => row,
            };
            let c = match ox {
                Some(x) => self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: col,
                        right: x,
                    },
                ),
                None => col,
            };
            let ro = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: r,
                    right: m4_row_stride.expect("metal4 row stride"),
                },
            );
            let co = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: c,
                    right: m4_col_stride.expect("metal4 col stride"),
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: ro,
                    right: co,
                },
            )
        } else {
            let (mut eff_r, mut eff_c) = match m3_trans {
                Some(t) => {
                    let er = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: t,
                            accept: col,
                            reject: row,
                        },
                    );
                    let ec = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: t,
                            accept: row,
                            reject: col,
                        },
                    );
                    (er, ec)
                }
                None => (row, col),
            };
            if let Some(y) = oy {
                eff_r = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: eff_r,
                        right: y,
                    },
                );
            }
            if let Some(x) = ox {
                eff_c = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: eff_c,
                        right: x,
                    },
                );
            }
            let ro = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: eff_r,
                    right: m3_stride.expect("metal3 stride"),
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: ro,
                    right: eff_c,
                },
            )
        };
        let shift = if elem_bytes == 2 { 1u32 } else { 2u32 };
        let sh_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(shift)));
        let byte_delta = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: elem_off,
                right: sh_lit,
            },
        );
        self.add_byte_offset(base_ptr, ByteOffset::Dynamic(byte_delta), out)
    }

    pub(super) fn eval_vec2_u32_pair(
        &mut self,
        vec_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(naga::Handle<naga::Expression>, naga::Handle<naga::Expression>), AirError> {
        let v = self.eval_value(vec_val, out)?;
        let raw_x = self.emit_expr(out, naga::Expression::AccessIndex { base: v, index: 0 });
        let raw_y = self.emit_expr(out, naga::Expression::AccessIndex { base: v, index: 1 });
        let x = self.narrow_expr_to_u32(raw_x, out);
        let y = self.narrow_expr_to_u32(raw_y, out);
        Ok((x, y))
    }

    /// 3-tier adaptive lowering for Apple `air.simdgroup_matrix_8x8_*` intrinsics:
    /// - Tier 0 (`SubgroupMatrix`): hardware-native `chromium_experimental_subgroup_matrix`
    /// - Tier 1 (`Subgroups`): zero-shared-memory register-tiled `subgroupShuffle` + `fma`
    /// - Tier 2 (`Baseline`): universal WebGPU 1.0 fallback using a compact stride-9 workgroup scratchpad
    pub(super) fn emit_simdgroup_matrix_call(
        &mut self,
        name: &str,
        result: Option<ValueId>,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let tier = self.options.effective_matrix_tier();
        // Match the lane-indexing source used by multiply: the fast workgroup scratchpad
        // indexes virtual 32-lane simdgroups via `local_invocation_index & 31u`, so load/store
        // must use the same source on GPUs whose hardware subgroup size differs from 32.
        let use_sg_builtin = match tier {
            SubgroupMatrixTier::SubgroupMatrix => true,
            SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                !self.can_use_fast_mma_scratchpad()
            }
            SubgroupMatrixTier::Baseline => false,
        };

        // 1. `create` / `fill` / `init_filled`: splat scalar into per-lane `vec2<f32>`.
        if name.starts_with("air.simdgroup_matrix_8x8_create")
            || name.starts_with("air.simdgroup_matrix_8x8_fill")
            || name.starts_with("air.simdgroup_matrix_8x8_init_filled")
        {
            if args.is_empty() {
                return Err(AirError::Lower(
                    "missing simdgroup_matrix create scalar argument".to_string(),
                ));
            }
            let _ = self.simdgroup_mat_elem_type(ret_ty)?;
            let s = self.eval_value(args[0], out)?;
            let s = self.ensure_f32_expr(s, out);
            let v = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: self.ty_vec2_f32,
                    components: vec![s, s],
                },
            );
            if let Some(r) = result {
                self.bind_val(r, v, out);
            }
            return Ok(());
        }

        // 2. `load`: cooperative 8x8 load into per-lane `vec2<f32>` in Apple Morton layout.
        if name.starts_with("air.simdgroup_matrix_8x8_load") {
            if args.len() < 2 {
                return Err(AirError::Lower(
                    "malformed air.simdgroup_matrix_8x8_load arguments".to_string(),
                ));
            }
            let (elem_ty, elem_bytes) = self.simdgroup_mat_elem_type(ret_ty)?;
            let base_ptr = self.eval_ptr(args[0], out)?;
            let a1_ty = self.air.resolve_value(self.func, args[1])?.ty;
            let is_metal4 = matches!(self.air.get_type(a1_ty)?, AirType::Vector { len: 2, .. });
            let (m3_stride, m3_trans, m4_cs, m4_rs, ox, oy) = if is_metal4 {
                if args.len() < 4 {
                    return Err(AirError::Lower(
                        "malformed Metal 4 air.simdgroup_matrix_8x8_load arguments".to_string(),
                    ));
                }
                let (cs, rs) = self.eval_vec2_u32_pair(args[2], out)?;
                let (ox, oy) = self.eval_vec2_u32_pair(args[3], out)?;
                (None, None, Some(cs), Some(rs), Some(ox), Some(oy))
            } else {
                let stride = self.eval_u32_index(args[1], out)?;
                let (ox, oy, trans) = if args.len() == 3 {
                    let a2_ty = self.air.resolve_value(self.func, args[2])?.ty;
                    if matches!(self.air.get_type(a2_ty)?, AirType::Int(1)) {
                        (None, None, Some(self.eval_bool(args[2], out)?))
                    } else if matches!(self.air.get_type(a2_ty)?, AirType::Vector { len: 2, .. }) {
                        let (x, y) = self.eval_vec2_u32_pair(args[2], out)?;
                        (Some(x), Some(y), None)
                    } else {
                        (None, None, None)
                    }
                } else if args.len() >= 4 {
                    let (x, y) = self.eval_vec2_u32_pair(args[2], out)?;
                    let t = self.eval_bool(args[3], out)?;
                    (Some(x), Some(y), Some(t))
                } else {
                    (None, None, None)
                };
                (Some(stride), trans, None, None, ox, oy)
            };

            let (_, _, row, col0) = self.emit_sg32_morton_coords(use_sg_builtin, out)?;
            let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let col1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: col0,
                    right: c1,
                },
            );
            let p0 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col0, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            let v0 = self.emit_mem_load(p0, elem_ty, out, 0)?;
            let v0 = self.ensure_f32_expr(v0, out);
            let p1 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col1, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            let v1 = self.emit_mem_load(p1, elem_ty, out, 0)?;
            let v1 = self.ensure_f32_expr(v1, out);
            let vec = self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: self.ty_vec2_f32,
                    components: vec![v0, v1],
                },
            );
            if let Some(r) = result {
                self.bind_val(r, vec, out);
            }
            return Ok(());
        }

        // 3. `store`: cooperative 8x8 store from per-lane `vec2<f32>` in Apple Morton layout.
        if name.starts_with("air.simdgroup_matrix_8x8_store") {
            if args.len() < 3 {
                return Err(AirError::Lower(
                    "malformed air.simdgroup_matrix_8x8_store arguments".to_string(),
                ));
            }
            let mat_ty = self.air.resolve_value(self.func, args[0])?.ty;
            let (elem_ty, elem_bytes) = self.simdgroup_mat_elem_type(mat_ty)?;
            let mat = self.eval_value(args[0], out)?;
            let base_ptr = self.eval_ptr(args[1], out)?;
            let a2_ty = self.air.resolve_value(self.func, args[2])?.ty;
            let is_metal4 = matches!(self.air.get_type(a2_ty)?, AirType::Vector { len: 2, .. });
            let (m3_stride, m3_trans, m4_cs, m4_rs, ox, oy) = if is_metal4 {
                if args.len() < 5 {
                    return Err(AirError::Lower(
                        "malformed Metal 4 air.simdgroup_matrix_8x8_store arguments".to_string(),
                    ));
                }
                let (cs, rs) = self.eval_vec2_u32_pair(args[3], out)?;
                let (ox, oy) = self.eval_vec2_u32_pair(args[4], out)?;
                (None, None, Some(cs), Some(rs), Some(ox), Some(oy))
            } else {
                let stride = self.eval_u32_index(args[2], out)?;
                let (ox, oy, trans) = if args.len() == 4 {
                    let a3_ty = self.air.resolve_value(self.func, args[3])?.ty;
                    if matches!(self.air.get_type(a3_ty)?, AirType::Int(1)) {
                        (None, None, Some(self.eval_bool(args[3], out)?))
                    } else if matches!(self.air.get_type(a3_ty)?, AirType::Vector { len: 2, .. }) {
                        let (x, y) = self.eval_vec2_u32_pair(args[3], out)?;
                        (Some(x), Some(y), None)
                    } else {
                        (None, None, None)
                    }
                } else if args.len() >= 5 {
                    let (x, y) = self.eval_vec2_u32_pair(args[3], out)?;
                    let t = self.eval_bool(args[4], out)?;
                    (Some(x), Some(y), Some(t))
                } else {
                    (None, None, None)
                };
                (Some(stride), trans, None, None, ox, oy)
            };

            let (_, _, row, col0) = self.emit_sg32_morton_coords(use_sg_builtin, out)?;
            let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            let col1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: col0,
                    right: c1,
                },
            );
            let m0 = self.emit_expr(out, naga::Expression::AccessIndex { base: mat, index: 0 });
            let m0 = self.adapt_f32_to_air_float(m0, elem_ty, out);
            let m1 = self.emit_expr(out, naga::Expression::AccessIndex { base: mat, index: 1 });
            let m1 = self.adapt_f32_to_air_float(m1, elem_ty, out);
            let p0 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col0, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            self.emit_mem_store(p0, elem_ty, m0, out, 0)?;
            let p1 = self.emit_mat_mem_elem_ptr(
                base_ptr, elem_bytes, is_metal4, row, col1, ox, oy, m3_stride, m3_trans, m4_cs,
                m4_rs, out,
            );
            self.emit_mem_store(p1, elem_ty, m1, out, 0)?;
            return Ok(());
        }

        // 4. `multiply_accumulate` / `multiply`: 3-tier adaptive 8x8 MMA.
        if name.starts_with("air.simdgroup_matrix_8x8_multiply") {
            let is_mac = name.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate");
            let needed = if is_mac { 3usize } else { 2usize };
            if args.len() < needed {
                return Err(AirError::Lower(
                    "missing air.simdgroup_matrix_8x8_multiply arguments".to_string(),
                ));
            }
            let _ = self.simdgroup_mat_elem_type(ret_ty)?;
            let a_mat = self.eval_value(args[0], out)?;
            let b_mat = self.eval_value(args[1], out)?;
            let c_mat = if is_mac {
                Some(self.eval_value(args[2], out)?)
            } else {
                None
            };

            let res = match tier {
                SubgroupMatrixTier::SubgroupMatrix => {
                    self.emit_mma_tier0_subgroup_matrix(a_mat, b_mat, c_mat, out)?
                }
                SubgroupMatrixTier::Subgroups | SubgroupMatrixTier::Auto => {
                    // Empirical Apple Silicon Chrome Dawn benchmarks show vectorized ping-pong /
                    // dual-tile workgroup scratchpad MMA is >2.5x faster than `subgroupShuffle`
                    // MMA (24-shuffle crossbar bottleneck). Prefer the fast workgroup scratchpad
                    // whenever it fits inside WebGPU's 16 KiB minimum budget, falling back to
                    // zero-shared-memory 12-vec2 `subgroupShuffle` when shared memory is full.
                    if self.can_use_fast_mma_scratchpad() {
                        self.emit_mma_tier2_baseline(a_mat, b_mat, c_mat, out)?
                    } else {
                        self.emit_mma_tier1_subgroups(a_mat, b_mat, c_mat, out)?
                    }
                }
                SubgroupMatrixTier::Baseline => {
                    self.emit_mma_tier2_baseline(a_mat, b_mat, c_mat, out)?
                }
            };
            if let Some(r) = result {
                self.bind_val(r, res, out);
            }
            return Ok(());
        }

        Err(AirError::Lower(format!(
            "unsupported simdgroup_matrix_8x8 intrinsic '{name}'"
        )))
    }

    /// Tier 0 (`SubgroupMatrix`): hardware-native `chromium_experimental_subgroup_matrix`
    /// validated via Naga `CooperativeMatrix` IR (`subgroupMatrixLoad` +
    /// `subgroupMatrixMultiplyAccumulate` + `subgroupMatrixStore`) using a compact 1 KB
    /// reused per-simdgroup workgroup staging tile.
    pub(super) fn emit_mma_tier0_subgroup_matrix(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.used_capabilities |= naga::valid::Capabilities::COOPERATIVE_MATRIX;
        let stage_gv = self.get_or_create_sgm_stage_var()?;
        let stage_base = self.add_pre_emit(naga::Expression::GlobalVariable(stage_gv));

        let sg = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupId)?;
        let c192 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(192)));
        let c64 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(64)));
        let c128 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(128)));
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: sg,
                right: c192,
            },
        );
        let b_tile_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: c64,
            },
        );
        let c_tile_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: c128,
            },
        );
        let (_, _, row, col0) = self.emit_sg32_morton_coords(true, out)?;
        let row8 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: row,
                right: c8,
            },
        );
        let rc0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: row8,
                right: col0,
            },
        );

        let a_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_base,
                right: rc0,
            },
        );
        let a_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: a_idx0,
                right: c1,
            },
        );
        let b_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: b_tile_off,
                right: rc0,
            },
        );
        let b_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: b_idx0,
                right: c1,
            },
        );
        let c_idx0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_tile_off,
                right: rc0,
            },
        );
        let c_idx1 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: c_idx0,
                right: c1,
            },
        );

        let pa0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: a_idx0,
            },
        );
        let pa1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: a_idx1,
            },
        );
        let pb0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_idx0,
            },
        );
        let pb1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_idx1,
            },
        );
        let pc0 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_idx0,
            },
        );
        let pc1 = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_idx1,
            },
        );
        let a_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: sg_base,
            },
        );
        let b_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: b_tile_off,
            },
        );
        let c_tile_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: stage_base,
                index: c_tile_off,
            },
        );

        let emit_barrier = |out: &mut naga::Block| {
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );
        };

        // Stage ONLY A and B into their disjoint per-simdgroup tiles before Barrier #1.
        // Keeping C in registers (`d = c + coopMul(A, B, 0)`) avoids staging C into shared
        // memory, eliminates `subgroupMatrixLoad(C)`, and makes the trailing WAR barrier on
        // `c_tile` mathematically redundant (Barrier #1 of the next MMA separates reads of
        // `c_tile` from the next `subgroupMatrixStore(c_tile)`, cutting 3 -> 2 barriers/MMA).
        let a0 = self.emit_expr(out, naga::Expression::AccessIndex { base: a_mat, index: 0 });
        let a1 = self.emit_expr(out, naga::Expression::AccessIndex { base: a_mat, index: 1 });
        let b0 = self.emit_expr(out, naga::Expression::AccessIndex { base: b_mat, index: 0 });
        let b1 = self.emit_expr(out, naga::Expression::AccessIndex { base: b_mat, index: 1 });
        out.push(
            naga::Statement::Store {
                pointer: pa0,
                value: a0,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pa1,
                value: a1,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pb0,
                value: b0,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: pb1,
                value: b1,
            },
            naga::Span::UNDEFINED,
        );
        emit_barrier(out);

        let ma = self.emit_expr(
            out,
            naga::Expression::CooperativeLoad {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                role: naga::CooperativeRole::A,
                data: naga::CooperativeData {
                    pointer: a_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
        );
        let mb = self.emit_expr(
            out,
            naga::Expression::CooperativeLoad {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                role: naga::CooperativeRole::B,
                data: naga::CooperativeData {
                    pointer: b_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
        );
        let ty_c = add_type(
            &mut self.module,
            naga::TypeInner::CooperativeMatrix {
                columns: naga::CooperativeSize::Eight,
                rows: naga::CooperativeSize::Eight,
                scalar: naga::Scalar::F32,
                role: naga::CooperativeRole::C,
            },
            None,
        );
        let mc = self.add_pre_emit(naga::Expression::ZeroValue(ty_c));

        // Hardware subgroup matrix multiply + store product into C tile.
        let md = self.emit_expr(
            out,
            naga::Expression::CooperativeMultiplyAdd {
                a: ma,
                b: mb,
                c: mc,
            },
        );
        out.push(
            naga::Statement::CooperativeStore {
                target: md,
                data: naga::CooperativeData {
                    pointer: c_tile_ptr,
                    stride: c8,
                    row_major: true,
                },
            },
            naga::Span::UNDEFINED,
        );
        emit_barrier(out);

        let p0 = self.emit_expr(out, naga::Expression::Load { pointer: pc0 });
        let p1 = self.emit_expr(out, naga::Expression::Load { pointer: pc1 });
        let prod = self.emit_expr(
            out,
            naga::Expression::Compose {
                ty: self.ty_vec2_f32,
                components: vec![p0, p1],
            },
        );
        if let Some(cm) = c_mat {
            Ok(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: cm,
                    right: prod,
                },
            ))
        } else {
            Ok(prod)
        }
    }

    /// Tier 1 (`Subgroups`): zero-shared-memory, zero-barrier register-tiled 8x8 MMA using
    /// vectorized `vec2<f32>` `subgroupShuffle` (12 shuffles instead of 24) with step-by-step
    /// accumulator updates that terminate shuffled operand live ranges immediately.
    pub(super) fn emit_mma_tier1_subgroups(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
        let sg_id = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
        let c_mask_base =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_BASE_MASK)));
        let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(SG32_LANE_MASK)));
        let c22 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(22)));
        let c9 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(9)));

        // Isolate 32-lane simdgroups on both 32-lane (Apple/NVIDIA) and 64-lane (AMD) GPUs.
        let sg_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: sg_id,
                right: c_mask_base,
            },
        );
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: sg_id,
                right: c31,
            },
        );
        // `row_bits` preserves lane bits [4, 2, 1] (row index); `col_bits` preserves [3, 0] (col/2).
        let row_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c22,
            },
        );
        let row_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: sg_base,
                right: row_bits,
            },
        );
        let col_bits = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c9,
            },
        );
        let col_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: sg_base,
                right: col_bits,
            },
        );

        let acc_lv = self.get_or_create_mma_acc_var();
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_lv));
        let acc_init = c_mat.unwrap_or_else(|| {
            self.add_pre_emit(naga::Expression::ZeroValue(self.ty_vec2_f32))
        });
        out.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: acc_init,
            },
            naga::Span::UNDEFINED,
        );

        // Precomputed Morton column-pair bits (4 pairs -> 8 k-steps) and row bits for k = 0..8.
        const K_COL_PAIR_BITS: [u32; 4] = [0, 1, 8, 9];
        const K_ROW_BITS: [u32; 8] = [0, 2, 4, 6, 16, 18, 20, 22];

        for (p, &col_pair_bits) in K_COL_PAIR_BITS.iter().enumerate() {
            let a_lane = if col_pair_bits == 0 {
                row_base
            } else {
                let kb =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(col_pair_bits)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: row_base,
                        right: kb,
                    },
                )
            };
            let a_pair = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                ty: self.ty_vec2_f32,
            });
            out.push(
                naga::Statement::SubgroupGather {
                    mode: naga::GatherMode::Shuffle(a_lane),
                    argument: a_mat,
                    result: a_pair,
                },
                naga::Span::UNDEFINED,
            );

            for sub in 0..2u32 {
                let k = p * 2 + sub as usize;
                let b_lane = if K_ROW_BITS[k] == 0 {
                    col_base
                } else {
                    let kb = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        K_ROW_BITS[k],
                    )));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: col_base,
                            right: kb,
                        },
                    )
                };
                let bk = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                    ty: self.ty_vec2_f32,
                });
                out.push(
                    naga::Statement::SubgroupGather {
                        mode: naga::GatherMode::Shuffle(b_lane),
                        argument: b_mat,
                        result: bk,
                    },
                    naga::Span::UNDEFINED,
                );
                let ak = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: a_pair,
                        index: sub,
                    },
                );
                let ak_vec = self.emit_expr(
                    out,
                    naga::Expression::Splat {
                        size: naga::VectorSize::Bi,
                        value: ak,
                    },
                );
                let cur_acc = self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                let next_acc = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Fma,
                        arg: ak_vec,
                        arg1: Some(bk),
                        arg2: Some(cur_acc),
                        arg3: None,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: acc_ptr,
                        value: next_acc,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        }

        Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }))
    }

    /// Universal bank-conflict-free `vec2<f32>` workgroup-scratchpad 8x8 MMA (used by
    /// Baseline and as the Subgroups fast path whenever it fits within WebGPU's 16 KiB workgroup
    /// budget):
    /// - `PingPong`: 2 alternating A+B slots (144 `vec2<f32>`/sg) -> **1 `workgroupBarrier()`/MMA**!
    /// - `DualTile`: single A+B slot (72 `vec2<f32>`/sg) -> 2 `workgroupBarrier()`/MMA.
    /// - `SingleTile`: compact reused slot (40 `vec2<f32>`/sg) -> 4 `workgroupBarrier()`/MMA.
    pub(super) fn emit_mma_tier2_baseline(
        &mut self,
        a_mat: naga::Handle<naga::Expression>,
        b_mat: naga::Handle<naga::Expression>,
        c_mat: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let (scratch_gv, mode) = self.get_or_create_mma_scratch_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(scratch_gv));
        let acc_lv = self.get_or_create_mma_acc_var();
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_lv));

        let lid = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let c5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(5)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
        let sg = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: lid,
                right: c5,
            },
        );
        let (_, lane, row, _) = self.emit_sg32_morton_coords(false, out)?;
        // `cp = col0 >> 1 = ((lane & 8u) >> 2u) | (lane & 1u)` in `0..4`.
        let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
        let cp_hi = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c8,
            },
        );
        let cp_hi_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: cp_hi,
                right: c2,
            },
        );
        let cp_lo = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: lane,
                right: c1,
            },
        );
        let cp = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: cp_hi_s,
                right: cp_lo,
            },
        );

        let sg_stride = match mode {
            MmaScratchMode::PingPong => 144u32,
            MmaScratchMode::DualTile => 72u32,
            MmaScratchMode::SingleTile => 40u32,
        };
        let c_sg_stride =
            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sg_stride)));
        let sg_base_off = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: sg,
                right: c_sg_stride,
            },
        );
        let (sg_off, slot_toggle) = if mode == MmaScratchMode::PingPong {
            let slot_lv = self.get_or_create_mma_slot_var();
            let slot_ptr = self.add_pre_emit(naga::Expression::LocalVariable(slot_lv));
            let cur_slot = self.emit_expr(out, naga::Expression::Load { pointer: slot_ptr });
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let c72 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(72)));
            let slot_nz = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: cur_slot,
                    right: c0,
                },
            );
            let slot_off = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: slot_nz,
                    accept: c72,
                    reject: c0,
                },
            );
            let off = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sg_base_off,
                    right: slot_off,
                },
            );
            (off, Some((slot_ptr, cur_slot)))
        } else {
            (sg_base_off, None)
        };
        let row5 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: row,
                right: c5,
            },
        );
        let a_row_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_off,
                right: row5,
            },
        );
        let a_st_idx = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: a_row_base,
                right: cp,
            },
        );
        let a_st_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: a_st_idx,
            },
        );

        let acc_init = c_mat.unwrap_or_else(|| {
            self.add_pre_emit(naga::Expression::ZeroValue(self.ty_vec2_f32))
        });

        if matches!(mode, MmaScratchMode::PingPong | MmaScratchMode::DualTile) {
            // Dual-tile layout per simdgroup (72 vec2<f32> = 576 bytes):
            //   A tile: [0..40)  stride-5 vec2<f32> (zero bank conflicts on 8-row read)
            //   B tile: [40..72) stride-4 vec2<f32> (zero bank conflicts on 4-col broadcast read)
            // Stage BOTH A and B before ONE barrier, compute with step-by-step FMA, ONE trailing barrier.
            let c40 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(40)));
            let b_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: sg_off,
                    right: c40,
                },
            );
            let row4 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftLeft,
                    left: row,
                    right: c2,
                },
            );
            let b_row_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_base,
                    right: row4,
                },
            );
            let b_st_idx = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_row_base,
                    right: cp,
                },
            );
            let b_st_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_base,
                    index: b_st_idx,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: a_st_ptr,
                    value: a_mat,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Store {
                    pointer: b_st_ptr,
                    value: b_mat,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );

            let b_col_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: b_base,
                    right: cp,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: acc_ptr,
                    value: acc_init,
                },
                naga::Span::UNDEFINED,
            );

            for p in 0..4u32 {
                let a_idx = if p == 0 {
                    a_row_base
                } else {
                    let cp_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(p)));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: a_row_base,
                            right: cp_lit,
                        },
                    )
                };
                let ap_ptr = self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: scratch_base,
                        index: a_idx,
                    },
                );
                let ap = self.emit_expr(out, naga::Expression::Load { pointer: ap_ptr });

                for sub in 0..2u32 {
                    let k = p * 2 + sub;
                    let b_idx = if k == 0 {
                        b_col_base
                    } else {
                        let k4 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            k * 4,
                        )));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: b_col_base,
                                right: k4,
                            },
                        )
                    };
                    let bp = self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: scratch_base,
                            index: b_idx,
                        },
                    );
                    let bk = self.emit_expr(out, naga::Expression::Load { pointer: bp });
                    let ak = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: ap,
                            index: sub,
                        },
                    );
                    let ak_vec = self.emit_expr(
                        out,
                        naga::Expression::Splat {
                            size: naga::VectorSize::Bi,
                            value: ak,
                        },
                    );
                    let cur_acc =
                        self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                    let next_acc = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Fma,
                            arg: ak_vec,
                            arg1: Some(bk),
                            arg2: Some(cur_acc),
                            arg3: None,
                        },
                    );
                    out.push(
                        naga::Statement::Store {
                            pointer: acc_ptr,
                            value: next_acc,
                        },
                        naga::Span::UNDEFINED,
                    );
                }
            }
            if let Some((slot_ptr, cur_slot)) = slot_toggle {
                // Ping-pong mode: flip parity so the next MMA writes the disjoint alternate slot.
                // That next MMA's pre-read barrier guarantees all lanes finished reading this slot
                // before it can ever be reused, eliminating the trailing WAR barrier completely!
                let next_slot = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ExclusiveOr,
                        left: cur_slot,
                        right: c1,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: slot_ptr,
                        value: next_slot,
                    },
                    naga::Span::UNDEFINED,
                );
            } else {
                out.push(
                    naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                    naga::Span::UNDEFINED,
                );
            }
            return Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }));
        }

        // Single-tile fallback (40 vec2<f32>/sg, stride-5): stage A, read row, stage B, FMA.
        out.push(
            naga::Statement::Store {
                pointer: a_st_ptr,
                value: a_mat,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        let mut a_pairs = [a_mat; 4];
        for (p, slot) in a_pairs.iter_mut().enumerate() {
            let idx = if p == 0 {
                a_row_base
            } else {
                let cp_lit =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(p as u32)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: a_row_base,
                        right: cp_lit,
                    },
                )
            };
            let ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_base,
                    index: idx,
                },
            );
            *slot = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
        }
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Store {
                pointer: a_st_ptr,
                value: b_mat,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        let b_col_base = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: sg_off,
                right: cp,
            },
        );
        out.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: acc_init,
            },
            naga::Span::UNDEFINED,
        );
        for (p, &ap) in a_pairs.iter().enumerate() {
            for sub in 0..2u32 {
                let k = (p as u32) * 2 + sub;
                let b_idx = if k == 0 {
                    b_col_base
                } else {
                    let k5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                        k * 5,
                    )));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: b_col_base,
                            right: k5,
                        },
                    )
                };
                let bp = self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: scratch_base,
                        index: b_idx,
                    },
                );
                let bk = self.emit_expr(out, naga::Expression::Load { pointer: bp });
                let ak = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: ap,
                        index: sub,
                    },
                );
                let ak_vec = self.emit_expr(
                    out,
                    naga::Expression::Splat {
                        size: naga::VectorSize::Bi,
                        value: ak,
                    },
                );
                let cur_acc = self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr });
                let next_acc = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Fma,
                        arg: ak_vec,
                        arg1: Some(bk),
                        arg2: Some(cur_acc),
                        arg3: None,
                    },
                );
                out.push(
                    naga::Statement::Store {
                        pointer: acc_ptr,
                        value: next_acc,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        }
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: acc_ptr }))
    }

}
