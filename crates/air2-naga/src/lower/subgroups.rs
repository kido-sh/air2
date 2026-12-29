// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Hardware WGSL subgroup/quadgroup intrinsics and Baseline workgroup-scratchpad emulation.

use std::num::NonZeroU32;

use air2_core::air_ir::{AirBuiltin, AirType, TypeId, ValueId};
use air2_core::caps::SubgroupMatrixTier;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_core::refusal::{Air2Refusal, RefusalReason};

use super::{add_type, LowerCtx};

impl<'a> LowerCtx<'a> {
    fn alloc_sg_emul_array_var(
        &mut self,
        name: &str,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if self.entry_meta.stage != ShaderStageKind::Compute {
            return Err(Air2Refusal::new(
                RefusalReason::MissingSubgroupOps,
                &self.func.name,
                "workgroup subgroup scratchpad cannot be allocated in non-compute shader stage",
            )
            .into_error());
        }
        let wg_total = self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2])
            .max(1);
        let bytes = wg_total
            .checked_mul(4)
            .ok_or_else(|| AirError::Lower("subgroup scratchpad byte size overflow".to_string()))?;
        self.total_workgroup_bytes = self
            .total_workgroup_bytes
            .checked_add(bytes)
            .ok_or_else(|| AirError::Lower("total workgroup size overflow".to_string()))?;
        let max_wg_bytes = self.options.effective_max_workgroup_memory();
        if self.total_workgroup_bytes > max_wg_bytes {
            return Err(Air2Refusal::new(
                RefusalReason::WorkgroupLimitExceeded,
                &self.func.name,
                format!(
                    "Baseline subgroup scratchpad pushes total workgroup memory past {max_wg_bytes} bytes"
                ),
            )
            .with_capability("maxComputeSharedMemorySize")
            .into_error());
        }
        let arr_ty = add_type(
            &mut self.module,
            naga::TypeInner::Array {
                base: self.ty_u32,
                size: naga::ArraySize::Constant(NonZeroU32::new(wg_total).expect("non-zero")),
                stride: 4,
            },
            None,
        );
        Ok(self.module.global_variables.append(
            naga::GlobalVariable {
                name: Some(name.to_string()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        ))
    }

    /// Lazily allocate the compact reused workgroup scratchpad (`wg_total` u32 words, max 4 KiB)
    /// for pure Tier 2 (Baseline) subgroup and quadgroup emulation without `enable subgroups;`.
    pub(super) fn get_or_create_sg_emul_var(
        &mut self,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if let Some(gv) = self.sg_emul_var {
            return Ok(gv);
        }
        let gv = self.alloc_sg_emul_array_var("_air2_sg_emul")?;
        self.sg_emul_var = Some(gv);
        Ok(gv)
    }

    /// Lazily allocate the high-word companion scratchpad (`wg_total` u32 words) used alongside
    /// `_air2_sg_emul` when emulating 64-bit integer subgroup collectives.
    pub(super) fn get_or_create_sg_emul_hi_var(
        &mut self,
    ) -> Result<naga::Handle<naga::GlobalVariable>, AirError> {
        if let Some(gv) = self.sg_emul_hi_var {
            return Ok(gv);
        }
        let gv = self.alloc_sg_emul_array_var("_air2_sg_emul_hi")?;
        self.sg_emul_hi_var = Some(gv);
        Ok(gv)
    }

    fn store_sg_emul_slot(
        &mut self,
        scratch_lo: naga::Handle<naga::Expression>,
        scratch_hi: Option<naga::Handle<naga::Expression>>,
        idx: naga::Handle<naga::Expression>,
        val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) {
        if let Some(hi_base) = scratch_hi {
            let u64_val = if scalar.kind == naga::ScalarKind::Sint {
                self.bitcast_kind(val, naga::ScalarKind::Uint, out)
            } else {
                val
            };
            let (lo, hi) = self.split_u64_to_u32_pair(u64_val, out);
            let lo_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_lo,
                    index: idx,
                },
            );
            let hi_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: hi_base,
                    index: idx,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: lo_ptr,
                    value: lo,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Store {
                    pointer: hi_ptr,
                    value: hi,
                },
                naga::Span::UNDEFINED,
            );
        } else {
            let word = self.pack_scalar_to_u32(val, scalar, out);
            let ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_lo,
                    index: idx,
                },
            );
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: word,
                },
                naga::Span::UNDEFINED,
            );
        }
    }

    fn load_sg_emul_slot(
        &mut self,
        scratch_lo: naga::Handle<naga::Expression>,
        scratch_hi: Option<naga::Handle<naga::Expression>>,
        idx: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if let Some(hi_base) = scratch_hi {
            let lo_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_lo,
                    index: idx,
                },
            );
            let hi_ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: hi_base,
                    index: idx,
                },
            );
            let lo = self.emit_expr(out, naga::Expression::Load { pointer: lo_ptr });
            let hi = self.emit_expr(out, naga::Expression::Load { pointer: hi_ptr });
            let combined = self.combine_u32_pair_to_u64(lo, hi, out);
            if scalar.kind == naga::ScalarKind::Sint {
                self.bitcast_kind(combined, naga::ScalarKind::Sint, out)
            } else {
                combined
            }
        } else {
            let ptr = self.emit_expr(
                out,
                naga::Expression::Access {
                    base: scratch_lo,
                    index: idx,
                },
            );
            let word = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
            self.unpack_u32_to_scalar(word, scalar, out)
        }
    }

    fn naga_type_is_i64(&self, nty: naga::Handle<naga::Type>) -> bool {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } => {
                s.width == 8 && matches!(s.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint)
            }
            _ => false,
        }
    }

    /// Emit a hardware `SubgroupGather`, splitting 64-bit integer values into two 32-bit
    /// `u32` gathers whenever the target lacks `shaderSubgroupExtendedTypes`.
    fn emit_hw_subgroup_gather(
        &mut self,
        mode: naga::GatherMode,
        argument: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if !self.options.has_subgroup_extended_types {
            match self.module.types[nty].inner {
                naga::TypeInner::Scalar(s)
                    if s.width == 8
                        && matches!(s.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint) =>
                {
                    let u64_val = if s.kind == naga::ScalarKind::Sint {
                        self.bitcast_kind(argument, naga::ScalarKind::Uint, out)
                    } else {
                        argument
                    };
                    let (lo, hi) = self.split_u64_to_u32_pair(u64_val, out);
                    let r_lo =
                        self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: self.ty_u32 });
                    out.push(
                        naga::Statement::SubgroupGather {
                            mode,
                            argument: lo,
                            result: r_lo,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let r_hi =
                        self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: self.ty_u32 });
                    out.push(
                        naga::Statement::SubgroupGather {
                            mode,
                            argument: hi,
                            result: r_hi,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let comb = self.combine_u32_pair_to_u64(r_lo, r_hi, out);
                    return if s.kind == naga::ScalarKind::Sint {
                        self.bitcast_kind(comb, naga::ScalarKind::Sint, out)
                    } else {
                        comb
                    };
                }
                naga::TypeInner::Vector { size, scalar: s }
                    if s.width == 8
                        && matches!(s.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint) =>
                {
                    let u64_vec = if s.kind == naga::ScalarKind::Sint {
                        self.bitcast_kind(argument, naga::ScalarKind::Uint, out)
                    } else {
                        argument
                    };
                    let n = size as u32;
                    let mut lo_lanes = Vec::with_capacity(n as usize);
                    let mut hi_lanes = Vec::with_capacity(n as usize);
                    for i in 0..n {
                        let lane = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: u64_vec,
                                index: i,
                            },
                        );
                        let (lo, hi) = self.split_u64_to_u32_pair(lane, out);
                        lo_lanes.push(lo);
                        hi_lanes.push(hi);
                    }
                    let vec_u32_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Vector {
                            size,
                            scalar: naga::Scalar::U32,
                        },
                        None,
                    );
                    let lo_vec = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: vec_u32_ty,
                            components: lo_lanes,
                        },
                    );
                    let hi_vec = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: vec_u32_ty,
                            components: hi_lanes,
                        },
                    );
                    let r_lo = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                        ty: vec_u32_ty,
                    });
                    out.push(
                        naga::Statement::SubgroupGather {
                            mode,
                            argument: lo_vec,
                            result: r_lo,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let r_hi = self.add_pre_emit(naga::Expression::SubgroupOperationResult {
                        ty: vec_u32_ty,
                    });
                    out.push(
                        naga::Statement::SubgroupGather {
                            mode,
                            argument: hi_vec,
                            result: r_hi,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let mut out_lanes = Vec::with_capacity(n as usize);
                    for i in 0..n {
                        let l = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: r_lo,
                                index: i,
                            },
                        );
                        let h = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: r_hi,
                                index: i,
                            },
                        );
                        out_lanes.push(self.combine_u32_pair_to_u64(l, h, out));
                    }
                    let vec_u64_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Vector {
                            size,
                            scalar: naga::Scalar::U64,
                        },
                        None,
                    );
                    let comb = self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: vec_u64_ty,
                            components: out_lanes,
                        },
                    );
                    return if s.kind == naga::ScalarKind::Sint {
                        self.bitcast_kind(comb, naga::ScalarKind::Sint, out)
                    } else {
                        comb
                    };
                }
                _ => {}
            }
        }
        let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
        out.push(
            naga::Statement::SubgroupGather {
                mode,
                argument,
                result: res,
            },
            naga::Span::UNDEFINED,
        );
        res
    }

    /// Emit a bitwise (`And`/`Or`/`Xor`) hardware `SubgroupCollectiveOperation` on 64-bit integers
    /// by splitting into two 32-bit `u32` collectives when `shaderSubgroupExtendedTypes` is absent.
    fn emit_hw_i64_bitwise_collective(
        &mut self,
        op: naga::SubgroupOperation,
        collective_op: naga::CollectiveOperation,
        argument: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(s) => {
                let u64_val = if s.kind == naga::ScalarKind::Sint {
                    self.bitcast_kind(argument, naga::ScalarKind::Uint, out)
                } else {
                    argument
                };
                let (lo, hi) = self.split_u64_to_u32_pair(u64_val, out);
                let r_lo =
                    self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: self.ty_u32 });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: lo,
                        result: r_lo,
                    },
                    naga::Span::UNDEFINED,
                );
                let r_hi =
                    self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: self.ty_u32 });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: hi,
                        result: r_hi,
                    },
                    naga::Span::UNDEFINED,
                );
                let comb = self.combine_u32_pair_to_u64(r_lo, r_hi, out);
                if s.kind == naga::ScalarKind::Sint {
                    self.bitcast_kind(comb, naga::ScalarKind::Sint, out)
                } else {
                    comb
                }
            }
            naga::TypeInner::Vector { size, scalar: s } => {
                let u64_vec = if s.kind == naga::ScalarKind::Sint {
                    self.bitcast_kind(argument, naga::ScalarKind::Uint, out)
                } else {
                    argument
                };
                let n = size as u32;
                let mut lo_lanes = Vec::with_capacity(n as usize);
                let mut hi_lanes = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let lane = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: u64_vec,
                            index: i,
                        },
                    );
                    let (lo, hi) = self.split_u64_to_u32_pair(lane, out);
                    lo_lanes.push(lo);
                    hi_lanes.push(hi);
                }
                let vec_u32_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size,
                        scalar: naga::Scalar::U32,
                    },
                    None,
                );
                let lo_vec = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: vec_u32_ty,
                        components: lo_lanes,
                    },
                );
                let hi_vec = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: vec_u32_ty,
                        components: hi_lanes,
                    },
                );
                let r_lo = self
                    .add_pre_emit(naga::Expression::SubgroupOperationResult { ty: vec_u32_ty });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: lo_vec,
                        result: r_lo,
                    },
                    naga::Span::UNDEFINED,
                );
                let r_hi = self
                    .add_pre_emit(naga::Expression::SubgroupOperationResult { ty: vec_u32_ty });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: hi_vec,
                        result: r_hi,
                    },
                    naga::Span::UNDEFINED,
                );
                let mut out_lanes = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let l = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: r_lo,
                            index: i,
                        },
                    );
                    let h = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: r_hi,
                            index: i,
                        },
                    );
                    out_lanes.push(self.combine_u32_pair_to_u64(l, h, out));
                }
                let vec_u64_ty = add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size,
                        scalar: naga::Scalar::U64,
                    },
                    None,
                );
                let comb = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: vec_u64_ty,
                        components: out_lanes,
                    },
                );
                if s.kind == naga::ScalarKind::Sint {
                    self.bitcast_kind(comb, naga::ScalarKind::Sint, out)
                } else {
                    comb
                }
            }
            _ => unreachable!("expected scalar or vector i64 type"),
        }
    }

    pub(super) fn workgroup_total_threads(&self) -> u32 {
        self.options.workgroup_size[0]
            .saturating_mul(self.options.workgroup_size[1])
            .saturating_mul(self.options.workgroup_size[2])
            .max(1)
    }

    pub(super) fn pack_scalar_to_u32(
        &mut self,
        val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match scalar.kind {
            naga::ScalarKind::Uint => val,
            naga::ScalarKind::Sint | naga::ScalarKind::Float => {
                self.bitcast_kind(val, naga::ScalarKind::Uint, out)
            }
            naga::ScalarKind::Bool => {
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: val,
                        accept: c1,
                        reject: c0,
                    },
                )
            }
            _ => val,
        }
    }

    pub(super) fn unpack_u32_to_scalar(
        &mut self,
        word: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match scalar.kind {
            naga::ScalarKind::Uint => word,
            naga::ScalarKind::Sint => self.bitcast_kind(word, naga::ScalarKind::Sint, out),
            naga::ScalarKind::Float => self.bitcast_kind(word, naga::ScalarKind::Float, out),
            naga::ScalarKind::Bool => {
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: word,
                        right: c0,
                    },
                )
            }
            _ => word,
        }
    }

    pub(super) fn emit_sg_emul_shuffle_scalar(
        &mut self,
        val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        src_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if scalar.width == 8
            && matches!(scalar.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint)
        {
            let u64_val = if scalar.kind == naga::ScalarKind::Sint {
                self.bitcast_kind(val, naga::ScalarKind::Uint, out)
            } else {
                val
            };
            let (lo, hi) = self.split_u64_to_u32_pair(u64_val, out);
            let s_lo = self.emit_sg_emul_shuffle_scalar(lo, naga::Scalar::U32, src_idx, out)?;
            let s_hi = self.emit_sg_emul_shuffle_scalar(hi, naga::Scalar::U32, src_idx, out)?;
            let combined = self.combine_u32_pair_to_u64(s_lo, s_hi, out);
            return Ok(if scalar.kind == naga::ScalarKind::Sint {
                self.bitcast_kind(combined, naga::ScalarKind::Sint, out)
            } else {
                combined
            });
        }
        let gv = self.get_or_create_sg_emul_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(gv));
        let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let word = self.pack_scalar_to_u32(val, scalar, out);

        let dst_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: local_idx,
            },
        );
        out.push(
            naga::Statement::Store {
                pointer: dst_ptr,
                value: word,
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        let src_ptr = self.emit_expr(
            out,
            naga::Expression::Access {
                base: scratch_base,
                index: src_idx,
            },
        );
        let loaded = self.emit_expr(out, naga::Expression::Load { pointer: src_ptr });
        // Trailing barrier guarantees no WAR race with the next emulated subgroup call
        // reusing `_air2_sg_emul`.
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(self.unpack_u32_to_scalar(loaded, scalar, out))
    }

    pub(super) fn emit_sg_emul_shuffle(
        &mut self,
        val: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        src_idx: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(scalar) => {
                self.emit_sg_emul_shuffle_scalar(val, scalar, src_idx, out)
            }
            naga::TypeInner::Vector { size, scalar } => {
                let n = size as u32;
                let mut comps = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let c = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i,
                        },
                    );
                    comps.push(self.emit_sg_emul_shuffle_scalar(c, scalar, src_idx, out)?);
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
                "unsupported type for Baseline subgroup shuffle emulation".to_string(),
            )),
        }
    }

    pub(super) fn emit_sg_emul_identity_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        scalar: naga::Scalar,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if scalar.width == 8
            && matches!(scalar.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint)
        {
            self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
        }
        match (op, scalar.kind, scalar.width) {
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, naga::ScalarKind::Float, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, naga::ScalarKind::Sint, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I64(0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, naga::ScalarKind::Sint, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, _, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(0)))
            }
            (naga::SubgroupOperation::Add | naga::SubgroupOperation::Or | naga::SubgroupOperation::Xor, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
            (naga::SubgroupOperation::Mul, naga::ScalarKind::Float, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)))
            }
            (naga::SubgroupOperation::Mul, naga::ScalarKind::Sint, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I64(1)))
            }
            (naga::SubgroupOperation::Mul, naga::ScalarKind::Sint, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(1)))
            }
            (naga::SubgroupOperation::Mul, _, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(1)))
            }
            (naga::SubgroupOperation::Mul, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
            }
            (naga::SubgroupOperation::And, naga::ScalarKind::Sint, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I64(-1)))
            }
            (naga::SubgroupOperation::And, naga::ScalarKind::Sint, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(-1)))
            }
            (naga::SubgroupOperation::And, _, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u64::MAX)))
            }
            (naga::SubgroupOperation::And, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::MAX)))
            }
            (naga::SubgroupOperation::Any, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(false)))
            }
            (naga::SubgroupOperation::All, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)))
            }
            (naga::SubgroupOperation::Min, naga::ScalarKind::Float, _) => {
                self.emit_f32_lit(f32::INFINITY, out)
            }
            (naga::SubgroupOperation::Min, naga::ScalarKind::Sint, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I64(i64::MAX)))
            }
            (naga::SubgroupOperation::Min, naga::ScalarKind::Sint, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(i32::MAX)))
            }
            (naga::SubgroupOperation::Min, _, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(u64::MAX)))
            }
            (naga::SubgroupOperation::Min, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::MAX)))
            }
            (naga::SubgroupOperation::Max, naga::ScalarKind::Float, _) => {
                self.emit_f32_lit(f32::NEG_INFINITY, out)
            }
            (naga::SubgroupOperation::Max, naga::ScalarKind::Sint, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I64(i64::MIN)))
            }
            (naga::SubgroupOperation::Max, naga::ScalarKind::Sint, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(i32::MIN)))
            }
            (naga::SubgroupOperation::Max, _, 8) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U64(0)))
            }
            (naga::SubgroupOperation::Max, _, _) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
        }
    }

    pub(super) fn emit_sg_emul_combine_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        a: naga::Handle<naga::Expression>,
        b: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match op {
            naga::SubgroupOperation::Add => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Mul => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::And | naga::SubgroupOperation::All => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Or | naga::SubgroupOperation::Any => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Xor => self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ExclusiveOr,
                    left: a,
                    right: b,
                },
            ),
            naga::SubgroupOperation::Min => self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                },
            ),
            naga::SubgroupOperation::Max => self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                },
            ),
        }
    }

    pub(super) fn emit_sg_emul_collective_scalar(
        &mut self,
        op: naga::SubgroupOperation,
        collective_op: naga::CollectiveOperation,
        raw_val: naga::Handle<naga::Expression>,
        scalar: naga::Scalar,
        group_width: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let is_i64 = scalar.width == 8
            && matches!(scalar.kind, naga::ScalarKind::Uint | naga::ScalarKind::Sint);
        let gv = self.get_or_create_sg_emul_var()?;
        let scratch_base = self.add_pre_emit(naga::Expression::GlobalVariable(gv));
        let scratch_hi = if is_i64 {
            let gv_hi = self.get_or_create_sg_emul_hi_var()?;
            Some(self.add_pre_emit(naga::Expression::GlobalVariable(gv_hi)))
        } else {
            None
        };
        let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
        let wg_total = self.workgroup_total_threads();
        let lane_mask = group_width - 1;
        let base_mask = !lane_mask;

        // Under a non-uniform predicate, inactive lanes contribute the algebraic identity so
        // reductions and scans match active-lane subgroup semantics exactly.
        let eff_val = if let Some(pred) = self.active_pred {
            let ident = self.emit_sg_emul_identity_scalar(op, scalar, out);
            self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: pred,
                    accept: raw_val,
                    reject: ident,
                },
            )
        } else {
            raw_val
        };

        self.store_sg_emul_slot(scratch_base, scratch_hi, local_idx, eff_val, scalar, out);
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        // For Any/All, accumulate packed 0u/1u values in u32 for compact bitwise AND/OR.
        let acc_scalar = if matches!(op, naga::SubgroupOperation::Any | naga::SubgroupOperation::All)
        {
            naga::Scalar::U32
        } else {
            scalar
        };

        if matches!(collective_op, naga::CollectiveOperation::Reduce) {
            // Parallel log2(group_width) pairwise tree reduction (`stride = 1, 2, 4, ...`).
            // Matches hardware pairwise SIMD reduction trees, requires zero local loop vars,
            // and keeps every `workgroupBarrier()` strictly workgroup-uniform.
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let needs_bounds = !wg_total.is_multiple_of(group_width);
            let wg_lit = if needs_bounds {
                Some(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total))))
            } else {
                None
            };
            let mut stride = 1u32;
            while stride < group_width && stride < wg_total {
                let stage_mask = (stride << 1) - 1;
                let sm_lit =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(stage_mask)));
                let st_lit =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(stride)));
                let rem = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: sm_lit,
                    },
                );
                let is_pair_root = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: rem,
                        right: c0,
                    },
                );
                let partner_idx = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: local_idx,
                        right: st_lit,
                    },
                );
                let cond = if let Some(wg_l) = wg_lit {
                    let in_bounds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: partner_idx,
                            right: wg_l,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LogicalAnd,
                            left: is_pair_root,
                            right: in_bounds,
                        },
                    )
                } else {
                    is_pair_root
                };
                let mut combine_blk = naga::Block::new();
                let lhs_val = self.load_sg_emul_slot(
                    scratch_base,
                    scratch_hi,
                    local_idx,
                    acc_scalar,
                    &mut combine_blk,
                );
                let rhs_val = self.load_sg_emul_slot(
                    scratch_base,
                    scratch_hi,
                    partner_idx,
                    acc_scalar,
                    &mut combine_blk,
                );
                let combined =
                    self.emit_sg_emul_combine_scalar(op, lhs_val, rhs_val, &mut combine_blk);
                self.store_sg_emul_slot(
                    scratch_base,
                    scratch_hi,
                    local_idx,
                    combined,
                    acc_scalar,
                    &mut combine_blk,
                );
                out.push(
                    naga::Statement::If {
                        condition: cond,
                        accept: combine_blk,
                        reject: naga::Block::new(),
                    },
                    naga::Span::UNDEFINED,
                );
                out.push(
                    naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                    naga::Span::UNDEFINED,
                );
                stride <<= 1;
            }
            let bmask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(base_mask)));
            let read_idx = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: bmask,
                },
            );
            let res_val = self.load_sg_emul_slot(scratch_base, scratch_hi, read_idx, scalar, out);
            out.push(
                naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
                naga::Span::UNDEFINED,
            );
            return Ok(res_val);
        }

        let acc_ty = match (acc_scalar.kind, acc_scalar.width) {
            (naga::ScalarKind::Uint, 8) => {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::U64), None)
            }
            (naga::ScalarKind::Sint, 8) => {
                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::I64), None)
            }
            (naga::ScalarKind::Uint, _) => self.ty_u32,
            (naga::ScalarKind::Float, _) => self.ty_f32,
            (naga::ScalarKind::Sint, _) => {
                add_type(&mut self.module, naga::TypeInner::Scalar(naga::Scalar::I32), None)
            }
            (naga::ScalarKind::Bool, _) => self.ty_bool,
            _ => self.ty_u32,
        };
        let acc_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_sg_acc".to_string()),
                ty: acc_ty,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let idx_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_sg_i".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let acc_ptr = self.add_pre_emit(naga::Expression::LocalVariable(acc_var));
        let idx_ptr = self.add_pre_emit(naga::Expression::LocalVariable(idx_var));

        let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(lane_mask)));
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        let lane = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: local_idx,
                right: mask_lit,
            },
        );
        let is_lane0 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Equal,
                left: lane,
                right: c0,
            },
        );

        let mut lane0_blk = naga::Block::new();
        let gw_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(group_width)));
        let sg_len = if wg_total.is_multiple_of(group_width) {
            gw_lit
        } else {
            let wg_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
            let rem = self.emit_expr(
                &mut lane0_blk,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: wg_lit,
                    right: local_idx,
                },
            );
            self.emit_expr(
                &mut lane0_blk,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: gw_lit,
                    arg1: Some(rem),
                    arg2: None,
                    arg3: None,
                },
            )
        };

        let is_exclusive = matches!(collective_op, naga::CollectiveOperation::ExclusiveScan);
        let init_acc = self.emit_sg_emul_identity_scalar(op, acc_scalar, &mut lane0_blk);
        lane0_blk.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: init_acc,
            },
            naga::Span::UNDEFINED,
        );
        lane0_blk.push(
            naga::Statement::Store {
                pointer: idx_ptr,
                value: c0,
            },
            naga::Span::UNDEFINED,
        );
        let mut loop_body = naga::Block::new();
        let cur_i = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: idx_ptr });
        let done = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::GreaterEqual,
                left: cur_i,
                right: sg_len,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: done,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        let slot_idx = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: local_idx,
                right: cur_i,
            },
        );
        let elem_val = self.load_sg_emul_slot(
            scratch_base,
            scratch_hi,
            slot_idx,
            acc_scalar,
            &mut loop_body,
        );
        let cur_acc = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: acc_ptr });
        let next_acc = self.emit_sg_emul_combine_scalar(op, cur_acc, elem_val, &mut loop_body);
        let write_val = if is_exclusive { cur_acc } else { next_acc };
        self.store_sg_emul_slot(
            scratch_base,
            scratch_hi,
            slot_idx,
            write_val,
            acc_scalar,
            &mut loop_body,
        );
        loop_body.push(
            naga::Statement::Store {
                pointer: acc_ptr,
                value: next_acc,
            },
            naga::Span::UNDEFINED,
        );
        let next_i = self.emit_expr(
            &mut loop_body,
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: cur_i,
                right: c1,
            },
        );
        loop_body.push(
            naga::Statement::Store {
                pointer: idx_ptr,
                value: next_i,
            },
            naga::Span::UNDEFINED,
        );
        lane0_blk.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );

        out.push(
            naga::Statement::If {
                condition: is_lane0,
                accept: lane0_blk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );

        let res_val = self.load_sg_emul_slot(scratch_base, scratch_hi, local_idx, scalar, out);
        out.push(
            naga::Statement::ControlBarrier(naga::Barrier::WORK_GROUP),
            naga::Span::UNDEFINED,
        );
        Ok(res_val)
    }

    pub(super) fn emit_sg_emul_collective(
        &mut self,
        op: naga::SubgroupOperation,
        collective_op: naga::CollectiveOperation,
        val: naga::Handle<naga::Expression>,
        nty: naga::Handle<naga::Type>,
        group_width: u32,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match self.module.types[nty].inner {
            naga::TypeInner::Scalar(scalar) => self.emit_sg_emul_collective_scalar(
                op,
                collective_op,
                val,
                scalar,
                group_width,
                out,
            ),
            naga::TypeInner::Vector { size, scalar } => {
                let n = size as u32;
                let mut comps = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let c = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i,
                        },
                    );
                    comps.push(self.emit_sg_emul_collective_scalar(
                        op,
                        collective_op,
                        c,
                        scalar,
                        group_width,
                        out,
                    )?);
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
                "unsupported type for Baseline subgroup collective emulation".to_string(),
            )),
        }
    }

    pub(super) fn emit_sg_emul_clamped_idx(
        &mut self,
        raw_idx: naga::Handle<naga::Expression>,
        local_idx: naga::Handle<naga::Expression>,
        group_width: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let wg_total = self.workgroup_total_threads();
        if wg_total.is_multiple_of(group_width) {
            raw_idx
        } else {
            let wg_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
            let in_bounds = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Less,
                    left: raw_idx,
                    right: wg_lit,
                },
            );
            self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: in_bounds,
                    accept: raw_idx,
                    reject: local_idx,
                },
            )
        }
    }

    fn subgroup_op_type(
        &mut self,
        ret_ty: TypeId,
    ) -> Result<(naga::Handle<naga::Type>, bool), AirError> {
        if self.use_native_f16() && self.is_half_scalar_or_vec(ret_ty) {
            let f32_ty = match self.air.get_type(ret_ty)? {
                AirType::Vector { len, .. } => {
                    let vs = super::to_vec_size(*len)?;
                    super::add_type(
                        &mut self.module,
                        naga::TypeInner::Vector {
                            size: vs,
                            scalar: naga::Scalar::F32,
                        },
                        None,
                    )
                }
                _ => self.ty_f32,
            };
            Ok((f32_ty, true))
        } else {
            Ok((self.lower_value_type(ret_ty)?, false))
        }
    }

    pub(super) fn try_emit_quad_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        let stem = name.strip_prefix("air.quad_").unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        let (nty, widen_f16) = self.subgroup_op_type(ret_ty)?;
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;

        if matches!(
            base,
            "sum" | "product" | "min" | "max" | "and" | "or" | "xor"
        ) {
            if baseline {
                let op = match base {
                    "sum" => naga::SubgroupOperation::Add,
                    "product" => naga::SubgroupOperation::Mul,
                    "min" => naga::SubgroupOperation::Min,
                    "max" => naga::SubgroupOperation::Max,
                    "and" => naga::SubgroupOperation::And,
                    "or" => naga::SubgroupOperation::Or,
                    "xor" => naga::SubgroupOperation::Xor,
                    _ => unreachable!(),
                };
                let raw_arg = self.eval_value(args[0], out)?;
                let raw_arg = if widen_f16 {
                    self.ensure_f32_expr(raw_arg, out)
                } else {
                    raw_arg
                };
                let is_signed_minmax = matches!(base, "min" | "max") && stem.contains(".s.");
                if is_signed_minmax {
                    let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                    let s_ty = self.signed_naga_type_like(ret_ty)?;
                    let res = self.emit_sg_emul_collective(
                        op,
                        naga::CollectiveOperation::Reduce,
                        s_arg,
                        s_ty,
                        4,
                        out,
                    )?;
                    let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                    return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
                }
                let res = self.emit_sg_emul_collective(
                    op,
                    naga::CollectiveOperation::Reduce,
                    raw_arg,
                    nty,
                    4,
                    out,
                )?;
                let res = if widen_f16 {
                    self.adapt_f32_to_air_float(res, ret_ty, out)
                } else {
                    self.mask_narrow_uint(res, ret_ty, out)?
                };
                return Ok(Some(res));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let raw_cur = self.eval_value(args[0], out)?;
            let mut cur = if widen_f16 {
                self.ensure_f32_expr(raw_cur, out)
            } else {
                raw_cur
            };
            let is_signed_minmax = matches!(base, "min" | "max") && stem.contains(".s.");
            for mask in [1u32, 2u32] {
                let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(mask)));
                let peer = self.emit_hw_subgroup_gather(
                    naga::GatherMode::ShuffleXor(mask_lit),
                    cur,
                    nty,
                    out,
                );
                cur = match base {
                    "sum" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "product" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "and" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "or" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "xor" => self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: cur,
                            right: peer,
                        },
                    ),
                    "min" | "max" => {
                        let fun = if base == "min" {
                            naga::MathFunction::Min
                        } else {
                            naga::MathFunction::Max
                        };
                        if is_signed_minmax {
                            let s0 = self.as_signed(cur, ret_ty, out)?;
                            let s1 = self.as_signed(peer, ret_ty, out)?;
                            let sm = self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun,
                                    arg: s0,
                                    arg1: Some(s1),
                                    arg2: None,
                                    arg3: None,
                                },
                            );
                            let u = self.bitcast_kind(sm, naga::ScalarKind::Uint, out);
                            self.mask_narrow_uint(u, ret_ty, out)?
                        } else {
                            self.emit_expr(
                                out,
                                naga::Expression::Math {
                                    fun,
                                    arg: cur,
                                    arg1: Some(peer),
                                    arg2: None,
                                    arg3: None,
                                },
                            )
                        }
                    }
                    _ => unreachable!(),
                };
            }
            let res = if widen_f16 {
                self.adapt_f32_to_air_float(cur, ret_ty, out)
            } else {
                cur
            };
            return Ok(Some(res));
        }

        if base == "broadcast" && args.len() >= 2 {
            let argument = self.eval_value(args[0], out)?;
            let argument = if widen_f16 {
                self.ensure_f32_expr(argument, out)
            } else {
                argument
            };
            let idx = self.eval_u32_index(args[1], out)?;
            let mask_base = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(!3u32)));
            let mask_q = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3u32)));
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let qbase = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: mask_base,
                    },
                );
                let qoff = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: idx,
                        right: mask_q,
                    },
                );
                let raw_src = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: qbase,
                        right: qoff,
                    },
                );
                let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 4, out);
                let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                return Ok(Some(if widen_f16 {
                    self.adapt_f32_to_air_float(res, ret_ty, out)
                } else {
                    res
                }));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let lane = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
            let qbase = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: lane,
                    right: mask_base,
                },
            );
            let qoff = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: idx,
                    right: mask_q,
                },
            );
            let target = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: qbase,
                    right: qoff,
                },
            );
            let res = self.emit_hw_subgroup_gather(
                naga::GatherMode::Shuffle(target),
                argument,
                nty,
                out,
            );
            return Ok(Some(if widen_f16 {
                self.adapt_f32_to_air_float(res, ret_ty, out)
            } else {
                res
            }));
        }

        if base == "shuffle_xor" && args.len() >= 2 {
            let argument = self.eval_value(args[0], out)?;
            let argument = if widen_f16 {
                self.ensure_f32_expr(argument, out)
            } else {
                argument
            };
            let idx = self.eval_u32_index(args[1], out)?;
            let mask_q = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3u32)));
            let qxor = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: idx,
                    right: mask_q,
                },
            );
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let raw_src = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ExclusiveOr,
                        left: local_idx,
                        right: qxor,
                    },
                );
                let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 4, out);
                let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                return Ok(Some(if widen_f16 {
                    self.adapt_f32_to_air_float(res, ret_ty, out)
                } else {
                    res
                }));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let res = self.emit_hw_subgroup_gather(
                naga::GatherMode::ShuffleXor(qxor),
                argument,
                nty,
                out,
            );
            return Ok(Some(if widen_f16 {
                self.adapt_f32_to_air_float(res, ret_ty, out)
            } else {
                res
            }));
        }

        Ok(None)
    }

    pub(super) fn try_emit_subgroup_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out_i64_hi: &mut Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        let stem = name.strip_prefix("air.simd_").unwrap_or("");
        let base = stem.split('.').next().unwrap_or("");
        let (nty, widen_f16) = self.subgroup_op_type(ret_ty)?;
        let baseline = self.options.effective_matrix_tier() == SubgroupMatrixTier::Baseline;

        // Subgroup ballot (`air.simd_ballot.i64` / `air.simd_ballot.*`).
        if base == "ballot" && !args.is_empty() {
            let pred = self.eval_bool(args[0], out)?;
            if baseline {
                let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
                let lane = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: local_idx,
                        right: c31,
                    },
                );
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let lane_bit = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: c1,
                        right: lane,
                    },
                );
                let contrib = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: pred,
                        accept: lane_bit,
                        reject: c0,
                    },
                );
                let mask = self.emit_sg_emul_collective(
                    naga::SubgroupOperation::Or,
                    naga::CollectiveOperation::Reduce,
                    contrib,
                    self.ty_u32,
                    32,
                    out,
                )?;
                if self.use_native_i64() && matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64)))
                {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    return Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: mask,
                            target: naga::Scalar::U64,
                        },
                    )));
                }
                return Ok(Some(mask));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            let ballot = self.add_pre_emit(naga::Expression::SubgroupBallotResult);
            out.push(
                naga::Statement::SubgroupBallot {
                    predicate: Some(pred),
                    result: ballot,
                },
                naga::Span::UNDEFINED,
            );
            let low32 = self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: ballot,
                    index: 0,
                },
            );
            if matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64))) {
                let high32 = self.emit_expr(
                    out,
                    naga::Expression::AccessIndex {
                        base: ballot,
                        index: 1,
                    },
                );
                if self.use_native_i64() {
                    return Ok(Some(self.combine_u32_pair_to_u64(low32, high32, out)));
                }
                *out_i64_hi = Some(high32);
            }
            return Ok(Some(low32));
        }

        // Collective reductions & scans.
        let collective = match base {
            "sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::Reduce,
            )),
            "product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::Reduce,
            )),
            "min" => Some((
                naga::SubgroupOperation::Min,
                naga::CollectiveOperation::Reduce,
            )),
            "max" => Some((
                naga::SubgroupOperation::Max,
                naga::CollectiveOperation::Reduce,
            )),
            "and" => Some((
                naga::SubgroupOperation::And,
                naga::CollectiveOperation::Reduce,
            )),
            "or" => Some((
                naga::SubgroupOperation::Or,
                naga::CollectiveOperation::Reduce,
            )),
            "xor" => Some((
                naga::SubgroupOperation::Xor,
                naga::CollectiveOperation::Reduce,
            )),
            "all" => Some((
                naga::SubgroupOperation::All,
                naga::CollectiveOperation::Reduce,
            )),
            "any" => Some((
                naga::SubgroupOperation::Any,
                naga::CollectiveOperation::Reduce,
            )),
            "prefix_inclusive_sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::InclusiveScan,
            )),
            "prefix_exclusive_sum" => Some((
                naga::SubgroupOperation::Add,
                naga::CollectiveOperation::ExclusiveScan,
            )),
            "prefix_inclusive_product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::InclusiveScan,
            )),
            "prefix_exclusive_product" => Some((
                naga::SubgroupOperation::Mul,
                naga::CollectiveOperation::ExclusiveScan,
            )),
            _ => None,
        };
        if let Some((op, collective_op)) = collective {
            let raw_arg = if matches!(
                op,
                naga::SubgroupOperation::All | naga::SubgroupOperation::Any
            ) {
                self.eval_bool(args[0], out)?
            } else {
                let v = self.eval_value(args[0], out)?;
                if widen_f16 {
                    self.ensure_f32_expr(v, out)
                } else {
                    v
                }
            };
            let signed_minmax =
                matches!(base, "min" | "max") && stem.contains(".s.");
            let avoid_i64_sg =
                !self.options.has_subgroup_extended_types && self.naga_type_is_i64(nty);
            if !baseline
                && avoid_i64_sg
                && matches!(
                    op,
                    naga::SubgroupOperation::And
                        | naga::SubgroupOperation::Or
                        | naga::SubgroupOperation::Xor
                )
                && matches!(collective_op, naga::CollectiveOperation::Reduce)
            {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                let res =
                    self.emit_hw_i64_bitwise_collective(op, collective_op, raw_arg, nty, out);
                return Ok(Some(res));
            }
            if baseline || avoid_i64_sg {
                if !baseline && self.entry_meta.stage != ShaderStageKind::Compute {
                    return Err(AirError::Lower(
                        "64-bit subgroup collective in non-compute stage requires shaderSubgroupExtendedTypes"
                            .to_string(),
                    ));
                }
                if signed_minmax {
                    let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                    let s_ty = self.signed_naga_type_like(ret_ty)?;
                    let res = self.emit_sg_emul_collective(op, collective_op, s_arg, s_ty, 32, out)?;
                    let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                    return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
                }
                let res = self.emit_sg_emul_collective(op, collective_op, raw_arg, nty, 32, out)?;
                if widen_f16 {
                    return Ok(Some(self.adapt_f32_to_air_float(res, ret_ty, out)));
                }
                if matches!(self.air.get_type(ret_ty), Ok(AirType::Int(bits)) if *bits < 32 && *bits > 1) {
                    return Ok(Some(self.mask_narrow_uint(res, ret_ty, out)?));
                }
                return Ok(Some(res));
            }
            self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
            if signed_minmax {
                let s_arg = self.as_signed(raw_arg, ret_ty, out)?;
                let s_ty = self.signed_naga_type_like(ret_ty)?;
                let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: s_ty });
                out.push(
                    naga::Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument: s_arg,
                        result: res,
                    },
                    naga::Span::UNDEFINED,
                );
                let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
            }
            let res = self.add_pre_emit(naga::Expression::SubgroupOperationResult { ty: nty });
            out.push(
                naga::Statement::SubgroupCollectiveOperation {
                    op,
                    collective_op,
                    argument: raw_arg,
                    result: res,
                },
                naga::Span::UNDEFINED,
            );
            return Ok(Some(if widen_f16 {
                self.adapt_f32_to_air_float(res, ret_ty, out)
            } else {
                res
            }));
        }

        // Subgroup shuffles & broadcasts.
        if baseline {
            let local_idx = self.ensure_naga_builtin_arg(AirBuiltin::LocalInvocationIndex)?;
            let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
            let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
            let base_mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(!31u32)));
            let sg_base = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: base_mask,
                },
            );
            let lane = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: local_idx,
                    right: c31,
                },
            );
            match base {
                "broadcast_first" => {
                    let argument = self.eval_value(args[0], out)?;
                    let argument = if widen_f16 {
                        self.ensure_f32_expr(argument, out)
                    } else {
                        argument
                    };
                    let res = self.emit_sg_emul_shuffle(argument, nty, sg_base, out)?;
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                "broadcast" | "shuffle" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let argument = if widen_f16 {
                        self.ensure_f32_expr(argument, out)
                    } else {
                        argument
                    };
                    let idx = self.eval_u32_index(args[1], out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: idx,
                            right: c31,
                        },
                    );
                    let raw_src = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: masked,
                        },
                    );
                    let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 32, out);
                    let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                "shuffle_xor" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let argument = if widen_f16 {
                        self.ensure_f32_expr(argument, out)
                    } else {
                        argument
                    };
                    let mask = self.eval_u32_index(args[1], out)?;
                    let masked = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: mask,
                            right: c31,
                        },
                    );
                    let xored_lane = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::ExclusiveOr,
                            left: lane,
                            right: masked,
                        },
                    );
                    let raw_src = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: xored_lane,
                        },
                    );
                    let src_idx = self.emit_sg_emul_clamped_idx(raw_src, local_idx, 32, out);
                    let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                "shuffle_down" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let argument = if widen_f16 {
                        self.ensure_f32_expr(argument, out)
                    } else {
                        argument
                    };
                    let delta = self.eval_u32_index(args[1], out)?;
                    let delta_ok = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: delta,
                            right: c32,
                        },
                    );
                    let target_lane = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: delta,
                        },
                    );
                    let lane_ok = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: target_lane,
                            right: c32,
                        },
                    );
                    let in_sg = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: delta_ok,
                            right: lane_ok,
                        },
                    );
                    let cand_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: local_idx,
                            right: delta,
                        },
                    );
                    let wg_total = self.workgroup_total_threads();
                    let in_bounds = if wg_total.is_multiple_of(32) {
                        in_sg
                    } else {
                        let wg_lit = self
                            .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(wg_total)));
                        let wg_ok = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: cand_idx,
                                right: wg_lit,
                            },
                        );
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: in_sg,
                                right: wg_ok,
                            },
                        )
                    };
                    let src_idx = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: in_bounds,
                            accept: cand_idx,
                            reject: local_idx,
                        },
                    );
                    let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                "shuffle_up" if args.len() >= 2 => {
                    let argument = self.eval_value(args[0], out)?;
                    let argument = if widen_f16 {
                        self.ensure_f32_expr(argument, out)
                    } else {
                        argument
                    };
                    let delta = self.eval_u32_index(args[1], out)?;
                    let in_bounds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LessEqual,
                            left: delta,
                            right: lane,
                        },
                    );
                    let cand_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: local_idx,
                            right: delta,
                        },
                    );
                    let src_idx = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: in_bounds,
                            accept: cand_idx,
                            reject: local_idx,
                        },
                    );
                    let res = self.emit_sg_emul_shuffle(argument, nty, src_idx, out)?;
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                "shuffle_and_fill_up" | "shuffle_and_fill_down" if args.len() >= 4 => {
                    let is_up = base == "shuffle_and_fill_up";
                    let data = self.eval_value(args[0], out)?;
                    let data = if widen_f16 {
                        self.ensure_f32_expr(data, out)
                    } else {
                        data
                    };
                    let fill = self.eval_value(args[1], out)?;
                    let fill = if widen_f16 {
                        self.ensure_f32_expr(fill, out)
                    } else {
                        fill
                    };
                    let delta = self.eval_u32_index(args[2], out)?;
                    let modulo_raw = self.eval_u32_index(args[3], out)?;
                    let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let modulo = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: modulo_raw,
                            arg1: Some(c1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let pos = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Modulo,
                            left: lane,
                            right: modulo,
                        },
                    );
                    let (use_fill, data_src_raw, fill_src_raw) = if is_up {
                        let uf = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Less,
                                left: pos,
                                right: delta,
                            },
                        );
                        let ds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: lane,
                                right: delta,
                            },
                        );
                        let lm = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: lane,
                                right: modulo,
                            },
                        );
                        let fs = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: lm,
                                right: delta,
                            },
                        );
                        (uf, ds, fs)
                    } else {
                        let pd = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: pos,
                                right: delta,
                            },
                        );
                        let uf = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left: pd,
                                right: modulo,
                            },
                        );
                        let ds = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Add,
                                left: lane,
                                right: delta,
                            },
                        );
                        let fs = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: ds,
                                right: modulo,
                            },
                        );
                        (uf, ds, fs)
                    };
                    let data_lane = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: lane,
                            reject: data_src_raw,
                        },
                    );
                    let fill_lane = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: fill_src_raw,
                            reject: lane,
                        },
                    );
                    let data_lane_m = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: data_lane,
                            right: c31,
                        },
                    );
                    let fill_lane_m = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::And,
                            left: fill_lane,
                            right: c31,
                        },
                    );
                    let data_raw_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: data_lane_m,
                        },
                    );
                    let fill_raw_idx = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::InclusiveOr,
                            left: sg_base,
                            right: fill_lane_m,
                        },
                    );
                    let data_idx = self.emit_sg_emul_clamped_idx(data_raw_idx, local_idx, 32, out);
                    let fill_idx = self.emit_sg_emul_clamped_idx(fill_raw_idx, local_idx, 32, out);
                    let from_data = self.emit_sg_emul_shuffle(data, nty, data_idx, out)?;
                    let from_fill = self.emit_sg_emul_shuffle(fill, nty, fill_idx, out)?;
                    let res = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: use_fill,
                            accept: from_fill,
                            reject: from_data,
                        },
                    );
                    return Ok(Some(if widen_f16 {
                        self.adapt_f32_to_air_float(res, ret_ty, out)
                    } else {
                        res
                    }));
                }
                _ => return Ok(None),
            }
        }

        let mode = match base {
            "broadcast_first" => Some(naga::GatherMode::BroadcastFirst),
            "broadcast" if args.len() >= 2 => {
                let idx = self.eval_u32_index(args[1], out)?;
                Some(naga::GatherMode::Broadcast(idx))
            }
            "shuffle" if args.len() >= 2 => {
                let idx = self.eval_u32_index(args[1], out)?;
                Some(naga::GatherMode::Shuffle(idx))
            }
            "shuffle_xor" if args.len() >= 2 => {
                let idx = self.eval_u32_index(args[1], out)?;
                Some(naga::GatherMode::ShuffleXor(idx))
            }
            "shuffle_down" if args.len() >= 2 => {
                let idx = self.eval_u32_index(args[1], out)?;
                Some(naga::GatherMode::ShuffleDown(idx))
            }
            "shuffle_up" if args.len() >= 2 => {
                let idx = self.eval_u32_index(args[1], out)?;
                Some(naga::GatherMode::ShuffleUp(idx))
            }
            _ => None,
        };
            if let Some(m) = mode {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                let argument = self.eval_value(args[0], out)?;
                let argument = if widen_f16 {
                    self.ensure_f32_expr(argument, out)
                } else {
                    argument
                };
                let res = self.emit_hw_subgroup_gather(m, argument, nty, out);
                return Ok(Some(if widen_f16 {
                    self.adapt_f32_to_air_float(res, ret_ty, out)
                } else {
                    res
                }));
            }
            if matches!(base, "shuffle_and_fill_up" | "shuffle_and_fill_down") && args.len() >= 4 {
                self.used_capabilities |= naga::valid::Capabilities::SUBGROUP;
                let is_up = base == "shuffle_and_fill_up";
                let data = self.eval_value(args[0], out)?;
                let data = if widen_f16 {
                    self.ensure_f32_expr(data, out)
                } else {
                    data
                };
                let fill = self.eval_value(args[1], out)?;
                let fill = if widen_f16 {
                    self.ensure_f32_expr(fill, out)
                } else {
                    fill
                };
                let delta = self.eval_u32_index(args[2], out)?;
                let modulo_raw = self.eval_u32_index(args[3], out)?;
                let lane = self.ensure_naga_builtin_arg(AirBuiltin::SubgroupLocalInvocationId)?;
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let modulo = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Max,
                        arg: modulo_raw,
                        arg1: Some(c1),
                        arg2: None,
                        arg3: None,
                    },
                );
                let pos = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Modulo,
                        left: lane,
                        right: modulo,
                    },
                );
                let (use_fill, data_src_raw, fill_src_raw) = if is_up {
                    let uf = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: pos,
                            right: delta,
                        },
                    );
                    let ds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: lane,
                            right: delta,
                        },
                    );
                    let lm = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: modulo,
                        },
                    );
                    let fs = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: lm,
                            right: delta,
                        },
                    );
                    (uf, ds, fs)
                } else {
                    let pd = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: pos,
                            right: delta,
                        },
                    );
                    let uf = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::GreaterEqual,
                            left: pd,
                            right: modulo,
                        },
                    );
                    let ds = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lane,
                            right: delta,
                        },
                    );
                    let fs = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            left: ds,
                            right: modulo,
                        },
                    );
                    (uf, ds, fs)
                };
                let data_src = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: lane,
                        reject: data_src_raw,
                    },
                );
                let fill_src = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: fill_src_raw,
                        reject: lane,
                    },
                );
                let from_data = self.emit_hw_subgroup_gather(
                    naga::GatherMode::Shuffle(data_src),
                    data,
                    nty,
                    out,
                );
                let from_fill = self.emit_hw_subgroup_gather(
                    naga::GatherMode::Shuffle(fill_src),
                    fill,
                    nty,
                    out,
                );
                let res = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: use_fill,
                        accept: from_fill,
                        reject: from_data,
                    },
                );
                return Ok(Some(if widen_f16 {
                    self.adapt_f32_to_air_float(res, ret_ty, out)
                } else {
                    res
                }));
            }
            Ok(None)
    }

}
