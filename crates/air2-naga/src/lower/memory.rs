// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Atomics and word/subword memory load/store lowering.

use air2_core::air_ir::{AirType, AtomicRmwOp, TypeId};
use air2_core::error::AirError;
use air2_core::quirks::GpuQuirkFlags;
use air2_core::refusal::{Air2Refusal, RefusalReason};

use super::{
    ByteOffset, LowerCtx, PtrBase, PtrInfo, StorageElemKind, MAX_NAGA_EXPRS, MAX_RECURSION_DEPTH,
    MAX_UNROLLED_AGG_ELEMS, U16_MASK, U8_MASK,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn emit_atomic_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_u32,
                zero,
                "atomic RMW",
                out,
                |this, arm, blk| this.emit_atomic_rmw(PtrInfo::single(arm, off), op, val, blk),
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        let afun = match op {
            AtomicRmwOp::Add => naga::AtomicFunction::Add,
            AtomicRmwOp::Sub => naga::AtomicFunction::Subtract,
            AtomicRmwOp::And => naga::AtomicFunction::And,
            AtomicRmwOp::Or => naga::AtomicFunction::InclusiveOr,
            AtomicRmwOp::Xor => naga::AtomicFunction::ExclusiveOr,
            AtomicRmwOp::Min | AtomicRmwOp::UMin => naga::AtomicFunction::Min,
            AtomicRmwOp::Max | AtomicRmwOp::UMax => naga::AtomicFunction::Max,
            AtomicRmwOp::Xchg => naga::AtomicFunction::Exchange { compare: None },
        };
        let res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: self.ty_u32,
            comparison: false,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: afun,
                value: val,
                result: Some(res),
            },
            naga::Span::UNDEFINED,
        );
        Ok(res)
    }

    /// Race-free `atomicCompareExchangeWeak` CAS loop for FP32 atomic RMW (`add`/`sub`/`min`/`max`/`xchg`).
    pub(super) fn emit_atomic_fp32_rmw(
        &mut self,
        pinfo: PtrInfo,
        op: AtomicRmwOp,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero_f = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_f32,
                zero_f,
                "atomic FP32 RMW",
                out,
                |this, arm, blk| {
                    this.emit_atomic_fp32_rmw(PtrInfo::single(arm, off), op, val, blk)
                },
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        if matches!(op, AtomicRmwOp::Xchg) {
            let bits = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
            let old_bits = self.add_pre_emit(naga::Expression::AtomicResult {
                ty: self.ty_u32,
                comparison: false,
            });
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::Exchange { compare: None },
                    value: bits,
                    result: Some(old_bits),
                },
                naga::Span::UNDEFINED,
            );
            return Ok(self.bitcast_kind(old_bits, naga::ScalarKind::Float, out));
        }

        if self
            .options
            .quirk_flags
            .contains(GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK)
        {
            return Err(Air2Refusal::new(
                RefusalReason::DriverQuirkBlocked,
                &self.func.name,
                "float atomic CAS loop requires atomicCompareExchangeWeak, blocked by active driver quirk",
            )
            .with_capability("atomicCompareExchangeWeak")
            .into_error());
        }

        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_fatom_old".to_string()),
                ty: self.ty_f32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));

        let mut loop_body = naga::Block::new();
        let old_bits = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_f = self.bitcast_kind(old_bits, naga::ScalarKind::Float, &mut loop_body);
        let new_f = match op {
            AtomicRmwOp::Add => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Sub => self.emit_expr(
                &mut loop_body,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: old_f,
                    right: val,
                },
            ),
            AtomicRmwOp::Min | AtomicRmwOp::UMin => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Min,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            AtomicRmwOp::Max | AtomicRmwOp::UMax => self.emit_expr(
                &mut loop_body,
                naga::Expression::Math {
                    fun: naga::MathFunction::Max,
                    arg: old_f,
                    arg1: Some(val),
                    arg2: None,
                    arg3: None,
                },
            ),
            _ => {
                return Err(AirError::Lower(format!(
                    "unsupported float atomic RMW op {op:?}"
                )));
            }
        };
        let new_bits = self.bitcast_kind(new_f, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_bits),
                },
                value: new_bits,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let exchanged = self.emit_expr(
            &mut loop_body,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_f,
            },
            naga::Span::UNDEFINED,
        );
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: exchanged,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
    }

    /// Lower `air.atomic.{global,local}.cmpxchg.{weak,strong}.i32(dst, expected_ptr, desired, ...)`.
    /// Updates `*expected_ptr` with the previous value and returns `1u` on exchange or `0u` otherwise.
    pub(super) fn emit_atomic_cmpxchg(
        &mut self,
        dst_pinfo: PtrInfo,
        exp_pinfo: PtrInfo,
        desired: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = dst_pinfo.base {
            let off = dst_pinfo.offset;
            // Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero (1) on failure.
            let fail_u32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                dst_pinfo.tag,
                off,
                self.ty_u32,
                fail_u32,
                "atomic cmpxchg",
                out,
                |this, arm, blk| {
                    this.emit_atomic_cmpxchg(PtrInfo::single(arm, off), exp_pinfo, desired, blk)
                },
            );
        }
        if self
            .options
            .quirk_flags
            .contains(GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK)
        {
            return Err(Air2Refusal::new(
                RefusalReason::DriverQuirkBlocked,
                &self.func.name,
                "atomic compare-exchange requires atomicCompareExchangeWeak, blocked by active driver quirk",
            )
            .with_capability("atomicCompareExchangeWeak")
            .into_error());
        }
        let word_ptr = self.word_ptr_expr(dst_pinfo.base, dst_pinfo.offset, out)?;
        let expected = self.load_u32_word(exp_pinfo, out)?;
        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        out.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(expected),
                },
                value: desired,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let old_val = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 0,
            },
        );
        let exchanged = self.emit_expr(
            out,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        self.store_u32_word(exp_pinfo, old_val, out)?;
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
        // Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero on failure.
        Ok(self.emit_expr(
            out,
            naga::Expression::Select {
                condition: exchanged,
                accept: c0,
                reject: c1,
            },
        ))
    }

    /// Race-free signed `i32` atomic min/max over `atomic<u32>` storage using CAS.
    pub(super) fn emit_atomic_i32_minmax(
        &mut self,
        pinfo: PtrInfo,
        is_max: bool,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            return self.emit_multi_ptr_atomic_dispatch(
                id,
                pinfo.tag,
                off,
                self.ty_u32,
                zero,
                "atomic signed min/max",
                out,
                |this, arm, blk| {
                    this.emit_atomic_i32_minmax(PtrInfo::single(arm, off), is_max, val, blk)
                },
            );
        }
        let word_ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        if self
            .options
            .quirk_flags
            .contains(GpuQuirkFlags::AVOID_ATOMIC_CMPXCHG_WEAK)
        {
            return Err(Air2Refusal::new(
                RefusalReason::DriverQuirkBlocked,
                &self.func.name,
                "signed i32 atomic min/max CAS loop requires atomicCompareExchangeWeak, blocked by active driver quirk",
            )
            .with_capability("atomicCompareExchangeWeak")
            .into_error());
        }

        let cas_ty = self.module.generate_predeclared_type(
            naga::PredeclaredType::AtomicCompareExchangeWeakResult(naga::Scalar::U32),
        );
        let old_var = self.naga_fn.local_variables.append(
            naga::LocalVariable {
                name: Some("_iatom_old".to_string()),
                ty: self.ty_u32,
                init: None,
            },
            naga::Span::UNDEFINED,
        );
        let old_var_ptr = self.add_pre_emit(naga::Expression::LocalVariable(old_var));
        let val_s = self.bitcast_kind(val, naga::ScalarKind::Sint, out);

        let mut loop_body = naga::Block::new();
        let old_u = self.emit_expr(&mut loop_body, naga::Expression::Load { pointer: word_ptr });
        let old_s = self.bitcast_kind(old_u, naga::ScalarKind::Sint, &mut loop_body);
        let next_s = self.emit_expr(
            &mut loop_body,
            naga::Expression::Math {
                fun: if is_max {
                    naga::MathFunction::Max
                } else {
                    naga::MathFunction::Min
                },
                arg: old_s,
                arg1: Some(val_s),
                arg2: None,
                arg3: None,
            },
        );
        let next_u = self.bitcast_kind(next_s, naga::ScalarKind::Uint, &mut loop_body);
        let cas_res = self.add_pre_emit(naga::Expression::AtomicResult {
            ty: cas_ty,
            comparison: true,
        });
        loop_body.push(
            naga::Statement::Atomic {
                pointer: word_ptr,
                fun: naga::AtomicFunction::Exchange {
                    compare: Some(old_u),
                },
                value: next_u,
                result: Some(cas_res),
            },
            naga::Span::UNDEFINED,
        );
        let exchanged = self.emit_expr(
            &mut loop_body,
            naga::Expression::AccessIndex {
                base: cas_res,
                index: 1,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(
            naga::Statement::Store {
                pointer: old_var_ptr,
                value: old_u,
            },
            naga::Span::UNDEFINED,
        );
        brk.push(naga::Statement::Break, naga::Span::UNDEFINED);
        loop_body.push(
            naga::Statement::If {
                condition: exchanged,
                accept: brk,
                reject: naga::Block::new(),
            },
            naga::Span::UNDEFINED,
        );
        out.push(
            naga::Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            naga::Span::UNDEFINED,
        );
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: old_var_ptr }))
    }

    // -----------------------------------------------------------------------
    // Memory Load/Store helpers
    // -----------------------------------------------------------------------

    pub(super) fn emit_mem_load(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate load recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        // Multi-origin tagged pointer dispatch: branch once over the full load type so only
        // the selected backing buffer is ever accessed at runtime.
        if let PtrBase::Multi(id) = pinfo.base {
            let (res_ty, byte_len) = if self.is_simdgroup_mat_type(ty_id) {
                (self.ty_vec2_f32, 8u32)
            } else {
                let (sz, _) = self.air.type_layout(ty_id, 0)?;
                (self.lower_value_type(ty_id)?, sz)
            };
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, res_ty, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, byte_len) {
                    Ok(this.add_pre_emit(naga::Expression::ZeroValue(res_ty)))
                } else {
                    this.emit_mem_load(PtrInfo::single(arm, off), ty_id, blk, depth + 1)
                }
            });
        }
        // Function constant load!
        if let PtrBase::FuncConst(spec_id) = pinfo.base {
            return self.eval_func_const(spec_id, ty_id, out);
        }
        // Speculatively hoisted load from a buffer disabled by a false function_constant predicate.
        if pinfo.base == PtrBase::DisabledFc {
            let nty = self.lower_value_type(ty_id)?;
            return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
        }
        if let PtrBase::Storage { global, elem, .. } = pinfo.base {
            if elem != StorageElemKind::U32 {
                return self.emit_typed_storage_load(global, elem, pinfo.offset, ty_id, out);
            }
        }

        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let b = self.load_u8(pinfo, out)?;
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let masked = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: b,
                        right: one,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::NotEqual,
                        left: masked,
                        right: zero,
                    },
                ))
            }
            AirType::Int(bits) if bits <= 8 => self.load_u8(pinfo, out),
            AirType::Int(bits) if bits <= 16 => self.load_u16(pinfo, out),
            AirType::Int(64) if self.use_native_i64() => {
                let lo = self.load_u32_word(pinfo, out)?;
                let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                let hi = self.load_u32_word(hi_p, out)?;
                Ok(self.combine_u32_pair_to_u64(lo, hi, out))
            }
            AirType::Int(bits) if bits <= 64 => self.load_u32_word(pinfo, out),
            AirType::Float | AirType::Double => {
                let w = self.load_u32_word(pinfo, out)?;
                Ok(self.bitcast_kind(w, naga::ScalarKind::Float, out))
            }
            AirType::BFloat => {
                let u16_val = self.load_u16(pinfo, out)?;
                Ok(self.bf16_u16_to_f32_expr(u16_val, out))
            }
            AirType::Half => {
                if let ByteOffset::Const(off) = pinfo.offset {
                    if (off & 1) != 0 {
                        let u16_val = self.load_u16(pinfo, out)?;
                        let unpacked = self.unpack_u32_to_half_pair(u16_val, out);
                        return Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        ));
                    }
                }
                let aligned_off = match pinfo.offset {
                    ByteOffset::Const(off) => ByteOffset::Const(off & !3),
                    ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
                    ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
                };
                let w = self.load_u32_word(pinfo.with_offset(aligned_off), out)?;
                let unpacked = self.unpack_u32_to_half_pair(w, out);
                match pinfo.offset {
                    ByteOffset::Const(off) => {
                        let lane = ((off >> 1) & 1) as u32;
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: lane,
                            },
                        ))
                    }
                    ByteOffset::WordDynamic(_) => Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: unpacked,
                            index: 0,
                        },
                    )),
                    ByteOffset::Dynamic(d) => {
                        let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                        let bit = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::And,
                                left: d,
                                right: c2,
                            },
                        );
                        let is_hi = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: bit,
                                right: c0,
                            },
                        );
                        let lo = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 0,
                            },
                        );
                        let hi = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: unpacked,
                                index: 1,
                            },
                        );
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_hi,
                                accept: hi,
                                reject: lo,
                            },
                        ))
                    }
                }
            }
            AirType::Vector { elem, len } => {
                if self.is_simdgroup_mat_type(ty_id) {
                    // Per-lane `vec2<f32>` storage for local simdgroup_matrix allocas (e.g. gated_delta).
                    let w0 = self.load_u32_word(pinfo, out)?;
                    let f0 = self.bitcast_kind(w0, naga::ScalarKind::Float, out);
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    let w1 = self.load_u32_word(p1, out)?;
                    let f1 = self.bitcast_kind(w1, naga::ScalarKind::Float, out);
                    return Ok(self.emit_expr(
                        out,
                        naga::Expression::Compose {
                            ty: self.ty_vec2_f32,
                            components: vec![f0, f1],
                        },
                    ));
                }
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector load length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Coalesced 4-byte-aligned full-word vector loads: load each 32-bit word once
                // and unpack sub-word lanes (`<4k x i8>`, `<2k x i16>`, `<2k x half>`, `<2k x bfloat>`).
                if let Some(loaded) =
                    self.try_emit_coalesced_subword_vec_load(pinfo, ty_id, elem, len, out)?
                {
                    return Ok(loaded);
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let nty = self.lower_value_type(ty_id)?;
                if len == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                // Hoist a single `byte_off >> 2u` before loading consecutive 4-byte lanes
                // so vec4 loads emit `buf[w], buf[w+1], buf[w+2], buf[w+3]` instead of 4 shifts.
                let base_pinfo = if es == 4 {
                    self.promote_word_dynamic_offset(pinfo, out)
                } else {
                    pinfo
                };
                let mut comps = Vec::with_capacity(len as usize);
                for i in 0..len {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(i64::from(byte_off)), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array load length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array load length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if len32 == 0 {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let mut comps = Vec::with_capacity(len32 as usize);
                for i in 0..len32 {
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array load offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(i64::from(byte_off)), out);
                    comps.push(self.emit_mem_load(ep, elem, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct load field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                let nty = self.lower_value_type(ty_id)?;
                if fields.is_empty() {
                    return Ok(self.add_pre_emit(naga::Expression::ZeroValue(nty)));
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                let mut comps = Vec::with_capacity(fields.len());
                for (foff, fty) in offsets {
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(i64::from(foff)), out);
                    comps.push(self.emit_mem_load(fp, fty, out, depth + 1)?);
                }
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                ))
            }
            AirType::Pointer { .. } => self.load_u32_word(pinfo, out),
            other => Err(AirError::Lower(format!(
                "unsupported load type {other:?}"
            ))),
        }
    }

    pub(super) fn emit_mem_store(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
        depth: u32,
    ) -> Result<(), AirError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(AirError::Lower(
                "aggregate store recursion depth limit exceeded".to_string(),
            ));
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded".to_string(),
            ));
        }
        if let PtrBase::Multi(id) = pinfo.base {
            let byte_len = if self.is_simdgroup_mat_type(ty_id) {
                8u32
            } else {
                self.air.type_layout(ty_id, 0)?.0
            };
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, byte_len) {
                    Ok(())
                } else {
                    this.emit_mem_store(PtrInfo::single(arm, off), ty_id, val, blk, depth + 1)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        if let PtrBase::Storage {
            global,
            read_only,
            elem,
            ..
        } = pinfo.base
        {
            if elem != StorageElemKind::U32 {
                if read_only {
                    return Err(AirError::Lower(
                        "store into read-only buffer/constant".to_string(),
                    ));
                }
                return self.emit_typed_storage_store(global, elem, pinfo.offset, ty_id, val, out);
            }
        }
        match self.air.get_type(ty_id)?.clone() {
            AirType::Int(1) => {
                let cond = self.coerce_to_bool_scalar(val, out);
                let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let b = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: cond,
                        accept: one,
                        reject: zero,
                    },
                );
                self.store_u8(pinfo, b, out)
            }
            AirType::Int(bits) if bits <= 8 => self.store_u8(pinfo, val, out),
            AirType::Int(bits) if bits <= 16 => self.store_u16(pinfo, val, out),
            AirType::Int(bits) if bits <= 32 => self.store_u32_word(pinfo, val, out),
            AirType::Int(64) if self.use_native_i64() => {
                let (lo, hi) = self.split_u64_to_u32_pair(val, out);
                self.store_u32_word(pinfo, lo, out)?;
                let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                self.store_u32_word(hi_p, hi, out)
            }
            AirType::Int(bits) if bits <= 64 => {
                self.store_u32_word(pinfo, val, out)?;
                let hi_p = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                self.store_u32_word(hi_p, z, out)
            }
            AirType::Float | AirType::Double => {
                let w = self.bitcast_kind(val, naga::ScalarKind::Uint, out);
                self.store_u32_word(pinfo, w, out)
            }
            AirType::BFloat => {
                let bf16_bits = self.f32_to_bf16_u16_expr(val, out);
                self.store_u16(pinfo, bf16_bits, out)
            }
            AirType::Half => {
                let packed = self.pack_half_pair_to_u32(val, val, out);
                self.store_u16(pinfo, packed, out)
            }
            AirType::Vector { elem, len } => {
                if self.is_simdgroup_mat_type(ty_id) {
                    let f0 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 0 },
                    );
                    let f1 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: 1 },
                    );
                    let w0 = self.bitcast_kind(f0, naga::ScalarKind::Uint, out);
                    let w1 = self.bitcast_kind(f1, naga::ScalarKind::Uint, out);
                    self.store_u32_word(pinfo, w0, out)?;
                    let p1 = self.add_byte_offset(pinfo, ByteOffset::Const(4), out);
                    return self.store_u32_word(p1, w1, out);
                }
                if (len as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "vector store length {len} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                // Coalesced 4-byte-aligned full-word vector stores: pack sub-word lanes into
                // complete 32-bit words (`<4k x i8>`, `<2k x i16>`, `<2k x half>`, `<2k x bfloat>`)
                // and emit plain aligned `u32` stores without sub-word atomic RMWs.
                if self.try_emit_coalesced_subword_vec_store(pinfo, elem, len, val, out)? {
                    return Ok(());
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                let base_pinfo = if es == 4 {
                    self.promote_word_dynamic_offset(pinfo, out)
                } else {
                    pinfo
                };
                for i in 0..len {
                    let lane = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("vector store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(base_pinfo, ByteOffset::Const(i64::from(byte_off)), out);
                    self.emit_mem_store(ep, elem, lane, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Array { elem, len } => {
                let len32 = u32::try_from(len)
                    .map_err(|_| AirError::Lower("array store length exceeds u32".to_string()))?;
                if (len32 as usize) > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "array store length {len32} exceeds {MAX_UNROLLED_AGG_ELEMS}"
                    )));
                }
                if len32 == 0 {
                    return Ok(());
                }
                let (es, _) = self.air.type_layout(elem, 0)?;
                for i in 0..len32 {
                    let item = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex { base: val, index: i },
                    );
                    let byte_off = i
                        .checked_mul(es)
                        .ok_or_else(|| AirError::Lower("array store offset overflow".to_string()))?;
                    let ep = self.add_byte_offset(pinfo, ByteOffset::Const(i64::from(byte_off)), out);
                    self.emit_mem_store(ep, elem, item, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Struct { fields, .. } => {
                if fields.len() > MAX_UNROLLED_AGG_ELEMS {
                    return Err(AirError::Lower(format!(
                        "struct store field count {} exceeds {MAX_UNROLLED_AGG_ELEMS}",
                        fields.len()
                    )));
                }
                if fields.is_empty() {
                    return Ok(());
                }
                let offsets = self.air.struct_field_offsets(ty_id)?;
                for (i, (foff, fty)) in offsets.into_iter().enumerate() {
                    let fv = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: i as u32,
                        },
                    );
                    let fp = self.add_byte_offset(pinfo, ByteOffset::Const(i64::from(foff)), out);
                    self.emit_mem_store(fp, fty, fv, out, depth + 1)?;
                }
                Ok(())
            }
            AirType::Pointer { .. } => self.store_u32_word(pinfo, val, out),
            other => Err(AirError::Lower(format!(
                "unsupported store type {other:?}"
            ))),
        }
    }

    pub(super) fn word_ptr_expr(
        &mut self,
        base: PtrBase,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Immediate { global, num_words } = base {
            let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
            return match offset {
                ByteOffset::Const(c) => {
                    let word_idx = u32::try_from(c >> 2).map_err(|_| {
                        AirError::Lower(format!(
                            "immediate buffer byte offset {c} out of bounds ({num_words} words)"
                        ))
                    })?;
                    if word_idx >= num_words {
                        return Err(AirError::Lower(format!(
                            "immediate buffer word index {word_idx} out of bounds ({num_words} words)"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: word_idx,
                        },
                    ))
                }
                ByteOffset::WordDynamic(_) | ByteOffset::Dynamic(_) => Err(AirError::Lower(
                    "dynamic indexing into immediate buffer is unsupported".to_string(),
                )),
            };
        }
        if let PtrBase::Storage { elem, .. } = base {
            if elem != StorageElemKind::U32 {
                return Err(AirError::Lower(format!(
                    "internal error: word_ptr_expr called on typed storage buffer ({elem:?})"
                )));
            }
        }
        let base_expr = match base {
            PtrBase::Storage { global, .. }
            | PtrBase::Workgroup { global, .. }
            | PtrBase::PrivateConst { global } => {
                self.add_pre_emit(naga::Expression::GlobalVariable(global))
            }
            PtrBase::Local { local } => self.add_pre_emit(naga::Expression::LocalVariable(local)),
            PtrBase::LocalArg { arg_expr, .. } => arg_expr,
            PtrBase::Immediate { .. }
            | PtrBase::Texture { .. }
            | PtrBase::Sampler { .. }
            | PtrBase::AccelStruct { .. }
            | PtrBase::RayQuery { .. }
            | PtrBase::FuncConst(_)
            | PtrBase::DisabledFc
            | PtrBase::Null
            | PtrBase::Multi(_) => {
                return Err(AirError::Lower(
                    "invalid memory access through null/non-buffer pointer".to_string(),
                ));
            }
        };
        match offset {
            ByteOffset::Const(c) => Ok(self.emit_expr(
                out,
                naga::Expression::AccessIndex {
                    base: base_expr,
                    index: (c >> 2) as u32,
                },
            )),
            ByteOffset::WordDynamic(widx) => Ok(self.emit_expr(
                out,
                naga::Expression::Access {
                    base: base_expr,
                    index: widx,
                },
            )),
            ByteOffset::Dynamic(d) => {
                let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                let widx = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: d,
                        right: c2,
                    },
                );
                Ok(self.emit_expr(
                    out,
                    naga::Expression::Access {
                        base: base_expr,
                        index: widx,
                    },
                ))
            }
        }
    }

    pub(super) fn load_u32_word_aligned(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, self.ty_u32, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
                } else {
                    this.load_u32_word_aligned(PtrInfo::single(arm, off), blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))));
        }
        let ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }))
    }

    pub(super) fn load_u32_word(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_load_dispatch(id, pinfo.tag, self.ty_u32, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, 4) {
                    Ok(this.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0))))
                } else {
                    this.load_u32_word(PtrInfo::single(arm, off), blk)
                }
            });
        }
        if let ByteOffset::Const(c) = pinfo.offset {
            let rem = (c & 3) as u32;
            if rem != 0 {
                let aligned = c & !3;
                let next_word = aligned
                    .checked_add(4)
                    .ok_or_else(|| AirError::Lower("unaligned u32 load offset overflow".to_string()))?;
                let w0 = self.load_u32_word_aligned(pinfo.with_offset(ByteOffset::Const(aligned)), out)?;
                let w1 = self.load_u32_word_aligned(pinfo.with_offset(ByteOffset::Const(next_word)), out)?;
                let shr = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(rem * 8)));
                let shl = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    (4 - rem) * 8,
                )));
                let lo = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: w0,
                        right: shr,
                    },
                );
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: w1,
                        right: shl,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lo,
                        right: hi,
                    },
                ));
            }
        }
        self.load_u32_word_aligned(pinfo, out)
    }

    pub(super) fn store_u32_word_aligned(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(())
                } else {
                    this.store_u32_word_aligned(PtrInfo::single(arm, off), val, blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        if matches!(
            pinfo.base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        let ptr = self.word_ptr_expr(pinfo.base, pinfo.offset, out)?;
        out.push(
            naga::Statement::Store {
                pointer: ptr,
                value: val,
            },
            naga::Span::UNDEFINED,
        );
        Ok(())
    }

    pub(super) fn store_u32_word(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_span_oob(arm, off, 4) {
                    Ok(())
                } else {
                    this.store_u32_word(PtrInfo::single(arm, off), val, blk)
                }
            });
        }
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 3) != 0 {
                for bi in 0..4u32 {
                    let byte_off = c.checked_add(i64::from(bi)).ok_or_else(|| {
                        AirError::Lower("unaligned u32 store offset overflow".to_string())
                    })?;
                    let b = if bi == 0 {
                        val
                    } else {
                        let sh = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                            bi * 8,
                        )));
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::ShiftRight,
                                left: val,
                                right: sh,
                            },
                        )
                    };
                    self.store_u8(pinfo.with_offset(ByteOffset::Const(byte_off)), b, out)?;
                }
                return Ok(());
            }
        }
        self.store_u32_word_aligned(pinfo, val, out)
    }

    fn promote_word_dynamic_offset(&mut self, pinfo: PtrInfo, out: &mut naga::Block) -> PtrInfo {
        if let ByteOffset::Dynamic(d) = pinfo.offset {
            let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
            let w = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::ShiftRight,
                    left: d,
                    right: c2,
                },
            );
            pinfo.with_offset(ByteOffset::WordDynamic(w))
        } else {
            pinfo
        }
    }

    fn word_offset_pinfo(&mut self, base: PtrInfo, word_idx: u32, out: &mut naga::Block) -> PtrInfo {
        if word_idx == 0 {
            base
        } else {
            self.add_byte_offset(base, ByteOffset::Const(i64::from(word_idx * 4)), out)
        }
    }

    fn storage_typed_ptr_expr(
        &mut self,
        global: naga::Handle<naga::GlobalVariable>,
        elem: StorageElemKind,
        offset: ByteOffset,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
        match elem {
            StorageElemKind::Vec4U32 => match offset {
                ByteOffset::Const(c) => {
                    if (c & 15) != 0 {
                        return Err(AirError::Lower(format!(
                            "misaligned constant byte offset {c} for vec4<u32> storage buffer"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: (c >> 4) as u32,
                        },
                    ))
                }
                ByteOffset::WordDynamic(w) => {
                    let c2 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(2)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, c2, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
                ByteOffset::Dynamic(d) => {
                    let c4 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(4)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, d, c4, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
            },
            StorageElemKind::Vec2U32 => match offset {
                ByteOffset::Const(c) => {
                    if (c & 7) != 0 {
                        return Err(AirError::Lower(format!(
                            "misaligned constant byte offset {c} for vec2<u32> storage buffer"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: (c >> 3) as u32,
                        },
                    ))
                }
                ByteOffset::WordDynamic(w) => {
                    let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, c1, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
                ByteOffset::Dynamic(d) => {
                    let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, d, c3, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
            },
            StorageElemKind::F16 => match offset {
                ByteOffset::Const(c) => {
                    if (c & 1) != 0 {
                        return Err(AirError::Lower(format!(
                            "misaligned constant byte offset {c} for f16 storage buffer"
                        )));
                    }
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: base_expr,
                            index: (c >> 1) as u32,
                        },
                    ))
                }
                ByteOffset::WordDynamic(w) => {
                    let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, w, c1, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
                ByteOffset::Dynamic(d) => {
                    let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    let idx = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, d, c1, out);
                    Ok(self.emit_expr(
                        out,
                        naga::Expression::Access {
                            base: base_expr,
                            index: idx,
                        },
                    ))
                }
            },
            StorageElemKind::U32 => Err(AirError::Lower(
                "internal error: storage_typed_ptr_expr called for U32".to_string(),
            )),
        }
    }

    fn emit_typed_storage_load(
        &mut self,
        global: naga::Handle<naga::GlobalVariable>,
        elem: StorageElemKind,
        offset: ByteOffset,
        ty_id: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match elem {
            StorageElemKind::Vec4U32 => {
                let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                let raw = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
                match self.air.get_type(ty_id)?.clone() {
                    AirType::Vector { elem: ety, len: 4 } => match self.air.get_type(ety)? {
                        AirType::Float => Ok(self.bitcast_kind(raw, naga::ScalarKind::Float, out)),
                        AirType::Int(32) => Ok(raw),
                        other => Err(AirError::Lower(format!(
                            "unexpected vec4<u32> storage load element {other:?}"
                        ))),
                    },
                    other => Err(AirError::Lower(format!(
                        "unexpected vec4<u32> storage load type {other:?}"
                    ))),
                }
            }
            StorageElemKind::Vec2U32 => {
                let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                let raw = self.emit_expr(out, naga::Expression::Load { pointer: ptr });
                match self.air.get_type(ty_id)?.clone() {
                    AirType::Vector { elem: ety, len: 2 } => match self.air.get_type(ety)? {
                        AirType::Float => Ok(self.bitcast_kind(raw, naga::ScalarKind::Float, out)),
                        AirType::Int(32) => Ok(raw),
                        other => Err(AirError::Lower(format!(
                            "unexpected vec2<u32> storage load element {other:?}"
                        ))),
                    },
                    AirType::Vector { elem: ety, len: 4 }
                        if matches!(self.air.get_type(ety)?, AirType::Half) =>
                    {
                        let w0 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: raw,
                                index: 0,
                            },
                        );
                        let w1 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: raw,
                                index: 1,
                            },
                        );
                        let p0 = self.unpack_u32_to_half_pair(w0, out);
                        let p1 = self.unpack_u32_to_half_pair(w1, out);
                        let mut comps = Vec::with_capacity(4);
                        for p in [p0, p1] {
                            for lane in 0..2 {
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: p,
                                        index: lane,
                                    },
                                ));
                            }
                        }
                        let nty = self.lower_value_type(ty_id)?;
                        Ok(self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: nty,
                                components: comps,
                            },
                        ))
                    }
                    other => Err(AirError::Lower(format!(
                        "unexpected vec2<u32> storage load type {other:?}"
                    ))),
                }
            }
            StorageElemKind::F16 => match self.air.get_type(ty_id)?.clone() {
                AirType::Half => {
                    let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                    Ok(self.emit_expr(out, naga::Expression::Load { pointer: ptr }))
                }
                AirType::Vector { elem: ety, len }
                    if matches!(self.air.get_type(ety)?, AirType::Half) =>
                {
                    let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                    let nty = self.lower_value_type(ty_id)?;
                    let mut comps = Vec::with_capacity(len as usize);
                    match offset {
                        ByteOffset::Const(c) => {
                            if (c & 1) != 0 {
                                return Err(AirError::Lower(format!(
                                    "misaligned constant byte offset {c} for f16 vector load"
                                )));
                            }
                            let base_idx = (c >> 1) as u32;
                            for i in 0..len {
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: base_expr,
                                        index: base_idx.wrapping_add(i),
                                    },
                                );
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::Load { pointer: ptr },
                                ));
                            }
                        }
                        ByteOffset::WordDynamic(w) => {
                            let c1 =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                            let base_idx =
                                self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, w, c1, out);
                            for i in 0..len {
                                let idx = if i == 0 {
                                    base_idx
                                } else {
                                    let ci = self.add_pre_emit(naga::Expression::Literal(
                                        naga::Literal::U32(i),
                                    ));
                                    self.emit_u32_bin(naga::BinaryOperator::Add, base_idx, ci, out)
                                };
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::Access {
                                        base: base_expr,
                                        index: idx,
                                    },
                                );
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::Load { pointer: ptr },
                                ));
                            }
                        }
                        ByteOffset::Dynamic(d) => {
                            let c1 =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                            let base_idx =
                                self.emit_u32_bin(naga::BinaryOperator::ShiftRight, d, c1, out);
                            for i in 0..len {
                                let idx = if i == 0 {
                                    base_idx
                                } else {
                                    let ci = self.add_pre_emit(naga::Expression::Literal(
                                        naga::Literal::U32(i),
                                    ));
                                    self.emit_u32_bin(naga::BinaryOperator::Add, base_idx, ci, out)
                                };
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::Access {
                                        base: base_expr,
                                        index: idx,
                                    },
                                );
                                comps.push(self.emit_expr(
                                    out,
                                    naga::Expression::Load { pointer: ptr },
                                ));
                            }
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
                other => Err(AirError::Lower(format!(
                    "unexpected f16 storage load type {other:?}"
                ))),
            },
            StorageElemKind::U32 => Err(AirError::Lower(
                "internal error: emit_typed_storage_load called for U32".to_string(),
            )),
        }
    }

    fn emit_typed_storage_store(
        &mut self,
        global: naga::Handle<naga::GlobalVariable>,
        elem: StorageElemKind,
        offset: ByteOffset,
        ty_id: TypeId,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        match elem {
            StorageElemKind::Vec4U32 => {
                let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                let stored = match self.air.get_type(ty_id)?.clone() {
                    AirType::Vector { elem: ety, len: 4 } => match self.air.get_type(ety)? {
                        AirType::Float => self.bitcast_kind(val, naga::ScalarKind::Uint, out),
                        AirType::Int(32) => val,
                        other => {
                            return Err(AirError::Lower(format!(
                                "unexpected vec4<u32> storage store element {other:?}"
                            )));
                        }
                    },
                    other => {
                        return Err(AirError::Lower(format!(
                            "unexpected vec4<u32> storage store type {other:?}"
                        )));
                    }
                };
                out.push(
                    naga::Statement::Store {
                        pointer: ptr,
                        value: stored,
                    },
                    naga::Span::UNDEFINED,
                );
                Ok(())
            }
            StorageElemKind::Vec2U32 => {
                let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                let stored = match self.air.get_type(ty_id)?.clone() {
                    AirType::Vector { elem: ety, len: 2 } => match self.air.get_type(ety)? {
                        AirType::Float => self.bitcast_kind(val, naga::ScalarKind::Uint, out),
                        AirType::Int(32) => val,
                        other => {
                            return Err(AirError::Lower(format!(
                                "unexpected vec2<u32> storage store element {other:?}"
                            )));
                        }
                    },
                    AirType::Vector { elem: ety, len: 4 }
                        if matches!(self.air.get_type(ety)?, AirType::Half) =>
                    {
                        let l0 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex { base: val, index: 0 },
                        );
                        let l1 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex { base: val, index: 1 },
                        );
                        let l2 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex { base: val, index: 2 },
                        );
                        let l3 = self.emit_expr(
                            out,
                            naga::Expression::AccessIndex { base: val, index: 3 },
                        );
                        let w0 = self.pack_half_pair_to_u32(l0, l1, out);
                        let w1 = self.pack_half_pair_to_u32(l2, l3, out);
                        let ty_v2u = self.ensure_ty_vec2_u32();
                        self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: ty_v2u,
                                components: vec![w0, w1],
                            },
                        )
                    }
                    other => {
                        return Err(AirError::Lower(format!(
                            "unexpected vec2<u32> storage store type {other:?}"
                        )));
                    }
                };
                out.push(
                    naga::Statement::Store {
                        pointer: ptr,
                        value: stored,
                    },
                    naga::Span::UNDEFINED,
                );
                Ok(())
            }
            StorageElemKind::F16 => match self.air.get_type(ty_id)?.clone() {
                AirType::Half => {
                    let ptr = self.storage_typed_ptr_expr(global, elem, offset, out)?;
                    out.push(
                        naga::Statement::Store {
                            pointer: ptr,
                            value: val,
                        },
                        naga::Span::UNDEFINED,
                    );
                    Ok(())
                }
                AirType::Vector { elem: ety, len }
                    if matches!(self.air.get_type(ety)?, AirType::Half) =>
                {
                    let base_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                    match offset {
                        ByteOffset::Const(c) => {
                            if (c & 1) != 0 {
                                return Err(AirError::Lower(format!(
                                    "misaligned constant byte offset {c} for f16 vector store"
                                )));
                            }
                            let base_idx = (c >> 1) as u32;
                            for i in 0..len {
                                let lane = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex { base: val, index: i },
                                );
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex {
                                        base: base_expr,
                                        index: base_idx.wrapping_add(i),
                                    },
                                );
                                out.push(
                                    naga::Statement::Store {
                                        pointer: ptr,
                                        value: lane,
                                    },
                                    naga::Span::UNDEFINED,
                                );
                            }
                        }
                        ByteOffset::WordDynamic(w) => {
                            let c1 =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                            let base_idx =
                                self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, w, c1, out);
                            for i in 0..len {
                                let lane = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex { base: val, index: i },
                                );
                                let idx = if i == 0 {
                                    base_idx
                                } else {
                                    let ci = self.add_pre_emit(naga::Expression::Literal(
                                        naga::Literal::U32(i),
                                    ));
                                    self.emit_u32_bin(naga::BinaryOperator::Add, base_idx, ci, out)
                                };
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::Access {
                                        base: base_expr,
                                        index: idx,
                                    },
                                );
                                out.push(
                                    naga::Statement::Store {
                                        pointer: ptr,
                                        value: lane,
                                    },
                                    naga::Span::UNDEFINED,
                                );
                            }
                        }
                        ByteOffset::Dynamic(d) => {
                            let c1 =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                            let base_idx =
                                self.emit_u32_bin(naga::BinaryOperator::ShiftRight, d, c1, out);
                            for i in 0..len {
                                let lane = self.emit_expr(
                                    out,
                                    naga::Expression::AccessIndex { base: val, index: i },
                                );
                                let idx = if i == 0 {
                                    base_idx
                                } else {
                                    let ci = self.add_pre_emit(naga::Expression::Literal(
                                        naga::Literal::U32(i),
                                    ));
                                    self.emit_u32_bin(naga::BinaryOperator::Add, base_idx, ci, out)
                                };
                                let ptr = self.emit_expr(
                                    out,
                                    naga::Expression::Access {
                                        base: base_expr,
                                        index: idx,
                                    },
                                );
                                out.push(
                                    naga::Statement::Store {
                                        pointer: ptr,
                                        value: lane,
                                    },
                                    naga::Span::UNDEFINED,
                                );
                            }
                        }
                    }
                    Ok(())
                }
                other => Err(AirError::Lower(format!(
                    "unexpected f16 storage store type {other:?}"
                ))),
            },
            StorageElemKind::U32 => Err(AirError::Lower(
                "internal error: emit_typed_storage_store called for U32".to_string(),
            )),
        }
    }

    fn emit_u32_bin(
        &mut self,
        op: naga::BinaryOperator,
        left: naga::Handle<naga::Expression>,
        right: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        self.emit_expr(out, naga::Expression::Binary { op, left, right })
    }

    fn unpack_u32_to_half_pair(
        &mut self,
        word: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if self.use_native_f16() {
            let ty_v2h = self.ensure_ty_vec2_f16();
            self.emit_expr(
                out,
                naga::Expression::Bitcast {
                    expr: word,
                    ty: ty_v2h,
                },
            )
        } else {
            self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Unpack2x16float,
                    arg: word,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            )
        }
    }

    fn pack_half_vec2_to_u32(
        &mut self,
        vec2_val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        if self.use_native_f16() {
            self.emit_expr(
                out,
                naga::Expression::Bitcast {
                    expr: vec2_val,
                    ty: self.ty_u32,
                },
            )
        } else {
            self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Pack2x16float,
                    arg: vec2_val,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            )
        }
    }

    fn pack_half_pair_to_u32(
        &mut self,
        lo: naga::Handle<naga::Expression>,
        hi: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let ty = if self.use_native_f16() {
            self.ensure_ty_vec2_f16()
        } else {
            self.ty_vec2_f32
        };
        let v2 = self.emit_expr(
            out,
            naga::Expression::Compose {
                ty,
                components: vec![lo, hi],
            },
        );
        self.pack_half_vec2_to_u32(v2, out)
    }

    fn try_emit_coalesced_subword_vec_load(
        &mut self,
        pinfo: PtrInfo,
        ty_id: TypeId,
        elem: TypeId,
        len: u32,
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        if !Self::is_pinfo_word_aligned(pinfo) || !self.is_coalesced_subword_vector(elem, len) {
            return Ok(None);
        }
        let nty = self.lower_value_type(ty_id)?;
        let elem_kind = self.air.get_type(elem)?.clone();
        match elem_kind {
            AirType::Half => {
                if len == 2 {
                    let w = self.load_u32_word_aligned(pinfo, out)?;
                    return Ok(Some(self.unpack_u32_to_half_pair(w, out)));
                }
                let mut comps = Vec::with_capacity(len as usize);
                for wi in 0..(len / 2) {
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    let w = self.load_u32_word_aligned(wp, out)?;
                    let u = self.unpack_u32_to_half_pair(w, out);
                    for lane in 0..2 {
                        comps.push(self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: u,
                                index: lane,
                            },
                        ));
                    }
                }
                Ok(Some(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                )))
            }
            AirType::Int(8) => {
                let m8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U8_MASK)));
                let shifts = [8u32, 16, 24]
                    .map(|s| self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(s))));
                let mut comps = Vec::with_capacity(len as usize);
                for wi in 0..(len / 4) {
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    let w = self.load_u32_word_aligned(wp, out)?;
                    let b0 = self.emit_u32_bin(naga::BinaryOperator::And, w, m8, out);
                    let w8 = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, shifts[0], out);
                    let b1 = self.emit_u32_bin(naga::BinaryOperator::And, w8, m8, out);
                    let w16 =
                        self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, shifts[1], out);
                    let b2 = self.emit_u32_bin(naga::BinaryOperator::And, w16, m8, out);
                    let b3 = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, shifts[2], out);
                    comps.extend([b0, b1, b2, b3]);
                }
                Ok(Some(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                )))
            }
            AirType::Int(16) | AirType::BFloat => {
                let is_bf16 = matches!(elem_kind, AirType::BFloat);
                let m16 =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
                let s16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                let mut comps = Vec::with_capacity(len as usize);
                for wi in 0..(len / 2) {
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    let w = self.load_u32_word_aligned(wp, out)?;
                    let h0 = self.emit_u32_bin(naga::BinaryOperator::And, w, m16, out);
                    let h1 = self.emit_u32_bin(naga::BinaryOperator::ShiftRight, w, s16, out);
                    if is_bf16 {
                        comps.push(self.bf16_u16_to_f32_expr(h0, out));
                        comps.push(self.bf16_u16_to_f32_expr(h1, out));
                    } else {
                        comps.extend([h0, h1]);
                    }
                }
                Ok(Some(self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: nty,
                        components: comps,
                    },
                )))
            }
            _ => Ok(None),
        }
    }

    fn try_emit_coalesced_subword_vec_store(
        &mut self,
        pinfo: PtrInfo,
        elem: TypeId,
        len: u32,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        if !Self::is_pinfo_word_aligned(pinfo) || !self.is_coalesced_subword_vector(elem, len) {
            return Ok(false);
        }
        let elem_kind = self.air.get_type(elem)?.clone();
        match elem_kind {
            AirType::Half => {
                if len == 2 {
                    let packed = self.pack_half_vec2_to_u32(val, out);
                    self.store_u32_word_aligned(pinfo, packed, out)?;
                    return Ok(true);
                }
                for wi in 0..(len / 2) {
                    let l0 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: wi * 2,
                        },
                    );
                    let l1 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: wi * 2 + 1,
                        },
                    );
                    let packed = self.pack_half_pair_to_u32(l0, l1, out);
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    self.store_u32_word_aligned(wp, packed, out)?;
                }
                Ok(true)
            }
            AirType::Int(8) => {
                let m8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U8_MASK)));
                let shifts = [8u32, 16, 24]
                    .map(|s| self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(s))));
                for wi in 0..(len / 4) {
                    let lanes = [0u32, 1, 2, 3].map(|li| {
                        self.emit_expr(
                            out,
                            naga::Expression::AccessIndex {
                                base: val,
                                index: wi * 4 + li,
                            },
                        )
                    });
                    let b0 = self.emit_u32_bin(naga::BinaryOperator::And, lanes[0], m8, out);
                    let b1m = self.emit_u32_bin(naga::BinaryOperator::And, lanes[1], m8, out);
                    let b1 = self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, b1m, shifts[0], out);
                    let b2m = self.emit_u32_bin(naga::BinaryOperator::And, lanes[2], m8, out);
                    let b2 = self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, b2m, shifts[1], out);
                    let b3 =
                        self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, lanes[3], shifts[2], out);
                    let lo = self.emit_u32_bin(naga::BinaryOperator::InclusiveOr, b0, b1, out);
                    let hi = self.emit_u32_bin(naga::BinaryOperator::InclusiveOr, b2, b3, out);
                    let packed = self.emit_u32_bin(naga::BinaryOperator::InclusiveOr, lo, hi, out);
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    self.store_u32_word_aligned(wp, packed, out)?;
                }
                Ok(true)
            }
            AirType::Int(16) | AirType::BFloat => {
                let is_bf16 = matches!(elem_kind, AirType::BFloat);
                let m16 =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
                let s16 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(16)));
                for wi in 0..(len / 2) {
                    let mut l0 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: wi * 2,
                        },
                    );
                    let mut l1 = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: val,
                            index: wi * 2 + 1,
                        },
                    );
                    if is_bf16 {
                        l0 = self.f32_to_bf16_u16_expr(l0, out);
                        l1 = self.f32_to_bf16_u16_expr(l1, out);
                    }
                    let h0 = self.emit_u32_bin(naga::BinaryOperator::And, l0, m16, out);
                    let h1 = self.emit_u32_bin(naga::BinaryOperator::ShiftLeft, l1, s16, out);
                    let packed = self.emit_u32_bin(naga::BinaryOperator::InclusiveOr, h0, h1, out);
                    let wp = self.word_offset_pinfo(pinfo, wi, out);
                    self.store_u32_word_aligned(wp, packed, out)?;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn is_pinfo_word_aligned(pinfo: PtrInfo) -> bool {
        matches!(pinfo.offset, ByteOffset::Const(c) if (c & 3) == 0)
            || matches!(pinfo.offset, ByteOffset::WordDynamic(_))
    }

    pub(super) fn is_atomic_base(base: PtrBase) -> bool {
        matches!(
            base,
            PtrBase::Storage { atomic: true, .. } | PtrBase::Workgroup { atomic: true, .. }
        )
    }

    pub(super) fn store_subword_masked(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        raw_mask: u32,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let PtrBase::Multi(id) = pinfo.base {
            let off = pinfo.offset;
            return self.emit_multi_ptr_store_dispatch(id, pinfo.tag, out, |this, arm, blk| {
                if this.is_const_word_oob(arm, off) {
                    Ok(())
                } else {
                    this.store_subword_masked(PtrInfo::single(arm, off), val, raw_mask, sub_mask, blk)
                }
            });
        }
        if pinfo.base == PtrBase::DisabledFc {
            return Ok(());
        }
        if matches!(
            pinfo.base,
            PtrBase::Storage {
                read_only: true,
                ..
            } | PtrBase::Immediate { .. }
                | PtrBase::PrivateConst { .. }
        ) {
            return Err(AirError::Lower(
                "store into read-only buffer/constant".to_string(),
            ));
        }
        // Fail closed: never emit a non-atomic read-modify-write into shared Storage or
        // Workgroup memory; sub-word stores into shared memory require an atomic u32 array.
        if matches!(
            pinfo.base,
            PtrBase::Storage { atomic: false, .. } | PtrBase::Workgroup { atomic: false, .. }
        ) {
            return Err(AirError::Lower(
                "sub-word store into non-atomic storage or workgroup memory".to_string(),
            ));
        }
        let shift = self.byte_shift_expr(pinfo.offset, sub_mask, out);
        let mask_lit = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(raw_mask)));
        let smask = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: mask_lit,
                right: shift,
            },
        );
        let inv_mask = self.emit_expr(
            out,
            naga::Expression::Unary {
                op: naga::UnaryOperator::BitwiseNot,
                expr: smask,
            },
        );
        let masked_val = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: val,
                right: mask_lit,
            },
        );
        let placed = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: masked_val,
                right: shift,
            },
        );

        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        if Self::is_atomic_base(pinfo.base) {
            // Wait-free atomic bitfield update (`atomicAnd` + `atomicOr`) for sub-word stores
            // into Storage/Workgroup memory. Disjoint sub-word lanes within the same 32-bit word
            // touch non-overlapping bit masks, so clearing the target lane and ORing the new bits
            // commutes across concurrent threads without a CAS spinloop (and avoids Safari/WebKit
            // macOS 27.2's broken `atomicCompareExchangeWeak` MSL codegen).
            let word_ptr = self.word_ptr_expr(pinfo.base, aligned_off, out)?;
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::And,
                    value: inv_mask,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
            out.push(
                naga::Statement::Atomic {
                    pointer: word_ptr,
                    fun: naga::AtomicFunction::InclusiveOr,
                    value: placed,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
            Ok(())
        } else {
            let aligned_p = pinfo.with_offset(aligned_off);
            let old = self.load_u32_word_aligned(aligned_p, out)?;
            let cleared = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: old,
                    right: inv_mask,
                },
            );
            let merged = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: cleared,
                    right: placed,
                },
            );
            self.store_u32_word_aligned(aligned_p, merged, out)
        }
    }

    pub(super) fn load_u8(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.with_offset(aligned_off), out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 3, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U8_MASK)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    pub(super) fn store_u8(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        self.store_subword_masked(pinfo, val, U8_MASK, 3, out)
    }

    pub(super) fn load_u16(
        &mut self,
        pinfo: PtrInfo,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 load offset overflow".to_string())
                })?;
                let b0 = self.load_u8(pinfo, out)?;
                let b1 = self.load_u8(pinfo.with_offset(ByteOffset::Const(c1)), out)?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: b1,
                        right: c8,
                    },
                );
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: b0,
                        right: hi,
                    },
                ));
            }
        }
        let aligned_off = match pinfo.offset {
            ByteOffset::Const(c) => ByteOffset::Const(c & !3),
            ByteOffset::WordDynamic(w) => ByteOffset::WordDynamic(w),
            ByteOffset::Dynamic(d) => ByteOffset::Dynamic(d),
        };
        let w = self.load_u32_word_aligned(pinfo.with_offset(aligned_off), out)?;
        let shift = self.byte_shift_expr(pinfo.offset, 2, out);
        let shifted = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: w,
                right: shift,
            },
        );
        let mask = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(U16_MASK)));
        Ok(self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::And,
                left: shifted,
                right: mask,
            },
        ))
    }

    pub(super) fn store_u16(
        &mut self,
        pinfo: PtrInfo,
        val: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let ByteOffset::Const(c) = pinfo.offset {
            if (c & 1) != 0 {
                let c1 = c.checked_add(1).ok_or_else(|| {
                    AirError::Lower("unaligned u16 store offset overflow".to_string())
                })?;
                self.store_u8(pinfo, val, out)?;
                let c8 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(8)));
                let hi = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: val,
                        right: c8,
                    },
                );
                return self.store_u8(pinfo.with_offset(ByteOffset::Const(c1)), hi, out);
            }
        }
        self.store_subword_masked(pinfo, val, U16_MASK, 2, out)
    }

    pub(super) fn byte_shift_expr(
        &mut self,
        offset: ByteOffset,
        sub_mask: u32,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match offset {
            ByteOffset::Const(c) => self.add_pre_emit(naga::Expression::Literal(
                naga::Literal::U32(((c as u32) & sub_mask) << 3),
            )),
            ByteOffset::WordDynamic(_) => {
                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
            }
            ByteOffset::Dynamic(d) => {
                let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(sub_mask)));
                let rem = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::And,
                        left: d,
                        right: m,
                    },
                );
                let c3 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(3)));
                self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: rem,
                        right: c3,
                    },
                )
            }
        }
    }

}
