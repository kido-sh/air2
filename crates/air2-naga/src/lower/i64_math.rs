// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Emulated 64-bit integer lowering using split `(low: u32, high: Option<u32>)` halves.

use air2_core::air_ir::{AirConst, AirType, AirValueKind, BinOp, CmpPred, TypeId, ValueId};
use air2_core::error::AirError;

use super::LowerCtx;

impl<'a> LowerCtx<'a> {
    /// Evaluate the upper 32 bits (`bits [32..63]`) of an `AirType::Int(64)` value, returning
    /// `Ok(None)` when the upper 32 bits are statically known to be zero.
    pub(crate) fn eval_i64_hi_opt(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        for scope in self.i64_hi_scope_stack.iter().rev() {
            if let Some(&h) = scope.get(&val_id) {
                return Ok(Some(h));
            }
        }
        if let Some(&hi_lv) = self.i64_hi_spill_vars.get(&val_id) {
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(hi_lv));
            return Ok(Some(
                self.emit_expr(out, naga::Expression::Load { pointer: ptr }),
            ));
        }
        if let Ok(air_val) = self.air.resolve_value(self.func, val_id) {
            if matches!(self.air.get_type(air_val.ty), Ok(AirType::Int(64))) {
                if let AirValueKind::Const(AirConst::Int(n)) = air_val.kind {
                    let hi = (n >> 32) as u32;
                    if hi != 0 {
                        return Ok(Some(
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(hi))),
                        ));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Evaluate the upper 32 bits of an `AirType::Int(64)` value, defaulting to `0u`.
    pub(crate) fn eval_i64_hi_or_zero(
        &mut self,
        val_id: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        match self.eval_i64_hi_opt(val_id, out)? {
            Some(h) => Ok(h),
            None => Ok(self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))),
        }
    }

    /// Bind an `AirType::Int(64)` value along with its optional upper-32-bit word.
    pub(crate) fn bind_val_i64(
        &mut self,
        vid: ValueId,
        lo: naga::Handle<naga::Expression>,
        hi: Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) {
        if let Some(top) = self.scope_stack.last_mut() {
            top.insert(vid, lo);
        }
        if let Some(&lv) = self.spill_vars.get(&vid) {
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(lv));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: lo,
                },
                naga::Span::UNDEFINED,
            );
            if !self.in_state_machine && self.active_pred.is_none() {
                if let Some(lit) = self.try_extract_scalar_const_lit(lo) {
                    self.const_spill_vals.insert(lv, lit);
                } else {
                    self.const_spill_vals.remove(&lv);
                }
            } else {
                self.const_spill_vals.remove(&lv);
            }
        }
        if let Some(hi_expr) = hi {
            if let Some(top) = self.i64_hi_scope_stack.last_mut() {
                top.insert(vid, hi_expr);
            }
            if let Some(&hi_lv) = self.i64_hi_spill_vars.get(&vid) {
                let ptr = self.add_pre_emit(naga::Expression::LocalVariable(hi_lv));
                out.push(
                    naga::Statement::Store {
                        pointer: ptr,
                        value: hi_expr,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        } else if let Some(&hi_lv) = self.i64_hi_spill_vars.get(&vid) {
            let z = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let ptr = self.add_pre_emit(naga::Expression::LocalVariable(hi_lv));
            out.push(
                naga::Statement::Store {
                    pointer: ptr,
                    value: z,
                },
                naga::Span::UNDEFINED,
            );
        }
    }

    /// Lower a 64-bit integer binary operation using split `(low: u32, high: Option<u32>)`
    /// halves so 64-bit shifts (`>> 32u`, `<< 32u`, dynamic shifts), bitwise masks,
    /// carry/borrow additions/subtractions, and 16-bit split `u32 x u32 -> (lo, hi)`
    /// multiplications preserve exact 64-bit semantics on both SPIR-V and WGSL without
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
            BinOp::SDiv | BinOp::SRem => {
                let r_lo = self.eval_value(rhs, out)?;
                let sl = self.bitcast_kind(l_lo, naga::ScalarKind::Sint, out);
                let sr = self.bitcast_kind(r_lo, naga::ScalarKind::Sint, out);
                let ty_id = self.air.resolve_value(self.func, lhs)?.ty;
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
                let lo_u = self.bitcast_kind(sv, naga::ScalarKind::Uint, out);
                let hi_u = self.emit_i32_sign_word(sv, out);
                Ok((lo_u, Some(hi_u)))
            }
            _ => {
                let r_lo = self.eval_value(rhs, out)?;
                let ty_id = self.air.resolve_value(self.func, lhs)?.ty;
                let v = self.emit_binop(op, ty_id, l_lo, r_lo, out)?;
                Ok((v, None))
            }
        }
    }

    /// Return true if an `AirType::Int(64)` value is provably in `[0, 2^32 - 1]`
    /// (upper 32 bits are statically guaranteed to be zero).
    pub(super) fn is_i64_provably_zero_hi(&self, vid: ValueId) -> bool {
        if let Ok(v) = self.air.resolve_value(self.func, vid) {
            if matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))) {
                match v.kind {
                    AirValueKind::Const(AirConst::Null) => return true,
                    AirValueKind::Const(AirConst::Int(n)) => return (n >> 32) == 0,
                    _ => {}
                }
            }
        }
        self.i64_zero_hi_vals.contains(&vid)
    }

    pub(super) fn emit_i64_cmp_operands(
        &mut self,
        pred: CmpPred,
        op_ty: TypeId,
        lhs: ValueId,
        rhs: ValueId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let l_lo = self.eval_value(lhs, out)?;
        let r_lo = self.eval_value(rhs, out)?;
        let l_hi = self.eval_i64_hi_opt(lhs, out)?;
        let r_hi = self.eval_i64_hi_opt(rhs, out)?;
        let l_zero = self.is_i64_provably_zero_hi(lhs);
        let r_zero = self.is_i64_provably_zero_hi(rhs);
        if l_hi.is_none() && r_hi.is_none() {
            if l_zero && r_zero {
                // Both upper 32-bit halves are provably zero, so both 64-bit
                // operands lie in [0, 2^32 - 1] and signed 64-bit ordering is
                // identical to unsigned 32-bit ordering.
                let u32_pred = match pred {
                    CmpPred::ISlt => CmpPred::IUlt,
                    CmpPred::ISle => CmpPred::IUle,
                    CmpPred::ISgt => CmpPred::IUgt,
                    CmpPred::ISge => CmpPred::IUge,
                    other => other,
                };
                return self.emit_cmp(u32_pred, op_ty, l_lo, r_lo, out);
            }
            if !l_zero && !r_zero {
                // Neither operand is provably zero-extended; both represent
                // sign-extended 32-bit values, so 32-bit comparison preserves
                // both signed and unsigned ordering.
                return self.emit_cmp(pred, op_ty, l_lo, r_lo, out);
            }
        }
        let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
        let lh = match l_hi {
            Some(h) => h,
            None if l_zero => c0,
            None => {
                let ls = self.bitcast_kind(l_lo, naga::ScalarKind::Sint, out);
                self.emit_i32_sign_word(ls, out)
            }
        };
        let rh = match r_hi {
            Some(h) => h,
            None if r_zero => c0,
            None => {
                let rs = self.bitcast_kind(r_lo, naga::ScalarKind::Sint, out);
                self.emit_i32_sign_word(rs, out)
            }
        };
        self.emit_i64_cmp(pred, l_lo, lh, r_lo, rh, out)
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

    pub(super) fn emit_i64_select_hi(
        &mut self,
        result: ValueId,
        cond: naga::Handle<naga::Expression>,
        lo: naga::Handle<naga::Expression>,
        true_val: ValueId,
        false_val: ValueId,
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let t_hi = self.eval_i64_hi_opt(true_val, out)?;
        let f_hi = self.eval_i64_hi_opt(false_val, out)?;
        if t_hi.is_some() || f_hi.is_some() {
            let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
            let hi_v = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: cond,
                    accept: t_hi.unwrap_or(c0),
                    reject: f_hi.unwrap_or(c0),
                },
            );
            self.bind_val_i64(result, lo, Some(hi_v), out);
        } else {
            self.bind_val(result, lo, out);
        }
        Ok(())
    }

    /// Split a native `u64` expression into `(lo: u32, hi: u32)`.
    pub(crate) fn split_u64_to_u32_pair(
        &mut self,
        val_u64: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> (naga::Handle<naga::Expression>, naga::Handle<naga::Expression>) {
        let lo = self.emit_expr(
            out,
            naga::Expression::As {
                expr: val_u64,
                target: naga::Scalar::U32,
            },
        );
        let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
        let hi64 = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: val_u64,
                right: c32,
            },
        );
        let hi = self.emit_expr(
            out,
            naga::Expression::As {
                expr: hi64,
                target: naga::Scalar::U32,
            },
        );
        (lo, hi)
    }

    /// Combine `(lo: u32, hi: u32)` into a native `u64` expression.
    pub(crate) fn combine_u32_pair_to_u64(
        &mut self,
        lo: naga::Handle<naga::Expression>,
        hi: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
        let lo64 = self.emit_expr(
            out,
            naga::Expression::As {
                expr: lo,
                target: naga::Scalar::U64,
            },
        );
        let hi64 = self.emit_expr(
            out,
            naga::Expression::As {
                expr: hi,
                target: naga::Scalar::U64,
            },
        );
        let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
        let hi_sh = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftLeft,
                left: hi64,
                right: c32,
            },
        );
        self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::InclusiveOr,
                left: lo64,
                right: hi_sh,
            },
        )
    }

    pub(super) fn try_emit_i64_bitcast(
        &mut self,
        result: ValueId,
        src: naga::Handle<naga::Expression>,
        src_ty: TypeId,
        dst_ty: TypeId,
        operand: ValueId,
        out: &mut naga::Block,
    ) -> Result<bool, AirError> {
        if self.use_native_i64() {
            return Ok(false);
        }
        let st = self.air.get_type(src_ty)?.clone();
        let dt = self.air.get_type(dst_ty)?.clone();
        if matches!(st, AirType::Int(64)) && st != dt {
            let hi = self.eval_i64_hi_or_zero(operand, out)?;
            if let Some(unpacked) = self.unpack_u32_words_to_value(&[src, hi], 64, dst_ty, out)? {
                self.bind_val(result, unpacked, out);
                return Ok(true);
            }
        } else if matches!(dt, AirType::Int(64)) && st != dt {
            if let Some((64, words)) = self.pack_value_to_u32_words(src, src_ty, out)? {
                self.bind_val_i64(result, words[0], Some(words[1]), out);
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn emit_i32_sign_word(
        &mut self,
        signed_src: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(31)));
        let sign_s = self.emit_expr(
            out,
            naga::Expression::Binary {
                op: naga::BinaryOperator::ShiftRight,
                left: signed_src,
                right: c31,
            },
        );
        self.bitcast_kind(sign_s, naga::ScalarKind::Uint, out)
    }

    pub(super) fn emit_i64_sext_from_i32_signed(
        &mut self,
        result: ValueId,
        lo: naga::Handle<naga::Expression>,
        signed_src: naga::Handle<naga::Expression>,
        out: &mut naga::Block,
    ) {
        let sign_u = self.emit_i32_sign_word(signed_src, out);
        self.bind_val_i64(result, lo, Some(sign_u), out);
    }
}
