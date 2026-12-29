// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! AIR/LLVM call dispatch and math, relational, pack/unpack, barrier, and memory intrinsic lowering.

use air2_core::air_ir::{
    AirBuiltin, AirType, AirValue, AirValueKind, AtomicRmwOp, CmpPred, TypeId, ValueId,
};
use air2_core::error::AirError;
use air2_core::refusal::{is_tile_or_imageblock_intrinsic, Air2Refusal, RefusalReason};

use super::{
    ByteOffset, LowerCtx, PtrInfo, BYTE_SPLAT_MUL, F32_ABS_MASK, F32_EXP_MASK, F32_SIGN_MASK,
    MAX_MEMOP_UNROLL_BYTES,
};

impl<'a> LowerCtx<'a> {
    pub(super) fn emit_call(
        &mut self,
        result: Option<ValueId>,
        ret_ty: TypeId,
        callee: ValueId,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        if let Ok(AirValue {
            kind: AirValueKind::Function(callee_idx),
            ..
        }) = self.air.resolve_value(self.func, callee)
        {
            if self.helpers.contains_key(callee_idx) {
                return self.emit_helper_call(*callee_idx, result, args, out);
            }
        }
        let name = self
            .callee_name(callee)
            .ok_or_else(|| AirError::Lower("indirect function calls are not supported".to_string()))?
            .to_string();

        // No-op metadata / lifetime / debug intrinsics.
        if name.starts_with("llvm.lifetime.")
            || name.starts_with("llvm.dbg.")
            || name.starts_with("llvm.invariant.")
            || name == "llvm.assume"
            || name == "air.assume"
        {
            return Ok(());
        }
        if is_tile_or_imageblock_intrinsic(&name) {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedTileImageblock,
                &self.func.name,
                format!("tile/imageblock intrinsic '{name}' has no Vulkan/WebGPU lowering"),
            )
            .into_error());
        }
        if self.try_emit_graphics_call(&name, result, ret_ty, args, out)? {
            return Ok(());
        }
        if self.try_emit_raytracing_call(&name, result, ret_ty, args, out)? {
            return Ok(());
        }
        if name.starts_with("llvm.expect.") {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let v = self.eval_value(a0, out)?;
                self.bind_val(r, v, out);
            }
            return Ok(());
        }
        // Apple AIR uniformity hint (`air.is_uniform.*`): lower cleanly to constant `true`.
        if name == "air.is_uniform" || name.starts_with("air.is_uniform.") {
            if let Some(r) = result {
                let val = if matches!(self.air.get_type(ret_ty)?, AirType::Int(1)) {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::Bool(true)))
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)))
                };
                self.bind_val(r, val, out);
            }
            return Ok(());
        }
        // Apple AIR runtime simdgroup size query (`air.get_simdgroup_size.*`).
        if name == "air.get_simdgroup_size" || name.starts_with("air.get_simdgroup_size.") {
            if let Some(r) = result {
                let raw = self.get_or_add_builtin(AirBuiltin::SubgroupSize, ret_ty)?;
                let masked = self.mask_narrow_uint(raw, ret_ty, out)?;
                self.bind_val(r, masked, out);
            }
            return Ok(());
        }
        // Apple AIR function-constant predicate normalizer (`air.normalize_function_constant_predicate.*`).
        if name.starts_with("air.normalize_function_constant_predicate") {
            if let (Some(r), Some(&a0)) = (result, args.first()) {
                let nz = self.eval_bool(a0, out)?;
                let norm = if matches!(self.air.get_type(ret_ty)?, AirType::Int(1)) {
                    nz
                } else {
                    let zero = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let one = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: nz,
                            accept: one,
                            reject: zero,
                        },
                    )
                };
                self.bind_val(r, norm, out);
            }
            return Ok(());
        }

        // Barriers.
        if name == "air.wg.barrier" || name.starts_with("air.wg.barrier.") {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "workgroup barrier inside irreducible control flow is unsupported".to_string(),
                ));
            }
            // Metal `threadgroup_barrier` always synchronizes execution across the workgroup.
            // Emit `Barrier::STORAGE` only when `mem_device` (`flags & 1`) is requested, flags
            // are dynamic/absent, or the kernel has no user `addrspace(3)` workgroup memory
            // (where `mem_threadgroup` synchronizes device-buffer reductions).
            let mut barrier = naga::Barrier::WORK_GROUP;
            let has_wg_mem = self.has_user_workgroup_mem;
            match args.first().and_then(|&a| self.const_u32(a)) {
                Some(flags) => {
                    if (flags & 1) != 0 || !has_wg_mem {
                        barrier |= naga::Barrier::STORAGE;
                    }
                    if (flags & 4) != 0 {
                        barrier |= naga::Barrier::TEXTURE;
                    }
                }
                None if !args.is_empty() => {
                    barrier |= naga::Barrier::STORAGE | naga::Barrier::TEXTURE;
                }
                None => {
                    barrier |= naga::Barrier::STORAGE;
                }
            }
            out.push(
                naga::Statement::ControlBarrier(barrier),
                naga::Span::UNDEFINED,
            );
            return Ok(());
        }
        if name.starts_with("air.simdgroup.barrier") {
            // Standard W3C WebGPU WGSL does not include `subgroupBarrier()`.
            // When `mem_flags == 0` (`mem_none`, used by MLX steel_gemm as a compiler scheduling
            // hint), this is a no-op; when memory flags are non-zero or dynamic, emit a portable
            // control barrier with matching memory flags.
            let const_flags = args.first().and_then(|&a| self.const_u32(a));
            if const_flags == Some(0) || args.is_empty() {
                return Ok(());
            }
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "simdgroup barrier inside irreducible control flow is unsupported".to_string(),
                ));
            }
            let mut b = naga::Barrier::WORK_GROUP;
            match const_flags {
                Some(flags) => {
                    if (flags & 1) != 0 {
                        b |= naga::Barrier::STORAGE;
                    }
                    if (flags & 4) != 0 {
                        b |= naga::Barrier::TEXTURE;
                    }
                }
                None => {
                    b |= naga::Barrier::STORAGE | naga::Barrier::TEXTURE;
                }
            }
            out.push(naga::Statement::ControlBarrier(b), naga::Span::UNDEFINED);
            return Ok(());
        }

        // Memory copy / fill intrinsics.
        if name.starts_with("llvm.memset.") && args.len() >= 3 {
            let dst = self.eval_ptr(args[0], out)?;
            let byte_val = self.eval_value(args[1], out)?;
            let len = self.const_u32(args[2]).ok_or_else(|| {
                AirError::Lower("dynamic-length llvm.memset is unsupported".to_string())
            })?;
            if len > MAX_MEMOP_UNROLL_BYTES {
                return Err(AirError::Lower(format!(
                    "llvm.memset length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
                )));
            }
            let dst_aligned4 = matches!(dst.offset, ByteOffset::Const(c) if (c & 3) == 0)
                || matches!(dst.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[0]);
            // Fast 32-bit word fill when 4-byte aligned (static or WordDynamic).
            if dst_aligned4 && len >= 4 {
                let dst_w = match dst.offset {
                    ByteOffset::Const(_) | ByteOffset::WordDynamic(_) => dst,
                    ByteOffset::Dynamic(_) => dst.with_offset(ByteOffset::WordDynamic(
                        self.offset_to_word_u32_expr(dst.offset, out),
                    )),
                };
                let b = self.mask_u32_bits(byte_val, 8, out);
                let m = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(
                    BYTE_SPLAT_MUL,
                )));
                let word = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        left: b,
                        right: m,
                    },
                );
                let words = len / 4;
                for wi in 0..words {
                    let dp = self.add_byte_offset(dst_w, ByteOffset::Const(i64::from(wi) * 4), out);
                    self.store_u32_word(dp, word, out)?;
                }
                for bi in (words * 4)..len {
                    let p = self.add_byte_offset(dst, ByteOffset::Const(i64::from(bi)), out);
                    self.store_u8(p, byte_val, out)?;
                }
                return Ok(());
            }
            for off in 0..len {
                let p = self.add_byte_offset(dst, ByteOffset::Const(i64::from(off)), out);
                self.store_u8(p, byte_val, out)?;
            }
            return Ok(());
        }
        if (name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove."))
            && args.len() >= 3
        {
            let is_memmove = name.starts_with("llvm.memmove.");
            let dst = self.eval_ptr(args[0], out)?;
            let src = self.eval_ptr(args[1], out)?;
            let len = self.const_u32(args[2]).ok_or_else(|| {
                AirError::Lower("dynamic-length llvm.memcpy/memmove is unsupported".to_string())
            })?;
            if len > MAX_MEMOP_UNROLL_BYTES {
                return Err(AirError::Lower(format!(
                    "llvm.memcpy/memmove length {len} exceeds {MAX_MEMOP_UNROLL_BYTES}"
                )));
            }
            let src_aligned4 = matches!(src.offset, ByteOffset::Const(s) if (s & 3) == 0)
                || matches!(src.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[1]);
            let dst_aligned4 = matches!(dst.offset, ByteOffset::Const(d) if (d & 3) == 0)
                || matches!(dst.offset, ByteOffset::WordDynamic(_))
                || self.ptr_align4.contains(&args[0]);
            let norm_word_ptr = |this: &mut Self, p: PtrInfo, out: &mut naga::Block| -> PtrInfo {
                match p.offset {
                    ByteOffset::Const(_) | ByteOffset::WordDynamic(_) => p,
                    ByteOffset::Dynamic(_) => p.with_offset(ByteOffset::WordDynamic(
                        this.offset_to_word_u32_expr(p.offset, out),
                    )),
                }
            };
            let both_aligned4 = src_aligned4 && dst_aligned4;
            if is_memmove {
                if both_aligned4 && (len & 3) == 0 {
                    let src_w = norm_word_ptr(self, src, out);
                    let dst_w = norm_word_ptr(self, dst, out);
                    let words = (len / 4) as usize;
                    let mut buf = Vec::with_capacity(words);
                    for wi in 0..words {
                        let sp = self.add_byte_offset(src_w, ByteOffset::Const((wi as i64) * 4), out);
                        buf.push(self.load_u32_word(sp, out)?);
                    }
                    for (wi, w) in buf.into_iter().enumerate() {
                        let dp = self.add_byte_offset(dst_w, ByteOffset::Const((wi as i64) * 4), out);
                        self.store_u32_word(dp, w, out)?;
                    }
                } else if dst_aligned4 && (len & 3) == 0 {
                    let dst_w = norm_word_ptr(self, dst, out);
                    let words = (len / 4) as usize;
                    let mut buf = Vec::with_capacity(words);
                    for wi in 0..words {
                        let sp = self.add_byte_offset(src, ByteOffset::Const((wi as i64) * 4), out);
                        buf.push(self.load_u32_packed_bytes(sp, out)?);
                    }
                    for (wi, w) in buf.into_iter().enumerate() {
                        let dp = self.add_byte_offset(dst_w, ByteOffset::Const((wi as i64) * 4), out);
                        self.store_u32_word(dp, w, out)?;
                    }
                } else {
                    // Buffer all bytes before writing back so overlapping src/dst never corrupts data.
                    let mut bytes = Vec::with_capacity(len as usize);
                    for bi in 0..len {
                        let sp = self.add_byte_offset(src, ByteOffset::Const(i64::from(bi)), out);
                        bytes.push(self.load_u8(sp, out)?);
                    }
                    for (bi, b) in bytes.into_iter().enumerate() {
                        let dp = self.add_byte_offset(dst, ByteOffset::Const(bi as i64), out);
                        self.store_u8(dp, b, out)?;
                    }
                }
            } else if both_aligned4 && len >= 4 {
                let src_w = norm_word_ptr(self, src, out);
                let dst_w = norm_word_ptr(self, dst, out);
                let words = len / 4;
                for wi in 0..words {
                    let off = ByteOffset::Const(i64::from(wi) * 4);
                    let sp = self.add_byte_offset(src_w, off, out);
                    let dp = self.add_byte_offset(dst_w, off, out);
                    let w = self.load_u32_word(sp, out)?;
                    self.store_u32_word(dp, w, out)?;
                }
                for bi in (words * 4)..len {
                    let off = ByteOffset::Const(i64::from(bi));
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let b = self.load_u8(sp, out)?;
                    self.store_u8(dp, b, out)?;
                }
            } else if dst_aligned4 && len >= 4 {
                // Destination is 4-byte aligned while source may be unaligned: pack 4 bytes
                // from source into each 32-bit word so destination still emits plain word stores
                // (zero atomic RMW overhead on workgroup/storage tiles!).
                let dst_w = norm_word_ptr(self, dst, out);
                let words = len / 4;
                for wi in 0..words {
                    let off = ByteOffset::Const(i64::from(wi) * 4);
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst_w, off, out);
                    let w = self.load_u32_packed_bytes(sp, out)?;
                    self.store_u32_word(dp, w, out)?;
                }
                for bi in (words * 4)..len {
                    let off = ByteOffset::Const(i64::from(bi));
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let b = self.load_u8(sp, out)?;
                    self.store_u8(dp, b, out)?;
                }
            } else {
                for bi in 0..len {
                    let off = ByteOffset::Const(i64::from(bi));
                    let sp = self.add_byte_offset(src, off, out);
                    let dp = self.add_byte_offset(dst, off, out);
                    let b = self.load_u8(sp, out)?;
                    self.store_u8(dp, b, out)?;
                }
            }
            return Ok(());
        }

        // Apple AIR atomic intrinsics: `air.atomic.global.<op>.*` / `air.atomic.local.<op>.*`.
        if name.starts_with("air.atomic.") && !args.is_empty() {
            let op_part = name.split('.').nth(3).unwrap_or("");
            let is_i64_atomic = name.ends_with(".i64")
                || matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64)))
                || if op_part == "cmpxchg" {
                    args.get(2)
                        .and_then(|&a| self.air.resolve_value(self.func, a).ok())
                        .is_some_and(|v| matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))))
                } else {
                    args.get(1)
                        .and_then(|&a| self.air.resolve_value(self.func, a).ok())
                        .is_some_and(|v| matches!(self.air.get_type(v.ty), Ok(AirType::Int(64))))
                };
            if is_i64_atomic {
                return Err(Air2Refusal::new(
                    RefusalReason::MissingInt64,
                    &self.func.name,
                    format!(
                        "64-bit atomic intrinsic '{name}' is unsupported on 32-bit atomic backing"
                    ),
                )
                .with_capability("VK_KHR_shader_atomic_int64")
                .into_error());
            }
            let pinfo = self.eval_ptr(args[0], out)?;
            let is_fp = matches!(
                self.air.get_type(ret_ty),
                Ok(AirType::Float | AirType::Half | AirType::BFloat)
            ) || args
                .get(1)
                .and_then(|&a| self.air.resolve_value(self.func, a).ok())
                .is_some_and(|v| {
                    matches!(
                        self.air.get_type(v.ty),
                        Ok(AirType::Float | AirType::Half | AirType::BFloat)
                    )
                });
            if op_part == "load" {
                let w = self.load_u32_word(pinfo, out)?;
                let v = if is_fp {
                    self.bitcast_kind(w, naga::ScalarKind::Float, out)
                } else {
                    w
                };
                if let Some(r) = result {
                    self.bind_val(r, v, out);
                }
                return Ok(());
            } else if op_part == "store" && args.len() >= 2 {
                let raw = self.eval_value(args[1], out)?;
                let v = if is_fp {
                    self.bitcast_kind(raw, naga::ScalarKind::Uint, out)
                } else {
                    raw
                };
                self.store_u32_word(pinfo, v, out)?;
                return Ok(());
            } else if op_part == "cmpxchg" && args.len() >= 3 {
                let exp_pinfo = self.eval_ptr(args[1], out)?;
                let desired_raw = self.eval_value(args[2], out)?;
                let desired = if is_fp {
                    self.bitcast_kind(desired_raw, naga::ScalarKind::Uint, out)
                } else {
                    desired_raw
                };
                let exchanged = self.emit_atomic_cmpxchg(pinfo, exp_pinfo, desired, out)?;
                if let Some(r) = result {
                    self.bind_val(r, exchanged, out);
                }
                return Ok(());
            } else if args.len() >= 2 {
                let is_signed = name.contains(".s.");
                let rmw_op = match op_part {
                    "add" => AtomicRmwOp::Add,
                    "sub" => AtomicRmwOp::Sub,
                    "and" => AtomicRmwOp::And,
                    "or" => AtomicRmwOp::Or,
                    "xor" => AtomicRmwOp::Xor,
                    "xchg" => AtomicRmwOp::Xchg,
                    "min" => {
                        if is_signed {
                            AtomicRmwOp::Min
                        } else {
                            AtomicRmwOp::UMin
                        }
                    }
                    "max" => {
                        if is_signed {
                            AtomicRmwOp::Max
                        } else {
                            AtomicRmwOp::UMax
                        }
                    }
                    _ => {
                        return Err(AirError::Lower(format!(
                            "unsupported atomic intrinsic '{name}'"
                        )));
                    }
                };
                let v = self.eval_value(args[1], out)?;
                let old = if is_fp {
                    self.emit_atomic_fp32_rmw(pinfo, rmw_op, v, out)?
                } else if matches!(rmw_op, AtomicRmwOp::Min | AtomicRmwOp::Max) {
                    self.emit_atomic_i32_minmax(pinfo, matches!(rmw_op, AtomicRmwOp::Max), v, out)?
                } else {
                    self.emit_atomic_rmw(pinfo, rmw_op, v, out)?
                };
                if let Some(r) = result {
                    self.bind_val(r, old, out);
                }
                return Ok(());
            }
        }

        // Apple AIR explicit convert intrinsics: `air.convert.<dk>.<dt>.<sk>.<st>[.sat][.rt*]`.
        if name.starts_with("air.convert.") && !args.is_empty() {
            let parts: Vec<&str> = name.split('.').collect();
            if parts.len() >= 6 {
                let dst_k = parts[2];
                let src_k = parts[4];
                let src = self.eval_value(args[0], out)?;
                let src_ty = self.air.resolve_value(self.func, args[0])?.ty;
                let dst_is_bool = self.int_elem_bits(ret_ty) == Some(1);
                let src_is_bool = self.int_elem_bits(src_ty) == Some(1);
                let dst_is_i64 = matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64)));
                let src_is_i64 = matches!(self.air.get_type(src_ty), Ok(AirType::Int(64)));
                let dst_is_native_i64 = self.use_native_i64() && self.int_elem_bits(ret_ty) == Some(64);
                let src_is_native_i64 = self.use_native_i64() && self.int_elem_bits(src_ty) == Some(64);
                let mut conv_hi: Option<naga::Handle<naga::Expression>> = None;
                let v = if dst_is_bool {
                    if src_k == "f" {
                        let fz = self.splat_float_like(src_ty, 0.0, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: src,
                                right: fz,
                            },
                        )
                    } else if src_is_bool {
                        self.coerce_to_bool_like(src, out)
                    } else {
                        let m = self.mask_narrow_uint(src, src_ty, out)?;
                        let uz = self.splat_int_like(src_ty, 0, out)?;
                        self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: m,
                                right: uz,
                            },
                        )
                    }
                } else {
                    match (dst_k, src_k) {
                        ("f", "u") => {
                            let target = self.float_scalar_for_air_ty(ret_ty);
                            let m = if src_is_bool {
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
                        ("f", "s") => {
                            let target = self.float_scalar_for_air_ty(ret_ty);
                            let s = if src_is_bool {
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
                        ("f", "f") => {
                            let src_s = self.float_scalar_for_air_ty(src_ty);
                            let dst_s = self.float_scalar_for_air_ty(ret_ty);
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
                        ("u", "f") => {
                            let target = if dst_is_native_i64 {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                naga::Scalar::U64
                            } else {
                                naga::Scalar::U32
                            };
                            let u = self.emit_expr(
                                out,
                                naga::Expression::As { expr: src, target },
                            );
                            self.mask_narrow_uint(u, ret_ty, out)?
                        }
                        ("s", "f") => {
                            let target = if dst_is_native_i64 {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                naga::Scalar::I64
                            } else {
                                naga::Scalar::I32
                            };
                            let s = self.emit_expr(
                                out,
                                naga::Expression::As { expr: src, target },
                            );
                            let u = self.bitcast_kind(s, naga::ScalarKind::Uint, out);
                            let res = self.mask_narrow_uint(u, ret_ty, out)?;
                            if dst_is_i64 && !self.use_native_i64() {
                                conv_hi = Some(self.emit_i32_sign_word(s, out));
                            }
                            res
                        }
                        ("s", "s") | ("u", "s") => {
                            let u = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let all_ones = self.splat_int_like(ret_ty, u64::MAX, out)?;
                                let zero = self.splat_int_like(ret_ty, 0, out)?;
                                let sel = self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
                                        accept: all_ones,
                                        reject: zero,
                                    },
                                );
                                if dst_is_i64 && !self.use_native_i64() {
                                    conv_hi = Some(sel);
                                }
                                sel
                            } else if dst_is_native_i64 && !src_is_native_i64 {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                let s = self.as_signed(src, src_ty, out)?;
                                let s64 = self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: s,
                                        target: naga::Scalar::I64,
                                    },
                                );
                                self.bitcast_kind(s64, naga::ScalarKind::Uint, out)
                            } else if !dst_is_native_i64 && src_is_native_i64 {
                                self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: src,
                                        target: naga::Scalar::U32,
                                    },
                                )
                            } else if dst_is_i64 && src_is_i64 {
                                if !self.use_native_i64() {
                                    conv_hi = match self.eval_i64_hi_opt(args[0], out)? {
                                        Some(h) => Some(h),
                                        None if self.is_i64_provably_zero_hi(args[0]) => None,
                                        None => {
                                            let s =
                                                self.bitcast_kind(src, naga::ScalarKind::Sint, out);
                                            Some(self.emit_i32_sign_word(s, out))
                                        }
                                    };
                                }
                                src
                            } else {
                                let s = self.as_signed(src, src_ty, out)?;
                                if dst_is_i64 && !self.use_native_i64() {
                                    conv_hi = Some(self.emit_i32_sign_word(s, out));
                                }
                                self.bitcast_kind(s, naga::ScalarKind::Uint, out)
                            };
                            self.mask_narrow_uint(u, ret_ty, out)?
                        }
                        _ => {
                            if dst_is_i64 && src_is_i64 && !self.use_native_i64() {
                                conv_hi = self.eval_i64_hi_opt(args[0], out)?;
                            }
                            let m = if src_is_bool {
                                let cond = self.coerce_to_bool_like(src, out);
                                let one = self.splat_int_like(ret_ty, 1, out)?;
                                let zero = self.splat_int_like(ret_ty, 0, out)?;
                                self.emit_expr(
                                    out,
                                    naga::Expression::Select {
                                        condition: cond,
                                        accept: one,
                                        reject: zero,
                                    },
                                )
                            } else if dst_is_native_i64 && !src_is_native_i64 {
                                self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                                let m32 = self.mask_narrow_uint(src, src_ty, out)?;
                                self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: m32,
                                        target: naga::Scalar::U64,
                                    },
                                )
                            } else if !dst_is_native_i64 && src_is_native_i64 {
                                self.emit_expr(
                                    out,
                                    naga::Expression::As {
                                        expr: src,
                                        target: naga::Scalar::U32,
                                    },
                                )
                            } else {
                                self.mask_narrow_uint(src, src_ty, out)?
                            };
                            self.mask_narrow_uint(m, ret_ty, out)?
                        }
                    }
                };
                if let Some(r) = result {
                    if dst_is_i64 && !self.use_native_i64() {
                        self.bind_val_i64(r, v, conv_hi, out);
                    } else {
                        self.bind_val(r, v, out);
                    }
                }
                return Ok(());
            }
        }

        // Apple AIR 8x8 simdgroup matrix intrinsics (`air.simdgroup_matrix_8x8_*`).
        if name.starts_with("air.simdgroup_matrix_8x8_") {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "simdgroup_matrix operation inside irreducible control flow is unsupported"
                        .to_string(),
                ));
            }
            return self.emit_simdgroup_matrix_call(&name, result, ret_ty, args, out);
        }

        // Apple AIR quadgroup collective & shuffle intrinsics (`air.quad_*`).
        if name.starts_with("air.quad_") && !args.is_empty() {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "quadgroup operation inside irreducible control flow is unsupported"
                        .to_string(),
                ));
            }
            if let Some(val) = self.try_emit_quad_intrinsic(&name, ret_ty, args, out)? {
                if let Some(r) = result {
                    self.bind_val(r, val, out);
                }
                return Ok(());
            }
        }

        // Apple AIR subgroup / SIMD-group collective & shuffle intrinsics (`air.simd_*`).
        if name.starts_with("air.simd_") && !args.is_empty() {
            if self.in_state_machine {
                return Err(AirError::Lower(
                    "subgroup operation inside irreducible control flow is unsupported".to_string(),
                ));
            }
            let mut hi_opt = None;
            if let Some(val) =
                self.try_emit_subgroup_intrinsic(&name, ret_ty, args, &mut hi_opt, out)?
            {
                if let Some(r) = result {
                    self.bind_val_i64(r, val, hi_opt, out);
                }
                return Ok(());
            }
        }

        // Standard math & bit intrinsics (`air.*` and `llvm.*`).
        let mut math_hi_opt = None;
        if let Some(val) =
            self.try_emit_math_intrinsic(&name, ret_ty, args, &mut math_hi_opt, out)?
        {
            if let Some(r) = result {
                self.bind_val_i64(r, val, math_hi_opt, out);
            }
            return Ok(());
        }

        // Unlinked visible function reference (`*.MTL_VISIBLE_FN_REF`) fallback when the
        // caller did not bundle the visible function definition in the metallib (for example,
        // unspecialized standalone system libraries with dead/optional custom blend hooks).
        if name.ends_with(".MTL_VISIBLE_FN_REF") {
            if let Some(r) = result {
                let passthrough = args
                    .get(1)
                    .copied()
                    .filter(|&a| {
                        self.air
                            .resolve_value(self.func, a)
                            .map(|v| v.ty == ret_ty)
                            .unwrap_or(false)
                    })
                    .or_else(|| {
                        args.iter().copied().find(|&a| {
                            self.air
                                .resolve_value(self.func, a)
                                .map(|v| v.ty == ret_ty)
                                .unwrap_or(false)
                        })
                    });
                let val = if let Some(a) = passthrough {
                    self.eval_value(a, out)?
                } else {
                    let nty = self.lower_value_type(ret_ty)?;
                    self.add_pre_emit(naga::Expression::ZeroValue(nty))
                };
                self.bind_val(r, val, out);
            }
            return Ok(());
        }

        let fn_diag = match self.air.resolve_value(self.func, callee).ok() {
            Some(AirValue {
                kind: AirValueKind::Function(idx),
                ..
            }) => {
                let cf = &self.air.functions[*idx];
                format!(" (proto={}, blocks={})", cf.is_proto, cf.blocks.len())
            }
            _ => String::new(),
        };
        Err(AirError::Lower(format!(
            "unsupported intrinsic/call '{name}'{fn_diag}"
        )))
    }

    pub(super) fn try_emit_math_intrinsic(
        &mut self,
        name: &str,
        ret_ty: TypeId,
        args: &[ValueId],
        out_i64_hi: &mut Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> Result<Option<naga::Handle<naga::Expression>>, AirError> {
        // Normalize prefix: strip `air.fast_`, `air.`, `llvm.`.
        let stem = if let Some(s) = name.strip_prefix("air.fast_") {
            s
        } else if let Some(s) = name.strip_prefix("air.") {
            s
        } else if let Some(s) = name.strip_prefix("llvm.") {
            s
        } else {
            return Ok(None);
        };
        let base = stem.split('.').next().unwrap_or("");

        // Special-case signed integer math intrinsics (`abs.s`, `sign.s`, `smin`/`smax`, `clamp.s`).
        let is_signed_unary =
            (base == "abs" && (stem.starts_with("abs.s.") || name.starts_with("llvm.abs.")))
                || stem.starts_with("sign.s.");
        let is_signed_binary =
            base == "smin" || base == "smax" || stem.starts_with("min.s.") || stem.starts_with("max.s.");
        let is_signed_clamp = stem.starts_with("clamp.s.");
        if is_signed_unary || is_signed_binary || is_signed_clamp {
            let needed = if is_signed_clamp {
                3
            } else if is_signed_binary {
                2
            } else {
                1
            };
            if args.len() < needed {
                return Err(AirError::Lower(format!(
                    "intrinsic '{name}' expected {needed} arguments, got {}",
                    args.len()
                )));
            }
            let a0 = self.eval_value(args[0], out)?;
            if !self.use_native_i64() && matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64))) {
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let resolve_signed_hi = |this: &mut Self,
                                         vid: ValueId,
                                         lo: naga::Handle<naga::Expression>,
                                         out: &mut naga::Block|
                 -> Result<naga::Handle<naga::Expression>, AirError> {
                    match this.eval_i64_hi_opt(vid, out)? {
                        Some(h) => Ok(h),
                        None if this.is_i64_provably_zero_hi(vid) => Ok(c0),
                        None => {
                            let s = this.bitcast_kind(lo, naga::ScalarKind::Sint, out);
                            Ok(this.emit_i32_sign_word(s, out))
                        }
                    }
                };
                let h0 = resolve_signed_hi(self, args[0], a0, out)?;
                if is_signed_unary {
                    let h0_s = self.bitcast_kind(h0, naga::ScalarKind::Sint, out);
                    let zero_s =
                        self.add_pre_emit(naga::Expression::Literal(naga::Literal::I32(0)));
                    let is_neg = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Less,
                            left: h0_s,
                            right: zero_s,
                        },
                    );
                    if base == "sign" {
                        let any_nz_u = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::InclusiveOr,
                                left: a0,
                                right: h0,
                            },
                        );
                        let is_pos = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: any_nz_u,
                                right: c0,
                            },
                        );
                        let c1 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let all_ones = self
                            .add_pre_emit(naga::Expression::Literal(naga::Literal::U32(u32::MAX)));
                        let pos_lo = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_pos,
                                accept: c1,
                                reject: c0,
                            },
                        );
                        let res_lo = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: all_ones,
                                reject: pos_lo,
                            },
                        );
                        let res_hi = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: all_ones,
                                reject: c0,
                            },
                        );
                        *out_i64_hi = Some(res_hi);
                        return Ok(Some(res_lo));
                    } else {
                        // 64-bit two's-complement abs: negate `(0 - lo, 0 - hi - borrow)` when negative.
                        let neg_lo = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: c0,
                                right: a0,
                            },
                        );
                        let lo_nz = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::NotEqual,
                                left: a0,
                                right: c0,
                            },
                        );
                        let c1 =
                            self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(1)));
                        let borrow = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: lo_nz,
                                accept: c1,
                                reject: c0,
                            },
                        );
                        let neg_hi_raw = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: c0,
                                right: h0,
                            },
                        );
                        let neg_hi = self.emit_expr(
                            out,
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::Subtract,
                                left: neg_hi_raw,
                                right: borrow,
                            },
                        );
                        let res_lo = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: neg_lo,
                                reject: a0,
                            },
                        );
                        let res_hi = self.emit_expr(
                            out,
                            naga::Expression::Select {
                                condition: is_neg,
                                accept: neg_hi,
                                reject: h0,
                            },
                        );
                        *out_i64_hi = Some(res_hi);
                        return Ok(Some(res_lo));
                    }
                } else if is_signed_binary {
                    let a1 = self.eval_value(args[1], out)?;
                    let h1 = resolve_signed_hi(self, args[1], a1, out)?;
                    let pred = if base == "smin" || stem.starts_with("min.s.") {
                        CmpPred::ISlt
                    } else {
                        CmpPred::ISgt
                    };
                    let pick_0 = self.emit_i64_cmp(pred, a0, h0, a1, h1, out)?;
                    let res_lo = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: pick_0,
                            accept: a0,
                            reject: a1,
                        },
                    );
                    let res_hi = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: pick_0,
                            accept: h0,
                            reject: h1,
                        },
                    );
                    *out_i64_hi = Some(res_hi);
                    return Ok(Some(res_lo));
                } else {
                    let a1 = self.eval_value(args[1], out)?;
                    let a2 = self.eval_value(args[2], out)?;
                    let h1 = resolve_signed_hi(self, args[1], a1, out)?;
                    let h2 = resolve_signed_hi(self, args[2], a2, out)?;
                    let lt_lo = self.emit_i64_cmp(CmpPred::ISlt, a0, h0, a1, h1, out)?;
                    let c_lo1 = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: lt_lo,
                            accept: a1,
                            reject: a0,
                        },
                    );
                    let c_hi1 = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: lt_lo,
                            accept: h1,
                            reject: h0,
                        },
                    );
                    let gt_hi = self.emit_i64_cmp(CmpPred::ISgt, c_lo1, c_hi1, a2, h2, out)?;
                    let res_lo = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: gt_hi,
                            accept: a2,
                            reject: c_lo1,
                        },
                    );
                    let res_hi = self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: gt_hi,
                            accept: h2,
                            reject: c_hi1,
                        },
                    );
                    *out_i64_hi = Some(res_hi);
                    return Ok(Some(res_lo));
                }
            }
            let s0 = self.as_signed(a0, ret_ty, out)?;
            let sv = if is_signed_unary {
                let fun = if base == "sign" {
                    naga::MathFunction::Sign
                } else {
                    naga::MathFunction::Abs
                };
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun,
                        arg: s0,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                )
            } else if is_signed_binary {
                let a1 = self.eval_value(args[1], out)?;
                let s1 = self.as_signed(a1, ret_ty, out)?;
                let fun = if base == "smin" || stem.starts_with("min.s.") {
                    naga::MathFunction::Min
                } else {
                    naga::MathFunction::Max
                };
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun,
                        arg: s0,
                        arg1: Some(s1),
                        arg2: None,
                        arg3: None,
                    },
                )
            } else {
                let a1 = self.eval_value(args[1], out)?;
                let a2 = self.eval_value(args[2], out)?;
                let s1 = self.as_signed(a1, ret_ty, out)?;
                let s2 = self.as_signed(a2, ret_ty, out)?;
                self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Clamp,
                        arg: s0,
                        arg1: Some(s1),
                        arg2: Some(s2),
                        arg3: None,
                    },
                )
            };
            let u = self.bitcast_kind(sv, naga::ScalarKind::Uint, out);
            return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
        }

        // `copysign(mag, sgn)` -> `(bits(mag) & 0x7FFF_FFFFu) | (bits(sgn) & 0x8000_0000u)`
        if base == "copysign" && args.len() >= 2 {
            let a0_raw = self.eval_value(args[0], out)?;
            let a1_raw = self.eval_value(args[1], out)?;
            let a0 = self.ensure_f32_expr(a0_raw, out);
            let a1 = self.ensure_f32_expr(a1_raw, out);
            let b0 = self.bitcast_kind(a0, naga::ScalarKind::Uint, out);
            let b1 = self.bitcast_kind(a1, naga::ScalarKind::Uint, out);
            let m_mag = self.splat_u32_like(ret_ty, F32_ABS_MASK, out)?;
            let m_sgn = self.splat_u32_like(ret_ty, F32_SIGN_MASK, out)?;
            let p0 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: b0,
                    right: m_mag,
                },
            );
            let p1 = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: b1,
                    right: m_sgn,
                },
            );
            let comb = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::InclusiveOr,
                    left: p0,
                    right: p1,
                },
            );
            let f32_res = self.bitcast_kind(comb, naga::ScalarKind::Float, out);
            return Ok(Some(self.adapt_f32_to_air_float(f32_res, ret_ty, out)));
        }

        // `llvm.fshl` / `llvm.fshr` (funnel shift)
        if (base == "fshl" || base == "fshr") && args.len() >= 3 {
            let a = self.eval_value(args[0], out)?;
            let b = self.eval_value(args[1], out)?;
            let sh = self.eval_value(args[2], out)?;
            let is_native_i64 = self.use_native_i64() && self.int_elem_bits(ret_ty) == Some(64);
            let (mask_val, width_val): (u64, u64) = if is_native_i64 {
                (63, 64)
            } else {
                (31, 32)
            };
            let mask = self.splat_int_like(ret_ty, mask_val, out)?;
            let sh_m = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: sh,
                    right: mask,
                },
            );
            let width = self.splat_int_like(ret_ty, width_val, out)?;
            let inv = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: width,
                    right: sh_m,
                },
            );
            let inv_m = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: inv,
                    right: mask,
                },
            );
            let zero = self.splat_int_like(ret_ty, 0, out)?;
            let is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: sh_m,
                    right: zero,
                },
            );
            let shifted = if base == "fshl" {
                let p1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: a,
                        right: sh_m,
                    },
                );
                let p2 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: b,
                        right: inv_m,
                    },
                );
                let combined = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: p1,
                        right: p2,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_zero,
                        accept: a,
                        reject: combined,
                    },
                )
            } else {
                let p1 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftRight,
                        left: b,
                        right: sh_m,
                    },
                );
                let p2 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: a,
                        right: inv_m,
                    },
                );
                let combined = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: p1,
                        right: p2,
                    },
                );
                self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: is_zero,
                        accept: b,
                        reject: combined,
                    },
                )
            };
            return Ok(Some(shifted));
        }

        // 3-operand min/max/median (`air.[fast_]fmin3`, `fmax3`, `fmedian3`, `min3.{s,u}`, `max3.{s,u}`, `median3.{s,u}`)
        if matches!(
            base,
            "fmin3" | "min3" | "fmax3" | "max3" | "fmedian3" | "median3"
        ) && args.len() >= 3
        {
            let is_signed = stem.contains(".s.");
            let a0_raw = self.eval_value(args[0], out)?;
            let a1_raw = self.eval_value(args[1], out)?;
            let a2_raw = self.eval_value(args[2], out)?;
            let (a0, a1, a2) = if is_signed {
                (
                    self.as_signed(a0_raw, ret_ty, out)?,
                    self.as_signed(a1_raw, ret_ty, out)?,
                    self.as_signed(a2_raw, ret_ty, out)?,
                )
            } else {
                (a0_raw, a1_raw, a2_raw)
            };
            let res = match base {
                "fmin3" | "min3" => {
                    let m01 = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Min,
                            arg: a0,
                            arg1: Some(a1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Min,
                            arg: m01,
                            arg1: Some(a2),
                            arg2: None,
                            arg3: None,
                        },
                    )
                }
                "fmax3" | "max3" => {
                    let m01 = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: a0,
                            arg1: Some(a1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: m01,
                            arg1: Some(a2),
                            arg2: None,
                            arg3: None,
                        },
                    )
                }
                _ => {
                    // median3(a, b, c) = max(min(a, b), min(max(a, b), c))
                    let lo = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Min,
                            arg: a0,
                            arg1: Some(a1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let hi = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: a0,
                            arg1: Some(a1),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let hi_c = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Min,
                            arg: hi,
                            arg1: Some(a2),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Max,
                            arg: lo,
                            arg1: Some(hi_c),
                            arg2: None,
                            arg3: None,
                        },
                    )
                }
            };
            if is_signed {
                let u = self.bitcast_kind(res, naga::ScalarKind::Uint, out);
                return Ok(Some(self.mask_narrow_uint(u, ret_ty, out)?));
            }
            return Ok(Some(res));
        }

        // `air.unpack.*` / `air.pack.*` normalized vector pack/unpack intrinsics
        if (base == "unpack" || base == "pack") && !args.is_empty() {
            let a0 = self.eval_value(args[0], out)?;
            let kind = stem.split('.').nth(1).unwrap_or("");
            let fun = match (base, kind) {
                ("unpack", "unorm4x8") => Some(naga::MathFunction::Unpack4x8unorm),
                ("unpack", "snorm4x8") => Some(naga::MathFunction::Unpack4x8snorm),
                ("unpack", "unorm2x16") => Some(naga::MathFunction::Unpack2x16unorm),
                ("unpack", "snorm2x16") => Some(naga::MathFunction::Unpack2x16snorm),
                ("unpack", "float2x16" | "half2x16") => Some(naga::MathFunction::Unpack2x16float),
                ("pack", "unorm4x8") => Some(naga::MathFunction::Pack4x8unorm),
                ("pack", "snorm4x8") => Some(naga::MathFunction::Pack4x8snorm),
                ("pack", "unorm2x16") => Some(naga::MathFunction::Pack2x16unorm),
                ("pack", "snorm2x16") => Some(naga::MathFunction::Pack2x16snorm),
                ("pack", "float2x16" | "half2x16") => Some(naga::MathFunction::Pack2x16float),
                _ => None,
            };
            if let Some(fun) = fun {
                if base == "pack" {
                    if matches!(kind, "float2x16" | "half2x16")
                        && self.use_native_f16()
                        && matches!(
                            self.expr_scalar_shape(a0, 0),
                            Some((Some(naga::VectorSize::Bi), naga::Scalar::F16))
                        )
                    {
                        return Ok(Some(self.emit_expr(
                            out,
                            naga::Expression::Bitcast {
                                expr: a0,
                                ty: self.ty_u32,
                            },
                        )));
                    }
                    let arg_f32 = self.ensure_f32_expr(a0, out);
                    return Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun,
                            arg: arg_f32,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    )));
                }
                if matches!(kind, "float2x16" | "half2x16")
                    && self.use_native_f16()
                    && self.is_half_scalar_or_vec(ret_ty)
                {
                    let ty_v2h = self.ensure_ty_vec2_f16();
                    return Ok(Some(self.emit_expr(
                        out,
                        naga::Expression::Bitcast {
                            expr: a0,
                            ty: ty_v2h,
                        },
                    )));
                }
                let unpacked = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun,
                        arg: a0,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                return Ok(Some(self.adapt_f32_to_air_float(unpacked, ret_ty, out)));
            }
            // `air.pack.unorm.rgb565.*`: pack 3-channel float/half [0, 1] into 16-bit RGB565.
            if base == "pack" && kind == "unorm" && stem.split('.').nth(2) == Some("rgb565") {
                let a0 = self.ensure_f32_expr(a0, out);
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.0)));
                let c1 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0)));
                let c31 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(31.0)));
                let c63 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(63.0)));
                let chalf = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.5)));
                let s5 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(5)));
                let s11 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(11)));
                let mut lanes = [c0; 3];
                for (i, slot) in lanes.iter_mut().enumerate() {
                    let ch = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: a0,
                            index: i as u32,
                        },
                    );
                    let clamped = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Clamp,
                            arg: ch,
                            arg1: Some(c0),
                            arg2: Some(c1),
                            arg3: None,
                        },
                    );
                    let scale = if i == 1 { c63 } else { c31 };
                    let scaled = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: clamped,
                            right: scale,
                        },
                    );
                    let rounded = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: scaled,
                            right: chalf,
                        },
                    );
                    *slot = self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: rounded,
                            target: naga::Scalar::U32,
                        },
                    );
                }
                let g_sh = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: lanes[1],
                        right: s5,
                    },
                );
                let b_sh = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::ShiftLeft,
                        left: lanes[2],
                        right: s11,
                    },
                );
                let rg = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: lanes[0],
                        right: g_sh,
                    },
                );
                let rgb = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::InclusiveOr,
                        left: rg,
                        right: b_sh,
                    },
                );
                return Ok(Some(rgb));
            }
            // `air.unpack.unorm4x8_srgb.*`: unpack unorm4x8 then apply sRGB->linear to RGB.
            if base == "unpack" && kind == "unorm4x8_srgb" {
                let u = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Unpack4x8unorm,
                        arg: a0,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let mut comps = Vec::with_capacity(4);
                let c_thresh =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.04045)));
                let c_inv1292 =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0 / 12.92)));
                let c_a = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(0.055)));
                let c_inv1055 =
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(1.0 / 1.055)));
                let c_gamma = self.add_pre_emit(naga::Expression::Literal(naga::Literal::F32(2.4)));
                for idx in 0..3u32 {
                    let ch = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: u,
                            index: idx,
                        },
                    );
                    let lin = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: ch,
                            right: c_inv1292,
                        },
                    );
                    let plus = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: ch,
                            right: c_a,
                        },
                    );
                    let scaled = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Multiply,
                            left: plus,
                            right: c_inv1055,
                        },
                    );
                    let powv = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Pow,
                            arg: scaled,
                            arg1: Some(c_gamma),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let cond = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::LessEqual,
                            left: ch,
                            right: c_thresh,
                        },
                    );
                    comps.push(self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: cond,
                            accept: lin,
                            reject: powv,
                        },
                    ));
                }
                comps.push(self.emit_expr(
                    out,
                    naga::Expression::AccessIndex { base: u, index: 3 },
                ));
                let vec4_f32_ty = super::add_type(
                    &mut self.module,
                    naga::TypeInner::Vector {
                        size: naga::VectorSize::Quad,
                        scalar: naga::Scalar::F32,
                    },
                    None,
                );
                let vec4_f32 = self.emit_expr(
                    out,
                    naga::Expression::Compose {
                        ty: vec4_f32_ty,
                        components: comps,
                    },
                );
                return Ok(Some(self.adapt_f32_to_air_float(vec4_f32, ret_ty, out)));
            }
        }

        // `air.any` / `air.all` boolean vector reductions
        if (base == "any" || base == "all") && !args.is_empty() {
            let a0 = self.eval_value(args[0], out)?;
            let b0 = self.coerce_to_bool_like(a0, out);
            let is_vec = self
                .expr_scalar_shape(b0, 0)
                .is_some_and(|(vsize, _)| vsize.is_some());
            if !is_vec {
                return Ok(Some(b0));
            }
            let fun = if base == "any" {
                naga::RelationalFunction::Any
            } else {
                naga::RelationalFunction::All
            };
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Relational { fun, argument: b0 },
            )));
        }

        // `air.is_nan` / `air.isnan` / `air.is_inf` / `air.isinf` / `air.is_finite` / `air.isfinite`
        if (base == "isnan" || base == "is_nan") && !args.is_empty() {
            let a0 = self.eval_value(args[0], out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: a0,
                    right: a0,
                },
            )));
        }
        if (base == "isinf" || base == "is_inf") && !args.is_empty() {
            let a0_raw = self.eval_value(args[0], out)?;
            let a0 = self.ensure_f32_expr(a0_raw, out);
            let bits = self.bitcast_kind(a0, naga::ScalarKind::Uint, out);
            let abs_mask = self.splat_u32_like(ret_ty, F32_ABS_MASK, out)?;
            let exp_mask = self.splat_u32_like(ret_ty, F32_EXP_MASK, out)?;
            let mag = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: bits,
                    right: abs_mask,
                },
            );
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: mag,
                    right: exp_mask,
                },
            )));
        }
        if (base == "isfinite" || base == "is_finite") && !args.is_empty() {
            let a0_raw = self.eval_value(args[0], out)?;
            let a0 = self.ensure_f32_expr(a0_raw, out);
            let bits = self.bitcast_kind(a0, naga::ScalarKind::Uint, out);
            let exp_mask = self.splat_u32_like(ret_ty, F32_EXP_MASK, out)?;
            let exp = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: bits,
                    right: exp_mask,
                },
            );
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: exp,
                    right: exp_mask,
                },
            )));
        }

        // `air.fmod(x, y)` -> `x - trunc(x / y) * y`
        if base == "fmod" && args.len() >= 2 {
            let x = self.eval_value(args[0], out)?;
            let y = self.eval_value(args[1], out)?;
            let q = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Divide,
                    left: x,
                    right: y,
                },
            );
            let t = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Trunc,
                    arg: q,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let prod = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: t,
                    right: y,
                },
            );
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Subtract,
                    left: x,
                    right: prod,
                },
            )));
        }

        // `air.ldexp(x, exp)` -> WGSL `ldexp(x, i32(exp))`
        if base == "ldexp" && args.len() >= 2 {
            let x = self.eval_value(args[0], out)?;
            let e_raw = self.eval_value(args[1], out)?;
            let e_ty = self.air.resolve_value(self.func, args[1])?.ty;
            let e_signed = self.as_signed(e_raw, e_ty, out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Ldexp,
                    arg: x,
                    arg1: Some(e_signed),
                    arg2: None,
                    arg3: None,
                },
            )));
        }

        // `air.log10(x)` -> `log2(x) * log10(2)`
        if base == "log10" && !args.is_empty() {
            let x = self.eval_value(args[0], out)?;
            let l2 = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Log2,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let scale = self.splat_float_like(ret_ty, std::f32::consts::LOG10_2, out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: l2,
                    right: scale,
                },
            )));
        }

        // `air.{fast_,}{sinpi,cospi,tanpi}(x)` -> `{sin,cos,tan}(x * PI)`
        if matches!(base, "sinpi" | "cospi" | "tanpi") && !args.is_empty() {
            let x = self.eval_value(args[0], out)?;
            let pi = self.splat_float_like(ret_ty, std::f32::consts::PI, out)?;
            let x_pi = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: x,
                    right: pi,
                },
            );
            let fun = match base {
                "sinpi" => naga::MathFunction::Sin,
                "cospi" => naga::MathFunction::Cos,
                _ => naga::MathFunction::Tan,
            };
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Math {
                    fun,
                    arg: x_pi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            )));
        }

        // `air.{fast_,}{asinpi,acospi,atanpi}(x)` -> `{asin,acos,atan}(x) / PI`
        if matches!(base, "asinpi" | "acospi" | "atanpi") && !args.is_empty() {
            let x = self.eval_value(args[0], out)?;
            let fun = match base {
                "asinpi" => naga::MathFunction::Asin,
                "acospi" => naga::MathFunction::Acos,
                _ => naga::MathFunction::Atan,
            };
            let v = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let inv_pi = self.splat_float_like(ret_ty, std::f32::consts::FRAC_1_PI, out)?;
            return Ok(Some(self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: v,
                    right: inv_pi,
                },
            )));
        }

        // Direct Naga MathFunction table.
        let (fun, arity): (naga::MathFunction, usize) = match base {
            "fabs" | "abs" => (naga::MathFunction::Abs, 1),
            "sqrt" => (naga::MathFunction::Sqrt, 1),
            "rsqrt" => (naga::MathFunction::InverseSqrt, 1),
            "exp" => (naga::MathFunction::Exp, 1),
            "exp2" => (naga::MathFunction::Exp2, 1),
            "log" => (naga::MathFunction::Log, 1),
            "log2" => (naga::MathFunction::Log2, 1),
            "sin" => (naga::MathFunction::Sin, 1),
            "cos" => (naga::MathFunction::Cos, 1),
            "tan" => (naga::MathFunction::Tan, 1),
            "sinh" => (naga::MathFunction::Sinh, 1),
            "cosh" => (naga::MathFunction::Cosh, 1),
            "tanh" => (naga::MathFunction::Tanh, 1),
            "asin" => (naga::MathFunction::Asin, 1),
            "acos" => (naga::MathFunction::Acos, 1),
            "atan" => (naga::MathFunction::Atan, 1),
            "asinh" => (naga::MathFunction::Asinh, 1),
            "acosh" => (naga::MathFunction::Acosh, 1),
            "atanh" => (naga::MathFunction::Atanh, 1),
            "floor" => (naga::MathFunction::Floor, 1),
            "ceil" => (naga::MathFunction::Ceil, 1),
            "trunc" => (naga::MathFunction::Trunc, 1),
            "rint" | "round" | "roundeven" => (naga::MathFunction::Round, 1),
            "fract" => (naga::MathFunction::Fract, 1),
            "saturate" => (naga::MathFunction::Saturate, 1),
            "sign" => (naga::MathFunction::Sign, 1),
            "length" => (naga::MathFunction::Length, 1),
            "normalize" => (naga::MathFunction::Normalize, 1),
            "ctz" | "cttz" => (naga::MathFunction::CountTrailingZeros, 1),
            "clz" | "ctlz" => (naga::MathFunction::CountLeadingZeros, 1),
            "popcount" | "ctpop" => (naga::MathFunction::CountOneBits, 1),
            "reverse_bits" | "bitreverse" => (naga::MathFunction::ReverseBits, 1),

            "fmin" | "minnum" | "minimum" | "umin" | "min" => (naga::MathFunction::Min, 2),
            "fmax" | "maxnum" | "maximum" | "umax" | "max" => (naga::MathFunction::Max, 2),
            "pow" | "powr" => (naga::MathFunction::Pow, 2),
            "atan2" => (naga::MathFunction::Atan2, 2),
            "dot" => (naga::MathFunction::Dot, 2),
            "distance" => (naga::MathFunction::Distance, 2),
            "cross" => (naga::MathFunction::Cross, 2),
            "step" => (naga::MathFunction::Step, 2),

            "fma" | "fmuladd" => (naga::MathFunction::Fma, 3),
            "fclamp" | "clamp" => (naga::MathFunction::Clamp, 3),
            "mix" => (naga::MathFunction::Mix, 3),
            "smoothstep" => (naga::MathFunction::SmoothStep, 3),
            _ => return Ok(None),
        };

        if args.len() < arity {
            return Err(AirError::Lower(format!(
                "intrinsic '{name}' expected {arity} arguments, got {}",
                args.len()
            )));
        }
        let a0 = self.eval_value(args[0], out)?;
        let a0_ty = self
            .air
            .resolve_value(self.func, args[0])
            .ok()
            .and_then(|v| self.air.get_type(v.ty).ok())
            .cloned();
        let is_i64_bitop = matches!(
            fun,
            naga::MathFunction::CountOneBits
                | naga::MathFunction::CountTrailingZeros
                | naga::MathFunction::CountLeadingZeros
                | naga::MathFunction::ReverseBits
        );
        if is_i64_bitop {
            if matches!(a0_ty, Some(AirType::Int(64))) {
                let (lo32, hi32_opt) = if self.use_native_i64() {
                    let (lo, hi) = self.split_u64_to_u32_pair(a0, out);
                    (lo, Some(hi))
                } else {
                    (a0, self.eval_i64_hi_opt(args[0], out)?)
                };
                let ret_is_native_i64 =
                    self.use_native_i64() && matches!(self.air.get_type(ret_ty), Ok(AirType::Int(64)));
                return Ok(Some(self.emit_i64_bitop_scalar(
                    fun,
                    lo32,
                    hi32_opt,
                    ret_is_native_i64,
                    out_i64_hi,
                    out,
                )));
            }
            if self.use_native_i64() {
                if let Some(AirType::Vector { elem, len }) = a0_ty {
                    if matches!(self.air.get_type(elem), Ok(AirType::Int(64))) {
                        let ret_elem_is_native_i64 = self.int_elem_bits(ret_ty) == Some(64);
                        let mut comps = Vec::with_capacity(len as usize);
                        let mut unused_hi = None;
                        for i in 0..len {
                            let lane = self.emit_expr(
                                out,
                                naga::Expression::AccessIndex {
                                    base: a0,
                                    index: i,
                                },
                            );
                            let (lo, hi) = self.split_u64_to_u32_pair(lane, out);
                            comps.push(self.emit_i64_bitop_scalar(
                                fun,
                                lo,
                                Some(hi),
                                ret_elem_is_native_i64,
                                &mut unused_hi,
                                out,
                            ));
                        }
                        let vec_ty = self.lower_value_type(ret_ty)?;
                        return Ok(Some(self.emit_expr(
                            out,
                            naga::Expression::Compose {
                                ty: vec_ty,
                                components: comps,
                            },
                        )));
                    }
                }
            }
        }
        let a1 = if arity >= 2 {
            Some(self.eval_value(args[1], out)?)
        } else {
            None
        };
        let a2 = if arity >= 3 {
            Some(self.eval_value(args[2], out)?)
        } else {
            None
        };
        if base == "pow"
            && matches!(
                self.air.get_type(ret_ty),
                Ok(AirType::Float | AirType::Half | AirType::BFloat)
            )
        {
            // WGSL pow(x, y) is undefined / NaN for x < 0 (implemented as exp2(y * log2(x))),
            // whereas Metal pow(x, y) supports negative bases with integer exponents and 0^0 = 1.
            let x = a0;
            let y = a1.unwrap();
            let zero = self.splat_float_like(ret_ty, 0.0, out)?;
            let one = self.splat_float_like(ret_ty, 1.0, out)?;
            let half = self.splat_float_like(ret_ty, 0.5, out)?;
            let two = self.splat_float_like(ret_ty, 2.0, out)?;
            let abs_x = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Abs,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let raw_pow = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Pow,
                    arg: abs_x,
                    arg1: Some(y),
                    arg2: None,
                    arg3: None,
                },
            );
            let y_is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: y,
                    right: zero,
                },
            );
            let x_is_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: abs_x,
                    right: zero,
                },
            );
            let y_gt_zero = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Greater,
                    left: y,
                    right: zero,
                },
            );
            let zero_pos = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: x_is_zero,
                    right: y_gt_zero,
                },
            );
            let mag0 = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: zero_pos,
                    accept: zero,
                    reject: raw_pow,
                },
            );
            let mag = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: y_is_zero,
                    accept: one,
                    reject: mag0,
                },
            );
            let is_neg_x = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Less,
                    left: x,
                    right: zero,
                },
            );
            let trunc_y = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Trunc,
                    arg: y,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let is_int_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Equal,
                    left: y,
                    right: trunc_y,
                },
            );
            let y_half = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: y,
                    right: half,
                },
            );
            let floor_half = self.emit_expr(
                out,
                naga::Expression::Math {
                    fun: naga::MathFunction::Floor,
                    arg: y_half,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                },
            );
            let even_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: floor_half,
                    right: two,
                },
            );
            let is_odd_y = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::NotEqual,
                    left: even_y,
                    right: y,
                },
            );
            let neg_odd = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: is_neg_x,
                    right: is_odd_y,
                },
            );
            let neg_mag = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::Negate,
                    expr: mag,
                },
            );
            let signed = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: neg_odd,
                    accept: neg_mag,
                    reject: mag,
                },
            );
            let not_int_y = self.emit_expr(
                out,
                naga::Expression::Unary {
                    op: naga::UnaryOperator::LogicalNot,
                    expr: is_int_y,
                },
            );
            let neg_frac = self.emit_expr(
                out,
                naga::Expression::Binary {
                    op: naga::BinaryOperator::And,
                    left: is_neg_x,
                    right: not_int_y,
                },
            );
            let nan_val = self.splat_float_like(ret_ty, f32::NAN, out)?;
            let res = self.emit_expr(
                out,
                naga::Expression::Select {
                    condition: neg_frac,
                    accept: nan_val,
                    reject: signed,
                },
            );
            return Ok(Some(res));
        }
        let res = self.emit_expr(
            out,
            naga::Expression::Math {
                fun,
                arg: a0,
                arg1: a1,
                arg2: a2,
                arg3: None,
            },
        );
        Ok(Some(res))
    }

    fn emit_i64_bitop_scalar(
        &mut self,
        fun: naga::MathFunction,
        lo32: naga::Handle<naga::Expression>,
        hi32_opt: Option<naga::Handle<naga::Expression>>,
        ret_is_native_i64: bool,
        out_i64_hi: &mut Option<naga::Handle<naga::Expression>>,
        out: &mut naga::Block,
    ) -> naga::Handle<naga::Expression> {
        match fun {
            naga::MathFunction::CountOneBits => {
                let lo_cnt = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::CountOneBits,
                        arg: lo32,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let cnt32 = if let Some(hi) = hi32_opt {
                    let hi_cnt = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::CountOneBits,
                            arg: hi,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: lo_cnt,
                            right: hi_cnt,
                        },
                    )
                } else {
                    lo_cnt
                };
                if ret_is_native_i64 {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: cnt32,
                            target: naga::Scalar::U64,
                        },
                    )
                } else {
                    cnt32
                }
            }
            naga::MathFunction::CountTrailingZeros => {
                let lo_ctz = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::CountTrailingZeros,
                        arg: lo32,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                let lo_zero = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Equal,
                        left: lo32,
                        right: c0,
                    },
                );
                let hi_res = if let Some(hi) = hi32_opt {
                    let hi_ctz = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::CountTrailingZeros,
                            arg: hi,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
                    self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Add,
                            left: c32,
                            right: hi_ctz,
                        },
                    )
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(64)))
                };
                let res = self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: lo_zero,
                        accept: hi_res,
                        reject: lo_ctz,
                    },
                );
                if ret_is_native_i64 {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: res,
                            target: naga::Scalar::U64,
                        },
                    )
                } else {
                    res
                }
            }
            naga::MathFunction::CountLeadingZeros => {
                let lo_clz = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::CountLeadingZeros,
                        arg: lo32,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let c32 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(32)));
                let lo_plus_32 = self.emit_expr(
                    out,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Add,
                        left: c32,
                        right: lo_clz,
                    },
                );
                let res = if let Some(hi) = hi32_opt {
                    let hi_clz = self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::CountLeadingZeros,
                            arg: hi,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    let c0 = self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)));
                    let hi_zero = self.emit_expr(
                        out,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Equal,
                            left: hi,
                            right: c0,
                        },
                    );
                    self.emit_expr(
                        out,
                        naga::Expression::Select {
                            condition: hi_zero,
                            accept: lo_plus_32,
                            reject: hi_clz,
                        },
                    )
                } else {
                    lo_plus_32
                };
                if ret_is_native_i64 {
                    self.used_capabilities |= naga::valid::Capabilities::SHADER_INT64;
                    self.emit_expr(
                        out,
                        naga::Expression::As {
                            expr: res,
                            target: naga::Scalar::U64,
                        },
                    )
                } else {
                    res
                }
            }
            naga::MathFunction::ReverseBits => {
                let rev_lo = self.emit_expr(
                    out,
                    naga::Expression::Math {
                        fun: naga::MathFunction::ReverseBits,
                        arg: lo32,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    },
                );
                let rev_hi = if let Some(hi) = hi32_opt {
                    self.emit_expr(
                        out,
                        naga::Expression::Math {
                            fun: naga::MathFunction::ReverseBits,
                            arg: hi,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    )
                } else {
                    self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(0)))
                };
                if ret_is_native_i64 {
                    self.combine_u32_pair_to_u64(rev_hi, rev_lo, out)
                } else {
                    *out_i64_hi = Some(rev_lo);
                    rev_hi
                }
            }
            _ => unreachable!("unexpected MathFunction in emit_i64_bitop_scalar"),
        }
    }

}
