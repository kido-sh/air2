/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

bool Compiler::emit_call(llvm::CallInst *ci) {
  llvm::Function *callee = ci->getCalledFunction();
  if (!callee) return spv.fail("indirect function call not supported in AIR");
  llvm::StringRef name = callee->getName();

  /* Debug / lifetime / assume / invariant intrinsics -> no-op. */
  if (name.starts_with("llvm.lifetime.") || name.starts_with("llvm.dbg.") ||
      name.starts_with("llvm.assume") || name.starts_with("llvm.invariant.") ||
      name.starts_with("llvm.experimental.noalias")) {
    return true;
  }

  /* Threadgroup / SIMD barriers. */
  if (name == "air.wg.barrier" || name.starts_with("air.wg.barrier.")) {
    uint32_t mem_flags = 2u; /* default mem_threadgroup */
    if (ci->arg_size() >= 1) {
      if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0))) {
        if (!try_get_u32(c, mem_flags)) return spv.fail("invalid barrier flags");
      }
    }
    uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask);
    if (mem_flags & 1u) sem |= static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
    if (mem_flags & 2u) sem |= static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
    if (mem_flags == 0u) sem = 0u;
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(sem)});
    return spv.error.empty();
  }
  if (name == "air.simdgroup.barrier" || name.starts_with("air.simdgroup.barrier.")) {
    if ((spv.hw_caps.subgroup_ops & AIR2SPV_SUBGROUP_BASIC) == 0) {
      return spv.fail("simdgroup barrier requires subgroup basic capability unsupported by GPU");
    }
    uint32_t scope = (spv.hw_caps.subgroup_size == 16u)
                         ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                         : static_cast<uint32_t>(spv::ScopeSubgroup);
    uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
                   static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask) |
                   static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(scope), spv.get_const_u32(scope), spv.get_const_u32(sem)});
    return spv.error.empty();
  }

  if (name.starts_with("llvm.memset.")) {
    if (ci->arg_size() < 3) return spv.fail("malformed llvm.memset");
    PtrInfo dst = resolve_ptr(ci->getArgOperand(0));
    if (dst.kind == PtrKind::Invalid || dst.kind == PtrKind::FuncConst) {
      return spv.fail("invalid llvm.memset destination");
    }
    if (is_ptr_readonly(dst)) {
      return spv.fail("llvm.memset to readonly buffer");
    }
    auto *len_c = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2));
    uint64_t nbytes = 0;
    if (!len_c || !try_get_u64(len_c, nbytes) || nbytes > kMaxMemsetBytes) {
      return spv.fail("llvm.memset requires constant size <= 1024");
    }
    llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
    llvm::Type *i8_ty = llvm::Type::getInt8Ty(mod.getContext());
    uint64_t off = 0;
    if (auto *vc = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1))) {
      uint32_t b = static_cast<uint32_t>(vc->getZExtValue() & 0xFFu);
      uint32_t w32 = b * kByteSplatMul;
      uint32_t c32 = spv.get_const_u32(w32);
      while (off + 4u <= nbytes) {
        if (!emit_mem_store_ptr(shift_ptr_bytes(dst, static_cast<uint32_t>(off)), i32_ty, c32)) {
          return false;
        }
        off += 4u;
      }
    }
    if (off < nbytes) {
      uint32_t vb = get_val(ci->getArgOperand(1));
      if (!vb) return false;
      while (off < nbytes) {
        if (!emit_mem_store_ptr(shift_ptr_bytes(dst, static_cast<uint32_t>(off)), i8_ty, vb)) {
          return false;
        }
        off += 1u;
      }
    }
    return spv.error.empty();
  }
  if (name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove.")) {
    if (ci->arg_size() < 3) return spv.fail("malformed llvm.memcpy");
    PtrInfo dst = resolve_ptr(ci->getArgOperand(0));
    PtrInfo src = resolve_ptr(ci->getArgOperand(1));
    if (dst.kind == PtrKind::Invalid || dst.kind == PtrKind::FuncConst ||
        src.kind == PtrKind::Invalid || src.kind == PtrKind::FuncConst) {
      return spv.fail("invalid llvm.memcpy pointer");
    }
    if (is_ptr_readonly(dst)) {
      return spv.fail("llvm.memcpy to readonly buffer");
    }
    auto *len_c = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2));
    uint64_t nbytes = 0;
    if (!len_c || !try_get_u64(len_c, nbytes) || nbytes > 1024u) {
      return spv.fail("llvm.memcpy requires constant size <= 1024");
    }
    llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
    llvm::Type *i8_ty = llvm::Type::getInt8Ty(mod.getContext());
    uint64_t off = 0;
    while (off + 4u <= nbytes) {
      uint32_t v = emit_mem_load_ptr(shift_ptr_bytes(src, static_cast<uint32_t>(off)), i32_ty);
      if (!v) return false;
      if (!emit_mem_store_ptr(shift_ptr_bytes(dst, static_cast<uint32_t>(off)), i32_ty, v)) {
        return false;
      }
      off += 4u;
    }
    while (off < nbytes) {
      uint32_t v = emit_mem_load_ptr(shift_ptr_bytes(src, static_cast<uint32_t>(off)), i8_ty);
      if (!v) return false;
      if (!emit_mem_store_ptr(shift_ptr_bytes(dst, static_cast<uint32_t>(off)), i8_ty, v)) {
        return false;
      }
      off += 1u;
    }
    return spv.error.empty();
  }

  if (name.starts_with("air.simdgroup_matrix_8x8_")) {
    return emit_simdgroup_matrix_call(ci, name);
  }

  /* Void Apple AIR atomic store: air.atomic.{global,local}.store.{i32,f32}. */
  if (name.starts_with("air.atomic.") && ci->getType()->isVoidTy()) {
    llvm::StringRef rest = name.drop_front(11);
    if (rest.starts_with("global.")) rest = rest.drop_front(7);
    else if (rest.starts_with("local.")) rest = rest.drop_front(6);
    if (!rest.starts_with("store.") || ci->arg_size() < 2) {
      return spv.fail("unsupported void air.atomic intrinsic: " + name.str());
    }
    llvm::Type *vty = ci->getArgOperand(1)->getType();
    if (!vty->isIntegerTy(32) && !vty->isFloatTy()) {
      return spv.fail("air.atomic.store currently supports i32 and f32");
    }
    PtrInfo ptr = resolve_ptr(ci->getArgOperand(0));
    if (ptr.is_dual() || (ptr.kind != PtrKind::Buffer && ptr.kind != PtrKind::Workgroup)) {
      return spv.fail("air.atomic.store requires single-root buffer or workgroup memory");
    }
    if (is_ptr_readonly(ptr)) {
      return spv.fail("air.atomic.store on readonly buffer binding");
    }
    uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
    if (!ep) return false;
    uint32_t val = get_val(ci->getArgOperand(1));
    if (!val) return false;
    if (vty->isFloatTy()) {
      uint32_t bits = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {spv.get_int(32), bits, val});
      val = bits;
    }
    if (ptr.kind != PtrKind::Workgroup) spv.uses_device_scope = true;
    uint32_t scope = spv.get_const_u32(
        ptr.kind == PtrKind::Workgroup ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                                       : static_cast<uint32_t>(spv::ScopeDevice));
    uint32_t sem = spv.get_const_u32(0u);
    spv.emit_op(cur_body, spv::OpAtomicStore, {ep, scope, sem, val});
    return spv.error.empty();
  }

  llvm::Type *rty = ci->getType();
  if (rty->isVoidTy()) {
    return spv.fail("unsupported void AIR/LLVM intrinsic call: " + name.str());
  }
  uint32_t spv_rty = (is_i64_index_only(ci) && rty->isIntegerTy(64))
                         ? spv.get_int(32)
                         : spv.map_llvm_type(rty);
  if (!spv_rty) return false;

  auto is_nonbool_int = [](llvm::Type *t) -> bool {
    return t->isIntOrIntVectorTy() && !t->getScalarType()->isIntegerTy(1);
  };
  auto vec_lanes = [](llvm::Type *t) -> uint32_t {
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) return vt->getNumElements();
    return 1u;
  };

  /* Helper to strip air.fast_ / air. / llvm. prefix cleanly. */
  auto match_math = [&](llvm::StringRef base) -> bool {
    return name == base || name.starts_with((base + ".").str());
  };
  llvm::StringRef stem = name;
  if (stem.starts_with("air.fast_")) stem = stem.drop_front(9);
  else if (stem.starts_with("air.")) stem = stem.drop_front(4);
  else if (stem.starts_with("llvm.")) stem = stem.drop_front(5);

  auto make_f32_llvm_ty = [&](llvm::Type *t) -> llvm::Type * {
    uint32_t lanes = vec_lanes(t);
    llvm::Type *f32_t = llvm::Type::getFloatTy(mod.getContext());
    return lanes > 1 ? static_cast<llvm::Type *>(llvm::FixedVectorType::get(f32_t, lanes)) : f32_t;
  };

  /* GLSL.std.450 math ops with strict operand/result type checking (software BF16 via f32). */
  auto unary_glsl = [&](uint32_t glsl_op, bool expect_fp) -> bool {
    if (ci->arg_size() < 1) return spv.fail("missing math arg");
    if (expect_fp ? !rty->isFPOrFPVectorTy() : !is_nonbool_int(rty)) {
      return spv.fail("math intrinsic result type mismatch");
    }
    if (ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("math intrinsic operand type mismatch");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    if (!a) return false;
    if (expect_fp && rty->getScalarType()->isBFloatTy()) {
      llvm::Type *f32_llvm = make_f32_llvm_ty(rty);
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      uint32_t af = emit_bf16_to_f32(a, rty);
      if (!f32_spv || !af) return false;
      uint32_t rf = emit_glsl_ext(f32_spv, glsl_op, {af});
      uint32_t rb = emit_f32_to_bf16(rf, f32_llvm);
      if (!rb) return false;
      val_map[ci] = rb;
      return spv.error.empty();
    }
    val_map[ci] = emit_glsl_ext(spv_rty, glsl_op, {a});
    return spv.error.empty();
  };
  auto binary_glsl = [&](uint32_t glsl_op, bool expect_fp) -> bool {
    if (ci->arg_size() < 2) return spv.fail("missing math args");
    if (expect_fp ? !rty->isFPOrFPVectorTy() : !is_nonbool_int(rty)) {
      return spv.fail("math intrinsic result type mismatch");
    }
    if (ci->getArgOperand(0)->getType() != rty || ci->getArgOperand(1)->getType() != rty) {
      return spv.fail("math intrinsic operand type mismatch");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    uint32_t b = get_val(ci->getArgOperand(1));
    if (!a || !b) return false;
    if (expect_fp && rty->getScalarType()->isBFloatTy()) {
      llvm::Type *f32_llvm = make_f32_llvm_ty(rty);
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      uint32_t af = emit_bf16_to_f32(a, rty);
      uint32_t bf = emit_bf16_to_f32(b, rty);
      if (!f32_spv || !af || !bf) return false;
      uint32_t rf = emit_glsl_ext(f32_spv, glsl_op, {af, bf});
      uint32_t rb = emit_f32_to_bf16(rf, f32_llvm);
      if (!rb) return false;
      val_map[ci] = rb;
      return spv.error.empty();
    }
    val_map[ci] = emit_glsl_ext(spv_rty, glsl_op, {a, b});
    return spv.error.empty();
  };
  auto ternary_glsl = [&](uint32_t glsl_op, bool expect_fp) -> bool {
    if (ci->arg_size() < 3) return spv.fail("missing math args");
    if (expect_fp ? !rty->isFPOrFPVectorTy() : !is_nonbool_int(rty)) {
      return spv.fail("math intrinsic result type mismatch");
    }
    if (ci->getArgOperand(0)->getType() != rty || ci->getArgOperand(1)->getType() != rty ||
        ci->getArgOperand(2)->getType() != rty) {
      return spv.fail("math intrinsic operand type mismatch");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    uint32_t b = get_val(ci->getArgOperand(1));
    uint32_t c = get_val(ci->getArgOperand(2));
    if (!a || !b || !c) return false;
    if (expect_fp && rty->getScalarType()->isBFloatTy()) {
      llvm::Type *f32_llvm = make_f32_llvm_ty(rty);
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      uint32_t af = emit_bf16_to_f32(a, rty);
      uint32_t bf = emit_bf16_to_f32(b, rty);
      uint32_t cf = emit_bf16_to_f32(c, rty);
      if (!f32_spv || !af || !bf || !cf) return false;
      uint32_t rf = emit_glsl_ext(f32_spv, glsl_op, {af, bf, cf});
      uint32_t rb = emit_f32_to_bf16(rf, f32_llvm);
      if (!rb) return false;
      val_map[ci] = rb;
      return spv.error.empty();
    }
    val_map[ci] = emit_glsl_ext(spv_rty, glsl_op, {a, b, c});
    return spv.error.empty();
  };

  if (stem == "fma" || stem.starts_with("fma.") || stem == "fmuladd" || stem.starts_with("fmuladd."))
    return ternary_glsl(GLSLstd450Fma, true);
  if (stem == "rsqrt" || stem.starts_with("rsqrt.")) return unary_glsl(GLSLstd450InverseSqrt, true);
  if (stem == "sqrt" || stem.starts_with("sqrt.")) return unary_glsl(GLSLstd450Sqrt, true);
  if (stem == "exp" || stem.starts_with("exp.")) return unary_glsl(GLSLstd450Exp, true);
  if (stem == "exp2" || stem.starts_with("exp2.")) return unary_glsl(GLSLstd450Exp2, true);
  if (stem == "log" || stem.starts_with("log.")) return unary_glsl(GLSLstd450Log, true);
  if (stem == "log2" || stem.starts_with("log2.")) return unary_glsl(GLSLstd450Log2, true);
  if (stem == "sin" || stem.starts_with("sin.")) return unary_glsl(GLSLstd450Sin, true);
  if (stem == "cos" || stem.starts_with("cos.")) return unary_glsl(GLSLstd450Cos, true);
  if (stem == "tan" || stem.starts_with("tan.")) return unary_glsl(GLSLstd450Tan, true);
  if (stem == "tanh" || stem.starts_with("tanh.")) return unary_glsl(GLSLstd450Tanh, true);
  if (stem == "asin" || stem.starts_with("asin.")) return unary_glsl(GLSLstd450Asin, true);
  if (stem == "acos" || stem.starts_with("acos.")) return unary_glsl(GLSLstd450Acos, true);
  if (stem == "atan" || stem.starts_with("atan.")) return unary_glsl(GLSLstd450Atan, true);
  if (stem == "atan2" || stem.starts_with("atan2.")) return binary_glsl(GLSLstd450Atan2, true);
  if (stem == "pow" || stem.starts_with("pow.") || stem == "powr" || stem.starts_with("powr."))
    return binary_glsl(GLSLstd450Pow, true);
  if (stem == "fabs" || stem.starts_with("fabs.")) return unary_glsl(GLSLstd450FAbs, true);
  if (stem == "abs" || stem.starts_with("abs.") || stem == "sabs" || stem.starts_with("sabs.")) {
    return rty->isFPOrFPVectorTy() ? unary_glsl(GLSLstd450FAbs, true)
                                   : unary_glsl(GLSLstd450SAbs, false);
  }
  if (stem == "floor" || stem.starts_with("floor.")) return unary_glsl(GLSLstd450Floor, true);
  if (stem == "ceil" || stem.starts_with("ceil.")) return unary_glsl(GLSLstd450Ceil, true);
  if (stem == "trunc" || stem.starts_with("trunc.")) return unary_glsl(GLSLstd450Trunc, true);
  if (stem == "rint" || stem.starts_with("rint.") || stem == "round" || stem.starts_with("round.") ||
      stem == "roundeven" || stem.starts_with("roundeven.")) {
    return unary_glsl(GLSLstd450RoundEven, true);
  }
  if (stem == "fract" || stem.starts_with("fract.")) return unary_glsl(GLSLstd450Fract, true);
  if (stem == "sign" || stem.starts_with("sign.")) return unary_glsl(GLSLstd450FSign, true);
  if (stem == "fmin" || stem.starts_with("fmin.") || stem == "minnum" || stem.starts_with("minnum.") ||
      stem == "minimum" || stem.starts_with("minimum.")) {
    return binary_glsl(GLSLstd450FMin, true);
  }
  if (stem == "fmax" || stem.starts_with("fmax.") || stem == "maxnum" || stem.starts_with("maxnum.") ||
      stem == "maximum" || stem.starts_with("maximum.")) {
    return binary_glsl(GLSLstd450FMax, true);
  }
  if (stem == "smin" || stem.starts_with("smin.") || stem == "min.s" || stem.starts_with("min.s.")) {
    return binary_glsl(GLSLstd450SMin, false);
  }
  if (stem == "umin" || stem.starts_with("umin.") || stem == "min.u" || stem.starts_with("min.u.")) {
    return binary_glsl(GLSLstd450UMin, false);
  }
  if (stem == "smax" || stem.starts_with("smax.") || stem == "max.s" || stem.starts_with("max.s.")) {
    return binary_glsl(GLSLstd450SMax, false);
  }
  if (stem == "umax" || stem.starts_with("umax.") || stem == "max.u" || stem.starts_with("max.u.")) {
    return binary_glsl(GLSLstd450UMax, false);
  }
  if (stem == "fclamp" || stem.starts_with("fclamp.") ||
      (stem.starts_with("clamp") && rty->isFPOrFPVectorTy())) {
    return ternary_glsl(GLSLstd450FClamp, true);
  }
  if (stem == "sclamp" || stem.starts_with("sclamp.") || stem == "clamp.s" || stem.starts_with("clamp.s.")) {
    return ternary_glsl(GLSLstd450SClamp, false);
  }
  if (stem == "uclamp" || stem.starts_with("uclamp.") || stem == "clamp.u" || stem.starts_with("clamp.u.")) {
    return ternary_glsl(GLSLstd450UClamp, false);
  }
  if (stem == "mix" || stem.starts_with("mix.") || stem == "fmix" || stem.starts_with("fmix.")) {
    return ternary_glsl(GLSLstd450FMix, true);
  }
  if (stem == "ldexp" || stem.starts_with("ldexp.")) {
    if (ci->arg_size() < 2) return spv.fail("missing ldexp args");
    if (!rty->isFPOrFPVectorTy() || ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("ldexp intrinsic operand type mismatch");
    }
    llvm::Value *exp_val = ci->getArgOperand(1);
    llvm::Type *exp_ty = exp_val->getType();
    if (!is_nonbool_int(exp_ty)) return spv.fail("ldexp exponent must be integer");
    uint32_t r_lanes = vec_lanes(rty);
    uint32_t exp_lanes = vec_lanes(exp_ty);
    if (exp_lanes != r_lanes && exp_lanes != 1u) {
      return spv.fail("ldexp exponent vector lane mismatch");
    }
    uint32_t x = get_val(ci->getArgOperand(0));
    uint32_t e = get_val(exp_val);
    if (!x || !e) return false;
    uint32_t exp_bits = exp_ty->getScalarSizeInBits();
    bool already_i32 = (exp_bits == 32u) ||
                       (exp_ty->isIntegerTy(64) && is_i64_index_only(exp_val));
    if (!already_i32) {
      uint32_t i32_ty = spv.get_int(32);
      uint32_t dst_ty = (exp_lanes > 1u) ? spv.get_vec(i32_ty, exp_lanes) : i32_ty;
      uint32_t conv = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSConvert, {dst_ty, conv, e});
      e = conv;
    }
    if (r_lanes > 1u && exp_lanes == 1u) {
      uint32_t vec_i32_ty = spv.get_vec(spv.get_int(32), r_lanes);
      uint32_t splat = spv.alloc_id();
      std::vector<uint32_t> ops = {vec_i32_ty, splat};
      for (uint32_t i = 0; i < r_lanes; i++) ops.push_back(e);
      spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, ops);
      e = splat;
    }
    if (rty->getScalarType()->isBFloatTy()) {
      llvm::Type *f32_llvm = make_f32_llvm_ty(rty);
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      uint32_t xf = emit_bf16_to_f32(x, rty);
      if (!f32_spv || !xf) return false;
      uint32_t rf = emit_glsl_ext(f32_spv, GLSLstd450Ldexp, {xf, e});
      uint32_t rb = emit_f32_to_bf16(rf, f32_llvm);
      if (!rb) return false;
      val_map[ci] = rb;
      return spv.error.empty();
    }
    val_map[ci] = emit_glsl_ext(spv_rty, GLSLstd450Ldexp, {x, e});
    return spv.error.empty();
  }

  if (stem == "dot" || stem.starts_with("dot.")) {
    if (ci->arg_size() < 2) return spv.fail("missing dot args");
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ci->getArgOperand(0)->getType());
    if (!rty->isFloatingPointTy() || !vt || ci->getArgOperand(1)->getType() != vt ||
        vt->getElementType() != rty) {
      return spv.fail("dot intrinsic requires matching floating-point vector operands");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    uint32_t b = get_val(ci->getArgOperand(1));
    if (!a || !b) return false;
    if (rty->isBFloatTy()) {
      uint32_t af = emit_bf16_to_f32(a, vt);
      uint32_t bf = emit_bf16_to_f32(b, vt);
      if (!af || !bf) return false;
      uint32_t f32 = spv.get_float(32);
      uint32_t df = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpDot, {f32, df, af, bf});
      uint32_t db = emit_f32_to_bf16(df, llvm::Type::getFloatTy(mod.getContext()));
      if (!db) return false;
      val_map[ci] = db;
      return spv.error.empty();
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpDot, {spv_rty, id, a, b});
    val_map[ci] = id;
    return spv.error.empty();
  }

  if (stem == "ctpop" || stem.starts_with("ctpop.")) {
    if (ci->arg_size() < 1) return spv.fail("missing ctpop arg");
    if (!is_nonbool_int(rty) || ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("ctpop requires matching integer operand and result");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    if (!a) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitCount, {spv_rty, id, a});
    val_map[ci] = id;
    return spv.error.empty();
  }
  if (stem == "bitreverse" || stem.starts_with("bitreverse.")) {
    if (ci->arg_size() < 1) return spv.fail("missing bitreverse arg");
    if (!is_nonbool_int(rty) || ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("bitreverse requires matching integer operand and result");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    if (!a) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitReverse, {spv_rty, id, a});
    val_map[ci] = id;
    return spv.error.empty();
  }
  if (stem == "usub.sat" || stem.starts_with("usub.sat.") ||
      stem == "uadd.sat" || stem.starts_with("uadd.sat.")) {
    if (ci->arg_size() < 2) return spv.fail("missing saturating arithmetic args");
    if (!is_nonbool_int(rty) || ci->getArgOperand(0)->getType() != rty ||
        ci->getArgOperand(1)->getType() != rty) {
      return spv.fail("saturating arithmetic requires matching integer operands");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    uint32_t b = get_val(ci->getArgOperand(1));
    if (!a || !b) return false;
    uint32_t lanes = vec_lanes(rty);
    uint32_t bw = rty->getScalarType()->getIntegerBitWidth();
    uint32_t bty = lanes > 1u ? spv.get_vec(spv.get_bool(), lanes) : spv.get_bool();
    uint32_t id = spv.alloc_id();
    if (stem.starts_with("usub.sat")) {
      uint32_t gt = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUGreaterThan, {bty, gt, a, b});
      uint32_t diff = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpISub, {spv_rty, diff, a, b});
      uint32_t zero = splat_const_int(bw, 0u, lanes);
      spv.emit_op(cur_body, spv::OpSelect, {spv_rty, id, gt, diff, zero});
    } else {
      uint32_t sum = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {spv_rty, sum, a, b});
      uint32_t ovf = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpULessThan, {bty, ovf, sum, a});
      uint32_t maxv = splat_const_int(bw, ~0ULL, lanes);
      spv.emit_op(cur_body, spv::OpSelect, {spv_rty, id, ovf, maxv, sum});
    }
    val_map[ci] = id;
    return spv.error.empty();
  }

  /* Apple AIR atomic intrinsics: air.atomic.{global,local}.{load,add,sub,min,max,and,or,xor,xchg,cmpxchg}.* */
  if (name.starts_with("air.atomic.")) {
    if (ci->arg_size() < 1) return spv.fail("missing air.atomic arguments");
    PtrInfo ptr = resolve_ptr(ci->getArgOperand(0));
    if (ptr.is_dual() || (ptr.kind != PtrKind::Buffer && ptr.kind != PtrKind::Workgroup)) {
      return spv.fail("air.atomic requires single-root buffer or workgroup memory");
    }
    llvm::StringRef rest = name.drop_front(11);
    if (rest.starts_with("global.")) rest = rest.drop_front(7);
    else if (rest.starts_with("local.")) rest = rest.drop_front(6);
    if (ptr.kind != PtrKind::Workgroup) spv.uses_device_scope = true;
    uint32_t scope = spv.get_const_u32(
        ptr.kind == PtrKind::Workgroup ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                                       : static_cast<uint32_t>(spv::ScopeDevice));
    uint32_t sem = spv.get_const_u32(0u);
    uint32_t u32 = spv.get_int(32);

    if (rest.starts_with("load.")) {
      if (!rty->isIntegerTy(32) && !rty->isFloatTy()) {
        return spv.fail("air.atomic.load currently supports i32 and f32");
      }
      uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
      if (!ep) return false;
      uint32_t raw = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAtomicLoad, {u32, raw, ep, scope, sem});
      if (rty->isFloatTy()) {
        uint32_t fv = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {spv.get_float(32), fv, raw});
        raw = fv;
      }
      val_map[ci] = raw;
      return spv.error.empty();
    }

    if (is_ptr_readonly(ptr)) {
      return spv.fail("air.atomic on readonly buffer binding");
    }
    if (rest.starts_with("cmpxchg.")) {
      if (ci->arg_size() < 3) return spv.fail("missing air.atomic.cmpxchg arguments");
      if (!rty->isIntegerTy(32) || !ci->getArgOperand(2)->getType()->isIntegerTy(32)) {
        return spv.fail("air.atomic.cmpxchg currently supports i32");
      }
      uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
      if (!ep) return false;
      PtrInfo exp_ptr = resolve_ptr(ci->getArgOperand(1));
      if (exp_ptr.kind == PtrKind::Invalid) return false;
      llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
      uint32_t expected = emit_mem_load_ptr(exp_ptr, i32_ty);
      uint32_t desired = get_val(ci->getArgOperand(2));
      if (!expected || !desired) return false;
      uint32_t old = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAtomicCompareExchange,
                  {u32, old, ep, scope, sem, sem, desired, expected});
      if (!emit_mem_store_ptr(exp_ptr, i32_ty, old)) return false;
      uint32_t eq = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIEqual, {spv.get_bool(), eq, old, expected});
      uint32_t res = spv.alloc_id();
      /* Apple AIR `air.atomic.*.cmpxchg.*` returns 0 on exchange success and non-zero on failure. */
      spv.emit_op(cur_body, spv::OpSelect,
                  {u32, res, eq, spv.get_const_u32(0u), spv.get_const_u32(1u)});
      val_map[ci] = res;
      return spv.error.empty();
    }

    if (ci->arg_size() < 2) return spv.fail("missing air.atomic arguments");
    if (rty->isFloatTy() && ci->getArgOperand(1)->getType()->isFloatTy()) {
      uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
      if (!ep) return false;
      uint32_t val_f = get_val(ci->getArgOperand(1));
      if (!val_f) return false;
      uint32_t f32 = spv.get_float(32);
      if (rest.starts_with("xchg.")) {
        uint32_t bits = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, bits, val_f});
        uint32_t old_bits = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpAtomicExchange, {u32, old_bits, ep, scope, sem, bits});
        uint32_t old_f = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {f32, old_f, old_bits});
        val_map[ci] = old_f;
        return spv.error.empty();
      }
      int fop = -1;
      if (rest.starts_with("add.")) fop = 0;
      else if (rest.starts_with("sub.")) fop = 1;
      else if (rest.starts_with("min.")) fop = 2;
      else if (rest.starts_with("max.")) fop = 3;
      else return spv.fail("unsupported float air.atomic intrinsic: " + name.str());

      uint32_t loop_hdr = spv.alloc_id();
      uint32_t loop_cont = spv.alloc_id();
      uint32_t loop_merge = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBranch, {loop_hdr});
      spv.emit_op(cur_body, spv::OpLabel, {loop_hdr});
      uint32_t cur_u = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAtomicLoad, {u32, cur_u, ep, scope, sem});
      uint32_t cur_f = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {f32, cur_f, cur_u});
      uint32_t next_f = 0;
      if (fop == 0) {
        next_f = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFAdd, {f32, next_f, cur_f, val_f});
      } else if (fop == 1) {
        next_f = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFSub, {f32, next_f, cur_f, val_f});
      } else if (fop == 2) {
        next_f = emit_glsl_ext(f32, GLSLstd450FMin, {cur_f, val_f});
      } else {
        next_f = emit_glsl_ext(f32, GLSLstd450FMax, {cur_f, val_f});
      }
      uint32_t next_u = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {u32, next_u, next_f});
      uint32_t old_u = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAtomicCompareExchange,
                  {u32, old_u, ep, scope, sem, sem, next_u, cur_u});
      uint32_t ok = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIEqual, {spv.get_bool(), ok, old_u, cur_u});
      spv.emit_op(cur_body, spv::OpLoopMerge, {loop_merge, loop_cont, 0u});
      spv.emit_op(cur_body, spv::OpBranchConditional, {ok, loop_merge, loop_cont});
      spv.emit_op(cur_body, spv::OpLabel, {loop_cont});
      spv.emit_op(cur_body, spv::OpBranch, {loop_hdr});
      spv.emit_op(cur_body, spv::OpLabel, {loop_merge});
      cur_exit_label = loop_merge;
      uint32_t old_f = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {f32, old_f, old_u});
      val_map[ci] = old_f;
      return spv.error.empty();
    }

    if (!rty->isIntegerTy(32) || !ci->getArgOperand(1)->getType()->isIntegerTy(32)) {
      return spv.fail("air.atomic currently supports i32 and f32");
    }
    spv::Op aop = spv::OpNop;
    if (rest.starts_with("add.")) aop = spv::OpAtomicIAdd;
    else if (rest.starts_with("sub.")) aop = spv::OpAtomicISub;
    else if (rest.starts_with("and.")) aop = spv::OpAtomicAnd;
    else if (rest.starts_with("or.")) aop = spv::OpAtomicOr;
    else if (rest.starts_with("xor.")) aop = spv::OpAtomicXor;
    else if (rest.starts_with("xchg.")) aop = spv::OpAtomicExchange;
    else if (rest.starts_with("min.s.")) aop = spv::OpAtomicSMin;
    else if (rest.starts_with("min.u.")) aop = spv::OpAtomicUMin;
    else if (rest.starts_with("max.s.")) aop = spv::OpAtomicSMax;
    else if (rest.starts_with("max.u.")) aop = spv::OpAtomicUMax;
    else return spv.fail("unsupported air.atomic intrinsic: " + name.str());
    uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
    if (!ep) return false;
    uint32_t val = get_val(ci->getArgOperand(1));
    if (!val) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, aop, {u32, id, ep, scope, sem, val});
    val_map[ci] = id;
    return spv.error.empty();
  }

  /* Subgroup (SIMD-group) intrinsics gated against hardware supportedOperations. */
  uint32_t max_wg_budget = spv.hw_caps.max_workgroup_memory
                               ? std::min(spv.hw_caps.max_workgroup_memory, kMaxWorkgroupBytes)
                               : kMaxWorkgroupBytes;
  auto make_i32_llvm_ty = [&](llvm::Type *orig_ty) -> llvm::Type * {
    llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(orig_ty)) {
      return llvm::FixedVectorType::get(i32_ty, vt->getNumElements());
    }
    return i32_ty;
  };
  auto emit_select_like = [&](uint32_t val_spv_ty, llvm::Type *val_llvm_ty, uint32_t cond_b,
                              uint32_t t_val, uint32_t f_val) -> uint32_t {
    uint32_t cond = cond_b;
    uint32_t lanes = vec_lanes(val_llvm_ty);
    if (lanes > 1u) {
      uint32_t bvec = spv.get_vec(spv.get_bool(), lanes);
      cond = spv.alloc_id();
      std::vector<uint32_t> args = {bvec, cond};
      for (uint32_t i = 0; i < lanes; i++) args.push_back(cond_b);
      spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
    }
    uint32_t res = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {val_spv_ty, res, cond, t_val, f_val});
    return res;
  };
  auto emit_sg_ballot_u32 = [&](uint32_t pred) -> uint32_t {
    uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_BALLOT;
    if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
      spv.fail("subgroup ballot capability unsupported by GPU");
      return 0;
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    spv.caps.insert(spv::CapabilityGroupNonUniformBallot);
    uint32_t u32 = spv.get_int(32);
    uint32_t bty = spv.get_bool();
    uint32_t uvec4 = spv.get_vec(u32, 4);
    uint32_t bvec = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpGroupNonUniformBallot,
                {uvec4, bvec, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)), pred});
    if (spv.hw_caps.subgroup_size == 16u) {
      /* Pair adjacent 16-lane halves into a 32-lane virtual SIMD-group mask via 256B WG scratch. */
      uint32_t b0 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, b0, bvec, 0u});
      uint32_t half_mask = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, half_mask, b0, spv.get_const_u32(0xFFFFu)});

      uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
      if (!lvar) return 0;
      uint32_t raw_lid = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, raw_lid, lvar});
      uint32_t hw_sg = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, hw_sg, raw_lid, spv.get_const_u32(4u)});
      uint32_t sg_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, sg_idx, hw_sg, spv.get_const_u32(63u)});

      uint32_t wg_xy = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {u32, wg_xy, spv.spec_lx, spv.spec_ly});
      uint32_t wg_tot = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {u32, wg_tot, wg_xy, spv.spec_lz});
      uint32_t plus15 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, plus15, wg_tot, spv.get_const_u32(15u)});
      uint32_t hw_nsg = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, hw_nsg, plus15, spv.get_const_u32(4u)});

      uint32_t ptr_ty = 0;
      uint32_t scratch_var = spv.get_sg32_scratch_u32(wg_bytes_used, max_wg_budget, &ptr_ty);
      if (!scratch_var) return 0;

      uint32_t st_ptr = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, st_ptr, scratch_var, sg_idx});
      spv.emit_op(cur_body, spv::OpAtomicStore,
                  {st_ptr, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                   spv.get_const_u32(0u), half_mask});
      uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
                     static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
      spv.emit_op(cur_body, spv::OpControlBarrier,
                  {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                   spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                   spv.get_const_u32(sem)});

      uint32_t even_sg = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, even_sg, hw_sg, spv.get_const_u32(~1u)});
      uint32_t odd_sg = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, odd_sg, even_sg, spv.get_const_u32(1u)});
      uint32_t even_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, even_idx, even_sg, spv.get_const_u32(63u)});
      uint32_t odd_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, odd_idx, odd_sg, spv.get_const_u32(63u)});
      uint32_t has_odd = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpULessThan, {bty, has_odd, odd_sg, hw_nsg});
      uint32_t safe_odd_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, safe_odd_idx, has_odd, odd_idx, even_idx});

      uint32_t lo_ptr = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, lo_ptr, scratch_var, even_idx});
      uint32_t lo16 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, lo16, lo_ptr});

      uint32_t hi_ptr = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, hi_ptr, scratch_var, safe_odd_idx});
      uint32_t raw_hi16 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, raw_hi16, hi_ptr});
      uint32_t hi16 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, hi16, has_odd, raw_hi16, spv.get_const_u32(0u)});
      uint32_t hi_sh = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, hi_sh, hi16, spv.get_const_u32(16u)});
      uint32_t mask32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, mask32, lo16, hi_sh});

      spv.emit_op(cur_body, spv::OpControlBarrier,
                  {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                   spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                   spv.get_const_u32(sem)});
      return mask32;
    }
    if (spv.hw_caps.subgroup_size > 32u) {
      /* Extract the 32-bit ballot word belonging to this lane's virtual 32-lane SIMD-group. */
      uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
      if (!svar) return 0;
      uint32_t hw_lane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
      uint32_t widx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, widx, hw_lane, spv.get_const_u32(5u)});
      uint32_t w0 = spv.alloc_id(), w1 = spv.alloc_id(), w2 = spv.alloc_id(), w3 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, w0, bvec, 0u});
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, w1, bvec, 1u});
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, w2, bvec, 2u});
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, w3, bvec, 3u});
      uint32_t bit0 = spv.alloc_id(), bit1 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, bit0, widx, spv.get_const_u32(1u)});
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, bit1, widx, spv.get_const_u32(2u)});
      uint32_t c0 = spv.alloc_id(), c1 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpINotEqual, {bty, c0, bit0, spv.get_const_u32(0u)});
      spv.emit_op(cur_body, spv::OpINotEqual, {bty, c1, bit1, spv.get_const_u32(0u)});
      uint32_t w01 = spv.alloc_id(), w23 = spv.alloc_id(), mask32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, w01, c0, w1, w0});
      spv.emit_op(cur_body, spv::OpSelect, {u32, w23, c0, w3, w2});
      spv.emit_op(cur_body, spv::OpSelect, {u32, mask32, c1, w23, w01});
      return mask32;
    }
    uint32_t lo = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, lo, bvec, 0u});
    return lo;
  };
  auto emit_combine_op = [&](uint32_t work_spv_ty, bool work_is_fp, spv::Op fp_op, spv::Op int_op,
                             uint32_t lhs, uint32_t rhs) -> uint32_t {
    if (work_is_fp) {
      if (fp_op == spv::OpGroupNonUniformFAdd) {
        uint32_t r = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFAdd, {work_spv_ty, r, lhs, rhs});
        return r;
      }
      if (fp_op == spv::OpGroupNonUniformFMul) {
        uint32_t r = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFMul, {work_spv_ty, r, lhs, rhs});
        return r;
      }
      if (fp_op == spv::OpGroupNonUniformFMax) {
        return emit_glsl_ext(work_spv_ty, GLSLstd450FMax, {lhs, rhs});
      }
      return emit_glsl_ext(work_spv_ty, GLSLstd450FMin, {lhs, rhs});
    }
    if (int_op == spv::OpGroupNonUniformIAdd) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {work_spv_ty, r, lhs, rhs});
      return r;
    }
    if (int_op == spv::OpGroupNonUniformIMul) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {work_spv_ty, r, lhs, rhs});
      return r;
    }
    if (int_op == spv::OpGroupNonUniformBitwiseAnd) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {work_spv_ty, r, lhs, rhs});
      return r;
    }
    if (int_op == spv::OpGroupNonUniformBitwiseOr) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {work_spv_ty, r, lhs, rhs});
      return r;
    }
    if (int_op == spv::OpGroupNonUniformBitwiseXor) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseXor, {work_spv_ty, r, lhs, rhs});
      return r;
    }
    if (int_op == spv::OpGroupNonUniformSMax) {
      return emit_glsl_ext(work_spv_ty, GLSLstd450SMax, {lhs, rhs});
    }
    if (int_op == spv::OpGroupNonUniformUMax) {
      return emit_glsl_ext(work_spv_ty, GLSLstd450UMax, {lhs, rhs});
    }
    if (int_op == spv::OpGroupNonUniformSMin) {
      return emit_glsl_ext(work_spv_ty, GLSLstd450SMin, {lhs, rhs});
    }
    return emit_glsl_ext(work_spv_ty, GLSLstd450UMin, {lhs, rhs});
  };
  auto emit_scan_identity = [&](uint32_t work_spv_ty, llvm::Type *work_llvm_ty,
                                bool is_mul) -> uint32_t {
    llvm::Type *sc = work_llvm_ty->getScalarType();
    uint32_t c_sc = 0;
    if (sc->isFloatTy()) {
      c_sc = spv.get_const_f32(is_mul ? 1.0f : 0.0f);
    } else if (sc->isHalfTy()) {
      c_sc = spv.get_const_fp_bits(16u, is_mul ? kF16OneBits : 0u);
    } else if (sc->isIntegerTy()) {
      c_sc = spv.get_const_int(sc->getIntegerBitWidth(), is_mul ? 1u : 0u);
    } else {
      return 0;
    }
    uint32_t lanes = vec_lanes(work_llvm_ty);
    if (lanes == 1u) return c_sc;
    uint32_t vec_id = spv.alloc_id();
    std::vector<uint32_t> args = {work_spv_ty, vec_id};
    for (uint32_t i = 0; i < lanes; i++) args.push_back(c_sc);
    spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
    return vec_id;
  };
  auto emit_sg_widen = [&](uint32_t val, llvm::Type *orig_ty, bool for_arith, bool signed_int,
                           bool force_32, uint32_t &out_spv_ty,
                           llvm::Type *&out_llvm_ty) -> uint32_t {
    llvm::Type *sc = orig_ty->getScalarType();
    bool ext_needed = force_32 || !spv.hw_caps.has_subgroup_extended_types;
    if (sc->isBFloatTy()) {
      if (for_arith) {
        out_llvm_ty = make_f32_llvm_ty(orig_ty);
        out_spv_ty = spv.map_llvm_type(out_llvm_ty);
        return (out_spv_ty ? emit_bf16_to_f32(val, orig_ty) : 0u);
      }
      if (ext_needed) {
        out_llvm_ty = make_i32_llvm_ty(orig_ty);
        out_spv_ty = spv.map_llvm_type(out_llvm_ty);
        if (!out_spv_ty) return 0u;
        uint32_t w = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUConvert, {out_spv_ty, w, val});
        return w;
      }
    } else if (sc->isHalfTy() && ext_needed) {
      out_llvm_ty = make_f32_llvm_ty(orig_ty);
      out_spv_ty = spv.map_llvm_type(out_llvm_ty);
      if (!out_spv_ty) return 0u;
      uint32_t w = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {out_spv_ty, w, val});
      return w;
    } else if ((sc->isIntegerTy(8) || sc->isIntegerTy(16)) && ext_needed) {
      out_llvm_ty = make_i32_llvm_ty(orig_ty);
      out_spv_ty = spv.map_llvm_type(out_llvm_ty);
      if (!out_spv_ty) return 0u;
      uint32_t w = spv.alloc_id();
      spv.emit_op(cur_body, signed_int ? spv::OpSConvert : spv::OpUConvert, {out_spv_ty, w, val});
      return w;
    }
    out_llvm_ty = orig_ty;
    out_spv_ty = spv.map_llvm_type(orig_ty);
    return val;
  };
  auto emit_sg_narrow = [&](uint32_t val, llvm::Type *orig_ty, llvm::Type *work_llvm_ty,
                            bool for_arith, uint32_t orig_spv_ty) -> uint32_t {
    if (orig_ty == work_llvm_ty) return val;
    llvm::Type *sc = orig_ty->getScalarType();
    if (sc->isBFloatTy()) {
      if (for_arith) return emit_f32_to_bf16(val, work_llvm_ty);
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {orig_spv_ty, r, val});
      return r;
    }
    if (sc->isHalfTy()) {
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {orig_spv_ty, r, val});
      return r;
    }
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {orig_spv_ty, r, val});
    return r;
  };
  auto emit_subgroup_arith = [&](spv::Op fp_op, spv::Op int_op, spv::GroupOperation gop) -> bool {
    if (ci->arg_size() < 1) return spv.fail("missing subgroup arith arg");
    if ((!rty->isFPOrFPVectorTy() && !is_nonbool_int(rty)) ||
        ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("subgroup arithmetic operand type mismatch");
    }
    bool work_is_fp = rty->isFPOrFPVectorTy();
    if (work_is_fp && fp_op == spv::OpNop) {
      return spv.fail("bitwise subgroup op requires integer operand");
    }
    uint32_t a = get_val(ci->getArgOperand(0));
    if (!a) return false;

    if (spv.hw_caps.subgroup_size == 16u &&
        !(rty->isFloatTy() || rty->isIntegerTy(32) || rty->isHalfTy() || rty->isBFloatTy() ||
          rty->isIntegerTy(16) || rty->isIntegerTy(8))) {
      return spv.fail("unsupported type for 32-lane simdgroup arithmetic emulation on 16-lane GPU");
    }
    if (!spv.hw_caps.has_subgroup_extended_types && rty->getScalarType()->isIntegerTy(64)) {
      return spv.fail("64-bit subgroup arithmetic requires shaderSubgroupExtendedTypes");
    }

    bool signed_widen = (int_op == spv::OpGroupNonUniformSMax || int_op == spv::OpGroupNonUniformSMin);
    bool force_32 = (spv.hw_caps.subgroup_size == 16u);
    uint32_t work_spv_ty = 0;
    llvm::Type *work_llvm_ty = nullptr;
    uint32_t work_a =
        emit_sg_widen(a, rty, true, signed_widen, force_32, work_spv_ty, work_llvm_ty);
    if (!work_a || !work_spv_ty) return false;

    uint32_t id = 0;
    if (spv.hw_caps.subgroup_size > 32u) {
      bool can_clustered = (gop == spv::GroupOperationReduce) &&
                           ((spv.hw_caps.subgroup_ops &
                             (AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_ARITHMETIC |
                              AIR2SPV_SUBGROUP_CLUSTERED)) ==
                            (AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_ARITHMETIC |
                             AIR2SPV_SUBGROUP_CLUSTERED));
      if (can_clustered) {
        spv.caps.insert(spv::CapabilityGroupNonUniform);
        spv.caps.insert(spv::CapabilityGroupNonUniformArithmetic);
        spv.caps.insert(spv::CapabilityGroupNonUniformClustered);
        id = spv.alloc_id();
        spv.emit_op(cur_body, work_is_fp ? fp_op : int_op,
                    {work_spv_ty, id,
                     spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)),
                     static_cast<uint32_t>(spv::GroupOperationClusteredReduce), work_a,
                     spv.get_const_u32(32u)});
      } else {
        /* Universal 5-step Hillis-Steele shuffle tree isolated to each 32-lane virtual SIMD-group. */
        uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_SHUFFLE;
        if (gop == spv::GroupOperationReduce) req_ops |= AIR2SPV_SUBGROUP_BALLOT;
        if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
          return spv.fail("subgroup shuffle/ballot capability unsupported by GPU");
        }
        spv.caps.insert(spv::CapabilityGroupNonUniform);
        spv.caps.insert(spv::CapabilityGroupNonUniformShuffle);
        uint32_t u32 = spv.get_int(32);
        uint32_t bty = spv.get_bool();
        uint32_t sg_scope = spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup));
        uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
        if (!svar) return false;
        uint32_t hw_lane = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
        uint32_t base = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, hw_lane, spv.get_const_u32(~31u)});
        uint32_t v_lane = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, v_lane, hw_lane, spv.get_const_u32(31u)});

        uint32_t acc = work_a;
        for (uint32_t stride = 1u; stride < 32u; stride <<= 1u) {
          uint32_t c_str = spv.get_const_u32(stride);
          uint32_t has_src = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpUGreaterThanEqual, {bty, has_src, v_lane, c_str});
          uint32_t diff = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpISub, {u32, diff, v_lane, c_str});
          uint32_t src_v = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect, {u32, src_v, has_src, diff, v_lane});
          uint32_t target = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, target, base, src_v});
          uint32_t other = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpGroupNonUniformShuffle,
                      {work_spv_ty, other, sg_scope, acc, target});
          uint32_t comb = emit_combine_op(work_spv_ty, work_is_fp, fp_op, int_op, other, acc);
          acc = emit_select_like(work_spv_ty, work_llvm_ty, has_src, comb, acc);
        }

        if (gop == spv::GroupOperationInclusiveScan) {
          id = acc;
        } else if (gop == spv::GroupOperationExclusiveScan) {
          uint32_t is_zero = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpIEqual, {bty, is_zero, v_lane, spv.get_const_u32(0u)});
          uint32_t prev_raw = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpISub, {u32, prev_raw, v_lane, spv.get_const_u32(1u)});
          uint32_t prev_v = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect, {u32, prev_v, is_zero, v_lane, prev_raw});
          uint32_t prev_t = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, prev_t, base, prev_v});
          uint32_t shifted = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpGroupNonUniformShuffle,
                      {work_spv_ty, shifted, sg_scope, acc, prev_t});
          bool is_mul = (fp_op == spv::OpGroupNonUniformFMul || int_op == spv::OpGroupNonUniformIMul);
          uint32_t ident = emit_scan_identity(work_spv_ty, work_llvm_ty, is_mul);
          if (!ident) return spv.fail("unsupported scan identity type");
          id = emit_select_like(work_spv_ty, work_llvm_ty, is_zero, ident, shifted);
        } else {
          uint32_t active_mask = emit_sg_ballot_u32(spv.get_const_bool(true));
          if (!active_mask) return false;
          uint32_t last_v = emit_glsl_ext(u32, GLSLstd450FindUMsb, {active_mask});
          uint32_t last_t = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, last_t, base, last_v});
          id = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpGroupNonUniformShuffle,
                      {work_spv_ty, id, sg_scope, acc, last_t});
        }
      }
    } else {
      uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_ARITHMETIC;
      if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
        return spv.fail("subgroup arithmetic capability unsupported by GPU");
      }
      spv.caps.insert(spv::CapabilityGroupNonUniform);
      spv.caps.insert(spv::CapabilityGroupNonUniformArithmetic);
      id = spv.alloc_id();
      spv.emit_op(cur_body, work_is_fp ? fp_op : int_op,
                  {work_spv_ty, id,
                   spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)),
                   static_cast<uint32_t>(gop), work_a});

      if (spv.hw_caps.subgroup_size == 16u) {
        /* Pair adjacent 16-lane halves via 256B workgroup u32 scratch (atomic store avoids races). */
        uint32_t u32 = spv.get_int(32);
        uint32_t bty = spv.get_bool();
        uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
        if (!lvar) return false;
        uint32_t raw_lid = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, raw_lid, lvar});
        uint32_t hw_sg = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical,
                    {u32, hw_sg, raw_lid, spv.get_const_u32(4u)});
        uint32_t sg_idx = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, sg_idx, hw_sg, spv.get_const_u32(63u)});

        uint32_t wg_xy = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, wg_xy, spv.spec_lx, spv.spec_ly});
        uint32_t wg_tot = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, wg_tot, wg_xy, spv.spec_lz});
        uint32_t plus15 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIAdd, {u32, plus15, wg_tot, spv.get_const_u32(15u)});
        uint32_t hw_nsg = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical,
                    {u32, hw_nsg, plus15, spv.get_const_u32(4u)});

        uint32_t ptr_ty = 0;
        uint32_t scratch_var = spv.get_sg32_scratch_u32(wg_bytes_used, max_wg_budget, &ptr_ty);
        if (!scratch_var) return false;

        uint32_t pub_val = id;
        if (gop != spv::GroupOperationReduce) {
          pub_val = spv.alloc_id();
          spv.emit_op(cur_body, work_is_fp ? fp_op : int_op,
                      {work_spv_ty, pub_val,
                       spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)),
                       static_cast<uint32_t>(spv::GroupOperationReduce), work_a});
        }
        uint32_t pub_u32 = pub_val;
        if (work_is_fp) {
          pub_u32 = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitcast, {u32, pub_u32, pub_val});
        }
        uint32_t st_ptr = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, st_ptr, scratch_var, sg_idx});
        spv.emit_op(cur_body, spv::OpAtomicStore,
                    {st_ptr, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                     spv.get_const_u32(0u), pub_u32});
        uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
                       static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
        spv.emit_op(cur_body, spv::OpControlBarrier,
                    {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                     spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                     spv.get_const_u32(sem)});

        if (gop == spv::GroupOperationReduce) {
          uint32_t partner = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseXor, {u32, partner, hw_sg, spv.get_const_u32(1u)});
          uint32_t has_partner = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpULessThan, {bty, has_partner, partner, hw_nsg});
          uint32_t partner_idx = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseAnd,
                      {u32, partner_idx, partner, spv.get_const_u32(63u)});
          uint32_t safe_partner = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect,
                      {u32, safe_partner, has_partner, partner_idx, sg_idx});
          uint32_t ld_ptr = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, ld_ptr, scratch_var, safe_partner});
          uint32_t pval_u32 = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLoad, {u32, pval_u32, ld_ptr});
          uint32_t pval = pval_u32;
          if (work_is_fp) {
            pval = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpBitcast, {work_spv_ty, pval, pval_u32});
          }
          uint32_t comb = emit_combine_op(work_spv_ty, work_is_fp, fp_op, int_op, id, pval);
          uint32_t res = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect, {work_spv_ty, res, has_partner, comb, id});
          id = res;
        } else {
          /* 32-lane ExclusiveScan / InclusiveScan: odd half combines even half's 16-lane total. */
          uint32_t even_idx = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseAnd,
                      {u32, even_idx, sg_idx, spv.get_const_u32(~1u & 63u)});
          uint32_t odd_bit = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, odd_bit, sg_idx, spv.get_const_u32(1u)});
          uint32_t is_odd = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpINotEqual, {bty, is_odd, odd_bit, spv.get_const_u32(0u)});
          uint32_t ld_ptr = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, ld_ptr, scratch_var, even_idx});
          uint32_t eval_u32 = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLoad, {u32, eval_u32, ld_ptr});
          uint32_t eval = eval_u32;
          if (work_is_fp) {
            eval = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpBitcast, {work_spv_ty, eval, eval_u32});
          }
          uint32_t shifted = emit_combine_op(work_spv_ty, work_is_fp, fp_op, int_op, eval, id);
          uint32_t res = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect, {work_spv_ty, res, is_odd, shifted, id});
          id = res;
        }
        spv.emit_op(cur_body, spv::OpControlBarrier,
                    {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                     spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                     spv.get_const_u32(sem)});
      }
    }

    id = emit_sg_narrow(id, rty, work_llvm_ty, true, spv_rty);
    if (!id) return false;
    val_map[ci] = id;
    return spv.error.empty();
  };
  if (match_math("air.simd_sum"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFAdd, spv::OpGroupNonUniformIAdd,
                               spv::GroupOperationReduce);
  if (match_math("air.simd_product"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFMul, spv::OpGroupNonUniformIMul,
                               spv::GroupOperationReduce);
  if (match_math("air.simd_prefix_exclusive_sum"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFAdd, spv::OpGroupNonUniformIAdd,
                               spv::GroupOperationExclusiveScan);
  if (match_math("air.simd_prefix_inclusive_sum"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFAdd, spv::OpGroupNonUniformIAdd,
                               spv::GroupOperationInclusiveScan);
  if (match_math("air.simd_prefix_exclusive_product"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFMul, spv::OpGroupNonUniformIMul,
                               spv::GroupOperationExclusiveScan);
  if (match_math("air.simd_prefix_inclusive_product"))
    return emit_subgroup_arith(spv::OpGroupNonUniformFMul, spv::OpGroupNonUniformIMul,
                               spv::GroupOperationInclusiveScan);
  if (match_math("air.simd_max")) {
    bool is_u = name.contains(".u.");
    return emit_subgroup_arith(spv::OpGroupNonUniformFMax,
                               is_u ? spv::OpGroupNonUniformUMax : spv::OpGroupNonUniformSMax,
                               spv::GroupOperationReduce);
  }
  if (match_math("air.simd_min")) {
    bool is_u = name.contains(".u.");
    return emit_subgroup_arith(spv::OpGroupNonUniformFMin,
                               is_u ? spv::OpGroupNonUniformUMin : spv::OpGroupNonUniformSMin,
                               spv::GroupOperationReduce);
  }
  if (match_math("air.simd_and"))
    return emit_subgroup_arith(spv::OpNop, spv::OpGroupNonUniformBitwiseAnd,
                               spv::GroupOperationReduce);
  if (match_math("air.simd_or"))
    return emit_subgroup_arith(spv::OpNop, spv::OpGroupNonUniformBitwiseOr,
                               spv::GroupOperationReduce);
  if (match_math("air.simd_xor"))
    return emit_subgroup_arith(spv::OpNop, spv::OpGroupNonUniformBitwiseXor,
                               spv::GroupOperationReduce);
  if (match_math("air.simd_any") || match_math("air.simd_all")) {
    if (ci->arg_size() < 1) return spv.fail("missing subgroup vote arg");
    if (!rty->isIntegerTy(1) || !ci->getArgOperand(0)->getType()->isIntegerTy(1)) {
      return spv.fail("subgroup vote requires bool operand and result");
    }
    uint32_t pred = get_val(ci->getArgOperand(0));
    if (!pred) return false;
    bool is_all = match_math("air.simd_all");
    uint32_t bty = spv.get_bool();
    if (spv.hw_caps.subgroup_size == 32u) {
      uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_VOTE;
      if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
        return spv.fail("subgroup vote capability unsupported by GPU");
      }
      spv.caps.insert(spv::CapabilityGroupNonUniform);
      spv.caps.insert(spv::CapabilityGroupNonUniformVote);
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, is_all ? spv::OpGroupNonUniformAll : spv::OpGroupNonUniformAny,
                  {bty, id, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)), pred});
      val_map[ci] = id;
      return spv.error.empty();
    }
    uint32_t ballot_pred = pred;
    if (is_all) {
      ballot_pred = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLogicalNot, {bty, ballot_pred, pred});
    }
    uint32_t mask32 = emit_sg_ballot_u32(ballot_pred);
    if (!mask32) return false;
    uint32_t res = spv.alloc_id();
    spv.emit_op(cur_body, is_all ? spv::OpIEqual : spv::OpINotEqual,
                {bty, res, mask32, spv.get_const_u32(0u)});
    val_map[ci] = res;
    return spv.error.empty();
  }
  auto emit_sg32_shuffle_emu = [&](uint32_t val, uint32_t arg, int mode) -> bool {
    /* mode: 0=down, 1=up, 2=xor, 3=index/broadcast */
    if (!(rty->isFloatTy() || rty->isIntegerTy(32) || rty->isHalfTy() || rty->isBFloatTy() ||
          rty->isIntegerTy(16) || rty->isIntegerTy(8))) {
      return spv.fail("unsupported type for 32-lane simdgroup shuffle emulation on 16-lane GPU");
    }
    bool is_fp = rty->isFloatTy() || rty->isHalfTy();
    uint32_t u32 = spv.get_int(32);
    uint32_t f32 = spv.get_float(32);
    uint32_t bty = spv.get_bool();
    uint32_t work_ty = is_fp ? f32 : u32;
    uint32_t work_val = val;
    if (rty->isHalfTy()) {
      work_val = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {f32, work_val, val});
    } else if (rty->isBFloatTy() || rty->isIntegerTy(16) || rty->isIntegerTy(8)) {
      work_val = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u32, work_val, val});
    }

    uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
    if (!lvar) return false;
    uint32_t raw_lid = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, raw_lid, lvar});
    uint32_t lid = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, lid, raw_lid, spv.get_const_u32(1023u)});
    uint32_t lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, lane, lid, spv.get_const_u32(31u)});
    uint32_t base = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, lid, spv.get_const_u32(~31u & 1023u)});

    uint32_t ptr_ty = 0;
    uint32_t scratch = spv.get_sg32_shuf_scratch(is_fp, wg_bytes_used, max_wg_budget, &ptr_ty);
    if (!scratch) return false;
    uint32_t st_ptr = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, st_ptr, scratch, lid});
    spv.emit_op(cur_body, spv::OpStore, {st_ptr, work_val});
    uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
                   static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(sem)});

    uint32_t target_idx = lid;
    if (mode == 0) {
      uint32_t arg_ok = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpULessThan, {bty, arg_ok, arg, spv.get_const_u32(32u)});
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, tlane, lane, arg});
      uint32_t tlane_ok = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpULessThan, {bty, tlane_ok, tlane, spv.get_const_u32(32u)});
      uint32_t ok = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLogicalAnd, {bty, ok, arg_ok, tlane_ok});
      uint32_t cand = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, cand, base, tlane});
      target_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, target_idx, ok, cand, lid});
    } else if (mode == 1) {
      uint32_t ok = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUGreaterThanEqual, {bty, ok, lane, arg});
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpISub, {u32, tlane, lane, arg});
      uint32_t cand = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, cand, base, tlane});
      target_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, target_idx, ok, cand, lid});
    } else if (mode == 2) {
      uint32_t x = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseXor, {u32, x, lane, arg});
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tlane, x, spv.get_const_u32(31u)});
      target_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, target_idx, base, tlane});
    } else {
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tlane, arg, spv.get_const_u32(31u)});
      target_idx = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, target_idx, base, tlane});
    }
    /* Clamp against actual workgroup size so non-multiple-of-32 groups never read uninitialized slots. */
    uint32_t wg_xy = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpIMul, {u32, wg_xy, spv.spec_lx, spv.spec_ly});
    uint32_t wg_tot = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpIMul, {u32, wg_tot, wg_xy, spv.spec_lz});
    uint32_t in_wg = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpULessThan, {bty, in_wg, target_idx, wg_tot});
    uint32_t safe_idx = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {u32, safe_idx, in_wg, target_idx, lid});

    uint32_t ld_ptr = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, ld_ptr, scratch, safe_idx});
    uint32_t res = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {work_ty, res, ld_ptr});
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(sem)});
    if (rty->isHalfTy()) {
      uint32_t h = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {spv_rty, h, res});
      res = h;
    } else if (rty->isBFloatTy() || rty->isIntegerTy(16) || rty->isIntegerTy(8)) {
      uint32_t u16v = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {spv_rty, u16v, res});
      res = u16v;
    }
    val_map[ci] = res;
    return spv.error.empty();
  };
  auto emit_sg_shuffle_op = [&](spv::Op op, uint32_t val, uint32_t op_arg) -> bool {
    uint32_t sg_scope = spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup));
    if (!spv.hw_caps.has_subgroup_extended_types && rty->isIntegerTy(64)) {
      /* Split scalar i64 into two u32 halves when shaderSubgroupExtendedTypes is absent. */
      uint32_t u32 = spv.get_int(32);
      uint32_t lo = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u32, lo, val});
      uint32_t hi_sh = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftRightLogical,
                  {spv_rty, hi_sh, val, spv.get_const_u32(32u)});
      uint32_t hi = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u32, hi, hi_sh});
      uint32_t lo_r = spv.alloc_id(), hi_r = spv.alloc_id();
      spv.emit_op(cur_body, op, {u32, lo_r, sg_scope, lo, op_arg});
      spv.emit_op(cur_body, op, {u32, hi_r, sg_scope, hi, op_arg});
      uint32_t lo64 = spv.alloc_id(), hi64 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {spv_rty, lo64, lo_r});
      spv.emit_op(cur_body, spv::OpUConvert, {spv_rty, hi64, hi_r});
      uint32_t hi64_sh = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftLeftLogical,
                  {spv_rty, hi64_sh, hi64, spv.get_const_u32(32u)});
      uint32_t res = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {spv_rty, res, lo64, hi64_sh});
      val_map[ci] = res;
      return spv.error.empty();
    }
    if (!spv.hw_caps.has_subgroup_extended_types && rty->getScalarType()->isIntegerTy(64)) {
      return spv.fail("vector i64 subgroup shuffle requires shaderSubgroupExtendedTypes");
    }
    uint32_t work_spv_ty = 0;
    llvm::Type *work_llvm_ty = nullptr;
    uint32_t work_val = emit_sg_widen(val, rty, false, false, false, work_spv_ty, work_llvm_ty);
    if (!work_val || !work_spv_ty) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {work_spv_ty, id, sg_scope, work_val, op_arg});
    id = emit_sg_narrow(id, rty, work_llvm_ty, false, spv_rty);
    if (!id) return false;
    val_map[ci] = id;
    return spv.error.empty();
  };
  if (match_math("air.simd_shuffle_down") || match_math("air.simd_shuffle_up") ||
      match_math("air.simd_shuffle_xor") || match_math("air.simd_shuffle")) {
    if (ci->arg_size() < 2) return spv.fail("missing subgroup shuffle args");
    if ((!rty->isFPOrFPVectorTy() && !rty->isIntOrIntVectorTy()) ||
        ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("subgroup shuffle operand type mismatch");
    }
    uint32_t val = get_val(ci->getArgOperand(0));
    uint32_t delta = get_index_u32(ci->getArgOperand(1));
    if (!val || !delta) return false;
    if (spv.hw_caps.subgroup_size == 16u) {
      int mode = 3;
      if (match_math("air.simd_shuffle_down")) mode = 0;
      else if (match_math("air.simd_shuffle_up")) mode = 1;
      else if (match_math("air.simd_shuffle_xor")) mode = 2;
      return emit_sg32_shuffle_emu(val, delta, mode);
    }
    if (spv.hw_caps.subgroup_size > 32u) {
      /* Isolate shuffles to the active lane's 32-lane virtual SIMD-group [base, base + 31]. */
      uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_SHUFFLE;
      if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
        return spv.fail("subgroup shuffle capability unsupported by GPU");
      }
      spv.caps.insert(spv::CapabilityGroupNonUniform);
      spv.caps.insert(spv::CapabilityGroupNonUniformShuffle);
      uint32_t u32 = spv.get_int(32);
      uint32_t bty = spv.get_bool();
      if (match_math("air.simd_shuffle_xor")) {
        uint32_t m = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, m, delta, spv.get_const_u32(31u)});
        return emit_sg_shuffle_op(spv::OpGroupNonUniformShuffleXor, val, m);
      }
      uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
      if (!svar) return false;
      uint32_t hw_lane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
      uint32_t base = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, hw_lane, spv.get_const_u32(~31u)});
      uint32_t v_lane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, v_lane, hw_lane, spv.get_const_u32(31u)});
      uint32_t target_v = v_lane;
      if (match_math("air.simd_shuffle_down")) {
        uint32_t d_ok = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpULessThan, {bty, d_ok, delta, spv.get_const_u32(32u)});
        uint32_t sum = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIAdd, {u32, sum, v_lane, delta});
        uint32_t s_ok = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpULessThan, {bty, s_ok, sum, spv.get_const_u32(32u)});
        uint32_t ok = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLogicalAnd, {bty, ok, d_ok, s_ok});
        target_v = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpSelect, {u32, target_v, ok, sum, v_lane});
      } else if (match_math("air.simd_shuffle_up")) {
        uint32_t ok = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUGreaterThanEqual, {bty, ok, v_lane, delta});
        uint32_t diff = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpISub, {u32, diff, v_lane, delta});
        target_v = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpSelect, {u32, target_v, ok, diff, v_lane});
      } else {
        target_v = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, target_v, delta, spv.get_const_u32(31u)});
      }
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, tlane, base, target_v});
      return emit_sg_shuffle_op(spv::OpGroupNonUniformShuffle, val, tlane);
    }
    bool is_rel = match_math("air.simd_shuffle_down") || match_math("air.simd_shuffle_up");
    uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC |
                       (is_rel ? AIR2SPV_SUBGROUP_SHUFFLE_RELATIVE : AIR2SPV_SUBGROUP_SHUFFLE);
    if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
      return spv.fail("subgroup shuffle capability unsupported by GPU");
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    spv.caps.insert(is_rel ? spv::CapabilityGroupNonUniformShuffleRelative
                           : spv::CapabilityGroupNonUniformShuffle);
    spv::Op op = spv::OpGroupNonUniformShuffle;
    if (match_math("air.simd_shuffle_down")) op = spv::OpGroupNonUniformShuffleDown;
    else if (match_math("air.simd_shuffle_up")) op = spv::OpGroupNonUniformShuffleUp;
    else if (match_math("air.simd_shuffle_xor")) op = spv::OpGroupNonUniformShuffleXor;
    return emit_sg_shuffle_op(op, val, delta);
  }
  if (match_math("air.simd_ballot")) {
    if (ci->arg_size() < 1) return spv.fail("missing simd_ballot arg");
    uint32_t pred = get_val(ci->getArgOperand(0));
    if (!pred) return false;
    uint32_t mask32 = emit_sg_ballot_u32(pred);
    if (!mask32) return false;
    uint32_t u32 = spv.get_int(32);
    if (rty->isIntegerTy(64) && spv_rty != u32) {
      uint32_t mask64 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {spv_rty, mask64, mask32});
      val_map[ci] = mask64;
    } else {
      val_map[ci] = mask32;
    }
    return spv.error.empty();
  }
  if (match_math("air.quad_shuffle_xor") || match_math("air.quad_shuffle") ||
      match_math("air.quad_broadcast") || match_math("air.quad_shuffle_down") ||
      match_math("air.quad_shuffle_up")) {
    if (ci->arg_size() < 2) return spv.fail("missing quad shuffle args");
    if ((!rty->isFPOrFPVectorTy() && !rty->isIntOrIntVectorTy()) ||
        ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("quad shuffle operand type mismatch");
    }
    uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_SHUFFLE;
    if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
      return spv.fail("quad shuffle capability unsupported by GPU");
    }
    uint32_t val = get_val(ci->getArgOperand(0));
    uint32_t arg = get_index_u32(ci->getArgOperand(1));
    if (!val || !arg) return false;
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    spv.caps.insert(spv::CapabilityGroupNonUniformShuffle);
    uint32_t u32 = spv.get_int(32);
    if (match_math("air.quad_shuffle_xor")) {
      uint32_t m = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, m, arg, spv.get_const_u32(3u)});
      return emit_sg_shuffle_op(spv::OpGroupNonUniformShuffleXor, val, m);
    }
    uint32_t lane_var = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
    if (!lane_var) return false;
    uint32_t lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, lane, lane_var});
    uint32_t qbase = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, qbase, lane, spv.get_const_u32(~3u)});
    uint32_t qlane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, qlane, lane, spv.get_const_u32(3u)});
    uint32_t tql = 0;
    if (match_math("air.quad_shuffle_down")) {
      uint32_t s = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIAdd, {u32, s, qlane, arg});
      tql = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tql, s, spv.get_const_u32(3u)});
    } else if (match_math("air.quad_shuffle_up")) {
      uint32_t s = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpISub, {u32, s, qlane, arg});
      tql = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tql, s, spv.get_const_u32(3u)});
    } else {
      tql = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tql, arg, spv.get_const_u32(3u)});
    }
    uint32_t tlane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, tlane, qbase, tql});
    return emit_sg_shuffle_op(spv::OpGroupNonUniformShuffle, val, tlane);
  }
  if (match_math("air.simd_broadcast")) {
    if (ci->arg_size() < 2) return spv.fail("missing subgroup broadcast args");
    if ((!rty->isFPOrFPVectorTy() && !rty->isIntOrIntVectorTy()) ||
        ci->getArgOperand(0)->getType() != rty) {
      return spv.fail("subgroup broadcast operand type mismatch");
    }
    uint32_t val = get_val(ci->getArgOperand(0));
    uint32_t lane = get_index_u32(ci->getArgOperand(1));
    if (!val || !lane) return false;
    if (spv.hw_caps.subgroup_size == 16u) {
      return emit_sg32_shuffle_emu(val, lane, 3);
    }
    if (spv.hw_caps.subgroup_size > 32u) {
      /* Per-virtual-32-lane broadcast: target lane differs across virtual groups, so use Shuffle. */
      uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_SHUFFLE;
      if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
        return spv.fail("subgroup shuffle capability unsupported by GPU");
      }
      spv.caps.insert(spv::CapabilityGroupNonUniform);
      spv.caps.insert(spv::CapabilityGroupNonUniformShuffle);
      uint32_t u32 = spv.get_int(32);
      uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
      if (!svar) return false;
      uint32_t hw_lane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
      uint32_t base = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, hw_lane, spv.get_const_u32(~31u)});
      uint32_t l32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, l32, lane, spv.get_const_u32(31u)});
      uint32_t tlane = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, tlane, base, l32});
      return emit_sg_shuffle_op(spv::OpGroupNonUniformShuffle, val, tlane);
    }
    uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_BALLOT;
    if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
      return spv.fail("subgroup broadcast capability unsupported by GPU");
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    spv.caps.insert(spv::CapabilityGroupNonUniformBallot);
    return emit_sg_shuffle_op(spv::OpGroupNonUniformBroadcast, val, lane);
  }

  /* Apple AIR type conversion intrinsics: air.convert.* */
  if (name.starts_with("air.convert.")) {
    if (ci->arg_size() < 1) return spv.fail("missing air.convert arg");
    llvm::Value *src_v = ci->getArgOperand(0);
    llvm::Type *sty = src_v->getType();
    bool src_is_bool = sty->getScalarType()->isIntegerTy(1);
    bool dst_is_bool = rty->getScalarType()->isIntegerTy(1);
    bool src_ok = sty->isFPOrFPVectorTy() || is_nonbool_int(sty) || src_is_bool;
    bool dst_ok = rty->isFPOrFPVectorTy() || is_nonbool_int(rty) || dst_is_bool;
    if (!src_ok || !dst_ok || vec_lanes(sty) != vec_lanes(rty)) {
      return spv.fail("unsupported air.convert operand or result type");
    }
    uint32_t src_id = get_val(src_v);
    if (!src_id) return false;
    if (sty == rty) {
      val_map[ci] = src_id;
      return true;
    }
    if (dst_is_bool) {
      uint32_t lanes = vec_lanes(sty);
      llvm::Type *s_scalar = sty->getScalarType();
      if (sty->isFPOrFPVectorTy()) {
        uint32_t cmp_src = src_id;
        uint32_t c_zero = 0;
        if (s_scalar->isBFloatTy()) {
          cmp_src = emit_bf16_to_f32(src_id, sty);
          if (!cmp_src) return false;
          c_zero = spv.get_const_f32(0.0f);
        } else if (s_scalar->isHalfTy()) {
          c_zero = spv.get_const_fp_bits(16, 0u);
        } else if (s_scalar->isFloatTy()) {
          c_zero = spv.get_const_f32(0.0f);
        } else {
          return spv.fail("unsupported air.convert float-to-bool source type");
        }
        if (!c_zero) return false;
        if (lanes > 1u) {
          uint32_t fty = s_scalar->isHalfTy() ? spv.get_float(16) : spv.get_float(32);
          uint32_t vty = spv.get_vec(fty, lanes);
          uint32_t vz = spv.alloc_id();
          std::vector<uint32_t> z_ops = {vty, vz};
          for (uint32_t l = 0; l < lanes; l++) z_ops.push_back(c_zero);
          spv.emit_op_vec(spv.types_consts_vars, spv::OpConstantComposite, z_ops);
          c_zero = vz;
        }
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFUnordNotEqual, {spv_rty, id, cmp_src, c_zero});
        val_map[ci] = id;
        return spv.error.empty();
      }
      uint32_t bw = s_scalar->getIntegerBitWidth();
      uint32_t c_zero = splat_const_int(bw, 0u, lanes);
      if (!c_zero) return false;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpINotEqual, {spv_rty, id, src_id, c_zero});
      val_map[ci] = id;
      return spv.error.empty();
    }
    if (src_is_bool) {
      bool is_signed = name.contains(".s.");
      llvm::Type *r_scalar = rty->getScalarType();
      uint32_t c_zero = 0, c_one = 0;
      if (r_scalar->isFloatTy()) {
        c_zero = spv.get_const_f32(0.0f);
        c_one = spv.get_const_f32(is_signed ? -1.0f : 1.0f);
      } else if (r_scalar->isHalfTy()) {
        c_zero = spv.get_const_fp_bits(16, 0u);
        c_one = spv.get_const_fp_bits(16, is_signed ? kF16NegOneBits : kF16OneBits);
      } else if (r_scalar->isBFloatTy()) {
        c_zero = spv.get_const_int(16, 0u);
        c_one = spv.get_const_int(16, is_signed ? kBf16NegOneBits : kBf16OneBits);
      } else if (auto *it = llvm::dyn_cast<llvm::IntegerType>(r_scalar)) {
        uint32_t bw = it->getBitWidth();
        c_zero = spv.get_const_int(bw, 0);
        c_one = spv.get_const_int(bw, is_signed ? ~0ULL : 1ULL);
      } else {
        return spv.fail("unsupported air.convert bool destination type");
      }
      if (!c_zero || !c_one) return false;
      uint32_t lanes = vec_lanes(rty);
      if (lanes > 1) {
        std::vector<uint32_t> z_ops = {spv_rty, 0};
        std::vector<uint32_t> o_ops = {spv_rty, 0};
        uint32_t vz = spv.alloc_id();
        uint32_t vo = spv.alloc_id();
        z_ops[1] = vz;
        o_ops[1] = vo;
        for (uint32_t l = 0; l < lanes; l++) {
          z_ops.push_back(c_zero);
          o_ops.push_back(c_one);
        }
        spv.emit_op_vec(spv.types_consts_vars, spv::OpConstantComposite, z_ops);
        spv.emit_op_vec(spv.types_consts_vars, spv::OpConstantComposite, o_ops);
        c_zero = vz;
        c_one = vo;
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {spv_rty, id, src_id, c_one, c_zero});
      val_map[ci] = id;
      return spv.error.empty();
    }
    bool src_is_bf16 = sty->getScalarType()->isBFloatTy();
    bool dst_is_bf16 = rty->getScalarType()->isBFloatTy();
    if (src_is_bf16 || dst_is_bf16) {
      uint32_t lanes = vec_lanes(rty);
      llvm::Type *f32_llvm = lanes > 1 ? static_cast<llvm::Type *>(
                                             llvm::FixedVectorType::get(llvm::Type::getFloatTy(mod.getContext()), lanes))
                                       : static_cast<llvm::Type *>(llvm::Type::getFloatTy(mod.getContext()));
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      if (!f32_spv) return false;
      uint32_t cur = src_id;
      if (src_is_bf16) {
        cur = emit_bf16_to_f32(cur, sty);
        if (!cur) return false;
        if (rty->getScalarType()->isFloatTy()) {
          val_map[ci] = cur;
          return spv.error.empty();
        }
        uint32_t id = spv.alloc_id();
        spv::Op op = rty->isFPOrFPVectorTy() ? spv::OpFConvert
                                             : (name.contains(".s.") ? spv::OpConvertFToS : spv::OpConvertFToU);
        spv.emit_op(cur_body, op, {spv_rty, id, cur});
        val_map[ci] = id;
        return spv.error.empty();
      }
      if (!sty->getScalarType()->isFloatTy()) {
        uint32_t tmp = spv.alloc_id();
        spv::Op op = sty->isFPOrFPVectorTy() ? spv::OpFConvert
                                             : (name.contains(".s.") ? spv::OpConvertSToF : spv::OpConvertUToF);
        spv.emit_op(cur_body, op, {f32_spv, tmp, cur});
        cur = tmp;
      }
      uint32_t bf = emit_f32_to_bf16(cur, f32_llvm);
      if (!bf) return false;
      val_map[ci] = bf;
      return spv.error.empty();
    }
    uint32_t id = spv.alloc_id();
    spv::Op op = spv::OpNop;
    if (sty->isFPOrFPVectorTy() && rty->isFPOrFPVectorTy()) {
      op = spv::OpFConvert;
    } else if (sty->isFPOrFPVectorTy() && is_nonbool_int(rty)) {
      op = name.contains(".s.") ? spv::OpConvertFToS : spv::OpConvertFToU;
    } else if (is_nonbool_int(sty) && rty->isFPOrFPVectorTy()) {
      op = name.contains(".s.") ? spv::OpConvertSToF : spv::OpConvertUToF;
    } else {
      op = name.contains(".s.") ? spv::OpSConvert : spv::OpUConvert;
    }
    spv.emit_op(cur_body, op, {spv_rty, id, src_id});
    val_map[ci] = id;
    return spv.error.empty();
  }

  return spv.fail("unsupported AIR/LLVM intrinsic call: " + name.str());
}

} // namespace air2spv_detail
