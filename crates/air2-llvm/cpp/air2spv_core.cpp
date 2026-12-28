/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

bool is_gv_used_in_fn(const llvm::GlobalVariable &gv, const llvm::Function &fn) {
  llvm::SmallPtrSet<const llvm::User *, 16> seen;
  llvm::SmallVector<const llvm::User *, 16> work;
  for (const llvm::User *u : gv.users()) work.push_back(u);
  while (!work.empty()) {
    const llvm::User *u = work.pop_back_val();
    if (!u || !seen.insert(u).second) continue;
    if (auto *inst = llvm::dyn_cast<llvm::Instruction>(u)) {
      if (inst->getFunction() == &fn) return true;
      continue;
    }
    if (llvm::isa<llvm::Constant>(u)) {
      for (const llvm::User *cu : u->users()) work.push_back(cu);
    }
  }
  return false;
}

bool serialize_const_to_bytes(const llvm::DataLayout &dl,
                              const llvm::Constant *c,
                              std::vector<uint8_t> &buf,
                              size_t offset,
                              int depth) {
  if (!c || depth > 16) return false;
  llvm::Type *ty = c->getType();
  uint64_t sz = 0;
  if (!try_type_alloc_bytes(dl, ty, sz) || offset > buf.size() || sz > buf.size() - offset) {
    return false;
  }
  if (llvm::isa<llvm::ConstantAggregateZero>(c) || llvm::isa<llvm::UndefValue>(c) ||
      llvm::isa<llvm::PoisonValue>(c)) {
    return true;
  }
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(c)) {
    uint64_t v = 0;
    if (!try_get_u64(ci, v)) return false;
    uint32_t nb = std::max(1u, (ci->getBitWidth() + 7u) / 8u);
    if (nb > sz) return false;
    for (uint32_t b = 0; b < nb; b++) {
      buf[offset + b] = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
    }
    return true;
  }
  if (auto *cf = llvm::dyn_cast<llvm::ConstantFP>(c)) {
    llvm::APInt bits = cf->getValueAPF().bitcastToAPInt();
    uint32_t nb = bits.getBitWidth() / 8u;
    if (nb == 0 || nb > 8u || nb > sz) return false;
    uint64_t v = bits.getZExtValue();
    for (uint32_t b = 0; b < nb; b++) {
      buf[offset + b] = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
    }
    return true;
  }
  if (auto *cds = llvm::dyn_cast<llvm::ConstantDataSequential>(c)) {
    llvm::StringRef raw = cds->getRawDataValues();
    if (raw.size() <= sz && raw.size() == static_cast<size_t>(cds->getNumElements()) *
                                              cds->getElementByteSize()) {
      std::memcpy(buf.data() + offset, raw.data(), raw.size());
      return true;
    }
    uint64_t esz = cds->getElementByteSize();
    for (unsigned i = 0; i < cds->getNumElements(); i++) {
      if (!serialize_const_to_bytes(dl, cds->getElementAsConstant(i), buf,
                                    offset + static_cast<size_t>(i) * static_cast<size_t>(esz),
                                    depth + 1)) {
        return false;
      }
    }
    return true;
  }
  if (auto *ca = llvm::dyn_cast<llvm::ConstantArray>(c)) {
    uint64_t esz = 0;
    if (!try_type_alloc_bytes(dl, ca->getType()->getElementType(), esz)) return false;
    for (unsigned i = 0; i < ca->getNumOperands(); i++) {
      if (!serialize_const_to_bytes(dl, ca->getOperand(i), buf,
                                    offset + static_cast<size_t>(i) * static_cast<size_t>(esz),
                                    depth + 1)) {
        return false;
      }
    }
    return true;
  }
  if (auto *cv = llvm::dyn_cast<llvm::ConstantVector>(c)) {
    uint64_t esz = 0;
    if (!try_type_alloc_bytes(dl, cv->getType()->getElementType(), esz)) return false;
    for (unsigned i = 0; i < cv->getNumOperands(); i++) {
      if (!serialize_const_to_bytes(dl, cv->getOperand(i), buf,
                                    offset + static_cast<size_t>(i) * static_cast<size_t>(esz),
                                    depth + 1)) {
        return false;
      }
    }
    return true;
  }
  if (auto *cs = llvm::dyn_cast<llvm::ConstantStruct>(c)) {
    auto *st = cs->getType();
    if (st->isOpaque() || st->getNumElements() > kMaxStructMembers) return false;
    const llvm::StructLayout *sl = dl.getStructLayout(st);
    for (unsigned i = 0; i < st->getNumElements(); i++) {
      uint64_t foff = sl->getElementOffset(i);
      if (!serialize_const_to_bytes(dl, cs->getOperand(i), buf,
                                    offset + static_cast<size_t>(foff), depth + 1)) {
        return false;
      }
    }
    return true;
  }
  return false;
}


bool SpvEmitter::fail(const std::string &msg) {
  if (error.empty()) error = msg;
  return false;
}

uint32_t SpvEmitter::alloc_id() { return next_id++; }

bool SpvEmitter::check_op_budget(const std::vector<uint32_t> &out, size_t nargs) {
  if (!error.empty()) return false;
  if (nargs >= kSpvMaxWordArgs) {
    fail("SPIR-V instruction exceeds 16-bit word count limit");
    return false;
  }
  size_t wc = 1u + nargs;
  if (wc > kMaxSpirvWords || total_emitted_words > kMaxSpirvWords - wc ||
      out.size() > kMaxSpirvWords - wc) {
    fail("SPIR-V output exceeds word budget");
    return false;
  }
  total_emitted_words += wc;
  return true;
}

void SpvEmitter::emit_op(std::vector<uint32_t> &out, spv::Op op, std::initializer_list<uint32_t> args) {
  if (!check_op_budget(out, args.size())) return;
  uint32_t wc = static_cast<uint32_t>(1u + args.size());
  out.push_back((wc << 16) | static_cast<uint32_t>(op));
  for (uint32_t a : args) out.push_back(a);
}

void SpvEmitter::emit_op_vec(std::vector<uint32_t> &out, spv::Op op, const std::vector<uint32_t> &args) {
  if (!check_op_budget(out, args.size())) return;
  uint32_t wc = static_cast<uint32_t>(1u + args.size());
  out.push_back((wc << 16) | static_cast<uint32_t>(op));
  out.insert(out.end(), args.begin(), args.end());
}

void SpvEmitter::append_string(std::vector<uint32_t> &out, const char *s) {
  size_t len = std::strlen(s) + 1u;
  size_t words = (len + 3u) / 4u;
  for (size_t w = 0; w < words; w++) {
    uint32_t v = 0;
    for (size_t b = 0; b < 4; b++) {
      size_t idx = w * 4u + b;
      if (idx < len) v |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8u);
    }
    out.push_back(v);
  }
}

void SpvEmitter::emit_name(uint32_t target, const char *name) {
  std::vector<uint32_t> args = {target};
  append_string(args, name);
  emit_op_vec(debug_names, spv::OpName, args);
}

void SpvEmitter::decorate(uint32_t target, spv::Decoration dec, std::initializer_list<uint32_t> lits) {
  size_t nargs = 2u + lits.size();
  if (!check_op_budget(annotations, nargs)) return;
  annotations.push_back((static_cast<uint32_t>(1u + nargs) << 16) |
                        static_cast<uint32_t>(spv::OpDecorate));
  annotations.push_back(target);
  annotations.push_back(static_cast<uint32_t>(dec));
  for (uint32_t x : lits) annotations.push_back(x);
}

void SpvEmitter::member_decorate(uint32_t struct_ty,
                     uint32_t member,
                     spv::Decoration dec,
                     std::initializer_list<uint32_t> lits) {
  size_t nargs = 3u + lits.size();
  if (!check_op_budget(annotations, nargs)) return;
  annotations.push_back((static_cast<uint32_t>(1u + nargs) << 16) |
                        static_cast<uint32_t>(spv::OpMemberDecorate));
  annotations.push_back(struct_ty);
  annotations.push_back(member);
  annotations.push_back(static_cast<uint32_t>(dec));
  for (uint32_t x : lits) annotations.push_back(x);
}

uint32_t SpvEmitter::get_void() {
  if (!ty_void) {
    ty_void = alloc_id();
    emit_op(types_consts_vars, spv::OpTypeVoid, {ty_void});
  }
  return ty_void;
}

uint32_t SpvEmitter::get_bool() {
  if (!ty_bool) {
    ty_bool = alloc_id();
    emit_op(types_consts_vars, spv::OpTypeBool, {ty_bool});
  }
  return ty_bool;
}

uint32_t SpvEmitter::get_fn_void() {
  if (!ty_fn_void) {
    uint32_t v = get_void();
    ty_fn_void = alloc_id();
    emit_op(types_consts_vars, spv::OpTypeFunction, {ty_fn_void, v});
  }
  return ty_fn_void;
}

uint32_t SpvEmitter::get_int(uint32_t bits) {
  auto it = ty_int.find(bits);
  if (it != ty_int.end()) return it->second;
  if (bits == 8) {
    if (!hw_caps.has_int8) {
      fail("shader requires Int8 capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityInt8);
  } else if (bits == 16) {
    if (!hw_caps.has_int16) {
      fail("shader requires Int16 capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityInt16);
  } else if (bits == 64) {
    if (!hw_caps.has_int64) {
      fail("shader requires Int64 capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityInt64);
  } else if (bits != 32) {
    fail("unsupported integer bit width in AIR");
    return 0;
  }
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeInt, {id, bits, 0u});
  ty_int[bits] = id;
  return id;
}

uint32_t SpvEmitter::get_float(uint32_t bits) {
  auto it = ty_float.find(bits);
  if (it != ty_float.end()) return it->second;
  if (bits == 16) {
    if (!hw_caps.has_float16) {
      fail("shader requires Float16 capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityFloat16);
  } else if (bits != 32) {
    fail("unsupported floating-point bit width in AIR");
    return 0;
  }
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeFloat, {id, bits});
  ty_float[bits] = id;
  return id;
}

uint32_t SpvEmitter::get_vec(uint32_t elem_ty, uint32_t count) {
  if (!elem_ty) return 0;
  auto key = std::make_pair(elem_ty, count);
  auto it = ty_vec.find(key);
  if (it != ty_vec.end()) return it->second;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeVector, {id, elem_ty, count});
  ty_vec[key] = id;
  return id;
}

uint32_t SpvEmitter::get_coop_matrix_type(uint32_t elem_bits, uint32_t use) {
  uint32_t comp_ty = get_float(elem_bits);
  if (!comp_ty) return 0;
  auto key = std::make_tuple(comp_ty, 8u, 8u, use);
  auto it = ty_coop_mat.find(key);
  if (it != ty_coop_mat.end()) return it->second;
  uses_coop_matrix = true;
  extensions.insert("SPV_KHR_cooperative_matrix");
  caps.insert(spv::CapabilityCooperativeMatrixKHR);
  caps.insert(spv::CapabilityVulkanMemoryModel);
  uint32_t scope_c = get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup));
  uint32_t rows_c = get_const_u32(8u);
  uint32_t cols_c = get_const_u32(8u);
  uint32_t use_c = get_const_u32(use);
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeCooperativeMatrixKHR,
          {id, comp_ty, scope_c, rows_c, cols_c, use_c});
  ty_coop_mat[key] = id;
  return id;
}

uint32_t SpvEmitter::get_ptr(spv::StorageClass sc, uint32_t pointee) {
  if (!pointee) return 0;
  auto key = std::make_pair(static_cast<uint32_t>(sc), pointee);
  auto it = ty_ptr.find(key);
  if (it != ty_ptr.end()) return it->second;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypePointer, {id, static_cast<uint32_t>(sc), pointee});
  ty_ptr[key] = id;
  return id;
}

uint32_t SpvEmitter::get_const_u32(uint32_t v) { return get_const_int(32, v); }

uint32_t SpvEmitter::get_const_int(uint32_t bits, uint64_t val) {
  uint32_t ty = get_int(bits);
  if (!ty) return 0;
  uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
  val &= mask;
  auto key = std::make_pair(bits, val);
  auto it = const_int.find(key);
  if (it != const_int.end()) return it->second;
  uint32_t id = alloc_id();
  if (bits <= 32) {
    emit_op(types_consts_vars, spv::OpConstant, {ty, id, static_cast<uint32_t>(val)});
  } else {
    emit_op(types_consts_vars, spv::OpConstant,
            {ty, id, static_cast<uint32_t>(val & UINT32_MAX),
             static_cast<uint32_t>(val >> 32)});
  }
  const_int[key] = id;
  return id;
}

uint32_t SpvEmitter::get_const_bool(bool v) {
  if (v) {
    if (!const_true) {
      uint32_t ty = get_bool();
      const_true = alloc_id();
      emit_op(types_consts_vars, spv::OpConstantTrue, {ty, const_true});
    }
    return const_true;
  } else {
    if (!const_false) {
      uint32_t ty = get_bool();
      const_false = alloc_id();
      emit_op(types_consts_vars, spv::OpConstantFalse, {ty, const_false});
    }
    return const_false;
  }
}

uint32_t SpvEmitter::get_const_fp_bits(uint32_t bits, uint64_t raw_bits) {
  uint64_t mask = (bits == 16) ? static_cast<uint64_t>(UINT16_MAX)
                               : static_cast<uint64_t>(UINT32_MAX);
  raw_bits &= mask;
  auto key = std::make_pair(bits, raw_bits);
  auto it = const_fp.find(key);
  if (it != const_fp.end()) return it->second;
  uint32_t ty = get_float(bits);
  if (!ty) return 0;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpConstant, {ty, id, static_cast<uint32_t>(raw_bits)});
  const_fp[key] = id;
  return id;
}

uint32_t SpvEmitter::get_const_f32(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return get_const_fp_bits(32, u);
}

uint32_t SpvEmitter::get_array(uint32_t elem_ty, uint32_t count) {
  if (!elem_ty) return 0;
  auto key = std::make_pair(elem_ty, count);
  auto it = ty_arr.find(key);
  if (it != ty_arr.end()) return it->second;
  uint32_t len_c = get_const_u32(count);
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeArray, {id, elem_ty, len_c});
  ty_arr[key] = id;
  return id;
}

uint32_t SpvEmitter::get_runtime_array(uint32_t elem_ty, uint32_t stride) {
  if (!elem_ty) return 0;
  auto it = ty_rt_arr.find(elem_ty);
  if (it != ty_rt_arr.end()) return it->second;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeRuntimeArray, {id, elem_ty});
  decorate(id, spv::DecorationArrayStride, {stride});
  ty_rt_arr[elem_ty] = id;
  return id;
}

uint32_t SpvEmitter::get_elem_spv_type(ElemKind k) {
  switch (k) {
  case ElemKind::U8: return get_int(8);
  case ElemKind::U16: return get_int(16);
  case ElemKind::F16: return get_float(16);
  case ElemKind::U32: return get_int(32);
  case ElemKind::F32: return get_float(32);
  }
  return get_int(32);
}

uint32_t SpvEmitter::get_undef(uint32_t ty) {
  if (!ty) return 0;
  auto it = undef_map.find(ty);
  if (it != undef_map.end()) return it->second;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpUndef, {ty, id});
  undef_map[ty] = id;
  return id;
}

uint32_t SpvEmitter::get_null(uint32_t ty) {
  if (!ty) return 0;
  auto it = null_map.find(ty);
  if (it != null_map.end()) return it->second;
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpConstantNull, {ty, id});
  null_map[ty] = id;
  return id;
}

uint32_t SpvEmitter::map_llvm_type(llvm::Type *ty, int depth) {
  if (!ty || depth > 16) {
    fail("type nesting too deep or null");
    return 0;
  }
  if (auto mit = ty_memo.find(ty); mit != ty_memo.end()) return mit->second;
  uint32_t result = 0;
  if (ty->isVoidTy()) result = get_void();
  else if (ty->isIntegerTy(1)) result = get_bool();
  else if (ty->isIntegerTy()) result = get_int(ty->getIntegerBitWidth());
  else if (ty->isBFloatTy()) result = get_int(16);
  else if (ty->isHalfTy()) result = get_float(16);
  else if (ty->isFloatTy()) result = get_float(32);
  else if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    uint32_t n = vt->getNumElements();
    if (n < 2 || n > 4) {
      fail("unsupported vector width (only 2/3/4 supported)");
      return 0;
    }
    result = get_vec(map_llvm_type(vt->getElementType(), depth + 1), n);
  } else if (auto *at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
    uint64_t n = at->getNumElements();
    if (n == 0 || n > kMaxAggArrayElems) {
      fail("unsupported aggregate array size");
      return 0;
    }
    result = get_array(map_llvm_type(at->getElementType(), depth + 1), static_cast<uint32_t>(n));
  } else if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
    if (st->isOpaque()) {
      fail("opaque struct type not supported in AIR");
      return 0;
    }
    if (st->getNumElements() > kMaxStructMembers) {
      fail("struct member count exceeds limit");
      return 0;
    }
    std::vector<uint32_t> members;
    members.reserve(st->getNumElements());
    for (unsigned i = 0; i < st->getNumElements(); i++) {
      uint32_t m = map_llvm_type(st->getElementType(i), depth + 1);
      if (!m) return 0;
      members.push_back(m);
    }
    auto it = ty_struct.find(members);
    if (it != ty_struct.end()) {
      result = it->second;
    } else {
      uint32_t id = alloc_id();
      std::vector<uint32_t> args;
      args.push_back(id);
      args.insert(args.end(), members.begin(), members.end());
      emit_op_vec(types_consts_vars, spv::OpTypeStruct, args);
      if (!error.empty()) return 0;
      ty_struct[members] = id;
      result = id;
    }
  } else {
    fail("unsupported LLVM type in AIR shader");
    return 0;
  }
  if (result) ty_memo[ty] = result;
  return result;
}

uint32_t SpvEmitter::emit_constant(llvm::Constant *c, int depth) {
  if (!error.empty()) return 0;
  if (!c || depth > 16) {
    fail("constant nesting too deep");
    return 0;
  }
  if (auto mit = const_memo.find(c); mit != const_memo.end()) return mit->second;
  llvm::Type *ty = c->getType();
  if (llvm::isa<llvm::UndefValue>(c) || llvm::isa<llvm::PoisonValue>(c)) {
    uint32_t id = get_undef(map_llvm_type(ty));
    if (id) const_memo[c] = id;
    return id;
  }
  if (llvm::isa<llvm::ConstantAggregateZero>(c)) {
    uint32_t id = get_null(map_llvm_type(ty));
    if (id) const_memo[c] = id;
    return id;
  }
  auto emit_splat_composite = [&](uint32_t spv_ty, uint32_t elem_id, unsigned n) -> uint32_t {
    if (!spv_ty || !elem_id) return 0;
    std::vector<uint32_t> elems(n, elem_id);
    auto key = std::make_pair(spv_ty, elems);
    auto it = const_comp.find(key);
    if (it != const_comp.end()) {
      const_memo[c] = it->second;
      return it->second;
    }
    uint32_t id = alloc_id();
    std::vector<uint32_t> args;
    args.reserve(2u + n);
    args.push_back(spv_ty);
    args.push_back(id);
    for (unsigned i = 0; i < n; i++) args.push_back(elem_id);
    emit_op_vec(types_consts_vars, spv::OpConstantComposite, args);
    if (!error.empty()) return 0;
    const_comp[key] = id;
    const_memo[c] = id;
    return id;
  };
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(c)) {
    uint32_t scalar_id = 0;
    if (ci->getBitWidth() == 1) {
      scalar_id = get_const_bool(!ci->isZero());
    } else {
      uint64_t val = 0;
      if (!try_get_u64(ci, val)) {
        fail("unsupported integer constant bit width in AIR");
        return 0;
      }
      scalar_id = get_const_int(ci->getBitWidth(), val);
    }
    if (!scalar_id) return 0;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
      return emit_splat_composite(map_llvm_type(ty), scalar_id, vt->getNumElements());
    }
    const_memo[c] = scalar_id;
    return scalar_id;
  }
  if (auto *cf = llvm::dyn_cast<llvm::ConstantFP>(c)) {
    llvm::APInt bits = cf->getValueAPF().bitcastToAPInt();
    llvm::Type *scalar_ty = ty->getScalarType();
    uint32_t scalar_id = 0;
    if (scalar_ty->isBFloatTy()) {
      scalar_id = get_const_int(16, bits.getZExtValue());
    } else if (scalar_ty->isHalfTy()) {
      scalar_id = get_const_fp_bits(16, bits.getZExtValue());
    } else if (scalar_ty->isFloatTy()) {
      scalar_id = get_const_fp_bits(32, bits.getZExtValue());
    } else {
      fail("unsupported floating-point constant width");
      return 0;
    }
    if (!scalar_id) return 0;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
      return emit_splat_composite(map_llvm_type(ty), scalar_id, vt->getNumElements());
    }
    const_memo[c] = scalar_id;
    return scalar_id;
  }
  if (auto *cdv = llvm::dyn_cast<llvm::ConstantDataSequential>(c)) {
    uint32_t spv_ty = map_llvm_type(ty);
    if (!spv_ty) return 0;
    std::vector<uint32_t> elems;
    unsigned n = cdv->getNumElements();
    elems.reserve(n);
    for (unsigned i = 0; i < n; i++) {
      uint32_t e = emit_constant(cdv->getElementAsConstant(i), depth + 1);
      if (!e) return 0;
      elems.push_back(e);
    }
    auto key = std::make_pair(spv_ty, elems);
    auto it = const_comp.find(key);
    if (it != const_comp.end()) {
      const_memo[c] = it->second;
      return it->second;
    }
    uint32_t id = alloc_id();
    std::vector<uint32_t> args = {spv_ty, id};
    args.insert(args.end(), elems.begin(), elems.end());
    emit_op_vec(types_consts_vars, spv::OpConstantComposite, args);
    if (!error.empty()) return 0;
    const_comp[key] = id;
    const_memo[c] = id;
    return id;
  }
  if (auto *ca = llvm::dyn_cast<llvm::ConstantAggregate>(c)) {
    uint32_t spv_ty = map_llvm_type(ty);
    if (!spv_ty) return 0;
    std::vector<uint32_t> elems;
    unsigned n = ca->getNumOperands();
    elems.reserve(n);
    for (unsigned i = 0; i < n; i++) {
      uint32_t e = emit_constant(ca->getOperand(i), depth + 1);
      if (!e) return 0;
      elems.push_back(e);
    }
    auto key = std::make_pair(spv_ty, elems);
    auto it = const_comp.find(key);
    if (it != const_comp.end()) {
      const_memo[c] = it->second;
      return it->second;
    }
    uint32_t id = alloc_id();
    std::vector<uint32_t> args = {spv_ty, id};
    args.insert(args.end(), elems.begin(), elems.end());
    emit_op_vec(types_consts_vars, spv::OpConstantComposite, args);
    if (!error.empty()) return 0;
    const_comp[key] = id;
    const_memo[c] = id;
    return id;
  }
  fail("unsupported LLVM constant expression in AIR");
  return 0;
}

uint32_t SpvEmitter::make_builtin_var(spv::BuiltIn bi, uint32_t val_ty) {
  uint32_t ptr_ty = get_ptr(spv::StorageClassInput, val_ty);
  uint32_t id = alloc_id();
  emit_op(types_consts_vars, spv::OpVariable,
          {ptr_ty, id, static_cast<uint32_t>(spv::StorageClassInput)});
  decorate(id, spv::DecorationBuiltIn, {static_cast<uint32_t>(bi)});
  interface_vars.push_back(id);
  return id;
}

uint32_t SpvEmitter::make_ssbo_var(uint32_t slot, ElemKind elem, bool readonly, uint32_t *out_ptr_elem_ty) {
  if (elem == ElemKind::U8) {
    if (!hw_caps.has_storage_8bit) {
      fail("shader requires StorageBuffer8BitAccess capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityStorageBuffer8BitAccess);
  } else if (elem == ElemKind::U16 || elem == ElemKind::F16) {
    if (!hw_caps.has_storage_16bit) {
      fail("shader requires StorageBuffer16BitAccess capability unsupported by GPU");
      return 0;
    }
    caps.insert(spv::CapabilityStorageBuffer16BitAccess);
  }
  uint32_t ety = get_elem_spv_type(elem);
  if (!ety) return 0;
  uint32_t rta = get_runtime_array(ety, elem_size_bytes(elem));
  uint32_t sty = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeStruct, {sty, rta});
  decorate(sty, spv::DecorationBlock);
  member_decorate(sty, 0, spv::DecorationOffset, {0u});

  uint32_t ptr_struct = get_ptr(spv::StorageClassStorageBuffer, sty);
  uint32_t var_id = alloc_id();
  emit_op(types_consts_vars, spv::OpVariable,
          {ptr_struct, var_id, static_cast<uint32_t>(spv::StorageClassStorageBuffer)});
  decorate(var_id, spv::DecorationDescriptorSet, {0u});
  decorate(var_id, spv::DecorationBinding, {slot});
  if (readonly) decorate(var_id, spv::DecorationNonWritable);
  interface_vars.push_back(var_id);
  *out_ptr_elem_ty = get_ptr(spv::StorageClassStorageBuffer, ety);
  return var_id;
}

uint32_t SpvEmitter::make_mem_array_var(spv::StorageClass sc,
                            ElemKind elem,
                            uint32_t total_bytes,
                            uint32_t *out_ptr_elem_ty) {
  uint32_t esz = elem_size_bytes(elem);
  uint32_t count = (total_bytes + esz - 1u) / esz;
  if (count == 0) count = 1;
  uint32_t ety = get_elem_spv_type(elem);
  if (!ety) return 0;
  uint32_t arr_ty = get_array(ety, count);
  uint32_t ptr_arr = get_ptr(sc, arr_ty);
  uint32_t var_id = alloc_id();
  if (sc == spv::StorageClassFunction) {
    emit_op(entry_vars, spv::OpVariable, {ptr_arr, var_id, static_cast<uint32_t>(sc)});
  } else {
    emit_op(types_consts_vars, spv::OpVariable, {ptr_arr, var_id, static_cast<uint32_t>(sc)});
    interface_vars.push_back(var_id);
  }
  *out_ptr_elem_ty = get_ptr(sc, ety);
  return var_id;
}

uint32_t SpvEmitter::make_const_lut_var(ElemKind elem,
                            const std::vector<uint8_t> &bytes,
                            uint32_t *out_ptr_elem_ty) {
  uint32_t esz = elem_size_bytes(elem);
  uint32_t count = static_cast<uint32_t>((bytes.size() + esz - 1u) / esz);
  if (count == 0 || count > kMaxLutElems) {
    fail("constant LUT array size invalid or exceeds limit");
    return 0;
  }
  uint32_t ety = get_elem_spv_type(elem);
  if (!ety) return 0;
  uint32_t arr_ty = get_array(ety, count);
  if (!arr_ty) return 0;

  auto read_le = [&](size_t off, uint32_t n) -> uint32_t {
    uint32_t v = 0;
    for (uint32_t b = 0; b < n; b++) {
      if (off + b < bytes.size()) {
        v |= static_cast<uint32_t>(bytes[off + b]) << (b * 8u);
      }
    }
    return v;
  };

  uint32_t init_id = alloc_id();
  std::vector<uint32_t> comp_args;
  comp_args.reserve(2u + count);
  comp_args.push_back(arr_ty);
  comp_args.push_back(init_id);
  for (uint32_t i = 0; i < count; i++) {
    uint32_t raw = read_le(static_cast<size_t>(i) * esz, esz);
    uint32_t cid = 0;
    switch (elem) {
    case ElemKind::F32: cid = get_const_fp_bits(32, raw); break;
    case ElemKind::F16: cid = get_const_fp_bits(16, raw); break;
    case ElemKind::U32: cid = get_const_u32(raw); break;
    case ElemKind::U16: cid = get_const_int(16, raw); break;
    case ElemKind::U8: cid = get_const_int(8, raw); break;
    }
    if (!cid) return 0;
    comp_args.push_back(cid);
  }
  emit_op_vec(types_consts_vars, spv::OpConstantComposite, comp_args);
  if (!error.empty()) return 0;

  uint32_t ptr_arr = get_ptr(spv::StorageClassPrivate, arr_ty);
  uint32_t var_id = alloc_id();
  emit_op(types_consts_vars, spv::OpVariable,
          {ptr_arr, var_id, static_cast<uint32_t>(spv::StorageClassPrivate), init_id});
  interface_vars.push_back(var_id);
  *out_ptr_elem_ty = get_ptr(spv::StorageClassPrivate, ety);
  return error.empty() ? var_id : 0u;
}

uint32_t SpvEmitter::get_ptr_pc_var() {
  if (pc_var_id) return pc_var_id;
  uint32_t u32 = get_int(32);
  uint32_t c16 = get_const_u32(16u);
  uint32_t arr_ty = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeArray, {arr_ty, u32, c16});
  decorate(arr_ty, spv::DecorationArrayStride, {4u});
  uint32_t st_ty = alloc_id();
  emit_op(types_consts_vars, spv::OpTypeStruct, {st_ty, arr_ty, arr_ty});
  decorate(st_ty, spv::DecorationBlock, {});
  member_decorate(st_ty, 0u, spv::DecorationOffset, {0u});
  member_decorate(st_ty, 1u, spv::DecorationOffset, {64u});
  uint32_t ptr_st = get_ptr(spv::StorageClassPushConstant, st_ty);
  pc_ptr_u32_ty = get_ptr(spv::StorageClassPushConstant, u32);
  pc_var_id = alloc_id();
  emit_op(types_consts_vars, spv::OpVariable,
          {ptr_st, pc_var_id, static_cast<uint32_t>(spv::StorageClassPushConstant)});
  interface_vars.push_back(pc_var_id);
  return pc_var_id;
}

uint32_t SpvEmitter::get_sg32_scratch_u32(uint32_t &wg_bytes_used, uint32_t max_wg, uint32_t *out_elem_ptr_ty) {
  if (!sg32_u32_var) {
    const uint32_t need = 64u * 4u;
    if (need > max_wg || wg_bytes_used > max_wg - need) {
      fail("simdgroup emulation scratch exceeds device threadgroup memory limit");
      return 0;
    }
    wg_bytes_used += need;
    uint32_t u32 = get_int(32);
    uint32_t arr_ty = get_array(u32, 64u);
    uint32_t ptr_arr = get_ptr(spv::StorageClassWorkgroup, arr_ty);
    sg32_u32_ptr_ty = get_ptr(spv::StorageClassWorkgroup, u32);
    sg32_u32_var = alloc_id();
    emit_op(types_consts_vars, spv::OpVariable,
            {ptr_arr, sg32_u32_var, static_cast<uint32_t>(spv::StorageClassWorkgroup)});
    interface_vars.push_back(sg32_u32_var);
  }
  *out_elem_ptr_ty = sg32_u32_ptr_ty;
  return sg32_u32_var;
}

uint32_t SpvEmitter::get_sg32_shuf_scratch(bool is_fp, uint32_t &wg_bytes_used, uint32_t max_wg,
                               uint32_t *out_elem_ptr_ty) {
  const uint32_t need = 1024u * 4u;
  if (is_fp) {
    if (!sg32_shuf_f32_var) {
      if (need > max_wg || wg_bytes_used > max_wg - need) {
        fail("simdgroup shuffle scratch exceeds device threadgroup memory limit");
        return 0;
      }
      wg_bytes_used += need;
      uint32_t f32 = get_float(32);
      uint32_t arr_ty = get_array(f32, 1024u);
      uint32_t ptr_arr = get_ptr(spv::StorageClassWorkgroup, arr_ty);
      sg32_shuf_f32_ptr_ty = get_ptr(spv::StorageClassWorkgroup, f32);
      sg32_shuf_f32_var = alloc_id();
      emit_op(types_consts_vars, spv::OpVariable,
              {ptr_arr, sg32_shuf_f32_var, static_cast<uint32_t>(spv::StorageClassWorkgroup)});
      interface_vars.push_back(sg32_shuf_f32_var);
    }
    *out_elem_ptr_ty = sg32_shuf_f32_ptr_ty;
    return sg32_shuf_f32_var;
  } else {
    if (!sg32_shuf_u32_var) {
      if (need > max_wg || wg_bytes_used > max_wg - need) {
        fail("simdgroup shuffle scratch exceeds device threadgroup memory limit");
        return 0;
      }
      wg_bytes_used += need;
      uint32_t u32 = get_int(32);
      uint32_t arr_ty = get_array(u32, 1024u);
      uint32_t ptr_arr = get_ptr(spv::StorageClassWorkgroup, arr_ty);
      sg32_shuf_u32_ptr_ty = get_ptr(spv::StorageClassWorkgroup, u32);
      sg32_shuf_u32_var = alloc_id();
      emit_op(types_consts_vars, spv::OpVariable,
              {ptr_arr, sg32_shuf_u32_var, static_cast<uint32_t>(spv::StorageClassWorkgroup)});
      interface_vars.push_back(sg32_shuf_u32_var);
    }
    *out_elem_ptr_ty = sg32_shuf_u32_ptr_ty;
    return sg32_shuf_u32_var;
  }
}

bool Compiler::root_less(PtrKind k0, uint32_t b0, PtrKind k1, uint32_t b1) {
  return std::make_pair(static_cast<uint8_t>(k0), b0) <
         std::make_pair(static_cast<uint8_t>(k1), b1);
}

Compiler::Compiler(llvm::Module &m, llvm::Function &f, const air2spv_caps_t &c)
    : mod(m), fn(f), dl(m.getDataLayout()) {
  spv.annotations.reserve(256);
  spv.types_consts_vars.reserve(1024);
  cur_body.reserve(512);
  spv.hw_caps = c;
  spv.caps.insert(spv::CapabilityShader);
  spv.glsl_ext_id = spv.alloc_id();
  spv.main_fn_id = spv.alloc_id();

  /* Configurable LocalSizeId specialization constants: default 65536..65538, Hikari G18 1000..1002. */
  uint32_t ls_base = c.local_size_spec_id_base ? c.local_size_spec_id_base : kLocalSizeIdBase;
  spv.local_size_spec_id_base = ls_base;
  uint32_t u32 = spv.get_int(32);
  spv.spec_lx = spv.alloc_id();
  spv.spec_ly = spv.alloc_id();
  spv.spec_lz = spv.alloc_id();
  spv.emit_op(spv.types_consts_vars, spv::OpSpecConstant, {u32, spv.spec_lx, 1u});
  spv.emit_op(spv.types_consts_vars, spv::OpSpecConstant, {u32, spv.spec_ly, 1u});
  spv.emit_op(spv.types_consts_vars, spv::OpSpecConstant, {u32, spv.spec_lz, 1u});
  spv.decorate(spv.spec_lx, spv::DecorationSpecId, {ls_base});
  spv.decorate(spv.spec_ly, spv::DecorationSpecId, {ls_base + 1u});
  spv.decorate(spv.spec_lz, spv::DecorationSpecId, {ls_base + 2u});
  uint32_t v3u = spv.get_vec(u32, 3);
  spv.wg_size_v3 = spv.alloc_id();
  spv.emit_op(spv.types_consts_vars, spv::OpSpecConstantComposite,
              {v3u, spv.wg_size_v3, spv.spec_lx, spv.spec_ly, spv.spec_lz});
}

namespace {

bool validate_function_tree_prepass(llvm::Function &root, std::string &err) {
  std::unordered_map<const llvm::Function *, uint8_t> state; /* 1 = active, 2 = done */
  size_t total_switch_cases = 0;
  size_t visited_fns = 0;

  auto scan = [&](auto &&self, llvm::Function *f) -> bool {
    auto it = state.find(f);
    if (it != state.end()) {
      if (it->second == 1) {
        err = "recursive call graph not supported in AIR";
        return false;
      }
      return true;
    }
    if (++visited_fns > kMaxReachableHelpers) {
      err = "AIR helper function count exceeds limit";
      return false;
    }
    if (f->size() > kMaxBlocks || f->getInstructionCount() > kMaxInsts) {
      err = "AIR function exceeds block or instruction budget";
      return false;
    }
    state[f] = 1;
    for (llvm::BasicBlock &bb : *f) {
      const llvm::Instruction *term = bb.getTerminator();
      if (!term) {
        err = "AIR basic block missing terminator";
        return false;
      }
      if (!llvm::isa<llvm::BranchInst>(term) && !llvm::isa<llvm::SwitchInst>(term) &&
          !llvm::isa<llvm::ReturnInst>(term) && !llvm::isa<llvm::UnreachableInst>(term)) {
        err = "unsupported terminator instruction in AIR";
        return false;
      }
      if (auto *sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        size_t nc = sw->getNumCases();
        if (nc > kMaxSwitchCasesSingle || nc > kMaxSwitchCasesTotal - total_switch_cases) {
          err = "switch case count exceeds budget";
          return false;
        }
        total_switch_cases += nc;
      }
      for (llvm::Instruction &inst : bb) {
        if (inst.isEHPad()) {
          err = "exception handling instructions not supported in AIR";
          return false;
        }
        if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          llvm::Function *callee = ci->getCalledFunction();
          if (callee && !callee->isDeclaration()) {
            if (!self(self, callee)) return false;
          }
        }
      }
    }
    state[f] = 2;
    return true;
  };
  return scan(scan, &root);
}

bool inline_helpers(llvm::Function &fn, std::string &err, bool &did_inline) {
  did_inline = false;
  for (int depth = 0; depth < kMaxInlineDepth; depth++) {
    llvm::SmallVector<llvm::CallInst *, 16> to_inline;
    size_t est_insts = 0;
    size_t est_blocks = fn.size();
    if (est_blocks > kMaxBlocks) {
      err = "AIR function exceeds block budget";
      return false;
    }
    for (llvm::BasicBlock &bb : fn) {
      for (llvm::Instruction &inst : bb) {
        if (++est_insts > kMaxInsts) {
          err = "AIR function exceeds instruction budget";
          return false;
        }
        if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          llvm::Function *callee = ci->getCalledFunction();
          if (callee && !callee->isDeclaration()) {
            if (callee == &fn) {
              err = "recursive kernel call not supported";
              return false;
            }
            to_inline.push_back(ci);
          }
        }
      }
    }
    if (to_inline.empty()) return true;
    did_inline = true;
    for (llvm::CallInst *ci : to_inline) {
      llvm::Function *callee = ci->getCalledFunction();
      if (!callee || callee->isDeclaration()) continue;
      size_t c_insts = callee->getInstructionCount();
      size_t c_blocks = callee->size();
      if (c_insts > kMaxInsts || est_insts > kMaxInsts - c_insts) {
        err = "AIR helper inlining exceeds instruction budget";
        return false;
      }
      if (c_blocks > kMaxBlocks || est_blocks > kMaxBlocks - c_blocks) {
        err = "AIR helper inlining exceeds block budget";
        return false;
      }
      est_insts += c_insts;
      est_blocks += c_blocks;
      llvm::InlineFunctionInfo ifi;
      if (!llvm::InlineFunction(*ci, ifi).isSuccess()) {
        err = "failed to inline internal AIR helper function";
        return false;
      }
    }
  }
  err = "AIR helper inline depth exceeded limit";
  return false;
}

/* Thread LLVM correlated loop-cleanup blocks (e.g. `while.body -> cleanup -> while.end/while.cond`)
   where every incoming edge determines the cleanup block's branch condition statically, avoiding
   unnecessary StructurizeCFG flag overhead on hot loops. */
bool simplify_correlated_cleanup_blocks(llvm::Function &fn) {
  bool any_changed = false;
  for (int round = 0; round < 16; round++) {
    bool round_changed = false;
    llvm::BasicBlock *entry = &fn.getEntryBlock();
    for (auto it = fn.begin(), end = fn.end(); it != end;) {
      llvm::BasicBlock *C = &*it++;
      if (C == entry) continue;
      auto *cbi = llvm::dyn_cast<llvm::BranchInst>(C->getTerminator());
      if (!cbi || !cbi->isConditional()) continue;
      llvm::BasicBlock *T = cbi->getSuccessor(0);
      llvm::BasicBlock *F = cbi->getSuccessor(1);
      if (T == C || F == C || T == F) continue;
      if (&*C->getFirstNonPHIIt() != cbi) continue; /* must be pure PHIs + conditional branch */

      /* Every user of a PHI in C must be a PHI in T or F referencing incoming block C. */
      bool phis_safe = true;
      for (llvm::PHINode &phi : C->phis()) {
        for (const llvm::Use &u : phi.uses()) {
          auto *uphi = llvm::dyn_cast<llvm::PHINode>(u.getUser());
          if (!uphi || (uphi->getParent() != T && uphi->getParent() != F)) {
            phis_safe = false;
            break;
          }
          if (uphi->getIncomingBlock(u) != C) {
            phis_safe = false;
            break;
          }
        }
        if (!phis_safe) break;
      }
      if (!phis_safe) continue;

      llvm::Value *cond = cbi->getCondition();
      llvm::SmallVector<std::pair<llvm::BasicBlock *, bool>, 4> preds;
      bool all_known = true;
      for (llvm::BasicBlock *P : llvm::predecessors(C)) {
        if (P == C) {
          all_known = false;
          break;
        }
        int known = -1;
        if (auto *pbi = llvm::dyn_cast<llvm::BranchInst>(P->getTerminator())) {
          if (pbi->isConditional() && pbi->getCondition() == cond) {
            if (pbi->getSuccessor(0) == C && pbi->getSuccessor(1) != C) known = 1;
            else if (pbi->getSuccessor(1) == C && pbi->getSuccessor(0) != C) known = 0;
          } else if (pbi->isUnconditional()) {
            if (llvm::BasicBlock *Q = P->getSinglePredecessor()) {
              if (Q != C && Q != P) {
                if (auto *qbi = llvm::dyn_cast<llvm::BranchInst>(Q->getTerminator())) {
                  if (qbi->isConditional() && qbi->getCondition() == cond) {
                    if (qbi->getSuccessor(0) == P && qbi->getSuccessor(1) != P) known = 1;
                    else if (qbi->getSuccessor(1) == P && qbi->getSuccessor(0) != P) known = 0;
                  }
                }
              }
            }
          }
        }
        if (known < 0) {
          all_known = false;
          break;
        }
        llvm::BasicBlock *dest = known ? T : F;
        /* Avoid duplicate predecessor edges into dest. */
        llvm::Instruction *pterm = P->getTerminator();
        for (unsigned s = 0; s < pterm->getNumSuccessors(); s++) {
          if (pterm->getSuccessor(s) == dest) {
            all_known = false;
            break;
          }
        }
        if (!all_known) break;
        preds.push_back({P, known != 0});
      }
      if (!all_known || preds.empty()) continue;

      for (auto [P, b] : preds) {
        llvm::BasicBlock *dest = b ? T : F;
        llvm::Instruction *pterm = P->getTerminator();
        for (unsigned s = 0; s < pterm->getNumSuccessors(); s++) {
          if (pterm->getSuccessor(s) == C) pterm->setSuccessor(s, dest);
        }
        for (llvm::PHINode &dphi : dest->phis()) {
          int cidx = dphi.getBasicBlockIndex(C);
          if (cidx < 0) continue;
          llvm::Value *v = dphi.getIncomingValue(cidx);
          if (auto *cphi = llvm::dyn_cast<llvm::PHINode>(v)) {
            if (cphi->getParent() == C) v = cphi->getIncomingValueForBlock(P);
          }
          dphi.addIncoming(v, P);
        }
      }
      T->removePredecessor(C, /*KeepOneInputPHIs=*/false);
      F->removePredecessor(C, /*KeepOneInputPHIs=*/false);
      C->eraseFromParent();
      round_changed = true;
      any_changed = true;
    }
    if (!round_changed) break;
  }
  return any_changed;
}

bool is_cfg_cleanly_structured(llvm::Function &fn,
                               const llvm::DominatorTree &DT,
                               const llvm::LoopInfo &LI) {
  if (fn.size() <= 1) return true;

  /* 1. Verify reducibility iteratively: every DFS back-edge must target a dominator. */
  llvm::SmallPtrSet<const llvm::BasicBlock *, 32> visited;
  llvm::SmallPtrSet<const llvm::BasicBlock *, 32> in_stack;
  struct Frame {
    const llvm::BasicBlock *bb;
    unsigned succ_idx;
  };
  llvm::SmallVector<Frame, 64> stk;
  const llvm::BasicBlock *entry = &fn.getEntryBlock();
  visited.insert(entry);
  in_stack.insert(entry);
  stk.push_back({entry, 0});
  while (!stk.empty()) {
    Frame &fr = stk.back();
    const llvm::Instruction *term = fr.bb->getTerminator();
    if (fr.succ_idx >= term->getNumSuccessors()) {
      in_stack.erase(fr.bb);
      stk.pop_back();
      continue;
    }
    const llvm::BasicBlock *succ = term->getSuccessor(fr.succ_idx++);
    if (in_stack.count(succ)) {
      if (!DT.dominates(succ, fr.bb)) return false;
    } else if (visited.insert(succ).second) {
      in_stack.insert(succ);
      stk.push_back({succ, 0});
    }
  }

  /* 2. Verify every loop has a single latch and a single unique exit block. */
  llvm::SmallDenseMap<const llvm::BasicBlock *, const llvm::BasicBlock *, 16> loop_exit_map;
  llvm::SmallDenseMap<const llvm::BasicBlock *, const llvm::BasicBlock *, 16> loop_latch_map;
  for (llvm::Loop *L : LI.getLoopsInPreorder()) {
    const llvm::BasicBlock *H = L->getHeader();
    const llvm::BasicBlock *Latch = L->getLoopLatch();
    if (!H || !Latch) return false;
    llvm::SmallVector<llvm::BasicBlock *, 4> exits;
    L->getUniqueExitBlocks(exits);
    if (exits.size() != 1) return false;
    loop_exit_map[H] = exits[0];
    loop_latch_map[H] = Latch;
  }

  /* 3. Verify every non-loop conditional branch forms a single-entry selection construct
        (all blocks reachable before its post-dominator/loop targets are dominated by B). */
  llvm::SmallVector<const llvm::BasicBlock *, 32> cond_bbs;
  for (llvm::BasicBlock &bb : fn) {
    if (!visited.count(&bb)) continue;
    auto *bi = llvm::dyn_cast<llvm::BranchInst>(bb.getTerminator());
    if (!bi || !bi->isConditional() || bi->getSuccessor(0) == bi->getSuccessor(1)) continue;
    if (loop_exit_map.count(&bb)) continue;
    cond_bbs.push_back(&bb);
  }
  if (cond_bbs.empty()) return true;

  llvm::PostDominatorTree PDT(fn);
  llvm::SmallPtrSet<const llvm::BasicBlock *, 32> seen;
  llvm::SmallVector<const llvm::BasicBlock *, 32> q;
  for (const llvm::BasicBlock *bbp : cond_bbs) {
    auto *bi = llvm::cast<llvm::BranchInst>(bbp->getTerminator());

    llvm::Loop *L = LI.getLoopFor(bbp);
    const llvm::BasicBlock *l_exit = L ? loop_exit_map[L->getHeader()] : nullptr;
    const llvm::BasicBlock *l_latch = L ? loop_latch_map[L->getHeader()] : nullptr;
    if (L && bbp == l_latch &&
        ((bi->getSuccessor(0) == L->getHeader() && bi->getSuccessor(1) == l_exit) ||
         (bi->getSuccessor(1) == L->getHeader() && bi->getSuccessor(0) == l_exit))) {
      continue;
    }

    const llvm::BasicBlock *M = nullptr;
    if (auto *pnode = PDT.getNode(bbp)) {
      if (auto *idom = pnode->getIDom()) M = idom->getBlock();
    }
    if (!M || (L && LI.getLoopFor(M) != L) || M == l_exit || M == l_latch) {
      const llvm::BasicBlock *s0 = bi->getSuccessor(0);
      const llvm::BasicBlock *s1 = bi->getSuccessor(1);
      if (L && (s0 == l_exit || s0 == l_latch) && s1 != l_exit && s1 != l_latch) M = s1;
      else if (L && (s1 == l_exit || s1 == l_latch) && s0 != l_exit && s0 != l_latch) M = s0;
    }
    if (!M || !DT.dominates(bbp, M)) return false;

    seen.clear();
    q.clear();
    seen.insert(bbp);
    for (unsigned s = 0; s < 2; s++) {
      const llvm::BasicBlock *succ = bi->getSuccessor(s);
      if (succ != M && succ != l_exit && succ != l_latch && seen.insert(succ).second) {
        q.push_back(succ);
      }
    }
    while (!q.empty()) {
      const llvm::BasicBlock *cur = q.back();
      q.pop_back();
      if (!DT.dominates(bbp, cur)) return false;
      const llvm::Instruction *cterm = cur->getTerminator();
      for (unsigned s = 0; s < cterm->getNumSuccessors(); s++) {
        const llvm::BasicBlock *nx = cterm->getSuccessor(s);
        if (nx == M || nx == l_exit || nx == l_latch) continue;
        if (seen.insert(nx).second) q.push_back(nx);
      }
    }
  }
  return true;
}

bool prepare_llvm_function(llvm::Module &mod,
                           llvm::Function &fn,
                           llvm::FunctionAnalysisManager &FAM,
                           llvm::LoopAnalysisManager &LAM,
                           llvm::CGSCCAnalysisManager &CGAM,
                           llvm::ModuleAnalysisManager &MAM,
                           bool &fam_initialized,
                           std::string &err) {
  fam_initialized = false;
  if (fn.isDeclaration() || fn.empty()) {
    err = "AIR kernel has no body";
    return false;
  }
  if (!fn.getReturnType()->isVoidTy()) {
    err = "AIR compute kernel must return void";
    return false;
  }
  if (!validate_function_tree_prepass(fn, err)) return false;
  bool did_inline = false;
  if (!inline_helpers(fn, err, did_inline)) return false;

  /* Scan once for switches, allocas, and multiple returns. */
  size_t post_switches = 0;
  bool has_switch = false;
  bool has_alloca = false;
  llvm::SmallVector<llvm::ReturnInst *, 4> rets;
  for (llvm::BasicBlock &bb : fn) {
    llvm::Instruction *term = bb.getTerminator();
    if (auto *sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
      has_switch = true;
      size_t nc = sw->getNumCases();
      if (did_inline &&
          (nc > kMaxSwitchCasesSingle || nc > kMaxSwitchCasesTotal - post_switches)) {
        err = "post-inline switch case count exceeds budget";
        return false;
      }
      post_switches += nc;
    } else if (auto *ri = llvm::dyn_cast<llvm::ReturnInst>(term)) {
      rets.push_back(ri);
    }
    if (!has_alloca) {
      for (llvm::Instruction &inst : bb) {
        if (llvm::isa<llvm::AllocaInst>(&inst)) {
          has_alloca = true;
          break;
        }
      }
    }
  }

  /* verifyModule() already verified fn before inlining; re-verify only when helpers were inlined. */
  if (did_inline) {
    std::string ver_str;
    llvm::raw_string_ostream ver_os(ver_str);
    if (llvm::verifyFunction(fn, &ver_os)) {
      err = "malformed AIR bitcode: " + ver_str.substr(0, 256);
      return false;
    }
  }

#if LLVM_VERSION_MAJOR >= 22
  if (rets.size() > 1 && fn.getReturnType()->isVoidTy()) {
    auto *exit_bb = llvm::BasicBlock::Create(fn.getContext(), "unified.exit", &fn);
    llvm::ReturnInst::Create(fn.getContext(), exit_bb);
    for (llvm::ReturnInst *ri : rets) {
      llvm::BranchInst::Create(exit_bb, ri->getIterator());
      ri->eraseFromParent();
    }
  }
#endif

  /* Thread correlated loop-cleanup blocks before checking CFG structure. */
  if (fn.size() > 2) {
    simplify_correlated_cleanup_blocks(fn);
  }

  /* Fast exit for single-block kernels with no allocas or switches. */
  if (fn.size() <= 1 && !has_alloca && !has_switch) {
    (void)mod;
    return true;
  }

  /* Run New Pass Manager: LowerSwitch -> UnifyExit -> Mem2Reg -> LoopSimplify.
     Only run StructurizeCFG when the CFG actually has irreducible/multi-exit loops,
     preserving tight 2-block native loops for GPU drivers. */
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  fam_initialized = true;

  llvm::FunctionPassManager FPM;
  if (has_switch) FPM.addPass(llvm::LowerSwitchPass());
#if LLVM_VERSION_MAJOR < 22
  if (rets.size() > 1) FPM.addPass(llvm::UnifyFunctionExitNodesPass());
#endif
  if (has_alloca) {
    FPM.addPass(llvm::SROAPass(llvm::SROAOptions::PreserveCFG));
    FPM.addPass(llvm::PromotePass());
  }
  if (fn.size() > 1) FPM.addPass(llvm::LoopSimplifyPass());
  FPM.run(fn, FAM);

  if (fn.size() > 1) {
    auto &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(fn);
    auto &LI = FAM.getResult<llvm::LoopAnalysis>(fn);
    if (!is_cfg_cleanly_structured(fn, DT, LI)) {
      FAM.clear(fn, fn.getName());
      llvm::FunctionPassManager SFPM;
      SFPM.addPass(llvm::StructurizeCFGPass());
      SFPM.addPass(llvm::LoopSimplifyPass());
      SFPM.run(fn, FAM);
    }
  }

  size_t insts = 0;
  if (fn.size() > kMaxBlocks) {
    err = "AIR kernel exceeded block budget after structurization";
    return false;
  }
  for (llvm::BasicBlock &bb : fn) {
    insts += bb.size();
    if (insts > kMaxInsts) {
      err = "AIR kernel exceeded instruction budget";
      return false;
    }
  }
  (void)mod;
  return true;
}

llvm::MDNode *find_kernel_metadata(llvm::Module &mod,
                                   const char *kernel_name,
                                   llvm::Function **out_fn) {
  auto *nmd = mod.getNamedMetadata("air.kernel");
  if (!nmd) return nullptr;
  for (unsigned i = 0; i < nmd->getNumOperands(); i++) {
    auto *node = nmd->getOperand(i);
    if (!node || node->getNumOperands() < 1) continue;
    auto *fn = llvm::mdconst::dyn_extract_or_null<llvm::Function>(node->getOperand(0).get());
    if (!fn) continue;
    if (!kernel_name || kernel_name[0] == '\0' || fn->getName() == kernel_name) {
      *out_fn = fn;
      return node;
    }
  }
  return nullptr;
}

} // namespace

} // namespace air2spv_detail

using namespace air2spv_detail;

extern "C" bool air2spv_compile_bitcode(const uint8_t *bc,
                                        size_t bc_len,
                                        const char *kernel_name,
                                        const air2spv_caps_t *caps,
                                        air2spv_result_t *out,
                                        char *err_buf,
                                        size_t err_cap) {
  if (!out) return false;
  std::memset(out, 0, sizeof(*out));
  if (!bc || bc_len < 4 || bc_len > METALLIB_MAX_BITCODE_BYTES) {
    set_err(err_buf, err_cap, "AIR bitcode buffer invalid or oversized");
    return false;
  }
  if (!kernel_name || kernel_name[0] == '\0') {
    set_err(err_buf, err_cap, "missing kernel name");
    return false;
  }

  air2spv_caps_t eff_caps{};
  if (caps) {
    eff_caps = *caps;
    if (eff_caps.subgroup_size == 0u) eff_caps.subgroup_size = kDefSubgroupSize;
  } else {
    eff_caps.has_float16 = true;
    eff_caps.has_bfloat16 = false;
    eff_caps.has_int16 = true;
    eff_caps.has_int8 = true;
    eff_caps.has_storage_16bit = true;
    eff_caps.has_storage_8bit = true;
    eff_caps.has_int64 = true;
    eff_caps.has_coop_matrix_fp16_8x8 = false;
    eff_caps.has_coop_matrix_fp32_8x8 = false;
    eff_caps.local_size_spec_id_base = kLocalSizeIdBase;
    eff_caps.max_workgroup_memory = kDefWgMemBytes;
    eff_caps.subgroup_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_VOTE |
                            AIR2SPV_SUBGROUP_ARITHMETIC | AIR2SPV_SUBGROUP_BALLOT |
                            AIR2SPV_SUBGROUP_SHUFFLE | AIR2SPV_SUBGROUP_SHUFFLE_RELATIVE;
    eff_caps.subgroup_size = kDefSubgroupSize;
  }
  if (eff_caps.local_size_spec_id_base > UINT32_MAX - 2u) {
    set_err(err_buf, err_cap, "local_size_spec_id_base overflows u32 range");
    return false;
  }

  llvm::LLVMContext ctx;
  auto mbuf = llvm::MemoryBuffer::getMemBuffer(
      llvm::StringRef(reinterpret_cast<const char *>(bc), bc_len), "air.bc", false);
  auto mod_exp = llvm::parseBitcodeFile(mbuf->getMemBufferRef(), ctx);
  if (!mod_exp) {
    std::string msg = llvm::toString(mod_exp.takeError());
    set_err(err_buf, err_cap, "LLVM bitcode parse failed: " + msg);
    return false;
  }
  std::unique_ptr<llvm::Module> mod = std::move(*mod_exp);

  /* Verify entire module before touching any function or running inlining/passes. */
  std::string ver_str;
  llvm::raw_string_ostream ver_os(ver_str);
  if (llvm::verifyModule(*mod, &ver_os)) {
    set_err(err_buf, err_cap, "malformed AIR module: " + ver_str.substr(0, 256));
    return false;
  }

  llvm::Function *fn = nullptr;
  llvm::MDNode *kmd = find_kernel_metadata(*mod, kernel_name, &fn);
  if (!kmd || !fn) {
    set_err(err_buf, err_cap, std::string("compute kernel '") + kernel_name + "' not found in !air.kernel");
    return false;
  }

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  bool fam_initialized = false;
  std::string prep_err;
  if (!prepare_llvm_function(*mod, *fn, FAM, LAM, CGAM, MAM, fam_initialized, prep_err)) {
    set_err(err_buf, err_cap, prep_err);
    return false;
  }

  Compiler comp(*mod, *fn, eff_caps);
  if (!comp.parse_air_metadata(kmd)) {
    set_err(err_buf, err_cap, comp.spv.error);
    return false;
  }
  auto *cached_dt = fam_initialized ? FAM.getCachedResult<llvm::DominatorTreeAnalysis>(*fn) : nullptr;
  auto *cached_li = fam_initialized ? FAM.getCachedResult<llvm::LoopAnalysis>(*fn) : nullptr;
  if (!comp.compile(out, cached_dt, cached_li)) {
    set_err(err_buf, err_cap, comp.spv.error);
    return false;
  }
  return true;
}

extern "C" bool air2spv_compile_metallib(const uint8_t *mlib,
                                         size_t mlib_len,
                                         const char *kernel_name,
                                         const air2spv_caps_t *caps,
                                         air2spv_result_t *out,
                                         char *err_buf,
                                         size_t err_cap) {
  if (!out) return false;
  std::memset(out, 0, sizeof(*out));
  metallib_index_t idx{};
  if (!metallib_parse(mlib, mlib_len, &idx, err_buf, err_cap)) {
    return false;
  }
  const metallib_func_t *fn = metallib_find_compute(&idx, kernel_name);
  if (!fn) {
    metallib_index_free(&idx);
    set_err(err_buf, err_cap, std::string("compute kernel '") + (kernel_name ? kernel_name : "") +
                                  "' not found in metallib");
    return false;
  }
  bool ok = air2spv_compile_bitcode(fn->bitcode, fn->bitcode_len, fn->name, caps, out, err_buf,
                                    err_cap);
  metallib_index_free(&idx);
  return ok;
}

extern "C" void air2spv_free(void *ptr) {
  std::free(ptr);
}
