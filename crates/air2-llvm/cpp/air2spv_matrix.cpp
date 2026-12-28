/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

bool Compiler::is_metal4_mat_vec_type(const llvm::Type *ty) {
  auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
  if (!vt || vt->getNumElements() != 64u) return false;
  llvm::Type *et = vt->getElementType();
  return et->isHalfTy() || et->isFloatTy();
}

uint32_t Compiler::get_simdgroup_mat_elem_bits(llvm::Type *ty) {
  auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
  if (!vt || (vt->getNumElements() != 2u && vt->getNumElements() != 64u)) return 0u;
  llvm::Type *et = vt->getElementType();
  if (et->isHalfTy()) return 16u;
  if (et->isFloatTy()) return 32u;
  return 0u;
}

uint32_t Compiler::get_mat_fallback_vec_type(uint32_t elem_bits) {
  uint32_t fty = spv.get_float(elem_bits);
  return fty ? spv.get_vec(fty, 2u) : 0u;
}

uint32_t Compiler::get_mat_operand_val(llvm::Value *v, uint32_t expected_spv_ty) {
  if (!v || !expected_spv_ty) return 0u;
  if (llvm::isa<llvm::ConstantAggregateZero>(v)) return spv.get_null(expected_spv_ty);
  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    return spv.get_undef(expected_spv_ty);
  }
  if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) {
    if (is_metal4_mat_vec_type(c->getType())) {
      uint32_t bits = get_simdgroup_mat_elem_bits(c->getType());
      uint32_t fb_ty = get_mat_fallback_vec_type(bits);
      if (auto *splat = c->getSplatValue()) {
        uint32_t sv = get_val(splat);
        if (!sv) return 0u;
        uint32_t id = spv.alloc_id();
        if (expected_spv_ty == fb_ty) {
          spv.emit_op(cur_body, spv::OpCompositeConstruct, {expected_spv_ty, id, sv, sv});
        } else {
          spv.emit_op(cur_body, spv::OpCompositeConstruct, {expected_spv_ty, id, sv});
        }
        return id;
      }
      if (expected_spv_ty == fb_ty) {
        llvm::Constant *e0 = c->getAggregateElement(0u);
        llvm::Constant *e1 = c->getAggregateElement(1u);
        uint32_t v0 = e0 ? get_val(e0) : spv.get_undef(spv.get_float(bits));
        uint32_t v1 = e1 ? get_val(e1) : spv.get_undef(spv.get_float(bits));
        if (!v0 || !v1) return 0u;
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpCompositeConstruct, {expected_spv_ty, id, v0, v1});
        return id;
      }
    }
  }
  return get_val(v);
}

bool Compiler::can_use_coop_matrix_for_role(uint32_t elem_bits, uint32_t use) const {
  bool fp16_ok = spv.hw_caps.has_coop_matrix_fp16_8x8 && spv.hw_caps.has_float16 &&
                 spv.hw_caps.has_storage_16bit;
  bool fp32_ok = spv.hw_caps.has_coop_matrix_fp32_8x8;
  if (elem_bits == 16u) return fp16_ok;
  if (elem_bits == 32u) {
    if (use == static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAccumulatorKHR)) {
      return fp32_ok || fp16_ok;
    }
    return fp32_ok;
  }
  return false;
}

bool Compiler::is_mma_coop_eligible(uint32_t a_bits, uint32_t b_bits, uint32_t c_bits, uint32_t d_bits) const {
  if (a_bits == 16u && b_bits == 16u && (c_bits == 16u || c_bits == 32u) && d_bits == c_bits) {
    return spv.hw_caps.has_coop_matrix_fp16_8x8 && spv.hw_caps.has_float16 &&
           spv.hw_caps.has_storage_16bit;
  }
  if (a_bits == 32u && b_bits == 32u && c_bits == 32u && d_bits == 32u) {
    return spv.hw_caps.has_coop_matrix_fp32_8x8;
  }
  return false;
}

Compiler::Vec2IntLanes Compiler::extract_vec2_int_lanes(llvm::Value *v, int depth) {
  Vec2IntLanes res;
  if (!v || depth > 8) return res;
  if (llvm::isa<llvm::ConstantAggregateZero>(v)) {
    res.static_decomposed = true;
    res.has_c0 = res.has_c1 = true;
    res.c0 = res.c1 = 0;
    return res;
  }
  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    res.static_decomposed = true;
    return res;
  }
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    int64_t sv = 0;
    if (try_get_s64(ci, sv)) {
      res.static_decomposed = true;
      res.has_c0 = res.has_c1 = true;
      res.c0 = res.c1 = sv;
    }
    return res;
  }
  if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) {
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(c->getType())) {
      if (vt->getNumElements() == 2u && vt->getElementType()->isIntegerTy()) {
        llvm::Constant *e0 = c->getAggregateElement(0u);
        llvm::Constant *e1 = c->getAggregateElement(1u);
        res.static_decomposed = true;
        res.v0 = e0;
        res.v1 = e1;
        if (auto *c0 = llvm::dyn_cast_or_null<llvm::ConstantInt>(e0)) {
          res.has_c0 = try_get_s64(c0, res.c0);
        }
        if (auto *c1 = llvm::dyn_cast_or_null<llvm::ConstantInt>(e1)) {
          res.has_c1 = try_get_s64(c1, res.c1);
        }
        return res;
      }
    }
  }
  if (auto *ie = llvm::dyn_cast<llvm::InsertElementInst>(v)) {
    auto *idx_c = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
    uint64_t lane = 0;
    if (!idx_c || !try_get_u64(idx_c, lane) || lane > 1u) return res;
    res = extract_vec2_int_lanes(ie->getOperand(0), depth + 1);
    if (!res.static_decomposed) return res;
    llvm::Value *ins = ie->getOperand(1);
    if (lane == 0u) {
      res.v0 = ins;
      res.has_c0 = false;
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ins)) {
        res.has_c0 = try_get_s64(ci, res.c0);
      }
    } else {
      res.v1 = ins;
      res.has_c1 = false;
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ins)) {
        res.has_c1 = try_get_s64(ci, res.c1);
      }
    }
    return res;
  }
  return res;
}

bool Compiler::parse_mat_mem_args(llvm::CallInst *ci, bool is_store, ParsedMatMemArgs &out) {
  out = ParsedMatMemArgs{};
  unsigned base = is_store ? 1u : 0u;
  if (ci->arg_size() < base + 2u) return false;
  out.ptr_v = ci->getArgOperand(base);
  if (!out.ptr_v || !out.ptr_v->getType()->isPointerTy()) return false;

  llvm::Value *a1 = ci->getArgOperand(base + 1u);
  if (auto *vt1 = llvm::dyn_cast<llvm::FixedVectorType>(a1->getType())) {
    /* Metal 4 (air64_v29): (ptr, <2 x i64> extents, <2 x i64> strides, <2 x i64> origin). */
    if (vt1->getNumElements() != 2u || ci->arg_size() < base + 4u) return false;
    out.is_metal4 = true;
    out.strides_vec_v = ci->getArgOperand(base + 2u);
    out.origin_v = ci->getArgOperand(base + 3u);
    auto *vt2 = llvm::dyn_cast<llvm::FixedVectorType>(out.strides_vec_v->getType());
    if (!vt2 || vt2->getNumElements() != 2u || !vt2->getElementType()->isIntegerTy()) return false;
    out.strides_lanes = extract_vec2_int_lanes(out.strides_vec_v);
    if (out.strides_lanes.static_decomposed) {
      if (out.strides_lanes.has_c0 && out.strides_lanes.c0 == 1) {
        out.has_const_layout = true;
        out.const_transpose = false;
      } else if (out.strides_lanes.has_c1 && out.strides_lanes.c1 == 1) {
        out.has_const_layout = true;
        out.const_transpose = true;
      }
    }
    return true;
  }

  /* Metal 3: (ptr, i64 stride [, <2 x iN> origin] [, i1 transpose]). */
  out.stride_v = a1;
  if (ci->arg_size() == base + 3u) {
    llvm::Value *a2 = ci->getArgOperand(base + 2u);
    if (a2->getType()->isIntegerTy(1)) out.transpose_v = a2;
    else if (a2->getType()->isVectorTy()) out.origin_v = a2;
  } else if (ci->arg_size() >= base + 4u) {
    out.origin_v = ci->getArgOperand(base + 2u);
    out.transpose_v = ci->getArgOperand(base + 3u);
  }
  if (!out.transpose_v) {
    out.has_const_layout = true;
    out.const_transpose = false;
  } else if (auto *tc = llvm::dyn_cast<llvm::ConstantInt>(out.transpose_v)) {
    out.has_const_layout = true;
    out.const_transpose = !tc->isZero();
  }
  return true;
}

bool Compiler::is_coop_mem_ptr_compatible(llvm::Value *ptr_v, uint32_t elem_bits) {
  std::vector<std::pair<PtrKind, uint32_t>> roots;
  if (!collect_ptr_roots(ptr_v, roots) || (roots.size() != 1u && roots.size() != 2u)) return false;
  uint32_t mat_bytes = elem_bits / 8u;
  if (mat_bytes != 2u && mat_bytes != 4u) return false;
  for (const auto &r : roots) {
    ElemKind backing = ElemKind::U32;
    if (r.first == PtrKind::Buffer) {
      if (r.second >= kMaxBufferSlots) return false;
      backing = buffers[r.second].elem;
    } else if (r.first == PtrKind::Workgroup) {
      if (r.second >= wg_arrays.size()) return false;
      backing = wg_arrays[r.second].elem;
    } else {
      return false;
    }
    uint32_t pointee_bytes = elem_size_bytes(backing);
    if (pointee_bytes == 0 || pointee_bytes > mat_bytes || (mat_bytes % pointee_bytes) != 0u) {
      return false;
    }
  }
  return true;
}

void Compiler::analyze_coop_matrix(const std::vector<llvm::BasicBlock *> &order) {
  coop_mat_vals.clear();
  for (auto &ma : mat_allocas) {
    ma.is_coop = false;
    ma.coop_use = 0;
  }
  if ((!spv.hw_caps.has_coop_matrix_fp16_8x8 && !spv.hw_caps.has_coop_matrix_fp32_8x8) ||
      spv.hw_caps.subgroup_size != 32u) {
    return;
  }
  std::unordered_set<const llvm::BasicBlock *> reachable(order.begin(), order.end());
  std::unordered_map<const llvm::Value *, CoopMatInfo> roles;
  std::unordered_map<uint32_t, CoopMatInfo> alloca_roles;
  std::unordered_set<const llvm::Value *> poisoned;
  std::unordered_set<uint32_t> poisoned_allocas;
  TraceCache ma_trace_cache;

  auto is_const_like = [](const llvm::Value *v) {
    return llvm::isa<llvm::Constant>(v);
  };

  auto assign_role = [&](const llvm::Value *v, uint32_t use) {
    if (!v || is_const_like(v)) return;
    uint32_t bits = get_simdgroup_mat_elem_bits(v->getType());
    if (!can_use_coop_matrix_for_role(bits, use)) {
      poisoned.insert(v);
      return;
    }
    auto it = roles.find(v);
    if (it == roles.end()) {
      roles[v] = CoopMatInfo{bits, use};
    } else if (it->second.use != use || it->second.elem_bits != bits) {
      poisoned.insert(v);
    }
  };

  auto assign_alloca_role = [&](uint32_t midx, uint32_t bits, uint32_t use) {
    if (midx >= mat_allocas.size()) return;
    if (mat_allocas[midx].elem_bits != bits || !can_use_coop_matrix_for_role(bits, use)) {
      poisoned_allocas.insert(midx);
      return;
    }
    auto it = alloca_roles.find(midx);
    if (it == alloca_roles.end()) {
      alloca_roles[midx] = CoopMatInfo{bits, use};
    } else if (it->second.use != use || it->second.elem_bits != bits) {
      poisoned_allocas.insert(midx);
    }
  };

  auto is_mat_call = [](const llvm::Instruction *inst, llvm::StringRef &out_name) -> const llvm::CallInst * {
    auto *ci = llvm::dyn_cast_or_null<llvm::CallInst>(inst);
    if (!ci || !ci->getCalledFunction()) return nullptr;
    llvm::StringRef n = ci->getCalledFunction()->getName();
    if (!n.starts_with("air.simdgroup_matrix_8x8_")) return nullptr;
    out_name = n;
    return ci;
  };

  auto trace_mat_alloca = [&](const llvm::Value *ptr_v, uint32_t &out_midx) -> bool {
    PtrKind pk = PtrKind::Invalid;
    uint32_t pb = 0;
    if (!trace_ptr_root(ptr_v, pk, pb, ma_trace_cache) || pk != PtrKind::MatAlloca) {
      return false;
    }
    out_midx = pb;
    return pb < mat_allocas.size();
  };

  /* 1. Seed MatrixA / MatrixB / MatrixAccumulator roles from MMA and store intrinsics. */
  bool saw_eligible_mma = false;
  for (llvm::BasicBlock *bb : order) {
    for (llvm::Instruction &inst : *bb) {
      llvm::StringRef cname;
      const llvm::CallInst *ci = is_mat_call(&inst, cname);
      if (!ci) continue;
      if (cname.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate") && ci->arg_size() >= 3) {
        uint32_t ab = get_simdgroup_mat_elem_bits(ci->getArgOperand(0)->getType());
        uint32_t bb_bits = get_simdgroup_mat_elem_bits(ci->getArgOperand(1)->getType());
        uint32_t cb = get_simdgroup_mat_elem_bits(ci->getArgOperand(2)->getType());
        uint32_t db = get_simdgroup_mat_elem_bits(ci->getType());
        if (!is_mma_coop_eligible(ab, bb_bits, cb, db)) {
          poisoned.insert(ci);
          if (!is_const_like(ci->getArgOperand(0))) poisoned.insert(ci->getArgOperand(0));
          if (!is_const_like(ci->getArgOperand(1))) poisoned.insert(ci->getArgOperand(1));
          if (!is_const_like(ci->getArgOperand(2))) poisoned.insert(ci->getArgOperand(2));
        } else {
          saw_eligible_mma = true;
          assign_role(ci->getArgOperand(0), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAKHR));
          assign_role(ci->getArgOperand(1), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixBKHR));
          assign_role(ci->getArgOperand(2), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAccumulatorKHR));
          assign_role(ci, static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAccumulatorKHR));
        }
      } else if (cname.starts_with("air.simdgroup_matrix_8x8_multiply") && ci->arg_size() >= 2) {
        uint32_t ab = get_simdgroup_mat_elem_bits(ci->getArgOperand(0)->getType());
        uint32_t bb_bits = get_simdgroup_mat_elem_bits(ci->getArgOperand(1)->getType());
        uint32_t db = get_simdgroup_mat_elem_bits(ci->getType());
        if (!is_mma_coop_eligible(ab, bb_bits, db, db)) {
          poisoned.insert(ci);
          if (!is_const_like(ci->getArgOperand(0))) poisoned.insert(ci->getArgOperand(0));
          if (!is_const_like(ci->getArgOperand(1))) poisoned.insert(ci->getArgOperand(1));
        } else {
          saw_eligible_mma = true;
          assign_role(ci->getArgOperand(0), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAKHR));
          assign_role(ci->getArgOperand(1), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixBKHR));
          assign_role(ci, static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAccumulatorKHR));
        }
      } else if (cname.starts_with("air.simdgroup_matrix_8x8_store") && ci->arg_size() >= 3) {
        assign_role(ci->getArgOperand(0), static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAccumulatorKHR));
      }
    }
  }
  if (!saw_eligible_mma || roles.empty()) return;

  /* 2. Propagate roles across PHINodes, SelectInsts, and MatAlloca loads/stores. */
  bool changed = true;
  while (changed) {
    changed = false;
    for (llvm::BasicBlock *bb : order) {
      for (llvm::Instruction &inst : *bb) {
        if (auto *phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
          auto pit = roles.find(phi);
          if (pit != roles.end()) {
            uint32_t u = pit->second.use;
            for (unsigned k = 0; k < phi->getNumIncomingValues(); k++) {
              if (!reachable.count(phi->getIncomingBlock(k))) continue;
              const llvm::Value *inc = phi->getIncomingValue(k);
              size_t before_r = roles.size(), before_p = poisoned.size();
              assign_role(inc, u);
              if (roles.size() != before_r || poisoned.size() != before_p) changed = true;
            }
          } else {
            for (unsigned k = 0; k < phi->getNumIncomingValues(); k++) {
              if (!reachable.count(phi->getIncomingBlock(k))) continue;
              auto iit = roles.find(phi->getIncomingValue(k));
              if (iit != roles.end()) {
                size_t before_r = roles.size(), before_p = poisoned.size();
                assign_role(phi, iit->second.use);
                if (roles.size() != before_r || poisoned.size() != before_p) changed = true;
              }
            }
          }
        } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
          auto sit = roles.find(sel);
          if (sit != roles.end()) {
            uint32_t u = sit->second.use;
            size_t before_r = roles.size(), before_p = poisoned.size();
            assign_role(sel->getTrueValue(), u);
            assign_role(sel->getFalseValue(), u);
            if (roles.size() != before_r || poisoned.size() != before_p) changed = true;
          } else {
            for (unsigned k = 1; k <= 2; k++) {
              auto oit = roles.find(sel->getOperand(k));
              if (oit != roles.end()) {
                size_t before_r = roles.size(), before_p = poisoned.size();
                assign_role(sel, oit->second.use);
                if (roles.size() != before_r || poisoned.size() != before_p) changed = true;
              }
            }
          }
        } else if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          uint32_t midx = 0;
          if (!mat_allocas.empty() && trace_mat_alloca(li->getPointerOperand(), midx)) {
            auto lit = roles.find(li);
            auto ait = alloca_roles.find(midx);
            size_t br = roles.size(), bp = poisoned.size();
            size_t bar = alloca_roles.size(), bap = poisoned_allocas.size();
            if (lit != roles.end()) {
              assign_alloca_role(midx, lit->second.elem_bits, lit->second.use);
            }
            if (ait != alloca_roles.end()) {
              assign_role(li, ait->second.use);
            }
            if (roles.size() != br || poisoned.size() != bp ||
                alloca_roles.size() != bar || poisoned_allocas.size() != bap) {
              changed = true;
            }
          }
        } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          uint32_t midx = 0;
          if (!mat_allocas.empty() && trace_mat_alloca(si->getPointerOperand(), midx)) {
            const llvm::Value *sv = si->getValueOperand();
            auto vit = roles.find(sv);
            auto ait = alloca_roles.find(midx);
            size_t br = roles.size(), bp = poisoned.size();
            size_t bar = alloca_roles.size(), bap = poisoned_allocas.size();
            if (vit != roles.end()) {
              assign_alloca_role(midx, vit->second.elem_bits, vit->second.use);
            }
            if (ait != alloca_roles.end()) {
              assign_role(sv, ait->second.use);
            }
            if (roles.size() != br || poisoned.size() != bp ||
                alloca_roles.size() != bar || poisoned_allocas.size() != bap) {
              changed = true;
            }
          }
        }
      }
    }
  }

  /* 3. Validate producers, consumers, MatAllocas, and memory operands; poison entire incompatible groups. */
  auto mark_poison = [&](const llvm::Value *v) {
    if (v && !is_const_like(v) && poisoned.insert(v).second) changed = true;
  };
  auto mark_alloca_poison = [&](uint32_t midx) {
    if (poisoned_allocas.insert(midx).second) changed = true;
  };

  changed = true;
  while (changed) {
    changed = false;
    for (const auto &kv : roles) {
      const llvm::Value *v = kv.first;
      const CoopMatInfo &info = kv.second;
      if (poisoned.count(v)) continue;

      /* Producer must be a supported matrix intrinsic, PHI, Select, or MatAlloca Load. */
      bool prod_ok = false;
      if (auto *inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        llvm::StringRef cname;
        if (const llvm::CallInst *ci = is_mat_call(inst, cname)) {
          if (cname.starts_with("air.simdgroup_matrix_8x8_create") ||
              cname.starts_with("air.simdgroup_matrix_8x8_fill") ||
              cname.starts_with("air.simdgroup_matrix_8x8_init_filled")) {
            prod_ok = (ci->arg_size() >= 1);
          } else if (cname.starts_with("air.simdgroup_matrix_8x8_load")) {
            ParsedMatMemArgs ma;
            if (parse_mat_mem_args(const_cast<llvm::CallInst *>(ci), false, ma) &&
                is_coop_mem_ptr_compatible(ma.ptr_v, info.elem_bits) &&
                ma.has_const_layout) {
              prod_ok = true;
            }
          } else if (cname.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate")) {
            uint32_t ab = ci->arg_size() >= 3 ? get_simdgroup_mat_elem_bits(ci->getArgOperand(0)->getType()) : 0u;
            uint32_t bb_bits = ci->arg_size() >= 3 ? get_simdgroup_mat_elem_bits(ci->getArgOperand(1)->getType()) : 0u;
            uint32_t cb = ci->arg_size() >= 3 ? get_simdgroup_mat_elem_bits(ci->getArgOperand(2)->getType()) : 0u;
            uint32_t db = get_simdgroup_mat_elem_bits(ci->getType());
            prod_ok = (ci->arg_size() >= 3) &&
                      is_mma_coop_eligible(ab, bb_bits, cb, db) &&
                      !poisoned.count(ci->getArgOperand(0)) &&
                      !poisoned.count(ci->getArgOperand(1)) &&
                      !poisoned.count(ci->getArgOperand(2));
          } else if (cname.starts_with("air.simdgroup_matrix_8x8_multiply")) {
            uint32_t ab = ci->arg_size() >= 2 ? get_simdgroup_mat_elem_bits(ci->getArgOperand(0)->getType()) : 0u;
            uint32_t bb_bits = ci->arg_size() >= 2 ? get_simdgroup_mat_elem_bits(ci->getArgOperand(1)->getType()) : 0u;
            uint32_t db = get_simdgroup_mat_elem_bits(ci->getType());
            prod_ok = (ci->arg_size() >= 2) &&
                      is_mma_coop_eligible(ab, bb_bits, db, db) &&
                      !poisoned.count(ci->getArgOperand(0)) &&
                      !poisoned.count(ci->getArgOperand(1));
          }
        } else if (auto *li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
          uint32_t midx = 0;
          if (trace_mat_alloca(li->getPointerOperand(), midx) &&
              !poisoned_allocas.count(midx) &&
              alloca_roles.count(midx) &&
              alloca_roles[midx].use == info.use &&
              alloca_roles[midx].elem_bits == info.elem_bits) {
            prod_ok = true;
          }
        } else if (auto *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
          prod_ok = true;
          for (unsigned k = 0; k < phi->getNumIncomingValues(); k++) {
            if (!reachable.count(phi->getIncomingBlock(k))) continue;
            const llvm::Value *inc = phi->getIncomingValue(k);
            if (is_const_like(inc)) {
              if (!llvm::isa<llvm::ConstantAggregateZero>(inc) &&
                  !llvm::isa<llvm::UndefValue>(inc) && !llvm::isa<llvm::PoisonValue>(inc)) {
                prod_ok = false;
              }
            } else if (poisoned.count(inc) || !roles.count(inc) ||
                       roles[inc].use != info.use || roles[inc].elem_bits != info.elem_bits) {
              prod_ok = false;
            }
          }
        } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
          prod_ok = true;
          for (unsigned k = 1; k <= 2; k++) {
            const llvm::Value *op = sel->getOperand(k);
            if (is_const_like(op)) {
              if (!llvm::isa<llvm::ConstantAggregateZero>(op) &&
                  !llvm::isa<llvm::UndefValue>(op) && !llvm::isa<llvm::PoisonValue>(op)) {
                prod_ok = false;
              }
            } else if (poisoned.count(op) || !roles.count(op) ||
                       roles[op].use != info.use || roles[op].elem_bits != info.elem_bits) {
              prod_ok = false;
            }
          }
        }
      }
      if (!prod_ok) {
        mark_poison(v);
        continue;
      }

      /* Every reachable user must be compatible with native cooperative matrix SSA values. */
      for (const llvm::User *usr : v->users()) {
        auto *ui = llvm::dyn_cast<llvm::Instruction>(usr);
        if (!ui || !reachable.count(ui->getParent())) continue;
        llvm::StringRef uname;
        if (const llvm::CallInst *uci = is_mat_call(ui, uname)) {
          if (uname.starts_with("air.simdgroup_matrix_8x8_store")) {
            ParsedMatMemArgs ma;
            if (!parse_mat_mem_args(const_cast<llvm::CallInst *>(uci), true, ma) ||
                !is_coop_mem_ptr_compatible(ma.ptr_v, info.elem_bits) ||
                !ma.has_const_layout) {
              mark_poison(v);
              break;
            }
            continue;
          }
          if (uname.starts_with("air.simdgroup_matrix_8x8_multiply")) {
            if (poisoned.count(uci)) {
              mark_poison(v);
              break;
            }
            continue;
          }
          mark_poison(v);
          break;
        } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(ui)) {
          uint32_t midx = 0;
          if (si->getValueOperand() != v || !trace_mat_alloca(si->getPointerOperand(), midx) ||
              poisoned_allocas.count(midx) || !alloca_roles.count(midx) ||
              alloca_roles[midx].use != info.use || alloca_roles[midx].elem_bits != info.elem_bits) {
            mark_poison(v);
            break;
          }
        } else if (llvm::isa<llvm::PHINode>(ui) || llvm::isa<llvm::SelectInst>(ui)) {
          if (poisoned.count(ui) || !roles.count(ui) || roles[ui].use != info.use) {
            mark_poison(v);
            break;
          }
        } else {
          mark_poison(v);
          break;
        }
      }
    }

    /* Propagate poisoning back through MMA calls and MatAllocas so groups fall back consistently. */
    for (llvm::BasicBlock *bb : order) {
      for (llvm::Instruction &inst : *bb) {
        llvm::StringRef cname;
        if (const llvm::CallInst *ci = is_mat_call(&inst, cname)) {
          if (cname.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate") && ci->arg_size() >= 3) {
            if (poisoned.count(ci) || poisoned.count(ci->getArgOperand(0)) ||
                poisoned.count(ci->getArgOperand(1)) || poisoned.count(ci->getArgOperand(2))) {
              mark_poison(ci);
              mark_poison(ci->getArgOperand(0));
              mark_poison(ci->getArgOperand(1));
              mark_poison(ci->getArgOperand(2));
            }
          } else if (cname.starts_with("air.simdgroup_matrix_8x8_multiply") && ci->arg_size() >= 2) {
            if (poisoned.count(ci) || poisoned.count(ci->getArgOperand(0)) ||
                poisoned.count(ci->getArgOperand(1))) {
              mark_poison(ci);
              mark_poison(ci->getArgOperand(0));
              mark_poison(ci->getArgOperand(1));
            }
          }
        } else if (!mat_allocas.empty()) {
          if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
            uint32_t midx = 0;
            if (trace_mat_alloca(li->getPointerOperand(), midx)) {
              if (poisoned.count(li)) mark_alloca_poison(midx);
              else if (poisoned_allocas.count(midx)) mark_poison(li);
            }
          } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
            uint32_t midx = 0;
            if (trace_mat_alloca(si->getPointerOperand(), midx)) {
              const llvm::Value *sv = si->getValueOperand();
              if (poisoned.count(sv)) mark_alloca_poison(midx);
              else if (poisoned_allocas.count(midx)) mark_poison(sv);
            }
          }
        }
      }
    }
  }

  /* Only enable SPV_KHR_cooperative_matrix when at least one MMA call survived unpoisoned. */
  bool any_mma_survived = false;
  for (const auto &kv : roles) {
    if (poisoned.count(kv.first)) continue;
    if (auto *ci = llvm::dyn_cast<llvm::CallInst>(kv.first)) {
      if (ci->getCalledFunction() &&
          ci->getCalledFunction()->getName().starts_with("air.simdgroup_matrix_8x8_multiply")) {
        any_mma_survived = true;
        break;
      }
    }
  }
  if (!any_mma_survived) return;

  for (const auto &kv : roles) {
    if (!poisoned.count(kv.first)) {
      coop_mat_vals[kv.first] = kv.second;
    }
  }
  for (const auto &kv : alloca_roles) {
    if (!poisoned_allocas.count(kv.first) && kv.first < mat_allocas.size()) {
      mat_allocas[kv.first].is_coop = true;
      mat_allocas[kv.first].coop_use = kv.second.use;
    }
  }
}

bool Compiler::materialize_mat_allocas() {
  for (auto &ma : mat_allocas) {
    uint32_t tile_ty = ma.is_coop ? spv.get_coop_matrix_type(ma.elem_bits, ma.coop_use)
                                  : get_mat_fallback_vec_type(ma.elem_bits);
    if (!tile_ty) return false;
    ma.tile_spv_ty = tile_ty;
    ma.ptr_tile_ty = spv.get_ptr(spv::StorageClassFunction, tile_ty);
    if (!ma.ptr_tile_ty) return false;
    ma.var_id = spv.alloc_id();
    if (ma.total_tiles == 1u) {
      spv.emit_op(spv.entry_vars, spv::OpVariable,
                  {ma.ptr_tile_ty, ma.var_id, static_cast<uint32_t>(spv::StorageClassFunction)});
    } else {
      uint32_t arr_ty = spv.get_array(tile_ty, ma.total_tiles);
      uint32_t ptr_arr = spv.get_ptr(spv::StorageClassFunction, arr_ty);
      if (!arr_ty || !ptr_arr) return false;
      spv.emit_op(spv.entry_vars, spv::OpVariable,
                  {ptr_arr, ma.var_id, static_cast<uint32_t>(spv::StorageClassFunction)});
    }
  }
  return spv.error.empty();
}

bool Compiler::emit_vec2_u32_lanes(llvm::Value *vec_v, const Vec2IntLanes &lanes,
                         uint32_t &out_x, uint32_t &out_y, bool &is_zero) {
  is_zero = false;
  if (!vec_v) {
    out_x = spv.get_const_u32(0u);
    out_y = spv.get_const_u32(0u);
    is_zero = true;
    return true;
  }
  if (lanes.static_decomposed) {
    if (lanes.has_c0 && lanes.has_c1 && lanes.c0 == 0 && lanes.c1 == 0) {
      out_x = spv.get_const_u32(0u);
      out_y = spv.get_const_u32(0u);
      is_zero = true;
      return true;
    }
    out_x = lanes.has_c0 ? spv.get_const_u32(static_cast<uint32_t>(lanes.c0))
                         : (lanes.v0 ? get_index_u32(lanes.v0) : spv.get_const_u32(0u));
    out_y = lanes.has_c1 ? spv.get_const_u32(static_cast<uint32_t>(lanes.c1))
                         : (lanes.v1 ? get_index_u32(lanes.v1) : spv.get_const_u32(0u));
    return out_x != 0 && out_y != 0;
  }
  auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(vec_v->getType());
  if (!vt || vt->getNumElements() != 2u || !vt->getElementType()->isIntegerTy()) {
    return spv.fail("unsupported simdgroup_matrix vector operand type");
  }
  uint32_t u32 = spv.get_int(32);
  uint32_t ov = get_val(vec_v);
  if (!ov) return false;
  uint32_t ety_spv = spv.map_llvm_type(vt->getElementType());
  if (!ety_spv) return false;
  uint32_t rx = spv.alloc_id(), ry = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpCompositeExtract, {ety_spv, rx, ov, 0u});
  spv.emit_op(cur_body, spv::OpCompositeExtract, {ety_spv, ry, ov, 1u});
  if (vt->getElementType()->isIntegerTy(32)) {
    out_x = rx;
    out_y = ry;
  } else {
    out_x = spv.alloc_id();
    out_y = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {u32, out_x, rx});
    spv.emit_op(cur_body, spv::OpUConvert, {u32, out_y, ry});
  }
  return spv.error.empty();
}

uint32_t Compiler::emit_coop_elem_ptr_single(const PtrInfo &p,
                                   uint32_t elem_bytes,
                                   uint32_t metal_stride_id,
                                   uint32_t ox,
                                   uint32_t oy,
                                   bool origin_zero,
                                   bool transpose,
                                   uint32_t &out_spv_stride_id) {
  if (p.kind != PtrKind::Buffer && p.kind != PtrKind::Workgroup) {
    spv.fail("cooperative matrix pointer must reference StorageBuffer or Workgroup memory");
    return 0;
  }
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind backing = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(p, var_id, ptr_elem_ty, backing, is_ssbo)) return 0;
  uint32_t pointee_bytes = elem_size_bytes(backing);
  if (pointee_bytes == 0 || pointee_bytes > elem_bytes || (elem_bytes % pointee_bytes) != 0) {
    spv.fail("incompatible backing element size for cooperative matrix memory access");
    return 0;
  }
  uint32_t scale = elem_bytes / pointee_bytes;
  uint32_t pointee_shift = (pointee_bytes == 1u) ? 0u : (pointee_bytes == 2u ? 1u : 2u);
  out_spv_stride_id = emit_u32_mul_const(metal_stride_id, scale);
  uint32_t elem_idx = materialize_elem_idx(p, pointee_shift);
  if (!elem_idx) return 0;
  if (!origin_zero) {
    uint32_t u32 = spv.get_int(32);
    uint32_t major = transpose ? ox : oy;
    uint32_t minor = transpose ? oy : ox;
    uint32_t row_off = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpIMul, {u32, row_off, major, metal_stride_id});
    uint32_t mat_delta = emit_u32_add(row_off, minor);
    elem_idx = emit_u32_add(elem_idx, emit_u32_mul_const(mat_delta, scale));
  }
  return emit_elem_ptr(p, elem_idx);
}

uint32_t Compiler::emit_sg32_lane_id() {
  uint32_t u32 = spv.get_int(32);
  if (spv.hw_caps.subgroup_size == 16u) {
    uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
    if (!lvar) return 0;
    uint32_t lid = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, lid, lvar});
    uint32_t lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, lane, lid, spv.get_const_u32(31u)});
    return lane;
  }
  uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
  if (!svar) return 0;
  uint32_t hw_lane = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
  if (spv.hw_caps.subgroup_size > 32u) {
    uint32_t lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, lane, hw_lane, spv.get_const_u32(31u)});
    return lane;
  }
  return hw_lane;
}

uint32_t Compiler::emit_mat_fallback_shuffle(uint32_t val_id, llvm::Type *elem_ty, uint32_t lane_id) {
  uint32_t elem_spv = spv.map_llvm_type(elem_ty);
  if (!elem_spv) return 0;
  if (spv.hw_caps.subgroup_size == 16u) {
    uint32_t max_wg_budget = spv.hw_caps.max_workgroup_memory
                                 ? std::min(spv.hw_caps.max_workgroup_memory, kMaxWorkgroupBytes)
                                 : kMaxWorkgroupBytes;
    uint32_t u32 = spv.get_int(32);
    uint32_t f32 = spv.get_float(32);
    uint32_t bty = spv.get_bool();
    uint32_t work_val = val_id;
    if (elem_ty->isHalfTy()) {
      work_val = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {f32, work_val, val_id});
    }
    uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
    if (!lvar) return 0;
    uint32_t raw_lid = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, raw_lid, lvar});
    uint32_t lid = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, lid, raw_lid, spv.get_const_u32(1023u)});
    uint32_t base = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, lid, spv.get_const_u32(~31u & 1023u)});
    uint32_t ptr_ty = 0;
    uint32_t scratch = spv.get_sg32_shuf_scratch(true, wg_bytes_used, max_wg_budget, &ptr_ty);
    if (!scratch) return 0;
    uint32_t st_ptr = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpAccessChain, {ptr_ty, st_ptr, scratch, lid});
    spv.emit_op(cur_body, spv::OpStore, {st_ptr, work_val});
    uint32_t sem = static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) |
                   static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask);
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(sem)});
    uint32_t tlane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, tlane, lane_id, spv.get_const_u32(31u)});
    uint32_t target_idx = emit_u32_add(base, tlane);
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
    spv.emit_op(cur_body, spv::OpLoad, {f32, res, ld_ptr});
    spv.emit_op(cur_body, spv::OpControlBarrier,
                {spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(static_cast<uint32_t>(spv::ScopeWorkgroup)),
                 spv.get_const_u32(sem)});
    if (elem_ty->isHalfTy()) {
      uint32_t h = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {elem_spv, h, res});
      res = h;
    }
    return res;
  }
  uint32_t req_ops = AIR2SPV_SUBGROUP_BASIC | AIR2SPV_SUBGROUP_SHUFFLE;
  if ((spv.hw_caps.subgroup_ops & req_ops) != req_ops) {
    spv.fail("simdgroup_matrix fallback requires subgroup shuffle capability");
    return 0;
  }
  spv.caps.insert(spv::CapabilityGroupNonUniform);
  spv.caps.insert(spv::CapabilityGroupNonUniformShuffle);
  uint32_t target_lane = lane_id;
  if (spv.hw_caps.subgroup_size > 32u) {
    uint32_t u32 = spv.get_int(32);
    uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
    if (!svar) return 0;
    uint32_t hw_lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
    uint32_t base = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, base, hw_lane, spv.get_const_u32(~31u)});
    uint32_t t32 = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, t32, lane_id, spv.get_const_u32(31u)});
    target_lane = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, target_lane, base, t32});
  }
  if (elem_ty->isHalfTy() && !spv.hw_caps.has_subgroup_extended_types) {
    uint32_t f32 = spv.get_float(32);
    uint32_t wf = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpFConvert, {f32, wf, val_id});
    uint32_t shuf = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpGroupNonUniformShuffle,
                {f32, shuf, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)),
                 wf, target_lane});
    uint32_t h = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpFConvert, {elem_spv, h, shuf});
    return h;
  }
  uint32_t id = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpGroupNonUniformShuffle,
              {elem_spv, id, spv.get_const_u32(static_cast<uint32_t>(spv::ScopeSubgroup)),
               val_id, target_lane});
  return id;
}

bool Compiler::emit_simdgroup_matrix_call(llvm::CallInst *ci, llvm::StringRef name) {
  uint32_t u32 = spv.get_int(32);

  /* 1. air.simdgroup_matrix_8x8_create / fill / init_filled */
  if (name.starts_with("air.simdgroup_matrix_8x8_create") ||
      name.starts_with("air.simdgroup_matrix_8x8_fill") ||
      name.starts_with("air.simdgroup_matrix_8x8_init_filled")) {
    if (ci->arg_size() < 1) return spv.fail("missing simdgroup_matrix create scalar arg");
    uint32_t elem_bits = get_simdgroup_mat_elem_bits(ci->getType());
    if (!elem_bits) return spv.fail("unsupported simdgroup_matrix create result type");
    uint32_t scalar_id = get_val(ci->getArgOperand(0));
    if (!scalar_id) return false;
    auto cmit = coop_mat_vals.find(ci);
    if (cmit != coop_mat_vals.end()) {
      uint32_t cmat_ty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      if (!cmat_ty) return false;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeConstruct, {cmat_ty, id, scalar_id});
      val_map[ci] = id;
      return spv.error.empty();
    }
    uint32_t vec_ty = get_mat_fallback_vec_type(elem_bits);
    if (!vec_ty) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeConstruct, {vec_ty, id, scalar_id, scalar_id});
    val_map[ci] = id;
    return spv.error.empty();
  }

  auto emit_fallback_mat_elem_ptr = [&](const PtrInfo &base_ptr,
                                        const ParsedMatMemArgs &ma,
                                        uint32_t elem_bytes,
                                        uint32_t row,
                                        uint32_t col,
                                        uint32_t ox,
                                        uint32_t oy,
                                        bool origin_zero,
                                        uint32_t m3_stride,
                                        uint32_t m3_trans,
                                        uint32_t m4_col_stride,
                                        uint32_t m4_row_stride) -> PtrInfo {
    uint32_t elem_off = 0;
    if (ma.is_metal4) {
      uint32_t r = origin_zero ? row : emit_u32_add(row, oy);
      uint32_t c = origin_zero ? col : emit_u32_add(col, ox);
      uint32_t r_off = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {u32, r_off, r, m4_row_stride});
      uint32_t c_off = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {u32, c_off, c, m4_col_stride});
      elem_off = emit_u32_add(r_off, c_off);
    } else {
      uint32_t eff_r = spv.alloc_id(), eff_c = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, eff_r, m3_trans, col, row});
      spv.emit_op(cur_body, spv::OpSelect, {u32, eff_c, m3_trans, row, col});
      if (!origin_zero) {
        eff_r = emit_u32_add(eff_r, oy);
        eff_c = emit_u32_add(eff_c, ox);
      }
      uint32_t r_off = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpIMul, {u32, r_off, eff_r, m3_stride});
      elem_off = emit_u32_add(r_off, eff_c);
    }
    uint32_t byte_delta = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpShiftLeftLogical,
                {u32, byte_delta, elem_off, spv.get_const_u32(elem_bytes == 2u ? 1u : 2u)});
    uint32_t full_off = emit_u32_add(materialize_byte_off(base_ptr.primary_arm()), byte_delta);
    return base_ptr.is_dual()
               ? PtrInfo{base_ptr.kind, base_ptr.base_id, full_off, 0, 0,
                         base_ptr.sel_cond_id, base_ptr.alt_kind, base_ptr.alt_base_id,
                         emit_u32_add(materialize_byte_off(base_ptr.alt_arm()), byte_delta)}
               : PtrInfo{base_ptr.kind, base_ptr.base_id, full_off, 0, 0};
  };

  /* 2. air.simdgroup_matrix_8x8_load */
  if (name.starts_with("air.simdgroup_matrix_8x8_load")) {
    ParsedMatMemArgs ma;
    if (!parse_mat_mem_args(ci, false, ma)) {
      return spv.fail("malformed air.simdgroup_matrix_8x8_load arguments");
    }
    uint32_t elem_bits = get_simdgroup_mat_elem_bits(ci->getType());
    if (!elem_bits) return spv.fail("unsupported simdgroup_matrix_8x8_load result type");
    uint32_t elem_bytes = elem_bits / 8u;

    auto cmit = coop_mat_vals.find(ci);
    if (cmit != coop_mat_vals.end()) {
      bool transpose = ma.const_transpose;
      uint32_t metal_stride_id = 0;
      if (ma.is_metal4) {
        uint32_t cs = 0, rs = 0;
        bool sz = false;
        if (!emit_vec2_u32_lanes(ma.strides_vec_v, ma.strides_lanes, cs, rs, sz)) return false;
        metal_stride_id = transpose ? cs : rs;
      } else {
        metal_stride_id = get_index_u32(ma.stride_v);
      }
      if (!metal_stride_id) return false;
      uint32_t ox = 0, oy = 0;
      bool origin_zero = true;
      if (ma.origin_v) {
        Vec2IntLanes olanes = extract_vec2_int_lanes(ma.origin_v);
        if (!emit_vec2_u32_lanes(ma.origin_v, olanes, ox, oy, origin_zero)) return false;
      }
      uint32_t cmat_ty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      if (!cmat_ty) return false;
      uint32_t layout_id = spv.get_const_u32(
          transpose ? static_cast<uint32_t>(spv::CooperativeMatrixLayoutColumnMajorKHR)
                    : static_cast<uint32_t>(spv::CooperativeMatrixLayoutRowMajorKHR));
      PtrInfo base_p = resolve_ptr(ma.ptr_v);
      if (base_p.kind == PtrKind::Invalid) return false;
      if (!base_p.is_dual()) {
        uint32_t spv_stride_id = 0;
        uint32_t ep = emit_coop_elem_ptr_single(base_p, elem_bytes, metal_stride_id, ox, oy,
                                                origin_zero, transpose, spv_stride_id);
        if (!ep) return false;
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpCooperativeMatrixLoadKHR,
                    {cmat_ty, id, ep, layout_id, spv_stride_id});
        val_map[ci] = id;
        return spv.error.empty();
      }
      if (cur_bb && merges.count(cur_bb) && merges[cur_bb].is_loop) {
        return spv.fail("two-buffer cooperative matrix load inside loop header not supported");
      }
      uint32_t then_lbl = spv.alloc_id();
      uint32_t else_lbl = spv.alloc_id();
      uint32_t merge_lbl = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelectionMerge, {merge_lbl, 0u});
      spv.emit_op(cur_body, spv::OpBranchConditional, {base_p.sel_cond_id, then_lbl, else_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {then_lbl});
      cur_exit_label = then_lbl;
      uint32_t stride0 = 0;
      uint32_t ep0 = emit_coop_elem_ptr_single(base_p.primary_arm(), elem_bytes, metal_stride_id,
                                               ox, oy, origin_zero, transpose, stride0);
      if (!ep0) return false;
      uint32_t v_true = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCooperativeMatrixLoadKHR,
                  {cmat_ty, v_true, ep0, layout_id, stride0});
      uint32_t then_exit = cur_exit_label;
      spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {else_lbl});
      cur_exit_label = else_lbl;
      uint32_t stride1 = 0;
      uint32_t ep1 = emit_coop_elem_ptr_single(base_p.alt_arm(), elem_bytes, metal_stride_id,
                                               ox, oy, origin_zero, transpose, stride1);
      if (!ep1) return false;
      uint32_t v_false = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCooperativeMatrixLoadKHR,
                  {cmat_ty, v_false, ep1, layout_id, stride1});
      uint32_t else_exit = cur_exit_label;
      spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {merge_lbl});
      cur_exit_label = merge_lbl;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpPhi,
                  {cmat_ty, id, v_true, then_exit, v_false, else_exit});
      val_map[ci] = id;
      return spv.error.empty();
    }

    /* Bit-exact subgroup/register fallback: 32 lanes x 2 elements (row = lane/4, col = (lane%4)*2 + e). */
    PtrInfo base_ptr = resolve_ptr(ma.ptr_v);
    if (base_ptr.kind == PtrKind::Invalid) return false;
    uint32_t lane = emit_sg32_lane_id();
    if (!lane) return false;
    uint32_t row = emit_u32_shr_const(lane, 2u);
    uint32_t col_grp = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, col_grp, lane, spv.get_const_u32(3u)});
    uint32_t col0 = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, col0, col_grp, spv.get_const_u32(1u)});

    uint32_t m3_stride = 0, m3_trans = 0, m4_cs = 0, m4_rs = 0;
    if (ma.is_metal4) {
      bool sz = false;
      if (!emit_vec2_u32_lanes(ma.strides_vec_v, ma.strides_lanes, m4_cs, m4_rs, sz)) return false;
    } else {
      m3_stride = get_index_u32(ma.stride_v);
      m3_trans = ma.transpose_v ? get_val(ma.transpose_v) : spv.get_const_bool(false);
      if (!m3_stride || !m3_trans) return false;
    }
    uint32_t ox = 0, oy = 0;
    bool origin_zero = true;
    if (ma.origin_v) {
      Vec2IntLanes olanes = extract_vec2_int_lanes(ma.origin_v);
      if (!emit_vec2_u32_lanes(ma.origin_v, olanes, ox, oy, origin_zero)) return false;
    }
    llvm::Type *elem_ty = llvm::cast<llvm::FixedVectorType>(ci->getType())->getElementType();
    uint32_t vals[2] = {0, 0};
    for (uint32_t e = 0; e < 2u; e++) {
      uint32_t col = e == 0 ? col0 : emit_u32_add(col0, spv.get_const_u32(1u));
      PtrInfo ep = emit_fallback_mat_elem_ptr(base_ptr, ma, elem_bytes, row, col, ox, oy,
                                              origin_zero, m3_stride, m3_trans, m4_cs, m4_rs);
      vals[e] = emit_mem_load_ptr(ep, elem_ty);
      if (!vals[e]) return false;
    }
    uint32_t vec_ty = get_mat_fallback_vec_type(elem_bits);
    if (!vec_ty) return false;
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeConstruct, {vec_ty, id, vals[0], vals[1]});
    val_map[ci] = id;
    return spv.error.empty();
  }

  /* 3. air.simdgroup_matrix_8x8_store */
  if (name.starts_with("air.simdgroup_matrix_8x8_store")) {
    ParsedMatMemArgs ma;
    if (!parse_mat_mem_args(ci, true, ma)) {
      return spv.fail("malformed air.simdgroup_matrix_8x8_store arguments");
    }
    llvm::Value *mat_v = ci->getArgOperand(0);
    uint32_t elem_bits = get_simdgroup_mat_elem_bits(mat_v->getType());
    if (!elem_bits) return spv.fail("unsupported simdgroup_matrix_8x8_store value type");
    uint32_t elem_bytes = elem_bits / 8u;

    auto cmit = coop_mat_vals.find(mat_v);
    if (cmit != coop_mat_vals.end()) {
      uint32_t cmat_ty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      if (!cmat_ty) return false;
      uint32_t mat_id = get_mat_operand_val(mat_v, cmat_ty);
      if (!mat_id) return false;
      bool transpose = ma.const_transpose;
      uint32_t metal_stride_id = 0;
      if (ma.is_metal4) {
        uint32_t cs = 0, rs = 0;
        bool sz = false;
        if (!emit_vec2_u32_lanes(ma.strides_vec_v, ma.strides_lanes, cs, rs, sz)) return false;
        metal_stride_id = transpose ? cs : rs;
      } else {
        metal_stride_id = get_index_u32(ma.stride_v);
      }
      if (!metal_stride_id) return false;
      uint32_t ox = 0, oy = 0;
      bool origin_zero = true;
      if (ma.origin_v) {
        Vec2IntLanes olanes = extract_vec2_int_lanes(ma.origin_v);
        if (!emit_vec2_u32_lanes(ma.origin_v, olanes, ox, oy, origin_zero)) return false;
      }
      uint32_t layout_id = spv.get_const_u32(
          transpose ? static_cast<uint32_t>(spv::CooperativeMatrixLayoutColumnMajorKHR)
                    : static_cast<uint32_t>(spv::CooperativeMatrixLayoutRowMajorKHR));
      PtrInfo base_p = resolve_ptr(ma.ptr_v);
      if (base_p.kind == PtrKind::Invalid) return false;
      if (is_ptr_readonly(base_p)) {
        return spv.fail("simdgroup_matrix_8x8_store to readonly buffer");
      }
      if (!base_p.is_dual()) {
        uint32_t spv_stride_id = 0;
        uint32_t ep = emit_coop_elem_ptr_single(base_p, elem_bytes, metal_stride_id, ox, oy,
                                                origin_zero, transpose, spv_stride_id);
        if (!ep) return false;
        spv.emit_op(cur_body, spv::OpCooperativeMatrixStoreKHR,
                    {ep, mat_id, layout_id, spv_stride_id});
        return spv.error.empty();
      }
      if (cur_bb && merges.count(cur_bb) && merges[cur_bb].is_loop) {
        return spv.fail("two-buffer cooperative matrix store inside loop header not supported");
      }
      uint32_t then_lbl = spv.alloc_id();
      uint32_t else_lbl = spv.alloc_id();
      uint32_t merge_lbl = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelectionMerge, {merge_lbl, 0u});
      spv.emit_op(cur_body, spv::OpBranchConditional, {base_p.sel_cond_id, then_lbl, else_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {then_lbl});
      cur_exit_label = then_lbl;
      uint32_t stride0 = 0;
      uint32_t ep0 = emit_coop_elem_ptr_single(base_p.primary_arm(), elem_bytes, metal_stride_id,
                                               ox, oy, origin_zero, transpose, stride0);
      if (!ep0) return false;
      spv.emit_op(cur_body, spv::OpCooperativeMatrixStoreKHR,
                  {ep0, mat_id, layout_id, stride0});
      spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {else_lbl});
      cur_exit_label = else_lbl;
      uint32_t stride1 = 0;
      uint32_t ep1 = emit_coop_elem_ptr_single(base_p.alt_arm(), elem_bytes, metal_stride_id,
                                               ox, oy, origin_zero, transpose, stride1);
      if (!ep1) return false;
      spv.emit_op(cur_body, spv::OpCooperativeMatrixStoreKHR,
                  {ep1, mat_id, layout_id, stride1});
      spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
      spv.emit_op(cur_body, spv::OpLabel, {merge_lbl});
      cur_exit_label = merge_lbl;
      return spv.error.empty();
    }

    /* Bit-exact subgroup/register fallback store. */
    uint32_t vec_ty = get_mat_fallback_vec_type(elem_bits);
    if (!vec_ty) return false;
    uint32_t mat_id = get_mat_operand_val(mat_v, vec_ty);
    if (!mat_id) return false;
    PtrInfo base_ptr = resolve_ptr(ma.ptr_v);
    if (base_ptr.kind == PtrKind::Invalid) return false;
    if (is_ptr_readonly(base_ptr)) return spv.fail("simdgroup_matrix_8x8_store to readonly buffer");
    uint32_t lane = emit_sg32_lane_id();
    if (!lane) return false;
    uint32_t row = emit_u32_shr_const(lane, 2u);
    uint32_t col_grp = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, col_grp, lane, spv.get_const_u32(3u)});
    uint32_t col0 = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, col0, col_grp, spv.get_const_u32(1u)});

    uint32_t m3_stride = 0, m3_trans = 0, m4_cs = 0, m4_rs = 0;
    if (ma.is_metal4) {
      bool sz = false;
      if (!emit_vec2_u32_lanes(ma.strides_vec_v, ma.strides_lanes, m4_cs, m4_rs, sz)) return false;
    } else {
      m3_stride = get_index_u32(ma.stride_v);
      m3_trans = ma.transpose_v ? get_val(ma.transpose_v) : spv.get_const_bool(false);
      if (!m3_stride || !m3_trans) return false;
    }
    uint32_t ox = 0, oy = 0;
    bool origin_zero = true;
    if (ma.origin_v) {
      Vec2IntLanes olanes = extract_vec2_int_lanes(ma.origin_v);
      if (!emit_vec2_u32_lanes(ma.origin_v, olanes, ox, oy, origin_zero)) return false;
    }
    llvm::Type *elem_ty = llvm::cast<llvm::FixedVectorType>(mat_v->getType())->getElementType();
    uint32_t elem_spv = spv.map_llvm_type(elem_ty);
    if (!elem_spv) return false;
    for (uint32_t e = 0; e < 2u; e++) {
      uint32_t ev = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {elem_spv, ev, mat_id, e});
      uint32_t col = e == 0 ? col0 : emit_u32_add(col0, spv.get_const_u32(1u));
      PtrInfo ep = emit_fallback_mat_elem_ptr(base_ptr, ma, elem_bytes, row, col, ox, oy,
                                              origin_zero, m3_stride, m3_trans, m4_cs, m4_rs);
      if (!emit_mem_store_ptr(ep, elem_ty, ev)) return false;
    }
    return spv.error.empty();
  }

  /* 4. air.simdgroup_matrix_8x8_multiply_accumulate / multiply */
  if (name.starts_with("air.simdgroup_matrix_8x8_multiply")) {
    bool is_mac = name.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate");
    if (ci->arg_size() < (is_mac ? 3u : 2u)) {
      return spv.fail("missing air.simdgroup_matrix_8x8_multiply arguments");
    }
    uint32_t a_bits = get_simdgroup_mat_elem_bits(ci->getArgOperand(0)->getType());
    uint32_t b_bits = get_simdgroup_mat_elem_bits(ci->getArgOperand(1)->getType());
    uint32_t d_bits = get_simdgroup_mat_elem_bits(ci->getType());
    if (!a_bits || !b_bits || !d_bits) {
      return spv.fail("unsupported simdgroup_matrix_8x8_multiply operand or result type");
    }

    auto cmit = coop_mat_vals.find(ci);
    if (cmit != coop_mat_vals.end()) {
      uint32_t a_ty = spv.get_coop_matrix_type(
          a_bits, static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixAKHR));
      uint32_t b_ty = spv.get_coop_matrix_type(
          b_bits, static_cast<uint32_t>(spv::CooperativeMatrixUseMatrixBKHR));
      uint32_t cmat_ty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      if (!a_ty || !b_ty || !cmat_ty) return false;
      uint32_t a_id = get_mat_operand_val(ci->getArgOperand(0), a_ty);
      uint32_t b_id = get_mat_operand_val(ci->getArgOperand(1), b_ty);
      if (!a_id || !b_id) return false;
      uint32_t c_id = is_mac ? get_mat_operand_val(ci->getArgOperand(2), cmat_ty)
                             : spv.get_null(cmat_ty);
      if (!c_id) return false;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCooperativeMatrixMulAddKHR, {cmat_ty, id, a_id, b_id, c_id});
      val_map[ci] = id;
      return spv.error.empty();
    }

    /* Bit-exact subgroup/register 8x8 MMA fallback using subgroup shuffle + GLSL Fma. */
    uint32_t a_vec_ty = get_mat_fallback_vec_type(a_bits);
    uint32_t b_vec_ty = get_mat_fallback_vec_type(b_bits);
    uint32_t d_vec_ty = get_mat_fallback_vec_type(d_bits);
    if (!a_vec_ty || !b_vec_ty || !d_vec_ty) return false;
    uint32_t a_id = get_mat_operand_val(ci->getArgOperand(0), a_vec_ty);
    uint32_t b_id = get_mat_operand_val(ci->getArgOperand(1), b_vec_ty);
    if (!a_id || !b_id) return false;

    llvm::Type *a_et = llvm::cast<llvm::FixedVectorType>(ci->getArgOperand(0)->getType())->getElementType();
    llvm::Type *b_et = llvm::cast<llvm::FixedVectorType>(ci->getArgOperand(1)->getType())->getElementType();
    llvm::Type *d_et = llvm::cast<llvm::FixedVectorType>(ci->getType())->getElementType();
    uint32_t a_spv = spv.map_llvm_type(a_et);
    uint32_t b_spv = spv.map_llvm_type(b_et);
    uint32_t d_spv = spv.map_llvm_type(d_et);
    if (!a_spv || !b_spv || !d_spv) return false;

    uint32_t a0 = spv.alloc_id(), a1 = spv.alloc_id();
    uint32_t b0 = spv.alloc_id(), b1 = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeExtract, {a_spv, a0, a_id, 0u});
    spv.emit_op(cur_body, spv::OpCompositeExtract, {a_spv, a1, a_id, 1u});
    spv.emit_op(cur_body, spv::OpCompositeExtract, {b_spv, b0, b_id, 0u});
    spv.emit_op(cur_body, spv::OpCompositeExtract, {b_spv, b1, b_id, 1u});

    uint32_t acc0 = 0, acc1 = 0;
    if (is_mac) {
      uint32_t c_id = get_mat_operand_val(ci->getArgOperand(2), d_vec_ty);
      if (!c_id) return false;
      acc0 = spv.alloc_id();
      acc1 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {d_spv, acc0, c_id, 0u});
      spv.emit_op(cur_body, spv::OpCompositeExtract, {d_spv, acc1, c_id, 1u});
    } else {
      uint32_t z = d_et->isHalfTy() ? spv.get_const_fp_bits(16u, 0u) : spv.get_const_f32(0.0f);
      acc0 = z;
      acc1 = z;
    }

    uint32_t lane = emit_sg32_lane_id();
    if (!lane) return false;
    uint32_t row_base = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, row_base, lane, spv.get_const_u32(~3u)});
    uint32_t col_grp = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, col_grp, lane, spv.get_const_u32(3u)});

    for (uint32_t k = 0; k < 8u; k++) {
      uint32_t a_lane = emit_u32_add(row_base, spv.get_const_u32(k >> 1u));
      uint32_t a_val = emit_mat_fallback_shuffle((k & 1u) ? a1 : a0, a_et, a_lane);
      uint32_t b_lane = emit_u32_add(spv.get_const_u32(k << 2u), col_grp);
      uint32_t bk0 = emit_mat_fallback_shuffle(b0, b_et, b_lane);
      uint32_t bk1 = emit_mat_fallback_shuffle(b1, b_et, b_lane);
      if (!a_val || !bk0 || !bk1) return false;
      if (a_et != d_et) {
        uint32_t cv = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFConvert, {d_spv, cv, a_val});
        a_val = cv;
      }
      if (b_et != d_et) {
        uint32_t cv0 = spv.alloc_id(), cv1 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpFConvert, {d_spv, cv0, bk0});
        spv.emit_op(cur_body, spv::OpFConvert, {d_spv, cv1, bk1});
        bk0 = cv0;
        bk1 = cv1;
      }
      acc0 = emit_glsl_ext(d_spv, GLSLstd450Fma, {a_val, bk0, acc0});
      acc1 = emit_glsl_ext(d_spv, GLSLstd450Fma, {a_val, bk1, acc1});
    }

    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeConstruct, {d_vec_ty, id, acc0, acc1});
    val_map[ci] = id;
    return spv.error.empty();
  }

  return spv.fail("unsupported air.simdgroup_matrix_8x8 intrinsic: " + name.str());
}

} // namespace air2spv_detail
