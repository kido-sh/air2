/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

bool Compiler::is_zero_ext_u32(const llvm::Value *v) {
  if (!v) return false;
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return ci->getBitWidth() <= 64 && ci->getZExtValue() <= UINT32_MAX;
  }
  if (auto *z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    return z->getOperand(0)->getType()->isIntegerTy() &&
           z->getOperand(0)->getType()->getIntegerBitWidth() <= 32;
  }
  if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
        return c->getBitWidth() <= 64 && c->getZExtValue() <= UINT32_MAX;
      }
      if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
        return c->getBitWidth() <= 64 && c->getZExtValue() <= UINT32_MAX;
      }
    }
  }
  return false;
}

llvm::Value *Compiler::match_sext32_in_i64(const llvm::Instruction *inst) {
  auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
  if (!bo || bo->getOpcode() != llvm::Instruction::AShr) return nullptr;
  auto *c2 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
  uint64_t sh2 = 0;
  if (!c2 || !try_get_u64(c2, sh2) || sh2 != 32u) return nullptr;
  auto *shl = llvm::dyn_cast<llvm::BinaryOperator>(bo->getOperand(0));
  if (!shl || shl->getOpcode() != llvm::Instruction::Shl) return nullptr;
  auto *c1 = llvm::dyn_cast<llvm::ConstantInt>(shl->getOperand(1));
  uint64_t sh1 = 0;
  if (!c1 || !try_get_u64(c1, sh1) || sh1 != 32u) return nullptr;
  return shl->getOperand(0);
}

bool Compiler::match_magic_div_lshr(const llvm::Instruction *inst,
                                 llvm::Value *&mul_a,
                                 llvm::Value *&mul_b,
                                 uint32_t &shift_k) {
  auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(inst);
  if (!bo || bo->getOpcode() != llvm::Instruction::LShr) return false;
  auto *shc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
  uint64_t shv = 0;
  if (!shc || !try_get_u64(shc, shv) || shv < 32u || shv >= 64u) return false;
  auto *mul = llvm::dyn_cast<llvm::BinaryOperator>(bo->getOperand(0));
  if (!mul || mul->getOpcode() != llvm::Instruction::Mul) return false;
  if (!is_zero_ext_u32(mul->getOperand(0)) || !is_zero_ext_u32(mul->getOperand(1))) return false;
  mul_a = mul->getOperand(0);
  mul_b = mul->getOperand(1);
  shift_k = static_cast<uint32_t>(shv);
  return true;
}

void Compiler::compute_narrowed_i64_set(const std::vector<llvm::BasicBlock *> &order) {
  narrowed_i64_set.clear();
  skipped_m4_mat_vec2_insts.clear();
  std::unordered_set<const llvm::BasicBlock *> reachable(order.begin(), order.end());

  /* Identify Metal 4 <2 x i64> insertelement chains consumed exclusively as
     air.simdgroup_matrix_8x8_{load,store} extents/strides/origin operands so their
     scalar i64 inputs can stay narrowed to u32 on non-Int64 GPUs. */
  auto is_m4_mat_vec2_use = [](const llvm::Use &u) -> bool {
    auto *ci = llvm::dyn_cast<llvm::CallInst>(u.getUser());
    if (!ci || !ci->getCalledFunction()) return false;
    llvm::StringRef cn = ci->getCalledFunction()->getName();
    unsigned opno = u.getOperandNo();
    if (cn.starts_with("air.simdgroup_matrix_8x8_load") && ci->arg_size() >= 4u) {
      return opno >= 1u && opno <= 3u;
    }
    if (cn.starts_with("air.simdgroup_matrix_8x8_store") && ci->arg_size() >= 5u) {
      return opno >= 2u && opno <= 4u;
    }
    return false;
  };
  llvm::SmallVector<const llvm::InsertElementInst *, 16> m4_vec2_cands;
  for (llvm::BasicBlock *bb : order) {
    for (llvm::Instruction &inst : *bb) {
      auto *ie = llvm::dyn_cast<llvm::InsertElementInst>(&inst);
      if (!ie) continue;
      auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ie->getType());
      if (!vt || vt->getNumElements() != 2u || !vt->getElementType()->isIntegerTy()) continue;
      auto *idx_c = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
      uint64_t lane = 0;
      if (!idx_c || !try_get_u64(idx_c, lane) || lane > 1u) continue;
      m4_vec2_cands.push_back(ie);
      skipped_m4_mat_vec2_insts.insert(ie);
    }
  }
  if (!m4_vec2_cands.empty()) {
    bool vchanged = true;
    while (vchanged) {
      vchanged = false;
      for (const llvm::InsertElementInst *ie : m4_vec2_cands) {
        if (!skipped_m4_mat_vec2_insts.count(ie)) continue;
        const llvm::Value *base = ie->getOperand(0);
        bool keep = llvm::isa<llvm::Constant>(base) ||
                    (llvm::isa<llvm::Instruction>(base) &&
                     skipped_m4_mat_vec2_insts.count(llvm::cast<llvm::Instruction>(base)));
        if (keep) {
          bool saw_use = false;
          for (const llvm::Use &u : ie->uses()) {
            auto *ui = llvm::dyn_cast<llvm::Instruction>(u.getUser());
            if (!ui || !reachable.count(ui->getParent())) continue;
            saw_use = true;
            if (is_m4_mat_vec2_use(u)) continue;
            if (skipped_m4_mat_vec2_insts.count(ui) && u.getOperandNo() == 0u) continue;
            keep = false;
            break;
          }
          if (!saw_use) keep = false;
        }
        if (!keep) {
          skipped_m4_mat_vec2_insts.erase(ie);
          vchanged = true;
        }
      }
    }
  }

  std::vector<const llvm::Instruction *> cands;
  std::unordered_set<const llvm::Value *> ptr_hi_tainted;
  for (llvm::BasicBlock *bb : order) {
    for (llvm::Instruction &inst : *bb) {
      if (!inst.getType()->isIntegerTy(64) || inst.use_empty()) continue;
      bool ok = llvm::isa<llvm::ZExtInst>(&inst) || llvm::isa<llvm::SExtInst>(&inst) ||
                llvm::isa<llvm::PHINode>(&inst) || llvm::isa<llvm::SelectInst>(&inst);
      if (!spv.hw_caps.has_int64 && llvm::isa<llvm::PtrToIntInst>(&inst)) {
        ok = true;
        ptr_hi_tainted.insert(&inst);
      }
      if (!spv.hw_caps.has_int64 && llvm::isa<llvm::LoadInst>(&inst)) {
        auto *li = llvm::cast<llvm::LoadInst>(&inst);
        auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(li->getPointerOperand()->stripPointerCasts());
        if (!li->isAtomic() && (!gv || !fc_map.count(gv))) {
          ok = true;
        }
      }
      if (!spv.hw_caps.has_int64) {
        if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (llvm::Function *callee = ci->getCalledFunction()) {
            llvm::StringRef cn = callee->getName();
            if (cn == "air.simd_ballot" || cn.starts_with("air.simd_ballot.") ||
                cn == "llvm.ctpop.i64" || cn == "air.popcount.i64") {
              ok = true;
            }
          }
        }
      }
      if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        switch (bo->getOpcode()) {
        case llvm::Instruction::Add:
        case llvm::Instruction::Sub:
        case llvm::Instruction::Mul:
        case llvm::Instruction::Or:
        case llvm::Instruction::And:
          ok = true;
          break;
        case llvm::Instruction::Shl: {
          auto *shc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          uint64_t shv = 0;
          if (shc && try_get_u64(shc, shv)) {
            if (shv < 32u) {
              ok = true;
            } else if (shv == 32u) {
              bool only_sext32 = true;
              for (const llvm::User *u : bo->users()) {
                auto *ui = llvm::dyn_cast<llvm::Instruction>(u);
                if (!ui || !reachable.count(ui->getParent())) continue;
                if (!match_sext32_in_i64(ui)) { only_sext32 = false; break; }
              }
              if (only_sext32) ok = true;
            }
          }
          break;
        }
        case llvm::Instruction::LShr: {
          auto *shc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          uint64_t shv = 0;
          llvm::Value *ma = nullptr, *mb = nullptr;
          uint32_t mk = 0;
          if (!spv.hw_caps.has_int64 && match_magic_div_lshr(bo, ma, mb, mk)) {
            ok = true;
          } else if (shc && try_get_u64(shc, shv) && shv < 32u &&
                     (is_zero_ext_u32(bo->getOperand(0)) ||
                      (!spv.hw_caps.has_int64 && llvm::isa<llvm::LoadInst>(bo->getOperand(0))))) {
            ok = true;
          }
          break;
        }
        case llvm::Instruction::AShr: {
          auto *shc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          uint64_t shv = 0;
          if (match_sext32_in_i64(bo)) {
            ok = true;
          } else if (!spv.hw_caps.has_int64 && shc && try_get_u64(shc, shv) && shv < 32u &&
                     (llvm::isa<llvm::SExtInst>(bo->getOperand(0)) ||
                      llvm::isa<llvm::LoadInst>(bo->getOperand(0)))) {
            ok = true;
          }
          break;
        }
        case llvm::Instruction::UDiv:
        case llvm::Instruction::SDiv:
        case llvm::Instruction::URem:
        case llvm::Instruction::SRem:
        case llvm::Instruction::Xor:
          if (!spv.hw_caps.has_int64) ok = true;
          break;
        default: break;
        }
      }
      if (ok) {
        narrowed_i64_set.insert(&inst);
        cands.push_back(&inst);
      }
    }
  }

  /* Propagate ptrtoint upper-32-bit taint; only And with <= 0xFFFFFFFF clears upper bits. */
  if (!ptr_hi_tainted.empty()) {
    bool tchanged = true;
    while (tchanged) {
      tchanged = false;
      for (const llvm::Instruction *inst : cands) {
        if (ptr_hi_tainted.count(inst)) continue;
        if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
          if (bo->getOpcode() == llvm::Instruction::And) {
            auto *c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
            auto *c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
            if ((c0 && c0->getBitWidth() <= 64 && c0->getZExtValue() <= UINT32_MAX) ||
                (c1 && c1->getBitWidth() <= 64 && c1->getZExtValue() <= UINT32_MAX)) {
              continue;
            }
          }
        }
        for (const llvm::Value *op : inst->operands()) {
          if (ptr_hi_tainted.count(op)) {
            ptr_hi_tainted.insert(inst);
            tchanged = true;
            break;
          }
        }
      }
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (const llvm::Instruction *inst : cands) {
      if (!narrowed_i64_set.count(inst)) continue;
      bool keep = true;
      if (auto *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
        for (unsigned k = 0; k < phi->getNumIncomingValues(); k++) {
          if (!reachable.count(phi->getIncomingBlock(k))) continue;
          const llvm::Value *inc = phi->getIncomingValue(k);
          if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
            if (ci->getBitWidth() <= 64) continue;
            keep = false;
            break;
          }
          if (llvm::isa<llvm::UndefValue>(inc) || llvm::isa<llvm::PoisonValue>(inc)) continue;
          if (narrowed_i64_set.count(inc)) continue;
          keep = false;
          break;
        }
      }
      if (keep) {
        for (const llvm::Use &u : inst->uses()) {
          const llvm::User *usr = u.getUser();
          if (auto *ui = llvm::dyn_cast<llvm::Instruction>(usr)) {
            if (!reachable.count(ui->getParent())) continue;
          }
          if (llvm::isa<llvm::GetElementPtrInst>(usr)) {
            if (u.getOperandNo() == 0) { keep = false; break; }
          } else if (llvm::isa<llvm::ExtractElementInst>(usr)) {
            if (u.getOperandNo() != 1) { keep = false; break; }
          } else if (llvm::isa<llvm::InsertElementInst>(usr)) {
            auto *ie = llvm::cast<llvm::InsertElementInst>(usr);
            if (skipped_m4_mat_vec2_insts.count(ie) && u.getOperandNo() == 1u) {
              continue;
            }
            if (u.getOperandNo() != 2) { keep = false; break; }
          } else if (auto *ci = llvm::dyn_cast<llvm::CallInst>(usr)) {
            if (narrowed_i64_set.count(usr)) continue;
            llvm::Function *callee = ci->getCalledFunction();
            if (callee) {
              llvm::StringRef cn = callee->getName();
              if ((cn.starts_with("air.simdgroup_matrix_8x8_load") && u.getOperandNo() == 1u) ||
                  (cn.starts_with("air.simdgroup_matrix_8x8_store") && u.getOperandNo() == 2u)) {
                continue;
              }
            }
            keep = false;
            break;
          } else if (auto *tr = llvm::dyn_cast<llvm::TruncInst>(usr)) {
            if (tr->getType()->getIntegerBitWidth() > 32) { keep = false; break; }
          } else if (llvm::isa<llvm::IntToPtrInst>(usr)) {
            llvm::Value *ab = nullptr;
            uint32_t am = 0;
            if (!match_aligned_inttoptr(usr, ab, am)) { keep = false; break; }
          } else if (auto *ic = llvm::dyn_cast<llvm::ICmpInst>(usr)) {
            if (spv.hw_caps.has_int64) { keep = false; break; }
            if (ptr_hi_tainted.count(ic->getOperand(0)) ||
                ptr_hi_tainted.count(ic->getOperand(1))) {
              keep = false;
              break;
            }
            auto ok_op = [&](const llvm::Value *v) {
              return narrowed_i64_set.count(v) || llvm::isa<llvm::ConstantInt>(v) ||
                     llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v);
            };
            if (!ok_op(ic->getOperand(0)) || !ok_op(ic->getOperand(1))) { keep = false; break; }
          } else if (narrowed_i64_set.count(usr)) {
            continue;
          } else {
            keep = false;
            break;
          }
        }
      }
      if (!keep) {
        narrowed_i64_set.erase(inst);
        changed = true;
      }
    }
  }
}

bool Compiler::is_i64_index_only(const llvm::Value *v) const {
  return narrowed_i64_set.count(v) != 0;
}

/* Materialize a single i64 index-only instruction in-place as u32 (O(1), dominance-safe). */
uint32_t Compiler::emit_buf_pc_base_off(uint32_t slot) {
  uint32_t raw = emit_pc_load(1u, slot);
  if (slot < kPcBufSlots && buf_sub_off_ids[slot] != 0) {
    uint32_t mask = ~(spv.hw_caps.ssbo_offset_align - 1u);
    uint32_t aligned = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpBitwiseAnd,
                {spv.get_int(32), aligned, raw, spv.get_const_u32(mask)});
    return aligned;
  }
  return raw;
}

bool Compiler::emit_ptr_to_u32_pair(llvm::Value *src_v, uint32_t &off32, uint32_t &hi32) {
  uint32_t u32 = spv.get_int(32);
  off32 = spv.get_const_u32(0u);
  hi32 = spv.get_const_u32(0u);
  if (llvm::isa<llvm::ConstantPointerNull>(src_v) ||
      llvm::isa<llvm::UndefValue>(src_v) || llvm::isa<llvm::PoisonValue>(src_v)) {
    return true;
  }
  PtrInfo p = resolve_ptr(src_v);
  if (p.kind == PtrKind::Invalid || p.is_dual()) {
    return spv.fail("unsupported ptrtoint pointer operand");
  }
  off32 = materialize_byte_off(p);
  if (p.kind == PtrKind::Buffer && p.base_id < kPcBufSlots) {
    hi32 = emit_pc_load(0u, p.base_id);
    off32 = emit_u32_add(emit_buf_pc_base_off(p.base_id), off32);
  } else if (p.kind == PtrKind::Workgroup) {
    hi32 = spv.get_const_u32(kPtrTagTg | p.base_id);
  } else if (p.kind == PtrKind::Function) {
    hi32 = spv.get_const_u32(kPtrTagFn | p.base_id);
  } else if (p.kind == PtrKind::ConstLut) {
    hi32 = spv.get_const_u32(kPtrTagLut | p.base_id);
  }
  uint32_t is_null = get_ptr_is_null(src_v);
  if (is_null != spv.get_const_bool(false)) {
    uint32_t z32 = spv.get_const_u32(0u);
    uint32_t sel_lo = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {u32, sel_lo, is_null, z32, off32});
    uint32_t sel_hi = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {u32, sel_hi, is_null, z32, hi32});
    off32 = sel_lo;
    hi32 = sel_hi;
  }
  return spv.error.empty();
}

uint32_t Compiler::materialize_narrowed_i64(llvm::Instruction *inst) {
  if (auto *p2i = llvm::dyn_cast<llvm::PtrToIntInst>(inst)) {
    uint32_t off32 = 0, hi32 = 0;
    if (!emit_ptr_to_u32_pair(p2i->getOperand(0), off32, hi32)) return 0;
    return off32;
  }
  if (auto *li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
    PtrInfo ptr = resolve_ptr(li->getPointerOperand());
    if (ptr.kind == PtrKind::Invalid || ptr.kind == PtrKind::FuncConst) {
      spv.fail("invalid narrowed i64 load");
      return 0;
    }
    return emit_mem_load_ptr(ptr, llvm::Type::getInt32Ty(mod.getContext()));
  }
  if (auto *z = llvm::dyn_cast<llvm::ZExtInst>(inst)) {
    return get_index_u32(z->getOperand(0));
  }
  if (auto *s = llvm::dyn_cast<llvm::SExtInst>(inst)) {
    llvm::Value *src = s->getOperand(0);
    if (!src->getType()->isIntegerTy()) {
      spv.fail("non-integer sext source in index");
      return 0;
    }
    if (src->getType()->isIntegerTy(32)) return get_val(src);
    uint32_t sv = get_val(src);
    if (!sv) return 0;
    uint32_t u32 = spv.get_int(32);
    uint32_t r = spv.alloc_id();
    if (src->getType()->isIntegerTy(1)) {
      spv.emit_op(cur_body, spv::OpSelect,
                  {u32, r, sv, spv.get_const_u32(UINT32_MAX), spv.get_const_u32(0)});
    } else {
      spv.emit_op(cur_body, spv::OpSConvert, {u32, r, sv});
    }
    return r;
  }
  if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
    uint32_t c = get_val(sel->getCondition());
    uint32_t tv = get_index_u32(sel->getTrueValue());
    uint32_t fv = get_index_u32(sel->getFalseValue());
    if (!c || !tv || !fv) return 0;
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {spv.get_int(32), r, c, tv, fv});
    return r;
  }
  if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
    if (llvm::Value *inner = match_sext32_in_i64(bo)) {
      return get_index_u32(inner);
    }
    if (bo->getOpcode() == llvm::Instruction::Shl) {
      auto *shc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      uint64_t shv = 0;
      if (shc && try_get_u64(shc, shv) && shv >= 32u) {
        return spv.get_const_u32(0u);
      }
    }
    llvm::Value *ma = nullptr, *mb = nullptr;
    uint32_t mk = 0;
    if (match_magic_div_lshr(bo, ma, mb, mk)) {
      uint32_t a32 = get_index_u32(ma);
      uint32_t b32 = get_index_u32(mb);
      if (!a32 || !b32) return 0;
      uint32_t u32 = spv.get_int(32);
      uint32_t pair_ty = spv.alloc_id();
      spv.emit_op(spv.types_consts_vars, spv::OpTypeStruct, {pair_ty, u32, u32});
      uint32_t ext = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUMulExtended, {pair_ty, ext, a32, b32});
      uint32_t hi = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, hi, ext, 1u});
      if (mk == 32u) return hi;
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpShiftRightLogical,
                  {u32, r, hi, spv.get_const_u32(mk - 32u)});
      return r;
    }
    uint32_t a = get_index_u32(bo->getOperand(0));
    uint32_t b = get_index_u32(bo->getOperand(1));
    if (!a || !b) return 0;
    spv::Op op = spv::OpNop;
    switch (bo->getOpcode()) {
    case llvm::Instruction::Add: op = spv::OpIAdd; break;
    case llvm::Instruction::Sub: op = spv::OpISub; break;
    case llvm::Instruction::Mul: op = spv::OpIMul; break;
    case llvm::Instruction::Shl: op = spv::OpShiftLeftLogical; break;
    case llvm::Instruction::LShr: op = spv::OpShiftRightLogical; break;
    case llvm::Instruction::AShr: op = spv::OpShiftRightArithmetic; break;
    case llvm::Instruction::UDiv: op = spv::OpUDiv; break;
    case llvm::Instruction::SDiv: op = spv::OpSDiv; break;
    case llvm::Instruction::URem: op = spv::OpUMod; break;
    case llvm::Instruction::SRem: op = spv::OpSRem; break;
    case llvm::Instruction::Or: op = spv::OpBitwiseOr; break;
    case llvm::Instruction::And: op = spv::OpBitwiseAnd; break;
    case llvm::Instruction::Xor: op = spv::OpBitwiseXor; break;
    default: break;
    }
    if (op == spv::OpNop) {
      spv.fail("unsupported narrowed i64 binary operator");
      return 0;
    }
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, op, {spv.get_int(32), r, a, b});
    return r;
  }
  if (auto *ci = llvm::dyn_cast<llvm::CallInst>(inst)) {
    if (!emit_call(ci)) return 0;
    auto it = val_map.find(ci);
    return (it != val_map.end()) ? it->second : 0;
  }
  spv.fail("unsupported narrowed i64 instruction");
  return 0;
}

/* Obtain a u32 SSA value for GEP/vector/subgroup index expressions (O(1), non-recursive). */
uint32_t Compiler::get_index_u32(llvm::Value *v) {
  if (!v || !v->getType()->isIntegerTy()) {
    spv.fail("non-integer index expression");
    return 0;
  }
  if (auto it = narrowed_i64_vals.find(v); it != narrowed_i64_vals.end()) {
    return it->second;
  }
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    uint64_t val = 0;
    if (!try_get_u64(ci, val)) {
      spv.fail("unsupported integer index width");
      return 0;
    }
    return spv.get_const_u32(static_cast<uint32_t>(val));
  }
  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    return spv.get_undef(spv.get_int(32));
  }
  if (auto *z = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (z->getOperand(0)->getType()->isIntegerTy(32)) return get_val(z->getOperand(0));
  }
  if (auto *s = llvm::dyn_cast<llvm::SExtInst>(v)) {
    if (s->getOperand(0)->getType()->isIntegerTy(32)) return get_val(s->getOperand(0));
  }
  uint32_t raw = get_val(v);
  if (!raw) return 0;
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 32) return raw;
  uint32_t u32 = spv.get_int(32);
  uint32_t res = spv.alloc_id();
  if (bw == 1) {
    spv.emit_op(cur_body, spv::OpSelect,
                {u32, res, raw, spv.get_const_u32(1), spv.get_const_u32(0)});
  } else {
    spv.emit_op(cur_body, spv::OpUConvert, {u32, res, raw});
  }
  return res;
}

uint32_t Compiler::emit_u32_add(uint32_t a, uint32_t b) {
  uint32_t z = spv.get_const_u32(0);
  if (a == z) return b;
  if (b == z) return a;
  uint32_t r = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpIAdd, {spv.get_int(32), r, a, b});
  return r;
}

uint32_t Compiler::emit_u32_mul_const(uint32_t a, uint32_t c) {
  if (c == 0) return spv.get_const_u32(0);
  if (c == 1) return a;
  if ((c & (c - 1u)) == 0) {
    uint32_t shift = 0;
    while ((1u << shift) < c) shift++;
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpShiftLeftLogical,
                {spv.get_int(32), r, a, spv.get_const_u32(shift)});
    return r;
  }
  uint32_t r = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpIMul, {spv.get_int(32), r, a, spv.get_const_u32(c)});
  return r;
}

uint32_t Compiler::emit_u32_shr_const(uint32_t a, uint32_t shift) {
  if (shift == 0) return a;
  if (a == spv.get_const_u32(0)) return a;
  uint32_t r = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpShiftRightLogical,
              {spv.get_int(32), r, a, spv.get_const_u32(shift)});
  return r;
}

uint32_t Compiler::materialize_byte_off(const PtrInfo &p) {
  if (p.idx_id == 0 || p.idx_scale == 0) return p.byte_off_id;
  return emit_u32_add(p.byte_off_id, emit_u32_mul_const(p.idx_id, p.idx_scale));
}

uint32_t Compiler::materialize_elem_idx(const PtrInfo &p, uint32_t shift) {
  uint32_t esz = 1u << shift;
  uint32_t z = spv.get_const_u32(0);
  if (p.byte_off_id == z) {
    if (p.idx_id == 0) return z;
    if (p.idx_scale == esz) return p.idx_id;
    if (p.idx_scale != 0 && (p.idx_scale & (esz - 1u)) == 0) {
      return emit_u32_mul_const(p.idx_id, p.idx_scale >> shift);
    }
  }
  return emit_u32_shr_const(materialize_byte_off(p), shift);
}

PtrInfo Compiler::resolve_ptr(llvm::Value *v, int depth) {
  if (!v || depth > kMaxPtrDepth) {
    spv.fail("pointer expression too deep");
    return {};
  }
  bool cacheable = llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::GlobalVariable>(v) ||
                   llvm::isa<llvm::Instruction>(v);
  if (cacheable) {
    auto it = ptr_map.find(v);
    if (it != ptr_map.end()) return it->second;
  }

  if (auto *arg = llvm::dyn_cast<llvm::Argument>(v)) {
    unsigned idx = arg->getArgNo();
    if (idx < arg_meta.size() && arg_meta[idx].is_buffer) {
      PtrInfo p;
      p.byte_off_id = spv.get_const_u32(0);
      if (arg_meta[idx].addr_space == 1 || arg_meta[idx].addr_space == 2) {
        p.kind = PtrKind::Buffer;
        p.base_id = arg_meta[idx].slot;
        if (p.base_id < 16u && buf_sub_off_ids[p.base_id] != 0) {
          p.byte_off_id = buf_sub_off_ids[p.base_id];
        }
      } else if (arg_meta[idx].addr_space == 3) {
        auto wit = wg_arg_map.find(arg);
        if (wit == wg_arg_map.end()) {
          spv.fail("unregistered threadgroup argument");
          return {};
        }
        p.kind = PtrKind::Workgroup;
        p.base_id = wit->second;
      }
      ptr_map[v] = p;
      return p;
    }
    spv.fail("unknown pointer argument in AIR");
    return {};
  }
  if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(v)) {
    if (auto fit = fc_map.find(gv); fit != fc_map.end()) {
      PtrInfo p{PtrKind::FuncConst, fit->second.spec_id, spv.get_const_u32(0), 0, 0};
      ptr_map[v] = p;
      return p;
    }
    if (auto wit = wg_gv_map.find(gv); wit != wg_gv_map.end()) {
      PtrInfo p{PtrKind::Workgroup, wit->second, spv.get_const_u32(0), 0, 0};
      ptr_map[v] = p;
      return p;
    }
    if (auto lit = const_lut_gv_map.find(gv); lit != const_lut_gv_map.end()) {
      PtrInfo p{PtrKind::ConstLut, lit->second, spv.get_const_u32(0), 0, 0};
      ptr_map[v] = p;
      return p;
    }
    spv.fail("unsupported global variable pointer: " + gv->getName().str());
    return {};
  }
  if (auto *ai = llvm::dyn_cast<llvm::AllocaInst>(v)) {
    if (auto mit = mat_alloca_map.find(ai); mit != mat_alloca_map.end()) {
      PtrInfo p{PtrKind::MatAlloca, mit->second, spv.get_const_u32(0), 0, 0};
      ptr_map[v] = p;
      return p;
    }
    auto ait = alloca_map.find(ai);
    if (ait == alloca_map.end()) {
      spv.fail("untracked alloca pointer");
      return {};
    }
    PtrInfo p{PtrKind::Function, ait->second, spv.get_const_u32(0), 0, 0};
    ptr_map[v] = p;
    return p;
  }
  if (auto *bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
    PtrInfo p = resolve_ptr(bc->getOperand(0), depth + 1);
    if (cacheable && p.kind != PtrKind::Invalid) ptr_map[v] = p;
    return p;
  }
  if (auto *asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
    PtrInfo p = resolve_ptr(asc->getOperand(0), depth + 1);
    if (cacheable && p.kind != PtrKind::Invalid) ptr_map[v] = p;
    return p;
  }
  if (auto *fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    PtrInfo p = resolve_ptr(fi->getOperand(0), depth + 1);
    if (cacheable && p.kind != PtrKind::Invalid) ptr_map[v] = p;
    return p;
  }
  {
    llvm::Value *aligned_base = nullptr;
    uint32_t align_mask = 0;
    if (match_aligned_inttoptr(v, aligned_base, align_mask)) {
      PtrInfo base = resolve_ptr(aligned_base, depth + 1);
      if (base.kind == PtrKind::Invalid) return {};
      uint32_t u32 = spv.get_int(32);
      uint32_t m = spv.get_const_u32(align_mask);
      PtrInfo res{};
      if (!base.is_dual()) {
        uint32_t off = materialize_byte_off(base);
        uint32_t masked = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, masked, off, m});
        res = PtrInfo{base.kind, base.base_id, masked, 0, 0};
      } else {
        uint32_t o0 = materialize_byte_off(base.primary_arm());
        uint32_t o1 = materialize_byte_off(base.alt_arm());
        uint32_t m0 = spv.alloc_id(), m1 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, m0, o0, m});
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, m1, o1, m});
        res = PtrInfo{base.kind, base.base_id, m0, 0, 0,
                      base.sel_cond_id, base.alt_kind, base.alt_base_id, m1};
      }
      if (cacheable) ptr_map[v] = res;
      return res;
    }
  }
  if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
    PtrInfo base = resolve_ptr(gep->getPointerOperand(), depth + 1);
    if (base.kind == PtrKind::Invalid) return {};
    uint32_t z = spv.get_const_u32(0);
    uint32_t off = base.is_dual() ? z : ((base.idx_id == 0) ? base.byte_off_id : materialize_byte_off(base));
    uint32_t dyn_idx = 0;
    uint32_t dyn_scale = 0;
    llvm::Type *cur_ty = gep->getSourceElementType();
    uint64_t const_bytes = 0;

    auto add_dyn = [&](uint32_t id32, uint32_t stride) {
      if (stride == 0) return;
      if (off == z && dyn_idx == 0) {
        dyn_idx = id32;
        dyn_scale = stride;
      } else {
        if (dyn_idx != 0) {
          off = emit_u32_add(off, emit_u32_mul_const(dyn_idx, dyn_scale));
          dyn_idx = 0;
          dyn_scale = 0;
        }
        off = emit_u32_add(off, emit_u32_mul_const(id32, stride));
      }
    };

    for (unsigned i = 1; i < gep->getNumOperands(); i++) {
      llvm::Value *idx_v = gep->getOperand(i);
      if (i == 1) {
        uint64_t stride = 0;
        if (!try_type_alloc_bytes(dl, cur_ty, stride) || stride > UINT32_MAX) {
          spv.fail("invalid or oversized GEP element stride");
          return {};
        }
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v)) {
          int64_t sv = 0;
          if (!try_get_s64(ci, sv)) {
            spv.fail("unsupported GEP constant index width");
            return {};
          }
          const_bytes += static_cast<uint64_t>(sv) * stride;
        } else {
          uint32_t id32 = get_index_u32(idx_v);
          if (!id32) return {};
          add_dyn(id32, static_cast<uint32_t>(stride));
        }
      } else if (auto *st = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
        if (st->isOpaque()) {
          spv.fail("opaque struct in GEP");
          return {};
        }
        auto *ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v);
        uint32_t field = 0;
        if (!ci || !try_get_u32(ci, field) || field >= st->getNumElements()) {
          spv.fail("invalid struct GEP field index");
          return {};
        }
        uint64_t foff = dl.getStructLayout(st)->getElementOffset(field);
        if (foff > UINT32_MAX) {
          spv.fail("struct field offset exceeds 32-bit range");
          return {};
        }
        const_bytes += foff;
        cur_ty = st->getElementType(field);
      } else if (auto *at = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
        cur_ty = at->getElementType();
        uint64_t stride = 0;
        if (!try_type_alloc_bytes(dl, cur_ty, stride) || stride > UINT32_MAX) {
          spv.fail("invalid or oversized array GEP stride");
          return {};
        }
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v)) {
          int64_t sv = 0;
          if (!try_get_s64(ci, sv)) {
            spv.fail("unsupported array GEP index width");
            return {};
          }
          const_bytes += static_cast<uint64_t>(sv) * stride;
        } else {
          uint32_t id32 = get_index_u32(idx_v);
          if (!id32) return {};
          add_dyn(id32, static_cast<uint32_t>(stride));
        }
      } else if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(cur_ty)) {
        cur_ty = vt->getElementType();
        uint64_t stride = 0;
        if (!try_type_alloc_bytes(dl, cur_ty, stride) || stride > UINT32_MAX) {
          spv.fail("invalid or oversized vector GEP stride");
          return {};
        }
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v)) {
          int64_t sv = 0;
          if (!try_get_s64(ci, sv)) {
            spv.fail("unsupported vector GEP index width");
            return {};
          }
          const_bytes += static_cast<uint64_t>(sv) * stride;
        } else {
          uint32_t id32 = get_index_u32(idx_v);
          if (!id32) return {};
          add_dyn(id32, static_cast<uint32_t>(stride));
        }
      } else {
        spv.fail("unsupported GEP indexed type");
        return {};
      }
    }
    if (const_bytes != 0) {
      if (dyn_idx != 0) {
        off = emit_u32_add(off, emit_u32_mul_const(dyn_idx, dyn_scale));
        dyn_idx = 0;
        dyn_scale = 0;
      }
      off = emit_u32_add(off, spv.get_const_u32(static_cast<uint32_t>(const_bytes)));
    }
    if (base.is_dual()) {
      if (dyn_idx != 0) {
        off = emit_u32_add(off, emit_u32_mul_const(dyn_idx, dyn_scale));
        dyn_idx = 0;
        dyn_scale = 0;
      }
      uint32_t p_off = (off == z) ? base.byte_off_id : emit_u32_add(base.byte_off_id, off);
      uint32_t a_off = (off == z) ? base.alt_byte_off_id : emit_u32_add(base.alt_byte_off_id, off);
      PtrInfo res{base.kind, base.base_id, p_off, 0, 0,
                  base.sel_cond_id, base.alt_kind, base.alt_base_id, a_off};
      if (cacheable) ptr_map[v] = res;
      return res;
    }
    /* Materialize deferred scaled index eagerly if fed to a pointer PHI (directly or via cast/freeze). */
    if (dyn_idx != 0 && llvm::isa<llvm::Instruction>(v)) {
      std::vector<const llvm::User *> ustack(v->user_begin(), v->user_end());
      std::unordered_set<const llvm::User *> useen;
      bool feeds_phi = false;
      while (!ustack.empty() && useen.size() < 64u) {
        const llvm::User *u = ustack.back();
        ustack.pop_back();
        if (!useen.insert(u).second) continue;
        if (llvm::isa<llvm::PHINode>(u)) {
          feeds_phi = true;
          break;
        }
        if (llvm::isa<llvm::BitCastOperator>(u) || llvm::isa<llvm::AddrSpaceCastOperator>(u) ||
            llvm::isa<llvm::FreezeInst>(u)) {
          for (const llvm::User *nu : u->users()) ustack.push_back(nu);
        }
      }
      if (feeds_phi) {
        off = emit_u32_add(off, emit_u32_mul_const(dyn_idx, dyn_scale));
        dyn_idx = 0;
        dyn_scale = 0;
      }
    }
    PtrInfo res{base.kind, base.base_id, off, dyn_idx, dyn_scale};
    if (cacheable) ptr_map[v] = res;
    return res;
  }
  if (auto *li = llvm::dyn_cast<llvm::LoadInst>(v)) {
    if (li->getType()->isPointerTy()) {
      PtrInfo slot_ptr = resolve_ptr(li->getPointerOperand(), depth + 1);
      if (slot_ptr.kind == PtrKind::Function && !slot_ptr.is_dual()) {
        auto rit = ptr_alloca_roots.find(slot_ptr.base_id);
        if (rit != ptr_alloca_roots.end()) {
          const PtrAllocaInfo &pai = rit->second;
          llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
          uint32_t off = emit_mem_load_ptr(slot_ptr, i32_ty);
          if (!off) return {};
          PtrInfo res{};
          if (pai.is_dual() || pai.has_null) {
            uint32_t tag = emit_mem_load_ptr(shift_ptr_bytes(slot_ptr, 4u), i32_ty);
            if (!tag) return {};
            if (pai.has_null && cacheable) {
              uint32_t is_null = spv.alloc_id();
              spv.emit_op(cur_body, spv::OpIEqual,
                          {spv.get_bool(), is_null, tag, spv.get_const_u32(2u)});
              ptr_null_map[v] = is_null;
            }
            if (pai.is_dual()) {
              uint32_t is_primary = spv.alloc_id();
              spv.emit_op(cur_body, spv::OpIEqual,
                          {spv.get_bool(), is_primary, tag, spv.get_const_u32(0u)});
              res = PtrInfo{pai.kind0, pai.base0, off, 0, 0,
                            is_primary, pai.kind1, pai.base1, off};
            } else {
              res = PtrInfo{pai.kind0, pai.base0, off, 0, 0};
            }
          } else {
            res = PtrInfo{pai.kind0, pai.base0, off, 0, 0};
          }
          if (cacheable) ptr_map[v] = res;
          return res;
        }
      }
    }
    spv.fail("unresolvable pointer load in AIR");
    return {};
  }
  if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    auto is_nullish = [](const llvm::Value *x) {
      return llvm::isa<llvm::UndefValue>(x) || llvm::isa<llvm::PoisonValue>(x) ||
             llvm::isa<llvm::ConstantPointerNull>(x);
    };
    auto is_mem_kind = [](PtrKind k) {
      return k == PtrKind::Buffer || k == PtrKind::Workgroup || k == PtrKind::Function ||
             k == PtrKind::ConstLut;
    };
    bool tn = is_nullish(sel->getTrueValue());
    bool fn_null = is_nullish(sel->getFalseValue());
    if (tn && fn_null) {
      spv.fail("select between null pointers not supported");
      return {};
    }
    PtrInfo t = tn ? PtrInfo{} : resolve_ptr(sel->getTrueValue(), depth + 1);
    PtrInfo f = fn_null ? PtrInfo{} : resolve_ptr(sel->getFalseValue(), depth + 1);
    if (tn) {
      if (f.kind == PtrKind::Invalid) return {};
      t = f.is_dual()
              ? PtrInfo{f.kind, f.base_id, spv.get_const_u32(0), 0, 0,
                        spv.get_const_bool(true), f.alt_kind, f.alt_base_id, spv.get_const_u32(0)}
              : PtrInfo{f.kind, f.base_id, spv.get_const_u32(0), 0, 0};
    } else if (fn_null) {
      if (t.kind == PtrKind::Invalid) return {};
      f = t.is_dual()
              ? PtrInfo{t.kind, t.base_id, spv.get_const_u32(0), 0, 0,
                        spv.get_const_bool(true), t.alt_kind, t.alt_base_id, spv.get_const_u32(0)}
              : PtrInfo{t.kind, t.base_id, spv.get_const_u32(0), 0, 0};
    } else if (t.kind == PtrKind::Invalid || f.kind == PtrKind::Invalid) {
      return {};
    }
    uint32_t cond = get_val(sel->getCondition());
    if (!cond) return {};
    PtrInfo res;
    if (!t.is_dual() && !f.is_dual() && t.kind == f.kind && t.base_id == f.base_id) {
      uint32_t toff = materialize_byte_off(t);
      uint32_t foff = materialize_byte_off(f);
      uint32_t off = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {spv.get_int(32), off, cond, toff, foff});
      res = PtrInfo{t.kind, t.base_id, off, 0, 0};
    } else if (!t.is_dual() && !f.is_dual() && is_mem_kind(t.kind) && is_mem_kind(f.kind)) {
      uint32_t toff = materialize_byte_off(t);
      uint32_t foff = materialize_byte_off(f);
      if (root_less(f.kind, f.base_id, t.kind, t.base_id)) {
        uint32_t not_c = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLogicalNot, {spv.get_bool(), not_c, cond});
        res = PtrInfo{f.kind, f.base_id, foff, 0, 0, not_c, t.kind, t.base_id, toff};
      } else {
        res = PtrInfo{t.kind, t.base_id, toff, 0, 0, cond, f.kind, f.base_id, foff};
      }
    } else {
      /* Merge when union of roots from t and f has exactly 2 memory roots. */
      std::vector<std::pair<PtrKind, uint32_t>> uroots;
      auto add_r = [&](PtrKind k, uint32_t b) {
        if (!is_mem_kind(k)) return false;
        for (auto &e : uroots) {
          if (e.first == k && e.second == b) return true;
        }
        uroots.push_back({k, b});
        return true;
      };
      bool ok_u = add_r(t.kind, t.base_id) && (!t.is_dual() || add_r(t.alt_kind, t.alt_base_id)) &&
                  add_r(f.kind, f.base_id) && (!f.is_dual() || add_r(f.alt_kind, f.alt_base_id));
      if (!ok_u || uroots.size() != 2u) {
        spv.fail("select between incompatible pointers not supported");
        return {};
      }
      if (root_less(uroots[1].first, uroots[1].second, uroots[0].first, uroots[0].second)) {
        std::swap(uroots[0], uroots[1]);
      }
      auto extract_dual = [&](const PtrInfo &p, uint32_t &o0, uint32_t &o1, uint32_t &psel) {
        uint32_t z = spv.get_const_u32(0);
        if (!p.is_dual()) {
          uint32_t off = materialize_byte_off(p);
          if (p.kind == uroots[0].first && p.base_id == uroots[0].second) {
            o0 = off; o1 = z; psel = spv.get_const_bool(true);
          } else {
            o0 = z; o1 = off; psel = spv.get_const_bool(false);
          }
        } else if (p.kind == uroots[0].first && p.base_id == uroots[0].second) {
          o0 = materialize_byte_off(p.primary_arm());
          o1 = materialize_byte_off(p.alt_arm());
          psel = p.sel_cond_id;
        } else {
          o0 = materialize_byte_off(p.alt_arm());
          o1 = materialize_byte_off(p.primary_arm());
          psel = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalNot, {spv.get_bool(), psel, p.sel_cond_id});
        }
      };
      uint32_t to0 = 0, to1 = 0, tsel = 0, fo0 = 0, fo1 = 0, fsel = 0;
      extract_dual(t, to0, to1, tsel);
      extract_dual(f, fo0, fo1, fsel);
      uint32_t u32 = spv.get_int(32);
      uint32_t bty = spv.get_bool();
      uint32_t r0 = spv.alloc_id(), r1 = spv.alloc_id(), rsel = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {u32, r0, cond, to0, fo0});
      spv.emit_op(cur_body, spv::OpSelect, {u32, r1, cond, to1, fo1});
      spv.emit_op(cur_body, spv::OpSelect, {bty, rsel, cond, tsel, fsel});
      res = PtrInfo{uroots[0].first, uroots[0].second, r0, 0, 0,
                    rsel, uroots[1].first, uroots[1].second, r1};
    }
    if (cacheable) {
      ptr_map[v] = res;
      uint32_t tnull = get_ptr_is_null(sel->getTrueValue());
      uint32_t fnull = get_ptr_is_null(sel->getFalseValue());
      if (tnull != spv.get_const_bool(false) || fnull != spv.get_const_bool(false)) {
        uint32_t nid = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpSelect, {spv.get_bool(), nid, cond, tnull, fnull});
        ptr_null_map[v] = nid;
      }
    }
    return res;
  }
  spv.fail("unresolvable pointer expression in AIR");
  return {};
}

uint32_t Compiler::get_ptr_is_null(llvm::Value *v, int depth) {
  if (!v || depth > kMaxPtrDepth) return spv.get_const_bool(false);
  if (llvm::isa<llvm::ConstantPointerNull>(v)) return spv.get_const_bool(true);
  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    return spv.get_undef(spv.get_bool());
  }
  if (auto it = ptr_null_map.find(v); it != ptr_null_map.end()) return it->second;
  if (auto *bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
    return get_ptr_is_null(bc->getOperand(0), depth + 1);
  }
  if (auto *asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
    return get_ptr_is_null(asc->getOperand(0), depth + 1);
  }
  if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
    return get_ptr_is_null(gep->getPointerOperand(), depth + 1);
  }
  if (auto *fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    return get_ptr_is_null(fi->getOperand(0), depth + 1);
  }
  {
    llvm::Value *aligned_base = nullptr;
    uint32_t align_mask = 0;
    if (match_aligned_inttoptr(v, aligned_base, align_mask)) {
      return get_ptr_is_null(aligned_base, depth + 1);
    }
  }
  return spv.get_const_bool(false);
}

uint32_t Compiler::emit_pc_load(uint32_t field, uint32_t slot) {
  uint32_t pc_var = spv.get_ptr_pc_var();
  uint32_t ptr_id = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpAccessChain,
              {spv.pc_ptr_u32_ty, ptr_id, pc_var, spv.get_const_u32(field),
               spv.get_const_u32(slot)});
  uint32_t val_id = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpLoad, {spv.get_int(32), val_id, ptr_id});
  return val_id;
}

bool Compiler::get_backing_info(const PtrInfo &ptr, uint32_t &var_id, uint32_t &ptr_elem_ty, ElemKind &elem,
                      bool &is_ssbo) {
  if (ptr.kind == PtrKind::Buffer) {
    if (ptr.base_id >= kMaxBufferSlots || !buffers[ptr.base_id].used ||
        !buffers[ptr.base_id].var_id) {
      return spv.fail("invalid buffer binding reference");
    }
    const BufferBinding &b = buffers[ptr.base_id];
    var_id = b.var_id;
    ptr_elem_ty = b.ptr_elem_ty;
    elem = b.elem;
    is_ssbo = true;
    return true;
  }
  if (ptr.kind == PtrKind::Workgroup) {
    if (ptr.base_id >= wg_arrays.size() || !wg_arrays[ptr.base_id].var_id) {
      return spv.fail("invalid workgroup memory reference");
    }
    const MemArrayInfo &w = wg_arrays[ptr.base_id];
    var_id = w.var_id;
    ptr_elem_ty = w.ptr_elem_ty;
    elem = w.elem;
    is_ssbo = false;
    return true;
  }
  if (ptr.kind == PtrKind::Function) {
    if (ptr.base_id >= fn_arrays.size() || !fn_arrays[ptr.base_id].var_id) {
      return spv.fail("invalid function alloca reference");
    }
    const MemArrayInfo &f = fn_arrays[ptr.base_id];
    var_id = f.var_id;
    ptr_elem_ty = f.ptr_elem_ty;
    elem = f.elem;
    is_ssbo = false;
    return true;
  }
  if (ptr.kind == PtrKind::ConstLut) {
    if (ptr.base_id >= const_lut_arrays.size() || !const_lut_arrays[ptr.base_id].var_id) {
      return spv.fail("invalid constant LUT reference");
    }
    const MemArrayInfo &c = const_lut_arrays[ptr.base_id];
    var_id = c.var_id;
    ptr_elem_ty = c.ptr_elem_ty;
    elem = c.elem;
    is_ssbo = false;
    return true;
  }
  return spv.fail("invalid memory backing kind");
}

uint32_t Compiler::emit_elem_ptr(const PtrInfo &ptr, uint32_t elem_idx_id) {
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(ptr, var_id, ptr_elem_ty, elem, is_ssbo)) return 0;
  uint32_t ep = spv.alloc_id();
  if (is_ssbo) {
    spv.emit_op(cur_body, spv::OpAccessChain,
                {ptr_elem_ty, ep, var_id, spv.get_const_u32(0), elem_idx_id});
  } else {
    spv.emit_op(cur_body, spv::OpAccessChain, {ptr_elem_ty, ep, var_id, elem_idx_id});
  }
  return ep;
}

uint32_t Compiler::emit_raw_elem_load(const PtrInfo &ptr, uint32_t elem_idx_id) {
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(ptr, var_id, ptr_elem_ty, elem, is_ssbo)) return 0;
  uint32_t ety = spv.get_elem_spv_type(elem);
  if (!ety) return 0;
  uint32_t ep = emit_elem_ptr(ptr, elem_idx_id);
  if (!ep) return 0;
  uint32_t val = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpLoad, {ety, val, ep});
  return val;
}

bool Compiler::emit_raw_elem_store(const PtrInfo &ptr, uint32_t elem_idx_id, uint32_t val_id) {
  uint32_t ep = emit_elem_ptr(ptr, elem_idx_id);
  if (!ep) return false;
  spv.emit_op(cur_body, spv::OpStore, {ep, val_id});
  return spv.error.empty();
}

uint32_t Compiler::emit_load_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty) {
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(base, var_id, ptr_elem_ty, elem, is_ssbo)) return 0;

  uint32_t u32 = spv.get_int(32);
  uint32_t f32 = spv.get_float(32);

  if (ty->isHalfTy()) {
    uint32_t f16 = spv.get_float(16);
    if (!f16) return 0;
    if (elem == ElemKind::F16) {
      return emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 1));
    }
    if (elem == ElemKind::U16) {
      uint32_t raw = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 1));
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {f16, r, raw});
      return r;
    }
    if (elem == ElemKind::U32 || elem == ElemKind::F32) {
      uint32_t w = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 2));
      if (elem == ElemKind::F32) {
        uint32_t wu = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, wu, w});
        w = wu;
      }
      uint32_t bit_off = spv.alloc_id();
      uint32_t byte_mod = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, byte_mod, byte_off, spv.get_const_u32(2)});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, bit_off, byte_mod, spv.get_const_u32(3)});
      uint32_t bits16 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitFieldUExtract, {u32, bits16, w, bit_off, spv.get_const_u32(16)});
      uint32_t v2f = spv.get_vec(f32, 2);
      uint32_t unp = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpExtInst,
                  {v2f, unp, spv.glsl_ext_id, GLSLstd450UnpackHalf2x16, bits16});
      uint32_t flt = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {f32, flt, unp, 0u});
      uint32_t h = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFConvert, {f16, h, flt});
      return h;
    }
    if (elem == ElemKind::U8) {
      uint32_t u16 = spv.get_int(16);
      if (!u16) return 0;
      uint32_t b0 = emit_raw_elem_load(base, byte_off);
      uint32_t b1 = emit_raw_elem_load(base, emit_u32_add(byte_off, spv.get_const_u32(1)));
      uint32_t lo = spv.alloc_id(), hi = spv.alloc_id(), hish = spv.alloc_id();
      uint32_t u16v = spv.alloc_id(), h = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u16, lo, b0});
      spv.emit_op(cur_body, spv::OpUConvert, {u16, hi, b1});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u16, hish, hi, spv.get_const_int(16, 8)});
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u16, u16v, lo, hish});
      spv.emit_op(cur_body, spv::OpBitcast, {f16, h, u16v});
      return h;
    }
  }

  if (ty->isFloatTy() || ty->isIntegerTy(32)) {
    uint32_t dst_ty = ty->isFloatTy() ? f32 : u32;
    if ((ty->isFloatTy() && elem == ElemKind::F32) ||
        (ty->isIntegerTy(32) && elem == ElemKind::U32)) {
      return emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 2));
    }
    if (elem == ElemKind::U32 || elem == ElemKind::F32) {
      uint32_t raw = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 2));
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {dst_ty, r, raw});
      return r;
    }
    if (elem == ElemKind::U16 || elem == ElemKind::F16) {
      uint32_t idx0 = emit_u32_shr_const(byte_off, 1);
      uint32_t idx1 = emit_u32_add(idx0, spv.get_const_u32(1));
      uint32_t lo = emit_raw_elem_load(base, idx0);
      uint32_t hi = emit_raw_elem_load(base, idx1);
      if (elem == ElemKind::F16) {
        uint32_t u16 = spv.get_int(16);
        if (!u16) return 0;
        uint32_t lo_u = spv.alloc_id(), hi_u = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u16, lo_u, lo});
        spv.emit_op(cur_body, spv::OpBitcast, {u16, hi_u, hi});
        lo = lo_u;
        hi = hi_u;
      }
      uint32_t lo32 = spv.alloc_id(), hi32 = spv.alloc_id(), hish = spv.alloc_id(), comb = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u32, lo32, lo});
      spv.emit_op(cur_body, spv::OpUConvert, {u32, hi32, hi});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, hish, hi32, spv.get_const_u32(16)});
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, comb, lo32, hish});
      if (ty->isFloatTy()) {
        uint32_t rf = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {f32, rf, comb});
        return rf;
      }
      return comb;
    }
    if (elem == ElemKind::U8) {
      uint32_t comb = spv.get_const_u32(0);
      for (uint32_t b = 0; b < 4; b++) {
        uint32_t bv = emit_raw_elem_load(base, emit_u32_add(byte_off, spv.get_const_u32(b)));
        uint32_t b32 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUConvert, {u32, b32, bv});
        if (b > 0) {
          uint32_t sh = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, sh, b32, spv.get_const_u32(b * 8u)});
          b32 = sh;
        }
        uint32_t next = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseOr, {u32, next, comb, b32});
        comb = next;
      }
      if (ty->isFloatTy()) {
        uint32_t rf = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {f32, rf, comb});
        return rf;
      }
      return comb;
    }
  }

  if (ty->isIntegerTy(16) || ty->isBFloatTy()) {
    uint32_t u16 = spv.get_int(16);
    if (!u16) return 0;
    if (elem == ElemKind::U16) return emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 1));
    if (elem == ElemKind::F16) {
      uint32_t raw = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 1));
      uint32_t r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {u16, r, raw});
      return r;
    }
    if (elem == ElemKind::U32 || elem == ElemKind::F32) {
      uint32_t w = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 2));
      if (elem == ElemKind::F32) {
        uint32_t wu = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, wu, w});
        w = wu;
      }
      uint32_t bm = spv.alloc_id(), bo = spv.alloc_id(), ex = spv.alloc_id(), r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, bm, byte_off, spv.get_const_u32(2)});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, bo, bm, spv.get_const_u32(3)});
      spv.emit_op(cur_body, spv::OpBitFieldUExtract, {u32, ex, w, bo, spv.get_const_u32(16)});
      spv.emit_op(cur_body, spv::OpUConvert, {u16, r, ex});
      return r;
    }
    if (elem == ElemKind::U8) {
      uint32_t b0 = emit_raw_elem_load(base, byte_off);
      uint32_t b1 = emit_raw_elem_load(base, emit_u32_add(byte_off, spv.get_const_u32(1)));
      uint32_t lo = spv.alloc_id(), hi = spv.alloc_id(), hish = spv.alloc_id(), r = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u16, lo, b0});
      spv.emit_op(cur_body, spv::OpUConvert, {u16, hi, b1});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u16, hish, hi, spv.get_const_int(16, 8)});
      spv.emit_op(cur_body, spv::OpBitwiseOr, {u16, r, lo, hish});
      return r;
    }
  }

  if (ty->isIntegerTy(8) || ty->isIntegerTy(1)) {
    uint32_t b32 = 0;
    if (elem == ElemKind::U8) {
      uint32_t raw = emit_raw_elem_load(base, byte_off);
      if (ty->isIntegerTy(8)) return raw;
      b32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u32, b32, raw});
    } else if (elem == ElemKind::U32) {
      uint32_t w = emit_raw_elem_load(base, emit_u32_shr_const(byte_off, 2));
      uint32_t bm = spv.alloc_id(), bo = spv.alloc_id();
      b32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, bm, byte_off, spv.get_const_u32(3)});
      spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32, bo, bm, spv.get_const_u32(3)});
      spv.emit_op(cur_body, spv::OpBitFieldUExtract, {u32, b32, w, bo, spv.get_const_u32(8)});
    } else {
      spv.fail("unsupported 8-bit load backing combination");
      return 0;
    }
    if (ty->isIntegerTy(1)) {
      uint32_t res = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpINotEqual, {spv.get_bool(), res, b32, spv.get_const_u32(0)});
      return res;
    }
    uint32_t u8 = spv.get_int(8);
    if (!u8) return 0;
    uint32_t res = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {u8, res, b32});
    return res;
  }

  if (ty->isIntegerTy(64)) {
    uint32_t u64 = spv.get_int(64);
    if (!u64) return 0;
    uint32_t lo = emit_load_scalar_at(base, byte_off, llvm::Type::getInt32Ty(mod.getContext()));
    uint32_t hi = emit_load_scalar_at(base, emit_u32_add(byte_off, spv.get_const_u32(4)),
                                      llvm::Type::getInt32Ty(mod.getContext()));
    if (!lo || !hi) return 0;
    uint32_t lo64 = spv.alloc_id(), hi64 = spv.alloc_id(), hish = spv.alloc_id(), r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {u64, lo64, lo});
    spv.emit_op(cur_body, spv::OpUConvert, {u64, hi64, hi});
    spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u64, hish, hi64, spv.get_const_int(64, 32)});
    spv.emit_op(cur_body, spv::OpBitwiseOr, {u64, r, lo64, hish});
    return r;
  }

  spv.fail("unsupported scalar load type/backing combination");
  return 0;
}

uint32_t Compiler::emit_mem_load_ptr(const PtrInfo &base, llvm::Type *ty) {
  if (base.is_dual()) {
    if (cur_bb && merges.count(cur_bb) && merges[cur_bb].is_loop) {
      spv.fail("two-buffer pointer select load inside loop header not supported");
      return 0;
    }
    uint32_t res_ty = spv.map_llvm_type(ty);
    if (!res_ty) return 0;
    uint32_t then_lbl = spv.alloc_id();
    uint32_t else_lbl = spv.alloc_id();
    uint32_t merge_lbl = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelectionMerge, {merge_lbl, 0u});
    spv.emit_op(cur_body, spv::OpBranchConditional, {base.sel_cond_id, then_lbl, else_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {then_lbl});
    cur_exit_label = then_lbl;
    uint32_t v_true = emit_mem_load_ptr(base.primary_arm(), ty);
    if (!v_true) return 0;
    uint32_t then_exit = cur_exit_label;
    spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {else_lbl});
    cur_exit_label = else_lbl;
    uint32_t v_false = emit_mem_load_ptr(base.alt_arm(), ty);
    if (!v_false) return 0;
    uint32_t else_exit = cur_exit_label;
    spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {merge_lbl});
    cur_exit_label = merge_lbl;
    uint32_t res = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpPhi, {res_ty, res, v_true, then_exit, v_false, else_exit});
    return spv.error.empty() ? res : 0u;
  }
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(base, var_id, ptr_elem_ty, elem, is_ssbo)) return 0;

  /* Fast direct element-indexed path: zero shift-left + shift-right overhead! */
  if ((ty->isFloatTy() && elem == ElemKind::F32) ||
      (ty->isIntegerTy(32) && elem == ElemKind::U32)) {
    return emit_raw_elem_load(base, materialize_elem_idx(base, 2));
  }
  if ((ty->isHalfTy() && elem == ElemKind::F16) ||
      ((ty->isIntegerTy(16) || ty->isBFloatTy()) && elem == ElemKind::U16)) {
    return emit_raw_elem_load(base, materialize_elem_idx(base, 1));
  }
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    uint32_t vty = spv.map_llvm_type(ty);
    if (!vty) return 0;
    llvm::Type *ety = vt->getElementType();
    unsigned n = vt->getNumElements();
    bool match_f32 = ety->isFloatTy() && elem == ElemKind::F32;
    bool match_u32 = ety->isIntegerTy(32) && elem == ElemKind::U32;
    bool match_f16 = ety->isHalfTy() && elem == ElemKind::F16;
    bool match_u16 = (ety->isIntegerTy(16) || ety->isBFloatTy()) && elem == ElemKind::U16;
    if (match_f32 || match_u32 || match_f16 || match_u16) {
      uint32_t shift = (match_f32 || match_u32) ? 2u : 1u;
      uint32_t idx0 = materialize_elem_idx(base, shift);
      std::vector<uint32_t> elems;
      elems.reserve(n);
      for (unsigned i = 0; i < n; i++) {
        uint32_t idx_i = (i == 0) ? idx0 : emit_u32_add(idx0, spv.get_const_u32(i));
        uint32_t ev = emit_raw_elem_load(base, idx_i);
        if (!ev) return 0;
        elems.push_back(ev);
      }
      uint32_t res = spv.alloc_id();
      std::vector<uint32_t> args = {vty, res};
      args.insert(args.end(), elems.begin(), elems.end());
      spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
      return spv.error.empty() ? res : 0u;
    }
  }
  int budget = kMaxScalarOpsPerMem;
  return emit_mem_load(base, materialize_byte_off(base), ty, budget, 0);
}

bool Compiler::emit_mem_store_ptr(const PtrInfo &base, llvm::Type *ty, uint32_t val_id) {
  if (base.is_dual()) {
    if (cur_bb && merges.count(cur_bb) && merges[cur_bb].is_loop) {
      return spv.fail("two-buffer pointer select store inside loop header not supported");
    }
    uint32_t then_lbl = spv.alloc_id();
    uint32_t else_lbl = spv.alloc_id();
    uint32_t merge_lbl = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelectionMerge, {merge_lbl, 0u});
    spv.emit_op(cur_body, spv::OpBranchConditional, {base.sel_cond_id, then_lbl, else_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {then_lbl});
    cur_exit_label = then_lbl;
    if (!emit_mem_store_ptr(base.primary_arm(), ty, val_id)) return false;
    spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {else_lbl});
    cur_exit_label = else_lbl;
    if (!emit_mem_store_ptr(base.alt_arm(), ty, val_id)) return false;
    spv.emit_op(cur_body, spv::OpBranch, {merge_lbl});
    spv.emit_op(cur_body, spv::OpLabel, {merge_lbl});
    cur_exit_label = merge_lbl;
    return spv.error.empty();
  }
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(base, var_id, ptr_elem_ty, elem, is_ssbo)) return false;

  if ((ty->isFloatTy() && elem == ElemKind::F32) ||
      (ty->isIntegerTy(32) && elem == ElemKind::U32)) {
    return emit_raw_elem_store(base, materialize_elem_idx(base, 2), val_id);
  }
  if ((ty->isHalfTy() && elem == ElemKind::F16) ||
      ((ty->isIntegerTy(16) || ty->isBFloatTy()) && elem == ElemKind::U16)) {
    return emit_raw_elem_store(base, materialize_elem_idx(base, 1), val_id);
  }
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    if (!spv.map_llvm_type(ty)) return false;
    llvm::Type *ety = vt->getElementType();
    unsigned n = vt->getNumElements();
    bool match_f32 = ety->isFloatTy() && elem == ElemKind::F32;
    bool match_u32 = ety->isIntegerTy(32) && elem == ElemKind::U32;
    bool match_f16 = ety->isHalfTy() && elem == ElemKind::F16;
    bool match_u16 = (ety->isIntegerTy(16) || ety->isBFloatTy()) && elem == ElemKind::U16;
    if (match_f32 || match_u32 || match_f16 || match_u16) {
      uint32_t shift = (match_f32 || match_u32) ? 2u : 1u;
      uint32_t spv_ety = spv.map_llvm_type(ety);
      if (!spv_ety) return false;
      uint32_t idx0 = materialize_elem_idx(base, shift);
      for (unsigned i = 0; i < n; i++) {
        uint32_t e = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpCompositeExtract, {spv_ety, e, val_id, i});
        uint32_t idx_i = (i == 0) ? idx0 : emit_u32_add(idx0, spv.get_const_u32(i));
        if (!emit_raw_elem_store(base, idx_i, e)) return false;
      }
      return true;
    }
  }
  int budget = kMaxScalarOpsPerMem;
  return emit_mem_store(base, materialize_byte_off(base), ty, val_id, budget, 0);
}

uint32_t Compiler::emit_mem_load(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty,
                       int &scalar_budget, int depth) {
  if (!spv.error.empty()) return 0;
  if (!ty || depth > 16) {
    spv.fail("aggregate load nesting too deep");
    return 0;
  }
  if (--scalar_budget < 0) {
    spv.fail("aggregate load exceeds scalar op budget");
    return 0;
  }
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    uint32_t vty = spv.map_llvm_type(ty);
    if (!vty) return 0;
    unsigned n = vt->getNumElements();
    llvm::Type *ety = vt->getElementType();
    uint64_t esz64 = 0;
    if (!try_type_alloc_bytes(dl, ety, esz64) || esz64 > UINT32_MAX) {
      spv.fail("invalid vector element size in load");
      return 0;
    }
    uint32_t esz = static_cast<uint32_t>(esz64);
    std::vector<uint32_t> elems;
    elems.reserve(n);
    for (unsigned i = 0; i < n; i++) {
      if (--scalar_budget < 0) {
        spv.fail("aggregate load exceeds scalar op budget");
        return 0;
      }
      uint32_t off_i = i == 0 ? byte_off : emit_u32_add(byte_off, spv.get_const_u32(i * esz));
      uint32_t e = emit_load_scalar_at(base, off_i, ety);
      if (!e) return 0;
      elems.push_back(e);
    }
    uint32_t res = spv.alloc_id();
    std::vector<uint32_t> args = {vty, res};
    args.insert(args.end(), elems.begin(), elems.end());
    spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
    return spv.error.empty() ? res : 0u;
  }
  if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
    if (st->isOpaque() || st->getNumElements() > kMaxStructMembers) {
      spv.fail("unsupported struct type in load");
      return 0;
    }
    const llvm::StructLayout *sl = dl.getStructLayout(st);
    std::vector<uint32_t> fields;
    fields.reserve(st->getNumElements());
    for (unsigned i = 0; i < st->getNumElements(); i++) {
      uint64_t off64 = sl->getElementOffset(i);
      if (off64 > UINT32_MAX) {
        spv.fail("struct field offset exceeds 32-bit range");
        return 0;
      }
      uint32_t foff = emit_u32_add(byte_off, spv.get_const_u32(static_cast<uint32_t>(off64)));
      uint32_t fv = emit_mem_load(base, foff, st->getElementType(i), scalar_budget, depth + 1);
      if (!fv) return 0;
      fields.push_back(fv);
    }
    uint32_t sty = spv.map_llvm_type(ty);
    if (!sty) return 0;
    uint32_t res = spv.alloc_id();
    std::vector<uint32_t> args = {sty, res};
    args.insert(args.end(), fields.begin(), fields.end());
    spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
    return spv.error.empty() ? res : 0u;
  }
  if (auto *at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
    uint64_t n = at->getNumElements();
    llvm::Type *ety = at->getElementType();
    uint64_t esz64 = 0;
    if (scalar_budget <= 0 || n == 0 || n > static_cast<uint64_t>(scalar_budget) ||
        !try_type_alloc_bytes(dl, ety, esz64) || esz64 > UINT32_MAX) {
      spv.fail("array load size invalid or exceeds scalar op budget");
      return 0;
    }
    std::vector<uint32_t> elems;
    elems.reserve(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; i++) {
      uint64_t off64 = i * esz64;
      if (off64 > UINT32_MAX) {
        spv.fail("array load offset exceeds 32-bit range");
        return 0;
      }
      uint32_t eoff = emit_u32_add(byte_off, spv.get_const_u32(static_cast<uint32_t>(off64)));
      uint32_t ev = emit_mem_load(base, eoff, ety, scalar_budget, depth + 1);
      if (!ev) return 0;
      elems.push_back(ev);
    }
    uint32_t aty = spv.map_llvm_type(ty);
    if (!aty) return 0;
    uint32_t res = spv.alloc_id();
    std::vector<uint32_t> args = {aty, res};
    args.insert(args.end(), elems.begin(), elems.end());
    spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
    return spv.error.empty() ? res : 0u;
  }
  return emit_load_scalar_at(base, byte_off, ty);
}

bool Compiler::emit_store_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id) {
  uint32_t var_id = 0, ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  bool is_ssbo = false;
  if (!get_backing_info(base, var_id, ptr_elem_ty, elem, is_ssbo)) return false;

  uint32_t u32 = spv.get_int(32);
  uint32_t f32 = spv.get_float(32);

  if (ty->isHalfTy()) {
    if (elem == ElemKind::F16) {
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 1), val_id);
      return true;
    }
    if (elem == ElemKind::U16) {
      uint32_t u16 = spv.get_int(16);
      if (!u16) return false;
      uint32_t bits = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {u16, bits, val_id});
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 1), bits);
      return true;
    }
    if (elem == ElemKind::U8) {
      uint32_t u16 = spv.get_int(16);
      uint32_t u8 = spv.get_int(8);
      if (!u16 || !u8) return false;
      uint32_t bits = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {u16, bits, val_id});
      uint32_t b0 = spv.alloc_id(), sh = spv.alloc_id(), b1 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u8, b0, bits});
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u16, sh, bits, spv.get_const_int(16, 8)});
      spv.emit_op(cur_body, spv::OpUConvert, {u8, b1, sh});
      emit_raw_elem_store(base, byte_off, b0);
      emit_raw_elem_store(base, emit_u32_add(byte_off, spv.get_const_u32(1)), b1);
      return true;
    }
    return spv.fail("half store requires 16-bit or 8-bit storage backing");
  }

  if (ty->isFloatTy() || ty->isIntegerTy(32)) {
    if ((ty->isFloatTy() && elem == ElemKind::F32) ||
        (ty->isIntegerTy(32) && elem == ElemKind::U32)) {
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 2), val_id);
      return true;
    }
    if (elem == ElemKind::U32 || elem == ElemKind::F32) {
      uint32_t cast_ty = (elem == ElemKind::F32) ? f32 : u32;
      uint32_t bc = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {cast_ty, bc, val_id});
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 2), bc);
      return true;
    }
    if (elem == ElemKind::U16 || elem == ElemKind::F16) {
      uint32_t u16 = spv.get_int(16);
      if (!u16) return false;
      uint32_t w = val_id;
      if (ty->isFloatTy()) {
        w = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, w, val_id});
      }
      uint32_t lo = spv.alloc_id(), hi_sh = spv.alloc_id(), hi = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u16, lo, w});
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, hi_sh, w, spv.get_const_u32(16)});
      spv.emit_op(cur_body, spv::OpUConvert, {u16, hi, hi_sh});
      if (elem == ElemKind::F16) {
        uint32_t f16 = spv.get_float(16);
        if (!f16) return false;
        uint32_t lof = spv.alloc_id(), hif = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {f16, lof, lo});
        spv.emit_op(cur_body, spv::OpBitcast, {f16, hif, hi});
        lo = lof;
        hi = hif;
      }
      uint32_t idx0 = emit_u32_shr_const(byte_off, 1);
      emit_raw_elem_store(base, idx0, lo);
      emit_raw_elem_store(base, emit_u32_add(idx0, spv.get_const_u32(1)), hi);
      return true;
    }
    if (elem == ElemKind::U8) {
      uint32_t u8 = spv.get_int(8);
      if (!u8) return false;
      uint32_t w = val_id;
      if (ty->isFloatTy()) {
        w = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, w, val_id});
      }
      for (uint32_t b = 0; b < 4; b++) {
        uint32_t src = w;
        if (b > 0) {
          src = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, src, w, spv.get_const_u32(b * 8u)});
        }
        uint32_t bv = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUConvert, {u8, bv, src});
        emit_raw_elem_store(base, emit_u32_add(byte_off, spv.get_const_u32(b)), bv);
      }
      return true;
    }
  }

  if (ty->isIntegerTy(16) || ty->isBFloatTy()) {
    if (elem == ElemKind::U16) {
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 1), val_id);
      return true;
    }
    if (elem == ElemKind::F16) {
      uint32_t f16 = spv.get_float(16);
      if (!f16) return false;
      uint32_t bc = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitcast, {f16, bc, val_id});
      emit_raw_elem_store(base, emit_u32_shr_const(byte_off, 1), bc);
      return true;
    }
    if (elem == ElemKind::U8) {
      uint32_t u8 = spv.get_int(8);
      uint32_t u16 = spv.get_int(16);
      if (!u8 || !u16) return false;
      uint32_t lo = spv.alloc_id(), sh = spv.alloc_id(), hi = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {u8, lo, val_id});
      spv.emit_op(cur_body, spv::OpShiftRightLogical, {u16, sh, val_id, spv.get_const_int(16, 8)});
      spv.emit_op(cur_body, spv::OpUConvert, {u8, hi, sh});
      emit_raw_elem_store(base, byte_off, lo);
      emit_raw_elem_store(base, emit_u32_add(byte_off, spv.get_const_u32(1)), hi);
      return true;
    }
    return spv.fail("16-bit store requires 16-bit or 8-bit storage backing");
  }

  if (ty->isIntegerTy(8) || ty->isIntegerTy(1)) {
    if (elem != ElemKind::U8) return spv.fail("8-bit store requires 8-bit storage backing");
    uint32_t u8 = spv.get_int(8);
    if (!u8) return false;
    uint32_t bv = val_id;
    if (ty->isIntegerTy(1)) {
      bv = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect,
                  {u8, bv, val_id, spv.get_const_int(8, 1), spv.get_const_int(8, 0)});
    }
    emit_raw_elem_store(base, byte_off, bv);
    return true;
  }

  if (ty->isIntegerTy(64)) {
    uint32_t u64 = spv.get_int(64);
    if (!u64) return false;
    uint32_t lo = spv.alloc_id(), hi_sh = spv.alloc_id(), hi = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {u32, lo, val_id});
    spv.emit_op(cur_body, spv::OpShiftRightLogical, {u64, hi_sh, val_id, spv.get_const_int(64, 32)});
    spv.emit_op(cur_body, spv::OpUConvert, {u32, hi, hi_sh});
    llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
    return emit_store_scalar_at(base, byte_off, i32_ty, lo) &&
           emit_store_scalar_at(base, emit_u32_add(byte_off, spv.get_const_u32(4)), i32_ty, hi);
  }

  return spv.fail("unsupported scalar store type/backing combination");
}

bool Compiler::emit_mem_store(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id,
                    int &scalar_budget, int depth) {
  if (!spv.error.empty()) return false;
  if (!ty || depth > 16) return spv.fail("aggregate store nesting too deep");
  if (--scalar_budget < 0) return spv.fail("aggregate store exceeds scalar op budget");
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    if (!spv.map_llvm_type(ty)) return false;
    unsigned n = vt->getNumElements();
    llvm::Type *ety = vt->getElementType();
    uint64_t esz64 = 0;
    if (!try_type_alloc_bytes(dl, ety, esz64) || esz64 > UINT32_MAX) {
      return spv.fail("invalid vector element size in store");
    }
    uint32_t esz = static_cast<uint32_t>(esz64);
    uint32_t spv_ety = spv.map_llvm_type(ety);
    if (!spv_ety) return false;
    for (unsigned i = 0; i < n; i++) {
      if (--scalar_budget < 0) return spv.fail("aggregate store exceeds scalar op budget");
      uint32_t e = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {spv_ety, e, val_id, i});
      uint32_t off_i = i == 0 ? byte_off : emit_u32_add(byte_off, spv.get_const_u32(i * esz));
      if (!emit_store_scalar_at(base, off_i, ety, e)) return false;
    }
    return spv.error.empty();
  }
  if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
    if (st->isOpaque() || st->getNumElements() > kMaxStructMembers) {
      return spv.fail("unsupported struct type in store");
    }
    const llvm::StructLayout *sl = dl.getStructLayout(st);
    for (unsigned i = 0; i < st->getNumElements(); i++) {
      uint64_t off64 = sl->getElementOffset(i);
      if (off64 > UINT32_MAX) return spv.fail("struct field offset exceeds 32-bit range");
      uint32_t fty = spv.map_llvm_type(st->getElementType(i));
      if (!fty) return false;
      uint32_t fv = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {fty, fv, val_id, i});
      uint32_t foff = emit_u32_add(byte_off, spv.get_const_u32(static_cast<uint32_t>(off64)));
      if (!emit_mem_store(base, foff, st->getElementType(i), fv, scalar_budget, depth + 1)) {
        return false;
      }
    }
    return spv.error.empty();
  }
  if (auto *at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
    uint64_t n = at->getNumElements();
    llvm::Type *ety = at->getElementType();
    uint64_t esz64 = 0;
    if (scalar_budget <= 0 || n == 0 || n > static_cast<uint64_t>(scalar_budget) ||
        !try_type_alloc_bytes(dl, ety, esz64) || esz64 > UINT32_MAX) {
      return spv.fail("array store size invalid or exceeds scalar op budget");
    }
    uint32_t spv_ety = spv.map_llvm_type(ety);
    if (!spv_ety) return false;
    for (uint64_t i = 0; i < n; i++) {
      uint64_t off64 = i * esz64;
      if (off64 > UINT32_MAX) return spv.fail("array store offset exceeds 32-bit range");
      uint32_t ev = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {spv_ety, ev, val_id, static_cast<uint32_t>(i)});
      uint32_t eoff = emit_u32_add(byte_off, spv.get_const_u32(static_cast<uint32_t>(off64)));
      if (!emit_mem_store(base, eoff, ety, ev, scalar_budget, depth + 1)) return false;
    }
    return spv.error.empty();
  }
  return emit_store_scalar_at(base, byte_off, ty, val_id);
}

uint32_t Compiler::splat_const_int(uint32_t bits, uint64_t val, uint32_t lanes) {
  uint32_t c = spv.get_const_int(bits, val);
  if (!c || lanes <= 1) return c;
  uint32_t vty = spv.get_vec(spv.get_int(bits), lanes);
  if (!vty) return 0;
  std::vector<uint32_t> elems(lanes, c);
  auto key = std::make_pair(vty, elems);
  auto it = spv.const_comp.find(key);
  if (it != spv.const_comp.end()) return it->second;
  uint32_t id = spv.alloc_id();
  std::vector<uint32_t> args = {vty, id};
  args.insert(args.end(), elems.begin(), elems.end());
  spv.emit_op_vec(spv.types_consts_vars, spv::OpConstantComposite, args);
  spv.const_comp[key] = id;
  return id;
}

uint32_t Compiler::emit_bf16_to_f32(uint32_t src_id, llvm::Type *bf_ty) {
  uint32_t lanes = 1u;
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(bf_ty)) lanes = vt->getNumElements();
  uint32_t u32 = spv.get_int(32);
  uint32_t f32 = spv.get_float(32);
  uint32_t u32_ty = lanes > 1 ? spv.get_vec(u32, lanes) : u32;
  uint32_t f32_ty = lanes > 1 ? spv.get_vec(f32, lanes) : f32;
  uint32_t sh16 = splat_const_int(32, 16u, lanes);
  uint32_t ext = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpUConvert, {u32_ty, ext, src_id});
  uint32_t shifted = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u32_ty, shifted, ext, sh16});
  uint32_t res = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpBitcast, {f32_ty, res, shifted});
  return spv.error.empty() ? res : 0u;
}

uint32_t Compiler::emit_f32_to_bf16(uint32_t src_id, llvm::Type *f32_llvm_ty) {
  uint32_t lanes = 1u;
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(f32_llvm_ty)) lanes = vt->getNumElements();
  uint32_t u16 = spv.get_int(16);
  uint32_t u32 = spv.get_int(32);
  uint32_t bty = spv.get_bool();
  if (!u16 || !u32 || !bty) return 0;
  uint32_t u16_ty = lanes > 1 ? spv.get_vec(u16, lanes) : u16;
  uint32_t u32_ty = lanes > 1 ? spv.get_vec(u32, lanes) : u32;
  uint32_t bool_ty = lanes > 1 ? spv.get_vec(bty, lanes) : bty;

  uint32_t u = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpBitcast, {u32_ty, u, src_id});
  uint32_t abs_u = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpBitwiseAnd,
              {u32_ty, abs_u, u, splat_const_int(32, kF32AbsMask, lanes)});
  uint32_t is_nan = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpUGreaterThan,
              {bool_ty, is_nan, abs_u, splat_const_int(32, kF32ExpMask, lanes)});
  uint32_t hi16 = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpShiftRightLogical,
              {u32_ty, hi16, u, splat_const_int(32, 16u, lanes)});
  uint32_t lsb = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32_ty, lsb, hi16, splat_const_int(32, 1u, lanes)});
  uint32_t bias = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpIAdd,
              {u32_ty, bias, splat_const_int(32, kBf16RoundBias, lanes), lsb});
  uint32_t sum = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpIAdd, {u32_ty, sum, u, bias});
  uint32_t rounded = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpShiftRightLogical,
              {u32_ty, rounded, sum, splat_const_int(32, 16u, lanes)});
  uint32_t nan_bf = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpBitwiseOr,
              {u32_ty, nan_bf, hi16, splat_const_int(32, kBf16QnanBit, lanes)});
  uint32_t sel = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpSelect, {u32_ty, sel, is_nan, nan_bf, rounded});
  uint32_t res = spv.alloc_id();
  spv.emit_op(cur_body, spv::OpUConvert, {u16_ty, res, sel});
  return spv.error.empty() ? res : 0u;
}

PtrInfo Compiler::shift_ptr_bytes(const PtrInfo &p, uint32_t delta_bytes) {
  uint32_t p_off = materialize_byte_off(p.primary_arm());
  if (delta_bytes != 0) p_off = emit_u32_add(p_off, spv.get_const_u32(delta_bytes));
  if (!p.is_dual()) {
    return PtrInfo{p.kind, p.base_id, p_off, 0, 0};
  }
  uint32_t a_off = materialize_byte_off(p.alt_arm());
  if (delta_bytes != 0) a_off = emit_u32_add(a_off, spv.get_const_u32(delta_bytes));
  return PtrInfo{p.kind, p.base_id, p_off, 0, 0, p.sel_cond_id, p.alt_kind, p.alt_base_id, a_off};
}

bool Compiler::is_ptr_readonly(const PtrInfo &p) const {
  if (p.kind == PtrKind::ConstLut) return true;
  if (p.kind == PtrKind::Buffer && (p.base_id >= kMaxBufferSlots || buffers[p.base_id].readonly)) {
    return true;
  }
  if (p.is_dual() && p.alt_kind == PtrKind::ConstLut) return true;
  if (p.is_dual() && p.alt_kind == PtrKind::Buffer &&
      (p.alt_base_id >= kMaxBufferSlots || buffers[p.alt_base_id].readonly)) {
    return true;
  }
  return false;
}

uint32_t Compiler::get_val(llvm::Value *v) {
  if (auto it = val_map.find(v); it != val_map.end()) return it->second;
  if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) return spv.emit_constant(c);
  spv.fail("reference to undefined SSA value in AIR");
  return 0;
}

uint32_t Compiler::emit_glsl_ext(uint32_t res_ty, uint32_t ext_op, std::initializer_list<uint32_t> ops) {
  uint32_t id = spv.alloc_id();
  size_t nargs = 4u + ops.size();
  if (!spv.check_op_budget(cur_body, nargs)) return 0;
  cur_body.push_back((static_cast<uint32_t>(1u + nargs) << 16) |
                     static_cast<uint32_t>(spv::OpExtInst));
  cur_body.push_back(res_ty);
  cur_body.push_back(id);
  cur_body.push_back(spv.glsl_ext_id);
  cur_body.push_back(ext_op);
  for (uint32_t a : ops) cur_body.push_back(a);
  return id;
}

} // namespace air2spv_detail
