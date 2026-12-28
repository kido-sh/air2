/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

bool Compiler::emit_inst(llvm::Instruction &inst) {
  if (!spv.error.empty()) return false;
  if (llvm::isa<llvm::PHINode>(&inst) || llvm::isa<llvm::AllocaInst>(&inst) ||
      inst.isTerminator()) {
    return true;
  }
  if (skipped_m4_mat_vec2_insts.count(&inst)) {
    return true;
  }
  if (inst.getType()->isPointerTy()) {
    /* Pointer-producing ops are tracked symbolically by resolve_ptr(). */
    if (resolve_ptr(&inst).kind == PtrKind::Invalid) return false;
    return spv.error.empty();
  }
  if (is_i64_index_only(&inst)) {
    /* Materialize in-place as u32 once per instruction (O(1), dominance-safe, zero Int64). */
    uint32_t id = materialize_narrowed_i64(&inst);
    if (!id) return false;
    narrowed_i64_vals[&inst] = id;
    return spv.error.empty();
  }

  if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
    PtrInfo ptr = resolve_ptr(li->getPointerOperand());
    if (ptr.kind == PtrKind::Invalid) return false;
    if (ptr.kind == PtrKind::FuncConst) {
      if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(li->getPointerOperand()->stripPointerCasts())) {
        auto it = fc_map.find(gv);
        if (it != fc_map.end()) {
          if (it->second.is_air_bool) {
            if (li->getType()->isIntegerTy(8)) {
              bool can_keep_bool = !li->use_empty();
              for (const llvm::User *u : li->users()) {
                if (auto *ic = llvm::dyn_cast<llvm::ICmpInst>(u)) {
                  auto pred = ic->getPredicate();
                  llvm::Value *other =
                      (ic->getOperand(0) == li) ? ic->getOperand(1) : ic->getOperand(0);
                  auto *ci = llvm::dyn_cast<llvm::ConstantInt>(other);
                  uint64_t cv = 0;
                  if ((pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE) &&
                      ci && try_get_u64(ci, cv) && (cv == 0 || cv == 1)) {
                    continue;
                  }
                  can_keep_bool = false;
                  break;
                }
                if (auto *tr = llvm::dyn_cast<llvm::TruncInst>(u)) {
                  if (tr->getType()->isIntegerTy(1)) continue;
                }
                if (auto *ze = llvm::dyn_cast<llvm::ZExtInst>(u)) {
                  if (ze->getType()->isIntegerTy()) continue;
                }
                can_keep_bool = false;
                break;
              }
              if (can_keep_bool) {
                air_bool_fc_vals[li] = it->second.spv_id;
                return true;
              }
              uint32_t u8 = spv.get_int(8);
              uint32_t c1 = spv.get_const_int(8, 1);
              uint32_t c0 = spv.get_const_int(8, 0);
              if (!u8 || !c1 || !c0) return false;
              uint32_t sel = spv.alloc_id();
              spv.emit_op(cur_body, spv::OpSelect, {u8, sel, it->second.spv_id, c1, c0});
              val_map[li] = sel;
              return spv.error.empty();
            }
            if (li->getType()->isIntegerTy(1)) {
              val_map[li] = it->second.spv_id;
              return true;
            }
            return spv.fail("boolean function constant load type mismatch");
          }
          if (li->getType() != it->second.type) {
            return spv.fail("function constant load type mismatch");
          }
          val_map[li] = it->second.spv_id;
          return true;
        }
      }
      return spv.fail("invalid function constant load");
    }
    if (ptr.kind == PtrKind::MatAlloca) {
      if (ptr.is_dual() || ptr.base_id >= mat_allocas.size()) {
        return spv.fail("invalid simdgroup_matrix alloca load");
      }
      const MatAllocaInfo &ma = mat_allocas[ptr.base_id];
      uint32_t ep = ma.var_id;
      if (ma.total_tiles > 1u) {
        uint32_t tidx = materialize_elem_idx(ptr, ma.tile_shift);
        if (!tidx) return false;
        ep = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpAccessChain, {ma.ptr_tile_ty, ep, ma.var_id, tidx});
      }
      uint32_t res = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLoad, {ma.tile_spv_ty, res, ep});
      val_map[li] = res;
      return spv.error.empty();
    }
    if (li->isAtomic()) {
      if (ptr.is_dual() || (ptr.kind != PtrKind::Workgroup && ptr.kind != PtrKind::Buffer) ||
          (!li->getType()->isIntegerTy(32) && !li->getType()->isFloatTy())) {
        return spv.fail("unsupported atomic load target or width");
      }
      if (ptr.kind != PtrKind::Workgroup) spv.uses_device_scope = true;
      uint32_t scope = spv.get_const_u32(
          ptr.kind == PtrKind::Workgroup ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                                         : static_cast<uint32_t>(spv::ScopeDevice));
      uint32_t mem_mask = ptr.kind == PtrKind::Workgroup
                              ? static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask)
                              : static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
      bool is_seq_cst = li->getOrdering() == llvm::AtomicOrdering::SequentiallyConsistent;
      uint32_t sem_bits = 0u;
      switch (li->getOrdering()) {
        case llvm::AtomicOrdering::Acquire:
        case llvm::AtomicOrdering::AcquireRelease:
        case llvm::AtomicOrdering::SequentiallyConsistent:
          sem_bits = static_cast<uint32_t>(spv::MemorySemanticsAcquireMask) | mem_mask;
          break;
        default:
          sem_bits = 0u;
          break;
      }
      if (is_seq_cst) {
        uint32_t fence_sem = spv.get_const_u32(
            static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) | mem_mask);
        spv.emit_op(cur_body, spv::OpMemoryBarrier, {scope, fence_sem});
      }
      uint32_t sem = spv.get_const_u32(sem_bits);
      uint32_t u32 = spv.get_int(32);
      uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
      if (!ep) return false;
      uint32_t raw = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpAtomicLoad, {u32, raw, ep, scope, sem});
      if (li->getType()->isFloatTy()) {
        uint32_t fv = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {spv.get_float(32), fv, raw});
        raw = fv;
      }
      val_map[li] = raw;
      return spv.error.empty();
    }
    if (is_wide_bulk_vec_type(li->getType())) {
      auto *vt = llvm::cast<llvm::FixedVectorType>(li->getType());
      uint32_t nchunks = vt->getNumElements() / 4u;
      llvm::Type *chunk_ty = llvm::FixedVectorType::get(vt->getElementType(), 4u);
      uint64_t chunk_bytes = 0;
      if (!try_type_alloc_bytes(dl, chunk_ty, chunk_bytes) || chunk_bytes == 0 ||
          chunk_bytes > UINT32_MAX) {
        return spv.fail("invalid wide vector load chunk size");
      }
      std::vector<uint32_t> chunks;
      chunks.reserve(nchunks);
      for (uint32_t c = 0; c < nchunks; c++) {
        PtrInfo cp = c == 0 ? ptr : shift_ptr_bytes(ptr, c * static_cast<uint32_t>(chunk_bytes));
        uint32_t cv = emit_mem_load_ptr(cp, chunk_ty);
        if (!cv) return false;
        chunks.push_back(cv);
      }
      wide_vec_chunks[li] = std::move(chunks);
      return spv.error.empty();
    }
    uint32_t v = emit_mem_load_ptr(ptr, li->getType());
    if (!v) return false;
    val_map[li] = v;
    return spv.error.empty();
  }

  if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
    PtrInfo ptr = resolve_ptr(si->getPointerOperand());
    if (ptr.kind == PtrKind::Invalid || ptr.kind == PtrKind::FuncConst) {
      return spv.fail("invalid store destination");
    }
    if (ptr.kind == PtrKind::MatAlloca) {
      if (ptr.is_dual() || ptr.base_id >= mat_allocas.size()) {
        return spv.fail("invalid simdgroup_matrix alloca store");
      }
      const MatAllocaInfo &ma = mat_allocas[ptr.base_id];
      uint32_t v = get_mat_operand_val(si->getValueOperand(), ma.tile_spv_ty);
      if (!v) return false;
      uint32_t ep = ma.var_id;
      if (ma.total_tiles > 1u) {
        uint32_t tidx = materialize_elem_idx(ptr, ma.tile_shift);
        if (!tidx) return false;
        ep = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpAccessChain, {ma.ptr_tile_ty, ep, ma.var_id, tidx});
      }
      spv.emit_op(cur_body, spv::OpStore, {ep, v});
      return spv.error.empty();
    }
    if (is_ptr_readonly(ptr)) {
      return spv.fail("store to readonly buffer binding");
    }
    if (si->isAtomic()) {
      if (ptr.is_dual() || (ptr.kind != PtrKind::Workgroup && ptr.kind != PtrKind::Buffer) ||
          (!si->getValueOperand()->getType()->isIntegerTy(32) &&
           !si->getValueOperand()->getType()->isFloatTy())) {
        return spv.fail("unsupported atomic store target or width");
      }
      if (ptr.kind != PtrKind::Workgroup) spv.uses_device_scope = true;
      uint32_t scope = spv.get_const_u32(
          ptr.kind == PtrKind::Workgroup ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                                         : static_cast<uint32_t>(spv::ScopeDevice));
      uint32_t mem_mask = ptr.kind == PtrKind::Workgroup
                              ? static_cast<uint32_t>(spv::MemorySemanticsWorkgroupMemoryMask)
                              : static_cast<uint32_t>(spv::MemorySemanticsUniformMemoryMask);
      bool is_seq_cst = si->getOrdering() == llvm::AtomicOrdering::SequentiallyConsistent;
      uint32_t sem_bits = 0u;
      switch (si->getOrdering()) {
        case llvm::AtomicOrdering::Release:
        case llvm::AtomicOrdering::AcquireRelease:
        case llvm::AtomicOrdering::SequentiallyConsistent:
          sem_bits = static_cast<uint32_t>(spv::MemorySemanticsReleaseMask) | mem_mask;
          break;
        default:
          sem_bits = 0u;
          break;
      }
      uint32_t sem = spv.get_const_u32(sem_bits);
      uint32_t u32 = spv.get_int(32);
      uint32_t val = get_val(si->getValueOperand());
      if (!val) return false;
      if (si->getValueOperand()->getType()->isFloatTy()) {
        uint32_t bv = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {u32, bv, val});
        val = bv;
      }
      uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
      if (!ep) return false;
      spv.emit_op(cur_body, spv::OpAtomicStore, {ep, scope, sem, val});
      if (is_seq_cst) {
        uint32_t fence_sem = spv.get_const_u32(
            static_cast<uint32_t>(spv::MemorySemanticsAcquireReleaseMask) | mem_mask);
        spv.emit_op(cur_body, spv::OpMemoryBarrier, {scope, fence_sem});
      }
      return spv.error.empty();
    }
    if (si->getValueOperand()->getType()->isPointerTy()) {
      if (ptr.is_dual() || ptr.kind != PtrKind::Function || !ptr_alloca_roots.count(ptr.base_id)) {
        return spv.fail("pointer store only supported to tracked function alloca");
      }
      const PtrAllocaInfo &pai = ptr_alloca_roots[ptr.base_id];
      llvm::Value *sv = si->getValueOperand();
      uint32_t u32 = spv.get_int(32);
      uint32_t off = 0;
      uint32_t tag = spv.get_const_u32(0u);
      if (llvm::isa<llvm::ConstantPointerNull>(sv)) {
        off = spv.get_const_u32(0u);
        tag = spv.get_const_u32(pai.has_null ? 2u : 0u);
      } else if (llvm::isa<llvm::UndefValue>(sv) || llvm::isa<llvm::PoisonValue>(sv)) {
        off = spv.get_const_u32(0u);
        tag = spv.get_const_u32(0u);
      } else {
        PtrInfo vp = resolve_ptr(sv);
        if (vp.kind == PtrKind::Invalid) return false;
        if (!vp.is_dual()) {
          if (vp.kind == pai.kind0 && vp.base_id == pai.base0) {
            tag = spv.get_const_u32(0u);
          } else if (pai.is_dual() && vp.kind == pai.kind1 && vp.base_id == pai.base1) {
            tag = spv.get_const_u32(1u);
          } else {
            return spv.fail("pointer store root mismatch in function alloca");
          }
          off = materialize_byte_off(vp);
        } else {
          if (!pai.is_dual()) {
            return spv.fail("dual-root pointer stored to single-root function alloca");
          }
          uint32_t o0 = materialize_byte_off(vp.primary_arm());
          uint32_t o1 = materialize_byte_off(vp.alt_arm());
          uint32_t sel_p = vp.sel_cond_id;
          if (vp.kind == pai.kind0 && vp.base_id == pai.base0 &&
              vp.alt_kind == pai.kind1 && vp.alt_base_id == pai.base1) {
            off = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpSelect, {u32, off, sel_p, o0, o1});
            tag = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpSelect,
                        {u32, tag, sel_p, spv.get_const_u32(0u), spv.get_const_u32(1u)});
          } else if (vp.kind == pai.kind1 && vp.base_id == pai.base1 &&
                     vp.alt_kind == pai.kind0 && vp.alt_base_id == pai.base0) {
            off = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpSelect, {u32, off, sel_p, o0, o1});
            tag = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpSelect,
                        {u32, tag, sel_p, spv.get_const_u32(1u), spv.get_const_u32(0u)});
          } else {
            return spv.fail("dual-root pointer store root mismatch in function alloca");
          }
        }
        if (pai.has_null) {
          uint32_t is_null = get_ptr_is_null(sv);
          if (is_null != spv.get_const_bool(false)) {
            uint32_t ntag = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpSelect,
                        {u32, ntag, is_null, spv.get_const_u32(2u), tag});
            tag = ntag;
          }
        }
      }
      llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
      if (!emit_mem_store_ptr(ptr, i32_ty, off)) return false;
      if (pai.is_dual() || pai.has_null) {
        if (!emit_mem_store_ptr(shift_ptr_bytes(ptr, 4u), i32_ty, tag)) return false;
      }
      return true;
    }
    if (is_wide_bulk_vec_type(si->getValueOperand()->getType())) {
      llvm::Value *sv = si->getValueOperand();
      auto *vt = llvm::cast<llvm::FixedVectorType>(sv->getType());
      uint32_t nchunks = vt->getNumElements() / 4u;
      llvm::Type *chunk_ty = llvm::FixedVectorType::get(vt->getElementType(), 4u);
      uint64_t chunk_bytes = 0;
      if (!try_type_alloc_bytes(dl, chunk_ty, chunk_bytes) || chunk_bytes == 0 ||
          chunk_bytes > UINT32_MAX) {
        return spv.fail("invalid wide vector store chunk size");
      }
      auto wit = wide_vec_chunks.find(sv);
      if (wit != wide_vec_chunks.end() && wit->second.size() == nchunks) {
        for (uint32_t c = 0; c < nchunks; c++) {
          PtrInfo cp = c == 0 ? ptr : shift_ptr_bytes(ptr, c * static_cast<uint32_t>(chunk_bytes));
          if (!emit_mem_store_ptr(cp, chunk_ty, wit->second[c])) return false;
        }
        return spv.error.empty();
      }
      if (llvm::isa<llvm::ConstantAggregateZero>(sv) || llvm::isa<llvm::UndefValue>(sv) ||
          llvm::isa<llvm::PoisonValue>(sv)) {
        uint32_t cty_spv = spv.map_llvm_type(chunk_ty);
        if (!cty_spv) return false;
        uint32_t cv = llvm::isa<llvm::ConstantAggregateZero>(sv) ? spv.get_null(cty_spv)
                                                                 : spv.get_undef(cty_spv);
        for (uint32_t c = 0; c < nchunks; c++) {
          PtrInfo cp = c == 0 ? ptr : shift_ptr_bytes(ptr, c * static_cast<uint32_t>(chunk_bytes));
          if (!emit_mem_store_ptr(cp, chunk_ty, cv)) return false;
        }
        return spv.error.empty();
      }
      return spv.fail("unsupported wide vector store operand");
    }
    if (!spv.hw_caps.has_int64 && si->getValueOperand()->getType()->isIntegerTy(64)) {
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(si->getValueOperand())) {
        uint64_t val = ci->getZExtValue();
        llvm::Type *u32_ty = llvm::Type::getInt32Ty(mod.getContext());
        if (!emit_mem_store_ptr(ptr, u32_ty, spv.get_const_u32(static_cast<uint32_t>(val)))) {
          return false;
        }
        PtrInfo hi = shift_ptr_bytes(ptr, 4u);
        return emit_mem_store_ptr(hi, u32_ty,
                                  spv.get_const_u32(static_cast<uint32_t>(val >> 32)));
      }
    }
    uint32_t v = get_val(si->getValueOperand());
    if (!v) return false;
    return emit_mem_store_ptr(ptr, si->getValueOperand()->getType(), v);
  }

  if (auto *rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
    PtrInfo ptr = resolve_ptr(rmw->getPointerOperand());
    if (ptr.is_dual() || (ptr.kind != PtrKind::Buffer && ptr.kind != PtrKind::Workgroup)) {
      return spv.fail("atomicrmw requires single-root buffer or workgroup memory");
    }
    if (is_ptr_readonly(ptr)) {
      return spv.fail("atomicrmw on readonly buffer binding");
    }
    if (!rmw->getType()->isIntegerTy(32)) return spv.fail("atomicrmw currently supports i32");
    uint32_t ep = emit_elem_ptr(ptr, materialize_elem_idx(ptr, 2));
    if (!ep) return false;
    uint32_t val = get_val(rmw->getValOperand());
    if (!val) return false;
    if (ptr.kind != PtrKind::Workgroup) {
      spv.uses_device_scope = true;
    }
    uint32_t scope = spv.get_const_u32(
        ptr.kind == PtrKind::Workgroup ? static_cast<uint32_t>(spv::ScopeWorkgroup)
                                       : static_cast<uint32_t>(spv::ScopeDevice));
    uint32_t sem = spv.get_const_u32(0u);
    spv::Op op = spv::OpNop;
    switch (rmw->getOperation()) {
    case llvm::AtomicRMWInst::Xchg: op = spv::OpAtomicExchange; break;
    case llvm::AtomicRMWInst::Add: op = spv::OpAtomicIAdd; break;
    case llvm::AtomicRMWInst::Sub: op = spv::OpAtomicISub; break;
    case llvm::AtomicRMWInst::And: op = spv::OpAtomicAnd; break;
    case llvm::AtomicRMWInst::Or: op = spv::OpAtomicOr; break;
    case llvm::AtomicRMWInst::Xor: op = spv::OpAtomicXor; break;
    case llvm::AtomicRMWInst::Max: op = spv::OpAtomicSMax; break;
    case llvm::AtomicRMWInst::Min: op = spv::OpAtomicSMin; break;
    case llvm::AtomicRMWInst::UMax: op = spv::OpAtomicUMax; break;
    case llvm::AtomicRMWInst::UMin: op = spv::OpAtomicUMin; break;
    default: return spv.fail("unsupported atomicrmw operation");
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {spv.get_int(32), id, ep, scope, sem, val});
    val_map[rmw] = id;
    return true;
  }

  if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
    return emit_call(ci);
  }

  if (auto *fi = llvm::dyn_cast<llvm::FreezeInst>(&inst)) {
    uint32_t v = get_val(fi->getOperand(0));
    if (!v) return false;
    val_map[fi] = v;
    return true;
  }

  if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
    auto cmit = coop_mat_vals.find(sel);
    if (cmit != coop_mat_vals.end() || is_metal4_mat_vec_type(sel->getType())) {
      uint32_t sel_rty = 0;
      if (cmit != coop_mat_vals.end()) {
        sel_rty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      } else {
        sel_rty = get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(sel->getType()));
      }
      if (!sel_rty) return false;
      uint32_t cond = get_val(sel->getCondition());
      uint32_t tv = get_mat_operand_val(sel->getTrueValue(), sel_rty);
      uint32_t fv = get_mat_operand_val(sel->getFalseValue(), sel_rty);
      if (!cond || !tv || !fv) return false;
      if (cmit == coop_mat_vals.end() && sel->getCondition()->getType()->isIntegerTy(1)) {
        uint32_t vb = spv.get_vec(spv.get_bool(), 2u);
        uint32_t splat = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpCompositeConstruct, {vb, splat, cond, cond});
        cond = splat;
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {sel_rty, id, cond, tv, fv});
      val_map[sel] = id;
      return spv.error.empty();
    }
  }

  if (auto *ee = llvm::dyn_cast<llvm::ExtractElementInst>(&inst)) {
    if (is_metal4_mat_vec_type(ee->getVectorOperand()->getType())) {
      auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ee->getIndexOperand());
      uint32_t idx = 0;
      if (!ci || !try_get_u32(ci, idx) || idx >= 2u) {
        return spv.fail("simdgroup_matrix extractelement index out of thread-element bounds");
      }
      uint32_t vec_ty = get_mat_fallback_vec_type(
          get_simdgroup_mat_elem_bits(ee->getVectorOperand()->getType()));
      uint32_t elem_spv = spv.map_llvm_type(ee->getType());
      if (!vec_ty || !elem_spv) return false;
      uint32_t vec = get_mat_operand_val(ee->getVectorOperand(), vec_ty);
      if (!vec) return false;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeExtract, {elem_spv, id, vec, idx});
      val_map[ee] = id;
      return spv.error.empty();
    }
  }

  if (auto *ie = llvm::dyn_cast<llvm::InsertElementInst>(&inst)) {
    if (is_metal4_mat_vec_type(ie->getType())) {
      auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
      uint32_t idx = 0;
      if (!ci || !try_get_u32(ci, idx) || idx >= 2u) {
        return spv.fail("simdgroup_matrix insertelement index out of thread-element bounds");
      }
      uint32_t vec_ty = get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(ie->getType()));
      if (!vec_ty) return false;
      uint32_t vec = get_mat_operand_val(ie->getOperand(0), vec_ty);
      uint32_t elem = get_val(ie->getOperand(1));
      if (!vec || !elem) return false;
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpCompositeInsert, {vec_ty, id, elem, vec, idx});
      val_map[ie] = id;
      return spv.error.empty();
    }
  }

  if (auto *sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(&inst)) {
    if (is_metal4_mat_vec_type(sv->getType()) ||
        is_metal4_mat_vec_type(sv->getOperand(0)->getType())) {
      auto *dst_vt = llvm::dyn_cast<llvm::FixedVectorType>(sv->getType());
      auto *src_vt = llvm::dyn_cast<llvm::FixedVectorType>(sv->getOperand(0)->getType());
      if (!dst_vt || !src_vt) {
        return spv.fail("unsupported simdgroup_matrix shufflevector type");
      }
      bool dst_is_m4 = is_metal4_mat_vec_type(dst_vt);
      bool src_is_m4 = is_metal4_mat_vec_type(src_vt);
      uint32_t src_n = src_vt->getNumElements();
      uint32_t src_eff = src_is_m4 ? 2u : src_n;
      uint32_t out_lanes = dst_is_m4 ? 2u : dst_vt->getNumElements();
      if (src_eff < 2u || src_eff > 4u || out_lanes < 2u || out_lanes > 4u) {
        return spv.fail("unsupported simdgroup_matrix shufflevector width");
      }
      uint32_t dst_spv = dst_is_m4
                             ? get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(dst_vt))
                             : spv.map_llvm_type(dst_vt);
      uint32_t src_spv = src_is_m4
                             ? get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(src_vt))
                             : spv.map_llvm_type(src_vt);
      if (!dst_spv || !src_spv) return false;
      uint32_t v1 = src_is_m4 ? get_mat_operand_val(sv->getOperand(0), src_spv)
                              : get_val(sv->getOperand(0));
      uint32_t v2 = src_is_m4 ? get_mat_operand_val(sv->getOperand(1), src_spv)
                              : get_val(sv->getOperand(1));
      if (!v1 || !v2) return false;
      std::vector<uint32_t> spv_mask;
      spv_mask.reserve(out_lanes);
      bool is_ident_v1 = (src_eff == out_lanes);
      for (uint32_t k = 0; k < out_lanes; k++) {
        int m = sv->getMaskValue(static_cast<int>(k));
        uint32_t mapped = kSpvUndefLane;
        if (m < 0) {
          mapped = kSpvUndefLane;
        } else if (static_cast<uint32_t>(m) < src_eff) {
          mapped = static_cast<uint32_t>(m);
        } else if (static_cast<uint32_t>(m) >= src_n &&
                   static_cast<uint32_t>(m) < src_n + src_eff) {
          mapped = src_eff + (static_cast<uint32_t>(m) - src_n);
        } else {
          return spv.fail("simdgroup_matrix shufflevector lane out of thread-element bounds");
        }
        if (mapped != k) is_ident_v1 = false;
        spv_mask.push_back(mapped);
      }
      if (is_ident_v1) {
        val_map[sv] = v1;
        return spv.error.empty();
      }
      uint32_t id = spv.alloc_id();
      std::vector<uint32_t> args = {dst_spv, id, v1, v2};
      args.insert(args.end(), spv_mask.begin(), spv_mask.end());
      spv.emit_op_vec(cur_body, spv::OpVectorShuffle, args);
      val_map[sv] = id;
      return spv.error.empty();
    }
  }

  uint32_t rty = spv.map_llvm_type(inst.getType());
  if (!rty) return false;

  if (auto *uo = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
    if (uo->getOpcode() == llvm::Instruction::FNeg) {
      uint32_t a = get_val(uo->getOperand(0));
      if (!a) return false;
      if (uo->getType()->getScalarType()->isBFloatTy()) {
        uint32_t lanes = 1u;
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(uo->getType())) lanes = vt->getNumElements();
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseXor,
                    {rty, id, a, splat_const_int(16, kBf16SignBit, lanes)});
        val_map[uo] = id;
        return spv.error.empty();
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpFNegate, {rty, id, a});
      val_map[uo] = id;
      return true;
    }
    return spv.fail("unsupported unary operator");
  }

  if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
    uint32_t a = get_val(bo->getOperand(0));
    uint32_t b = get_val(bo->getOperand(1));
    if (!a || !b) return false;
    if (bo->getType()->getScalarType()->isBFloatTy()) {
      spv::Op fop = spv::OpNop;
      switch (bo->getOpcode()) {
      case llvm::Instruction::FAdd: fop = spv::OpFAdd; break;
      case llvm::Instruction::FSub: fop = spv::OpFSub; break;
      case llvm::Instruction::FMul: fop = spv::OpFMul; break;
      case llvm::Instruction::FDiv: fop = spv::OpFDiv; break;
      case llvm::Instruction::FRem: fop = spv::OpFRem; break;
      default: return spv.fail("unsupported bfloat binary operator");
      }
      uint32_t af = emit_bf16_to_f32(a, bo->getType());
      uint32_t bf = emit_bf16_to_f32(b, bo->getType());
      if (!af || !bf) return false;
      uint32_t lanes = 1u;
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(bo->getType())) lanes = vt->getNumElements();
      llvm::Type *f32_llvm = lanes > 1 ? static_cast<llvm::Type *>(
                                             llvm::FixedVectorType::get(llvm::Type::getFloatTy(mod.getContext()), lanes))
                                       : static_cast<llvm::Type *>(llvm::Type::getFloatTy(mod.getContext()));
      uint32_t f32_ty = spv.map_llvm_type(f32_llvm);
      uint32_t rf = spv.alloc_id();
      spv.emit_op(cur_body, fop, {f32_ty, rf, af, bf});
      uint32_t res = emit_f32_to_bf16(rf, f32_llvm);
      if (!res) return false;
      val_map[bo] = res;
      return spv.error.empty();
    }
    bool is_bool = bo->getType()->getScalarType()->isIntegerTy(1);
    if (is_bool && bo->getOpcode() != llvm::Instruction::And &&
        bo->getOpcode() != llvm::Instruction::Or &&
        bo->getOpcode() != llvm::Instruction::Xor) {
      return spv.fail("unsupported boolean arithmetic operator in AIR");
    }
    spv::Op op = spv::OpNop;
    switch (bo->getOpcode()) {
    case llvm::Instruction::Add: op = spv::OpIAdd; break;
    case llvm::Instruction::Sub: op = spv::OpISub; break;
    case llvm::Instruction::Mul: op = spv::OpIMul; break;
    case llvm::Instruction::UDiv: op = spv::OpUDiv; break;
    case llvm::Instruction::SDiv: op = spv::OpSDiv; break;
    case llvm::Instruction::URem: op = spv::OpUMod; break;
    case llvm::Instruction::SRem: op = spv::OpSRem; break;
    case llvm::Instruction::FAdd: op = spv::OpFAdd; break;
    case llvm::Instruction::FSub: op = spv::OpFSub; break;
    case llvm::Instruction::FMul: op = spv::OpFMul; break;
    case llvm::Instruction::FDiv: op = spv::OpFDiv; break;
    case llvm::Instruction::FRem: op = spv::OpFRem; break;
    case llvm::Instruction::Shl: op = spv::OpShiftLeftLogical; break;
    case llvm::Instruction::LShr: op = spv::OpShiftRightLogical; break;
    case llvm::Instruction::AShr: op = spv::OpShiftRightArithmetic; break;
    case llvm::Instruction::And: op = is_bool ? spv::OpLogicalAnd : spv::OpBitwiseAnd; break;
    case llvm::Instruction::Or: op = is_bool ? spv::OpLogicalOr : spv::OpBitwiseOr; break;
    case llvm::Instruction::Xor:
      if (is_bool) {
        /* Avoid OpLogicalNotEqual (miscompiled on ARM Mali Vulkan drivers). */
        if (rty == spv.get_bool()) {
          uint32_t ct = spv.get_const_bool(true);
          uint32_t cf = spv.get_const_bool(false);
          if (b == ct) {
            uint32_t nid = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpLogicalNot, {rty, nid, a});
            val_map[bo] = nid;
            return spv.error.empty();
          }
          if (a == ct) {
            uint32_t nid = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpLogicalNot, {rty, nid, b});
            val_map[bo] = nid;
            return spv.error.empty();
          }
          if (b == cf) {
            val_map[bo] = a;
            return spv.error.empty();
          }
          if (a == cf) {
            val_map[bo] = b;
            return spv.error.empty();
          }
        }
        uint32_t not_b = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLogicalNot, {rty, not_b, b});
        uint32_t sel = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpSelect, {rty, sel, a, not_b, b});
        val_map[bo] = sel;
        return spv.error.empty();
      }
      op = spv::OpBitwiseXor;
      break;
    default: return spv.fail("unsupported binary operator");
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {rty, id, a, b});
    val_map[bo] = id;
    return spv.error.empty();
  }

  if (auto *ic = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
    llvm::Type *op_ty = ic->getOperand(0)->getType();
    if (op_ty->isPointerTy()) {
      auto pred = ic->getPredicate();
      if (pred != llvm::ICmpInst::ICMP_EQ && pred != llvm::ICmpInst::ICMP_NE) {
        return spv.fail("unsupported pointer icmp predicate");
      }
      llvm::Value *op0 = ic->getOperand(0);
      llvm::Value *op1 = ic->getOperand(1);
      uint32_t bty = spv.get_bool();
      uint32_t eq_id = 0;
      bool n0 = llvm::isa<llvm::ConstantPointerNull>(op0);
      bool n1 = llvm::isa<llvm::ConstantPointerNull>(op1);
      if (n0 && n1) {
        eq_id = spv.get_const_bool(true);
      } else if (n0) {
        eq_id = get_ptr_is_null(op1);
      } else if (n1) {
        eq_id = get_ptr_is_null(op0);
      } else {
        PtrInfo pa = resolve_ptr(op0);
        PtrInfo pb = resolve_ptr(op1);
        if (pa.kind == PtrKind::Invalid || pb.kind == PtrKind::Invalid) return false;
        if (pa.is_dual() || pb.is_dual()) {
          return spv.fail("pointer comparison on dual-root selected pointer not supported");
        }
        uint32_t same_addr = 0;
        if (pa.kind == pb.kind && pa.base_id == pb.base_id) {
          uint32_t oa = materialize_byte_off(pa);
          uint32_t ob = materialize_byte_off(pb);
          same_addr = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpIEqual, {bty, same_addr, oa, ob});
        } else if (pa.kind == PtrKind::Buffer && pb.kind == PtrKind::Buffer &&
                   pa.base_id < kPcBufSlots && pb.base_id < kPcBufSlots) {
          uint32_t ida = emit_pc_load(0u, pa.base_id);
          uint32_t idb = emit_pc_load(0u, pb.base_id);
          uint32_t same_id = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpIEqual, {bty, same_id, ida, idb});
          uint32_t off_a = emit_u32_add(emit_buf_pc_base_off(pa.base_id), materialize_byte_off(pa));
          uint32_t off_b = emit_u32_add(emit_buf_pc_base_off(pb.base_id), materialize_byte_off(pb));
          uint32_t same_off = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpIEqual, {bty, same_off, off_a, off_b});
          same_addr = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalAnd, {bty, same_addr, same_id, same_off});
        } else {
          same_addr = spv.get_const_bool(false);
        }
        uint32_t na = get_ptr_is_null(op0);
        uint32_t nb = get_ptr_is_null(op1);
        uint32_t cf = spv.get_const_bool(false);
        if (na == cf && nb == cf) {
          eq_id = same_addr;
        } else {
          uint32_t both_null = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalAnd, {bty, both_null, na, nb});
          uint32_t any_null = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalOr, {bty, any_null, na, nb});
          uint32_t neither_null = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalNot, {bty, neither_null, any_null});
          uint32_t nonnull_eq = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalAnd, {bty, nonnull_eq, neither_null, same_addr});
          eq_id = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalOr, {bty, eq_id, both_null, nonnull_eq});
        }
      }
      if (pred == llvm::ICmpInst::ICMP_NE) {
        uint32_t neq = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLogicalNot, {bty, neq, eq_id});
        val_map[ic] = neq;
      } else {
        val_map[ic] = eq_id;
      }
      return spv.error.empty();
    }
    if (op_ty->isIntegerTy(8) && !air_bool_fc_vals.empty()) {
      auto it0 = air_bool_fc_vals.find(ic->getOperand(0));
      auto it1 = air_bool_fc_vals.find(ic->getOperand(1));
      if (it0 != air_bool_fc_vals.end() || it1 != air_bool_fc_vals.end()) {
        uint32_t bid = (it0 != air_bool_fc_vals.end()) ? it0->second : it1->second;
        llvm::Value *other =
            (it0 != air_bool_fc_vals.end()) ? ic->getOperand(1) : ic->getOperand(0);
        auto *ci = llvm::dyn_cast<llvm::ConstantInt>(other);
        uint64_t cv = 0;
        if (ci && try_get_u64(ci, cv) && (cv == 0 || cv == 1) &&
            (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ ||
             ic->getPredicate() == llvm::ICmpInst::ICMP_NE)) {
          bool invert = (ic->getPredicate() == llvm::ICmpInst::ICMP_EQ) ? (cv == 0) : (cv == 1);
          if (invert) {
            uint32_t nid = spv.alloc_id();
            spv.emit_op(cur_body, spv::OpLogicalNot, {rty, nid, bid});
            val_map[ic] = nid;
          } else {
            val_map[ic] = bid;
          }
          return spv.error.empty();
        }
      }
    }
    uint32_t a = 0, b = 0;
    if (op_ty->isIntegerTy(64) &&
        (is_i64_index_only(ic->getOperand(0)) || is_i64_index_only(ic->getOperand(1)))) {
      a = get_index_u32(ic->getOperand(0));
      b = get_index_u32(ic->getOperand(1));
    } else {
      a = get_val(ic->getOperand(0));
      b = get_val(ic->getOperand(1));
    }
    if (!a || !b) return false;
    bool is_bool = op_ty->getScalarType()->isIntegerTy(1);
    auto pred = ic->getPredicate();
    if (is_bool && pred == llvm::ICmpInst::ICMP_NE) {
      /* Avoid OpLogicalNotEqual (miscompiled on ARM Mali Vulkan drivers). */
      if (rty == spv.get_bool()) {
        uint32_t ct = spv.get_const_bool(true);
        uint32_t cf = spv.get_const_bool(false);
        if (b == ct) {
          uint32_t nid = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalNot, {rty, nid, a});
          val_map[ic] = nid;
          return spv.error.empty();
        }
        if (a == ct) {
          uint32_t nid = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpLogicalNot, {rty, nid, b});
          val_map[ic] = nid;
          return spv.error.empty();
        }
        if (b == cf) {
          val_map[ic] = a;
          return spv.error.empty();
        }
        if (a == cf) {
          val_map[ic] = b;
          return spv.error.empty();
        }
      }
      uint32_t not_b = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpLogicalNot, {rty, not_b, b});
      uint32_t sel = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {rty, sel, a, not_b, b});
      val_map[ic] = sel;
      return spv.error.empty();
    }
    spv::Op op = spv::OpNop;
    switch (pred) {
    case llvm::ICmpInst::ICMP_EQ: op = is_bool ? spv::OpLogicalEqual : spv::OpIEqual; break;
    case llvm::ICmpInst::ICMP_NE: op = spv::OpINotEqual; break;
    case llvm::ICmpInst::ICMP_UGT: op = spv::OpUGreaterThan; break;
    case llvm::ICmpInst::ICMP_UGE: op = spv::OpUGreaterThanEqual; break;
    case llvm::ICmpInst::ICMP_ULT: op = spv::OpULessThan; break;
    case llvm::ICmpInst::ICMP_ULE: op = spv::OpULessThanEqual; break;
    case llvm::ICmpInst::ICMP_SGT: op = spv::OpSGreaterThan; break;
    case llvm::ICmpInst::ICMP_SGE: op = spv::OpSGreaterThanEqual; break;
    case llvm::ICmpInst::ICMP_SLT: op = spv::OpSLessThan; break;
    case llvm::ICmpInst::ICMP_SLE: op = spv::OpSLessThanEqual; break;
    default: return spv.fail("unsupported icmp predicate");
    }
    if (is_bool && pred != llvm::ICmpInst::ICMP_EQ && pred != llvm::ICmpInst::ICMP_NE) {
      bool is_signed = (pred == llvm::ICmpInst::ICMP_SGT || pred == llvm::ICmpInst::ICMP_SGE ||
                        pred == llvm::ICmpInst::ICMP_SLT || pred == llvm::ICmpInst::ICMP_SLE);
      uint32_t u32 = spv.get_int(32);
      uint32_t cmp_ty = u32;
      uint32_t c_true = spv.get_const_u32(is_signed ? UINT32_MAX : 1u);
      uint32_t c_false = spv.get_const_u32(0u);
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(op_ty)) {
        unsigned n = vt->getNumElements();
        cmp_ty = spv.get_vec(u32, n);
        uint32_t v1 = spv.alloc_id(), v0 = spv.alloc_id();
        std::vector<uint32_t> a1 = {cmp_ty, v1}, a0 = {cmp_ty, v0};
        for (unsigned i = 0; i < n; i++) {
          a1.push_back(c_true);
          a0.push_back(c_false);
        }
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a1);
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a0);
        c_true = v1;
        c_false = v0;
      }
      uint32_t a32 = spv.alloc_id(), b32 = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {cmp_ty, a32, a, c_true, c_false});
      spv.emit_op(cur_body, spv::OpSelect, {cmp_ty, b32, b, c_true, c_false});
      a = a32;
      b = b32;
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {rty, id, a, b});
    val_map[ic] = id;
    return spv.error.empty();
  }

  if (auto *fc = llvm::dyn_cast<llvm::FCmpInst>(&inst)) {
    uint32_t a = get_val(fc->getOperand(0));
    uint32_t b = get_val(fc->getOperand(1));
    if (!a || !b) return false;
    if (fc->getOperand(0)->getType()->getScalarType()->isBFloatTy()) {
      a = emit_bf16_to_f32(a, fc->getOperand(0)->getType());
      b = emit_bf16_to_f32(b, fc->getOperand(1)->getType());
      if (!a || !b) return false;
    }
    spv::Op op = spv::OpNop;
    switch (fc->getPredicate()) {
    case llvm::FCmpInst::FCMP_FALSE:
      val_map[fc] = spv.get_null(rty);
      return true;
    case llvm::FCmpInst::FCMP_TRUE: {
      if (fc->getType()->isIntegerTy(1)) {
        val_map[fc] = spv.get_const_bool(true);
        return true;
      }
      auto *vt = llvm::cast<llvm::FixedVectorType>(fc->getType());
      std::vector<uint32_t> ones(vt->getNumElements(), spv.get_const_bool(true));
      uint32_t id = spv.alloc_id();
      std::vector<uint32_t> args = {rty, id};
      args.insert(args.end(), ones.begin(), ones.end());
      spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
      val_map[fc] = id;
      return true;
    }
    case llvm::FCmpInst::FCMP_OEQ: op = spv::OpFOrdEqual; break;
    case llvm::FCmpInst::FCMP_OGT: op = spv::OpFOrdGreaterThan; break;
    case llvm::FCmpInst::FCMP_OGE: op = spv::OpFOrdGreaterThanEqual; break;
    case llvm::FCmpInst::FCMP_OLT: op = spv::OpFOrdLessThan; break;
    case llvm::FCmpInst::FCMP_OLE: op = spv::OpFOrdLessThanEqual; break;
    case llvm::FCmpInst::FCMP_ONE: op = spv::OpFOrdNotEqual; break;
    case llvm::FCmpInst::FCMP_ORD: op = spv::OpOrdered; break;
    case llvm::FCmpInst::FCMP_UNO: op = spv::OpUnordered; break;
    case llvm::FCmpInst::FCMP_UEQ: op = spv::OpFUnordEqual; break;
    case llvm::FCmpInst::FCMP_UGT: op = spv::OpFUnordGreaterThan; break;
    case llvm::FCmpInst::FCMP_UGE: op = spv::OpFUnordGreaterThanEqual; break;
    case llvm::FCmpInst::FCMP_ULT: op = spv::OpFUnordLessThan; break;
    case llvm::FCmpInst::FCMP_ULE: op = spv::OpFUnordLessThanEqual; break;
    case llvm::FCmpInst::FCMP_UNE: op = spv::OpFUnordNotEqual; break;
    default: return spv.fail("unsupported fcmp predicate");
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {rty, id, a, b});
    val_map[fc] = id;
    return true;
  }

  if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
    uint32_t cond = get_val(sel->getCondition());
    uint32_t tv = get_val(sel->getTrueValue());
    uint32_t fv = get_val(sel->getFalseValue());
    if (!cond || !tv || !fv) return false;
    uint32_t sel_rty = rty;
    auto cmit = coop_mat_vals.find(sel);
    if (cmit != coop_mat_vals.end()) {
      sel_rty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
      if (!sel_rty) return false;
    } else if (sel->getCondition()->getType()->isIntegerTy(1) && sel->getType()->isVectorTy()) {
      /* Scalar condition selecting vector -> splat cond to vector bool for SPIR-V 1.6 legality. */
      unsigned n = llvm::cast<llvm::FixedVectorType>(sel->getType())->getNumElements();
      uint32_t vb = spv.get_vec(spv.get_bool(), n);
      uint32_t splat = spv.alloc_id();
      std::vector<uint32_t> args = {vb, splat};
      for (unsigned i = 0; i < n; i++) args.push_back(cond);
      spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, args);
      cond = splat;
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpSelect, {sel_rty, id, cond, tv, fv});
    val_map[sel] = id;
    return true;
  }

  if (auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
    llvm::Value *src_v = cast->getOperand(0);
    llvm::Type *sty = src_v->getType();
    llvm::Type *dty = cast->getType();
    if (cast->getOpcode() == llvm::Instruction::PtrToInt) {
      if (!dty->isIntegerTy()) return spv.fail("unsupported ptrtoint destination type");
      uint32_t dbits = dty->getIntegerBitWidth();
      if (dbits != 8u && dbits != 16u && dbits != 32u && dbits != 64u) {
        return spv.fail("unsupported ptrtoint integer width");
      }
      uint32_t off32 = 0, hi32 = 0;
      if (!emit_ptr_to_u32_pair(src_v, off32, hi32)) return false;
      if (dbits == 64u) {
        uint32_t u64 = spv.get_int(64);
        if (!u64) return false;
        uint32_t lo64 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUConvert, {u64, lo64, off32});
        uint32_t hi64 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpUConvert, {u64, hi64, hi32});
        uint32_t sh = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftLeftLogical, {u64, sh, hi64, spv.get_const_int(64, 32)});
        uint32_t addr64 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseOr, {u64, addr64, sh, lo64});
        val_map[cast] = addr64;
        return spv.error.empty();
      }
      if (dbits == 32u) {
        val_map[cast] = off32;
        return spv.error.empty();
      }
      uint32_t res = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {rty, res, off32});
      val_map[cast] = res;
      return spv.error.empty();
    }
    if (cast->getOpcode() == llvm::Instruction::Trunc && is_i64_index_only(src_v)) {
      uint32_t u32_src = get_index_u32(src_v);
      if (!u32_src) return false;
      if (dty->isIntegerTy(32)) {
        val_map[cast] = u32_src;
        return true;
      }
      if (dty->isIntegerTy(1)) {
        uint32_t u32 = spv.get_int(32);
        uint32_t masked = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, masked, u32_src, spv.get_const_u32(1u)});
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpINotEqual, {rty, id, masked, spv.get_const_u32(0u)});
        val_map[cast] = id;
        return spv.error.empty();
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpUConvert, {rty, id, u32_src});
      val_map[cast] = id;
      return spv.error.empty();
    }
    if (sty->isIntegerTy(8) && !air_bool_fc_vals.empty()) {
      if (auto bit = air_bool_fc_vals.find(src_v); bit != air_bool_fc_vals.end()) {
        if (cast->getOpcode() == llvm::Instruction::Trunc && dty->isIntegerTy(1)) {
          val_map[cast] = bit->second;
          return true;
        }
        if (cast->getOpcode() == llvm::Instruction::ZExt && dty->isIntegerTy()) {
          uint32_t bw = dty->getIntegerBitWidth();
          uint32_t c_one = spv.get_const_int(bw, 1);
          uint32_t c_zero = spv.get_const_int(bw, 0);
          if (!c_one || !c_zero) return false;
          uint32_t id = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpSelect, {rty, id, bit->second, c_one, c_zero});
          val_map[cast] = id;
          return spv.error.empty();
        }
      }
    }
    uint32_t src = get_val(src_v);
    if (!src) return false;

    /* Handle bool (i1) <-> int conversions without invalid OpUConvert/OpSConvert on OpTypeBool. */
    if (sty->getScalarType()->isIntegerTy(1) &&
        (cast->getOpcode() == llvm::Instruction::ZExt ||
         cast->getOpcode() == llvm::Instruction::SExt)) {
      uint32_t bw = dty->getScalarType()->getIntegerBitWidth();
      uint64_t one_bits = (cast->getOpcode() == llvm::Instruction::ZExt) ? 1ULL : ~0ULL;
      uint32_t c_one = spv.get_const_int(bw, one_bits);
      uint32_t c_zero = spv.get_const_int(bw, 0);
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(dty)) {
        unsigned n = vt->getNumElements();
        uint32_t v1 = spv.alloc_id(), v0 = spv.alloc_id();
        std::vector<uint32_t> a1 = {rty, v1}, a0 = {rty, v0};
        for (unsigned i = 0; i < n; i++) {
          a1.push_back(c_one);
          a0.push_back(c_zero);
        }
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a1);
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a0);
        c_one = v1;
        c_zero = v0;
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {rty, id, src, c_one, c_zero});
      val_map[cast] = id;
      return true;
    }
    if (dty->getScalarType()->isIntegerTy(1) && cast->getOpcode() == llvm::Instruction::Trunc) {
      uint32_t bw = sty->getScalarType()->getIntegerBitWidth();
      uint32_t sty_spv = spv.map_llvm_type(sty);
      uint32_t c_one = spv.get_const_int(bw, 1);
      uint32_t c_zero = spv.get_const_int(bw, 0);
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(sty)) {
        unsigned n = vt->getNumElements();
        uint32_t v1 = spv.alloc_id(), v0 = spv.alloc_id();
        std::vector<uint32_t> a1 = {sty_spv, v1}, a0 = {sty_spv, v0};
        for (unsigned i = 0; i < n; i++) {
          a1.push_back(c_one);
          a0.push_back(c_zero);
        }
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a1);
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a0);
        c_one = v1;
        c_zero = v0;
      }
      uint32_t masked = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {sty_spv, masked, src, c_one});
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpINotEqual, {rty, id, masked, c_zero});
      val_map[cast] = id;
      return true;
    }

    /* Handle bool (i1) <-> float conversions without invalid OpConvert* on OpTypeBool. */
    if (sty->getScalarType()->isIntegerTy(1) &&
        (cast->getOpcode() == llvm::Instruction::UIToFP ||
         cast->getOpcode() == llvm::Instruction::SIToFP)) {
      llvm::Type *dsc = dty->getScalarType();
      if (!dsc->isHalfTy() && !dsc->isFloatTy() && !dsc->isBFloatTy()) {
        return spv.fail("unsupported bool-to-fp cast");
      }
      bool is_signed = (cast->getOpcode() == llvm::Instruction::SIToFP);
      uint32_t c_one = 0;
      uint32_t c_zero = 0;
      if (dsc->isBFloatTy()) {
        c_one = spv.get_const_int(16, is_signed ? kBf16NegOneBits : kBf16OneBits);
        c_zero = spv.get_const_int(16, 0u);
      } else {
        uint32_t bits = dsc->isHalfTy() ? 16u : 32u;
        uint64_t one_bits =
            bits == 16u ? (is_signed ? kF16NegOneBits : kF16OneBits)
                        : (is_signed ? kF32NegOneBits : kF32OneBits);
        c_one = spv.get_const_fp_bits(bits, one_bits);
        c_zero = spv.get_const_fp_bits(bits, 0u);
      }
      if (!c_one || !c_zero) return false;
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(dty)) {
        unsigned n = vt->getNumElements();
        uint32_t v1 = spv.alloc_id(), v0 = spv.alloc_id();
        std::vector<uint32_t> a1 = {rty, v1}, a0 = {rty, v0};
        for (unsigned i = 0; i < n; i++) {
          a1.push_back(c_one);
          a0.push_back(c_zero);
        }
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a1);
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a0);
        c_one = v1;
        c_zero = v0;
      }
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpSelect, {rty, id, src, c_one, c_zero});
      val_map[cast] = id;
      return spv.error.empty();
    }
    if (dty->getScalarType()->isIntegerTy(1) &&
        (cast->getOpcode() == llvm::Instruction::FPToUI ||
         cast->getOpcode() == llvm::Instruction::FPToSI)) {
      uint32_t fp_src = sty->getScalarType()->isBFloatTy() ? emit_bf16_to_f32(src, sty) : src;
      if (!fp_src) return false;
      uint32_t u32 = spv.get_int(32);
      uint32_t mid_ty = u32;
      uint32_t c_one = spv.get_const_u32(1u);
      uint32_t c_zero = spv.get_const_u32(0u);
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(dty)) {
        unsigned n = vt->getNumElements();
        mid_ty = spv.get_vec(u32, n);
        uint32_t v1 = spv.alloc_id(), v0 = spv.alloc_id();
        std::vector<uint32_t> a1 = {mid_ty, v1}, a0 = {mid_ty, v0};
        for (unsigned i = 0; i < n; i++) {
          a1.push_back(c_one);
          a0.push_back(c_zero);
        }
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a1);
        spv.emit_op_vec(cur_body, spv::OpCompositeConstruct, a0);
        c_one = v1;
        c_zero = v0;
      }
      uint32_t iv = spv.alloc_id();
      spv.emit_op(cur_body,
                  cast->getOpcode() == llvm::Instruction::FPToSI ? spv::OpConvertFToS
                                                                 : spv::OpConvertFToU,
                  {mid_ty, iv, fp_src});
      uint32_t masked = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpBitwiseAnd, {mid_ty, masked, iv, c_one});
      uint32_t id = spv.alloc_id();
      spv.emit_op(cur_body, spv::OpINotEqual, {rty, id, masked, c_zero});
      val_map[cast] = id;
      return spv.error.empty();
    }

    if (sty == dty && (cast->getOpcode() == llvm::Instruction::Trunc ||
                       cast->getOpcode() == llvm::Instruction::ZExt ||
                       cast->getOpcode() == llvm::Instruction::SExt ||
                       cast->getOpcode() == llvm::Instruction::BitCast)) {
      val_map[cast] = src;
      return true;
    }

    /* Software IEEE-754 bfloat16 cast lowering (bfloat is represented as u16 in SPIR-V). */
    bool src_is_bf16 = sty->getScalarType()->isBFloatTy();
    bool dst_is_bf16 = dty->getScalarType()->isBFloatTy();
    if (src_is_bf16 || dst_is_bf16) {
      if (cast->getOpcode() == llvm::Instruction::BitCast) {
        uint32_t sty_spv = spv.map_llvm_type(sty);
        if (!sty_spv) return false;
        if (sty_spv == rty) {
          val_map[cast] = src;
          return true;
        }
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitcast, {rty, id, src});
        val_map[cast] = id;
        return spv.error.empty();
      }
      uint32_t lanes = 1u;
      if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(dty)) lanes = vt->getNumElements();
      llvm::Type *f32_llvm = lanes > 1 ? static_cast<llvm::Type *>(
                                             llvm::FixedVectorType::get(llvm::Type::getFloatTy(mod.getContext()), lanes))
                                       : static_cast<llvm::Type *>(llvm::Type::getFloatTy(mod.getContext()));
      uint32_t f32_spv = spv.map_llvm_type(f32_llvm);
      if (!f32_spv) return false;
      if (src_is_bf16) {
        uint32_t f32_val = emit_bf16_to_f32(src, sty);
        if (!f32_val) return false;
        if (cast->getOpcode() == llvm::Instruction::FPExt && dty->getScalarType()->isFloatTy()) {
          val_map[cast] = f32_val;
          return spv.error.empty();
        }
        spv::Op op = spv::OpNop;
        switch (cast->getOpcode()) {
        case llvm::Instruction::FPExt:
        case llvm::Instruction::FPTrunc: op = spv::OpFConvert; break;
        case llvm::Instruction::FPToUI: op = spv::OpConvertFToU; break;
        case llvm::Instruction::FPToSI: op = spv::OpConvertFToS; break;
        default: return spv.fail("unsupported bfloat source cast in AIR");
        }
        uint32_t id = spv.alloc_id();
        spv.emit_op(cur_body, op, {rty, id, f32_val});
        val_map[cast] = id;
        return spv.error.empty();
      }
      /* Destination is bfloat. */
      uint32_t f32_val = src;
      if (!sty->getScalarType()->isFloatTy()) {
        spv::Op op = spv::OpNop;
        switch (cast->getOpcode()) {
        case llvm::Instruction::FPExt:
        case llvm::Instruction::FPTrunc: op = spv::OpFConvert; break;
        case llvm::Instruction::UIToFP: op = spv::OpConvertUToF; break;
        case llvm::Instruction::SIToFP: op = spv::OpConvertSToF; break;
        default: return spv.fail("unsupported bfloat destination cast in AIR");
        }
        f32_val = spv.alloc_id();
        spv.emit_op(cur_body, op, {f32_spv, f32_val, src});
      }
      uint32_t bf = emit_f32_to_bf16(f32_val, f32_llvm);
      if (!bf) return false;
      val_map[cast] = bf;
      return spv.error.empty();
    }

    spv::Op op = spv::OpNop;
    switch (cast->getOpcode()) {
    case llvm::Instruction::Trunc:
    case llvm::Instruction::ZExt: op = spv::OpUConvert; break;
    case llvm::Instruction::SExt: op = spv::OpSConvert; break;
    case llvm::Instruction::FPTrunc:
    case llvm::Instruction::FPExt: op = spv::OpFConvert; break;
    case llvm::Instruction::FPToUI: op = spv::OpConvertFToU; break;
    case llvm::Instruction::FPToSI: op = spv::OpConvertFToS; break;
    case llvm::Instruction::UIToFP: op = spv::OpConvertUToF; break;
    case llvm::Instruction::SIToFP: op = spv::OpConvertSToF; break;
    case llvm::Instruction::BitCast:
      if (sty->getScalarType()->isIntegerTy(1) || dty->getScalarType()->isIntegerTy(1)) {
        return spv.fail("bitcast involving i1 is not valid in SPIR-V");
      }
      op = spv::OpBitcast;
      break;
    default: return spv.fail("unsupported cast instruction in AIR");
    }
    uint32_t id = spv.alloc_id();
    spv.emit_op(cur_body, op, {rty, id, src});
    val_map[cast] = id;
    return spv.error.empty();
  }

  if (auto *ee = llvm::dyn_cast<llvm::ExtractElementInst>(&inst)) {
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ee->getVectorOperand()->getType());
    if (!vt) return spv.fail("extractelement on non-fixed vector");
    uint32_t vec = get_val(ee->getVectorOperand());
    if (!vec) return false;
    uint32_t id = spv.alloc_id();
    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ee->getIndexOperand())) {
      uint32_t idx = 0;
      if (!try_get_u32(ci, idx) || idx >= vt->getNumElements()) {
        return spv.fail("extractelement constant index out of bounds");
      }
      spv.emit_op(cur_body, spv::OpCompositeExtract, {rty, id, vec, idx});
    } else {
      uint32_t idx = get_index_u32(ee->getIndexOperand());
      if (!idx) return false;
      spv.emit_op(cur_body, spv::OpVectorExtractDynamic, {rty, id, vec, idx});
    }
    val_map[ee] = id;
    return spv.error.empty();
  }

  if (auto *ie = llvm::dyn_cast<llvm::InsertElementInst>(&inst)) {
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ie->getOperand(0)->getType());
    if (!vt) return spv.fail("insertelement on non-fixed vector");
    uint32_t vec = get_val(ie->getOperand(0));
    uint32_t elem = get_val(ie->getOperand(1));
    if (!vec || !elem) return false;
    uint32_t id = spv.alloc_id();
    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2))) {
      uint32_t idx = 0;
      if (!try_get_u32(ci, idx) || idx >= vt->getNumElements()) {
        return spv.fail("insertelement constant index out of bounds");
      }
      spv.emit_op(cur_body, spv::OpCompositeInsert, {rty, id, elem, vec, idx});
    } else {
      uint32_t idx = get_index_u32(ie->getOperand(2));
      if (!idx) return false;
      spv.emit_op(cur_body, spv::OpVectorInsertDynamic, {rty, id, vec, elem, idx});
    }
    val_map[ie] = id;
    return spv.error.empty();
  }

  if (auto *sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(&inst)) {
    uint32_t v1 = get_val(sv->getOperand(0));
    uint32_t v2 = get_val(sv->getOperand(1));
    if (!v1 || !v2) return false;
    uint32_t id = spv.alloc_id();
    std::vector<uint32_t> args = {rty, id, v1, v2};
    for (int m : sv->getShuffleMask()) {
      args.push_back(m < 0 ? kSpvUndefLane : static_cast<uint32_t>(m));
    }
    spv.emit_op_vec(cur_body, spv::OpVectorShuffle, args);
    val_map[sv] = id;
    return true;
  }

  if (auto *ev = llvm::dyn_cast<llvm::ExtractValueInst>(&inst)) {
    uint32_t agg = get_val(ev->getAggregateOperand());
    if (!agg) return false;
    uint32_t id = spv.alloc_id();
    std::vector<uint32_t> args = {rty, id, agg};
    for (unsigned idx : ev->indices()) args.push_back(idx);
    spv.emit_op_vec(cur_body, spv::OpCompositeExtract, args);
    val_map[ev] = id;
    return true;
  }

  if (auto *iv = llvm::dyn_cast<llvm::InsertValueInst>(&inst)) {
    uint32_t agg = get_val(iv->getAggregateOperand());
    uint32_t elem = get_val(iv->getInsertedValueOperand());
    if (!agg || !elem) return false;
    uint32_t id = spv.alloc_id();
    std::vector<uint32_t> args = {rty, id, elem, agg};
    for (unsigned idx : iv->indices()) args.push_back(idx);
    spv.emit_op_vec(cur_body, spv::OpCompositeInsert, args);
    val_map[iv] = id;
    return true;
  }

  return spv.fail(std::string("unsupported LLVM instruction: ") + inst.getOpcodeName());
}

/* Guarantee SPIR-V 1.6 structured CFG invariants via targeted IR block splits. */
bool Compiler::canonicalize_cfg_for_spirv(llvm::DominatorTree *ext_dt,
                                llvm::LoopInfo *ext_li) {
  if (fn.size() <= 1) {
    /* Single-block kernel: check for trivial self-loop just in case. */
    llvm::Instruction *term = fn.getEntryBlock().getTerminator();
    if (!term || term->getNumSuccessors() == 0) return true;
  }

  /* 1. Compute (or reuse) LoopInfo and normalize every loop (unique merge + unconditional continue). */
  std::unique_ptr<llvm::DominatorTree> own_dt;
  std::unique_ptr<llvm::LoopInfo> own_li;
  if (!ext_dt || !ext_li) {
    own_dt = std::make_unique<llvm::DominatorTree>(fn);
    own_li = std::make_unique<llvm::LoopInfo>(*own_dt);
    ext_dt = own_dt.get();
    ext_li = own_li.get();
  }
  llvm::DominatorTree &DT = *ext_dt;
  llvm::LoopInfo &LI = *ext_li;

  auto loops = LI.getLoopsInPreorder();
  std::reverse(loops.begin(), loops.end()); /* innermost first */

  llvm::SmallPtrSet<llvm::BasicBlock *, 32> claimed_targets;
  llvm::SmallDenseMap<llvm::BasicBlock *, llvm::BasicBlock *, 16> loop_merge_map;
  llvm::SmallDenseMap<llvm::BasicBlock *, llvm::BasicBlock *, 16> loop_cont_map;
  bool did_loop_split = false;

  for (llvm::Loop *L : loops) {
    llvm::BasicBlock *H = L->getHeader();
    llvm::BasicBlock *Latch = L->getLoopLatch();
    if (!H || !Latch) return spv.fail("irreducible or multi-latch loop in AIR");

    llvm::SmallVector<llvm::BasicBlock *, 4> exits;
    L->getUniqueExitBlocks(exits);
    if (exits.empty()) return spv.fail("infinite loop without exit block");
    if (exits.size() > 1) return spv.fail("multi-exit loop after StructurizeCFG");
    llvm::BasicBlock *Exit = exits[0];

    /* Give this loop an exclusive merge block if Exit is shared, already claimed, or an enclosing loop's latch. */
    bool is_parent_latch = false;
    for (llvm::Loop *PL = L->getParentLoop(); PL; PL = PL->getParentLoop()) {
      if (Exit == PL->getLoopLatch()) {
        is_parent_latch = true;
        break;
      }
    }
    llvm::SmallVector<llvm::BasicBlock *, 8> in_preds;
    bool has_ext_pred = false;
    for (llvm::BasicBlock *P : llvm::predecessors(Exit)) {
      if (L->contains(P)) in_preds.push_back(P);
      else has_ext_pred = true;
    }
    if (has_ext_pred || is_parent_latch || claimed_targets.count(Exit) || Exit == H || Exit == Latch) {
      Exit = llvm::SplitBlockPredecessors(Exit, in_preds, ".spv.loop.merge", &DT, &LI);
      did_loop_split = true;
    }
    claimed_targets.insert(Exit);

    /* Self-loop (Header == Latch): split body out of Header so OpPhis live in a pure-PHI header
       block and the loop body + exit branch live in Body (avoids backedge PHI aliasing in downstream
       SPIR-V translators while keeping canonical structured loops). */
    if (Latch == H) {
      auto *bi = llvm::dyn_cast<llvm::BranchInst>(H->getTerminator());
      if (!bi) return spv.fail("unsupported terminator in self-loop header");
      llvm::BasicBlock *Body = H->splitBasicBlock(H->getFirstNonPHI(), ".spv.loop.body");
      L->addBasicBlockToLoop(Body, LI);
      Latch = Body;
      did_loop_split = true;
    }

    /* Normalize conditional loop latches into a structured exit branch + unconditional continue
       block (Latch -> (LatchCont | Exit), LatchCont -> Cont -> H) so loop exit conditions evaluate
       strictly before backedge OpPhi updates in all SPIR-V consumers. */
    if (auto *lbi = llvm::dyn_cast<llvm::BranchInst>(Latch->getTerminator())) {
      if (lbi->isConditional() &&
          ((lbi->getSuccessor(0) == H && lbi->getSuccessor(1) == Exit) ||
           (lbi->getSuccessor(1) == H && lbi->getSuccessor(0) == Exit))) {
        llvm::BasicBlock *LatchCont =
            llvm::BasicBlock::Create(mod.getContext(), ".spv.loop.latch.cont", &fn, Exit);
        llvm::BasicBlock *Cont =
            llvm::BasicBlock::Create(mod.getContext(), ".spv.loop.cont", &fn, Exit);
        llvm::BranchInst::Create(Cont, LatchCont);
        llvm::BranchInst::Create(H, Cont);
        for (unsigned s = 0; s < 2; s++) {
          if (lbi->getSuccessor(s) == H) lbi->setSuccessor(s, LatchCont);
        }
        for (llvm::PHINode &phi : H->phis()) {
          for (unsigned k = 0; k < phi.getNumIncomingValues(); k++) {
            if (phi.getIncomingBlock(k) == Latch) phi.setIncomingBlock(k, Cont);
          }
        }
        L->addBasicBlockToLoop(LatchCont, LI);
        L->addBasicBlockToLoop(Cont, LI);
        Latch = Cont;
        did_loop_split = true;
      }
    }

    /* If Header's conditional branch keeps BOTH distinct arms inside L (inner if at header),
       or Header computes a value fed directly back into its own PHI from Latch,
       or Header contains a multi-root selected pointer memory op (which emits an inline
       OpSelectionMerge diamond), split Header after PHIs so Header emits OpLoopMerge + OpBranch Body cleanly. */
    bool need_header_split = false;
    if (auto *hbi = llvm::dyn_cast<llvm::BranchInst>(H->getTerminator())) {
      if (hbi->isConditional() && hbi->getSuccessor(0) != hbi->getSuccessor(1) &&
          L->contains(hbi->getSuccessor(0)) && L->contains(hbi->getSuccessor(1))) {
        need_header_split = true;
      }
    }
    if (!need_header_split && !H->phis().empty()) {
      for (llvm::PHINode &phi : H->phis()) {
        for (unsigned k = 0; k < phi.getNumIncomingValues(); k++) {
          if (phi.getIncomingBlock(k) != Latch) continue;
          if (auto *inc_inst = llvm::dyn_cast<llvm::Instruction>(phi.getIncomingValue(k))) {
            if (inc_inst->getParent() == H && !llvm::isa<llvm::PHINode>(inc_inst)) {
              need_header_split = true;
              break;
            }
          }
        }
        if (need_header_split) break;
      }
    }
    if (!need_header_split) {
      std::vector<std::pair<PtrKind, uint32_t>> hroots;
      for (llvm::Instruction &hi : *H) {
        const llvm::Value *hptr = nullptr;
        if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&hi)) {
          hptr = li->getPointerOperand();
        } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&hi)) {
          hptr = si->getPointerOperand();
        } else if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&hi)) {
          if (llvm::Function *cf = ci->getCalledFunction()) {
            llvm::StringRef cn = cf->getName();
            if ((cn.starts_with("llvm.memset.") || cn.starts_with("llvm.memcpy.") ||
                 cn.starts_with("llvm.memmove.")) && ci->arg_size() >= 3) {
              if (collect_ptr_roots(ci->getArgOperand(0), hroots) && hroots.size() > 1) {
                need_header_split = true;
                break;
              }
              if (!cn.starts_with("llvm.memset.") &&
                  collect_ptr_roots(ci->getArgOperand(1), hroots) && hroots.size() > 1) {
                need_header_split = true;
                break;
              }
            } else if (cn.starts_with("air.simdgroup_matrix_8x8_load") && ci->arg_size() >= 2) {
              hptr = ci->getArgOperand(0);
            } else if (cn.starts_with("air.simdgroup_matrix_8x8_store") && ci->arg_size() >= 3) {
              hptr = ci->getArgOperand(1);
            } else if (cn.starts_with("air.atomic.") && ci->getType()->isFloatTy()) {
              need_header_split = true;
              break;
            }
          }
        }
        if (hptr && collect_ptr_roots(hptr, hroots) && hroots.size() > 1) {
          need_header_split = true;
          break;
        }
      }
    }
    if (need_header_split) {
      llvm::Instruction *split_pt = H->getFirstNonPHI();
      llvm::BasicBlock *Body = H->splitBasicBlock(split_pt, ".spv.loop.body");
      L->addBasicBlockToLoop(Body, LI);
      did_loop_split = true;
    }

    claimed_targets.insert(Latch);
    loop_merge_map[H] = Exit;
    loop_cont_map[H] = Latch;
  }

  /* Recompute fresh DT, LI only when loop splits mutated the CFG. */
  if (did_loop_split) {
    DT.recalculate(fn);
    LI.releaseMemory();
    LI.analyze(DT);
  }

  /* Record loop merges and continue latches. */
  for (auto &[H, Merge] : loop_merge_map) {
    llvm::BasicBlock *Cont = loop_cont_map[H];
    merges[H] = MergeInfo{true, Merge, Cont};
    if (auto *cbi = llvm::dyn_cast<llvm::BranchInst>(Cont->getTerminator())) {
      if (cbi->isConditional() &&
          ((cbi->getSuccessor(0) == H && cbi->getSuccessor(1) == Merge) ||
           (cbi->getSuccessor(1) == H && cbi->getSuccessor(0) == Merge))) {
        continue_latches.insert(Cont);
      }
    }
  }

  /* 2. Assign exclusive OpSelectionMerge targets in reverse postorder (dominators/outer first),
        so inner selections sharing a post-dominator split strictly inside outer constructs. */
  llvm::SmallVector<llvm::BasicBlock *, 32> cond_bbs;
  {
    llvm::SmallPtrSet<llvm::BasicBlock *, 32> vis;
    llvm::SmallVector<std::pair<llvm::BasicBlock *, bool>, 64> stk;
    stk.push_back({&fn.getEntryBlock(), false});
    while (!stk.empty()) {
      auto [bb, expanded] = stk.back();
      stk.pop_back();
      if (expanded) {
        if (!merges.count(bb) && !continue_latches.count(bb)) {
          if (auto *bi = llvm::dyn_cast<llvm::BranchInst>(bb->getTerminator())) {
            if (bi->isConditional() && bi->getSuccessor(0) != bi->getSuccessor(1)) {
              cond_bbs.push_back(bb);
            }
          }
        }
        continue;
      }
      if (!bb || !vis.insert(bb).second) continue;
      stk.push_back({bb, true});
      llvm::Instruction *term = bb->getTerminator();
      for (unsigned i = term->getNumSuccessors(); i > 0; i--) {
        llvm::BasicBlock *succ = term->getSuccessor(i - 1);
        if (!vis.count(succ)) stk.push_back({succ, false});
      }
    }
    std::reverse(cond_bbs.begin(), cond_bbs.end());
  }

  if (!cond_bbs.empty()) {
    llvm::PostDominatorTree PDT(fn);
    llvm::DomTreeUpdater DTU(&DT, &PDT, llvm::DomTreeUpdater::UpdateStrategy::Lazy);
    bool dtu_dirty = false;

    for (llvm::BasicBlock *B : cond_bbs) {
      if (dtu_dirty) {
        DTU.flush();
        dtu_dirty = false;
      }
      auto *bi = llvm::cast<llvm::BranchInst>(B->getTerminator());

      llvm::Loop *L = LI.getLoopFor(B);
      llvm::BasicBlock *loop_merge = L ? loop_merge_map[L->getHeader()] : nullptr;
      llvm::BasicBlock *loop_cont = L ? loop_cont_map[L->getHeader()] : nullptr;

      llvm::BasicBlock *M = nullptr;
      if (auto *pnode = PDT.getNode(B)) {
        if (auto *idom = pnode->getIDom()) M = idom->getBlock();
      }
      /* If one branch breaks/continues out of L, the in-loop successor is the selection merge. */
      if (!M || (L && LI.getLoopFor(M) != L) || M == loop_merge || M == loop_cont) {
        llvm::BasicBlock *s0 = bi->getSuccessor(0);
        llvm::BasicBlock *s1 = bi->getSuccessor(1);
        bool s0_out = L && (!L->contains(s0) || s0 == loop_merge || s0 == loop_cont);
        bool s1_out = L && (!L->contains(s1) || s1 == loop_merge || s1 == loop_cont);
        if (s0_out && !s1_out) {
          M = s1;
        } else if (s1_out && !s0_out) {
          M = s0;
        }
      }
      if (!M) return spv.fail("unable to determine structured selection merge block");

      /* Ensure M is exclusive (not shared with another merge or loop continue/merge) and stays inside L. */
      if (claimed_targets.count(M) || M == B || M == loop_merge || M == loop_cont ||
          (L && !L->contains(M))) {
        llvm::SmallVector<llvm::BasicBlock *, 8> dom_preds;
        for (llvm::BasicBlock *P : llvm::predecessors(M)) {
          if (DT.dominates(B, P)) dom_preds.push_back(P);
        }
        if (dom_preds.empty()) {
          return spv.fail("cannot split exclusive selection merge block");
        }
        M = llvm::SplitBlockPredecessors(M, dom_preds, ".spv.sel.merge", &DTU, &LI);
        dtu_dirty = true;
        if (!M || claimed_targets.count(M) || M == B || M == loop_merge || M == loop_cont) {
          return spv.fail("failed to create exclusive selection merge block");
        }
      }
      claimed_targets.insert(M);
      merges[B] = MergeInfo{false, M, nullptr};
    }
  }

  if (fn.size() > kMaxBlocks) return spv.fail("CFG block count exceeds budget");
  return true;
}

/* Compute SPIR-V valid RPO iteratively (dominators before dominated; loop body before exit). */
void Compiler::compute_rpo(std::vector<llvm::BasicBlock *> &order) {
  llvm::SmallPtrSet<llvm::BasicBlock *, 32> vis;
  llvm::SmallVector<llvm::BasicBlock *, 32> post;
  llvm::SmallVector<std::pair<llvm::BasicBlock *, bool>, 64> stk;
  stk.push_back({&fn.getEntryBlock(), false});
  while (!stk.empty()) {
    auto [bb, expanded] = stk.back();
    stk.pop_back();
    if (expanded) {
      post.push_back(bb);
      continue;
    }
    if (!bb || !vis.insert(bb).second) continue;
    stk.push_back({bb, true});

    /* Push successors in reverse order so merge/exit blocks are visited FIRST in DFS
       (and therefore appear AFTER loop/selection bodies in Reverse Post-Order). */
    llvm::SmallVector<llvm::BasicBlock *, 4> children;
    if (auto it = merges.find(bb); it != merges.end()) {
      if (it->second.merge_bb) children.push_back(it->second.merge_bb);
      if (it->second.is_loop && it->second.continue_bb) children.push_back(it->second.continue_bb);
    }
    llvm::Instruction *term = bb->getTerminator();
    for (unsigned i = 0; i < term->getNumSuccessors(); i++) {
      children.push_back(term->getSuccessor(i));
    }
    for (auto rit = children.rbegin(); rit != children.rend(); ++rit) {
      if (*rit && !vis.count(*rit)) stk.push_back({*rit, false});
    }
  }
  order.assign(post.rbegin(), post.rend());
}

bool Compiler::compile(air2spv_result_t *out,
             llvm::DominatorTree *ext_dt,
             llvm::LoopInfo *ext_li) {
  if (!setup_memory_objects()) return false;
  if (!canonicalize_cfg_for_spirv(ext_dt, ext_li)) return false;

  std::vector<llvm::BasicBlock *> order;
  compute_rpo(order);
  if (order.empty()) return spv.fail("empty function CFG");
  compute_narrowed_i64_set(order);
  analyze_coop_matrix(order);
  if (!materialize_mat_allocas()) return false;

  /* Assign SPIR-V block labels & pre-allocate PHI result IDs (including pointer PHIs). */
  for (llvm::BasicBlock *bb : order) {
    bb_label[bb] = spv.alloc_id();
  }
  if (!order[0]->phis().empty()) {
    return spv.fail("PHI node in entry block is not valid in SPIR-V");
  }
  std::vector<std::pair<PtrKind, uint32_t>> phi_roots;
  for (llvm::BasicBlock *bb : order) {
    for (llvm::PHINode &phi : bb->phis()) {
      if (phi.getType()->isPointerTy()) {
        PtrInfo info{};
        uint32_t off_id = spv.alloc_id();
        if (!collect_ptr_roots(&phi, phi_roots) || phi_roots.empty() || phi_roots.size() > 2u) {
          return spv.fail("pointer PHI merges incompatible memory objects");
        }
        if (phi_roots.size() == 1u) {
          info = PtrInfo{phi_roots[0].first, phi_roots[0].second, off_id, 0, 0};
        } else {
          if (root_less(phi_roots[1].first, phi_roots[1].second,
                        phi_roots[0].first, phi_roots[0].second)) {
            std::swap(phi_roots[0], phi_roots[1]);
          }
          uint32_t alt_off_id = spv.alloc_id();
          uint32_t sel_id = spv.alloc_id();
          info = PtrInfo{phi_roots[0].first, phi_roots[0].second, off_id, 0, 0,
                         sel_id, phi_roots[1].first, phi_roots[1].second, alt_off_id};
        }
        ptr_phi_info[&phi] = info;
        ptr_map[&phi] = info;
        phi_ids[&phi] = off_id;
        uint32_t null_phi_id = spv.alloc_id();
        ptr_phi_null_ids[&phi] = null_phi_id;
        ptr_null_map[&phi] = null_phi_id;
      } else if (phi.getType()->isIntegerTy(64) && is_i64_index_only(&phi)) {
        uint32_t id = spv.alloc_id();
        narrowed_i64_phis.insert(&phi);
        narrowed_i64_vals[&phi] = id;
        phi_ids[&phi] = id;
      } else if (auto cmit = coop_mat_vals.find(&phi); cmit != coop_mat_vals.end()) {
        uint32_t ty = spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use);
        if (!ty) return false;
        uint32_t id = spv.alloc_id();
        val_map[&phi] = id;
        phi_ids[&phi] = id;
      } else if (is_metal4_mat_vec_type(phi.getType())) {
        uint32_t ty = get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(phi.getType()));
        if (!ty) return false;
        uint32_t id = spv.alloc_id();
        val_map[&phi] = id;
        phi_ids[&phi] = id;
      } else {
        uint32_t ty = spv.map_llvm_type(phi.getType());
        if (!ty) return false;
        uint32_t id = spv.alloc_id();
        val_map[&phi] = id;
        phi_ids[&phi] = id;
      }
    }
  }

  /* Emit per-block instruction bodies in RPO order. */
  std::vector<std::vector<uint32_t>> bb_bodies(order.size());
  std::vector<std::vector<uint32_t>> bb_phis(order.size());

  for (size_t bi = 0; bi < order.size(); bi++) {
    llvm::BasicBlock *bb = order[bi];
    cur_bb = bb;
    cur_exit_label = bb_label[bb];
    cur_body.clear();

    /* Entry block: load builtin kernel arguments and sub-aligned SSBO base offsets. */
    if (bi == 0) {
      uint32_t salign = spv.hw_caps.ssbo_offset_align;
      if (salign > 1u && (salign & (salign - 1u)) == 0) {
        uint32_t mask = spv.get_const_u32(salign - 1u);
        uint32_t u32 = spv.get_int(32);
        for (uint32_t s = 0; s < 16u; s++) {
          if (!buffers[s].used) continue;
          uint32_t raw_off = emit_pc_load(1u, s);
          uint32_t sub_off = spv.alloc_id();
          spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, sub_off, raw_off, mask});
          buf_sub_off_ids[s] = sub_off;
        }
      }
      for (unsigned a = 0; a < fn.arg_size(); a++) {
        const KernelArgMeta &am = arg_meta[a];
        if (am.builtin != BuiltinKind::None) {
          uint32_t v = load_builtin_for_arg(am.builtin, fn.getArg(a)->getType());
          if (!v) return false;
          val_map[fn.getArg(a)] = v;
        }
      }
    }

    for (llvm::Instruction &inst : *bb) {
      if (!emit_inst(inst)) return false;
      if (spv.types_consts_vars.size() + cur_body.size() > kMaxSpirvWords) {
        return spv.fail("SPIR-V output exceeds word budget");
      }
    }

    /* Emit OpLoopMerge / OpSelectionMerge + terminator. */
    if (auto mit = merges.find(bb); mit != merges.end()) {
      if (mit->second.is_loop) {
        spv.emit_op(cur_body, spv::OpLoopMerge,
                    {bb_label[mit->second.merge_bb], bb_label[mit->second.continue_bb], 0u});
      } else {
        spv.emit_op(cur_body, spv::OpSelectionMerge, {bb_label[mit->second.merge_bb], 0u});
      }
    }

    llvm::Instruction *term = bb->getTerminator();
    if (auto *br = llvm::dyn_cast<llvm::BranchInst>(term)) {
      if (br->isUnconditional() || br->getSuccessor(0) == br->getSuccessor(1)) {
        spv.emit_op(cur_body, spv::OpBranch, {bb_label[br->getSuccessor(0)]});
      } else {
        uint32_t cond = get_val(br->getCondition());
        if (!cond) return false;
        spv.emit_op(cur_body, spv::OpBranchConditional,
                    {cond, bb_label[br->getSuccessor(0)], bb_label[br->getSuccessor(1)]});
      }
    } else if (llvm::isa<llvm::ReturnInst>(term)) {
      spv.emit_op(cur_body, spv::OpReturn, {});
    } else if (llvm::isa<llvm::UnreachableInst>(term)) {
      spv.emit_op(cur_body, spv::OpUnreachable, {});
    } else {
      return spv.fail("unsupported terminator instruction");
    }

    bb_exit_label[bb] = cur_exit_label;
    bb_bodies[bi] = std::move(cur_body);
  }
  cur_bb = nullptr;

  /* Populate OpPhi instructions now that all block instructions (including backedges) exist. */
  for (size_t bi = 0; bi < order.size(); bi++) {
    llvm::BasicBlock *bb = order[bi];
    if (bb->phis().empty()) continue;
    std::vector<uint32_t> phi_words;
    for (llvm::PHINode &phi : bb->phis()) {
      uint32_t id = phi_ids[&phi];
      bool is_narrow_i64 = narrowed_i64_phis.count(&phi) != 0;
      auto pit = phi.getType()->isPointerTy() ? ptr_phi_info.find(&phi) : ptr_phi_info.end();
      if (pit != ptr_phi_info.end() && pit->second.is_dual()) {
        const PtrInfo &dinfo = pit->second;
        uint32_t u32 = spv.get_int(32);
        uint32_t bty = spv.get_bool();
        std::vector<uint32_t> o0_args = {u32, dinfo.byte_off_id};
        std::vector<uint32_t> o1_args = {u32, dinfo.alt_byte_off_id};
        std::vector<uint32_t> sel_args = {bty, dinfo.sel_cond_id};
        struct DualInc { uint32_t o0, o1, sel; };
        std::unordered_map<uint32_t, DualInc> seen_pred;
        for (unsigned k = 0; k < phi.getNumIncomingValues(); k++) {
          llvm::BasicBlock *pred = phi.getIncomingBlock(k);
          auto lit = bb_exit_label.find(pred);
          if (lit == bb_exit_label.end()) continue;
          llvm::Value *inc = phi.getIncomingValue(k);
          DualInc di{0, 0, 0};
          if (llvm::isa<llvm::UndefValue>(inc) || llvm::isa<llvm::PoisonValue>(inc)) {
            di = {spv.get_undef(u32), spv.get_undef(u32), spv.get_undef(bty)};
          } else if (llvm::isa<llvm::ConstantPointerNull>(inc)) {
            di = {spv.get_const_u32(0), spv.get_const_u32(0), spv.get_const_bool(true)};
          } else {
            cur_body.clear();
            PtrInfo p = resolve_ptr(inc);
            if (p.kind == PtrKind::Invalid) return false;
            if (!p.is_dual()) {
              uint32_t off_v = materialize_byte_off(p);
              if (!cur_body.empty()) {
                return spv.fail("non-materialized constant GEP in dual pointer PHI");
              }
              if (p.kind == dinfo.kind && p.base_id == dinfo.base_id) {
                di = {off_v, spv.get_const_u32(0), spv.get_const_bool(true)};
              } else if (p.kind == dinfo.alt_kind && p.base_id == dinfo.alt_base_id) {
                di = {spv.get_const_u32(0), off_v, spv.get_const_bool(false)};
              } else {
                return spv.fail("pointer PHI merges more than two memory objects");
              }
            } else {
              if (p.kind == dinfo.kind && p.base_id == dinfo.base_id &&
                  p.alt_kind == dinfo.alt_kind && p.alt_base_id == dinfo.alt_base_id) {
                uint32_t o0 = materialize_byte_off(p.primary_arm());
                uint32_t o1 = materialize_byte_off(p.alt_arm());
                if (!cur_body.empty()) {
                  return spv.fail("non-materialized constant GEP in dual pointer PHI");
                }
                di = {o0, o1, p.sel_cond_id};
              } else {
                return spv.fail("incompatible dual pointer incoming value in pointer PHI");
              }
            }
          }
          auto sit = seen_pred.find(lit->second);
          if (sit != seen_pred.end()) {
            if (sit->second.o0 != di.o0 || sit->second.o1 != di.o1 || sit->second.sel != di.sel) {
              return spv.fail("conflicting PHI values for duplicate predecessor");
            }
            continue;
          }
          seen_pred[lit->second] = di;
          o0_args.push_back(di.o0);
          o0_args.push_back(lit->second);
          o1_args.push_back(di.o1);
          o1_args.push_back(lit->second);
          sel_args.push_back(di.sel);
          sel_args.push_back(lit->second);
        }
        if (seen_pred.empty()) {
          return spv.fail("PHI node has no reachable predecessors");
        }
        spv.emit_op_vec(phi_words, spv::OpPhi, o0_args);
        spv.emit_op_vec(phi_words, spv::OpPhi, o1_args);
        spv.emit_op_vec(phi_words, spv::OpPhi, sel_args);
      } else {
      auto cmit = coop_mat_vals.find(&phi);
      bool is_m4_mat_phi = (cmit == coop_mat_vals.end()) && is_metal4_mat_vec_type(phi.getType());
      uint32_t ty = (cmit != coop_mat_vals.end())
                        ? spv.get_coop_matrix_type(cmit->second.elem_bits, cmit->second.use)
                        : (is_m4_mat_phi
                               ? get_mat_fallback_vec_type(get_simdgroup_mat_elem_bits(phi.getType()))
                               : ((phi.getType()->isPointerTy() || is_narrow_i64)
                                      ? spv.get_int(32)
                                      : spv.map_llvm_type(phi.getType())));
      std::vector<uint32_t> args = {ty, id};
      std::unordered_map<uint32_t, uint32_t> seen_pred;
      for (unsigned k = 0; k < phi.getNumIncomingValues(); k++) {
        llvm::BasicBlock *pred = phi.getIncomingBlock(k);
        auto lit = bb_exit_label.find(pred);
        if (lit == bb_exit_label.end()) continue; /* skip unreachable pred */
        llvm::Value *inc = phi.getIncomingValue(k);
        uint32_t inc_id = 0;
        if (cmit != coop_mat_vals.end() || is_m4_mat_phi) {
          inc_id = get_mat_operand_val(inc, ty);
          if (!inc_id) return false;
        } else if (phi.getType()->isPointerTy()) {
          if (llvm::isa<llvm::UndefValue>(inc) || llvm::isa<llvm::PoisonValue>(inc)) {
            inc_id = spv.get_undef(spv.get_int(32));
          } else if (llvm::isa<llvm::ConstantPointerNull>(inc)) {
            inc_id = spv.get_const_u32(0);
          } else {
            cur_body.clear();
            PtrInfo p = resolve_ptr(inc);
            if (p.kind == PtrKind::Invalid) return false;
            if (p.is_dual()) {
              return spv.fail("dual-root incoming value in single-root pointer PHI");
            }
            inc_id = materialize_byte_off(p);
            if (!cur_body.empty()) {
              return spv.fail("non-materialized constant GEP in pointer PHI");
            }
          }
        } else if (is_narrow_i64) {
          cur_body.clear();
          inc_id = get_index_u32(inc);
          if (!inc_id || !cur_body.empty()) {
            return spv.fail("non-materialized expression in narrowed i64 PHI");
          }
        } else {
          inc_id = get_val(inc);
          if (!inc_id) return false;
        }
        auto sit = seen_pred.find(lit->second);
        if (sit != seen_pred.end()) {
          if (sit->second != inc_id) {
            return spv.fail("conflicting PHI values for duplicate predecessor");
          }
          continue;
        }
        seen_pred[lit->second] = inc_id;
        args.push_back(inc_id);
        args.push_back(lit->second);
      }
      if (seen_pred.empty()) {
        return spv.fail("PHI node has no reachable predecessors");
      }
      spv.emit_op_vec(phi_words, spv::OpPhi, args);
      }
      if (phi.getType()->isPointerTy()) {
        auto nit = ptr_phi_null_ids.find(&phi);
        if (nit != ptr_phi_null_ids.end()) {
          std::vector<uint32_t> nargs = {spv.get_bool(), nit->second};
          std::unordered_map<uint32_t, uint32_t> nseen;
          for (unsigned k = 0; k < phi.getNumIncomingValues(); k++) {
            llvm::BasicBlock *pred = phi.getIncomingBlock(k);
            auto lit = bb_exit_label.find(pred);
            if (lit == bb_exit_label.end()) continue;
            uint32_t nid = get_ptr_is_null(phi.getIncomingValue(k));
            if (nseen.count(lit->second)) continue;
            nseen[lit->second] = nid;
            nargs.push_back(nid);
            nargs.push_back(lit->second);
          }
          spv.emit_op_vec(phi_words, spv::OpPhi, nargs);
        }
      }
      if (!spv.error.empty()) return false;
    }
    bb_phis[bi] = std::move(phi_words);
  }

  if (!spv.error.empty()) return false;
  if (spv.annotations.size() > kMaxSpirvWords ||
      spv.types_consts_vars.size() > kMaxSpirvWords - spv.annotations.size()) {
    return spv.fail("SPIR-V global section exceeds size cap");
  }

  /* Assemble final SPIR-V 1.6 binary in exact spec section order. */
  uint32_t void_ty = spv.get_void();
  uint32_t fn_ty = spv.get_fn_void();
  std::vector<uint32_t> words;
  words.reserve(2048);

  /* 1. Header */
  words.push_back(spv::MagicNumber);
  words.push_back(kSpvVersion16);
  words.push_back(0u);
  words.push_back(spv.next_id);
  words.push_back(0u);

  /* 2. Capabilities */
  if (spv.uses_coop_matrix && spv.uses_device_scope) {
    spv.caps.insert(spv::CapabilityVulkanMemoryModelDeviceScope);
  }
  for (spv::Capability c : spv.caps) {
    spv.emit_op(words, spv::OpCapability, {static_cast<uint32_t>(c)});
  }

  /* 2b. Extensions */
  for (const std::string &ext : spv.extensions) {
    std::vector<uint32_t> args;
    SpvEmitter::append_string(args, ext.c_str());
    spv.emit_op_vec(words, spv::OpExtension, args);
  }

  /* 3. ExtInstImport ("GLSL.std.450") */
  {
    std::vector<uint32_t> args = {spv.glsl_ext_id};
    SpvEmitter::append_string(args, "GLSL.std.450");
    spv.emit_op_vec(words, spv::OpExtInstImport, args);
  }

  /* 4. MemoryModel */
  spv.emit_op(words, spv::OpMemoryModel,
              {static_cast<uint32_t>(spv::AddressingModelLogical),
               static_cast<uint32_t>(spv.uses_coop_matrix ? spv::MemoryModelVulkan
                                                          : spv::MemoryModelGLSL450)});

  /* 5. EntryPoint (lists all static interface global variables for SPIR-V 1.6 legality) */
  {
    std::vector<uint32_t> args = {static_cast<uint32_t>(spv::ExecutionModelGLCompute),
                                  spv.main_fn_id};
    SpvEmitter::append_string(args, "main");
    for (uint32_t iv : spv.interface_vars) args.push_back(iv);
    spv.emit_op_vec(words, spv::OpEntryPoint, args);
  }

  /* 6. ExecutionModeId LocalSizeId */
  spv.emit_op(words, spv::OpExecutionModeId,
              {spv.main_fn_id, static_cast<uint32_t>(spv::ExecutionModeLocalSizeId),
               spv.spec_lx, spv.spec_ly, spv.spec_lz});

  /* 6b. Canonical OpName annotations for dynamic threadgroup arrays */
  if (!spv.debug_names.empty()) {
    if (words.size() > kMaxSpirvWords - spv.debug_names.size()) {
      return spv.fail("SPIR-V binary exceeds size cap");
    }
    words.insert(words.end(), spv.debug_names.begin(), spv.debug_names.end());
  }

  /* 7. Annotations */
  if (words.size() > kMaxSpirvWords - spv.annotations.size()) {
    return spv.fail("SPIR-V binary exceeds size cap");
  }
  words.insert(words.end(), spv.annotations.begin(), spv.annotations.end());

  /* 8. Types, Constants, Global Variables */
  if (words.size() > kMaxSpirvWords - spv.types_consts_vars.size()) {
    return spv.fail("SPIR-V binary exceeds size cap");
  }
  words.insert(words.end(), spv.types_consts_vars.begin(), spv.types_consts_vars.end());

  /* 9. Function body */
  spv.emit_op(words, spv::OpFunction,
              {void_ty, spv.main_fn_id, static_cast<uint32_t>(spv::FunctionControlMaskNone),
               fn_ty});
  for (size_t bi = 0; bi < order.size(); bi++) {
    llvm::BasicBlock *bb = order[bi];
    spv.emit_op(words, spv::OpLabel, {bb_label[bb]});
    if (bi == 0 && !spv.entry_vars.empty()) {
      if (words.size() > kMaxSpirvWords - spv.entry_vars.size()) {
        return spv.fail("SPIR-V binary exceeds size cap");
      }
      words.insert(words.end(), spv.entry_vars.begin(), spv.entry_vars.end());
    }
    const auto &pw = bb_phis[bi];
    if (!pw.empty()) {
      if (words.size() > kMaxSpirvWords - pw.size()) {
        return spv.fail("SPIR-V binary exceeds size cap");
      }
      words.insert(words.end(), pw.begin(), pw.end());
    }
    const auto &bw = bb_bodies[bi];
    if (!bw.empty()) {
      if (words.size() > kMaxSpirvWords - bw.size()) {
        return spv.fail("SPIR-V binary exceeds size cap");
      }
      words.insert(words.end(), bw.begin(), bw.end());
    }
    if (!spv.error.empty()) return false;
  }
  spv.emit_op(words, spv::OpFunctionEnd, {});
  if (!spv.error.empty()) return false;

  /* Patch final ID bound in header word 3. */
  words[3] = spv.next_id;

  size_t nbytes = words.size() * sizeof(uint32_t);
  uint32_t *buf = static_cast<uint32_t *>(std::malloc(nbytes));
  if (!buf) return spv.fail("host OOM allocating SPIR-V output");
  std::memcpy(buf, words.data(), nbytes);

  uint32_t bmask = 0;
  uint32_t rmask = 0;
  for (uint32_t s = 0; s < kMaxBufferSlots; s++) {
    if (buffers[s].used) {
      bmask |= (1u << s);
      if (buffers[s].readonly) rmask |= (1u << s);
    }
  }
  out->spirv = buf;
  out->spirv_bytes = nbytes;
  out->binding_mask = bmask;
  out->readonly_mask = rmask;
  out->num_tg_slots = 0u;
  for (size_t i = 0; i < wg_arrays.size(); i++) {
    if (wg_arrays[i].dyn_tg_slot < 0) continue;
    if (out->num_tg_slots >= AIR2SPV_MAX_TG_SLOTS) {
      free(buf);
      out->spirv = nullptr;
      out->spirv_bytes = 0;
      return spv.fail("dynamic threadgroup slot count exceeds reflection limit");
    }
    uint32_t esz = elem_size_bytes(wg_arrays[i].elem);
    air2spv_tg_slot_t &dst = out->tg_slots[out->num_tg_slots++];
    dst.slot = static_cast<uint32_t>(wg_arrays[i].dyn_tg_slot);
    dst.elem_size = esz;
    dst.elem_align = esz;
    dst.alloc_bytes = wg_arrays[i].total_bytes;
    dst.atomic = wg_arrays[i].has_atomic;
    dst._pad[0] = 0u;
    dst._pad[1] = 0u;
    dst._pad[2] = 0u;
  }
  return true;
}

} // namespace air2spv_detail
