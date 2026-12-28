/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv_internal.h"

namespace air2spv_detail {

BuiltinKind Compiler::parse_builtin_tag(llvm::StringRef s) {
  if (s == "air.thread_position_in_grid") return BuiltinKind::GlobalInvocationId;
  if (s == "air.thread_position_in_threadgroup") return BuiltinKind::LocalInvocationId;
  if (s == "air.threadgroup_position_in_grid") return BuiltinKind::WorkgroupId;
  if (s == "air.threads_per_threadgroup") return BuiltinKind::WorkgroupSize;
  if (s == "air.threadgroups_per_grid") return BuiltinKind::NumWorkgroups;
  if (s == "air.threads_per_grid") return BuiltinKind::GridSize;
  if (s == "air.thread_index_in_threadgroup") return BuiltinKind::LocalInvocationIndex;
  if (s == "air.thread_index_in_simdgroup") return BuiltinKind::SubgroupLocalInvocationId;
  if (s == "air.threads_per_simdgroup") return BuiltinKind::SubgroupSize;
  if (s == "air.simdgroup_index_in_threadgroup") return BuiltinKind::SubgroupId;
  if (s == "air.simdgroups_per_threadgroup") return BuiltinKind::NumSubgroups;
  return BuiltinKind::None;
}

bool Compiler::parse_air_metadata(llvm::MDNode *kernel_md) {
  arg_meta.resize(fn.arg_size());
  std::vector<bool> seen_arg(fn.arg_size(), false);
  if (kernel_md && kernel_md->getNumOperands() >= 3) {
    if (auto *inputs = llvm::dyn_cast_or_null<llvm::MDNode>(kernel_md->getOperand(2).get())) {
      for (unsigned i = 0; i < inputs->getNumOperands(); i++) {
        auto *entry = llvm::dyn_cast_or_null<llvm::MDNode>(inputs->getOperand(i).get());
        if (!entry || entry->getNumOperands() < 2) continue;
        auto *idx_md = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(entry->getOperand(0).get());
        if (!idx_md) continue;
        uint32_t aidx = 0;
        if (!try_get_u32(idx_md, aidx) || aidx >= fn.arg_size()) {
          return spv.fail("air.kernel arg index out of bounds");
        }
        if (seen_arg[aidx]) {
          return spv.fail("duplicate air.kernel argument metadata");
        }
        seen_arg[aidx] = true;
        auto *tag_md = llvm::dyn_cast_or_null<llvm::MDString>(entry->getOperand(1).get());
        if (!tag_md) continue;
        llvm::StringRef tag = tag_md->getString();
        KernelArgMeta &am = arg_meta[aidx];
        if (tag == "air.buffer") {
          if (!fn.getArg(aidx)->getType()->isPointerTy()) {
            return spv.fail("air.buffer metadata attached to non-pointer argument");
          }
          am.is_buffer = true;
          bool has_explicit_addr_space = false;
          for (unsigned j = 2; j < entry->getNumOperands(); j++) {
            auto *s = llvm::dyn_cast_or_null<llvm::MDString>(entry->getOperand(j).get());
            if (!s) continue;
            llvm::StringRef key = s->getString();
            if (key == "air.location_index" && j + 1 < entry->getNumOperands()) {
              auto *c = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
                  entry->getOperand(j + 1).get());
              if (!c || !try_get_u32(c, am.slot)) {
                return spv.fail("invalid air.location_index metadata");
              }
            } else if (key == "air.address_space" && j + 1 < entry->getNumOperands()) {
              auto *c = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
                  entry->getOperand(j + 1).get());
              if (!c || !try_get_u32(c, am.addr_space)) {
                return spv.fail("invalid air.address_space metadata");
              }
              has_explicit_addr_space = true;
            } else if (key == "air.read") {
              am.is_readonly = true;
            } else if (key == "air.read_write" || key == "air.write") {
              am.is_writable = true;
            }
          }
          if (!has_explicit_addr_space && fn.getArg(aidx)->getType()->isPointerTy()) {
            am.addr_space = fn.getArg(aidx)->getType()->getPointerAddressSpace();
          }
        } else {
          BuiltinKind bk = parse_builtin_tag(tag);
          if (bk == BuiltinKind::None) {
            return spv.fail("unsupported air.kernel argument metadata: " + tag.str());
          }
          am.builtin = bk;
        }
      }
    }
  }

  /* Parse !air.function_constants if present.
   * Supports both synthetic key-value form:
   *   !{ptr @gv, !"air.location_index", i32 N}
   * and Apple AIR positional form emitted by Apple's Metal compiler:
   *   !{ptr @gv.MTL_FC_INIT_N_*, !"type_str", !"name_str", i32 N, i1 req}
   */
  std::unordered_set<uint32_t> used_spec_ids;
  if (auto *fc_nmd = mod.getNamedMetadata("air.function_constants")) {
    for (unsigned i = 0; i < fc_nmd->getNumOperands(); i++) {
      auto *node = fc_nmd->getOperand(i);
      if (!node || node->getNumOperands() < 3) continue;
      auto *gv = llvm::mdconst::dyn_extract_or_null<llvm::GlobalVariable>(node->getOperand(0).get());
      if (!gv) continue;
      if (fc_map.count(gv)) {
        return spv.fail("duplicate air.function_constants global");
      }
      uint32_t spec_id = UINT32_MAX;
      bool is_air_bool = false;
      for (unsigned j = 1; j + 1 < node->getNumOperands(); j++) {
        if (auto *s = llvm::dyn_cast_or_null<llvm::MDString>(node->getOperand(j).get())) {
          if (s->getString() == "air.location_index") {
            auto *c = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
                node->getOperand(j + 1).get());
            if (!c || !try_get_u32(c, spec_id)) {
              return spv.fail("invalid air.function_constants location_index");
            }
          }
        }
      }
      if (spec_id == UINT32_MAX && node->getNumOperands() >= 4) {
        auto *ty_md = llvm::dyn_cast_or_null<llvm::MDString>(node->getOperand(1).get());
        auto *nm_md = llvm::dyn_cast_or_null<llvm::MDString>(node->getOperand(2).get());
        auto *id_c = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node->getOperand(3).get());
        if (ty_md && nm_md && id_c && try_get_u32(id_c, spec_id)) {
          if (ty_md->getString() == "bool") is_air_bool = true;
        }
      }
      uint32_t ls_base = spv.local_size_spec_id_base;
      if (spec_id == UINT32_MAX || spec_id > kMaxFcSpecId ||
          (spec_id >= ls_base && spec_id <= ls_base + 2u)) {
        return spv.fail("invalid or colliding air.function_constants location_index");
      }
      if (!used_spec_ids.insert(spec_id).second) {
        return spv.fail("duplicate air.function_constants SpecId");
      }
      llvm::Type *vty = gv->getValueType();
      uint32_t sid = spv.alloc_id();
      if (vty->isIntegerTy(1) || (is_air_bool && vty->isIntegerTy(8))) {
        uint32_t bty = spv.get_bool();
        if (!bty) return false;
        spv.emit_op(spv.types_consts_vars, spv::OpSpecConstantFalse, {bty, sid});
        is_air_bool = vty->isIntegerTy(8);
      } else if (vty->isIntegerTy() || vty->isFloatTy() || vty->isHalfTy() || vty->isBFloatTy()) {
        uint32_t spv_ty = spv.map_llvm_type(vty);
        if (!spv_ty) return false;
        if (vty->isIntegerTy(64)) {
          spv.emit_op(spv.types_consts_vars, spv::OpSpecConstant, {spv_ty, sid, 0u, 0u});
        } else {
          spv.emit_op(spv.types_consts_vars, spv::OpSpecConstant, {spv_ty, sid, 0u});
        }
        is_air_bool = false;
      } else {
        return spv.fail("unsupported function constant type in AIR");
      }
      spv.decorate(sid, spv::DecorationSpecId, {spec_id});
      if (!spv.error.empty()) return false;
      fc_map[gv] = FuncConstInfo{spec_id, vty, sid, is_air_bool};
    }
    /* Map internal constant globals populated from air.fc_initializer in air.static_init ctors. */
    for (llvm::Function &sf : mod) {
      if (sf.isDeclaration()) continue;
      if (sf.getSection() != "air.static_init" && !sf.getName().starts_with("_GLOBAL__sub_I_")) continue;
      for (llvm::BasicBlock &sbb : sf) {
        for (llvm::Instruction &si_raw : sbb) {
          auto *si = llvm::dyn_cast<llvm::StoreInst>(&si_raw);
          if (!si) continue;
          auto *dst_gv = llvm::dyn_cast<llvm::GlobalVariable>(si->getPointerOperand()->stripPointerCasts());
          auto *li = llvm::dyn_cast<llvm::LoadInst>(si->getValueOperand());
          if (!dst_gv || !li) continue;
          auto *src_gv = llvm::dyn_cast<llvm::GlobalVariable>(li->getPointerOperand()->stripPointerCasts());
          if (!src_gv) continue;
          auto fit = fc_map.find(src_gv);
          if (fit != fc_map.end() && !fc_map.count(dst_gv) &&
              dst_gv->getValueType() == src_gv->getValueType()) {
            fc_map[dst_gv] = fit->second;
          }
        }
      }
    }
  }
  return true;
}

bool Compiler::is_wide_bulk_vec_type(llvm::Type *ty) {
  auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
  if (!vt) return false;
  uint32_t n = vt->getNumElements();
  if (n <= 4u || n > 16u || (n % 4u) != 0u) return false;
  llvm::Type *et = vt->getElementType();
  return et->isHalfTy() || et->isFloatTy() || et->isBFloatTy() ||
         et->isIntegerTy(8) || et->isIntegerTy(16) || et->isIntegerTy(32);
}

bool Compiler::match_aligned_inttoptr(const llvm::Value *v,
                                   llvm::Value *&out_base,
                                   uint32_t &out_mask) {
  auto *op = llvm::dyn_cast_or_null<llvm::Operator>(v);
  if (!op || op->getOpcode() != llvm::Instruction::IntToPtr) return false;
  auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(op->getOperand(0));
  if (!bo || bo->getOpcode() != llvm::Instruction::And) return false;
  for (unsigned side = 0; side < 2u; side++) {
    auto *ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side));
    auto *p2i = llvm::dyn_cast<llvm::Operator>(bo->getOperand(1u - side));
    if (!ci || !p2i || p2i->getOpcode() != llvm::Instruction::PtrToInt) continue;
    int64_t sv = 0;
    if (!try_get_s64(ci, sv)) continue;
    if (sv == -2 || sv == -4 || sv == -8 || sv == -16) {
      out_base = p2i->getOperand(0);
      out_mask = static_cast<uint32_t>(sv);
      return true;
    }
  }
  return false;
}

/* Trace pointer provenance to a root using 3-state memoization + step cap (O(V) on DAGs). */
Compiler::TraceRes Compiler::trace_ptr_root_impl(const llvm::Value *v,
                             PtrKind &out_kind,
                             uint32_t &out_base,
                             TraceCache &cache,
                             int depth,
                             size_t &steps,
                             bool &saw_cycle_out) const {
  if (!v || depth > kMaxTraceDepth || ++steps > kMaxTraceSteps) return TraceRes::Failed;
  if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) {
    return TraceRes::Failed;
  }
  if (auto it = cache.find(v); it != cache.end()) {
    if (it->second.state == TraceState::Visiting) {
      saw_cycle_out = true;
      return TraceRes::Cycle;
    }
    if (it->second.state == TraceState::Failed) return TraceRes::Failed;
    out_kind = it->second.kind;
    out_base = it->second.base;
    return TraceRes::Resolved;
  }

  bool local_cycle = false;
  auto finish = [&](TraceRes r, PtrKind k, uint32_t b) -> TraceRes {
    if (local_cycle) saw_cycle_out = true;
    if (r == TraceRes::Resolved) {
      out_kind = k;
      out_base = b;
      if (local_cycle && depth > 0) {
        cache.erase(v);
      } else {
        cache[v] = TraceEntry{TraceState::Resolved, k, b};
      }
    } else if (r == TraceRes::Failed) {
      if (local_cycle && depth > 0) {
        cache.erase(v);
      } else {
        cache[v] = TraceEntry{TraceState::Failed, PtrKind::Invalid, 0};
      }
    } else {
      cache.erase(v);
    }
    return r;
  };

  cache[v] = TraceEntry{TraceState::Visiting, PtrKind::Invalid, 0};

  if (auto *arg = llvm::dyn_cast<llvm::Argument>(v)) {
    unsigned idx = arg->getArgNo();
    if (idx >= arg_meta.size() || !arg_meta[idx].is_buffer) {
      return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    }
    const KernelArgMeta &am = arg_meta[idx];
    if (am.addr_space == 1 || am.addr_space == 2) {
      return finish(TraceRes::Resolved, PtrKind::Buffer, am.slot);
    }
    if (am.addr_space == 3) {
      auto it = wg_arg_map.find(arg);
      if (it == wg_arg_map.end()) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
      return finish(TraceRes::Resolved, PtrKind::Workgroup, it->second);
    }
    return finish(TraceRes::Failed, PtrKind::Invalid, 0);
  }
  if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(v)) {
    if (auto it = fc_map.find(gv); it != fc_map.end()) {
      return finish(TraceRes::Resolved, PtrKind::FuncConst, it->second.spec_id);
    }
    if (auto it = wg_gv_map.find(gv); it != wg_gv_map.end()) {
      return finish(TraceRes::Resolved, PtrKind::Workgroup, it->second);
    }
    if (auto it = const_lut_gv_map.find(gv); it != const_lut_gv_map.end()) {
      return finish(TraceRes::Resolved, PtrKind::ConstLut, it->second);
    }
    return finish(TraceRes::Failed, PtrKind::Invalid, 0);
  }
  if (auto *ai = llvm::dyn_cast<llvm::AllocaInst>(v)) {
    if (auto mit = mat_alloca_map.find(ai); mit != mat_alloca_map.end()) {
      return finish(TraceRes::Resolved, PtrKind::MatAlloca, mit->second);
    }
    auto it = alloca_map.find(ai);
    if (it == alloca_map.end()) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    return finish(TraceRes::Resolved, PtrKind::Function, it->second);
  }
  if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) {
    PtrKind k = PtrKind::Invalid;
    uint32_t b = 0;
    TraceRes r = trace_ptr_root_impl(gep->getPointerOperand(), k, b, cache, depth + 1, steps, local_cycle);
    return finish(r, k, b);
  }
  if (auto *bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
    PtrKind k = PtrKind::Invalid;
    uint32_t b = 0;
    TraceRes r = trace_ptr_root_impl(bc->getOperand(0), k, b, cache, depth + 1, steps, local_cycle);
    return finish(r, k, b);
  }
  if (auto *asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
    PtrKind k = PtrKind::Invalid;
    uint32_t b = 0;
    TraceRes r = trace_ptr_root_impl(asc->getOperand(0), k, b, cache, depth + 1, steps, local_cycle);
    return finish(r, k, b);
  }
  if (auto *fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
    PtrKind k = PtrKind::Invalid;
    uint32_t b = 0;
    TraceRes r = trace_ptr_root_impl(fi->getOperand(0), k, b, cache, depth + 1, steps, local_cycle);
    return finish(r, k, b);
  }
  {
    llvm::Value *aligned_base = nullptr;
    uint32_t align_mask = 0;
    if (match_aligned_inttoptr(v, aligned_base, align_mask)) {
      PtrKind k = PtrKind::Invalid;
      uint32_t b = 0;
      TraceRes r = trace_ptr_root_impl(aligned_base, k, b, cache, depth + 1, steps, local_cycle);
      return finish(r, k, b);
    }
  }
  if (auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
    PtrKind found_k = PtrKind::Invalid;
    uint32_t found_b = 0;
    for (unsigned i = 0; i < phi->getNumIncomingValues(); i++) {
      llvm::Value *inc = phi->getIncomingValue(i);
      if (llvm::isa<llvm::UndefValue>(inc) || llvm::isa<llvm::PoisonValue>(inc) ||
          llvm::isa<llvm::ConstantPointerNull>(inc)) {
        continue;
      }
      PtrKind k = PtrKind::Invalid;
      uint32_t b = 0;
      TraceRes r = trace_ptr_root_impl(inc, k, b, cache, depth + 1, steps, local_cycle);
      if (r == TraceRes::Failed) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
      if (r == TraceRes::Cycle) {
        local_cycle = true;
        continue;
      }
      if (r == TraceRes::Resolved) {
        if (found_k == PtrKind::Invalid) {
          found_k = k;
          found_b = b;
        } else if (found_k != k || found_b != b) {
          return finish(TraceRes::Failed, PtrKind::Invalid, 0);
        }
      }
    }
    if (found_k != PtrKind::Invalid) {
      return finish(TraceRes::Resolved, found_k, found_b);
    }
    if (local_cycle) return finish(TraceRes::Cycle, PtrKind::Invalid, 0);
    return finish(TraceRes::Failed, PtrKind::Invalid, 0);
  }
  if (auto *li = llvm::dyn_cast<llvm::LoadInst>(v)) {
    if (li->getType()->isPointerTy()) {
      PtrKind pk = PtrKind::Invalid;
      uint32_t pb = 0;
      TraceRes r = trace_ptr_root_impl(li->getPointerOperand(), pk, pb, cache, depth + 1, steps, local_cycle);
      if (r == TraceRes::Resolved && pk == PtrKind::Function) {
        auto it = ptr_alloca_roots.find(pb);
        if (it != ptr_alloca_roots.end() && !it->second.is_dual()) {
          return finish(TraceRes::Resolved, it->second.kind0, it->second.base0);
        }
      }
    }
    return finish(TraceRes::Failed, PtrKind::Invalid, 0);
  }
  if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    auto is_nullish = [](const llvm::Value *x) {
      return llvm::isa<llvm::UndefValue>(x) || llvm::isa<llvm::PoisonValue>(x) ||
             llvm::isa<llvm::ConstantPointerNull>(x);
    };
    const llvm::Value *tv = sel->getTrueValue();
    const llvm::Value *fv = sel->getFalseValue();
    bool tn = is_nullish(tv);
    bool fn_null = is_nullish(fv);
    if (tn && fn_null) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    PtrKind k1 = PtrKind::Invalid, k2 = PtrKind::Invalid;
    uint32_t b1 = 0, b2 = 0;
    TraceRes r1 = tn ? TraceRes::Cycle : trace_ptr_root_impl(tv, k1, b1, cache, depth + 1, steps, local_cycle);
    if (!tn && r1 == TraceRes::Failed) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    TraceRes r2 = fn_null ? TraceRes::Cycle : trace_ptr_root_impl(fv, k2, b2, cache, depth + 1, steps, local_cycle);
    if (!fn_null && r2 == TraceRes::Failed) return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    if (!tn && !fn_null && r1 == TraceRes::Resolved && r2 == TraceRes::Resolved) {
      if (k1 == k2 && b1 == b2) return finish(TraceRes::Resolved, k1, b1);
      return finish(TraceRes::Failed, PtrKind::Invalid, 0);
    }
    if (!tn && r1 == TraceRes::Resolved) {
      if (!fn_null) local_cycle = true;
      return finish(TraceRes::Resolved, k1, b1);
    }
    if (!fn_null && r2 == TraceRes::Resolved) {
      if (!tn) local_cycle = true;
      return finish(TraceRes::Resolved, k2, b2);
    }
    return finish(TraceRes::Cycle, PtrKind::Invalid, 0);
  }
  return finish(TraceRes::Failed, PtrKind::Invalid, 0);
}

bool Compiler::trace_ptr_root(const llvm::Value *v,
                    PtrKind &out_kind,
                    uint32_t &out_base,
                    TraceCache &cache) const {
  size_t steps = 0;
  bool saw_cycle = false;
  return trace_ptr_root_impl(v, out_kind, out_base, cache, 0, steps, saw_cycle) == TraceRes::Resolved;
}

/* Collect all memory roots reachable from a pointer expression, including two-root selects/allocas. */
bool Compiler::collect_ptr_roots(const llvm::Value *v,
                       std::vector<std::pair<PtrKind, uint32_t>> &out,
                       const llvm::SmallDenseSet<uint32_t, 8> *poisoned_ptr_allocas,
                       bool *out_saw_null) const {
  out.clear();
  if (out_saw_null) *out_saw_null = false;
  llvm::SmallPtrSet<const llvm::Value *, 16> visited;
  llvm::SmallVector<const llvm::Value *, 16> work;
  work.push_back(v);
  size_t steps = 0;
  auto is_nullish = [&](const llvm::Value *x) {
    if (llvm::isa<llvm::ConstantPointerNull>(x)) {
      if (out_saw_null) *out_saw_null = true;
      return true;
    }
    return llvm::isa<llvm::UndefValue>(x) || llvm::isa<llvm::PoisonValue>(x);
  };
  auto add_root = [&](PtrKind k, uint32_t b) {
    for (const auto &e : out) {
      if (e.first == k && e.second == b) return;
    }
    out.push_back({k, b});
  };
  while (!work.empty()) {
    const llvm::Value *cur = work.back();
    work.pop_back();
    if (!cur || ++steps > kMaxTraceSteps) return false;
    if (is_nullish(cur)) continue;
    if (!visited.insert(cur).second) continue;

    if (auto *arg = llvm::dyn_cast<llvm::Argument>(cur)) {
      unsigned idx = arg->getArgNo();
      if (idx >= arg_meta.size() || !arg_meta[idx].is_buffer) return false;
      const KernelArgMeta &am = arg_meta[idx];
      if (am.addr_space == 1 || am.addr_space == 2) {
        add_root(PtrKind::Buffer, am.slot);
        continue;
      }
      if (am.addr_space == 3) {
        auto it = wg_arg_map.find(arg);
        if (it == wg_arg_map.end()) return false;
        add_root(PtrKind::Workgroup, it->second);
        continue;
      }
      return false;
    }
    if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(cur)) {
      if (auto it = fc_map.find(gv); it != fc_map.end()) {
        add_root(PtrKind::FuncConst, it->second.spec_id);
        continue;
      }
      if (auto it = wg_gv_map.find(gv); it != wg_gv_map.end()) {
        add_root(PtrKind::Workgroup, it->second);
        continue;
      }
      if (auto it = const_lut_gv_map.find(gv); it != const_lut_gv_map.end()) {
        add_root(PtrKind::ConstLut, it->second);
        continue;
      }
      return false;
    }
    if (auto *ai = llvm::dyn_cast<llvm::AllocaInst>(cur)) {
      if (auto mit = mat_alloca_map.find(ai); mit != mat_alloca_map.end()) {
        add_root(PtrKind::MatAlloca, mit->second);
        continue;
      }
      auto it = alloca_map.find(ai);
      if (it == alloca_map.end()) return false;
      add_root(PtrKind::Function, it->second);
      continue;
    }
    if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      work.push_back(gep->getPointerOperand());
      continue;
    }
    if (auto *bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      work.push_back(bc->getOperand(0));
      continue;
    }
    if (auto *asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      work.push_back(asc->getOperand(0));
      continue;
    }
    if (auto *fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      work.push_back(fi->getOperand(0));
      continue;
    }
    {
      llvm::Value *aligned_base = nullptr;
      uint32_t align_mask = 0;
      if (match_aligned_inttoptr(cur, aligned_base, align_mask)) {
        work.push_back(aligned_base);
        continue;
      }
    }
    if (auto *phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      for (unsigned i = 0; i < phi->getNumIncomingValues(); i++) {
        work.push_back(phi->getIncomingValue(i));
      }
      continue;
    }
    if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      work.push_back(sel->getFalseValue());
      work.push_back(sel->getTrueValue());
      continue;
    }
    if (auto *li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      if (li->getType()->isPointerTy()) {
        TraceCache tmp_cache;
        PtrKind pk = PtrKind::Invalid;
        uint32_t pb = 0;
        if (trace_ptr_root(li->getPointerOperand(), pk, pb, tmp_cache) &&
            pk == PtrKind::Function) {
          if (poisoned_ptr_allocas && poisoned_ptr_allocas->count(pb)) {
            return false;
          }
          auto it = ptr_alloca_roots.find(pb);
          if (it != ptr_alloca_roots.end()) {
            add_root(it->second.kind0, it->second.base0);
            if (it->second.is_dual()) add_root(it->second.kind1, it->second.base1);
            if (it->second.has_null && out_saw_null) *out_saw_null = true;
            continue;
          }
          if (poisoned_ptr_allocas != nullptr) {
            /* During Step 3b fixed-point discovery, tolerate not-yet-seeded self/peer reads. */
            continue;
          }
        }
      }
      return false;
    }
    return false;
  }
  return poisoned_ptr_allocas != nullptr ? true : !out.empty();
}

void Compiler::record_access_type_impl(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic,
                             llvm::SmallPtrSetImpl<const llvm::Type *> &seen, int depth) {
  if (!ty || depth > 16) {
    bb.all_half = false;
    bb.all_f32 = false;
    return;
  }
  if (!seen.insert(ty).second) return;
  if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
    bb.saw_access = true;
    if (is_store) bb.has_store = true;
    if (is_atomic) bb.has_atomic = true;
    if (st->isOpaque() || st->getNumElements() > kMaxStructMembers) {
      bb.all_half = false;
      bb.all_f32 = false;
      return;
    }
    for (unsigned i = 0; i < st->getNumElements(); i++) {
      record_access_type_impl(bb, st->getElementType(i), is_store, is_atomic, seen, depth + 1);
    }
    return;
  }
  if (auto *at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
    record_access_type_impl(bb, at->getElementType(), is_store, is_atomic, seen, depth + 1);
    return;
  }
  record_scalar_access_type(bb, ty, is_store, is_atomic);
}

void Compiler::record_scalar_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store,
                                      bool is_atomic) {
  bb.saw_access = true;
  if (is_store) bb.has_store = true;
  if (is_atomic) bb.has_atomic = true;
  llvm::Type *scalar = ty->getScalarType();
  if (scalar->isHalfTy()) {
    bb.all_f32 = false;
    bb.min_access_bytes = std::min(bb.min_access_bytes, 2u);
    if (is_store) bb.min_store_bytes = std::min(bb.min_store_bytes, 2u);
  } else if (scalar->isBFloatTy()) {
    bb.all_half = false;
    bb.all_f32 = false;
    bb.min_access_bytes = std::min(bb.min_access_bytes, 2u);
    if (is_store) bb.min_store_bytes = std::min(bb.min_store_bytes, 2u);
  } else if (scalar->isFloatTy()) {
    bb.all_half = false;
    bb.min_access_bytes = std::min(bb.min_access_bytes, 4u);
    if (is_store) bb.min_store_bytes = std::min(bb.min_store_bytes, 4u);
  } else if (scalar->isIntegerTy()) {
    bb.all_half = false;
    bb.all_f32 = false;
    uint32_t b = std::max(1u, scalar->getIntegerBitWidth() / 8u);
    bb.min_access_bytes = std::min(bb.min_access_bytes, b);
    if (is_store) bb.min_store_bytes = std::min(bb.min_store_bytes, b);
  } else {
    bb.all_half = false;
    bb.all_f32 = false;
  }
}

void Compiler::record_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic) {
  if (!ty) return;
  if (!ty->isAggregateType()) {
    record_scalar_access_type(bb, ty, is_store, is_atomic);
    return;
  }
  llvm::SmallPtrSet<const llvm::Type *, 8> seen;
  record_access_type_impl(bb, ty, is_store, is_atomic, seen, 0);
}

bool Compiler::setup_memory_objects() {
  uint32_t max_wg = spv.hw_caps.max_workgroup_memory
                        ? std::min(spv.hw_caps.max_workgroup_memory, kMaxWorkgroupBytes)
                        : kMaxWorkgroupBytes;

  /* 1. Register static workgroup (addrspace 3) and read-only constant LUT (addrspace 2) globals
   *    first so fixed-size static threadgroup variables reserve space before dynamic
   *    [[threadgroup(n)]] arguments claim the remaining budget. */
  for (llvm::GlobalVariable &gv : mod.globals()) {
    if (fc_map.count(&gv)) continue;
    if (gv.getAddressSpace() == 3) {
      if (!is_gv_used_in_fn(gv, fn)) continue;
      uint64_t sz = 0;
      if (!try_type_alloc_bytes(dl, gv.getValueType(), sz) || sz == 0 || sz > max_wg ||
          sz > max_wg - wg_bytes_used) {
        return spv.fail("static threadgroup variable invalid or exceeds device limit");
      }
      uint32_t idx = static_cast<uint32_t>(wg_arrays.size());
      MemArrayInfo info;
      info.total_bytes = static_cast<uint32_t>(sz);
      info.storage = spv::StorageClassWorkgroup;
      wg_arrays.push_back(info);
      wg_gv_map[&gv] = idx;
      wg_bytes_used += static_cast<uint32_t>(sz);
    } else if ((gv.getAddressSpace() == 2 || gv.getAddressSpace() == 0) &&
               gv.isConstant() && gv.hasInitializer()) {
      if (!is_gv_used_in_fn(gv, fn)) continue;
      uint64_t sz = 0;
      if (!try_type_alloc_bytes(dl, gv.getValueType(), sz) || sz == 0 ||
          sz > kMaxConstLutBytes || sz > kMaxConstLutTotalBytes - const_lut_bytes_used) {
        return spv.fail("constant LUT global invalid or exceeds size limit");
      }
      std::vector<uint8_t> bytes(static_cast<size_t>(sz), 0u);
      if (!serialize_const_to_bytes(dl, gv.getInitializer(), bytes, 0, 0)) {
        return spv.fail("unsupported constant LUT initializer: " + gv.getName().str());
      }
      uint32_t idx = static_cast<uint32_t>(const_lut_arrays.size());
      MemArrayInfo info;
      info.total_bytes = static_cast<uint32_t>(sz);
      info.storage = spv::StorageClassPrivate;
      const_lut_arrays.push_back(info);
      const_lut_data.push_back(std::move(bytes));
      const_lut_gv_map[&gv] = idx;
      const_lut_bytes_used += static_cast<uint32_t>(sz);
    }
  }

  /* 2. Register kernel buffer arguments (device, constant, dynamic threadgroup). */
  std::vector<std::pair<llvm::Argument *, uint32_t>> dyn_wg_args;
  uint32_t seen_tg_slot_mask = 0u;
  for (unsigned i = 0; i < fn.arg_size(); i++) {
    const KernelArgMeta &am = arg_meta[i];
    if (!am.is_buffer) continue;
    llvm::Type *arg_ty = fn.getArg(i)->getType();
    bool is_tg_ptr = arg_ty->isPointerTy() && arg_ty->getPointerAddressSpace() == 3u;
    if ((am.addr_space == 3u) != is_tg_ptr) {
      return spv.fail("buffer parameter address space metadata disagrees with pointer addrspace");
    }
    if (am.addr_space == 1 || am.addr_space == 2) {
      if (am.slot >= kMaxBufferSlots) return spv.fail("buffer binding slot >= 31");
      if (buffers[am.slot].used) return spv.fail("duplicate buffer binding slot");
      buffers[am.slot].used = true;
      buffers[am.slot].readonly = (am.is_readonly && !am.is_writable) ||
                                  fn.getArg(i)->onlyReadsMemory();
    } else if (am.addr_space == 3) {
      if (am.slot >= AIR2SPV_MAX_TG_SLOTS) {
        return spv.fail("dynamic threadgroup slot exceeds maximum");
      }
      if ((seen_tg_slot_mask & (1u << am.slot)) != 0u) {
        return spv.fail("duplicate dynamic threadgroup slot");
      }
      seen_tg_slot_mask |= (1u << am.slot);
      if (dyn_wg_args.size() >= AIR2SPV_MAX_TG_SLOTS) {
        return spv.fail("too many dynamic threadgroup slots");
      }
      dyn_wg_args.push_back({fn.getArg(i), am.slot});
    } else {
      return spv.fail("unsupported buffer address space in AIR");
    }
  }
  if (!dyn_wg_args.empty()) {
    uint32_t sg32_reserve = 0u;
    if (spv.hw_caps.subgroup_size == 16u) {
      bool need_u32_scratch = false;
      bool need_shuf_fp = false;
      bool need_shuf_int = false;
      for (llvm::BasicBlock &bb : fn) {
        for (llvm::Instruction &inst : bb) {
          auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst);
          if (!ci) continue;
          llvm::Function *callee = ci->getCalledFunction();
          if (!callee) continue;
          llvm::StringRef cn = callee->getName();
          if (cn.starts_with("air.simd_ballot") || cn.starts_with("air.simd_any") ||
              cn.starts_with("air.simd_all") || cn.starts_with("air.simd_sum") ||
              cn.starts_with("air.simd_product") || cn.starts_with("air.simd_min") ||
              cn.starts_with("air.simd_max") || cn.starts_with("air.simd_and") ||
              cn.starts_with("air.simd_or") || cn.starts_with("air.simd_xor") ||
              cn.starts_with("air.simd_prefix_")) {
            need_u32_scratch = true;
          } else if (cn.starts_with("air.simd_shuffle") || cn.starts_with("air.simd_broadcast")) {
            llvm::Type *rt = ci->getType();
            if (rt->isFloatTy() || rt->isHalfTy()) need_shuf_fp = true;
            else need_shuf_int = true;
          } else if (cn.starts_with("air.simdgroup_matrix_8x8_multiply")) {
            need_shuf_fp = true;
          }
        }
      }
      if (need_u32_scratch) sg32_reserve += 64u * 4u;
      if (need_shuf_fp) sg32_reserve += 1024u * 4u;
      if (need_shuf_int) sg32_reserve += 1024u * 4u;
    }
    uint32_t rem = (max_wg > wg_bytes_used + sg32_reserve)
                       ? (max_wg - wg_bytes_used - sg32_reserve)
                       : 0u;
    uint32_t per_arg = (rem / static_cast<uint32_t>(dyn_wg_args.size())) & ~15u;
    uint32_t sz = std::min(kDefaultDynWgBytes, per_arg);
    if (sz < 16u || sz > max_wg - wg_bytes_used) {
      return spv.fail("threadgroup memory exceeds device limit");
    }
    for (const auto &entry : dyn_wg_args) {
      llvm::Argument *arg = entry.first;
      uint32_t slot = entry.second;
      if (sz > max_wg - wg_bytes_used) return spv.fail("threadgroup memory exceeds device limit");
      uint32_t idx = static_cast<uint32_t>(wg_arrays.size());
      MemArrayInfo info;
      info.total_bytes = sz;
      info.storage = spv::StorageClassWorkgroup;
      info.dyn_tg_slot = static_cast<int32_t>(slot);
      wg_arrays.push_back(info);
      wg_arg_map[arg] = idx;
      wg_bytes_used += sz;
    }
  }

  /* 3. Register remaining stack allocas (addrspace 0) after mem2reg. */
  auto match_mat_alloca = [&](const llvm::AllocaInst *ai,
                              uint64_t arr_cnt,
                              llvm::Type *&out_leaf_ty,
                              uint32_t &out_elem_bits,
                              uint32_t &out_total_tiles) -> bool {
    llvm::Type *cur = ai->getAllocatedType();
    uint64_t total = arr_cnt;
    for (int depth = 0; depth < 8; depth++) {
      if (auto *at = llvm::dyn_cast<llvm::ArrayType>(cur)) {
        uint64_t n = at->getNumElements();
        if (n == 0 || total > 256u / n) return false;
        total *= n;
        cur = at->getElementType();
      } else if (auto *st = llvm::dyn_cast<llvm::StructType>(cur)) {
        if (st->isOpaque() || st->getNumElements() != 1u) return false;
        cur = st->getElementType(0);
      } else {
        break;
      }
    }
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(cur);
    if (!vt || (vt->getNumElements() != 64u && vt->getNumElements() != 2u)) return false;
    llvm::Type *et = vt->getElementType();
    if (!et->isHalfTy() && !et->isFloatTy()) return false;
    bool is_m4 = (vt->getNumElements() == 64u);

    /* Verify all uses only load/store whole matrix tiles (no byte punning or memcpy). */
    llvm::SmallPtrSet<const llvm::Value *, 32> seen;
    llvm::SmallVector<const llvm::Value *, 32> work;
    work.push_back(ai);
    bool saw_mma_touch = is_m4;
    while (!work.empty()) {
      const llvm::Value *v = work.back();
      work.pop_back();
      if (!seen.insert(v).second) continue;
      for (const llvm::User *usr : v->users()) {
        if (llvm::isa<llvm::BitCastOperator>(usr) || llvm::isa<llvm::AddrSpaceCastOperator>(usr) ||
            llvm::isa<llvm::FreezeInst>(usr) || llvm::isa<llvm::GEPOperator>(usr) ||
            llvm::isa<llvm::PHINode>(usr) || llvm::isa<llvm::SelectInst>(usr)) {
          work.push_back(usr);
          continue;
        }
        if (auto *ci = llvm::dyn_cast<llvm::CallInst>(usr)) {
          llvm::Function *callee = ci->getCalledFunction();
          if (callee) {
            llvm::StringRef cn = callee->getName();
            if (cn.starts_with("llvm.lifetime.") || cn.starts_with("llvm.dbg.") ||
                cn.starts_with("llvm.assume") || cn.starts_with("llvm.invariant.")) {
              continue;
            }
          }
          return false;
        }
        if (auto *li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          if (li->getPointerOperand() != v || li->getType() != cur) return false;
          if (!saw_mma_touch) {
            for (const llvm::User *lu : li->users()) {
              if (auto *lci = llvm::dyn_cast<llvm::CallInst>(lu)) {
                if (lci->getCalledFunction() &&
                    lci->getCalledFunction()->getName().starts_with("air.simdgroup_matrix_8x8_")) {
                  saw_mma_touch = true;
                }
              }
            }
          }
          continue;
        }
        if (auto *si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (si->getPointerOperand() != v || si->getValueOperand()->getType() != cur) return false;
          if (!saw_mma_touch) {
            if (auto *sci = llvm::dyn_cast<llvm::CallInst>(si->getValueOperand())) {
              if (sci->getCalledFunction() &&
                  sci->getCalledFunction()->getName().starts_with("air.simdgroup_matrix_8x8_")) {
                saw_mma_touch = true;
              }
            }
          }
          continue;
        }
        return false;
      }
    }
    if (!saw_mma_touch || total == 0 || total > 256u) return false;
    out_leaf_ty = cur;
    out_elem_bits = et->isHalfTy() ? 16u : 32u;
    out_total_tiles = static_cast<uint32_t>(total);
    return true;
  };

  for (llvm::BasicBlock &bb : fn) {
    for (llvm::Instruction &inst : bb) {
      if (auto *ai = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        if (!ai->isStaticAlloca()) return spv.fail("dynamic alloca not supported");
        auto *arr_sz = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize());
        if (!arr_sz) return spv.fail("non-constant alloca array size");
        uint64_t elem_sz = 0;
        uint64_t cnt = 0;
        if (!try_type_alloc_bytes(dl, ai->getAllocatedType(), elem_sz) ||
            !try_get_u64(arr_sz, cnt) || cnt == 0 || elem_sz == 0) {
          return spv.fail("alloca size invalid or exceeds limit");
        }
        llvm::Type *leaf_ty = nullptr;
        uint32_t mat_bits = 0, mat_tiles = 0;
        if (match_mat_alloca(ai, cnt, leaf_ty, mat_bits, mat_tiles)) {
          uint64_t tbytes = 0;
          if (!try_type_alloc_bytes(dl, leaf_ty, tbytes) || tbytes == 0 ||
              (tbytes & (tbytes - 1u)) != 0 || tbytes > 1024u) {
            return spv.fail("invalid simdgroup_matrix alloca tile size");
          }
          uint32_t shift = 0;
          while ((1ULL << shift) < tbytes) shift++;
          uint32_t midx = static_cast<uint32_t>(mat_allocas.size());
          MatAllocaInfo minfo;
          minfo.ai = ai;
          minfo.leaf_vec_ty = leaf_ty;
          minfo.elem_bits = mat_bits;
          minfo.total_tiles = mat_tiles;
          minfo.tile_bytes = static_cast<uint32_t>(tbytes);
          minfo.tile_shift = shift;
          mat_allocas.push_back(minfo);
          mat_alloca_map[ai] = midx;
          continue;
        }
        if (cnt > kMaxAllocaBytes / elem_sz) {
          return spv.fail("alloca size invalid or exceeds limit");
        }
        uint64_t total = elem_sz * cnt;
        if (total > kMaxAllocaBytes - alloca_bytes_used) {
          return spv.fail("total function alloca memory exceeds limit");
        }
        uint32_t idx = static_cast<uint32_t>(fn_arrays.size());
        MemArrayInfo info;
        info.total_bytes = static_cast<uint32_t>(total);
        info.storage = spv::StorageClassFunction;
        fn_arrays.push_back(info);
        alloca_map[ai] = idx;
        alloca_bytes_used += static_cast<uint32_t>(total);
      }
    }
  }

  /* 3b. Identify single- or dual-root pointer allocas (e.g. alloca [N x ptr addrspace(1/3)]). */
  if (!fn_arrays.empty()) {
    llvm::SmallDenseSet<uint32_t, 8> poisoned;
    std::vector<std::pair<PtrKind, uint32_t>> sv_roots;
    auto is_mem_root = [](PtrKind k) {
      return k == PtrKind::Buffer || k == PtrKind::Workgroup || k == PtrKind::Function ||
             k == PtrKind::ConstLut;
    };
    bool changed = true;
    while (changed) {
      changed = false;
      TraceCache pt_cache;
      for (llvm::BasicBlock &bb : fn) {
        for (llvm::Instruction &inst : bb) {
          if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            llvm::Function *callee = ci->getCalledFunction();
            if (callee) {
              llvm::StringRef cname = callee->getName();
              if ((cname.starts_with("llvm.memcpy.") || cname.starts_with("llvm.memmove.") ||
                   cname.starts_with("llvm.memset.")) && ci->arg_size() >= 1) {
                PtrKind dst_k = PtrKind::Invalid;
                uint32_t dst_b = 0;
                if (trace_ptr_root(ci->getArgOperand(0), dst_k, dst_b, pt_cache) &&
                    dst_k == PtrKind::Function && !poisoned.count(dst_b)) {
                  poisoned.insert(dst_b);
                  ptr_alloca_roots.erase(dst_b);
                  changed = true;
                }
              }
            }
            continue;
          }
          auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst);
          if (!si || !si->getValueOperand()->getType()->isPointerTy()) continue;
          PtrKind dst_k = PtrKind::Invalid;
          uint32_t dst_b = 0;
          if (!trace_ptr_root(si->getPointerOperand(), dst_k, dst_b, pt_cache)) continue;
          if (dst_k != PtrKind::Function || poisoned.count(dst_b)) continue;
          if (dst_b >= fn_arrays.size() || fn_arrays[dst_b].total_bytes < 8u) {
            poisoned.insert(dst_b);
            ptr_alloca_roots.erase(dst_b);
            changed = true;
            continue;
          }
          llvm::Value *sv = si->getValueOperand();
          bool saw_null = false;
          if (!collect_ptr_roots(sv, sv_roots, &poisoned, &saw_null)) {
            poisoned.insert(dst_b);
            ptr_alloca_roots.erase(dst_b);
            changed = true;
            continue;
          }
          bool bad_root = false;
          for (const auto &r : sv_roots) {
            if (!is_mem_root(r.first)) {
              bad_root = true;
              break;
            }
          }
          if (bad_root || sv_roots.size() > 2u) {
            poisoned.insert(dst_b);
            ptr_alloca_roots.erase(dst_b);
            changed = true;
            continue;
          }
          if (sv_roots.empty() && !saw_null) continue;
          auto it = ptr_alloca_roots.find(dst_b);
          PtrAllocaInfo cur_info = (it != ptr_alloca_roots.end()) ? it->second : PtrAllocaInfo{};
          PtrAllocaInfo next_info = cur_info;
          if (saw_null) next_info.has_null = true;
          bool overflow = false;
          for (const auto &r : sv_roots) {
            if (next_info.kind0 == PtrKind::Invalid) {
              next_info.kind0 = r.first;
              next_info.base0 = r.second;
            } else if (next_info.kind0 == r.first && next_info.base0 == r.second) {
              continue;
            } else if (next_info.kind1 == PtrKind::Invalid) {
              next_info.kind1 = r.first;
              next_info.base1 = r.second;
              if (root_less(next_info.kind1, next_info.base1, next_info.kind0, next_info.base0)) {
                std::swap(next_info.kind0, next_info.kind1);
                std::swap(next_info.base0, next_info.base1);
              }
            } else if (next_info.kind1 == r.first && next_info.base1 == r.second) {
              continue;
            } else {
              overflow = true;
              break;
            }
          }
          if (overflow) {
            poisoned.insert(dst_b);
            ptr_alloca_roots.erase(dst_b);
            changed = true;
            continue;
          }
          if (next_info.kind0 != PtrKind::Invalid &&
              (it == ptr_alloca_roots.end() ||
               cur_info.kind0 != next_info.kind0 || cur_info.base0 != next_info.base0 ||
               cur_info.kind1 != next_info.kind1 || cur_info.base1 != next_info.base1 ||
               cur_info.has_null != next_info.has_null)) {
            ptr_alloca_roots[dst_b] = next_info;
            changed = true;
          }
        }
      }
    }
  }

  /* 4. Pre-scan all memory ops to select optimal race-free backing element types and readonly masks. */
  std::vector<BufferBinding> wg_stats(wg_arrays.size());
  std::vector<BufferBinding> fn_stats(fn_arrays.size());
  std::vector<BufferBinding> lut_stats(const_lut_arrays.size());
  std::vector<std::pair<PtrKind, uint32_t>> roots;
  auto record_ptr_access = [&](const llvm::Value *ptr, llvm::Type *acc_ty, bool is_store,
                               bool is_atomic) {
    if (!ptr || !acc_ty) return;
    if (acc_ty->isPointerTy()) acc_ty = llvm::Type::getInt32Ty(mod.getContext());
    if (!collect_ptr_roots(ptr, roots)) {
      if (is_store) {
        /* Conservatively mark all used buffers writable if any store target is unresolvable. */
        for (uint32_t s = 0; s < kMaxBufferSlots; s++) {
          if (buffers[s].used) buffers[s].has_store = true;
        }
      }
      return;
    }
    for (const auto &rb : roots) {
      if (rb.first == PtrKind::Buffer && rb.second < kMaxBufferSlots) {
        record_access_type(buffers[rb.second], acc_ty, is_store, is_atomic);
      } else if (rb.first == PtrKind::Workgroup && rb.second < wg_stats.size()) {
        record_access_type(wg_stats[rb.second], acc_ty, is_store, is_atomic);
      } else if (rb.first == PtrKind::Function && rb.second < fn_stats.size()) {
        record_access_type(fn_stats[rb.second], acc_ty, is_store, is_atomic);
      } else if (rb.first == PtrKind::ConstLut && rb.second < lut_stats.size()) {
        record_access_type(lut_stats[rb.second], acc_ty, is_store, is_atomic);
      }
    }
  };
  llvm::Type *i8_ty = llvm::Type::getInt8Ty(mod.getContext());
  llvm::Type *i32_ty = llvm::Type::getInt32Ty(mod.getContext());
  for (llvm::BasicBlock &bb : fn) {
    for (llvm::Instruction &inst : bb) {
      if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        record_ptr_access(li->getPointerOperand(), li->getType(), false, li->isAtomic());
      } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        record_ptr_access(
            si->getPointerOperand(), si->getValueOperand()->getType(), true, si->isAtomic());
      } else if (auto *rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
        record_ptr_access(rmw->getPointerOperand(), rmw->getValOperand()->getType(), true, true);
      } else if (auto *cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
        record_ptr_access(cx->getPointerOperand(), cx->getCompareOperand()->getType(), true, true);
      } else if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        llvm::Function *callee = ci->getCalledFunction();
        if (!callee) continue;
        llvm::StringRef cname = callee->getName();
        if (cname.starts_with("llvm.memset.") && ci->arg_size() >= 3) {
          auto *len_c = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2));
          uint64_t nbytes = 0;
          bool byte_gran = !len_c || !try_get_u64(len_c, nbytes) || (nbytes & 3u) != 0 ||
                           !llvm::isa<llvm::ConstantInt>(ci->getArgOperand(1));
          record_ptr_access(ci->getArgOperand(0), byte_gran ? i8_ty : i32_ty, true, false);
        } else if ((cname.starts_with("llvm.memcpy.") || cname.starts_with("llvm.memmove.")) &&
                   ci->arg_size() >= 3) {
          auto *len_c = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2));
          uint64_t nbytes = 0;
          bool byte_gran = !len_c || !try_get_u64(len_c, nbytes) || (nbytes & 3u) != 0;
          llvm::Type *mty = byte_gran ? i8_ty : i32_ty;
          record_ptr_access(ci->getArgOperand(0), mty, true, false);
          record_ptr_access(ci->getArgOperand(1), mty, false, false);
        } else if (cname.starts_with("air.atomic.") && ci->arg_size() >= 1) {
          llvm::Type *aty = ci->getType();
          bool is_store = cname.contains(".store.");
          bool is_load = cname.contains(".load.");
          bool is_cmpxchg = cname.contains(".cmpxchg.");
          if (is_store && ci->arg_size() >= 2) {
            aty = ci->getArgOperand(1)->getType();
          } else if (is_cmpxchg && ci->arg_size() >= 3) {
            aty = ci->getArgOperand(2)->getType();
            record_ptr_access(ci->getArgOperand(1), aty, true, false);
          }
          record_ptr_access(ci->getArgOperand(0), aty, !is_load, true);
        } else if (cname.starts_with("air.simdgroup_matrix_8x8_load") && ci->arg_size() >= 2) {
          if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ci->getType())) {
            record_ptr_access(ci->getArgOperand(0), vt->getElementType(), false, false);
            if (vt->getElementType()->isHalfTy() && collect_ptr_roots(ci->getArgOperand(0), roots)) {
              for (const auto &rb : roots) {
                if (rb.first == PtrKind::Buffer && rb.second < kMaxBufferSlots) {
                  buffers[rb.second].has_f16_mat_access = true;
                } else if (rb.first == PtrKind::Workgroup && rb.second < wg_stats.size()) {
                  wg_stats[rb.second].has_f16_mat_access = true;
                }
              }
            }
          }
        } else if (cname.starts_with("air.simdgroup_matrix_8x8_store") && ci->arg_size() >= 3) {
          if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ci->getArgOperand(0)->getType())) {
            record_ptr_access(ci->getArgOperand(1), vt->getElementType(), true, false);
            if (vt->getElementType()->isHalfTy() && collect_ptr_roots(ci->getArgOperand(1), roots)) {
              for (const auto &rb : roots) {
                if (rb.first == PtrKind::Buffer && rb.second < kMaxBufferSlots) {
                  buffers[rb.second].has_f16_mat_access = true;
                } else if (rb.first == PtrKind::Workgroup && rb.second < wg_stats.size()) {
                  wg_stats[rb.second].has_f16_mat_access = true;
                }
              }
            }
          }
        }
      }
    }
  }

  auto pick_elem = [&](const BufferBinding &st, bool is_ssbo) -> ElemKind {
    if (!st.saw_access) return ElemKind::U32;
    if (st.has_atomic) return ElemKind::U32;
    if (st.all_half && spv.hw_caps.has_float16 && (!is_ssbo || spv.hw_caps.has_storage_16bit)) {
      return ElemKind::F16;
    }
    if (st.all_f32) return ElemKind::F32;
    if (st.min_store_bytes == 1 && spv.hw_caps.has_int8 &&
        (!is_ssbo || spv.hw_caps.has_storage_8bit)) {
      return ElemKind::U8;
    }
    if (st.min_store_bytes == 2 && spv.hw_caps.has_int16 &&
        (!is_ssbo || spv.hw_caps.has_storage_16bit)) {
      return ElemKind::U16;
    }
    if (st.has_f16_mat_access) {
      if (st.min_access_bytes == 1u && spv.hw_caps.has_int8 &&
          (!is_ssbo || spv.hw_caps.has_storage_8bit)) {
        return ElemKind::U8;
      }
      if (st.min_access_bytes >= 2u && spv.hw_caps.has_int16 &&
          (!is_ssbo || spv.hw_caps.has_storage_16bit)) {
        return ElemKind::U16;
      }
    }
    return ElemKind::U32;
  };

  for (uint32_t s = 0; s < kMaxBufferSlots; s++) {
    if (!buffers[s].used) continue;
    /* Infer NonWritable directly from post-inlining stores/atomics/mem-intrinsics. */
    buffers[s].readonly = !buffers[s].has_store;
    buffers[s].elem = pick_elem(buffers[s], true);
    buffers[s].var_id = spv.make_ssbo_var(s, buffers[s].elem, buffers[s].readonly,
                                          &buffers[s].ptr_elem_ty);
    if (!buffers[s].var_id) return false;
  }
  for (size_t i = 0; i < wg_arrays.size(); i++) {
    wg_arrays[i].elem = pick_elem(wg_stats[i], false);
    wg_arrays[i].has_atomic = wg_stats[i].has_atomic;
    wg_arrays[i].var_id = spv.make_mem_array_var(
        spv::StorageClassWorkgroup, wg_arrays[i].elem, wg_arrays[i].total_bytes,
        &wg_arrays[i].ptr_elem_ty);
    if (!wg_arrays[i].var_id) return false;
    if (wg_arrays[i].dyn_tg_slot >= 0) {
      char name_buf[32];
      std::snprintf(name_buf, sizeof(name_buf), "tg_dyn_slot_%d", wg_arrays[i].dyn_tg_slot);
      spv.emit_name(wg_arrays[i].var_id, name_buf);
    }
  }
  for (size_t i = 0; i < fn_arrays.size(); i++) {
    fn_arrays[i].elem = pick_elem(fn_stats[i], false);
    fn_arrays[i].var_id = spv.make_mem_array_var(
        spv::StorageClassFunction, fn_arrays[i].elem, fn_arrays[i].total_bytes,
        &fn_arrays[i].ptr_elem_ty);
    if (!fn_arrays[i].var_id) return false;
  }
  for (size_t i = 0; i < const_lut_arrays.size(); i++) {
    const_lut_arrays[i].elem = pick_elem(lut_stats[i], false);
    const_lut_arrays[i].var_id = spv.make_const_lut_var(
        const_lut_arrays[i].elem, const_lut_data[i], &const_lut_arrays[i].ptr_elem_ty);
    if (!const_lut_arrays[i].var_id) return false;
  }
  return true;
}

uint32_t Compiler::get_or_create_builtin_var(BuiltinKind bk) {
  size_t idx = static_cast<size_t>(bk);
  if (idx < 12u && builtin_vars[idx]) return builtin_vars[idx];
  uint32_t u32 = spv.get_int(32);
  uint32_t v3u = spv.get_vec(u32, 3);
  uint32_t id = 0;
  switch (bk) {
  case BuiltinKind::GlobalInvocationId:
    id = spv.make_builtin_var(spv::BuiltInGlobalInvocationId, v3u);
    break;
  case BuiltinKind::LocalInvocationId:
    id = spv.make_builtin_var(spv::BuiltInLocalInvocationId, v3u);
    break;
  case BuiltinKind::WorkgroupId:
    id = spv.make_builtin_var(spv::BuiltInWorkgroupId, v3u);
    break;
  case BuiltinKind::NumWorkgroups:
    id = spv.make_builtin_var(spv::BuiltInNumWorkgroups, v3u);
    break;
  case BuiltinKind::LocalInvocationIndex:
    id = spv.make_builtin_var(spv::BuiltInLocalInvocationIndex, u32);
    break;
  case BuiltinKind::SubgroupLocalInvocationId:
    if ((spv.hw_caps.subgroup_ops & AIR2SPV_SUBGROUP_BASIC) == 0) {
      spv.fail("shader requires subgroup basic capability unsupported by GPU");
      return 0;
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    id = spv.make_builtin_var(spv::BuiltInSubgroupLocalInvocationId, u32);
    break;
  case BuiltinKind::SubgroupSize:
    if ((spv.hw_caps.subgroup_ops & AIR2SPV_SUBGROUP_BASIC) == 0) {
      spv.fail("shader requires subgroup basic capability unsupported by GPU");
      return 0;
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    id = spv.make_builtin_var(spv::BuiltInSubgroupSize, u32);
    break;
  case BuiltinKind::SubgroupId:
    if ((spv.hw_caps.subgroup_ops & AIR2SPV_SUBGROUP_BASIC) == 0) {
      spv.fail("shader requires subgroup basic capability unsupported by GPU");
      return 0;
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    id = spv.make_builtin_var(spv::BuiltInSubgroupId, u32);
    break;
  case BuiltinKind::NumSubgroups:
    if ((spv.hw_caps.subgroup_ops & AIR2SPV_SUBGROUP_BASIC) == 0) {
      spv.fail("shader requires subgroup basic capability unsupported by GPU");
      return 0;
    }
    spv.caps.insert(spv::CapabilityGroupNonUniform);
    id = spv.make_builtin_var(spv::BuiltInNumSubgroups, u32);
    break;
  default: return 0;
  }
  if (idx < 12u) builtin_vars[idx] = id;
  return id;
}

uint32_t Compiler::load_builtin_for_arg(BuiltinKind bk, llvm::Type *arg_ty) {
  uint32_t u32 = spv.get_int(32);
  uint32_t v3u = spv.get_vec(u32, 3);
  uint32_t raw_id = 0;
  bool is_vec3 = false;

  switch (bk) {
  case BuiltinKind::GlobalInvocationId:
  case BuiltinKind::LocalInvocationId:
  case BuiltinKind::WorkgroupId:
  case BuiltinKind::NumWorkgroups: {
    uint32_t var = get_or_create_builtin_var(bk);
    if (!var) return 0;
    raw_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {v3u, raw_id, var});
    is_vec3 = true;
    break;
  }
  case BuiltinKind::WorkgroupSize:
    raw_id = spv.wg_size_v3;
    is_vec3 = true;
    break;
  case BuiltinKind::GridSize: {
    uint32_t nwg_var = get_or_create_builtin_var(BuiltinKind::NumWorkgroups);
    if (!nwg_var) return 0;
    uint32_t nwg = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {v3u, nwg, nwg_var});
    raw_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpIMul, {v3u, raw_id, nwg, spv.wg_size_v3});
    is_vec3 = true;
    break;
  }
  case BuiltinKind::LocalInvocationIndex: {
    uint32_t var = get_or_create_builtin_var(bk);
    if (!var) return 0;
    raw_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, raw_id, var});
    is_vec3 = false;
    break;
  }
  case BuiltinKind::SubgroupLocalInvocationId:
  case BuiltinKind::SubgroupSize:
  case BuiltinKind::SubgroupId:
  case BuiltinKind::NumSubgroups: {
    if (spv.hw_caps.subgroup_size == 16u) {
      /* Emulate Apple Silicon 32-lane SIMD groups on 16-lane Vulkan hardware (Mali/V3D). */
      if (bk == BuiltinKind::SubgroupSize) {
        raw_id = spv.get_const_u32(32u);
      } else if (bk == BuiltinKind::NumSubgroups) {
        uint32_t lx_ly = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, lx_ly, spv.spec_lx, spv.spec_ly});
        uint32_t total = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, total, lx_ly, spv.spec_lz});
        uint32_t plus31 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIAdd, {u32, plus31, total, spv.get_const_u32(31u)});
        raw_id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, raw_id, plus31, spv.get_const_u32(5u)});
      } else {
        uint32_t lvar = get_or_create_builtin_var(BuiltinKind::LocalInvocationIndex);
        if (!lvar) return 0;
        uint32_t lidx = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, lidx, lvar});
        raw_id = spv.alloc_id();
        if (bk == BuiltinKind::SubgroupLocalInvocationId) {
          spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, raw_id, lidx, spv.get_const_u32(31u)});
        } else {
          spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, raw_id, lidx, spv.get_const_u32(5u)});
        }
      }
      is_vec3 = false;
      break;
    }
    if (spv.hw_caps.subgroup_size > 32u) {
      /* Partition wide hardware subgroups (64/128 lanes) into isolated 32-lane virtual SIMD groups. */
      if (bk == BuiltinKind::SubgroupSize) {
        raw_id = spv.get_const_u32(32u);
      } else if (bk == BuiltinKind::NumSubgroups) {
        uint32_t lx_ly = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, lx_ly, spv.spec_lx, spv.spec_ly});
        uint32_t total = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, total, lx_ly, spv.spec_lz});
        uint32_t plus31 = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIAdd, {u32, plus31, total, spv.get_const_u32(31u)});
        raw_id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical, {u32, raw_id, plus31, spv.get_const_u32(5u)});
      } else if (bk == BuiltinKind::SubgroupLocalInvocationId) {
        uint32_t svar = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
        if (!svar) return 0;
        uint32_t hw_lane = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, svar});
        raw_id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpBitwiseAnd, {u32, raw_id, hw_lane, spv.get_const_u32(31u)});
      } else {
        /* SubgroupId: hw_sg * (runtime_hw_sg_size >> 5) + (hw_lane >> 5). Works dynamically for 32/64/128. */
        uint32_t sg_var = get_or_create_builtin_var(BuiltinKind::SubgroupId);
        uint32_t sz_var = get_or_create_builtin_var(BuiltinKind::SubgroupSize);
        uint32_t ln_var = get_or_create_builtin_var(BuiltinKind::SubgroupLocalInvocationId);
        if (!sg_var || !sz_var || !ln_var) return 0;
        uint32_t hw_sg = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, hw_sg, sg_var});
        uint32_t hw_sz = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, hw_sz, sz_var});
        uint32_t hw_lane = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpLoad, {u32, hw_lane, ln_var});
        uint32_t vgroups_per_hw = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical,
                    {u32, vgroups_per_hw, hw_sz, spv.get_const_u32(5u)});
        uint32_t sg_base = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIMul, {u32, sg_base, hw_sg, vgroups_per_hw});
        uint32_t sub_idx = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpShiftRightLogical,
                    {u32, sub_idx, hw_lane, spv.get_const_u32(5u)});
        raw_id = spv.alloc_id();
        spv.emit_op(cur_body, spv::OpIAdd, {u32, raw_id, sg_base, sub_idx});
      }
      is_vec3 = false;
      break;
    }
    uint32_t var = get_or_create_builtin_var(bk);
    if (!var) return 0;
    raw_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {u32, raw_id, var});
    is_vec3 = false;
    break;
  }
  default: return 0;
  }

  uint32_t sized_id = raw_id;
  uint32_t want_elems = 1;
  uint32_t want_bits = 32;
  if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(arg_ty)) {
    llvm::Type *et = vt->getElementType();
    if (!et->isIntegerTy() || et->isIntegerTy(1)) {
      spv.fail("unsupported builtin vector element type");
      return 0;
    }
    want_elems = vt->getNumElements();
    want_bits = et->getIntegerBitWidth();
  } else if (arg_ty->isIntegerTy() && !arg_ty->isIntegerTy(1)) {
    want_elems = 1;
    want_bits = arg_ty->getIntegerBitWidth();
  } else {
    spv.fail("unsupported builtin argument type");
    return 0;
  }

  if (is_vec3 && (want_elems < 1 || want_elems > 3)) {
    spv.fail("unsupported vec3 builtin lane count");
    return 0;
  }
  if (!is_vec3 && want_elems != 1) {
    spv.fail("scalar builtin cannot have vector type");
    return 0;
  }

  if (is_vec3 && want_elems == 1) {
    sized_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpCompositeExtract, {u32, sized_id, raw_id, 0u});
  } else if (is_vec3 && want_elems == 2) {
    uint32_t v2u = spv.get_vec(u32, 2);
    sized_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpVectorShuffle, {v2u, sized_id, raw_id, raw_id, 0u, 1u});
  }

  if (want_bits != 32) {
    uint32_t dst_ty = spv.map_llvm_type(arg_ty);
    if (!dst_ty) return 0;
    uint32_t conv = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpUConvert, {dst_ty, conv, sized_id});
    sized_id = conv;
  }
  return sized_id;
}

} // namespace air2spv_detail
