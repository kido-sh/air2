/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "air2spv.h"
#include "metallib.h"
#include "air2.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/DomTreeUpdater.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Scalar/StructurizeCFG.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/LoopSimplify.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>
#include <llvm/Transforms/Utils/Mem2Reg.h>
#if LLVM_VERSION_MAJOR < 22
#include <llvm/Transforms/Utils/UnifyFunctionExitNodes.h>
#endif

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static_assert(AIR2SPV_SUBGROUP_BASIC == AIR2_SUBGROUP_BASIC, "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_VOTE == AIR2_SUBGROUP_VOTE, "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_ARITHMETIC == AIR2_SUBGROUP_ARITHMETIC, "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_BALLOT == AIR2_SUBGROUP_BALLOT, "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_SHUFFLE == AIR2_SUBGROUP_SHUFFLE, "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_SHUFFLE_RELATIVE == AIR2_SUBGROUP_SHUFFLE_RELATIVE,
              "subgroup bit mismatch");
static_assert(AIR2SPV_SUBGROUP_CLUSTERED == AIR2_SUBGROUP_CLUSTERED, "subgroup bit mismatch");
static_assert(AIR2_TEX_BIND_BASE == 32u && AIR2_SAMP_BIND_BASE == 48u, "graphics bind base mismatch");
static_assert(AIR2_LOCAL_SIZE_ID_BASE > AIR2_MAX_FC_SPEC_ID, "LocalSizeId overlaps FC range");

constexpr uint32_t kSpvVersion16 = 0x00010600u;
constexpr uint32_t kLocalSizeIdBase = AIR2_LOCAL_SIZE_ID_BASE;
constexpr uint32_t kMaxFcSpecId = AIR2_MAX_FC_SPEC_ID;
constexpr uint32_t kPtrTagTg = AIR2_PTR_TAG_TG;
constexpr uint32_t kPtrTagFn = AIR2_PTR_TAG_FN;
constexpr uint32_t kPtrTagLut = AIR2_PTR_TAG_LUT;
constexpr uint32_t kPcBufSlots = 16u;
constexpr uint32_t kDefWgMemBytes = 32768u;
constexpr uint32_t kDefSubgroupSize = 32u;

constexpr uint32_t kSpvMaxWordArgs = 0xFFFFu;
constexpr uint32_t kSpvUndefLane = 0xFFFFFFFFu;
constexpr uint32_t kMaxBufferSlots = 31u;
constexpr size_t kMaxBlocks = 4096u;
constexpr size_t kMaxInsts = 65536u;
constexpr size_t kMaxSpirvWords = 2u * 1024u * 1024u;
constexpr uint32_t kMaxWorkgroupBytes = 65536u;
constexpr uint32_t kMaxAllocaBytes = 65536u;
constexpr uint32_t kMaxConstLutBytes = 65536u;
constexpr uint32_t kMaxConstLutTotalBytes = 131072u;
constexpr uint32_t kDefaultDynWgBytes = 16384u;
constexpr int kMaxInlineDepth = 16;
constexpr size_t kMaxStructMembers = 256u;
constexpr int kMaxPtrDepth = 64;
constexpr int kMaxScalarOpsPerMem = 256;
constexpr size_t kMaxSwitchCasesSingle = 256u;
constexpr size_t kMaxSwitchCasesTotal = 1024u;
constexpr size_t kMaxReachableHelpers = 256u;
constexpr uint64_t kMaxAggArrayElems = 4096u;
constexpr uint32_t kMaxLutElems = 16384u;
constexpr int kMaxTraceDepth = 256;
constexpr size_t kMaxTraceSteps = 4096u;
constexpr uint64_t kMaxMemsetBytes = 1024u;

constexpr uint32_t kByteSplatMul = 0x01010101u;
constexpr uint32_t kF32AbsMask = 0x7FFFFFFFu;
constexpr uint32_t kF32ExpMask = 0x7F800000u;
constexpr uint32_t kF32OneBits = 0x3F800000u;
constexpr uint32_t kF32NegOneBits = 0xBF800000u;
constexpr uint32_t kBf16RoundBias = 0x7FFFu;
constexpr uint32_t kBf16QnanBit = 0x0040u;
constexpr uint32_t kBf16SignBit = 0x8000u;
constexpr uint32_t kBf16OneBits = 0x3F80u;
constexpr uint32_t kBf16NegOneBits = 0xBF80u;
constexpr uint32_t kF16OneBits = 0x3C00u;
constexpr uint32_t kF16NegOneBits = 0xBC00u;

void set_err(char *err_buf, size_t err_cap, const std::string &msg) {
  if (err_buf && err_cap > 0) {
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
  }
}

bool try_get_u64(const llvm::ConstantInt *ci, uint64_t &out) {
  if (!ci || ci->getBitWidth() == 0 || ci->getBitWidth() > 64) return false;
  out = ci->getZExtValue();
  return true;
}

bool try_get_s64(const llvm::ConstantInt *ci, int64_t &out) {
  if (!ci || ci->getBitWidth() == 0 || ci->getBitWidth() > 64) return false;
  out = ci->getSExtValue();
  return true;
}

bool try_get_u32(const llvm::ConstantInt *ci, uint32_t &out) {
  uint64_t v = 0;
  if (!try_get_u64(ci, v) || v > UINT32_MAX) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool try_type_alloc_bytes(const llvm::DataLayout &dl, llvm::Type *ty, uint64_t &out) {
  if (!ty || !ty->isSized()) return false;
  if (auto *st = llvm::dyn_cast<llvm::StructType>(ty)) {
    if (st->isOpaque()) return false;
  }
  llvm::TypeSize ts = dl.getTypeAllocSize(ty);
  if (ts.isScalable()) return false;
  out = ts.getFixedValue();
  return true;
}

enum class ElemKind : uint8_t {
  U8,
  U16,
  F16,
  U32,
  F32,
};

uint32_t elem_size_bytes(ElemKind k) {
  switch (k) {
  case ElemKind::U8: return 1;
  case ElemKind::U16:
  case ElemKind::F16: return 2;
  case ElemKind::U32:
  case ElemKind::F32: return 4;
  }
  return 4;
}

enum class BuiltinKind : uint8_t {
  None,
  GlobalInvocationId,
  LocalInvocationId,
  WorkgroupId,
  WorkgroupSize,
  NumWorkgroups,
  GridSize,
  LocalInvocationIndex,
  SubgroupLocalInvocationId,
  SubgroupSize,
  SubgroupId,
  NumSubgroups,
};

enum class PtrKind : uint8_t {
  Invalid,
  Buffer,
  Workgroup,
  Function,
  FuncConst,
  MatAlloca,
  ConstLut,
};

struct PtrInfo {
  PtrKind kind = PtrKind::Invalid;
  uint32_t base_id = 0;       /* buffer slot (0..30), wg array index, alloca index, or fc spec_id */
  uint32_t byte_off_id = 0;   /* SPIR-V u32 SSA ID for byte offset from base */
  uint32_t idx_id = 0;        /* Optional deferred scaled element index (0 = none) */
  uint32_t idx_scale = 0;     /* Byte stride for idx_id */
  uint32_t sel_cond_id = 0;   /* Optional SPIR-V bool SSA ID for two-root pointer select */
  PtrKind alt_kind = PtrKind::Invalid;
  uint32_t alt_base_id = 0;
  uint32_t alt_byte_off_id = 0;

  bool is_dual() const { return sel_cond_id != 0; }
  PtrInfo primary_arm() const {
    return PtrInfo{kind, base_id, byte_off_id, idx_id, idx_scale, 0, PtrKind::Invalid, 0, 0};
  }
  PtrInfo alt_arm() const {
    return PtrInfo{alt_kind, alt_base_id, alt_byte_off_id, idx_id, idx_scale, 0, PtrKind::Invalid, 0, 0};
  }
};

struct KernelArgMeta {
  bool is_buffer = false;
  uint32_t slot = 0;
  uint32_t addr_space = 0;
  bool is_readonly = false;
  bool is_writable = false;
  BuiltinKind builtin = BuiltinKind::None;
};

struct BufferBinding {
  bool used = false;
  bool readonly = false;
  bool has_store = false;
  bool has_atomic = false;
  bool has_f16_mat_access = false;
  bool all_half = true;
  bool all_f32 = true;
  bool saw_access = false;
  uint32_t min_store_bytes = 4;
  uint32_t min_access_bytes = 4;
  ElemKind elem = ElemKind::U32;
  uint32_t var_id = 0;
  uint32_t ptr_elem_ty = 0;
};

struct MemArrayInfo {
  uint32_t var_id = 0;
  uint32_t ptr_elem_ty = 0;
  ElemKind elem = ElemKind::U32;
  uint32_t total_bytes = 0;
  spv::StorageClass storage = spv::StorageClassWorkgroup;
};

struct FuncConstInfo {
  uint32_t spec_id = 0;
  llvm::Type *type = nullptr;
  uint32_t spv_id = 0;
  bool is_air_bool = false;
};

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

struct SpvEmitter {
  uint32_t next_id = 1;
  std::set<spv::Capability> caps;
  std::set<std::string> extensions;
  std::vector<uint32_t> annotations;
  std::vector<uint32_t> types_consts_vars;
  std::vector<uint32_t> interface_vars;
  std::vector<uint32_t> entry_vars;

  uint32_t glsl_ext_id = 0;
  uint32_t main_fn_id = 0;
  uint32_t local_size_spec_id_base = kLocalSizeIdBase;
  bool uses_coop_matrix = false;
  bool uses_device_scope = false;
  uint32_t spec_lx = 0;
  uint32_t spec_ly = 0;
  uint32_t spec_lz = 0;
  uint32_t wg_size_v3 = 0;
  uint32_t pc_var_id = 0;
  uint32_t pc_ptr_u32_ty = 0;
  uint32_t sg32_f32_var = 0;
  uint32_t sg32_f32_ptr_ty = 0;
  uint32_t sg32_u32_var = 0;
  uint32_t sg32_u32_ptr_ty = 0;
  uint32_t sg32_shuf_f32_var = 0;
  uint32_t sg32_shuf_f32_ptr_ty = 0;
  uint32_t sg32_shuf_u32_var = 0;
  uint32_t sg32_shuf_u32_ptr_ty = 0;

  /* Type deduplication */
  uint32_t ty_void = 0;
  uint32_t ty_bool = 0;
  uint32_t ty_fn_void = 0;
  llvm::SmallDenseMap<uint32_t, uint32_t, 8> ty_int;
  llvm::SmallDenseMap<uint32_t, uint32_t, 4> ty_float;
  llvm::SmallDenseMap<std::pair<uint32_t, uint32_t>, uint32_t, 16> ty_vec;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, uint32_t> ty_coop_mat;
  llvm::SmallDenseMap<std::pair<uint32_t, uint32_t>, uint32_t, 32> ty_ptr; /* (storage, pointee) */
  llvm::SmallDenseMap<std::pair<uint32_t, uint32_t>, uint32_t, 16> ty_arr; /* (elem_ty, count) */
  llvm::SmallDenseMap<uint32_t, uint32_t, 8> ty_rt_arr;
  std::map<std::vector<uint32_t>, uint32_t> ty_struct;
  llvm::DenseMap<std::pair<uint32_t, uint64_t>, uint32_t> const_int;
  llvm::DenseMap<std::pair<uint32_t, uint64_t>, uint32_t> const_fp;
  uint32_t const_true = 0;
  uint32_t const_false = 0;
  std::map<std::pair<uint32_t, std::vector<uint32_t>>, uint32_t> const_comp;
  llvm::SmallDenseMap<uint32_t, uint32_t, 16> undef_map;
  llvm::SmallDenseMap<uint32_t, uint32_t, 16> null_map;
  llvm::DenseMap<const llvm::Type *, uint32_t> ty_memo;
  llvm::DenseMap<const llvm::Constant *, uint32_t> const_memo;
  size_t total_emitted_words = 0;

  air2spv_caps_t hw_caps{};
  std::string error;

  bool fail(const std::string &msg) {
    if (error.empty()) error = msg;
    return false;
  }

  uint32_t alloc_id() { return next_id++; }

  bool check_op_budget(const std::vector<uint32_t> &out, size_t nargs) {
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

  void emit_op(std::vector<uint32_t> &out, spv::Op op, std::initializer_list<uint32_t> args) {
    if (!check_op_budget(out, args.size())) return;
    uint32_t wc = static_cast<uint32_t>(1u + args.size());
    out.push_back((wc << 16) | static_cast<uint32_t>(op));
    for (uint32_t a : args) out.push_back(a);
  }

  void emit_op_vec(std::vector<uint32_t> &out, spv::Op op, const std::vector<uint32_t> &args) {
    if (!check_op_budget(out, args.size())) return;
    uint32_t wc = static_cast<uint32_t>(1u + args.size());
    out.push_back((wc << 16) | static_cast<uint32_t>(op));
    out.insert(out.end(), args.begin(), args.end());
  }

  static void append_string(std::vector<uint32_t> &out, const char *s) {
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

  void decorate(uint32_t target, spv::Decoration dec, std::initializer_list<uint32_t> lits = {}) {
    size_t nargs = 2u + lits.size();
    if (!check_op_budget(annotations, nargs)) return;
    annotations.push_back((static_cast<uint32_t>(1u + nargs) << 16) |
                          static_cast<uint32_t>(spv::OpDecorate));
    annotations.push_back(target);
    annotations.push_back(static_cast<uint32_t>(dec));
    for (uint32_t x : lits) annotations.push_back(x);
  }

  void member_decorate(uint32_t struct_ty,
                       uint32_t member,
                       spv::Decoration dec,
                       std::initializer_list<uint32_t> lits = {}) {
    size_t nargs = 3u + lits.size();
    if (!check_op_budget(annotations, nargs)) return;
    annotations.push_back((static_cast<uint32_t>(1u + nargs) << 16) |
                          static_cast<uint32_t>(spv::OpMemberDecorate));
    annotations.push_back(struct_ty);
    annotations.push_back(member);
    annotations.push_back(static_cast<uint32_t>(dec));
    for (uint32_t x : lits) annotations.push_back(x);
  }

  uint32_t get_void() {
    if (!ty_void) {
      ty_void = alloc_id();
      emit_op(types_consts_vars, spv::OpTypeVoid, {ty_void});
    }
    return ty_void;
  }

  uint32_t get_bool() {
    if (!ty_bool) {
      ty_bool = alloc_id();
      emit_op(types_consts_vars, spv::OpTypeBool, {ty_bool});
    }
    return ty_bool;
  }

  uint32_t get_fn_void() {
    if (!ty_fn_void) {
      uint32_t v = get_void();
      ty_fn_void = alloc_id();
      emit_op(types_consts_vars, spv::OpTypeFunction, {ty_fn_void, v});
    }
    return ty_fn_void;
  }

  uint32_t get_int(uint32_t bits) {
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

  uint32_t get_float(uint32_t bits) {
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

  uint32_t get_vec(uint32_t elem_ty, uint32_t count) {
    if (!elem_ty) return 0;
    auto key = std::make_pair(elem_ty, count);
    auto it = ty_vec.find(key);
    if (it != ty_vec.end()) return it->second;
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpTypeVector, {id, elem_ty, count});
    ty_vec[key] = id;
    return id;
  }

  uint32_t get_coop_matrix_type(uint32_t elem_bits, uint32_t use) {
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

  uint32_t get_ptr(spv::StorageClass sc, uint32_t pointee) {
    if (!pointee) return 0;
    auto key = std::make_pair(static_cast<uint32_t>(sc), pointee);
    auto it = ty_ptr.find(key);
    if (it != ty_ptr.end()) return it->second;
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpTypePointer, {id, static_cast<uint32_t>(sc), pointee});
    ty_ptr[key] = id;
    return id;
  }

  uint32_t get_const_u32(uint32_t v) { return get_const_int(32, v); }

  uint32_t get_const_int(uint32_t bits, uint64_t val) {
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

  uint32_t get_const_bool(bool v) {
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

  uint32_t get_const_fp_bits(uint32_t bits, uint64_t raw_bits) {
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

  uint32_t get_const_f32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return get_const_fp_bits(32, u);
  }

  uint32_t get_array(uint32_t elem_ty, uint32_t count) {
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

  uint32_t get_runtime_array(uint32_t elem_ty, uint32_t stride) {
    if (!elem_ty) return 0;
    auto it = ty_rt_arr.find(elem_ty);
    if (it != ty_rt_arr.end()) return it->second;
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpTypeRuntimeArray, {id, elem_ty});
    decorate(id, spv::DecorationArrayStride, {stride});
    ty_rt_arr[elem_ty] = id;
    return id;
  }

  uint32_t get_elem_spv_type(ElemKind k) {
    switch (k) {
    case ElemKind::U8: return get_int(8);
    case ElemKind::U16: return get_int(16);
    case ElemKind::F16: return get_float(16);
    case ElemKind::U32: return get_int(32);
    case ElemKind::F32: return get_float(32);
    }
    return get_int(32);
  }

  uint32_t get_undef(uint32_t ty) {
    if (!ty) return 0;
    auto it = undef_map.find(ty);
    if (it != undef_map.end()) return it->second;
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpUndef, {ty, id});
    undef_map[ty] = id;
    return id;
  }

  uint32_t get_null(uint32_t ty) {
    if (!ty) return 0;
    auto it = null_map.find(ty);
    if (it != null_map.end()) return it->second;
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpConstantNull, {ty, id});
    null_map[ty] = id;
    return id;
  }

  uint32_t map_llvm_type(llvm::Type *ty, int depth = 0) {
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

  uint32_t emit_constant(llvm::Constant *c, int depth = 0) {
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

  uint32_t make_builtin_var(spv::BuiltIn bi, uint32_t val_ty) {
    uint32_t ptr_ty = get_ptr(spv::StorageClassInput, val_ty);
    uint32_t id = alloc_id();
    emit_op(types_consts_vars, spv::OpVariable,
            {ptr_ty, id, static_cast<uint32_t>(spv::StorageClassInput)});
    decorate(id, spv::DecorationBuiltIn, {static_cast<uint32_t>(bi)});
    interface_vars.push_back(id);
    return id;
  }

  uint32_t make_ssbo_var(uint32_t slot, ElemKind elem, bool readonly, uint32_t *out_ptr_elem_ty) {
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

  uint32_t make_mem_array_var(spv::StorageClass sc,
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

  uint32_t make_const_lut_var(ElemKind elem,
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

  uint32_t get_ptr_pc_var() {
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

  uint32_t get_sg32_scratch_u32(uint32_t &wg_bytes_used, uint32_t max_wg, uint32_t *out_elem_ptr_ty) {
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

  uint32_t get_sg32_shuf_scratch(bool is_fp, uint32_t &wg_bytes_used, uint32_t max_wg,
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
};

struct MergeInfo {
  bool is_loop = false;
  llvm::BasicBlock *merge_bb = nullptr;
  llvm::BasicBlock *continue_bb = nullptr;
};

struct Compiler {
  llvm::Module &mod;
  llvm::Function &fn;
  const llvm::DataLayout &dl;
  SpvEmitter spv;

  std::vector<KernelArgMeta> arg_meta;
  BufferBinding buffers[kMaxBufferSlots];
  std::vector<MemArrayInfo> wg_arrays;
  std::vector<MemArrayInfo> fn_arrays;
  std::vector<MemArrayInfo> const_lut_arrays;
  std::vector<std::vector<uint8_t>> const_lut_data;
  struct PtrAllocaInfo {
    PtrKind kind0 = PtrKind::Invalid;
    uint32_t base0 = 0;
    PtrKind kind1 = PtrKind::Invalid;
    uint32_t base1 = 0;
    bool has_null = false;
    bool is_dual() const { return kind1 != PtrKind::Invalid; }
  };
  static bool root_less(PtrKind k0, uint32_t b0, PtrKind k1, uint32_t b1) {
    return std::make_pair(static_cast<uint8_t>(k0), b0) <
           std::make_pair(static_cast<uint8_t>(k1), b1);
  }
  llvm::SmallDenseMap<const llvm::GlobalVariable *, uint32_t, 8> wg_gv_map;
  llvm::SmallDenseMap<const llvm::GlobalVariable *, uint32_t, 8> const_lut_gv_map;
  llvm::SmallDenseMap<const llvm::Argument *, uint32_t, 8> wg_arg_map;
  llvm::SmallDenseMap<const llvm::AllocaInst *, uint32_t, 8> alloca_map;
  llvm::SmallDenseMap<uint32_t, PtrAllocaInfo, 8> ptr_alloca_roots;
  llvm::SmallDenseMap<const llvm::GlobalVariable *, FuncConstInfo, 16> fc_map;
  llvm::SmallDenseMap<const llvm::Value *, uint32_t, 16> air_bool_fc_vals;
  uint32_t builtin_vars[12] = {0};

  llvm::DenseMap<const llvm::BasicBlock *, uint32_t> bb_label;
  llvm::DenseMap<const llvm::BasicBlock *, uint32_t> bb_exit_label;
  llvm::DenseMap<const llvm::BasicBlock *, MergeInfo> merges;
  llvm::SmallPtrSet<const llvm::BasicBlock *, 16> continue_latches;
  const llvm::BasicBlock *cur_bb = nullptr;
  uint32_t cur_exit_label = 0;

  llvm::DenseMap<const llvm::Value *, uint32_t> val_map;
  llvm::DenseMap<const llvm::Value *, PtrInfo> ptr_map;
  llvm::DenseMap<const llvm::Value *, uint32_t> ptr_null_map;
  llvm::SmallDenseMap<const llvm::PHINode *, uint32_t, 32> phi_ids;
  llvm::SmallDenseMap<const llvm::PHINode *, PtrInfo, 16> ptr_phi_info;
  llvm::SmallDenseMap<const llvm::PHINode *, uint32_t, 16> ptr_phi_null_ids;
  llvm::SmallPtrSet<const llvm::PHINode *, 16> narrowed_i64_phis;
  llvm::SmallPtrSet<const llvm::Value *, 32> narrowed_i64_set;
  llvm::DenseMap<const llvm::Value *, uint32_t> narrowed_i64_vals;

  enum class TraceState : uint8_t { Visiting, Failed, Resolved };
  enum class TraceRes : uint8_t { Failed, Cycle, Resolved };
  struct TraceEntry {
    TraceState state = TraceState::Visiting;
    PtrKind kind = PtrKind::Invalid;
    uint32_t base = 0;
  };
  using TraceCache = llvm::DenseMap<const llvm::Value *, TraceEntry>;

  std::vector<uint32_t> cur_body;
  uint32_t buf_sub_off_ids[kPcBufSlots] = {0};
  uint32_t wg_bytes_used = 0;
  uint32_t alloca_bytes_used = 0;
  uint32_t const_lut_bytes_used = 0;

  struct MatAllocaInfo {
    const llvm::AllocaInst *ai = nullptr;
    llvm::Type *leaf_vec_ty = nullptr;
    uint32_t elem_bits = 0;   /* 16 (half) or 32 (float) */
    uint32_t total_tiles = 0; /* >= 1 */
    uint32_t tile_bytes = 0;  /* 128 (<64 x half>) or 256 (<64 x float>) or 4/8 (<2 x T>) */
    uint32_t tile_shift = 0;  /* log2(tile_bytes) */
    bool is_coop = false;
    uint32_t coop_use = 0;
    uint32_t var_id = 0;
    uint32_t ptr_tile_ty = 0;
    uint32_t tile_spv_ty = 0;
  };
  std::vector<MatAllocaInfo> mat_allocas;
  llvm::SmallDenseMap<const llvm::AllocaInst *, uint32_t, 8> mat_alloca_map;
  llvm::SmallDenseMap<const llvm::Value *, std::vector<uint32_t>, 8> wide_vec_chunks;
  llvm::SmallPtrSet<const llvm::Instruction *, 16> skipped_m4_mat_vec2_insts;

  struct CoopMatInfo {
    uint32_t elem_bits = 0; /* 16 (half) or 32 (float) */
    uint32_t use = 0;       /* spv::CooperativeMatrixUse* */
  };
  llvm::SmallDenseMap<const llvm::Value *, CoopMatInfo, 16> coop_mat_vals;

  Compiler(llvm::Module &m, llvm::Function &f, const air2spv_caps_t &c)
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

  static BuiltinKind parse_builtin_tag(llvm::StringRef s) {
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

  bool parse_air_metadata(llvm::MDNode *kernel_md) {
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
              } else if (key == "air.read") {
                am.is_readonly = true;
              } else if (key == "air.read_write" || key == "air.write") {
                am.is_writable = true;
              }
            }
            if (am.addr_space == 0 && fn.getArg(aidx)->getType()->isPointerTy()) {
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

  static bool is_wide_bulk_vec_type(llvm::Type *ty) {
    auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
    if (!vt) return false;
    uint32_t n = vt->getNumElements();
    if (n <= 4u || n > 16u || (n % 4u) != 0u) return false;
    llvm::Type *et = vt->getElementType();
    return et->isHalfTy() || et->isFloatTy() || et->isBFloatTy() ||
           et->isIntegerTy(8) || et->isIntegerTy(16) || et->isIntegerTy(32);
  }

  static bool match_aligned_inttoptr(const llvm::Value *v,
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
  TraceRes trace_ptr_root_impl(const llvm::Value *v,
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

  bool trace_ptr_root(const llvm::Value *v,
                      PtrKind &out_kind,
                      uint32_t &out_base,
                      TraceCache &cache) const {
    size_t steps = 0;
    bool saw_cycle = false;
    return trace_ptr_root_impl(v, out_kind, out_base, cache, 0, steps, saw_cycle) == TraceRes::Resolved;
  }

  /* Collect all memory roots reachable from a pointer expression, including two-root selects/allocas. */
  bool collect_ptr_roots(const llvm::Value *v,
                         std::vector<std::pair<PtrKind, uint32_t>> &out,
                         const llvm::SmallDenseSet<uint32_t, 8> *poisoned_ptr_allocas = nullptr,
                         bool *out_saw_null = nullptr) const {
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

  void record_access_type_impl(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic,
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

  static void record_scalar_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store,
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

  void record_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic) {
    if (!ty) return;
    if (!ty->isAggregateType()) {
      record_scalar_access_type(bb, ty, is_store, is_atomic);
      return;
    }
    llvm::SmallPtrSet<const llvm::Type *, 8> seen;
    record_access_type_impl(bb, ty, is_store, is_atomic, seen, 0);
  }

  bool setup_memory_objects() {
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
    std::vector<llvm::Argument *> dyn_wg_args;
    for (unsigned i = 0; i < fn.arg_size(); i++) {
      const KernelArgMeta &am = arg_meta[i];
      if (!am.is_buffer) continue;
      if (am.addr_space == 1 || am.addr_space == 2) {
        if (am.slot >= kMaxBufferSlots) return spv.fail("buffer binding slot >= 31");
        if (buffers[am.slot].used) return spv.fail("duplicate buffer binding slot");
        buffers[am.slot].used = true;
        buffers[am.slot].readonly = (am.is_readonly && !am.is_writable) ||
                                    fn.getArg(i)->onlyReadsMemory();
      } else if (am.addr_space == 3) {
        dyn_wg_args.push_back(fn.getArg(i));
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
      for (llvm::Argument *arg : dyn_wg_args) {
        if (sz > max_wg - wg_bytes_used) return spv.fail("threadgroup memory exceeds device limit");
        uint32_t idx = static_cast<uint32_t>(wg_arrays.size());
        MemArrayInfo info;
        info.total_bytes = sz;
        info.storage = spv::StorageClassWorkgroup;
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
          record_ptr_access(li->getPointerOperand(), li->getType(), false, false);
        } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          record_ptr_access(si->getPointerOperand(), si->getValueOperand()->getType(), true, false);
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
      wg_arrays[i].var_id = spv.make_mem_array_var(
          spv::StorageClassWorkgroup, wg_arrays[i].elem, wg_arrays[i].total_bytes,
          &wg_arrays[i].ptr_elem_ty);
      if (!wg_arrays[i].var_id) return false;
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

  uint32_t get_or_create_builtin_var(BuiltinKind bk) {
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

  uint32_t load_builtin_for_arg(BuiltinKind bk, llvm::Type *arg_ty) {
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

  static bool is_zero_ext_u32(const llvm::Value *v) {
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

  static llvm::Value *match_sext32_in_i64(const llvm::Instruction *inst) {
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

  static bool match_magic_div_lshr(const llvm::Instruction *inst,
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

  /* Precompute the globally consistent greatest fixed point of i64 index-only instructions
     so narrowed i64 values never leak a u32 SSA ID into an un-narrowed i64 instruction. */
  void compute_narrowed_i64_set(const std::vector<llvm::BasicBlock *> &order) {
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
          if (!gv || !fc_map.count(gv)) {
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

  bool is_i64_index_only(const llvm::Value *v) const {
    return narrowed_i64_set.count(v) != 0;
  }

  /* Materialize a single i64 index-only instruction in-place as u32 (O(1), dominance-safe). */
  uint32_t emit_buf_pc_base_off(uint32_t slot) {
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

  bool emit_ptr_to_u32_pair(llvm::Value *src_v, uint32_t &off32, uint32_t &hi32) {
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

  uint32_t materialize_narrowed_i64(llvm::Instruction *inst) {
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
  uint32_t get_index_u32(llvm::Value *v) {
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

  uint32_t emit_u32_add(uint32_t a, uint32_t b) {
    uint32_t z = spv.get_const_u32(0);
    if (a == z) return b;
    if (b == z) return a;
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpIAdd, {spv.get_int(32), r, a, b});
    return r;
  }

  uint32_t emit_u32_mul_const(uint32_t a, uint32_t c) {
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

  uint32_t emit_u32_shr_const(uint32_t a, uint32_t shift) {
    if (shift == 0) return a;
    if (a == spv.get_const_u32(0)) return a;
    uint32_t r = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpShiftRightLogical,
                {spv.get_int(32), r, a, spv.get_const_u32(shift)});
    return r;
  }

  uint32_t materialize_byte_off(const PtrInfo &p) {
    if (p.idx_id == 0 || p.idx_scale == 0) return p.byte_off_id;
    return emit_u32_add(p.byte_off_id, emit_u32_mul_const(p.idx_id, p.idx_scale));
  }

  uint32_t materialize_elem_idx(const PtrInfo &p, uint32_t shift) {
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

  PtrInfo resolve_ptr(llvm::Value *v, int depth = 0) {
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

  uint32_t get_ptr_is_null(llvm::Value *v, int depth = 0) {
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

  uint32_t emit_pc_load(uint32_t field, uint32_t slot) {
    uint32_t pc_var = spv.get_ptr_pc_var();
    uint32_t ptr_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpAccessChain,
                {spv.pc_ptr_u32_ty, ptr_id, pc_var, spv.get_const_u32(field),
                 spv.get_const_u32(slot)});
    uint32_t val_id = spv.alloc_id();
    spv.emit_op(cur_body, spv::OpLoad, {spv.get_int(32), val_id, ptr_id});
    return val_id;
  }

  bool get_backing_info(const PtrInfo &ptr, uint32_t &var_id, uint32_t &ptr_elem_ty, ElemKind &elem,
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

  uint32_t emit_elem_ptr(const PtrInfo &ptr, uint32_t elem_idx_id) {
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

  uint32_t emit_raw_elem_load(const PtrInfo &ptr, uint32_t elem_idx_id) {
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

  bool emit_raw_elem_store(const PtrInfo &ptr, uint32_t elem_idx_id, uint32_t val_id) {
    uint32_t ep = emit_elem_ptr(ptr, elem_idx_id);
    if (!ep) return false;
    spv.emit_op(cur_body, spv::OpStore, {ep, val_id});
    return spv.error.empty();
  }

  uint32_t emit_load_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty) {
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

  uint32_t emit_mem_load_ptr(const PtrInfo &base, llvm::Type *ty) {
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

  bool emit_mem_store_ptr(const PtrInfo &base, llvm::Type *ty, uint32_t val_id) {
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

  uint32_t emit_mem_load(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty,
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

  bool emit_store_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id) {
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

  bool emit_mem_store(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id,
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

  uint32_t splat_const_int(uint32_t bits, uint64_t val, uint32_t lanes) {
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

  uint32_t emit_bf16_to_f32(uint32_t src_id, llvm::Type *bf_ty) {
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

  uint32_t emit_f32_to_bf16(uint32_t src_id, llvm::Type *f32_llvm_ty) {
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

  PtrInfo shift_ptr_bytes(const PtrInfo &p, uint32_t delta_bytes) {
    uint32_t p_off = materialize_byte_off(p.primary_arm());
    if (delta_bytes != 0) p_off = emit_u32_add(p_off, spv.get_const_u32(delta_bytes));
    if (!p.is_dual()) {
      return PtrInfo{p.kind, p.base_id, p_off, 0, 0};
    }
    uint32_t a_off = materialize_byte_off(p.alt_arm());
    if (delta_bytes != 0) a_off = emit_u32_add(a_off, spv.get_const_u32(delta_bytes));
    return PtrInfo{p.kind, p.base_id, p_off, 0, 0, p.sel_cond_id, p.alt_kind, p.alt_base_id, a_off};
  }

  bool is_ptr_readonly(const PtrInfo &p) const {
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

  uint32_t get_val(llvm::Value *v) {
    if (auto it = val_map.find(v); it != val_map.end()) return it->second;
    if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) return spv.emit_constant(c);
    spv.fail("reference to undefined SSA value in AIR");
    return 0;
  }

  uint32_t emit_glsl_ext(uint32_t res_ty, uint32_t ext_op, std::initializer_list<uint32_t> ops) {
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

  static bool is_metal4_mat_vec_type(const llvm::Type *ty) {
    auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
    if (!vt || vt->getNumElements() != 64u) return false;
    llvm::Type *et = vt->getElementType();
    return et->isHalfTy() || et->isFloatTy();
  }

  static uint32_t get_simdgroup_mat_elem_bits(llvm::Type *ty) {
    auto *vt = llvm::dyn_cast_or_null<llvm::FixedVectorType>(ty);
    if (!vt || (vt->getNumElements() != 2u && vt->getNumElements() != 64u)) return 0u;
    llvm::Type *et = vt->getElementType();
    if (et->isHalfTy()) return 16u;
    if (et->isFloatTy()) return 32u;
    return 0u;
  }

  uint32_t get_mat_fallback_vec_type(uint32_t elem_bits) {
    uint32_t fty = spv.get_float(elem_bits);
    return fty ? spv.get_vec(fty, 2u) : 0u;
  }

  uint32_t get_mat_operand_val(llvm::Value *v, uint32_t expected_spv_ty) {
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

  bool can_use_coop_matrix_for_role(uint32_t elem_bits, uint32_t use) const {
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

  bool is_mma_coop_eligible(uint32_t a_bits, uint32_t b_bits, uint32_t c_bits, uint32_t d_bits) const {
    if (a_bits == 16u && b_bits == 16u && (c_bits == 16u || c_bits == 32u) && d_bits == c_bits) {
      return spv.hw_caps.has_coop_matrix_fp16_8x8 && spv.hw_caps.has_float16 &&
             spv.hw_caps.has_storage_16bit;
    }
    if (a_bits == 32u && b_bits == 32u && c_bits == 32u && d_bits == 32u) {
      return spv.hw_caps.has_coop_matrix_fp32_8x8;
    }
    return false;
  }

  struct Vec2IntLanes {
    bool static_decomposed = false;
    llvm::Value *v0 = nullptr;
    llvm::Value *v1 = nullptr;
    bool has_c0 = false;
    bool has_c1 = false;
    int64_t c0 = 0;
    int64_t c1 = 0;
  };

  static Vec2IntLanes extract_vec2_int_lanes(llvm::Value *v, int depth = 0) {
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

  struct ParsedMatMemArgs {
    bool is_metal4 = false;
    llvm::Value *ptr_v = nullptr;
    /* Metal 3 fields */
    llvm::Value *stride_v = nullptr;
    llvm::Value *origin_v = nullptr;
    llvm::Value *transpose_v = nullptr;
    /* Metal 4 fields: (ptr, <2 x i64> extents, <2 x i64> strides, <2 x i64> origin) */
    llvm::Value *strides_vec_v = nullptr;
    Vec2IntLanes strides_lanes;
    bool has_const_layout = false;
    bool const_transpose = false;
  };

  static bool parse_mat_mem_args(llvm::CallInst *ci, bool is_store, ParsedMatMemArgs &out) {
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

  bool is_coop_mem_ptr_compatible(llvm::Value *ptr_v, uint32_t elem_bits) {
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

  void analyze_coop_matrix(const std::vector<llvm::BasicBlock *> &order) {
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

  bool materialize_mat_allocas() {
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

  bool emit_vec2_u32_lanes(llvm::Value *vec_v, const Vec2IntLanes &lanes,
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

  uint32_t emit_coop_elem_ptr_single(const PtrInfo &p,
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

  uint32_t emit_sg32_lane_id() {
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

  uint32_t emit_mat_fallback_shuffle(uint32_t val_id, llvm::Type *elem_ty, uint32_t lane_id) {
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

  bool emit_simdgroup_matrix_call(llvm::CallInst *ci, llvm::StringRef name) {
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

  bool emit_call(llvm::CallInst *ci) {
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

  bool emit_inst(llvm::Instruction &inst) {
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
  bool canonicalize_cfg_for_spirv(llvm::DominatorTree *ext_dt = nullptr,
                                  llvm::LoopInfo *ext_li = nullptr) {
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
  void compute_rpo(std::vector<llvm::BasicBlock *> &order) {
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

  bool compile(air2spv_result_t *out,
               llvm::DominatorTree *ext_dt = nullptr,
               llvm::LoopInfo *ext_li = nullptr) {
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
    return true;
  }
};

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
