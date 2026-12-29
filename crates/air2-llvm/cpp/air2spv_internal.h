/*
 * Copyright (c) 2026 The air2 authors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "air2spv.h"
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


#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace air2spv_detail {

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
constexpr size_t kMaxBitcodeBytes = 16u * 1024u * 1024u;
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

inline void set_err(char *err_buf, size_t err_cap, const std::string &msg) {
  if (err_buf && err_cap > 0) {
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
  }
}

inline bool try_get_u64(const llvm::ConstantInt *ci, uint64_t &out) {
  if (!ci || ci->getBitWidth() == 0 || ci->getBitWidth() > 64) return false;
  out = ci->getZExtValue();
  return true;
}

inline bool try_get_s64(const llvm::ConstantInt *ci, int64_t &out) {
  if (!ci || ci->getBitWidth() == 0 || ci->getBitWidth() > 64) return false;
  out = ci->getSExtValue();
  return true;
}

inline bool try_get_u32(const llvm::ConstantInt *ci, uint32_t &out) {
  uint64_t v = 0;
  if (!try_get_u64(ci, v) || v > UINT32_MAX) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

inline bool try_type_alloc_bytes(const llvm::DataLayout &dl, llvm::Type *ty, uint64_t &out) {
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

inline uint32_t elem_size_bytes(ElemKind k) {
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
  int32_t dyn_tg_slot = -1;
  bool has_atomic = false;
};

struct FuncConstInfo {
  uint32_t spec_id = 0;
  llvm::Type *type = nullptr;
  uint32_t spv_id = 0;
  bool is_air_bool = false;
};


bool is_gv_used_in_fn(const llvm::GlobalVariable &gv, const llvm::Function &fn);
bool serialize_const_to_bytes(const llvm::DataLayout &dl,
                              const llvm::Constant *c,
                              std::vector<uint8_t> &buf,
                              size_t offset,
                              int depth);

struct SpvEmitter {
  uint32_t next_id = 1;
  std::set<spv::Capability> caps;
  std::set<std::string> extensions;
  std::vector<uint32_t> debug_names;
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


  bool fail(const std::string &msg);
  uint32_t alloc_id();
  bool check_op_budget(const std::vector<uint32_t> &out, size_t nargs);
  void emit_op(std::vector<uint32_t> &out, spv::Op op, std::initializer_list<uint32_t> args);
  void emit_op_vec(std::vector<uint32_t> &out, spv::Op op, const std::vector<uint32_t> &args);
  static void append_string(std::vector<uint32_t> &out, const char *s);
  void emit_name(uint32_t target, const char *name);
  void decorate(uint32_t target, spv::Decoration dec, std::initializer_list<uint32_t> lits = {});
  void member_decorate(uint32_t struct_ty,
                       uint32_t member,
                       spv::Decoration dec,
                       std::initializer_list<uint32_t> lits = {});
  uint32_t get_void();
  uint32_t get_bool();
  uint32_t get_fn_void();
  uint32_t get_int(uint32_t bits);
  uint32_t get_float(uint32_t bits);
  uint32_t get_vec(uint32_t elem_ty, uint32_t count);
  uint32_t get_coop_matrix_type(uint32_t elem_bits, uint32_t use);
  uint32_t get_ptr(spv::StorageClass sc, uint32_t pointee);
  uint32_t get_const_u32(uint32_t v);
  uint32_t get_const_int(uint32_t bits, uint64_t val);
  uint32_t get_const_bool(bool v);
  uint32_t get_const_fp_bits(uint32_t bits, uint64_t raw_bits);
  uint32_t get_const_f32(float f);
  uint32_t get_array(uint32_t elem_ty, uint32_t count);
  uint32_t get_runtime_array(uint32_t elem_ty, uint32_t stride);
  uint32_t get_elem_spv_type(ElemKind k);
  uint32_t get_undef(uint32_t ty);
  uint32_t get_null(uint32_t ty);
  uint32_t map_llvm_type(llvm::Type *ty, int depth = 0);
  uint32_t emit_constant(llvm::Constant *c, int depth = 0);
  uint32_t make_builtin_var(spv::BuiltIn bi, uint32_t val_ty);
  uint32_t make_ssbo_var(uint32_t slot, ElemKind elem, bool readonly, uint32_t *out_ptr_elem_ty);
  uint32_t make_mem_array_var(spv::StorageClass sc,
                              ElemKind elem,
                              uint32_t total_bytes,
                              uint32_t *out_ptr_elem_ty);
  uint32_t make_const_lut_var(ElemKind elem,
                              const std::vector<uint8_t> &bytes,
                              uint32_t *out_ptr_elem_ty);
  uint32_t get_ptr_pc_var();
  uint32_t get_sg32_scratch_u32(uint32_t &wg_bytes_used, uint32_t max_wg, uint32_t *out_elem_ptr_ty);
  uint32_t get_sg32_shuf_scratch(bool is_fp, uint32_t &wg_bytes_used, uint32_t max_wg,
                                 uint32_t *out_elem_ptr_ty);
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


  struct Vec2IntLanes {
    bool static_decomposed = false;
    llvm::Value *v0 = nullptr;
    llvm::Value *v1 = nullptr;
    bool has_c0 = false;
    bool has_c1 = false;
    int64_t c0 = 0;
    int64_t c1 = 0;
  };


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


  static bool root_less(PtrKind k0, uint32_t b0, PtrKind k1, uint32_t b1);
  Compiler(llvm::Module &m, llvm::Function &f, const air2spv_caps_t &c);
  static BuiltinKind parse_builtin_tag(llvm::StringRef s);
  bool parse_air_metadata(llvm::MDNode *kernel_md);
  static bool is_wide_bulk_vec_type(llvm::Type *ty);
  static bool match_aligned_inttoptr(const llvm::Value *v,
                                     llvm::Value *&out_base,
                                     uint32_t &out_mask);
  /* Trace pointer provenance to a root using 3-state memoization + step cap (O(V) on DAGs). */
  TraceRes trace_ptr_root_impl(const llvm::Value *v,
                               PtrKind &out_kind,
                               uint32_t &out_base,
                               TraceCache &cache,
                               int depth,
                               size_t &steps,
                               bool &saw_cycle_out) const;
  bool trace_ptr_root(const llvm::Value *v,
                      PtrKind &out_kind,
                      uint32_t &out_base,
                      TraceCache &cache) const;
  /* Collect all memory roots reachable from a pointer expression, including two-root selects/allocas. */
  bool collect_ptr_roots(const llvm::Value *v,
                         std::vector<std::pair<PtrKind, uint32_t>> &out,
                         const llvm::SmallDenseSet<uint32_t, 8> *poisoned_ptr_allocas = nullptr,
                         bool *out_saw_null = nullptr) const;
  void record_access_type_impl(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic,
                               llvm::SmallPtrSetImpl<const llvm::Type *> &seen, int depth);
  static void record_scalar_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store,
                                        bool is_atomic);
  void record_access_type(BufferBinding &bb, llvm::Type *ty, bool is_store, bool is_atomic);
  bool setup_memory_objects();
  uint32_t get_or_create_builtin_var(BuiltinKind bk);
  uint32_t load_builtin_for_arg(BuiltinKind bk, llvm::Type *arg_ty);
  static bool is_zero_ext_u32(const llvm::Value *v);
  static llvm::Value *match_sext32_in_i64(const llvm::Instruction *inst);
  static bool match_magic_div_lshr(const llvm::Instruction *inst,
                                   llvm::Value *&mul_a,
                                   llvm::Value *&mul_b,
                                   uint32_t &shift_k);
  void compute_narrowed_i64_set(const std::vector<llvm::BasicBlock *> &order);
  bool is_i64_index_only(const llvm::Value *v) const;
  /* Materialize a single i64 index-only instruction in-place as u32 (O(1), dominance-safe). */
  uint32_t emit_buf_pc_base_off(uint32_t slot);
  bool emit_ptr_to_u32_pair(llvm::Value *src_v, uint32_t &off32, uint32_t &hi32);
  uint32_t materialize_narrowed_i64(llvm::Instruction *inst);
  /* Obtain a u32 SSA value for GEP/vector/subgroup index expressions (O(1), non-recursive). */
  uint32_t get_index_u32(llvm::Value *v);
  uint32_t emit_u32_add(uint32_t a, uint32_t b);
  uint32_t emit_u32_mul_const(uint32_t a, uint32_t c);
  uint32_t emit_u32_shr_const(uint32_t a, uint32_t shift);
  uint32_t materialize_byte_off(const PtrInfo &p);
  uint32_t materialize_elem_idx(const PtrInfo &p, uint32_t shift);
  PtrInfo resolve_ptr(llvm::Value *v, int depth = 0);
  uint32_t get_ptr_is_null(llvm::Value *v, int depth = 0);
  uint32_t emit_pc_load(uint32_t field, uint32_t slot);
  bool get_backing_info(const PtrInfo &ptr, uint32_t &var_id, uint32_t &ptr_elem_ty, ElemKind &elem,
                        bool &is_ssbo);
  uint32_t emit_elem_ptr(const PtrInfo &ptr, uint32_t elem_idx_id);
  uint32_t emit_raw_elem_load(const PtrInfo &ptr, uint32_t elem_idx_id);
  bool emit_raw_elem_store(const PtrInfo &ptr, uint32_t elem_idx_id, uint32_t val_id);
  uint32_t emit_load_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty);
  uint32_t emit_mem_load_ptr(const PtrInfo &base, llvm::Type *ty);
  bool emit_mem_store_ptr(const PtrInfo &base, llvm::Type *ty, uint32_t val_id);
  uint32_t emit_mem_load(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty,
                         int &scalar_budget, int depth);
  bool emit_store_scalar_at(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id);
  bool emit_mem_store(const PtrInfo &base, uint32_t byte_off, llvm::Type *ty, uint32_t val_id,
                      int &scalar_budget, int depth);
  uint32_t splat_const_int(uint32_t bits, uint64_t val, uint32_t lanes);
  uint32_t emit_bf16_to_f32(uint32_t src_id, llvm::Type *bf_ty);
  uint32_t emit_f32_to_bf16(uint32_t src_id, llvm::Type *f32_llvm_ty);
  PtrInfo shift_ptr_bytes(const PtrInfo &p, uint32_t delta_bytes);
  bool is_ptr_readonly(const PtrInfo &p) const;
  uint32_t get_val(llvm::Value *v);
  uint32_t emit_glsl_ext(uint32_t res_ty, uint32_t ext_op, std::initializer_list<uint32_t> ops);
  static bool is_metal4_mat_vec_type(const llvm::Type *ty);
  static uint32_t get_simdgroup_mat_elem_bits(llvm::Type *ty);
  uint32_t get_mat_fallback_vec_type(uint32_t elem_bits);
  uint32_t get_mat_operand_val(llvm::Value *v, uint32_t expected_spv_ty);
  bool can_use_coop_matrix_for_role(uint32_t elem_bits, uint32_t use) const;
  bool is_mma_coop_eligible(uint32_t a_bits, uint32_t b_bits, uint32_t c_bits, uint32_t d_bits) const;
  static Vec2IntLanes extract_vec2_int_lanes(llvm::Value *v, int depth = 0);
  static bool parse_mat_mem_args(llvm::CallInst *ci, bool is_store, ParsedMatMemArgs &out);
  bool is_coop_mem_ptr_compatible(llvm::Value *ptr_v, uint32_t elem_bits);
  void analyze_coop_matrix(const std::vector<llvm::BasicBlock *> &order);
  bool materialize_mat_allocas();
  bool emit_vec2_u32_lanes(llvm::Value *vec_v, const Vec2IntLanes &lanes,
                           uint32_t &out_x, uint32_t &out_y, bool &is_zero);
  uint32_t emit_coop_elem_ptr_single(const PtrInfo &p,
                                     uint32_t elem_bytes,
                                     uint32_t metal_stride_id,
                                     uint32_t ox,
                                     uint32_t oy,
                                     bool origin_zero,
                                     bool transpose,
                                     uint32_t &out_spv_stride_id);
  uint32_t emit_sg32_lane_id();
  uint32_t emit_mat_fallback_shuffle(uint32_t val_id, llvm::Type *elem_ty, uint32_t lane_id);
  bool emit_simdgroup_matrix_call(llvm::CallInst *ci, llvm::StringRef name);
  bool emit_call(llvm::CallInst *ci);
  bool emit_inst(llvm::Instruction &inst);
  /* Guarantee SPIR-V 1.6 structured CFG invariants via targeted IR block splits. */
  bool canonicalize_cfg_for_spirv(llvm::DominatorTree *ext_dt = nullptr,
                                  llvm::LoopInfo *ext_li = nullptr);
  /* Compute SPIR-V valid RPO iteratively (dominators before dominated; loop body before exit). */
  void compute_rpo(std::vector<llvm::BasicBlock *> &order);
  bool compile(air2spv_result_t *out,
               llvm::DominatorTree *ext_dt = nullptr,
               llvm::LoopInfo *ext_li = nullptr);
};

} // namespace air2spv_detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
