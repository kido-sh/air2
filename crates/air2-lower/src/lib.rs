// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend-agnostic Apple AIR lowering analysis and canonical LIR crate (`air2-lower`).
//!
//! Depends strictly on `air2-core` + `std` with zero `naga`, `spirv`, `nir`, or `llvm`
//! dependencies, compiling cleanly on native targets and `wasm32-unknown-unknown`.

pub mod air_util;
pub mod align;
pub mod alloca_slots;
pub mod graphics_prescan;
pub mod i64_liveness;
pub mod inline;
pub mod lir;
pub(crate) mod lir_const;
pub mod lir_graphics;
pub(crate) mod lir_inst;
pub(crate) mod lir_intrinsics;
pub mod lir_lower;
pub mod lir_matrix;
pub mod lir_ray;
pub(crate) mod lir_types;
pub mod prescan;
pub mod ptr_prov;
pub mod push_ssbo;
pub mod tg_slots;
pub mod vft_inline;
pub(crate) mod vft_remap;

#[cfg(test)]
mod tests;

pub use air2_core::air_ir::ValueId;
pub use air_util::{
    build_val_def_inst, callee_name, collect_loop_headers, collect_node_blocks,
    collect_referenced_module_values, const_i64, const_u32, const_u64, for_each_inst_operand,
    is_fc_predicate_statically_false, is_raytracing_intrinsic, is_undef_or_poison, sanitize_ident,
    serialize_const_bytes, simdgroup_mat_elem_type, DEFAULT_MAX_WORKGROUP_BYTES, DEF_DYN_TG_BYTES,
    DEF_WG_SIZE, HARD_MAX_WORKGROUP_BYTES, MAX_ALLOCA_BYTES, MAX_ARRAY_LEN, MAX_IMMEDIATE_BYTES,
    MAX_INLINED_INSTS, MAX_INLINE_CALLS, MAX_LIR_TYPE_NODES, MAX_MEMOP_UNROLL_BYTES,
    MAX_MODULE_LIR_TYPE_NODES, MAX_MULTI_PTR_BASES, MAX_RECURSION_DEPTH, MAX_TG_SLOTS,
    MAX_TOTAL_ALLOCA_BYTES, MAX_TOTAL_CONST_GLOBAL_WORDS, MAX_TYPE_WALK_NODES,
    MAX_UNROLLED_AGG_ELEMS, WEBGPU_MIN_WG_MEM,
};
pub use align::{
    compute_ptr_align4, compute_ptr_align_mod, gep_step_align_rem, is_ptr_word_aligned,
    try_const_gep_byte_offset, try_const_gep_delta, val_known_multiple_of, ParamAlignHint,
};
pub use alloca_slots::{
    agg_path_byte_offset, collect_agg_ptr_field_offsets, mark_alloca_dyn_ptr_access,
    merge_alloca_slot_base, merge_alloca_slot_off, ranges_overlap, record_clobbered_range,
    record_ptr_slot_write, slot_overlaps_clobbered, slot_overlaps_other_ptr_write, PtrBaseOps,
    PtrMergeOps,
};
pub use graphics_prescan::{prescan_graphics_resources, GraphicsPrescan};
pub use i64_liveness::{compute_i64_needs_hi, is_i64_provably_zero_hi, I64LivenessResult};
pub use inline::{inline_helpers_excluding, prepare_program, PreparedProgram, HELPER_MIN_INSTS};
pub use lir::{
    f32_to_bf16_bits, f32_to_f16_bits, func_const_to_lir_const, lir_type_layout, AirLowerOptions,
    ByteOffset, ConstOffset, LirAtomicOrder, LirAtomicSem, LirBarrierFlags, LirBarrierScope,
    LirBinOp, LirBinding, LirBlock, LirCastOp, LirCmpPred, LirConst, LirEmitter, LirFunc,
    LirGlobal, LirInst, LirMathOp, LirMatrixElem, LirModule, LirParam, LirParamKind, LirProgram,
    LirPtr, LirStageOutput, LirSubgroupKind, LirSubgroupScope, LirTgSlot, LirType, LirUnOp,
    LirValId, LocalId, PointerModel, PtrAccess, PtrBase, PtrInfo, PtrRoot, PtrSpace, PushSsboKind,
    RootId, StorageElemKind,
};
pub use lir_graphics::{
    assign_varying_locations, LirAccelStructMeta, LirColorInputMeta, LirColorOutputInfo,
    LirDerivAxis, LirDerivControl, LirGraphicsMeta, LirSampleLod, LirSamplerMeta,
    LirTexQueryKind, LirTextureMeta, LirVaryingInfo, LirVertexInputInfo,
};
pub use lir_lower::lower_air_to_lir;
pub use lir_matrix::LirMatrixLayout;
pub use lir_ray::{LirRayQueryField, MAX_RAY_QUERIES_PER_SHADER};
pub use prescan::{
    analyze_immediate_candidates, analyze_storage_elem_kinds, collect_agg_ptr_paths,
    is_coalesced_subword_vector, prescan_memory_usage, propagate_agg_and_alloca_ptr_parents,
    type_contains_pointer, type_has_subword_stores, MemoryUsagePrescan, TypeContainsPtrCache,
};
pub use ptr_prov::{propagate_ptr_provenance, PtrProvenanceState};
pub use push_ssbo::classify_push_ssbo_and_flags;
pub use tg_slots::{
    infer_tg_slot_elem_layout, inspect_air_dynamic_tg_slots, inspect_dynamic_tg_slots,
    inspect_input_dynamic_tg_slots, resolved_dyn_tg_alloc_bytes, resolved_dyn_tg_alloc_bytes_for,
};
pub use vft_inline::{
    check_module_lir_node_budget, count_module_lir_nodes, expand_closed_vft_dispatches,
    MAX_VFT_EXPANDED_INSTS, MAX_VFT_EXPANSIONS, MAX_VFT_LIR_NODES,
};
