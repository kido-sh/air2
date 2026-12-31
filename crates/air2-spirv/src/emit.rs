// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Structured CFG, SSA, pointer-select, builtin, and function emitter for `air2-spirv`.

use std::collections::HashMap;
use std::sync::Arc;

use air2_core::air_ir::AirBuiltin;
use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_core::graphics_ir::ShaderStageKind;
use air2_core::{BDA_GFX_FRAG_SSBO_BASE, BDA_SET_PUSH_SSBO};
use air2_lower::{
    AirLowerOptions, LirBinding, LirBlock, LirFunc, LirInst, LirParamKind, LirProgram, LirType,
    LirValId, LocalId, PtrSpace, PushSsboKind, RootId,
};

use crate::graphics::StageOutputPlan;
use crate::guest_va::func_uses_guest_va;
use crate::helpers::{spv_inst_def_id, HelperSpecKey};
use crate::ops_ext::serialize_lir_const_words;
use crate::push_ssbo::declare_push_ssbo_var;
use crate::push_ssbo_gep::{collect_push_ssbo_gep_uses, PushSsboGepUses, PushSsboOffset};
use crate::ray_query::{declare_accel_structs, RayQuerySlot};
use crate::root_block::{LoadedPushRoot, LoadedVaDir, RootPushBlock};
use crate::spv::{
    push_inst, Id, SpvBuilder, BI_WORKGROUP_SIZE, DEC_BUILTIN, EXEC_MODEL_FRAGMENT,
    EXEC_MODEL_GLCOMPUTE, EXEC_MODEL_VERTEX, EXEC_MODE_EARLY_FRAGMENT_TESTS,
    EXEC_MODE_ORIGIN_UPPER_LEFT, OP_ACCESS_CHAIN, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT, OP_FUNCTION,
    OP_FUNCTION_END, OP_LABEL, OP_LOAD, OP_LOOP_MERGE, OP_RETURN, OP_RETURN_VALUE, OP_SELECT,
    OP_SELECTION_MERGE, OP_STORE, OP_SWITCH, OP_UNREACHABLE, OP_U_LESS_THAN, OP_VARIABLE,
    OP_VECTOR_EXTRACT_DYNAMIC, OP_VECTOR_INSERT_DYNAMIC, OP_VECTOR_SHUFFLE, SC_FUNCTION,
    SC_PRIVATE, SC_WORKGROUP,
};
use crate::textures::{declare_textures_and_samplers, DeclaredSampler, DeclaredTexture};

#[inline]
fn is_word_aligned(align_mul: u32, align_off: u32) -> bool {
    align_mul != 0 && align_mul.is_multiple_of(4) && align_off.is_multiple_of(4)
}

/// Tracked pointer value in `air2-spirv`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SpvPtrVal {
    PushSsbo {
        var_id: Id,
        read_only: bool,
        kind: PushSsboKind,
        offset: PushSsboOffset,
    },
    Buffer {
        base_va: Id,
        byte_len: Id,
        access: Id,
        offset: Id,
    },
    DynTg {
        tg_base: Id,
        tg_len: Id,
        offset: Id,
    },
    StaticWg {
        var_id: Id,
        byte_size: u32,
        offset: Id,
    },
    PrivateConst {
        var_id: Id,
        byte_size: u32,
        offset: Id,
    },
    Local {
        var_id: Id,
        byte_size: u32,
        offset: Id,
    },
    Tagged {
        tag: Id,
        offset: Id,
        candidates_idx: u32,
    },
    Texture {
        var_id: Id,
        tex_idx: u32,
    },
    Sampler {
        var_id: Id,
        samp_idx: u32,
    },
    AccelStruct {
        var_id: Id,
    },
    Null,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PhiSlot {
    Value {
        var_id: Id,
        spv_ty: Id,
    },
    PushSsboPtr {
        var_id: Id,
        read_only: bool,
        kind: PushSsboKind,
        v_off: Id,
    },
    BufferPtr {
        v_va: Id,
        v_len: Id,
        v_acc: Id,
        v_off: Id,
    },
    DynTgPtr {
        v_base: Id,
        v_len: Id,
        v_off: Id,
    },
    TaggedPtr {
        v_tag: Id,
        v_off: Id,
        candidates_idx: u32,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopTargets {
    cont_lbl: Id,
    merge_lbl: Id,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FastSpvTypePtr {
    Vec(usize, u8),
    Array(usize, u32),
    Struct(usize, usize, bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct StructOffsetKey {
    pub(crate) ptr: usize,
    pub(crate) len: usize,
    pub(crate) packed: bool,
}

pub(crate) struct StructOffsetEntry {
    pub(crate) _fields: Arc<[LirType]>,
    pub(crate) offsets: Vec<u32>,
}

pub(crate) struct FuncEmitCtx<'a> {
    pub(crate) b: &'a mut SpvBuilder,
    pub(crate) program: &'a LirProgram,
    pub(crate) stage: ShaderStageKind,
    pub(crate) caps: &'a TargetCaps,
    pub(crate) options: &'a AirLowerOptions,
    pub(crate) root_push: RootPushBlock,
    pub(crate) loaded_root: LoadedPushRoot,
    pub(crate) loaded_va_dir: Option<LoadedVaDir>,
    pub(crate) va_resolver_fn: Option<(Id, Id)>,
    pub(crate) guest_va_cache: HashMap<Id, (u32, SpvPtrVal)>,
    pub(crate) dyn_tg_var: Option<Id>,
    pub(crate) dyn_tg_total_words: Option<Id>,
    pub(crate) dyn_tg_total_bytes: Option<Id>,
    pub(crate) workgroup_size_const: Id,

    pub(crate) vars: Vec<u32>,
    pub(crate) body: Vec<u32>,

    pub(crate) func: &'a LirFunc,
    pub(crate) val_map: HashMap<LirValId, Id>,
    pub(crate) val_types: HashMap<LirValId, LirType>,
    /// Tracks 64-bit integer values produced by `ZExt` (is_signed=false) or `SExt` (is_signed=true)
    /// from a scalar <=32-bit integer operand so small-space GEPs can stay in pure 32-bit math.
    pub(crate) ext32_src: HashMap<LirValId, (LirValId, bool)>,
    pub(crate) push_ssbo_gep_uses: PushSsboGepUses,
    pub(crate) ptr_map: HashMap<LirValId, SpvPtrVal>,
    pub(crate) agg_ptr_map: HashMap<(LirValId, Vec<u32>), SpvPtrVal>,
    pub(crate) tagged_ptr_sets: Vec<Vec<SpvPtrVal>>,
    pub(crate) escaped_val_vars: HashMap<LirValId, (Id, Id)>,
    pub(crate) val_def_scope: HashMap<LirValId, u32>,
    pub(crate) scope_stack: Vec<u32>,
    pub(crate) next_scope_id: u32,
    pub(crate) phi_slots: HashMap<LirValId, PhiSlot>,
    pub(crate) local_vars: HashMap<LocalId, (Id, u32)>,
    pub(crate) ray_query_vars: HashMap<LocalId, RayQuerySlot>,
    pub(crate) global_ptrs: HashMap<RootId, SpvPtrVal>,
    pub(crate) module_global_val_ptrs: HashMap<LirValId, SpvPtrVal>,
    pub(crate) root_resource_ptrs: HashMap<RootId, SpvPtrVal>,
    pub(crate) textures: Vec<DeclaredTexture>,
    pub(crate) samplers: Vec<DeclaredSampler>,
    pub(crate) builtin_vars: HashMap<AirBuiltin, Id>,
    pub(crate) fc_spec_ids: HashMap<u32, Id>,
    pub(crate) emitted_helpers: HashMap<HelperSpecKey, Id>,
    pub(crate) stage_outputs: StageOutputPlan,
    // Pointer-identity caches for Arc-shared composites; strong Arc handles are stored in values
    // so cached addresses remain valid for the entire FuncEmitCtx lifetime.
    pub(crate) spv_type_cache: HashMap<FastSpvTypePtr, (LirType, Id)>,
    pub(crate) struct_field_offsets: HashMap<StructOffsetKey, StructOffsetEntry>,
    pub(crate) loop_stack: Vec<LoopTargets>,
    pub(crate) block_terminated: bool,
}

/// Emit a complete Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V binary from a canonical [`LirProgram`].
pub fn emit_spirv_bda_module(
    program: &LirProgram,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<Vec<u32>, AirError> {
    let entry_func = program
        .funcs
        .iter()
        .find(|f| f.is_entry)
        .ok_or_else(|| AirError::Lower("LIR program has no entry function".to_string()))?;

    let mut b = SpvBuilder::new(&program.entry_point);
    b.set_exec_model(match program.stage {
        ShaderStageKind::Compute => EXEC_MODEL_GLCOMPUTE,
        ShaderStageKind::Vertex => EXEC_MODEL_VERTEX,
        ShaderStageKind::Fragment => EXEC_MODEL_FRAGMENT,
    });
    let ty_void = b.ty_void();
    let ty_u32 = b.ty_u32();

    // Specialization constants for Compute LocalSizeId (base, base+1, base+2) + optional TG pool (base+3).
    let mut ls_base = caps.effective_local_size_spec_id_base();
    if program
        .function_constants
        .iter()
        .any(|&fc| fc >= ls_base && fc <= ls_base.saturating_add(3))
    {
        let max_fc = program
            .function_constants
            .iter()
            .copied()
            .max()
            .unwrap_or(ls_base);
        ls_base = max_fc.saturating_add(1);
    }
    let (compute_local_ids, workgroup_size_const) = if program.stage == ShaderStageKind::Compute {
        let wg_def = [
            program.workgroup_size[0].max(1),
            program.workgroup_size[1].max(1),
            program.workgroup_size[2].max(1),
        ];
        let spec_lx = b.spec_const_u32(ls_base, wg_def[0]);
        let spec_ly = b.spec_const_u32(ls_base + 1, wg_def[1]);
        let spec_lz = b.spec_const_u32(ls_base + 2, wg_def[2]);
        let ty_uv3 = b.ty_vec(ty_u32, 3);
        let wg_const = b.spec_const_composite(ty_uv3, &[spec_lx, spec_ly, spec_lz]);
        b.decorate(wg_const, DEC_BUILTIN, &[BI_WORKGROUP_SIZE]);
        (Some((spec_lx, spec_ly, spec_lz)), wg_const)
    } else {
        (None, 0)
    };

    // PushConstant Root Block descriptor (offset 0 Compute/Vertex, offset 16 Fragment).
    let root_push = RootPushBlock::declare_for_stage(&mut b, program.stage);

    // Declare Set 2 textures/samplers and Set 3 acceleration structures.
    let (textures, samplers, mut root_resource_ptrs) =
        declare_textures_and_samplers(&mut b, program, caps);
    if !program.graphics.accel_structs.is_empty() && !caps.has_ray_query {
        return Err(AirError::Unsupported(
            "acceleration_structure bindings require caps.has_ray_query".to_string(),
        ));
    }
    declare_accel_structs(&mut b, program, &mut root_resource_ptrs);

    // Dynamic threadgroup shared memory pool (single workgroup u32 array sized by power-of-two SpecId).
    let (dyn_tg_var, dyn_tg_total_words, dyn_tg_default_bytes) = if !program.tg_slots.is_empty() {
        let sum_bytes: u32 = program
            .tg_slots
            .iter()
            .fold(0u32, |acc, s| acc.saturating_add(s.alloc_bytes));
        let cap_bytes = options.effective_max_workgroup_memory();
        let default_bytes = sum_bytes
            .clamp(1024, cap_bytes.max(1024))
            .checked_next_power_of_two()
            .unwrap_or(cap_bytes)
            .min(cap_bytes.max(1024));
        let default_words = (default_bytes / 4).max(1);
        let tg_spec_id = ls_base.saturating_add(3);
        let spec_words = b.spec_const_u32(tg_spec_id, default_words);
        let arr_ty = b.ty_array(ty_u32, spec_words);
        let ptr_wg_arr = b.ty_ptr(SC_WORKGROUP, arr_ty);
        let wg_var = b.global_var(ptr_wg_arr, SC_WORKGROUP, None);
        b.name(wg_var, "dyn_tg_pool");
        (Some(wg_var), Some(spec_words), Some(default_bytes))
    } else {
        (None, None, None)
    };

    // Static module globals (Workgroup / PrivateConst) as word arrays.
    let mut global_ptrs: HashMap<RootId, SpvPtrVal> = HashMap::new();
    let mut global_val_ptrs: HashMap<LirValId, SpvPtrVal> = HashMap::new();
    for gv in &program.globals {
        let byte_size = gv.byte_size.max(4);
        let words = byte_size.div_ceil(4).max(1);
        let c_len = b.const_u32(words);
        let arr_ty = b.ty_array(ty_u32, c_len);
        let c0 = b.const_u32(0);
        if gv.space == PtrSpace::Workgroup {
            let ptr_ty = b.ty_ptr(SC_WORKGROUP, arr_ty);
            let var_id = b.global_var(ptr_ty, SC_WORKGROUP, None);
            b.name(var_id, &gv.name);
            let p = SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset: c0,
            };
            global_ptrs.insert(gv.root, p);
            global_val_ptrs.insert(gv.value, p);
        } else {
            let init_words = serialize_lir_const_words(&gv.ty, gv.init.as_ref(), words as usize);
            let elem_ids: Vec<Id> = init_words.into_iter().map(|w| b.const_u32(w)).collect();
            let init_id = b.const_composite(arr_ty, &elem_ids);
            let ptr_ty = b.ty_ptr(SC_PRIVATE, arr_ty);
            let var_id = b.global_var(ptr_ty, SC_PRIVATE, Some(init_id));
            b.name(var_id, &gv.name);
            let p = SpvPtrVal::PrivateConst {
                var_id,
                byte_size,
                offset: c0,
            };
            global_ptrs.insert(gv.root, p);
            global_val_ptrs.insert(gv.value, p);
        }
    }

    // Entry function signature: void main()
    let fn_ty = b.ty_func(ty_void, &[]);
    let entry_fn_id = b.alloc_id();
    b.set_entry_func(entry_fn_id);
    if let Some((spec_lx, spec_ly, spec_lz)) = compute_local_ids {
        b.set_local_size_id(entry_fn_id, spec_lx, spec_ly, spec_lz);
    }
    if program.stage == ShaderStageKind::Fragment {
        b.add_exec_mode(entry_fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
        if program.graphics.early_fragment_tests {
            b.add_exec_mode(entry_fn_id, EXEC_MODE_EARLY_FRAGMENT_TESTS, &[]);
        }
    }
    b.name(entry_fn_id, &program.entry_point);

    let mut vars = Vec::new();
    let mut body = Vec::new();
    let loaded_root = root_push.emit_load_push_root(&mut b, &mut body);
    let dyn_tg_total_bytes = match (dyn_tg_default_bytes, dyn_tg_total_words) {
        (Some(def_b), Some(spec_words)) => {
            let c_def = b.const_u32(def_b);
            let raw_tot = root_push.emit_load_tg_total_bytes(
                &mut b,
                &mut vars,
                &mut body,
                loaded_root,
                c_def,
            );
            // Clamp total dynamic TG bytes against declared workgroup pool capacity once at entry.
            let c2 = b.const_u32(2);
            let pool_bytes = b.alloc_id();
            push_inst(
                &mut body,
                crate::spv::OP_SHIFT_LEFT_LOGICAL,
                &[ty_u32, pool_bytes, spec_words, c2],
            );
            let eff_tot = b.alloc_id();
            push_inst(
                &mut body,
                crate::spv::OP_EXT_INST,
                &[
                    ty_u32,
                    eff_tot,
                    b.glsl_ext_id,
                    crate::spv::GLSL_UMIN,
                    raw_tot,
                    pool_bytes,
                ],
            );
            Some(eff_tot)
        }
        (None, _) => None,
        (Some(_), None) => {
            return Err(AirError::Lower(
                "dynamic threadgroup default bytes without pool words".to_string(),
            ));
        }
    };

    // Map binding RootId -> LirBinding metadata.
    let mut root_to_binding: HashMap<RootId, &LirBinding> = HashMap::new();
    for bind in &program.bindings {
        root_to_binding.insert(bind.root, bind);
    }
    let mut tg_slot_alloc: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut tg_fallback_cursor = 0u32;
    for s in &program.tg_slots {
        tg_slot_alloc.insert(s.slot, (tg_fallback_cursor, s.alloc_bytes));
        tg_fallback_cursor = tg_fallback_cursor.saturating_add(s.alloc_bytes);
    }

    let module_global_val_ptrs = global_val_ptrs.clone();
    let mut ctx = FuncEmitCtx {
        b: &mut b,
        program,
        stage: program.stage,
        caps,
        options,
        root_push,
        loaded_root,
        loaded_va_dir: None,
        va_resolver_fn: None,
        guest_va_cache: HashMap::new(),
        dyn_tg_var,
        dyn_tg_total_words,
        dyn_tg_total_bytes,
        workgroup_size_const,
        vars,
        body,
        func: entry_func,
        val_map: HashMap::new(),
        val_types: HashMap::new(),
        ext32_src: HashMap::new(),
        push_ssbo_gep_uses: collect_push_ssbo_gep_uses(&entry_func.blocks, &entry_func.consts),
        ptr_map: global_val_ptrs,
        agg_ptr_map: HashMap::new(),
        tagged_ptr_sets: vec![Vec::new()],
        escaped_val_vars: HashMap::new(),
        val_def_scope: HashMap::new(),
        scope_stack: vec![0],
        next_scope_id: 1,
        phi_slots: HashMap::new(),
        local_vars: HashMap::new(),
        ray_query_vars: HashMap::new(),
        global_ptrs,
        module_global_val_ptrs,
        root_resource_ptrs,
        textures,
        samplers,
        builtin_vars: HashMap::new(),
        fc_spec_ids: HashMap::new(),
        emitted_helpers: HashMap::new(),
        stage_outputs: StageOutputPlan::default(),
        spv_type_cache: HashMap::new(),
        struct_field_offsets: HashMap::new(),
        loop_stack: Vec::new(),
        block_terminated: false,
    };

    ctx.stage_outputs = ctx.setup_stage_outputs(program, entry_func, entry_fn_id)?;
    if func_uses_guest_va(entry_func) {
        ctx.loaded_va_dir = Some(ctx.root_push.emit_load_va_table_dir(
            ctx.b,
            &mut ctx.vars,
            &mut ctx.body,
            ctx.loaded_root,
            program.stage,
        ));
    }

    // Seed entry parameters (builtins, stage I/O, textures/samplers, buffers, dynamic TG slots).
    for param in &entry_func.params {
        ctx.val_types.insert(param.value, param.ty.clone());
        match &param.kind {
            LirParamKind::Builtin(bi) => {
                let v = ctx.emit_read_builtin(*bi, &param.ty)?;
                ctx.val_map.insert(param.value, v);
            }
            LirParamKind::VertexInput {
                location,
                is_bool,
                is_signed,
            } => {
                let v = ctx.seed_vertex_input(*location, &param.ty, *is_bool, *is_signed)?;
                ctx.val_map.insert(param.value, v);
            }
            LirParamKind::FragmentInput {
                location,
                interpolation,
                sampling,
                is_bool,
                is_int,
                unused,
                ..
            } => {
                let v = ctx.seed_fragment_input(
                    *location,
                    *interpolation,
                    *sampling,
                    &param.ty,
                    *is_bool,
                    *is_int,
                    *unused,
                )?;
                ctx.val_map.insert(param.value, v);
            }
            LirParamKind::RenderTargetInput {
                index,
                is_signed,
                is_int,
                ..
            } => {
                let v = ctx.seed_render_target_input(*index, &param.ty, *is_signed, *is_int)?;
                ctx.val_map.insert(param.value, v);
            }
            LirParamKind::Binding(root) => {
                if let Some(&rp) = ctx.root_resource_ptrs.get(root) {
                    ctx.ptr_map.insert(param.value, rp);
                } else if let Some(bind) = root_to_binding.get(root).copied() {
                    if bind.push_ssbo_eligible && ctx.caps.has_robust_buffer_access2 {
                        let kind_ok = match bind.push_ssbo_kind {
                            PushSsboKind::U32 | PushSsboKind::ByteInU32 => true,
                            PushSsboKind::F16 => {
                                ctx.caps.has_float16 && ctx.caps.has_storage_16bit
                            }
                            PushSsboKind::U16 => ctx.caps.has_int16 && ctx.caps.has_storage_16bit,
                            PushSsboKind::U8 => ctx.caps.has_int8 && ctx.caps.has_storage_8bit,
                        };
                        if !kind_ok {
                            return Err(AirError::Unsupported(format!(
                                "Push-SSBO kind {:?} on binding {} requires unsupported target capabilities",
                                bind.push_ssbo_kind, bind.binding
                            )));
                        }
                        let set0_binding = if program.stage == ShaderStageKind::Fragment {
                            BDA_GFX_FRAG_SSBO_BASE + bind.binding
                        } else {
                            bind.binding
                        };
                        let var_id = declare_push_ssbo_var(
                            ctx.b,
                            BDA_SET_PUSH_SSBO,
                            set0_binding,
                            bind.read_only,
                            bind.push_ssbo_kind,
                        );
                        let c0 = ctx.b.const_u64(0);
                        ctx.ptr_map.insert(
                            param.value,
                            SpvPtrVal::PushSsbo {
                                var_id,
                                read_only: bind.read_only,
                                kind: bind.push_ssbo_kind,
                                offset: PushSsboOffset::BytesU64(c0),
                            },
                        );
                    } else {
                        let desc = ctx.root_push.emit_load_buffer_desc(
                            ctx.b,
                            &mut ctx.vars,
                            &mut ctx.body,
                            ctx.loaded_root,
                            bind.binding,
                        );
                        let c0 = ctx.b.const_u64(0);
                        ctx.ptr_map.insert(
                            param.value,
                            SpvPtrVal::Buffer {
                                base_va: desc.base_va,
                                byte_len: desc.byte_len,
                                access: desc.access,
                                offset: c0,
                            },
                        );
                    }
                } else {
                    ctx.ptr_map.insert(param.value, SpvPtrVal::Null);
                }
            }
            LirParamKind::TgSlot { slot, .. } => {
                let (fb_base, fb_len) = tg_slot_alloc.get(slot).copied().unwrap_or((0, 0));
                let desc = ctx.root_push.emit_load_tg_slot_desc(
                    ctx.b,
                    &mut ctx.vars,
                    &mut ctx.body,
                    ctx.loaded_root,
                    *slot,
                    fb_base,
                    fb_len,
                );
                // Pre-clamp slot length against `eff_total - tg_base` once at entry so per-access
                // dynamic TG bounds checks reduce to `width <= eff_len && offset <= eff_len - width`.
                let eff_len = if let Some(eff_tot) = ctx.dyn_tg_total_bytes {
                    let ty_u32 = ctx.b.ty_u32();
                    let ty_bool = ctx.b.ty_bool();
                    let c0_u32 = ctx.b.const_u32(0);
                    let base_ok = ctx.b.alloc_id();
                    push_inst(
                        &mut ctx.body,
                        crate::spv::OP_U_LESS_THAN_EQUAL,
                        &[ty_bool, base_ok, desc.tg_base, eff_tot],
                    );
                    let rem = ctx.b.alloc_id();
                    push_inst(
                        &mut ctx.body,
                        crate::spv::OP_I_SUB,
                        &[ty_u32, rem, eff_tot, desc.tg_base],
                    );
                    let avail = ctx.b.alloc_id();
                    push_inst(
                        &mut ctx.body,
                        OP_SELECT,
                        &[ty_u32, avail, base_ok, rem, c0_u32],
                    );
                    let clamped = ctx.b.alloc_id();
                    push_inst(
                        &mut ctx.body,
                        crate::spv::OP_EXT_INST,
                        &[
                            ty_u32,
                            clamped,
                            ctx.b.glsl_ext_id,
                            crate::spv::GLSL_UMIN,
                            desc.tg_len,
                            avail,
                        ],
                    );
                    clamped
                } else {
                    return Err(AirError::Lower(
                        "dynamic threadgroup parameter without a threadgroup pool total"
                            .to_string(),
                    ));
                };
                let c0 = ctx.b.const_u32(0);
                ctx.ptr_map.insert(
                    param.value,
                    SpvPtrVal::DynTg {
                        tg_base: desc.tg_base,
                        tg_len: eff_len,
                        offset: c0,
                    },
                );
            }
            LirParamKind::DisabledFc => {
                if matches!(param.ty, LirType::Ptr { .. }) {
                    ctx.ptr_map.insert(param.value, SpvPtrVal::Null);
                } else {
                    let spv_ty = ctx.lower_type(&param.ty)?;
                    let z = ctx.b.const_null(spv_ty);
                    ctx.val_map.insert(param.value, z);
                }
            }
            _ => {
                let spv_ty = ctx.lower_type(&param.ty)?;
                let z = ctx.b.const_null(spv_ty);
                ctx.val_map.insert(param.value, z);
            }
        }
    }

    // Pre-register function-local allocas, ray queries, PHI slots, shared tagged pointer pool, and escaped spill vars.
    let push_ssbo_phis = ctx.find_push_ssbo_phis(&entry_func.blocks);
    ctx.preallocate_allocas_and_phis(&entry_func.blocks, &push_ssbo_phis)?;
    ctx.preallocate_ray_queries(&entry_func.blocks)?;
    ctx.populate_shared_tagged_ptr_pool();
    ctx.preallocate_escaped_val_vars(&entry_func.blocks)?;

    // Emit structured function body.
    ctx.emit_blocks(&entry_func.blocks)?;
    if !ctx.block_terminated {
        ctx.emit_stage_return(None)?;
    }

    // Assemble function words: OpFunction + entry label + OpVariables + body + OpFunctionEnd.
    let entry_lbl = ctx.b.alloc_id();
    let mut fn_words = Vec::with_capacity(8 + ctx.vars.len() + ctx.body.len());
    push_inst(
        &mut fn_words,
        OP_FUNCTION,
        &[ty_void, entry_fn_id, 0, fn_ty],
    );
    push_inst(&mut fn_words, OP_LABEL, &[entry_lbl]);
    fn_words.extend_from_slice(&ctx.vars);
    fn_words.extend_from_slice(&ctx.body);
    push_inst(&mut fn_words, OP_FUNCTION_END, &[]);
    ctx.b.append_function_words(&fn_words);

    Ok(b.finish())
}

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn lower_type(&mut self, ty: &LirType) -> Result<Id, AirError> {
        match ty {
            LirType::Void | LirType::Opaque => Ok(self.b.ty_void()),
            LirType::Bool => Ok(self.b.ty_bool()),
            LirType::Int { bits: 1, .. } => Ok(self.b.ty_bool()),
            LirType::Int { bits: 8, .. } => {
                if self.caps.has_int8 {
                    Ok(self.b.ty_u8())
                } else {
                    Ok(self.b.ty_u32())
                }
            }
            LirType::Int { bits: 16, .. } => {
                if self.caps.has_int16 {
                    Ok(self.b.ty_u16())
                } else {
                    Ok(self.b.ty_u32())
                }
            }
            LirType::Int { bits: 32, .. } => Ok(self.b.ty_u32()),
            LirType::Int { bits: 64, .. } => Ok(self.b.ty_u64()),
            LirType::Int { bits, .. } if *bits < 32 => Ok(self.b.ty_u32()),
            LirType::Int { bits, .. } if *bits <= 64 => Ok(self.b.ty_u64()),
            LirType::Int { bits, .. } => Err(AirError::Unsupported(format!(
                "unsupported integer width i{bits} in direct SPIR-V BDA"
            ))),
            LirType::F16 => {
                if self.caps.has_float16 {
                    Ok(self.b.ty_f16())
                } else {
                    Ok(self.b.ty_f32())
                }
            }
            LirType::BF16 | LirType::F32 => Ok(self.b.ty_f32()),
            LirType::F64 => Ok(self.b.ty_float(64)),
            LirType::Vec { elem, len } => {
                let key = FastSpvTypePtr::Vec(Arc::as_ptr(elem) as usize, *len);
                if let Some(&(_, id)) = self.spv_type_cache.get(&key) {
                    return Ok(id);
                }
                let e = self.lower_type(elem)?;
                let id = if (2..=4).contains(len) {
                    self.b.ty_vec(e, u32::from(*len))
                } else {
                    let c_len = self.b.const_u32(u32::from(*len));
                    self.b.ty_array(e, c_len)
                };
                self.spv_type_cache.insert(key, (ty.clone(), id));
                Ok(id)
            }
            LirType::Array { elem, len } => {
                let key = FastSpvTypePtr::Array(Arc::as_ptr(elem) as usize, *len);
                if let Some(&(_, id)) = self.spv_type_cache.get(&key) {
                    return Ok(id);
                }
                let e = self.lower_type(elem)?;
                let c_len = self.b.const_u32((*len).max(1));
                let id = self.b.ty_array(e, c_len);
                self.spv_type_cache.insert(key, (ty.clone(), id));
                Ok(id)
            }
            LirType::Struct { fields, packed } => {
                let key = FastSpvTypePtr::Struct(fields.as_ptr() as usize, fields.len(), *packed);
                if let Some(&(_, id)) = self.spv_type_cache.get(&key) {
                    return Ok(id);
                }
                let mut fids = Vec::with_capacity(fields.len());
                for f in fields.iter() {
                    fids.push(self.lower_type(f)?);
                }
                let id = self.b.ty_struct(&fids);
                self.spv_type_cache.insert(key, (ty.clone(), id));
                Ok(id)
            }
            LirType::Ptr { .. } => Ok(self.b.ty_u64()),
            LirType::Matrix8x8 { .. } => {
                let ty_f32 = self.b.ty_f32();
                Ok(self.b.ty_vec(ty_f32, 2))
            }
        }
    }

    pub(crate) fn is_terminated(&self) -> bool {
        self.block_terminated
    }

    pub(crate) fn emit_blocks(&mut self, blocks: &[LirBlock]) -> Result<(), AirError> {
        for bb in blocks {
            if self.block_terminated {
                break;
            }
            // Handle parallel PhiCopy blocks cleanly so cyclic swaps never clobber sources.
            if !bb.insts.is_empty()
                && bb
                    .insts
                    .iter()
                    .all(|i| matches!(i, LirInst::PhiCopy { .. }))
            {
                self.emit_phi_copies(&bb.insts)?;
                continue;
            }
            for inst in &bb.insts {
                if self.block_terminated {
                    break;
                }
                self.emit_inst(inst)?;
                if let Some(vid) = spv_inst_def_id(inst) {
                    let cur_s = *self.scope_stack.last().unwrap_or(&0);
                    self.val_def_scope.insert(vid, cur_s);
                    if let (Some(&(var_id, _)), Some(&val_id)) =
                        (self.escaped_val_vars.get(&vid), self.val_map.get(&vid))
                    {
                        push_inst(&mut self.body, OP_STORE, &[var_id, val_id]);
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: &LirInst) -> Result<(), AirError> {
        match inst {
            LirInst::Nop | LirInst::Alloca { .. } => Ok(()),
            LirInst::Const { result, ty, value } => {
                self.val_types.insert(*result, ty.clone());
                if matches!(ty, LirType::Ptr { .. }) {
                    let p = match value {
                        air2_lower::LirConst::GlobalAddr { root, byte_offset } => {
                            if let Some(&gp) = self.global_ptrs.get(root) {
                                self.offset_ptr_const(&gp, *byte_offset)
                            } else if let Some(&rp) = self.root_resource_ptrs.get(root) {
                                rp
                            } else {
                                SpvPtrVal::Null
                            }
                        }
                        _ => SpvPtrVal::Null,
                    };
                    self.ptr_map.insert(*result, p);
                    return Ok(());
                }
                let v = self.lower_const(ty, value)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::BinOp {
                result,
                ty,
                op,
                lhs,
                rhs,
            } => {
                self.val_types.insert(*result, ty.clone());
                let l = self.eval_val(*lhs)?;
                let r = self.eval_val(*rhs)?;
                let v = self.emit_binop(ty, *op, l, r)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::UnOp {
                result,
                ty,
                operand,
                ..
            } => {
                self.val_types.insert(*result, ty.clone());
                let o = self.eval_val(*operand)?;
                let v = self.emit_fneg(ty, o)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Cast {
                result,
                ty,
                op,
                operand,
            } => {
                self.val_types.insert(*result, ty.clone());
                if matches!(ty, LirType::Ptr { .. })
                    && matches!(
                        op,
                        air2_lower::LirCastOp::BitCast | air2_lower::LirCastOp::AddrSpaceCast
                    )
                {
                    let p = self.resolve_ptr_val(*operand)?;
                    self.ptr_map.insert(*result, p);
                    return Ok(());
                }
                if *op == air2_lower::LirCastOp::IntToPtr {
                    return self.emit_int_to_ptr_cast(*result, ty, *operand);
                }
                if *op == air2_lower::LirCastOp::PtrToInt {
                    return self.emit_ptr_to_int_cast(*result, ty, *operand);
                }
                let src_ty = self.type_of_val(*operand);
                let o = self.eval_val(*operand)?;
                let v = self.emit_cast(ty, &src_ty, *op, o)?;
                self.val_map.insert(*result, v);
                if matches!(ty, LirType::Int { bits: 64, .. })
                    && matches!(src_ty, LirType::Int { bits, .. } if bits <= 32)
                {
                    match op {
                        air2_lower::LirCastOp::ZExt => {
                            self.ext32_src.insert(*result, (*operand, false));
                        }
                        air2_lower::LirCastOp::SExt => {
                            self.ext32_src.insert(*result, (*operand, true));
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            LirInst::SaturatingCast {
                result,
                ty,
                src_signed,
                dst_signed,
                operand,
            } => {
                self.val_types.insert(*result, ty.clone());
                let src_ty = self.type_of_val(*operand);
                let o = self.eval_val(*operand)?;
                let v = self.emit_saturating_cast(ty, &src_ty, *src_signed, *dst_signed, o)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Cmp {
                result,
                pred,
                lhs,
                rhs,
            } => {
                let lhs_ty = self.type_of_val(*lhs);
                let res_ty = match &lhs_ty {
                    LirType::Vec { len, .. } => LirType::Vec {
                        elem: Arc::new(LirType::Bool),
                        len: *len,
                    },
                    _ => LirType::Bool,
                };
                self.val_types.insert(*result, res_ty);
                let l = self.eval_val(*lhs)?;
                let r = self.eval_val(*rhs)?;
                let v = self.emit_cmp(&lhs_ty, *pred, l, r)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Select {
                result,
                ty,
                cond,
                true_val,
                false_val,
            } => {
                self.val_types.insert(*result, ty.clone());
                let c = self.eval_val(*cond)?;
                if matches!(ty, LirType::Ptr { .. }) {
                    let pt = self.resolve_ptr_val(*true_val)?;
                    let pf = self.resolve_ptr_val(*false_val)?;
                    let sel = self.emit_ptr_select(c, pt, pf)?;
                    self.ptr_map.insert(*result, sel);
                    return Ok(());
                }
                let tv = self.eval_val(*true_val)?;
                let fv = self.eval_val(*false_val)?;
                let spv_ty = self.lower_type(ty)?;
                let res = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[spv_ty, res, c, tv, fv]);
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::Load {
                result,
                ty,
                ptr,
                align,
                atomic,
                atomic_sem,
            } => {
                self.val_types.insert(*result, ty.clone());
                let p = self.resolve_lir_ptr(ptr)?;
                let v = self.emit_load(&p, ty, *align, ptr.align_mul, *atomic, *atomic_sem)?;
                self.val_map.insert(*result, v);
                if matches!(
                    ty,
                    LirType::Ptr {
                        space: PtrSpace::Device | PtrSpace::Constant
                    }
                ) {
                    let bp = self.resolve_guest_va_cached(v)?;
                    self.ptr_map.insert(*result, bp);
                }
                Ok(())
            }
            LirInst::Store {
                ptr,
                val,
                align,
                atomic,
                atomic_sem,
            } => {
                let p = self.resolve_lir_ptr(ptr)?;
                let vty = self.type_of_val(*val);
                let v = self.eval_val(*val)?;
                self.emit_store(&p, &vty, v, *align, ptr.align_mul, *atomic, *atomic_sem)
            }
            LirInst::AtomicRmw {
                result,
                ty,
                op,
                ptr,
                val,
                sem,
            } => {
                self.val_types.insert(*result, ty.clone());
                let p = self.resolve_lir_ptr(ptr)?;
                let v = self.eval_val(*val)?;
                let old = self.emit_atomic_rmw(&p, ty, *op, v, *sem)?;
                self.val_map.insert(*result, old);
                Ok(())
            }
            LirInst::AtomicCas {
                result,
                ty,
                ptr,
                expected_ptr,
                desired,
                succ_sem,
                fail_sem,
            } => {
                self.val_types.insert(
                    *result,
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                );
                let p = self.resolve_lir_ptr(ptr)?;
                let ep = self.resolve_lir_ptr(expected_ptr)?;
                let des = self.eval_val(*desired)?;
                let rc = self.emit_atomic_cas(&p, &ep, ty, des, *succ_sem, *fail_sem)?;
                self.val_map.insert(*result, rc);
                Ok(())
            }
            LirInst::MemCopy {
                dst,
                src,
                len,
                is_memmove,
            } => {
                let dp = self.resolve_lir_ptr(dst)?;
                let sp = self.resolve_lir_ptr(src)?;
                let dst_align4 = is_word_aligned(dst.align_mul, dst.align_off);
                let src_align4 = is_word_aligned(src.align_mul, src.align_off);
                self.emit_memcopy(&dp, &sp, *len, *is_memmove, dst_align4, src_align4)
            }
            LirInst::MemSet { dst, byte_val, len } => {
                let dp = self.resolve_lir_ptr(dst)?;
                let dst_align4 = is_word_aligned(dst.align_mul, dst.align_off);
                self.emit_memset(&dp, *byte_val, *len, dst_align4)
            }
            LirInst::MathOp {
                result,
                ty,
                op,
                args,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_math_op(ty, *op, args)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::ReadBuiltin {
                result,
                ty,
                builtin,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_read_builtin(*builtin, ty)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::ReadFuncConst {
                result,
                ty,
                spec_id,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_read_func_const(*spec_id, ty)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Fence => {
                self.emit_fence();
                Ok(())
            }
            LirInst::Gep {
                result,
                base,
                source_elem_ty,
                source_elem_size,
                indices,
            } => {
                self.val_types
                    .insert(*result, LirType::Ptr { space: base.space });
                let bp = self.resolve_lir_ptr(base)?;
                let np = if let Some(small) =
                    self.try_emit_small_space_gep(&bp, source_elem_ty, *source_elem_size, indices)?
                {
                    small
                } else if let Some(push) = self.try_emit_push_ssbo_gep(
                    *result,
                    &bp,
                    source_elem_ty,
                    *source_elem_size,
                    indices,
                )? {
                    push
                } else {
                    let delta =
                        self.compute_gep_byte_delta(source_elem_ty, *source_elem_size, indices)?;
                    self.offset_ptr_dynamic(&bp, delta)
                };
                self.ptr_map.insert(*result, np);
                Ok(())
            }
            LirInst::ExtractElement {
                result,
                ty,
                vec,
                index,
            } => {
                self.val_types.insert(*result, ty.clone());
                let spv_ty = self.lower_type(ty)?;
                let vv = self.eval_val(*vec)?;
                let vec_ty = self.type_of_val(*vec);
                let vec_len = match &vec_ty {
                    LirType::Vec { len, .. } => u32::from(*len),
                    _ => 0,
                };
                let is_spv_vector = (2..=4).contains(&vec_len);
                let res = if let Some(ci) = self.const_u32_val(*index) {
                    if vec_len == 0 {
                        return Err(AirError::Unsupported(
                            "ExtractElement on non-vector operand".to_string(),
                        ));
                    }
                    if ci < vec_len {
                        let out = self.b.alloc_id();
                        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[spv_ty, out, vv, ci]);
                        out
                    } else {
                        self.b.const_null(spv_ty)
                    }
                } else if is_spv_vector {
                    let iv = self.eval_val(*index)?;
                    let out = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_VECTOR_EXTRACT_DYNAMIC,
                        &[spv_ty, out, vv, iv],
                    );
                    out
                } else if vec_len == 1 {
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[spv_ty, out, vv, 0]);
                    out
                } else if vec_len > 4 {
                    // Wide vectors (> 4 lanes) are lowered as OpTypeArray, so dynamic lane
                    // extraction must go through a function-local array and OpAccessChain.
                    let arr_spv_ty = self.lower_type(&vec_ty)?;
                    let ptr_arr = self.b.ty_ptr(SC_FUNCTION, arr_spv_ty);
                    let ptr_elem = self.b.ty_ptr(SC_FUNCTION, spv_ty);
                    let tmp_var = self.b.alloc_id();
                    push_inst(&mut self.vars, OP_VARIABLE, &[ptr_arr, tmp_var, SC_FUNCTION]);
                    push_inst(&mut self.body, OP_STORE, &[tmp_var, vv]);
                    let iv_raw = self.eval_val(*index)?;
                    let iv_u32 = self.coerce_int_to_u32(iv_raw, *index)?;
                    let ty_bool = self.b.ty_bool();
                    let ty_u32 = self.b.ty_u32();
                    let c_len = self.b.const_u32(vec_len);
                    let c_zero = self.b.const_u32(0);
                    let in_bounds = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_U_LESS_THAN,
                        &[ty_bool, in_bounds, iv_u32, c_len],
                    );
                    let clamped_idx = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SELECT,
                        &[ty_u32, clamped_idx, in_bounds, iv_u32, c_zero],
                    );
                    let elem_ptr = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_elem, elem_ptr, tmp_var, clamped_idx],
                    );
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, elem_ptr]);
                    out
                } else {
                    return Err(AirError::Unsupported(
                        "ExtractElement on empty or non-vector operand".to_string(),
                    ));
                };
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::InsertElement {
                result,
                ty,
                vec,
                elem,
                index,
            } => {
                self.val_types.insert(*result, ty.clone());
                let spv_ty = self.lower_type(ty)?;
                let vv = self.eval_val(*vec)?;
                let ev = self.eval_val(*elem)?;
                let (elem_ty, vec_len) = match ty {
                    LirType::Vec { elem, len } => (elem.as_ref().clone(), u32::from(*len)),
                    _ => {
                        return Err(AirError::Unsupported(
                            "InsertElement on non-vector type".to_string(),
                        ));
                    }
                };
                let is_spv_vector = (2..=4).contains(&vec_len);
                let res = if let Some(ci) = self.const_u32_val(*index) {
                    if vec_len == 0 {
                        return Err(AirError::Unsupported(
                            "InsertElement on zero-length vector".to_string(),
                        ));
                    }
                    if ci < vec_len {
                        let out = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_INSERT,
                            &[spv_ty, out, ev, vv, ci],
                        );
                        out
                    } else {
                        vv
                    }
                } else if is_spv_vector {
                    let iv = self.eval_val(*index)?;
                    let out = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_VECTOR_INSERT_DYNAMIC,
                        &[spv_ty, out, vv, ev, iv],
                    );
                    out
                } else if vec_len == 1 {
                    let out = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_INSERT,
                        &[spv_ty, out, ev, vv, 0],
                    );
                    out
                } else if vec_len > 4 {
                    // Wide vectors (> 4 lanes) are lowered as OpTypeArray, so dynamic lane
                    // insertion must store into a function-local array via OpAccessChain.
                    let elem_spv_ty = self.lower_type(&elem_ty)?;
                    let ptr_arr = self.b.ty_ptr(SC_FUNCTION, spv_ty);
                    let ptr_elem = self.b.ty_ptr(SC_FUNCTION, elem_spv_ty);
                    let tmp_var = self.b.alloc_id();
                    push_inst(&mut self.vars, OP_VARIABLE, &[ptr_arr, tmp_var, SC_FUNCTION]);
                    push_inst(&mut self.body, OP_STORE, &[tmp_var, vv]);
                    let iv_raw = self.eval_val(*index)?;
                    let iv_u32 = self.coerce_int_to_u32(iv_raw, *index)?;
                    let ty_bool = self.b.ty_bool();
                    let c_len = self.b.const_u32(vec_len);
                    let in_bounds = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_U_LESS_THAN,
                        &[ty_bool, in_bounds, iv_u32, c_len],
                    );
                    let lbl_then = self.b.alloc_id();
                    let lbl_merge = self.b.alloc_id();
                    push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                    push_inst(
                        &mut self.body,
                        OP_BRANCH_CONDITIONAL,
                        &[in_bounds, lbl_then, lbl_merge],
                    );
                    push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                    let elem_ptr = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_ACCESS_CHAIN,
                        &[ptr_elem, elem_ptr, tmp_var, iv_u32],
                    );
                    push_inst(&mut self.body, OP_STORE, &[elem_ptr, ev]);
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                    let out = self.b.alloc_id();
                    push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, tmp_var]);
                    out
                } else {
                    return Err(AirError::Unsupported(
                        "InsertElement on zero-length vector".to_string(),
                    ));
                };
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::ShuffleVector {
                result,
                ty,
                v1,
                v2,
                mask,
            } => {
                self.val_types.insert(*result, ty.clone());
                let spv_ty = self.lower_type(ty)?;
                let a = self.eval_val(*v1)?;
                let b_val = self.eval_val(*v2)?;
                let (elem_ty, res_len) = match ty {
                    LirType::Vec { elem, len } => (elem.as_ref().clone(), *len as usize),
                    _ => (ty.clone(), 1),
                };
                let v1_len = match self.type_of_val(*v1) {
                    LirType::Vec { len, .. } => len as usize,
                    _ => 0,
                };
                let v2_len = match self.type_of_val(*v2) {
                    LirType::Vec { len, .. } => len as usize,
                    _ => 0,
                };
                let lanes = self.extract_shuffle_mask(*mask, res_len)?;
                let res = self.b.alloc_id();
                if (2..=4).contains(&res_len)
                    && (2..=4).contains(&v1_len)
                    && (2..=4).contains(&v2_len)
                {
                    let mut ops = vec![spv_ty, res, a, b_val];
                    ops.extend(lanes);
                    push_inst(&mut self.body, OP_VECTOR_SHUFFLE, &ops);
                } else {
                    let elem_spv_ty = self.lower_type(&elem_ty)?;
                    let mut elems = Vec::with_capacity(res_len);
                    for &lane in lanes.iter().take(res_len) {
                        let idx = lane as usize;
                        if lane == 0xFFFF_FFFF {
                            elems.push(self.b.const_null(elem_spv_ty));
                        } else if idx < v1_len {
                            let e = self.b.alloc_id();
                            push_inst(
                                &mut self.body,
                                OP_COMPOSITE_EXTRACT,
                                &[elem_spv_ty, e, a, lane],
                            );
                            elems.push(e);
                        } else if idx - v1_len < v2_len {
                            let e = self.b.alloc_id();
                            push_inst(
                                &mut self.body,
                                OP_COMPOSITE_EXTRACT,
                                &[elem_spv_ty, e, b_val, (idx - v1_len) as u32],
                            );
                            elems.push(e);
                        } else {
                            elems.push(self.b.const_null(elem_spv_ty));
                        }
                    }
                    while elems.len() < res_len {
                        elems.push(self.b.const_null(elem_spv_ty));
                    }
                    let mut ops = vec![spv_ty, res];
                    ops.extend(elems);
                    push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                }
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::ExtractValue {
                result,
                ty,
                agg,
                indices,
            } => {
                self.val_types.insert(*result, ty.clone());
                if self.propagate_extract_value_ptrs(*result, *agg, indices, ty) {
                    return Ok(());
                }
                let spv_ty = self.lower_type(ty)?;
                let av = self.eval_val(*agg)?;
                let res = self.b.alloc_id();
                let mut ops = vec![spv_ty, res, av];
                ops.extend_from_slice(indices);
                push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &ops);
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::InsertValue {
                result,
                ty,
                agg,
                elem,
                indices,
            } => {
                self.val_types.insert(*result, ty.clone());
                self.propagate_insert_value_ptrs(*result, *agg, *elem, indices);
                let spv_ty = self.lower_type(ty)?;
                let av = self.eval_val(*agg)?;
                let ev = if self.ptr_map.contains_key(elem) && !self.val_map.contains_key(elem) {
                    self.b.const_u64(0)
                } else {
                    self.eval_val(*elem)?
                };
                let res = self.b.alloc_id();
                let mut ops = vec![spv_ty, res, ev, av];
                ops.extend_from_slice(indices);
                push_inst(&mut self.body, OP_COMPOSITE_INSERT, &ops);
                self.val_map.insert(*result, res);
                Ok(())
            }
            LirInst::Freeze { result, ty, val } => {
                self.val_types.insert(*result, ty.clone());
                if matches!(ty, LirType::Ptr { .. }) {
                    let p = self.resolve_ptr_val(*val)?;
                    self.ptr_map.insert(*result, p);
                } else {
                    let v = self.eval_val(*val)?;
                    self.val_map.insert(*result, v);
                }
                Ok(())
            }
            LirInst::Barrier { scope, flags } => {
                self.emit_barrier(*scope, *flags);
                Ok(())
            }
            LirInst::SubgroupOp {
                result,
                ty,
                scope,
                kind,
                args,
            } => {
                let v = self.emit_subgroup_op(ty, *scope, *kind, args)?;
                if let Some(r) = result {
                    self.val_types.insert(*r, ty.clone());
                    self.val_map.insert(*r, v);
                }
                Ok(())
            }
            LirInst::Phi { result, .. } => {
                let Some(&slot) = self.phi_slots.get(result) else {
                    return Ok(());
                };
                match slot {
                    PhiSlot::Value { var_id, spv_ty } => {
                        let v = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[spv_ty, v, var_id]);
                        self.val_map.insert(*result, v);
                    }
                    PhiSlot::PushSsboPtr {
                        var_id,
                        read_only,
                        kind,
                        v_off,
                    } => {
                        let ty_u64 = self.b.ty_u64();
                        let offset = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[ty_u64, offset, v_off]);
                        self.ptr_map.insert(
                            *result,
                            SpvPtrVal::PushSsbo {
                                var_id,
                                read_only,
                                kind,
                                offset: PushSsboOffset::BytesU64(offset),
                            },
                        );
                    }
                    PhiSlot::BufferPtr {
                        v_va,
                        v_len,
                        v_acc,
                        v_off,
                    } => {
                        let ty_u64 = self.b.ty_u64();
                        let ty_u32 = self.b.ty_u32();
                        let base_va = self.b.alloc_id();
                        let byte_len = self.b.alloc_id();
                        let access = self.b.alloc_id();
                        let offset = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[ty_u64, base_va, v_va]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u64, byte_len, v_len]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, access, v_acc]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u64, offset, v_off]);
                        self.ptr_map.insert(
                            *result,
                            SpvPtrVal::Buffer {
                                base_va,
                                byte_len,
                                access,
                                offset,
                            },
                        );
                    }
                    PhiSlot::DynTgPtr {
                        v_base,
                        v_len,
                        v_off,
                    } => {
                        let ty_u32 = self.b.ty_u32();
                        let tg_base = self.b.alloc_id();
                        let tg_len = self.b.alloc_id();
                        let offset = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, tg_base, v_base]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, tg_len, v_len]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, offset, v_off]);
                        self.ptr_map.insert(
                            *result,
                            SpvPtrVal::DynTg {
                                tg_base,
                                tg_len,
                                offset,
                            },
                        );
                    }
                    PhiSlot::TaggedPtr {
                        v_tag,
                        v_off,
                        candidates_idx,
                    } => {
                        let ty_u32 = self.b.ty_u32();
                        let tag = self.b.alloc_id();
                        let off = self.b.alloc_id();
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, tag, v_tag]);
                        push_inst(&mut self.body, OP_LOAD, &[ty_u32, off, v_off]);
                        self.ptr_map.insert(
                            *result,
                            SpvPtrVal::Tagged {
                                tag,
                                offset: off,
                                candidates_idx,
                            },
                        );
                    }
                }
                Ok(())
            }
            LirInst::PhiCopy { .. } => self.emit_phi_copies(std::slice::from_ref(inst)),
            LirInst::If {
                cond,
                then_blocks,
                else_blocks,
            } => {
                let c = self.eval_val(*cond)?;
                let lbl_then = self.b.alloc_id();
                let lbl_merge = self.b.alloc_id();
                let has_else = !else_blocks.is_empty();
                let lbl_else = if has_else {
                    self.b.alloc_id()
                } else {
                    lbl_merge
                };

                push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                push_inst(
                    &mut self.body,
                    OP_BRANCH_CONDITIONAL,
                    &[c, lbl_then, lbl_else],
                );

                push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
                let ts = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ts);
                self.block_terminated = false;
                self.emit_blocks(then_blocks)?;
                if !self.block_terminated {
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                }

                if has_else {
                    push_inst(&mut self.body, OP_LABEL, &[lbl_else]);
                    let es = self.next_scope_id;
                    self.next_scope_id += 1;
                    *self.scope_stack.last_mut().unwrap() = es;
                    self.block_terminated = false;
                    self.emit_blocks(else_blocks)?;
                    if !self.block_terminated {
                        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    }
                }
                self.scope_stack.pop();

                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                self.block_terminated = false;
                Ok(())
            }
            LirInst::Switch {
                cond,
                cases,
                default_blocks,
            } => {
                let cond_ty = self.type_of_val(*cond);
                let sel = self.eval_val(*cond)?;
                let (is_64bit, mask_bits) = match cond_ty {
                    LirType::Int { bits: 64, .. } => (true, u64::MAX),
                    LirType::Int { bits: 16, .. } => (false, 0xFFFFu64),
                    LirType::Int { bits: 8, .. } => (false, 0xFFu64),
                    _ => (false, 0xFFFF_FFFFu64),
                };
                let lbl_merge = self.b.alloc_id();
                let lbl_default = self.b.alloc_id();
                let mut case_lbls = Vec::with_capacity(cases.len());
                let mut sw_ops = vec![sel, lbl_default];
                for (vals, _) in cases {
                    let clbl = self.b.alloc_id();
                    case_lbls.push(clbl);
                    for &raw_v in vals {
                        let v = raw_v & mask_bits;
                        if is_64bit {
                            sw_ops.push(v as u32);
                            sw_ops.push((v >> 32) as u32);
                        } else {
                            sw_ops.push(v as u32);
                        }
                        sw_ops.push(clbl);
                    }
                }
                push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                push_inst(&mut self.body, OP_SWITCH, &sw_ops);

                let ss = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ss);
                for ((_, cblocks), clbl) in cases.iter().zip(case_lbls) {
                    push_inst(&mut self.body, OP_LABEL, &[clbl]);
                    let cs = self.next_scope_id;
                    self.next_scope_id += 1;
                    *self.scope_stack.last_mut().unwrap() = cs;
                    self.block_terminated = false;
                    self.emit_blocks(cblocks)?;
                    if !self.block_terminated {
                        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                    }
                }

                push_inst(&mut self.body, OP_LABEL, &[lbl_default]);
                let ds = self.next_scope_id;
                self.next_scope_id += 1;
                *self.scope_stack.last_mut().unwrap() = ds;
                self.block_terminated = false;
                self.emit_blocks(default_blocks)?;
                if !self.block_terminated {
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);
                }
                self.scope_stack.pop();

                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                self.block_terminated = false;
                Ok(())
            }
            LirInst::Loop { body, .. } => {
                let lbl_hdr = self.b.alloc_id();
                let lbl_body = self.b.alloc_id();
                let lbl_cont = self.b.alloc_id();
                let lbl_merge = self.b.alloc_id();

                push_inst(&mut self.body, OP_BRANCH, &[lbl_hdr]);
                push_inst(&mut self.body, OP_LABEL, &[lbl_hdr]);
                push_inst(&mut self.body, OP_LOOP_MERGE, &[lbl_merge, lbl_cont, 0]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_body]);

                push_inst(&mut self.body, OP_LABEL, &[lbl_body]);
                let ls = self.next_scope_id;
                self.next_scope_id += 1;
                self.scope_stack.push(ls);
                self.loop_stack.push(LoopTargets {
                    cont_lbl: lbl_cont,
                    merge_lbl: lbl_merge,
                });
                self.block_terminated = false;
                self.emit_blocks(body)?;
                self.loop_stack.pop();
                self.scope_stack.pop();
                if !self.block_terminated {
                    push_inst(&mut self.body, OP_BRANCH, &[lbl_cont]);
                }

                push_inst(&mut self.body, OP_LABEL, &[lbl_cont]);
                push_inst(&mut self.body, OP_BRANCH, &[lbl_hdr]);

                push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
                self.block_terminated = false;
                Ok(())
            }
            LirInst::Break => {
                if let Some(top) = self.loop_stack.last().copied() {
                    push_inst(&mut self.body, OP_BRANCH, &[top.merge_lbl]);
                    self.block_terminated = true;
                }
                Ok(())
            }
            LirInst::Continue => {
                if let Some(top) = self.loop_stack.last().copied() {
                    push_inst(&mut self.body, OP_BRANCH, &[top.cont_lbl]);
                    self.block_terminated = true;
                }
                Ok(())
            }
            LirInst::Return { val } => {
                if self.func.is_entry {
                    self.emit_stage_return(*val)?;
                } else if matches!(self.func.ret_ty, LirType::Void) {
                    push_inst(&mut self.body, OP_RETURN, &[]);
                } else {
                    let rv = match val {
                        Some(v) => self.eval_val(*v)?,
                        None => {
                            let rty = self.lower_type(&self.func.ret_ty.clone())?;
                            self.b.const_null(rty)
                        }
                    };
                    push_inst(&mut self.body, OP_RETURN_VALUE, &[rv]);
                }
                self.block_terminated = true;
                Ok(())
            }
            LirInst::Unreachable => {
                push_inst(&mut self.body, OP_UNREACHABLE, &[]);
                self.block_terminated = true;
                Ok(())
            }
            LirInst::Discard => {
                self.emit_discard()?;
                self.block_terminated = true;
                Ok(())
            }
            LirInst::Derivative {
                result,
                ty,
                axis,
                ctrl,
                val,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_derivative(ty, *axis, *ctrl, *val)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::TexSample {
                result,
                ty,
                tex,
                sampler,
                coord,
                array_index,
                depth_ref,
                const_offset,
                lod,
                gather_comp,
                ..
            } => {
                let v = self.emit_tex_sample(
                    ty,
                    tex,
                    sampler,
                    *coord,
                    *array_index,
                    *depth_ref,
                    const_offset.as_deref(),
                    *lod,
                    *gather_comp,
                )?;
                if let Some(r) = result {
                    self.val_types.insert(*r, ty.clone());
                    self.val_map.insert(*r, v);
                }
                Ok(())
            }
            LirInst::TexRead {
                result,
                ty,
                tex,
                coord,
                array_index,
                lod,
                sample,
                ..
            } => {
                let v = self.emit_tex_read(ty, tex, *coord, *array_index, *lod, *sample)?;
                if let Some(r) = result {
                    self.val_types.insert(*r, ty.clone());
                    self.val_map.insert(*r, v);
                }
                Ok(())
            }
            LirInst::TexWrite {
                tex,
                coord,
                array_index,
                val,
            } => self.emit_tex_write(tex, *coord, *array_index, *val),
            LirInst::TexQuery {
                result,
                ty,
                tex,
                kind,
                lod,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_tex_query(ty, tex, *kind, *lod)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Call {
                result,
                ty,
                callee_idx,
                args,
            } => self.emit_helper_call(*callee_idx, *result, ty, args),
            LirInst::VftCall { .. } => Err(AirError::Unsupported(
                "unexpanded VftCall reached direct SPIR-V BDA emitter".to_string(),
            )),
            LirInst::RayQueryInit { .. }
            | LirInst::RayQueryProceed { .. }
            | LirInst::RayQueryConfirm { .. }
            | LirInst::RayQueryTerminate { .. }
            | LirInst::RayQueryGet { .. } => self.emit_ray_query_inst(inst),
            LirInst::MatrixFill { .. }
            | LirInst::MatrixLoad { .. }
            | LirInst::MatrixStore { .. }
            | LirInst::MatrixMad { .. } => self.emit_matrix_inst(inst),
        }
    }
}
