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
    lir_type_layout, AirLowerOptions, LirBinding, LirBlock, LirFunc, LirInst, LirParamKind,
    LirProgram, LirType, LirValId, LocalId, PtrSpace, RootId, StorageElemKind,
};

use crate::emit_helpers::{serialize_lir_const_words, spv_inst_def_id};
use crate::push_ssbo::declare_push_ssbo_var;
use crate::root_block::{LoadedPushRoot, RootPushBlock};
use crate::spv::{
    push_inst, Id, SpvBuilder, BI_WORKGROUP_SIZE, DEC_BUILTIN, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_EXTRACT, OP_COMPOSITE_INSERT, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_LOAD,
    OP_LOOP_MERGE, OP_RETURN, OP_SELECT, OP_SELECTION_MERGE, OP_STORE, OP_SWITCH, OP_UNREACHABLE,
    OP_VARIABLE, OP_VECTOR_EXTRACT_DYNAMIC, OP_VECTOR_INSERT_DYNAMIC, OP_VECTOR_SHUFFLE,
    SC_FUNCTION, SC_PRIVATE, SC_WORKGROUP,
};

/// Tracked pointer value in `air2-spirv`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SpvPtrVal {
    PushSsbo {
        var_id: Id,
        read_only: bool,
        elem_kind: StorageElemKind,
        offset: Id,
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
        elem_kind: StorageElemKind,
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
struct LoopTargets {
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
    pub(crate) caps: &'a TargetCaps,
    pub(crate) options: &'a AirLowerOptions,
    pub(crate) root_push: RootPushBlock,
    pub(crate) loaded_root: LoadedPushRoot,
    pub(crate) dyn_tg_var: Option<Id>,
    pub(crate) dyn_tg_total_words: Option<Id>,
    pub(crate) dyn_tg_total_bytes: Option<Id>,
    pub(crate) workgroup_size_const: Id,

    pub(crate) vars: Vec<u32>,
    pub(crate) body: Vec<u32>,

    pub(crate) func: &'a LirFunc,
    pub(crate) val_map: HashMap<LirValId, Id>,
    pub(crate) val_types: HashMap<LirValId, LirType>,
    pub(crate) ptr_map: HashMap<LirValId, SpvPtrVal>,
    pub(crate) tagged_ptr_sets: Vec<Vec<SpvPtrVal>>,
    pub(crate) escaped_val_vars: HashMap<LirValId, (Id, Id)>,
    pub(crate) val_def_scope: HashMap<LirValId, u32>,
    pub(crate) scope_stack: Vec<u32>,
    next_scope_id: u32,
    pub(crate) phi_slots: HashMap<LirValId, PhiSlot>,
    pub(crate) local_vars: HashMap<LocalId, (Id, u32)>,
    pub(crate) global_ptrs: HashMap<RootId, SpvPtrVal>,
    pub(crate) builtin_vars: HashMap<AirBuiltin, Id>,
    pub(crate) fc_spec_ids: HashMap<u32, Id>,
    // Pointer-identity caches for Arc-shared composites; strong Arc handles are stored in values
    // so cached addresses remain valid for the entire FuncEmitCtx lifetime.
    pub(crate) spv_type_cache: HashMap<FastSpvTypePtr, (LirType, Id)>,
    pub(crate) struct_field_offsets: HashMap<StructOffsetKey, StructOffsetEntry>,
    loop_stack: Vec<LoopTargets>,
    block_terminated: bool,
}

/// Emit a complete Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V binary from a canonical [`LirProgram`].
pub fn emit_spirv_bda_module(
    program: &LirProgram,
    caps: &TargetCaps,
    options: &AirLowerOptions,
) -> Result<Vec<u32>, AirError> {
    if program.stage != ShaderStageKind::Compute {
        return Err(AirError::Unsupported(format!(
            "direct SPIR-V BDA emitter currently supports compute shaders only (got {:?})",
            program.stage
        )));
    }
    let entry_func = program
        .funcs
        .iter()
        .find(|f| f.is_entry)
        .ok_or_else(|| AirError::Lower("LIR program has no entry function".to_string()))?;

    let mut b = SpvBuilder::new(&program.entry_point);
    let ty_void = b.ty_void();
    let ty_u32 = b.ty_u32();

    // Specialization constants for LocalSizeId (base, base+1, base+2) + optional TG pool (base+3).
    // Automatically shift base above any colliding Metal function_constant SpecIds.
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
    let wg_def = [
        program.workgroup_size[0].max(1),
        program.workgroup_size[1].max(1),
        program.workgroup_size[2].max(1),
    ];
    let spec_lx = b.spec_const_u32(ls_base, wg_def[0]);
    let spec_ly = b.spec_const_u32(ls_base + 1, wg_def[1]);
    let spec_lz = b.spec_const_u32(ls_base + 2, wg_def[2]);
    let ty_uv3 = b.ty_vec(ty_u32, 3);
    let workgroup_size_const = b.spec_const_composite(ty_uv3, &[spec_lx, spec_ly, spec_lz]);
    b.decorate(workgroup_size_const, DEC_BUILTIN, &[BI_WORKGROUP_SIZE]);

    // PushConstant Root Block descriptor.
    let root_push = RootPushBlock::declare(&mut b);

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
    b.set_local_size_id(entry_fn_id, spec_lx, spec_ly, spec_lz);
    b.name(entry_fn_id, &program.entry_point);

    let mut vars = Vec::new();
    let mut body = Vec::new();
    let loaded_root = root_push.emit_load_push_root(&mut b, &mut body);
    let dyn_tg_total_bytes = match dyn_tg_default_bytes {
        Some(def_b) => {
            let c_def = b.const_u32(def_b);
            Some(root_push.emit_load_tg_total_bytes(&mut b, &mut vars, &mut body, loaded_root, c_def))
        }
        None => None,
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

    let mut ctx = FuncEmitCtx {
        b: &mut b,
        caps,
        options,
        root_push,
        loaded_root,
        dyn_tg_var,
        dyn_tg_total_words,
        dyn_tg_total_bytes,
        workgroup_size_const,
        vars,
        body,
        func: entry_func,
        val_map: HashMap::new(),
        val_types: HashMap::new(),
        ptr_map: global_val_ptrs,
        tagged_ptr_sets: vec![Vec::new()],
        escaped_val_vars: HashMap::new(),
        val_def_scope: HashMap::new(),
        scope_stack: vec![0],
        next_scope_id: 1,
        phi_slots: HashMap::new(),
        local_vars: HashMap::new(),
        global_ptrs,
        builtin_vars: HashMap::new(),
        fc_spec_ids: HashMap::new(),
        spv_type_cache: HashMap::new(),
        struct_field_offsets: HashMap::new(),
        loop_stack: Vec::new(),
        block_terminated: false,
    };

    // Seed entry parameters (builtins, buffer BDA descriptors, dynamic TG slots).
    for param in &entry_func.params {
        ctx.val_types.insert(param.value, param.ty.clone());
        match &param.kind {
            LirParamKind::Builtin(bi) => {
                let v = ctx.emit_read_builtin(*bi, &param.ty)?;
                ctx.val_map.insert(param.value, v);
            }
            LirParamKind::Binding(root) => {
                if let Some(bind) = root_to_binding.get(root).copied() {
                    if bind.push_ssbo_eligible && ctx.caps.has_robust_buffer_access2 {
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
                            bind.elem_kind,
                        );
                        let c0 = ctx.b.const_u64(0);
                        ctx.ptr_map.insert(
                            param.value,
                            SpvPtrVal::PushSsbo {
                                var_id,
                                read_only: bind.read_only,
                                elem_kind: bind.elem_kind,
                                offset: c0,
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
                let c0 = ctx.b.const_u32(0);
                ctx.ptr_map.insert(
                    param.value,
                    SpvPtrVal::DynTg {
                        tg_base: desc.tg_base,
                        tg_len: desc.tg_len,
                        offset: c0,
                    },
                );
            }
            LirParamKind::DisabledFc => {
                ctx.ptr_map.insert(param.value, SpvPtrVal::Null);
            }
            _ => {
                let spv_ty = ctx.lower_type(&param.ty)?;
                let z = ctx.b.const_null(spv_ty);
                ctx.val_map.insert(param.value, z);
            }
        }
    }

    // Pre-register function-local allocas, PHI slots, shared tagged pointer pool, and escaped spill vars.
    let push_ssbo_phis = ctx.find_push_ssbo_phis(&entry_func.blocks);
    ctx.preallocate_allocas_and_phis(&entry_func.blocks, &push_ssbo_phis)?;
    ctx.populate_shared_tagged_ptr_pool();
    ctx.preallocate_escaped_val_vars(&entry_func.blocks)?;

    // Emit structured function body.
    ctx.emit_blocks(&entry_func.blocks)?;
    if !ctx.block_terminated {
        push_inst(&mut ctx.body, OP_RETURN, &[]);
    }

    // Assemble function words: OpFunction + entry label + OpVariables + body + OpFunctionEnd.
    let entry_lbl = ctx.b.alloc_id();
    let mut fn_words = Vec::with_capacity(8 + ctx.vars.len() + ctx.body.len());
    push_inst(&mut fn_words, OP_FUNCTION, &[ty_void, entry_fn_id, 0, fn_ty]);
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
            LirType::Matrix8x8 { .. } => Err(AirError::Unsupported(
                "8x8 matrix value is not yet lowered by direct SPIR-V BDA".to_string(),
            )),
        }
    }

    fn preallocate_allocas_and_phis(
        &mut self,
        blocks: &[LirBlock],
        push_ssbo_phis: &HashMap<LirValId, (Id, bool, StorageElemKind)>,
    ) -> Result<(), AirError> {
        for bb in blocks {
            for inst in &bb.insts {
                match inst {
                    LirInst::Alloca {
                        result,
                        local,
                        elem_ty,
                        count,
                    } => {
                        let (es, _) = lir_type_layout(elem_ty);
                        let n = self.const_u32_val(*count).unwrap_or(1).max(1);
                        let byte_size = es.saturating_mul(n).max(4);
                        let words = byte_size.div_ceil(4).max(1);
                        let ty_u32 = self.b.ty_u32();
                        let c_len = self.b.const_u32(words);
                        let arr_ty = self.b.ty_array(ty_u32, c_len);
                        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, arr_ty);
                        let var_id = self.b.alloc_id();
                        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, var_id, SC_FUNCTION]);
                        self.local_vars.insert(*local, (var_id, byte_size));
                        let c0 = self.b.const_u32(0);
                        self.ptr_map.insert(
                            *result,
                            SpvPtrVal::Local {
                                var_id,
                                byte_size,
                                offset: c0,
                            },
                        );
                    }
                    LirInst::Phi { result, ty, .. } => {
                        self.val_types.insert(*result, ty.clone());
                        if let LirType::Ptr { space } = ty {
                            let use_buf_ptr = match space {
                                PtrSpace::Device => true,
                                PtrSpace::Constant => !self.phi_uses_private_const(*result),
                                _ => false,
                            };
                            let slot = if let Some(&(var_id, read_only, elem_kind)) =
                                push_ssbo_phis.get(result)
                            {
                                let ty_u64 = self.b.ty_u64();
                                let p64 = self.b.ty_ptr(SC_FUNCTION, ty_u64);
                                let v_off = self.b.alloc_id();
                                let z64 = self.b.const_u64(0);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p64, v_off, SC_FUNCTION]);
                                push_inst(&mut self.body, OP_STORE, &[v_off, z64]);
                                PhiSlot::PushSsboPtr {
                                    var_id,
                                    read_only,
                                    elem_kind,
                                    v_off,
                                }
                            } else if use_buf_ptr {
                                let ty_u64 = self.b.ty_u64();
                                let ty_u32 = self.b.ty_u32();
                                let p64 = self.b.ty_ptr(SC_FUNCTION, ty_u64);
                                let p32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
                                let v_va = self.b.alloc_id();
                                let v_len = self.b.alloc_id();
                                let v_acc = self.b.alloc_id();
                                let v_off = self.b.alloc_id();
                                let z64 = self.b.const_u64(0);
                                let z32 = self.b.const_u32(0);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p64, v_va, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p64, v_len, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_acc, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p64, v_off, SC_FUNCTION]);
                                push_inst(&mut self.body, OP_STORE, &[v_va, z64]);
                                push_inst(&mut self.body, OP_STORE, &[v_len, z64]);
                                push_inst(&mut self.body, OP_STORE, &[v_acc, z32]);
                                push_inst(&mut self.body, OP_STORE, &[v_off, z64]);
                                PhiSlot::BufferPtr {
                                    v_va,
                                    v_len,
                                    v_acc,
                                    v_off,
                                }
                            } else if *space == PtrSpace::Workgroup
                                && self.dyn_tg_var.is_some()
                                && !self.global_ptrs.values().any(|gp| {
                                    matches!(gp, SpvPtrVal::StaticWg { .. })
                                })
                            {
                                let ty_u32 = self.b.ty_u32();
                                let p32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
                                let v_base = self.b.alloc_id();
                                let v_len = self.b.alloc_id();
                                let v_off = self.b.alloc_id();
                                let z32 = self.b.const_u32(0);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_base, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_len, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_off, SC_FUNCTION]);
                                push_inst(&mut self.body, OP_STORE, &[v_base, z32]);
                                push_inst(&mut self.body, OP_STORE, &[v_len, z32]);
                                push_inst(&mut self.body, OP_STORE, &[v_off, z32]);
                                PhiSlot::DynTgPtr {
                                    v_base,
                                    v_len,
                                    v_off,
                                }
                            } else {
                                let ty_u32 = self.b.ty_u32();
                                let p32 = self.b.ty_ptr(SC_FUNCTION, ty_u32);
                                let v_tag = self.b.alloc_id();
                                let v_off = self.b.alloc_id();
                                let c_none = self.b.const_u32(u32::MAX);
                                let z32 = self.b.const_u32(0);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_tag, SC_FUNCTION]);
                                push_inst(&mut self.vars, OP_VARIABLE, &[p32, v_off, SC_FUNCTION]);
                                push_inst(&mut self.body, OP_STORE, &[v_tag, c_none]);
                                push_inst(&mut self.body, OP_STORE, &[v_off, z32]);
                                PhiSlot::TaggedPtr {
                                    v_tag,
                                    v_off,
                                    candidates_idx: 0,
                                }
                            };
                            self.phi_slots.insert(*result, slot);
                        } else {
                            let spv_ty = self.lower_type(ty)?;
                            let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
                            let var_id = self.b.alloc_id();
                            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, var_id, SC_FUNCTION]);
                            let c0 = self.b.const_null(spv_ty);
                            push_inst(&mut self.body, OP_STORE, &[var_id, c0]);
                            self.phi_slots
                                .insert(*result, PhiSlot::Value { var_id, spv_ty });
                        }
                    }
                    LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        self.preallocate_allocas_and_phis(then_blocks, push_ssbo_phis)?;
                        self.preallocate_allocas_and_phis(else_blocks, push_ssbo_phis)?;
                    }
                    LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        for (_, cb) in cases {
                            self.preallocate_allocas_and_phis(cb, push_ssbo_phis)?;
                        }
                        self.preallocate_allocas_and_phis(default_blocks, push_ssbo_phis)?;
                    }
                    LirInst::Loop { body, .. } => {
                        self.preallocate_allocas_and_phis(body, push_ssbo_phis)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn emit_blocks(&mut self, blocks: &[LirBlock]) -> Result<(), AirError> {
        for bb in blocks {
            if self.block_terminated {
                break;
            }
            // Handle parallel PhiCopy blocks cleanly so cyclic swaps never clobber sources.
            if !bb.insts.is_empty()
                && bb.insts.iter().all(|i| matches!(i, LirInst::PhiCopy { .. }))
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

    fn emit_phi_copies(&mut self, insts: &[LirInst]) -> Result<(), AirError> {
        enum Pending {
            Val(Id, Id),
            Buf(Id, Id, Id, Id, Id, Id, Id, Id),
            Tg(Id, Id, Id, Id, Id, Id),
            Tagged(Id, Id, Id, Id),
        }
        let mut pending = Vec::with_capacity(insts.len());
        for inst in insts {
            let LirInst::PhiCopy { dst, src } = *inst else {
                continue;
            };
            let Some(&slot) = self.phi_slots.get(&dst) else {
                continue;
            };
            match slot {
                PhiSlot::Value { var_id, .. } => {
                    let sv = self.eval_val(src)?;
                    pending.push(Pending::Val(var_id, sv));
                }
                PhiSlot::PushSsboPtr { v_off, .. } => {
                    let p = self.resolve_ptr_val(src)?;
                    let off = if let SpvPtrVal::PushSsbo { offset, .. } = p {
                        offset
                    } else {
                        self.b.const_u64(0)
                    };
                    pending.push(Pending::Val(v_off, off));
                }
                PhiSlot::BufferPtr {
                    v_va,
                    v_len,
                    v_acc,
                    v_off,
                } => {
                    let p = self.resolve_ptr_val(src)?;
                    if let SpvPtrVal::Buffer {
                        base_va,
                        byte_len,
                        access,
                        offset,
                    } = p
                    {
                        pending.push(Pending::Buf(
                            v_va, v_len, v_acc, v_off, base_va, byte_len, access, offset,
                        ));
                    } else {
                        let z64 = self.b.const_u64(0);
                        let z32 = self.b.const_u32(0);
                        pending.push(Pending::Buf(v_va, v_len, v_acc, v_off, z64, z64, z32, z64));
                    }
                }
                PhiSlot::DynTgPtr {
                    v_base,
                    v_len,
                    v_off,
                } => {
                    let p = self.resolve_ptr_val(src)?;
                    if let SpvPtrVal::DynTg {
                        tg_base,
                        tg_len,
                        offset,
                    } = p
                    {
                        pending.push(Pending::Tg(v_base, v_len, v_off, tg_base, tg_len, offset));
                    } else {
                        let z32 = self.b.const_u32(0);
                        pending.push(Pending::Tg(v_base, v_len, v_off, z32, z32, z32));
                    }
                }
                PhiSlot::TaggedPtr { v_tag, v_off, .. } => {
                    let p = self.resolve_ptr_val(src)?;
                    let (tag_id, off_id) = self.encode_tagged_pair(p);
                    pending.push(Pending::Tagged(v_tag, v_off, tag_id, off_id));
                }
            }
        }
        for p in pending {
            match p {
                Pending::Val(var, val) => {
                    push_inst(&mut self.body, OP_STORE, &[var, val]);
                }
                Pending::Tagged(v_tag, v_off, tag, off) => {
                    push_inst(&mut self.body, OP_STORE, &[v_tag, tag]);
                    push_inst(&mut self.body, OP_STORE, &[v_off, off]);
                }
                Pending::Buf(v_va, v_len, v_acc, v_off, va, len, acc, off) => {
                    push_inst(&mut self.body, OP_STORE, &[v_va, va]);
                    push_inst(&mut self.body, OP_STORE, &[v_len, len]);
                    push_inst(&mut self.body, OP_STORE, &[v_acc, acc]);
                    push_inst(&mut self.body, OP_STORE, &[v_off, off]);
                }
                Pending::Tg(v_b, v_l, v_o, b_id, l_id, o_id) => {
                    push_inst(&mut self.body, OP_STORE, &[v_b, b_id]);
                    push_inst(&mut self.body, OP_STORE, &[v_l, l_id]);
                    push_inst(&mut self.body, OP_STORE, &[v_o, o_id]);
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
                    && matches!(op, air2_lower::LirCastOp::BitCast | air2_lower::LirCastOp::AddrSpaceCast)
                {
                    let p = self.resolve_ptr_val(*operand)?;
                    self.ptr_map.insert(*result, p);
                    return Ok(());
                }
                let src_ty = self.type_of_val(*operand);
                let o = self.eval_val(*operand)?;
                let v = self.emit_cast(ty, &src_ty, *op, o)?;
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
            } => {
                self.val_types.insert(*result, ty.clone());
                let p = self.resolve_lir_ptr(ptr)?;
                let v = self.emit_load(&p, ty, *align, ptr.align_mul, *atomic)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::Store {
                ptr,
                val,
                align,
                atomic,
            } => {
                let p = self.resolve_lir_ptr(ptr)?;
                let vty = self.type_of_val(*val);
                let v = self.eval_val(*val)?;
                self.emit_store(&p, &vty, v, *align, ptr.align_mul, *atomic)
            }
            LirInst::AtomicRmw {
                result,
                ty,
                op,
                ptr,
                val,
            } => {
                self.val_types.insert(*result, ty.clone());
                let p = self.resolve_lir_ptr(ptr)?;
                let v = self.eval_val(*val)?;
                let old = self.emit_atomic_rmw(&p, ty, *op, v)?;
                self.val_map.insert(*result, old);
                Ok(())
            }
            LirInst::AtomicCas {
                result,
                ty,
                ptr,
                expected_ptr,
                desired,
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
                let rc = self.emit_atomic_cas(&p, &ep, ty, des)?;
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
                self.emit_memcopy(&dp, &sp, *len, *is_memmove)
            }
            LirInst::MemSet { dst, byte_val, len } => {
                let dp = self.resolve_lir_ptr(dst)?;
                self.emit_memset(&dp, *byte_val, *len)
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
                self.val_types.insert(*result, LirType::Ptr { space: base.space });
                let bp = self.resolve_lir_ptr(base)?;
                let delta = self.compute_gep_byte_delta(source_elem_ty, *source_elem_size, indices)?;
                let np = self.offset_ptr_dynamic(&bp, delta);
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
                let res = self.b.alloc_id();
                if let Some(ci) = self.const_u32_val(*index) {
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[spv_ty, res, vv, ci]);
                } else {
                    let iv = self.eval_val(*index)?;
                    push_inst(
                        &mut self.body,
                        OP_VECTOR_EXTRACT_DYNAMIC,
                        &[spv_ty, res, vv, iv],
                    );
                }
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
                let res = self.b.alloc_id();
                if let Some(ci) = self.const_u32_val(*index) {
                    push_inst(&mut self.body, OP_COMPOSITE_INSERT, &[spv_ty, res, ev, vv, ci]);
                } else {
                    let iv = self.eval_val(*index)?;
                    push_inst(
                        &mut self.body,
                        OP_VECTOR_INSERT_DYNAMIC,
                        &[spv_ty, res, vv, ev, iv],
                    );
                }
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
                let res_len = match ty {
                    LirType::Vec { len, .. } => *len as usize,
                    _ => 1,
                };
                let lanes = self.extract_shuffle_mask(*mask, res_len)?;
                let res = self.b.alloc_id();
                let mut ops = vec![spv_ty, res, a, b_val];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_VECTOR_SHUFFLE, &ops);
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
                let spv_ty = self.lower_type(ty)?;
                let av = self.eval_val(*agg)?;
                let ev = self.eval_val(*elem)?;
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
                        elem_kind,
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
                                elem_kind,
                                offset,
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
                let lbl_else = if has_else { self.b.alloc_id() } else { lbl_merge };

                push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
                push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[c, lbl_then, lbl_else]);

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
            LirInst::Return { .. } => {
                push_inst(&mut self.body, OP_RETURN, &[]);
                self.block_terminated = true;
                Ok(())
            }
            LirInst::Unreachable => {
                push_inst(&mut self.body, OP_UNREACHABLE, &[]);
                self.block_terminated = true;
                Ok(())
            }
            LirInst::Discard => Err(AirError::Unsupported(
                "fragment discard is unsupported in compute SPIR-V BDA".to_string(),
            )),
            LirInst::Call { .. } => Err(AirError::Unsupported(
                "non-inlined helper calls are not yet lowered in direct SPIR-V BDA".to_string(),
            )),
        }
    }
}
