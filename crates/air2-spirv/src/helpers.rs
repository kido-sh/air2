// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Outlined helper function (`OpFunction` / `OpFunctionCall`) emission and
//! pointer-bearing aggregate (`InsertValue` / `ExtractValue`) tracking for `air2-spirv`.

use std::collections::HashMap;

use air2_core::air_ir::AirBuiltin;
use air2_core::caps::TargetCaps;
use air2_core::error::AirError;
use air2_lower::{
    lir_type_layout, AirLowerOptions, LirBlock, LirConst, LirFunc, LirInst, LirProgram, LirType,
    LirValId, PtrSpace, PushSsboKind, RootId,
};

use crate::emit::{FuncEmitCtx, PhiSlot, SpvPtrVal};
use crate::graphics::StageOutputPlan;
use crate::guest_va::func_uses_guest_va;
use crate::push_ssbo_gep::{collect_push_ssbo_gep_uses, PushSsboOffset};
use crate::root_block::{LoadedPushRoot, RootPushBlock};
use crate::spv::{
    push_inst, Id, SpvBuilder, OP_FUNCTION, OP_FUNCTION_CALL, OP_FUNCTION_END,
    OP_FUNCTION_PARAMETER, OP_LABEL, OP_RETURN, OP_RETURN_VALUE, OP_STORE, OP_VARIABLE,
    SC_FUNCTION,
};
use crate::textures::{DeclaredSampler, DeclaredTexture};

/// Pointer/value parameter specialization binding for an outlined SPIR-V helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HelperArgSpec {
    Value,
    PushSsbo {
        var_id: Id,
        read_only: bool,
        kind: PushSsboKind,
    },
    Buffer,
    DynTg,
    StaticWg {
        var_id: Id,
        byte_size: u32,
    },
    PrivateConst {
        var_id: Id,
        byte_size: u32,
    },
    Local {
        byte_size: u32,
    },
    Texture {
        var_id: Id,
        tex_idx: u32,
    },
    Sampler {
        var_id: Id,
        samp_idx: u32,
    },
    Tagged {
        candidates_idx: u32,
    },
    Null,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HelperSpecKey {
    pub(crate) callee_idx: usize,
    pub(crate) args: Vec<HelperArgSpec>,
}

impl<'a> FuncEmitCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_helper(
        b: &'a mut SpvBuilder,
        program: &'a LirProgram,
        caps: &'a TargetCaps,
        options: &'a AirLowerOptions,
        root_push: RootPushBlock,
        loaded_root: LoadedPushRoot,
        va_resolver_fn: Option<(Id, Id)>,
        dyn_tg_var: Option<Id>,
        dyn_tg_total_words: Option<Id>,
        dyn_tg_total_bytes: Option<Id>,
        workgroup_size_const: Id,
        func: &'a LirFunc,
        val_map: HashMap<LirValId, Id>,
        val_types: HashMap<LirValId, LirType>,
        ptr_map: HashMap<LirValId, SpvPtrVal>,
        global_ptrs: HashMap<RootId, SpvPtrVal>,
        module_global_val_ptrs: HashMap<LirValId, SpvPtrVal>,
        root_resource_ptrs: HashMap<RootId, SpvPtrVal>,
        textures: Vec<DeclaredTexture>,
        samplers: Vec<DeclaredSampler>,
        builtin_vars: HashMap<AirBuiltin, Id>,
        fc_spec_ids: HashMap<u32, Id>,
        emitted_helpers: HashMap<HelperSpecKey, Id>,
        stage_outputs: StageOutputPlan,
    ) -> Self {
        Self {
            b,
            program,
            stage: program.stage,
            caps,
            options,
            root_push,
            loaded_root,
            loaded_va_dir: None,
            va_resolver_fn,
            guest_va_cache: HashMap::new(),
            dyn_tg_var,
            dyn_tg_total_words,
            dyn_tg_total_bytes,
            workgroup_size_const,
            vars: Vec::new(),
            body: Vec::new(),
            func,
            val_map,
            val_types,
            ext32_src: HashMap::new(),
            push_ssbo_gep_uses: collect_push_ssbo_gep_uses(&func.blocks, &func.consts),
            ptr_map,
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
            builtin_vars,
            fc_spec_ids,
            emitted_helpers,
            stage_outputs,
            spv_type_cache: HashMap::new(),
            struct_field_offsets: HashMap::new(),
            loop_stack: Vec::new(),
            block_terminated: false,
        }
    }

    pub(crate) fn preallocate_allocas_and_phis(
        &mut self,
        blocks: &[LirBlock],
        push_ssbo_phis: &HashMap<LirValId, (Id, bool, PushSsboKind)>,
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
                        let raw_n = match self.func.consts.get(count) {
                            Some((_, LirConst::Int { value, .. }))
                                if *value <= u64::from(u32::MAX) =>
                            {
                                *value as u32
                            }
                            Some((_, LirConst::Null)) => 0,
                            _ => {
                                return Err(AirError::Unsupported(
                                    "dynamic-size alloca is unsupported in SPIR-V BDA".to_string(),
                                ));
                            }
                        };
                        let n = raw_n.max(1);
                        let byte_size = es
                            .checked_mul(n)
                            .ok_or_else(|| {
                                AirError::Unsupported("alloca byte size overflow".to_string())
                            })?
                            .max(4);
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
                    LirInst::Phi { result, ty, incoming } => {
                        self.val_types.insert(*result, ty.clone());
                        if let LirType::Ptr { space } = ty {
                            let phi_has_resource = (!self.textures.is_empty()
                                || !self.samplers.is_empty())
                                && incoming.iter().any(|&(v, _)| {
                                    matches!(
                                        self.ptr_map.get(&v),
                                        Some(
                                            SpvPtrVal::Texture { .. }
                                                | SpvPtrVal::Sampler { .. }
                                                | SpvPtrVal::Null
                                        )
                                    )
                                });
                            let use_buf_ptr = !phi_has_resource
                                && match space {
                                    PtrSpace::Device => true,
                                    PtrSpace::Constant => !self.phi_uses_private_const(*result),
                                    _ => false,
                                };
                            let slot = if let Some(&(var_id, read_only, kind)) =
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
                                    kind,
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

    pub(crate) fn emit_phi_copies(&mut self, insts: &[LirInst]) -> Result<(), AirError> {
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
                PhiSlot::PushSsboPtr { v_off, kind, .. } => {
                    let p = self.resolve_ptr_val(src)?;
                    let off = if let SpvPtrVal::PushSsbo { offset, .. } = p {
                        self.push_ssbo_offset_to_u64(offset, kind)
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

    /// Propagate tracked pointer values through `LirInst::InsertValue` on pointer-bearing structs.
    pub(crate) fn propagate_insert_value_ptrs(
        &mut self,
        result: LirValId,
        agg: LirValId,
        elem: LirValId,
        indices: &[u32],
    ) {
        let inherited: Vec<(Vec<u32>, SpvPtrVal)> = self
            .agg_ptr_map
            .iter()
            .filter_map(|((vid, path), &p)| {
                (*vid == agg && !path.starts_with(indices)).then_some((path.clone(), p))
            })
            .collect();
        for (path, p) in inherited {
            self.agg_ptr_map.insert((result, path), p);
        }
        if let Some(&ep) = self.ptr_map.get(&elem) {
            self.agg_ptr_map.insert((result, indices.to_vec()), ep);
        }
        let sub_elems: Vec<(Vec<u32>, SpvPtrVal)> = self
            .agg_ptr_map
            .iter()
            .filter_map(|((vid, path), &p)| {
                if *vid == elem {
                    let mut full = indices.to_vec();
                    full.extend_from_slice(path);
                    Some((full, p))
                } else {
                    None
                }
            })
            .collect();
        for (path, p) in sub_elems {
            self.agg_ptr_map.insert((result, path), p);
        }
    }

    /// Propagate tracked pointer values through `LirInst::ExtractValue` on pointer-bearing structs.
    pub(crate) fn propagate_extract_value_ptrs(
        &mut self,
        result: LirValId,
        agg: LirValId,
        indices: &[u32],
        ty: &LirType,
    ) -> bool {
        if matches!(ty, LirType::Ptr { .. }) {
            if let Some(&p) = self.agg_ptr_map.get(&(agg, indices.to_vec())) {
                self.ptr_map.insert(result, p);
                return true;
            }
            return false;
        }
        let sub: Vec<(Vec<u32>, SpvPtrVal)> = self
            .agg_ptr_map
            .iter()
            .filter_map(|((vid, path), &p)| {
                if *vid == agg && path.starts_with(indices) {
                    Some((path[indices.len()..].to_vec(), p))
                } else {
                    None
                }
            })
            .collect();
        for (path, p) in sub {
            self.agg_ptr_map.insert((result, path), p);
        }
        false
    }

    /// Emit `OpFunctionCall` to an outlined helper `LirFunc`, lazily specializing and
    /// compiling the helper into `self.b` on first invocation.
    pub(crate) fn emit_helper_call(
        &mut self,
        callee_idx: usize,
        result: Option<LirValId>,
        ret_ty: &LirType,
        args: &[LirValId],
    ) -> Result<(), AirError> {
        let callee_fn = self.program.funcs.get(callee_idx).ok_or_else(|| {
            AirError::Lower(format!("invalid helper callee index {callee_idx}"))
        })?;
        if args.len() < callee_fn.params.len() {
            return Err(AirError::Lower(format!(
                "helper '{}' expected {} args, got {}",
                callee_fn.name,
                callee_fn.params.len(),
                args.len()
            )));
        }

        let mut arg_specs = Vec::with_capacity(callee_fn.params.len());
        let mut call_args = Vec::new();
        for (pi, p) in callee_fn.params.iter().enumerate() {
            let av = args[pi];
            if matches!(p.ty, LirType::Ptr { .. }) {
                let pv = self.resolve_ptr_val(av)?;
                match pv {
                    SpvPtrVal::PushSsbo {
                        var_id,
                        read_only,
                        kind,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::PushSsbo {
                            var_id,
                            read_only,
                            kind,
                        });
                        let off64 = self.push_ssbo_offset_to_u64(offset, kind);
                        call_args.push(off64);
                    }
                    SpvPtrVal::Buffer {
                        base_va,
                        byte_len,
                        access,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::Buffer);
                        call_args.extend_from_slice(&[base_va, byte_len, access, offset]);
                    }
                    SpvPtrVal::DynTg {
                        tg_base,
                        tg_len,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::DynTg);
                        call_args.extend_from_slice(&[tg_base, tg_len, offset]);
                    }
                    SpvPtrVal::StaticWg {
                        var_id,
                        byte_size,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::StaticWg { var_id, byte_size });
                        call_args.push(offset);
                    }
                    SpvPtrVal::PrivateConst {
                        var_id,
                        byte_size,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::PrivateConst { var_id, byte_size });
                        call_args.push(offset);
                    }
                    SpvPtrVal::Local {
                        var_id,
                        byte_size,
                        offset,
                    } => {
                        arg_specs.push(HelperArgSpec::Local { byte_size });
                        call_args.push(var_id);
                        call_args.push(offset);
                    }
                    SpvPtrVal::Texture { var_id, tex_idx } => {
                        arg_specs.push(HelperArgSpec::Texture { var_id, tex_idx });
                    }
                    SpvPtrVal::Sampler { var_id, samp_idx } => {
                        arg_specs.push(HelperArgSpec::Sampler { var_id, samp_idx });
                    }
                    SpvPtrVal::AccelStruct { .. } => {
                        return Err(AirError::Unsupported(
                            "passing acceleration_structure to outlined helper is unsupported"
                                .to_string(),
                        ));
                    }
                    SpvPtrVal::Null => {
                        arg_specs.push(HelperArgSpec::Null);
                    }
                    SpvPtrVal::Tagged {
                        tag,
                        offset,
                        candidates_idx,
                    } => {
                        arg_specs.push(HelperArgSpec::Tagged { candidates_idx });
                        call_args.push(tag);
                        call_args.push(offset);
                    }
                }
            } else {
                arg_specs.push(HelperArgSpec::Value);
                call_args.push(self.eval_val(av)?);
            }
        }

        let key = HelperSpecKey {
            callee_idx,
            args: arg_specs,
        };
        let fn_id = if let Some(&existing) = self.emitted_helpers.get(&key) {
            existing
        } else {
            self.compile_helper_spec(&key)?
        };

        let spv_ret_ty = self.lower_type(ret_ty)?;
        let call_res = self.b.alloc_id();
        let mut ops = Vec::with_capacity(3 + call_args.len());
        ops.push(spv_ret_ty);
        ops.push(call_res);
        ops.push(fn_id);
        ops.extend_from_slice(&call_args);
        push_inst(&mut self.body, OP_FUNCTION_CALL, &ops);

        if let Some(r) = result {
            if !matches!(ret_ty, LirType::Void) {
                self.val_types.insert(r, ret_ty.clone());
                self.val_map.insert(r, call_res);
            }
        }
        Ok(())
    }

    fn compile_helper_spec(&mut self, key: &HelperSpecKey) -> Result<Id, AirError> {
        let callee_fn = &self.program.funcs[key.callee_idx];
        let ret_spv_ty = self.lower_type(&callee_fn.ret_ty)?;
        let ty_u32 = self.b.ty_u32();
        let ty_u64 = self.b.ty_u64();

        let mut param_spv_tys = Vec::new();
        for (p, spec) in callee_fn.params.iter().zip(&key.args) {
            match *spec {
                HelperArgSpec::Value => {
                    param_spv_tys.push(self.lower_type(&p.ty)?);
                }
                HelperArgSpec::PushSsbo { .. } => {
                    param_spv_tys.push(ty_u64);
                }
                HelperArgSpec::Buffer => {
                    param_spv_tys.extend_from_slice(&[ty_u64, ty_u64, ty_u32, ty_u64]);
                }
                HelperArgSpec::DynTg => {
                    param_spv_tys.extend_from_slice(&[ty_u32, ty_u32, ty_u32]);
                }
                HelperArgSpec::StaticWg { .. } | HelperArgSpec::PrivateConst { .. } => {
                    param_spv_tys.push(ty_u32);
                }
                HelperArgSpec::Local { byte_size } => {
                    let words = byte_size.div_ceil(4).max(1);
                    let c_len = self.b.const_u32(words);
                    let arr_ty = self.b.ty_array(ty_u32, c_len);
                    let ptr_fn = self.b.ty_ptr(SC_FUNCTION, arr_ty);
                    param_spv_tys.push(ptr_fn);
                    param_spv_tys.push(ty_u32);
                }
                HelperArgSpec::Tagged { .. } => {
                    param_spv_tys.extend_from_slice(&[ty_u32, ty_u32]);
                }
                HelperArgSpec::Texture { .. }
                | HelperArgSpec::Sampler { .. }
                | HelperArgSpec::Null => {}
            }
        }

        let fn_ty = self.b.ty_func(ret_spv_ty, &param_spv_tys);
        let fn_id = self.b.alloc_id();
        self.b.name(
            fn_id,
            &format!("helper_{}_{}", callee_fn.name, self.emitted_helpers.len()),
        );
        self.emitted_helpers.insert(key.clone(), fn_id);

        let mut param_insts = Vec::new();
        let mut h_val_map = HashMap::new();
        let mut h_val_types = HashMap::new();
        let mut h_ptr_map = self.module_global_val_ptrs.clone();
        let mut p_cursor = 0usize;

        for (p, spec) in callee_fn.params.iter().zip(&key.args) {
            h_val_types.insert(p.value, p.ty.clone());
            match *spec {
                HelperArgSpec::Value => {
                    let pt = param_spv_tys[p_cursor];
                    p_cursor += 1;
                    let pid = self.b.alloc_id();
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[pt, pid]);
                    h_val_map.insert(p.value, pid);
                }
                HelperArgSpec::PushSsbo {
                    var_id,
                    read_only,
                    kind,
                } => {
                    let off = self.b.alloc_id();
                    p_cursor += 1;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u64, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::PushSsbo {
                            var_id,
                            read_only,
                            kind,
                            offset: PushSsboOffset::BytesU64(off),
                        },
                    );
                }
                HelperArgSpec::Buffer => {
                    let va = self.b.alloc_id();
                    let len = self.b.alloc_id();
                    let acc = self.b.alloc_id();
                    let off = self.b.alloc_id();
                    p_cursor += 4;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u64, va]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u64, len]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, acc]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u64, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::Buffer {
                            base_va: va,
                            byte_len: len,
                            access: acc,
                            offset: off,
                        },
                    );
                }
                HelperArgSpec::DynTg => {
                    let base = self.b.alloc_id();
                    let len = self.b.alloc_id();
                    let off = self.b.alloc_id();
                    p_cursor += 3;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, base]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, len]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::DynTg {
                            tg_base: base,
                            tg_len: len,
                            offset: off,
                        },
                    );
                }
                HelperArgSpec::StaticWg { var_id, byte_size } => {
                    let off = self.b.alloc_id();
                    p_cursor += 1;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::StaticWg {
                            var_id,
                            byte_size,
                            offset: off,
                        },
                    );
                }
                HelperArgSpec::PrivateConst { var_id, byte_size } => {
                    let off = self.b.alloc_id();
                    p_cursor += 1;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::PrivateConst {
                            var_id,
                            byte_size,
                            offset: off,
                        },
                    );
                }
                HelperArgSpec::Local { byte_size } => {
                    let ptr_ty = param_spv_tys[p_cursor];
                    let var_id = self.b.alloc_id();
                    let off = self.b.alloc_id();
                    p_cursor += 2;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ptr_ty, var_id]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, off]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::Local {
                            var_id,
                            byte_size,
                            offset: off,
                        },
                    );
                }
                HelperArgSpec::Texture { var_id, tex_idx } => {
                    h_ptr_map.insert(p.value, SpvPtrVal::Texture { var_id, tex_idx });
                }
                HelperArgSpec::Sampler { var_id, samp_idx } => {
                    h_ptr_map.insert(p.value, SpvPtrVal::Sampler { var_id, samp_idx });
                }
                HelperArgSpec::Tagged { candidates_idx } => {
                    let tag = self.b.alloc_id();
                    let offset = self.b.alloc_id();
                    p_cursor += 2;
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, tag]);
                    push_inst(&mut param_insts, OP_FUNCTION_PARAMETER, &[ty_u32, offset]);
                    h_ptr_map.insert(
                        p.value,
                        SpvPtrVal::Tagged {
                            tag,
                            offset,
                            candidates_idx,
                        },
                    );
                }
                HelperArgSpec::Null => {
                    h_ptr_map.insert(p.value, SpvPtrVal::Null);
                }
            }
        }

        // Seed module-level constexpr samplers and globals into the helper's pointer map.
        for (&r, &pv) in &self.root_resource_ptrs {
            if matches!(pv, SpvPtrVal::Sampler { .. } | SpvPtrVal::Texture { .. }) {
                let _ = r;
            }
        }

        // Preserve module-global tagged pointer indices for any Tagged pointer args;
        // replace caller-function locals/buffers with Null so helper SSA stays valid.
        let inherited_tagged: Vec<Vec<SpvPtrVal>> = self
            .tagged_ptr_sets
            .iter()
            .map(|set| {
                set.iter()
                    .map(|&p| match p {
                        SpvPtrVal::StaticWg { .. }
                        | SpvPtrVal::PrivateConst { .. }
                        | SpvPtrVal::PushSsbo { .. }
                        | SpvPtrVal::Texture { .. }
                        | SpvPtrVal::Sampler { .. } => p,
                        _ => SpvPtrVal::Null,
                    })
                    .collect()
            })
            .collect();

        let mut h_ctx = FuncEmitCtx::new_helper(
            self.b,
            self.program,
            self.caps,
            self.options,
            self.root_push,
            self.loaded_root,
            self.va_resolver_fn,
            self.dyn_tg_var,
            self.dyn_tg_total_words,
            self.dyn_tg_total_bytes,
            self.workgroup_size_const,
            callee_fn,
            h_val_map,
            h_val_types,
            h_ptr_map,
            self.global_ptrs.clone(),
            self.module_global_val_ptrs.clone(),
            self.root_resource_ptrs.clone(),
            self.textures.clone(),
            self.samplers.clone(),
            self.builtin_vars.clone(),
            self.fc_spec_ids.clone(),
            self.emitted_helpers.clone(),
            StageOutputPlan::default(),
        );
        if !inherited_tagged.is_empty() {
            h_ctx.tagged_ptr_sets = inherited_tagged;
        }
        if func_uses_guest_va(callee_fn) {
            let h_root = h_ctx.root_push.emit_load_push_root(h_ctx.b, &mut h_ctx.body);
            h_ctx.loaded_root = h_root;
            h_ctx.loaded_va_dir = Some(h_ctx.root_push.emit_load_va_table_dir(
                h_ctx.b,
                &mut h_ctx.vars,
                &mut h_ctx.body,
                h_root,
                h_ctx.stage,
            ));
        }

        let push_ssbo_phis = h_ctx.find_push_ssbo_phis(&callee_fn.blocks);
        h_ctx.preallocate_allocas_and_phis(&callee_fn.blocks, &push_ssbo_phis)?;
        h_ctx.preallocate_ray_queries(&callee_fn.blocks)?;
        h_ctx.populate_shared_tagged_ptr_pool();
        h_ctx.preallocate_escaped_val_vars(&callee_fn.blocks)?;
        h_ctx.emit_blocks(&callee_fn.blocks)?;
        if !h_ctx.is_terminated() {
            if matches!(callee_fn.ret_ty, LirType::Void) {
                push_inst(&mut h_ctx.body, OP_RETURN, &[]);
            } else {
                let z = h_ctx.b.const_null(ret_spv_ty);
                push_inst(&mut h_ctx.body, OP_RETURN_VALUE, &[z]);
            }
        }

        // Pull back any lazily declared globals/helpers/builtins discovered inside the helper.
        let new_builtins = h_ctx.builtin_vars;
        let new_fcs = h_ctx.fc_spec_ids;
        let new_helpers = h_ctx.emitted_helpers;
        let new_va_resolver = h_ctx.va_resolver_fn;
        let h_vars = h_ctx.vars;
        let h_body = h_ctx.body;

        self.builtin_vars = new_builtins;
        self.fc_spec_ids = new_fcs;
        self.emitted_helpers = new_helpers;
        self.va_resolver_fn = new_va_resolver;

        let entry_lbl = self.b.alloc_id();
        let mut fn_words =
            Vec::with_capacity(8 + param_insts.len() + h_vars.len() + h_body.len());
        push_inst(&mut fn_words, OP_FUNCTION, &[ret_spv_ty, fn_id, 0, fn_ty]);
        fn_words.extend_from_slice(&param_insts);
        push_inst(&mut fn_words, OP_LABEL, &[entry_lbl]);
        fn_words.extend_from_slice(&h_vars);
        fn_words.extend_from_slice(&h_body);
        push_inst(&mut fn_words, OP_FUNCTION_END, &[]);
        self.b.append_function_words(&fn_words);

        Ok(fn_id)
    }
}

pub(crate) fn spv_inst_def_val(
    inst: &LirInst,
    known: &HashMap<LirValId, (u32, LirType)>,
) -> Option<(LirValId, LirType)> {
    match inst {
        LirInst::Const { result, ty, .. }
        | LirInst::BinOp { result, ty, .. }
        | LirInst::UnOp { result, ty, .. }
        | LirInst::Cast { result, ty, .. }
        | LirInst::SaturatingCast { result, ty, .. }
        | LirInst::Select { result, ty, .. }
        | LirInst::Load { result, ty, .. }
        | LirInst::AtomicRmw { result, ty, .. }
        | LirInst::MathOp { result, ty, .. }
        | LirInst::ReadBuiltin { result, ty, .. }
        | LirInst::ReadFuncConst { result, ty, .. }
        | LirInst::Derivative { result, ty, .. }
        | LirInst::TexQuery { result, ty, .. }
        | LirInst::RayQueryGet { result, ty, .. }
        | LirInst::MatrixFill { result, ty, .. }
        | LirInst::MatrixLoad { result, ty, .. }
        | LirInst::MatrixMad { result, ty, .. }
        | LirInst::ExtractElement { result, ty, .. }
        | LirInst::InsertElement { result, ty, .. }
        | LirInst::ShuffleVector { result, ty, .. }
        | LirInst::ExtractValue { result, ty, .. }
        | LirInst::InsertValue { result, ty, .. }
        | LirInst::Freeze { result, ty, .. } => Some((*result, ty.clone())),
        LirInst::AtomicCas { result, .. } => Some((
            *result,
            LirType::Int {
                bits: 32,
                signed: false,
            },
        )),
        LirInst::RayQueryProceed { result, .. } => Some((*result, LirType::Bool)),
        LirInst::Cmp { result, lhs, .. } => {
            let ty = match known.get(lhs) {
                Some((_, LirType::Vec { len, .. })) => LirType::Vec {
                    elem: std::sync::Arc::new(LirType::Bool),
                    len: *len,
                },
                _ => LirType::Bool,
            };
            Some((*result, ty))
        }
        LirInst::SubgroupOp {
            result: Some(r),
            ty,
            ..
        }
        | LirInst::TexSample {
            result: Some(r),
            ty,
            ..
        }
        | LirInst::TexRead {
            result: Some(r),
            ty,
            ..
        }
        | LirInst::Call {
            result: Some(r),
            ty,
            ..
        } => Some((*r, ty.clone())),
        _ => None,
    }
}

pub(crate) fn spv_inst_def_id(inst: &LirInst) -> Option<LirValId> {
    match inst {
        LirInst::Const { result, .. }
        | LirInst::BinOp { result, .. }
        | LirInst::UnOp { result, .. }
        | LirInst::Cast { result, .. }
        | LirInst::SaturatingCast { result, .. }
        | LirInst::Select { result, .. }
        | LirInst::Load { result, .. }
        | LirInst::AtomicRmw { result, .. }
        | LirInst::MathOp { result, .. }
        | LirInst::ReadBuiltin { result, .. }
        | LirInst::ReadFuncConst { result, .. }
        | LirInst::Derivative { result, .. }
        | LirInst::TexQuery { result, .. }
        | LirInst::RayQueryProceed { result, .. }
        | LirInst::RayQueryGet { result, .. }
        | LirInst::MatrixFill { result, .. }
        | LirInst::MatrixLoad { result, .. }
        | LirInst::MatrixMad { result, .. }
        | LirInst::ExtractElement { result, .. }
        | LirInst::InsertElement { result, .. }
        | LirInst::ShuffleVector { result, .. }
        | LirInst::ExtractValue { result, .. }
        | LirInst::InsertValue { result, .. }
        | LirInst::Freeze { result, .. }
        | LirInst::AtomicCas { result, .. }
        | LirInst::Cmp { result, .. } => Some(*result),
        LirInst::SubgroupOp { result: Some(r), .. }
        | LirInst::TexSample { result: Some(r), .. }
        | LirInst::TexRead { result: Some(r), .. }
        | LirInst::Call { result: Some(r), .. } => Some(*r),
        _ => None,
    }
}

pub(crate) fn spv_collect_uses(inst: &LirInst, out: &mut Vec<LirValId>) {
    match inst {
        LirInst::BinOp { lhs, rhs, .. } | LirInst::Cmp { lhs, rhs, .. } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        LirInst::UnOp { operand, .. }
        | LirInst::Cast { operand, .. }
        | LirInst::SaturatingCast { operand, .. }
        | LirInst::Derivative { val: operand, .. }
        | LirInst::MatrixFill { scalar: operand, .. } => out.push(*operand),
        LirInst::MatrixLoad { layout, .. } => collect_matrix_layout_uses(*layout, out),
        LirInst::MatrixStore { mat, layout, .. } => {
            out.push(*mat);
            collect_matrix_layout_uses(*layout, out);
        }
        LirInst::MatrixMad { a, b, c, .. } => {
            out.push(*a);
            out.push(*b);
            if let Some(cv) = c {
                out.push(*cv);
            }
        }
        LirInst::TexSample {
            coord,
            array_index,
            depth_ref,
            lod,
            ..
        } => {
            out.push(*coord);
            if let Some(a) = array_index {
                out.push(*a);
            }
            if let Some(d) = depth_ref {
                out.push(*d);
            }
            match lod {
                air2_lower::LirSampleLod::Explicit(v) | air2_lower::LirSampleLod::Bias(v) => {
                    out.push(*v)
                }
                air2_lower::LirSampleLod::Grad { ddx, ddy } => {
                    out.push(*ddx);
                    out.push(*ddy);
                }
                _ => {}
            }
        }
        LirInst::TexRead {
            coord,
            array_index,
            lod,
            sample,
            ..
        } => {
            out.push(*coord);
            if let Some(a) = array_index {
                out.push(*a);
            }
            if let Some(l) = lod {
                out.push(*l);
            }
            if let Some(s) = sample {
                out.push(*s);
            }
        }
        LirInst::TexWrite {
            coord,
            array_index,
            val,
            ..
        } => {
            out.push(*coord);
            if let Some(a) = array_index {
                out.push(*a);
            }
            out.push(*val);
        }
        LirInst::TexQuery { lod: Some(l), .. } => out.push(*l),
        LirInst::Call { args, .. } => out.extend_from_slice(args),
        LirInst::RayQueryInit {
            flags,
            cull_mask,
            tmin,
            tmax,
            origin,
            dir,
            flip_front_face,
            ..
        } => {
            out.extend_from_slice(&[
                *flags,
                *cull_mask,
                *tmin,
                *tmax,
                *origin,
                *dir,
                *flip_front_face,
            ]);
        }
        LirInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } => {
            out.push(*cond);
            out.push(*true_val);
            out.push(*false_val);
        }
        LirInst::Store { val, .. } | LirInst::AtomicRmw { val, .. } => out.push(*val),
        LirInst::AtomicCas { desired, .. } => out.push(*desired),
        LirInst::MemSet { byte_val, .. } => out.push(*byte_val),
        LirInst::MathOp { args, .. } | LirInst::SubgroupOp { args, .. } => {
            out.extend_from_slice(args)
        }
        LirInst::Gep { indices, .. } => out.extend_from_slice(indices),
        LirInst::ExtractElement { vec, index, .. } => {
            out.push(*vec);
            out.push(*index);
        }
        LirInst::InsertElement {
            vec, elem, index, ..
        } => {
            out.push(*vec);
            out.push(*elem);
            out.push(*index);
        }
        LirInst::ShuffleVector { v1, v2, mask, .. } => {
            out.push(*v1);
            out.push(*v2);
            out.push(*mask);
        }
        LirInst::ExtractValue { agg, .. } => out.push(*agg),
        LirInst::InsertValue { agg, elem, .. } => {
            out.push(*agg);
            out.push(*elem);
        }
        LirInst::Freeze { val, .. } => out.push(*val),
        LirInst::PhiCopy { src, .. } => out.push(*src),
        LirInst::If { cond, .. } | LirInst::Switch { cond, .. } => out.push(*cond),
        LirInst::Return { val: Some(v) } => out.push(*v),
        _ => {}
    }
}

fn collect_matrix_layout_uses(layout: air2_lower::LirMatrixLayout, out: &mut Vec<LirValId>) {
    match layout {
        air2_lower::LirMatrixLayout::Metal3 {
            stride,
            origin,
            transpose,
        } => {
            out.push(stride);
            if let Some(o) = origin {
                out.push(o);
            }
            if let Some(t) = transpose {
                out.push(t);
            }
        }
        air2_lower::LirMatrixLayout::Metal4 { strides, origin } => {
            out.push(strides);
            out.push(origin);
        }
    }
}
