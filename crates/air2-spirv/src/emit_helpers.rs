// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pointer selection, builtin/function-constant reads, GEP offset math, and constant lowering.

use std::sync::Arc;

use air2_core::air_ir::AirBuiltin;
use air2_core::error::AirError;
use air2_lower::{func_const_to_lir_const, lir_type_layout, LirConst, LirType, LirValId, PtrRoot};

use crate::emit::{FuncEmitCtx, SpvPtrVal, StructOffsetEntry, StructOffsetKey};
use crate::ops_ext::f16_bits_to_f32;
use crate::spv::{
    push_inst, Id, BI_GLOBAL_INVOCATION_ID, BI_LOCAL_INVOCATION_ID, BI_LOCAL_INVOCATION_INDEX,
    BI_NUM_SUBGROUPS, BI_NUM_WORKGROUPS, BI_SUBGROUP_ID, BI_SUBGROUP_LOCAL_INVOCATION_ID,
    BI_SUBGROUP_SIZE, BI_WORKGROUP_ID, CAP_GROUP_NON_UNIFORM, DEC_BUILTIN, GLSL_FABS, GLSL_FSIGN,
    GLSL_TRUNC, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_F_ADD, OP_F_ORD_GREATER_THAN_EQUAL, OP_F_SUB, OP_I_ADD,
    OP_I_MUL, OP_LOAD, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_S_CONVERT,
    OP_U_CONVERT, OP_U_GREATER_THAN, SC_INPUT,
};

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn emit_ptr_select(
        &mut self,
        cond: Id,
        pt: SpvPtrVal,
        pf: SpvPtrVal,
    ) -> Result<SpvPtrVal, AirError> {
        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        match (pt, pf) {
            (
                SpvPtrVal::PushSsbo {
                    var_id: vt,
                    read_only: rt,
                    elem_kind: et,
                    offset: ot,
                },
                SpvPtrVal::PushSsbo {
                    var_id: vf,
                    offset: of,
                    ..
                },
            ) if vt == vf => {
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, off, cond, ot, of]);
                Ok(SpvPtrVal::PushSsbo {
                    var_id: vt,
                    read_only: rt,
                    elem_kind: et,
                    offset: off,
                })
            }
            (
                SpvPtrVal::Buffer {
                    base_va: va_t,
                    byte_len: len_t,
                    access: acc_t,
                    offset: off_t,
                },
                SpvPtrVal::Buffer {
                    base_va: va_f,
                    byte_len: len_f,
                    access: acc_f,
                    offset: off_f,
                },
            ) => {
                let va = self.b.alloc_id();
                let len = self.b.alloc_id();
                let acc = self.b.alloc_id();
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, va, cond, va_t, va_f]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, len, cond, len_t, len_f]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, acc, cond, acc_t, acc_f]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u64, off, cond, off_t, off_f]);
                Ok(SpvPtrVal::Buffer {
                    base_va: va,
                    byte_len: len,
                    access: acc,
                    offset: off,
                })
            }
            (
                SpvPtrVal::DynTg {
                    tg_base: bt,
                    tg_len: lt,
                    offset: ot,
                },
                SpvPtrVal::DynTg {
                    tg_base: bf,
                    tg_len: lf,
                    offset: of,
                },
            ) => {
                let base = self.b.alloc_id();
                let len = self.b.alloc_id();
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, base, cond, bt, bf]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, len, cond, lt, lf]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, off, cond, ot, of]);
                Ok(SpvPtrVal::DynTg {
                    tg_base: base,
                    tg_len: len,
                    offset: off,
                })
            }
            (
                SpvPtrVal::StaticWg {
                    var_id: vt,
                    byte_size: st,
                    offset: ot,
                },
                SpvPtrVal::StaticWg {
                    var_id: vf,
                    offset: of,
                    ..
                },
            ) if vt == vf => {
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, off, cond, ot, of]);
                Ok(SpvPtrVal::StaticWg {
                    var_id: vt,
                    byte_size: st,
                    offset: off,
                })
            }
            (
                SpvPtrVal::Local {
                    var_id: vt,
                    byte_size: st,
                    offset: ot,
                },
                SpvPtrVal::Local {
                    var_id: vf,
                    offset: of,
                    ..
                },
            ) if vt == vf => {
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, off, cond, ot, of]);
                Ok(SpvPtrVal::Local {
                    var_id: vt,
                    byte_size: st,
                    offset: off,
                })
            }
            (
                SpvPtrVal::PrivateConst {
                    var_id: vt,
                    byte_size: st,
                    offset: ot,
                },
                SpvPtrVal::PrivateConst {
                    var_id: vf,
                    offset: of,
                    ..
                },
            ) if vt == vf => {
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, off, cond, ot, of]);
                Ok(SpvPtrVal::PrivateConst {
                    var_id: vt,
                    byte_size: st,
                    offset: off,
                })
            }
            (b @ SpvPtrVal::Buffer { .. }, SpvPtrVal::Null) => {
                let z64 = self.b.const_u64(0);
                let z32 = self.b.const_u32(0);
                self.emit_ptr_select(
                    cond,
                    b,
                    SpvPtrVal::Buffer {
                        base_va: z64,
                        byte_len: z64,
                        access: z32,
                        offset: z64,
                    },
                )
            }
            (SpvPtrVal::Null, b @ SpvPtrVal::Buffer { .. }) => {
                let z64 = self.b.const_u64(0);
                let z32 = self.b.const_u32(0);
                self.emit_ptr_select(
                    cond,
                    SpvPtrVal::Buffer {
                        base_va: z64,
                        byte_len: z64,
                        access: z32,
                        offset: z64,
                    },
                    b,
                )
            }
            (
                SpvPtrVal::StaticWg { .. }
                | SpvPtrVal::PrivateConst { .. }
                | SpvPtrVal::Local { .. }
                | SpvPtrVal::DynTg { .. }
                | SpvPtrVal::Buffer { .. }
                | SpvPtrVal::PushSsbo { .. }
                | SpvPtrVal::Texture { .. }
                | SpvPtrVal::Sampler { .. }
                | SpvPtrVal::Tagged { .. }
                | SpvPtrVal::Null,
                SpvPtrVal::StaticWg { .. }
                | SpvPtrVal::PrivateConst { .. }
                | SpvPtrVal::Local { .. }
                | SpvPtrVal::DynTg { .. }
                | SpvPtrVal::Buffer { .. }
                | SpvPtrVal::PushSsbo { .. }
                | SpvPtrVal::Texture { .. }
                | SpvPtrVal::Sampler { .. }
                | SpvPtrVal::Tagged { .. }
                | SpvPtrVal::Null,
            ) => {
                let (tag_t, off_t) = self.encode_tagged_pair(pt);
                let (tag_f, off_f) = self.encode_tagged_pair(pf);
                let tag = self.b.alloc_id();
                let off = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, tag, cond, tag_t, tag_f]);
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, off, cond, off_t, off_f]);
                Ok(SpvPtrVal::Tagged {
                    tag,
                    offset: off,
                    candidates_idx: 0,
                })
            }
        }
    }

    pub(crate) fn emit_read_builtin(&mut self, bi: AirBuiltin, target_ty: &LirType) -> Result<Id, AirError> {
        if let Some(v) = self.try_emit_graphics_builtin(bi, target_ty)? {
            return Ok(v);
        }
        let ty_u32 = self.b.ty_u32();
        let ty_uv3 = self.b.ty_vec(ty_u32, 3);
        let raw_val = if bi == AirBuiltin::GridSize {
            self.root_push
                .emit_load_grid_size(self.b, &mut self.vars, &mut self.body, self.loaded_root)
        } else if bi == AirBuiltin::WorkgroupSize {
            // Vulkan VUID 04426: BuiltIn WorkgroupSize must decorate a specialization constant composite.
            self.workgroup_size_const
        } else {
            let (spv_bi, raw_ty) = match bi {
                AirBuiltin::GlobalInvocationId => (BI_GLOBAL_INVOCATION_ID, ty_uv3),
                AirBuiltin::LocalInvocationId => (BI_LOCAL_INVOCATION_ID, ty_uv3),
                AirBuiltin::WorkgroupId => (BI_WORKGROUP_ID, ty_uv3),
                AirBuiltin::NumWorkgroups => (BI_NUM_WORKGROUPS, ty_uv3),
                AirBuiltin::LocalInvocationIndex => (BI_LOCAL_INVOCATION_INDEX, ty_u32),
                AirBuiltin::SubgroupLocalInvocationId => {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                    (BI_SUBGROUP_LOCAL_INVOCATION_ID, ty_u32)
                }
                AirBuiltin::SubgroupSize => {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                    (BI_SUBGROUP_SIZE, ty_u32)
                }
                AirBuiltin::SubgroupId => {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                    (BI_SUBGROUP_ID, ty_u32)
                }
                AirBuiltin::NumSubgroups => {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                    (BI_NUM_SUBGROUPS, ty_u32)
                }
                other => {
                    return Err(AirError::Unsupported(format!(
                        "builtin {other:?} is unsupported in compute SPIR-V BDA"
                    )));
                }
            };
            let var_id = if let Some(&vid) = self.builtin_vars.get(&bi) {
                vid
            } else {
                let ptr_ty = self.b.ty_ptr(SC_INPUT, raw_ty);
                let vid = self.b.global_var(ptr_ty, SC_INPUT, None);
                self.b.decorate(vid, DEC_BUILTIN, &[spv_bi]);
                self.builtin_vars.insert(bi, vid);
                vid
            };
            let loaded = self.b.alloc_id();
            push_inst(&mut self.body, OP_LOAD, &[raw_ty, loaded, var_id]);
            loaded
        };

        // Adapt vector/scalar shape to match LirParam type (e.g., uvec3 -> u32 or uvec2).
        match target_ty {
            LirType::Int { bits, .. } => {
                let is_vec_bi = matches!(
                    bi,
                    AirBuiltin::GlobalInvocationId
                        | AirBuiltin::LocalInvocationId
                        | AirBuiltin::WorkgroupId
                        | AirBuiltin::WorkgroupSize
                        | AirBuiltin::NumWorkgroups
                        | AirBuiltin::GridSize
                );
                let sc = if is_vec_bi {
                    let x = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, x, raw_val, 0]);
                    x
                } else {
                    raw_val
                };
                if *bits == 32 {
                    Ok(sc)
                } else {
                    let dst = self.lower_type(target_ty)?;
                    if dst == ty_u32 {
                        let mask = self.b.const_u32((1u32 << (*bits).min(31)) - 1);
                        let masked = self.b.alloc_id();
                        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, masked, sc, mask]);
                        Ok(masked)
                    } else {
                        let conv = self.b.alloc_id();
                        push_inst(&mut self.body, OP_U_CONVERT, &[dst, conv, sc]);
                        Ok(conv)
                    }
                }
            }
            LirType::Vec { elem, len } => {
                let elem_spv = self.lower_type(elem)?;
                let dst_spv = self.lower_type(target_ty)?;
                if *len == 3 && elem_spv == ty_u32 {
                    return Ok(raw_val);
                }
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..(*len as u32) {
                    let c = if i < 3 {
                        let ex = self.b.alloc_id();
                        push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_u32, ex, raw_val, i]);
                        ex
                    } else {
                        self.b.const_u32(0)
                    };
                    if elem_spv == ty_u32 {
                        lanes.push(c);
                    } else {
                        let cv = self.b.alloc_id();
                        push_inst(&mut self.body, OP_U_CONVERT, &[elem_spv, cv, c]);
                        lanes.push(cv);
                    }
                }
                let out = self.b.alloc_id();
                let mut ops = vec![dst_spv, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(out)
            }
            _ => Ok(raw_val),
        }
    }

    pub(crate) fn emit_read_func_const(&mut self, spec_id: u32, ty: &LirType) -> Result<Id, AirError> {
        if let Some(bound) = self.options.function_constants.get(&spec_id) {
            let c = func_const_to_lir_const(bound, ty);
            return self.lower_const(ty, &c);
        }
        if let Some(&id) = self.fc_spec_ids.get(&spec_id) {
            return Ok(id);
        }
        if matches!(ty, LirType::Vec { .. } | LirType::Array { .. } | LirType::Struct { .. }) {
            return Err(AirError::Unsupported(format!(
                "non-scalar function constant type {ty:?} is unsupported in direct SPIR-V BDA"
            )));
        }
        let spv_ty = self.lower_type(ty)?;
        let id = match ty {
            LirType::Bool => self.b.spec_const_bool(spec_id, false),
            LirType::Int { bits: 64, .. } | LirType::F64 => {
                self.b.spec_const_scalar64(spv_ty, spec_id, 0)
            }
            _ => self.b.spec_const_scalar32(spv_ty, spec_id, 0),
        };
        self.fc_spec_ids.insert(spec_id, id);
        Ok(id)
    }

    pub(crate) fn compute_gep_byte_delta(
        &mut self,
        source_elem_ty: &LirType,
        source_elem_size: u32,
        indices: &[LirValId],
    ) -> Result<Id, AirError> {
        let ty_u64 = self.b.ty_u64();
        let mut acc = self.b.const_u64(0);
        let mut cur_ty = source_elem_ty.clone();

        for (pos, &idx_val) in indices.iter().enumerate() {
            let idx_raw = self.eval_val(idx_val)?;
            let idx_ty = self.type_of_val(idx_val);
            let idx64 = match idx_ty {
                LirType::Int { bits: 64, .. } => idx_raw,
                LirType::Int { .. } => {
                    let s = self.b.alloc_id();
                    push_inst(&mut self.body, OP_S_CONVERT, &[ty_u64, s, idx_raw]);
                    s
                }
                _ => self.b.const_u64(0),
            };
            if pos == 0 {
                let stride = self.b.const_u64(u64::from(source_elem_size));
                let prod = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u64, prod, idx64, stride]);
                acc = self.emit_add_u64(acc, prod);
            } else {
                match cur_ty.clone() {
                    LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                        let (es, _) = lir_type_layout(&elem);
                        let stride = self.b.const_u64(u64::from(es));
                        let prod = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_MUL, &[ty_u64, prod, idx64, stride]);
                        acc = self.emit_add_u64(acc, prod);
                        cur_ty = elem.as_ref().clone();
                    }
                    LirType::Struct { fields, packed } => {
                        let fi = self.const_u32_val(idx_val).unwrap_or(0) as usize;
                        if let Some(target_fty) = fields.get(fi) {
                            let key = StructOffsetKey {
                                ptr: fields.as_ptr() as usize,
                                len: fields.len(),
                                packed,
                            };
                            let foff = if let Some(entry) = self.struct_field_offsets.get(&key) {
                                entry.offsets[fi]
                            } else {
                                let mut off = 0u32;
                                let mut offsets = Vec::with_capacity(fields.len());
                                for fty in fields.iter() {
                                    let (fsz, fal) = lir_type_layout(fty);
                                    if !packed && fal > 1 {
                                        let rem = off % fal;
                                        if rem != 0 {
                                            off = off.saturating_add(fal - rem);
                                        }
                                    }
                                    offsets.push(off);
                                    off = off.saturating_add(fsz);
                                }
                                let foff = offsets[fi];
                                self.struct_field_offsets.insert(
                                    key,
                                    StructOffsetEntry {
                                        _fields: Arc::clone(&fields),
                                        offsets,
                                    },
                                );
                                foff
                            };
                            let c_off = self.b.const_u64(u64::from(foff));
                            acc = self.emit_add_u64(acc, c_off);
                            cur_ty = target_fty.clone();
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(acc)
    }

    pub(crate) fn emit_add_u64(&mut self, a: Id, b_id: Id) -> Id {
        let ty_u64 = self.b.ty_u64();
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u64, out, a, b_id]);
        out
    }

    pub(crate) fn offset_ptr_const(&mut self, ptr: &SpvPtrVal, delta: i64) -> SpvPtrVal {
        if delta == 0 {
            return *ptr;
        }
        let c = self.b.const_u64(delta as u64);
        self.offset_ptr_dynamic(ptr, c)
    }

    pub(crate) fn emit_sat_add_u32_u64(&mut self, base_u32: Id, delta_u64: Id) -> Id {
        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let base64 = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, base64, base_u32]);
        let sum64 = self.emit_add_u64(base64, delta_u64);
        let c_max = self.b.const_u64(u32::MAX as u64);
        let fits = self.b.alloc_id();
        push_inst(&mut self.body, crate::spv::OP_U_LESS_THAN, &[ty_bool, fits, sum64, c_max]);
        let sum32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, sum32, sum64]);
        let c_sat = self.b.const_u32(u32::MAX);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, fits, sum32, c_sat]);
        out
    }

    pub(crate) fn offset_ptr_dynamic(&mut self, ptr: &SpvPtrVal, delta_u64: Id) -> SpvPtrVal {
        match *ptr {
            SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                elem_kind,
                offset,
            } => SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                elem_kind,
                offset: self.emit_add_u64(offset, delta_u64),
            },
            SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset,
            } => SpvPtrVal::Buffer {
                base_va,
                byte_len,
                access,
                offset: self.emit_add_u64(offset, delta_u64),
            },
            SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset,
            } => SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset: self.emit_sat_add_u32_u64(offset, delta_u64),
            },
            SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset,
            } => SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset: self.emit_sat_add_u32_u64(offset, delta_u64),
            },
            SpvPtrVal::PrivateConst {
                var_id,
                byte_size,
                offset,
            } => SpvPtrVal::PrivateConst {
                var_id,
                byte_size,
                offset: self.emit_sat_add_u32_u64(offset, delta_u64),
            },
            SpvPtrVal::Local {
                var_id,
                byte_size,
                offset,
            } => SpvPtrVal::Local {
                var_id,
                byte_size,
                offset: self.emit_sat_add_u32_u64(offset, delta_u64),
            },
            SpvPtrVal::Tagged {
                tag,
                offset,
                candidates_idx,
            } => SpvPtrVal::Tagged {
                tag,
                offset: self.emit_sat_add_u32_u64(offset, delta_u64),
                candidates_idx,
            },
            SpvPtrVal::Null | SpvPtrVal::Texture { .. } | SpvPtrVal::Sampler { .. } => *ptr,
        }
    }

    pub(crate) fn resolve_lir_ptr(&mut self, lp: &air2_lower::LirPtr) -> Result<SpvPtrVal, AirError> {
        if let Some(&p) = self.ptr_map.get(&lp.val) {
            return Ok(p);
        }
        match lp.root {
            PtrRoot::Arg(r) => {
                if let Some(&rp) = self.root_resource_ptrs.get(&r) {
                    return Ok(rp);
                }
            }
            PtrRoot::Global(r) => {
                if let Some(&gp) = self.global_ptrs.get(&r) {
                    let off = lp.const_offset.unwrap_or(0);
                    return Ok(self.offset_ptr_const(&gp, off));
                }
            }
            PtrRoot::Local(lid) => {
                if let Some(&(var_id, byte_size)) = self.local_vars.get(&lid) {
                    let off = self.b.const_u32(lp.const_offset.unwrap_or(0) as u32);
                    return Ok(SpvPtrVal::Local {
                        var_id,
                        byte_size,
                        offset: off,
                    });
                }
            }
            PtrRoot::Null | PtrRoot::DisabledFc => return Ok(SpvPtrVal::Null),
            PtrRoot::Flat => {
                return Err(AirError::Unsupported(
                    "flat physical pointer without Root Block provenance is unsupported".to_string(),
                ));
            }
            _ => {}
        }
        self.resolve_ptr_val(lp.val)
    }

    pub(crate) fn resolve_ptr_val(&mut self, vid: LirValId) -> Result<SpvPtrVal, AirError> {
        if let Some(&p) = self.ptr_map.get(&vid) {
            return Ok(p);
        }
        if let Some((_, c)) = self.func.consts.get(&vid) {
            match c {
                LirConst::Null | LirConst::Undef => return Ok(SpvPtrVal::Null),
                LirConst::GlobalAddr { root, byte_offset } => {
                    if let Some(&gp) = self.global_ptrs.get(root) {
                        return Ok(self.offset_ptr_const(&gp, *byte_offset));
                    }
                    if let Some(&rp) = self.root_resource_ptrs.get(root) {
                        return Ok(rp);
                    }
                }
                _ => {}
            }
        }
        Err(AirError::Unsupported(format!(
            "untracked pointer value %{} without Root Block provenance",
            vid.0
        )))
    }

    pub(crate) fn eval_val(&mut self, vid: LirValId) -> Result<Id, AirError> {
        if let Some(&(var_id, spv_ty)) = self.escaped_val_vars.get(&vid) {
            let dscope = self.val_def_scope.get(&vid).copied();
            if dscope.is_none_or(|s| !self.scope_stack.contains(&s)) {
                let loaded = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[spv_ty, loaded, var_id]);
                return Ok(loaded);
            }
        }
        if let Some(&id) = self.val_map.get(&vid) {
            return Ok(id);
        }
        if let Some((ty, c)) = self.func.consts.get(&vid).cloned() {
            self.val_types.insert(vid, ty.clone());
            let id = self.lower_const(&ty, &c)?;
            self.val_map.insert(vid, id);
            return Ok(id);
        }
        Err(AirError::Lower(format!(
            "unresolved SSA value %{} in direct SPIR-V BDA",
            vid.0
        )))
    }

    pub(crate) fn coerce_int_to_u32(&mut self, val: Id, vid: LirValId) -> Result<Id, AirError> {
        let ty = self.type_of_val(vid);
        let ty_u32 = self.b.ty_u32();
        match ty {
            LirType::Int { bits: 32, .. } => Ok(val),
            LirType::Int { bits: 8, .. } if !self.caps.has_int8 => Ok(val),
            LirType::Int { bits: 16, .. } if !self.caps.has_int16 => Ok(val),
            LirType::Int { .. } => {
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
                Ok(u)
            }
            _ => Ok(val),
        }
    }

    pub(crate) fn type_of_val(&self, vid: LirValId) -> LirType {
        if let Some(t) = self.val_types.get(&vid) {
            return t.clone();
        }
        if let Some((t, _)) = self.func.consts.get(&vid) {
            return t.clone();
        }
        LirType::Int {
            bits: 32,
            signed: false,
        }
    }

    pub(crate) fn const_u32_val(&self, vid: LirValId) -> Option<u32> {
        match self.func.consts.get(&vid) {
            Some((_, LirConst::Int { value, .. })) => Some(*value as u32),
            Some((_, LirConst::Null)) => Some(0),
            _ => None,
        }
    }

    pub(crate) fn extract_shuffle_mask(
        &self,
        vid: LirValId,
        result_len: usize,
    ) -> Result<Vec<u32>, AirError> {
        let Some((_, c)) = self.func.consts.get(&vid) else {
            return Err(AirError::Unsupported(
                "non-constant shuffle mask in direct SPIR-V BDA".to_string(),
            ));
        };
        let n = result_len.max(1);
        match c {
            LirConst::Aggregate(elems) => Ok(elems
                .iter()
                .map(|e| match e {
                    LirConst::Int { value, .. } => *value as u32,
                    LirConst::Undef => 0xFFFF_FFFF,
                    _ => 0,
                })
                .collect()),
            LirConst::Data(words) => Ok(words.iter().map(|&w| w as u32).collect()),
            LirConst::Null => Ok(vec![0; n]),
            LirConst::Undef => Ok(vec![0xFFFF_FFFF; n]),
            _ => Err(AirError::Unsupported(
                "unsupported shuffle mask constant form".to_string(),
            )),
        }
    }

    pub(crate) fn lower_const(&mut self, ty: &LirType, c: &LirConst) -> Result<Id, AirError> {
        let spv_ty = self.lower_type(ty)?;
        // Handle LLVM scalar splat constants typed as vectors (e.g. `<4 x float> splat(1.0)`).
        if let LirType::Vec { elem, len } = ty {
            if matches!(
                c,
                LirConst::Bool(_)
                    | LirConst::Int { .. }
                    | LirConst::F16(_)
                    | LirConst::BF16(_)
                    | LirConst::F32(_)
                    | LirConst::F64(_)
            ) {
                let sc = self.lower_const(elem, c)?;
                let elems = vec![sc; usize::from(*len)];
                return Ok(self.b.const_composite(spv_ty, &elems));
            }
        }
        match c {
            LirConst::Null | LirConst::Undef => Ok(self.b.const_null(spv_ty)),
            LirConst::Bool(v) => Ok(self.b.const_bool(*v)),
            LirConst::Int { bits, value } => match ty {
                LirType::Bool => Ok(self.b.const_bool(*value != 0)),
                LirType::Int { bits: b, .. } if *b > 32 && *b <= 64 => Ok(self.b.const_u64(*value)),
                LirType::Int { bits: 32, .. } => Ok(self.b.const_u32(*value as u32)),
                LirType::Int { bits: 16, .. } => Ok(self.b.const_scalar32(spv_ty, (*value as u16) as u32)),
                LirType::Int { bits: 8, .. } => Ok(self.b.const_scalar32(spv_ty, (*value as u8) as u32)),
                _ if *bits > 32 && *bits <= 64 => Ok(self.b.const_scalar64(spv_ty, *value)),
                _ => Ok(self.b.const_scalar32(spv_ty, *value as u32)),
            },
            LirConst::F16(bits) => {
                if self.caps.has_float16 {
                    Ok(self.b.const_f16(*bits))
                } else {
                    Ok(self.b.const_f32(f16_bits_to_f32(*bits)))
                }
            }
            LirConst::BF16(bits) => Ok(self.b.const_f32(f32::from_bits((*bits as u32) << 16))),
            LirConst::F32(f) => Ok(self.b.const_f32(*f)),
            LirConst::F64(f) => Ok(self.b.const_scalar64(spv_ty, f.to_bits())),
            LirConst::Aggregate(elems) => {
                let mut ids = Vec::with_capacity(elems.len());
                match ty {
                    LirType::Vec { elem, .. } | LirType::Array { elem, .. } => {
                        for e in elems {
                            ids.push(self.lower_const(elem, e)?);
                        }
                    }
                    LirType::Struct { fields, .. } => {
                        for (f, e) in fields.iter().zip(elems.iter()) {
                            ids.push(self.lower_const(f, e)?);
                        }
                    }
                    _ => return Ok(self.b.const_null(spv_ty)),
                }
                Ok(self.b.const_composite(spv_ty, &ids))
            }
            LirConst::Data(words) => match ty {
                LirType::Vec { elem, .. } | LirType::Array { elem, .. } => {
                    let mut ids = Vec::with_capacity(words.len());
                    for &w in words {
                        let ec = match elem.as_ref() {
                            LirType::F32 => LirConst::F32(f32::from_bits(w as u32)),
                            LirType::F64 => LirConst::F64(f64::from_bits(w)),
                            LirType::F16 => LirConst::F16(w as u16),
                            LirType::BF16 => LirConst::BF16(w as u16),
                            LirType::Int { bits, .. } => LirConst::Int {
                                bits: *bits,
                                value: w,
                            },
                            _ => LirConst::Int { bits: 32, value: w },
                        };
                        ids.push(self.lower_const(elem, &ec)?);
                    }
                    Ok(self.b.const_composite(spv_ty, &ids))
                }
                _ => Ok(self.b.const_null(spv_ty)),
            },
            LirConst::GlobalAddr { .. } => Ok(self.b.const_null(spv_ty)),
        }
    }
}

impl<'a> FuncEmitCtx<'a> {
    pub(crate) fn register_tagged_candidate(&mut self, p: SpvPtrVal) -> u32 {
        if self.tagged_ptr_sets.is_empty() {
            self.tagged_ptr_sets.push(Vec::new());
        }
        let cands = &mut self.tagged_ptr_sets[0];
        if let Some(pos) = cands.iter().position(|c| same_ptr_backing(c, &p)) {
            pos as u32
        } else {
            let idx = cands.len() as u32;
            cands.push(p);
            idx
        }
    }

    pub(crate) fn encode_tagged_pair(&mut self, p: SpvPtrVal) -> (Id, Id) {
        match p {
            SpvPtrVal::StaticWg { offset, .. }
            | SpvPtrVal::PrivateConst { offset, .. }
            | SpvPtrVal::Local { offset, .. }
            | SpvPtrVal::DynTg { offset, .. } => {
                let idx = self.register_tagged_candidate(p);
                (self.b.const_u32(idx), offset)
            }
            SpvPtrVal::Buffer { offset, .. } | SpvPtrVal::PushSsbo { offset, .. } => {
                let idx = self.register_tagged_candidate(p);
                let ty_u32 = self.b.ty_u32();
                let ty_bool = self.b.ty_bool();
                let c_max = self.b.const_u64(u32::MAX as u64);
                let fits = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    crate::spv::OP_U_LESS_THAN,
                    &[ty_bool, fits, offset, c_max],
                );
                let off32 = self.b.alloc_id();
                push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, off32, offset]);
                let c_sat = self.b.const_u32(u32::MAX);
                let sat = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, sat, fits, off32, c_sat]);
                (self.b.const_u32(idx), sat)
            }
            SpvPtrVal::Texture { .. } | SpvPtrVal::Sampler { .. } => {
                let idx = self.register_tagged_candidate(p);
                (self.b.const_u32(idx), self.b.const_u32(0))
            }
            SpvPtrVal::Tagged { tag, offset, .. } => (tag, offset),
            _ => (self.b.const_u32(u32::MAX), self.b.const_u32(0)),
        }
    }

    pub(crate) fn populate_shared_tagged_ptr_pool(&mut self) {
        if self.tagged_ptr_sets.is_empty() {
            self.tagged_ptr_sets.push(Vec::new());
        }
        let mut globals: Vec<_> = self.global_ptrs.iter().map(|(r, p)| (r.0, *p)).collect();
        globals.sort_by_key(|(r, _)| *r);
        for (_, gp) in globals {
            if matches!(gp, SpvPtrVal::StaticWg { .. } | SpvPtrVal::PrivateConst { .. }) {
                self.register_tagged_candidate(gp);
            }
        }
        let mut locals: Vec<_> = self.local_vars.iter().map(|(&lid, &v)| (lid, v)).collect();
        locals.sort_by_key(|(lid, _)| *lid);
        let c0 = self.b.const_u32(0);
        for (_, (var_id, byte_size)) in locals {
            self.register_tagged_candidate(SpvPtrVal::Local {
                var_id,
                byte_size,
                offset: c0,
            });
        }
        let mut dyntgs: Vec<_> = self
            .ptr_map
            .iter()
            .filter_map(|(vid, p)| match *p {
                SpvPtrVal::DynTg { .. }
                | SpvPtrVal::Buffer { .. }
                | SpvPtrVal::PushSsbo { .. } => Some((vid.0, *p)),
                _ => None,
            })
            .collect();
        dyntgs.sort_by_key(|(vid, _)| *vid);
        for (_, dp) in dyntgs {
            self.register_tagged_candidate(dp);
        }
        let mut rsrc: Vec<_> = self
            .root_resource_ptrs
            .iter()
            .map(|(r, p)| (r.0, *p))
            .collect();
        rsrc.sort_by_key(|(r, _)| *r);
        for (_, rp) in rsrc {
            if matches!(rp, SpvPtrVal::Texture { .. } | SpvPtrVal::Sampler { .. }) {
                self.register_tagged_candidate(rp);
            }
        }
    }

    pub(crate) fn phi_uses_private_const(&self, phi_id: LirValId) -> bool {
        if !self
            .global_ptrs
            .values()
            .any(|gp| matches!(gp, SpvPtrVal::PrivateConst { .. }))
        {
            return false;
        }
        let mut pconst_vals: std::collections::HashSet<LirValId> = std::collections::HashSet::new();
        for (&vid, p) in &self.ptr_map {
            if matches!(p, SpvPtrVal::PrivateConst { .. }) {
                pconst_vals.insert(vid);
            }
        }
        for (&vid, (_, c)) in &self.func.consts {
            if let LirConst::GlobalAddr { root, .. } = c {
                if matches!(self.global_ptrs.get(root), Some(SpvPtrVal::PrivateConst { .. })) {
                    pconst_vals.insert(vid);
                }
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            self.collect_pconst_vals(&self.func.blocks, &mut pconst_vals, &mut changed);
        }
        pconst_vals.contains(&phi_id)
    }

    fn collect_pconst_vals(
        &self,
        blocks: &[air2_lower::LirBlock],
        set: &mut std::collections::HashSet<LirValId>,
        changed: &mut bool,
    ) {
        use air2_lower::{LirInst, PtrSpace};
        for bb in blocks {
            for inst in &bb.insts {
                match inst {
                    LirInst::Gep { result, base, .. } => {
                        let is_pc = set.contains(&base.val)
                            || base.space == PtrSpace::PrivateConst
                            || matches!(base.root, PtrRoot::Global(r) if matches!(
                                self.global_ptrs.get(&r),
                                Some(SpvPtrVal::PrivateConst { .. })
                            ));
                        if is_pc && set.insert(*result) {
                            *changed = true;
                        }
                    }
                    LirInst::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        if (set.contains(true_val) || set.contains(false_val))
                            && set.insert(*result)
                        {
                            *changed = true;
                        }
                    }
                    LirInst::Freeze { result, val, .. } => {
                        if set.contains(val) && set.insert(*result) {
                            *changed = true;
                        }
                    }
                    LirInst::PhiCopy { dst, src } => {
                        if set.contains(src) && set.insert(*dst) {
                            *changed = true;
                        }
                    }
                    LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        self.collect_pconst_vals(then_blocks, set, changed);
                        self.collect_pconst_vals(else_blocks, set, changed);
                    }
                    LirInst::Loop { body, .. } => self.collect_pconst_vals(body, set, changed),
                    LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        for (_, cb) in cases {
                            self.collect_pconst_vals(cb, set, changed);
                        }
                        self.collect_pconst_vals(default_blocks, set, changed);
                    }
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn emit_bf16_round_to_u32(&mut self, val_f32: Id) -> Id {
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let bits = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[ty_u32, bits, val_f32]);
        let c16 = self.b.const_u32(16);
        let c1 = self.b.const_u32(1);
        let c_abs = self.b.const_u32(0x7FFF_FFFF);
        let c_inf = self.b.const_u32(0x7F80_0000);
        let c_7fff = self.b.const_u32(0x7FFF);
        let c_qnan = self.b.const_u32(0x0040);
        let abs_b = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, abs_b, bits, c_abs]);
        let is_nan = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_GREATER_THAN, &[ty_bool, is_nan, abs_b, c_inf]);
        let hi_trunc = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, hi_trunc, bits, c16]);
        let lsb = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lsb, hi_trunc, c1]);
        let bias = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, bias, c_7fff, lsb]);
        let biased = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, biased, bits, bias]);
        let rounded = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, rounded, biased, c16]);
        let nan_bf16 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_OR, &[ty_u32, nan_bf16, hi_trunc, c_qnan]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, is_nan, nan_bf16, rounded]);
        out
    }

    fn bf16_scalar_from_u16(&mut self, val: Id) -> Id {
        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let u32_v = if self.caps.has_int16 {
            let u = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, u, val]);
            u
        } else {
            val
        };
        let c16 = self.b.const_u32(16);
        let sh = self.b.alloc_id();
        push_inst(&mut self.body, OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, u32_v, c16]);
        let f = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITCAST, &[ty_f32, f, sh]);
        f
    }

    fn bf16_scalar_to_u16(&mut self, val: Id) -> Id {
        let hi = self.emit_bf16_round_to_u32(val);
        if self.caps.has_int16 {
            let ty_u16 = self.b.ty_u16();
            let u = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u16, u, hi]);
            u
        } else {
            hi
        }
    }

    /// Metal `round(x)` rounds halfway cases away from zero (distinct from `rint` / `RoundEven`).
    pub(crate) fn emit_round_half_away(
        &mut self,
        ty: &LirType,
        spv_ty: Id,
        a0: Id,
    ) -> Result<Id, AirError> {
        let bool_ty = self.bool_ty_like(ty);
        let c_half = self.splat_const_float(ty, spv_ty, 0.5)?;
        let t = self.b.alloc_id();
        push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, t, self.b.glsl_ext_id, GLSL_TRUNC, a0]);
        let frac = self.b.alloc_id();
        push_inst(&mut self.body, OP_F_SUB, &[spv_ty, frac, a0, t]);
        let abs_frac = self.b.alloc_id();
        push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, abs_frac, self.b.glsl_ext_id, GLSL_FABS, frac]);
        let up = self.b.alloc_id();
        push_inst(&mut self.body, OP_F_ORD_GREATER_THAN_EQUAL, &[bool_ty, up, abs_frac, c_half]);
        let sgn = self.b.alloc_id();
        push_inst(&mut self.body, OP_EXT_INST, &[spv_ty, sgn, self.b.glsl_ext_id, GLSL_FSIGN, a0]);
        let away = self.b.alloc_id();
        push_inst(&mut self.body, OP_F_ADD, &[spv_ty, away, t, sgn]);
        let res = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[spv_ty, res, up, away, t]);
        Ok(res)
    }

    pub(crate) fn emit_bf16_bitcast(
        &mut self,
        src_ty: &LirType,
        dst_ty: &LirType,
        operand: Id,
    ) -> Result<Option<Id>, AirError> {
        match (src_ty, dst_ty) {
            (LirType::Int { bits: 16, .. }, LirType::BF16) => {
                Ok(Some(self.bf16_scalar_from_u16(operand)))
            }
            (LirType::BF16, LirType::Int { bits: 16, .. }) => {
                Ok(Some(self.bf16_scalar_to_u16(operand)))
            }
            (
                LirType::Vec { elem: se, len: sl },
                LirType::Vec { elem: de, len: dl },
            ) if sl == dl
                && matches!(se.as_ref(), LirType::Int { bits: 16, .. })
                && matches!(de.as_ref(), LirType::BF16) =>
            {
                let se_spv = self.lower_type(se)?;
                let dst_spv = self.lower_type(dst_ty)?;
                let mut lanes = Vec::with_capacity(*dl as usize);
                for c in 0..u32::from(*dl) {
                    let e = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[se_spv, e, operand, c]);
                    lanes.push(self.bf16_scalar_from_u16(e));
                }
                let out = self.b.alloc_id();
                let mut ops = vec![dst_spv, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Some(out))
            }
            (
                LirType::Vec { elem: se, len: sl },
                LirType::Vec { elem: de, len: dl },
            ) if sl == dl
                && matches!(se.as_ref(), LirType::BF16)
                && matches!(de.as_ref(), LirType::Int { bits: 16, .. }) =>
            {
                let ty_f32 = self.b.ty_f32();
                let dst_spv = self.lower_type(dst_ty)?;
                let mut lanes = Vec::with_capacity(*dl as usize);
                for c in 0..u32::from(*dl) {
                    let e = self.b.alloc_id();
                    push_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty_f32, e, operand, c]);
                    lanes.push(self.bf16_scalar_to_u16(e));
                }
                let out = self.b.alloc_id();
                let mut ops = vec![dst_spv, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn preallocate_escaped_val_vars(
        &mut self,
        blocks: &[air2_lower::LirBlock],
    ) -> Result<(), AirError> {
        use std::collections::HashMap;
        let mut def_counts: HashMap<LirValId, u32> = HashMap::new();
        let mut def_scope: HashMap<LirValId, (u32, LirType)> = HashMap::new();
        for (&vid, ty) in &self.val_types {
            def_scope.insert(vid, (0, ty.clone()));
        }
        for (&vid, (ty, _)) in &self.func.consts {
            def_scope.insert(vid, (0, ty.clone()));
        }
        let mut scopes = vec![0u32];
        let mut next_s = 1u32;
        Self::scan_spv_defs(blocks, &mut scopes, &mut next_s, &mut def_counts, &mut def_scope);
        let mut need_spill: Vec<(LirValId, LirType)> = Vec::new();
        for (&vid, &cnt) in &def_counts {
            if cnt > 1 {
                if let Some((_, ty)) = def_scope.get(&vid) {
                    need_spill.push((vid, ty.clone()));
                }
            }
        }
        let mut scopes2 = vec![0u32];
        let mut next_s2 = 1u32;
        Self::scan_spv_escaped_uses(blocks, &mut scopes2, &mut next_s2, &def_scope, &mut need_spill);
        for (vid, ty) in need_spill {
            if self.escaped_val_vars.contains_key(&vid)
                || self.phi_slots.contains_key(&vid)
                || matches!(ty, LirType::Ptr { .. } | LirType::Void | LirType::Opaque)
            {
                continue;
            }
            let spv_ty = self.lower_type(&ty)?;
            let ptr_fn = self.b.ty_ptr(crate::spv::SC_FUNCTION, spv_ty);
            let var_id = self.b.alloc_id();
            push_inst(
                &mut self.vars,
                crate::spv::OP_VARIABLE,
                &[ptr_fn, var_id, crate::spv::SC_FUNCTION],
            );
            let z = self.b.const_null(spv_ty);
            push_inst(&mut self.body, crate::spv::OP_STORE, &[var_id, z]);
            self.escaped_val_vars.insert(vid, (var_id, spv_ty));
        }
        Ok(())
    }

    fn scan_spv_defs(
        blocks: &[air2_lower::LirBlock],
        scopes: &mut Vec<u32>,
        next_s: &mut u32,
        counts: &mut std::collections::HashMap<LirValId, u32>,
        def_scope: &mut std::collections::HashMap<LirValId, (u32, LirType)>,
    ) {
        let cur = *scopes.last().unwrap_or(&0);
        for bb in blocks {
            for inst in &bb.insts {
                if let Some((vid, ty)) = spv_inst_def_val(inst, def_scope) {
                    *counts.entry(vid).or_insert(0) += 1;
                    def_scope.insert(vid, (cur, ty));
                }
                match inst {
                    air2_lower::LirInst::If { then_blocks, else_blocks, .. } => {
                        let ts = *next_s; *next_s += 1; scopes.push(ts);
                        Self::scan_spv_defs(then_blocks, scopes, next_s, counts, def_scope);
                        if !else_blocks.is_empty() {
                            let es = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = es;
                            Self::scan_spv_defs(else_blocks, scopes, next_s, counts, def_scope);
                        }
                        scopes.pop();
                    }
                    air2_lower::LirInst::Loop { body, .. } => {
                        let ls = *next_s; *next_s += 1; scopes.push(ls);
                        Self::scan_spv_defs(body, scopes, next_s, counts, def_scope);
                        scopes.pop();
                    }
                    air2_lower::LirInst::Switch { cases, default_blocks, .. } => {
                        let ss = *next_s; *next_s += 1; scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = cs;
                            Self::scan_spv_defs(cb, scopes, next_s, counts, def_scope);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = ds;
                            Self::scan_spv_defs(default_blocks, scopes, next_s, counts, def_scope);
                        }
                        scopes.pop();
                    }
                    _ => {}
                }
            }
        }
    }

    fn scan_spv_escaped_uses(
        blocks: &[air2_lower::LirBlock],
        scopes: &mut Vec<u32>,
        next_s: &mut u32,
        def_scope: &std::collections::HashMap<LirValId, (u32, LirType)>,
        out: &mut Vec<(LirValId, LirType)>,
    ) {
        for bb in blocks {
            for inst in &bb.insts {
                let mut uses = Vec::new();
                spv_collect_uses(inst, &mut uses);
                for u in uses {
                    if let Some(&(ds, ref dty)) = def_scope.get(&u) {
                        if !scopes.contains(&ds) {
                            out.push((u, dty.clone()));
                        }
                    }
                }
                match inst {
                    air2_lower::LirInst::If { then_blocks, else_blocks, .. } => {
                        let ts = *next_s; *next_s += 1; scopes.push(ts);
                        Self::scan_spv_escaped_uses(then_blocks, scopes, next_s, def_scope, out);
                        if !else_blocks.is_empty() {
                            let es = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = es;
                            Self::scan_spv_escaped_uses(else_blocks, scopes, next_s, def_scope, out);
                        }
                        scopes.pop();
                    }
                    air2_lower::LirInst::Loop { body, .. } => {
                        let ls = *next_s; *next_s += 1; scopes.push(ls);
                        Self::scan_spv_escaped_uses(body, scopes, next_s, def_scope, out);
                        scopes.pop();
                    }
                    air2_lower::LirInst::Switch { cases, default_blocks, .. } => {
                        let ss = *next_s; *next_s += 1; scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = cs;
                            Self::scan_spv_escaped_uses(cb, scopes, next_s, def_scope, out);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s; *next_s += 1; *scopes.last_mut().unwrap() = ds;
                            Self::scan_spv_escaped_uses(default_blocks, scopes, next_s, def_scope, out);
                        }
                        scopes.pop();
                    }
                    _ => {}
                }
            }
        }
    }
}

pub(crate) fn same_ptr_backing(a: &SpvPtrVal, b: &SpvPtrVal) -> bool {
    match (a, b) {
        (SpvPtrVal::StaticWg { var_id: x, .. }, SpvPtrVal::StaticWg { var_id: y, .. })
        | (SpvPtrVal::PrivateConst { var_id: x, .. }, SpvPtrVal::PrivateConst { var_id: y, .. })
        | (SpvPtrVal::Local { var_id: x, .. }, SpvPtrVal::Local { var_id: y, .. })
        | (SpvPtrVal::PushSsbo { var_id: x, .. }, SpvPtrVal::PushSsbo { var_id: y, .. })
        | (SpvPtrVal::Texture { var_id: x, .. }, SpvPtrVal::Texture { var_id: y, .. })
        | (SpvPtrVal::Sampler { var_id: x, .. }, SpvPtrVal::Sampler { var_id: y, .. }) => x == y,
        (
            SpvPtrVal::DynTg { tg_base: b1, tg_len: l1, .. },
            SpvPtrVal::DynTg { tg_base: b2, tg_len: l2, .. },
        ) => b1 == b2 && l1 == l2,
        (
            SpvPtrVal::Buffer { base_va: a1, byte_len: l1, access: c1, .. },
            SpvPtrVal::Buffer { base_va: a2, byte_len: l2, access: c2, .. },
        ) => a1 == a2 && l1 == l2 && c1 == c2,
        _ => false,
    }
}

pub(crate) fn spv_inst_def_val(
    inst: &air2_lower::LirInst,
    known: &std::collections::HashMap<LirValId, (u32, LirType)>,
) -> Option<(LirValId, LirType)> {
    use air2_lower::LirInst;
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
        | LirInst::ExtractElement { result, ty, .. }
        | LirInst::InsertElement { result, ty, .. }
        | LirInst::ShuffleVector { result, ty, .. }
        | LirInst::ExtractValue { result, ty, .. }
        | LirInst::InsertValue { result, ty, .. }
        | LirInst::Freeze { result, ty, .. } => Some((*result, ty.clone())),
        LirInst::AtomicCas { result, .. } => Some((*result, LirType::Int { bits: 32, signed: false })),
        LirInst::Cmp { result, lhs, .. } => {
            let ty = match known.get(lhs) {
                Some((_, LirType::Vec { len, .. })) => LirType::Vec {
                    elem: Arc::new(LirType::Bool),
                    len: *len,
                },
                _ => LirType::Bool,
            };
            Some((*result, ty))
        }
        LirInst::SubgroupOp { result: Some(r), ty, .. }
        | LirInst::TexSample { result: Some(r), ty, .. }
        | LirInst::TexRead { result: Some(r), ty, .. }
        | LirInst::Call { result: Some(r), ty, .. } => Some((*r, ty.clone())),
        _ => None,
    }
}

pub(crate) fn spv_inst_def_id(inst: &air2_lower::LirInst) -> Option<LirValId> {
    use air2_lower::LirInst;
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

fn spv_collect_uses(inst: &air2_lower::LirInst, out: &mut Vec<LirValId>) {
    use air2_lower::LirInst;
    match inst {
        LirInst::BinOp { lhs, rhs, .. } | LirInst::Cmp { lhs, rhs, .. } => { out.push(*lhs); out.push(*rhs); }
        LirInst::UnOp { operand, .. }
        | LirInst::Cast { operand, .. }
        | LirInst::SaturatingCast { operand, .. }
        | LirInst::Derivative { val: operand, .. } => out.push(*operand),
        LirInst::TexSample { coord, array_index, depth_ref, lod, .. } => {
            out.push(*coord);
            if let Some(a) = array_index { out.push(*a); }
            if let Some(d) = depth_ref { out.push(*d); }
            match lod {
                air2_lower::LirSampleLod::Explicit(v) | air2_lower::LirSampleLod::Bias(v) => out.push(*v),
                air2_lower::LirSampleLod::Grad { ddx, ddy } => { out.push(*ddx); out.push(*ddy); }
                _ => {}
            }
        }
        LirInst::TexRead { coord, array_index, lod, sample, .. } => {
            out.push(*coord);
            if let Some(a) = array_index { out.push(*a); }
            if let Some(l) = lod { out.push(*l); }
            if let Some(s) = sample { out.push(*s); }
        }
        LirInst::TexWrite { coord, array_index, val, .. } => {
            out.push(*coord);
            if let Some(a) = array_index { out.push(*a); }
            out.push(*val);
        }
        LirInst::TexQuery { lod: Some(l), .. } => out.push(*l),
        LirInst::Call { args, .. } => out.extend_from_slice(args),
        LirInst::Select { cond, true_val, false_val, .. } => { out.push(*cond); out.push(*true_val); out.push(*false_val); }
        LirInst::Store { val, .. } | LirInst::AtomicRmw { val, .. } => out.push(*val),
        LirInst::AtomicCas { desired, .. } => out.push(*desired),
        LirInst::MemSet { byte_val, .. } => out.push(*byte_val),
        LirInst::MathOp { args, .. } | LirInst::SubgroupOp { args, .. } => out.extend_from_slice(args),
        LirInst::Gep { indices, .. } => out.extend_from_slice(indices),
        LirInst::ExtractElement { vec, index, .. } => { out.push(*vec); out.push(*index); }
        LirInst::InsertElement { vec, elem, index, .. } => { out.push(*vec); out.push(*elem); out.push(*index); }
        LirInst::ShuffleVector { v1, v2, mask, .. } => { out.push(*v1); out.push(*v2); out.push(*mask); }
        LirInst::ExtractValue { agg, .. } => out.push(*agg),
        LirInst::InsertValue { agg, elem, .. } => { out.push(*agg); out.push(*elem); }
        LirInst::Freeze { val, .. } => out.push(*val),
        LirInst::PhiCopy { src, .. } => out.push(*src),
        LirInst::If { cond, .. } | LirInst::Switch { cond, .. } => out.push(*cond),
        LirInst::Return { val: Some(v) } => out.push(*v),
        _ => {}
    }
}
