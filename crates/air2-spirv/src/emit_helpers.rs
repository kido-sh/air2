// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Pointer selection, builtin/function-constant reads, GEP offset math, and constant lowering.

use std::sync::Arc;

use air2_core::air_ir::AirBuiltin;
use air2_core::error::AirError;
use air2_lower::{func_const_to_lir_const, lir_type_layout, LirConst, LirType, LirValId, PtrRoot};

use crate::emit::{FuncEmitCtx, SpvPtrVal, StructOffsetEntry, StructOffsetKey};
use crate::helpers::{spv_collect_uses, spv_inst_def_val};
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

pub(crate) type U32GepTerms = (i64, Vec<(LirValId, bool, u32)>);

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
                    kind: kt,
                    offset: ot,
                },
                SpvPtrVal::PushSsbo {
                    var_id: vf,
                    offset: of,
                    ..
                },
            ) if vt == vf => {
                let off = self.emit_push_ssbo_offset_select(cond, kt, ot, of);
                Ok(SpvPtrVal::PushSsbo {
                    var_id: vt,
                    read_only: rt,
                    kind: kt,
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
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u64, len, cond, len_t, len_f],
                );
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, acc, cond, acc_t, acc_f],
                );
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u64, off, cond, off_t, off_f],
                );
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
            (SpvPtrVal::AccelStruct { var_id: vt }, SpvPtrVal::AccelStruct { var_id: vf })
                if vt == vf =>
            {
                Ok(SpvPtrVal::AccelStruct { var_id: vt })
            }
            (SpvPtrVal::AccelStruct { .. }, _) | (_, SpvPtrVal::AccelStruct { .. }) => {
                Err(AirError::Unsupported(
                    "dynamic select across distinct acceleration structures is unsupported"
                        .to_string(),
                ))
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
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, tag, cond, tag_t, tag_f],
                );
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, off, cond, off_t, off_f],
                );
                Ok(SpvPtrVal::Tagged {
                    tag,
                    offset: off,
                    candidates_idx: 0,
                })
            }
        }
    }

    pub(crate) fn needs_sg32_partition(&self) -> bool {
        self.caps.subgroup_size > 32 && (self.caps.subgroup_size & 31) == 0
    }

    pub(crate) fn emit_raw_input_builtin(&mut self, bi: AirBuiltin, spv_bi: u32, raw_ty: Id) -> Id {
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
    }

    /// Load the raw hardware `SubgroupLocalInvocationId` (unmasked even on 64/128-lane GPUs).
    pub(crate) fn emit_raw_subgroup_local_id(&mut self) -> Id {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let ty_u32 = self.b.ty_u32();
        self.emit_raw_input_builtin(
            AirBuiltin::SubgroupLocalInvocationId,
            BI_SUBGROUP_LOCAL_INVOCATION_ID,
            ty_u32,
        )
    }

    /// Compute `(raw_lane_id, sg32_base, lane32)` for 32-lane SIMDgroup partitioning.
    pub(crate) fn emit_sg32_lane_parts(&mut self) -> (Id, Id, Id) {
        let raw_id = self.emit_raw_subgroup_local_id();
        let ty_u32 = self.b.ty_u32();
        let c31 = self.b.const_u32(31);
        let c_base = self.b.const_u32(!31u32);
        let sg_base = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, sg_base, raw_id, c_base],
        );
        let lane32 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, lane32, raw_id, c31],
        );
        (raw_id, sg_base, lane32)
    }

    pub(crate) fn emit_read_builtin(
        &mut self,
        bi: AirBuiltin,
        target_ty: &LirType,
    ) -> Result<Id, AirError> {
        if let Some(v) = self.try_emit_graphics_builtin(bi, target_ty)? {
            return Ok(v);
        }
        let ty_u32 = self.b.ty_u32();
        let ty_uv3 = self.b.ty_vec(ty_u32, 3);
        let raw_val = if bi == AirBuiltin::GridSize {
            self.root_push.emit_load_grid_size(
                self.b,
                &mut self.vars,
                &mut self.body,
                self.loaded_root,
            )
        } else if bi == AirBuiltin::WorkgroupSize {
            // Vulkan VUID 04426: BuiltIn WorkgroupSize must decorate a specialization constant composite.
            self.workgroup_size_const
        } else if self.needs_sg32_partition()
            && matches!(
                bi,
                AirBuiltin::SubgroupSize
                    | AirBuiltin::SubgroupLocalInvocationId
                    | AirBuiltin::SubgroupId
                    | AirBuiltin::NumSubgroups
            )
        {
            // Partition wider hardware subgroups (64/128 lanes) into exact 32-lane Apple SIMDgroups.
            self.b.add_capability(CAP_GROUP_NON_UNIFORM);
            match bi {
                AirBuiltin::SubgroupSize => self.b.const_u32(32),
                AirBuiltin::SubgroupLocalInvocationId => {
                    let raw = self.emit_raw_subgroup_local_id();
                    let c31 = self.b.const_u32(31);
                    let lane = self.b.alloc_id();
                    push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lane, raw, c31]);
                    lane
                }
                AirBuiltin::SubgroupId => {
                    let hw_sg =
                        self.emit_raw_input_builtin(AirBuiltin::SubgroupId, BI_SUBGROUP_ID, ty_u32);
                    let hw_sz = self.emit_raw_input_builtin(
                        AirBuiltin::SubgroupSize,
                        BI_SUBGROUP_SIZE,
                        ty_u32,
                    );
                    let raw = self.emit_raw_subgroup_local_id();
                    let c5 = self.b.const_u32(5);
                    let parts_per_hw = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u32, parts_per_hw, hw_sz, c5],
                    );
                    let base = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_I_MUL,
                        &[ty_u32, base, hw_sg, parts_per_hw],
                    );
                    let sub = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[ty_u32, sub, raw, c5],
                    );
                    let sg_id = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sg_id, base, sub]);
                    sg_id
                }
                AirBuiltin::NumSubgroups => {
                    if self.workgroup_size_const != 0 {
                        let wx = self.b.alloc_id();
                        let wy = self.b.alloc_id();
                        let wz = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, wx, self.workgroup_size_const, 0],
                        );
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, wy, self.workgroup_size_const, 1],
                        );
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, wz, self.workgroup_size_const, 2],
                        );
                        let xy = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_MUL, &[ty_u32, xy, wx, wy]);
                        let tot = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_MUL, &[ty_u32, tot, xy, wz]);
                        let c31 = self.b.const_u32(31);
                        let plus = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, plus, tot, c31]);
                        let c5 = self.b.const_u32(5);
                        let nsg = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[ty_u32, nsg, plus, c5],
                        );
                        nsg
                    } else {
                        let hw_num = self.emit_raw_input_builtin(
                            AirBuiltin::NumSubgroups,
                            BI_NUM_SUBGROUPS,
                            ty_u32,
                        );
                        let hw_sz = self.emit_raw_input_builtin(
                            AirBuiltin::SubgroupSize,
                            BI_SUBGROUP_SIZE,
                            ty_u32,
                        );
                        let c5 = self.b.const_u32(5);
                        let parts_per_hw = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_SHIFT_RIGHT_LOGICAL,
                            &[ty_u32, parts_per_hw, hw_sz, c5],
                        );
                        let nsg = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_I_MUL,
                            &[ty_u32, nsg, hw_num, parts_per_hw],
                        );
                        nsg
                    }
                }
                _ => unreachable!(),
            }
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
            let raw_bi = self.emit_raw_input_builtin(bi, spv_bi, raw_ty);
            if self.root_push.is_compute {
                match bi {
                    AirBuiltin::GlobalInvocationId => {
                        let base = self.root_push.emit_load_gid_base(self.b, &mut self.body);
                        let sum = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_ADD, &[ty_uv3, sum, raw_bi, base]);
                        sum
                    }
                    AirBuiltin::WorkgroupId => {
                        let base = self.root_push.emit_load_wg_base(self.b, &mut self.body);
                        let sum = self.b.alloc_id();
                        push_inst(&mut self.body, OP_I_ADD, &[ty_uv3, sum, raw_bi, base]);
                        sum
                    }
                    AirBuiltin::NumWorkgroups => {
                        let ty_bool = self.b.ty_bool();
                        let ty_bvec3 = self.b.ty_vec(ty_bool, 3);
                        let c_chunk = self
                            .b
                            .const_u32(crate::root_block::ROOT_FLAG_CHUNKED_DISPATCH);
                        let c0 = self.b.const_u32(0);
                        let masked = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_BITWISE_AND,
                            &[ty_u32, masked, self.loaded_root.flags, c_chunk],
                        );
                        let is_chunked = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            crate::spv::OP_I_NOT_EQUAL,
                            &[ty_bool, is_chunked, masked, c0],
                        );
                        let cond_v3 = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_CONSTRUCT,
                            &[ty_bvec3, cond_v3, is_chunked, is_chunked, is_chunked],
                        );
                        let logical_nw = self
                            .root_push
                            .emit_load_num_workgroups(self.b, &mut self.body);
                        let sel = self.b.alloc_id();
                        push_inst(
                            &mut self.body,
                            OP_SELECT,
                            &[ty_uv3, sel, cond_v3, logical_nw, raw_bi],
                        );
                        sel
                    }
                    _ => raw_bi,
                }
            } else {
                raw_bi
            }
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
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_u32, x, raw_val, 0],
                    );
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
                        push_inst(
                            &mut self.body,
                            OP_COMPOSITE_EXTRACT,
                            &[ty_u32, ex, raw_val, i],
                        );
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

    pub(crate) fn emit_read_func_const(
        &mut self,
        spec_id: u32,
        ty: &LirType,
    ) -> Result<Id, AirError> {
        if let Some(bound) = self.options.function_constants.get(&spec_id) {
            let c = func_const_to_lir_const(bound, ty);
            return self.lower_const(ty, &c);
        }
        if let Some(&id) = self.fc_spec_ids.get(&spec_id) {
            return Ok(id);
        }
        if matches!(
            ty,
            LirType::Vec { .. } | LirType::Array { .. } | LirType::Struct { .. }
        ) {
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

    pub(crate) fn cached_struct_field_offset(
        &mut self,
        fields: &Arc<[LirType]>,
        packed: bool,
        fi: usize,
    ) -> u32 {
        let key = StructOffsetKey {
            ptr: fields.as_ptr() as usize,
            len: fields.len(),
            packed,
        };
        if let Some(entry) = self.struct_field_offsets.get(&key) {
            return entry.offsets[fi];
        }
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
                _fields: Arc::clone(fields),
                offsets,
            },
        );
        foff
    }

    pub(crate) fn compute_gep_byte_delta(
        &mut self,
        source_elem_ty: &LirType,
        source_elem_size: u32,
        indices: &[LirValId],
    ) -> Result<Id, AirError> {
        let ty_u64 = self.b.ty_u64();
        let mut const_acc: u64 = 0;
        let mut dyn_acc: Option<Id> = None;
        let mut cur_ty = source_elem_ty.clone();

        for (pos, &idx_val) in indices.iter().enumerate() {
            if pos == 0 {
                let stride = u64::from(source_elem_size);
                if stride == 0 {
                    continue;
                }
                if let Some(ci) = self.const_i64_val(idx_val) {
                    const_acc = const_acc.wrapping_add((ci as u64).wrapping_mul(stride));
                    continue;
                }
                let term = self.emit_gep_scaled_index(idx_val, stride, ty_u64)?;
                dyn_acc = Some(match dyn_acc {
                    Some(prev) => self.emit_add_u64(prev, term),
                    None => term,
                });
            } else {
                match cur_ty.clone() {
                    LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                        let (es, _) = lir_type_layout(&elem);
                        let stride = u64::from(es);
                        if stride != 0 {
                            if let Some(ci) = self.const_i64_val(idx_val) {
                                const_acc =
                                    const_acc.wrapping_add((ci as u64).wrapping_mul(stride));
                            } else {
                                let term = self.emit_gep_scaled_index(idx_val, stride, ty_u64)?;
                                dyn_acc = Some(match dyn_acc {
                                    Some(prev) => self.emit_add_u64(prev, term),
                                    None => term,
                                });
                            }
                        }
                        cur_ty = elem.as_ref().clone();
                    }
                    LirType::Struct { fields, packed } => {
                        let fi = self.const_u32_val(idx_val).unwrap_or(0) as usize;
                        if let Some(target_fty) = fields.get(fi) {
                            let foff = self.cached_struct_field_offset(&fields, packed, fi);
                            const_acc = const_acc.wrapping_add(u64::from(foff));
                            cur_ty = target_fty.clone();
                        }
                    }
                    _ => {}
                }
            }
        }
        match (dyn_acc, const_acc) {
            (None, c) => Ok(self.b.const_u64(c)),
            (Some(d), 0) => Ok(d),
            (Some(d), c) => {
                let c_id = self.b.const_u64(c);
                Ok(self.emit_add_u64(d, c_id))
            }
        }
    }

    pub(crate) fn const_i64_val(&self, vid: LirValId) -> Option<i64> {
        let (_, c) = self.func.consts.get(&vid)?;
        match c {
            LirConst::Int { bits, value } => match *bits {
                8 => Some((*value as i8) as i64),
                16 => Some((*value as i16) as i64),
                32 => Some((*value as i32) as i64),
                _ => Some(*value as i64),
            },
            LirConst::Null => Some(0),
            _ => None,
        }
    }

    fn emit_gep_scaled_index(
        &mut self,
        idx_val: LirValId,
        stride: u64,
        ty_u64: Id,
    ) -> Result<Id, AirError> {
        let idx_raw = self.eval_val(idx_val)?;
        let idx_ty = self.type_of_val(idx_val);
        let idx64 = match idx_ty {
            LirType::Int { bits: 64, .. } => idx_raw,
            LirType::Int { .. } => {
                let s = self.b.alloc_id();
                push_inst(&mut self.body, OP_S_CONVERT, &[ty_u64, s, idx_raw]);
                s
            }
            _ => return Ok(self.b.const_u64(0)),
        };
        if stride == 1 {
            return Ok(idx64);
        }
        if stride.is_power_of_two() {
            let sh = self.b.const_u64(u64::from(stride.trailing_zeros()));
            let out = self.b.alloc_id();
            push_inst(
                &mut self.body,
                OP_SHIFT_LEFT_LOGICAL,
                &[ty_u64, out, idx64, sh],
            );
            return Ok(out);
        }
        let c_stride = self.b.const_u64(stride);
        let prod = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_MUL, &[ty_u64, prod, idx64, c_stride]);
        Ok(prod)
    }

    pub(crate) fn emit_add_u64(&mut self, a: Id, b_id: Id) -> Id {
        match (self.b.lookup_const_u64(a), self.b.lookup_const_u64(b_id)) {
            (Some(0), _) => return b_id,
            (_, Some(0)) => return a,
            (Some(va), Some(vb)) => return self.b.const_u64(va.wrapping_add(vb)),
            _ => {}
        }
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

    fn val_dominates_current(&self, vid: LirValId) -> bool {
        if self.escaped_val_vars.contains_key(&vid) || self.func.consts.contains_key(&vid) {
            return true;
        }
        if !self.val_map.contains_key(&vid) {
            return false;
        }
        match self.val_def_scope.get(&vid) {
            Some(&s) => self.scope_stack.contains(&s),
            None => true,
        }
    }

    pub(crate) fn resolve_gep_idx_u32(&self, idx_val: LirValId) -> Option<(LirValId, bool)> {
        let (src, is_signed) = match self.ext32_src.get(&idx_val) {
            Some(&(src, is_signed)) if self.val_dominates_current(src) => (src, is_signed),
            Some(_) => return None,
            None => (idx_val, true),
        };
        let representable = match self.type_of_val(src) {
            LirType::Int { bits: 32, .. } => true,
            LirType::Int { bits: 8, .. } => self.caps.has_int8,
            LirType::Int { bits: 16, .. } => self.caps.has_int16,
            _ => false,
        };
        representable.then_some((src, is_signed))
    }

    pub(crate) fn emit_sat_add_u32_u32(&mut self, base_u32: Id, add_u32: Id) -> Id {
        match (
            self.b.lookup_const_u32(base_u32),
            self.b.lookup_const_u32(add_u32),
        ) {
            (Some(0), _) => return add_u32,
            (_, Some(0)) => return base_u32,
            (Some(a), Some(b)) => return self.b.const_u32(a.saturating_add(b)),
            _ => {}
        }
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let sum = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, sum, base_u32, add_u32]);
        let ok = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_U_GREATER_THAN_EQUAL,
            &[ty_bool, ok, sum, base_u32],
        );
        let c_sat = self.b.const_u32(u32::MAX);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECT, &[ty_u32, out, ok, sum, c_sat]);
        out
    }

    /// Walk a GEP's index list into a constant byte offset plus 32-bit dynamic `(src_vid, is_signed, stride)` terms.
    /// Returns `None` if any term overflows `i64` or cannot be represented in 32-bit integer math.
    pub(crate) fn collect_u32_gep_terms(
        &mut self,
        source_elem_ty: &LirType,
        source_elem_size: u32,
        indices: &[LirValId],
    ) -> Option<U32GepTerms> {
        let mut const_acc: i64 = 0;
        let mut dyn_terms: Vec<(LirValId, bool, u32)> = Vec::new();
        let mut cur_ty = source_elem_ty.clone();

        for (pos, &idx_val) in indices.iter().enumerate() {
            if pos == 0 {
                let stride = source_elem_size;
                if stride == 0 {
                    continue;
                }
                if let Some(ci) = self.const_i64_val(idx_val) {
                    let term = ci.checked_mul(i64::from(stride))?;
                    const_acc = const_acc.checked_add(term)?;
                    continue;
                }
                let (src_vid, is_signed) = self.resolve_gep_idx_u32(idx_val)?;
                dyn_terms.push((src_vid, is_signed, stride));
            } else {
                match cur_ty.clone() {
                    LirType::Array { elem, .. } | LirType::Vec { elem, .. } => {
                        let (stride, _) = lir_type_layout(&elem);
                        if stride != 0 {
                            if let Some(ci) = self.const_i64_val(idx_val) {
                                let term = ci.checked_mul(i64::from(stride))?;
                                const_acc = const_acc.checked_add(term)?;
                            } else {
                                let (src_vid, is_signed) = self.resolve_gep_idx_u32(idx_val)?;
                                dyn_terms.push((src_vid, is_signed, stride));
                            }
                        }
                        cur_ty = elem.as_ref().clone();
                    }
                    LirType::Struct { fields, packed } => {
                        let fi = self.const_u32_val(idx_val).unwrap_or(0) as usize;
                        if let Some(target_fty) = fields.get(fi) {
                            let foff = self.cached_struct_field_offset(&fields, packed, fi);
                            const_acc = const_acc.checked_add(i64::from(foff))?;
                            cur_ty = target_fty.clone();
                        }
                    }
                    _ => {}
                }
            }
        }
        Some((const_acc, dyn_terms))
    }

    /// Evaluate a dynamic GEP index previously validated by [`Self::resolve_gep_idx_u32`] as `u32`.
    pub(crate) fn eval_gep_idx_u32(
        &mut self,
        src_vid: LirValId,
        is_signed: bool,
    ) -> Result<Id, AirError> {
        let raw = self.eval_val(src_vid)?;
        let src_ty = self.type_of_val(src_vid);
        let ty_u32 = self.b.ty_u32();
        match src_ty {
            LirType::Int { bits: 32, .. } => Ok(raw),
            LirType::Int { bits: 8 | 16, .. } => {
                let cv = self.b.alloc_id();
                let op = if is_signed {
                    OP_S_CONVERT
                } else {
                    OP_U_CONVERT
                };
                push_inst(&mut self.body, op, &[ty_u32, cv, raw]);
                Ok(cv)
            }
            _ => unreachable!("filtered by resolve_gep_idx_u32"),
        }
    }

    /// 32-bit saturating GEP for 32-bit-addressed spaces (`StaticWg`, `Local`,
    /// `PrivateConst`, `DynTg`). Keeping offsets out of `u64` lets drivers that lower 64-bit
    /// integers fold bounds checks and vectorize shared-memory loads. Returns `None` when
    /// exactness requires 64-bit arithmetic (for example negative signed offsets cancelling a
    /// positive base).
    pub(crate) fn try_emit_small_space_gep(
        &mut self,
        ptr: &SpvPtrVal,
        source_elem_ty: &LirType,
        source_elem_size: u32,
        indices: &[LirValId],
    ) -> Result<Option<SpvPtrVal>, AirError> {
        let base_off = match *ptr {
            SpvPtrVal::DynTg { offset, .. }
            | SpvPtrVal::StaticWg { offset, .. }
            | SpvPtrVal::PrivateConst { offset, .. }
            | SpvPtrVal::Local { offset, .. } => offset,
            _ => return Ok(None),
        };

        let Some((const_acc, dyn_terms)) =
            self.collect_u32_gep_terms(source_elem_ty, source_elem_size, indices)
        else {
            return Ok(None);
        };

        if const_acc < 0 || const_acc > i64::from(u32::MAX) {
            return Ok(None);
        }
        let base_is_zero = self.b.lookup_const_u32(base_off) == Some(0);
        let has_signed = dyn_terms.iter().any(|&(_, is_signed, _)| is_signed);
        // Signed dynamic indices can only stay 32-bit saturating when no positive offset can
        // cancel a negative index (base == 0, const_acc == 0, and single dynamic term).
        if has_signed && !(base_is_zero && const_acc == 0 && dyn_terms.len() == 1) {
            return Ok(None);
        }

        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let c_sat = self.b.const_u32(u32::MAX);
        let mut acc = base_off;

        for (src_vid, is_signed, stride) in dyn_terms {
            let idx32 = self.eval_gep_idx_u32(src_vid, is_signed)?;
            let max_idx = if is_signed {
                (u32::MAX / stride).min(i32::MAX as u32)
            } else {
                u32::MAX / stride
            };
            let scaled = if stride == 1 {
                idx32
            } else if stride.is_power_of_two() {
                let sh = self.b.const_u32(stride.trailing_zeros());
                let p = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SHIFT_LEFT_LOGICAL,
                    &[ty_u32, p, idx32, sh],
                );
                p
            } else {
                let c_s = self.b.const_u32(stride);
                let p = self.b.alloc_id();
                push_inst(&mut self.body, OP_I_MUL, &[ty_u32, p, idx32, c_s]);
                p
            };
            let safe_term = if !is_signed && stride == 1 {
                scaled
            } else {
                let ok_mul = self.b.alloc_id();
                let c_lim = self.b.const_u32(max_idx + 1);
                push_inst(
                    &mut self.body,
                    crate::spv::OP_U_LESS_THAN,
                    &[ty_bool, ok_mul, idx32, c_lim],
                );
                let out = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, out, ok_mul, scaled, c_sat],
                );
                out
            };
            acc = self.emit_sat_add_u32_u32(acc, safe_term);
        }

        if const_acc > 0 {
            let c_off = self.b.const_u32(const_acc as u32);
            acc = self.emit_sat_add_u32_u32(acc, c_off);
        }

        let updated = match *ptr {
            SpvPtrVal::DynTg {
                tg_base, tg_len, ..
            } => SpvPtrVal::DynTg {
                tg_base,
                tg_len,
                offset: acc,
            },
            SpvPtrVal::StaticWg {
                var_id, byte_size, ..
            } => SpvPtrVal::StaticWg {
                var_id,
                byte_size,
                offset: acc,
            },
            SpvPtrVal::PrivateConst {
                var_id, byte_size, ..
            } => SpvPtrVal::PrivateConst {
                var_id,
                byte_size,
                offset: acc,
            },
            SpvPtrVal::Local {
                var_id, byte_size, ..
            } => SpvPtrVal::Local {
                var_id,
                byte_size,
                offset: acc,
            },
            _ => unreachable!(),
        };
        Ok(Some(updated))
    }

    pub(crate) fn emit_sat_add_u32_u64(&mut self, base_u32: Id, delta_u64: Id) -> Id {
        if let Some(d) = self.b.lookup_const_u64(delta_u64) {
            if d == 0 {
                return base_u32;
            }
            if let Some(b) = self.b.lookup_const_u32(base_u32) {
                let sum = u64::from(b).wrapping_add(d);
                return self.b.const_u32(sum.min(u64::from(u32::MAX)) as u32);
            }
            if d <= u64::from(u32::MAX) {
                let c_d = self.b.const_u32(d as u32);
                return self.emit_sat_add_u32_u32(base_u32, c_d);
            }
        }
        let ty_u64 = self.b.ty_u64();
        let ty_u32 = self.b.ty_u32();
        let ty_bool = self.b.ty_bool();
        let sum64 = if self.b.lookup_const_u32(base_u32) == Some(0) {
            delta_u64
        } else {
            let base64 = self.b.alloc_id();
            push_inst(&mut self.body, OP_U_CONVERT, &[ty_u64, base64, base_u32]);
            self.emit_add_u64(base64, delta_u64)
        };
        let c_max = self.b.const_u64(u32::MAX as u64);
        let fits = self.b.alloc_id();
        push_inst(
            &mut self.body,
            crate::spv::OP_U_LESS_THAN,
            &[ty_bool, fits, sum64, c_max],
        );
        let sum32 = self.b.alloc_id();
        push_inst(&mut self.body, OP_U_CONVERT, &[ty_u32, sum32, sum64]);
        let c_sat = self.b.const_u32(u32::MAX);
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SELECT,
            &[ty_u32, out, fits, sum32, c_sat],
        );
        out
    }

    pub(crate) fn offset_ptr_dynamic(&mut self, ptr: &SpvPtrVal, delta_u64: Id) -> SpvPtrVal {
        match *ptr {
            SpvPtrVal::PushSsbo {
                var_id,
                read_only,
                kind,
                offset,
            } => {
                let off64 = self.push_ssbo_offset_to_u64(offset, kind);
                SpvPtrVal::PushSsbo {
                    var_id,
                    read_only,
                    kind,
                    offset: crate::push_ssbo_gep::PushSsboOffset::BytesU64(
                        self.emit_add_u64(off64, delta_u64),
                    ),
                }
            }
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
            SpvPtrVal::Null
            | SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. } => *ptr,
        }
    }

    pub(crate) fn resolve_lir_ptr(
        &mut self,
        lp: &air2_lower::LirPtr,
    ) -> Result<SpvPtrVal, AirError> {
        if self.ptr_map.contains_key(&lp.val) {
            return self.resolve_ptr_val(lp.val);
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
                if matches!(
                    lp.space,
                    air2_lower::PtrSpace::Device | air2_lower::PtrSpace::Constant
                ) {
                    let raw = self.eval_val(lp.val)?;
                    let src_ty = self.type_of_val(lp.val);
                    let mut va_u64 = self.emit_cast(
                        &LirType::Int {
                            bits: 64,
                            signed: false,
                        },
                        &src_ty,
                        air2_lower::LirCastOp::ZExt,
                        raw,
                    )?;
                    if let Some(off) = lp.const_offset {
                        if off != 0 {
                            let c_off = self.b.const_u64(off as u64);
                            va_u64 = self.emit_add_u64(va_u64, c_off);
                        }
                    }
                    return self.resolve_guest_va_cached(va_u64);
                }
                return Err(AirError::Unsupported(
                    "flat physical pointer in non-device/constant space is unsupported".to_string(),
                ));
            }
            _ => {}
        }
        self.resolve_ptr_val(lp.val)
    }

    pub(crate) fn resolve_ptr_val(&mut self, vid: LirValId) -> Result<SpvPtrVal, AirError> {
        if let Some(&p) = self.ptr_map.get(&vid) {
            if self.escaped_val_vars.contains_key(&vid)
                && self
                    .val_def_scope
                    .get(&vid)
                    .is_none_or(|s| !self.scope_stack.contains(s))
                && matches!(
                    self.type_of_val(vid),
                    LirType::Ptr {
                        space: air2_lower::PtrSpace::Device | air2_lower::PtrSpace::Constant
                    }
                )
            {
                let guest_va = self.eval_val(vid)?;
                return self.resolve_guest_va_cached(guest_va);
            }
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
            LirType::Bool | LirType::Int { bits: 1, .. } => {
                let c1 = self.b.const_u32(1);
                let c0 = self.b.const_u32(0);
                let u = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_u32, u, val, c1, c0]);
                Ok(u)
            }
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
                LirType::Int { bits: 16, .. } => {
                    Ok(self.b.const_scalar32(spv_ty, (*value as u16) as u32))
                }
                LirType::Int { bits: 8, .. } => {
                    Ok(self.b.const_scalar32(spv_ty, (*value as u8) as u32))
                }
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
            SpvPtrVal::PushSsbo { offset, kind, .. } => {
                let idx = self.register_tagged_candidate(p);
                let sat = self.push_ssbo_offset_to_sat_bytes_u32(offset, kind);
                (self.b.const_u32(idx), sat)
            }
            SpvPtrVal::Buffer { offset, .. } => {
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
                push_inst(
                    &mut self.body,
                    OP_SELECT,
                    &[ty_u32, sat, fits, off32, c_sat],
                );
                (self.b.const_u32(idx), sat)
            }
            SpvPtrVal::Texture { .. }
            | SpvPtrVal::Sampler { .. }
            | SpvPtrVal::AccelStruct { .. } => {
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
            if matches!(
                gp,
                SpvPtrVal::StaticWg { .. } | SpvPtrVal::PrivateConst { .. }
            ) {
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
                // PushSsbo roots are proven single-root and never enter cross-root selects/phis.
                SpvPtrVal::DynTg { .. } | SpvPtrVal::Buffer { .. } => Some((vid.0, *p)),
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
                if matches!(
                    self.global_ptrs.get(root),
                    Some(SpvPtrVal::PrivateConst { .. })
                ) {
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
        push_inst(
            &mut self.body,
            OP_BITWISE_AND,
            &[ty_u32, abs_b, bits, c_abs],
        );
        let is_nan = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_U_GREATER_THAN,
            &[ty_bool, is_nan, abs_b, c_inf],
        );
        let hi_trunc = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, hi_trunc, bits, c16],
        );
        let lsb = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, lsb, hi_trunc, c1]);
        let bias = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, bias, c_7fff, lsb]);
        let biased = self.b.alloc_id();
        push_inst(&mut self.body, OP_I_ADD, &[ty_u32, biased, bits, bias]);
        let rounded = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SHIFT_RIGHT_LOGICAL,
            &[ty_u32, rounded, biased, c16],
        );
        let nan_bf16 = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_BITWISE_OR,
            &[ty_u32, nan_bf16, hi_trunc, c_qnan],
        );
        let out = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_SELECT,
            &[ty_u32, out, is_nan, nan_bf16, rounded],
        );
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
        push_inst(
            &mut self.body,
            OP_SHIFT_LEFT_LOGICAL,
            &[ty_u32, sh, u32_v, c16],
        );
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
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[spv_ty, t, self.b.glsl_ext_id, GLSL_TRUNC, a0],
        );
        let frac = self.b.alloc_id();
        push_inst(&mut self.body, OP_F_SUB, &[spv_ty, frac, a0, t]);
        let abs_frac = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[spv_ty, abs_frac, self.b.glsl_ext_id, GLSL_FABS, frac],
        );
        let up = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_F_ORD_GREATER_THAN_EQUAL,
            &[bool_ty, up, abs_frac, c_half],
        );
        let sgn = self.b.alloc_id();
        push_inst(
            &mut self.body,
            OP_EXT_INST,
            &[spv_ty, sgn, self.b.glsl_ext_id, GLSL_FSIGN, a0],
        );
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
            (LirType::Vec { elem: se, len: sl }, LirType::Vec { elem: de, len: dl })
                if sl == dl
                    && matches!(se.as_ref(), LirType::Int { bits: 16, .. })
                    && matches!(de.as_ref(), LirType::BF16) =>
            {
                let se_spv = self.lower_type(se)?;
                let dst_spv = self.lower_type(dst_ty)?;
                let mut lanes = Vec::with_capacity(*dl as usize);
                for c in 0..u32::from(*dl) {
                    let e = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[se_spv, e, operand, c],
                    );
                    lanes.push(self.bf16_scalar_from_u16(e));
                }
                let out = self.b.alloc_id();
                let mut ops = vec![dst_spv, out];
                ops.extend(lanes);
                push_inst(&mut self.body, OP_COMPOSITE_CONSTRUCT, &ops);
                Ok(Some(out))
            }
            (LirType::Vec { elem: se, len: sl }, LirType::Vec { elem: de, len: dl })
                if sl == dl
                    && matches!(se.as_ref(), LirType::BF16)
                    && matches!(de.as_ref(), LirType::Int { bits: 16, .. }) =>
            {
                let ty_f32 = self.b.ty_f32();
                let dst_spv = self.lower_type(dst_ty)?;
                let mut lanes = Vec::with_capacity(*dl as usize);
                for c in 0..u32::from(*dl) {
                    let e = self.b.alloc_id();
                    push_inst(
                        &mut self.body,
                        OP_COMPOSITE_EXTRACT,
                        &[ty_f32, e, operand, c],
                    );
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
        Self::scan_spv_defs(
            blocks,
            &mut scopes,
            &mut next_s,
            &mut def_counts,
            &mut def_scope,
        );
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
        Self::scan_spv_escaped_uses(
            blocks,
            &mut scopes2,
            &mut next_s2,
            &def_scope,
            &mut need_spill,
        );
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
                    air2_lower::LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        let ts = *next_s;
                        *next_s += 1;
                        scopes.push(ts);
                        Self::scan_spv_defs(then_blocks, scopes, next_s, counts, def_scope);
                        if !else_blocks.is_empty() {
                            let es = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = es;
                            Self::scan_spv_defs(else_blocks, scopes, next_s, counts, def_scope);
                        }
                        scopes.pop();
                    }
                    air2_lower::LirInst::Loop { body, .. } => {
                        let ls = *next_s;
                        *next_s += 1;
                        scopes.push(ls);
                        Self::scan_spv_defs(body, scopes, next_s, counts, def_scope);
                        scopes.pop();
                    }
                    air2_lower::LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        let ss = *next_s;
                        *next_s += 1;
                        scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = cs;
                            Self::scan_spv_defs(cb, scopes, next_s, counts, def_scope);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = ds;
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
                    air2_lower::LirInst::If {
                        then_blocks,
                        else_blocks,
                        ..
                    } => {
                        let ts = *next_s;
                        *next_s += 1;
                        scopes.push(ts);
                        Self::scan_spv_escaped_uses(then_blocks, scopes, next_s, def_scope, out);
                        if !else_blocks.is_empty() {
                            let es = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = es;
                            Self::scan_spv_escaped_uses(
                                else_blocks,
                                scopes,
                                next_s,
                                def_scope,
                                out,
                            );
                        }
                        scopes.pop();
                    }
                    air2_lower::LirInst::Loop { body, .. } => {
                        let ls = *next_s;
                        *next_s += 1;
                        scopes.push(ls);
                        Self::scan_spv_escaped_uses(body, scopes, next_s, def_scope, out);
                        scopes.pop();
                    }
                    air2_lower::LirInst::Switch {
                        cases,
                        default_blocks,
                        ..
                    } => {
                        let ss = *next_s;
                        *next_s += 1;
                        scopes.push(ss);
                        for (_, cb) in cases {
                            let cs = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = cs;
                            Self::scan_spv_escaped_uses(cb, scopes, next_s, def_scope, out);
                        }
                        if !default_blocks.is_empty() {
                            let ds = *next_s;
                            *next_s += 1;
                            *scopes.last_mut().unwrap() = ds;
                            Self::scan_spv_escaped_uses(
                                default_blocks,
                                scopes,
                                next_s,
                                def_scope,
                                out,
                            );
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
            SpvPtrVal::DynTg {
                tg_base: b1,
                tg_len: l1,
                ..
            },
            SpvPtrVal::DynTg {
                tg_base: b2,
                tg_len: l2,
                ..
            },
        ) => b1 == b2 && l1 == l2,
        (
            SpvPtrVal::Buffer {
                base_va: a1,
                byte_len: l1,
                access: c1,
                ..
            },
            SpvPtrVal::Buffer {
                base_va: a2,
                byte_len: l2,
                access: c2,
                ..
            },
        ) => a1 == a2 && l1 == l2 && c1 == c2,
        _ => false,
    }
}
