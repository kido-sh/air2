// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! `SPV_KHR_ray_query` emission for `air2-spirv`: Set 3 `OpTypeAccelerationStructureKHR`,
//! `<= 8` Function-scoped `OpTypeRayQueryKHR` locals, and definite-initialization CFG guards.

use std::collections::{BTreeSet, HashMap};

use air2_core::error::AirError;
use air2_core::BDA_SET_ACCEL_STRUCT;
use air2_lower::{
    LirBlock, LirInst, LirProgram, LirPtr, LirRayQueryField, LirType, LirValId, LocalId, RootId,
    MAX_RAY_QUERIES_PER_SHADER,
};

use crate::emit::{FuncEmitCtx, SpvPtrVal};
use crate::spv::{
    push_inst, Id, SpvBuilder, DEC_BINDING, DEC_DESCRIPTOR_SET, OP_BITWISE_AND, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_I_ADD, OP_LABEL, OP_LOAD, OP_LOGICAL_NOT,
    OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
    OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR, OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
    OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
    OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
    OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
    OP_RAY_QUERY_GET_INTERSECTION_T_KHR, OP_RAY_QUERY_INITIALIZE_KHR, OP_RAY_QUERY_PROCEED_KHR,
    OP_RAY_QUERY_TERMINATE_KHR, OP_SELECT, OP_SELECTION_MERGE, OP_STORE, OP_VARIABLE, SC_FUNCTION,
    SC_UNIFORM_CONSTANT,
};

/// Paired SPIR-V Function variables for a ray query: `(rq_var, init_bool_var, flip_bool_var)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayQuerySlot {
    pub(crate) rq_var: Id,
    pub(crate) init_var: Id,
    pub(crate) flip_var: Id,
}

/// Declare Set 3 `OpTypeAccelerationStructureKHR` globals for every acceleration structure in `program`.
pub(crate) fn declare_accel_structs(
    b: &mut SpvBuilder,
    program: &LirProgram,
    root_resource_ptrs: &mut HashMap<RootId, SpvPtrVal>,
) {
    if program.graphics.accel_structs.is_empty() {
        return;
    }
    let ty_as = b.ty_accel_struct();
    let ptr_as = b.ty_ptr(SC_UNIFORM_CONSTANT, ty_as);
    for a in &program.graphics.accel_structs {
        let var_id = b.global_var(ptr_as, SC_UNIFORM_CONSTANT, None);
        b.decorate(var_id, DEC_DESCRIPTOR_SET, &[BDA_SET_ACCEL_STRUCT]);
        b.decorate(var_id, DEC_BINDING, &[a.metal_slot]);
        b.name(var_id, &format!("accel_{}", a.metal_slot));
        root_resource_ptrs.insert(a.root, SpvPtrVal::AccelStruct { var_id });
    }
}

fn collect_ray_query_locals(blocks: &[LirBlock], out: &mut BTreeSet<LocalId>) {
    for bb in blocks {
        for inst in &bb.insts {
            match inst {
                LirInst::RayQueryInit { query, .. }
                | LirInst::RayQueryProceed { query, .. }
                | LirInst::RayQueryConfirm { query }
                | LirInst::RayQueryTerminate { query }
                | LirInst::RayQueryGet { query, .. } => {
                    out.insert(*query);
                }
                LirInst::If {
                    then_blocks,
                    else_blocks,
                    ..
                } => {
                    collect_ray_query_locals(then_blocks, out);
                    collect_ray_query_locals(else_blocks, out);
                }
                LirInst::Switch {
                    cases,
                    default_blocks,
                    ..
                } => {
                    for (_, cb) in cases {
                        collect_ray_query_locals(cb, out);
                    }
                    collect_ray_query_locals(default_blocks, out);
                }
                LirInst::Loop { body, .. } => {
                    collect_ray_query_locals(body, out);
                }
                _ => {}
            }
        }
    }
}

impl<'a> FuncEmitCtx<'a> {
    /// Pre-allocate Function-scoped `OpTypeRayQueryKHR` variables and paired `bool`
    /// definite-initialization guards (`false` at function entry), enforcing `<= 8` cap.
    pub(crate) fn preallocate_ray_queries(&mut self, blocks: &[LirBlock]) -> Result<(), AirError> {
        let mut ids = BTreeSet::new();
        collect_ray_query_locals(blocks, &mut ids);
        if ids.is_empty() {
            return Ok(());
        }
        if !self.caps.has_ray_query {
            return Err(AirError::Unsupported(
                "SPV_KHR_ray_query requires caps.has_ray_query".to_string(),
            ));
        }
        if ids.len() > MAX_RAY_QUERIES_PER_SHADER as usize {
            return Err(AirError::Unsupported(format!(
                "shader uses {} ray queries, exceeding hard cap {MAX_RAY_QUERIES_PER_SHADER}",
                ids.len()
            )));
        }
        let ty_rq = self.b.ty_ray_query();
        let ptr_fn_rq = self.b.ty_ptr(SC_FUNCTION, ty_rq);
        let ty_bool = self.b.ty_bool();
        let ptr_fn_bool = self.b.ty_ptr(SC_FUNCTION, ty_bool);
        let c_false = self.b.const_bool(false);

        for lid in ids {
            let rq_var = self.b.alloc_id();
            let init_var = self.b.alloc_id();
            let flip_var = self.b.alloc_id();
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn_rq, rq_var, SC_FUNCTION]);
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn_bool, init_var, SC_FUNCTION]);
            push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn_bool, flip_var, SC_FUNCTION]);
            push_inst(&mut self.body, OP_STORE, &[init_var, c_false]);
            push_inst(&mut self.body, OP_STORE, &[flip_var, c_false]);
            self.ray_query_vars.insert(
                lid,
                RayQuerySlot {
                    rq_var,
                    init_var,
                    flip_var,
                },
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_ray_query_init(
        &mut self,
        query: LocalId,
        accel: &LirPtr,
        flags: LirValId,
        cull_mask: LirValId,
        tmin: LirValId,
        tmax: LirValId,
        origin: LirValId,
        dir: LirValId,
        flip_front_face: LirValId,
    ) -> Result<(), AirError> {
        let slot = *self.ray_query_vars.get(&query).ok_or_else(|| {
            AirError::Lower(format!("undeclared ray query local {:?}", query))
        })?;
        let accel_ptr = self.resolve_lir_ptr(accel)?;
        let SpvPtrVal::AccelStruct { var_id: accel_var } = accel_ptr else {
            return Err(AirError::Lower(
                "RayQueryInit accel operand is not an AccelerationStructureKHR".to_string(),
            ));
        };
        let ty_as = self.b.ty_accel_struct();
        let accel_val = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_as, accel_val, accel_var]);

        let raw_flags = self.eval_val(flags)?;
        let flags_u32 = self.coerce_int_to_u32(raw_flags, flags)?;
        let raw_mask = self.eval_val(cull_mask)?;
        let mask_u32 = self.coerce_int_to_u32(raw_mask, cull_mask)?;
        let ty_u32 = self.b.ty_u32();
        let c_ff = self.b.const_u32(0xFF);
        let mask8 = self.b.alloc_id();
        push_inst(&mut self.body, OP_BITWISE_AND, &[ty_u32, mask8, mask_u32, c_ff]);

        let origin_v = self.eval_val(origin)?;
        let tmin_v = self.eval_val(tmin)?;
        let dir_v = self.eval_val(dir)?;
        let tmax_v = self.eval_val(tmax)?;

        push_inst(
            &mut self.body,
            OP_RAY_QUERY_INITIALIZE_KHR,
            &[
                slot.rq_var,
                accel_val,
                flags_u32,
                mask8,
                origin_v,
                tmin_v,
                dir_v,
                tmax_v,
            ],
        );
        let c_true = self.b.const_bool(true);
        let flip_v = self.eval_val(flip_front_face)?;
        push_inst(&mut self.body, OP_STORE, &[slot.init_var, c_true]);
        push_inst(&mut self.body, OP_STORE, &[slot.flip_var, flip_v]);
        Ok(())
    }

    pub(crate) fn emit_ray_query_proceed(&mut self, query: LocalId) -> Result<Id, AirError> {
        let slot = *self.ray_query_vars.get(&query).ok_or_else(|| {
            AirError::Lower(format!("undeclared ray query local {:?}", query))
        })?;
        let ty_bool = self.b.ty_bool();
        let ptr_fn_bool = self.b.ty_ptr(SC_FUNCTION, ty_bool);
        let res_var = self.b.alloc_id();
        let c_false = self.b.const_bool(false);
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn_bool, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c_false]);

        let is_init = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_bool, is_init, slot.init_var]);

        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[is_init, lbl_then, lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let p = self.b.alloc_id();
        push_inst(&mut self.body, OP_RAY_QUERY_PROCEED_KHR, &[ty_bool, p, slot.rq_var]);
        push_inst(&mut self.body, OP_STORE, &[res_var, p]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_bool, out, res_var]);
        Ok(out)
    }

    pub(crate) fn emit_ray_query_void_op(
        &mut self,
        query: LocalId,
        confirm: bool,
    ) -> Result<(), AirError> {
        let slot = *self.ray_query_vars.get(&query).ok_or_else(|| {
            AirError::Lower(format!("undeclared ray query local {:?}", query))
        })?;
        let ty_bool = self.b.ty_bool();
        let is_init = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_bool, is_init, slot.init_var]);

        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[is_init, lbl_then, lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let op = if confirm {
            OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR
        } else {
            OP_RAY_QUERY_TERMINATE_KHR
        };
        push_inst(&mut self.body, op, &[slot.rq_var]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        Ok(())
    }

    pub(crate) fn emit_ray_query_get(
        &mut self,
        ty: &LirType,
        query: LocalId,
        committed: bool,
        field: LirRayQueryField,
    ) -> Result<Id, AirError> {
        let slot = *self.ray_query_vars.get(&query).ok_or_else(|| {
            AirError::Lower(format!("undeclared ray query local {:?}", query))
        })?;
        let spv_ty = self.lower_type(ty)?;
        let ptr_fn = self.b.ty_ptr(SC_FUNCTION, spv_ty);
        let res_var = self.b.alloc_id();
        let c_null = self.b.const_null(spv_ty);
        push_inst(&mut self.vars, OP_VARIABLE, &[ptr_fn, res_var, SC_FUNCTION]);
        push_inst(&mut self.body, OP_STORE, &[res_var, c_null]);

        let ty_bool = self.b.ty_bool();
        let is_init = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[ty_bool, is_init, slot.init_var]);

        let lbl_then = self.b.alloc_id();
        let lbl_merge = self.b.alloc_id();
        push_inst(&mut self.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        push_inst(&mut self.body, OP_BRANCH_CONDITIONAL, &[is_init, lbl_then, lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_then]);
        let c_inter = self.b.const_u32(u32::from(committed));
        let ty_u32 = self.b.ty_u32();
        let ty_f32 = self.b.ty_f32();
        let ty_v2f = self.b.ty_vec(ty_f32, 2);

        let (raw_ty, raw_val) = match field {
            LirRayQueryField::Kind => {
                let k = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                    &[ty_u32, k, slot.rq_var, c_inter],
                );
                let val = if committed {
                    k
                } else {
                    // SPIR-V CandidateIntersection: 0=Triangle, 1=AABB -> Metal: 1=triangle, 2=bounding_box.
                    let c1 = self.b.const_u32(1);
                    let shifted = self.b.alloc_id();
                    push_inst(&mut self.body, OP_I_ADD, &[ty_u32, shifted, k, c1]);
                    shifted
                };
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    val,
                )
            }
            LirRayQueryField::Distance => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                    &[ty_f32, v, slot.rq_var, c_inter],
                );
                (LirType::F32, v)
            }
            LirRayQueryField::PrimitiveId => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                    &[ty_u32, v, slot.rq_var, c_inter],
                );
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    v,
                )
            }
            LirRayQueryField::GeometryId => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                    &[ty_u32, v, slot.rq_var, c_inter],
                );
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    v,
                )
            }
            LirRayQueryField::InstanceId => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                    &[ty_u32, v, slot.rq_var, c_inter],
                );
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    v,
                )
            }
            LirRayQueryField::InstanceCustomData => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
                    &[ty_u32, v, slot.rq_var, c_inter],
                );
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    v,
                )
            }
            LirRayQueryField::Barycentrics => {
                let v = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    &[ty_v2f, v, slot.rq_var, c_inter],
                );
                (
                    LirType::Vec {
                        elem: std::sync::Arc::new(LirType::F32),
                        len: 2,
                    },
                    v,
                )
            }
            LirRayQueryField::FrontFace => {
                let ff = self.b.alloc_id();
                push_inst(
                    &mut self.body,
                    OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                    &[ty_bool, ff, slot.rq_var, c_inter],
                );
                let flip_val = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOAD, &[ty_bool, flip_val, slot.flip_var]);
                let inv = self.b.alloc_id();
                push_inst(&mut self.body, OP_LOGICAL_NOT, &[ty_bool, inv, ff]);
                let eff = self.b.alloc_id();
                push_inst(&mut self.body, OP_SELECT, &[ty_bool, eff, flip_val, inv, ff]);
                (LirType::Bool, eff)
            }
        };

        let adapted = if raw_ty == *ty {
            raw_val
        } else {
            self.emit_cast(ty, &raw_ty, air2_lower::LirCastOp::ZExt, raw_val)?
        };
        push_inst(&mut self.body, OP_STORE, &[res_var, adapted]);
        push_inst(&mut self.body, OP_BRANCH, &[lbl_merge]);

        push_inst(&mut self.body, OP_LABEL, &[lbl_merge]);
        let out = self.b.alloc_id();
        push_inst(&mut self.body, OP_LOAD, &[spv_ty, out, res_var]);
        Ok(out)
    }

    pub(crate) fn emit_ray_query_inst(&mut self, inst: &LirInst) -> Result<(), AirError> {
        match inst {
            LirInst::RayQueryInit {
                query,
                accel,
                flags,
                cull_mask,
                tmin,
                tmax,
                origin,
                dir,
                flip_front_face,
            } => self.emit_ray_query_init(
                *query,
                accel,
                *flags,
                *cull_mask,
                *tmin,
                *tmax,
                *origin,
                *dir,
                *flip_front_face,
            ),
            LirInst::RayQueryProceed { result, query } => {
                self.val_types.insert(*result, LirType::Bool);
                let v = self.emit_ray_query_proceed(*query)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            LirInst::RayQueryConfirm { query } => self.emit_ray_query_void_op(*query, true),
            LirInst::RayQueryTerminate { query } => self.emit_ray_query_void_op(*query, false),
            LirInst::RayQueryGet {
                result,
                ty,
                query,
                committed,
                field,
            } => {
                self.val_types.insert(*result, ty.clone());
                let v = self.emit_ray_query_get(ty, *query, *committed, *field)?;
                self.val_map.insert(*result, v);
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
