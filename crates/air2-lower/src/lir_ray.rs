// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Apple Metal 3/4 `metal::raytracing` lowering into canonical `RayQuery*` LIR ops.
//!
//! Translates both one-shot `@air.intersect.*` and step-wise `@air.*_intersection_query*`
//! intrinsics into backend-agnostic `RayQueryInit` / `RayQueryProceed` / `RayQueryConfirm` /
//! `RayQueryTerminate` / `RayQueryGet` instructions under hard capability and query-count caps.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{AirConst, AirFunction, AirValueKind, BlockId, TypeId, ValueId};
use air2_core::error::AirError;
use air2_core::refusal::{Air2Refusal, RefusalReason};

use crate::air_util::is_raytracing_intrinsic;
use crate::lir::{
    LirBinOp, LirBlock, LirCmpPred, LirConst, LirInst, LirType, LirValId, LocalId,
};
use crate::lir_inst::build_lir_ptr;
use crate::lir_lower::{LirLowerState, PtrMetaMap};

/// Hard per-shader limit on opaque `OpTypeRayQueryKHR` local allocations.
pub const MAX_RAY_QUERIES_PER_SHADER: u32 = 8;

/// SPIR-V `RayFlags` bit constants matching `SPV_KHR_ray_query`.
const RF_FORCE_OPAQUE: u32 = 0x0001;
const RF_FORCE_NO_OPAQUE: u32 = 0x0002;
const RF_TERMINATE_ON_FIRST_HIT: u32 = 0x0004;
const RF_CULL_BACK_FACING: u32 = 0x0010;
const RF_CULL_FRONT_FACING: u32 = 0x0020;
const RF_CULL_OPAQUE: u32 = 0x0040;
const RF_CULL_NO_OPAQUE: u32 = 0x0080;
const RF_SKIP_TRIANGLES: u32 = 0x0100;
const RF_SKIP_AABBS: u32 = 0x0200;

/// Canonical intersection attribute queried from a [`LirInst::RayQueryGet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirRayQueryField {
    Kind,
    Distance,
    PrimitiveId,
    GeometryId,
    InstanceId,
    InstanceCustomData,
    Barycentrics,
    FrontFace,
}

#[derive(Debug, Clone, Copy)]
struct RayIntersectMeta {
    query: LocalId,
    has_instancing: bool,
    has_triangle_data: bool,
}

/// Per-function state for lowering Apple AIR raytracing intrinsics into canonical LIR.
pub(crate) struct RayLowerState {
    shader_name: String,
    pub(crate) has_ray_query: bool,
    next_local: u32,
    ray_query_count: u32,
    next_synth_val: u32,
    intersect_results: HashMap<ValueId, RayIntersectMeta>,
}

impl RayLowerState {
    pub(crate) fn new(
        shader_name: &str,
        has_ray_query: bool,
        next_local: u32,
        initial_query_count: u32,
        next_synth_val: u32,
    ) -> Result<Self, AirError> {
        if initial_query_count > MAX_RAY_QUERIES_PER_SHADER {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedRayTracing,
                shader_name,
                format!(
                    "shader allocates {initial_query_count} ray queries, exceeding cap {MAX_RAY_QUERIES_PER_SHADER}"
                ),
            )
            .into_error());
        }
        if initial_query_count > 0 && !has_ray_query {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedRayTracing,
                shader_name,
                "raytracing intersection_query requires VK_KHR_ray_query",
            )
            .into_error());
        }
        Ok(Self {
            shader_name: shader_name.to_string(),
            has_ray_query,
            next_local,
            ray_query_count: initial_query_count,
            next_synth_val,
            intersect_results: HashMap::new(),
        })
    }

    fn alloc_query(&mut self) -> Result<LocalId, AirError> {
        if !self.has_ray_query {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedRayTracing,
                &self.shader_name,
                "raytracing requires VK_KHR_ray_query",
            )
            .into_error());
        }
        if self.ray_query_count >= MAX_RAY_QUERIES_PER_SHADER {
            return Err(Air2Refusal::new(
                RefusalReason::UnsupportedRayTracing,
                &self.shader_name,
                format!(
                    "ray query allocation count exceeds hard cap {MAX_RAY_QUERIES_PER_SHADER}"
                ),
            )
            .into_error());
        }
        let lid = LocalId(self.next_local);
        self.next_local = self.next_local.saturating_add(1);
        self.ray_query_count += 1;
        Ok(lid)
    }

    fn alloc_val(&mut self) -> LirValId {
        let id = LirValId(self.next_synth_val);
        self.next_synth_val = self.next_synth_val.saturating_add(1);
        id
    }
}

fn has_dot_tag(name: &str, tag: &str) -> bool {
    name.split('.').any(|part| part == tag)
}

fn const_int_arg(state: &LirLowerState<'_>, func: &AirFunction, val_id: ValueId) -> Option<i64> {
    let val = state.air.resolve_value(func, val_id).ok()?;
    match val.kind {
        AirValueKind::Const(AirConst::Int(v)) => Some(v as i64),
        AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => Some(0),
        _ => None,
    }
}

fn emit_eq_const_int(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    ray: &mut RayLowerState,
    val_id: ValueId,
    target: u64,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    out: &mut Vec<LirInst>,
) -> Result<LirValId, AirError> {
    state.record_operand_const(func, val_id, fn_consts)?;
    let vty = state.air.resolve_value(func, val_id)?.ty;
    let lty = state.lower_type(vty)?;
    let (const_ty, const_val) = match lty {
        LirType::Bool => (LirType::Bool, LirConst::Bool(target != 0)),
        LirType::Int { bits, signed } => (
            LirType::Int { bits, signed },
            LirConst::Int {
                bits,
                value: target,
            },
        ),
        _ => (
            LirType::Int {
                bits: 32,
                signed: false,
            },
            LirConst::Int {
                bits: 32,
                value: target,
            },
        ),
    };
    let cid = ray.alloc_val();
    fn_consts.insert(cid, (const_ty, const_val));
    let cmp = ray.alloc_val();
    out.push(LirInst::Cmp {
        result: cmp,
        pred: LirCmpPred::IEq,
        lhs: LirValId(val_id as u32),
        rhs: cid,
    });
    Ok(cmp)
}

fn emit_or_flag_if(
    ray: &mut RayLowerState,
    cur_flags: LirValId,
    cond: LirValId,
    bit_val: LirValId,
    zero_u32: LirValId,
    out: &mut Vec<LirInst>,
) -> LirValId {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let sel = ray.alloc_val();
    out.push(LirInst::Select {
        result: sel,
        ty: u32_ty.clone(),
        cond,
        true_val: bit_val,
        false_val: zero_u32,
    });
    let next = ray.alloc_val();
    out.push(LirInst::BinOp {
        result: next,
        ty: u32_ty,
        op: LirBinOp::Or,
        lhs: cur_flags,
        rhs: sel,
    });
    next
}

#[allow(clippy::too_many_arguments)]
fn build_ray_flags(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    ray: &mut RayLowerState,
    winding_val: Option<ValueId>,
    cull_mode_val: Option<ValueId>,
    opacity_cull_val: Option<ValueId>,
    force_opacity_val: Option<ValueId>,
    geom_type_val: Option<ValueId>,
    accept_any_val: Option<ValueId>,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    out: &mut Vec<LirInst>,
) -> Result<(LirValId, LirValId, bool), AirError> {
    let u32_ty = LirType::Int {
        bits: 32,
        signed: false,
    };
    let const_u32_id = |ray: &mut RayLowerState,
                        fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
                        v: u32|
     -> LirValId {
        let id = ray.alloc_val();
        fn_consts.insert(
            id,
            (
                LirType::Int {
                    bits: 32,
                    signed: false,
                },
                LirConst::Int {
                    bits: 32,
                    value: u64::from(v),
                },
            ),
        );
        id
    };

    let winding_c = match winding_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(0),
    };
    let cull_c = match cull_mode_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(0),
    };
    let opac_c = match opacity_cull_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(0),
    };
    let force_c = match force_opacity_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(0),
    };
    let geom_c = match geom_type_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(3),
    };
    let accept_c = match accept_any_val {
        Some(v) => const_int_arg(state, func, v),
        None => Some(0),
    };

    let flip_id = match winding_c {
        Some(w) => {
            let id = ray.alloc_val();
            fn_consts.insert(id, (LirType::Bool, LirConst::Bool(w == 1)));
            id
        }
        None => emit_eq_const_int(
            state,
            func,
            ray,
            winding_val.expect("winding"),
            1,
            fn_consts,
            out,
        )?,
    };

    let mut static_flags = 0u32;
    if let (Some(cm), Some(w)) = (cull_c, winding_c) {
        let flip = w == 1;
        match (cm, flip) {
            (1, false) | (2, true) => static_flags |= RF_CULL_FRONT_FACING,
            (2, false) | (1, true) => static_flags |= RF_CULL_BACK_FACING,
            _ => {}
        }
    }
    if let Some(oc) = opac_c {
        match oc {
            1 => static_flags |= RF_CULL_OPAQUE,
            2 => static_flags |= RF_CULL_NO_OPAQUE,
            _ => {}
        }
    }
    if let Some(fo) = force_c {
        match fo {
            1 => static_flags |= RF_FORCE_OPAQUE,
            2 => static_flags |= RF_FORCE_NO_OPAQUE,
            _ => {}
        }
    }
    if let Some(gt) = geom_c {
        match gt {
            1 => static_flags |= RF_SKIP_AABBS,
            2 => static_flags |= RF_SKIP_TRIANGLES,
            _ => {}
        }
    }
    if let Some(aa) = accept_c {
        if aa != 0 {
            static_flags |= RF_TERMINATE_ON_FIRST_HIT;
        }
    }

    let is_forced_opaque = force_c == Some(1);
    let mut flags_id = const_u32_id(ray, fn_consts, static_flags);
    let zero_u32 = const_u32_id(ray, fn_consts, 0);

    // Dynamic cull_mode and/or winding.
    if cull_c.is_none() || winding_c.is_none() {
        let c_front = const_u32_id(ray, fn_consts, RF_CULL_FRONT_FACING);
        let c_back = const_u32_id(ray, fn_consts, RF_CULL_BACK_FACING);
        let bit_for_1 = ray.alloc_val();
        out.push(LirInst::Select {
            result: bit_for_1,
            ty: u32_ty.clone(),
            cond: flip_id,
            true_val: c_back,
            false_val: c_front,
        });
        let bit_for_2 = ray.alloc_val();
        out.push(LirInst::Select {
            result: bit_for_2,
            ty: u32_ty.clone(),
            cond: flip_id,
            true_val: c_front,
            false_val: c_back,
        });
        match cull_c {
            Some(1) => {
                let next = ray.alloc_val();
                out.push(LirInst::BinOp {
                    result: next,
                    ty: u32_ty.clone(),
                    op: LirBinOp::Or,
                    lhs: flags_id,
                    rhs: bit_for_1,
                });
                flags_id = next;
            }
            Some(2) => {
                let next = ray.alloc_val();
                out.push(LirInst::BinOp {
                    result: next,
                    ty: u32_ty.clone(),
                    op: LirBinOp::Or,
                    lhs: flags_id,
                    rhs: bit_for_2,
                });
                flags_id = next;
            }
            Some(_) => {}
            None => {
                let cv = cull_mode_val.expect("cull_mode");
                let is1 = emit_eq_const_int(state, func, ray, cv, 1, fn_consts, out)?;
                flags_id = emit_or_flag_if(ray, flags_id, is1, bit_for_1, zero_u32, out);
                let is2 = emit_eq_const_int(state, func, ray, cv, 2, fn_consts, out)?;
                flags_id = emit_or_flag_if(ray, flags_id, is2, bit_for_2, zero_u32, out);
            }
        }
    }

    if opac_c.is_none() {
        let ov = opacity_cull_val.expect("opacity_cull");
        let is1 = emit_eq_const_int(state, func, ray, ov, 1, fn_consts, out)?;
        let b1 = const_u32_id(ray, fn_consts, RF_CULL_OPAQUE);
        flags_id = emit_or_flag_if(ray, flags_id, is1, b1, zero_u32, out);
        let is2 = emit_eq_const_int(state, func, ray, ov, 2, fn_consts, out)?;
        let b2 = const_u32_id(ray, fn_consts, RF_CULL_NO_OPAQUE);
        flags_id = emit_or_flag_if(ray, flags_id, is2, b2, zero_u32, out);
    }

    if force_c.is_none() {
        let fv = force_opacity_val.expect("force_opacity");
        let is1 = emit_eq_const_int(state, func, ray, fv, 1, fn_consts, out)?;
        let b1 = const_u32_id(ray, fn_consts, RF_FORCE_OPAQUE);
        flags_id = emit_or_flag_if(ray, flags_id, is1, b1, zero_u32, out);
        let is2 = emit_eq_const_int(state, func, ray, fv, 2, fn_consts, out)?;
        let b2 = const_u32_id(ray, fn_consts, RF_FORCE_NO_OPAQUE);
        flags_id = emit_or_flag_if(ray, flags_id, is2, b2, zero_u32, out);
    }

    if geom_c.is_none() {
        let gv = geom_type_val.expect("geom_type");
        let is1 = emit_eq_const_int(state, func, ray, gv, 1, fn_consts, out)?;
        let b1 = const_u32_id(ray, fn_consts, RF_SKIP_AABBS);
        flags_id = emit_or_flag_if(ray, flags_id, is1, b1, zero_u32, out);
        let is2 = emit_eq_const_int(state, func, ray, gv, 2, fn_consts, out)?;
        let b2 = const_u32_id(ray, fn_consts, RF_SKIP_TRIANGLES);
        flags_id = emit_or_flag_if(ray, flags_id, is2, b2, zero_u32, out);
    }

    if accept_c.is_none() {
        let av = accept_any_val.expect("accept_any");
        state.record_operand_const(func, av, fn_consts)?;
        let b_term = const_u32_id(ray, fn_consts, RF_TERMINATE_ON_FIRST_HIT);
        let cond = match state.lower_type(state.air.resolve_value(func, av)?.ty)? {
            LirType::Bool => LirValId(av as u32),
            _ => {
                let is_zero = emit_eq_const_int(state, func, ray, av, 0, fn_consts, out)?;
                let b_zero = ray.alloc_val();
                fn_consts.insert(b_zero, (LirType::Bool, LirConst::Bool(false)));
                let nz = ray.alloc_val();
                out.push(LirInst::Cmp {
                    result: nz,
                    pred: LirCmpPred::IEq,
                    lhs: is_zero,
                    rhs: b_zero,
                });
                nz
            }
        };
        flags_id = emit_or_flag_if(ray, flags_id, cond, b_term, zero_u32, out);
    }

    Ok((flags_id, flip_id, is_forced_opaque))
}

fn resolve_query_local(ptr_meta: &PtrMetaMap, arg_val: ValueId) -> Result<LocalId, AirError> {
    if let Some(meta) = ptr_meta.get(&arg_val) {
        if let crate::lir::PtrRoot::Local(lid) = meta.root {
            return Ok(lid);
        }
    }
    Err(AirError::Lower(
        "intersection_query intrinsic called on untracked query pointer".to_string(),
    ))
}

/// Lower `AirInst::ExtractValue` on a tracked one-shot `@air.intersect.*` return tuple.
pub(crate) fn try_lower_ray_extract(
    state: &mut LirLowerState<'_>,
    ray: &RayLowerState,
    result: ValueId,
    ty: TypeId,
    agg: ValueId,
    indices: &[u32],
    out: &mut Vec<LirInst>,
) -> Result<bool, AirError> {
    let Some(&info) = ray.intersect_results.get(&agg) else {
        return Ok(false);
    };
    if indices.is_empty() {
        return Err(AirError::Lower(
            "empty ExtractValue indices on air.intersect result".to_string(),
        ));
    }
    let field_idx = indices[0];
    let tri_base = if info.has_instancing { 7u32 } else { 5u32 };

    if field_idx == 4 {
        let lty = state.lower_type(ty)?;
        out.push(LirInst::Const {
            result: LirValId(result as u32),
            ty: lty,
            value: LirConst::Null,
        });
        return Ok(true);
    }

    let field = match field_idx {
        0 => LirRayQueryField::Kind,
        1 => LirRayQueryField::Distance,
        2 => LirRayQueryField::PrimitiveId,
        3 => LirRayQueryField::GeometryId,
        5 if info.has_instancing => LirRayQueryField::InstanceId,
        6 if info.has_instancing => LirRayQueryField::InstanceCustomData,
        idx if info.has_triangle_data && idx == tri_base => LirRayQueryField::Barycentrics,
        idx if info.has_triangle_data && idx == tri_base + 1 => LirRayQueryField::FrontFace,
        other => {
            return Err(AirError::Lower(format!(
                "unsupported air.intersect tuple field index {other}"
            )));
        }
    };

    let lty = state.lower_type(ty)?;
    if indices.len() == 1 {
        out.push(LirInst::RayQueryGet {
            result: LirValId(result as u32),
            ty: lty,
            query: info.query,
            committed: true,
            field,
        });
    } else {
        // Nested extract (e.g. barycentrics sub-component).
        let base_ty = match field {
            LirRayQueryField::Barycentrics => LirType::Vec {
                elem: std::sync::Arc::new(LirType::F32),
                len: 2,
            },
            _ => lty.clone(),
        };
        let tmp = LirValId(result as u32);
        out.push(LirInst::RayQueryGet {
            result: tmp,
            ty: base_ty,
            query: info.query,
            committed: true,
            field,
        });
        if indices.len() > 1 {
            out.push(LirInst::ExtractValue {
                result: LirValId(result as u32),
                ty: lty,
                agg: tmp,
                indices: indices[1..].to_vec(),
            });
        }
    }
    Ok(true)
}

/// Attempt to lower an Apple AIR `metal::raytracing` intrinsic call into canonical LIR.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_ray_call(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    ray: &mut RayLowerState,
    name: &str,
    result: Option<ValueId>,
    ret_ty: TypeId,
    args: &[ValueId],
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
    next_synth_block: &mut BlockId,
    out: &mut Vec<LirInst>,
) -> Result<bool, AirError> {
    if !is_raytracing_intrinsic(name) {
        return Ok(false);
    }

    if name == "air.get_null_intersection_function_table" {
        if let Some(res) = result {
            let lty = state.lower_type(ret_ty)?;
            out.push(LirInst::Const {
                result: LirValId(res as u32),
                ty: lty,
                value: LirConst::Null,
            });
        }
        return Ok(true);
    }

    if !ray.has_ray_query {
        return Err(Air2Refusal::new(
            RefusalReason::UnsupportedRayTracing,
            &func.name,
            format!("raytracing intrinsic '{name}' requires VK_KHR_ray_query"),
        )
        .into_error());
    }

    if name == "air.intersect" || name.starts_with("air.intersect.") {
        let has_instancing = has_dot_tag(name, "instancing");
        let has_triangle_data = has_dot_tag(name, "triangle_data");
        let min_args = if has_instancing { 15 } else { 14 };
        if args.len() < min_args {
            return Err(AirError::Lower(format!(
                "{name} requires at least {min_args} args, got {}",
                args.len()
            )));
        }
        for &a in &args[0..4] {
            state.record_operand_const(func, a, fn_consts)?;
        }
        let origin = LirValId(args[0] as u32);
        let dir = LirValId(args[1] as u32);
        let tmin = LirValId(args[2] as u32);
        let tmax = LirValId(args[3] as u32);
        let accel = build_lir_ptr(state, func, args[4], ptr_align4, ptr_meta, false)?;

        let u32_ty = LirType::Int {
            bits: 32,
            signed: false,
        };
        let (cull_mask, base) = if has_instancing {
            state.record_operand_const(func, args[5], fn_consts)?;
            (LirValId(args[5] as u32), 9usize)
        } else {
            let cm = ray.alloc_val();
            fn_consts.insert(
                cm,
                (
                    u32_ty.clone(),
                    LirConst::Int {
                        bits: 32,
                        value: 0xFF,
                    },
                ),
            );
            (cm, 8usize)
        };

        let (flags, flip_front_face, is_forced_opaque) = build_ray_flags(
            state,
            func,
            ray,
            args.get(base).copied(),
            args.get(base + 1).copied(),
            args.get(base + 3).copied(),
            args.get(base + 4).copied(),
            args.get(base + 5).copied(),
            args.last().copied(),
            fn_consts,
            out,
        )?;

        let query = ray.alloc_query()?;
        out.push(LirInst::RayQueryInit {
            query,
            accel,
            flags,
            cull_mask,
            tmin,
            tmax,
            origin,
            dir,
            flip_front_face,
        });

        let hdr_bid = *next_synth_block;
        *next_synth_block += 1;
        let break_bid = *next_synth_block;
        *next_synth_block += 1;
        let cont_bid = *next_synth_block;
        *next_synth_block += 1;

        let proc_val = ray.alloc_val();
        let mut loop_insts = vec![LirInst::RayQueryProceed {
            result: proc_val,
            query,
        }];
        let mut then_insts = Vec::new();
        if !is_forced_opaque {
            let cand_kind = ray.alloc_val();
            let c1 = ray.alloc_val();
            fn_consts.insert(
                c1,
                (
                    u32_ty.clone(),
                    LirConst::Int {
                        bits: 32,
                        value: 1,
                    },
                ),
            );
            let is_tri = ray.alloc_val();
            let conf_bid = *next_synth_block;
            *next_synth_block += 1;
            then_insts.push(LirInst::RayQueryGet {
                result: cand_kind,
                ty: u32_ty,
                query,
                committed: false,
                field: LirRayQueryField::Kind,
            });
            then_insts.push(LirInst::Cmp {
                result: is_tri,
                pred: LirCmpPred::IEq,
                lhs: cand_kind,
                rhs: c1,
            });
            then_insts.push(LirInst::If {
                cond: is_tri,
                then_blocks: vec![LirBlock {
                    id: conf_bid,
                    insts: vec![LirInst::RayQueryConfirm { query }],
                }],
                else_blocks: Vec::new(),
            });
        }
        then_insts.push(LirInst::Continue);
        loop_insts.push(LirInst::If {
            cond: proc_val,
            then_blocks: vec![LirBlock {
                id: cont_bid,
                insts: then_insts,
            }],
            else_blocks: vec![LirBlock {
                id: break_bid,
                insts: vec![LirInst::Break],
            }],
        });
        out.push(LirInst::Loop {
            header: hdr_bid,
            body: vec![LirBlock {
                id: hdr_bid,
                insts: loop_insts,
            }],
        });

        if let Some(res) = result {
            ray.intersect_results.insert(
                res,
                RayIntersectMeta {
                    query,
                    has_instancing,
                    has_triangle_data,
                },
            );
        }
        return Ok(true);
    }

    if name.starts_with("air.allocate_intersection_query")
        || name.starts_with("air.deallocate_intersection_query")
    {
        return Ok(true);
    }

    if name.starts_with("air.reset_intersection_query") {
        let has_instancing = has_dot_tag(name, "instancing");
        let min_args = if has_instancing { 13 } else { 12 };
        if args.len() < min_args {
            return Err(AirError::Lower(format!(
                "{name} requires at least {min_args} args, got {}",
                args.len()
            )));
        }
        let query = resolve_query_local(ptr_meta, args[0])?;
        for &a in &args[1..5] {
            state.record_operand_const(func, a, fn_consts)?;
        }
        let origin = LirValId(args[1] as u32);
        let dir = LirValId(args[2] as u32);
        let tmin = LirValId(args[3] as u32);
        let tmax = LirValId(args[4] as u32);
        let accel = build_lir_ptr(state, func, args[5], ptr_align4, ptr_meta, false)?;

        let (cull_mask, base) = if has_instancing {
            state.record_operand_const(func, args[6], fn_consts)?;
            (LirValId(args[6] as u32), 7usize)
        } else {
            let cm = ray.alloc_val();
            fn_consts.insert(
                cm,
                (
                    LirType::Int {
                        bits: 32,
                        signed: false,
                    },
                    LirConst::Int {
                        bits: 32,
                        value: 0xFF,
                    },
                ),
            );
            (cm, 6usize)
        };
        let (flags, flip_front_face, _) = build_ray_flags(
            state,
            func,
            ray,
            args.get(base).copied(),
            args.get(base + 1).copied(),
            args.get(base + 3).copied(),
            args.get(base + 4).copied(),
            args.get(base + 5).copied(),
            args.last().copied(),
            fn_consts,
            out,
        )?;
        out.push(LirInst::RayQueryInit {
            query,
            accel,
            flags,
            cull_mask,
            tmin,
            tmax,
            origin,
            dir,
            flip_front_face,
        });
        return Ok(true);
    }

    if name.starts_with("air.next_intersection_query") {
        let query = resolve_query_local(
            ptr_meta,
            *args
                .first()
                .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
        )?;
        let res_id = result.map(|r| LirValId(r as u32)).unwrap_or_else(|| ray.alloc_val());
        out.push(LirInst::RayQueryProceed {
            result: res_id,
            query,
        });
        return Ok(true);
    }

    if name.starts_with("air.commit_triangle_intersection_intersection_query") {
        let query = resolve_query_local(
            ptr_meta,
            *args
                .first()
                .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
        )?;
        out.push(LirInst::RayQueryConfirm { query });
        return Ok(true);
    }

    if name.starts_with("air.abort_intersection_query") {
        let query = resolve_query_local(
            ptr_meta,
            *args
                .first()
                .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
        )?;
        out.push(LirInst::RayQueryTerminate { query });
        return Ok(true);
    }

    let getter: Option<(bool, LirRayQueryField, bool)> =
        if name.starts_with("air.get_committed_intersection_type_intersection_query") {
            Some((true, LirRayQueryField::Kind, false))
        } else if name.starts_with("air.get_candidate_intersection_type_intersection_query") {
            Some((false, LirRayQueryField::Kind, false))
        } else if name.starts_with("air.get_committed_distance_intersection_query") {
            Some((true, LirRayQueryField::Distance, false))
        } else if name.starts_with("air.get_candidate_triangle_distance_intersection_query") {
            Some((false, LirRayQueryField::Distance, false))
        } else if name.starts_with("air.get_committed_primitive_id_intersection_query") {
            Some((true, LirRayQueryField::PrimitiveId, false))
        } else if name.starts_with("air.get_candidate_primitive_id_intersection_query") {
            Some((false, LirRayQueryField::PrimitiveId, false))
        } else if name.starts_with("air.get_committed_geometry_id_intersection_query") {
            Some((true, LirRayQueryField::GeometryId, false))
        } else if name.starts_with("air.get_candidate_geometry_id_intersection_query") {
            Some((false, LirRayQueryField::GeometryId, false))
        } else if name.starts_with("air.get_committed_instance_id_intersection_query") {
            Some((true, LirRayQueryField::InstanceId, false))
        } else if name.starts_with("air.get_candidate_instance_id_intersection_query") {
            Some((false, LirRayQueryField::InstanceId, false))
        } else if name.starts_with("air.get_committed_user_instance_id_intersection_query") {
            Some((true, LirRayQueryField::InstanceCustomData, false))
        } else if name.starts_with("air.get_candidate_user_instance_id_intersection_query") {
            Some((false, LirRayQueryField::InstanceCustomData, false))
        } else if name
            .starts_with("air.get_committed_triangle_barycentric_coord_intersection_query")
        {
            Some((true, LirRayQueryField::Barycentrics, false))
        } else if name
            .starts_with("air.get_candidate_triangle_barycentric_coord_intersection_query")
        {
            Some((false, LirRayQueryField::Barycentrics, false))
        } else if name.starts_with("air.is_committed_triangle_front_facing_intersection_query") {
            Some((true, LirRayQueryField::FrontFace, true))
        } else if name.starts_with("air.is_candidate_triangle_front_facing_intersection_query") {
            Some((false, LirRayQueryField::FrontFace, true))
        } else {
            None
        };

    if let Some((committed, field, _is_ff)) = getter {
        let query = resolve_query_local(
            ptr_meta,
            *args
                .first()
                .ok_or_else(|| AirError::Lower(format!("{name} missing query arg")))?,
        )?;
        if let Some(res) = result {
            let lty = state.lower_type(ret_ty)?;
            out.push(LirInst::RayQueryGet {
                result: LirValId(res as u32),
                ty: lty,
                query,
                committed,
                field,
            });
        }
        return Ok(true);
    }

    Err(AirError::Unsupported(format!(
        "unsupported Metal raytracing intrinsic '{name}'"
    )))
}
