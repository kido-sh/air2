// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded AIR-to-LIR type lowering and scalar operator mapping helpers.

use std::collections::HashMap;
use std::sync::Arc;

use air2_core::air_ir::{AirModule, AirType, BinOp, CastOp, CmpPred, TypeId};
use air2_core::error::AirError;

use crate::air_util::{
    MAX_LIR_TYPE_NODES, MAX_MODULE_LIR_TYPE_NODES, MAX_RECURSION_DEPTH, MAX_TYPE_WALK_NODES,
};
use crate::lir::{
    LirBinOp, LirCastOp, LirCmpPred, LirMatrixElem, LirSubgroupKind, LirSubgroupScope, LirType,
    PtrSpace,
};

#[derive(Debug, Clone, Copy)]
struct TypeShapeMeta {
    expanded_nodes: usize,
    max_height: u32,
}

/// Memoization cache for [`lower_air_type_cached`], enforcing strictly linear `O(V + E)`
/// DAG shape validation (recursion depth, cycle, traversal step, per-type expanded-node,
/// and module-wide unique-type node budgets) before materializing `Arc`-shared [`LirType`] DAGs.
#[derive(Debug, Default)]
pub(crate) struct LirTypeCache {
    shapes: HashMap<TypeId, TypeShapeMeta>,
    lowered: HashMap<TypeId, LirType>,
    total_materialized_nodes: usize,
}

impl LirTypeCache {
    fn charge_nodes(&mut self, nodes: usize) -> Result<(), AirError> {
        let next = self.total_materialized_nodes.saturating_add(nodes);
        if next > MAX_MODULE_LIR_TYPE_NODES {
            return Err(AirError::Unsupported(format!(
                "module LIR type node budget ({MAX_MODULE_LIR_TYPE_NODES}) exceeded during LIR lowering"
            )));
        }
        self.total_materialized_nodes = next;
        Ok(())
    }
}

fn check_air_type_shape(
    air: &AirModule,
    ty_id: TypeId,
    depth: u32,
    cache: &mut LirTypeCache,
    visiting: &mut Vec<TypeId>,
    visited_steps: &mut usize,
) -> Result<TypeShapeMeta, AirError> {
    if depth > MAX_RECURSION_DEPTH {
        return Err(AirError::Unsupported(
            "AIR type recursion depth exceeded during LIR lowering".to_string(),
        ));
    }
    if *visited_steps >= MAX_TYPE_WALK_NODES {
        return Err(AirError::Unsupported(format!(
            "AIR type traversal exceeded {MAX_TYPE_WALK_NODES} steps during LIR lowering"
        )));
    }
    *visited_steps += 1;
    if let Some(&meta) = cache.shapes.get(&ty_id) {
        if depth.saturating_add(meta.max_height) > MAX_RECURSION_DEPTH {
            return Err(AirError::Unsupported(
                "AIR type recursion depth exceeded during LIR lowering".to_string(),
            ));
        }
        return Ok(meta);
    }
    if visiting.contains(&ty_id) {
        return Err(AirError::Unsupported(
            "cyclic AIR type definition during LIR lowering".to_string(),
        ));
    }
    visiting.push(ty_id);
    let res = (|| -> Result<TypeShapeMeta, AirError> {
        match air.get_type(ty_id)? {
            AirType::Void
            | AirType::Half
            | AirType::BFloat
            | AirType::Float
            | AirType::Double
            | AirType::Pointer { .. }
            | AirType::Opaque
            | AirType::Label
            | AirType::Metadata => Ok(TypeShapeMeta {
                expanded_nodes: 1,
                max_height: 0,
            }),
            AirType::Int(bits) if *bits > 0 && *bits <= 64 => Ok(TypeShapeMeta {
                expanded_nodes: 1,
                max_height: 0,
            }),
            AirType::Int(bits) => Err(AirError::Unsupported(format!(
                "unsupported integer width i{bits} in canonical LIR"
            ))),
            AirType::Vector { elem, len: 64 } => match air.get_type(*elem)? {
                AirType::Half | AirType::BFloat | AirType::Float => Ok(TypeShapeMeta {
                    expanded_nodes: 1,
                    max_height: 0,
                }),
                other => Err(AirError::Unsupported(format!(
                    "unsupported 64-element matrix vector element type {other:?}"
                ))),
            },
            AirType::Vector { elem, len } if *len >= 2 && *len <= 16 => {
                let em =
                    check_air_type_shape(air, *elem, depth + 1, cache, visiting, visited_steps)?;
                let nodes = 1usize.saturating_add(em.expanded_nodes);
                if nodes > MAX_LIR_TYPE_NODES {
                    return Err(AirError::Unsupported(format!(
                        "AIR type expanded node count exceeds {MAX_LIR_TYPE_NODES} during LIR lowering"
                    )));
                }
                Ok(TypeShapeMeta {
                    expanded_nodes: nodes,
                    max_height: em.max_height.saturating_add(1),
                })
            }
            AirType::Vector { len, .. } => Err(AirError::Unsupported(format!(
                "unsupported vector width {len} in canonical LIR"
            ))),
            AirType::Array { elem, len } => {
                let _ = u32::try_from(*len).map_err(|_| {
                    AirError::Unsupported(format!("array length {len} exceeds u32 range in LIR"))
                })?;
                let em =
                    check_air_type_shape(air, *elem, depth + 1, cache, visiting, visited_steps)?;
                let nodes = 1usize.saturating_add(em.expanded_nodes);
                if nodes > MAX_LIR_TYPE_NODES {
                    return Err(AirError::Unsupported(format!(
                        "AIR type expanded node count exceeds {MAX_LIR_TYPE_NODES} during LIR lowering"
                    )));
                }
                Ok(TypeShapeMeta {
                    expanded_nodes: nodes,
                    max_height: em.max_height.saturating_add(1),
                })
            }
            AirType::Struct { fields, .. } => {
                if fields.len() >= MAX_LIR_TYPE_NODES {
                    return Err(AirError::Unsupported(format!(
                        "AIR struct field count {} exceeds {MAX_LIR_TYPE_NODES} during LIR lowering",
                        fields.len()
                    )));
                }
                let mut total_nodes = 1usize;
                let mut max_h = 0u32;
                for &f in fields {
                    let fm =
                        check_air_type_shape(air, f, depth + 1, cache, visiting, visited_steps)?;
                    total_nodes = total_nodes.saturating_add(fm.expanded_nodes);
                    if total_nodes > MAX_LIR_TYPE_NODES {
                        return Err(AirError::Unsupported(format!(
                            "AIR type expanded node count exceeds {MAX_LIR_TYPE_NODES} during LIR lowering"
                        )));
                    }
                    max_h = max_h.max(fm.max_height.saturating_add(1));
                }
                Ok(TypeShapeMeta {
                    expanded_nodes: total_nodes,
                    max_height: max_h,
                })
            }
            other => Err(AirError::Unsupported(format!(
                "unsupported AIR type {other:?} in canonical LIR"
            ))),
        }
    })();
    visiting.pop();
    if let Ok(meta) = res {
        cache.shapes.insert(ty_id, meta);
    }
    res
}

fn materialize_air_type(
    air: &AirModule,
    ty_id: TypeId,
    cache: &mut LirTypeCache,
) -> Result<LirType, AirError> {
    if let Some(lty) = cache.lowered.get(&ty_id) {
        return Ok(lty.clone());
    }
    let nodes = cache
        .shapes
        .get(&ty_id)
        .map_or(1usize, |m| m.expanded_nodes);
    cache.charge_nodes(nodes)?;
    let lty = match air.get_type(ty_id)? {
        AirType::Void => LirType::Void,
        AirType::Int(1) => LirType::Bool,
        AirType::Int(bits) if *bits > 0 && *bits <= 64 => LirType::Int {
            bits: *bits as u8,
            signed: false,
        },
        AirType::Half => LirType::F16,
        AirType::BFloat => LirType::BF16,
        AirType::Float => LirType::F32,
        AirType::Double => LirType::F64,
        AirType::Vector { elem, len: 64 } => match air.get_type(*elem)? {
            AirType::Half => LirType::Matrix8x8 {
                elem: LirMatrixElem::F16,
            },
            AirType::BFloat => LirType::Matrix8x8 {
                elem: LirMatrixElem::BF16,
            },
            AirType::Float => LirType::Matrix8x8 {
                elem: LirMatrixElem::F32,
            },
            other => {
                return Err(AirError::Unsupported(format!(
                    "unsupported 64-element matrix vector element type {other:?}"
                )));
            }
        },
        AirType::Vector { elem, len } if *len >= 2 && *len <= 16 => LirType::Vec {
            elem: Arc::new(materialize_air_type(air, *elem, cache)?),
            len: *len as u8,
        },
        AirType::Array { elem, len } => {
            let len_u32 = u32::try_from(*len).map_err(|_| {
                AirError::Unsupported(format!("array length {len} exceeds u32 range in LIR"))
            })?;
            LirType::Array {
                elem: Arc::new(materialize_air_type(air, *elem, cache)?),
                len: len_u32,
            }
        }
        AirType::Struct { fields, packed, .. } => {
            let mut lfields = Vec::with_capacity(fields.len());
            for &f in fields {
                lfields.push(materialize_air_type(air, f, cache)?);
            }
            LirType::Struct {
                fields: Arc::from(lfields),
                packed: *packed,
            }
        }
        AirType::Pointer { addr_space, .. } => {
            let space = match *addr_space {
                1 => PtrSpace::Device,
                2 => PtrSpace::Constant,
                3 => PtrSpace::Workgroup,
                _ => PtrSpace::Local,
            };
            LirType::Ptr { space }
        }
        AirType::Opaque | AirType::Label | AirType::Metadata => LirType::Opaque,
        other => {
            return Err(AirError::Unsupported(format!(
                "unsupported AIR type {other:?} in canonical LIR"
            )));
        }
    };
    cache.lowered.insert(ty_id, lty.clone());
    Ok(lty)
}

pub(crate) fn lower_air_type_cached(
    air: &AirModule,
    ty_id: TypeId,
    depth: u32,
    cache: &mut LirTypeCache,
) -> Result<LirType, AirError> {
    let mut visiting = Vec::new();
    let mut visited_steps = 0usize;
    let _meta = check_air_type_shape(air, ty_id, depth, cache, &mut visiting, &mut visited_steps)?;
    materialize_air_type(air, ty_id, cache)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lower_air_type(
    air: &AirModule,
    ty_id: TypeId,
    depth: u32,
) -> Result<LirType, AirError> {
    let mut cache = LirTypeCache::default();
    lower_air_type_cached(air, ty_id, depth, &mut cache)
}

pub(crate) fn map_binop(op: BinOp) -> LirBinOp {
    match op {
        BinOp::Add => LirBinOp::Add,
        BinOp::Sub => LirBinOp::Sub,
        BinOp::Mul => LirBinOp::Mul,
        BinOp::UDiv => LirBinOp::UDiv,
        BinOp::SDiv => LirBinOp::SDiv,
        BinOp::URem => LirBinOp::URem,
        BinOp::SRem => LirBinOp::SRem,
        BinOp::Shl => LirBinOp::Shl,
        BinOp::LShr => LirBinOp::LShr,
        BinOp::AShr => LirBinOp::AShr,
        BinOp::And => LirBinOp::And,
        BinOp::Or => LirBinOp::Or,
        BinOp::Xor => LirBinOp::Xor,
        BinOp::FAdd => LirBinOp::FAdd,
        BinOp::FSub => LirBinOp::FSub,
        BinOp::FMul => LirBinOp::FMul,
        BinOp::FDiv => LirBinOp::FDiv,
        BinOp::FRem => LirBinOp::FRem,
    }
}

pub(crate) fn map_cast(op: CastOp) -> LirCastOp {
    match op {
        CastOp::Trunc => LirCastOp::Trunc,
        CastOp::ZExt => LirCastOp::ZExt,
        CastOp::SExt => LirCastOp::SExt,
        CastOp::FpToUi => LirCastOp::FpToUi,
        CastOp::FpToSi => LirCastOp::FpToSi,
        CastOp::UiToFp => LirCastOp::UiToFp,
        CastOp::SiToFp => LirCastOp::SiToFp,
        CastOp::FpTrunc => LirCastOp::FpTrunc,
        CastOp::FpExt => LirCastOp::FpExt,
        CastOp::BitCast => LirCastOp::BitCast,
        CastOp::PtrToInt => LirCastOp::PtrToInt,
        CastOp::IntToPtr => LirCastOp::IntToPtr,
        CastOp::AddrSpaceCast => LirCastOp::AddrSpaceCast,
    }
}

pub(crate) fn map_cmp(pred: CmpPred) -> LirCmpPred {
    match pred {
        CmpPred::IEq => LirCmpPred::IEq,
        CmpPred::INe => LirCmpPred::INe,
        CmpPred::IUgt => LirCmpPred::IUgt,
        CmpPred::IUge => LirCmpPred::IUge,
        CmpPred::IUlt => LirCmpPred::IUlt,
        CmpPred::IUle => LirCmpPred::IUle,
        CmpPred::ISgt => LirCmpPred::ISgt,
        CmpPred::ISge => LirCmpPred::ISge,
        CmpPred::ISlt => LirCmpPred::ISlt,
        CmpPred::ISle => LirCmpPred::ISle,
        CmpPred::FFalse => LirCmpPred::FFalse,
        CmpPred::FOeq => LirCmpPred::FOeq,
        CmpPred::FOgt => LirCmpPred::FOgt,
        CmpPred::FOge => LirCmpPred::FOge,
        CmpPred::FOlt => LirCmpPred::FOlt,
        CmpPred::FOle => LirCmpPred::FOle,
        CmpPred::FOne => LirCmpPred::FOne,
        CmpPred::FOrd => LirCmpPred::FOrd,
        CmpPred::FUno => LirCmpPred::FUno,
        CmpPred::FUeq => LirCmpPred::FUeq,
        CmpPred::FUgt => LirCmpPred::FUgt,
        CmpPred::FUge => LirCmpPred::FUge,
        CmpPred::FUlt => LirCmpPred::FUlt,
        CmpPred::FUle => LirCmpPred::FUle,
        CmpPred::FUne => LirCmpPred::FUne,
        CmpPred::FTrue => LirCmpPred::FTrue,
    }
}

pub(crate) fn parse_subgroup_op(
    cname: &str,
    ret_ty: &LirType,
) -> Result<(LirSubgroupScope, LirSubgroupKind), AirError> {
    let (scope, rest) = if let Some(r) = cname.strip_prefix("air.simd_") {
        (LirSubgroupScope::Simd, r)
    } else if let Some(r) = cname.strip_prefix("air.quad_") {
        (LirSubgroupScope::Quad, r)
    } else {
        return Err(AirError::Unsupported(format!(
            "unrecognized subgroup intrinsic '{cname}' in canonical LIR"
        )));
    };
    let op_base = rest.split('.').next().unwrap_or("");
    let scalar_ret = match ret_ty {
        LirType::Vec { elem, .. } => elem.as_ref(),
        other => other,
    };
    let is_float = matches!(
        scalar_ret,
        LirType::F16 | LirType::BF16 | LirType::F32 | LirType::F64
    );
    let is_signed_suffix = rest.contains(".s.");
    let is_unsigned_suffix = rest.contains(".u.");
    let kind = match op_base {
        "ballot" => LirSubgroupKind::Ballot,
        "all" => LirSubgroupKind::All,
        "any" => LirSubgroupKind::Any,
        "broadcast_first" => LirSubgroupKind::BroadcastFirst,
        "broadcast" => LirSubgroupKind::Broadcast,
        "shuffle_up" => LirSubgroupKind::ShuffleUp,
        "shuffle_down" => LirSubgroupKind::ShuffleDown,
        "shuffle_xor" => LirSubgroupKind::ShuffleXor,
        "shuffle" => LirSubgroupKind::Shuffle,
        "prefix_inclusive_sum" => LirSubgroupKind::PrefixInclusiveAdd,
        "prefix_exclusive_sum" => LirSubgroupKind::PrefixExclusiveAdd,
        "prefix_inclusive_product" => LirSubgroupKind::PrefixInclusiveMul,
        "prefix_exclusive_product" => LirSubgroupKind::PrefixExclusiveMul,
        "sum" => LirSubgroupKind::ReduceAdd,
        "product" => LirSubgroupKind::ReduceMul,
        "and" => LirSubgroupKind::ReduceAnd,
        "or" => LirSubgroupKind::ReduceOr,
        "xor" => LirSubgroupKind::ReduceXor,
        "min" => {
            if is_float {
                LirSubgroupKind::ReduceFMin
            } else if is_signed_suffix {
                LirSubgroupKind::ReduceSMin
            } else if is_unsigned_suffix {
                LirSubgroupKind::ReduceUMin
            } else {
                return Err(AirError::Unsupported(format!(
                    "ambiguous integer signedness in subgroup intrinsic '{cname}'"
                )));
            }
        }
        "max" => {
            if is_float {
                LirSubgroupKind::ReduceFMax
            } else if is_signed_suffix {
                LirSubgroupKind::ReduceSMax
            } else if is_unsigned_suffix {
                LirSubgroupKind::ReduceUMax
            } else {
                return Err(AirError::Unsupported(format!(
                    "ambiguous integer signedness in subgroup intrinsic '{cname}'"
                )));
            }
        }
        _ => {
            return Err(AirError::Unsupported(format!(
                "unsupported subgroup intrinsic '{cname}' in canonical LIR"
            )));
        }
    };
    Ok((scope, kind))
}
