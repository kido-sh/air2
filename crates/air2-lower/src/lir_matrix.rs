// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Apple `air.simdgroup_matrix_8x8_*` lowering into canonical LIR matrix instructions.

use std::collections::{BTreeMap, BTreeSet};

use air2_core::air_ir::{AirFunction, AirType, TypeId, ValueId};
use air2_core::error::AirError;

use crate::air_util::simdgroup_mat_elem_type;
use crate::lir::{LirConst, LirInst, LirMatrixElem, LirType, LirValId};
use crate::lir_inst::build_lir_ptr;
use crate::lir_lower::{LirLowerState, PtrMetaMap};

/// Canonical memory-layout descriptor for cooperative 8x8 matrix load/store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LirMatrixLayout {
    /// Metal 3 row/column-major layout with scalar element stride, optional `<2 x iN>` origin,
    /// and optional `i1` transpose flag.
    Metal3 {
        stride: LirValId,
        origin: Option<LirValId>,
        transpose: Option<LirValId>,
    },
    /// Metal 4 tensor/slice layout with `<2 x iN>` `(col_stride, row_stride)` and `(ox, oy)` origin.
    Metal4 {
        strides: LirValId,
        origin: LirValId,
    },
}

fn air_elem_to_matrix_elem(state: &LirLowerState<'_>, mat_ty: TypeId) -> Result<LirMatrixElem, AirError> {
    let (elem_ty, _) = simdgroup_mat_elem_type(state.air, mat_ty)?;
    match state.air.get_type(elem_ty)? {
        AirType::Half => Ok(LirMatrixElem::F16),
        AirType::BFloat => Ok(LirMatrixElem::BF16),
        AirType::Float => Ok(LirMatrixElem::F32),
        other => Err(AirError::Unsupported(format!(
            "unsupported simdgroup_matrix element type {other:?}"
        ))),
    }
}

fn parse_matrix_layout(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    layout_args: &[ValueId],
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<LirMatrixLayout, AirError> {
    if layout_args.is_empty() {
        return Err(AirError::Lower(
            "malformed air.simdgroup_matrix_8x8 load/store layout arguments".to_string(),
        ));
    }
    let a0_ty = state.air.resolve_value(func, layout_args[0])?.ty;
    let is_metal4 = matches!(state.air.get_type(a0_ty)?, AirType::Vector { len: 2, .. });
    if is_metal4 {
        if layout_args.len() < 3 {
            return Err(AirError::Lower(
                "malformed Metal 4 air.simdgroup_matrix_8x8 load/store arguments".to_string(),
            ));
        }
        state.record_operand_const(func, layout_args[1], fn_consts)?;
        state.record_operand_const(func, layout_args[2], fn_consts)?;
        return Ok(LirMatrixLayout::Metal4 {
            strides: LirValId(layout_args[1] as u32),
            origin: LirValId(layout_args[2] as u32),
        });
    }

    state.record_operand_const(func, layout_args[0], fn_consts)?;
    let stride = LirValId(layout_args[0] as u32);
    let (origin, transpose) = if layout_args.len() == 2 {
        let a1_ty = state.air.resolve_value(func, layout_args[1])?.ty;
        state.record_operand_const(func, layout_args[1], fn_consts)?;
        if matches!(state.air.get_type(a1_ty)?, AirType::Int(1)) {
            (None, Some(LirValId(layout_args[1] as u32)))
        } else if matches!(state.air.get_type(a1_ty)?, AirType::Vector { len: 2, .. }) {
            (Some(LirValId(layout_args[1] as u32)), None)
        } else {
            (None, None)
        }
    } else if layout_args.len() >= 3 {
        state.record_operand_const(func, layout_args[1], fn_consts)?;
        state.record_operand_const(func, layout_args[2], fn_consts)?;
        (
            Some(LirValId(layout_args[1] as u32)),
            Some(LirValId(layout_args[2] as u32)),
        )
    } else {
        (None, None)
    };
    Ok(LirMatrixLayout::Metal3 {
        stride,
        origin,
        transpose,
    })
}

/// Attempt to lower an Apple AIR `air.simdgroup_matrix_8x8_*` intrinsic call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_matrix_call(
    state: &mut LirLowerState<'_>,
    func: &AirFunction,
    name: &str,
    result: Option<ValueId>,
    ret_ty: TypeId,
    args: &[ValueId],
    ptr_align4: &BTreeSet<ValueId>,
    ptr_meta: &PtrMetaMap,
    fn_consts: &mut BTreeMap<LirValId, (LirType, LirConst)>,
) -> Result<Option<LirInst>, AirError> {
    if !name.starts_with("air.simdgroup_matrix_8x8_") {
        return Ok(None);
    }

    if name.starts_with("air.simdgroup_matrix_8x8_create")
        || name.starts_with("air.simdgroup_matrix_8x8_fill")
        || name.starts_with("air.simdgroup_matrix_8x8_init_filled")
    {
        let res = result.ok_or_else(|| {
            AirError::Lower(format!("{name} missing result SSA value"))
        })?;
        let &scalar = args.first().ok_or_else(|| {
            AirError::Lower(format!("{name} missing scalar argument"))
        })?;
        let _ = air_elem_to_matrix_elem(state, ret_ty)?;
        state.record_operand_const(func, scalar, fn_consts)?;
        let ty = state.lower_type(ret_ty)?;
        return Ok(Some(LirInst::MatrixFill {
            result: LirValId(res as u32),
            ty,
            scalar: LirValId(scalar as u32),
        }));
    }

    if name.starts_with("air.simdgroup_matrix_8x8_load") {
        let res = result.ok_or_else(|| {
            AirError::Lower(format!("{name} missing result SSA value"))
        })?;
        if args.len() < 2 {
            return Err(AirError::Lower(format!(
                "malformed {name} arguments (got {})",
                args.len()
            )));
        }
        let elem = air_elem_to_matrix_elem(state, ret_ty)?;
        let ty = state.lower_type(ret_ty)?;
        let ptr = build_lir_ptr(state, func, args[0], ptr_align4, ptr_meta, false)?;
        let layout = parse_matrix_layout(state, func, &args[1..], fn_consts)?;
        return Ok(Some(LirInst::MatrixLoad {
            result: LirValId(res as u32),
            ty,
            elem,
            ptr,
            layout,
        }));
    }

    if name.starts_with("air.simdgroup_matrix_8x8_store") {
        if args.len() < 3 {
            return Err(AirError::Lower(format!(
                "malformed {name} arguments (got {})",
                args.len()
            )));
        }
        let mat_ty = state.air.resolve_value(func, args[0])?.ty;
        let elem = air_elem_to_matrix_elem(state, mat_ty)?;
        state.record_operand_const(func, args[0], fn_consts)?;
        let ptr = build_lir_ptr(state, func, args[1], ptr_align4, ptr_meta, true)?;
        let layout = parse_matrix_layout(state, func, &args[2..], fn_consts)?;
        return Ok(Some(LirInst::MatrixStore {
            mat: LirValId(args[0] as u32),
            elem,
            ptr,
            layout,
        }));
    }

    if name.starts_with("air.simdgroup_matrix_8x8_multiply") {
        let is_mac = name.starts_with("air.simdgroup_matrix_8x8_multiply_accumulate");
        let needed = if is_mac { 3 } else { 2 };
        if args.len() < needed {
            return Err(AirError::Lower(format!(
                "{name} requires {needed} args, got {}",
                args.len()
            )));
        }
        let res = result.ok_or_else(|| {
            AirError::Lower(format!("{name} missing result SSA value"))
        })?;
        let _ = air_elem_to_matrix_elem(state, ret_ty)?;
        let ty = state.lower_type(ret_ty)?;
        state.record_operand_const(func, args[0], fn_consts)?;
        state.record_operand_const(func, args[1], fn_consts)?;
        let c = if is_mac {
            state.record_operand_const(func, args[2], fn_consts)?;
            Some(LirValId(args[2] as u32))
        } else {
            None
        };
        return Ok(Some(LirInst::MatrixMad {
            result: LirValId(res as u32),
            ty,
            a: LirValId(args[0] as u32),
            b: LirValId(args[1] as u32),
            c,
        }));
    }

    Err(AirError::Unsupported(format!(
        "unsupported simdgroup_matrix_8x8 intrinsic '{name}'"
    )))
}
