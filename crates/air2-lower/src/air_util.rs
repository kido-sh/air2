// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Backend-agnostic Apple AIR IR utilities, shared limits, and constant/CFG helpers.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use air2_core::air_ir::{
    AirConst, AirFunction, AirInst, AirModule, AirType, AirValueKind, BlockId, FuncConstMeta,
    FunctionConstantValue, TypeId, ValueId,
};
use air2_core::cfg::StructuredNode;
use air2_core::error::AirError;

pub const DEFAULT_MAX_WORKGROUP_BYTES: u32 = 32 * 1024;
pub const HARD_MAX_WORKGROUP_BYTES: u32 = 64 * 1024;
/// Maximum byte size supported for PushConstant / Immediate constant buffer promotion (`64 * 4` bytes).
pub const MAX_IMMEDIATE_BYTES: u32 = 256;
pub const MAX_ALLOCA_BYTES: u32 = 16 * 1024;
pub const MAX_TOTAL_ALLOCA_BYTES: u32 = 64 * 1024;
pub const MAX_TOTAL_CONST_GLOBAL_WORDS: usize = 65_536;
pub const MAX_UNROLLED_AGG_ELEMS: usize = 4096;
pub const MAX_INLINE_CALLS: usize = 512;
pub const MAX_INLINED_INSTS: usize = 131_072;
pub const MAX_MEMOP_UNROLL_BYTES: u32 = 4096;
pub const MAX_RECURSION_DEPTH: u32 = 24;
/// Maximum step budget permitted for a single recursive AIR type walk.
pub const MAX_TYPE_WALK_NODES: usize = 65_536;
/// Maximum expanded node budget permitted for a lowered canonical [`LirType`] tree.
pub const MAX_LIR_TYPE_NODES: usize = 8192;
pub const MAX_ARRAY_LEN: u32 = 65_536;
pub const MAX_MULTI_PTR_BASES: usize = 16;
/// Maximum Metal `[[threadgroup(slot)]]` dynamic slot index count exported by reflection.
pub const MAX_TG_SLOTS: usize = 32;

pub const DEF_WG_SIZE: [u32; 3] = [64, 1, 1];
pub const DEF_DYN_TG_BYTES: u32 = 16 * 1024;
pub const WEBGPU_MIN_WG_MEM: u32 = 16 * 1024;

/// Build a lookup map from instruction result `ValueId` to `(block_idx, inst_idx)`.
pub fn build_val_def_inst(func: &AirFunction) -> HashMap<ValueId, (BlockId, usize)> {
    let mut map = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(res) = inst.result_id() {
                map.insert(res, (bi, ii));
            }
        }
    }
    map
}

/// Evaluate a compile-time constant integer or null value as `u32`.
pub fn const_u32(air: &AirModule, func: &AirFunction, val_id: ValueId) -> Option<u32> {
    let v = air.resolve_value(func, val_id).ok()?;
    match v.kind {
        AirValueKind::Const(AirConst::Int(n)) => Some(n as u32),
        AirValueKind::Const(AirConst::Null) => Some(0),
        _ => None,
    }
}

/// Evaluate a compile-time constant integer or null value zero-extended to `u64`.
pub fn const_u64(air: &AirModule, func: &AirFunction, val_id: ValueId) -> Option<u64> {
    let v = air.resolve_value(func, val_id).ok()?;
    match v.kind {
        AirValueKind::Const(AirConst::Int(n)) => {
            let bits = match air.get_type(v.ty).ok()? {
                AirType::Int(b) => *b,
                _ => 64,
            };
            if bits > 0 && bits < 64 {
                Some(n & ((1u64 << bits) - 1))
            } else {
                Some(n)
            }
        }
        AirValueKind::Const(AirConst::Null) => Some(0),
        _ => None,
    }
}

/// Evaluate a compile-time constant integer or null value sign-extended to `i64`.
pub fn const_i64(air: &AirModule, func: &AirFunction, val_id: ValueId) -> Option<i64> {
    let v = air.resolve_value(func, val_id).ok()?;
    match v.kind {
        AirValueKind::Const(AirConst::Int(n)) => {
            let bits = match air.get_type(v.ty).ok()? {
                AirType::Int(b) => *b,
                _ => 64,
            };
            if bits > 0 && bits < 64 {
                let sh = 64 - bits;
                Some(((n << sh) as i64) >> sh)
            } else {
                Some(n as i64)
            }
        }
        AirValueKind::Const(AirConst::Null) => Some(0),
        _ => None,
    }
}

/// Resolve the callee function name for an `AirInst::Call` callee value.
pub fn callee_name<'a>(air: &'a AirModule, func: &AirFunction, val_id: ValueId) -> Option<&'a str> {
    let v = air.resolve_value(func, val_id).ok()?;
    match v.kind {
        AirValueKind::Function(idx) => Some(air.functions[idx].name.as_str()),
        _ => None,
    }
}

/// Returns true if `vid` resolves to an LLVM `undef` or `poison` constant.
pub fn is_undef_or_poison(air: &AirModule, func: &AirFunction, vid: ValueId) -> bool {
    air.resolve_value(func, vid).ok().is_some_and(|v| {
        matches!(
            v.kind,
            AirValueKind::Const(AirConst::Undef | AirConst::Poison)
        )
    })
}

/// Returns true if an AIR intrinsic callee name belongs to `metal::raytracing`.
pub fn is_raytracing_intrinsic(name: &str) -> bool {
    name == "air.intersect"
        || name.starts_with("air.intersect.")
        || name == "air.get_null_intersection_function_table"
        || name.starts_with("air.allocate_intersection_query")
        || name.starts_with("air.deallocate_intersection_query")
        || name.starts_with("air.reset_intersection_query")
        || name.starts_with("air.next_intersection_query")
        || name.starts_with("air.commit_triangle_intersection_intersection_query")
        || name.starts_with("air.abort_intersection_query")
        || name.contains("_intersection_query.")
        || name.ends_with("_intersection_query")
}

/// Decode the element type and byte size of a 64-element Apple `simdgroup_matrix_8x8` vector.
pub fn simdgroup_mat_elem_type(air: &AirModule, ty_id: TypeId) -> Result<(TypeId, u32), AirError> {
    let AirType::Vector { elem, len: 64 } = air.get_type(ty_id)? else {
        return Err(AirError::Lower(
            "expected 64-element simdgroup_matrix vector type".to_string(),
        ));
    };
    let elem_bytes = match air.get_type(*elem)? {
        AirType::Float => 4u32,
        AirType::Half | AirType::BFloat => 2u32,
        other => {
            return Err(AirError::Lower(format!(
                "unsupported simdgroup_matrix element type {other:?}"
            )));
        }
    };
    Ok((*elem, elem_bytes))
}

/// Returns true when a function-constant predicate global is statically specialized to false.
pub fn is_fc_predicate_statically_false(
    fc_map: &BTreeMap<ValueId, FuncConstMeta>,
    function_constants: &BTreeMap<u32, FunctionConstantValue>,
    emit_overrides_for_unspecified: bool,
    pred_gv: ValueId,
) -> bool {
    let Some(fc) = fc_map.get(&pred_gv) else {
        return false;
    };
    if let Some(&fcv) = function_constants.get(&fc.spec_id) {
        match fcv {
            FunctionConstantValue::Bool(b) => !b,
            FunctionConstantValue::U32(u) => u == 0,
            FunctionConstantValue::I32(i) => i == 0,
            FunctionConstantValue::F32(f) => f == 0.0,
            FunctionConstantValue::U64(u) => u == 0,
            FunctionConstantValue::I64(i) => i == 0,
        }
    } else {
        !emit_overrides_for_unspecified
    }
}

/// Sanitize a Metal / LLVM symbol name into a valid identifier.
pub fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 2);
    for (i, ch) in name.chars().enumerate() {
        let valid = ch.is_ascii_alphanumeric() || ch == '_';
        if i == 0 && ch.is_ascii_digit() {
            out.push('_');
        }
        out.push(if valid { ch } else { '_' });
    }
    if out.is_empty() || out == "_" || out.starts_with("__") {
        format!("kido_{out}")
    } else {
        out
    }
}

/// Visit every SSA `ValueId` operand referenced by an AIR instruction.
pub fn for_each_inst_operand(inst: &AirInst, f: &mut impl FnMut(ValueId)) {
    match inst {
        AirInst::BinOp { lhs, rhs, .. } | AirInst::Cmp { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        AirInst::UnOp { operand, .. } | AirInst::Cast { operand, .. } => f(*operand),
        AirInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } => {
            f(*cond);
            f(*true_val);
            f(*false_val);
        }
        AirInst::Load { ptr, .. } | AirInst::AtomicLoad { ptr, .. } => f(*ptr),
        AirInst::Store { ptr, val, .. }
        | AirInst::AtomicStore { ptr, val, .. }
        | AirInst::AtomicRmw { ptr, val, .. } => {
            f(*ptr);
            f(*val);
        }
        AirInst::Gep { base, indices, .. } => {
            f(*base);
            for &i in indices {
                f(i);
            }
        }
        AirInst::Alloca { count, .. } => f(*count),
        AirInst::Phi { incoming, .. } => {
            for &(v, _) in incoming {
                f(v);
            }
        }
        AirInst::Call { callee, args, .. } => {
            f(*callee);
            for &a in args {
                f(a);
            }
        }
        AirInst::ExtractElement { vec, index, .. } => {
            f(*vec);
            f(*index);
        }
        AirInst::InsertElement {
            vec, elem, index, ..
        } => {
            f(*vec);
            f(*elem);
            f(*index);
        }
        AirInst::ShuffleVector { v1, v2, mask, .. } => {
            f(*v1);
            f(*v2);
            f(*mask);
        }
        AirInst::ExtractValue { agg, .. } => f(*agg),
        AirInst::InsertValue { agg, elem, .. } => {
            f(*agg);
            f(*elem);
        }
        AirInst::Freeze { val, .. } => f(*val),
        AirInst::Ret { val } => {
            if let Some(v) = val {
                f(*v);
            }
        }
        AirInst::CondBr { cond, .. } | AirInst::Switch { cond, .. } => f(*cond),
        AirInst::Fence | AirInst::Br { .. } | AirInst::Unreachable => {}
    }
}

/// Collect all module-level `ValueId`s transitively referenced by `func` and `helpers`.
pub fn collect_referenced_module_values(
    air: &AirModule,
    func: &AirFunction,
    helpers: &BTreeMap<usize, AirFunction>,
) -> BTreeSet<ValueId> {
    let mut all_refs = BTreeSet::new();
    let collect_for = |f: &AirFunction, out: &mut BTreeSet<ValueId>| {
        let mut refs = BTreeSet::new();
        let mut work = Vec::new();
        let mut push_val = |v: ValueId| {
            if refs.insert(v) {
                work.push(v);
            }
        };
        for bb in &f.blocks {
            for inst in &bb.insts {
                for_each_inst_operand(inst, &mut push_val);
            }
        }
        while let Some(v) = work.pop() {
            let Ok(air_val) = air.resolve_value(f, v) else {
                continue;
            };
            match &air_val.kind {
                AirValueKind::Const(AirConst::Aggregate(items)) => {
                    for &x in items {
                        if refs.insert(x) {
                            work.push(x);
                        }
                    }
                }
                AirValueKind::Const(AirConst::ConstGep { base, indices, .. }) => {
                    if refs.insert(*base) {
                        work.push(*base);
                    }
                    for &idx in indices {
                        if refs.insert(idx) {
                            work.push(idx);
                        }
                    }
                }
                AirValueKind::Const(AirConst::ConstCast { val, .. }) => {
                    if refs.insert(*val) {
                        work.push(*val);
                    }
                }
                AirValueKind::Const(AirConst::ConstBinOp { lhs, rhs, .. }) => {
                    if refs.insert(*lhs) {
                        work.push(*lhs);
                    }
                    if refs.insert(*rhs) {
                        work.push(*rhs);
                    }
                }
                _ => {}
            }
        }
        for v in refs {
            if v < air.module_values.len() {
                out.insert(v);
            }
        }
    };
    collect_for(func, &mut all_refs);
    for helper in helpers.values() {
        collect_for(helper, &mut all_refs);
    }
    all_refs
}

/// Serialize a module-level constant initializer into little-endian bytes.
pub fn serialize_const_bytes(
    air: &AirModule,
    val_id: ValueId,
    ty_id: TypeId,
    buf: &mut [u8],
    offset: usize,
    depth: u32,
) -> Result<(), AirError> {
    if depth > MAX_RECURSION_DEPTH {
        return Err(AirError::Lower("constant initializer too deep".to_string()));
    }
    let val = air
        .module_values
        .get(val_id)
        .ok_or_else(|| AirError::Lower("constant init value out of range".to_string()))?;
    match &val.kind {
        AirValueKind::Const(AirConst::Null | AirConst::Undef | AirConst::Poison) => Ok(()),
        AirValueKind::Const(AirConst::Int(n)) => {
            let (sz, _) = air.type_layout(ty_id, 0)?;
            let raw = n.to_le_bytes();
            let copy_len = (sz as usize).min(8);
            if offset + copy_len <= buf.len() {
                buf[offset..offset + copy_len].copy_from_slice(&raw[..copy_len]);
            }
            Ok(())
        }
        AirValueKind::Const(AirConst::Float16(bits) | AirConst::BFloat16(bits)) => {
            if offset + 2 <= buf.len() {
                buf[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
            Ok(())
        }
        AirValueKind::Const(AirConst::Float32(f)) => {
            if offset + 4 <= buf.len() {
                buf[offset..offset + 4].copy_from_slice(&f.to_le_bytes());
            }
            Ok(())
        }
        AirValueKind::Const(AirConst::Float64(f)) => {
            let f32v = *f as f32;
            if offset + 4 <= buf.len() {
                buf[offset..offset + 4].copy_from_slice(&f32v.to_le_bytes());
            }
            Ok(())
        }
        AirValueKind::Const(AirConst::Data(items)) => {
            let (elem_ty, max_len) = match air.get_type(ty_id)? {
                AirType::Array { elem, len } => (*elem, *len as usize),
                AirType::Vector { elem, len } => (*elem, *len as usize),
                _ => return Ok(()),
            };
            let (es, _) = air.type_layout(elem_ty, 0)?;
            let es_u = es as usize;
            let is_double = matches!(air.get_type(elem_ty)?, AirType::Double);
            for (i, &w) in items.iter().take(max_len).enumerate() {
                let Some(rel) = i.checked_mul(es_u) else {
                    return Err(AirError::Lower("const data offset overflow".to_string()));
                };
                let Some(pos) = offset.checked_add(rel) else {
                    return Err(AirError::Lower("const data offset overflow".to_string()));
                };
                if is_double {
                    let f32v = f64::from_bits(w) as f32;
                    if let Some(end) = pos.checked_add(4) {
                        if end <= buf.len() {
                            buf[pos..end].copy_from_slice(&f32v.to_le_bytes());
                        }
                    }
                } else {
                    let raw = w.to_le_bytes();
                    let copy_len = es_u.min(8);
                    if let Some(end) = pos.checked_add(copy_len) {
                        if end <= buf.len() {
                            buf[pos..end].copy_from_slice(&raw[..copy_len]);
                        }
                    }
                }
            }
            Ok(())
        }
        AirValueKind::Const(AirConst::Aggregate(items)) => match air.get_type(ty_id)? {
            AirType::Array { elem, len } => {
                let (es, _) = air.type_layout(*elem, 0)?;
                let es_u = es as usize;
                for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                    let rel = i
                        .checked_mul(es_u)
                        .and_then(|r| offset.checked_add(r))
                        .ok_or_else(|| {
                            AirError::Lower("const aggregate offset overflow".to_string())
                        })?;
                    serialize_const_bytes(air, item_id, *elem, buf, rel, depth + 1)?;
                }
                Ok(())
            }
            AirType::Vector { elem, len } => {
                let (es, _) = air.type_layout(*elem, 0)?;
                let es_u = es as usize;
                for (i, &item_id) in items.iter().take(*len as usize).enumerate() {
                    let rel = i
                        .checked_mul(es_u)
                        .and_then(|r| offset.checked_add(r))
                        .ok_or_else(|| {
                            AirError::Lower("const aggregate offset overflow".to_string())
                        })?;
                    serialize_const_bytes(air, item_id, *elem, buf, rel, depth + 1)?;
                }
                Ok(())
            }
            AirType::Struct { .. } => {
                let foffs = air.struct_field_offsets(ty_id)?;
                for (&item_id, &(foff, fty)) in items.iter().zip(foffs.iter()) {
                    let rel = offset.checked_add(foff as usize).ok_or_else(|| {
                        AirError::Lower("const struct offset overflow".to_string())
                    })?;
                    serialize_const_bytes(air, item_id, fty, buf, rel, depth + 1)?;
                }
                Ok(())
            }
            _ => Ok(()),
        },
        _ => Ok(()),
    }
}

/// Collect all `StructuredNode::Loop` header block IDs recursively.
pub fn collect_loop_headers(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
    for node in nodes {
        match node {
            StructuredNode::Loop { header, body } => {
                out.insert(*header);
                collect_loop_headers(body, out);
            }
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                collect_loop_headers(then_body, out);
                collect_loop_headers(else_body, out);
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                for (_, b) in cases {
                    collect_loop_headers(b, out);
                }
                collect_loop_headers(default_body, out);
            }
            _ => {}
        }
    }
}

/// Collect all `BlockId`s contained inside a slice of `StructuredNode`s.
pub fn collect_node_blocks(nodes: &[StructuredNode], out: &mut BTreeSet<BlockId>) {
    for node in nodes {
        match node {
            StructuredNode::BasicBlock(bi) => {
                out.insert(*bi);
            }
            StructuredNode::If {
                then_body,
                else_body,
                ..
            } => {
                collect_node_blocks(then_body, out);
                collect_node_blocks(else_body, out);
            }
            StructuredNode::Switch {
                cases,
                default_body,
                ..
            } => {
                for (_, b) in cases {
                    collect_node_blocks(b, out);
                }
                collect_node_blocks(default_body, out);
            }
            StructuredNode::Loop { header, body } => {
                out.insert(*header);
                collect_node_blocks(body, out);
            }
            StructuredNode::StateMachine { blocks, .. } => {
                for &bi in blocks {
                    out.insert(bi);
                }
            }
            StructuredNode::PhiEdge { .. }
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return(_) => {}
        }
    }
}
