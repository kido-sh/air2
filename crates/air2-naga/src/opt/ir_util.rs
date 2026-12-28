// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, MathFunction, Module, Range,
    Scalar, ScalarKind, Statement, Type, TypeInner, UnaryOperator, VectorSize,
};

use super::{ScalarShape, MAX_TYPE_DEPTH};

// ---------------------------------------------------------------------------
// Shared Naga IR inspection, O(N) shape cache, and flat-table rewriting
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn is_pre_emit_expr(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
    )
}

#[inline]
pub(super) fn is_stmt_result_expr(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
    )
}

#[inline]
pub(super) fn is_non_emitted_expr(expr: &Expression) -> bool {
    is_pre_emit_expr(expr) || is_stmt_result_expr(expr)
}

#[inline]
pub(super) fn is_scalar_or_vector_type(module: &Module, ty: Handle<Type>) -> bool {
    matches!(
        module.types[ty].inner,
        TypeInner::Scalar(_) | TypeInner::Vector { .. }
    )
}

pub(super) fn find_scalar_type(module: &Module, scalar: Scalar) -> Option<Handle<Type>> {
    for (h, t) in module.types.iter() {
        if t.inner == TypeInner::Scalar(scalar) {
            return Some(h);
        }
    }
    None
}

pub(super) fn make_zero_scalar_expr(module: &Module, scalar: Scalar) -> Option<Expression> {
    match scalar {
        Scalar::BOOL => Some(Expression::Literal(Literal::Bool(false))),
        Scalar::U32 => Some(Expression::Literal(Literal::U32(0))),
        Scalar::I32 => Some(Expression::Literal(Literal::I32(0))),
        Scalar::F32 => Some(Expression::Literal(Literal::F32(0.0))),
        Scalar::U64 => Some(Expression::Literal(Literal::U64(0))),
        Scalar::I64 => Some(Expression::Literal(Literal::I64(0))),
        Scalar::F64 => Some(Expression::Literal(Literal::F64(0.0))),
        other => find_scalar_type(module, other).map(Expression::ZeroValue),
    }
}

#[inline]
pub(super) fn type_scalar_shape(module: &Module, ty: Handle<Type>) -> ScalarShape {
    match module.types[ty].inner {
        TypeInner::Scalar(s) => Some((None, s)),
        TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
        _ => None,
    }
}

pub(super) fn ptr_pointee_type(
    module: &Module,
    func: &Function,
    ptr: Handle<Expression>,
    depth: u32,
) -> Option<Handle<Type>> {
    if depth > MAX_TYPE_DEPTH {
        return None;
    }
    match func.expressions[ptr] {
        Expression::LocalVariable(lv) => Some(func.local_variables[lv].ty),
        Expression::GlobalVariable(gv) => Some(module.global_variables[gv].ty),
        Expression::Access { base, .. } => {
            let bty = ptr_pointee_type(module, func, base, depth + 1)?;
            match module.types[bty].inner {
                TypeInner::Array { base: elem, .. } => Some(elem),
                _ => None,
            }
        }
        Expression::AccessIndex { base, index } => {
            let bty = ptr_pointee_type(module, func, base, depth + 1)?;
            match &module.types[bty].inner {
                TypeInner::Array { base: elem, .. } => Some(*elem),
                TypeInner::Struct { members, .. } => members.get(index as usize).map(|m| m.ty),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Compute scalar/vector type shape for every expression in `func` in a single O(N) pass.
pub(super) fn build_shape_table(module: &Module, func: &Function) -> Vec<ScalarShape> {
    let n = func.expressions.len();
    let mut shapes: Vec<ScalarShape> = vec![None; n];
    let mut visited = vec![0u8; n];
    let mut stack: Vec<(Handle<Expression>, bool)> = Vec::new();

    for (root, _) in func.expressions.iter() {
        let ridx = root.index();
        if visited[ridx] != 0 {
            continue;
        }
        stack.push((root, false));
        while let Some((h, expanded)) = stack.pop() {
            let idx = h.index();
            if expanded {
                if visited[idx] != 2 {
                    shapes[idx] = compute_expr_shape_cached(module, func, h, &shapes);
                    visited[idx] = 2;
                }
                continue;
            }
            if visited[idx] != 0 {
                continue;
            }
            visited[idx] = 1;
            stack.push((h, true));
            match func.expressions[h] {
                Expression::Splat { value: dep, .. }
                | Expression::Swizzle { vector: dep, .. }
                | Expression::AccessIndex { base: dep, .. }
                | Expression::Access { base: dep, .. }
                | Expression::Unary { expr: dep, .. }
                | Expression::Binary { left: dep, .. }
                | Expression::Select { accept: dep, .. }
                | Expression::Relational { argument: dep, .. }
                | Expression::As { expr: dep, .. }
                | Expression::Derivative { expr: dep, .. }
                | Expression::Math { arg: dep, .. } => {
                    if dep.index() < n && visited[dep.index()] == 0 {
                        stack.push((dep, false));
                    }
                }
                _ => {}
            }
        }
    }
    shapes
}

pub(super) fn compute_expr_shape_cached(
    module: &Module,
    func: &Function,
    h: Handle<Expression>,
    shapes: &[ScalarShape],
) -> ScalarShape {
    let get = |dep: Handle<Expression>| shapes.get(dep.index()).copied().flatten();
    match func.expressions[h] {
        Expression::Literal(lit) => match lit {
            Literal::Bool(_) => Some((None, Scalar::BOOL)),
            Literal::U32(_) => Some((None, Scalar::U32)),
            Literal::I32(_) => Some((None, Scalar::I32)),
            Literal::F32(_) => Some((None, Scalar::F32)),
            Literal::F64(_) => Some((None, Scalar::F64)),
            Literal::F16(_) => Some((None, Scalar::F16)),
            Literal::I64(_) => Some((None, Scalar::I64)),
            Literal::U64(_) => Some((None, Scalar::U64)),
            Literal::I16(_) => Some((
                None,
                Scalar {
                    kind: ScalarKind::Sint,
                    width: 2,
                },
            )),
            Literal::U16(_) => Some((
                None,
                Scalar {
                    kind: ScalarKind::Uint,
                    width: 2,
                },
            )),
            Literal::AbstractInt(_) | Literal::AbstractFloat(_) => None,
        },
        Expression::ZeroValue(ty)
        | Expression::Compose { ty, .. }
        | Expression::Bitcast { ty, .. }
        | Expression::SubgroupOperationResult { ty }
        | Expression::AtomicResult { ty, .. }
        | Expression::WorkGroupUniformLoadResult { ty } => type_scalar_shape(module, ty),
        Expression::SubgroupBallotResult => Some((Some(VectorSize::Quad), Scalar::U32)),
        Expression::Constant(c) => type_scalar_shape(module, module.constants[c].ty),
        Expression::Override(o) => type_scalar_shape(module, module.overrides[o].ty),
        Expression::FunctionArgument(idx) => {
            let arg = func.arguments.get(idx as usize)?;
            type_scalar_shape(module, arg.ty)
        }
        Expression::CallResult(fn_h) => {
            let res = module.functions[fn_h].result.as_ref()?;
            type_scalar_shape(module, res.ty)
        }
        Expression::Splat { size, value } => {
            let (_, scalar) = get(value)?;
            Some((Some(size), scalar))
        }
        Expression::Swizzle { size, vector, .. } => {
            let (_, scalar) = get(vector)?;
            Some((Some(size), scalar))
        }
        Expression::Load { pointer } => {
            let ty = ptr_pointee_type(module, func, pointer, 0)?;
            type_scalar_shape(module, ty)
        }
        Expression::AccessIndex { base, .. } | Expression::Access { base, .. } => {
            let (vsize, scalar) = get(base)?;
            vsize.map(|_| (None, scalar))
        }
        Expression::Unary { op, expr } => {
            let (vsize, scalar) = get(expr)?;
            match op {
                UnaryOperator::LogicalNot => Some((vsize, Scalar::BOOL)),
                _ => Some((vsize, scalar)),
            }
        }
        Expression::Binary { op, left, .. } => {
            let (vsize, scalar) = get(left)?;
            match op {
                BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual
                | BinaryOperator::LogicalAnd
                | BinaryOperator::LogicalOr => Some((vsize, Scalar::BOOL)),
                _ => Some((vsize, scalar)),
            }
        }
        Expression::Select { accept, .. } => get(accept),
        Expression::Relational { fun, argument } => match fun {
            naga::RelationalFunction::All | naga::RelationalFunction::Any => {
                Some((None, Scalar::BOOL))
            }
            naga::RelationalFunction::IsNan | naga::RelationalFunction::IsInf => {
                let (vsize, _) = get(argument)?;
                Some((vsize, Scalar::BOOL))
            }
        },
        Expression::As { expr, target } => {
            let (vsize, _) = get(expr)?;
            Some((vsize, target))
        }
        Expression::Derivative { expr, .. } => get(expr),
        Expression::Math { fun, arg, .. } => {
            let (vsize, scalar) = get(arg)?;
            match fun {
                MathFunction::Dot | MathFunction::Length | MathFunction::Distance => {
                    Some((None, scalar))
                }
                MathFunction::Pack4x8snorm
                | MathFunction::Pack4x8unorm
                | MathFunction::Pack2x16snorm
                | MathFunction::Pack2x16unorm
                | MathFunction::Pack2x16float
                | MathFunction::Pack4xI8
                | MathFunction::Pack4xU8
                | MathFunction::Pack4xI8Clamp
                | MathFunction::Pack4xU8Clamp => Some((None, Scalar::U32)),
                MathFunction::Unpack4x8snorm | MathFunction::Unpack4x8unorm => {
                    Some((Some(VectorSize::Quad), Scalar::F32))
                }
                MathFunction::Unpack2x16snorm
                | MathFunction::Unpack2x16unorm
                | MathFunction::Unpack2x16float => Some((Some(VectorSize::Bi), Scalar::F32)),
                MathFunction::Unpack4xI8 => Some((Some(VectorSize::Quad), Scalar::I32)),
                MathFunction::Unpack4xU8 => Some((Some(VectorSize::Quad), Scalar::U32)),
                _ => Some((vsize, scalar)),
            }
        }
        Expression::ArrayLength(_) => Some((None, Scalar::U32)),
        Expression::ImageSample {
            image, depth_ref, ..
        } => {
            if depth_ref.is_some() {
                return Some((None, Scalar::F32));
            }
            let ty = ptr_pointee_type(module, func, image, 0)?;
            image_type_shape(module, ty)
        }
        Expression::ImageLoad { image, .. } => {
            let ty = ptr_pointee_type(module, func, image, 0)?;
            image_type_shape(module, ty)
        }
        Expression::ImageQuery { image, query } => match query {
            naga::ImageQuery::NumLevels
            | naga::ImageQuery::NumLayers
            | naga::ImageQuery::NumSamples => Some((None, Scalar::U32)),
            naga::ImageQuery::Size { .. } => {
                let ty = ptr_pointee_type(module, func, image, 0)?;
                match module.types[ty].inner {
                    TypeInner::Image { dim, .. } => match dim {
                        naga::ImageDimension::D1 => Some((None, Scalar::U32)),
                        naga::ImageDimension::D2 | naga::ImageDimension::Cube => {
                            Some((Some(VectorSize::Bi), Scalar::U32))
                        }
                        naga::ImageDimension::D3 => Some((Some(VectorSize::Tri), Scalar::U32)),
                    },
                    _ => None,
                }
            }
        },
        _ => None,
    }
}

pub(super) fn image_type_shape(module: &Module, ty: Handle<Type>) -> ScalarShape {
    match module.types[ty].inner {
        TypeInner::Image { class, .. } => match class {
            naga::ImageClass::Depth { .. } => Some((None, Scalar::F32)),
            naga::ImageClass::Sampled { kind, .. } => {
                Some((Some(VectorSize::Quad), Scalar { kind, width: 4 }))
            }
            naga::ImageClass::Storage { format, .. } => {
                Some((Some(VectorSize::Quad), format.into()))
            }
            naga::ImageClass::External => Some((Some(VectorSize::Quad), Scalar::F32)),
        },
        _ => None,
    }
}

#[inline]
pub(super) fn shape_of(shapes: &[ScalarShape], h: Handle<Expression>) -> ScalarShape {
    shapes.get(h.index()).copied().flatten()
}

#[inline]
pub(super) fn resolve_repl_vec(
    repl: &[Option<Handle<Expression>>],
    mut h: Handle<Expression>,
) -> Handle<Expression> {
    let mut steps = 0u32;
    while let Some(next) = repl.get(h.index()).copied().flatten() {
        if next == h || steps > 64 {
            break;
        }
        h = next;
        steps += 1;
    }
    h
}

pub(crate) fn visit_expr_handles(expr: &Expression, f: &mut impl FnMut(Handle<Expression>)) {
    match expr {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
        Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
        }
        Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        Expression::AccessIndex { base, .. } => f(*base),
        Expression::Splat { value, .. } => f(*value),
        Expression::Swizzle { vector, .. } => f(*vector),
        Expression::Load { pointer } => f(*pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            f(*image);
            f(*sampler);
            f(*coordinate);
            if let Some(a) = array_index {
                f(*a);
            }
            if let Some(o) = offset {
                f(*o);
            }
            match level {
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(*e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(*x);
                    f(*y);
                }
            }
            if let Some(d) = depth_ref {
                f(*d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = array_index {
                f(*a);
            }
            if let Some(s) = sample {
                f(*s);
            }
            if let Some(l) = level {
                f(*l);
            }
        }
        Expression::ImageQuery { image, query } => {
            f(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                f(*l);
            }
        }
        Expression::Unary { expr, .. } => f(*expr),
        Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        Expression::Derivative { expr, .. } => f(*expr),
        Expression::Relational { argument, .. } => f(*argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a) = arg1 {
                f(*a);
            }
            if let Some(a) = arg2 {
                f(*a);
            }
            if let Some(a) = arg3 {
                f(*a);
            }
        }
        Expression::As { expr, .. } | Expression::Bitcast { expr, .. } => f(*expr),
        Expression::ArrayLength(expr) => f(*expr),
        Expression::RayQueryGetIntersection { query, .. } => f(*query),
        Expression::RayQueryVertexPositions { query, .. } => f(*query),
        Expression::HitObjectQuery { hit_object, .. } => f(*hit_object),
        Expression::CooperativeLoad { data, .. } => {
            f(data.pointer);
            f(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            f(*a);
            f(*b);
            f(*c);
        }
    }
}

pub(crate) fn map_expr_handles(
    expr: &mut Expression,
    f: &mut impl FnMut(&mut Handle<Expression>),
) {
    match expr {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
        Expression::Compose { components, .. } => {
            for c in components.iter_mut() {
                f(c);
            }
        }
        Expression::Access { base, index } => {
            f(base);
            f(index);
        }
        Expression::AccessIndex { base, .. } => f(base),
        Expression::Splat { value, .. } => f(value),
        Expression::Swizzle { vector, .. } => f(vector),
        Expression::Load { pointer } => f(pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            f(image);
            f(sampler);
            f(coordinate);
            if let Some(a) = array_index {
                f(a);
            }
            if let Some(o) = offset {
                f(o);
            }
            match level {
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
            }
            if let Some(d) = depth_ref {
                f(d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(image);
            f(coordinate);
            if let Some(a) = array_index {
                f(a);
            }
            if let Some(s) = sample {
                f(s);
            }
            if let Some(l) = level {
                f(l);
            }
        }
        Expression::ImageQuery { image, query } => {
            f(image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                f(l);
            }
        }
        Expression::Unary { expr, .. } => f(expr),
        Expression::Binary { left, right, .. } => {
            f(left);
            f(right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(condition);
            f(accept);
            f(reject);
        }
        Expression::Derivative { expr, .. } => f(expr),
        Expression::Relational { argument, .. } => f(argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(arg);
            if let Some(a) = arg1 {
                f(a);
            }
            if let Some(a) = arg2 {
                f(a);
            }
            if let Some(a) = arg3 {
                f(a);
            }
        }
        Expression::As { expr, .. } | Expression::Bitcast { expr, .. } => f(expr),
        Expression::ArrayLength(expr) => f(expr),
        Expression::RayQueryGetIntersection { query, .. } => f(query),
        Expression::RayQueryVertexPositions { query, .. } => f(query),
        Expression::HitObjectQuery { hit_object, .. } => f(hit_object),
        Expression::CooperativeLoad { data, .. } => {
            f(&mut data.pointer);
            f(&mut data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            f(a);
            f(b);
            f(c);
        }
    }
}

pub(crate) fn visit_stmt_input_handles(stmt: &Statement, f: &mut impl FnMut(Handle<Expression>)) {
    match stmt {
        Statement::Emit(_)
        | Statement::Block(_)
        | Statement::Break
        | Statement::Continue
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_) => {}
        Statement::If { condition, .. } => f(*condition),
        Statement::Switch { selector, .. } => f(*selector),
        Statement::Loop { break_if, .. } => {
            if let Some(b) = break_if {
                f(*b);
            }
        }
        Statement::Return { value } => {
            if let Some(v) = value {
                f(*v);
            }
        }
        Statement::Store { pointer, value } => {
            f(*pointer);
            f(*value);
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = array_index {
                f(*a);
            }
            f(*value);
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            result: _,
        } => {
            f(*pointer);
            if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                f(*c);
            }
            f(*value);
        }
        Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            fun,
            value,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = array_index {
                f(*a);
            }
            if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                f(*c);
            }
            f(*value);
        }
        Statement::WorkGroupUniformLoad { pointer, result: _ } => {
            f(*pointer);
        }
        Statement::Call {
            arguments,
            result: _,
            ..
        } => {
            for &a in arguments {
                f(a);
            }
        }
        Statement::RayQuery { query, fun } => {
            f(*query);
            match fun {
                naga::RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } => {
                    f(*acceleration_structure);
                    f(*descriptor);
                }
                naga::RayQueryFunction::Proceed { result: _ }
                | naga::RayQueryFunction::ConfirmIntersection
                | naga::RayQueryFunction::Terminate
                | naga::RayQueryFunction::Begin => {}
                naga::RayQueryFunction::GenerateIntersection { hit_t } => f(*hit_t),
            }
        }
        Statement::RayPipelineFunction(fun) => match fun {
            naga::RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            } => {
                f(*acceleration_structure);
                f(*descriptor);
                f(*payload);
            }
            naga::RayPipelineFunction::ReorderThread { hint, bits } => {
                f(*hint);
                f(*bits);
            }
        },
        Statement::HitObject { hit_object, fun } => {
            f(*hit_object);
            match fun {
                naga::HitObjectFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    f(*acceleration_structure);
                    f(*descriptor);
                    f(*payload);
                }
                naga::HitObjectFunction::RecordMiss { descriptor } => f(*descriptor),
                naga::HitObjectFunction::RecordFromQuery { query } => f(*query),
                naga::HitObjectFunction::RecordEmpty => {}
                naga::HitObjectFunction::ExecuteShader { payload } => f(*payload),
                naga::HitObjectFunction::Reorder { hint } => {
                    if let Some(h) = hint {
                        f(h.hint);
                        f(h.bits);
                    }
                }
            }
        }
        Statement::SubgroupBallot {
            result: _,
            predicate,
        } => {
            if let Some(p) = predicate {
                f(*p);
            }
        }
        Statement::SubgroupCollectiveOperation {
            argument,
            result: _,
            ..
        } => {
            f(*argument);
        }
        Statement::SubgroupGather {
            mode,
            argument,
            result: _,
        } => {
            match mode {
                naga::GatherMode::BroadcastFirst => {}
                naga::GatherMode::Broadcast(e)
                | naga::GatherMode::Shuffle(e)
                | naga::GatherMode::ShuffleDown(e)
                | naga::GatherMode::ShuffleUp(e)
                | naga::GatherMode::ShuffleXor(e)
                | naga::GatherMode::QuadBroadcast(e) => f(*e),
                naga::GatherMode::QuadSwap(_) => {}
            }
            f(*argument);
        }
        Statement::SubgroupBallotFindBit {
            argument,
            result: _,
            ..
        } => {
            f(*argument);
        }
        Statement::CooperativeStore { target, data } => {
            f(*target);
            f(data.pointer);
            f(data.stride);
        }
        Statement::DebugPrintf { arguments, .. } => {
            for &a in arguments {
                f(a);
            }
        }
    }
}

pub(super) fn visit_stmt_direct_handles(stmt: &Statement, f: &mut impl FnMut(Handle<Expression>)) {
    visit_stmt_input_handles(stmt, f);
    match stmt {
        Statement::Atomic {
            result: Some(r), ..
        }
        | Statement::Call {
            result: Some(r), ..
        } => f(*r),
        Statement::WorkGroupUniformLoad { result, .. }
        | Statement::RayQuery {
            fun: naga::RayQueryFunction::Proceed { result },
            ..
        }
        | Statement::SubgroupBallot { result, .. }
        | Statement::SubgroupCollectiveOperation { result, .. }
        | Statement::SubgroupGather { result, .. }
        | Statement::SubgroupBallotFindBit { result, .. } => f(*result),
        Statement::Emit(_)
        | Statement::Block(_)
        | Statement::If { .. }
        | Statement::Switch { .. }
        | Statement::Loop { .. }
        | Statement::Break
        | Statement::Continue
        | Statement::Return { .. }
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_)
        | Statement::Store { .. }
        | Statement::ImageStore { .. }
        | Statement::Atomic { result: None, .. }
        | Statement::ImageAtomic { .. }
        | Statement::Call { result: None, .. }
        | Statement::RayQuery {
            fun:
                naga::RayQueryFunction::Initialize { .. }
                | naga::RayQueryFunction::GenerateIntersection { .. }
                | naga::RayQueryFunction::ConfirmIntersection
                | naga::RayQueryFunction::Terminate
                | naga::RayQueryFunction::Begin,
            ..
        }
        | Statement::RayPipelineFunction(_)
        | Statement::HitObject { .. }
        | Statement::CooperativeStore { .. }
        | Statement::DebugPrintf { .. } => {}
    }
}

pub(crate) fn map_stmt_input_handles(
    stmt: &mut Statement,
    f: &mut impl FnMut(&mut Handle<Expression>),
) {
    match stmt {
        Statement::Emit(_)
        | Statement::Block(_)
        | Statement::Break
        | Statement::Continue
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_) => {}
        Statement::If { condition, .. } => f(condition),
        Statement::Switch { selector, .. } => f(selector),
        Statement::Loop { break_if, .. } => {
            if let Some(b) = break_if {
                f(b);
            }
        }
        Statement::Return { value } => {
            if let Some(v) = value {
                f(v);
            }
        }
        Statement::Store { pointer, value } => {
            f(pointer);
            f(value);
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => {
            f(image);
            f(coordinate);
            if let Some(a) = array_index {
                f(a);
            }
            f(value);
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            result: _,
        } => {
            f(pointer);
            if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                f(c);
            }
            f(value);
        }
        Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            fun,
            value,
        } => {
            f(image);
            f(coordinate);
            if let Some(a) = array_index {
                f(a);
            }
            if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                f(c);
            }
            f(value);
        }
        Statement::WorkGroupUniformLoad { pointer, result: _ } => {
            f(pointer);
        }
        Statement::Call {
            arguments,
            result: _,
            ..
        } => {
            for a in arguments.iter_mut() {
                f(a);
            }
        }
        Statement::RayQuery { query, fun } => {
            f(query);
            match fun {
                naga::RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } => {
                    f(acceleration_structure);
                    f(descriptor);
                }
                naga::RayQueryFunction::Proceed { result: _ }
                | naga::RayQueryFunction::ConfirmIntersection
                | naga::RayQueryFunction::Terminate
                | naga::RayQueryFunction::Begin => {}
                naga::RayQueryFunction::GenerateIntersection { hit_t } => f(hit_t),
            }
        }
        Statement::RayPipelineFunction(fun) => match fun {
            naga::RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            } => {
                f(acceleration_structure);
                f(descriptor);
                f(payload);
            }
            naga::RayPipelineFunction::ReorderThread { hint, bits } => {
                f(hint);
                f(bits);
            }
        },
        Statement::HitObject { hit_object, fun } => {
            f(hit_object);
            match fun {
                naga::HitObjectFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                } => {
                    f(acceleration_structure);
                    f(descriptor);
                    f(payload);
                }
                naga::HitObjectFunction::RecordMiss { descriptor } => f(descriptor),
                naga::HitObjectFunction::RecordFromQuery { query } => f(query),
                naga::HitObjectFunction::RecordEmpty => {}
                naga::HitObjectFunction::ExecuteShader { payload } => f(payload),
                naga::HitObjectFunction::Reorder { hint } => {
                    if let Some(h) = hint {
                        f(&mut h.hint);
                        f(&mut h.bits);
                    }
                }
            }
        }
        Statement::SubgroupBallot {
            result: _,
            predicate,
        } => {
            if let Some(p) = predicate {
                f(p);
            }
        }
        Statement::SubgroupCollectiveOperation {
            argument,
            result: _,
            ..
        } => {
            f(argument);
        }
        Statement::SubgroupGather {
            mode,
            argument,
            result: _,
        } => {
            match mode {
                naga::GatherMode::BroadcastFirst => {}
                naga::GatherMode::Broadcast(e)
                | naga::GatherMode::Shuffle(e)
                | naga::GatherMode::ShuffleDown(e)
                | naga::GatherMode::ShuffleUp(e)
                | naga::GatherMode::ShuffleXor(e)
                | naga::GatherMode::QuadBroadcast(e) => f(e),
                naga::GatherMode::QuadSwap(_) => {}
            }
            f(argument);
        }
        Statement::SubgroupBallotFindBit {
            argument,
            result: _,
            ..
        } => {
            f(argument);
        }
        Statement::CooperativeStore { target, data } => {
            f(target);
            f(&mut data.pointer);
            f(&mut data.stride);
        }
        Statement::DebugPrintf { arguments, .. } => {
            for a in arguments.iter_mut() {
                f(a);
            }
        }
    }
}

pub(super) fn map_stmt_direct_handles(stmt: &mut Statement, f: &mut impl FnMut(&mut Handle<Expression>)) {
    map_stmt_input_handles(stmt, f);
    match stmt {
        Statement::Atomic {
            result: Some(r), ..
        }
        | Statement::Call {
            result: Some(r), ..
        } => f(r),
        Statement::WorkGroupUniformLoad { result, .. }
        | Statement::RayQuery {
            fun: naga::RayQueryFunction::Proceed { result },
            ..
        }
        | Statement::SubgroupBallot { result, .. }
        | Statement::SubgroupCollectiveOperation { result, .. }
        | Statement::SubgroupGather { result, .. }
        | Statement::SubgroupBallotFindBit { result, .. } => f(result),
        Statement::Emit(_)
        | Statement::Block(_)
        | Statement::If { .. }
        | Statement::Switch { .. }
        | Statement::Loop { .. }
        | Statement::Break
        | Statement::Continue
        | Statement::Return { .. }
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_)
        | Statement::Store { .. }
        | Statement::ImageStore { .. }
        | Statement::Atomic { result: None, .. }
        | Statement::ImageAtomic { .. }
        | Statement::Call { result: None, .. }
        | Statement::RayQuery {
            fun:
                naga::RayQueryFunction::Initialize { .. }
                | naga::RayQueryFunction::GenerateIntersection { .. }
                | naga::RayQueryFunction::ConfirmIntersection
                | naga::RayQueryFunction::Terminate
                | naga::RayQueryFunction::Begin,
            ..
        }
        | Statement::RayPipelineFunction(_)
        | Statement::HitObject { .. }
        | Statement::CooperativeStore { .. }
        | Statement::DebugPrintf { .. } => {}
    }
}

pub(super) fn apply_repl_and_trim_emits(func: &mut Function, repl: &[Option<Handle<Expression>>]) {
    for (_, expr) in func.expressions.iter_mut() {
        map_expr_handles(expr, &mut |h| {
            *h = resolve_repl_vec(repl, *h);
        });
    }
    let mut body = std::mem::take(&mut func.body);
    apply_repl_and_trim_block(&mut body, repl);
    func.body = body;
}

pub(super) fn apply_repl_and_trim_block(block: &mut Block, repl: &[Option<Handle<Expression>>]) {
    let old = std::mem::take(block);
    let mut out = Block::new();
    for (mut stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut cur_start: Option<Handle<Expression>> = None;
                let mut cur_end: Option<Handle<Expression>> = None;
                for h in range {
                    let is_dropped = repl.get(h.index()).copied().flatten().is_some();
                    if is_dropped {
                        if let (Some(s), Some(e)) = (cur_start.take(), cur_end.take()) {
                            out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                        }
                    } else {
                        if cur_start.is_none() {
                            cur_start = Some(h);
                        }
                        cur_end = Some(h);
                    }
                }
                if let (Some(s), Some(e)) = (cur_start, cur_end) {
                    out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                }
            }
            Statement::Block(mut b) => {
                apply_repl_and_trim_block(&mut b, repl);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                mut condition,
                mut accept,
                mut reject,
            } => {
                condition = resolve_repl_vec(repl, condition);
                apply_repl_and_trim_block(&mut accept, repl);
                apply_repl_and_trim_block(&mut reject, repl);
                out.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch {
                mut selector,
                mut cases,
            } => {
                selector = resolve_repl_vec(repl, selector);
                for case in &mut cases {
                    apply_repl_and_trim_block(&mut case.body, repl);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                mut break_if,
            } => {
                apply_repl_and_trim_block(&mut body, repl);
                apply_repl_and_trim_block(&mut continuing, repl);
                if let Some(ref mut b) = break_if {
                    *b = resolve_repl_vec(repl, *b);
                }
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            _ => {
                map_stmt_direct_handles(&mut stmt, &mut |h| {
                    *h = resolve_repl_vec(repl, *h);
                });
                out.push(stmt, span);
            }
        }
    }
    *block = out;
}

