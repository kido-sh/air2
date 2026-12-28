// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Modular, bisectable Naga IR optimization passes for `air2-naga`.
//!
//! Every pass preserves WebGPU/SPIR-V subgroup and control-flow uniformity,
//! memory ordering across barriers and atomics, Dawn/Tint non-finite float rules,
//! and IEEE-754 float/NaN semantics. Individual passes can be toggled via
//! [`OptPasses`] or the `AIR2_OPT_PASSES` environment variable.

use std::collections::HashMap;

use naga::{
    Arena, BinaryOperator, Block, Expression, Function, Handle, Literal, MathFunction, Module,
    Range, Scalar, ScalarKind, Span, Statement, SwitchCase, Type, TypeInner, UnaryOperator,
    VectorSize,
};

/// Maximum type-inference recursion depth.
const MAX_TYPE_DEPTH: u32 = 32;
/// Maximum CFG/expression recursion depth to prevent stack overflow on pathological IR.
const MAX_OPT_DEPTH: u32 = 128;

type ScalarShape = Option<(Option<VectorSize>, Scalar)>;

/// Independent toggle flags for each Naga IR optimization pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptPasses {
    /// Branch-edge boolean propagation, constant-condition `If` splicing, empty `If` cleanup.
    pub cfg: bool,
    /// Exact bit-preserving bitcast/compose/vector/integer/finite-literal simplification.
    pub algebra: bool,
    /// Dominator-scoped scalar/vector local store-to-load forwarding and dead local store pruning.
    pub local_fwd: bool,
    /// Reachability-based dead pure expression and `Statement::Emit` compaction.
    pub dce: bool,
}

impl OptPasses {
    /// Disable all post-lowering optimization passes (raw lowering baseline).
    pub const fn none() -> Self {
        Self {
            cfg: false,
            algebra: false,
            local_fwd: false,
            dce: false,
        }
    }

    /// Enable all production optimization passes.
    pub const fn all() -> Self {
        Self {
            cfg: true,
            algebra: true,
            local_fwd: true,
            dce: true,
        }
    }

    /// Default production pass configuration.
    pub const fn default_enabled() -> Self {
        Self::all()
    }

    /// Returns true if no pass is enabled.
    pub const fn is_empty(self) -> bool {
        !(self.cfg || self.algebra || self.local_fwd || self.dce)
    }

    /// Parse a comma-separated pass specification string (e.g. `"none"`, `"all"`,
    /// `"algebra,local_fwd,dce"`, `"cfg,dce"`).
    pub fn from_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default_enabled());
        }
        if trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed == "0"
        {
            return Ok(Self::none());
        }
        if trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::all());
        }
        let mut passes = Self::none();
        for tok in trimmed.split(',') {
            match tok.trim().to_ascii_lowercase().as_str() {
                "" => {}
                "cfg" => passes.cfg = true,
                "algebra" => passes.algebra = true,
                "local_fwd" | "local" | "fwd" => passes.local_fwd = true,
                "dce" => passes.dce = true,
                other => {
                    return Err(format!(
                        "unknown AIR2_OPT_PASSES token '{other}' (expected none|all|cfg|algebra|local_fwd|dce)"
                    ));
                }
            }
        }
        Ok(passes)
    }

    /// Resolve effective pass flags from explicit `CompileOptions`, falling back to
    /// `AIR2_OPT_PASSES` on native targets and [`Self::default_enabled`] otherwise.
    pub fn resolve(explicit: Option<Self>) -> Self {
        if let Some(p) = explicit {
            return p;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Ok(spec) = std::env::var("AIR2_OPT_PASSES") {
            if let Ok(parsed) = Self::from_spec(&spec) {
                return parsed;
            }
        }
        Self::default_enabled()
    }
}

/// Run the enabled Naga IR optimization passes on `func` in place.
pub(crate) fn optimize_function(module: &Module, func: &mut Function, passes: OptPasses) {
    if passes.is_empty() {
        return;
    }

    if passes.local_fwd {
        run_local_fwd(module, func, false);
    }

    let need_shapes = passes.algebra || passes.cfg;
    let mut shapes = if need_shapes {
        build_shape_table(module, func)
    } else {
        Vec::new()
    };

    let mut alg_changed = false;
    if passes.algebra {
        alg_changed = run_algebra(module, func, &mut shapes);
    }
    let mut cfg_changed = false;
    if passes.cfg {
        cfg_changed = run_cfg(module, func, &mut shapes);
    }

    // Second cleanup pass ONLY when algebra/cfg exposed new dead stores or branches.
    let mut fwd2_changed = false;
    if passes.local_fwd && (alg_changed || cfg_changed) {
        fwd2_changed = run_local_fwd(module, func, true);
    }
    let mut alg2_changed = false;
    if passes.algebra && (cfg_changed || fwd2_changed) {
        if shapes.len() < func.expressions.len() {
            shapes = build_shape_table(module, func);
        }
        alg2_changed = run_algebra(module, func, &mut shapes);
    }
    if passes.cfg && alg2_changed {
        if shapes.len() < func.expressions.len() {
            shapes = build_shape_table(module, func);
        }
        run_cfg(module, func, &mut shapes);
    }

    // Restore topological arena order when needed; prune unreachable pure expressions
    // only when `passes.dce` is enabled so DCE can be independently ablated.
    toposort_and_compact_expressions(func, passes.dce);
}

// ---------------------------------------------------------------------------
// Shared Naga IR inspection, O(N) shape cache, and flat-table rewriting
// ---------------------------------------------------------------------------

#[inline]
fn is_pre_emit_expr(expr: &Expression) -> bool {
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
fn is_stmt_result_expr(expr: &Expression) -> bool {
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
fn is_non_emitted_expr(expr: &Expression) -> bool {
    is_pre_emit_expr(expr) || is_stmt_result_expr(expr)
}

#[inline]
fn is_scalar_or_vector_type(module: &Module, ty: Handle<Type>) -> bool {
    matches!(
        module.types[ty].inner,
        TypeInner::Scalar(_) | TypeInner::Vector { .. }
    )
}

fn find_scalar_type(module: &Module, scalar: Scalar) -> Option<Handle<Type>> {
    for (h, t) in module.types.iter() {
        if t.inner == TypeInner::Scalar(scalar) {
            return Some(h);
        }
    }
    None
}

fn make_zero_scalar_expr(module: &Module, scalar: Scalar) -> Option<Expression> {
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
fn type_scalar_shape(module: &Module, ty: Handle<Type>) -> ScalarShape {
    match module.types[ty].inner {
        TypeInner::Scalar(s) => Some((None, s)),
        TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
        _ => None,
    }
}

fn ptr_pointee_type(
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
fn build_shape_table(module: &Module, func: &Function) -> Vec<ScalarShape> {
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

fn compute_expr_shape_cached(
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

fn image_type_shape(module: &Module, ty: Handle<Type>) -> ScalarShape {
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
fn shape_of(shapes: &[ScalarShape], h: Handle<Expression>) -> ScalarShape {
    shapes.get(h.index()).copied().flatten()
}

#[inline]
fn resolve_repl_vec(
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

fn visit_stmt_direct_handles(stmt: &Statement, f: &mut impl FnMut(Handle<Expression>)) {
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

fn map_stmt_direct_handles(stmt: &mut Statement, f: &mut impl FnMut(&mut Handle<Expression>)) {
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

fn apply_repl_and_trim_emits(func: &mut Function, repl: &[Option<Handle<Expression>>]) {
    for (_, expr) in func.expressions.iter_mut() {
        map_expr_handles(expr, &mut |h| {
            *h = resolve_repl_vec(repl, *h);
        });
    }
    let mut body = std::mem::take(&mut func.body);
    apply_repl_and_trim_block(&mut body, repl);
    func.body = body;
}

fn apply_repl_and_trim_block(block: &mut Block, repl: &[Option<Handle<Expression>>]) {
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

// ---------------------------------------------------------------------------
// Pass 1: Dominator-scoped scalar/vector local forwarding & dead local stores
// ---------------------------------------------------------------------------

fn find_eligible_locals(module: &Module, func: &Function) -> Vec<bool> {
    let num_locals = func.local_variables.len();
    if num_locals == 0 {
        return Vec::new();
    }
    let mut eligible = vec![false; num_locals];
    let mut any = false;
    for (h, lv) in func.local_variables.iter() {
        if is_scalar_or_vector_type(module, lv.ty) {
            eligible[h.index()] = true;
            any = true;
        }
    }
    if !any {
        return eligible;
    }

    let n_exprs = func.expressions.len();
    let mut expr_to_lv: Vec<Option<usize>> = vec![None; n_exprs];
    for (h, expr) in func.expressions.iter() {
        if let Expression::LocalVariable(lv) = *expr {
            expr_to_lv[h.index()] = Some(lv.index());
        }
    }
    for (_, expr) in func.expressions.iter() {
        if matches!(expr, Expression::Load { .. }) {
            continue;
        }
        visit_expr_handles(expr, &mut |op| {
            if let Some(lv_idx) = expr_to_lv.get(op.index()).copied().flatten() {
                eligible[lv_idx] = false;
            }
        });
    }
    disqualify_non_store_stmt_uses(&func.body, &expr_to_lv, &mut eligible);
    eligible
}

fn disqualify_non_store_stmt_uses(
    block: &Block,
    expr_to_lv: &[Option<usize>],
    eligible: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { value, .. } => {
                if let Some(lv_idx) = expr_to_lv.get(value.index()).copied().flatten() {
                    eligible[lv_idx] = false;
                }
            }
            Statement::Block(b) => disqualify_non_store_stmt_uses(b, expr_to_lv, eligible),
            Statement::If { accept, reject, .. } => {
                disqualify_non_store_stmt_uses(accept, expr_to_lv, eligible);
                disqualify_non_store_stmt_uses(reject, expr_to_lv, eligible);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    disqualify_non_store_stmt_uses(&c.body, expr_to_lv, eligible);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                disqualify_non_store_stmt_uses(body, expr_to_lv, eligible);
                disqualify_non_store_stmt_uses(continuing, expr_to_lv, eligible);
            }
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            other => {
                visit_stmt_direct_handles(other, &mut |h| {
                    if let Some(lv_idx) = expr_to_lv.get(h.index()).copied().flatten() {
                        eligible[lv_idx] = false;
                    }
                });
            }
        }
    }
}

fn collect_modified_locals(exprs: &Arena<Expression>, block: &Block, out: &mut [bool]) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } => {
                if let Expression::LocalVariable(lv) = exprs[*pointer] {
                    out[lv.index()] = true;
                }
            }
            Statement::Block(b) => collect_modified_locals(exprs, b, out),
            Statement::If { accept, reject, .. } => {
                collect_modified_locals(exprs, accept, out);
                collect_modified_locals(exprs, reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_modified_locals(exprs, &c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_modified_locals(exprs, body, out);
                collect_modified_locals(exprs, continuing, out);
            }
            _ => {}
        }
    }
}

fn run_local_fwd(module: &Module, func: &mut Function, use_reachability_bfs: bool) -> bool {
    let eligible = find_eligible_locals(module, func);
    if !eligible.iter().any(|&b| b) {
        return false;
    }

    let num_locals = eligible.len();
    // Exclude `_air_nf_bits` from store-to-load forwarding: Dawn/Tint rejects
    // const-eval `bitcast<f32>(0xFF800000u)` / NaN literals.
    let mut fwd_eligible = eligible.clone();
    for (h, lv) in func.local_variables.iter() {
        if lv.name.as_deref() == Some("_air_nf_bits") {
            fwd_eligible[h.index()] = false;
        }
    }

    let n = func.expressions.len();
    let mut repl: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut any_repl = false;
    let mut env: Vec<Option<Handle<Expression>>> = vec![None; num_locals];
    let mut env_trail: Vec<(usize, Option<Handle<Expression>>)> = Vec::new();
    let mut modified_list: Vec<usize> = Vec::new();
    fwd_block(
        &func.expressions,
        &fwd_eligible,
        &func.body,
        &mut env,
        &mut env_trail,
        &mut modified_list,
        &mut repl,
        &mut any_repl,
        0,
    );

    let mut changed = false;
    if any_repl {
        changed = true;
        apply_repl_and_trim_emits(func, &repl);
    }

    // Dead local store elimination for eligible locals that have zero live reads anywhere.
    let mut read_locals = vec![false; num_locals];
    if use_reachability_bfs {
        let mut worklist = Vec::new();
        collect_root_live_exprs(&func.expressions, &func.body, &mut worklist);
        let mut live = vec![false; n];
        while let Some(h) = worklist.pop() {
            let idx = h.index();
            if idx >= n || live[idx] {
                continue;
            }
            live[idx] = true;
            visit_expr_handles(&func.expressions[h], &mut |op| {
                if op.index() < n && !live[op.index()] {
                    worklist.push(op);
                }
            });
        }
        for (h, expr) in func.expressions.iter() {
            if live[h.index()] {
                if let Expression::Load { pointer } = *expr {
                    if let Expression::LocalVariable(lv) = func.expressions[pointer] {
                        read_locals[lv.index()] = true;
                    }
                }
            }
        }
    } else {
        collect_emitted_local_reads(&func.expressions, &func.body, &mut read_locals);
    }

    let mut dead_locals = vec![false; num_locals];
    let mut any_dead = false;
    for i in 0..num_locals {
        if eligible[i] && !read_locals[i] {
            dead_locals[i] = true;
            any_dead = true;
        }
    }
    if any_dead {
        let mut body = std::mem::take(&mut func.body);
        if remove_dead_local_stores(&func.expressions, &mut body, &dead_locals) {
            changed = true;
        }
        func.body = body;
    }
    changed
}

fn collect_emitted_local_reads(
    exprs: &Arena<Expression>,
    block: &Block,
    read_locals: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Expression::Load { pointer } = exprs[h] {
                        if let Expression::LocalVariable(lv) = exprs[pointer] {
                            read_locals[lv.index()] = true;
                        }
                    }
                }
            }
            Statement::Block(b) => collect_emitted_local_reads(exprs, b, read_locals),
            Statement::If { accept, reject, .. } => {
                collect_emitted_local_reads(exprs, accept, read_locals);
                collect_emitted_local_reads(exprs, reject, read_locals);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emitted_local_reads(exprs, &c.body, read_locals);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_emitted_local_reads(exprs, body, read_locals);
                collect_emitted_local_reads(exprs, continuing, read_locals);
            }
            _ => {}
        }
    }
}

#[inline]
fn set_env(
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    idx: usize,
    val: Option<Handle<Expression>>,
) {
    let prev = env[idx];
    if prev != val {
        trail.push((idx, prev));
        env[idx] = val;
    }
}

#[inline]
fn rewind_env(
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    mark: usize,
) {
    while trail.len() > mark {
        let (idx, prev) = trail.pop().unwrap();
        env[idx] = prev;
    }
}

#[allow(clippy::too_many_arguments)]
fn fwd_block(
    exprs: &Arena<Expression>,
    eligible: &[bool],
    block: &Block,
    env: &mut [Option<Handle<Expression>>],
    trail: &mut Vec<(usize, Option<Handle<Expression>>)>,
    modified_list: &mut Vec<usize>,
    repl: &mut [Option<Handle<Expression>>],
    any_repl: &mut bool,
    depth: u32,
) {
    if depth > MAX_OPT_DEPTH {
        for i in 0..env.len() {
            set_env(env, trail, i, None);
        }
        return;
    }
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Expression::Load { pointer } = exprs[h] {
                        if let Expression::LocalVariable(lv) = exprs[pointer] {
                            let idx = lv.index();
                            if eligible[idx] {
                                if let Some(known) = env[idx] {
                                    let resolved = resolve_repl_vec(repl, known);
                                    repl[h.index()] = Some(resolved);
                                    *any_repl = true;
                                } else {
                                    set_env(env, trail, idx, Some(h));
                                }
                            }
                        }
                    }
                }
            }
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = exprs[*pointer] {
                    let idx = lv.index();
                    modified_list.push(idx);
                    if eligible[idx] {
                        let resolved = resolve_repl_vec(repl, *value);
                        set_env(env, trail, idx, Some(resolved));
                    }
                }
            }
            Statement::Block(b) => {
                fwd_block(
                    exprs,
                    eligible,
                    b,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
            }
            Statement::If { accept, reject, .. } => {
                let mod_mark = modified_list.len();
                let env_mark = trail.len();
                fwd_block(
                    exprs,
                    eligible,
                    accept,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                fwd_block(
                    exprs,
                    eligible,
                    reject,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                for &idx in &modified_list[mod_mark..] {
                    set_env(env, trail, idx, None);
                }
            }
            Statement::Switch { cases, .. } => {
                let mod_mark = modified_list.len();
                let env_mark = trail.len();
                for case in cases {
                    fwd_block(
                        exprs,
                        eligible,
                        &case.body,
                        env,
                        trail,
                        modified_list,
                        repl,
                        any_repl,
                        depth + 1,
                    );
                    rewind_env(env, trail, env_mark);
                }
                for &idx in &modified_list[mod_mark..] {
                    set_env(env, trail, idx, None);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                let mut loop_mod = vec![false; eligible.len()];
                collect_modified_locals(exprs, body, &mut loop_mod);
                collect_modified_locals(exprs, continuing, &mut loop_mod);
                for (i, &m) in loop_mod.iter().enumerate() {
                    if m {
                        set_env(env, trail, i, None);
                        modified_list.push(i);
                    }
                }
                let env_mark = trail.len();
                let mod_mark = modified_list.len();
                fwd_block(
                    exprs,
                    eligible,
                    body,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                fwd_block(
                    exprs,
                    eligible,
                    continuing,
                    env,
                    trail,
                    modified_list,
                    repl,
                    any_repl,
                    depth + 1,
                );
                rewind_env(env, trail, env_mark);
                modified_list.truncate(mod_mark);
            }
            _ => {}
        }
    }
}

fn remove_dead_local_stores(
    exprs: &Arena<Expression>,
    block: &mut Block,
    dead_locals: &[bool],
) -> bool {
    let old = std::mem::take(block);
    let mut out = Block::new();
    let mut removed = false;
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = exprs[pointer] {
                    if dead_locals[lv.index()] {
                        removed = true;
                        continue;
                    }
                }
                out.push(Statement::Store { pointer, value }, span);
            }
            Statement::Block(mut b) => {
                removed |= remove_dead_local_stores(exprs, &mut b, dead_locals);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                removed |= remove_dead_local_stores(exprs, &mut accept, dead_locals);
                removed |= remove_dead_local_stores(exprs, &mut reject, dead_locals);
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
                selector,
                mut cases,
            } => {
                for c in &mut cases {
                    removed |= remove_dead_local_stores(exprs, &mut c.body, dead_locals);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                removed |= remove_dead_local_stores(exprs, &mut body, dead_locals);
                removed |= remove_dead_local_stores(exprs, &mut continuing, dead_locals);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    *block = out;
    removed
}

// ---------------------------------------------------------------------------
// Pass 2: Exact bit-preserving algebraic, vector, bitcast, and literal folding
// ---------------------------------------------------------------------------

#[inline]
fn eval_const_bool(module: &Module, func: &Function, h: Handle<Expression>) -> Option<bool> {
    match func.expressions[h] {
        Expression::Literal(Literal::Bool(b)) => Some(b),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::BOOL) => {
            Some(false)
        }
        _ => None,
    }
}

#[inline]
fn eval_const_u32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<u32> {
    match func.expressions[h] {
        Expression::Literal(Literal::U32(v)) => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::U32) => {
            Some(0)
        }
        _ => None,
    }
}

#[inline]
fn eval_const_i32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<i32> {
    match func.expressions[h] {
        Expression::Literal(Literal::I32(v)) => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::I32) => {
            Some(0)
        }
        _ => None,
    }
}

#[inline]
fn eval_const_finite_f32(module: &Module, func: &Function, h: Handle<Expression>) -> Option<f32> {
    match func.expressions[h] {
        Expression::Literal(Literal::F32(v)) if v.is_finite() => Some(v),
        Expression::ZeroValue(ty) if module.types[ty].inner == TypeInner::Scalar(Scalar::F32) => {
            Some(0.0)
        }
        _ => None,
    }
}

fn append_lit_with_shape(
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    repl: &mut Vec<Option<Handle<Expression>>>,
    expr: Expression,
    shape: ScalarShape,
) -> Handle<Expression> {
    let h = func.expressions.append(expr, Span::UNDEFINED);
    debug_assert_eq!(h.index(), shapes.len());
    shapes.push(shape);
    repl.push(None);
    h
}

fn run_algebra(module: &Module, func: &mut Function, shapes: &mut Vec<ScalarShape>) -> bool {
    let mut any_changed = false;

    for iter in 0..2 {
        let orig_handles: Vec<Handle<Expression>> =
            func.expressions.iter().map(|(h, _)| h).collect();
        let mut repl: Vec<Option<Handle<Expression>>> = vec![None; orig_handles.len()];
        let mut any_repl = false;
        let mut in_place_changed = false;

        for h in orig_handles {
            match func.expressions[h] {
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

                // 1. Round-trip and identity bitcast elimination.
                Expression::Bitcast {
                    expr: inner,
                    ty: dst_ty,
                } => {
                    let inner = resolve_repl_vec(&repl, inner);
                    if let Some(d_shape) = type_scalar_shape(module, dst_ty) {
                        if shape_of(shapes, inner) == Some(d_shape) {
                            repl[h.index()] = Some(inner);
                            any_repl = true;
                        } else if let Expression::Bitcast { expr: orig, .. } =
                            func.expressions[inner]
                        {
                            let orig = resolve_repl_vec(&repl, orig);
                            if shape_of(shapes, orig) == Some(d_shape) {
                                repl[h.index()] = Some(orig);
                                any_repl = true;
                            }
                        }
                    }
                }

                // 2. Vector/struct projection folding: Compose/Splat/ZeroValue -> element.
                Expression::AccessIndex { base, index } => {
                    let base = resolve_repl_vec(&repl, base);
                    match &func.expressions[base] {
                        Expression::Compose { components, .. } => {
                            if let Some(&elem) = components.get(index as usize) {
                                repl[h.index()] = Some(resolve_repl_vec(&repl, elem));
                                any_repl = true;
                            }
                        }
                        Expression::Splat { value, .. } => {
                            repl[h.index()] = Some(resolve_repl_vec(&repl, *value));
                            any_repl = true;
                        }
                        Expression::ZeroValue(ty) => {
                            if let TypeInner::Vector { scalar, .. } = module.types[*ty].inner {
                                if let Some(zero_expr) = make_zero_scalar_expr(module, scalar) {
                                    let zh = append_lit_with_shape(
                                        func,
                                        shapes,
                                        &mut repl,
                                        zero_expr,
                                        Some((None, scalar)),
                                    );
                                    repl[h.index()] = Some(zh);
                                    any_repl = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Uniform vector Compose([x, x, ...]) -> Splat { size, value: x }.
                Expression::Compose { ty, .. } => {
                    if let TypeInner::Vector { size, .. } = module.types[ty].inner {
                        let expected = match size {
                            VectorSize::Bi => 2,
                            VectorSize::Tri => 3,
                            VectorSize::Quad => 4,
                        };
                        let splat_val = if let Expression::Compose { ref components, .. } =
                            func.expressions[h]
                        {
                            if components.len() == expected {
                                let first = resolve_repl_vec(&repl, components[0]);
                                if components[1..]
                                    .iter()
                                    .all(|&c| resolve_repl_vec(&repl, c) == first)
                                    && matches!(shape_of(shapes, first), Some((None, _)))
                                {
                                    Some(first)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(val) = splat_val {
                            func.expressions[h] = Expression::Splat { size, value: val };
                            in_place_changed = true;
                        }
                    }
                }

                // 4. Unary folding.
                Expression::Unary { op, expr: inner } => {
                    let inner = resolve_repl_vec(&repl, inner);
                    match op {
                        UnaryOperator::LogicalNot => {
                            if let Some(b) = eval_const_bool(module, func, inner) {
                                let lh = append_lit_with_shape(
                                    func,
                                    shapes,
                                    &mut repl,
                                    Expression::Literal(Literal::Bool(!b)),
                                    Some((None, Scalar::BOOL)),
                                );
                                repl[h.index()] = Some(lh);
                                any_repl = true;
                            } else if let Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: orig,
                            } = func.expressions[inner]
                            {
                                repl[h.index()] = Some(resolve_repl_vec(&repl, orig));
                                any_repl = true;
                            }
                        }
                        UnaryOperator::Negate => {
                            if let Some(v) = eval_const_finite_f32(module, func, inner) {
                                let neg = -v;
                                if neg.is_finite() {
                                    let lh = append_lit_with_shape(
                                        func,
                                        shapes,
                                        &mut repl,
                                        Expression::Literal(Literal::F32(neg)),
                                        Some((None, Scalar::F32)),
                                    );
                                    repl[h.index()] = Some(lh);
                                    any_repl = true;
                                }
                            }
                        }
                        UnaryOperator::BitwiseNot => {
                            if let Some(v) = eval_const_u32(module, func, inner) {
                                let lh = append_lit_with_shape(
                                    func,
                                    shapes,
                                    &mut repl,
                                    Expression::Literal(Literal::U32(!v)),
                                    Some((None, Scalar::U32)),
                                );
                                repl[h.index()] = Some(lh);
                                any_repl = true;
                            }
                        }
                    }
                }

                // 5. Select simplification.
                Expression::Select {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = resolve_repl_vec(&repl, condition);
                    let acc = resolve_repl_vec(&repl, accept);
                    let rej = resolve_repl_vec(&repl, reject);
                    if acc == rej {
                        repl[h.index()] = Some(acc);
                        any_repl = true;
                    } else if let Some(b) = eval_const_bool(module, func, cond) {
                        repl[h.index()] = Some(if b { acc } else { rej });
                        any_repl = true;
                    } else if shape_of(shapes, cond) == Some((None, Scalar::BOOL)) {
                        if let (Some(a), Some(r)) = (
                            eval_const_bool(module, func, acc),
                            eval_const_bool(module, func, rej),
                        ) {
                            if a && !r {
                                repl[h.index()] = Some(cond);
                                any_repl = true;
                            } else if !a && r {
                                func.expressions[h] = Expression::Unary {
                                    op: UnaryOperator::LogicalNot,
                                    expr: cond,
                                };
                                in_place_changed = true;
                            }
                        }
                    }
                }

                // 6. Finite F32 unary Math folding (collapses constant-exponent `pow` guards).
                Expression::Math {
                    fun,
                    arg,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                } => {
                    let arg = resolve_repl_vec(&repl, arg);
                    if let Some(v) = eval_const_finite_f32(module, func, arg) {
                        let folded = match fun {
                            MathFunction::Abs => Some(v.abs()),
                            MathFunction::Floor => Some(v.floor()),
                            MathFunction::Ceil => Some(v.ceil()),
                            MathFunction::Trunc => Some(v.trunc()),
                            MathFunction::Fract => Some(v - v.floor()),
                            _ => None,
                        };
                        if let Some(res) = folded.filter(|x| x.is_finite()) {
                            let lh = append_lit_with_shape(
                                func,
                                shapes,
                                &mut repl,
                                Expression::Literal(Literal::F32(res)),
                                Some((None, Scalar::F32)),
                            );
                            repl[h.index()] = Some(lh);
                            any_repl = true;
                        }
                    }
                }

                // 7. Binary algebraic identities and exact literal folding.
                Expression::Binary { op, left, right } => {
                    let l = resolve_repl_vec(&repl, left);
                    let r = resolve_repl_vec(&repl, right);
                    if let Some(target) = simplify_binary(module, func, shapes, &mut repl, op, l, r)
                    {
                        repl[h.index()] = Some(target);
                        any_repl = true;
                    } else if matches!(op, BinaryOperator::NotEqual | BinaryOperator::Equal)
                        && shape_of(shapes, l) == Some((None, Scalar::BOOL))
                        && shape_of(shapes, r) == Some((None, Scalar::BOOL))
                    {
                        let invert_const = op == BinaryOperator::NotEqual;
                        if eval_const_bool(module, func, l) == Some(invert_const) {
                            func.expressions[h] = Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: r,
                            };
                            in_place_changed = true;
                        } else if eval_const_bool(module, func, r) == Some(invert_const) {
                            func.expressions[h] = Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: l,
                            };
                            in_place_changed = true;
                        }
                    }
                }

                _ => {}
            }
        }

        if !any_repl && !in_place_changed {
            break;
        }
        any_changed = true;
        if any_repl {
            apply_repl_and_trim_emits(func, &repl);
        }
        if iter == 0 && !in_place_changed {
            break;
        }
    }
    any_changed
}

fn simplify_binary(
    module: &Module,
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    repl: &mut Vec<Option<Handle<Expression>>>,
    op: BinaryOperator,
    l: Handle<Expression>,
    r: Handle<Expression>,
) -> Option<Handle<Expression>> {
    let ls = shape_of(shapes, l)?;
    let rs = shape_of(shapes, r)?;
    if ls != rs || ls.0.is_some() {
        return None;
    }

    match ls.1 {
        Scalar::U32 => {
            let l_u32 = eval_const_u32(module, func, l);
            let r_u32 = eval_const_u32(module, func, r);
            if let (Some(a), Some(b)) = (l_u32, r_u32) {
                let (e, s) = match op {
                    BinaryOperator::Add => (
                        Expression::Literal(Literal::U32(a.wrapping_add(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Subtract => (
                        Expression::Literal(Literal::U32(a.wrapping_sub(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Multiply => (
                        Expression::Literal(Literal::U32(a.wrapping_mul(b))),
                        Scalar::U32,
                    ),
                    BinaryOperator::And => (Expression::Literal(Literal::U32(a & b)), Scalar::U32),
                    BinaryOperator::InclusiveOr => {
                        (Expression::Literal(Literal::U32(a | b)), Scalar::U32)
                    }
                    BinaryOperator::ExclusiveOr => {
                        (Expression::Literal(Literal::U32(a ^ b)), Scalar::U32)
                    }
                    BinaryOperator::ShiftLeft => (
                        Expression::Literal(Literal::U32(a.wrapping_shl(b & 31))),
                        Scalar::U32,
                    ),
                    BinaryOperator::ShiftRight => (
                        Expression::Literal(Literal::U32(a.wrapping_shr(b & 31))),
                        Scalar::U32,
                    ),
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            match (op, l_u32, r_u32) {
                (BinaryOperator::Add, Some(0), _)
                | (BinaryOperator::InclusiveOr, Some(0), _)
                | (BinaryOperator::ExclusiveOr, Some(0), _)
                | (BinaryOperator::Multiply, Some(1), _)
                | (BinaryOperator::And, Some(u32::MAX), _) => return Some(r),
                (BinaryOperator::Add, _, Some(0))
                | (BinaryOperator::Subtract, _, Some(0))
                | (BinaryOperator::InclusiveOr, _, Some(0))
                | (BinaryOperator::ExclusiveOr, _, Some(0))
                | (BinaryOperator::Multiply, _, Some(1))
                | (BinaryOperator::And, _, Some(u32::MAX))
                | (BinaryOperator::ShiftLeft, _, Some(0))
                | (BinaryOperator::ShiftRight, _, Some(0)) => return Some(l),
                (BinaryOperator::Multiply, Some(0), _)
                | (BinaryOperator::Multiply, _, Some(0))
                | (BinaryOperator::And, Some(0), _)
                | (BinaryOperator::And, _, Some(0)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::U32(0)),
                        Some((None, Scalar::U32)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And | BinaryOperator::InclusiveOr => return Some(l),
                    BinaryOperator::ExclusiveOr | BinaryOperator::Subtract => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::U32(0)),
                            Some((None, Scalar::U32)),
                        ));
                    }
                    _ => {}
                }
            }
            None
        }
        Scalar::I32 => {
            let l_i32 = eval_const_i32(module, func, l);
            let r_i32 = eval_const_i32(module, func, r);
            if let (Some(a), Some(b)) = (l_i32, r_i32) {
                let (e, s) = match op {
                    BinaryOperator::Add => (
                        Expression::Literal(Literal::I32(a.wrapping_add(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Subtract => (
                        Expression::Literal(Literal::I32(a.wrapping_sub(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Multiply => (
                        Expression::Literal(Literal::I32(a.wrapping_mul(b))),
                        Scalar::I32,
                    ),
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            match (op, l_i32, r_i32) {
                (BinaryOperator::Add, Some(0), _) | (BinaryOperator::Multiply, Some(1), _) => {
                    return Some(r);
                }
                (BinaryOperator::Add, _, Some(0))
                | (BinaryOperator::Subtract, _, Some(0))
                | (BinaryOperator::Multiply, _, Some(1)) => return Some(l),
                (BinaryOperator::Multiply, Some(0), _) | (BinaryOperator::Multiply, _, Some(0)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::I32(0)),
                        Some((None, Scalar::I32)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And | BinaryOperator::InclusiveOr => return Some(l),
                    BinaryOperator::ExclusiveOr | BinaryOperator::Subtract => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::I32(0)),
                            Some((None, Scalar::I32)),
                        ));
                    }
                    _ => {}
                }
            }
            None
        }
        Scalar::BOOL => {
            let l_bool = eval_const_bool(module, func, l);
            let r_bool = eval_const_bool(module, func, r);
            if let (Some(a), Some(b)) = (l_bool, r_bool) {
                let v = match op {
                    BinaryOperator::LogicalAnd | BinaryOperator::And => a && b,
                    BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr => a || b,
                    BinaryOperator::Equal => a == b,
                    BinaryOperator::NotEqual => a != b,
                    _ => return None,
                };
                return Some(append_lit_with_shape(
                    func,
                    shapes,
                    repl,
                    Expression::Literal(Literal::Bool(v)),
                    Some((None, Scalar::BOOL)),
                ));
            }
            match (op, l_bool, r_bool) {
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(false), _)
                | (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(false)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::Bool(false)),
                        Some((None, Scalar::BOOL)),
                    ));
                }
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(false), _)
                | (BinaryOperator::NotEqual, Some(false), _)
                | (BinaryOperator::Equal, Some(true), _) => {
                    return Some(r);
                }
                (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(true))
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(false))
                | (BinaryOperator::NotEqual, _, Some(false))
                | (BinaryOperator::Equal, _, Some(true)) => {
                    return Some(l);
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(true)) => {
                    return Some(append_lit_with_shape(
                        func,
                        shapes,
                        repl,
                        Expression::Literal(Literal::Bool(true)),
                        Some((None, Scalar::BOOL)),
                    ));
                }
                _ => {}
            }
            if l == r {
                match op {
                    BinaryOperator::Equal => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(true)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::NotEqual => {
                        return Some(append_lit_with_shape(
                            func,
                            shapes,
                            repl,
                            Expression::Literal(Literal::Bool(false)),
                            Some((None, Scalar::BOOL)),
                        ));
                    }
                    BinaryOperator::And
                    | BinaryOperator::InclusiveOr
                    | BinaryOperator::LogicalAnd
                    | BinaryOperator::LogicalOr => return Some(l),
                    _ => {}
                }
            }
            None
        }
        Scalar::F32 => {
            if let (Some(a), Some(b)) = (
                eval_const_finite_f32(module, func, l),
                eval_const_finite_f32(module, func, r),
            ) {
                let (e, s) = match op {
                    BinaryOperator::Equal => {
                        (Expression::Literal(Literal::Bool(a == b)), Scalar::BOOL)
                    }
                    BinaryOperator::NotEqual => {
                        (Expression::Literal(Literal::Bool(a != b)), Scalar::BOOL)
                    }
                    BinaryOperator::Less => {
                        (Expression::Literal(Literal::Bool(a < b)), Scalar::BOOL)
                    }
                    BinaryOperator::LessEqual => {
                        (Expression::Literal(Literal::Bool(a <= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Greater => {
                        (Expression::Literal(Literal::Bool(a > b)), Scalar::BOOL)
                    }
                    BinaryOperator::GreaterEqual => {
                        (Expression::Literal(Literal::Bool(a >= b)), Scalar::BOOL)
                    }
                    BinaryOperator::Add if (a + b).is_finite() => {
                        (Expression::Literal(Literal::F32(a + b)), Scalar::F32)
                    }
                    BinaryOperator::Subtract if (a - b).is_finite() => {
                        (Expression::Literal(Literal::F32(a - b)), Scalar::F32)
                    }
                    BinaryOperator::Multiply if (a * b).is_finite() => {
                        (Expression::Literal(Literal::F32(a * b)), Scalar::F32)
                    }
                    _ => return None,
                };
                return Some(append_lit_with_shape(func, shapes, repl, e, Some((None, s))));
            }
            None
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Pass 3: Branch-edge condition propagation & CFG cleanup
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn record_bool_fact(
    module: &Module,
    func: &Function,
    shapes: &[ScalarShape],
    expr: Handle<Expression>,
    val: bool,
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    depth: u32,
) {
    if depth > 8 || facts.get(&expr) == Some(&val) {
        return;
    }
    let prev = facts.insert(expr, val);
    trail.push((expr, prev));
    match func.expressions[expr] {
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: inner,
        } => {
            record_bool_fact(module, func, shapes, inner, !val, facts, trail, depth + 1);
        }
        Expression::Binary { op, left, right } => {
            let bool_pair = shape_of(shapes, left) == Some((None, Scalar::BOOL))
                && shape_of(shapes, right) == Some((None, Scalar::BOOL));
            if bool_pair {
                match (op, val) {
                    (BinaryOperator::LogicalAnd | BinaryOperator::And, true) => {
                        record_bool_fact(module, func, shapes, left, true, facts, trail, depth + 1);
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            right,
                            true,
                            facts,
                            trail,
                            depth + 1,
                        );
                    }
                    (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, false) => {
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            left,
                            false,
                            facts,
                            trail,
                            depth + 1,
                        );
                        record_bool_fact(
                            module,
                            func,
                            shapes,
                            right,
                            false,
                            facts,
                            trail,
                            depth + 1,
                        );
                    }
                    _ => {}
                }
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            if shape_of(shapes, condition) == Some((None, Scalar::BOOL)) {
                if val && eval_const_bool(module, func, reject) == Some(false) {
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        condition,
                        true,
                        facts,
                        trail,
                        depth + 1,
                    );
                    record_bool_fact(module, func, shapes, accept, true, facts, trail, depth + 1);
                } else if !val && eval_const_bool(module, func, accept) == Some(true) {
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        condition,
                        false,
                        facts,
                        trail,
                        depth + 1,
                    );
                    record_bool_fact(
                        module,
                        func,
                        shapes,
                        reject,
                        false,
                        facts,
                        trail,
                        depth + 1,
                    );
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn rewind_facts(
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    mark: usize,
) {
    while trail.len() > mark {
        let (k, prev) = trail.pop().unwrap();
        match prev {
            Some(v) => {
                facts.insert(k, v);
            }
            None => {
                facts.remove(&k);
            }
        }
    }
}

fn eval_bool_with_facts(
    module: &Module,
    func: &Function,
    shapes: &[ScalarShape],
    h: Handle<Expression>,
    facts: &HashMap<Handle<Expression>, bool>,
    depth: u32,
) -> Option<bool> {
    if depth > 8 {
        return None;
    }
    if let Some(&b) = facts.get(&h) {
        return Some(b);
    }
    if let Some(b) = eval_const_bool(module, func, h) {
        return Some(b);
    }
    match func.expressions[h] {
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr,
        } => eval_bool_with_facts(module, func, shapes, expr, facts, depth + 1).map(|b| !b),
        Expression::Binary { op, left, right } => {
            if shape_of(shapes, left) != Some((None, Scalar::BOOL))
                || shape_of(shapes, right) != Some((None, Scalar::BOOL))
            {
                return None;
            }
            let lb = eval_bool_with_facts(module, func, shapes, left, facts, depth + 1);
            let rb = eval_bool_with_facts(module, func, shapes, right, facts, depth + 1);
            match (op, lb, rb) {
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(false), _)
                | (BinaryOperator::LogicalAnd | BinaryOperator::And, _, Some(false)) => Some(false),
                (BinaryOperator::LogicalAnd | BinaryOperator::And, Some(true), Some(true)) => {
                    Some(true)
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(true), _)
                | (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, _, Some(true)) => {
                    Some(true)
                }
                (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, Some(false), Some(false)) => {
                    Some(false)
                }
                _ => None,
            }
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            if shape_of(shapes, condition) != Some((None, Scalar::BOOL)) {
                return None;
            }
            let cb = eval_bool_with_facts(module, func, shapes, condition, facts, depth + 1)?;
            eval_bool_with_facts(
                module,
                func,
                shapes,
                if cb { accept } else { reject },
                facts,
                depth + 1,
            )
        }
        _ => None,
    }
}

fn run_cfg(module: &Module, func: &mut Function, shapes: &mut Vec<ScalarShape>) -> bool {
    let mut body = std::mem::take(&mut func.body);
    let mut facts: HashMap<Handle<Expression>, bool> = HashMap::new();
    let mut trail: Vec<(Handle<Expression>, Option<bool>)> = Vec::new();
    let changed = cfg_simplify_block(module, func, shapes, &mut body, &mut facts, &mut trail, 0);
    func.body = body;
    changed
}

fn cfg_simplify_block(
    module: &Module,
    func: &mut Function,
    shapes: &mut Vec<ScalarShape>,
    block: &mut Block,
    facts: &mut HashMap<Handle<Expression>, bool>,
    trail: &mut Vec<(Handle<Expression>, Option<bool>)>,
    depth: u32,
) -> bool {
    if depth > MAX_OPT_DEPTH {
        return false;
    }
    let old = std::mem::take(block);
    let mut out = Block::new();
    let mut terminated = false;
    let mut changed = false;

    for (stmt, span) in old.span_into_iter() {
        if terminated {
            changed = true;
            break;
        }
        match stmt {
            Statement::Block(mut b) => {
                let _ = cfg_simplify_block(module, func, shapes, &mut b, facts, trail, depth + 1);
                if !b.is_empty() {
                    out.extend_block(b);
                }
                changed = true;
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                if let Some(known) = eval_bool_with_facts(module, func, shapes, condition, facts, 0)
                {
                    changed = true;
                    let mut chosen = if known { accept } else { reject };
                    cfg_simplify_block(module, func, shapes, &mut chosen, facts, trail, depth + 1);
                    for (s, sp) in chosen.span_into_iter() {
                        let is_term = matches!(
                            s,
                            Statement::Break
                                | Statement::Continue
                                | Statement::Return { .. }
                                | Statement::Kill
                        );
                        out.push(s, sp);
                        if is_term {
                            terminated = true;
                            break;
                        }
                    }
                    continue;
                }

                let mark = trail.len();
                record_bool_fact(module, func, shapes, condition, true, facts, trail, 0);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut accept,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);

                record_bool_fact(module, func, shapes, condition, false, facts, trail, 0);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut reject,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);

                if accept.is_empty() && reject.is_empty() {
                    changed = true;
                    continue;
                }
                if accept.is_empty() && !reject.is_empty() {
                    changed = true;
                    let inv_cond = match func.expressions[condition] {
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: inner,
                        } => inner,
                        _ => {
                            let start = func.expressions.len();
                            let nh = func.expressions.append(
                                Expression::Unary {
                                    op: UnaryOperator::LogicalNot,
                                    expr: condition,
                                },
                                span,
                            );
                            shapes.push(Some((None, Scalar::BOOL)));
                            out.push(Statement::Emit(func.expressions.range_from(start)), span);
                            nh
                        }
                    };
                    out.push(
                        Statement::If {
                            condition: inv_cond,
                            accept: reject,
                            reject: Block::new(),
                        },
                        span,
                    );
                    continue;
                }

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
                selector,
                mut cases,
            } => {
                let mut new_cases: Vec<SwitchCase> = Vec::with_capacity(cases.len());
                for mut c in cases.drain(..) {
                    let mark = trail.len();
                    changed |= cfg_simplify_block(
                        module,
                        func,
                        shapes,
                        &mut c.body,
                        facts,
                        trail,
                        depth + 1,
                    );
                    rewind_facts(facts, trail, mark);
                    new_cases.push(c);
                }
                out.push(
                    Statement::Switch {
                        selector,
                        cases: new_cases,
                    },
                    span,
                );
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                let mark = trail.len();
                changed |=
                    cfg_simplify_block(module, func, shapes, &mut body, facts, trail, depth + 1);
                rewind_facts(facts, trail, mark);
                changed |= cfg_simplify_block(
                    module,
                    func,
                    shapes,
                    &mut continuing,
                    facts,
                    trail,
                    depth + 1,
                );
                rewind_facts(facts, trail, mark);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => {
                let is_term = matches!(
                    other,
                    Statement::Break
                        | Statement::Continue
                        | Statement::Return { .. }
                        | Statement::Kill
                );
                out.push(other, span);
                if is_term {
                    terminated = true;
                }
            }
        }
    }
    *block = out;
    changed
}

// ---------------------------------------------------------------------------
// Pass 4: Reachable pure expression DCE & order-preserving arena compaction
// ---------------------------------------------------------------------------

fn is_side_effect_or_nonlocal_load(exprs: &Arena<Expression>, expr: &Expression) -> bool {
    match expr {
        Expression::Derivative { .. }
        | Expression::ImageSample { .. }
        | Expression::ImageLoad { .. }
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::HitObjectQuery { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::CooperativeMultiplyAdd { .. } => true,
        Expression::Load { pointer } => {
            !matches!(exprs[*pointer], Expression::LocalVariable(_))
        }
        _ => false,
    }
}

fn collect_root_live_exprs(
    exprs: &Arena<Expression>,
    block: &Block,
    roots: &mut Vec<Handle<Expression>>,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if is_side_effect_or_nonlocal_load(exprs, &exprs[h]) {
                        roots.push(h);
                    }
                }
            }
            Statement::Block(b) => collect_root_live_exprs(exprs, b, roots),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                roots.push(*condition);
                collect_root_live_exprs(exprs, accept, roots);
                collect_root_live_exprs(exprs, reject, roots);
            }
            Statement::Switch { selector, cases } => {
                roots.push(*selector);
                for c in cases {
                    collect_root_live_exprs(exprs, &c.body, roots);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                collect_root_live_exprs(exprs, body, roots);
                collect_root_live_exprs(exprs, continuing, roots);
                if let Some(b) = break_if {
                    roots.push(*b);
                }
            }
            other => {
                visit_stmt_direct_handles(other, &mut |h| roots.push(h));
            }
        }
    }
}

fn toposort_and_compact_expressions(func: &mut Function, prune_dead: bool) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let keep: Vec<bool> = if prune_dead {
        let mut worklist = Vec::new();
        collect_root_live_exprs(&func.expressions, &func.body, &mut worklist);

        let mut live = vec![false; n];
        while let Some(h) = worklist.pop() {
            let idx = h.index();
            if idx >= n || live[idx] {
                continue;
            }
            live[idx] = true;
            visit_expr_handles(&func.expressions[h], &mut |op| {
                if op.index() < n && !live[op.index()] {
                    worklist.push(op);
                }
            });
        }
        live
    } else {
        vec![true; n]
    };

    let mut is_ordered = true;
    let mut only_pre_emit_unordered = true;
    let mut kept_count = 0usize;
    for (h, expr) in func.expressions.iter() {
        if !keep[h.index()] {
            continue;
        }
        kept_count += 1;
        visit_expr_handles(expr, &mut |op| {
            if op.index() >= h.index() {
                is_ordered = false;
                if !is_pre_emit_expr(&func.expressions[op]) {
                    only_pre_emit_unordered = false;
                }
            }
        });
    }

    if is_ordered && kept_count == n {
        return;
    }

    let old_exprs = std::mem::take(&mut func.expressions);
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut remap: Vec<Option<Handle<Expression>>> = vec![None; n];

    if is_ordered {
        // Order-preserving compaction: keeps every `_eN` handle index <= its original index.
        for (old_h, expr) in old_exprs.iter() {
            if keep[old_h.index()] {
                let new_h = new_exprs.append(expr.clone(), old_exprs.get_span(old_h));
                remap[old_h.index()] = Some(new_h);
            }
        }
    } else if only_pre_emit_unordered {
        // Order-preserving compaction for emitted expressions: lazily place out-of-order
        // pre-emit operands immediately before their first consumer, preserving exact
        // instruction schedule and Emit ordering.
        for (old_h, expr) in old_exprs.iter() {
            let idx = old_h.index();
            if !keep[idx] || remap[idx].is_some() {
                continue;
            }
            visit_expr_handles(expr, &mut |op| {
                let oidx = op.index();
                if oidx < n && keep[oidx] && remap[oidx].is_none() && is_pre_emit_expr(&old_exprs[op])
                {
                    let nh = new_exprs.append(old_exprs[op].clone(), old_exprs.get_span(op));
                    remap[oidx] = Some(nh);
                }
            });
            let new_h = new_exprs.append(expr.clone(), old_exprs.get_span(old_h));
            remap[idx] = Some(new_h);
        }
    } else {
        // General topological DFS post-order seeded by lexical Emit order.
        let mut state: Vec<u8> = vec![0; n];
        let mut lexical_order: Vec<Handle<Expression>> = Vec::with_capacity(n);
        collect_lexical_emit_order(&func.body, &mut lexical_order);
        for (old_h, _) in old_exprs.iter() {
            lexical_order.push(old_h);
        }

        let mut stack: Vec<(Handle<Expression>, bool)> = Vec::new();
        for root in lexical_order {
            let ridx = root.index();
            if ridx >= n || !keep[ridx] || state[ridx] != 0 {
                continue;
            }
            stack.push((root, false));
            while let Some((h, expanded)) = stack.pop() {
                let idx = h.index();
                if idx >= n || !keep[idx] {
                    continue;
                }
                if expanded {
                    if state[idx] != 2 {
                        let new_h = new_exprs.append(old_exprs[h].clone(), old_exprs.get_span(h));
                        remap[idx] = Some(new_h);
                        state[idx] = 2;
                    }
                    continue;
                }
                if state[idx] != 0 {
                    continue;
                }
                state[idx] = 1;
                stack.push((h, true));
                let mut deps = Vec::new();
                visit_expr_handles(&old_exprs[h], &mut |op| deps.push(op));
                for dep in deps.into_iter().rev() {
                    let didx = dep.index();
                    if didx < n && keep[didx] && state[didx] == 0 {
                        stack.push((dep, false));
                    }
                }
            }
        }
    }

    for (_, expr) in new_exprs.iter_mut() {
        map_expr_handles(expr, &mut |h| {
            if let Some(nh) = remap.get(h.index()).copied().flatten() {
                *h = nh;
            }
        });
    }

    let mut body = std::mem::take(&mut func.body);
    remap_block_after_compact(&mut body, &new_exprs, &remap);

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = remap.get(old_h.index()).copied().flatten() {
            func.named_expressions.insert(new_h, name);
        }
    }

    func.expressions = new_exprs;
    func.body = body;
}

fn collect_lexical_emit_order(block: &Block, out: &mut Vec<Handle<Expression>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    out.push(h);
                }
            }
            Statement::Block(b) => collect_lexical_emit_order(b, out),
            Statement::If { accept, reject, .. } => {
                collect_lexical_emit_order(accept, out);
                collect_lexical_emit_order(reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_lexical_emit_order(&c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_lexical_emit_order(body, out);
                collect_lexical_emit_order(continuing, out);
            }
            _ => {}
        }
    }
}

fn remap_block_after_compact(
    block: &mut Block,
    new_exprs: &Arena<Expression>,
    remap: &[Option<Handle<Expression>>],
) {
    let old = std::mem::take(block);
    let mut out = Block::new();
    for (mut stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut cur_start: Option<Handle<Expression>> = None;
                let mut cur_end: Option<Handle<Expression>> = None;
                for old_h in range {
                    let Some(nh) = remap.get(old_h.index()).copied().flatten() else {
                        continue;
                    };
                    if is_non_emitted_expr(&new_exprs[nh]) {
                        continue;
                    }
                    match (cur_start, cur_end) {
                        (Some(s), Some(e)) if nh.index() == e.index() + 1 => {
                            cur_start = Some(s);
                            cur_end = Some(nh);
                        }
                        (Some(s), Some(e)) => {
                            out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                            cur_start = Some(nh);
                            cur_end = Some(nh);
                        }
                        _ => {
                            cur_start = Some(nh);
                            cur_end = Some(nh);
                        }
                    }
                }
                if let (Some(s), Some(e)) = (cur_start, cur_end) {
                    out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
                }
            }
            Statement::Block(mut b) => {
                remap_block_after_compact(&mut b, new_exprs, remap);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                mut condition,
                mut accept,
                mut reject,
            } => {
                if let Some(nh) = remap.get(condition.index()).copied().flatten() {
                    condition = nh;
                }
                remap_block_after_compact(&mut accept, new_exprs, remap);
                remap_block_after_compact(&mut reject, new_exprs, remap);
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
                if let Some(nh) = remap.get(selector.index()).copied().flatten() {
                    selector = nh;
                }
                for c in &mut cases {
                    remap_block_after_compact(&mut c.body, new_exprs, remap);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                mut break_if,
            } => {
                remap_block_after_compact(&mut body, new_exprs, remap);
                remap_block_after_compact(&mut continuing, new_exprs, remap);
                if let Some(ref mut b) = break_if {
                    if let Some(nh) = remap.get(b.index()).copied().flatten() {
                        *b = nh;
                    }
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
                    if let Some(nh) = remap.get(h.index()).copied().flatten() {
                        *h = nh;
                    }
                });
                out.push(stmt, span);
            }
        }
    }
    *block = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::{
        valid::{Capabilities, ValidationFlags, Validator},
        AddressSpace, EntryPoint, GlobalVariable, LocalVariable, ResourceBinding, ShaderStage,
        StorageAccess,
    };

    fn make_storage_u32_module() -> (Module, Handle<GlobalVariable>, Handle<Type>, Handle<Type>) {
        let mut module = Module::default();
        let ty_u32 = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::U32),
            },
            Span::UNDEFINED,
        );
        let ty_i32 = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::I32),
            },
            Span::UNDEFINED,
        );
        let ty_arr = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: ty_u32,
                    size: naga::ArraySize::Dynamic,
                    stride: 4,
                },
            },
            Span::UNDEFINED,
        );
        let gv = module.global_variables.append(
            GlobalVariable {
                name: Some("buf".to_string()),
                space: AddressSpace::Storage {
                    access: StorageAccess::LOAD | StorageAccess::STORE,
                },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: 0,
                }),
                ty: ty_arr,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        (module, gv, ty_u32, ty_i32)
    }

    fn validate_and_emit_wgsl(mut module: Module, func: Function, passes: OptPasses) -> String {
        let mut f = func;
        optimize_function(&module, &mut f, passes);
        module.entry_points.push(EntryPoint {
            name: "main".to_string(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: f,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("optimized Naga module must validate cleanly");
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emit")
    }

    #[test]
    fn opt_passes_spec_parsing_handles_presets_subsets_and_errors() {
        assert_eq!(OptPasses::from_spec("none").unwrap(), OptPasses::none());
        assert_eq!(OptPasses::from_spec("off").unwrap(), OptPasses::none());
        assert_eq!(OptPasses::from_spec("0").unwrap(), OptPasses::none());
        assert_eq!(OptPasses::from_spec("all").unwrap(), OptPasses::all());
        assert_eq!(
            OptPasses::from_spec("default").unwrap(),
            OptPasses::default_enabled()
        );
        let sub = OptPasses::from_spec("algebra, local_fwd, dce").unwrap();
        assert!(!sub.cfg && sub.algebra && sub.local_fwd && sub.dce);
        assert!(OptPasses::from_spec("unknown_pass").is_err());
    }

    #[test]
    fn algebra_eliminates_roundtrip_bitcast_and_identity_arith() {
        let (module, gv, ty_u32, ty_i32) = make_storage_u32_module();
        let mut f = Function::default();
        let mut body = Block::new();

        let gv_e = f
            .expressions
            .append(Expression::GlobalVariable(gv), Span::UNDEFINED);
        let z = f
            .expressions
            .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let one = f
            .expressions
            .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let s0 = f.expressions.len();
        let ptr0 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let loaded = f
            .expressions
            .append(Expression::Load { pointer: ptr0 }, Span::UNDEFINED);
        let bc_i = f.expressions.append(
            Expression::Bitcast {
                expr: loaded,
                ty: ty_i32,
            },
            Span::UNDEFINED,
        );
        let bc_u = f.expressions.append(
            Expression::Bitcast {
                expr: bc_i,
                ty: ty_u32,
            },
            Span::UNDEFINED,
        );
        let add0 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: bc_u,
                right: z,
            },
            Span::UNDEFINED,
        );
        let mul1 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left: add0,
                right: one,
            },
            Span::UNDEFINED,
        );
        let ptr1 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 1,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Emit(f.expressions.range_from(s0)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: ptr1,
                value: mul1,
            },
            Span::UNDEFINED,
        );
        body.push(Statement::Return { value: None }, Span::UNDEFINED);
        f.body = body;

        let base = validate_and_emit_wgsl(module.clone(), f.clone(), OptPasses::none());
        let opt = validate_and_emit_wgsl(module, f, OptPasses::all());
        assert!(base.contains("bitcast<u32>(bitcast<i32>("));
        assert!(!opt.contains("bitcast"));
        assert!(!opt.contains("+ 0u"));
        assert!(!opt.contains("* 1u"));
        assert!(opt.len() < base.len());
    }

    #[test]
    fn local_fwd_folds_straight_line_phi_and_preserves_nonfinite_bits_guard() {
        let (module, gv, ty_u32, _) = make_storage_u32_module();
        let mut f = Function::default();
        let mut body = Block::new();

        let lv_phi = f.local_variables.append(
            LocalVariable {
                name: Some("phi_10".to_string()),
                ty: ty_u32,
                init: None,
            },
            Span::UNDEFINED,
        );
        let lv_nf = f.local_variables.append(
            LocalVariable {
                name: Some("_air_nf_bits".to_string()),
                ty: ty_u32,
                init: None,
            },
            Span::UNDEFINED,
        );

        let gv_e = f
            .expressions
            .append(Expression::GlobalVariable(gv), Span::UNDEFINED);
        let phi_ptr = f
            .expressions
            .append(Expression::LocalVariable(lv_phi), Span::UNDEFINED);
        let nf_ptr = f
            .expressions
            .append(Expression::LocalVariable(lv_nf), Span::UNDEFINED);
        let nf_lit = f.expressions.append(
            Expression::Literal(Literal::U32(0xFF80_0000)),
            Span::UNDEFINED,
        );

        let s0 = f.expressions.len();
        let ptr0 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let loaded = f
            .expressions
            .append(Expression::Load { pointer: ptr0 }, Span::UNDEFINED);
        body.push(
            Statement::Emit(f.expressions.range_from(s0)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: phi_ptr,
                value: loaded,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: nf_ptr,
                value: nf_lit,
            },
            Span::UNDEFINED,
        );

        let s1 = f.expressions.len();
        let phi_load = f
            .expressions
            .append(Expression::Load { pointer: phi_ptr }, Span::UNDEFINED);
        let nf_load = f
            .expressions
            .append(Expression::Load { pointer: nf_ptr }, Span::UNDEFINED);
        let ptr1 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 1,
            },
            Span::UNDEFINED,
        );
        let ptr2 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 2,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Emit(f.expressions.range_from(s1)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: ptr1,
                value: phi_load,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: ptr2,
                value: nf_load,
            },
            Span::UNDEFINED,
        );
        body.push(Statement::Return { value: None }, Span::UNDEFINED);
        f.body = body;

        let opt = validate_and_emit_wgsl(module, f, OptPasses::all());
        assert!(
            !opt.contains("phi_10 ="),
            "straight-line phi store should be forwarded and eliminated:\n{opt}"
        );
        assert!(
            opt.contains("_air_nf_bits = 4286578688u;"),
            "_air_nf_bits runtime materialization must be preserved for Dawn/Tint:\n{opt}"
        );
    }

    #[test]
    fn cfg_propagates_branch_edge_bool_and_inverts_empty_then() {
        let (module, gv, _, _) = make_storage_u32_module();
        let mut f = Function::default();
        let mut body = Block::new();

        let gv_e = f
            .expressions
            .append(Expression::GlobalVariable(gv), Span::UNDEFINED);
        let zero = f
            .expressions
            .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let one = f
            .expressions
            .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let two = f
            .expressions
            .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);

        let s0 = f.expressions.len();
        let ptr0 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let v0 = f
            .expressions
            .append(Expression::Load { pointer: ptr0 }, Span::UNDEFINED);
        let cond = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: v0,
                right: zero,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Emit(f.expressions.range_from(s0)),
            Span::UNDEFINED,
        );

        // Nested `if cond` inside `else` of `if cond` must fold to dead!
        let mut inner_then = Block::new();
        inner_then.push(
            Statement::Store {
                pointer: ptr0,
                value: one,
            },
            Span::UNDEFINED,
        );
        let mut inner_else = Block::new();
        inner_else.push(
            Statement::Store {
                pointer: ptr0,
                value: two,
            },
            Span::UNDEFINED,
        );
        let mut outer_else = Block::new();
        outer_else.push(
            Statement::If {
                condition: cond,
                accept: inner_then,
                reject: inner_else,
            },
            Span::UNDEFINED,
        );

        body.push(
            Statement::If {
                condition: cond,
                accept: Block::new(),
                reject: outer_else,
            },
            Span::UNDEFINED,
        );
        body.push(Statement::Return { value: None }, Span::UNDEFINED);
        f.body = body;

        let opt = validate_and_emit_wgsl(module, f, OptPasses::all());
        assert!(
            !opt.contains("1u"),
            "unreachable nested branch under false edge must be pruned:\n{opt}"
        );
        assert!(
            opt.contains("2u"),
            "reachable else-edge store must remain:\n{opt}"
        );
        assert!(
            !opt.contains("} else {"),
            "empty-then if/else should invert cleanly to single if (!cond):\n{opt}"
        );
    }

    #[test]
    fn algebra_folds_bool_equality_against_constants_to_logical_not_or_identity() {
        let (module, gv, _, _) = make_storage_u32_module();
        let mut f = Function::default();
        let mut body = Block::new();
        let gv_e = f
            .expressions
            .append(Expression::GlobalVariable(gv), Span::UNDEFINED);
        let c0 = f
            .expressions
            .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let c1 = f
            .expressions
            .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let c_true = f
            .expressions
            .append(Expression::Literal(Literal::Bool(true)), Span::UNDEFINED);
        let c_false = f
            .expressions
            .append(Expression::Literal(Literal::Bool(false)), Span::UNDEFINED);

        let s0 = f.expressions.len();
        let ptr0 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let ptr1 = f.expressions.append(
            Expression::AccessIndex {
                base: gv_e,
                index: 1,
            },
            Span::UNDEFINED,
        );
        let v0 = f
            .expressions
            .append(Expression::Load { pointer: ptr0 }, Span::UNDEFINED);
        let cond = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: v0,
                right: c0,
            },
            Span::UNDEFINED,
        );
        // `cond != true` -> `!cond`; `(!cond) == false` -> `!!cond` -> `cond`;
        // `(cond != false) == true` -> `cond`.
        let ne_true = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: cond,
                right: c_true,
            },
            Span::UNDEFINED,
        );
        let eq_false = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Equal,
                left: cond,
                right: c_false,
            },
            Span::UNDEFINED,
        );
        let ne_false = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: ne_true,
                right: c_false,
            },
            Span::UNDEFINED,
        );
        let id_chain = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Equal,
                left: ne_false,
                right: c_true,
            },
            Span::UNDEFINED,
        );
        let sel0 = f.expressions.append(
            Expression::Select {
                condition: id_chain,
                accept: c1,
                reject: c0,
            },
            Span::UNDEFINED,
        );
        let sel1 = f.expressions.append(
            Expression::Select {
                condition: eq_false,
                accept: c1,
                reject: c0,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Emit(f.expressions.range_from(s0)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: ptr0,
                value: sel0,
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: ptr1,
                value: sel1,
            },
            Span::UNDEFINED,
        );
        body.push(Statement::Return { value: None }, Span::UNDEFINED);
        f.body = body;

        let opt = validate_and_emit_wgsl(
            module,
            f,
            OptPasses {
                algebra: true,
                ..OptPasses::none()
            },
        );
        assert!(
            !opt.contains("!= true")
                && !opt.contains("== false")
                && !opt.contains("!= false")
                && !opt.contains("== true"),
            "boolean constant equality/inequality must fold cleanly:\n{opt}"
        );
        assert!(
            opt.contains("!("),
            "x != true and x == false must fold to logical not:\n{opt}"
        );
    }
}
