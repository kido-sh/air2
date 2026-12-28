// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, Module, Scalar, Span, Statement,
    Type, TypeInner,
};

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
