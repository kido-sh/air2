// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Modular, bisectable Naga IR optimization passes for `air2-naga`.
//!
//! Every pass preserves WebGPU/SPIR-V subgroup and control-flow uniformity,
//! memory ordering across barriers and atomics, Dawn/Tint non-finite float rules,
//! and IEEE-754 float/NaN semantics. Individual passes can be toggled via
//! [`OptPasses`] or the `AIR2_OPT_PASSES` environment variable.


mod algebra;
mod cfg;
mod dce;
mod ir_util;
mod local_fwd;
#[cfg(test)]
mod tests;

use naga::{Function, Module, Scalar, VectorSize};

use algebra::run_algebra;
use cfg::run_cfg;
use dce::toposort_and_compact_expressions;
use ir_util::build_shape_table;
pub(crate) use ir_util::{
    map_expr_handles, map_stmt_input_handles, visit_expr_handles, visit_stmt_input_handles,
};
use local_fwd::run_local_fwd;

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

