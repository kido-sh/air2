// Copyright (c) 2026 The air2 authors
// SPDX-License-Identifier: Apache-2.0

//! Standalone Naga helper function (`OpFunction` / `OpFunctionCall`) lowering.
//!
//! Lowers repeatedly-called AIR helper functions once into `module.functions` and
//! invokes them via `naga::Statement::Call`, avoiding exponential CFG/code-size
//! blowup in SPIR-V and WGSL backends.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;

use air2_core::air_ir::{AirFunction, AirType, BlockId, TypeId, ValueId};
use air2_core::cfg::CfgInfo;
use air2_core::error::AirError;
use air2_core::graphics_ir::{TextureDim, TextureSampleKind};

use crate::graphics::StageReturnPlan;
use crate::raytracing::RayIntersectResult;

use super::{
    add_type, sanitize_ident, ByteOffset, LowerCtx, PhiBlockEntry, PtrBase, PtrInfo, PtrPhiVar,
    MAX_NAGA_EXPRS,
};

/// Parameter passing convention for an emitted Naga helper specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum HelperParamBinding {
    /// Passed directly as a Naga value argument.
    Value,
    /// Scalar `AirType::Int(64)` passed as two `u32` arguments `(lo, hi)`.
    I64Pair,
    /// Pointer parameter specialized to a fixed module-global `PtrBase` and constant byte offset.
    FixedConstOffset(PtrBase, i64),
    /// Pointer parameter specialized to a fixed module-global `PtrBase` with a 4B-aligned word offset argument.
    FixedWordOffset(PtrBase),
    /// Pointer parameter specialized to a fixed module-global `PtrBase` with a dynamic byte offset argument.
    FixedByteOffset(PtrBase),
    /// Multi-origin pointer parameter (module-global/null/disabled arms) with 4B-aligned word offset + tag args.
    MultiWordOffset(u32),
    /// Multi-origin pointer parameter (module-global/null/disabled arms) with dynamic byte offset + tag args.
    MultiByteOffset(u32),
    /// Function-local `array<u32, num_words>` pointer argument with constant byte offset.
    LocalConstOffset { num_words: u32, const_off: i64 },
    /// Function-local `array<u32, num_words>` pointer argument with dynamic 4B word offset.
    LocalWordOffset { num_words: u32 },
    /// Function-local `array<u32, num_words>` pointer argument with dynamic byte offset.
    LocalByteOffset { num_words: u32 },
    /// Texture handle specialized directly to a module-global `GlobalVariable` (avoids
    /// emitting `OpFunctionParameter` of `OpTypePointer UniformConstant` in SPIR-V).
    FixedGlobalTexture {
        global: naga::Handle<naga::GlobalVariable>,
        dim: TextureDim,
        sample_kind: TextureSampleKind,
        is_storage: bool,
        storage_format: Option<naga::StorageFormat>,
    },
    /// Sampler handle specialized directly to a module-global `GlobalVariable` (avoids
    /// emitting `OpFunctionParameter` of `OpTypePointer UniformConstant` in SPIR-V).
    FixedGlobalSampler {
        global: naga::Handle<naga::GlobalVariable>,
        comparison: bool,
    },
}

/// Specialization key uniquely identifying an emitted Naga helper in `module.functions`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct HelperKey {
    pub(super) callee_idx: usize,
    pub(super) bindings: Vec<HelperParamBinding>,
}

struct SavedFnState<'a> {
    func: &'a AirFunction,
    naga_fn: naga::Function,
    stage_return_plan: Option<StageReturnPlan>,
    helper_ret_naga_ty: Option<(TypeId, naga::Handle<naga::Type>)>,
    is_helper_fn: bool,
    ptr_bases: HashMap<ValueId, PtrBase>,
    ptr_info: HashMap<ValueId, PtrInfo>,
    ptr_phi_vars: HashMap<ValueId, PtrPhiVar>,
    ptr_align4: BTreeSet<ValueId>,
    ptr_misaligned4: BTreeSet<ValueId>,
    ray_intersect_results: HashMap<ValueId, RayIntersectResult>,
    alloca_stored_ptr_base: HashMap<(naga::Handle<naga::LocalVariable>, Option<u32>), PtrBase>,
    alloca_stored_ptr_off: HashMap<(naga::Handle<naga::LocalVariable>, u32), super::ConstOffset>,
    alloca_clobbered_locals: BTreeSet<naga::Handle<naga::LocalVariable>>,
    alloca_dyn_ptr_accesses: BTreeSet<naga::Handle<naga::LocalVariable>>,
    agg_ptr_bases: HashMap<(ValueId, Vec<u32>), PtrBase>,
    arg_values: HashMap<ValueId, naga::Handle<naga::Expression>>,
    arg_i64_hi: HashMap<ValueId, naga::Handle<naga::Expression>>,
    nonfinite_tmp_var: Option<naga::Handle<naga::LocalVariable>>,
    spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    i64_hi_spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    i64_needs_hi: BTreeSet<ValueId>,
    i64_zero_hi_vals: BTreeSet<ValueId>,
    const_spill_vals: HashMap<naga::Handle<naga::LocalVariable>, naga::Literal>,
    loop_header_blocks: BTreeSet<BlockId>,
    cur_block: BlockId,
    block_phis: BTreeMap<BlockId, Vec<PhiBlockEntry>>,
    scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    i64_hi_scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    ptr_scope_stack: Vec<HashMap<ValueId, PtrInfo>>,
    agg_ptr_scope_stack: Vec<HashMap<(ValueId, Vec<u32>), PtrInfo>>,
    cross_block_vals: BTreeSet<ValueId>,
    in_state_machine: bool,
    has_simdgroup_matrix: bool,
    has_barriers: bool,
    will_use_subgroups: bool,
    has_emulated_subgroups: bool,
    active_pred: Option<naga::Handle<naga::Expression>>,
    val_def_inst: HashMap<ValueId, (BlockId, usize)>,
    total_alloca_bytes: u32,
}

impl<'a> LowerCtx<'a> {
    /// Emit a `naga::Statement::Call` to a preserved AIR helper function, lowering and caching
    /// the helper into `self.module.functions` on first use.
    pub(super) fn emit_helper_call(
        &mut self,
        callee_idx: usize,
        result: Option<ValueId>,
        args: &[ValueId],
        out: &mut naga::Block,
    ) -> Result<(), AirError> {
        let callee_fn = self.helpers.get(&callee_idx).ok_or_else(|| {
            AirError::Lower(format!(
                "internal error: missing prepared helper function #{callee_idx}"
            ))
        })?;
        let param_tys = callee_fn.param_tys.clone();
        let ret_air_ty = callee_fn.ret_ty;
        if args.len() < param_tys.len() {
            return Err(AirError::Lower(format!(
                "helper '{}' expected {} arguments, got {}",
                callee_fn.name,
                param_tys.len(),
                args.len()
            )));
        }

        let mut bindings = Vec::with_capacity(param_tys.len());
        let mut call_args = Vec::with_capacity(param_tys.len());

        for (ai, &param_ty) in param_tys.iter().enumerate() {
            if matches!(self.air.get_type(param_ty)?, AirType::Pointer { .. }) {
                let pinfo = self.eval_ptr(args[ai], out)?;
                match pinfo.base {
                    PtrBase::RayQuery { .. } | PtrBase::AccelStruct { .. } => {
                        return Err(AirError::Lower(format!(
                            "cannot pass ray-tracing pointer to outlined helper '{}'",
                            callee_fn.name
                        )));
                    }
                    PtrBase::Local { local } => {
                        let lv_ty = self.naga_fn.local_variables[local].ty;
                        let num_words = match self.module.types[lv_ty].inner {
                            naga::TypeInner::Array {
                                size: naga::ArraySize::Constant(n),
                                ..
                            } => n.get(),
                            _ => {
                                return Err(AirError::Lower(format!(
                                    "unsupported local variable type passed to helper '{}'",
                                    callee_fn.name
                                )));
                            }
                        };
                        let ptr_expr = self.add_pre_emit(naga::Expression::LocalVariable(local));
                        call_args.push(ptr_expr);
                        match pinfo.offset {
                            ByteOffset::Const(c) => {
                                bindings.push(HelperParamBinding::LocalConstOffset {
                                    num_words,
                                    const_off: c,
                                });
                            }
                            ByteOffset::WordDynamic(w_expr) => {
                                bindings.push(HelperParamBinding::LocalWordOffset { num_words });
                                call_args.push(w_expr);
                            }
                            ByteOffset::Dynamic(b_expr) => {
                                bindings.push(HelperParamBinding::LocalByteOffset { num_words });
                                call_args.push(b_expr);
                            }
                        }
                    }
                    PtrBase::LocalArg {
                        arg_expr,
                        num_words,
                    } => {
                        call_args.push(arg_expr);
                        match pinfo.offset {
                            ByteOffset::Const(c) => {
                                bindings.push(HelperParamBinding::LocalConstOffset {
                                    num_words,
                                    const_off: c,
                                });
                            }
                            ByteOffset::WordDynamic(w_expr) => {
                                bindings.push(HelperParamBinding::LocalWordOffset { num_words });
                                call_args.push(w_expr);
                            }
                            ByteOffset::Dynamic(b_expr) => {
                                bindings.push(HelperParamBinding::LocalByteOffset { num_words });
                                call_args.push(b_expr);
                            }
                        }
                    }
                    PtrBase::Texture {
                        global,
                        dim,
                        sample_kind,
                        is_storage,
                        storage_format,
                    } => {
                        bindings.push(HelperParamBinding::FixedGlobalTexture {
                            global,
                            dim,
                            sample_kind,
                            is_storage,
                            storage_format,
                        });
                    }
                    PtrBase::Sampler { global, comparison } => {
                        bindings.push(HelperParamBinding::FixedGlobalSampler { global, comparison });
                    }
                    PtrBase::Storage { .. }
                    | PtrBase::Workgroup { .. }
                    | PtrBase::PrivateConst { .. } => match pinfo.offset {
                        ByteOffset::Const(c) if (c & 3) == 0 => {
                            let w_expr = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32((c >> 2) as u32),
                            ));
                            bindings.push(HelperParamBinding::FixedWordOffset(pinfo.base));
                            call_args.push(w_expr);
                        }
                        ByteOffset::Const(c) => {
                            let b_expr = self.add_pre_emit(naga::Expression::Literal(
                                naga::Literal::U32(c as u32),
                            ));
                            bindings.push(HelperParamBinding::FixedByteOffset(pinfo.base));
                            call_args.push(b_expr);
                        }
                        ByteOffset::WordDynamic(w_expr) => {
                            bindings.push(HelperParamBinding::FixedWordOffset(pinfo.base));
                            call_args.push(w_expr);
                        }
                        ByteOffset::Dynamic(b_expr) => {
                            bindings.push(HelperParamBinding::FixedByteOffset(pinfo.base));
                            call_args.push(b_expr);
                        }
                    },
                    PtrBase::Multi(multi_id) => {
                        let arms = &self.multi_ptr_sets[multi_id as usize];
                        if arms.iter().any(|b| {
                            matches!(b, PtrBase::Local { .. } | PtrBase::LocalArg { .. })
                        }) {
                            return Err(AirError::Lower(format!(
                                "cannot pass multi-origin pointer containing local alloca to outlined helper '{}'",
                                callee_fn.name
                            )));
                        }
                        let tag_expr = pinfo.tag.ok_or_else(|| {
                            AirError::Lower(
                                "internal error: multi-origin pointer missing runtime tag".to_string(),
                            )
                        })?;
                        match pinfo.offset {
                            ByteOffset::Const(c) if (c & 3) == 0 => {
                                let w_expr = self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32((c >> 2) as u32),
                                ));
                                bindings.push(HelperParamBinding::MultiWordOffset(multi_id));
                                call_args.push(w_expr);
                                call_args.push(tag_expr);
                            }
                            ByteOffset::Const(c) => {
                                let b_expr = self.add_pre_emit(naga::Expression::Literal(
                                    naga::Literal::U32(c as u32),
                                ));
                                bindings.push(HelperParamBinding::MultiByteOffset(multi_id));
                                call_args.push(b_expr);
                                call_args.push(tag_expr);
                            }
                            ByteOffset::WordDynamic(w_expr) => {
                                bindings.push(HelperParamBinding::MultiWordOffset(multi_id));
                                call_args.push(w_expr);
                                call_args.push(tag_expr);
                            }
                            ByteOffset::Dynamic(b_expr) => {
                                bindings.push(HelperParamBinding::MultiByteOffset(multi_id));
                                call_args.push(b_expr);
                                call_args.push(tag_expr);
                            }
                        }
                    }
                    _ => match pinfo.offset {
                        ByteOffset::Const(c) => {
                            bindings.push(HelperParamBinding::FixedConstOffset(pinfo.base, c));
                        }
                        ByteOffset::WordDynamic(w_expr) => {
                            bindings.push(HelperParamBinding::FixedWordOffset(pinfo.base));
                            call_args.push(w_expr);
                        }
                        ByteOffset::Dynamic(b_expr) => {
                            bindings.push(HelperParamBinding::FixedByteOffset(pinfo.base));
                            call_args.push(b_expr);
                        }
                    },
                }
            } else if !self.use_native_i64()
                && matches!(self.air.get_type(param_ty)?, AirType::Int(64))
            {
                bindings.push(HelperParamBinding::I64Pair);
                let raw_lo = self.eval_value(args[ai], out)?;
                let lo = self.coerce_helper_value_expr(raw_lo, param_ty, out)?;
                let hi = self.eval_i64_hi_or_zero(args[ai], out)?;
                call_args.push(lo);
                call_args.push(hi);
            } else {
                bindings.push(HelperParamBinding::Value);
                let raw = self.eval_value(args[ai], out)?;
                let coerced = self.coerce_helper_value_expr(raw, param_ty, out)?;
                call_args.push(coerced);
            }
        }

        let key = HelperKey {
            callee_idx,
            bindings,
        };
        let fn_handle = if let Some(&existing) = self.emitted_helpers.get(&key) {
            existing
        } else {
            let h = self.lower_helper_function(&key)?;
            self.emitted_helpers.insert(key, h);
            h
        };

        let ret_is_split_i64 =
            !self.use_native_i64() && matches!(self.air.get_type(ret_air_ty)?, AirType::Int(64));
        let has_result = self.module.functions[fn_handle].result.is_some();
        if has_result {
            if let Some(res_vid) = result {
                let call_res = self.naga_fn.expressions.append(
                    naga::Expression::CallResult(fn_handle),
                    naga::Span::UNDEFINED,
                );
                out.push(
                    naga::Statement::Call {
                        function: fn_handle,
                        arguments: call_args,
                        result: Some(call_res),
                    },
                    naga::Span::UNDEFINED,
                );
                if ret_is_split_i64 {
                    let lo = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: call_res,
                            index: 0,
                        },
                    );
                    let hi = self.emit_expr(
                        out,
                        naga::Expression::AccessIndex {
                            base: call_res,
                            index: 1,
                        },
                    );
                    self.bind_val_i64(res_vid, lo, Some(hi), out);
                } else {
                    self.bind_val(res_vid, call_res, out);
                }
            } else {
                out.push(
                    naga::Statement::Call {
                        function: fn_handle,
                        arguments: call_args,
                        result: None,
                    },
                    naga::Span::UNDEFINED,
                );
            }
        } else {
            out.push(
                naga::Statement::Call {
                    function: fn_handle,
                    arguments: call_args,
                    result: None,
                },
                naga::Span::UNDEFINED,
            );
        }
        Ok(())
    }

    fn lower_helper_function(
        &mut self,
        key: &HelperKey,
    ) -> Result<naga::Handle<naga::Function>, AirError> {
        let callee_fn = self.helpers.get(&key.callee_idx).ok_or_else(|| {
            AirError::Lower(format!(
                "internal error: missing prepared helper function #{}",
                key.callee_idx
            ))
        })?;

        let helper_id = self.helper_seq;
        self.helper_seq += 1;
        let short_name: String = sanitize_ident(&callee_fn.name)
            .chars()
            .take(48)
            .collect();
        let fn_name = format!("air_fn_{helper_id}_{short_name}");

        let ret_air_ty = callee_fn.ret_ty;
        let helper_ret = if matches!(self.air.get_type(ret_air_ty)?, AirType::Void) {
            None
        } else if !self.use_native_i64()
            && matches!(self.air.get_type(ret_air_ty)?, AirType::Int(64))
        {
            let ty_vec2_u32 = add_type(
                &mut self.module,
                naga::TypeInner::Vector {
                    size: naga::VectorSize::Bi,
                    scalar: naga::Scalar::U32,
                },
                None,
            );
            Some((ret_air_ty, ty_vec2_u32))
        } else {
            Some((ret_air_ty, self.lower_value_type(ret_air_ty)?))
        };

        let mut new_fn = naga::Function {
            name: Some(fn_name),
            result: helper_ret.map(|(_, ty)| naga::FunctionResult { ty, binding: None }),
            ..Default::default()
        };

        let mod_val_count = self.air.module_values.len();
        let mut mod_ptr_bases = HashMap::new();
        for (&vid, &base) in &self.ptr_bases {
            if vid < mod_val_count {
                mod_ptr_bases.insert(vid, base);
            }
        }
        let mut mod_ptr_info = HashMap::new();
        for (&vid, &info) in &self.ptr_info {
            if vid < mod_val_count {
                mod_ptr_info.insert(vid, info);
            }
        }

        let mut new_arg_values = HashMap::new();
        let mut new_arg_i64_hi = HashMap::new();
        for (ai, &binding) in key.bindings.iter().enumerate() {
            let param_vid = callee_fn.arg_value_base + ai;
            match binding {
                HelperParamBinding::Value => {
                    let nty = self.lower_value_type(callee_fn.param_tys[ai])?;
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}")),
                        ty: nty,
                        binding: None,
                    });
                    let expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    new_arg_values.insert(param_vid, expr);
                }
                HelperParamBinding::I64Pair => {
                    let lo_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_lo")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let lo_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(lo_idx),
                        naga::Span::UNDEFINED,
                    );
                    let hi_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_hi")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let hi_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(hi_idx),
                        naga::Span::UNDEFINED,
                    );
                    new_arg_values.insert(param_vid, lo_expr);
                    new_arg_i64_hi.insert(param_vid, hi_expr);
                }
                HelperParamBinding::FixedConstOffset(base, off) => {
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(param_vid, PtrInfo::single(base, ByteOffset::Const(off)));
                }
                HelperParamBinding::FixedWordOffset(base) => {
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_word")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info
                        .insert(param_vid, PtrInfo::single(base, ByteOffset::WordDynamic(expr)));
                }
                HelperParamBinding::FixedByteOffset(base) => {
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_byte")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(param_vid, PtrInfo::single(base, ByteOffset::Dynamic(expr)));
                }
                HelperParamBinding::MultiWordOffset(multi_id) => {
                    let off_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_word")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let off_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(off_idx),
                        naga::Span::UNDEFINED,
                    );
                    let tag_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_tag")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let tag_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(tag_idx),
                        naga::Span::UNDEFINED,
                    );
                    mod_ptr_bases.insert(param_vid, PtrBase::Multi(multi_id));
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::with_tag(
                            PtrBase::Multi(multi_id),
                            ByteOffset::WordDynamic(off_expr),
                            tag_expr,
                        ),
                    );
                }
                HelperParamBinding::MultiByteOffset(multi_id) => {
                    let off_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_byte")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let off_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(off_idx),
                        naga::Span::UNDEFINED,
                    );
                    let tag_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_tag")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let tag_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(tag_idx),
                        naga::Span::UNDEFINED,
                    );
                    mod_ptr_bases.insert(param_vid, PtrBase::Multi(multi_id));
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::with_tag(
                            PtrBase::Multi(multi_id),
                            ByteOffset::Dynamic(off_expr),
                            tag_expr,
                        ),
                    );
                }
                HelperParamBinding::LocalConstOffset {
                    num_words,
                    const_off,
                } => {
                    let arr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base: self.ty_u32,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(num_words.max(1)).expect("non-zero"),
                            ),
                            stride: 4,
                        },
                        None,
                    );
                    let ptr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Pointer {
                            base: arr_ty,
                            space: naga::AddressSpace::Function,
                        },
                        None,
                    );
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_local")),
                        ty: ptr_ty,
                        binding: None,
                    });
                    let arg_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::LocalArg {
                        arg_expr,
                        num_words,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::single(base, ByteOffset::Const(const_off)),
                    );
                }
                HelperParamBinding::LocalWordOffset { num_words } => {
                    let arr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base: self.ty_u32,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(num_words.max(1)).expect("non-zero"),
                            ),
                            stride: 4,
                        },
                        None,
                    );
                    let ptr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Pointer {
                            base: arr_ty,
                            space: naga::AddressSpace::Function,
                        },
                        None,
                    );
                    let ptr_arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_local")),
                        ty: ptr_ty,
                        binding: None,
                    });
                    let arg_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(ptr_arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let off_arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_word")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let off_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(off_arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::LocalArg {
                        arg_expr,
                        num_words,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::single(base, ByteOffset::WordDynamic(off_expr)),
                    );
                }
                HelperParamBinding::LocalByteOffset { num_words } => {
                    let arr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Array {
                            base: self.ty_u32,
                            size: naga::ArraySize::Constant(
                                NonZeroU32::new(num_words.max(1)).expect("non-zero"),
                            ),
                            stride: 4,
                        },
                        None,
                    );
                    let ptr_ty = add_type(
                        &mut self.module,
                        naga::TypeInner::Pointer {
                            base: arr_ty,
                            space: naga::AddressSpace::Function,
                        },
                        None,
                    );
                    let ptr_arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_local")),
                        ty: ptr_ty,
                        binding: None,
                    });
                    let arg_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(ptr_arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let off_arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_byte")),
                        ty: self.ty_u32,
                        binding: None,
                    });
                    let off_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(off_arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::LocalArg {
                        arg_expr,
                        num_words,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::single(base, ByteOffset::Dynamic(off_expr)),
                    );
                }
                HelperParamBinding::FixedGlobalTexture {
                    global,
                    dim,
                    sample_kind,
                    is_storage,
                    storage_format,
                } => {
                    let base = PtrBase::Texture {
                        global,
                        dim,
                        sample_kind,
                        is_storage,
                        storage_format,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                }
                HelperParamBinding::FixedGlobalSampler { global, comparison } => {
                    let base = PtrBase::Sampler { global, comparison };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo::single(base, ByteOffset::Const(0)),
                    );
                }
            }
        }

        let mut new_val_def_inst = HashMap::new();
        for (bi, bb) in callee_fn.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(res) = inst.result_id() {
                    new_val_def_inst.insert(res, (bi, ii));
                }
            }
        }

        // Save caller function-local lowering state and swap in the helper's state.
        let saved = SavedFnState {
            func: std::mem::replace(&mut self.func, callee_fn),
            naga_fn: std::mem::replace(&mut self.naga_fn, new_fn),
            stage_return_plan: self.stage_return_plan.take(),
            helper_ret_naga_ty: std::mem::replace(&mut self.helper_ret_naga_ty, helper_ret),
            is_helper_fn: std::mem::replace(&mut self.is_helper_fn, true),
            ptr_bases: std::mem::replace(&mut self.ptr_bases, mod_ptr_bases),
            ptr_info: std::mem::replace(&mut self.ptr_info, mod_ptr_info),
            ptr_phi_vars: std::mem::take(&mut self.ptr_phi_vars),
            ptr_align4: std::mem::take(&mut self.ptr_align4),
            ptr_misaligned4: std::mem::take(&mut self.ptr_misaligned4),
            ray_intersect_results: std::mem::take(&mut self.ray_intersect_results),
            alloca_stored_ptr_base: std::mem::take(&mut self.alloca_stored_ptr_base),
            alloca_stored_ptr_off: std::mem::take(&mut self.alloca_stored_ptr_off),
            alloca_clobbered_locals: std::mem::take(&mut self.alloca_clobbered_locals),
            alloca_dyn_ptr_accesses: std::mem::take(&mut self.alloca_dyn_ptr_accesses),
            agg_ptr_bases: std::mem::take(&mut self.agg_ptr_bases),
            arg_values: std::mem::replace(&mut self.arg_values, new_arg_values.clone()),
            arg_i64_hi: std::mem::replace(&mut self.arg_i64_hi, new_arg_i64_hi.clone()),
            nonfinite_tmp_var: self.nonfinite_tmp_var.take(),
            spill_vars: std::mem::take(&mut self.spill_vars),
            i64_hi_spill_vars: std::mem::take(&mut self.i64_hi_spill_vars),
            i64_needs_hi: std::mem::take(&mut self.i64_needs_hi),
            i64_zero_hi_vals: std::mem::take(&mut self.i64_zero_hi_vals),
            const_spill_vals: std::mem::take(&mut self.const_spill_vals),
            loop_header_blocks: std::mem::take(&mut self.loop_header_blocks),
            cur_block: std::mem::replace(&mut self.cur_block, 0),
            block_phis: std::mem::take(&mut self.block_phis),
            scope_stack: std::mem::replace(&mut self.scope_stack, vec![new_arg_values]),
            i64_hi_scope_stack: std::mem::replace(
                &mut self.i64_hi_scope_stack,
                vec![new_arg_i64_hi],
            ),
            ptr_scope_stack: std::mem::replace(&mut self.ptr_scope_stack, vec![HashMap::new()]),
            agg_ptr_scope_stack: std::mem::replace(
                &mut self.agg_ptr_scope_stack,
                vec![HashMap::new()],
            ),
            cross_block_vals: std::mem::take(&mut self.cross_block_vals),
            in_state_machine: std::mem::replace(&mut self.in_state_machine, false),
            has_simdgroup_matrix: std::mem::replace(&mut self.has_simdgroup_matrix, false),
            has_barriers: std::mem::replace(&mut self.has_barriers, false),
            will_use_subgroups: std::mem::replace(&mut self.will_use_subgroups, false),
            has_emulated_subgroups: std::mem::replace(&mut self.has_emulated_subgroups, false),
            active_pred: self.active_pred.take(),
            val_def_inst: std::mem::replace(&mut self.val_def_inst, new_val_def_inst),
            total_alloca_bytes: std::mem::replace(&mut self.total_alloca_bytes, 0),
        };

        let lower_res = self.lower_current_helper_body(helper_ret);

        let finished_fn = std::mem::replace(&mut self.naga_fn, saved.naga_fn);
        self.func = saved.func;
        self.stage_return_plan = saved.stage_return_plan;
        self.helper_ret_naga_ty = saved.helper_ret_naga_ty;
        self.is_helper_fn = saved.is_helper_fn;
        self.ptr_bases = saved.ptr_bases;
        self.ptr_info = saved.ptr_info;
        self.ptr_phi_vars = saved.ptr_phi_vars;
        self.ptr_align4 = saved.ptr_align4;
        self.ptr_misaligned4 = saved.ptr_misaligned4;
        self.ray_intersect_results = saved.ray_intersect_results;
        self.alloca_stored_ptr_base = saved.alloca_stored_ptr_base;
        self.alloca_stored_ptr_off = saved.alloca_stored_ptr_off;
        self.alloca_clobbered_locals = saved.alloca_clobbered_locals;
        self.alloca_dyn_ptr_accesses = saved.alloca_dyn_ptr_accesses;
        self.agg_ptr_bases = saved.agg_ptr_bases;
        self.arg_values = saved.arg_values;
        self.arg_i64_hi = saved.arg_i64_hi;
        self.nonfinite_tmp_var = saved.nonfinite_tmp_var;
        self.spill_vars = saved.spill_vars;
        self.i64_hi_spill_vars = saved.i64_hi_spill_vars;
        self.i64_needs_hi = saved.i64_needs_hi;
        self.i64_zero_hi_vals = saved.i64_zero_hi_vals;
        self.const_spill_vals = saved.const_spill_vals;
        self.loop_header_blocks = saved.loop_header_blocks;
        self.cur_block = saved.cur_block;
        self.block_phis = saved.block_phis;
        self.scope_stack = saved.scope_stack;
        self.i64_hi_scope_stack = saved.i64_hi_scope_stack;
        self.ptr_scope_stack = saved.ptr_scope_stack;
        self.agg_ptr_scope_stack = saved.agg_ptr_scope_stack;
        self.cross_block_vals = saved.cross_block_vals;
        self.in_state_machine = saved.in_state_machine;
        self.has_simdgroup_matrix = saved.has_simdgroup_matrix;
        self.has_barriers = saved.has_barriers;
        self.will_use_subgroups = saved.will_use_subgroups;
        self.has_emulated_subgroups = saved.has_emulated_subgroups;
        self.active_pred = saved.active_pred;
        self.val_def_inst = saved.val_def_inst;
        self.total_alloca_bytes = saved.total_alloca_bytes;

        lower_res?;

        // Append AFTER lowering body so nested helper callees are always registered first
        // (preserving Naga's strict topological ordering invariant in `module.functions`).
        let fn_handle = self
            .module
            .functions
            .append(finished_fn, naga::Span::UNDEFINED);
        Ok(fn_handle)
    }

    fn lower_current_helper_body(
        &mut self,
        helper_ret: Option<(TypeId, naga::Handle<naga::Type>)>,
    ) -> Result<(), AirError> {
        (self.ptr_align4, self.ptr_misaligned4) = self.compute_ptr_align4();
        let cfg = CfgInfo::analyze(self.func)?;
        let tree = cfg.structurize(self.func);
        Self::collect_loop_headers(&tree, &mut self.loop_header_blocks);
        self.prescan_ssa_and_allocas(&tree)?;

        let mut body = naga::Block::new();
        self.emit_nodes(&tree, &mut body)?;

        if let Some((_, ret_naga_ty)) = helper_ret {
            if !block_definitely_returns(&body) {
                let z = self.add_pre_emit(naga::Expression::ZeroValue(ret_naga_ty));
                body.push(
                    naga::Statement::Return { value: Some(z) },
                    naga::Span::UNDEFINED,
                );
            }
        }
        if self.naga_fn.expressions.len() > MAX_NAGA_EXPRS {
            return Err(AirError::Lower(
                "emitted Naga expression budget exceeded in helper".to_string(),
            ));
        }

        self.naga_fn.body = body;
        let opt_passes = crate::opt::OptPasses::resolve(self.options.opt_passes);
        crate::opt::optimize_function(&self.module, &mut self.naga_fn, opt_passes);
        self.compact_unused_local_vars();
        Ok(())
    }

    /// Coerce a caller or return expression to match the lowered Naga type for `air_ty`.
    pub(super) fn coerce_helper_value_expr(
        &mut self,
        expr: naga::Handle<naga::Expression>,
        air_ty: TypeId,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        if self.int_elem_bits(air_ty) == Some(1) {
            return Ok(self.coerce_to_bool_like(expr, out));
        }
        let target_ty = self.lower_value_type(air_ty)?;
        let Some((dst_vs, dst_scalar)) = self.naga_type_scalar_shape(target_ty) else {
            return Ok(expr);
        };
        let Some((src_vs, src_scalar)) = self.expr_scalar_shape(expr, 0) else {
            return Ok(expr);
        };
        if dst_vs == src_vs && dst_scalar == src_scalar {
            return Ok(expr);
        }
        if dst_vs == src_vs {
            if src_scalar.kind == naga::ScalarKind::Bool && dst_scalar.kind == naga::ScalarKind::Uint
            {
                let one = self.splat_u32_like(air_ty, 1, out)?;
                let zero = self.splat_u32_like(air_ty, 0, out)?;
                return Ok(self.emit_expr(
                    out,
                    naga::Expression::Select {
                        condition: expr,
                        accept: one,
                        reject: zero,
                    },
                ));
            }
            if src_scalar.kind == naga::ScalarKind::Sint
                && dst_scalar.kind == naga::ScalarKind::Uint
            {
                return Ok(self.bitcast_kind(expr, naga::ScalarKind::Uint, out));
            }
        }
        Ok(expr)
    }

    pub(crate) fn eval_helper_return_value(
        &mut self,
        ret_air_ty: TypeId,
        ret_naga_ty: naga::Handle<naga::Type>,
        ret_val: Option<ValueId>,
        out: &mut naga::Block,
    ) -> Result<naga::Handle<naga::Expression>, AirError> {
        let Some(rv_id) = ret_val else {
            return Ok(self.add_pre_emit(naga::Expression::ZeroValue(ret_naga_ty)));
        };
        if !self.use_native_i64() && matches!(self.air.get_type(ret_air_ty)?, AirType::Int(64)) {
            let raw_lo = self.eval_value(rv_id, out)?;
            let lo = self.coerce_helper_value_expr(raw_lo, ret_air_ty, out)?;
            let hi = self.eval_i64_hi_or_zero(rv_id, out)?;
            return Ok(self.emit_expr(
                out,
                naga::Expression::Compose {
                    ty: ret_naga_ty,
                    components: vec![lo, hi],
                },
            ));
        }
        let raw = self.eval_value(rv_id, out)?;
        self.coerce_helper_value_expr(raw, ret_air_ty, out)
    }
}

fn block_definitely_returns(block: &naga::Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Return { .. } | naga::Statement::Kill => return true,
            naga::Statement::If { accept, reject, .. } => {
                if block_definitely_returns(accept) && block_definitely_returns(reject) {
                    return true;
                }
            }
            naga::Statement::Switch { cases, .. } => {
                if !cases.is_empty()
                    && cases
                        .iter()
                        .all(|c| !c.fall_through && block_definitely_returns(&c.body))
                {
                    return true;
                }
            }
            naga::Statement::Block(inner) => {
                if block_definitely_returns(inner) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}
