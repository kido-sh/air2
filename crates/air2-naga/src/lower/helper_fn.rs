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
    /// Pointer parameter specialized to a fixed module-global `PtrBase` and constant byte offset.
    FixedConstOffset(PtrBase, u32),
    /// Pointer parameter specialized to a fixed module-global `PtrBase` with a 4B-aligned word offset argument.
    FixedWordOffset(PtrBase),
    /// Pointer parameter specialized to a fixed module-global `PtrBase` with a dynamic byte offset argument.
    FixedByteOffset(PtrBase),
    /// Function-local `array<u32, num_words>` pointer argument with constant byte offset.
    LocalConstOffset { num_words: u32, const_off: u32 },
    /// Function-local `array<u32, num_words>` pointer argument with dynamic 4B word offset.
    LocalWordOffset { num_words: u32 },
    /// Function-local `array<u32, num_words>` pointer argument with dynamic byte offset.
    LocalByteOffset { num_words: u32 },
    /// Texture handle passed directly as a Naga `Image` function argument.
    TextureHandle {
        ty: naga::Handle<naga::Type>,
        dim: TextureDim,
        sample_kind: TextureSampleKind,
        is_storage: bool,
        storage_format: Option<naga::StorageFormat>,
    },
    /// Sampler handle passed directly as a Naga `Sampler` function argument.
    SamplerHandle {
        ty: naga::Handle<naga::Type>,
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
    ray_intersect_results: HashMap<ValueId, RayIntersectResult>,
    alloca_stored_ptr_base: HashMap<(naga::Handle<naga::LocalVariable>, Option<u32>), PtrBase>,
    arg_values: HashMap<ValueId, naga::Handle<naga::Expression>>,
    nonfinite_tmp_var: Option<naga::Handle<naga::LocalVariable>>,
    spill_vars: HashMap<ValueId, naga::Handle<naga::LocalVariable>>,
    const_spill_vals: HashMap<naga::Handle<naga::LocalVariable>, naga::Literal>,
    loop_header_blocks: BTreeSet<BlockId>,
    cur_block: BlockId,
    block_phis: BTreeMap<BlockId, Vec<PhiBlockEntry>>,
    scope_stack: Vec<HashMap<ValueId, naga::Handle<naga::Expression>>>,
    ptr_scope_stack: Vec<HashMap<ValueId, PtrInfo>>,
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
                        let ty = self.module.global_variables[global].ty;
                        let tex_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                        call_args.push(tex_expr);
                        bindings.push(HelperParamBinding::TextureHandle {
                            ty,
                            dim,
                            sample_kind,
                            is_storage,
                            storage_format,
                        });
                    }
                    PtrBase::TextureArg {
                        arg_expr,
                        dim,
                        sample_kind,
                        is_storage,
                        storage_format,
                    } => {
                        let ty = match self.naga_fn.expressions[arg_expr] {
                            naga::Expression::FunctionArgument(idx) => {
                                self.naga_fn.arguments[idx as usize].ty
                            }
                            _ => {
                                return Err(AirError::Lower(
                                    "internal error: invalid TextureArg expression".to_string(),
                                ));
                            }
                        };
                        call_args.push(arg_expr);
                        bindings.push(HelperParamBinding::TextureHandle {
                            ty,
                            dim,
                            sample_kind,
                            is_storage,
                            storage_format,
                        });
                    }
                    PtrBase::Sampler { global, comparison } => {
                        let ty = self.module.global_variables[global].ty;
                        let samp_expr = self.add_pre_emit(naga::Expression::GlobalVariable(global));
                        call_args.push(samp_expr);
                        bindings.push(HelperParamBinding::SamplerHandle { ty, comparison });
                    }
                    PtrBase::SamplerArg {
                        arg_expr,
                        comparison,
                    } => {
                        let ty = match self.naga_fn.expressions[arg_expr] {
                            naga::Expression::FunctionArgument(idx) => {
                                self.naga_fn.arguments[idx as usize].ty
                            }
                            _ => {
                                return Err(AirError::Lower(
                                    "internal error: invalid SamplerArg expression".to_string(),
                                ));
                            }
                        };
                        call_args.push(arg_expr);
                        bindings.push(HelperParamBinding::SamplerHandle { ty, comparison });
                    }
                    PtrBase::Storage { .. }
                    | PtrBase::Workgroup { .. }
                    | PtrBase::PrivateConst { .. } => match pinfo.offset {
                        ByteOffset::Const(c) if (c & 3) == 0 => {
                            let w_expr =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c >> 2)));
                            bindings.push(HelperParamBinding::FixedWordOffset(pinfo.base));
                            call_args.push(w_expr);
                        }
                        ByteOffset::Const(c) => {
                            let b_expr =
                                self.add_pre_emit(naga::Expression::Literal(naga::Literal::U32(c)));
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
                self.bind_val(res_vid, call_res, out);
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
                HelperParamBinding::FixedConstOffset(base, off) => {
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(off),
                        },
                    );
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
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo {
                            base,
                            offset: ByteOffset::WordDynamic(expr),
                        },
                    );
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
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Dynamic(expr),
                        },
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
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(const_off),
                        },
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
                        PtrInfo {
                            base,
                            offset: ByteOffset::WordDynamic(off_expr),
                        },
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
                        PtrInfo {
                            base,
                            offset: ByteOffset::Dynamic(off_expr),
                        },
                    );
                }
                HelperParamBinding::TextureHandle {
                    ty,
                    dim,
                    sample_kind,
                    is_storage,
                    storage_format,
                } => {
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_tex")),
                        ty,
                        binding: None,
                    });
                    let arg_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::TextureArg {
                        arg_expr,
                        dim,
                        sample_kind,
                        is_storage,
                        storage_format,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(0),
                        },
                    );
                }
                HelperParamBinding::SamplerHandle { ty, comparison } => {
                    let arg_idx = new_fn.arguments.len() as u32;
                    new_fn.arguments.push(naga::FunctionArgument {
                        name: Some(format!("p{ai}_samp")),
                        ty,
                        binding: None,
                    });
                    let arg_expr = new_fn.expressions.append(
                        naga::Expression::FunctionArgument(arg_idx),
                        naga::Span::UNDEFINED,
                    );
                    let base = PtrBase::SamplerArg {
                        arg_expr,
                        comparison,
                    };
                    mod_ptr_bases.insert(param_vid, base);
                    mod_ptr_info.insert(
                        param_vid,
                        PtrInfo {
                            base,
                            offset: ByteOffset::Const(0),
                        },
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
            ray_intersect_results: std::mem::take(&mut self.ray_intersect_results),
            alloca_stored_ptr_base: std::mem::take(&mut self.alloca_stored_ptr_base),
            arg_values: std::mem::replace(&mut self.arg_values, new_arg_values.clone()),
            nonfinite_tmp_var: self.nonfinite_tmp_var.take(),
            spill_vars: std::mem::take(&mut self.spill_vars),
            const_spill_vals: std::mem::take(&mut self.const_spill_vals),
            loop_header_blocks: std::mem::take(&mut self.loop_header_blocks),
            cur_block: std::mem::replace(&mut self.cur_block, 0),
            block_phis: std::mem::take(&mut self.block_phis),
            scope_stack: std::mem::replace(&mut self.scope_stack, vec![new_arg_values]),
            ptr_scope_stack: std::mem::replace(&mut self.ptr_scope_stack, vec![HashMap::new()]),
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
        self.ray_intersect_results = saved.ray_intersect_results;
        self.alloca_stored_ptr_base = saved.alloca_stored_ptr_base;
        self.arg_values = saved.arg_values;
        self.nonfinite_tmp_var = saved.nonfinite_tmp_var;
        self.spill_vars = saved.spill_vars;
        self.const_spill_vals = saved.const_spill_vals;
        self.loop_header_blocks = saved.loop_header_blocks;
        self.cur_block = saved.cur_block;
        self.block_phis = saved.block_phis;
        self.scope_stack = saved.scope_stack;
        self.ptr_scope_stack = saved.ptr_scope_stack;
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
        self.ptr_align4 = self.compute_ptr_align4();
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

/// Minimum expression count in a helper function before re-rolling repeated sequential
/// chained calls into a single-call-site loop. Prevents GPU backends that aggressively
/// inline every `OpFunctionCall` (such as Mali's SPIR-V compiler) from hitting exponential
/// compile times when Metal has unrolled a loop over a large `noinline` helper.
const REROLL_MIN_CALLEE_EXPRS: usize = 128;
const REROLL_MIN_CHAIN_LEN: usize = 3;

/// Re-roll runs of `>= 3` consecutive chained `Statement::Call`s to the same large helper
/// function into a single `Statement::Loop` with one `Statement::Call`.
pub(super) fn reroll_chained_helper_calls(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
) -> bool {
    if module.functions.is_empty() {
        return false;
    }
    let mut use_counts: HashMap<naga::Handle<naga::Expression>, usize> = HashMap::new();
    count_expr_uses_in_fn(func, &mut use_counts);

    let mut rewrites: HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>> =
        HashMap::new();
    let mut body = std::mem::take(&mut func.body);
    let changed = reroll_block(module, func, ty_u32, &use_counts, &mut rewrites, &mut body);
    func.body = body;
    if changed && !rewrites.is_empty() {
        rewrite_expr_handles_in_fn(func, &rewrites);
    }
    changed
}

fn reroll_block(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
    use_counts: &HashMap<naga::Handle<naga::Expression>, usize>,
    rewrites: &mut HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
    block: &mut naga::Block,
) -> bool {
    let mut changed = false;
    let old_stmts: Vec<naga::Statement> = std::mem::take(block).iter().cloned().collect();
    let mut new_stmts: Vec<naga::Statement> = Vec::with_capacity(old_stmts.len());

    let mut i = 0usize;
    while i < old_stmts.len() {
        if let Some((end_idx, mut replacement)) =
            try_reroll_run(module, func, ty_u32, use_counts, rewrites, &old_stmts, i)
        {
            new_stmts.append(&mut replacement);
            changed = true;
            i = end_idx;
            continue;
        }
        let mut stmt = old_stmts[i].clone();
        match &mut stmt {
            naga::Statement::Block(b) => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, b);
            }
            naga::Statement::If { accept, reject, .. } => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, accept);
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, reject);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    changed |=
                        reroll_block(module, func, ty_u32, use_counts, rewrites, &mut c.body);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, body);
                changed |= reroll_block(module, func, ty_u32, use_counts, rewrites, continuing);
            }
            _ => {}
        }
        new_stmts.push(stmt);
        i += 1;
    }

    for s in new_stmts {
        block.push(s, naga::Span::UNDEFINED);
    }
    changed
}

fn expr_identically_invariant(
    exprs: &naga::Arena<naga::Expression>,
    a: naga::Handle<naga::Expression>,
    b: naga::Handle<naga::Expression>,
) -> bool {
    if a == b {
        return true;
    }
    match (&exprs[a], &exprs[b]) {
        (naga::Expression::LocalVariable(x), naga::Expression::LocalVariable(y)) => x == y,
        (naga::Expression::GlobalVariable(x), naga::Expression::GlobalVariable(y)) => x == y,
        (naga::Expression::FunctionArgument(x), naga::Expression::FunctionArgument(y)) => x == y,
        (naga::Expression::Literal(x), naga::Expression::Literal(y)) => x == y,
        (naga::Expression::Constant(x), naga::Expression::Constant(y)) => x == y,
        (naga::Expression::ZeroValue(x), naga::Expression::ZeroValue(y)) => x == y,
        _ => false,
    }
}

fn array_elem_stride_for_param(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<u32> {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(s)
            if matches!(
                s.kind,
                naga::ScalarKind::Uint | naga::ScalarKind::Sint | naga::ScalarKind::Float
            ) && s.width == 4 =>
        {
            Some(4)
        }
        naga::TypeInner::Vector { size, scalar }
            if matches!(
                scalar.kind,
                naga::ScalarKind::Uint | naga::ScalarKind::Sint | naga::ScalarKind::Float
            ) && scalar.width == 4 =>
        {
            Some(match size {
                naga::VectorSize::Bi => 8,
                naga::VectorSize::Tri | naga::VectorSize::Quad => 16,
            })
        }
        _ => None,
    }
}

fn expr_depends_on_any(
    exprs: &naga::Arena<naga::Expression>,
    root: naga::Handle<naga::Expression>,
    forbidden: &BTreeSet<naga::Handle<naga::Expression>>,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(h) = stack.pop() {
        if forbidden.contains(&h) {
            return true;
        }
        if !seen.insert(h) {
            continue;
        }
        for_each_child_expr(&exprs[h], &mut |c| stack.push(c));
    }
    false
}

fn try_reroll_run(
    module: &mut naga::Module,
    func: &mut naga::Function,
    ty_u32: naga::Handle<naga::Type>,
    use_counts: &HashMap<naga::Handle<naga::Expression>, usize>,
    rewrites: &mut HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
    stmts: &[naga::Statement],
    start: usize,
) -> Option<(usize, Vec<naga::Statement>)> {
    let naga::Statement::Call {
        function: target_fn,
        arguments: first_args,
        result: Some(first_res),
    } = &stmts[start]
    else {
        return None;
    };
    let target_fn = *target_fn;
    let callee = &module.functions[target_fn];
    if callee.expressions.len() < REROLL_MIN_CALLEE_EXPRS {
        return None;
    }
    let ret_ty = callee.result.as_ref()?.ty;
    let num_args = first_args.len();
    if callee.arguments.len() != num_args {
        return None;
    }

    // Collect consecutive calls to `target_fn` (allowing interleaved `Statement::Emit`
    // ranges whose expressions do not depend on earlier call results in this run).
    struct CallStep {
        args: Vec<naga::Handle<naga::Expression>>,
        res: naga::Handle<naga::Expression>,
    }
    let mut calls: Vec<CallStep> = vec![CallStep {
        args: first_args.clone(),
        res: *first_res,
    }];
    let mut hoisted_emits: Vec<naga::Range<naga::Expression>> = Vec::new();
    let mut prev_results: BTreeSet<naga::Handle<naga::Expression>> = BTreeSet::new();
    prev_results.insert(*first_res);

    let mut cursor = start + 1;
    let mut last_call_end = start + 1;
    let mut pending_emits: Vec<naga::Range<naga::Expression>> = Vec::new();

    while cursor < stmts.len() {
        match &stmts[cursor] {
            naga::Statement::Emit(range) => {
                let mut ok = true;
                for h in range.clone() {
                    if expr_depends_on_any(&func.expressions, h, &prev_results) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                pending_emits.push(range.clone());
                cursor += 1;
            }
            naga::Statement::Call {
                function,
                arguments,
                result: Some(res),
            } if *function == target_fn && arguments.len() == num_args => {
                hoisted_emits.append(&mut pending_emits);
                calls.push(CallStep {
                    args: arguments.clone(),
                    res: *res,
                });
                prev_results.insert(*res);
                cursor += 1;
                last_call_end = cursor;
            }
            _ => break,
        }
    }

    if calls.len() < REROLL_MIN_CHAIN_LEN {
        return None;
    }

    // Identify the unique accumulator argument position where `calls[k].args[acc] == calls[k-1].res`.
    let mut acc_idx: Option<usize> = None;
    for j in 0..num_args {
        if (1..calls.len()).all(|k| calls[k].args[j] == calls[k - 1].res) {
            if acc_idx.is_some() {
                return None;
            }
            acc_idx = Some(j);
        }
    }
    let acc_idx = acc_idx?;
    if callee.arguments[acc_idx].ty != ret_ty {
        return None;
    }

    // Intermediate call results `0..N-1` must ONLY be consumed by the next call in the chain.
    for step in &calls[..calls.len() - 1] {
        if use_counts.get(&step.res).copied().unwrap_or(0) != 1 {
            return None;
        }
    }

    // Classify every non-accumulator argument position as invariant or varying-array.
    enum ArgPlan {
        Accumulator,
        Invariant(naga::Handle<naga::Expression>),
        Varying {
            elem_ty: naga::Handle<naga::Type>,
            stride: u32,
            values: Vec<naga::Handle<naga::Expression>>,
        },
    }
    let mut plans = Vec::with_capacity(num_args);
    let mut all_intermediate: BTreeSet<naga::Handle<naga::Expression>> = BTreeSet::new();
    for step in &calls[..calls.len() - 1] {
        all_intermediate.insert(step.res);
    }

    for j in 0..num_args {
        if j == acc_idx {
            plans.push(ArgPlan::Accumulator);
            continue;
        }
        let a0 = calls[0].args[j];
        if calls
            .iter()
            .skip(1)
            .all(|c| expr_identically_invariant(&func.expressions, a0, c.args[j]))
        {
            plans.push(ArgPlan::Invariant(a0));
            continue;
        }
        let param_ty = callee.arguments[j].ty;
        let stride = array_elem_stride_for_param(module, param_ty)?;
        let values: Vec<naga::Handle<naga::Expression>> = calls.iter().map(|c| c.args[j]).collect();
        if values
            .iter()
            .any(|&v| expr_depends_on_any(&func.expressions, v, &all_intermediate))
        {
            return None;
        }
        plans.push(ArgPlan::Varying {
            elem_ty: param_ty,
            stride,
            values,
        });
    }

    // Emit pre-loop setup, loop body, continuing block, and post-loop result load.
    let n_u32 = calls.len() as u32;
    let mut out_stmts: Vec<naga::Statement> = Vec::new();
    for r in hoisted_emits {
        out_stmts.push(naga::Statement::Emit(r));
    }

    let acc_lv = func.local_variables.append(
        naga::LocalVariable {
            name: Some(format!("_reroll_acc_{start}")),
            ty: ret_ty,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let acc_ptr = func
        .expressions
        .append(naga::Expression::LocalVariable(acc_lv), naga::Span::UNDEFINED);
    out_stmts.push(naga::Statement::Store {
        pointer: acc_ptr,
        value: calls[0].args[acc_idx],
    });

    let idx_lv = func.local_variables.append(
        naga::LocalVariable {
            name: Some(format!("_reroll_i_{start}")),
            ty: ty_u32,
            init: None,
        },
        naga::Span::UNDEFINED,
    );
    let idx_ptr = func
        .expressions
        .append(naga::Expression::LocalVariable(idx_lv), naga::Span::UNDEFINED);
    let zero_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(0)),
        naga::Span::UNDEFINED,
    );
    let one_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(1)),
        naga::Span::UNDEFINED,
    );
    let trip_u32 = func.expressions.append(
        naga::Expression::Literal(naga::Literal::U32(n_u32)),
        naga::Span::UNDEFINED,
    );
    out_stmts.push(naga::Statement::Store {
        pointer: idx_ptr,
        value: zero_u32,
    });

    // Build array locals for each varying argument slot.
    let mut varying_locals: HashMap<usize, naga::Handle<naga::Expression>> = HashMap::new();
    for (j, plan) in plans.iter().enumerate() {
        if let ArgPlan::Varying {
            elem_ty,
            stride,
            values,
        } = plan
        {
            let arr_ty = add_type(
                module,
                naga::TypeInner::Array {
                    base: *elem_ty,
                    size: naga::ArraySize::Constant(NonZeroU32::new(n_u32).expect("non-zero")),
                    stride: *stride,
                },
                None,
            );
            let arr_lv = func.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("_reroll_arg_{start}_{j}")),
                    ty: arr_ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            let arr_ptr = func.expressions.append(
                naga::Expression::LocalVariable(arr_lv),
                naga::Span::UNDEFINED,
            );
            let compose = func.expressions.append(
                naga::Expression::Compose {
                    ty: arr_ty,
                    components: values.clone(),
                },
                naga::Span::UNDEFINED,
            );
            out_stmts.push(naga::Statement::Emit(naga::Range::new_from_bounds(
                compose, compose,
            )));
            out_stmts.push(naga::Statement::Store {
                pointer: arr_ptr,
                value: compose,
            });
            varying_locals.insert(j, arr_ptr);
        }
    }

    // Build loop body: `if (_i >= N) { break; } _acc = fn(...);`
    let mut loop_body = naga::Block::new();
    let i_val = func
        .expressions
        .append(naga::Expression::Load { pointer: idx_ptr }, naga::Span::UNDEFINED);
    let done_cmp = func.expressions.append(
        naga::Expression::Binary {
            op: naga::BinaryOperator::GreaterEqual,
            left: i_val,
            right: trip_u32,
        },
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(i_val, done_cmp)),
        naga::Span::UNDEFINED,
    );
    let mut break_blk = naga::Block::new();
    break_blk.push(naga::Statement::Break, naga::Span::UNDEFINED);
    loop_body.push(
        naga::Statement::If {
            condition: done_cmp,
            accept: break_blk,
            reject: naga::Block::new(),
        },
        naga::Span::UNDEFINED,
    );

    let mut loop_call_args = Vec::with_capacity(num_args);
    let mut emit_first: Option<naga::Handle<naga::Expression>> = None;
    let mut emit_last: Option<naga::Handle<naga::Expression>> = None;
    let mut record_emit = |h: naga::Handle<naga::Expression>| {
        if emit_first.is_none() {
            emit_first = Some(h);
        }
        emit_last = Some(h);
    };

    for (j, plan) in plans.iter().enumerate() {
        match plan {
            ArgPlan::Accumulator => {
                let acc_val = func.expressions.append(
                    naga::Expression::Load { pointer: acc_ptr },
                    naga::Span::UNDEFINED,
                );
                record_emit(acc_val);
                loop_call_args.push(acc_val);
            }
            ArgPlan::Invariant(h) => {
                loop_call_args.push(*h);
            }
            ArgPlan::Varying { .. } => {
                let arr_ptr = varying_locals[&j];
                let elem_ptr = func.expressions.append(
                    naga::Expression::Access {
                        base: arr_ptr,
                        index: i_val,
                    },
                    naga::Span::UNDEFINED,
                );
                let elem_val = func.expressions.append(
                    naga::Expression::Load { pointer: elem_ptr },
                    naga::Span::UNDEFINED,
                );
                record_emit(elem_ptr);
                record_emit(elem_val);
                loop_call_args.push(elem_val);
            }
        }
    }
    if let (Some(lo), Some(hi)) = (emit_first, emit_last) {
        loop_body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(lo, hi)),
            naga::Span::UNDEFINED,
        );
    }

    let loop_call_res = func.expressions.append(
        naga::Expression::CallResult(target_fn),
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Call {
            function: target_fn,
            arguments: loop_call_args,
            result: Some(loop_call_res),
        },
        naga::Span::UNDEFINED,
    );
    loop_body.push(
        naga::Statement::Store {
            pointer: acc_ptr,
            value: loop_call_res,
        },
        naga::Span::UNDEFINED,
    );

    // Continuing block: `_i = _i + 1u;`
    let mut continuing = naga::Block::new();
    let i_cur = func
        .expressions
        .append(naga::Expression::Load { pointer: idx_ptr }, naga::Span::UNDEFINED);
    let i_next = func.expressions.append(
        naga::Expression::Binary {
            op: naga::BinaryOperator::Add,
            left: i_cur,
            right: one_u32,
        },
        naga::Span::UNDEFINED,
    );
    continuing.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(i_cur, i_next)),
        naga::Span::UNDEFINED,
    );
    continuing.push(
        naga::Statement::Store {
            pointer: idx_ptr,
            value: i_next,
        },
        naga::Span::UNDEFINED,
    );

    out_stmts.push(naga::Statement::Loop {
        body: loop_body,
        continuing,
        break_if: None,
    });

    let final_acc = func
        .expressions
        .append(naga::Expression::Load { pointer: acc_ptr }, naga::Span::UNDEFINED);
    out_stmts.push(naga::Statement::Emit(naga::Range::new_from_bounds(
        final_acc, final_acc,
    )));
    let last_old_res = calls.last()?.res;
    rewrites.insert(last_old_res, final_acc);

    Some((last_call_end, out_stmts))
}

fn for_each_child_expr(expr: &naga::Expression, f: &mut impl FnMut(naga::Handle<naga::Expression>)) {
    match expr {
        naga::Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
        }
        naga::Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        naga::Expression::AccessIndex { base, .. } => f(*base),
        naga::Expression::Splat { value, .. } => f(*value),
        naga::Expression::Swizzle { vector, .. } => f(*vector),
        naga::Expression::Load { pointer } => f(*pointer),
        naga::Expression::ImageSample {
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
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(o) = *offset {
                f(o);
            }
            match *level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
                _ => {}
            }
            if let Some(d) = *depth_ref {
                f(d);
            }
        }
        naga::Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(s) = *sample {
                f(s);
            }
            if let Some(l) = *level {
                f(l);
            }
        }
        naga::Expression::ImageQuery { image, query } => {
            f(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = *query {
                f(l);
            }
        }
        naga::Expression::Unary { expr: e, .. } => f(*e),
        naga::Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        naga::Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        naga::Expression::Derivative { expr: e, .. } => f(*e),
        naga::Expression::Relational { argument, .. } => f(*argument),
        naga::Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a) = *arg1 {
                f(a);
            }
            if let Some(a) = *arg2 {
                f(a);
            }
            if let Some(a) = *arg3 {
                f(a);
            }
        }
        naga::Expression::As { expr: e, .. } => f(*e),
        naga::Expression::ArrayLength(e) => f(*e),
        _ => {}
    }
}

fn count_expr_uses_in_fn(
    func: &naga::Function,
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
) {
    for (_, expr) in func.expressions.iter() {
        for_each_child_expr(expr, &mut |h| {
            *counts.entry(h).or_insert(0) += 1;
        });
    }
    count_expr_uses_in_block(&func.body, counts);
}

fn bump_count(
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
    h: naga::Handle<naga::Expression>,
) {
    *counts.entry(h).or_insert(0) += 1;
}

fn count_expr_uses_in_block(
    block: &naga::Block,
    counts: &mut HashMap<naga::Handle<naga::Expression>, usize>,
) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(b) => count_expr_uses_in_block(b, counts),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                bump_count(counts, *condition);
                count_expr_uses_in_block(accept, counts);
                count_expr_uses_in_block(reject, counts);
            }
            naga::Statement::Switch { selector, cases } => {
                bump_count(counts, *selector);
                for c in cases {
                    count_expr_uses_in_block(&c.body, counts);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                count_expr_uses_in_block(body, counts);
                count_expr_uses_in_block(continuing, counts);
                if let Some(bi) = *break_if {
                    bump_count(counts, bi);
                }
            }
            naga::Statement::Return { value: Some(v) } => bump_count(counts, *v),
            naga::Statement::Store { pointer, value } => {
                bump_count(counts, *pointer);
                bump_count(counts, *value);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                bump_count(counts, *image);
                bump_count(counts, *coordinate);
                if let Some(a) = *array_index {
                    bump_count(counts, a);
                }
                bump_count(counts, *value);
            }
            naga::Statement::Atomic {
                pointer,
                value,
                result,
                ..
            } => {
                bump_count(counts, *pointer);
                bump_count(counts, *value);
                if let Some(r) = *result {
                    bump_count(counts, r);
                }
            }
            naga::Statement::Call { arguments, .. } => {
                for &a in arguments {
                    bump_count(counts, a);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_expr_handles_in_fn(
    func: &mut naga::Function,
    rewrites: &HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) {
    let map = |h: &mut naga::Handle<naga::Expression>| {
        if let Some(&new_h) = rewrites.get(h) {
            *h = new_h;
        }
    };
    for (_, expr) in func.expressions.iter_mut() {
        match expr {
            naga::Expression::Compose { components, .. } => {
                for c in components.iter_mut() {
                    map(c);
                }
            }
            naga::Expression::Access { base, index } => {
                map(base);
                map(index);
            }
            naga::Expression::AccessIndex { base, .. } => map(base),
            naga::Expression::Splat { value, .. } => map(value),
            naga::Expression::Swizzle { vector, .. } => map(vector),
            naga::Expression::Load { pointer } => map(pointer),
            naga::Expression::ImageSample {
                image,
                sampler,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                ..
            } => {
                map(image);
                map(sampler);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                if let Some(o) = offset {
                    map(o);
                }
                match level {
                    naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => map(e),
                    naga::SampleLevel::Gradient { x, y } => {
                        map(x);
                        map(y);
                    }
                    _ => {}
                }
                if let Some(d) = depth_ref {
                    map(d);
                }
            }
            naga::Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                map(image);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                if let Some(s) = sample {
                    map(s);
                }
                if let Some(l) = level {
                    map(l);
                }
            }
            naga::Expression::ImageQuery { image, query } => {
                map(image);
                if let naga::ImageQuery::Size { level: Some(l) } = query {
                    map(l);
                }
            }
            naga::Expression::Unary { expr: e, .. } => map(e),
            naga::Expression::Binary { left, right, .. } => {
                map(left);
                map(right);
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                map(condition);
                map(accept);
                map(reject);
            }
            naga::Expression::Derivative { expr: e, .. } => map(e),
            naga::Expression::Relational { argument, .. } => map(argument),
            naga::Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                map(arg);
                if let Some(a) = arg1 {
                    map(a);
                }
                if let Some(a) = arg2 {
                    map(a);
                }
                if let Some(a) = arg3 {
                    map(a);
                }
            }
            naga::Expression::As { expr: e, .. } => map(e),
            naga::Expression::ArrayLength(e) => map(e),
            _ => {}
        }
    }
    rewrite_expr_handles_in_block(&mut func.body, rewrites);
}

fn rewrite_expr_handles_in_block(
    block: &mut naga::Block,
    rewrites: &HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) {
    let map = |h: &mut naga::Handle<naga::Expression>| {
        if let Some(&new_h) = rewrites.get(h) {
            *h = new_h;
        }
    };
    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::Block(b) => rewrite_expr_handles_in_block(b, rewrites),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                map(condition);
                rewrite_expr_handles_in_block(accept, rewrites);
                rewrite_expr_handles_in_block(reject, rewrites);
            }
            naga::Statement::Switch { selector, cases } => {
                map(selector);
                for c in cases.iter_mut() {
                    rewrite_expr_handles_in_block(&mut c.body, rewrites);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                rewrite_expr_handles_in_block(body, rewrites);
                rewrite_expr_handles_in_block(continuing, rewrites);
                if let Some(bi) = break_if {
                    map(bi);
                }
            }
            naga::Statement::Return { value: Some(v) } => map(v),
            naga::Statement::Store { pointer, value } => {
                map(pointer);
                map(value);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                map(image);
                map(coordinate);
                if let Some(a) = array_index {
                    map(a);
                }
                map(value);
            }
            naga::Statement::Atomic { pointer, value, .. } => {
                map(pointer);
                map(value);
            }
            naga::Statement::Call { arguments, .. } => {
                for a in arguments.iter_mut() {
                    map(a);
                }
            }
            _ => {}
        }
    }
}
